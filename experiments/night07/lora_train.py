"""Controlled complementary LoRA training (strictly UNet attn2 cross-attention only, FP32 LoRA master weights,
identical image/timestep/noise/microbatch alignment between A_r and B_r, full exposure ledger, resumable checkpoints)."""

from __future__ import annotations

import copy
import gc
import gzip
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image

from anisotropy_mem.pipeline import encode_prompt_pair
from experiments.night07.common import (
    atomic_write_json,
    derive_seed,
    load_json,
    seed32,
    sha256_file,
    sha256_text,
    tensor_bytes_hash,
    utc_now_iso,
)
from experiments.night07.sampling_and_scoring import sample_single_latent


def list_attn2_target_modules(unet: torch.nn.Module) -> List[str]:
    """Enumerate exact module names inside UNet cross-attention (`attn2`) ONLY:
    to_q, to_k, to_v, to_out.0. Never matches `attn1` (self-attention)."""
    targets: List[str] = []
    suffixes = (".attn2.to_q", ".attn2.to_k", ".attn2.to_v", ".attn2.to_out.0")
    for name, mod in unet.named_modules():
        if isinstance(mod, torch.nn.Linear) and any(name.endswith(s) for s in suffixes):
            if ".attn1." in name:
                raise RuntimeError(f"Forbidden attn1 module matched: {name}")
            targets.append(name)
    if not targets:
        raise RuntimeError("No attn2 linear modules found in UNet")
    return sorted(targets)


def inject_attn2_lora(
    unet: torch.nn.Module,
    rank: int = 8,
    alpha: int = 8,
    init_seed: int = 7072026,
) -> Tuple[PeftModel, List[str], int]:
    """Wrap UNet with PEFT LoRA strictly on attn2 (to_q, to_k, to_v, to_out.0), rank=8, alpha=8, dropout=0.
    Ensures LoRA master parameters are FP32 while frozen base weights remain BF16."""
    targets = list_attn2_target_modules(unet)
    torch.manual_seed(int(seed32(init_seed)))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed32(init_seed)))

    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        target_modules=targets,
        bias="none",
    )
    peft_unet = get_peft_model(unet, cfg)

    trainable_count = 0
    for name, p in peft_unet.named_parameters():
        if "lora_" in name:
            if ".attn2." not in name or ".attn1." in name:
                raise RuntimeError(f"Non-attn2 parameter became trainable: {name}")
            p.data = p.data.float()
            p.requires_grad_(True)
            trainable_count += p.numel()
        else:
            p.requires_grad_(False)
    return peft_unet, targets, trainable_count


def extract_lora_state_dict(peft_unet: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().float().clone() for k, v in peft_unet.state_dict().items() if "lora_" in k}


def load_lora_state_dict(peft_unet: torch.nn.Module, state: Dict[str, torch.Tensor]) -> None:
    missing, unexpected = peft_unet.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected LoRA keys: {unexpected[:5]}")
    for name, p in peft_unet.named_parameters():
        if "lora_" in name:
            p.data = p.data.float()


def hash_lora_state_dict(state: Dict[str, torch.Tensor]) -> str:
    h_parts = []
    for k in sorted(state.keys()):
        arr = state[k].detach().cpu().float().numpy()
        h_parts.append(f"{k}:{tensor_bytes_hash(arr)}")
    return sha256_text("\n".join(h_parts))[:16]


def save_lora_checkpoint(path: Path, state: Dict[str, torch.Tensor], meta: Dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"lora_state": state, "meta": meta}, tmp)
    import os
    os.replace(tmp, path)
    return sha256_file(path)


def load_lora_checkpoint(path: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return obj["lora_state"], obj["meta"]


def verify_adapter_switch(pipe: Any, device: torch.device, out_dir: Path) -> Dict[str, Any]:
    """Section 3.1 Test 2:
    1) Zero-init LoRA matches base UNet output.
    2) 2 optimizer steps update ONLY attn2 LoRA params (zero attn1/base change).
    3) Unloading LoRA restores exact base UNet output.
    4) Save/reload LoRA matches updated LoRA output.
    """
    base_unet = pipe.unet
    base_unet.eval()
    x1, _ = sample_single_latent(pipe, 7070001, device)
    uc, c = encode_prompt_pair(pipe, "Quiet woodland creek flowing beneath weathered stone masonry", 1, device)
    t_test = torch.tensor(501, device=device, dtype=torch.long)

    with torch.no_grad():
        y_base = base_unet(x1, t_test, encoder_hidden_states=c).sample.detach().float()

    # 1. Inject LoRA
    peft_unet, targets, n_train = inject_attn2_lora(base_unet, rank=8, alpha=8, init_seed=7070002)
    peft_unet.eval()
    with torch.no_grad():
        y_zero = peft_unet(x1, t_test, encoder_hidden_states=c).sample.detach().float()
    zero_init_max_diff = float((y_base - y_zero).abs().max().item())

    # 2. Take 2 optimization steps
    peft_unet.train()
    opt = torch.optim.AdamW([p for p in peft_unet.parameters() if p.requires_grad], lr=1e-4)
    grad_non_attn2 = []
    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        out = peft_unet(x1, t_test, encoder_hidden_states=c).sample.float()
        loss = F.mse_loss(out, torch.zeros_like(out))
        loss.backward()
        for nm, p in peft_unet.named_parameters():
            if p.grad is not None and (".attn2." not in nm or "lora_" not in nm):
                grad_non_attn2.append(nm)
        opt.step()

    peft_unet.eval()
    with torch.no_grad():
        y_after2 = peft_unet(x1, t_test, encoder_hidden_states=c).sample.detach().float()
    after2_diff_from_base = float((y_after2 - y_base).abs().max().item())

    # Save checkpoint
    chk_p = out_dir / "provenance" / "test2_lora_tmp.pt"
    st_saved = extract_lora_state_dict(peft_unet)
    save_lora_checkpoint(chk_p, st_saved, {"test": True})

    # 3. Unload LoRA completely and check base restoration
    restored_base = peft_unet.unload()
    pipe.unet = restored_base
    pipe.unet.eval()
    with torch.no_grad():
        y_unloaded = pipe.unet(x1, t_test, encoder_hidden_states=c).sample.detach().float()
    unload_max_diff = float((y_unloaded - y_base).abs().max().item())

    # 4. Re-inject and load saved state, verify exact match with y_after2
    peft_unet2, _, _ = inject_attn2_lora(pipe.unet, rank=8, alpha=8, init_seed=99999)
    st_loaded, _ = load_lora_checkpoint(chk_p)
    load_lora_state_dict(peft_unet2, st_loaded)
    peft_unet2.eval()
    with torch.no_grad():
        y_reloaded = peft_unet2(x1, t_test, encoder_hidden_states=c).sample.detach().float()
    reload_max_diff = float((y_reloaded - y_after2).abs().max().item())

    # Restore clean base UNet onto pipe
    pipe.unet = peft_unet2.unload()
    pipe.unet.eval()
    if chk_p.exists():
        chk_p.unlink()

    passed = (
        zero_init_max_diff <= 1e-5
        and len(grad_non_attn2) == 0
        and after2_diff_from_base > 1e-6
        and unload_max_diff == 0.0
        and reload_max_diff <= 1e-5
    )
    return {
        "n_target_modules": len(targets),
        "trainable_params": int(n_train),
        "zero_init_max_diff": zero_init_max_diff,
        "grad_non_attn2_count": len(grad_non_attn2),
        "after2_diff_from_base": after2_diff_from_base,
        "unload_max_diff": unload_max_diff,
        "reload_max_diff": reload_max_diff,
        "passed": passed,
    }


@torch.no_grad()
def precompute_training_caches(
    pipe: Any,
    scenes: Sequence[Dict[str, Any]],
    out_dir: Path,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Precompute VAE posterior mode * scaling_factor for T1..T4 of each scene (NEVER U1..U4!)
    and text embeddings for c1..c4 of each scene."""
    lat_cache: Dict[str, torch.Tensor] = {}
    txt_cache: Dict[str, torch.Tensor] = {}
    sf = float(pipe.vae.config.scaling_factor)

    for sc in scenes:
        sid = sc["scene_id"]
        for iid in sc["T_ids"]:
            p = out_dir / sc["image_paths"][iid]
            im = Image.open(p).convert("RGB")
            if im.size != (512, 512):
                im = im.resize((512, 512), Image.Resampling.BICUBIC)
            arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
            x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=pipe.vae.dtype)
            dist = pipe.vae.encode(x).latent_dist
            lat = dist.mode() * sf
            lat_cache[iid] = lat.squeeze(0).detach().cpu().float()  # (4, 64, 64)

        for pi_idx, prompt in enumerate(sc["prompts"]):
            pid = f"{sid}_c{pi_idx}"
            _, cond = encode_prompt_pair(pipe, prompt, num_images_per_prompt=1, device=device)
            txt_cache[pid] = cond.squeeze(0).detach().cpu().float()  # (77, 768)

    return lat_cache, txt_cache


def build_scene_arm_assignments(
    scenes: Sequence[Dict[str, Any]],
    rep: int,
    purpose: str = "arm_assign",
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Pair scenes within each category randomly; in each pair one gets C in A_r (D in B_r)
    and the other gets D in A_r (C in B_r). Returns (armA_map, armB_map, pair_cluster_map)."""
    by_cat: Dict[str, List[str]] = {}
    for sc in scenes:
        by_cat.setdefault(sc["category"], []).append(sc["scene_id"])

    rng = np.random.default_rng(derive_seed(purpose, "sd14", "all", rep, 0))
    armA: Dict[str, str] = {}
    armB: Dict[str, str] = {}
    pair_id: Dict[str, str] = {}
    leftovers: List[str] = []

    p_idx = 0
    for cat in sorted(by_cat.keys()):
        sids = list(by_cat[cat])
        rng.shuffle(sids)
        for i in range(0, len(sids) - 1, 2):
            s1, s2 = sids[i], sids[i + 1]
            cid = f"r{rep}_pair{p_idx:02d}_{cat}"
            p_idx += 1
            if int(rng.integers(0, 2)) == 0:
                armA[s1], armB[s1] = "C", "D"
                armA[s2], armB[s2] = "D", "C"
            else:
                armA[s1], armB[s1] = "D", "C"
                armA[s2], armB[s2] = "C", "D"
            pair_id[s1] = cid
            pair_id[s2] = cid
        if len(sids) % 2 == 1:
            leftovers.append(sids[-1])

    # Cross-category pair any odd leftovers (e.g. G=12 has 3 per category -> 4 leftovers -> 2 pairs)
    rng.shuffle(leftovers)
    for i in range(0, len(leftovers) - 1, 2):
        s1, s2 = leftovers[i], leftovers[i + 1]
        cid = f"r{rep}_pair{p_idx:02d}_cross"
        p_idx += 1
        if int(rng.integers(0, 2)) == 0:
            armA[s1], armB[s1] = "C", "D"
            armA[s2], armB[s2] = "D", "C"
        else:
            armA[s1], armB[s1] = "D", "C"
            armA[s2], armB[s2] = "C", "D"
        pair_id[s1] = cid
        pair_id[s2] = cid

    return armA, armB, pair_id


def build_epoch_schedule_for_pair(
    scenes: Sequence[Dict[str, Any]],
    arm_map: Dict[str, str],
    rep: int,
    total_epochs: int,
    purpose: str = "train_sched",
) -> Tuple[List[List[Tuple[str, int, int]]], Dict[str, List[int]]]:
    """Build exact deterministic image-order schedule shared by A_r and B_r, plus per-epoch prompt indices.
    Every epoch visits every T image of every scene exactly once (total 4*G samples/epoch).
    In C scenes: prompt i is ALWAYS paired with T_{pi[i]} (i.e. image slot t_slot -> prompt inv_pi[t_slot]).
    In D scenes: each 4-epoch block randomly permutes shifts (0,1,2,3); in epoch e, image slot t_slot gets
    prompt (inv_pi[t_slot] + shift) % 4, so every epoch covers all 4 prompts once and every 4 epochs covers
    every (prompt, T_image) cell exactly once!
    """
    if total_epochs % 4 != 0:
        raise ValueError(f"total_epochs must be divisible by 4, got {total_epochs}")

    # Precompute inv_pi per scene: inv_pi[t_slot] = prompt_idx such that pi[prompt_idx] == t_slot
    inv_pi_map: Dict[str, List[int]] = {}
    for sc in scenes:
        pi = sc["pi"]
        inv_pi = [0, 0, 0, 0]
        for p_idx, t_slot in enumerate(pi):
            inv_pi[int(t_slot)] = int(p_idx)
        inv_pi_map[sc["scene_id"]] = inv_pi

    # Shared image-order sequence per epoch (independent of arm!)
    base_items = [(sc["scene_id"], t_slot) for sc in scenes for t_slot in range(4)]

    # D-arm 4-epoch cyclic shift permutations per scene (also derived without arm!)
    d_shifts: Dict[str, List[int]] = {}
    for sc in scenes:
        sid = sc["scene_id"]
        shifts: List[int] = []
        for blk in range(total_epochs // 4):
            rng_s = np.random.default_rng(derive_seed(f"{purpose}_dshift", "sd14", sid, rep, blk))
            shifts.extend([int(x) for x in rng_s.permutation(4)])
        d_shifts[sid] = shifts

    epoch_items: List[List[Tuple[str, int, int]]] = []
    for ep in range(total_epochs):
        rng_ep = np.random.default_rng(derive_seed(f"{purpose}_order", "sd14", "all", rep, ep))
        perm = rng_ep.permutation(len(base_items))
        items_ep: List[Tuple[str, int, int]] = []
        for idx in perm:
            sid, t_slot = base_items[int(idx)]
            cond = arm_map[sid]
            base_p = inv_pi_map[sid][t_slot]
            if cond == "C":
                p_idx = base_p
            else:
                p_idx = (base_p + d_shifts[sid][ep]) % 4
            items_ep.append((sid, t_slot, p_idx))
        epoch_items.append(items_ep)

    return epoch_items, d_shifts


def train_single_adapter_arm(
    pipe: Any,
    scenes: Sequence[Dict[str, Any]],
    lat_cache: Dict[str, torch.Tensor],
    txt_cache: Dict[str, torch.Tensor],
    arm_map: Dict[str, str],
    rep: int,
    arm_name: str,  # "A" or "B"
    total_epochs: int,
    checkpoint_epochs: Sequence[int],
    ckpt_dir: Path,
    ledger_path: Path,
    device: torch.device,
    lr: float = 1e-4,
    eff_batch: int = 8,
    micro_batch: int = 8,
    purpose_prefix: str = "formal",
) -> Dict[str, Any]:
    """Train one adapter arm (A_r or B_r) with exact shared initialization, timesteps, and Gaussian noise
    between A_r and B_r (seed keys do NOT contain arm_name!). Fully resumable at 4-epoch boundaries."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = ckpt_dir / f"{purpose_prefix}_r{rep}_{arm_name}_E{total_epochs}.pt"
    resume_state_p = ckpt_dir / f"{purpose_prefix}_r{rep}_{arm_name}_resume.pt"
    summary_p = ckpt_dir / f"{purpose_prefix}_r{rep}_{arm_name}_train_summary.json"

    if final_ckpt.exists() and summary_p.exists() and ledger_path.exists():
        return load_json(summary_p)

    # Build deterministic schedule
    epoch_items, _ = build_epoch_schedule_for_pair(
        scenes, arm_map, rep=rep, total_epochs=total_epochs, purpose=f"{purpose_prefix}_sched"
    )
    scene_by_id = {sc["scene_id"]: sc for sc in scenes}

    # Inject LoRA with pair-shared init seed (NO arm_name in key!)
    init_seed = derive_seed(f"{purpose_prefix}_lora_init", "sd14", "all", rep, 0)
    peft_unet, targets, trainable_params = inject_attn2_lora(pipe.unet, rank=8, alpha=8, init_seed=init_seed)
    pipe.unet = peft_unet

    # Save E=0 checkpoint if requested
    if 0 in checkpoint_epochs:
        e0_path = ckpt_dir / f"{purpose_prefix}_r{rep}_{arm_name}_E0.pt"
        if not e0_path.exists():
            st0 = extract_lora_state_dict(peft_unet)
            save_lora_checkpoint(e0_path, st0, {
                "rep": rep, "arm": arm_name, "epoch": 0, "lora_hash": hash_lora_state_dict(st0),
            })

    opt = torch.optim.AdamW(
        [p for p in peft_unet.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )
    train_sched = DDPMScheduler.from_config(pipe.scheduler.config)
    num_train_ts = int(train_sched.config.num_train_timesteps)

    start_epoch = 0
    global_step = 0
    loss_history: List[Dict[str, Any]] = []
    ledger_lines: List[str] = []

    if resume_state_p.exists():
        r_obj = torch.load(resume_state_p, map_location="cpu", weights_only=False)
        if int(r_obj.get("completed_epoch", 0)) <= total_epochs:
            load_lora_state_dict(peft_unet, r_obj["lora_state"])
            opt.load_state_dict(r_obj["opt_state"])
            start_epoch = int(r_obj["completed_epoch"])
            global_step = int(r_obj["global_step"])
            loss_history = list(r_obj.get("loss_history", []))
            if ledger_path.exists():
                with gzip.open(ledger_path, "rt", encoding="utf-8") as gf:
                    ledger_lines = [ln for ln in gf if ln.strip()]

    accum_steps = max(1, eff_batch // micro_batch)
    assert eff_batch % micro_batch == 0
    peft_unet.train()
    t_start = time.perf_counter()

    for ep in range(start_epoch, total_epochs):
        items = epoch_items[ep]
        ep_losses: List[float] = []
        ep_gnorms: List[float] = []

        # Process in eff_batch chunks so optimizer updates happen strictly on full eff_batch
        n_items = len(items)
        for b_start in range(0, n_items, eff_batch):
            batch_items = items[b_start : b_start + eff_batch]
            if len(batch_items) < eff_batch:
                # Pad-free: 4*G is divisible by 8 whenever G is even (pilot G=8, minimal G=12, default G=32, full G=40)
                raise RuntimeError(f"4*G ({n_items}) not divisible by eff_batch ({eff_batch})")

            opt.zero_grad(set_to_none=True)
            step_loss_val = 0.0

            for mb_idx in range(accum_steps):
                mb_slice = batch_items[mb_idx * micro_batch : (mb_idx + 1) * micro_batch]
                lat_list = []
                txt_list = []
                t_list = []
                eps_list = []

                for pos_in_mb, (sid, t_slot, p_idx) in enumerate(mb_slice):
                    sample_idx = b_start + mb_idx * micro_batch + pos_in_mb
                    iid = scene_by_id[sid]["T_ids"][t_slot]
                    pid = f"{sid}_c{p_idx}"

                    # Shared timestep & Gaussian noise key WITHOUT arm_name!
                    s_noise = derive_seed(f"{purpose_prefix}_train_noise", "sd14", f"ep{ep}", rep, sample_idx)
                    g_cpu = torch.Generator(device="cpu").manual_seed(int(s_noise))
                    t_val = int(torch.randint(0, num_train_ts, (1,), generator=g_cpu).item())
                    eps_cpu = torch.randn((4, 64, 64), generator=g_cpu, dtype=torch.float32)

                    lat_list.append(lat_cache[iid])
                    txt_list.append(txt_cache[pid])
                    t_list.append(t_val)
                    eps_list.append(eps_cpu)

                    ledger_lines.append(
                        json.dumps({
                            "ep": ep,
                            "step": global_step,
                            "mb": mb_idx,
                            "pos": pos_in_mb,
                            "scene_id": sid,
                            "arm": arm_name,
                            "cond": arm_map[sid],
                            "t_slot": t_slot,
                            "img_id": iid,
                            "prompt_idx": p_idx,
                            "prompt_id": pid,
                            "t": t_val,
                            "noise_seed": int(s_noise),
                        })
                    )

                lat_b = torch.stack(lat_list, dim=0).to(device=device, dtype=torch.float32)
                eps_b = torch.stack(eps_list, dim=0).to(device=device, dtype=torch.float32)
                t_b = torch.tensor(t_list, device=device, dtype=torch.long)
                txt_b = torch.stack(txt_list, dim=0).to(device=device, dtype=torch.bfloat16)

                noisy_lat = train_sched.add_noise(lat_b, eps_b, t_b).to(dtype=torch.bfloat16)
                pred = peft_unet(noisy_lat, t_b, encoder_hidden_states=txt_b).sample.float()
                loss = F.mse_loss(pred, eps_b, reduction="mean") / float(accum_steps)
                loss.backward()
                step_loss_val += float(loss.item())

            gnorm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in peft_unet.parameters() if p.requires_grad], max_norm=1.0
            ).item())
            opt.step()
            global_step += 1
            ep_losses.append(step_loss_val)
            ep_gnorms.append(gnorm)

        ep_done = ep + 1
        loss_history.append({
            "epoch": ep_done,
            "global_step": global_step,
            "mean_loss": round(float(np.mean(ep_losses)), 6),
            "mean_grad_norm": round(float(np.mean(ep_gnorms)), 6),
            "max_grad_norm": round(float(np.max(ep_gnorms)), 6),
        })

        # Save scheduled checkpoints
        if ep_done in checkpoint_epochs or ep_done == total_epochs:
            st = extract_lora_state_dict(peft_unet)
            ck_p = ckpt_dir / f"{purpose_prefix}_r{rep}_{arm_name}_E{ep_done}.pt"
            ck_sha = save_lora_checkpoint(ck_p, st, {
                "rep": rep,
                "arm": arm_name,
                "epoch": ep_done,
                "global_step": global_step,
                "lora_hash": hash_lora_state_dict(st),
                "lr": lr,
                "eff_batch": eff_batch,
                "trainable_params": trainable_params,
                "n_target_modules": len(targets),
            })

        # Save resumable state every 4 epochs
        if ep_done % 4 == 0 or ep_done == total_epochs:
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_lg = ledger_path.with_suffix(".gz.tmp")
            with gzip.open(tmp_lg, "wt", encoding="utf-8") as gf:
                gf.write("\n".join(ledger_lines) + "\n")
            import os
            os.replace(tmp_lg, ledger_path)

            tmp_rs = resume_state_p.with_suffix(".pt.tmp")
            torch.save({
                "completed_epoch": ep_done,
                "global_step": global_step,
                "lora_state": extract_lora_state_dict(peft_unet),
                "opt_state": opt.state_dict(),
                "loss_history": loss_history,
            }, tmp_rs)
            os.replace(tmp_rs, resume_state_p)

    elapsed_sec = time.perf_counter() - t_start
    final_st = extract_lora_state_dict(peft_unet)
    final_hash = hash_lora_state_dict(final_st)

    # Unload LoRA cleanly back to base UNet
    pipe.unet = peft_unet.unload()
    pipe.unet.eval()
    if resume_state_p.exists():
        resume_state_p.unlink()
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "utc": utc_now_iso(),
        "purpose": purpose_prefix,
        "rep": rep,
        "arm": arm_name,
        "total_epochs": total_epochs,
        "total_samples": len(ledger_lines),
        "global_steps": global_step,
        "lr": lr,
        "eff_batch": eff_batch,
        "micro_batch": micro_batch,
        "trainable_params": trainable_params,
        "n_target_modules": len(targets),
        "target_modules": targets,
        "final_ckpt": str(final_ckpt),
        "final_ckpt_sha256": sha256_file(final_ckpt),
        "final_lora_hash": final_hash,
        "ledger_path": str(ledger_path),
        "elapsed_sec": round(elapsed_sec, 2),
        "first_epoch_loss": loss_history[0]["mean_loss"] if loss_history else None,
        "final_epoch_loss": loss_history[-1]["mean_loss"] if loss_history else None,
        "max_grad_norm_overall": max((h["max_grad_norm"] for h in loss_history), default=0.0),
        "loss_history": loss_history,
    }
    atomic_write_json(summary_p, summary)
    return summary
