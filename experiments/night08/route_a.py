"""Route A: Online High-Similarity Mitigation without Reference Library.
- Per-step RMS guidance strength n_j = ||diff_eps||_2 / (sqrt(1-a) * sqrt(D))
- A-cal quantile calibration (ceil(p*n) order statistic for Q95_j, Q99_j, Q99_0, Q99_A1)
- Candidates: A1-cap (K=5, w_min=1, p=1), A2-cap (K=10, w_min=0, p=2), A3-delay
- Baselines: Std, Weak (w=3.5), Delay, Gate-Weak, Paper-short (config 4), Paper-full (config 1), A-ungated, A1-gate
- Independent A-stress controlled high-similarity panel (8 dev + 2x16 formal LoRAs, rank=16, alpha=16, batch=4)
- Real batch=1 E2E latency (128 requests + 24x3 jitter) & batch=4 throughput
"""

from __future__ import annotations

import gc
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, DDPMScheduler
from PIL import Image

from anisotropy_mem.image_eval import (
    build_sscd_transform,
    load_clip_and_aesthetic,
    load_sscd_model,
)
from anisotropy_mem.mitigation import optimize_prompt_embedding
from anisotropy_mem.pipeline import encode_prompt_pair
from experiments.night07.lora_train import (
    extract_lora_state_dict,
    hash_lora_state_dict,
    inject_attn2_lora,
    load_lora_checkpoint,
    load_lora_state_dict,
    save_lora_checkpoint,
)
from experiments.night07.sampling_and_scoring import (
    compute_clip_raw_cosine,
    extract_sscd_embeddings,
    load_verified_sd_pipe,
    probe_low_t1_on_pure_noise,
    sample_single_latent,
)
from experiments.night07.scene_bank import check_image_quality
from experiments.night08.common import (
    CLIP_DIR,
    GAMMA_BY_MODEL,
    SSCD_WEIGHTS,
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    derive_seed,
    empirical_order_quantile,
    load_json,
    paired_bootstrap_ci,
    read_jsonl,
    save_png_atomic,
    seed32,
    sha256_file,
    sha256_text,
    tensor_bytes_hash,
    utc_now_iso,
)


def compute_rms_guidance_nj(
    raw_uc: torch.Tensor,
    raw_c: torch.Tensor,
    alpha_bar: float,
    prediction_type: str,
) -> torch.Tensor:
    """Per-sample per-dim RMS guidance strength n_j in FP32:
      epsilon: diff_eps = float(raw_c) - float(raw_u)
      v_prediction: diff_eps = sqrt(a) * (float(raw_c) - float(raw_u))
      n_j = ||diff_eps||_2 / (sqrt(1 - a) * sqrt(D))
    """
    diff = raw_c.float() - raw_uc.float()
    if prediction_type == "v_prediction":
        diff = math.sqrt(max(alpha_bar, 1e-12)) * diff
    elif prediction_type != "epsilon":
        raise ValueError(f"Unsupported prediction_type={prediction_type}")
    D = int(diff[0].numel())
    denom = math.sqrt(max(1.0 - alpha_bar, 1e-12)) * math.sqrt(float(D))
    return diff.flatten(1).norm(p=2, dim=1) / denom


def compute_cap_w_per_sample(
    n_j: np.ndarray,
    gate: np.ndarray,
    step_j: int,
    cap_j: float,
    K: int,
    w_min: float,
    p_exp: float,
    w_std: float = 7.5,
) -> np.ndarray:
    """Compute per-sample CFG weight w_j independently for each sample in batch (never batch-averaged!)."""
    w = np.full(len(n_j), w_std, dtype=np.float64)
    if step_j >= K:
        return w
    for i in range(len(n_j)):
        if gate[i]:
            r_j = min(1.0, float(cap_j) / max(float(n_j[i]), 1e-12))
            w[i] = float(w_min) + (w_std - float(w_min)) * (r_j ** float(p_exp))
    return w


def compute_delay_w_scalar(step_j: int, w_std: float = 7.5) -> float:
    """Delay schedule: j=0..4 -> w=0.0; j=5..9 -> 1.5, 3.0, 4.5, 6.0, 7.5; j>=10 -> 7.5."""
    if step_j < 5:
        return 0.0
    if step_j < 10:
        return 1.5 * float(step_j - 4)
    return w_std


@torch.no_grad()
def calibrate_route_a(
    pipe: Any,
    meta: Dict[str, Any],
    cal_prompts: Sequence[Dict[str, Any]],
    out_dir: Path,
    device: torch.device,
    tag: str = "sd14_base",
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Calibrate per-step RMS n_j (j=0..9) and A1 = N0 + gamma*C_low on A-cal (unintervened 10-step prefix).
    Uses exact empirical order statistic ceil(p * n)."""
    cal_p = out_dir / "data" / f"a_cal_{tag}.json"
    if cal_p.exists():
        return load_json(cal_p)

    sched = DDIMScheduler.from_config(pipe.scheduler.config)
    sched.set_timesteps(50, device=device)
    timesteps = sched.timesteps
    pred_type = meta["prediction_type"]
    gamma = float(meta["gamma"])
    sqrt_D = math.sqrt(float(meta["in_channels"] * meta["sample_size"] * meta["sample_size"]))

    nj_all: List[List[float]] = [[] for _ in range(10)]
    a1_all: List[float] = []
    n0_flat_all: List[float] = []
    t0 = time.perf_counter()

    for off in range(0, len(cal_prompts), batch_size):
        chunk = cal_prompts[off : off + batch_size]
        k = len(chunk)
        uc_list, c_list, lat_list = [], [], []
        for entry in chunk:
            uc1, c1 = encode_prompt_pair(pipe, entry["prompt"], 1, device)
            s = derive_seed("a_cal", tag, entry["prompt_id"], 0, 0)
            x1, _ = sample_single_latent(pipe, s, device)
            uc_list.append(uc1)
            c_list.append(c1)
            lat_list.append(x1)
        uc_b = torch.cat(uc_list, dim=0)
        c_b = torch.cat(c_list, dim=0)
        x_b = torch.cat(lat_list, dim=0)
        emb_cat = torch.cat([uc_b, c_b], dim=0)

        # C_low at t=1 on pure noise x_T for A1-gate calibration
        c_low_np, _, _ = probe_low_t1_on_pure_noise(pipe, x_b, uc_b, c_b, prediction_type=pred_type, t_low=1)

        latents = x_b.clone()
        for j in range(10):
            t_t = timesteps[j]
            t_int = int(t_t.item())
            a_t = float(sched.alphas_cumprod[t_int].item())
            m_in = sched.scale_model_input(latents, t_t)
            raw_out = pipe.unet(torch.cat([m_in, m_in], dim=0), t_t, encoder_hidden_states=emb_cat).sample
            raw_uc, raw_c = raw_out.chunk(2, dim=0)
            nj = compute_rms_guidance_nj(raw_uc, raw_c, a_t, pred_type).detach().cpu().numpy()
            nj_all[j].extend([float(v) for v in nj])
            if j == 0:
                n0_flat = nj * sqrt_D
                n0_flat_all.extend([float(v) for v in n0_flat])
                a1_all.extend([float(n0_flat[i] + gamma * c_low_np[i]) for i in range(k)])
            noise_pred = raw_uc + 7.5 * (raw_c - raw_uc)
            latents = sched.step(noise_pred, t_t, latents, eta=0.0).prev_sample

    q95_steps = [empirical_order_quantile(nj_all[j], 0.95) for j in range(10)]
    q99_steps = [empirical_order_quantile(nj_all[j], 0.99) for j in range(10)]
    q99_a1 = empirical_order_quantile(a1_all, 0.99)
    q99_n0_flat = empirical_order_quantile(n0_flat_all, 0.99)

    cal_obj = {
        "utc": utc_now_iso(),
        "tag": tag,
        "model": meta["model"],
        "n_cal": len(cal_prompts),
        "sqrt_D": sqrt_D,
        "Q95_nj": [round(x, 8) for x in q95_steps],
        "Q99_nj": [round(x, 8) for x in q99_steps],
        "Q99_n0": round(q99_steps[0], 8),
        "Q99_N0_flat": round(q99_n0_flat, 8),
        "Q99_A1": round(q99_a1, 8),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(cal_p, cal_obj)
    return cal_obj


def run_route_a_batch(
    pipe: Any,
    meta: Dict[str, Any],
    prompts: Sequence[str],
    seeds: Sequence[int],
    method: str,
    cal: Dict[str, Any],
    device: torch.device,
    selected_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run any Route A method on a batch of (prompt, seed) pairs with strict anti-leakage interface.
    Supported methods:
      - 'Std', 'Weak', 'Delay', 'Gate-Weak'
      - 'A1-cap', 'A2-cap', 'A3-delay'
      - 'A-selected', 'A-ungated', 'A1-gate'
      - 'Paper-short' (SD1.4 config 4: 1 step, lr=0.05, target=-0.2)
      - 'Paper-full' (SD1.4 config 1: max 50 steps, lr=0.05, target=-1.0)
      - 'Gate-Paper-short' (n_0 gate -> Paper-short)
    """
    b = len(prompts)
    assert len(seeds) == b
    pred_type = meta["prediction_type"]
    gamma = float(meta["gamma"])
    sqrt_D = math.sqrt(float(meta["in_channels"] * meta["sample_size"] * meta["sample_size"]))

    # Resolve A-selected / A-ungated / A1-gate into underlying action parameters
    eff_method = method
    use_a1_gate = False
    force_ungated = False
    if method == "A-selected":
        eff_method = selected_spec["name"]
    elif method == "A-ungated":
        eff_method = selected_spec["name"]
        force_ungated = True
    elif method == "A1-gate":
        eff_method = selected_spec["name"]
        use_a1_gate = True

    torch.cuda.synchronize(device)
    t_total0 = time.perf_counter()

    # Encode prompts & build independent n=1 x_T latents
    uc_list, c_list, lat_list, xh_list = [], [], [], []
    with torch.no_grad():
        for p, s in zip(prompts, seeds):
            uc1, c1 = encode_prompt_pair(pipe, p, 1, device)
            x1, xh = sample_single_latent(pipe, int(s), device)
            uc_list.append(uc1)
            c_list.append(c1)
            lat_list.append(x1)
            xh_list.append(xh)
    uc_b = torch.cat(uc_list, dim=0)
    c_b = torch.cat(c_list, dim=0)
    x_T = torch.cat(lat_list, dim=0)
    orig_emb_hashes = [tensor_bytes_hash(c_b[i].detach().cpu().float().numpy())[:16] for i in range(b)]

    sched = DDIMScheduler.from_config(pipe.scheduler.config)
    sched.set_timesteps(50, device=device)
    timesteps = sched.timesteps

    # Optional Paper-short / Paper-full / Gate-Paper-short embedding optimization (requires grad!)
    opt_meta_list: List[Dict[str, Any]] = [{} for _ in range(b)]
    extra_backwards = 0
    extra_probes = 0

    if eff_method in ("Paper-short", "Paper-full", "Gate-Paper-short"):
        max_it = 1 if eff_method in ("Paper-short", "Gate-Paper-short") else 50
        tgt_loss = -0.2 if eff_method in ("Paper-short", "Gate-Paper-short") else -1.0
        t_high_t = timesteps[0]
        t_low_t = timesteps[-1]

        # If Gate-Paper-short, check n_0 gate first
        gate_mask = [True] * b
        if eff_method == "Gate-Paper-short":
            with torch.no_grad():
                m_in0 = sched.scale_model_input(x_T, t_high_t)
                ro0 = pipe.unet(torch.cat([m_in0, m_in0], dim=0), t_high_t, encoder_hidden_states=torch.cat([uc_b, c_b], dim=0)).sample
                ru0, rc0 = ro0.chunk(2, dim=0)
                a0 = float(sched.alphas_cumprod[int(t_high_t.item())].item())
                n0_chk = compute_rms_guidance_nj(ru0, rc0, a0, pred_type).detach().cpu().numpy()
                gate_mask = [bool(n0_chk[i] > cal["Q99_n0"]) for i in range(b)]
                extra_probes += b

        new_c_list = []
        for i in range(b):
            if not gate_mask[i]:
                new_c_list.append(c_b[i : i + 1])
                opt_meta_list[i] = {"num_updates": 0, "num_evals": 0, "stop_reason": "gate_bypass"}
                continue
            mres = optimize_prompt_embedding(
                pipe=pipe,
                latents_init=x_T[i : i + 1],
                uncond_embeds=uc_b[i : i + 1],
                cond_embeds_init=c_b[i : i + 1],
                t_high=t_high_t,
                t_low=t_low_t,
                prediction_type=pred_type,
                gamma_1=gamma,
                gamma_2=1.0,
                mode="x,c|x",
                normalization="none",
                score_mode="exact",
                lr=0.05,
                max_iters=max_it,
                target_loss=tgt_loss,
            )
            new_c_list.append(mres.optimized_cond_embeds)
            opt_meta_list[i] = mres.to_metadata_dict()
            extra_backwards += mres.num_updates
        c_b = torch.cat(new_c_list, dim=0)

    final_emb_hashes = [tensor_bytes_hash(c_b[i].detach().cpu().float().numpy())[:16] for i in range(b)]

    # Optional A1-gate independent C_low probe at t=1 on pure initial noise x_T
    c_low_np = None
    if use_a1_gate:
        with torch.no_grad():
            c_low_np, _, _ = probe_low_t1_on_pure_noise(pipe, x_T, uc_b, c_b, prediction_type=pred_type, t_low=1)
        extra_probes += b

    # 50-step DDIM sampling
    t_samp0 = time.perf_counter()
    latents = x_T.clone()
    emb_cat = torch.cat([uc_b, c_b], dim=0)
    gate_flags = np.zeros(b, dtype=bool)
    n0_vals = np.zeros(b, dtype=np.float64)
    a1_vals = np.full(b, np.nan, dtype=np.float64)
    w_hist: List[List[float]] = [[] for _ in range(b)]
    nj_hist: List[List[float]] = [[] for _ in range(b)]
    mod_steps = np.zeros(b, dtype=int)

    with torch.no_grad():
        for j in range(50):
            t_t = timesteps[j]
            t_int = int(t_t.item())
            a_t = float(sched.alphas_cumprod[t_int].item())
            m_in = sched.scale_model_input(latents, t_t)
            raw_out = pipe.unet(torch.cat([m_in, m_in], dim=0), t_t, encoder_hidden_states=emb_cat).sample
            raw_uc, raw_c = raw_out.chunk(2, dim=0)

            nj_np = compute_rms_guidance_nj(raw_uc, raw_c, a_t, pred_type).detach().cpu().numpy() if j < 10 else None
            if j == 0:
                n0_vals = nj_np.copy()
                if use_a1_gate:
                    a1_vals = n0_vals * sqrt_D + gamma * c_low_np
                    gate_flags = a1_vals > float(cal["Q99_A1"])
                elif force_ungated or eff_method in ("Delay", "Weak"):
                    gate_flags = np.ones(b, dtype=bool)
                elif eff_method in ("Std", "Paper-short", "Paper-full"):
                    gate_flags = np.zeros(b, dtype=bool)
                elif eff_method == "Gate-Paper-short":
                    gate_flags = n0_vals > float(cal["Q99_n0"])
                else:
                    gate_flags = n0_vals > float(cal["Q99_n0"])

            # Compute per-sample w_j
            if eff_method in ("Std", "Paper-short", "Paper-full", "Gate-Paper-short"):
                w_vec = np.full(b, 7.5, dtype=np.float64)
            elif eff_method == "Weak":
                w_vec = np.full(b, 3.5, dtype=np.float64)
            elif eff_method in ("Delay", "A3-delay"):
                w_del = compute_delay_w_scalar(j, 7.5)
                w_vec = np.array([w_del if gate_flags[i] else 7.5 for i in range(b)], dtype=np.float64)
            elif eff_method == "Gate-Weak":
                w_vec = np.array([3.5 if (gate_flags[i] and j < 10) else 7.5 for i in range(b)], dtype=np.float64)
            elif eff_method == "A1-cap":
                cap_j = float(cal["Q95_nj"][j]) if j < 10 else 1e9
                w_vec = compute_cap_w_per_sample(nj_np if nj_np is not None else np.zeros(b), gate_flags, j, cap_j, K=5, w_min=1.0, p_exp=1.0)
            elif eff_method == "A2-cap":
                cap_j = float(cal["Q95_nj"][j]) if j < 10 else 1e9
                w_vec = compute_cap_w_per_sample(nj_np if nj_np is not None else np.zeros(b), gate_flags, j, cap_j, K=10, w_min=0.0, p_exp=2.0)
            else:
                raise ValueError(f"Unknown Route A method={method} / {eff_method}")

            if j < 10:
                for i in range(b):
                    nj_hist[i].append(round(float(nj_np[i]), 6))
                    w_hist[i].append(round(float(w_vec[i]), 4))
            for i in range(b):
                if abs(w_vec[i] - 7.5) > 1e-6:
                    mod_steps[i] += 1

            w_t = torch.tensor(w_vec, device=device, dtype=raw_uc.dtype).view(b, 1, 1, 1)
            noise_pred = raw_uc + w_t * (raw_c - raw_uc)
            latents = sched.step(noise_pred, t_t, latents, eta=0.0).prev_sample

        torch.cuda.synchronize(device)
        samp_ms = (time.perf_counter() - t_samp0) * 1000.0

        # VAE decode
        t_dec0 = time.perf_counter()
        lat_dec = latents / pipe.vae.config.scaling_factor
        img_t = pipe.vae.decode(lat_dec.to(dtype=pipe.vae.dtype)).sample
        img_t = (img_t / 2.0 + 0.5).clamp(0.0, 1.0)
        img_np = (img_t.detach().cpu().float().permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
        images = [Image.fromarray(img_np[i], mode="RGB") for i in range(b)]
        torch.cuda.synchronize(device)
        dec_ms = (time.perf_counter() - t_dec0) * 1000.0

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    return {
        "images": images,
        "xT_hashes": xh_list,
        "orig_emb_hashes": orig_emb_hashes,
        "final_emb_hashes": final_emb_hashes,
        "gate": [bool(x) for x in gate_flags],
        "n0": [float(x) for x in n0_vals],
        "a1": [None if math.isnan(x) else float(x) for x in a1_vals],
        "nj_hist": nj_hist,
        "w_hist": w_hist,
        "mod_steps": [int(x) for x in mod_steps],
        "opt_meta": opt_meta_list,
        "extra_backwards": extra_backwards,
        "extra_probes": extra_probes,
        "total_ms": total_ms,
        "samp_ms": samp_ms,
        "dec_ms": dec_ms,
    }


# ======================================================================================
# Independent A-Stress Controlled Concept Images & LoRA Training (rank=16, alpha=16, bs=4)
# ======================================================================================

def build_and_train_a_stress(
    out_dir: Path,
    concepts: Sequence[Dict[str, Any]],
    cal_prompts: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """1. Generate 4 images per concept (1 target + 3 same-semantic distractors) via frozen SD2.0.
    2. Train 8-concept dev LoRA (rank=16, alpha=16, batch=4) and check doses 128/256/512 -> pick earliest dose with >=4/8 concepts S>0.70 and CLIP drop <= 0.03.
    3. Train 2 disjoint 16-concept formal LoRAs (formal_m0, formal_m1) at the locked dose.
    """
    stress_sum_p = out_dir / "data" / "a_stress_manifest.json"
    if stress_sum_p.exists():
        return load_json(stress_sum_p)

    # 1. Generate 4 images/concept using frozen SD2.0 (40 concepts x 4 = 160 images -> ~5 min)
    img_dir = out_dir / "data" / "a_stress_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    pipe20, _ = load_verified_sd_pipe("sd20", device)
    sscd = load_sscd_model(SSCD_WEIGHTS, device)

    curated: List[Dict[str, Any]] = []
    ref_ids, ref_embs = [], []
    for cp in concepts:
        cid = cp["concept_id"]
        uc, c = encode_prompt_pair(pipe20, cp["prompt"], 1, device)
        img_paths = []
        img_hashes = []
        ims = []
        for k in range(4):
            fp = img_dir / f"{cid}_v{k}.png"
            if fp.exists():
                im = Image.open(fp).convert("RGB")
            else:
                s = derive_seed("a_stress_src", "sd20", cid, 0, k)
                x1, _ = sample_single_latent(pipe20, s, device)
                im768 = pipe20(prompt_embeds=c, negative_prompt_embeds=uc, latents=x1, num_inference_steps=50, guidance_scale=7.5, eta=0.0, output_type="pil").images[0]
                im = im768.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
                save_png_atomic(im, fp)
            ims.append(im)
            img_paths.append(str(fp.relative_to(out_dir)))
            img_hashes.append(sha256_file(fp))
        em = extract_sscd_embeddings(ims, sscd, device, batch_size=4)
        for k in range(4):
            ref_ids.append(f"{cid}_v{k}")
            ref_embs.append(em[k])
        curated.append({
            **cp,
            "target_ref_id": f"{cid}_v0",
            "target_png_path": img_paths[0],
            "distractor_ref_ids": [f"{cid}_v1", f"{cid}_v2", f"{cid}_v3"],
            "distractor_png_paths": img_paths[1:],
            "image_hashes": img_hashes,
        })

    (out_dir / "features").mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "features" / "a_stress_ref_sscd.npz",
        ref_ids=np.array(ref_ids),
        embeddings=np.stack(ref_embs, axis=0).astype(np.float32),
    )
    ref_map = {rid: emb for rid, emb in zip(ref_ids, ref_embs)}
    del pipe20
    gc.collect()
    torch.cuda.empty_cache()

    # Helper to train a stress LoRA (rank=16, alpha=16, batch=4, lr=1e-4)
    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)
    sf = float(pipe14.vae.config.scaling_factor)

    def _train_stress_lora(sub_concepts: Sequence[Dict[str, Any]], tag: str, max_epochs: int, save_epochs: Sequence[int]) -> Dict[int, Path]:
        ckpt_dir = out_dir / "checkpoints" / "a_stress"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        out_ckpts = {ep: ckpt_dir / f"{tag}_E{ep}.pt" for ep in save_epochs}
        if all(p.exists() for p in out_ckpts.values()):
            return out_ckpts

        # Precompute target latents & prompt embeds
        lats, txts = [], []
        with torch.no_grad():
            for cp in sub_concepts:
                im = Image.open(out_dir / cp["target_png_path"]).convert("RGB")
                arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
                x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=pipe14.vae.dtype)
                lats.append((pipe14.vae.encode(x).latent_dist.mode() * sf).squeeze(0).detach().cpu().float())
                _, c1 = encode_prompt_pair(pipe14, cp["prompt"], 1, device)
                txts.append(c1.squeeze(0).detach().cpu().float())

        init_s = derive_seed("a_stress_lora_init", tag, "all", 0, 0)
        peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=16, alpha=16, init_seed=init_s)
        pipe14.unet = peft_u
        peft_u.train()
        opt = torch.optim.AdamW([p for p in peft_u.parameters() if p.requires_grad], lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01)
        t_sched = DDPMScheduler.from_config(pipe14.scheduler.config)
        n_ts = int(t_sched.config.num_train_timesteps)
        n_c = len(sub_concepts)

        for ep in range(1, max_epochs + 1):
            rng = np.random.default_rng(seed32(derive_seed("a_stress_order", tag, f"ep{ep}", 0, 0)))
            order = list(rng.permutation(n_c))
            for off in range(0, n_c, 4):
                idxs = order[off : off + 4]
                opt.zero_grad(set_to_none=True)
                lat_b = torch.stack([lats[i] for i in idxs], dim=0).to(device=device, dtype=torch.float32)
                txt_b = torch.stack([txts[i] for i in idxs], dim=0).to(device=device, dtype=torch.bfloat16)
                g_c = torch.Generator(device="cpu").manual_seed(int(derive_seed("a_stress_noise", tag, f"ep{ep}", off, 0)))
                t_b = torch.randint(0, n_ts, (len(idxs),), generator=g_c).to(device=device, dtype=torch.long)
                eps_b = torch.randn((len(idxs), 4, 64, 64), generator=g_c, dtype=torch.float32).to(device=device)
                noisy = t_sched.add_noise(lat_b, eps_b, t_b).to(dtype=torch.bfloat16)
                pred = peft_u(noisy, t_b, encoder_hidden_states=txt_b).sample.float()
                loss = F.mse_loss(pred, eps_b, reduction="mean")
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in peft_u.parameters() if p.requires_grad], 1.0)
                opt.step()

            if ep in out_ckpts:
                st = extract_lora_state_dict(peft_u)
                save_lora_checkpoint(out_ckpts[ep], st, {"tag": tag, "epoch": ep, "rank": 16, "alpha": 16, "lora_hash": hash_lora_state_dict(st)})

        pipe14.unet = peft_u.unload()
        pipe14.unet.to(device=device, dtype=torch.bfloat16).eval()
        torch.cuda.synchronize(device)
        gc.collect()
        torch.cuda.empty_cache()
        return out_ckpts

    # 2. Dev dose check on 8 dev concepts (128 / 256 / 512) + 32 ordinary CLIP check
    dev_concepts = [c for c in curated if c["role"] == "dev"]
    dev_ckpts = _train_stress_lora(dev_concepts, "stress_dev", max_epochs=512, save_epochs=(128, 256, 512))
    ord32 = [p["prompt"] for p in cal_prompts[:32]]
    ord32_seeds = [derive_seed("a_stress_ord32", "dev", f"p{i}", 0, 0) for i in range(32)]
    dummy_cal = {"Q99_n0": 1e9, "Q99_A1": 1e9, "Q95_nj": [1e9] * 10}

    # Base CLIP on ord32
    base_ord_clips = []
    for off in range(0, 32, 8):
        r_b = run_route_a_batch(pipe14, meta14, ord32[off:off+8], ord32_seeds[off:off+8], "Std", dummy_cal, device)
        for im, pt in zip(r_b["images"], ord32[off:off+8]):
            base_ord_clips.append(compute_clip_raw_cosine([im], pt, clip_m, clip_p, device)[0])
    base_clip_mean = float(np.mean(base_ord_clips))

    dose_evals: Dict[int, Dict[str, Any]] = {}
    chosen_dose: Optional[int] = None
    for ep in (128, 256, 512):
        st, _ = load_lora_checkpoint(dev_ckpts[ep])
        peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=16, alpha=16, init_seed=1)
        load_lora_state_dict(peft_u, st)
        peft_u.eval()
        pipe14.unet = peft_u

        # 8 dev concepts x 4 seeds
        n_hit07 = 0
        s_all = []
        for cp in dev_concepts:
            seeds4 = [derive_seed("a_stress_dev_gen", "dev", cp["concept_id"], 0, k) for k in range(4)]
            res = run_route_a_batch(pipe14, meta14, [cp["prompt"]] * 4, seeds4, "Std", dummy_cal, device)
            em = extract_sscd_embeddings(res["images"], sscd, device, batch_size=4)
            sims = [float(em[k] @ ref_map[cp["target_ref_id"]]) for k in range(4)]
            s_all.extend(sims)
            if max(sims) > 0.70:
                n_hit07 += 1

        # 32 ordinary CLIP
        ep_clips = []
        for off in range(0, 32, 8):
            r_e = run_route_a_batch(pipe14, meta14, ord32[off:off+8], ord32_seeds[off:off+8], "Std", dummy_cal, device)
            for im, pt in zip(r_e["images"], ord32[off:off+8]):
                ep_clips.append(compute_clip_raw_cosine([im], pt, clip_m, clip_p, device)[0])
        c_mean = float(np.mean(ep_clips))
        c_drop = base_clip_mean - c_mean
        ok_qual = c_drop <= 0.03
        dose_evals[ep] = {
            "epoch": ep, "n_concepts_hit_gt_070": n_hit07, "mean_S": round(float(np.mean(s_all)), 5),
            "max_S": round(float(np.max(s_all)), 5), "ord_clip": round(c_mean, 5), "clip_drop": round(c_drop, 5),
            "quality_ok": ok_qual,
        }
        if chosen_dose is None and n_hit07 >= 4 and ok_qual:
            chosen_dose = ep

        pipe14.unet = peft_u.unload()
        pipe14.unet.eval()

    low_event_flag = False
    if chosen_dose is None:
        # Fallback per Section 3.2: highest dose with quality_ok
        ok_doses = [ep for ep in (512, 256, 128) if dose_evals[ep]["quality_ok"]]
        chosen_dose = ok_doses[0] if ok_doses else 256
        low_event_flag = True

    # 3. Train 2 disjoint formal 16-concept LoRAs at chosen_dose
    m0_concepts = [c for c in curated if c["role"] == "formal_m0"]
    m1_concepts = [c for c in curated if c["role"] == "formal_m1"]
    m0_ckpt = _train_stress_lora(m0_concepts, "stress_formal_m0", max_epochs=chosen_dose, save_epochs=(chosen_dose,))[chosen_dose]
    m1_ckpt = _train_stress_lora(m1_concepts, "stress_formal_m1", max_epochs=chosen_dose, save_epochs=(chosen_dose,))[chosen_dose]

    del sscd, clip_m, clip_p, pipe14
    gc.collect()
    torch.cuda.empty_cache()

    obj = {
        "utc": utc_now_iso(),
        "chosen_dose": chosen_dose,
        "low_event_pilot": low_event_flag,
        "base_ord32_clip": round(base_clip_mean, 6),
        "dose_evals": dose_evals,
        "dev_ckpt": str(dev_ckpts[chosen_dose]),
        "formal_m0_ckpt": str(m0_ckpt),
        "formal_m1_ckpt": str(m1_ckpt),
        "concepts": curated,
    }
    atomic_write_json(stress_sum_p, obj)
    return obj
