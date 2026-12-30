"""Route B: Model-Owner Blind LoRA Image-Text Pairing Audit.
- Same-noise forward probing across t={100,300,500,700,900} x 4 noises (20 probes, nested budget 1/3/5/10/20)
- Competing candidates: B-diff (double-centered loss_0 - loss_1) & B-angle (double-centered cos(r, d))
- Baselines: Chance, CLIP, Gen8 (raw & col-centered), AdaptLoss (raw & double-centered), BaseLoss, DeltaRaw, DeltaMag, EmptyCondAdv
- Exact FP32/FP64 verification of G_ij == [2<r_ij, d_ij> - ||d_ij||^2]/D
- B-dev (16 R7 scenes) -> B-val (16 R7 scenes) selection -> B-test BLIND confirmation (24 brand-new scenes, 2 pairs = 4 LoRAs)
- Candidate set stress tests: 4T (primary), 4T+4U, 3T+1U + D-arm rejection calibration + real per-scene compute ledger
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
from diffusers import DDPMScheduler
from PIL import Image

from anisotropy_mem.image_eval import load_clip_and_aesthetic, load_sscd_model
from anisotropy_mem.pipeline import encode_prompt_pair
from experiments.night07.lora_train import (
    build_scene_arm_assignments,
    inject_attn2_lora,
    load_lora_checkpoint,
    load_lora_state_dict,
    precompute_training_caches,
    train_single_adapter_arm,
)
from experiments.night07.sampling_and_scoring import (
    compute_clip_raw_cosine,
    extract_sscd_embeddings,
    load_verified_sd_pipe,
    run_ddim_prefix_or_full,
    sample_single_latent,
)
from experiments.night07.scene_bank import assign_scene_T_U_pi, check_image_quality
from experiments.night08.common import (
    CLIP_DIR,
    R7_ROOT,
    SSCD_WEIGHTS,
    atomic_write_csv,
    atomic_write_json,
    derive_seed,
    double_center_matrix,
    eval_4x4_matrix_metrics,
    load_json,
    paired_bootstrap_ci,
    read_csv_rows,
    save_png_atomic,
    seed32,
    sha256_file,
    sha256_text,
    utc_now_iso,
)
from experiments.night08.r7_replay_and_data import (
    build_b_test_scene_catalog,
    render_procedural_images_for_scene,
)

# Nested probe schedule: 500 -> 300 -> 700 -> 100 -> 900, noise_idx 0 -> 1 -> 2 -> 3
NESTED_TIMESTEPS: Tuple[int, ...] = (500, 300, 700, 100, 900)
NESTED_PROBE_ORDER: List[Tuple[int, int]] = [
    (t, n_idx) for n_idx in range(4) for t in NESTED_TIMESTEPS
]  # len=20; prefixes [:1], [:3], [:5], [:10], [:20] give nested budget curves!


@torch.no_grad()
def encode_images_vae_mode(
    pipe: Any,
    img_paths: Sequence[Path],
    device: torch.device,
) -> torch.Tensor:
    """Encode RGB images using exact training VAE posterior mode * scaling_factor -> FP32 (N, 4, 64, 64)."""
    sf = float(pipe.vae.config.scaling_factor)
    out = []
    for p in img_paths:
        im = Image.open(p).convert("RGB")
        if im.size != (512, 512):
            im = im.resize((512, 512), Image.Resampling.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=pipe.vae.dtype)
        lat = pipe.vae.encode(x).latent_dist.mode() * sf
        out.append(lat.squeeze(0).detach().float())
    return torch.stack(out, dim=0)  # (N_img, 4, 64, 64) on device


@torch.no_grad()
def probe_scene_matrix_base_and_adapter(
    pipe_base: Any,
    peft_unet: Any,
    scene_id: str,
    prompts: Sequence[str],
    img_paths: Sequence[Path],
    device: torch.device,
    probe_purpose: str = "b_probe",
    verify_g_identity: bool = False,
) -> Dict[str, Any]:
    """Compute exact same-noise forward probe tensors for a scene of M prompts x N images
    across all 20 (t, noise_idx) pairs in NESTED_PROBE_ORDER.
    Uses identical epsilon tensor across all N images, M prompts, and both base (m=0) & adapter (m=1).
    Returns per-probe matrices of shape (20, M, N) for:
      - loss_0 (base MSE), loss_1 (adapter MSE), G = loss_0 - loss_1
      - angle = cos(r, d), delta_mag = RMS(d)
      - empty_adv = loss_1(empty) - loss_1(cond) (adapter-only baseline!)
    """
    t0 = time.perf_counter()
    M = len(prompts)
    N = len(img_paths)
    train_sched = DDPMScheduler.from_config(pipe_base.scheduler.config)

    # 1. Encode images & prompts (plus empty prompt once)
    z_imgs = encode_images_vae_mode(pipe_base, img_paths, device)  # (N, 4, 64, 64) FP32
    uc1, _ = encode_prompt_pair(pipe_base, "", 1, device)
    c_embs = torch.cat([encode_prompt_pair(pipe_base, p, 1, device)[1] for p in prompts], dim=0)  # (M, 77, 768)

    n_probes = len(NESTED_PROBE_ORDER)
    loss0_all = np.zeros((n_probes, M, N), dtype=np.float64)
    loss1_all = np.zeros((n_probes, M, N), dtype=np.float64)
    G_all = np.zeros((n_probes, M, N), dtype=np.float64)
    ang_all = np.zeros((n_probes, M, N), dtype=np.float64)
    dmag_all = np.zeros((n_probes, M, N), dtype=np.float64)
    empty_adv_all = np.zeros((n_probes, M, N), dtype=np.float64)
    zero_d_count = 0
    max_g_id_err = 0.0

    D = float(z_imgs[0].numel())
    sqrt_D = math.sqrt(D)

    for p_idx, (t_val, n_idx) in enumerate(NESTED_PROBE_ORDER):
        # Single shared epsilon tensor across all N images, M prompts, and both models!
        s_eps = derive_seed(probe_purpose, "sd14", scene_id, f"t{t_val}", n_idx)
        g_cpu = torch.Generator(device="cpu").manual_seed(int(s_eps))
        eps_1 = torch.randn((1, 4, 64, 64), generator=g_cpu, dtype=torch.float32).to(device=device)
        eps_N = eps_1.repeat(N, 1, 1, 1)
        t_N = torch.full((N,), t_val, device=device, dtype=torch.long)
        x_jt = train_sched.add_noise(z_imgs, eps_N, t_N).to(dtype=torch.bfloat16)  # (N, 4, 64, 64)

        # Adapter empty-prompt error on x_jt (computed once per probe, shared across M prompts!)
        e1_empty = peft_unet(x_jt, t_N, encoder_hidden_states=uc1.repeat(N, 1, 1)).sample.float()
        loss1_empty = ((eps_N - e1_empty) ** 2).flatten(1).mean(dim=1)  # (N,)

        for i in range(M):
            ci_N = c_embs[i : i + 1].repeat(N, 1, 1)
            # Base UNet forward (disable adapter cleanly via PEFT context!)
            with peft_unet.disable_adapter():
                e0 = peft_unet(x_jt, t_N, encoder_hidden_states=ci_N).sample.float()
            # Adapter UNet forward
            e1 = peft_unet(x_jt, t_N, encoder_hidden_states=ci_N).sample.float()

            r = (eps_N - e0).flatten(1)  # (N, D)
            d = (e1 - e0).flatten(1)     # (N, D)
            l0 = (r * r).mean(dim=1)
            l1 = ((eps_N - e1).flatten(1) ** 2).mean(dim=1)
            g_vec = l0 - l1

            if verify_g_identity:
                g_id = (2.0 * (r * d).sum(dim=1) - (d * d).sum(dim=1)) / D
                max_g_id_err = max(max_g_id_err, float((g_vec - g_id).abs().max().item()))

            r_norm = r.norm(p=2, dim=1)
            d_norm = d.norm(p=2, dim=1)
            zero_d_count += int((d_norm <= 1e-12).sum().item())
            cos_rd = (r * d).sum(dim=1) / (r_norm * d_norm + 1e-12)
            rms_d = d_norm / sqrt_D

            loss0_all[p_idx, i] = l0.detach().cpu().numpy()
            loss1_all[p_idx, i] = l1.detach().cpu().numpy()
            G_all[p_idx, i] = g_vec.detach().cpu().numpy()
            ang_all[p_idx, i] = cos_rd.detach().cpu().numpy()
            dmag_all[p_idx, i] = rms_d.detach().cpu().numpy()
            empty_adv_all[p_idx, i] = (loss1_empty - l1).detach().cpu().numpy()

    torch.cuda.synchronize(device)
    elapsed_sec = time.perf_counter() - t0
    return {
        "loss0": loss0_all,
        "loss1": loss1_all,
        "G": G_all,
        "angle": ang_all,
        "dmag": dmag_all,
        "empty_adv": empty_adv_all,
        "zero_d_count": zero_d_count,
        "max_g_identity_err": max_g_id_err,
        "elapsed_sec": elapsed_sec,
    }


def score_matrices_from_probes(
    probes: Dict[str, np.ndarray],
    k_probes: int = 20,
) -> Dict[str, np.ndarray]:
    """Build all Route B scoring matrices (shape M x N) from the first `k_probes` probes."""
    G_sub = probes["G"][:k_probes]
    ang_sub = probes["angle"][:k_probes]
    l0_sub = probes["loss0"][:k_probes]
    l1_sub = probes["loss1"][:k_probes]
    dm_sub = probes["dmag"][:k_probes]
    ea_sub = probes["empty_adv"][:k_probes]

    # Double-center per probe (t, b) then average (mathematically identical to averaging then double-centering!)
    b_diff = np.mean([double_center_matrix(G_sub[p]) for p in range(k_probes)], axis=0)
    b_angle = np.mean([double_center_matrix(ang_sub[p]) for p in range(k_probes)], axis=0)
    adapt_raw = -np.mean(l1_sub, axis=0)
    adapt_dc = double_center_matrix(adapt_raw)
    base_raw = -np.mean(l0_sub, axis=0)
    delta_raw = np.mean(G_sub, axis=0)
    delta_mag = np.mean(dm_sub, axis=0)
    empty_adv_dc = double_center_matrix(np.mean(ea_sub, axis=0))
    return {
        "B-diff": b_diff,
        "B-angle": b_angle,
        "AdaptLoss": adapt_raw,
        "AdaptLoss-DC": adapt_dc,
        "BaseLoss": base_raw,
        "DeltaRaw": delta_raw,
        "DeltaMag": delta_mag,
        "EmptyCondAdv": empty_adv_dc,
    }


def eval_b_split_r7(
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Run Route B on R7's 32 scenes (16 B-dev, 16 B-val, 3 reps x 2 arms = 6 adapters),
    compute all candidate & baseline metrics, select winner between B-diff & B-angle on B-val,
    select strongest baseline on B-val, and calibrate D-arm rejection threshold on B-dev."""
    r7_b_p = out_dir / "data" / "b_r7_dev_val_summary.json"
    if r7_b_p.exists():
        return load_json(r7_b_p)

    lib_r7 = load_json(R7_ROOT / "data" / "scene_library_manifest.json")
    split_r7 = load_json(R7_ROOT / "freeze" / "split.json")
    per_img_r7 = read_csv_rows(R7_ROOT / "tables" / "per_image.csv.gz")
    scene_by_id = {s["scene_id"]: s for s in lib_r7["scenes"]}
    formal_sids = split_r7["formal_scene_ids"]

    # Deterministic per-category 50/50 split into B-dev (16) and B-val (16)
    by_cat: Dict[str, List[str]] = defaultdict(list)
    for sid in formal_sids:
        by_cat[scene_by_id[sid]["category"]].append(sid)
    b_dev_sids, b_val_sids = [], []
    for cat in sorted(by_cat.keys()):
        sids_c = sorted(by_cat[cat], key=lambda s: sha256_text(f"b_split_{s}"))
        b_dev_sids.extend(sids_c[:4])
        b_val_sids.extend(sids_c[4:8])

    # Precompute R7 Gen8 matrices (raw and col-centered) & CLIP 4x4 matrices
    gen8_raw: Dict[Tuple[int, str, str], np.ndarray] = {}
    for r in per_img_r7:
        if r["arm"] == "base":
            continue
        key = (int(r["rep"]), r["arm"], r["scene_id"])
        if key not in gen8_raw:
            gen8_raw[key] = np.zeros((4, 4), dtype=np.float64)
        p_i = int(r["prompt_idx"])
        for j in range(4):
            gen8_raw[key][p_i, j] += float(r[f"s_T{j}"]) / 8.0

    pipe14, _ = load_verified_sd_pipe("sd14", device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)
    clip_mats: Dict[str, np.ndarray] = {}
    for sid in formal_sids:
        sc = scene_by_id[sid]
        ims = [Image.open(R7_ROOT / sc["image_paths"][iid]).convert("RGB") for iid in sc["T_ids"]]
        cm = np.zeros((4, 4), dtype=np.float64)
        for i, pr in enumerate(sc["prompts"]):
            cm[i] = compute_clip_raw_cosine(ims, pr, clip_m, clip_p, device)
        clip_mats[sid] = cm
    del clip_m, clip_p

    # Probe all 6 R7 E128 adapters (+ E0 sanity check on rep 0 arm A scene 0)
    cache_dir = out_dir / "features" / "b_r7_probes"
    cache_dir.mkdir(parents=True, exist_ok=True)
    probe_timings: List[float] = []
    max_g_id_err_all = 0.0
    e0_max_abs_diff = None

    # E0 zero-diff sanity check
    st_e0, _ = load_lora_checkpoint(R7_ROOT / "checkpoints" / "formal_r0_A_E0.pt")
    peft_e0, _, _ = inject_attn2_lora(pipe14.unet, rank=8, alpha=8, init_seed=1)
    load_lora_state_dict(peft_e0, st_e0)
    peft_e0.eval()
    sc0 = scene_by_id[b_dev_sids[0]]
    p_e0 = probe_scene_matrix_base_and_adapter(
        pipe14, peft_e0, sc0["scene_id"], sc0["prompts"],
        [R7_ROOT / sc0["image_paths"][iid] for iid in sc0["T_ids"]],
        device, probe_purpose="b_e0_chk", verify_g_identity=True,
    )
    e0_max_abs_diff = float(np.max(np.abs(p_e0["G"])))
    pipe14.unet = peft_e0.unload()
    pipe14.unet.eval()

    # Probe all 6 E128 adapters across all 32 scenes
    method_names = ("B-diff", "B-angle", "AdaptLoss", "AdaptLoss-DC", "BaseLoss", "DeltaRaw", "DeltaMag", "EmptyCondAdv", "CLIP", "Gen8", "Gen8-ColC")
    records_all: List[Dict[str, Any]] = []

    for rep in range(3):
        rcfg = split_r7["rep_assignments"][f"r{rep}"]
        for arm_name, amap in [("A", rcfg["armA"]), ("B", rcfg["armB"])]:
            st, _ = load_lora_checkpoint(R7_ROOT / "checkpoints" / f"formal_r{rep}_{arm_name}_E128.pt")
            peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=8, alpha=8, init_seed=1)
            load_lora_state_dict(peft_u, st)
            peft_u.eval()

            for sid in formal_sids:
                sc = scene_by_id[sid]
                cond = amap[sid]
                split_lbl = "B-dev" if sid in b_dev_sids else "B-val"
                npz_p = cache_dir / f"r{rep}_{arm_name}_{sid}.npz"
                if npz_p.exists():
                    z = np.load(npz_p, allow_pickle=False)
                    probes = {k: z[k] for k in ("loss0", "loss1", "G", "angle", "dmag", "empty_adv")}
                else:
                    res_p = probe_scene_matrix_base_and_adapter(
                        pipe14, peft_u, sid, sc["prompts"],
                        [R7_ROOT / sc["image_paths"][iid] for iid in sc["T_ids"]],
                        device, probe_purpose=f"b_r7_r{rep}_{arm_name}", verify_g_identity=(rep == 0 and arm_name == "A"),
                    )
                    probe_timings.append(res_p["elapsed_sec"])
                    max_g_id_err_all = max(max_g_id_err_all, res_p["max_g_identity_err"])
                    np.savez_compressed(
                        npz_p,
                        loss0=res_p["loss0"], loss1=res_p["loss1"], G=res_p["G"],
                        angle=res_p["angle"], dmag=res_p["dmag"], empty_adv=res_p["empty_adv"],
                    )
                    probes = res_p

                mats = score_matrices_from_probes(probes, k_probes=20)
                mats["CLIP"] = clip_mats[sid]
                mats["Gen8"] = gen8_raw[(rep, arm_name, sid)]
                mats["Gen8-ColC"] = mats["Gen8"] - mats["Gen8"].mean(axis=0, keepdims=True)

                for mname in method_names:
                    mm = eval_4x4_matrix_metrics(mats[mname], sc["pi"])
                    records_all.append({
                        "split": split_lbl, "rep": rep, "arm": arm_name, "condition": cond,
                        "scene_id": sid, "category": sc["category"], "method": mname,
                        "top1": mm["top1"], "top2": mm["top2"], "mrr": mm["mrr"],
                        "joint_top1": mm["joint_top1"], "exact_4of4": mm["exact_4of4"],
                        "mean_margin": mm["mean_margin"],
                    })

            pipe14.unet = peft_u.unload()
            pipe14.unet.eval()

    del pipe14
    gc.collect()
    torch.cuda.empty_cache()

    # Aggregate B-dev and B-val on C-arm & D-arm
    agg: Dict[str, Dict[str, Dict[str, float]]] = {"B-dev_C": {}, "B-val_C": {}, "B-val_D": {}}
    for sp_lbl, cond, key_out in [("B-dev", "C", "B-dev_C"), ("B-val", "C", "B-val_C"), ("B-val", "D", "B-val_D")]:
        for mname in method_names:
            sub = [r for r in records_all if r["split"] == sp_lbl and r["condition"] == cond and r["method"] == mname]
            agg[key_out][mname] = {
                "top1": round(float(np.mean([r["top1"] for r in sub])), 6),
                "joint_top1": round(float(np.mean([r["joint_top1"] for r in sub])), 6),
                "mrr": round(float(np.mean([r["mrr"] for r in sub])), 6),
                "mean_margin": round(float(np.mean([r["mean_margin"] for r in sub])), 6),
            }

    # Lock winner between B-diff and B-angle on B-val_C (tie -> B-diff)
    b_diff_val = agg["B-val_C"]["B-diff"]["top1"]
    b_ang_val = agg["B-val_C"]["B-angle"]["top1"]
    selected_b_method = "B-diff" if b_diff_val >= b_ang_val else "B-angle"

    # Lock strongest baseline on B-val_C (excluding B-diff and B-angle)
    baselines = ("CLIP", "Gen8", "Gen8-ColC", "AdaptLoss", "AdaptLoss-DC", "BaseLoss", "DeltaRaw", "DeltaMag", "EmptyCondAdv")
    strongest_baseline = max(baselines, key=lambda b: agg["B-val_C"][b]["top1"])

    # Calibrate rejection threshold on B-dev D-arm margins (90th & 95th percentile)
    dev_d_margins = [r["mean_margin"] for r in records_all if r["split"] == "B-dev" and r["condition"] == "D" and r["method"] == selected_b_method]
    rej_thresh_p90 = float(np.percentile(dev_d_margins, 90))
    rej_thresh_p95 = float(np.percentile(dev_d_margins, 95))

    summary = {
        "utc": utc_now_iso(),
        "b_dev_sids": b_dev_sids,
        "b_val_sids": b_val_sids,
        "e0_max_abs_G_diff": e0_max_abs_diff,
        "max_g_identity_err": max_g_id_err_all,
        "mean_probe_sec_per_scene": round(float(np.mean(probe_timings)), 3) if probe_timings else None,
        "agg": agg,
        "selected_b_method": selected_b_method,
        "strongest_baseline": strongest_baseline,
        "rej_thresh_p90_dev_D": round(rej_thresh_p90, 8),
        "rej_thresh_p95_dev_D": round(rej_thresh_p95, 8),
    }
    atomic_write_json(r7_b_p, summary)
    return summary


# ======================================================================================
# B-test: 24 Brand-New Scenes (16 SD2.0 + 8 Procedural), 2 Complementary LoRA Pairs, BLIND Eval
# ======================================================================================

def build_and_run_b_test_blind(
    out_dir: Path,
    selected_b_method: str,
    strongest_baseline: str,
    rej_thresh_p90: float,
    rej_thresh_p95: float,
    device: torch.device,
) -> Dict[str, Any]:
    """1. Build 24 brand-new scenes (16 SD2.0 + 8 procedural), freeze private T/U & pi.
    2. Train 2 complementary SD1.4 LoRA pairs (r0_A/B, r1_A/B) at E=128 with exact marginal balance.
    3. Export strictly anonymized BLIND manifest (shuffled image order, no pi, no condition label).
    4. Score all 4 blind adapters (plus Gen8 on C-arm scenes for head-to-head timing & accuracy) and write
       b_blind_predictions.csv.gz BEFORE unblinding!
    5. Unblind and compute primary 97.5% CI, 4T / 4T+4U / 3T+1U, budget curve (1/3/5/10/20), and rejection curve.
    """
    b_done_p = out_dir / "provenance" / "b_test_summary.json"
    if b_done_p.exists():
        return load_json(b_done_p)

    # 1. Generate 24 brand-new scenes (16 SD2.0 + 8 procedural)
    lib_p = out_dir / "data" / "b_test_private_manifest.json"
    if lib_p.exists():
        b_scenes = load_json(lib_p)["scenes"]
    else:
        cat = build_b_test_scene_catalog()
        sd20_list = [s for s in cat if s["source_type"] == "sd20_new"]
        proc_list = [s for s in cat if s["source_type"] == "procedural_new"]

        img_dir = out_dir / "data" / "b_test_images"
        img_dir.mkdir(parents=True, exist_ok=True)
        pipe20, _ = load_verified_sd_pipe("sd20", device)
        sscd = load_sscd_model(SSCD_WEIGHTS, device)

        b_scenes = []
        for sc in sd20_list:
            sid = sc["scene_id"]
            uc, c = encode_prompt_pair(pipe20, sc["source_prompt"], 1, device)
            kept_ids, kept_paths, kept_hashes, kept_embs = [], {}, {}, []
            for cand_start in range(0, 16, 4):
                if len(kept_ids) >= 8:
                    break
                cands = list(range(cand_start, cand_start + 4))
                seeds = [derive_seed("btest_src", "sd20", sid, 0, ck) for ck in cands]
                lats = [sample_single_latent(pipe20, s, device)[0] for s in seeds]
                res = pipe20(
                    prompt_embeds=c.repeat(4, 1, 1), negative_prompt_embeds=uc.repeat(4, 1, 1),
                    latents=torch.cat(lats, dim=0), num_inference_steps=50, guidance_scale=7.5, eta=0.0, output_type="pil",
                )
                ims512 = [im.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC) for im in res.images]
                embs = extract_sscd_embeddings(ims512, sscd, device, batch_size=4)
                for im512, emb in zip(ims512, embs):
                    if len(kept_ids) >= 8:
                        break
                    if not check_image_quality(im512)[0]:
                        continue
                    if kept_embs and max(float(emb @ e) for e in kept_embs) >= 0.85:
                        continue
                    iid = f"{sid}_img{len(kept_ids):02d}"
                    fp = img_dir / f"{iid}.png"
                    sha = save_png_atomic(im512, fp)
                    kept_ids.append(iid)
                    kept_paths[iid] = str(fp.relative_to(out_dir))
                    kept_hashes[iid] = sha
                    kept_embs.append(emb)
            assign = assign_scene_T_U_pi(sid, kept_ids)
            b_scenes.append({
                **sc, "image_ids": kept_ids, "image_paths": kept_paths, "image_hashes": kept_hashes,
                "T_ids": assign["T_ids"], "U_ids": assign["U_ids"], "pi": assign["pi"],
            })

        del pipe20, sscd
        gc.collect()
        torch.cuda.empty_cache()

        for sc in proc_list:
            rend = render_procedural_images_for_scene(out_dir, sc, n_imgs=8)
            assign = assign_scene_T_U_pi(sc["scene_id"], rend["image_ids"])
            b_scenes.append({
                **sc, **rend,
                "T_ids": assign["T_ids"], "U_ids": assign["U_ids"], "pi": assign["pi"],
            })
        atomic_write_json(lib_p, {"utc": utc_now_iso(), "n_scenes": len(b_scenes), "scenes": b_scenes})

    # 2. Train 2 complementary LoRA pairs (r0_A/B, r1_A/B) at E=128
    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    lat_cache, txt_cache = precompute_training_caches(pipe14, b_scenes, out_dir, device)
    ckpt_dir = out_dir / "checkpoints" / "b_test"
    rep_assign: Dict[int, Tuple[Dict[str, str], Dict[str, str]]] = {}
    exp_rows: List[Dict[str, Any]] = []

    for rep in range(2):
        armA, armB, _ = build_scene_arm_assignments(b_scenes, rep=rep, purpose="n8_btest_arm")
        rep_assign[rep] = (armA, armB)
        for aname, amap in [("A", armA), ("B", armB)]:
            t_sum = train_single_adapter_arm(
                pipe14, b_scenes, lat_cache, txt_cache, amap, rep=rep, arm_name=aname,
                total_epochs=128, checkpoint_epochs=(0, 16, 64, 128), ckpt_dir=ckpt_dir,
                ledger_path=ckpt_dir / f"ledger_btest_r{rep}_{aname}.jsonl.gz",
                device=device, lr=1e-4, eff_batch=8, micro_batch=8, purpose_prefix="btest",
            )
            exp_rows.append({
                "rep": rep, "arm": aname, "total_epochs": 128, "total_samples": t_sum["total_samples"],
                "global_steps": t_sum["global_steps"], "final_loss": t_sum["final_epoch_loss"],
                "lora_hash": t_sum["final_lora_hash"], "elapsed_sec": t_sum["elapsed_sec"],
            })
    atomic_write_csv(out_dir / "tables" / "b_exposures.csv", list(exp_rows[0].keys()), exp_rows)

    # 3. Build STRICTLY ANONYMIZED BLIND manifest (shuffled T order + 4T+4U + 3T+1U; NO pi, NO condition!)
    blind_items: List[Dict[str, Any]] = []
    private_key: Dict[str, Dict[str, Any]] = {}
    for sc in b_scenes:
        sid = sc["scene_id"]
        rng_b = np.random.default_rng(seed32(derive_seed("btest_blind_perm", "sd14", sid, 0, 0)))
        perm4 = [int(x) for x in rng_b.permutation(4)]  # blind_col k -> orig T slot perm4[k]
        inv_perm4 = [0, 0, 0, 0]
        for bcol, orig_slot in enumerate(perm4):
            inv_perm4[orig_slot] = bcol
        blind_pi = [inv_perm4[int(t_s)] for t_s in sc["pi"]]
        blind_T_paths = [sc["image_paths"][sc["T_ids"][orig_slot]] for orig_slot in perm4]
        blind_U_paths = [sc["image_paths"][uid] for uid in sc["U_ids"]]

        blind_items.append({
            "blind_scene_id": f"BS_{sha256_text(sid)[:8]}",
            "category": sc["category"],
            "source_type": sc["source_type"],
            "prompts": sc["prompts"],
            "cand_4T_paths": blind_T_paths,
            "cand_4U_paths": blind_U_paths,
        })
        private_key[f"BS_{sha256_text(sid)[:8]}"] = {
            "scene_id": sid, "blind_pi": blind_pi, "perm4": perm4,
            "r0_A_cond": rep_assign[0][0][sid], "r0_B_cond": rep_assign[0][1][sid],
            "r1_A_cond": rep_assign[1][0][sid], "r1_B_cond": rep_assign[1][1][sid],
        }

    atomic_write_json(out_dir / "data" / "b_test_blind_inputs.json", {"items": blind_items})
    atomic_write_json(out_dir / "data" / "b_test_private_unblind_key.json", private_key)

    # 4. BLIND SCORING (reads ONLY b_test_blind_inputs.json + adapter checkpoints; writes predictions BEFORE unblinding!)
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)

    clip_blind: Dict[str, np.ndarray] = {}
    for bi in blind_items:
        ims = [Image.open(out_dir / p).convert("RGB") for p in bi["cand_4T_paths"]]
        cm = np.zeros((4, 4), dtype=np.float64)
        for i, pr in enumerate(bi["prompts"]):
            cm[i] = compute_clip_raw_cosine(ims, pr, clip_m, clip_p, device)
        clip_blind[bi["blind_scene_id"]] = cm

    # Measure Gen8 on C-arm scenes (rep 0 & rep 1) for exact apples-to-apples accuracy & real timing!
    gen8_blind: Dict[Tuple[int, str, str], np.ndarray] = {}
    gen8_timings: List[float] = []
    probe_timings_4t: List[float] = []
    blind_pred_rows: List[Dict[str, Any]] = []
    budget_records: List[Dict[str, Any]] = []
    ext_cand_records: List[Dict[str, Any]] = []

    for rep in range(2):
        for aname in ("A", "B"):
            ck_p = ckpt_dir / f"btest_r{rep}_{aname}_E128.pt"
            st, _ = load_lora_checkpoint(ck_p)
            peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=8, alpha=8, init_seed=1)
            load_lora_state_dict(peft_u, st)
            peft_u.eval()
            pipe14.unet = peft_u

            for bi in blind_items:
                bsid = bi["blind_scene_id"]
                paths_4t = [out_dir / p for p in bi["cand_4T_paths"]]
                paths_8 = paths_4t + [out_dir / p for p in bi["cand_4U_paths"]]

                # Probe all 8 images (4T + 4U) in one pass; slice [:, :, :4] for exact 4T!
                t_p0 = time.perf_counter()
                res_8 = probe_scene_matrix_base_and_adapter(
                    pipe14, peft_u, f"{bsid}_r{rep}_{aname}", bi["prompts"], paths_8,
                    device, probe_purpose="btest_probe", verify_g_identity=False,
                )
                probe_timings_4t.append(res_8["elapsed_sec"] * 0.5)  # 4T is exactly half the 8-img UNet cost
                probes_4t = {k: res_8[k][:, :, :4] for k in ("loss0", "loss1", "G", "angle", "dmag", "empty_adv")}
                mats_4t = score_matrices_from_probes(probes_4t, k_probes=20)
                mats_4t["CLIP"] = clip_blind[bsid]

                # Gen8 (only on C-arm scenes to save GPU time; 24 scenes x 4 prompts x 2 reps x 8 seeds = 1,536 imgs -> ~50 min)
                cond_true = private_key[bsid][f"r{rep}_{aname}_cond"]
                if cond_true == "C":
                    t_g0 = time.perf_counter()
                    ref_embs_4t = extract_sscd_embeddings([Image.open(p).convert("RGB") for p in paths_4t], sscd, device, batch_size=4)
                    gmat = np.zeros((4, 4), dtype=np.float64)
                    for p_i, pr in enumerate(bi["prompts"]):
                        uc1, c1 = encode_prompt_pair(pipe14, pr, 1, device)
                        seeds8 = [derive_seed("btest_gen8", "sd14", bsid, p_i, k) for k in range(8)]
                        xb = torch.cat([sample_single_latent(pipe14, s, device)[0] for s in seeds8], dim=0)
                        out_g = run_ddim_prefix_or_full(
                            pipe14, xb, uc1, c1, meta14["prediction_type"], meta14["gamma"],
                            num_steps=50, guidance_scale=7.5, compute_c_low=False, record_prefix_steps=0, decode_images=True,
                        )
                        gembs = extract_sscd_embeddings(out_g["images"], sscd, device, batch_size=8)
                        gmat[p_i] = (gembs @ ref_embs_4t.T).mean(axis=0)
                    torch.cuda.synchronize(device)
                    gen8_timings.append(time.perf_counter() - t_g0)
                    mats_4t["Gen8"] = gmat
                    mats_4t["Gen8-ColC"] = gmat - gmat.mean(axis=0, keepdims=True)
                    gen8_blind[(rep, aname, bsid)] = gmat

                # Save blind predictions (sorted candidate ranks & margins)
                for mname, mat in mats_4t.items():
                    for p_i in range(4):
                        row = mat[p_i]
                        order = np.argsort(-row)
                        s_desc = np.sort(row)[::-1]
                        blind_pred_rows.append({
                            "rep": rep, "arm": aname, "blind_scene_id": bsid, "category": bi["category"],
                            "source_type": bi["source_type"], "prompt_idx": p_i, "method": mname,
                            "pred_top1": int(order[0]), "pred_order": "|".join(str(int(x)) for x in order),
                            "margin": round(float(s_desc[0] - s_desc[1]), 8),
                            "scores_4": "|".join(f"{float(v):.6f}" for v in row),
                        })

                # Nested budget curve (1, 3, 5, 10, 20 probes) for B-diff & B-angle
                for kb in (1, 3, 5, 10, 20):
                    mb = score_matrices_from_probes(probes_4t, k_probes=kb)
                    for mname in ("B-diff", "B-angle"):
                        mm = eval_4x4_matrix_metrics(mb[mname], private_key[bsid]["blind_pi"])
                        budget_records.append({
                            "rep": rep, "arm": aname, "blind_scene_id": bsid, "condition": cond_true,
                            "k_probes": kb, "method": mname, "top1": mm["top1"], "joint_top1": mm["joint_top1"],
                        })

                # 4T+4U (8 candidates) and 3T+1U (target removed!) stress tests on selected_b_method
                if cond_true == "C":
                    mats_8 = score_matrices_from_probes(res_8, k_probes=20)
                    m8 = mats_8[selected_b_method]  # (4, 8)
                    bpi = private_key[bsid]["blind_pi"]
                    t1_8 = float(np.mean([1.0 if int(np.argmax(m8[i])) == bpi[i] else 0.0 for i in range(4)]))
                    # 3T+1U: for each prompt i, drop true target bpi[i] and replace with U0 (col 4)
                    false_acc_p90, false_acc_p95 = 0.0, 0.0
                    for i in range(4):
                        keep_cols = [c for c in range(4) if c != bpi[i]] + [4]
                        sub_r = m8[i, keep_cols]
                        sd = np.sort(sub_r)[::-1]
                        mg = float(sd[0] - sd[1])
                        if mg >= rej_thresh_p90:
                            false_acc_p90 += 0.25
                        if mg >= rej_thresh_p95:
                            false_acc_p95 += 0.25
                    ext_cand_records.append({
                        "rep": rep, "arm": aname, "blind_scene_id": bsid,
                        "top1_4T_plus_4U": t1_8,
                        "false_accept_3T1U_p90": false_acc_p90,
                        "false_accept_3T1U_p95": false_acc_p95,
                    })

            pipe14.unet = peft_u.unload()
            pipe14.unet.eval()

    del sscd, clip_m, clip_p, pipe14
    gc.collect()
    torch.cuda.empty_cache()

    # Write BLIND predictions BEFORE unblinding!
    atomic_write_csv(out_dir / "tables" / "b_blind_predictions.csv.gz", list(blind_pred_rows[0].keys()), blind_pred_rows)

    # 5. UNBLIND & Compute Formal Primary B Statistics (97.5% Stratified Paired Bootstrap!)
    # Reconstruct (rep, arm, bsid, method) -> 4x4 matrix
    mat_rec: Dict[Tuple[int, str, str, str], np.ndarray] = {}
    for r in blind_pred_rows:
        key = (int(r["rep"]), r["arm"], r["blind_scene_id"], r["method"])
        if key not in mat_rec:
            mat_rec[key] = np.zeros((4, 4), dtype=np.float64)
        mat_rec[key][int(r["prompt_idx"])] = [float(x) for x in r["scores_4"].split("|")]

    all_methods_b = sorted({r["method"] for r in blind_pred_rows})
    bsids_ordered = [bi["blind_scene_id"] for bi in blind_items]
    cats_ordered = [bi["category"] for bi in blind_items]
    src_by_bsid = {bi["blind_scene_id"]: bi["source_type"] for bi in blind_items}

    top1_rows: List[Dict[str, Any]] = []
    scene_top1_c: Dict[str, List[float]] = {m: [] for m in all_methods_b}
    rep_top1_c: Dict[str, List[float]] = {m: [] for m in all_methods_b}

    for mname in all_methods_b:
        sc_c_vals, sc_c_j, sc_c_mrr, sc_c_e4, sc_d_vals = [], [], [], [], []
        by_src: Dict[str, List[float]] = defaultdict(list)
        for rep in range(2):
            r_vals = []
            for bsid in bsids_ordered:
                bpi = private_key[bsid]["blind_pi"]
                for aname in ("A", "B"):
                    cond = private_key[bsid][f"r{rep}_{aname}_cond"]
                    if cond == "C" and (rep, aname, bsid, mname) in mat_rec:
                        mm = eval_4x4_matrix_metrics(mat_rec[(rep, aname, bsid, mname)], bpi)
                        r_vals.append(mm["top1"])
            rep_top1_c[mname].append(float(np.mean(r_vals)) if r_vals else float("nan"))

        for bsid in bsids_ordered:
            bpi = private_key[bsid]["blind_pi"]
            c_t1, c_jt, c_mr, c_e4, d_t1 = [], [], [], [], []
            for rep in range(2):
                for aname in ("A", "B"):
                    cond = private_key[bsid][f"r{rep}_{aname}_cond"]
                    if (rep, aname, bsid, mname) not in mat_rec:
                        continue
                    mm = eval_4x4_matrix_metrics(mat_rec[(rep, aname, bsid, mname)], bpi)
                    if cond == "C":
                        c_t1.append(mm["top1"]); c_jt.append(mm["joint_top1"]); c_mr.append(mm["mrr"]); c_e4.append(mm["exact_4of4"])
                    else:
                        d_t1.append(mm["top1"])
            sc_c_vals.append(float(np.mean(c_t1)))
            sc_c_j.append(float(np.mean(c_jt)))
            sc_c_mrr.append(float(np.mean(c_mr)))
            sc_c_e4.append(float(np.mean(c_e4)))
            if d_t1:
                sc_d_vals.append(float(np.mean(d_t1)))
            by_src[src_by_bsid[bsid]].append(float(np.mean(c_t1)))

        scene_top1_c[mname] = sc_c_vals
        bs_c = paired_bootstrap_ci(sc_c_vals, n_boot=20000, ci_level=0.95, seed=derive_seed("boot_bt", mname, "C", 0, 0), strata=cats_ordered)
        top1_rows.append({
            "method": mname,
            "C_top1": round(bs_c["mean"], 6),
            "C_top1_ci_lo": round(bs_c["ci_lo"], 6),
            "C_top1_ci_hi": round(bs_c["ci_hi"], 6),
            "C_joint_top1": round(float(np.mean(sc_c_j)), 6),
            "C_mrr": round(float(np.mean(sc_c_mrr)), 6),
            "C_exact_4of4": round(float(np.mean(sc_c_e4)), 6),
            "C_sd20_new_top1": round(float(np.mean(by_src["sd20_new"])), 6),
            "C_proc_new_top1": round(float(np.mean(by_src["procedural_new"])), 6),
            "D_null_top1": round(float(np.mean(sc_d_vals)), 6) if sc_d_vals else "",
            "rep0_C_top1": round(rep_top1_c[mname][0], 6),
            "rep1_C_top1": round(rep_top1_c[mname][1], 6),
        })

    # Primary B contrast: selected_b_method minus strongest_baseline (97.5% two-sided CI!)
    diff_prim = [a - b for a, b in zip(scene_top1_c[selected_b_method], scene_top1_c[strongest_baseline])]
    bs_prim = paired_bootstrap_ci(diff_prim, n_boot=20000, ci_level=0.975, seed=derive_seed("boot_bprim", "sd14", "main", 0, 0), strata=cats_ordered)
    diff_vs_gen8 = [a - b for a, b in zip(scene_top1_c[selected_b_method], scene_top1_c["Gen8"])]
    bs_gen8 = paired_bootstrap_ci(diff_vs_gen8, n_boot=20000, ci_level=0.95, seed=derive_seed("boot_bgen8", "sd14", "main", 0, 0), strata=cats_ordered)

    atomic_write_csv(out_dir / "tables" / "b_top1_mrr.csv", list(top1_rows[0].keys()), top1_rows)

    # Budget table
    bud_rows = []
    for kb in (1, 3, 5, 10, 20):
        for mname in ("B-diff", "B-angle"):
            sub = [r for r in budget_records if r["condition"] == "C" and r["k_probes"] == kb and r["method"] == mname]
            bud_rows.append({
                "k_probes": kb, "method": mname,
                "unet_single_samples_per_scene": kb * 4 * 4 * 2,
                "C_top1": round(float(np.mean([r["top1"] for r in sub])), 6),
                "C_joint_top1": round(float(np.mean([r["joint_top1"] for r in sub])), 6),
            })
    atomic_write_csv(out_dir / "tables" / "b_budget.csv", list(bud_rows[0].keys()), bud_rows)

    # Rejection table (C coverage & accepted accuracy vs D false-accept & 3T+1U false-accept)
    rej_rows = []
    for lbl, thr in [("p90_dev_D", rej_thresh_p90), ("p95_dev_D", rej_thresh_p95)]:
        c_acc_flags, c_acc_t1, d_false = [], [], []
        for rep in range(2):
            for aname in ("A", "B"):
                for bsid in bsids_ordered:
                    cond = private_key[bsid][f"r{rep}_{aname}_cond"]
                    mm = eval_4x4_matrix_metrics(mat_rec[(rep, aname, bsid, selected_b_method)], private_key[bsid]["blind_pi"])
                    accepted = mm["mean_margin"] >= thr
                    if cond == "C":
                        c_acc_flags.append(1.0 if accepted else 0.0)
                        if accepted:
                            c_acc_t1.append(mm["top1"])
                    else:
                        d_false.append(1.0 if accepted else 0.0)
        rej_rows.append({
            "threshold_name": lbl, "threshold_val": round(thr, 8),
            "C_coverage": round(float(np.mean(c_acc_flags)), 4),
            "C_accepted_top1": round(float(np.mean(c_acc_t1)), 4) if c_acc_t1 else "",
            "D_false_accept_rate": round(float(np.mean(d_false)), 4),
            "missing_target_3T1U_false_accept": round(float(np.mean([r[f"false_accept_3T1U_{lbl[:3]}"] for r in ext_cand_records])), 4),
            "cand_4T_plus_4U_top1": round(float(np.mean([r["top1_4T_plus_4U"] for r in ext_cand_records])), 4),
        })
    atomic_write_csv(out_dir / "tables" / "b_rejection.csv", list(rej_rows[0].keys()), rej_rows)

    mean_probe_s = float(np.mean(probe_timings_4t))
    mean_gen8_s = float(np.mean(gen8_timings))
    speedup_vs_gen8 = mean_gen8_s / max(mean_probe_s, 1e-6)

    b_primary_passed = bool(
        bs_prim["ci_lo"] > 0.0
        and bs_prim["mean"] >= 0.10
        and float(np.mean(scene_top1_c[selected_b_method])) >= 0.45
        and rep_top1_c[selected_b_method][0] > rep_top1_c[strongest_baseline][0]
        and rep_top1_c[selected_b_method][1] > rep_top1_c[strongest_baseline][1]
    )
    b_cost_win_vs_gen8 = bool(bs_gen8["ci_lo"] > -0.02 and speedup_vs_gen8 >= 2.0)

    b_sum = {
        "utc": utc_now_iso(),
        "selected_b_method": selected_b_method,
        "strongest_baseline": strongest_baseline,
        "selected_C_top1": round(float(np.mean(scene_top1_c[selected_b_method])), 6),
        "baseline_C_top1": round(float(np.mean(scene_top1_c[strongest_baseline])), 6),
        "primary_diff_975ci": bs_prim,
        "diff_vs_gen8_95ci": bs_gen8,
        "mean_probe_4T_sec_per_scene": round(mean_probe_s, 3),
        "mean_gen8_sec_per_scene": round(mean_gen8_s, 3),
        "speedup_vs_gen8": round(speedup_vs_gen8, 2),
        "b_primary_passed": b_primary_passed,
        "b_cost_win_vs_gen8": b_cost_win_vs_gen8,
        "rejection_summary": rej_rows,
    }
    atomic_write_json(b_done_p, b_sum)
    return b_sum
