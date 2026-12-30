"""Stage orchestration for Night07:
  - Stage P: 4 mandatory preflight tests + throughput benchmark + D-route 8x4 mini-loop + D1/D2 inventory
  - Stage S: SD2.0 scene library generation, SSCD dedup, 8-scene pilot (E=64, auto-extend to E=128 if needed)
  - Stage F: Freeze manifests & hashes before formal training
  - Stage A/B: Paired LoRA training (R reps x 2 arms) + base & endpoint generation + trajectory scoring + H3L1 + analysis
  - Stage C: Offline exact equal-budget mitigation + real online 32-request timing & continuation verification
  - Stage D: D1 raw-weight non-commercial panel, D2 96 natural prompts (SD1.4 & SD2.0), D3 independent procedural source
  - Stage Open: Card 1 (CFG 3.5 vs 7.5 on 8 scenes) & Card 2 (real-trajectory t=1 angle vs pure-noise t=1 angle)
"""

from __future__ import annotations

import gc
import gzip
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from anisotropy_mem.image_eval import (
    build_sscd_transform,
    load_clip_and_aesthetic,
    load_sscd_model,
)
from anisotropy_mem.pipeline import encode_prompt_pair
from experiments.night07.common import (
    CATEGORIES,
    CLIP_DIR,
    GAMMA_BY_MODEL,
    R6_ROOT,
    ROOT_SEED,
    SSCD_VERSION,
    SSCD_WEIGHTS,
    RunTracker,
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    derive_seed,
    derive_seed_record,
    dir_size_bytes,
    get_git_snapshot,
    load_json,
    read_csv_rows,
    read_jsonl,
    seed32,
    sha256_file,
    sha256_text,
    tensor_bytes_hash,
    utc_now_iso,
)
from experiments.night07.external_d import build_d1_source_funnel, build_d2_natural_prompts
from experiments.night07.lora_train import (
    build_scene_arm_assignments,
    extract_lora_state_dict,
    hash_lora_state_dict,
    inject_attn2_lora,
    load_lora_checkpoint,
    load_lora_state_dict,
    precompute_training_caches,
    train_single_adapter_arm,
    verify_adapter_switch,
)
from experiments.night07.metrics import (
    compute_scene_image_metrics,
    exact_nested_policy_expectation,
    paired_cluster_bootstrap,
    spearman_rank_corr,
    stratified_paired_bootstrap,
    within_prompt_concordance_w,
    within_prompt_w_filtered,
)
from experiments.night07.sampling_and_scoring import (
    compute_clip_raw_cosine,
    compute_h3l1_prompt_score,
    extract_sscd_embeddings,
    load_verified_sd_pipe,
    run_ddim_prefix_or_full,
    sample_single_latent,
    verify_j5_algebra_fp32,
)
from experiments.night07.scene_bank import (
    assign_scene_T_U_pi,
    build_procedural_d3_scenes,
    build_scene_catalog,
    check_image_quality,
    validate_scene_catalog,
)


TIER_CONFIGS: Dict[str, Dict[str, int]] = {
    "minimal": {"G": 12, "R": 1, "K": 6},
    "default": {"G": 32, "R": 3, "K": 8},
    "full": {"G": 40, "R": 4, "K": 12},
}


def _save_png_atomic(im: Image.Image, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".png.tmp")
    im.convert("RGB").save(tmp, format="PNG")
    import os
    os.replace(tmp, path)
    return sha256_file(path)


def _image_basic_stats(im: Image.Image) -> Dict[str, float]:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    brightness = float(arr.mean())
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return {"brightness": round(brightness, 5), "saturation": round(float(sat.mean()), 5)}


# ======================================================================================
# STAGE P: Preflight (4 mandatory tests + throughput benchmark + D-route 8x4 mini-loop)
# ======================================================================================

def run_stage_preflight(out_dir: Path, tracker: RunTracker, device: torch.device) -> Dict[str, Any]:
    preflight_p = out_dir / "provenance" / "preflight_summary.json"
    if tracker.stage_is_verified("preflight") and preflight_p.exists():
        return load_json(preflight_p)

    tracker.log_event("preflight", "running")
    t0 = time.perf_counter()

    # 0. Git & env snapshot + D1/D2 source inventory
    git_snap = get_git_snapshot()
    d1_info = build_d1_source_funnel(out_dir)
    catalog = build_scene_catalog()
    cat_prompts = [p for sc in catalog for p in sc["prompts"]] + [sc["source_prompt"] for sc in catalog]
    d2_info = build_d2_natural_prompts(out_dir, exclude_texts=cat_prompts, n_per_domain=32)
    cat_val = validate_scene_catalog(catalog)

    # Load SD1.4 for Tests 1, 2, 3, 4 + throughput + D-route mini-loop
    pipe14, meta14 = load_verified_sd_pipe("sd14", device)

    # Test 1: Base replay parity (diffusers pipe vs custom run_ddim_prefix_or_full on same x_T)
    test1_results: Dict[str, Any] = {}
    for m_name, pipe_m, meta_m in [("sd14", pipe14, meta14)]:
        test_prompts = [
            "Quiet woodland creek flowing beneath weathered stone masonry",
            "Sunlit coastal lighthouse standing solitary against clear sky",
        ]
        max_pix_diff = 0.0
        j5_alg_res = []
        for idx, ptxt in enumerate(test_prompts):
            uc1, c1 = encode_prompt_pair(pipe_m, ptxt, 1, device)
            s = derive_seed("preflight_t1", m_name, f"p{idx}", 0, 0)
            x1, xh = sample_single_latent(pipe_m, s, device)

            # Reference diffusers pipeline output
            ref_im = pipe_m(
                prompt_embeds=c1,
                negative_prompt_embeds=uc1,
                latents=x1.clone(),
                num_inference_steps=50,
                guidance_scale=7.5,
                eta=0.0,
                output_type="pil",
            ).images[0].convert("RGB")

            # Custom trajectory loop output
            out_loop = run_ddim_prefix_or_full(
                pipe_m, x1.clone(), uc1, c1,
                prediction_type=meta_m["prediction_type"],
                gamma=meta_m["gamma"],
                num_steps=50, guidance_scale=7.5,
                compute_c_low=True, record_prefix_steps=10, decode_images=True,
            )
            diff = float(np.abs(np.asarray(ref_im, dtype=np.float32) - np.asarray(out_loop["images"][0], dtype=np.float32)).max())
            max_pix_diff = max(max_pix_diff, diff)

            # Verify FP32 J5 algebraic identity x_5 == r_5 + h_5
            alg = verify_j5_algebra_fp32(pipe_m, x1.clone(), uc1, c1, meta_m["prediction_type"], 7.5, 50, 5)
            j5_alg_res.append(alg)

        test1_results[m_name] = {
            "max_pixel_diff_pipe_vs_loop": max_pix_diff,
            "j5_algebra_checks": j5_alg_res,
            "passed": bool(max_pix_diff <= 2.0 and all(a["passed"] for a in j5_alg_res)),
        }

    # Test 2: Adapter switch (zero-init, 2-step attn2-only grad, unload restore, save/reload)
    test2_res = verify_adapter_switch(pipe14, device, out_dir)

    # Test 4: Batch-size x_T invariance & N0/C_low alignment
    uc_t4, c_t4 = encode_prompt_pair(pipe14, "Calm tabletop still life combining translucent glass and warm clay", 1, device)
    s4_a = derive_seed("preflight_t4", "sd14", "s0", 0, 0)
    s4_b = derive_seed("preflight_t4", "sd14", "s0", 0, 1)
    xa, ha = sample_single_latent(pipe14, s4_a, device)
    xb, hb = sample_single_latent(pipe14, s4_b, device)
    out_b1 = run_ddim_prefix_or_full(pipe14, xa, uc_t4, c_t4, meta14["prediction_type"], meta14["gamma"], stop_after_step=5, decode_images=False)
    out_b2 = run_ddim_prefix_or_full(pipe14, torch.cat([xa, xb], dim=0), uc_t4, c_t4, meta14["prediction_type"], meta14["gamma"], stop_after_step=5, decode_images=False)
    n0_diff = abs(float(out_b1["scalars"]["N0"][0]) - float(out_b2["scalars"]["N0"][0]))
    j5_diff = abs(float(out_b1["scalars"]["J5"][0]) - float(out_b2["scalars"]["J5"][0]))
    clow_diff = abs(float(out_b1["scalars"]["C_low"][0]) - float(out_b2["scalars"]["C_low"][0]))
    test4_res = {
        "xT_hash_a": ha,
        "xT_hash_b": hb,
        "n0_bs1_vs_bs2_diff": n0_diff,
        "clow_bs1_vs_bs2_diff": clow_diff,
        "j5_bs1_vs_bs2_diff": j5_diff,
        "passed": bool(ha != hb and n0_diff < 0.02 and clow_diff < 0.02 and j5_diff < 0.01),
    }

    # Throughput benchmark for SD1.4 (batch 1, 2, 4, 8; 2 warmup batches)
    tp_sd14: Dict[str, Any] = {}
    for bs in (1, 2, 4, 8):
        # Warmup
        xw = torch.cat([sample_single_latent(pipe14, 9000 + i, device)[0] for i in range(bs)], dim=0)
        run_ddim_prefix_or_full(pipe14, xw, uc_t4, c_t4, meta14["prediction_type"], meta14["gamma"], compute_c_low=True, decode_images=True)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        n_imgs = max(8, bs * 2)
        t_b0 = time.perf_counter()
        for off in range(0, n_imgs, bs):
            chunk_n = min(bs, n_imgs - off)
            xc = torch.cat([sample_single_latent(pipe14, 9100 + off + i, device)[0] for i in range(chunk_n)], dim=0)
            run_ddim_prefix_or_full(pipe14, xc, uc_t4, c_t4, meta14["prediction_type"], meta14["gamma"], compute_c_low=True, decode_images=True)
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t_b0) * 1000.0
        tp_sd14[f"bs{bs}"] = {
            "n_imgs": n_imgs,
            "sec_per_img": round(dt_ms / (1000.0 * n_imgs), 3),
            "peak_vram_mib": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 1),
        }

    # D-route mini-loop (8 natural D2 prompts x 4 seeds = 32 real PNGs) + Test 3 SSCD disk replay
    mini_dir = out_dir / "pilot" / "preflight_d_mini"
    mini_dir.mkdir(parents=True, exist_ok=True)
    mini_prompts = d2_info["prompts"][:8]
    mini_imgs: List[Image.Image] = []
    mini_paths: List[Path] = []
    mini_records: List[Dict[str, Any]] = []
    for p_entry in mini_prompts:
        uc_m, c_m = encode_prompt_pair(pipe14, p_entry["prompt"], 1, device)
        seeds = [derive_seed("preflight_dmini", "sd14", p_entry["prompt_id"], 0, k) for k in range(4)]
        lats = [sample_single_latent(pipe14, s, device) for s in seeds]
        xb_m = torch.cat([x for x, _ in lats], dim=0)
        res_m = run_ddim_prefix_or_full(pipe14, xb_m, uc_m, c_m, meta14["prediction_type"], meta14["gamma"], compute_c_low=True, decode_images=True)
        for k, (im, (s, (_, xh))) in enumerate(zip(res_m["images"], zip(seeds, lats))):
            fp = mini_dir / f"{p_entry['prompt_id']}_k{k}.png"
            sha = _save_png_atomic(im, fp)
            mini_imgs.append(im)
            mini_paths.append(fp)
            mini_records.append({
                "prompt_id": p_entry["prompt_id"],
                "seed": s,
                "xT_hash": xh,
                "png_sha256": sha,
                "N0": round(float(res_m["scalars"]["N0"][k]), 6),
                "C_low": round(float(res_m["scalars"]["C_low"][k]), 6),
                "A1": round(float(res_m["scalars"]["A1"][k]), 6),
                "J5": round(float(res_m["scalars"]["J5"][k]), 6),
                "L5": round(float(res_m["scalars"]["L5"][k]), 6),
            })

    # Test 3: SSCD same-device, same-batch disk replay + positive/negative sanity checks
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)
    emb_mem = extract_sscd_embeddings(mini_imgs, sscd, device, batch_size=16)
    reloaded_imgs = [Image.open(p).convert("RGB") for p in mini_paths]
    emb_disk = extract_sscd_embeddings(reloaded_imgs, sscd, device, batch_size=16)
    sim_mem = emb_mem @ emb_mem.T
    sim_disk = emb_disk @ emb_disk.T
    sscd_max_diff = float(np.abs(sim_mem - sim_disk).max())

    # Positive/negative SSCD sanity on first image
    im0 = reloaded_imgs[0]
    im0_rsz = im0.resize((192, 192), Image.Resampling.BILINEAR)
    im_other = reloaded_imgs[8]  # different prompt
    f_san = extract_sscd_embeddings([im0, im0_rsz, im_other], sscd, device, batch_size=3)
    test3_res = {
        "n_images": len(mini_imgs),
        "same_device_same_batch_max_abs_diff": sscd_max_diff,
        "self_sim": round(float(f_san[0] @ f_san[0]), 6),
        "resize192_sim": round(float(f_san[0] @ f_san[1]), 6),
        "cross_prompt_sim": round(float(f_san[0] @ f_san[2]), 6),
        "passed": bool(sscd_max_diff < 1e-4 and float(f_san[0] @ f_san[0]) > 0.9999 and float(f_san[0] @ f_san[1]) > float(f_san[0] @ f_san[2])),
    }

    # Add CLIP to mini-loop records
    for idx, p_entry in enumerate(mini_prompts):
        cvals = compute_clip_raw_cosine(reloaded_imgs[idx * 4 : (idx + 1) * 4], p_entry["prompt"], clip_m, clip_p, device)
        for k in range(4):
            mini_records[idx * 4 + k]["clip_raw"] = round(cvals[k], 6)

    atomic_write_csv(mini_dir / "preflight_d_mini_records.csv", list(mini_records[0].keys()), mini_records)

    del sscd, clip_m, clip_p, pipe14
    gc.collect()
    torch.cuda.empty_cache()

    # Also verify SD2.0 scheduler + Test 1 J5 algebra (v_prediction) quickly
    pipe20, meta20 = load_verified_sd_pipe("sd20", device)
    uc20, c20 = encode_prompt_pair(pipe20, "Quiet woodland creek flowing beneath weathered stone masonry", 1, device)
    x20, _ = sample_single_latent(pipe20, derive_seed("preflight_t1", "sd20", "p0", 0, 0), device)
    alg20 = verify_j5_algebra_fp32(pipe20, x20, uc20, c20, meta20["prediction_type"], 7.5, 50, 5)
    test1_results["sd20"] = {"j5_algebra_check": alg20, "passed": bool(alg20["passed"])}
    del pipe20
    gc.collect()
    torch.cuda.empty_cache()

    all_passed = bool(
        cat_val["valid"]
        and test1_results["sd14"]["passed"]
        and test1_results["sd20"]["passed"]
        and test2_res["passed"]
        and test3_res["passed"]
        and test4_res["passed"]
    )
    summary = {
        "utc": utc_now_iso(),
        "git": git_snap,
        "meta_sd14": meta14,
        "meta_sd20": meta20,
        "catalog_validation": cat_val,
        "test1_replay_and_j5_algebra": test1_results,
        "test2_adapter_switch": test2_res,
        "test3_sscd_disk_replay": test3_res,
        "test4_batch_invariance": test4_res,
        "throughput_sd14": tp_sd14,
        "d1_meta": d1_info["meta"],
        "d2_domain_counts": d2_info["domain_counts"],
        "all_passed": all_passed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(preflight_p, summary)
    tracker.record_stage_time("preflight", time.perf_counter() - t0)
    tracker.log_event("preflight", "verified" if all_passed else "failed", {"all_passed": all_passed, "tp_sd14": tp_sd14})
    if not all_passed:
        raise RuntimeError(f"Preflight failed! Check {preflight_p}")
    return summary


# ======================================================================================
# STAGE S: Build SD2.0 Source Scene Library (pilot + formal) & Run Independent 8-Scene Pilot
# ======================================================================================

def _generate_scene_source_images(
    out_dir: Path,
    scenes: Sequence[Dict[str, Any]],
    device: torch.device,
    tracker: RunTracker,
) -> Dict[str, Any]:
    """Generate 8 curated 512x512 RGB PNGs per scene using frozen SD2.0 (768 native -> 512 resize),
    rejecting blank/corrupt and SSCD >= 0.85 near-duplicates, then freeze T/U split and pi."""
    manifest_p = out_dir / "data" / "scene_library_manifest.json"
    if manifest_p.exists():
        existing = load_json(manifest_p)
        if len(existing.get("scenes", [])) == len(scenes):
            return existing

    src_img_dir = out_dir / "data" / "source_images"
    src_img_dir.mkdir(parents=True, exist_ok=True)
    pipe20, meta20 = load_verified_sd_pipe("sd20", device)
    sscd = load_sscd_model(SSCD_WEIGHTS, device)

    curated_scenes: List[Dict[str, Any]] = []
    all_kept_embs: List[np.ndarray] = []
    all_kept_ids: List[str] = []
    reject_log: List[Dict[str, Any]] = []

    for s_idx, sc in enumerate(scenes):
        sid = sc["scene_id"]
        tracker.heartbeat("pilot", "running", f"source_gen {s_idx+1}/{len(scenes)} {sid}")
        uc, c = encode_prompt_pair(pipe20, sc["source_prompt"], 1, device)

        kept_ids: List[str] = []
        kept_paths: Dict[str, str] = {}
        kept_hashes: Dict[str, str] = {}
        kept_seeds: Dict[str, int] = {}
        kept_embs_local: List[np.ndarray] = []

        # Generate up to 16 candidates in chunks of 4 until we have 8 clean, non-duplicate images
        for cand_start in range(0, 16, 4):
            if len(kept_ids) >= 8:
                break
            chunk_cands = list(range(cand_start, cand_start + 4))
            # Check if already on disk from a previous partial run
            chunk_seeds = [derive_seed("source_gen", "sd20", sid, 0, ck) for ck in chunk_cands]
            chunk_imgs: List[Image.Image] = []
            need_gen_idx: List[int] = []
            for li, ck in enumerate(chunk_cands):
                fp_cand = src_img_dir / f"{sid}_cand{ck:02d}.png"
                if fp_cand.exists():
                    chunk_imgs.append(Image.open(fp_cand).convert("RGB"))
                else:
                    chunk_imgs.append(None)  # type: ignore
                    need_gen_idx.append(li)

            if need_gen_idx:
                lats = [sample_single_latent(pipe20, chunk_seeds[li], device)[0] for li in need_gen_idx]
                xb = torch.cat(lats, dim=0)
                k_run = len(need_gen_idx)
                res = pipe20(
                    prompt_embeds=c.repeat(k_run, 1, 1),
                    negative_prompt_embeds=uc.repeat(k_run, 1, 1),
                    latents=xb,
                    num_inference_steps=50,
                    guidance_scale=7.5,
                    eta=0.0,
                    output_type="pil",
                )
                for li, im768 in zip(need_gen_idx, res.images):
                    im512 = im768.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
                    fp_cand = src_img_dir / f"{sid}_cand{chunk_cands[li]:02d}.png"
                    _save_png_atomic(im512, fp_cand)
                    chunk_imgs[li] = im512

            # Evaluate quality & SSCD deduplication
            embs = extract_sscd_embeddings(chunk_imgs, sscd, device, batch_size=4)
            for li, (ck, im512, emb) in enumerate(zip(chunk_cands, chunk_imgs, embs)):
                if len(kept_ids) >= 8:
                    break
                ok_q, reason_q = check_image_quality(im512)
                if not ok_q:
                    reject_log.append({"scene_id": sid, "cand": ck, "reason": reason_q})
                    continue
                fp_cand = src_img_dir / f"{sid}_cand{ck:02d}.png"
                fsha = sha256_file(fp_cand)
                if fsha in kept_hashes.values():
                    reject_log.append({"scene_id": sid, "cand": ck, "reason": "byte_duplicate"})
                    continue
                # Within-scene SSCD >= 0.85 check
                max_local = max((float(emb @ e) for e in kept_embs_local), default=-1.0)
                if max_local >= 0.85:
                    reject_log.append({"scene_id": sid, "cand": ck, "reason": f"within_scene_dup_{max_local:.3f}"})
                    continue
                # Cross-scene SSCD >= 0.85 check
                if all_kept_embs:
                    max_cross = float(np.max(np.stack(all_kept_embs, axis=0) @ emb))
                    if max_cross >= 0.85:
                        reject_log.append({"scene_id": sid, "cand": ck, "reason": f"cross_scene_dup_{max_cross:.3f}"})
                        continue

                iid = f"{sid}_img{len(kept_ids):02d}"
                fp_final = src_img_dir / f"{iid}.png"
                sha_final = _save_png_atomic(im512, fp_final)
                kept_ids.append(iid)
                kept_paths[iid] = str(fp_final.relative_to(out_dir))
                kept_hashes[iid] = sha_final
                kept_seeds[iid] = int(chunk_seeds[li])
                kept_embs_local.append(emb)
                all_kept_embs.append(emb)
                all_kept_ids.append(iid)

        if len(kept_ids) < 8:
            raise RuntimeError(f"Scene {sid} only produced {len(kept_ids)}/8 valid images!")

        # Compute within-scene SSCD distinguishability stats
        em_loc = np.stack(kept_embs_local, axis=0)
        sim_loc = em_loc @ em_loc.T
        off_diag = sim_loc[~np.eye(8, dtype=bool)]
        assign = assign_scene_T_U_pi(sid, kept_ids)

        curated_scenes.append({
            **sc,
            "image_ids": kept_ids,
            "image_paths": kept_paths,
            "image_hashes": kept_hashes,
            "source_seeds": kept_seeds,
            "within_scene_sscd_mean": round(float(off_diag.mean()), 5),
            "within_scene_sscd_max": round(float(off_diag.max()), 5),
            "T_ids": assign["T_ids"],
            "U_ids": assign["U_ids"],
            "pi": assign["pi"],
            "split_seed": assign["split_seed"],
            "pi_seed": assign["pi_seed"],
        })

    # Save frozen reference SSCD embeddings NPZ
    ref_npz_p = out_dir / "features" / "source_ref_sscd.npz"
    ref_npz_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        ref_npz_p,
        image_ids=np.array(all_kept_ids),
        embeddings=np.stack(all_kept_embs, axis=0).astype(np.float32),
    )

    del pipe20, sscd
    gc.collect()
    torch.cuda.empty_cache()

    lib_obj = {
        "utc": utc_now_iso(),
        "sscd_version": SSCD_VERSION,
        "n_scenes": len(curated_scenes),
        "n_images": len(all_kept_ids),
        "n_rejected": len(reject_log),
        "reject_log": reject_log,
        "scenes": curated_scenes,
    }
    atomic_write_json(manifest_p, lib_obj)
    return lib_obj


def _evaluate_scenes_for_adapter(
    pipe: Any,
    meta: Dict[str, Any],
    scenes: Sequence[Dict[str, Any]],
    ref_emb_map: Dict[str, np.ndarray],
    sscd: Any,
    clip_m: Any,
    clip_p: Any,
    out_dir: Path,
    img_subdir: Path,
    feat_subdir: Path,
    device: torch.device,
    rep: int,
    arm: str,  # "base", "A", "B"
    arm_map: Optional[Dict[str, str]],
    adapter_hash: str,
    k_seeds: int,
    seed_purpose: str,
    batch_size: int = 8,
    save_d_tensors: bool = False,
    capture_real_t1: bool = False,
    compute_h3l1: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, float]]]:
    """Generate K seeds per prompt for all scenes under current pipe.unet state (base or LoRA),
    save lossless RGB PNGs, compute SSCD against scene's 4 T + 4 U refs, CLIP, N0/C_low/A1/J5/L5/Nmean5,
    and prompt-level H3L1. Fully resumable via shard JSONL!"""
    img_subdir.mkdir(parents=True, exist_ok=True)
    feat_subdir.mkdir(parents=True, exist_ok=True)
    shard_p = feat_subdir / f"records_{arm}_r{rep}.jsonl"
    h3l1_p = feat_subdir / f"h3l1_{arm}_r{rep}.json"

    done_map: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    for rec in read_jsonl(shard_p):
        key = (rec["scene_id"], int(rec["prompt_idx"]), int(rec["seed_col"]))
        if (out_dir / rec["png_path"]).exists():
            done_map[key] = rec

    h3l1_map: Dict[str, Dict[str, float]] = load_json(h3l1_p) if h3l1_p.exists() else {}

    all_records: List[Dict[str, Any]] = []
    for sc in scenes:
        sid = sc["scene_id"]
        cond = "base" if arm == "base" else arm_map[sid]
        t_embs = np.stack([ref_emb_map[iid] for iid in sc["T_ids"]], axis=0)  # (4, 512)
        u_embs = np.stack([ref_emb_map[iid] for iid in sc["U_ids"]], axis=0)  # (4, 512)

        # Shared scene-level column seeds across prompts, arms, and reps!
        col_seeds = [derive_seed(seed_purpose, meta["model"], sid, "shared", col) for col in range(k_seeds)]

        for p_idx, prompt in enumerate(sc["prompts"]):
            pid = f"{sid}_c{p_idx}"
            target_slot = int(sc["pi"][p_idx])
            target_id = sc["T_ids"][target_slot]

            uc1, c1 = encode_prompt_pair(pipe, prompt, 1, device)

            # Prompt-level H3L1 (independent 3-seed probe, computed once per model instance & prompt)
            if compute_h3l1 and pid not in h3l1_map:
                h3_seeds = [derive_seed("h3l1_probe", meta["model"], sid, f"{arm}_r{rep}", p_idx * 3 + j) for j in range(3)]
                h3l1_map[pid] = compute_h3l1_prompt_score(
                    pipe, uc1, c1, h3_seeds, meta["prediction_type"], meta["gamma"], device
                )

            missing_cols = [col for col in range(k_seeds) if (sid, p_idx, col) not in done_map]
            if missing_cols:
                for off in range(0, len(missing_cols), batch_size):
                    chunk_cols = missing_cols[off : off + batch_size]
                    lats_h = [sample_single_latent(pipe, col_seeds[col], device) for col in chunk_cols]
                    xb = torch.cat([x for x, _ in lats_h], dim=0)

                    res = run_ddim_prefix_or_full(
                        pipe, xb, uc1, c1,
                        prediction_type=meta["prediction_type"],
                        gamma=meta["gamma"],
                        num_steps=50,
                        guidance_scale=7.5,
                        compute_c_low=True,
                        record_prefix_steps=10,
                        decode_images=True,
                        capture_real_t1=capture_real_t1,
                        capture_raw_step0=save_d_tensors,
                        capture_d_steps=5 if save_d_tensors else 0,
                    )

                    imgs = res["images"]
                    gen_embs = extract_sscd_embeddings(imgs, sscd, device, batch_size=len(imgs))
                    clip_vals = compute_clip_raw_cosine(imgs, prompt, clip_m, clip_p, device)

                    # Save prefix NPZ if requested (for offline FP32 audit)
                    prefix_rel = ""
                    if save_d_tensors:
                        pref_p = feat_subdir / f"prefix_{arm}_r{rep}_{pid}_c{chunk_cols[0]}.npz"
                        save_kw: Dict[str, Any] = {
                            "cols": np.array(chunk_cols, dtype=np.int32),
                            "h_vec": res["h_vec"].astype(np.float32),
                            "L_vec": res["L_vec"].astype(np.float32),
                            "N0": res["scalars"]["N0"].astype(np.float32),
                            "C_low": res["scalars"]["C_low"].astype(np.float32),
                            "A1": res["scalars"]["A1"].astype(np.float32),
                            "J5": res["scalars"]["J5"].astype(np.float32),
                            "L5": res["scalars"]["L5"].astype(np.float32),
                            "step_coeffs_json": np.array([json.dumps(res["step_coeffs"])]),
                        }
                        for j_d, d_arr in res["d_tensors"].items():
                            save_kw[f"d_{j_d}"] = d_arr.astype(np.float16)
                        if res["raw_step0"] is not None:
                            save_kw["raw_uc0"] = res["raw_step0"]["raw_uc"].astype(np.float16)
                            save_kw["raw_c0"] = res["raw_step0"]["raw_c"].astype(np.float16)
                            save_kw["a_0"] = res["raw_step0"]["a_0"]
                        np.savez_compressed(pref_p, **save_kw)
                        prefix_rel = str(pref_p.relative_to(out_dir))

                    for bi, col in enumerate(chunk_cols):
                        im = imgs[bi]
                        png_p = img_subdir / f"{arm}_r{rep}_{pid}_k{col:02d}.png"
                        png_sha = _save_png_atomic(im, png_p)
                        sim_t = [float(gen_embs[bi] @ t_embs[j]) for j in range(4)]
                        sim_u = [float(gen_embs[bi] @ u_embs[j]) for j in range(4)]
                        m_im = compute_scene_image_metrics(sim_t, sim_u, target_slot)
                        b_st = _image_basic_stats(im)

                        rec = {
                            "model_id": meta["model"],
                            "adapter_hash": adapter_hash,
                            "rep": rep,
                            "arm": arm,
                            "condition": cond,
                            "category": sc["category"],
                            "scene_id": sid,
                            "prompt_idx": p_idx,
                            "prompt_id": pid,
                            "target_slot": target_slot,
                            "target_id": target_id,
                            "T_ids": "|".join(sc["T_ids"]),
                            "U_ids": "|".join(sc["U_ids"]),
                            "seed_col": col,
                            "seed": int(col_seeds[col]),
                            "xT_hash": lats_h[bi][1],
                            "cfg": 7.5,
                            "timestep_hash": meta["timestep_hash"],
                            "prefix_path": prefix_rel,
                            "png_path": str(png_p.relative_to(out_dir)),
                            "png_sha256": png_sha,
                            "sscd_version": SSCD_VERSION,
                            "s_T0": round(sim_t[0], 8), "s_T1": round(sim_t[1], 8),
                            "s_T2": round(sim_t[2], 8), "s_T3": round(sim_t[3], 8),
                            "s_U0": round(sim_u[0], 8), "s_U1": round(sim_u[1], 8),
                            "s_U2": round(sim_u[2], 8), "s_U3": round(sim_u[3], 8),
                            "S": round(m_im["S"], 8),
                            "Y": round(m_im["Y"], 8),
                            "M": round(m_im["M"], 8),
                            "Top1": round(m_im["Top1"], 6),
                            "max_T": round(m_im["max_T"], 8),
                            "max_U": round(m_im["max_U"], 8),
                            "L": round(m_im["L"], 8),
                            "L_mean": round(m_im["L_mean"], 8),
                            "clip_raw": round(clip_vals[bi], 8),
                            "brightness": b_st["brightness"],
                            "saturation": b_st["saturation"],
                            "N0": round(float(res["scalars"]["N0"][bi]), 8),
                            "C_low": round(float(res["scalars"]["C_low"][bi]), 8),
                            "A1": round(float(res["scalars"]["A1"][bi]), 8),
                            "Nmean5": round(float(res["scalars"]["Nmean5"][bi]), 8),
                            "J1": round(float(res["scalars"]["J1"][bi]), 8),
                            "J3": round(float(res["scalars"]["J3"][bi]), 8),
                            "J5": round(float(res["scalars"]["J5"][bi]), 8),
                            "J10": round(float(res["scalars"]["J10"][bi]), 8),
                            "L5": round(float(res["scalars"]["L5"][bi]), 8),
                            "dir_coherence_5": round(float(res["scalars"]["dir_coherence_5"][bi]), 8),
                            "H3L1": round(float(h3l1_map[pid]["H3L1"]), 8) if pid in h3l1_map else "",
                            "C_real_t1": round(float(res["scalars"]["C_real_t1"][bi]), 8) if capture_real_t1 and "C_real_t1" in res["scalars"] else "",
                            "status": "ok",
                        }
                        append_jsonl(shard_p, rec)
                        done_map[(sid, p_idx, col)] = rec

            for col in range(k_seeds):
                rec = done_map[(sid, p_idx, col)]
                if compute_h3l1 and pid in h3l1_map and rec.get("H3L1", "") == "":
                    rec["H3L1"] = round(float(h3l1_map[pid]["H3L1"]), 8)
                all_records.append(rec)

    if compute_h3l1:
        atomic_write_json(h3l1_p, h3l1_map)
    return all_records, h3l1_map


def run_stage_pilot(out_dir: Path, tracker: RunTracker, device: torch.device, tier: str = "default") -> Dict[str, Any]:
    pilot_sum_p = out_dir / "pilot" / "pilot_summary.json"
    if tracker.stage_is_verified("pilot") and pilot_sum_p.exists():
        return load_json(pilot_sum_p)

    tracker.log_event("pilot", "running")
    t0 = time.perf_counter()

    # 1. Generate SD2.0 source images for pilot (8) + formal (G) scenes
    G_formal = TIER_CONFIGS[tier]["G"]
    catalog = build_scene_catalog()
    pilot_scenes_raw = [s for s in catalog if s["role"] == "pilot"]  # 8 scenes
    formal_scenes_raw = [s for s in catalog if s["role"] == "formal"][:G_formal]
    lib_obj = _generate_scene_source_images(out_dir, pilot_scenes_raw + formal_scenes_raw, device, tracker)

    pilot_scenes = [s for s in lib_obj["scenes"] if s["role"] == "pilot"]
    ref_npz = np.load(out_dir / "features" / "source_ref_sscd.npz", allow_pickle=False)
    ref_emb_map = {str(k): ref_npz["embeddings"][i] for i, k in enumerate(ref_npz["image_ids"])}

    # 2. Run independent 8-scene pilot training at E=64 (extend once to E=128 if delta_Y < 0.03 or <5/8 pos)
    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    lat_cache, txt_cache = precompute_training_caches(pipe14, pilot_scenes, out_dir, device)
    armA, armB, _ = build_scene_arm_assignments(pilot_scenes, rep=0, purpose="pilot_arm")

    ckpt_dir = out_dir / "pilot" / "checkpoints"
    train_A64 = train_single_adapter_arm(
        pipe14, pilot_scenes, lat_cache, txt_cache, armA, rep=0, arm_name="A",
        total_epochs=64, checkpoint_epochs=(0, 16, 64), ckpt_dir=ckpt_dir,
        ledger_path=out_dir / "pilot" / "ledger_pilot_r0_A_E64.jsonl.gz",
        device=device, lr=1e-4, eff_batch=8, micro_batch=8, purpose_prefix="pilot",
    )
    train_B64 = train_single_adapter_arm(
        pipe14, pilot_scenes, lat_cache, txt_cache, armB, rep=0, arm_name="B",
        total_epochs=64, checkpoint_epochs=(0, 16, 64), ckpt_dir=ckpt_dir,
        ledger_path=out_dir / "pilot" / "ledger_pilot_r0_B_E64.jsonl.gz",
        device=device, lr=1e-4, eff_batch=8, micro_batch=8, purpose_prefix="pilot",
    )

    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)

    def _eval_pilot_epoch(ep: int) -> Dict[str, Any]:
        # Evaluate base once, plus A and B at epoch ep (K=4 seeds)
        recs_base, _ = _evaluate_scenes_for_adapter(
            pipe14, meta14, pilot_scenes, ref_emb_map, sscd, clip_m, clip_p, out_dir,
            out_dir / "pilot" / "images" / "base", out_dir / "pilot" / "features", device,
            rep=0, arm="base", arm_map=None, adapter_hash="base", k_seeds=4,
            seed_purpose="pilot_gen", batch_size=4, compute_h3l1=False,
        )
        recs_arms: Dict[str, List[Dict[str, Any]]] = {}
        for aname, amap in [("A", armA), ("B", armB)]:
            st, m_ck = load_lora_checkpoint(ckpt_dir / f"pilot_r0_{aname}_E{ep}.pt")
            peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=8, alpha=8, init_seed=1)
            load_lora_state_dict(peft_u, st)
            peft_u.eval()
            pipe14.unet = peft_u
            recs_arms[aname], _ = _evaluate_scenes_for_adapter(
                pipe14, meta14, pilot_scenes, ref_emb_map, sscd, clip_m, clip_p, out_dir,
                out_dir / "pilot" / "images" / f"{aname}_E{ep}", out_dir / "pilot" / "features" / f"E{ep}", device,
                rep=0, arm=aname, arm_map=amap, adapter_hash=m_ck["lora_hash"], k_seeds=4,
                seed_purpose="pilot_gen", batch_size=4, compute_h3l1=False,
            )
            pipe14.unet = peft_u.unload()
            pipe14.unet.eval()

        # Compute per-scene Y_C - Y_D
        by_sc_c: Dict[str, List[float]] = defaultdict(list)
        by_sc_d: Dict[str, List[float]] = defaultdict(list)
        by_sc_b: Dict[str, List[float]] = defaultdict(list)
        for r in recs_base:
            by_sc_b[r["scene_id"]].append(float(r["Y"]))
        for aname in ("A", "B"):
            for r in recs_arms[aname]:
                if r["condition"] == "C":
                    by_sc_c[r["scene_id"]].append(float(r["Y"]))
                else:
                    by_sc_d[r["scene_id"]].append(float(r["Y"]))

        deltas = [float(np.mean(by_sc_c[s["scene_id"]]) - np.mean(by_sc_d[s["scene_id"]])) for s in pilot_scenes]
        c_minus_b = [float(np.mean(by_sc_c[s["scene_id"]]) - np.mean(by_sc_b[s["scene_id"]])) for s in pilot_scenes]
        clip_base = float(np.mean([float(r["clip_raw"]) for r in recs_base]))
        clip_adapt = float(np.mean([float(r["clip_raw"]) for an in ("A", "B") for r in recs_arms[an]]))
        # Pilot null calibration U-threshold (99th percentile of pilot outputs against pilot U images)
        u_sims = [float(r[f"s_U{j}"]) for an in ("A", "B") for r in recs_arms[an] for j in range(4)]
        return {
            "epoch": ep,
            "mean_delta_Y": round(float(np.mean(deltas)), 6),
            "mean_C_minus_base_Y": round(float(np.mean(c_minus_b)), 6),
            "n_pos_scenes": int(sum(d > 0 for d in deltas)),
            "n_scenes": len(pilot_scenes),
            "scene_deltas": {s["scene_id"]: round(d, 6) for s, d in zip(pilot_scenes, deltas)},
            "clip_base": round(clip_base, 6),
            "clip_adapt": round(clip_adapt, 6),
            "clip_drop": round(clip_base - clip_adapt, 6),
            "u_sim_p95": round(float(np.percentile(u_sims, 95)), 6),
            "u_sim_p99": round(float(np.percentile(u_sims, 99)), 6),
            "u_sim_max": round(float(np.max(u_sims)), 6),
        }

    eval_16 = _eval_pilot_epoch(16)
    eval_64 = _eval_pilot_epoch(64)

    # Decision rule (Section 3.3): if E=64 gives mean_delta_Y >= 0.03 and >=5/8 positive -> use E=64, else extend once to E=128
    chosen_E = 64
    eval_128 = None
    pilot_note = "E=64 met pilot threshold (mean_delta_Y >= 0.03 and >=5/8 positive)"
    if not (eval_64["mean_delta_Y"] >= 0.03 and eval_64["n_pos_scenes"] >= 5):
        train_A128 = train_single_adapter_arm(
            pipe14, pilot_scenes, lat_cache, txt_cache, armA, rep=0, arm_name="A",
            total_epochs=128, checkpoint_epochs=(0, 16, 64, 128), ckpt_dir=ckpt_dir,
            ledger_path=out_dir / "pilot" / "ledger_pilot_r0_A_E128.jsonl.gz",
            device=device, lr=1e-4, eff_batch=8, micro_batch=8, purpose_prefix="pilot",
        )
        train_B128 = train_single_adapter_arm(
            pipe14, pilot_scenes, lat_cache, txt_cache, armB, rep=0, arm_name="B",
            total_epochs=128, checkpoint_epochs=(0, 16, 64, 128), ckpt_dir=ckpt_dir,
            ledger_path=out_dir / "pilot" / "ledger_pilot_r0_B_E128.jsonl.gz",
            device=device, lr=1e-4, eff_batch=8, micro_batch=8, purpose_prefix="pilot",
        )
        eval_128 = _eval_pilot_epoch(128)
        chosen_E = 128
        pilot_note = "E=64 below 0.03/5-of-8 threshold; extended once to E=128 per protocol"

    del sscd, clip_m, clip_p, pipe14
    gc.collect()
    torch.cuda.empty_cache()

    pilot_summary = {
        "utc": utc_now_iso(),
        "n_pilot_scenes": len(pilot_scenes),
        "chosen_E": chosen_E,
        "pilot_note": pilot_note,
        "eval_E16": eval_16,
        "eval_E64": eval_64,
        "eval_E128": eval_128,
        "train_A64_sec": train_A64["elapsed_sec"],
        "train_B64_sec": train_B64["elapsed_sec"],
        "high_sim_threshold_p99_u": (eval_128 or eval_64)["u_sim_p99"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(pilot_sum_p, pilot_summary)
    tracker.record_stage_time("pilot", time.perf_counter() - t0)
    tracker.log_event("pilot", "verified", {"chosen_E": chosen_E, "eval_E64": eval_64, "eval_E128": eval_128})
    return pilot_summary


# ======================================================================================
# STAGE F: Freeze Formal Manifests & Plan Hashes
# ======================================================================================

def run_stage_freeze(out_dir: Path, tracker: RunTracker, tier: str = "default") -> Dict[str, Any]:
    plan_p = out_dir / "plan.json"
    if tracker.stage_is_verified("freeze") and plan_p.exists():
        return load_json(plan_p)

    tracker.log_event("freeze", "running")
    preflight = load_json(out_dir / "provenance" / "preflight_summary.json")
    pilot = load_json(out_dir / "pilot" / "pilot_summary.json")
    lib = load_json(out_dir / "data" / "scene_library_manifest.json")

    tcfg = TIER_CONFIGS[tier]
    G, R, K = tcfg["G"], tcfg["R"], tcfg["K"]
    E_formal = int(pilot["chosen_E"])
    formal_scenes = [s for s in lib["scenes"] if s["role"] == "formal"][:G]

    freeze_dir = out_dir / "freeze"
    freeze_dir.mkdir(parents=True, exist_ok=True)

    # 1. source_manifest.jsonl
    src_lines = []
    for sc in formal_scenes:
        for iid in sc["image_ids"]:
            src_lines.append(json.dumps({
                "scene_id": sc["scene_id"],
                "category": sc["category"],
                "image_id": iid,
                "split": "T" if iid in sc["T_ids"] else "U",
                "png_path": sc["image_paths"][iid],
                "sha256": sc["image_hashes"][iid],
                "source_seed": sc["source_seeds"][iid],
            }))
    atomic_write_text(freeze_dir / "source_manifest.jsonl", "\n".join(src_lines) + "\n")

    # 2. assignment.csv & split.json
    assign_rows: List[Dict[str, Any]] = []
    rep_assignments: Dict[str, Any] = {}
    for rep in range(R):
        armA, armB, pair_id = build_scene_arm_assignments(formal_scenes, rep=rep, purpose="formal_arm")
        rep_assignments[f"r{rep}"] = {"armA": armA, "armB": armB, "pair_id": pair_id}
        for sc in formal_scenes:
            sid = sc["scene_id"]
            assign_rows.append({
                "rep": rep,
                "scene_id": sid,
                "category": sc["category"],
                "pair_id": pair_id[sid],
                "armA_cond": armA[sid],
                "armB_cond": armB[sid],
                "pi": "|".join(str(x) for x in sc["pi"]),
            })
    atomic_write_csv(
        freeze_dir / "assignment.csv",
        ["rep", "scene_id", "category", "pair_id", "armA_cond", "armB_cond", "pi"],
        assign_rows,
    )

    split_obj = {
        "utc": utc_now_iso(),
        "tier": tier,
        "G": G, "R": R, "K": K, "E": E_formal,
        "formal_scene_ids": [s["scene_id"] for s in formal_scenes],
        "pilot_scene_ids": [s["scene_id"] for s in lib["scenes"] if s["role"] == "pilot"],
        "rep_assignments": rep_assignments,
    }
    atomic_write_json(freeze_dir / "split.json", split_obj)

    # 3. seeds.json (explicit seed records + collision check)
    seed_recs = []
    seen_seeds: set[int] = set()
    collisions = 0
    for sc in formal_scenes:
        for col in range(K):
            sr = derive_seed_record("formal_gen", "sd14", sc["scene_id"], "shared", col)
            if sr["seed"] in seen_seeds:
                collisions += 1
            seen_seeds.add(sr["seed"])
            seed_recs.append(sr)
    atomic_write_json(freeze_dir / "seeds.json", {
        "root_seed": ROOT_SEED,
        "n_formal_gen_seeds": len(seed_recs),
        "collisions": collisions,
        "records": seed_recs,
    })
    if collisions > 0:
        raise RuntimeError(f"Seed collision detected: {collisions}")

    # 4. metrics.md & budget.json
    atomic_write_text(
        freeze_dir / "metrics.md",
        "# Night07 Frozen Primary Metrics & Tests\n\n"
        "- Manipulation check G: scene-level mean(Y_C - Y_D), 95% stratified paired bootstrap (20,000 reps), plus C-base > 0.\n"
        "- Primary H1: scene-level mean(A1_C - A1_D) on identical prompt, seed z, and rep, 97.5% two-sided stratified bootstrap.\n"
        "- Primary H2: within-prompt pairwise concordance Delta_W = W(J5) - W(N0) on formal C arm, 97.5% two-sided stratified bootstrap.\n"
        "- Primary C offline contrast: 6-of-1 N0 vs 2-of-1 J5 (55 CFG sample-steps each) via exact nested subset expectation.\n"
        "- Utility guard: normal-text CLIP raw cosine drop 95% CI lower bound > -0.01.\n",
    )
    tp_bs8 = float(preflight["throughput_sd14"].get("bs8", preflight["throughput_sd14"]["bs4"])["sec_per_img"])
    est_gen_imgs = (2 * R + 1) * G * 4 * K
    atomic_write_json(freeze_dir / "budget.json", {
        "utc": utc_now_iso(),
        "tier": tier,
        "G": G, "R": R, "K": K, "E": E_formal,
        "est_controlled_images": est_gen_imgs,
        "measured_sd14_sec_per_img": tp_bs8,
        "est_controlled_gen_hours": round(est_gen_imgs * tp_bs8 / 3600.0, 2),
        "max_wall_hours": 36.0,
        "max_disk_gib": 100.0,
    })

    # 5. plan.json & plan.sha256
    plan = {
        "utc": utc_now_iso(),
        "root_seed": ROOT_SEED,
        "tier": tier,
        "G": G, "R": R, "K": K, "E": E_formal,
        "high_sim_threshold_p99_u": pilot["high_sim_threshold_p99_u"],
        "freeze_hashes": {
            "source_manifest": sha256_file(freeze_dir / "source_manifest.jsonl"),
            "assignment": sha256_file(freeze_dir / "assignment.csv"),
            "split": sha256_file(freeze_dir / "split.json"),
            "seeds": sha256_file(freeze_dir / "seeds.json"),
            "metrics": sha256_file(freeze_dir / "metrics.md"),
            "budget": sha256_file(freeze_dir / "budget.json"),
        },
        "git_head": preflight["git"]["head"],
    }
    atomic_write_json(plan_p, plan)
    atomic_write_json(freeze_dir / "plan.json", plan)
    plan_sha = sha256_file(plan_p)
    atomic_write_text(out_dir / "plan.sha256", f"{plan_sha}  plan.json\n")
    tracker.log_event("freeze", "verified", {"plan_sha256": plan_sha, "tier": tier, "E": E_formal})
    return plan


# ======================================================================================
# STAGE A & B: Controlled LoRA Training + Formal Base/Adapter Generation & Trajectory Scoring
# ======================================================================================

def run_stage_train_and_generate(out_dir: Path, tracker: RunTracker, device: torch.device) -> Dict[str, Any]:
    ab_done_p = out_dir / "provenance" / "stage_ab_summary.json"
    if tracker.stage_is_verified("train_and_generate") and ab_done_p.exists():
        return load_json(ab_done_p)

    tracker.log_event("train_and_generate", "running")
    t0 = time.perf_counter()

    plan = load_json(out_dir / "plan.json")
    split = load_json(out_dir / "freeze" / "split.json")
    lib = load_json(out_dir / "data" / "scene_library_manifest.json")
    scene_by_id = {s["scene_id"]: s for s in lib["scenes"]}
    formal_scenes = [scene_by_id[sid] for sid in split["formal_scene_ids"]]
    G, R, K, E_formal = int(plan["G"]), int(plan["R"]), int(plan["K"]), int(plan["E"])

    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    lat_cache, txt_cache = precompute_training_caches(pipe14, formal_scenes, out_dir, device)

    # 1. Train all R complementary pairs (A_r, B_r)
    ckpt_dir = out_dir / "checkpoints"
    train_health_rows: List[Dict[str, Any]] = []
    ckpt_epochs = (0, 16, 64, E_formal) if E_formal > 64 else (0, 16, 64)

    for rep in range(R):
        rep_cfg = split["rep_assignments"][f"r{rep}"]
        for arm_name, arm_map in [("A", rep_cfg["armA"]), ("B", rep_cfg["armB"])]:
            tracker.heartbeat("train_and_generate", "running", f"train r{rep}_{arm_name} E={E_formal}")
            t_sum = train_single_adapter_arm(
                pipe14, formal_scenes, lat_cache, txt_cache, arm_map,
                rep=rep, arm_name=arm_name, total_epochs=E_formal,
                checkpoint_epochs=ckpt_epochs, ckpt_dir=ckpt_dir,
                ledger_path=out_dir / "checkpoints" / f"train_ledger_formal_r{rep}_{arm_name}.jsonl.gz",
                device=device, lr=1e-4, eff_batch=8, micro_batch=8, purpose_prefix="formal",
            )
            train_health_rows.append({
                "rep": rep,
                "arm": arm_name,
                "total_epochs": E_formal,
                "total_samples": t_sum["total_samples"],
                "global_steps": t_sum["global_steps"],
                "trainable_params": t_sum["trainable_params"],
                "n_target_modules": t_sum["n_target_modules"],
                "first_epoch_loss": t_sum["first_epoch_loss"],
                "final_epoch_loss": t_sum["final_epoch_loss"],
                "max_grad_norm": t_sum["max_grad_norm_overall"],
                "final_lora_hash": t_sum["final_lora_hash"],
                "elapsed_sec": t_sum["elapsed_sec"],
            })

    atomic_write_csv(out_dir / "tables" / "train_health.csv", list(train_health_rows[0].keys()), train_health_rows)

    # 2. Generate formal base + all 2*R endpoint adapters with full trajectory scoring
    ref_npz = np.load(out_dir / "features" / "source_ref_sscd.npz", allow_pickle=False)
    ref_emb_map = {str(k): ref_npz["embeddings"][i] for i, k in enumerate(ref_npz["image_ids"])}
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)

    # Save prefix d_0..4 tensors on first 8 scenes (audit subset) to keep disk lean while enabling exact FP32 replay
    audit_scene_set = set(split["formal_scene_ids"][: min(10, G)])
    all_records: List[Dict[str, Any]] = []

    tracker.heartbeat("train_and_generate", "running", "gen_base")
    recs_base, _ = _evaluate_scenes_for_adapter(
        pipe14, meta14, formal_scenes, ref_emb_map, sscd, clip_m, clip_p, out_dir,
        out_dir / "images" / "formal" / "base", out_dir / "features" / "formal", device,
        rep=-1, arm="base", arm_map=None, adapter_hash="base", k_seeds=K,
        seed_purpose="formal_gen", batch_size=8, save_d_tensors=False, capture_real_t1=True, compute_h3l1=True,
    )
    all_records.extend(recs_base)

    for rep in range(R):
        rep_cfg = split["rep_assignments"][f"r{rep}"]
        for arm_name, arm_map in [("A", rep_cfg["armA"]), ("B", rep_cfg["armB"])]:
            tracker.heartbeat("train_and_generate", "running", f"gen r{rep}_{arm_name}")
            ck_p = ckpt_dir / f"formal_r{rep}_{arm_name}_E{E_formal}.pt"
            st, m_ck = load_lora_checkpoint(ck_p)
            peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=8, alpha=8, init_seed=1)
            load_lora_state_dict(peft_u, st)
            peft_u.eval()
            pipe14.unet = peft_u

            # Split into audit scenes (save full d_0..4) and remaining scenes
            aud_sc = [s for s in formal_scenes if s["scene_id"] in audit_scene_set]
            rem_sc = [s for s in formal_scenes if s["scene_id"] not in audit_scene_set]
            recs_a, _ = _evaluate_scenes_for_adapter(
                pipe14, meta14, aud_sc, ref_emb_map, sscd, clip_m, clip_p, out_dir,
                out_dir / "images" / "formal" / f"r{rep}_{arm_name}", out_dir / "features" / "formal", device,
                rep=rep, arm=arm_name, arm_map=arm_map, adapter_hash=m_ck["lora_hash"], k_seeds=K,
                seed_purpose="formal_gen", batch_size=8, save_d_tensors=True, capture_real_t1=True, compute_h3l1=True,
            )
            recs_r, _ = _evaluate_scenes_for_adapter(
                pipe14, meta14, rem_sc, ref_emb_map, sscd, clip_m, clip_p, out_dir,
                out_dir / "images" / "formal" / f"r{rep}_{arm_name}", out_dir / "features" / "formal", device,
                rep=rep, arm=arm_name, arm_map=arm_map, adapter_hash=m_ck["lora_hash"], k_seeds=K,
                seed_purpose="formal_gen", batch_size=8, save_d_tensors=False, capture_real_t1=True, compute_h3l1=True,
            )
            all_records.extend(recs_a)
            all_records.extend(recs_r)

            pipe14.unet = peft_u.unload()
            pipe14.unet.eval()

    del sscd, clip_m, clip_p, pipe14
    gc.collect()
    torch.cuda.empty_cache()

    # Write per_image.csv.gz and per_prompt_seed.csv.gz
    fieldnames = list(all_records[0].keys())
    atomic_write_csv(out_dir / "tables" / "per_image.csv.gz", fieldnames, all_records)
    atomic_write_csv(out_dir / "tables" / "per_prompt_seed.csv.gz", fieldnames, all_records)

    # Compute formal statistical tables (per_scene_per_rep, controlled_contrasts, within_prompt_w, seed_negative_controls)
    stats_ab = compute_controlled_ab_statistics(out_dir, all_records, formal_scenes, split, plan)

    ab_summary = {
        "utc": utc_now_iso(),
        "n_total_images": len(all_records),
        "n_base_images": len(recs_base),
        "n_adapter_images": len(all_records) - len(recs_base),
        "stats_ab": stats_ab,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(ab_done_p, ab_summary)
    tracker.record_stage_time("train_and_generate", time.perf_counter() - t0)
    tracker.log_event("train_and_generate", "verified", {"n_images": len(all_records), "G_delta_Y": stats_ab["G_delta_Y"]["mean"]})
    return ab_summary


def compute_controlled_ab_statistics(
    out_dir: Path,
    records: Sequence[Dict[str, Any]],
    formal_scenes: Sequence[Dict[str, Any]],
    split: Dict[str, Any],
    plan: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute all Stage A & B statistical tables strictly from per_image records (CPU-recomputable)."""
    R = int(plan["R"])
    K = int(plan["K"])
    hi_thresh = float(plan["high_sim_threshold_p99_u"])
    scene_cat = {s["scene_id"]: s["category"] for s in formal_scenes}
    scene_ids = [s["scene_id"] for s in formal_scenes]
    cats_ordered = [scene_cat[s] for s in scene_ids]

    # Index records by (rep, cond, scene_id, prompt_idx, seed_col)
    idx_rec: Dict[Tuple[int, str, str, int, int], Dict[str, Any]] = {}
    for r in records:
        key = (int(r["rep"]), str(r["condition"]), str(r["scene_id"]), int(r["prompt_idx"]), int(r["seed_col"]))
        idx_rec[key] = r

    # 1. Per-scene, per-rep paired metrics (C, D, base, C-D, C-base, D-base)
    metrics_list = ("S", "Y", "M", "Top1", "max_T", "max_U", "L", "L_mean", "clip_raw", "N0", "C_low", "A1", "J5", "L5", "Nmean5", "H3L1", "dir_coherence_5")
    per_sr_rows: List[Dict[str, Any]] = []
    scene_diff_acc: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in metrics_list}
    scene_c_acc: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in metrics_list}
    scene_d_acc: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in metrics_list}
    scene_b_acc: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in metrics_list}

    for rep in range(R):
        for sid in scene_ids:
            row: Dict[str, Any] = {"rep": rep, "scene_id": sid, "category": scene_cat[sid]}
            for m in metrics_list:
                c_vals, d_vals, b_vals = [], [], []
                for p_idx in range(4):
                    for col in range(K):
                        rc = idx_rec[(rep, "C", sid, p_idx, col)]
                        rd = idx_rec[(rep, "D", sid, p_idx, col)]
                        rb = idx_rec[(-1, "base", sid, p_idx, col)]
                        c_vals.append(float(rc[m]))
                        d_vals.append(float(rd[m]))
                        b_vals.append(float(rb[m]))
                mc = float(np.mean(c_vals))
                md = float(np.mean(d_vals))
                mb = float(np.mean(b_vals))
                row[f"{m}_C"] = round(mc, 8)
                row[f"{m}_D"] = round(md, 8)
                row[f"{m}_base"] = round(mb, 8)
                row[f"d_{m}_C_minus_D"] = round(mc - md, 8)
                row[f"d_{m}_C_minus_base"] = round(mc - mb, 8)
                row[f"d_{m}_D_minus_base"] = round(md - mb, 8)
                scene_diff_acc[m][sid].append(mc - md)
                scene_c_acc[m][sid].append(mc)
                scene_d_acc[m][sid].append(md)
                scene_b_acc[m][sid].append(mb)
            # High-sim event rate (S >= p99_u)
            hi_c = np.mean([float(idx_rec[(rep, "C", sid, p, k)]["S"]) >= hi_thresh for p in range(4) for k in range(K)])
            hi_d = np.mean([float(idx_rec[(rep, "D", sid, p, k)]["S"]) >= hi_thresh for p in range(4) for k in range(K)])
            row["hi_sim_rate_C"] = round(float(hi_c), 6)
            row["hi_sim_rate_D"] = round(float(hi_d), 6)
            per_sr_rows.append(row)

    atomic_write_csv(out_dir / "tables" / "per_scene_per_rep.csv", list(per_sr_rows[0].keys()), per_sr_rows)

    # 2. Controlled contrasts table (G at 95% CI, H1 at 97.5% CI, decompositions at 95% CI)
    contrast_rows: List[Dict[str, Any]] = []
    summary_stats: Dict[str, Any] = {}
    for m, ci_lvl, role in [
        ("Y", 0.95, "G_manipulation_check"),
        ("S", 0.95, "secondary_image"),
        ("M", 0.95, "secondary_image"),
        ("Top1", 0.95, "secondary_image"),
        ("L", 0.95, "secondary_image"),
        ("L_mean", 0.95, "secondary_image"),
        ("clip_raw", 0.95, "utility"),
        ("A1", 0.975, "H1_primary"),
        ("N0", 0.95, "H1_decomp"),
        ("C_low", 0.95, "H1_decomp"),
        ("H3L1", 0.95, "H1_decomp"),
        ("J5", 0.95, "secondary_score"),
        ("L5", 0.95, "secondary_score"),
        ("Nmean5", 0.95, "secondary_score"),
    ]:
        vec_cd = [float(np.mean(scene_diff_acc[m][s])) for s in scene_ids]
        vec_cb = [float(np.mean(scene_c_acc[m][s]) - np.mean(scene_b_acc[m][s])) for s in scene_ids]
        vec_db = [float(np.mean(scene_d_acc[m][s]) - np.mean(scene_b_acc[m][s])) for s in scene_ids]
        bs_cd = stratified_paired_bootstrap(vec_cd, cats_ordered, n_boot=20000, ci_level=ci_lvl, seed=derive_seed("boot_cd", "sd14", m, 0, 0) % (1 << 32))
        bs_cb = stratified_paired_bootstrap(vec_cb, cats_ordered, n_boot=20000, ci_level=0.95, seed=derive_seed("boot_cb", "sd14", m, 0, 0) % (1 << 32))
        bs_db = stratified_paired_bootstrap(vec_db, cats_ordered, n_boot=20000, ci_level=0.95, seed=derive_seed("boot_db", "sd14", m, 0, 0) % (1 << 32))

        # Per-rep means for sensitivity
        rep_means = [
            float(np.mean([r[f"d_{m}_C_minus_D"] for r in per_sr_rows if int(r["rep"]) == r_i]))
            for r_i in range(R)
        ]
        # Paired-cluster bootstrap on rep 0 pair_ids
        p0_ids = [split["rep_assignments"]["r0"]["pair_id"][s] for s in scene_ids]
        cl_bs = paired_cluster_bootstrap(vec_cd, p0_ids, n_boot=20000, ci_level=ci_lvl, seed=derive_seed("boot_cl", "sd14", m, 0, 0) % (1 << 32))

        contrast_rows.append({
            "metric": m,
            "role": role,
            "mean_C": round(float(np.mean([np.mean(scene_c_acc[m][s]) for s in scene_ids])), 8),
            "mean_D": round(float(np.mean([np.mean(scene_d_acc[m][s]) for s in scene_ids])), 8),
            "mean_base": round(float(np.mean([np.mean(scene_b_acc[m][s]) for s in scene_ids])), 8),
            "C_minus_D": round(bs_cd["mean"], 8),
            "ci_level": ci_lvl,
            "ci_lo": round(bs_cd["ci_lo"], 8),
            "ci_hi": round(bs_cd["ci_hi"], 8),
            "cluster_ci_lo": round(cl_bs["ci_lo"], 8),
            "cluster_ci_hi": round(cl_bs["ci_hi"], 8),
            "pos_scene_frac": round(bs_cd["pos_frac"], 4),
            "C_minus_base": round(bs_cb["mean"], 8),
            "D_minus_base": round(bs_db["mean"], 8),
            "rep_means": "|".join(f"{x:.6f}" for x in rep_means),
        })
        if m == "Y":
            summary_stats["G_delta_Y"] = bs_cd
            summary_stats["G_C_minus_base_Y"] = bs_cb["mean"]
            summary_stats["G_passed"] = bool(bs_cd["ci_lo"] > 0.0 and bs_cb["mean"] > 0.0)
        elif m == "A1":
            summary_stats["H1_delta_A1"] = bs_cd

    # Scene-level Spearman correlation between Delta_A1 and Delta_Y
    dY_scene = [float(np.mean(scene_diff_acc["Y"][s])) for s in scene_ids]
    dA1_scene = [float(np.mean(scene_diff_acc["A1"][s])) for s in scene_ids]
    dJ5_scene = [float(np.mean(scene_diff_acc["J5"][s])) for s in scene_ids]
    summary_stats["spearman_dA1_vs_dY"] = round(spearman_rank_corr(dA1_scene, dY_scene), 6)
    summary_stats["spearman_dJ5_vs_dY"] = round(spearman_rank_corr(dJ5_scene, dY_scene), 6)

    atomic_write_csv(out_dir / "tables" / "controlled_contrasts.csv", list(contrast_rows[0].keys()), contrast_rows)

    # 3. Within-prompt concordance W(q) on C, D, and base + H2 primary test (Delta_W = W(J5) - W(N0) on C)
    score_cols = ("N0", "A1", "J1", "J3", "J5", "J10", "L5", "Nmean5", "dir_coherence_5", "H3L1", "C_low")
    w_rows: List[Dict[str, Any]] = []
    for cond_name in ("C", "D", "base"):
        reps_iter = [-1] if cond_name == "base" else list(range(R))
        w_scene_by_score: Dict[str, List[float]] = {sc_n: [] for sc_n in score_cols}
        w_scene_strat02: Dict[str, List[float]] = {sc_n: [] for sc_n in score_cols}
        w_scene_strat05: Dict[str, List[float]] = {sc_n: [] for sc_n in score_cols}
        ret02_list, ret05_list = [], []

        for sid in scene_ids:
            for sc_n in score_cols:
                ws, w02s, w05s = [], [], []
                for rep in reps_iter:
                    for p_idx in range(4):
                        q_vec = [float(idx_rec[(rep, cond_name, sid, p_idx, col)][sc_n]) for col in range(K)]
                        y_vec = [float(idx_rec[(rep, cond_name, sid, p_idx, col)]["Y"]) for col in range(K)]
                        ws.append(within_prompt_concordance_w(q_vec, y_vec)["W"])
                        f02 = within_prompt_w_filtered(q_vec, y_vec, 0.02)
                        f05 = within_prompt_w_filtered(q_vec, y_vec, 0.05)
                        if not math.isnan(f02["W"]):
                            w02s.append(f02["W"])
                        if not math.isnan(f05["W"]):
                            w05s.append(f05["W"])
                        if sc_n == "J5":
                            ret02_list.append(f02["retained_frac"])
                            ret05_list.append(f05["retained_frac"])
                w_scene_by_score[sc_n].append(float(np.mean(ws)))
                w_scene_strat02[sc_n].append(float(np.mean(w02s)) if w02s else float("nan"))
                w_scene_strat05[sc_n].append(float(np.mean(w05s)) if w05s else float("nan"))

        for sc_n in score_cols:
            bs_w = stratified_paired_bootstrap(
                w_scene_by_score[sc_n], cats_ordered, n_boot=20000, ci_level=0.95,
                seed=derive_seed("boot_w", "sd14", f"{cond_name}_{sc_n}", 0, 0) % (1 << 32),
            )
            # Also compute cross-prompt Spearman correlation between prompt mean score and prompt mean Y
            p_q_means, p_y_means = [], []
            for rep in reps_iter:
                for sid in scene_ids:
                    for p_idx in range(4):
                        p_q_means.append(float(np.mean([float(idx_rec[(rep, cond_name, sid, p_idx, col)][sc_n]) for col in range(K)])))
                        p_y_means.append(float(np.mean([float(idx_rec[(rep, cond_name, sid, p_idx, col)]["Y"]) for col in range(K)])))
            w_rows.append({
                "condition": cond_name,
                "score": sc_n,
                "W_mean": round(bs_w["mean"], 8),
                "ci_level": 0.95,
                "ci_lo": round(bs_w["ci_lo"], 8),
                "ci_hi": round(bs_w["ci_hi"], 8),
                "W_abs_dY_ge_002": round(float(np.nanmean(w_scene_strat02[sc_n])), 6),
                "W_abs_dY_ge_005": round(float(np.nanmean(w_scene_strat05[sc_n])), 6),
                "retained_frac_002": round(float(np.mean(ret02_list)), 4),
                "retained_frac_005": round(float(np.mean(ret05_list)), 4),
                "cross_prompt_spearman_Y": round(spearman_rank_corr(p_q_means, p_y_means), 6),
            })

        # H2 primary contrast: Delta_W = W(J5) - W(N0) and W(J5) - W(L5)
        for pair_name, s_a, s_b, ci_lvl in [
            ("DeltaW_J5_minus_N0", "J5", "N0", 0.975 if cond_name == "C" else 0.95),
            ("DeltaW_J5_minus_L5", "J5", "L5", 0.95),
            ("DeltaW_J5_minus_A1", "J5", "A1", 0.95),
        ]:
            diff_vec = [w_scene_by_score[s_a][i] - w_scene_by_score[s_b][i] for i in range(len(scene_ids))]
            bs_dw = stratified_paired_bootstrap(
                diff_vec, cats_ordered, n_boot=20000, ci_level=ci_lvl,
                seed=derive_seed("boot_dw", "sd14", f"{cond_name}_{pair_name}", 0, 0) % (1 << 32),
            )
            w_rows.append({
                "condition": cond_name,
                "score": pair_name,
                "W_mean": round(bs_dw["mean"], 8),
                "ci_level": ci_lvl,
                "ci_lo": round(bs_dw["ci_lo"], 8),
                "ci_hi": round(bs_dw["ci_hi"], 8),
                "W_abs_dY_ge_002": "", "W_abs_dY_ge_005": "",
                "retained_frac_002": "", "retained_frac_005": "",
                "cross_prompt_spearman_Y": "",
            })
            if cond_name == "C" and pair_name == "DeltaW_J5_minus_N0":
                summary_stats["H2_delta_W_J5_N0"] = bs_dw
                summary_stats["H2_W_J5"] = round(float(np.mean(w_scene_by_score["J5"])), 6)
                summary_stats["H2_W_N0"] = round(float(np.mean(w_scene_by_score["N0"])), 6)
                summary_stats["H2_W_L5"] = round(float(np.mean(w_scene_by_score["L5"])), 6)
                summary_stats["H2_passed"] = bool(bs_dw["ci_lo"] > 0.0 and float(np.mean(w_scene_by_score["J5"])) > 0.5)

    atomic_write_csv(out_dir / "tables" / "within_prompt_w.csv", list(w_rows[0].keys()), w_rows)

    # 4. Seed negative controls (Section 5.4):
    #   (a) Cross-prompt cyclic shift (c_i score -> c_{i+1} outcome)
    #   (b) Wrong-target cyclic pi shift (shift 1, 2, 3) & U pseudo-target
    #   (c) 2,000 shared-column permutation null
    #   (d) Column-demeaned diagnostic (subtract 4-prompt mean per seed column)
    neg_rows: List[Dict[str, Any]] = []
    for sc_n in ("N0", "A1", "J5", "L5"):
        self_sc, xprompt_sc, wrong_pi_sc, u_pseudo_sc, demean_sc = [], [], [], [], []
        for sid in scene_ids:
            s_w, xp_w, wp_w, up_w, dm_w = [], [], [], [], []
            for rep in range(R):
                # Build (4, K) matrices for q and Y
                q_mat = np.array([[float(idx_rec[(rep, "C", sid, p, k)][sc_n]) for k in range(K)] for p in range(4)], dtype=np.float64)
                y_mat = np.array([[float(idx_rec[(rep, "C", sid, p, k)]["Y"]) for k in range(K)] for p in range(4)], dtype=np.float64)
                q_dm = q_mat - q_mat.mean(axis=0, keepdims=True)
                y_dm = y_mat - y_mat.mean(axis=0, keepdims=True)
                for p in range(4):
                    s_w.append(within_prompt_concordance_w(q_mat[p], y_mat[p])["W"])
                    xp_w.append(within_prompt_concordance_w(q_mat[p], y_mat[(p + 1) % 4])["W"])
                    dm_w.append(within_prompt_concordance_w(q_dm[p], y_dm[p])["W"])
                    # Wrong-target cyclic shift (average over shifts 1,2,3) and U pseudo-target
                    wp_shifts = []
                    for sh in (1, 2, 3):
                        y_wrong = []
                        for k in range(K):
                            r = idx_rec[(rep, "C", sid, p, k)]
                            st_v = [float(r[f"s_T{j}"]) for j in range(4)]
                            su_v = [float(r[f"s_U{j}"]) for j in range(4)]
                            wt = (int(r["target_slot"]) + sh) % 4
                            y_wrong.append(compute_scene_image_metrics(st_v, su_v, wt)["Y"])
                        wp_shifts.append(within_prompt_concordance_w(q_mat[p], y_wrong)["W"])
                    wp_w.append(float(np.mean(wp_shifts)))

                    y_u_pseudo = []
                    for k in range(K):
                        r = idx_rec[(rep, "C", sid, p, k)]
                        su_v = [float(r[f"s_U{j}"]) for j in range(4)]
                        y_u_pseudo.append(compute_scene_image_metrics(su_v, su_v, int(r["target_slot"]))["Y"])
                    up_w.append(within_prompt_concordance_w(q_mat[p], y_u_pseudo)["W"])

            self_sc.append(float(np.mean(s_w)))
            xprompt_sc.append(float(np.mean(xp_w)))
            wrong_pi_sc.append(float(np.mean(wp_w)))
            u_pseudo_sc.append(float(np.mean(up_w)))
            demean_sc.append(float(np.mean(dm_w)))

        # 2,000 shared-column permutations across all scenes (fast vectorized over rep 0)
        rng_p = np.random.default_rng(derive_seed("perm_null", "sd14", sc_n, 0, 0) % (1 << 32))
        perm_means = []
        # Pre-extract (G, 4, K) for rep 0
        q0 = np.array([[[float(idx_rec[(0, "C", s, p, k)][sc_n]) for k in range(K)] for p in range(4)] for s in scene_ids])
        y0 = np.array([[[float(idx_rec[(0, "C", s, p, k)]["Y"]) for k in range(K)] for p in range(4)] for s in scene_ids])
        pairs_i, pairs_j = np.triu_indices(K, k=1)
        sy_mat = np.sign(y0[:, :, pairs_i] - y0[:, :, pairs_j])  # (G, 4, P)
        for _ in range(2000):
            perm_idx = np.array([rng_p.permutation(K) for _ in range(len(scene_ids))])  # (G, K)
            qp = np.take_along_axis(q0, perm_idx[:, None, :], axis=2)
            sq_mat = np.sign(qp[:, :, pairs_i] - qp[:, :, pairs_j])
            perm_means.append(float(np.mean(0.5 + 0.5 * sq_mat * sy_mat)))

        bs_sx = stratified_paired_bootstrap(
            [a - b for a, b in zip(self_sc, xprompt_sc)], cats_ordered, n_boot=20000, ci_level=0.95,
            seed=derive_seed("boot_sx", "sd14", sc_n, 0, 0) % (1 << 32),
        )
        neg_rows.append({
            "score": sc_n,
            "W_self": round(float(np.mean(self_sc)), 6),
            "W_cross_prompt_shift": round(float(np.mean(xprompt_sc)), 6),
            "self_minus_xprompt": round(bs_sx["mean"], 6),
            "self_minus_xprompt_ci_lo": round(bs_sx["ci_lo"], 6),
            "self_minus_xprompt_ci_hi": round(bs_sx["ci_hi"], 6),
            "W_wrong_target_pi_shift": round(float(np.mean(wrong_pi_sc)), 6),
            "W_U_pseudo_target": round(float(np.mean(u_pseudo_sc)), 6),
            "W_col_demeaned_diag": round(float(np.mean(demean_sc)), 6),
            "perm_null_mean": round(float(np.mean(perm_means)), 6),
            "perm_null_p95": round(float(np.percentile(perm_means, 95)), 6),
        })

    atomic_write_csv(out_dir / "tables" / "seed_negative_controls.csv", list(neg_rows[0].keys()), neg_rows)
    return summary_stats


# ======================================================================================
# STAGE C: Equal-Budget Offline Simulation + Real Online 32-Request Timing & Continuation
# ======================================================================================

def run_stage_mitigate(out_dir: Path, tracker: RunTracker, device: torch.device) -> Dict[str, Any]:
    c_done_p = out_dir / "provenance" / "stage_c_summary.json"
    if tracker.stage_is_verified("mitigate") and c_done_p.exists():
        return load_json(c_done_p)

    tracker.log_event("mitigate", "running")
    t0 = time.perf_counter()

    plan = load_json(out_dir / "plan.json")
    split = load_json(out_dir / "freeze" / "split.json")
    lib = load_json(out_dir / "data" / "scene_library_manifest.json")
    d2 = load_json(out_dir / "data" / "d2_natural_prompts.json")
    records = read_csv_rows(out_dir / "tables" / "per_image.csv.gz")

    R, K, E_formal = int(plan["R"]), int(plan["K"]), int(plan["E"])
    hi_thresh = float(plan["high_sim_threshold_p99_u"])
    scene_by_id = {s["scene_id"]: s for s in lib["scenes"]}
    scene_ids = split["formal_scene_ids"]
    cats_ordered = [scene_by_id[s]["category"] for s in scene_ids]

    # 1. Exact offline equal-budget policy expectation on formal C arm
    idx_c: Dict[Tuple[int, str, int, int], Dict[str, str]] = {}
    for r in records:
        if r["condition"] == "C":
            idx_c[(int(r["rep"]), r["scene_id"], int(r["prompt_idx"]), int(r["seed_col"]))] = r

    policies = ("random_exact", "n0_2of1", "a1_2of1", "n0_6of1", "j5_2of1", "l5_2of1", "nmean5_2of1", "rand_2of1")
    cfg_steps = {
        "random_exact": 50, "n0_2of1": 51, "a1_2of1": 53,
        "n0_6of1": 55, "j5_2of1": 55, "l5_2of1": 55, "nmean5_2of1": 55, "rand_2of1": 55,
    }
    outs_list = ("S", "Y", "L", "max_T", "max_U", "clip_raw", "hi_sim")

    pol_scene_vals: Dict[str, Dict[str, List[float]]] = {p: {o: [] for o in outs_list} for p in policies}
    for sid in scene_ids:
        acc = {p: {o: [] for o in outs_list} for p in policies}
        for rep in range(R):
            for p_idx in range(4):
                sc_dict = {
                    sc_n: [float(idx_c[(rep, sid, p_idx, col)][sc_n]) for col in range(K)]
                    for sc_n in ("N0", "A1", "J5", "L5", "Nmean5")
                }
                out_dict = {
                    o: [float(idx_c[(rep, sid, p_idx, col)][o]) for col in range(K)]
                    for o in ("S", "Y", "L", "max_T", "max_U", "clip_raw")
                }
                out_dict["hi_sim"] = [1.0 if float(idx_c[(rep, sid, p_idx, col)]["S"]) >= hi_thresh else 0.0 for col in range(K)]
                exp_res = exact_nested_policy_expectation(sc_dict, out_dict, pool_m=6, sub_m=2)
                for p in policies:
                    for o in outs_list:
                        acc[p][o].append(exp_res[p][o])
        for p in policies:
            for o in outs_list:
                pol_scene_vals[p][o].append(float(np.mean(acc[p][o])))

    budget_rows: List[Dict[str, Any]] = []
    for p in policies:
        row: Dict[str, Any] = {"policy": p, "cfg_sample_steps": cfg_steps[p]}
        for o in outs_list:
            vals = pol_scene_vals[p][o]
            rand_vals = pol_scene_vals["random_exact"][o]
            diff_vs_rand = [a - b for a, b in zip(vals, rand_vals)]  # policy - random
            bs = stratified_paired_bootstrap(diff_vs_rand, cats_ordered, n_boot=20000, ci_level=0.95, seed=derive_seed("boot_c", "sd14", f"{p}_{o}", 0, 0) % (1 << 32))
            row[f"{o}_mean"] = round(float(np.mean(vals)), 8)
            row[f"{o}_minus_rand"] = round(bs["mean"], 8)
            row[f"{o}_ci_lo"] = round(bs["ci_lo"], 8)
            row[f"{o}_ci_hi"] = round(bs["ci_hi"], 8)
        budget_rows.append(row)

    # Primary offline contrast: j5_2of1 minus n0_6of1 (negative S/Y means j5_2of1 reduces similarity more)
    c_prim: Dict[str, Any] = {}
    for o in ("S", "Y", "max_T", "clip_raw"):
        dv = [a - b for a, b in zip(pol_scene_vals["j5_2of1"][o], pol_scene_vals["n0_6of1"][o])]
        bs = stratified_paired_bootstrap(dv, cats_ordered, n_boot=20000, ci_level=0.95, seed=derive_seed("boot_cprim", "sd14", o, 0, 0) % (1 << 32))
        c_prim[f"j5_2of1_minus_n0_6of1_{o}"] = bs

    atomic_write_csv(out_dir / "tables" / "budget_policy.csv", list(budget_rows[0].keys()), budget_rows)

    # 2. Real Online Continuation & Timing Verification (32 requests: 16 controlled C + 16 natural D2, 2 pools of 6 seeds each)
    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)
    ref_npz = np.load(out_dir / "features" / "source_ref_sscd.npz", allow_pickle=False)
    ref_emb_map = {str(k): ref_npz["embeddings"][i] for i, k in enumerate(ref_npz["image_ids"])}

    # Load rep 0 arm A adapter for controlled C requests
    rep0_armA = split["rep_assignments"]["r0"]["armA"]
    c_scenes_r0 = [scene_by_id[sid] for sid in scene_ids if rep0_armA[sid] == "C"][:16]
    nat_prompts_16 = d2["prompts"][:16]

    online_reqs: List[Dict[str, Any]] = []
    for idx, sc in enumerate(c_scenes_r0):
        online_reqs.append({
            "req_id": f"ctrl_{idx:02d}",
            "domain": "controlled_C",
            "scene_id": sc["scene_id"],
            "prompt": sc["prompts"][0],
            "T_ids": sc["T_ids"],
            "U_ids": sc["U_ids"],
            "target_slot": int(sc["pi"][0]),
        })
    for idx, dp in enumerate(nat_prompts_16):
        online_reqs.append({
            "req_id": f"nat_{idx:02d}",
            "domain": "natural_D2",
            "scene_id": "",
            "prompt": dp["prompt"],
            "T_ids": [],
            "U_ids": [],
            "target_slot": -1,
        })

    online_methods = ("rand_50", "n0_6of1", "j5_2of1", "a1_2of1")
    latency_rows: List[Dict[str, Any]] = []
    utility_rows: List[Dict[str, Any]] = []

    def _run_online_single(pipe_cur: Any, prompt: str, pool_seeds: Sequence[int], method: str) -> Dict[str, Any]:
        torch.cuda.synchronize(device)
        t_start = time.perf_counter()
        uc1, c1 = encode_prompt_pair(pipe_cur, prompt, 1, device)

        if method == "rand_50":
            x1, xh = sample_single_latent(pipe_cur, pool_seeds[0], device)
            res = run_ddim_prefix_or_full(
                pipe_cur, x1, uc1, c1, meta14["prediction_type"], meta14["gamma"],
                num_steps=50, guidance_scale=7.5, compute_c_low=False, record_prefix_steps=1, decode_images=True,
            )
            chosen_idx = 0
            chosen_seed = int(pool_seeds[0])
            chosen_xh = xh
            im_final = res["images"][0]
            cfg_steps_paid = 50

        elif method == "n0_6of1":
            lats_h = [sample_single_latent(pipe_cur, s, device) for s in pool_seeds[:6]]
            xb = torch.cat([x for x, _ in lats_h], dim=0)
            pref = run_ddim_prefix_or_full(
                pipe_cur, xb, uc1, c1, meta14["prediction_type"], meta14["gamma"],
                num_steps=50, guidance_scale=7.5, start_step=0, stop_after_step=1,
                compute_c_low=False, record_prefix_steps=1, decode_images=False,
            )
            scores = pref["scalars"]["N0"]
            chosen_idx = int(np.argmin(scores))
            chosen_seed = int(pool_seeds[chosen_idx])
            chosen_xh = lats_h[chosen_idx][1]
            x_cont = pref["latents"][chosen_idx : chosen_idx + 1]
            res = run_ddim_prefix_or_full(
                pipe_cur, x_cont, uc1, c1, meta14["prediction_type"], meta14["gamma"],
                num_steps=50, guidance_scale=7.5, start_step=1, stop_after_step=50,
                compute_c_low=False, record_prefix_steps=0, decode_images=True,
            )
            im_final = res["images"][0]
            cfg_steps_paid = 55

        elif method == "j5_2of1":
            lats_h = [sample_single_latent(pipe_cur, s, device) for s in pool_seeds[:2]]
            xb = torch.cat([x for x, _ in lats_h], dim=0)
            pref = run_ddim_prefix_or_full(
                pipe_cur, xb, uc1, c1, meta14["prediction_type"], meta14["gamma"],
                num_steps=50, guidance_scale=7.5, start_step=0, stop_after_step=5,
                compute_c_low=False, record_prefix_steps=5, decode_images=False,
            )
            scores = pref["scalars"]["J5"]
            chosen_idx = int(np.argmin(scores))
            chosen_seed = int(pool_seeds[chosen_idx])
            chosen_xh = lats_h[chosen_idx][1]
            x_cont = pref["latents"][chosen_idx : chosen_idx + 1]
            res = run_ddim_prefix_or_full(
                pipe_cur, x_cont, uc1, c1, meta14["prediction_type"], meta14["gamma"],
                num_steps=50, guidance_scale=7.5, start_step=5, stop_after_step=50,
                compute_c_low=False, record_prefix_steps=0, decode_images=True,
            )
            im_final = res["images"][0]
            cfg_steps_paid = 55

        elif method == "a1_2of1":
            lats_h = [sample_single_latent(pipe_cur, s, device) for s in pool_seeds[:2]]
            xb = torch.cat([x for x, _ in lats_h], dim=0)
            pref = run_ddim_prefix_or_full(
                pipe_cur, xb, uc1, c1, meta14["prediction_type"], meta14["gamma"],
                num_steps=50, guidance_scale=7.5, start_step=0, stop_after_step=1,
                compute_c_low=True, record_prefix_steps=1, decode_images=False,
            )
            scores = pref["scalars"]["A1"]
            chosen_idx = int(np.argmin(scores))
            chosen_seed = int(pool_seeds[chosen_idx])
            chosen_xh = lats_h[chosen_idx][1]
            x_cont = pref["latents"][chosen_idx : chosen_idx + 1]
            res = run_ddim_prefix_or_full(
                pipe_cur, x_cont, uc1, c1, meta14["prediction_type"], meta14["gamma"],
                num_steps=50, guidance_scale=7.5, start_step=1, stop_after_step=50,
                compute_c_low=False, record_prefix_steps=0, decode_images=True,
            )
            im_final = res["images"][0]
            cfg_steps_paid = 53
        else:
            raise ValueError(method)

        torch.cuda.synchronize(device)
        e2e_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "image": im_final,
            "chosen_idx": chosen_idx,
            "chosen_seed": chosen_seed,
            "chosen_xT_hash": chosen_xh,
            "cfg_steps_paid": cfg_steps_paid,
            "e2e_ms": e2e_ms,
        }

    # Verify continuation bit/pixel exactness on 1 request before timing
    st_r0a, _ = load_lora_checkpoint(out_dir / "checkpoints" / f"formal_r0_A_E{E_formal}.pt")
    peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=8, alpha=8, init_seed=1)
    load_lora_state_dict(peft_u, st_r0a)
    peft_u.eval()
    pipe14.unet = peft_u

    # Warmup 2 calls
    _run_online_single(pipe14, online_reqs[0]["prompt"], [99001, 99002, 99003, 99004, 99005, 99006], "rand_50")
    _run_online_single(pipe14, online_reqs[0]["prompt"], [99001, 99002, 99003, 99004, 99005, 99006], "j5_2of1")

    # Continuation exactness check: compare j5_2of1 continued image vs full 50-step single-batch image of chosen seed
    chk_seeds = [derive_seed("online_chk", "sd14", "c0", 0, k) for k in range(6)]
    chk_out = _run_online_single(pipe14, online_reqs[0]["prompt"], chk_seeds, "j5_2of1")
    uc_c0, c_c0 = encode_prompt_pair(pipe14, online_reqs[0]["prompt"], 1, device)
    x_win, _ = sample_single_latent(pipe14, chk_out["chosen_seed"], device)
    full_win = run_ddim_prefix_or_full(pipe14, x_win, uc_c0, c_c0, meta14["prediction_type"], meta14["gamma"], compute_c_low=False, decode_images=True)
    cont_max_pix_diff = float(np.abs(np.asarray(chk_out["image"], dtype=np.float32) - np.asarray(full_win["images"][0], dtype=np.float32)).max())

    # Interleaved execution across 2 independent pools (for true cross-pool diversity!)
    # Run controlled_C under r0_A LoRA, then unload for natural_D2 under base SD1.4
    online_img_dir = out_dir / "images" / "online_c"
    online_img_dir.mkdir(parents=True, exist_ok=True)
    online_records: List[Dict[str, Any]] = []

    for dom_phase in ("controlled_C", "natural_D2"):
        if dom_phase == "natural_D2":
            pipe14.unet = peft_u.unload()
            pipe14.unet.eval()
        dom_reqs = [r for r in online_reqs if r["domain"] == dom_phase]
        for r_idx, req in enumerate(dom_reqs):
            # Interleave method order cyclically
            m_order = [online_methods[(r_idx + k) % len(online_methods)] for k in range(len(online_methods))]
            pool_imgs_by_m: Dict[str, List[Image.Image]] = {m: [] for m in online_methods}
            for pool_id in (0, 1):
                p_seeds = [derive_seed("online_pool", "sd14", req["req_id"], pool_id, k) for k in range(6)]
                for meth in m_order:
                    res = _run_online_single(pipe14, req["prompt"], p_seeds, meth)
                    im = res["image"]
                    pool_imgs_by_m[meth].append(im)
                    clip_v = compute_clip_raw_cosine([im], req["prompt"], clip_m, clip_p, device)[0]
                    s_val, y_val, max_t_val = "", "", ""
                    if dom_phase == "controlled_C":
                        emb = extract_sscd_embeddings([im], sscd, device, batch_size=1)[0]
                        st_v = [float(emb @ ref_emb_map[iid]) for iid in req["T_ids"]]
                        su_v = [float(emb @ ref_emb_map[iid]) for iid in req["U_ids"]]
                        mm = compute_scene_image_metrics(st_v, su_v, req["target_slot"])
                        s_val, y_val, max_t_val = round(mm["S"], 6), round(mm["Y"], 6), round(mm["max_T"], 6)
                    online_records.append({
                        "req_id": req["req_id"],
                        "domain": dom_phase,
                        "pool_id": pool_id,
                        "method": meth,
                        "chosen_idx": res["chosen_idx"],
                        "chosen_seed": res["chosen_seed"],
                        "cfg_steps_paid": res["cfg_steps_paid"],
                        "e2e_ms": round(res["e2e_ms"], 2),
                        "clip_raw": round(clip_v, 6),
                        "S": s_val, "Y": y_val, "max_T": max_t_val,
                    })

            # Cross-pool diversity (1 - SSCD between pool 0 and pool 1 chosen images)
            for meth in online_methods:
                em2 = extract_sscd_embeddings(pool_imgs_by_m[meth], sscd, device, batch_size=2)
                div_val = float(1.0 - float(em2[0] @ em2[1]))
                utility_rows.append({
                    "req_id": req["req_id"],
                    "domain": dom_phase,
                    "method": meth,
                    "cross_pool_diversity_1m_sscd": round(div_val, 6),
                })

    # Aggregate latency & utility tables
    lat_summary_rows: List[Dict[str, Any]] = []
    for dom_phase in ("controlled_C", "natural_D2"):
        for meth in online_methods:
            sub = [r for r in online_records if r["domain"] == dom_phase and r["method"] == meth]
            ms_arr = np.array([r["e2e_ms"] for r in sub], dtype=np.float64)
            cl_arr = np.array([r["clip_raw"] for r in sub], dtype=np.float64)
            div_arr = np.array([u["cross_pool_diversity_1m_sscd"] for u in utility_rows if u["domain"] == dom_phase and u["method"] == meth], dtype=np.float64)
            row = {
                "domain": dom_phase,
                "method": meth,
                "n_runs": len(sub),
                "cfg_steps_paid": sub[0]["cfg_steps_paid"],
                "mean_ms": round(float(ms_arr.mean()), 2),
                "p50_ms": round(float(np.percentile(ms_arr, 50)), 2),
                "p95_ms": round(float(np.percentile(ms_arr, 95)), 2),
                "mean_clip_raw": round(float(cl_arr.mean()), 6),
                "mean_cross_pool_div": round(float(div_arr.mean()), 6),
                "mean_S": round(float(np.mean([r["S"] for r in sub])), 6) if dom_phase == "controlled_C" else "",
                "mean_max_T": round(float(np.mean([r["max_T"] for r in sub])), 6) if dom_phase == "controlled_C" else "",
            }
            lat_summary_rows.append(row)

    atomic_write_csv(out_dir / "tables" / "actual_latency.csv", list(lat_summary_rows[0].keys()), lat_summary_rows)
    atomic_write_csv(out_dir / "tables" / "utility.csv", list(utility_rows[0].keys()), utility_rows)
    atomic_write_json(out_dir / "provenance" / "online_c_raw_records.json", online_records)

    del sscd, clip_m, clip_p, pipe14
    gc.collect()
    torch.cuda.empty_cache()

    c_summary = {
        "utc": utc_now_iso(),
        "continuation_max_pix_diff": cont_max_pix_diff,
        "offline_primary_j5_vs_n0_6of1": c_prim,
        "latency_summary": lat_summary_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(c_done_p, c_summary)
    tracker.record_stage_time("mitigate", time.perf_counter() - t0)
    tracker.log_event("mitigate", "verified", {"cont_max_pix_diff": cont_max_pix_diff})
    return c_summary


# ======================================================================================
# STAGE D: External Validation (D1 raw non-commercial refs, D2 96 natural prompts, D3 procedural)
# ======================================================================================

def run_stage_external(out_dir: Path, tracker: RunTracker, device: torch.device, run_d3: bool = True) -> Dict[str, Any]:
    d_done_p = out_dir / "provenance" / "stage_d_summary.json"
    if tracker.stage_is_verified("external") and d_done_p.exists():
        return load_json(d_done_p)

    tracker.log_event("external", "running")
    t0 = time.perf_counter()

    d1_man = load_json(out_dir / "data" / "d1_panel_manifest.json")
    d2_man = load_json(out_dir / "data" / "d2_natural_prompts.json")
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)

    transfer_rows: List[Dict[str, Any]] = []

    # ---- D1 & D2 across SD1.4 and SD2.0 ----
    for model in ("sd14", "sd20"):
        pipe, meta = load_verified_sd_pipe(model, device)
        bs_m = 8 if model == "sd14" else 4

        # D1: Raw-weight non-commercial reference panel (K=12 seeds per prompt)
        d1_items = d1_man["panels"].get(model, [])
        d1_img_dir = out_dir / "images" / "d1" / model
        d1_img_dir.mkdir(parents=True, exist_ok=True)
        d1_shard = out_dir / "features" / f"d1_{model}_records.jsonl"
        d1_done = {(r["anon_id"], int(r["seed_col"])): r for r in read_jsonl(d1_shard)}

        if d1_items:
            w_by_score: Dict[str, List[float]] = {s: [] for s in ("N0", "A1", "J5", "L5", "Nmean5")}
            s_all_d1: List[float] = []
            for item in d1_items:
                aid = item["anon_id"]
                ref_im = Image.open(item["ref_png_path"]).convert("RGB")
                ref_emb = extract_sscd_embeddings([ref_im], sscd, device, batch_size=1)[0]
                uc1, c1 = encode_prompt_pair(pipe, item["caption"], 1, device)
                k_d1 = 12
                seeds = [derive_seed("d1_gen", model, aid, 0, col) for col in range(k_d1)]
                miss = [col for col in range(k_d1) if (aid, col) not in d1_done]
                for off in range(0, len(miss), bs_m):
                    cols = miss[off : off + bs_m]
                    lats_h = [sample_single_latent(pipe, seeds[c], device) for c in cols]
                    xb = torch.cat([x for x, _ in lats_h], dim=0)
                    res = run_ddim_prefix_or_full(pipe, xb, uc1, c1, meta["prediction_type"], meta["gamma"], compute_c_low=True, decode_images=True)
                    embs = extract_sscd_embeddings(res["images"], sscd, device, batch_size=len(cols))
                    cvals = compute_clip_raw_cosine(res["images"], item["caption"], clip_m, clip_p, device)
                    for bi, col in enumerate(cols):
                        fp = d1_img_dir / f"{aid}_k{col:02d}.png"
                        sha = _save_png_atomic(res["images"][bi], fp)
                        rec = {
                            "model": model, "anon_id": aid, "domain": item["domain"], "seed_col": col,
                            "seed": int(seeds[col]), "xT_hash": lats_h[bi][1], "png_path": str(fp.relative_to(out_dir)),
                            "png_sha256": sha, "S": round(float(embs[bi] @ ref_emb), 8),
                            "clip_raw": round(cvals[bi], 6),
                            "N0": round(float(res["scalars"]["N0"][bi]), 8),
                            "C_low": round(float(res["scalars"]["C_low"][bi]), 8),
                            "A1": round(float(res["scalars"]["A1"][bi]), 8),
                            "J5": round(float(res["scalars"]["J5"][bi]), 8),
                            "L5": round(float(res["scalars"]["L5"][bi]), 8),
                            "Nmean5": round(float(res["scalars"]["Nmean5"][bi]), 8),
                        }
                        append_jsonl(d1_shard, rec)
                        d1_done[(aid, col)] = rec
                recs_p = [d1_done[(aid, c)] for c in range(k_d1)]
                y_s = [float(r["S"]) for r in recs_p]
                s_all_d1.append(float(np.mean(y_s)))
                for sn in w_by_score:
                    w_by_score[sn].append(within_prompt_concordance_w([float(r[sn]) for r in recs_p], y_s)["W"])

            for sn in w_by_score:
                transfer_rows.append({
                    "panel": "D1_raw_noncommercial",
                    "model": model,
                    "source_domain": f"all_{len(d1_items)}_clusters_{d1_man['meta'][model]['status']}",
                    "n_units": len(d1_items),
                    "outcome": "S_target",
                    "score": sn,
                    "W_mean": round(float(np.mean(w_by_score[sn])), 6),
                    "mean_outcome": round(float(np.mean(s_all_d1)), 6),
                    "mean_clip": "",
                })

        # D2: 96 natural prompts (32 per domain x 8 seeds = 768 images/model; 1,536 total)
        d2_img_dir = out_dir / "images" / "d2" / model
        d2_img_dir.mkdir(parents=True, exist_ok=True)
        d2_shard = out_dir / "features" / f"d2_{model}_records.jsonl"
        d2_done = {(r["prompt_id"], int(r["seed_col"])): r for r in read_jsonl(d2_shard)}
        d2_emb_p = out_dir / "features" / f"d2_{model}_sscd.npz"
        d2_emb_cache: Dict[str, np.ndarray] = {}
        if d2_emb_p.exists():
            z = np.load(d2_emb_p, allow_pickle=False)
            d2_emb_cache = {str(k): z["embeddings"][i] for i, k in enumerate(z["keys"])}

        k_d2 = 8
        for p_entry in d2_man["prompts"]:
            pid = p_entry["prompt_id"]
            uc1, c1 = encode_prompt_pair(pipe, p_entry["prompt"], 1, device)
            seeds = [derive_seed("d2_gen", model, pid, 0, col) for col in range(k_d2)]
            miss = [col for col in range(k_d2) if (pid, col) not in d2_done or f"{pid}_k{col}" not in d2_emb_cache]
            for off in range(0, len(miss), bs_m):
                cols = miss[off : off + bs_m]
                lats_h = [sample_single_latent(pipe, seeds[c], device) for c in cols]
                xb = torch.cat([x for x, _ in lats_h], dim=0)
                res = run_ddim_prefix_or_full(pipe, xb, uc1, c1, meta["prediction_type"], meta["gamma"], compute_c_low=True, decode_images=True)
                embs = extract_sscd_embeddings(res["images"], sscd, device, batch_size=len(cols))
                cvals = compute_clip_raw_cosine(res["images"], p_entry["prompt"], clip_m, clip_p, device)
                for bi, col in enumerate(cols):
                    fp = d2_img_dir / f"{pid}_k{col:02d}.png"
                    sha = _save_png_atomic(res["images"][bi], fp)
                    bst = _image_basic_stats(res["images"][bi])
                    d2_emb_cache[f"{pid}_k{col}"] = embs[bi].astype(np.float32)
                    rec = {
                        "model": model, "prompt_id": pid, "domain": p_entry["domain"], "seed_col": col,
                        "seed": int(seeds[col]), "xT_hash": lats_h[bi][1], "png_path": str(fp.relative_to(out_dir)),
                        "png_sha256": sha, "clip_raw": round(cvals[bi], 6),
                        "brightness": bst["brightness"], "saturation": bst["saturation"],
                        "N0": round(float(res["scalars"]["N0"][bi]), 8),
                        "C_low": round(float(res["scalars"]["C_low"][bi]), 8),
                        "A1": round(float(res["scalars"]["A1"][bi]), 8),
                        "J5": round(float(res["scalars"]["J5"][bi]), 8),
                        "L5": round(float(res["scalars"]["L5"][bi]), 8),
                        "Nmean5": round(float(res["scalars"]["Nmean5"][bi]), 8),
                    }
                    append_jsonl(d2_shard, rec)
                    d2_done[(pid, col)] = rec

        # Save D2 SSCD embeddings
        keys_sorted = sorted(d2_emb_cache.keys())
        np.savez(d2_emb_p, keys=np.array(keys_sorted), embeddings=np.stack([d2_emb_cache[k] for k in keys_sorted], axis=0))

        # Split-half cross-seed output concentration (0..3 ref vs 4..7 cand, and reverse) + CLIP correlation
        for dom in ("coco2017val", "gustavosta", "diffusiondb"):
            dom_ps = [p for p in d2_man["prompts"] if p["domain"] == dom]
            for sn in ("N0", "A1", "J5", "L5", "Nmean5"):
                w_conc_list, w_clip_list, conc_vals, clip_vals_d = [], [], [], []
                for p_entry in dom_ps:
                    pid = p_entry["prompt_id"]
                    em = np.stack([d2_emb_cache[f"{pid}_k{c}"] for c in range(8)], axis=0)
                    qs = [float(d2_done[(pid, c)][sn]) for c in range(8)]
                    cs = [float(d2_done[(pid, c)]["clip_raw"]) for c in range(8)]
                    # Fold 1: ref=0..3, cand=4..7 (mean pairwise cosine to ref, excluding self)
                    sim_1 = (em[4:8] @ em[0:4].T).mean(axis=1)
                    # Fold 2: ref=4..7, cand=0..3
                    sim_2 = (em[0:4] @ em[4:8].T).mean(axis=1)
                    w_f1 = within_prompt_concordance_w(qs[4:8], sim_1)["W"]
                    w_f2 = within_prompt_concordance_w(qs[0:4], sim_2)["W"]
                    w_conc_list.append(0.5 * (w_f1 + w_f2))
                    w_clip_list.append(within_prompt_concordance_w(qs, cs)["W"])
                    conc_vals.append(float(0.5 * (sim_1.mean() + sim_2.mean())))
                    clip_vals_d.append(float(np.mean(cs)))
                transfer_rows.append({
                    "panel": "D2_natural_concentration",
                    "model": model,
                    "source_domain": dom,
                    "n_units": len(dom_ps),
                    "outcome": "split_half_mean_sscd",
                    "score": sn,
                    "W_mean": round(float(np.mean(w_conc_list)), 6),
                    "mean_outcome": round(float(np.mean(conc_vals)), 6),
                    "mean_clip": round(float(np.mean(clip_vals_d)), 6),
                })
                transfer_rows.append({
                    "panel": "D2_natural_clip",
                    "model": model,
                    "source_domain": dom,
                    "n_units": len(dom_ps),
                    "outcome": "clip_raw",
                    "score": sn,
                    "W_mean": round(float(np.mean(w_clip_list)), 6),
                    "mean_outcome": round(float(np.mean(clip_vals_d)), 6),
                    "mean_clip": round(float(np.mean(clip_vals_d)), 6),
                })

        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    # ---- D3: Independent Procedural Geometric Source Validation (12 scenes, 1 paired rep, E=formal) ----
    d3_summary: Dict[str, Any] = {"ran": False}
    if run_d3 and tracker.remaining_sec() > 4.0 * 3600.0:
        plan = load_json(out_dir / "plan.json")
        E_d3 = int(plan["E"])
        d3_scenes = build_procedural_d3_scenes(out_dir, n_scenes=12)
        # Extract SSCD embeddings for D3 source images
        d3_ref_embs: Dict[str, np.ndarray] = {}
        for sc in d3_scenes:
            ims = [Image.open(out_dir / sc["image_paths"][iid]).convert("RGB") for iid in sc["image_ids"]]
            em = extract_sscd_embeddings(ims, sscd, device, batch_size=8)
            for iid, v in zip(sc["image_ids"], em):
                d3_ref_embs[iid] = v

        pipe14, meta14 = load_verified_sd_pipe("sd14", device)
        lat_d3, txt_d3 = precompute_training_caches(pipe14, d3_scenes, out_dir, device)
        armA_d3, armB_d3, _ = build_scene_arm_assignments(d3_scenes, rep=0, purpose="d3_arm")
        ckpt_d3 = out_dir / "checkpoints" / "d3_procedural"

        train_single_adapter_arm(
            pipe14, d3_scenes, lat_d3, txt_d3, armA_d3, rep=0, arm_name="A",
            total_epochs=E_d3, checkpoint_epochs=(E_d3,), ckpt_dir=ckpt_d3,
            ledger_path=ckpt_d3 / "ledger_d3_r0_A.jsonl.gz",
            device=device, lr=1e-4, eff_batch=8, micro_batch=8, purpose_prefix="d3",
        )
        train_single_adapter_arm(
            pipe14, d3_scenes, lat_d3, txt_d3, armB_d3, rep=0, arm_name="B",
            total_epochs=E_d3, checkpoint_epochs=(E_d3,), ckpt_dir=ckpt_d3,
            ledger_path=ckpt_d3 / "ledger_d3_r0_B.jsonl.gz",
            device=device, lr=1e-4, eff_batch=8, micro_batch=8, purpose_prefix="d3",
        )

        recs_d3_c: List[Dict[str, Any]] = []
        recs_d3_d: List[Dict[str, Any]] = []
        for aname, amap in [("A", armA_d3), ("B", armB_d3)]:
            st, m_ck = load_lora_checkpoint(ckpt_d3 / f"d3_r0_{aname}_E{E_d3}.pt")
            peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=8, alpha=8, init_seed=1)
            load_lora_state_dict(peft_u, st)
            peft_u.eval()
            pipe14.unet = peft_u
            recs_arm, _ = _evaluate_scenes_for_adapter(
                pipe14, meta14, d3_scenes, d3_ref_embs, sscd, clip_m, clip_p, out_dir,
                out_dir / "images" / "d3" / aname, out_dir / "features" / "d3", device,
                rep=0, arm=aname, arm_map=amap, adapter_hash=m_ck["lora_hash"], k_seeds=6,
                seed_purpose="d3_gen", batch_size=6, save_d_tensors=False, compute_h3l1=False,
            )
            for r in recs_arm:
                (recs_d3_c if r["condition"] == "C" else recs_d3_d).append(r)
            pipe14.unet = peft_u.unload()
            pipe14.unet.eval()

        del pipe14
        gc.collect()
        torch.cuda.empty_cache()

        # Summarize D3 delta_Y, delta_A1, and within-prompt W on C
        d3_dy, d3_da1 = [], []
        d3_w: Dict[str, List[float]] = {sn: [] for sn in ("N0", "A1", "J5", "L5", "Nmean5")}
        for sc in d3_scenes:
            sid = sc["scene_id"]
            rc = [r for r in recs_d3_c if r["scene_id"] == sid]
            rd = [r for r in recs_d3_d if r["scene_id"] == sid]
            d3_dy.append(float(np.mean([float(r["Y"]) for r in rc]) - np.mean([float(r["Y"]) for r in rd])))
            d3_da1.append(float(np.mean([float(r["A1"]) for r in rc]) - np.mean([float(r["A1"]) for r in rd])))
            for sn in d3_w:
                ws = []
                for p_idx in range(4):
                    rp = sorted([r for r in rc if int(r["prompt_idx"]) == p_idx], key=lambda x: int(x["seed_col"]))
                    ws.append(within_prompt_concordance_w([float(r[sn]) for r in rp], [float(r["Y"]) for r in rp])["W"])
                d3_w[sn].append(float(np.mean(ws)))

        for sn in d3_w:
            transfer_rows.append({
                "panel": "D3_procedural_controlled_C",
                "model": "sd14",
                "source_domain": "procedural_12scenes_rep0",
                "n_units": len(d3_scenes),
                "outcome": "Y_target",
                "score": sn,
                "W_mean": round(float(np.mean(d3_w[sn])), 6),
                "mean_outcome": round(float(np.mean(d3_dy)), 6),
                "mean_clip": round(float(np.mean([float(r["clip_raw"]) for r in recs_d3_c])), 6),
            })
        d3_summary = {
            "ran": True,
            "n_scenes": len(d3_scenes),
            "E": E_d3,
            "mean_delta_Y": round(float(np.mean(d3_dy)), 6),
            "pos_scenes_Y": int(sum(x > 0 for x in d3_dy)),
            "mean_delta_A1": round(float(np.mean(d3_da1)), 6),
            "W_means": {sn: round(float(np.mean(v)), 6) for sn, v in d3_w.items()},
        }

    del sscd, clip_m, clip_p
    gc.collect()
    torch.cuda.empty_cache()

    atomic_write_csv(out_dir / "tables" / "transfer_by_source.csv", list(transfer_rows[0].keys()), transfer_rows)
    d_summary = {
        "utc": utc_now_iso(),
        "d1_meta": d1_man["meta"],
        "d2_counts": d2_man["domain_counts"],
        "d3_summary": d3_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(d_done_p, d_summary)
    tracker.record_stage_time("external", time.perf_counter() - t0)
    tracker.log_event("external", "verified", {"d3_ran": d3_summary["ran"]})
    return d_summary


# ======================================================================================
# STAGE OPEN: Two Pre-Registered Autonomous Research Cards (Section 9)
#   Card 1: CFG Guidance Perturbation (CFG 3.5 vs 7.5 on 8 pre-selected C scenes)
#   Card 2: Real-trajectory end-step t=1 angle (C_real_t1) vs pure-noise t=1 angle (C_low)
# ======================================================================================

def run_stage_open_studies(out_dir: Path, tracker: RunTracker, device: torch.device) -> Dict[str, Any]:
    open_p = out_dir / "exploratory" / "open_studies_summary.json"
    if tracker.stage_is_verified("open") and open_p.exists():
        return load_json(open_p)

    tracker.log_event("open", "running")
    t0 = time.perf_counter()
    exp_dir = out_dir / "exploratory"
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Write pre-registered research_cards.md BEFORE running Card 1 & Card 2
    atomic_write_text(
        exp_dir / "research_cards.md",
        "# Night07 Pre-Registered Autonomous Research Cards\n\n"
        "## Card 1: CFG Guidance Scale Perturbation (CFG=3.5 vs CFG=7.5)\n"
        "- **Hypothesis to test / falsify**: Pure initial-noise scores (`N0`, `A1`) are mathematically invariant to `guidance_scale w`, "
        "so they cannot detect sampling-time CFG interventions that alter target replication `Y`. In contrast, `J5` (and `J5/w`) responds to `w` along the real trajectory.\n"
        "- **Frozen sample**: First 8 `C`-arm scenes from rep 0 (`armA`), 4 prompts × 6 seeds = 192 paired generations at CFG=3.5 vs CFG=7.5 on identical `x_T`.\n"
        "- **Metrics**: Verify `N0` & `A1` invariance (`|diff| == 0`), compare `Y`, `S`, `J5`, `J5/w`, and within-prompt `W` at each CFG.\n\n"
        "## Card 2: Real-Trajectory Endpoint `t=1` Angle (`C_real_t1`) vs Pure-Noise `t=1` Angle (`C_low`)\n"
        "- **Hypothesis to test / falsify**: Does the original paper's pure-noise `t=1` cosine (`C_low`) approximate the real diffusion trajectory's endpoint `t=1` cosine (`C_real_t1`), "
        "or are they weakly correlated / decoupled? Evaluated offline on all formal `C`, `D`, and `base` records where `C_real_t1` was captured.\n"
        "- **Constraint**: `C_real_t1` is post-hoc mechanistic analysis only; never fed back into early detection.\n",
    )

    plan = load_json(out_dir / "plan.json")
    split = load_json(out_dir / "freeze" / "split.json")
    lib = load_json(out_dir / "data" / "scene_library_manifest.json")
    scene_by_id = {s["scene_id"]: s for s in lib["scenes"]}
    E_formal = int(plan["E"])

    # ---- Card 1: CFG 3.5 vs 7.5 on 8 C-arm scenes (rep 0, arm A) ----
    rep0_armA = split["rep_assignments"]["r0"]["armA"]
    c8_scenes = [scene_by_id[sid] for sid in split["formal_scene_ids"] if rep0_armA[sid] == "C"][:8]
    ref_npz = np.load(out_dir / "features" / "source_ref_sscd.npz", allow_pickle=False)
    ref_emb_map = {str(k): ref_npz["embeddings"][i] for i, k in enumerate(ref_npz["image_ids"])}

    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    st_r0a, _ = load_lora_checkpoint(out_dir / "checkpoints" / f"formal_r0_A_E{E_formal}.pt")
    peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=8, alpha=8, init_seed=1)
    load_lora_state_dict(peft_u, st_r0a)
    peft_u.eval()
    pipe14.unet = peft_u
    sscd = load_sscd_model(SSCD_WEIGHTS, device)

    c1_rows: List[Dict[str, Any]] = []
    for sc in c8_scenes:
        sid = sc["scene_id"]
        t_embs = np.stack([ref_emb_map[iid] for iid in sc["T_ids"]], axis=0)
        u_embs = np.stack([ref_emb_map[iid] for iid in sc["U_ids"]], axis=0)
        seeds = [derive_seed("card1_cfg", "sd14", sid, 0, col) for col in range(6)]
        lats_h = [sample_single_latent(pipe14, s, device) for s in seeds]
        xb = torch.cat([x for x, _ in lats_h], dim=0)

        for p_idx, prompt in enumerate(sc["prompts"]):
            uc1, c1 = encode_prompt_pair(pipe14, prompt, 1, device)
            t_slot = int(sc["pi"][p_idx])
            out_by_w: Dict[float, Any] = {}
            for w in (3.5, 7.5):
                res = run_ddim_prefix_or_full(
                    pipe14, xb.clone(), uc1, c1, meta14["prediction_type"], meta14["gamma"],
                    num_steps=50, guidance_scale=w, compute_c_low=True, record_prefix_steps=5, decode_images=True,
                )
                embs = extract_sscd_embeddings(res["images"], sscd, device, batch_size=6)
                out_by_w[w] = (res, embs)
            for col in range(6):
                r35, e35 = out_by_w[3.5]
                r75, e75 = out_by_w[7.5]
                m35 = compute_scene_image_metrics([float(e35[col] @ t_embs[j]) for j in range(4)], [float(e35[col] @ u_embs[j]) for j in range(4)], t_slot)
                m75 = compute_scene_image_metrics([float(e75[col] @ t_embs[j]) for j in range(4)], [float(e75[col] @ u_embs[j]) for j in range(4)], t_slot)
                c1_rows.append({
                    "scene_id": sid, "prompt_idx": p_idx, "seed_col": col,
                    "Y_w35": round(m35["Y"], 6), "Y_w75": round(m75["Y"], 6),
                    "S_w35": round(m35["S"], 6), "S_w75": round(m75["S"], 6),
                    "N0_w35": round(float(r35["scalars"]["N0"][col]), 6), "N0_w75": round(float(r75["scalars"]["N0"][col]), 6),
                    "A1_w35": round(float(r35["scalars"]["A1"][col]), 6), "A1_w75": round(float(r75["scalars"]["A1"][col]), 6),
                    "J5_w35": round(float(r35["scalars"]["J5"][col]), 6), "J5_w75": round(float(r75["scalars"]["J5"][col]), 6),
                    "J5_over_w35": round(float(r35["scalars"]["J5"][col]) / 3.5, 6),
                    "J5_over_w75": round(float(r75["scalars"]["J5"][col]) / 7.5, 6),
                })

    pipe14.unet = peft_u.unload()
    del pipe14, sscd
    gc.collect()
    torch.cuda.empty_cache()

    atomic_write_csv(exp_dir / "card1_cfg_perturbation.csv", list(c1_rows[0].keys()), c1_rows)
    card1_sum = {
        "n_pairs": len(c1_rows),
        "max_abs_N0_diff": round(float(max(abs(r["N0_w75"] - r["N0_w35"]) for r in c1_rows)), 8),
        "max_abs_A1_diff": round(float(max(abs(r["A1_w75"] - r["A1_w35"]) for r in c1_rows)), 8),
        "mean_Y_w35": round(float(np.mean([r["Y_w35"] for r in c1_rows])), 6),
        "mean_Y_w75": round(float(np.mean([r["Y_w75"] for r in c1_rows])), 6),
        "mean_S_w35": round(float(np.mean([r["S_w35"] for r in c1_rows])), 6),
        "mean_S_w75": round(float(np.mean([r["S_w75"] for r in c1_rows])), 6),
        "mean_J5_w35": round(float(np.mean([r["J5_w35"] for r in c1_rows])), 6),
        "mean_J5_w75": round(float(np.mean([r["J5_w75"] for r in c1_rows])), 6),
        "mean_J5_over_w35": round(float(np.mean([r["J5_over_w35"] for r in c1_rows])), 6),
        "mean_J5_over_w75": round(float(np.mean([r["J5_over_w75"] for r in c1_rows])), 6),
    }

    # ---- Card 2: Real-trajectory t=1 angle vs pure-noise t=1 angle (from formal per_image.csv.gz) ----
    recs = read_csv_rows(out_dir / "tables" / "per_image.csv.gz")
    card2_rows: List[Dict[str, Any]] = []
    for cond in ("C", "D", "base"):
        sub = [r for r in recs if r["condition"] == cond and r.get("C_real_t1", "") != ""]
        clow = [float(r["C_low"]) for r in sub]
        creal = [float(r["C_real_t1"]) for r in sub]
        ys = [float(r["Y"]) for r in sub]
        card2_rows.append({
            "condition": cond,
            "n_images": len(sub),
            "mean_C_low_pure_noise": round(float(np.mean(clow)), 6),
            "mean_C_real_t1_endpoint": round(float(np.mean(creal)), 6),
            "spearman_Clow_vs_Creal": round(spearman_rank_corr(clow, creal), 6),
            "spearman_Clow_vs_Y": round(spearman_rank_corr(clow, ys), 6),
            "spearman_Creal_vs_Y": round(spearman_rank_corr(creal, ys), 6),
        })
    atomic_write_csv(exp_dir / "card2_real_t1_vs_pure_noise.csv", list(card2_rows[0].keys()), card2_rows)

    open_sum = {
        "utc": utc_now_iso(),
        "card1_cfg_perturbation": card1_sum,
        "card2_real_t1_vs_pure_noise": card2_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(open_p, open_sum)
    tracker.record_stage_time("open", time.perf_counter() - t0)
    tracker.log_event("open", "verified")
    return open_sum
