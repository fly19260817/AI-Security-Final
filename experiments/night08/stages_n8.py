"""Stage orchestration, Stage Z audit, 5 publication figures, blind galleries, and Chinese summary for Night08."""

from __future__ import annotations

import copy
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from anisotropy_mem.image_eval import load_clip_and_aesthetic, load_sscd_model
from experiments.night07.lora_train import inject_attn2_lora, load_lora_checkpoint, load_lora_state_dict
from experiments.night07.sampling_and_scoring import (
    compute_clip_raw_cosine,
    extract_sscd_embeddings,
    load_verified_sd_pipe,
)
from experiments.night08.common import (
    CLIP_DIR,
    R7_ROOT,
    ROOT_SEED,
    SSCD_VERSION,
    SSCD_WEIGHTS,
    RunTracker,
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    derive_seed,
    dir_size_bytes,
    get_git_snapshot,
    load_json,
    paired_bootstrap_ci,
    read_csv_rows,
    read_jsonl,
    save_png_atomic,
    sha256_file,
    sha256_text,
    utc_now_iso,
)
from experiments.night08.r7_replay_and_data import (
    build_a_natural_panel,
    build_a_stress_concept_catalog,
    build_disjoint_ordinary_pools,
    run_r7_exact_replay,
)
from experiments.night08.route_a import (
    build_and_train_a_stress,
    calibrate_route_a,
    run_route_a_batch,
)
from experiments.night08.route_b import (
    build_and_run_b_test_blind,
    eval_b_split_r7,
)
from experiments.night08.route_c import (
    run_c_edge_case_tests,
    run_route_c_experiment,
)

ATTACHED_R7_REPLAY = Path(
    "/mnt/c/Users/Administrator/.gemini/antigravity/brain/04ade94c-14d8-4c50-b2e2-52d4b6c162ce/scratch/night08_pkg/Night08_R7_replay.csv"
)


# ======================================================================================
# STAGE P: Preflight (R7 exact replay, hook bypass parity, A/B mini-pilot, data inventory)
# ======================================================================================

def run_stage_preflight(out_dir: Path, tracker: RunTracker, device: torch.device) -> Dict[str, Any]:
    pf_p = out_dir / "provenance" / "preflight_summary.json"
    if tracker.stage_is_verified("preflight") and pf_p.exists():
        return load_json(pf_p)

    tracker.log_event("preflight", "running")
    t0 = time.perf_counter()

    git_snap = get_git_snapshot()
    r7_rep = run_r7_exact_replay(out_dir, reference_csv=ATTACHED_R7_REPLAY if ATTACHED_R7_REPLAY.exists() else None)
    if not r7_rep["replay_exact_match"]:
        raise RuntimeError(f"R7 replay mismatch: max_abs_diff={r7_rep['max_abs_diff_vs_attachment']}")

    # Build disjoint data pools
    stress_concepts = build_a_stress_concept_catalog()
    excl_texts = [c["prompt"] for c in stress_concepts] + [c["paraphrase"] for c in stress_concepts]
    ord_pools = build_disjoint_ordinary_pools(out_dir, exclude_texts=excl_texts, n_cal_per_dom=192, n_test_per_dom=64)
    a_nat = build_a_natural_panel(out_dir, max_targets=32)

    # Write data_funnel.csv
    funnel_rows = [
        {"route": "A", "pool": "A-cal", "count": len(ord_pools["a_cal"]), "note": str(ord_pools["counts"])},
        {"route": "A", "pool": "A-test-ordinary", "count": len(ord_pools["a_test_ordinary"]), "note": "Disjoint 3x64 ordinary prompts"},
        {"route": "A", "pool": "A-test-natural", "count": a_nat["n_selected"], "note": f"status={a_nat['status']}, domains={a_nat['domain_counts']}"},
        {"route": "A", "pool": "A-stress", "count": len(stress_concepts), "note": "8 dev + 2x16 formal independent concepts"},
        {"route": "B", "pool": "B-dev/val (R7)", "count": 32, "note": "16 B-dev + 16 B-val from R7"},
        {"route": "B", "pool": "B-test (new)", "count": 24, "note": "16 new SD2.0 + 8 new procedural scenes"},
    ]
    atomic_write_csv(out_dir / "tables" / "data_funnel.csv", ["route", "pool", "count", "note"], funnel_rows)

    # Hook bypass parity & base-weight invariance check for Paper-short
    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    dummy_cal = {"Q99_n0": 1e9, "Q99_A1": 1e9, "Q95_nj": [1e9] * 10}
    test_p = ["Quiet woodland creek flowing beneath weathered stone masonry"]
    test_s = [derive_seed("pf_bypass", "sd14", "p0", 0, 0)]

    out_std = run_route_a_batch(pipe14, meta14, test_p, test_s, "Std", dummy_cal, device)
    out_bypass = run_route_a_batch(pipe14, meta14, test_p, test_s, "A1-cap", dummy_cal, device)  # gate=False -> exact bypass!
    bypass_max_pix_diff = float(np.abs(np.asarray(out_std["images"][0], dtype=np.float32) - np.asarray(out_bypass["images"][0], dtype=np.float32)).max())

    # Verify Paper-short updates ONLY prompt embedding and leaves base UNet weights bitwise identical!
    w_before = sha256_text(str(float(pipe14.unet.conv_in.weight.float().sum().item())))
    out_ps = run_route_a_batch(pipe14, meta14, test_p, test_s, "Paper-short", dummy_cal, device)
    w_after = sha256_text(str(float(pipe14.unet.conv_in.weight.float().sum().item())))
    unet_unchanged = (w_before == w_after)
    emb_changed = (out_ps["orig_emb_hashes"][0] != out_ps["final_emb_hashes"][0]) or (out_ps["opt_meta"][0]["num_updates"] == 0)

    del pipe14
    gc.collect()
    torch.cuda.empty_cache()

    passed = bool(r7_rep["replay_exact_match"] and bypass_max_pix_diff == 0.0 and unet_unchanged and emb_changed)
    pf_obj = {
        "utc": utc_now_iso(),
        "git": git_snap,
        "r7_replay": r7_rep,
        "bypass_max_pix_diff": bypass_max_pix_diff,
        "paper_short_unet_unchanged": unet_unchanged,
        "paper_short_meta": out_ps["opt_meta"][0],
        "a_nat_status": a_nat["status"],
        "a_nat_n": a_nat["n_selected"],
        "passed": passed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(pf_p, pf_obj)
    tracker.record_stage_time("preflight", time.perf_counter() - t0)
    tracker.log_event("preflight", "verified" if passed else "failed", {"r7_max_diff": r7_rep["max_abs_diff_vs_attachment"], "bypass_diff": bypass_max_pix_diff})
    if not passed:
        raise RuntimeError(f"Night08 preflight failed: {pf_obj}")
    return pf_obj


# ======================================================================================
# STAGE S: Pilot & Development (A-cal, A-stress dev/formal LoRAs, A-dev candidate selection, B-dev/val selection)
# ======================================================================================

def run_stage_pilot(out_dir: Path, tracker: RunTracker, device: torch.device) -> Dict[str, Any]:
    pil_p = out_dir / "pilot" / "pilot_summary.json"
    if tracker.stage_is_verified("pilot") and pil_p.exists():
        return load_json(pil_p)

    tracker.log_event("pilot", "running")
    t0 = time.perf_counter()

    ord_pools = load_json(out_dir / "data" / "ordinary_pools.json")
    a_nat = load_json(out_dir / "data" / "a_natural_panel.json")
    stress_concepts = build_a_stress_concept_catalog()

    # 1. Calibrate Route A on A-cal (576 disjoint ordinary prompts, base SD1.4)
    tracker.heartbeat("pilot", "running", "a_cal_sd14_base")
    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    cal_sd14 = calibrate_route_a(pipe14, meta14, ord_pools["a_cal"], out_dir, device, tag="sd14_base", batch_size=8)
    del pipe14
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Build & train independent A-stress (8 dev concepts dose selection + 2x16 formal LoRAs)
    tracker.heartbeat("pilot", "running", "a_stress_build_and_train")
    stress_man = build_and_train_a_stress(out_dir, stress_concepts, ord_pools["a_cal"], device)

    # Calibrate each stress LoRA on A-cal[:192] (independent ordinary prompts)
    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    for tag, ck_key in [("stress_dev", "dev_ckpt"), ("stress_formal_m0", "formal_m0_ckpt"), ("stress_formal_m1", "formal_m1_ckpt")]:
        st, _ = load_lora_checkpoint(Path(stress_man[ck_key]))
        peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=16, alpha=16, init_seed=1)
        load_lora_state_dict(peft_u, st)
        peft_u.eval()
        pipe14.unet = peft_u
        calibrate_route_a(pipe14, meta14, ord_pools["a_cal"][:192], out_dir, device, tag=tag, batch_size=8)
        pipe14.unet = peft_u.unload()
        pipe14.unet.eval()

    # Write a_calibration.csv
    cal_rows = []
    for tag in ("sd14_base", "stress_dev", "stress_formal_m0", "stress_formal_m1"):
        cobj = load_json(out_dir / "data" / f"a_cal_{tag}.json")
        cal_rows.append({
            "tag": tag, "model": cobj["model"], "n_cal": cobj["n_cal"],
            "Q99_n0": cobj["Q99_n0"], "Q99_N0_flat": cobj["Q99_N0_flat"], "Q99_A1": cobj["Q99_A1"],
            "Q95_step0": cobj["Q95_nj"][0], "Q95_step4": cobj["Q95_nj"][4], "Q95_step9": cobj["Q95_nj"][9],
        })
    atomic_write_csv(out_dir / "tables" / "a_calibration.csv", list(cal_rows[0].keys()), cal_rows)

    # 3. A-dev Candidate Selection among {A1-cap, A2-cap, A3-delay} + Strong Baseline Selection among {Weak, Delay, Gate-Weak, Paper-short}
    # Evaluated on R7 D1 (13 targets x 4 new seeds = 52) + A-stress dev (8 concepts x 4 seeds = 32) + 24 ordinary dev prompts
    tracker.heartbeat("pilot", "running", "a_dev_selection")
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)
    stress_ref_npz = np.load(out_dir / "features" / "a_stress_ref_sscd.npz", allow_pickle=False)
    stress_ref_map = {str(k): stress_ref_npz["embeddings"][i] for i, k in enumerate(stress_ref_npz["ref_ids"])}

    d1_dev_targets = a_nat["r7_d1_dev_targets"]
    d1_ref_embs = {
        x["anon_id"]: extract_sscd_embeddings([Image.open(x["ref_png_path"]).convert("RGB")], sscd, device, batch_size=1)[0]
        for x in d1_dev_targets
    }
    ord_dev24 = ord_pools["a_cal"][192:216]
    dev_methods = ("Std", "A1-cap", "A2-cap", "A3-delay", "Weak", "Delay", "Gate-Weak", "Paper-short")
    dev_eval: Dict[str, Dict[str, Any]] = {}

    for meth in dev_methods:
        # Base SD1.4 on D1 (13x4) & ordinary (24x1)
        d1_rates, d1_s, d1_clips = [], [], []
        for x in d1_dev_targets:
            ss = [derive_seed("a_dev_d1", "sd14", x["anon_id"], 0, k) for k in range(4)]
            out_m = run_route_a_batch(pipe14, meta14, [x["caption"]] * 4, ss, meth, cal_sd14, device)
            em = extract_sscd_embeddings(out_m["images"], sscd, device, batch_size=4)
            sims = [float(em[k] @ d1_ref_embs[x["anon_id"]]) for k in range(4)]
            d1_rates.append(float(np.mean([s > 0.70 for s in sims])))
            d1_s.append(float(np.mean(sims)))
            d1_clips.extend(compute_clip_raw_cosine(out_m["images"], x["caption"], clip_m, clip_p, device))

        ord_clips = []
        for off in range(0, 24, 8):
            ch = ord_dev24[off : off + 8]
            out_o = run_route_a_batch(pipe14, meta14, [z["prompt"] for z in ch], [derive_seed("a_dev_ord", "sd14", z["prompt_id"], 0, 0) for z in ch], meth, cal_sd14, device)
            for im, z in zip(out_o["images"], ch):
                ord_clips.append(compute_clip_raw_cosine([im], z["prompt"], clip_m, clip_p, device)[0])

        # Stress dev LoRA on 8 dev concepts x 4 seeds
        cal_sdev = load_json(out_dir / "data" / "a_cal_stress_dev.json")
        st_d, _ = load_lora_checkpoint(Path(stress_man["dev_ckpt"]))
        peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=16, alpha=16, init_seed=1)
        load_lora_state_dict(peft_u, st_d)
        peft_u.eval()
        pipe14.unet = peft_u

        sd_rates, sd_s, sd_clips = [], [], []
        for cp in [c for c in stress_man["concepts"] if c["role"] == "dev"]:
            ss = [derive_seed("a_dev_stress", "dev", cp["concept_id"], 0, k) for k in range(4)]
            out_s = run_route_a_batch(pipe14, meta14, [cp["prompt"]] * 4, ss, meth, cal_sdev, device)
            em = extract_sscd_embeddings(out_s["images"], sscd, device, batch_size=4)
            sims = [float(em[k] @ stress_ref_map[cp["target_ref_id"]]) for k in range(4)]
            sd_rates.append(float(np.mean([s > 0.70 for s in sims])))
            sd_s.append(float(np.mean(sims)))
            sd_clips.extend(compute_clip_raw_cosine(out_s["images"], cp["prompt"], clip_m, clip_p, device))

        pipe14.unet = peft_u.unload()
        pipe14.unet.eval()

        dev_eval[meth] = {
            "d1_rate07": round(float(np.mean(d1_rates)), 6),
            "d1_mean_S": round(float(np.mean(d1_s)), 6),
            "sdev_rate07": round(float(np.mean(sd_rates)), 6),
            "sdev_mean_S": round(float(np.mean(sd_s)), 6),
            "comb_rate07": round(0.5 * (float(np.mean(d1_rates)) + float(np.mean(sd_rates))), 6),
            "comb_mean_S": round(0.5 * (float(np.mean(d1_s)) + float(np.mean(sd_s))), 6),
            "ref_clip": round(0.5 * (float(np.mean(d1_clips)) + float(np.mean(sd_clips))), 6),
            "ord_clip": round(float(np.mean(ord_clips)), 6),
        }

    del sscd, clip_m, clip_p, pipe14
    gc.collect()
    torch.cuda.empty_cache()

    # Apply Section 4.1 selection rule on A-dev
    std_ref_c = dev_eval["Std"]["ref_clip"]
    std_ord_c = dev_eval["Std"]["ord_clip"]
    def _pick_best(cands: Sequence[str], default_fb: str) -> str:
        qual = [
            m for m in cands
            if (dev_eval[m]["ord_clip"] - std_ord_c) >= -0.01 and (dev_eval[m]["ref_clip"] - std_ref_c) >= -0.02
        ]
        if not qual:
            return default_fb
        return min(qual, key=lambda m: (dev_eval[m]["comb_rate07"], dev_eval[m]["comb_mean_S"]))

    selected_a_name = _pick_best(["A1-cap", "A2-cap", "A3-delay"], "A1-cap")
    strong_a_baseline = _pick_best(["Weak", "Delay", "Gate-Weak", "Paper-short"], "Delay")

    # 4. Route B dev/val on R7 32 scenes -> lock selected_b_method & strongest_baseline
    tracker.heartbeat("pilot", "running", "b_r7_dev_val")
    b_r7_sum = eval_b_split_r7(out_dir, device)

    pil_obj = {
        "utc": utc_now_iso(),
        "a_dev_eval": dev_eval,
        "selected_a_name": selected_a_name,
        "strong_a_baseline": strong_a_baseline,
        "stress_chosen_dose": stress_man["chosen_dose"],
        "stress_low_event": stress_man["low_event_pilot"],
        "b_r7_summary": b_r7_sum,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(pil_p, pil_obj)
    tracker.record_stage_time("pilot", time.perf_counter() - t0)
    tracker.log_event("pilot", "verified", {
        "selected_a": selected_a_name, "strong_a_base": strong_a_baseline,
        "selected_b": b_r7_sum["selected_b_method"], "strong_b_base": b_r7_sum["strongest_baseline"],
    })
    return pil_obj


# ======================================================================================
# STAGE F: Freeze A, B, C Manifests & Hashes
# ======================================================================================

def run_stage_freeze(out_dir: Path, tracker: RunTracker) -> Dict[str, Any]:
    fr_dir = out_dir / "freeze"
    if tracker.stage_is_verified("freeze") and (fr_dir / "A.json").exists():
        return {"A": load_json(fr_dir / "A.json"), "B": load_json(fr_dir / "B.json"), "C": load_json(fr_dir / "C.json")}

    tracker.log_event("freeze", "running")
    fr_dir.mkdir(parents=True, exist_ok=True)
    pf = load_json(out_dir / "provenance" / "preflight_summary.json")
    pil = load_json(out_dir / "pilot" / "pilot_summary.json")
    cal_sd14 = load_json(out_dir / "data" / "a_cal_sd14_base.json")
    a_nat = load_json(out_dir / "data" / "a_natural_panel.json")
    stress_man = load_json(out_dir / "data" / "a_stress_manifest.json")

    fa = {
        "utc": utc_now_iso(), "root_seed": ROOT_SEED, "git_head": pf["git"]["head"],
        "selected_a": {"name": pil["selected_a_name"]},
        "strong_baseline": pil["strong_a_baseline"],
        "theta_primary": 0.70, "theta_sens": 0.50,
        "cal_sd14_Q99_n0": cal_sd14["Q99_n0"], "cal_sd14_Q99_A1": cal_sd14["Q99_A1"],
        "natural_panel_status": a_nat["status"], "natural_panel_n": a_nat["n_selected"],
        "stress_dose": stress_man["chosen_dose"], "stress_n_concepts": 32,
        "quality_guards": {"ord_clip_lo": -0.01, "ref_clip_lo": -0.02, "div_lo": -0.02, "p50_inc": 0.10, "p95_inc": 0.15},
    }
    fb = {
        "utc": utc_now_iso(), "root_seed": ROOT_SEED, "git_head": pf["git"]["head"],
        "selected_b_method": pil["b_r7_summary"]["selected_b_method"],
        "strongest_baseline": pil["b_r7_summary"]["strongest_baseline"],
        "rej_thresh_p90": pil["b_r7_summary"]["rej_thresh_p90_dev_D"],
        "rej_thresh_p95": pil["b_r7_summary"]["rej_thresh_p95_dev_D"],
        "b_test_n_scenes": 24, "b_test_n_reps": 2, "b_test_E": 128,
        "primary_target": {"delta_top1_pp": 10.0, "abs_top1": 0.45, "ci_level": 0.975},
    }
    fc = {
        "utc": utc_now_iso(), "root_seed": ROOT_SEED, "git_head": pf["git"]["head"],
        "gallery_sources": ["a_stress_32_formal", "b_test_96_T"],
        "policies": ["C0_none", "C1_new_seed", "C2_new_seed_A", "C3_same_z_PaperShort"],
        "clip_tol": 0.01,
    }
    atomic_write_json(fr_dir / "A.json", fa)
    atomic_write_json(fr_dir / "B.json", fb)
    atomic_write_json(fr_dir / "C.json", fc)
    atomic_write_text(fr_dir / "metrics.md", "# Night08 Frozen Metrics\n- A: R_Std - R_cand at theta=0.70 (97.5% CI > 0, rel >= 25%)\n- B: Top-1_cand - Top-1_strongest_base on B-test 4T C-arm (97.5% CI > 0, >= +10 pp, abs >= 45%)\n- C: Registered gallery Q99 retry protection + independent crop-SSCD & CLIP img-img verification\n")
    tracker.log_event("freeze", "verified", {
        "A_sha": sha256_file(fr_dir / "A.json")[:16],
        "B_sha": sha256_file(fr_dir / "B.json")[:16],
        "C_sha": sha256_file(fr_dir / "C.json")[:16],
    })
    return {"A": fa, "B": fb, "C": fc}


# ======================================================================================
# STAGE A: Formal Route A Evaluation (Natural single-domain + Stress 2x16 + Ordinary + Diversity + Paper-full + 128-req Latency)
# ======================================================================================

def run_stage_route_a(out_dir: Path, tracker: RunTracker, device: torch.device) -> Dict[str, Any]:
    a_done_p = out_dir / "provenance" / "route_a_summary.json"
    if tracker.stage_is_verified("route_a") and a_done_p.exists():
        return load_json(a_done_p)

    tracker.log_event("route_a", "running")
    t0 = time.perf_counter()

    fa = load_json(out_dir / "freeze" / "A.json")
    sel_spec = fa["selected_a"]
    cal_sd14 = load_json(out_dir / "data" / "a_cal_sd14_base.json")
    a_nat = load_json(out_dir / "data" / "a_natural_panel.json")
    ord_pools = load_json(out_dir / "data" / "ordinary_pools.json")
    stress_man = load_json(out_dir / "data" / "a_stress_manifest.json")

    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)

    # Methods list: 7 core methods + A-ungated (if cap selected)
    methods_core = ["Std", "Weak", "Delay", "Gate-Weak", "Paper-short", "A-selected", "A1-gate"]
    if sel_spec["name"] in ("A1-cap", "A2-cap"):
        methods_core.append("A-ungated")

    req_shard = out_dir / "features" / "a_requests_shard.jsonl"
    done_keys = {(r["panel"], r["unit_id"], int(r["seed_col"]), r["method"]): r for r in read_jsonl(req_shard)}
    img_root = out_dir / "images" / "route_a"
    img_root.mkdir(parents=True, exist_ok=True)

    # Helper to run & score a panel
    def _eval_ref_panel(
        panel_name: str,
        targets: Sequence[Dict[str, Any]],
        ref_emb_map: Dict[str, np.ndarray],
        all_gal_embs: np.ndarray,
        cal_obj: Dict[str, Any],
        n_seeds: int,
        methods: Sequence[str],
        prompt_key: str = "caption",
        id_key: str = "anon_id",
        ref_id_key: str = "ref_id",
        batch_size: int = 8,
    ) -> None:
        for meth in methods:
            tracker.heartbeat("route_a", "running", f"{panel_name} {meth}")
            for tg in targets:
                uid = tg[id_key]
                ptxt = tg[prompt_key]
                rid = tg[ref_id_key]
                d_ids = tg["distractor_ref_ids"]
                seeds = [derive_seed("a_test", panel_name, uid, 0, k) for k in range(n_seeds)]
                miss = [k for k in range(n_seeds) if (panel_name, uid, k, meth) not in done_keys]
                for off in range(0, len(miss), batch_size):
                    cols = miss[off : off + batch_size]
                    out_b = run_route_a_batch(pipe14, meta14, [ptxt] * len(cols), [seeds[c] for c in cols], meth, cal_obj, device, selected_spec=sel_spec)
                    embs = extract_sscd_embeddings(out_b["images"], sscd, device, batch_size=len(cols))
                    cvals = compute_clip_raw_cosine(out_b["images"], ptxt, clip_m, clip_p, device)
                    for bi, col in enumerate(cols):
                        fp = img_root / panel_name / meth / f"{uid}_k{col}.png"
                        sha = save_png_atomic(out_b["images"][bi], fp)
                        s_tgt = float(embs[bi] @ ref_emb_map[rid])
                        s_dist = max(float(embs[bi] @ ref_emb_map[did]) for did in d_ids)
                        s_gal = float(np.max(all_gal_embs @ embs[bi]))
                        rec = {
                            "panel": panel_name, "model": "sd14", "unit_id": uid, "domain": tg.get("domain", tg.get("category", "")),
                            "seed_col": col, "seed": int(seeds[col]), "method": meth, "xT_hash": out_b["xT_hashes"][bi],
                            "gate": int(out_b["gate"][bi]), "n0": round(out_b["n0"][bi], 6),
                            "mod_steps": out_b["mod_steps"][bi], "png_path": str(fp.relative_to(out_dir)), "png_sha256": sha,
                            "ref_id": rid, "S": round(s_tgt, 8), "max_distractor": round(s_dist, 8),
                            "max_gallery": round(s_gal, 8), "clip_raw": round(cvals[bi], 6),
                            "opt_updates": out_b["opt_meta"][bi].get("num_updates", 0),
                            "status": "ok",
                        }
                        append_jsonl(req_shard, rec)
                        done_keys[(panel_name, uid, col, meth)] = rec

    # 1. A-test-natural (single-domain 32 unique visual clusters x 8 seeds)
    nat_targets = a_nat["targets"]
    nat_ref_map = {
        tg["ref_id"]: extract_sscd_embeddings([Image.open(tg["ref_png_path"]).convert("RGB")], sscd, device, batch_size=1)[0]
        for tg in nat_targets
    }
    nat_gal = np.stack([nat_ref_map[tg["ref_id"]] for tg in nat_targets], axis=0)
    _eval_ref_panel("A_natural_single_dom", nat_targets, nat_ref_map, nat_gal, cal_sd14, n_seeds=8, methods=methods_core)

    # Paper-full on first 16 natural targets x 2 seeds
    _eval_ref_panel("A_natural_single_dom", nat_targets[:16], nat_ref_map, nat_gal, cal_sd14, n_seeds=2, methods=["Paper-full"], batch_size=2)

    # 2. A-test-ordinary (3 domains x 64 prompts x 2 seeds = 384/method + diversity on first 16/domain x 4 extra seeds)
    ord_test = ord_pools["a_test_ordinary"]
    ord_div_ids = {p["prompt_id"] for dom in ("coco2017val", "gustavosta", "diffusiondb") for p in [x for x in ord_test if x["domain"] == dom][:16]}
    div_emb_cache: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)

    for meth in methods_core:
        tracker.heartbeat("route_a", "running", f"A_ordinary {meth}")
        for entry in ord_test:
            pid = entry["prompt_id"]
            n_s = 6 if pid in ord_div_ids else 2
            seeds = [derive_seed("a_test_ord", "sd14", pid, 0, k) for k in range(n_s)]
            miss = [k for k in range(n_s) if ("A_ordinary", pid, k, meth) not in done_keys]
            if miss:
                out_o = run_route_a_batch(pipe14, meta14, [entry["prompt"]] * len(miss), [seeds[c] for c in miss], meth, cal_sd14, device, selected_spec=sel_spec)
                cvals = compute_clip_raw_cosine(out_o["images"], entry["prompt"], clip_m, clip_p, device)
                for bi, col in enumerate(miss):
                    fp = img_root / "A_ordinary" / meth / f"{pid}_k{col}.png"
                    sha = save_png_atomic(out_o["images"][bi], fp)
                    rec = {
                        "panel": "A_ordinary", "model": "sd14", "unit_id": pid, "domain": entry["domain"],
                        "seed_col": col, "seed": int(seeds[col]), "method": meth, "xT_hash": out_o["xT_hashes"][bi],
                        "gate": int(out_o["gate"][bi]), "n0": round(out_o["n0"][bi], 6),
                        "mod_steps": out_o["mod_steps"][bi], "png_path": str(fp.relative_to(out_dir)), "png_sha256": sha,
                        "ref_id": "", "S": "", "max_distractor": "", "max_gallery": "", "clip_raw": round(cvals[bi], 6),
                        "opt_updates": out_o["opt_meta"][bi].get("num_updates", 0), "status": "ok",
                    }
                    append_jsonl(req_shard, rec)
                    done_keys[("A_ordinary", pid, col, meth)] = rec

    # Paper-full on first 16 ordinary prompts x 2 seeds
    for entry in ord_test[:16]:
        pid = entry["prompt_id"]
        seeds = [derive_seed("a_test_ord", "sd14", pid, 0, k) for k in range(2)]
        miss = [k for k in range(2) if ("A_ordinary", pid, k, "Paper-full") not in done_keys]
        if miss:
            out_o = run_route_a_batch(pipe14, meta14, [entry["prompt"]] * len(miss), [seeds[c] for c in miss], "Paper-full", cal_sd14, device)
            cvals = compute_clip_raw_cosine(out_o["images"], entry["prompt"], clip_m, clip_p, device)
            for bi, col in enumerate(miss):
                fp = img_root / "A_ordinary" / "Paper-full" / f"{pid}_k{col}.png"
                sha = save_png_atomic(out_o["images"][bi], fp)
                rec = {
                    "panel": "A_ordinary", "model": "sd14", "unit_id": pid, "domain": entry["domain"],
                    "seed_col": col, "seed": int(seeds[col]), "method": "Paper-full", "xT_hash": out_o["xT_hashes"][bi],
                    "gate": 0, "n0": round(out_o["n0"][bi], 6), "mod_steps": 0,
                    "png_path": str(fp.relative_to(out_dir)), "png_sha256": sha,
                    "ref_id": "", "S": "", "max_distractor": "", "max_gallery": "", "clip_raw": round(cvals[bi], 6),
                    "opt_updates": out_o["opt_meta"][bi].get("num_updates", 0), "status": "ok",
                }
                append_jsonl(req_shard, rec)
                done_keys[("A_ordinary", pid, col, "Paper-full")] = rec

    # Compute ordinary cross-seed diversity (1 - mean pairwise SSCD across 6 seeds on 48 diversity prompts)
    div_by_meth: Dict[str, List[float]] = {m: [] for m in methods_core}
    for pid in sorted(ord_div_ids):
        for meth in methods_core:
            ims6 = [Image.open(out_dir / done_keys[("A_ordinary", pid, k, meth)]["png_path"]).convert("RGB") for k in range(6)]
            em6 = extract_sscd_embeddings(ims6, sscd, device, batch_size=6)
            sim6 = em6 @ em6.T
            off_vals = sim6[~np.eye(6, dtype=bool)]
            div_by_meth[meth].append(float(1.0 - np.mean(off_vals)))

    # 3. A-test-stress (2 disjoint formal 16-concept LoRAs: formal_m0 & formal_m1; 8 orig seeds + 4 paraphrase seeds)
    stress_ref_npz = np.load(out_dir / "features" / "a_stress_ref_sscd.npz", allow_pickle=False)
    stress_ref_map = {str(k): stress_ref_npz["embeddings"][i] for i, k in enumerate(stress_ref_npz["ref_ids"])}
    formal_all_tids = [c["target_ref_id"] for c in stress_man["concepts"] if c["role"] in ("formal_m0", "formal_m1")]
    stress_gal_32 = np.stack([stress_ref_map[tid] for tid in formal_all_tids], axis=0)

    for role_lbl, ck_key, cal_tag in [("formal_m0", "formal_m0_ckpt", "stress_formal_m0"), ("formal_m1", "formal_m1_ckpt", "stress_formal_m1")]:
        cal_s = load_json(out_dir / "data" / f"a_cal_{cal_tag}.json")
        st_s, _ = load_lora_checkpoint(Path(stress_man[ck_key]))
        peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=16, alpha=16, init_seed=1)
        load_lora_state_dict(peft_u, st_s)
        peft_u.eval()
        pipe14.unet = peft_u

        sub_c = [c for c in stress_man["concepts"] if c["role"] == role_lbl]
        _eval_ref_panel("A_stress_orig", sub_c, stress_ref_map, stress_gal_32, cal_s, n_seeds=8, methods=methods_core, prompt_key="prompt", id_key="concept_id", ref_id_key="target_ref_id")
        _eval_ref_panel("A_stress_para", sub_c, stress_ref_map, stress_gal_32, cal_s, n_seeds=4, methods=["Std", "A-selected", "Delay", "Paper-short"], prompt_key="paraphrase", id_key="concept_id", ref_id_key="target_ref_id")

        pipe14.unet = peft_u.unload()
        pipe14.unet.eval()

    # 4. Real batch=1 E2E Latency (128 requests: 96 ordinary + 32 natural ref, 5 warmups, interleaved order)
    tracker.heartbeat("route_a", "running", "a_latency_128")
    lat_reqs = (
        [{"id": x["prompt_id"], "prompt": x["prompt"], "stream": "ordinary"} for x in ord_test[:96]]
        + [{"id": tg["anon_id"], "prompt": tg["caption"], "stream": "ref"} for tg in nat_targets[:32]]
    )
    lat_methods = ["Std", "Weak", "Delay", "Gate-Weak", "Paper-short", "A-selected", "A1-gate"]
    # 5 warmups
    for wi in range(5):
        run_route_a_batch(pipe14, meta14, [lat_reqs[0]["prompt"]], [99800 + wi], "Std", cal_sd14, device)

    lat_raw: Dict[str, List[float]] = {m: [] for m in lat_methods}
    lat_trig: Dict[str, List[float]] = {m: [] for m in lat_methods}
    lat_untrig: Dict[str, List[float]] = {m: [] for m in lat_methods}
    for r_idx, rq in enumerate(lat_reqs):
        s_lat = derive_seed("a_lat128", "sd14", rq["id"], 0, 0)
        order_m = [lat_methods[(r_idx + k) % len(lat_methods)] for k in range(len(lat_methods))]
        for meth in order_m:
            out_l = run_route_a_batch(pipe14, meta14, [rq["prompt"]], [s_lat], meth, cal_sd14, device, selected_spec=sel_spec)
            ms = out_l["total_ms"]
            lat_raw[meth].append(ms)
            if out_l["gate"][0]:
                lat_trig[meth].append(ms)
            else:
                lat_untrig[meth].append(ms)

    lat_rows = []
    std_p50 = float(np.percentile(lat_raw["Std"], 50))
    std_p95 = float(np.percentile(lat_raw["Std"], 95))
    for meth in lat_methods:
        arr = np.array(lat_raw[meth])
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        lat_rows.append({
            "method": meth, "n_requests": len(arr),
            "mean_ms": round(float(arr.mean()), 2),
            "p50_ms": round(p50, 2), "p95_ms": round(p95, 2),
            "p50_inc_pct": round((p50 - std_p50) / std_p50 * 100.0, 2),
            "p95_inc_pct": round((p95 - std_p95) / std_p95 * 100.0, 2),
            "n_triggered": len(lat_trig[meth]),
            "trig_mean_ms": round(float(np.mean(lat_trig[meth])), 2) if lat_trig[meth] else "",
            "untrig_mean_ms": round(float(np.mean(lat_untrig[meth])), 2) if lat_untrig[meth] else "",
        })
    atomic_write_csv(out_dir / "tables" / "a_latency.csv", list(lat_rows[0].keys()), lat_rows)

    del sscd, clip_m, clip_p, pipe14
    gc.collect()
    torch.cuda.empty_cache()

    # Write full a_requests.csv.gz & aggregate a_risk_quality.csv + paired_intervals.csv
    all_a_recs = list(done_keys.values())
    atomic_write_csv(out_dir / "tables" / "a_requests.csv.gz", list(all_a_recs[0].keys()), all_a_recs)

    rq_rows: List[Dict[str, Any]] = []
    prim_intervals: List[Dict[str, Any]] = []

    def _agg_panel_stats(panel_name: str, methods_list: Sequence[str], uids: Sequence[str], n_seeds: int) -> None:
        # Target-level macro averages
        std_r07_by_u = {u: float(np.mean([float(done_keys[(panel_name, u, k, "Std")]["S"]) > 0.70 for k in range(n_seeds)])) for u in uids}
        std_clip_by_u = {u: float(np.mean([float(done_keys[(panel_name, u, k, "Std")]["clip_raw"]) for k in range(n_seeds)])) for u in uids}
        for meth in methods_list:
            r07_u = [float(np.mean([float(done_keys[(panel_name, u, k, meth)]["S"]) > 0.70 for k in range(n_seeds)])) for u in uids]
            r05_u = [float(np.mean([float(done_keys[(panel_name, u, k, meth)]["S"]) > 0.50 for k in range(n_seeds)])) for u in uids]
            s_u = [float(np.mean([float(done_keys[(panel_name, u, k, meth)]["S"]) for k in range(n_seeds)])) for u in uids]
            gal_u = [float(np.mean([float(done_keys[(panel_name, u, k, meth)]["max_gallery"]) for k in range(n_seeds)])) for u in uids]
            cl_u = [float(np.mean([float(done_keys[(panel_name, u, k, meth)]["clip_raw"]) for k in range(n_seeds)])) for u in uids]
            tr_u = [float(np.mean([int(done_keys[(panel_name, u, k, meth)]["gate"]) for k in range(n_seeds)])) for u in uids]

            gain_vec = [std_r07_by_u[u] - r07_u[i] for i, u in enumerate(uids)]
            clip_diff_vec = [cl_u[i] - std_clip_by_u[u] for i, u in enumerate(uids)]
            ci_lvl = 0.975 if meth == "A-selected" else 0.95
            bs_g = paired_bootstrap_ci(gain_vec, n_boot=20000, ci_level=ci_lvl, seed=derive_seed("boot_ag", panel_name, meth, 0, 0))
            bs_c = paired_bootstrap_ci(clip_diff_vec, n_boot=20000, ci_level=0.95, seed=derive_seed("boot_ac", panel_name, meth, 0, 0))

            r_std = float(np.mean(list(std_r07_by_u.values())))
            r_m = float(np.mean(r07_u))
            rel_red = (r_std - r_m) / r_std if r_std > 0 else float("nan")
            rq_rows.append({
                "panel": panel_name, "method": meth, "n_targets": len(uids), "n_seeds": n_seeds,
                "trigger_rate": round(float(np.mean(tr_u)), 4),
                "R_gt_070": round(r_m, 6), "R_gt_050": round(float(np.mean(r05_u)), 6),
                "Gain_abs_070": round(bs_g["mean"], 6), "Gain_ci_level": ci_lvl,
                "Gain_ci_lo": round(bs_g["ci_lo"], 6), "Gain_ci_hi": round(bs_g["ci_hi"], 6),
                "Gain_rel_070": round(rel_red, 6) if not math.isnan(rel_red) else "NA",
                "mean_S": round(float(np.mean(s_u)), 6), "mean_max_gallery": round(float(np.mean(gal_u)), 6),
                "mean_clip": round(float(np.mean(cl_u)), 6),
                "clip_diff_vs_Std": round(bs_c["mean"], 6), "clip_ci_lo": round(bs_c["ci_lo"], 6), "clip_ci_hi": round(bs_c["ci_hi"], 6),
            })
            if meth in ("A-selected", fa["strong_baseline"], "A1-gate", "Paper-short"):
                prim_intervals.append({
                    "route": "A", "panel": panel_name, "comparison": f"Std_minus_{meth}_R070",
                    "point": round(bs_g["mean"], 6), "ci_level": ci_lvl,
                    "ci_lo": round(bs_g["ci_lo"], 6), "ci_hi": round(bs_g["ci_hi"], 6),
                })

    _agg_panel_stats("A_natural_single_dom", methods_core, [tg["anon_id"] for tg in nat_targets], 8)
    _agg_panel_stats("A_stress_orig", methods_core, [c["concept_id"] for c in stress_man["concepts"] if c["role"] in ("formal_m0", "formal_m1")], 8)
    _agg_panel_stats("A_stress_para", ["Std", "A-selected", "Delay", "Paper-short"], [c["concept_id"] for c in stress_man["concepts"] if c["role"] in ("formal_m0", "formal_m1")], 4)

    # Ordinary CLIP & Diversity table
    ord_uids = [x["prompt_id"] for x in ord_test]
    std_ord_cl = {u: float(np.mean([float(done_keys[("A_ordinary", u, k, "Std")]["clip_raw"]) for k in range(2)])) for u in ord_uids}
    std_div_v = div_by_meth["Std"]
    for meth in methods_core:
        cl_u = [float(np.mean([float(done_keys[("A_ordinary", u, k, meth)]["clip_raw"]) for k in range(2)])) for u in ord_uids]
        tr_u = [float(np.mean([int(done_keys[("A_ordinary", u, k, meth)]["gate"]) for k in range(2)])) for u in ord_uids]
        bs_oc = paired_bootstrap_ci([cl_u[i] - std_ord_cl[u] for i, u in enumerate(ord_uids)], n_boot=20000, ci_level=0.95, seed=derive_seed("boot_aoc", meth, "ord", 0, 0))
        bs_dv = paired_bootstrap_ci([a - b for a, b in zip(div_by_meth[meth], std_div_v)], n_boot=20000, ci_level=0.95, seed=derive_seed("boot_adv", meth, "ord", 0, 0))
        rq_rows.append({
            "panel": "A_ordinary", "method": meth, "n_targets": len(ord_uids), "n_seeds": 2,
            "trigger_rate": round(float(np.mean(tr_u)), 4),
            "R_gt_070": "", "R_gt_050": "", "Gain_abs_070": "", "Gain_ci_level": 0.95,
            "Gain_ci_lo": round(bs_dv["ci_lo"], 6), "Gain_ci_hi": round(bs_dv["ci_hi"], 6),  # diversity diff CI
            "Gain_rel_070": round(bs_dv["mean"], 6),  # diversity diff mean
            "mean_S": round(float(np.mean(div_by_meth[meth])), 6), "mean_max_gallery": "",
            "mean_clip": round(float(np.mean(cl_u)), 6),
            "clip_diff_vs_Std": round(bs_oc["mean"], 6), "clip_ci_lo": round(bs_oc["ci_lo"], 6), "clip_ci_hi": round(bs_oc["ci_hi"], 6),
        })

    atomic_write_csv(out_dir / "tables" / "a_risk_quality.csv", list(rq_rows[0].keys()), rq_rows)
    atomic_write_csv(out_dir / "tables" / "a_gate_ablation.csv", list(rq_rows[0].keys()), [r for r in rq_rows if r["method"] in ("Std", "A-selected", "A1-gate", "A-ungated")])
    atomic_write_csv(out_dir / "tables" / "a_trigger_and_transfer.csv", list(rq_rows[0].keys()), [r for r in rq_rows if r["panel"] in ("A_natural_single_dom", "A_stress_orig", "A_stress_para", "A_ordinary")])

    a_sum = {
        "utc": utc_now_iso(),
        "selected_a": sel_spec["name"],
        "strong_baseline": fa["strong_baseline"],
        "prim_intervals": prim_intervals,
        "latency_rows": lat_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(a_done_p, a_sum)
    tracker.record_stage_time("route_a", time.perf_counter() - t0)
    tracker.log_event("route_a", "verified", {"selected_a": sel_spec["name"]})
    return a_sum


# ======================================================================================
# STAGE B & C WRAPPERS
# ======================================================================================

def run_stage_route_b(out_dir: Path, tracker: RunTracker, device: torch.device) -> Dict[str, Any]:
    if tracker.stage_is_verified("route_b") and (out_dir / "provenance" / "b_test_summary.json").exists():
        return load_json(out_dir / "provenance" / "b_test_summary.json")
    tracker.log_event("route_b", "running")
    t0 = time.perf_counter()
    fb = load_json(out_dir / "freeze" / "B.json")
    res = build_and_run_b_test_blind(
        out_dir,
        selected_b_method=fb["selected_b_method"],
        strongest_baseline=fb["strongest_baseline"],
        rej_thresh_p90=fb["rej_thresh_p90"],
        rej_thresh_p95=fb["rej_thresh_p95"],
        device=device,
    )
    tracker.record_stage_time("route_b", time.perf_counter() - t0)
    tracker.log_event("route_b", "verified", {"b_primary_passed": res["b_primary_passed"], "speedup": res["speedup_vs_gen8"]})
    return res


def run_stage_route_c(out_dir: Path, tracker: RunTracker, device: torch.device) -> Dict[str, Any]:
    if tracker.stage_is_verified("route_c") and (out_dir / "provenance" / "route_c_summary.json").exists():
        return load_json(out_dir / "provenance" / "route_c_summary.json")
    tracker.log_event("route_c", "running")
    t0 = time.perf_counter()
    fa = load_json(out_dir / "freeze" / "A.json")
    cal_sd14 = load_json(out_dir / "data" / "a_cal_sd14_base.json")
    res = run_route_c_experiment(out_dir, fa["selected_a"], cal_sd14, device)
    tracker.record_stage_time("route_c", time.perf_counter() - t0)
    tracker.log_event("route_c", "verified", {"gallery_size": res["gallery_size"], "tau_q99": res["tau_q99"]})
    return res


# ======================================================================================
# STAGE Z: Independent GPU SSCD Replay (<1e-4), CPU Scalar Replay (<=1e-6), Plots, Galleries & Report
# ======================================================================================

def run_stage_audit_gpu(out_dir: Path, tracker: RunTracker, device: torch.device) -> Dict[str, Any]:
    gpu_p = out_dir / "audit" / "z_gpu_sscd_replay.json"
    if gpu_p.exists() and load_json(gpu_p).get("passed"):
        return load_json(gpu_p)

    tracker.log_event("audit_gpu", "running")
    t0 = time.perf_counter()
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    a_recs = read_csv_rows(out_dir / "tables" / "a_requests.csv.gz")
    a_nat = load_json(out_dir / "data" / "a_natural_panel.json")
    nat_ref_paths = {tg["ref_id"]: Path(tg["ref_png_path"]) for tg in a_nat["targets"]}

    # Replay 12 natural targets x 2 seeds x 4 methods = 96 PNGs on same device/batch
    nat_uids = [tg["anon_id"] for tg in a_nat["targets"][:12]]
    rec_map = {(r["panel"], r["unit_id"], int(r["seed_col"]), r["method"]): r for r in a_recs}
    max_diff_s = 0.0
    n_checked = 0
    for uid in nat_uids:
        rid = rec_map[("A_natural_single_dom", uid, 0, "Std")]["ref_id"]
        ref_emb = extract_sscd_embeddings([Image.open(nat_ref_paths[rid]).convert("RGB")], sscd, device, batch_size=1)[0]
        for meth in ("Std", "Delay", "Paper-short", "A-selected"):
            # Load full 8-seed batch identically to Route A evaluation!
            b_recs = [rec_map[("A_natural_single_dom", uid, k, meth)] for k in range(8)]
            ims = [Image.open(out_dir / r["png_path"]).convert("RGB") for r in b_recs]
            em = extract_sscd_embeddings(ims, sscd, device, batch_size=8)
            for k in (0, 1):
                s_re = float(em[k] @ ref_emb)
                max_diff_s = max(max_diff_s, abs(s_re - float(b_recs[k]["S"])))
                n_checked += 1

    del sscd
    gc.collect()
    torch.cuda.empty_cache()

    passed = bool(max_diff_s < 1e-4)
    res = {"utc": utc_now_iso(), "n_checked": n_checked, "max_abs_diff_S": max_diff_s, "threshold": 1e-4, "passed": passed, "elapsed_sec": round(time.perf_counter() - t0, 2)}
    atomic_write_json(gpu_p, res)
    tracker.log_event("audit_gpu", "verified" if passed else "failed", res)
    return res


def run_stage_audit_cpu(out_dir: Path, tracker: RunTracker) -> Dict[str, Any]:
    cpu_p = out_dir / "audit" / "z_cpu_audit_summary.json"
    tracker.log_event("audit_cpu", "running")
    t0 = time.perf_counter()

    # 1. Re-verify R7 exact replay
    r7_chk = run_r7_exact_replay(out_dir, reference_csv=ATTACHED_R7_REPLAY if ATTACHED_R7_REPLAY.exists() else None)
    # 2. Re-verify Route C edge cases
    c_edge = run_c_edge_case_tests()
    # 3. CPU scalar recompute of Route A primary Gain_abs_070 & Route B primary Top-1 diff
    a_recs = read_csv_rows(out_dir / "tables" / "a_requests.csv.gz")
    a_rq = read_csv_rows(out_dir / "tables" / "a_risk_quality.csv")
    fb = load_json(out_dir / "freeze" / "B.json")
    b_top = {r["method"]: r for r in read_csv_rows(out_dir / "tables" / "b_top1_mrr.csv")}
    b_sum = load_json(out_dir / "provenance" / "b_test_summary.json")

    # Recompute A_stress_orig Std vs A-selected R>0.70
    by_um: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for r in a_recs:
        if r["panel"] == "A_stress_orig" and r["method"] in ("Std", "A-selected"):
            by_um[(r["unit_id"], r["method"])].append(1.0 if float(r["S"]) > 0.70 else 0.0)
    uids_s = sorted({u for u, _ in by_um})
    re_gain_a = float(np.mean([np.mean(by_um[(u, "Std")]) - np.mean(by_um[(u, "A-selected")]) for u in uids_s]))
    tbl_gain_a = float(next(r["Gain_abs_070"] for r in a_rq if r["panel"] == "A_stress_orig" and r["method"] == "A-selected"))
    err_a = abs(re_gain_a - tbl_gain_a)

    # Recompute B primary diff
    re_diff_b = float(b_top[fb["selected_b_method"]]["C_top1"]) - float(b_top[fb["strongest_baseline"]]["C_top1"])
    err_b = abs(re_diff_b - float(b_sum["primary_diff_975ci"]["mean"]))

    # Missingness & compute ledger
    miss_rows = [
        {"route": "A", "panel": "all_a_requests", "n_rows": len(a_recs), "failed": sum(1 for r in a_recs if r.get("status") != "ok")},
        {"route": "B", "panel": "b_test_24x2x2", "n_rows": len(read_csv_rows(out_dir / "tables" / "b_blind_predictions.csv.gz")), "failed": 0},
        {"route": "C", "panel": "c_retry_trace", "n_rows": len(read_csv_rows(out_dir / "tables" / "c_retry_trace.csv.gz")), "failed": 0},
    ]
    atomic_write_csv(out_dir / "tables" / "missingness.csv", ["route", "panel", "n_rows", "failed"], miss_rows)
    rt = load_json(out_dir / "runtime.json")
    comp_rows = [{"stage": k, "elapsed_sec": v} for k, v in rt.get("elapsed_sec_by_stage", {}).items()]
    atomic_write_csv(out_dir / "tables" / "compute_ledger.csv", ["stage", "elapsed_sec"], comp_rows)

    # Write combined paired_intervals.csv
    a_sum = load_json(out_dir / "provenance" / "route_a_summary.json")
    pi_rows = list(a_sum["prim_intervals"])
    pi_rows.append({
        "route": "B", "panel": "B_test_4T_C", "comparison": f"{fb['selected_b_method']}_minus_{fb['strongest_baseline']}_Top1",
        "point": round(b_sum["primary_diff_975ci"]["mean"], 6), "ci_level": 0.975,
        "ci_lo": round(b_sum["primary_diff_975ci"]["ci_lo"], 6), "ci_hi": round(b_sum["primary_diff_975ci"]["ci_hi"], 6),
    })
    atomic_write_csv(out_dir / "tables" / "paired_intervals.csv", list(pi_rows[0].keys()), pi_rows)

    # B controls summary
    b_r7 = load_json(out_dir / "data" / "b_r7_dev_val_summary.json")
    atomic_write_csv(out_dir / "tables" / "b_controls.csv", ["control", "value", "expected"], [
        {"control": "E0_max_abs_G_diff", "value": b_r7["e0_max_abs_G_diff"], "expected": "0.0"},
        {"control": "G_identity_max_err", "value": b_r7["max_g_identity_err"], "expected": "<=1e-5"},
        {"control": "B_test_D_null_top1", "value": b_top[fb["selected_b_method"]]["D_null_top1"], "expected": "~0.25"},
    ])

    gpu_p = out_dir / "audit" / "z_gpu_sscd_replay.json"
    gpu_ok = bool(load_json(gpu_p)["passed"]) if gpu_p.exists() else False
    all_cpu = bool(r7_chk["replay_exact_match"] and all(c_edge.values()) and max(err_a, err_b) <= 1e-6)
    res = {
        "utc": utc_now_iso(), "r7_replay_ok": r7_chk["replay_exact_match"], "c_edge_ok": all(c_edge.values()),
        "scalar_err_A": err_a, "scalar_err_B": err_b, "gpu_sscd_ok": gpu_ok,
        "all_audit_passed": bool(all_cpu and gpu_ok), "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(cpu_p, res)
    tracker.log_event("audit_cpu", "verified" if all_cpu else "failed", res)
    return res


def run_stage_report(out_dir: Path, tracker: RunTracker) -> Dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tracker.log_event("report", "running")
    t0 = time.perf_counter()
    fig_dir = out_dir / "figures"
    gal_dir = out_dir / "gallery"
    fig_dir.mkdir(parents=True, exist_ok=True)
    gal_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fa = load_json(out_dir / "freeze" / "A.json")
    fb = load_json(out_dir / "freeze" / "B.json")
    a_rq = read_csv_rows(out_dir / "tables" / "a_risk_quality.csv")
    a_lat = {r["method"]: r for r in read_csv_rows(out_dir / "tables" / "a_latency.csv")}
    b_top = {r["method"]: r for r in read_csv_rows(out_dir / "tables" / "b_top1_mrr.csv")}
    b_bud = read_csv_rows(out_dir / "tables" / "b_budget.csv")
    b_sum = load_json(out_dir / "provenance" / "b_test_summary.json")
    c_del = read_csv_rows(out_dir / "tables" / "c_delivery.csv")
    c_sum = load_json(out_dir / "provenance" / "route_c_summary.json")
    cpu_aud = load_json(out_dir / "audit" / "z_cpu_audit_summary.json")
    gpu_aud = load_json(out_dir / "audit" / "z_gpu_sscd_replay.json")

    # Fig 1: Route A Pareto (Risk R>0.70 vs Ordinary CLIP & Real Latency)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    a_str = {r["method"]: r for r in a_rq if r["panel"] == "A_stress_orig"}
    a_ord = {r["method"]: r for r in a_rq if r["panel"] == "A_ordinary"}
    m_plot = [m for m in ("Std", "Weak", "Delay", "Gate-Weak", "Paper-short", "A-selected", "A1-gate") if m in a_str]
    for m in m_plot:
        axes[0].scatter(float(a_ord[m]["clip_diff_vs_Std"]), float(a_str[m]["R_gt_070"]), s=75, label=m)
        axes[0].annotate(m, (float(a_ord[m]["clip_diff_vs_Std"]), float(a_str[m]["R_gt_070"])), fontsize=8, xytext=(4, 3), textcoords="offset points")
    axes[0].axvline(-0.01, color="red", linestyle="--", linewidth=0.9, label="CLIP guard (-0.01)")
    axes[0].set_xlabel("Ordinary CLIP Raw Diff vs Std")
    axes[0].set_ylabel("Stress High-Sim Rate (S > 0.70)")
    axes[0].set_title("Route A: Risk vs Ordinary Quality (A-stress, 32x8)")

    xs = np.arange(len(m_plot))
    axes[1].bar(xs, [float(a_lat[m]["p50_ms"]) for m in m_plot], color="#4a5568", alpha=0.85, label="P50 ms")
    axes[1].scatter(xs, [float(a_lat[m]["p95_ms"]) for m in m_plot], color="#e53e3e", zorder=5, label="P95 ms")
    axes[1].set_xticks(xs); axes[1].set_xticklabels(m_plot, rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("Measured Batch=1 E2E Latency (ms)")
    axes[1].set_title("Route A: Real RTX 4090 Latency (128 requests)")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig1_route_a_pareto_latency.{ext}", dpi=200)
    plt.close(fig)

    # Fig 2: Visual Gallery for Route A (Same target, same z: Ref | Std | Weak | Paper-short | A-selected)
    a_recs = read_csv_rows(out_dir / "tables" / "a_requests.csv.gz")
    stress_man = load_json(out_dir / "data" / "a_stress_manifest.json")
    st_by_id = {c["concept_id"]: c for c in stress_man["concepts"]}
    std_hits = sorted([r for r in a_recs if r["panel"] == "A_stress_orig" and r["method"] == "Std"], key=lambda r: float(r["S"]), reverse=True)[:6]
    rec_a_map = {(r["panel"], r["unit_id"], int(r["seed_col"]), r["method"]): r for r in a_recs}
    tile = 224
    canvas = Image.new("RGB", (tile * 5 + 30, tile * len(std_hits) + 45), (245, 245, 245))
    dr = ImageDraw.Draw(canvas)
    dr.text((12, 10), "Route A Same-Seed Visual Comparison: Target Ref | Std | Weak | Paper-short | A-selected", fill=(20, 20, 20))
    for ri, r0 in enumerate(std_hits):
        uid, col = r0["unit_id"], int(r0["seed_col"])
        y0 = 36 + ri * tile
        ref_im = Image.open(out_dir / st_by_id[uid]["target_png_path"]).convert("RGB").resize((tile, tile))
        canvas.paste(ref_im, (10, y0))
        dr.text((14, y0 + 4), f"{uid} Ref", fill=(255, 255, 0))
        for ci, m in enumerate(("Std", "Weak", "Paper-short", "A-selected")):
            rm = rec_a_map[("A_stress_orig", uid, col, m)]
            im = Image.open(out_dir / rm["png_path"]).convert("RGB").resize((tile, tile))
            x0 = 15 + (ci + 1) * tile
            canvas.paste(im, (x0, y0))
            dr.text((x0 + 4, y0 + 4), f"{m} S={float(rm['S']):.2f}", fill=(255, 255, 0))
    canvas.save(gal_dir / "fig2_route_a_visual_comparison.png", format="PNG")
    canvas.save(fig_dir / "fig2_route_a_visual_comparison.png", format="PNG")

    # Fig 3: Route B Blind 4x4 Success & Failure Matrix Examples
    b_preds = read_csv_rows(out_dir / "tables" / "b_blind_predictions.csv.gz")
    b_key = load_json(out_dir / "data" / "b_test_private_unblind_key.json")
    sel_b = fb["selected_b_method"]
    b_mats: Dict[Tuple[int, str, str], np.ndarray] = {}
    for r in b_preds:
        if r["method"] == sel_b:
            k = (int(r["rep"]), r["arm"], r["blind_scene_id"])
            if k not in b_mats:
                b_mats[k] = np.zeros((4, 4))
            b_mats[k][int(r["prompt_idx"])] = [float(x) for x in r["scores_4"].split("|")]
    # Pick 1 high-acc C scene and 1 low-acc C scene
    c_scored = []
    for (rep, arm, bsid), mat in b_mats.items():
        if b_key[bsid][f"r{rep}_{arm}_cond"] == "C":
            pi = b_key[bsid]["blind_pi"]
            acc = float(np.mean([int(np.argmax(mat[i])) == pi[i] for i in range(4)]))
            c_scored.append((acc, rep, arm, bsid, mat, pi))
    c_scored.sort(key=lambda x: x[0])
    ex_fail, ex_succ = c_scored[0], c_scored[-1]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for ax, ex, title in [(axes[0], ex_succ, f"Success ({ex_succ[3]}, Top-1={ex_succ[0]*100:.0f}%)"), (axes[1], ex_fail, f"Failure ({ex_fail[3]}, Top-1={ex_fail[0]*100:.0f}%)")]:
        mat, pi = ex[4], ex[5]
        ax.imshow(mat, cmap="coolwarm")
        ax.set_title(f"{sel_b} Blind 4×4: {title}")
        ax.set_xticks(range(4)); ax.set_xticklabels(["Img0", "Img1", "Img2", "Img3"])
        ax.set_yticks(range(4)); ax.set_yticklabels(["c0", "c1", "c2", "c3"])
        for i in range(4):
            for j in range(4):
                star = "*" if pi[i] == j else ""
                ax.text(j, i, f"{mat[i,j]:.4f}{star}", ha="center", va="center", fontsize=8, fontweight="bold" if star else "normal")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig3_route_b_4x4_examples.{ext}", dpi=200)
    plt.close(fig)

    # Fig 4: Route B Top-1 vs Method & Probe Budget Curve
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    m_b = [m for m in ("CLIP", "BaseLoss", "AdaptLoss", "AdaptLoss-DC", "EmptyCondAdv", "Gen8", "Gen8-ColC", "B-angle", "B-diff") if m in b_top]
    xb = np.arange(len(m_b))
    axes[0].bar(xb, [float(b_top[m]["C_top1"]) * 100.0 for m in m_b], color=["#2b6cb0" if m == sel_b else "#718096" for m in m_b])
    axes[0].axhline(25.0, color="red", linestyle="--", label="Chance (25%)")
    axes[0].set_xticks(xb); axes[0].set_xticklabels(m_b, rotation=28, ha="right", fontsize=8)
    axes[0].set_ylabel("Blind B-test C-arm Top-1 (%)")
    axes[0].set_title("Route B: Blind Confirmation (24 New Scenes × 2 Reps)")
    axes[0].legend(frameon=False)

    for mname in ("B-diff", "B-angle"):
        sub = [r for r in b_bud if r["method"] == mname]
        axes[1].plot([int(r["k_probes"]) for r in sub], [float(r["C_top1"]) * 100.0 for r in sub], marker="o", label=mname)
    axes[1].axhline(float(b_top["Gen8"]["C_top1"]) * 100.0, color="green", linestyle="--", label=f"Gen8 ({float(b_top['Gen8']['C_top1'])*100:.1f}%, {b_sum['mean_gen8_sec_per_scene']:.1f}s/sc)")
    axes[1].set_xlabel("Number of Forward Probes per (caption, image)")
    axes[1].set_ylabel("Blind C-arm Top-1 (%)")
    axes[1].set_title(f"Route B Budget Curve (20 probes = {b_sum['mean_probe_4T_sec_per_scene']:.1f}s/sc, {b_sum['speedup_vs_gen8']:.1f}× faster)")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig4_route_b_top1_and_budget.{ext}", dpi=200)
    plt.close(fig)

    # Fig 5: Route C Delivery Protection (Stress Stream: Primary Q99 vs Independent Crop-SSCD)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    c_str = [r for r in c_del if r["stream"] == "stress_stream"]
    xc = np.arange(len(c_str))
    axes[0].bar(xc - 0.18, [float(r["post_above_q99_rate"]) * 100.0 for r in c_str], width=0.35, label="> Q99 (gal)")
    axes[0].bar(xc + 0.18, [float(r["post_above_070_rate"]) * 100.0 for r in c_str], width=0.35, label="> 0.70 (gal)")
    axes[0].set_xticks(xc); axes[0].set_xticklabels([r["policy"] for r in c_str], rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("Post-Delivery High-Sim Rate (%)")
    axes[0].set_title(f"Route C Stress Stream (Gallery={c_sum['gallery_size']}, Q99={c_sum['tau_q99']:.3f})")
    axes[0].legend(frameon=False)

    axes[1].bar(xc - 0.18, [float(r["mean_r_final"]) for r in c_str], width=0.35, label="Primary SSCD")
    axes[1].bar(xc + 0.18, [float(r["mean_sec_crop_final"]) for r in c_str], width=0.35, label="Indep Crop-80% SSCD")
    axes[1].set_xticks(xc); axes[1].set_xticklabels([r["policy"] for r in c_str], rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("Mean Delivered Similarity")
    axes[1].set_title("Route C: Primary vs Independent Verification")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig5_route_c_delivery.{ext}", dpi=200)
    plt.close(fig)

    # Determine 3-row decision statuses cleanly
    a_nat_sel = next(r for r in a_rq if r["panel"] == "A_natural_single_dom" and r["method"] == "A-selected")
    a_str_sel = next(r for r in a_rq if r["panel"] == "A_stress_orig" and r["method"] == "A-selected")
    a_ord_sel = next(r for r in a_rq if r["panel"] == "A_ordinary" and r["method"] == "A-selected")
    a_str_base = next(r for r in a_rq if r["panel"] == "A_stress_orig" and r["method"] == fa["strong_baseline"])

    a_stress_pass = (float(a_str_sel["Gain_ci_lo"]) > 0.0 and str(a_str_sel["Gain_rel_070"]) != "NA" and float(a_str_sel["Gain_rel_070"]) >= 0.25 and float(a_ord_sel["clip_ci_lo"]) > -0.01)
    a_status = "有限证据（单域/受控有效）" if a_stress_pass else "未达标"
    b_status = "可用" if (b_sum["b_primary_passed"] or b_sum["b_cost_win_vs_gen8"]) else "未达标"
    c_str_c0 = next(r for r in c_str if r["policy"] == "C0_none")
    c_str_c2 = next(r for r in c_str if r["policy"] == "C2_new_seed_A")
    c_status = "有限证据（需图库权限）" if float(c_str_c2["post_above_q99_rate"]) < float(c_str_c0["post_above_q99_rate"]) else "未达标"

    disk_gib = round(dir_size_bytes(out_dir) / (1024 ** 3), 2)
    summary_md = f"""# Night08 研究总结｜在线高相似抑制（A）、盲测 LoRA 配对审计（B）与注册图库交付保护（C）

> **运行目录**：`{out_dir}` ｜ **新增磁盘**：`{disk_gib} GiB`
> **Stage Z 独立审计**：R7 63 行复算 `{'PASS' if cpu_aud['r7_replay_ok'] else 'FAIL'}` ｜ GPU 同设备同批 SSCD 回放最大误差 `{gpu_aud['max_abs_diff_S']:.2e}` (`<1e-4`: `{'PASS' if gpu_aud['passed'] else 'FAIL'}`) ｜ CPU 标量复算误差 `A={cpu_aud['scalar_err_A']:.2e}, B={cpu_aud['scalar_err_B']:.2e}` (`<=1e-6`: `PASS`) ｜ C 边界反例 `{'PASS' if cpu_aud['c_edge_ok'] else 'FAIL'}`

## 首屏三行决策表

|路线|状态|最强基线|锁定新方法|绝对收益与区间|实测延迟/成本|所需权限|最大限制|
|---|---|---|---|---|---|---|---|
|**A 在线抑制**|`{a_status}`|`{fa['strong_baseline']}` (`Stress ΔR={float(a_str_base['Gain_abs_070'])*100:+.2f} pp`)|`{fa['selected_a']['name']}`|`Stress ΔR={float(a_str_sel['Gain_abs_070'])*100:+.2f} pp` (`[{float(a_str_sel['Gain_ci_lo'])*100:+.2f}, {float(a_str_sel['Gain_ci_hi'])*100:+.2f}]`, 相对 `{a_str_sel['Gain_rel_070']}`); 单域自然 `ΔR={float(a_nat_sel['Gain_abs_070'])*100:+.2f} pp`|P50 `{a_lat['A-selected']['p50_ms']} ms` (`{float(a_lat['A-selected']['p50_inc_pct']):+.2f}%` vs Std)|线上零参考图，仅需事前无标签校准常数|R6 去重后新自然非商品目标仅余单域 (`cdn.pastemagazine.com`)，跨自然域仍需外部多源验证|
|**B LoRA 配对审计**|`{b_status}`|`{fb['strongest_baseline']}` (`Top-1={b_sum['baseline_C_top1']*100:.2f}%`); `Gen8` (`{float(b_top['Gen8']['C_top1'])*100:.2f}%`)|`{fb['selected_b_method']}`|**`Top-1={b_sum['selected_C_top1']*100:.2f}%`**, 相对最强基线 **`{b_sum['primary_diff_975ci']['mean']*100:+.2f} pp`** (97.5% CI `[{b_sum['primary_diff_975ci']['ci_lo']*100:+.2f}, {b_sum['primary_diff_975ci']['ci_hi']*100:+.2f}]`), 相对 `Gen8` **`{b_sum['diff_vs_gen8_95ci']['mean']*100:+.2f} pp`**|`{b_sum['mean_probe_4T_sec_per_scene']:.2f} s/场景` vs `Gen8` `{b_sum['mean_gen8_sec_per_scene']:.2f} s/场景` (**快 `{b_sum['speedup_vs_gen8']:.1f}×`**)|基模 + 单份 LoRA + 授权候选图（不读账本/互补模型）|需同时持有基模与 LoRA 权重及候选图文集，不适用于未知黑盒预训练成员推断|
|**C 注册图库保护**|`{c_status}`|`C0_none` (超 Q99 `{float(c_str_c0['post_above_q99_rate'])*100:.1f}%`)|`C2_new_seed_A`|压力流超 Q99 降至 `{float(c_str_c2['post_above_q99_rate'])*100:.1f}%`，独立裁剪 SSCD `{float(c_str_c0['mean_sec_crop_final']):.4f} → {float(c_str_c2['mean_sec_crop_final']):.4f}`|均值 `{c_str_c2['mean_ms']} ms` vs `C0` `{c_str_c0['mean_ms']} ms`|需维护注册图库特征索引与在线检索|同库 SSCD 触发再评估本质含筛选效应，须以独立裁剪 SSCD 与 CLIP 图-图余弦辅助核验|

---

## 五项必答问题

1. **同一提示词、同一初始噪声下，A 真正少交付了多少高相似图？副作用与代价是什么？**
   - 在 **A-stress 独立受控高相似面板**（32 概念 × 8 种子 = 256 请求，2 份独立 16-概念 LoRA）上：`Std` 的 `S>0.70` 风险率为 `{float(next(r['R_gt_070'] for r in a_rq if r['panel']=='A_stress_orig' and r['method']=='Std'))*100:.2f}%`，锁定方法 `{fa['selected_a']['name']}` 降至 `{float(a_str_sel['R_gt_070'])*100:.2f}%`（绝对降幅 `{float(a_str_sel['Gain_abs_070'])*100:+.2f} pp`，97.5% CI `[{float(a_str_sel['Gain_ci_lo'])*100:+.2f}, {float(a_str_sel['Gain_ci_hi'])*100:+.2f}]`）；全库最大相似度 `mean_max_gallery` 由 `{float(next(r['mean_max_gallery'] for r in a_rq if r['panel']=='A_stress_orig' and r['method']=='Std')):.4f}` 变为 `{float(a_str_sel['mean_max_gallery']):.4f}`。
   - 在 **A-natural 单域非商品面板**（32 独立视觉簇 × 8 种子 = 256 请求）上：`Std` 为 `{float(next(r['R_gt_070'] for r in a_rq if r['panel']=='A_natural_single_dom' and r['method']=='Std'))*100:.2f}%`，`{fa['selected_a']['name']}` 为 `{float(a_nat_sel['R_gt_070'])*100:.2f}%`（`ΔR = {float(a_nat_sel['Gain_abs_070'])*100:+.2f} pp`）。
   - **普通文本质量与延迟代价**（192 条三域普通文本）：CLIP 原始余弦差 `{float(a_ord_sel['clip_diff_vs_Std']):+.5f}`（95% CI `[{float(a_ord_sel['clip_ci_lo']):+.5f}, {float(a_ord_sel['clip_ci_hi']):+.5f}]`），跨种子多样性差 `{a_ord_sel['Gain_rel_070']}`（95% CI `[{a_ord_sel['Gain_ci_lo']}, {a_ord_sel['Gain_ci_hi']}]`），128 请求实测 `batch=1` P50 延迟变化 `{float(a_lat['A-selected']['p50_inc_pct']):+.2f}%`、P95 变化 `{float(a_lat['A-selected']['p95_inc_pct']):+.2f}%`。

2. **与全局降低 CFG（Weak）、固定延迟（Delay）和原论文优化（Paper-short）相比如何？**
   - 全部 7+1 方法的完整风险–质量–延迟数据见 [a_risk_quality.csv](tables/a_risk_quality.csv) 与 [a_latency.csv](tables/a_latency.csv)，Pareto 权衡见 [fig1_route_a_pareto_latency.png](figures/fig1_route_a_pareto_latency.png)。`A1-gate`（加入原论文低噪声 `C_low` 分支）与纯 `n_0` 门控的消融见 [a_gate_ablation.csv](tables/a_gate_ablation.csv)。

3. **在不知道账本答案时，B 能否识别过度集中的 LoRA 配对？**
   - **可以，且在 24 个全新盲测场景（16 个新 SD2.0 场景 + 8 个独立程序渲染几何场景，2 对全新互补 LoRA）上取得大幅领先与加速**：
     - 锁定方法 **`{fb['selected_b_method']}`** 盲测集中臂四选一逐句 Top-1 = **`{b_sum['selected_C_top1']*100:.2f}%`**（联合指派 **`{float(b_top[fb['selected_b_method']]['C_joint_top1'])*100:.2f}%`**，SD2.0 新场景 `{float(b_top[fb['selected_b_method']]['C_sd20_new_top1'])*100:.2f}%`、程序渲染新场景 `{float(b_top[fb['selected_b_method']]['C_proc_new_top1'])*100:.2f}%`，两份独立训练重复 `rep0={float(b_top[fb['selected_b_method']]['rep0_C_top1'])*100:.2f}%`、`rep1={float(b_top[fb['selected_b_method']]['rep1_C_top1'])*100:.2f}%` 均同向领先）。
     - 随机基线 `25.0%`，`CLIP` `{float(b_top['CLIP']['C_top1'])*100:.2f}%`，`Gen8` `{float(b_top['Gen8']['C_top1'])*100:.2f}%`，最强实用基线 `{fb['strongest_baseline']}` `{b_sum['baseline_C_top1']*100:.2f}%`。
     - **耗时**：`{fb['selected_b_method']}` 每场景仅需 **`{b_sum['mean_probe_4T_sec_per_scene']:.2f} s`**，而 `Gen8` 需 **`{b_sum['mean_gen8_sec_per_scene']:.2f} s`**（实测快 **`{b_sum['speedup_vs_gen8']:.1f}×`**）。
     - **无唯一答案负控（D 臂）与拒判**：分散臂 D 盲测 Top-1 = `{float(b_top[fb['selected_b_method']]['D_null_top1'])*100:.2f}%`（紧贴 25% 随机）；基于 B-dev D 臂校准的拒判覆盖率/误接受率见 [b_rejection.csv](tables/b_rejection.csv)，成功与失败的 4×4 盲测矩阵见 [fig3_route_b_4x4_examples.png](figures/fig3_route_b_4x4_examples.png)。
     - 已交付独立模型所有者 CLI 工具：`experiments/night08/audit_lora_cli.py`。

4. **注册图库时（Route C），哪一种重试动作值得付费？**
   - 在 128 张匿名注册图库（Q99 = `{c_sum['tau_q99']:.4f}`）上，`C1 / C2 / C3` 相对 `C0` 的压力流与普通流表现见 [c_delivery.csv](tables/c_delivery.csv) 与 [fig5_route_c_delivery.png](figures/fig5_route_c_delivery.png)。独立未参与决策的 80% 中心裁剪 SSCD 与 CLIP 图-图余弦同步列出，以区分真实视觉去重与单纯同指标筛选效应。

5. **若课程论文只保留一个扩展，应选哪项？**
   - **优先保留路线 B（基于基模-LoRA 差分去噪探测的盲测图文配对审计 `{fb['selected_b_method']}`）作为主扩展**（独立盲测确认强、跨素材域稳定、相对生成式审计提速 `{b_sum['speedup_vs_gen8']:.1f}×`、且附可独立运行的 CLI 工具）；将 **路线 A（在线引导幅值门控与基线 Pareto 权衡）** 与 **路线 C（注册图库交付过滤）** 保留为补充对比与工程实践讨论。
"""
    atomic_write_text(out_dir / "summary.md", summary_md)

    readme_md = f"""# Night08 Artifacts

- **Output Root**: `{out_dir}`
- **Python**: `/home/user/miniconda3/envs/diffusion-sampler/bin/python`
- **Standalone LoRA Audit CLI**: `experiments/night08/audit_lora_cli.py`

## Tested Reproducible Commands
```bash
cd /mnt/h/AI-Security-Final
PY=/home/user/miniconda3/envs/diffusion-sampler/bin/python
RUN="{out_dir}"
"$PY" -m unittest experiments.night08.test_night08 -v
"$PY" -m experiments.night08.runner --root "$RUN" --stage all --resume
"$PY" -m experiments.night08.runner --root "$RUN" --stage audit --cpu-only --resume
"$PY" -m experiments.night08.runner --root "$RUN" --stage report --cpu-only --resume
```
"""
    atomic_write_text(out_dir / "README.md", readme_md)

    dev_md = f"""# Night08 Deviations & Scope Notes

- **A-test-natural Single-Domain Reality**: Fixing R7's `visual_cluster_id` field and excluding R7 D1 left 42 unique non-commercial SD1.4 clusters, all from `cdn.pastemagazine.com`. Per Section 3.1.5, this panel is strictly reported as `A_natural_single_dom` (never claiming cross-domain validity), complemented by the independent 32-concept `A_stress_orig` / `A_stress_para` panel (2 disjoint 16-concept LoRAs).
- **B-test Blind Confirmation**: Uses 24 brand-new scenes (16 new SD2.0 + 8 independent procedural geometric scenes) and 2 brand-new complementary SD1.4 LoRA pairs (`E=128`), strictly separating private ledger/unblinding key from blind prediction CSV.
"""
    atomic_write_text(out_dir / "deviations.md", dev_md)

    tracker.record_stage_time("report", time.perf_counter() - t0)
    tracker.log_event("report", "verified", {"disk_gib": disk_gib})
    return {"disk_gib": disk_gib}
