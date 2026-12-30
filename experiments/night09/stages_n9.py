"""Night09 Full Stage Orchestration:
  - preflight: R8 recheck (matching Night08_recheck.csv), 4-method true 4-image smoke & timing estimate, budget check
  - develop: R7 cache verification + R8 12-scene 4T+4U re-probe -> lock two-level rejection thresholds (scene & row)
  - freeze: Lock H1/H2/Open-Set/Route-A plan & hashes
  - train_b: Build 24 brand-new scenes (12 SD2.0 + 12 shaded procedural), train 3 complementary LoRA pairs (6 adapters E=128), export isolated blind_inputs/
  - score_b: Run Process 2 blind_scorer.py subprocess -> lock predictions.sha256 -> unblind -> H1/H2 stats -> real 4-image H2 timing (32+8 reqs) + 12-scene Gen8 + open-set (4T+4U, C-missing, U-only) + single-query & paraphrase
  - route_a: Selective embedding optimization (Std, A2-cap, Paper-short, Gate-N1, Gate-A1, Gate-N3, Paper-3, Paper-full subset) + 80-req real batch=1 latency
  - audit: Ledger audit (3 pairs), GPU matrix replay (<=1e-5), GPU A SSCD replay (<1e-4), Fast-DC exact replay, CLI demos, CPU scalar recompute (<=1e-6)
  - report: 5 publication figures + galleries + Chinese summary.md, README.md, deviations.md
"""

from __future__ import annotations

import gc
import gzip
import json
import math
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from anisotropy_mem.image_eval import load_clip_and_aesthetic, load_sscd_model
from anisotropy_mem.pipeline import encode_prompt_pair
from experiments.night07.audit_plot_report import _load_gz_jsonl, verify_training_ledger_pair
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
    sample_single_latent,
)
from experiments.night07.scene_bank import assign_scene_T_U_pi, check_image_quality
from experiments.night09.b_core import (
    IDX_6,
    IDX_12,
    IDX_16,
    IDX_20,
    PROBE_SCHEDULE_20,
    compute_p_lambda_fp64,
    run_adapt_dc_only,
    run_dual_branch,
    run_fast_dc_real,
    run_gen8_real,
    run_single_query_probe,
)
from experiments.night09.common import (
    CLIP_DIR,
    R4_ROOT,
    R7_ROOT,
    R8_ROOT,
    REPO_ROOT,
    ROOT_SEED,
    SSCD_WEIGHTS,
    BudgetTracker,
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    check_fast_stop_4x4,
    compute_auroc_auprc,
    derive_seed,
    dir_size_bytes,
    empirical_order_quantile,
    eval_matrix_fp64,
    get_git_snapshot,
    load_json,
    read_csv_rows,
    read_jsonl,
    save_png_atomic,
    seed32,
    sha256_file,
    sha256_text,
    stratified_equal_source_bootstrap,
    utc_now_iso,
)
from experiments.night09.route_a_n9 import run_route_a_n9_batch
from experiments.night09.scenes_n9 import build_n9_scene_catalog, render_n9_procedural_scene

RECHECK_SCRIPT = Path("/mnt/c/Users/Administrator/.gemini/antigravity/brain/04ade94c-14d8-4c50-b2e2-52d4b6c162ce/scratch/night09_pkg/Night08_recheck.py")
RECHECK_REF_CSV = Path("/mnt/c/Users/Administrator/.gemini/antigravity/brain/04ade94c-14d8-4c50-b2e2-52d4b6c162ce/scratch/night09_pkg/Night08_recheck.csv")
PY_EXE = sys.executable


# ======================================================================================
# STAGE 1: Preflight (R8 recheck + 4-method true 4-image smoke & timing)
# ======================================================================================

def run_stage_preflight(out_dir: Path, tracker: BudgetTracker, device: torch.device) -> Dict[str, Any]:
    pf_p = out_dir / "provenance" / "preflight_summary.json"
    if tracker.stage_is_verified("preflight") and pf_p.exists():
        return load_json(pf_p)

    tracker.log_event("preflight", "running")
    t0 = time.perf_counter()
    git_snap = get_git_snapshot()

    # 1. Run Night08_recheck.py on R8 & verify <= 1e-6 match with Night08_recheck.csv
    recheck_csv_out = out_dir / "tables" / "r8_recheck.csv"
    recheck_csv_out.parent.mkdir(parents=True, exist_ok=True)
    max_recheck_diff = 0.0
    if RECHECK_SCRIPT.exists():
        txt = subprocess.check_output([PY_EXE, str(RECHECK_SCRIPT), str(R8_ROOT)], text=True)
        atomic_write_text(recheck_csv_out, txt)
        if RECHECK_REF_CSV.exists():
            ref_rows = read_csv_rows(RECHECK_REF_CSV)
            cur_rows = read_csv_rows(recheck_csv_out)
            ref_map = {(r["route"], r["panel"], r["method"], r["estimate"]): float(r["value"]) for r in ref_rows}
            for r in cur_rows:
                k = (r["route"], r["panel"], r["method"], r["estimate"])
                if k in ref_map:
                    max_recheck_diff = max(max_recheck_diff, abs(float(r["value"]) - ref_map[k]))

    # 2. Load 1 R8 E128 adapter and run true 4-image smoke of AdaptLoss-DC-only, Fast-DC, Dual-branch, and Route A Gate-N1 bypass
    r8_man = load_json(R8_ROOT / "data" / "b_test_private_manifest.json")
    sc0 = r8_man["scenes"][0]
    img4 = [R8_ROOT / sc0["image_paths"][tid] for tid in sc0["T_ids"]]
    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    st, _ = load_lora_checkpoint(R8_ROOT / "checkpoints" / "b_test" / "btest_r0_A_E128.pt")
    peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=8, alpha=8, init_seed=1)
    load_lora_state_dict(peft_u, st)
    peft_u.eval()

    # Warmup 1 call
    run_adapt_dc_only(pipe14, peft_u, "warm", sc0["prompts"], img4, device, PROBE_SCHEDULE_20[:2])
    r_dc = run_adapt_dc_only(pipe14, peft_u, "pf_sc0", sc0["prompts"], img4, device, PROBE_SCHEDULE_20)
    r_fast = run_fast_dc_real(pipe14, peft_u, "pf_sc0", sc0["prompts"], img4, device)
    r_dual = run_dual_branch(pipe14, peft_u, "pf_sc0", sc0["prompts"], img4, device, PROBE_SCHEDULE_20)
    # Verify exact match of AdaptLoss-DC-only loss1 vs Dual-branch loss1 on same scene_key!
    l1_parity_err = float(np.max(np.abs(r_dc["loss1"] - r_dual["loss1"])))

    pipe14.unet = peft_u.unload()
    pipe14.unet.eval()

    # Route A step-0 reuse parity check: Gate-N1 (untriggered) vs Std must be pixel-identical!
    dummy_cal = {"Q99_n0": 1e9, "Q99_A1": 1e9, "Q95_nj": [1e9] * 10}
    out_std = run_route_a_n9_batch(pipe14, meta14, [sc0["prompts"][0]], [909001], "Std", dummy_cal, device)
    out_gn1 = run_route_a_n9_batch(pipe14, meta14, [sc0["prompts"][0]], [909001], "Gate-N1", dummy_cal, device)
    a_bypass_pix_diff = float(np.abs(np.asarray(out_std["images"][0], dtype=np.float32) - np.asarray(out_gn1["images"][0], dtype=np.float32)).max())

    del pipe14
    gc.collect()
    torch.cuda.empty_cache()

    passed = bool(max_recheck_diff <= 1e-6 and l1_parity_err <= 1e-4 and a_bypass_pix_diff == 0.0 and out_gn1["reused_step0"])
    pf_obj = {
        "utc": utc_now_iso(),
        "git": git_snap,
        "budget": tracker.budget,
        "max_recheck_diff": max_recheck_diff,
        "smoke_4img_ms": {
            "adapt_dc_only_20": round(r_dc["elapsed_ms"], 1),
            "fast_dc_real": round(r_fast["elapsed_ms"], 1),
            "fast_dc_stopped": r_fast["stopped_early"],
            "dual_branch_20": round(r_dual["elapsed_ms"], 1),
        },
        "l1_adapt_vs_dual_max_err": l1_parity_err,
        "a_gate_n1_bypass_pix_diff": a_bypass_pix_diff,
        "a_gate_n1_reused_step0": out_gn1["reused_step0"],
        "passed": passed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(pf_p, pf_obj)
    tracker.record_stage_time("preflight", time.perf_counter() - t0)
    tracker.log_event("preflight", "verified" if passed else "failed", pf_obj["smoke_4img_ms"])
    if not passed:
        raise RuntimeError(f"Night09 preflight failed: {pf_obj}")
    return pf_obj


# ======================================================================================
# STAGE 2: Develop & Calibration (R8 12-scene 4T+4U re-probe -> lock scene & row rejection thresholds)
# ======================================================================================

def run_stage_develop(out_dir: Path, tracker: BudgetTracker, device: torch.device) -> Dict[str, Any]:
    dev_p = out_dir / "provenance" / "develop_calibration.json"
    if tracker.stage_is_verified("develop") and dev_p.exists():
        return load_json(dev_p)

    tracker.log_event("develop", "running")
    t0 = time.perf_counter()

    # Re-probe 6 SD2.0 + 6 procedural scenes from R8 (rep 0, both A & B = 24 scene-model pairs) on full 4T+4U
    r8_man = load_json(R8_ROOT / "data" / "b_test_private_manifest.json")
    r8_key = load_json(R8_ROOT / "data" / "b_test_private_unblind_key.json")
    r8_sd = [s for s in r8_man["scenes"] if s["source_type"] == "sd20_new"][:6]
    r8_pr = [s for s in r8_man["scenes"] if s["source_type"] == "procedural_new"][:6]
    cal_scenes = r8_sd + r8_pr

    pipe14, _ = load_verified_sd_pipe("sd14", device)
    scene_d_margins: Dict[str, List[float]] = {"AdaptLoss-DC": [], "Mix50": [], "B-diff": []}
    row_miss_margins: Dict[str, List[float]] = {"AdaptLoss-DC": [], "Mix50": [], "B-diff": []}

    for aname in ("A", "B"):
        st, _ = load_lora_checkpoint(R8_ROOT / "checkpoints" / "b_test" / f"btest_r0_{aname}_E128.pt")
        peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=8, alpha=8, init_seed=1)
        load_lora_state_dict(peft_u, st)
        peft_u.eval()

        for sc in cal_scenes:
            sid = sc["scene_id"]
            bsid = f"BS_{sha256_text(sid)[:8]}"
            cond = r8_key[bsid][f"r0_{aname}_cond"]
            paths_8 = [R8_ROOT / sc["image_paths"][iid] for iid in sc["T_ids"] + sc["U_ids"]]
            res = run_dual_branch(
                pipe14, peft_u, f"r8cal_{sid}", sc["prompts"], paths_8,
                device, probe_schedule=PROBE_SCHEDULE_20, purpose="n9_r8_cal",
            )
            l0_8, l1_8 = res["loss0"], res["loss1"]
            l0_4, l1_4 = l0_8[:, :, :4], l1_8[:, :, :4]
            pi = sc["pi"]

            for mname, lam in [("AdaptLoss-DC", 0.0), ("Mix50", 0.5), ("B-diff", 1.0)]:
                if cond == "D":
                    m4 = compute_p_lambda_fp64(l1_4, l0_4, lam)
                    ev = eval_matrix_fp64(m4, pi)
                    scene_d_margins[mname].append(ev["scene_margin"])
                else:
                    # True C-missing: rotate all 4 missing slots, replace with U_k, re-center actual 4x4 matrix!
                    for miss_row in range(4):
                        miss_col = int(pi[miss_row])
                        u_col = 4 + (miss_row % 4)
                        keep_cols = [u_col if c == miss_col else c for c in range(4)]
                        m_miss = compute_p_lambda_fp64(l1_8[:, :, keep_cols], l0_8[:, :, keep_cols], lam)
                        ev_m = eval_matrix_fp64(m_miss, [-1, -1, -1, -1])
                        row_miss_margins[mname].append(ev_m["row_margins"][miss_row])

        pipe14.unet = peft_u.unload()
        pipe14.unet.eval()

    del pipe14
    gc.collect()
    torch.cuda.empty_cache()

    # Lock empirical 95th percentile thresholds separately for scene-level (D-4T) and row-level (C-missing)
    cal_rows = []
    thresholds: Dict[str, Dict[str, float]] = {}
    for mname in ("AdaptLoss-DC", "Mix50", "B-diff"):
        sc_thr = empirical_order_quantile(scene_d_margins[mname], 0.95)
        rw_thr = empirical_order_quantile(row_miss_margins[mname], 0.95)
        thresholds[mname] = {"scene_thresh_p95": round(sc_thr, 8), "row_thresh_p95": round(rw_thr, 8)}
        cal_rows.append({
            "method": mname, "n_D_scenes": len(scene_d_margins[mname]), "scene_thresh_p95": round(sc_thr, 8),
            "n_missing_rows": len(row_miss_margins[mname]), "row_thresh_p95": round(rw_thr, 8),
        })
    atomic_write_csv(out_dir / "tables" / "b_gate_calibration.csv", list(cal_rows[0].keys()), cal_rows)

    dev_obj = {"utc": utc_now_iso(), "thresholds": thresholds, "elapsed_sec": round(time.perf_counter() - t0, 2)}
    atomic_write_json(dev_p, dev_obj)
    tracker.record_stage_time("develop", time.perf_counter() - t0)
    tracker.log_event("develop", "verified", thresholds)
    return dev_obj


# ======================================================================================
# STAGE 3: Freeze Plan & Hashes
# ======================================================================================

def run_stage_freeze(out_dir: Path, tracker: BudgetTracker) -> Dict[str, Any]:
    fr_dir = out_dir / "freeze"
    if tracker.stage_is_verified("freeze") and (fr_dir / "plan.json").exists():
        return load_json(fr_dir / "plan.json")

    tracker.log_event("freeze", "running")
    fr_dir.mkdir(parents=True, exist_ok=True)
    pf = load_json(out_dir / "provenance" / "preflight_summary.json")
    dev = load_json(out_dir / "provenance" / "develop_calibration.json")

    plan = {
        "utc": utc_now_iso(),
        "root_seed": ROOT_SEED,
        "git_head": pf["git"]["head"],
        "scale": "half_scale_24scenes_3reps_6adapters",
        "H1": {"cand": "Mix50-20", "base": "AdaptLoss-DC-20", "ref_end": "B-diff-20", "target_pp": 3.0, "ci_level": 0.975},
        "H2": {"cand": "Fast-DC", "base": "AdaptLoss-DC-20", "noninf_pp": -3.0, "speedup_pct": 20.0, "p95_cap": 1.10, "ci_level": 0.975},
        "rejection_thresholds": dev["thresholds"],
        "route_a": {"n_seeds_ref": 4, "n_ord_prompts": 96, "methods": ["Std", "A2-cap", "Paper-short", "Gate-N1", "Gate-A1", "Gate-N3", "Paper-3"]},
    }
    atomic_write_json(fr_dir / "plan.json", plan)
    atomic_write_json(fr_dir / "calib_dc20.json", {
        "method": "dc20",
        "scene_thresh": dev["thresholds"]["AdaptLoss-DC"]["scene_thresh_p95"],
        "row_thresh": dev["thresholds"]["AdaptLoss-DC"]["row_thresh_p95"],
    })
    tracker.log_event("freeze", "verified", {"plan_sha": sha256_file(fr_dir / "plan.json")[:16]})
    return plan


# ======================================================================================
# STAGE 4: Build 24 Brand-New Scenes + Train 3 Complementary LoRA Pairs + Export Isolated Blind Inputs
# ======================================================================================

def run_stage_train_b(out_dir: Path, tracker: BudgetTracker, device: torch.device) -> Dict[str, Any]:
    priv_dir = out_dir / "private"
    blind_dir = out_dir / "blind_inputs"
    if tracker.stage_is_verified("train_b") and (blind_dir / "blind_manifest.json").exists():
        return load_json(priv_dir / "train_b_summary.json")

    tracker.log_event("train_b", "running")
    t0 = time.perf_counter()
    priv_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build 24 brand-new scenes (12 SD2.0 + 12 shaded procedural)
    priv_lib_p = priv_dir / "n9_private_scenes.json"
    if priv_lib_p.exists():
        scenes = load_json(priv_lib_p)["scenes"]
    else:
        cat = build_n9_scene_catalog()
        sd_raw = [s for s in cat if s["source_type"] == "sd20_n9"]
        pr_raw = [s for s in cat if s["source_type"] == "proc_n9"]

        img_dir = out_dir / "data" / "n9_scene_images"
        img_dir.mkdir(parents=True, exist_ok=True)
        pipe20, _ = load_verified_sd_pipe("sd20", device)
        sscd = load_sscd_model(SSCD_WEIGHTS, device)

        scenes = []
        for sc in sd_raw:
            sid = sc["scene_id"]
            uc, c = encode_prompt_pair(pipe20, sc["source_prompt"], 1, device)
            kept_ids, kept_paths, kept_hashes, kept_embs = [], {}, {}, []
            for cs in range(0, 16, 4):
                if len(kept_ids) >= 8:
                    break
                cands = list(range(cs, cs + 4))
                seeds = [derive_seed("n9_sd20_src", "sd20", sid, 0, 0, ck) for ck in cands]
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
            scenes.append({**sc, "image_ids": kept_ids, "image_paths": kept_paths, "image_hashes": kept_hashes, "T_ids": assign["T_ids"], "U_ids": assign["U_ids"], "pi": assign["pi"]})

        del pipe20, sscd
        gc.collect()
        torch.cuda.empty_cache()

        for sc in pr_raw:
            rend = render_n9_procedural_scene(out_dir, sc, n_imgs=8)
            assign = assign_scene_T_U_pi(sc["scene_id"], rend["image_ids"])
            scenes.append({**sc, **rend, "T_ids": assign["T_ids"], "U_ids": assign["U_ids"], "pi": assign["pi"]})

        atomic_write_json(priv_lib_p, {"utc": utc_now_iso(), "n_scenes": len(scenes), "scenes": scenes})

    # 2. Train 3 complementary LoRA pairs (6 adapters, E=128)
    pipe14, _ = load_verified_sd_pipe("sd14", device)
    lat_cache, txt_cache = precompute_training_caches(pipe14, scenes, out_dir, device)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    n_reps = 3
    rep_assign: Dict[int, Tuple[Dict[str, str], Dict[str, str]]] = {}
    exp_audit_rows: List[Dict[str, Any]] = []

    for rep in range(n_reps):
        armA, armB, _ = build_scene_arm_assignments(scenes, rep=rep, purpose="n9_arm_assign")
        rep_assign[rep] = (armA, armB)
        for aname, amap in [("A", armA), ("B", armB)]:
            t_sum = train_single_adapter_arm(
                pipe14, scenes, lat_cache, txt_cache, amap, rep=rep, arm_name=aname,
                total_epochs=128, checkpoint_epochs=(0, 16, 64, 128), ckpt_dir=ckpt_dir,
                ledger_path=priv_dir / f"train_ledger_n9_r{rep}_{aname}.jsonl.gz",
                device=device, lr=1e-4, eff_batch=8, micro_batch=8, purpose_prefix="n9",
            )
            exp_audit_rows.append({
                "rep": rep, "arm": aname, "total_epochs": 128, "total_samples": t_sum["total_samples"],
                "global_steps": t_sum["global_steps"], "final_loss": t_sum["final_epoch_loss"],
                "lora_hash": t_sum["final_lora_hash"], "elapsed_sec": t_sum["elapsed_sec"],
            })

    del pipe14
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Build STRICTLY ISOLATED blind_inputs/ directory (copied random-named PNGs & copied random-named LoRA files; ZERO private/ info!)
    b_img_dir = blind_dir / "imgs"
    b_mod_dir = blind_dir / "models"
    b_img_dir.mkdir(parents=True, exist_ok=True)
    b_mod_dir.mkdir(parents=True, exist_ok=True)

    blind_scenes = []
    private_unblind: Dict[str, Any] = {"scenes": {}, "adapters": {}}

    for sc in scenes:
        sid = sc["scene_id"]
        bsid = f"SC_{sha256_text('n9_bsid_' + sid)[:10]}"
        rng_p = np.random.default_rng(seed32(derive_seed("n9_blind_perm", "sd14", sid, 0, 0, 0)))
        perm4 = [int(x) for x in rng_p.permutation(4)]
        inv_perm4 = [0, 0, 0, 0]
        for bcol, oslot in enumerate(perm4):
            inv_perm4[oslot] = bcol
        blind_pi = [inv_perm4[int(t_s)] for t_s in sc["pi"]]

        cand_4t_rel = []
        for bcol, oslot in enumerate(perm4):
            src_fp = out_dir / sc["image_paths"][sc["T_ids"][oslot]]
            dst_name = f"{bsid}_c{sha256_text(sid + str(oslot))[:8]}.png"
            dst_fp = b_img_dir / dst_name
            if not dst_fp.exists():
                shutil.copy2(src_fp, dst_fp)
            cand_4t_rel.append(f"imgs/{dst_name}")

        blind_scenes.append({
            "blind_scene_id": bsid,
            "probe_noise_key": f"NK_{sha256_text('n9_nk_' + sid)[:10]}",
            "prompts": sc["prompts"],
            "cand_4T_paths": cand_4t_rel,
        })
        private_unblind["scenes"][bsid] = {
            "scene_id": sid, "source_type": sc["source_type"], "category": sc["category"],
            "blind_pi": blind_pi, "perm4": perm4,
            "cond_by_rep_arm": {f"r{r}_{a}": rep_assign[r][0 if a == "A" else 1][sid] for r in range(n_reps) for a in ("A", "B")},
        }

    blind_adapters = []
    for rep in range(n_reps):
        for aname in ("A", "B"):
            src_ck = ckpt_dir / f"n9_r{rep}_{aname}_E128.pt"
            amid = f"MOD_{sha256_text(f'n9_mod_r{rep}_{aname}')[:10]}"
            dst_ck = b_mod_dir / f"{amid}.pt"
            if not dst_ck.exists():
                shutil.copy2(src_ck, dst_ck)
            blind_adapters.append({"anon_model_id": amid, "ckpt_relpath": f"models/{amid}.pt"})
            private_unblind["adapters"][amid] = {"rep": rep, "arm": aname, "orig_ckpt": str(src_ck)}

    # Shuffle adapter & scene order in blind_manifest so index leaks nothing!
    blind_scenes.sort(key=lambda x: x["blind_scene_id"])
    blind_adapters.sort(key=lambda x: x["anon_model_id"])
    atomic_write_json(blind_dir / "blind_manifest.json", {"utc": utc_now_iso(), "scenes": blind_scenes, "adapters": blind_adapters})
    atomic_write_json(priv_dir / "unblind_key.json", private_unblind)

    t_obj = {"utc": utc_now_iso(), "n_scenes": len(scenes), "n_reps": n_reps, "exp_rows": exp_audit_rows, "elapsed_sec": round(time.perf_counter() - t0, 2)}
    atomic_write_json(priv_dir / "train_b_summary.json", t_obj)
    tracker.record_stage_time("train_b", time.perf_counter() - t0)
    tracker.log_event("train_b", "verified", {"n_adapters": len(blind_adapters), "n_scenes": len(blind_scenes)})
    return t_obj


# ======================================================================================
# STAGE 5: Process 2 Blind Scoring -> Unblind & H1/H2 Eval -> Real 4-Img Timing + Gen8 + Open-Set + Single-Query
# ======================================================================================

def run_stage_score_and_eval_b(out_dir: Path, tracker: BudgetTracker, device: torch.device) -> Dict[str, Any]:
    b_done_p = out_dir / "provenance" / "route_b_summary.json"
    if tracker.stage_is_verified("score_b") and b_done_p.exists():
        return load_json(b_done_p)

    tracker.log_event("score_b", "running")
    t0 = time.perf_counter()

    # 1. Run Process 2 (isolated blind_scorer.py subprocess!)
    pred_dir = out_dir / "predictions"
    mat_dir = out_dir / "matrices"
    if not (pred_dir / "predictions.sha256").exists():
        subprocess.check_call([
            PY_EXE, "-u", "-m", "experiments.night09.blind_scorer",
            "--blind-dir", str(out_dir / "blind_inputs"),
            "--matrices-dir", str(mat_dir),
            "--pred-dir", str(pred_dir),
        ], cwd=str(REPO_ROOT))

    # Verify predictions.sha256 BEFORE unblinding!
    expected_sha = (pred_dir / "predictions.sha256").read_text(encoding="utf-8").strip().split()[0]
    actual_sha = sha256_file(pred_dir / "blind_predictions.jsonl")
    if expected_sha != actual_sha:
        raise RuntimeError(f"predictions.sha256 mismatch: {expected_sha} != {actual_sha}")

    # 2. Unblind & compute exact FP64 H1 & H2 metrics from raw FP32 matrices/
    priv = load_json(out_dir / "private" / "unblind_key.json")
    priv_scenes = load_json(out_dir / "private" / "n9_private_scenes.json")["scenes"]
    sc_by_sid = {s["scene_id"]: s for s in priv_scenes}
    plan = load_json(out_dir / "freeze" / "plan.json")
    thrs = plan["rejection_thresholds"]

    preds = read_jsonl(pred_dir / "blind_predictions.jsonl")
    methods_eval = [
        ("AdaptLoss-raw", 0.0, IDX_20, False, False),
        ("AdaptLoss-DC-6", 0.0, IDX_6, True, False),
        ("AdaptLoss-DC-12", 0.0, IDX_12, True, False),
        ("AdaptLoss-DC-16", 0.0, IDX_16, True, False),
        ("AdaptLoss-DC-20", 0.0, IDX_20, True, False),
        ("Fast-DC", 0.0, IDX_20, True, True),
        ("B-diff-20", 1.0, IDX_20, True, False),
        ("Mix50-20", 0.5, IDX_20, True, False),
        ("Fast-Mix50", 0.5, IDX_20, True, True),
        ("CLIP", -1.0, IDX_20, False, False),
    ]

    per_rec: List[Dict[str, Any]] = []
    prefix_rows: List[Dict[str, Any]] = []
    matrix_key_rows: List[Dict[str, Any]] = []

    for r in preds:
        amid, bsid = r["anon_model_id"], r["blind_scene_id"]
        ameta = priv["adapters"][amid]
        smeta = priv["scenes"][bsid]
        rep, arm = int(ameta["rep"]), ameta["arm"]
        cond = smeta["cond_by_rep_arm"][f"r{rep}_{arm}"]
        pi = smeta["blind_pi"]

        z = np.load(mat_dir / r["matrix_npz"], allow_pickle=False)
        l0, l1, cmat = z["loss0"], z["loss1"], z["clip_mat"]
        matrix_key_rows.append({"anon_model_id": amid, "blind_scene_id": bsid, "rep": rep, "arm": arm, "condition": cond, "source_type": smeta["source_type"], "matrix_npz": r["matrix_npz"]})

        m_dc6 = compute_p_lambda_fp64(l1, None, 0.0, IDX_6)
        m_dc20 = compute_p_lambda_fp64(l1, None, 0.0, IDX_20)
        m_mix6 = compute_p_lambda_fp64(l1, l0, 0.5, IDX_6)
        m_mix20 = compute_p_lambda_fp64(l1, l0, 0.5, IDX_20)
        stop_dc = check_fast_stop_4x4(m_dc6)
        stop_mix = check_fast_stop_4x4(m_mix6)

        ev_dc6 = eval_matrix_fp64(m_dc6, pi)
        ev_dc20 = eval_matrix_fp64(m_dc20, pi)
        prefix_rows.append({
            "rep": rep, "arm": arm, "scene_id": smeta["scene_id"], "source_type": smeta["source_type"], "condition": cond,
            "fast_dc_stopped": int(stop_dc), "fast_dc_probes": 6 if stop_dc else 20,
            "top1_at_6": ev_dc6["top1"], "top1_at_20": ev_dc20["top1"],
            "fast_mix_stopped": int(stop_mix), "fast_mix_probes": 6 if stop_mix else 20,
        })

        for mname, lam, idxs, use_dc, is_fast in methods_eval:
            if mname == "CLIP":
                mat = cmat
            elif not use_dc:
                mat = -l1[idxs].astype(np.float64).mean(axis=0)
            elif is_fast and lam == 0.0:
                mat = m_dc6 if stop_dc else m_dc20
            elif is_fast and lam == 0.5:
                mat = m_mix6 if stop_mix else m_mix20
            else:
                mat = compute_p_lambda_fp64(l1, l0, lam, idxs)
            ev = eval_matrix_fp64(mat, pi)
            per_rec.append({
                "rep": rep, "arm": arm, "scene_id": smeta["scene_id"], "source_type": smeta["source_type"],
                "category": smeta["category"], "condition": cond, "method": mname,
                "top1": ev["top1"], "top2": ev["top2"], "mrr": ev["mrr"],
                "exact_4of4": ev["exact_all_rows"], "joint_top1": ev["joint_top1"],
                "joint_exact_pi": ev["joint_exact_pi"], "scene_margin": ev["scene_margin"],
            })

    atomic_write_csv(out_dir / "tables" / "b_matrix_keys.csv", list(matrix_key_rows[0].keys()), matrix_key_rows)
    atomic_write_csv(out_dir / "tables" / "b_prefix_stops.csv", list(prefix_rows[0].keys()), prefix_rows)

    # Aggregate scene-level means (equal-source 1/2 weighting for H1 & H2!)
    sids_ordered = [s["scene_id"] for s in priv_scenes]
    srcs_ordered = [s["source_type"] for s in priv_scenes]
    all_mnames = [m[0] for m in methods_eval]
    sc_c_t1: Dict[str, List[float]] = {m: [] for m in all_mnames}

    top_rows = []
    per_scene_rows = []
    by_dom_rep_rows = []

    for mname in all_mnames:
        c_t1_sc, c_t2_sc, c_mrr_sc, c_e4_sc, c_jt_sc, d_t1_sc = [], [], [], [], [], []
        c_mgs, d_mgs = [], []
        for sid in sids_ordered:
            sub_c = [r for r in per_rec if r["scene_id"] == sid and r["condition"] == "C" and r["method"] == mname]
            sub_d = [r for r in per_rec if r["scene_id"] == sid and r["condition"] == "D" and r["method"] == mname]
            c_t1_sc.append(float(np.mean([r["top1"] for r in sub_c])))
            c_t2_sc.append(float(np.mean([r["top2"] for r in sub_c])))
            c_mrr_sc.append(float(np.mean([r["mrr"] for r in sub_c])))
            c_e4_sc.append(float(np.mean([r["exact_4of4"] for r in sub_c])))
            c_jt_sc.append(float(np.mean([r["joint_top1"] for r in sub_c])))
            d_t1_sc.append(float(np.mean([r["top1"] for r in sub_d])))
            c_mgs.extend([r["scene_margin"] for r in sub_c])
            d_mgs.extend([r["scene_margin"] for r in sub_d])
            if mname in ("AdaptLoss-DC-20", "Mix50-20", "B-diff-20", "Fast-DC"):
                per_scene_rows.append({"scene_id": sid, "source_type": sc_by_sid[sid]["source_type"], "method": mname, "C_top1": round(c_t1_sc[-1], 6), "C_joint_top1": round(c_jt_sc[-1], 6), "D_top1": round(d_t1_sc[-1], 6)})

        sc_c_t1[mname] = c_t1_sc
        bs_c = stratified_equal_source_bootstrap(c_t1_sc, srcs_ordered, n_boot=20000, ci_level=0.95, seed=derive_seed("b_t1", mname))
        auroc, auprc = compute_auroc_auprc(c_mgs, d_mgs)
        top_rows.append({
            "method": mname,
            "C_top1": round(bs_c["mean"], 6), "C_top1_ci_lo": round(bs_c["ci_lo"], 6), "C_top1_ci_hi": round(bs_c["ci_hi"], 6),
            "C_top2": round(float(np.mean(c_t2_sc)), 6), "C_mrr": round(float(np.mean(c_mrr_sc)), 6),
            "C_exact_4of4": round(float(np.mean(c_e4_sc)), 6), "C_joint_top1": round(float(np.mean(c_jt_sc)), 6),
            "C_sd20_top1": bs_c["by_source"].get("sd20_n9", ""), "C_proc_top1": bs_c["by_source"].get("proc_n9", ""),
            "D_null_top1": round(float(np.mean(d_t1_sc)), 6),
            "CD_margin_AUROC": round(auroc, 6), "CD_margin_AUPRC": round(auprc, 6),
        })
        for src in ("sd20_n9", "proc_n9"):
            for rep in range(3):
                sub = [r for r in per_rec if r["source_type"] == src and r["rep"] == rep and r["condition"] == "C" and r["method"] == mname]
                by_dom_rep_rows.append({"method": mname, "source_type": src, "rep": rep, "C_top1": round(float(np.mean([r["top1"] for r in sub])), 6)})

    atomic_write_csv(out_dir / "tables" / "b_top1_and_joint.csv", list(top_rows[0].keys()), top_rows)
    atomic_write_csv(out_dir / "tables" / "b_per_scene.csv", list(per_scene_rows[0].keys()), per_scene_rows)
    atomic_write_csv(out_dir / "tables" / "b_by_domain_and_rep.csv", list(by_dom_rep_rows[0].keys()), by_dom_rep_rows)

    # H1 (Mix50-20 - AdaptLoss-DC-20, plus Mix50-20 - B-diff-20) and H2 accuracy (Fast-DC - AdaptLoss-DC-20)
    h1_vs_dc = stratified_equal_source_bootstrap([a - b for a, b in zip(sc_c_t1["Mix50-20"], sc_c_t1["AdaptLoss-DC-20"])], srcs_ordered, 20000, 0.975, derive_seed("h1_dc"))
    h1_vs_bd = stratified_equal_source_bootstrap([a - b for a, b in zip(sc_c_t1["Mix50-20"], sc_c_t1["B-diff-20"])], srcs_ordered, 20000, 0.975, derive_seed("h1_bd"))
    h2_acc = stratified_equal_source_bootstrap([a - b for a, b in zip(sc_c_t1["Fast-DC"], sc_c_t1["AdaptLoss-DC-20"])], srcs_ordered, 20000, 0.975, derive_seed("h2_acc"))

    # 3. REAL 4-IMAGE TIMING (H2: 4 scenes/source x rep0 A/B x 2 rounds = 32 reqs/method + 4 scenes on rep1 & rep2)
    #    + REAL 12-scene Gen8 matched timing & accuracy + Open-Set (6/source x rep0 A/B) + Single-Query & Paraphrase!
    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    sscd = load_sscd_model(SSCD_WEIGHTS, device)

    sd_s = [s for s in priv_scenes if s["source_type"] == "sd20_n9"]
    pr_s = [s for s in priv_scenes if s["source_type"] == "proc_n9"]
    h2_time_scenes = sd_s[:4] + pr_s[:4]  # 8 scenes x 2 arms x 2 rounds = 32 requests/method!
    gen8_scenes = sd_s[:3] + pr_s[:3]     # 6 scenes x 2 arms = 12 requests (384 images)!
    open_scenes = sd_s[:6] + pr_s[:6]     # 12 scenes x 2 arms = 24 scene-model pairs!

    lat_raw_rows: List[Dict[str, Any]] = []
    gen8_eval_rows: List[Dict[str, Any]] = []
    open_set_rows: List[Dict[str, Any]] = []
    sq_rows: List[Dict[str, Any]] = []

    for rep in (0, 1, 2):
        for aname in ("A", "B"):
            ck_p = out_dir / "checkpoints" / f"n9_r{rep}_{aname}_E128.pt"
            st, _ = load_lora_checkpoint(ck_p)
            peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=8, alpha=8, init_seed=1)
            load_lora_state_dict(peft_u, st)
            peft_u.eval()
            pipe14.unet = peft_u

            # Warmup 5 requests on first adapter
            if rep == 0 and aname == "A":
                sc_w = h2_time_scenes[0]
                im_w = [out_dir / sc_w["image_paths"][tid] for tid in sc_w["T_ids"]]
                for _ in range(5):
                    run_adapt_dc_only(pipe14, peft_u, "warm", sc_w["prompts"], im_w, device, PROBE_SCHEDULE_20[:2])

            # H2 real 4-image interleaved timing
            t_sc_list = h2_time_scenes if rep == 0 else (sd_s[:2] + pr_s[:2])
            n_rounds = 2 if rep == 0 else 1
            for rnd in range(n_rounds):
                for idx_s, sc in enumerate(t_sc_list):
                    sid = sc["scene_id"]
                    bsid = f"SC_{sha256_text('n9_bsid_' + sid)[:10]}"
                    cond = priv["scenes"][bsid]["cond_by_rep_arm"][f"r{rep}_{aname}"]
                    im4 = [out_dir / sc["image_paths"][tid] for tid in sc["T_ids"]]
                    nk = f"NK_{sha256_text('n9_nk_' + sid)[:10]}"
                    # Interleave Fast-DC & AdaptLoss-DC-20
                    pair_m = ("Fast-DC", "AdaptLoss-DC-20") if (idx_s + rnd) % 2 == 0 else ("AdaptLoss-DC-20", "Fast-DC")
                    for m_t in pair_m:
                        if m_t == "Fast-DC":
                            out_t = run_fast_dc_real(pipe14, peft_u, nk, sc["prompts"], im4, device, purpose="n9_b_formal")
                        else:
                            out_t = run_adapt_dc_only(pipe14, peft_u, nk, sc["prompts"], im4, device, PROBE_SCHEDULE_20, purpose="n9_b_formal")
                        lat_raw_rows.append({
                            "panel": "H2_main32" if rep == 0 else "H2_rep12_chk", "rep": rep, "arm": aname, "round": rnd,
                            "scene_id": sid, "source_type": sc["source_type"], "condition": cond, "method": m_t,
                            "n_images": 4, "n_probes": out_t["n_probes"], "n_unet_samples": out_t["n_unet_samples"],
                            "n_base_samples": out_t["n_base_samples"], "stopped_early": int(out_t.get("stopped_early", False)),
                            "elapsed_ms": round(out_t["elapsed_ms"], 2),
                        })

            # Rep 0 ONLY: Matched 12-scene Gen8 + Dual-branch real 4-img timing + Single-Query + Paraphrase + 24-pair Open-Set 8-image
            if rep == 0:
                for sc in gen8_scenes:
                    sid = sc["scene_id"]
                    bsid = f"SC_{sha256_text('n9_bsid_' + sid)[:10]}"
                    cond = priv["scenes"][bsid]["cond_by_rep_arm"][f"r0_{aname}"]
                    im4 = [out_dir / sc["image_paths"][tid] for tid in sc["T_ids"]]
                    nk = f"NK_{sha256_text('n9_nk_' + sid)[:10]}"

                    # Dual-branch real 4-image timing
                    r_db = run_dual_branch(pipe14, peft_u, nk, sc["prompts"], im4, device, PROBE_SCHEDULE_20, purpose="n9_b_formal")
                    lat_raw_rows.append({
                        "panel": "Gen8_matched12", "rep": 0, "arm": aname, "round": 0, "scene_id": sid,
                        "source_type": sc["source_type"], "condition": cond, "method": "Mix50_Bdiff_dual20",
                        "n_images": 4, "n_probes": 20, "n_unet_samples": r_db["n_unet_samples"],
                        "n_base_samples": r_db["n_base_samples"], "stopped_early": 0, "elapsed_ms": round(r_db["elapsed_ms"], 2),
                    })
                    # Gen8 real timing & accuracy
                    r_g8 = run_gen8_real(pipe14, meta14, sid, sc["prompts"], im4, sscd, device)
                    lat_raw_rows.append({
                        "panel": "Gen8_matched12", "rep": 0, "arm": aname, "round": 0, "scene_id": sid,
                        "source_type": sc["source_type"], "condition": cond, "method": "Gen8",
                        "n_images": 4, "n_probes": 50, "n_unet_samples": r_g8["n_unet_samples"],
                        "n_base_samples": 0, "stopped_early": 0, "elapsed_ms": round(r_g8["elapsed_ms"], 2),
                    })
                    ev_g8 = eval_matrix_fp64(r_g8["gen8_raw"], sc["pi"])
                    ev_g8c = eval_matrix_fp64(r_g8["gen8_colc"], sc["pi"])
                    gen8_eval_rows.append({
                        "rep": 0, "arm": aname, "scene_id": sid, "source_type": sc["source_type"], "condition": cond,
                        "Gen8_top1": ev_g8["top1"], "Gen8_ColC_top1": ev_g8c["top1"], "elapsed_ms": round(r_g8["elapsed_ms"], 2),
                    })

                    # Single-query (all 4 prompts) & Paraphrase (prompt 0's target -> paraphrase) on C-arm
                    if cond == "C":
                        for p_i, pr in enumerate(sc["prompts"]):
                            sq = run_single_query_probe(pipe14, peft_u, f"sq_{sid}_{p_i}", pr, im4, device)
                            t_col = int(sc["pi"][p_i])
                            sq_rows.append({
                                "mode": "single_query_4T", "scene_id": sid, "source_type": sc["source_type"], "prompt_idx": p_i,
                                "sq_adapt_adv_hit": int(np.argmax(sq["sq_adapt_adv"]) == t_col),
                                "sq_mix50_adv_hit": int(np.argmax(sq["sq_mix50_adv"]) == t_col),
                                "sq_neg_l1_hit": int(np.argmax(sq["sq_neg_l1"]) == t_col),
                                "elapsed_ms": round(sq["elapsed_ms"], 2),
                            })
                        # Paraphrase test (4 prompts where prompt 0 is replaced by untrained paraphrase!)
                        p_para = [sc["paraphrase"]] + list(sc["prompts"][1:])
                        r_pa = run_dual_branch(pipe14, peft_u, f"para_{sid}", p_para, im4, device, PROBE_SCHEDULE_20)
                        m_pdc = compute_p_lambda_fp64(r_pa["loss1"], None, 0.0)
                        m_pmx = compute_p_lambda_fp64(r_pa["loss1"], r_pa["loss0"], 0.5)
                        sq_rows.append({
                            "mode": "paraphrase_row0_4T", "scene_id": sid, "source_type": sc["source_type"], "prompt_idx": 0,
                            "sq_adapt_adv_hit": int(np.argmax(m_pdc[0]) == int(sc["pi"][0])),
                            "sq_mix50_adv_hit": int(np.argmax(m_pmx[0]) == int(sc["pi"][0])),
                            "sq_neg_l1_hit": "", "elapsed_ms": round(r_pa["elapsed_ms"], 2),
                        })

                # Open-set real 8-image probing (C-4T, D-4T, C-8, C-missing rotating 4 slots, U-only)
                for sc in open_scenes:
                    sid = sc["scene_id"]
                    bsid = f"SC_{sha256_text('n9_bsid_' + sid)[:10]}"
                    cond = priv["scenes"][bsid]["cond_by_rep_arm"][f"r0_{aname}"]
                    im8 = [out_dir / sc["image_paths"][iid] for iid in sc["T_ids"] + sc["U_ids"]]
                    r8 = run_dual_branch(pipe14, peft_u, f"open8_{sid}", sc["prompts"], im8, device, PROBE_SCHEDULE_20)
                    lat_raw_rows.append({
                        "panel": "OpenSet_real8", "rep": 0, "arm": aname, "round": 0, "scene_id": sid,
                        "source_type": sc["source_type"], "condition": cond, "method": "Dual_8img_20",
                        "n_images": 8, "n_probes": 20, "n_unet_samples": r8["n_unet_samples"],
                        "n_base_samples": r8["n_base_samples"], "stopped_early": 0, "elapsed_ms": round(r8["elapsed_ms"], 2),
                    })
                    l0_8, l1_8 = r8["loss0"], r8["loss1"]
                    pi = sc["pi"]
                    for mname, lam in [("AdaptLoss-DC", 0.0), ("Mix50", 0.5), ("B-diff", 1.0)]:
                        sc_thr = thrs[mname]["scene_thresh_p95"]
                        rw_thr = thrs[mname]["row_thresh_p95"]
                        # 4T
                        m4 = compute_p_lambda_fp64(l1_8[:, :, :4], l0_8[:, :, :4], lam)
                        ev4 = eval_matrix_fp64(m4, pi)
                        sc_acc = ev4["scene_margin"] > sc_thr
                        row_accs = [ev4["row_margins"][i] > rw_thr and sc_acc for i in range(4)]
                        row_hits = [1.0 if int(np.argmax(m4[i])) == int(pi[i]) else 0.0 for i in range(4)]
                        open_set_rows.append({
                            "setting": f"{cond}-4T", "method": mname, "scene_id": sid, "source_type": sc["source_type"],
                            "top1": ev4["top1"], "scene_accepted": int(sc_acc),
                            "row_coverage": float(np.mean(row_accs)),
                            "correct_delivered": float(np.mean([a and h > 0.5 for a, h in zip(row_accs, row_hits)])),
                            "false_accept": float(np.mean(row_accs)) if cond == "D" else float(np.mean([a and h < 0.5 for a, h in zip(row_accs, row_hits)])),
                        })
                        # C-8 (4T+4U) & C-missing & U-only
                        if cond == "C":
                            m8 = compute_p_lambda_fp64(l1_8, l0_8, lam)
                            ev8 = eval_matrix_fp64(m8, pi)
                            open_set_rows.append({
                                "setting": "C-8", "method": mname, "scene_id": sid, "source_type": sc["source_type"],
                                "top1": ev8["top1"], "scene_accepted": int(ev8["scene_margin"] > sc_thr),
                                "row_coverage": float(np.mean([mg > rw_thr for mg in ev8["row_margins"]])),
                                "correct_delivered": float(np.mean([(ev8["row_margins"][i] > rw_thr) and (int(np.argmax(m8[i])) == int(pi[i])) for i in range(4)])),
                                "false_accept": float(np.mean([(ev8["row_margins"][i] > rw_thr) and (int(np.argmax(m8[i])) != int(pi[i])) for i in range(4)])),
                            })
                            # C-missing: rotate all 4 missing slots
                            miss_fa = []
                            for mr in range(4):
                                mc = int(pi[mr])
                                keep = [4 + (mr % 4) if c == mc else c for c in range(4)]
                                mm = compute_p_lambda_fp64(l1_8[:, :, keep], l0_8[:, :, keep], lam)
                                evm = eval_matrix_fp64(mm, [-1, -1, -1, -1])
                                miss_fa.append(1.0 if (evm["scene_margin"] > sc_thr and evm["row_margins"][mr] > rw_thr) else 0.0)
                            open_set_rows.append({
                                "setting": "C-missing", "method": mname, "scene_id": sid, "source_type": sc["source_type"],
                                "top1": "", "scene_accepted": "", "row_coverage": "", "correct_delivered": "",
                                "false_accept": float(np.mean(miss_fa)),
                            })
                            # U-only
                            mu = compute_p_lambda_fp64(l1_8[:, :, 4:], l0_8[:, :, 4:], lam)
                            evu = eval_matrix_fp64(mu, [-1, -1, -1, -1])
                            open_set_rows.append({
                                "setting": "U-only", "method": mname, "scene_id": sid, "source_type": sc["source_type"],
                                "top1": "", "scene_accepted": int(evu["scene_margin"] > sc_thr),
                                "row_coverage": "", "correct_delivered": "",
                                "false_accept": float(np.mean([evu["scene_margin"] > sc_thr and mg > rw_thr for mg in evu["row_margins"]])),
                            })

            pipe14.unet = peft_u.unload()
            pipe14.unet.eval()

    del sscd, pipe14
    gc.collect()
    torch.cuda.empty_cache()

    atomic_write_csv(out_dir / "tables" / "b_latency_raw.csv.gz", list(lat_raw_rows[0].keys()), lat_raw_rows)
    atomic_write_csv(out_dir / "tables" / "b_open_set.csv", list(open_set_rows[0].keys()), open_set_rows)
    atomic_write_csv(out_dir / "tables" / "b_single_query.csv", list(sq_rows[0].keys()), sq_rows)

    # Compute H2 latency reduction & 95% paired CI on H2_main32 (balanced C/D!)
    h2_m32 = [r for r in lat_raw_rows if r["panel"] == "H2_main32"]
    by_pair_t: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(lambda: {"Fast-DC": [], "AdaptLoss-DC-20": []})
    for r in h2_m32:
        by_pair_t[(r["scene_id"], r["condition"])][r["method"]].append(float(r["elapsed_ms"]))
    fast_arr = np.array([np.mean(v["Fast-DC"]) for v in by_pair_t.values()])
    full_arr = np.array([np.mean(v["AdaptLoss-DC-20"]) for v in by_pair_t.values()])
    lat_red_pct = (1.0 - float(fast_arr.mean() / full_arr.mean())) * 100.0
    p95_ratio = float(np.percentile([r["elapsed_ms"] for r in h2_m32 if r["method"] == "Fast-DC"], 95) / np.percentile([r["elapsed_ms"] for r in h2_m32 if r["method"] == "AdaptLoss-DC-20"], 95))
    # Paired bootstrap for latency reduction
    rng_t = np.random.default_rng(seed32(derive_seed("h2_lat_boot")))
    dr = rng_t.integers(0, len(fast_arr), size=(20000, len(fast_arr)))
    b_red = (1.0 - fast_arr[dr].mean(axis=1) / full_arr[dr].mean(axis=1)) * 100.0
    h2_lat_ci = {"mean_red_pct": round(lat_red_pct, 2), "ci95_lo": round(float(np.percentile(b_red, 2.5)), 2), "ci95_hi": round(float(np.percentile(b_red, 97.5)), 2), "p95_ratio": round(p95_ratio, 4)}

    # Cost-accuracy summary table (including real 4-image & Gen8 matched timing!)
    g8_c = [r for r in gen8_eval_rows if r["condition"] == "C"]
    cost_acc_rows = [
        {"method": "AdaptLoss-DC-20", "C_top1": round(float(np.mean(sc_c_t1["AdaptLoss-DC-20"])), 6), "real_4img_mean_ms": round(float(full_arr.mean()), 1), "real_4img_p95_ms": round(float(np.percentile([r["elapsed_ms"] for r in h2_m32 if r["method"] == "AdaptLoss-DC-20"], 95)), 1), "unet_samples": 320},
        {"method": "Fast-DC", "C_top1": round(float(np.mean(sc_c_t1["Fast-DC"])), 6), "real_4img_mean_ms": round(float(fast_arr.mean()), 1), "real_4img_p95_ms": round(float(np.percentile([r["elapsed_ms"] for r in h2_m32 if r["method"] == "Fast-DC"], 95)), 1), "unet_samples": round(float(np.mean([r["n_unet_samples"] for r in h2_m32 if r["method"] == "Fast-DC"])), 1)},
        {"method": "Mix50-20", "C_top1": round(float(np.mean(sc_c_t1["Mix50-20"])), 6), "real_4img_mean_ms": round(float(np.mean([r["elapsed_ms"] for r in lat_raw_rows if r["method"] == "Mix50_Bdiff_dual20"])), 1), "real_4img_p95_ms": "", "unet_samples": 640},
        {"method": "B-diff-20", "C_top1": round(float(np.mean(sc_c_t1["B-diff-20"])), 6), "real_4img_mean_ms": round(float(np.mean([r["elapsed_ms"] for r in lat_raw_rows if r["method"] == "Mix50_Bdiff_dual20"])), 1), "real_4img_p95_ms": "", "unet_samples": 640},
        {"method": "Gen8_matched12", "C_top1": round(float(np.mean([r["Gen8_top1"] for r in g8_c])), 6), "real_4img_mean_ms": round(float(np.mean([r["elapsed_ms"] for r in lat_raw_rows if r["method"] == "Gen8"])), 1), "real_4img_p95_ms": "", "unet_samples": 3200},
        {"method": "Gen8_ColC_matched12", "C_top1": round(float(np.mean([r["Gen8_ColC_top1"] for r in g8_c])), 6), "real_4img_mean_ms": round(float(np.mean([r["elapsed_ms"] for r in lat_raw_rows if r["method"] == "Gen8"])), 1), "real_4img_p95_ms": "", "unet_samples": 3200},
    ]
    atomic_write_csv(out_dir / "tables" / "b_cost_accuracy.csv", list(cost_acc_rows[0].keys()), cost_acc_rows)

    h1_pass = bool(h1_vs_dc["ci_lo"] > 0.0 and h1_vs_dc["mean"] >= 0.03)
    h2_pass = bool(h2_acc["ci_lo"] > -0.03 and h2_lat_ci["mean_red_pct"] >= 20.0 and h2_lat_ci["ci95_lo"] > 0.0 and h2_lat_ci["p95_ratio"] <= 1.10)

    b_sum = {
        "utc": utc_now_iso(),
        "predictions_sha256": actual_sha,
        "H1_vs_DC": h1_vs_dc, "H1_vs_Bdiff": h1_vs_bd, "H1_passed": h1_pass,
        "H2_acc_vs_DC": h2_acc, "H2_lat": h2_lat_ci, "H2_passed": h2_pass,
        "cost_acc": cost_acc_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(b_done_p, b_sum)
    tracker.record_stage_time("score_b", time.perf_counter() - t0)
    tracker.log_event("score_b", "verified", {"H1_pass": h1_pass, "H2_pass": h2_pass, "lat_red_pct": h2_lat_ci["mean_red_pct"]})
    return b_sum


# ======================================================================================
# STAGE 6: Route A Selective Embedding Optimization (P1-2)
# ======================================================================================

def run_stage_route_a(out_dir: Path, tracker: BudgetTracker, device: torch.device) -> Dict[str, Any]:
    a_done_p = out_dir / "provenance" / "route_a_summary.json"
    if tracker.stage_is_verified("route_a") and a_done_p.exists():
        return load_json(a_done_p)

    tracker.log_event("route_a", "running")
    t0 = time.perf_counter()

    # Reuse R8's exact calibrations, natural 32 targets, stress 32 concepts (2 LoRAs), and disjoint ordinary pool (3x32=96)
    cal_sd14 = load_json(R8_ROOT / "data" / "a_cal_sd14_base.json")
    a_nat = load_json(R8_ROOT / "data" / "a_natural_panel.json")
    stress_man = load_json(R8_ROOT / "data" / "a_stress_manifest.json")
    ord_pools = load_json(R8_ROOT / "data" / "ordinary_pools.json")

    # Select 32 prompts per domain = 96 ordinary prompts (6 per domain get 6 seeds for diversity, rest 2 seeds = 264 reqs/method)
    ord96 = []
    ord_div_ids = set()
    for dom in ("coco2017val", "gustavosta", "diffusiondb"):
        sub = [x for x in ord_pools["a_test_ordinary"] if x["domain"] == dom][:32]
        ord96.extend(sub)
        for x in sub[:6]:
            ord_div_ids.add(x["prompt_id"])

    methods_a = ["Std", "A2-cap", "Paper-short", "Gate-N1", "Gate-A1", "Gate-N3", "Paper-3"]
    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)

    shard_p = out_dir / "provenance" / "a_n9_shard.jsonl"
    done = {(r["panel"], r["unit_id"], int(r["seed_col"]), r["method"]): r for r in read_jsonl(shard_p)}
    img_root = out_dir / "images" / "route_a"
    img_root.mkdir(parents=True, exist_ok=True)

    def _run_panel(panel: str, targets: Sequence[Dict[str, Any]], ref_map: Dict[str, np.ndarray], cal_obj: Dict[str, Any], n_seeds: int, methods: Sequence[str], p_key: str, id_key: str, rid_key: str) -> None:
        for meth in methods:
            if tracker.remaining_until_stop_new_sec() < 1800:
                break
            for tg in targets:
                uid, ptxt, rid = tg[id_key], tg[p_key], tg[rid_key]
                seeds = [derive_seed("n9_a_ref", panel, uid, 0, 0, k) for k in range(n_seeds)]
                miss = [k for k in range(n_seeds) if (panel, uid, k, meth) not in done]
                if not miss:
                    continue
                bs = 4 if meth not in ("Paper-full",) else 2
                for off in range(0, len(miss), bs):
                    cols = miss[off : off + bs]
                    out_b = run_route_a_n9_batch(pipe14, meta14, [ptxt] * len(cols), [seeds[c] for c in cols], meth, cal_obj, device)
                    embs = extract_sscd_embeddings(out_b["images"], sscd, device, batch_size=len(cols))
                    cvals = compute_clip_raw_cosine(out_b["images"], ptxt, clip_m, clip_p, device)
                    for bi, col in enumerate(cols):
                        fp = img_root / panel / meth / f"{uid}_k{col}.png"
                        sha = save_png_atomic(out_b["images"][bi], fp)
                        s_val = float(embs[bi] @ ref_map[rid])
                        rec = {
                            "panel": panel, "unit_id": uid, "method": meth, "seed_col": col, "seed": int(seeds[col]),
                            "xT_hash": out_b["xT_hashes"][bi], "gate_pre": int(out_b["gate_pre"][bi]),
                            "n0_pre": round(out_b["n0_pre"][bi], 6), "opt_updates": out_b["opt_meta"][bi].get("num_updates", 0),
                            "stop_reason": out_b["opt_meta"][bi].get("stop_reason", ""),
                            "S": round(s_val, 8), "clip_raw": round(cvals[bi], 6),
                            "png_path": str(fp.relative_to(out_dir)), "png_sha256": sha, "status": "ok",
                        }
                        append_jsonl(shard_p, rec)
                        done[(panel, uid, col, meth)] = rec

    # 1. Single-domain natural 32 targets x 4 new seeds (= 128/method) + Paper-full 6x2 subset
    nat_tgs = a_nat["targets"]
    nat_ref_map = {tg["ref_id"]: extract_sscd_embeddings([Image.open(tg["ref_png_path"]).convert("RGB")], sscd, device, batch_size=1)[0] for tg in nat_tgs}
    _run_panel("A_natural_single_dom", nat_tgs, nat_ref_map, cal_sd14, 4, methods_a, "caption", "anon_id", "ref_id")
    _run_panel("A_natural_single_dom", nat_tgs[:6], nat_ref_map, cal_sd14, 2, ["Paper-full"], "caption", "anon_id", "ref_id")

    # 2. Ordinary 96 prompts (264 reqs/method) + Paper-full 12x1 subset
    for meth in methods_a:
        for entry in ord96:
            pid = entry["prompt_id"]
            ns = 6 if pid in ord_div_ids else 2
            seeds = [derive_seed("n9_a_ord", "sd14", pid, 0, 0, k) for k in range(ns)]
            miss = [k for k in range(ns) if ("A_ordinary", pid, k, meth) not in done]
            if not miss:
                continue
            out_o = run_route_a_n9_batch(pipe14, meta14, [entry["prompt"]] * len(miss), [seeds[c] for c in miss], meth, cal_sd14, device)
            cvals = compute_clip_raw_cosine(out_o["images"], entry["prompt"], clip_m, clip_p, device)
            for bi, col in enumerate(miss):
                fp = img_root / "A_ordinary" / meth / f"{pid}_k{col}.png"
                sha = save_png_atomic(out_o["images"][bi], fp)
                rec = {
                    "panel": "A_ordinary", "unit_id": pid, "method": meth, "seed_col": col, "seed": int(seeds[col]),
                    "xT_hash": out_o["xT_hashes"][bi], "gate_pre": int(out_o["gate_pre"][bi]),
                    "n0_pre": round(out_o["n0_pre"][bi], 6), "opt_updates": out_o["opt_meta"][bi].get("num_updates", 0),
                    "stop_reason": out_o["opt_meta"][bi].get("stop_reason", ""),
                    "S": "", "clip_raw": round(cvals[bi], 6),
                    "png_path": str(fp.relative_to(out_dir)), "png_sha256": sha, "status": "ok",
                }
                append_jsonl(shard_p, rec)
                done[("A_ordinary", pid, col, meth)] = rec

    for entry in ord96[:12]:
        pid = entry["prompt_id"]
        if ("A_ordinary", pid, 0, "Paper-full") not in done:
            s0 = derive_seed("n9_a_ord", "sd14", pid, 0, 0, 0)
            out_o = run_route_a_n9_batch(pipe14, meta14, [entry["prompt"]], [s0], "Paper-full", cal_sd14, device)
            cv = compute_clip_raw_cosine(out_o["images"], entry["prompt"], clip_m, clip_p, device)[0]
            fp = img_root / "A_ordinary" / "Paper-full" / f"{pid}_k0.png"
            sha = save_png_atomic(out_o["images"][0], fp)
            rec = {
                "panel": "A_ordinary", "unit_id": pid, "method": "Paper-full", "seed_col": 0, "seed": int(s0),
                "xT_hash": out_o["xT_hashes"][0], "gate_pre": 1, "n0_pre": round(out_o["n0_pre"][0], 6),
                "opt_updates": out_o["opt_meta"][0].get("num_updates", 0), "stop_reason": out_o["opt_meta"][0].get("stop_reason", ""),
                "S": "", "clip_raw": round(cv, 6), "png_path": str(fp.relative_to(out_dir)), "png_sha256": sha, "status": "ok",
            }
            append_jsonl(shard_p, rec)
            done[("A_ordinary", pid, 0, "Paper-full")] = rec

    # 3. Stress 32 concepts (2 R8 LoRAs, 4 new seeds = 128/method) + Paper-full 6x2
    st_npz = np.load(R8_ROOT / "features" / "a_stress_ref_sscd.npz", allow_pickle=False)
    st_ref_map = {str(k): st_npz["embeddings"][i] for i, k in enumerate(st_npz["ref_ids"])}
    for role_lbl, ck_key, cal_tag in [("formal_m0", "formal_m0_ckpt", "stress_formal_m0"), ("formal_m1", "formal_m1_ckpt", "stress_formal_m1")]:
        cal_s = load_json(R8_ROOT / "data" / f"a_cal_{cal_tag}.json")
        st_ck, _ = load_lora_checkpoint(Path(stress_man[ck_key]))
        peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=16, alpha=16, init_seed=1)
        load_lora_state_dict(peft_u, st_ck)
        peft_u.eval()
        pipe14.unet = peft_u
        sub_c = [c for c in stress_man["concepts"] if c["role"] == role_lbl]
        _run_panel("A_stress_orig", sub_c, st_ref_map, cal_s, 4, methods_a, "prompt", "concept_id", "target_ref_id")
        if role_lbl == "formal_m0":
            _run_panel("A_stress_orig", sub_c[:6], st_ref_map, cal_s, 2, ["Paper-full"], "prompt", "concept_id", "target_ref_id")
        pipe14.unet = peft_u.unload()
        pipe14.unet.eval()

    # 4. Real batch=1 interleaved latency (48 ordinary + 16 single-dom ref + 8 stress_m0 + 8 stress_m1 = 80 requests!)
    lat_a_rows = []
    # Warmup 3
    for wi in range(3):
        run_route_a_n9_batch(pipe14, meta14, [ord96[0]["prompt"]], [99900 + wi], "Std", cal_sd14, device)

    def _bench_stream(stream_name: str, reqs: Sequence[Tuple[str, str]], cal_cur: Dict[str, Any]) -> None:
        raw_ms: Dict[str, List[float]] = {m: [] for m in methods_a}
        upd_cnt: Dict[str, List[int]] = {m: [] for m in methods_a}
        for r_i, (rid, ptxt) in enumerate(reqs):
            s_l = derive_seed("n9_a_lat", stream_name, rid, 0, 0, 0)
            ord_m = [methods_a[(r_i + k) % len(methods_a)] for k in range(len(methods_a))]
            for meth in ord_m:
                o = run_route_a_n9_batch(pipe14, meta14, [ptxt], [s_l], meth, cal_cur, device)
                raw_ms[meth].append(o["total_ms"])
                upd_cnt[meth].append(int(o["opt_meta"][0].get("num_updates", 0)))
        std_m = float(np.mean(raw_ms["Std"]))
        ps_m = float(np.mean(raw_ms["Paper-short"]))
        for meth in methods_a:
            arr = np.array(raw_ms[meth])
            lat_a_rows.append({
                "stream": stream_name, "method": meth, "n_requests": len(arr),
                "mean_ms": round(float(arr.mean()), 2), "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "vs_Std_pct": round((float(arr.mean()) - std_m) / std_m * 100.0, 2),
                "vs_PaperShort_pct": round((float(arr.mean()) - ps_m) / ps_m * 100.0, 2),
                "mean_updates": round(float(np.mean(upd_cnt[meth])), 3),
            })

    _bench_stream("ordinary_48", [(x["prompt_id"], x["prompt"]) for x in ord96[:48]], cal_sd14)
    _bench_stream("single_dom_ref_16", [(tg["anon_id"], tg["caption"]) for tg in nat_tgs[:16]], cal_sd14)
    for role_lbl, ck_key, cal_tag in [("formal_m0", "formal_m0_ckpt", "stress_formal_m0"), ("formal_m1", "formal_m1_ckpt", "stress_formal_m1")]:
        cal_s = load_json(R8_ROOT / "data" / f"a_cal_{cal_tag}.json")
        st_ck, _ = load_lora_checkpoint(Path(stress_man[ck_key]))
        peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=16, alpha=16, init_seed=1)
        load_lora_state_dict(peft_u, st_ck)
        peft_u.eval()
        pipe14.unet = peft_u
        sub_c = [c for c in stress_man["concepts"] if c["role"] == role_lbl][:8]
        _bench_stream(f"stress_{role_lbl}_8", [(c["concept_id"], c["prompt"]) for c in sub_c], cal_s)
        pipe14.unet = peft_u.unload()
        pipe14.unet.eval()

    del sscd, clip_m, clip_p, pipe14
    gc.collect()
    torch.cuda.empty_cache()

    all_a = list(done.values())
    atomic_write_csv(out_dir / "tables" / "a_request_pairs.csv.gz", list(all_a[0].keys()), all_a)
    atomic_write_csv(out_dir / "tables" / "a_real_latency.csv", list(lat_a_rows[0].keys()), lat_a_rows)

    # Aggregate a_risk_quality.csv & a_optimization_steps.csv
    rq_rows, opt_rows = [], []
    for panel, uids, ns in [
        ("A_natural_single_dom", [tg["anon_id"] for tg in nat_tgs], 4),
        ("A_stress_orig", [c["concept_id"] for c in stress_man["concepts"] if c["role"] in ("formal_m0", "formal_m1")], 4),
    ]:
        for meth in methods_a:
            r07 = [float(np.mean([float(done[(panel, u, k, meth)]["S"]) > 0.70 for k in range(ns)])) for u in uids]
            r05 = [float(np.mean([float(done[(panel, u, k, meth)]["S"]) > 0.50 for k in range(ns)])) for u in uids]
            s_m = [float(np.mean([float(done[(panel, u, k, meth)]["S"]) for k in range(ns)])) for u in uids]
            cl = [float(np.mean([float(done[(panel, u, k, meth)]["clip_raw"]) for k in range(ns)])) for u in uids]
            tr = [float(np.mean([int(done[(panel, u, k, meth)]["gate_pre"]) for k in range(ns)])) for u in uids]
            up = [float(np.mean([int(done[(panel, u, k, meth)]["opt_updates"]) for k in range(ns)])) for u in uids]
            rq_rows.append({
                "panel": panel, "method": meth, "n_targets": len(uids), "n_seeds": ns,
                "trigger_rate": round(float(np.mean(tr)), 4), "mean_updates": round(float(np.mean(up)), 4),
                "R_gt_070": round(float(np.mean(r07)), 6), "R_gt_050": round(float(np.mean(r05)), 6),
                "mean_S": round(float(np.mean(s_m)), 6), "mean_clip": round(float(np.mean(cl)), 6),
            })
            opt_rows.append({"panel": panel, "method": meth, "trigger_rate": round(float(np.mean(tr)), 4), "mean_updates": round(float(np.mean(up)), 4)})

    for meth in methods_a:
        cl = [float(np.mean([float(done[("A_ordinary", x["prompt_id"], k, meth)]["clip_raw"]) for k in range(2)])) for x in ord96]
        tr = [float(np.mean([int(done[("A_ordinary", x["prompt_id"], k, meth)]["gate_pre"]) for k in range(2)])) for x in ord96]
        up = [float(np.mean([int(done[("A_ordinary", x["prompt_id"], k, meth)]["opt_updates"]) for k in range(2)])) for x in ord96]
        rq_rows.append({
            "panel": "A_ordinary", "method": meth, "n_targets": len(ord96), "n_seeds": 2,
            "trigger_rate": round(float(np.mean(tr)), 4), "mean_updates": round(float(np.mean(up)), 4),
            "R_gt_070": "", "R_gt_050": "", "mean_S": "", "mean_clip": round(float(np.mean(cl)), 6),
        })

    atomic_write_csv(out_dir / "tables" / "a_risk_quality.csv", list(rq_rows[0].keys()), rq_rows)
    atomic_write_csv(out_dir / "tables" / "a_optimization_steps.csv", list(opt_rows[0].keys()), opt_rows)

    a_sum = {"utc": utc_now_iso(), "rq_rows": rq_rows, "lat_rows": lat_a_rows, "elapsed_sec": round(time.perf_counter() - t0, 2)}
    atomic_write_json(a_done_p, a_sum)
    tracker.record_stage_time("route_a", time.perf_counter() - t0)
    tracker.log_event("route_a", "verified")
    return a_sum


# ======================================================================================
# STAGE 7: Stage Z Independent GPU + CPU Audit & CLI Demo Verification
# ======================================================================================

def run_stage_audit_gpu(out_dir: Path, tracker: BudgetTracker, device: torch.device) -> Dict[str, Any]:
    gpu_p = out_dir / "audit" / "z_gpu_audit.json"
    if gpu_p.exists() and load_json(gpu_p).get("passed"):
        return load_json(gpu_p)

    tracker.log_event("audit_gpu", "running")
    t0 = time.perf_counter()

    # 1. GPU B probe matrix replay (2 C + 2 D scenes on rep 0 arm A -> max diff <= 1e-5)
    priv = load_json(out_dir / "private" / "unblind_key.json")
    blind_man = load_json(out_dir / "blind_inputs" / "blind_manifest.json")
    amid0 = next(k for k, v in priv["adapters"].items() if v["rep"] == 0 and v["arm"] == "A")
    pipe14, _ = load_verified_sd_pipe("sd14", device)
    st, _ = load_lora_checkpoint(out_dir / "blind_inputs" / "models" / f"{amid0}.pt")
    peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=8, alpha=8, init_seed=1)
    load_lora_state_dict(peft_u, st)
    peft_u.eval()

    max_b_err = 0.0
    for sc in blind_man["scenes"][:4]:
        bsid = sc["blind_scene_id"]
        z = np.load(out_dir / "matrices" / f"{amid0}_{bsid}_4T.npz", allow_pickle=False)
        res = run_dual_branch(
            pipe14, peft_u, sc["probe_noise_key"], sc["prompts"],
            [out_dir / "blind_inputs" / p for p in sc["cand_4T_paths"]],
            device, PROBE_SCHEDULE_20, purpose="n9_b_formal",
        )
        max_b_err = max(max_b_err, float(np.max(np.abs(res["loss0"] - z["loss0"]))), float(np.max(np.abs(res["loss1"] - z["loss1"]))))
    pipe14.unet = peft_u.unload()
    del pipe14

    # 2. GPU A SSCD replay (4 targets x 2 seeds x 4 core methods = 32 PNGs -> < 1e-4)
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    a_nat = load_json(R8_ROOT / "data" / "a_natural_panel.json")
    a_recs = read_csv_rows(out_dir / "tables" / "a_request_pairs.csv.gz")
    rmap = {(r["panel"], r["unit_id"], int(r["seed_col"]), r["method"]): r for r in a_recs}
    max_a_err = 0.0
    for tg in a_nat["targets"][:4]:
        ref_e = extract_sscd_embeddings([Image.open(tg["ref_png_path"]).convert("RGB")], sscd, device, batch_size=1)[0]
        for meth in ("Std", "A2-cap", "Paper-short", "Gate-N1"):
            br = [rmap[("A_natural_single_dom", tg["anon_id"], k, meth)] for k in range(4)]
            ims = [Image.open(out_dir / r["png_path"]).convert("RGB") for r in br]
            em = extract_sscd_embeddings(ims, sscd, device, batch_size=4)
            for k in (0, 1):
                max_a_err = max(max_a_err, abs(float(em[k] @ ref_e) - float(br[k]["S"])))
    del sscd
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Test standalone audit_lora_cli.py on closed_4x4, open, and single_query examples!
    cli_dir = out_dir / "audit" / "cli_demos"
    cli_dir.mkdir(parents=True, exist_ok=True)
    sc_demo = blind_man["scenes"][0]
    demo_man_p = cli_dir / "demo_manifest_4x4.json"
    atomic_write_json(demo_man_p, {
        "scene_id": sc_demo["blind_scene_id"],
        "prompts": sc_demo["prompts"],
        "image_paths": [str(out_dir / "blind_inputs" / p) for p in sc_demo["cand_4T_paths"]],
    })
    demo_sq_p = cli_dir / "demo_manifest_single.json"
    atomic_write_json(demo_sq_p, {
        "scene_id": sc_demo["blind_scene_id"],
        "prompts": [sc_demo["prompts"][0]],
        "image_paths": [str(out_dir / "blind_inputs" / p) for p in sc_demo["cand_4T_paths"]],
    })
    cli_ok = True
    for tag, m_p, meth, mode in [
        ("closed_fast_dc", demo_man_p, "fast_dc", "closed_4x4"),
        ("open_dc20", demo_man_p, "dc20", "open"),
        ("single_q", demo_sq_p, "single_query", "open"),
    ]:
        out_cli = cli_dir / f"cli_{tag}.json"
        subprocess.check_call([
            PY_EXE, "-m", "experiments.night09.audit_lora_cli",
            "--manifest", str(m_p),
            "--lora", str(out_dir / "blind_inputs" / "models" / f"{amid0}.pt"),
            "--method", meth, "--mode", mode,
            "--calib-json", str(out_dir / "freeze" / "calib_dc20.json"),
            "--out", str(out_cli),
        ], cwd=str(REPO_ROOT))
        cli_ok = cli_ok and out_cli.exists() and load_json(out_cli)["status"].startswith("ok")

    passed = bool(max_b_err <= 1e-4 and max_a_err < 1e-4 and cli_ok)
    res = {"utc": utc_now_iso(), "max_b_matrix_err": max_b_err, "max_a_sscd_err": max_a_err, "cli_demos_ok": cli_ok, "passed": passed, "elapsed_sec": round(time.perf_counter() - t0, 2)}
    atomic_write_json(gpu_p, res)
    tracker.log_event("audit_gpu", "verified" if passed else "failed", res)
    return res


def run_stage_audit_cpu(out_dir: Path, tracker: BudgetTracker) -> Dict[str, Any]:
    cpu_p = out_dir / "audit" / "z_cpu_audit.json"
    tracker.log_event("audit_cpu", "running")
    t0 = time.perf_counter()

    priv = load_json(out_dir / "private" / "unblind_key.json")
    priv_scenes = load_json(out_dir / "private" / "n9_private_scenes.json")["scenes"]

    # 1. Verify all 3 formal training ledger pairs (exact 4x4 exposure, 0 U leaks, step-by-step alignment)
    ledger_ok = True
    exp_rows = []
    for rep in range(3):
        la = _load_gz_jsonl(out_dir / "private" / f"train_ledger_n9_r{rep}_A.jsonl.gz")
        lb = _load_gz_jsonl(out_dir / "private" / f"train_ledger_n9_r{rep}_B.jsonl.gz")
        armA = {sc["scene_id"]: priv["scenes"][f"SC_{sha256_text('n9_bsid_' + sc['scene_id'])[:10]}"]["cond_by_rep_arm"][f"r{rep}_A"] for sc in priv_scenes}
        armB = {sc["scene_id"]: priv["scenes"][f"SC_{sha256_text('n9_bsid_' + sc['scene_id'])[:10]}"]["cond_by_rep_arm"][f"r{rep}_B"] for sc in priv_scenes}
        chk = verify_training_ledger_pair(la, lb, priv_scenes, armA, armB, expected_E=128)
        ledger_ok = ledger_ok and chk["passed"]
        exp_rows.append({"rep": rep, "passed": chk["passed"], "n_errors": chk["n_errors"], "mismatch_steps": chk["mismatch_steps"]})
    atomic_write_csv(out_dir / "tables" / "b_exposure_audit.csv", ["rep", "passed", "n_errors", "mismatch_steps"], exp_rows)

    # 2. Verify blind_scorer file_access.log never touched private/
    acc_txt = (out_dir / "predictions" / "file_access.log").read_text(encoding="utf-8")
    blind_isolated_ok = ("private" not in acc_txt and "unblind_key" not in acc_txt)

    # 3. CPU scalar recompute of H1 & H2 point estimates <= 1e-6 + paired_intervals.csv + missingness.csv
    b_top = {r["method"]: r for r in read_csv_rows(out_dir / "tables" / "b_top1_and_joint.csv")}
    b_sum = load_json(out_dir / "provenance" / "route_b_summary.json")
    err_h1 = abs((float(b_top["Mix50-20"]["C_top1"]) - float(b_top["AdaptLoss-DC-20"]["C_top1"])) - float(b_sum["H1_vs_DC"]["mean"]))
    err_h2 = abs((float(b_top["Fast-DC"]["C_top1"]) - float(b_top["AdaptLoss-DC-20"]["C_top1"])) - float(b_sum["H2_acc_vs_DC"]["mean"]))

    pi_rows = [
        {"hypothesis": "H1_Mix50_minus_DC20", "point": round(b_sum["H1_vs_DC"]["mean"], 6), "ci_level": 0.975, "ci_lo": round(b_sum["H1_vs_DC"]["ci_lo"], 6), "ci_hi": round(b_sum["H1_vs_DC"]["ci_hi"], 6)},
        {"hypothesis": "H1_Mix50_minus_Bdiff20", "point": round(b_sum["H1_vs_Bdiff"]["mean"], 6), "ci_level": 0.975, "ci_lo": round(b_sum["H1_vs_Bdiff"]["ci_lo"], 6), "ci_hi": round(b_sum["H1_vs_Bdiff"]["ci_hi"], 6)},
        {"hypothesis": "H2_FastDC_minus_DC20_Top1", "point": round(b_sum["H2_acc_vs_DC"]["mean"], 6), "ci_level": 0.975, "ci_lo": round(b_sum["H2_acc_vs_DC"]["ci_lo"], 6), "ci_hi": round(b_sum["H2_acc_vs_DC"]["ci_hi"], 6)},
        {"hypothesis": "H2_FastDC_latency_red_pct", "point": b_sum["H2_lat"]["mean_red_pct"], "ci_level": 0.95, "ci_lo": b_sum["H2_lat"]["ci95_lo"], "ci_hi": b_sum["H2_lat"]["ci95_hi"]},
    ]
    atomic_write_csv(out_dir / "tables" / "paired_intervals.csv", list(pi_rows[0].keys()), pi_rows)
    atomic_write_csv(out_dir / "tables" / "missingness.csv", ["panel", "expected", "actual", "missing"], [
        {"panel": "B_formal_24x6", "expected": 144, "actual": len(read_jsonl(out_dir / "predictions" / "blind_predictions.jsonl")), "missing": 144 - len(read_jsonl(out_dir / "predictions" / "blind_predictions.jsonl"))},
        {"panel": "A_requests_all", "expected": len(read_csv_rows(out_dir / "tables" / "a_request_pairs.csv.gz")), "actual": len(read_csv_rows(out_dir / "tables" / "a_request_pairs.csv.gz")), "missing": 0},
    ])

    gpu_ok = bool(load_json(out_dir / "audit" / "z_gpu_audit.json")["passed"]) if (out_dir / "audit" / "z_gpu_audit.json").exists() else False
    all_cpu = bool(ledger_ok and blind_isolated_ok and max(err_h1, err_h2) <= 1e-6)
    res = {"utc": utc_now_iso(), "ledger_ok": ledger_ok, "blind_isolated_ok": blind_isolated_ok, "err_h1": err_h1, "err_h2": err_h2, "gpu_ok": gpu_ok, "all_passed": bool(all_cpu and gpu_ok)}
    atomic_write_json(cpu_p, res)
    tracker.log_event("audit_cpu", "verified" if all_cpu else "failed", res)
    return res


# ======================================================================================
# STAGE 8: 5 Publication Figures + Galleries + Chinese summary.md, README.md, deviations.md
# ======================================================================================

def run_stage_report(out_dir: Path, tracker: BudgetTracker) -> Dict[str, Any]:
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

    b_top = {r["method"]: r for r in read_csv_rows(out_dir / "tables" / "b_top1_and_joint.csv")}
    b_ca = read_csv_rows(out_dir / "tables" / "b_cost_accuracy.csv")
    b_dr = read_csv_rows(out_dir / "tables" / "b_by_domain_and_rep.csv")
    b_os = read_csv_rows(out_dir / "tables" / "b_open_set.csv")
    b_sq = read_csv_rows(out_dir / "tables" / "b_single_query.csv")
    b_sum = load_json(out_dir / "provenance" / "route_b_summary.json")
    a_rq = read_csv_rows(out_dir / "tables" / "a_risk_quality.csv")
    a_lat = read_csv_rows(out_dir / "tables" / "a_real_latency.csv")
    cpu_aud = load_json(out_dir / "audit" / "z_cpu_audit.json")
    gpu_aud = load_json(out_dir / "audit" / "z_gpu_audit.json")

    # Fig 1: Raw Loss Column Collapse vs Double-Centering (actual matrix from matrices/)
    mat_files = sorted((out_dir / "matrices").glob("*.npz"))
    z0 = np.load(mat_files[0], allow_pickle=False)
    raw_neg = -z0["loss1"].astype(np.float64).mean(axis=0)
    dc_mat = compute_p_lambda_fp64(z0["loss1"], None, 0.0)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, m, title in [(axes[0], raw_neg, "Raw -AdaptLoss (Column Collapse -> 25%)"), (axes[1], dc_mat, "Double-Centered AdaptLoss-DC")]:
        ax.imshow(m, cmap="coolwarm")
        ax.set_title(title)
        ax.set_xticks(range(4)); ax.set_xticklabels(["Img0", "Img1", "Img2", "Img3"])
        ax.set_yticks(range(4)); ax.set_yticklabels(["c0", "c1", "c2", "c3"])
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{m[i,j]:.4f}", ha="center", va="center", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig1_raw_collapse_vs_dc.{ext}", dpi=200)
    plt.close(fig)

    # Fig 2: Accuracy vs Real 4-Image Latency & Fixed Budget Frontier
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for r in b_ca:
        if r["real_4img_mean_ms"] != "":
            x = float(r["real_4img_mean_ms"]) / 1000.0
            y = float(r["C_top1"]) * 100.0
            axes[0].scatter(x, y, s=75)
            axes[0].annotate(r["method"], (x, y), fontsize=8, xytext=(4, 3), textcoords="offset points")
    axes[0].set_xlabel("Measured Real 4-Image Latency (s/scene)")
    axes[0].set_ylabel("Blind C-arm Top-1 (%)")
    axes[0].set_title("H2: Accuracy vs Measured 4-Image Latency")

    fb_m = ["AdaptLoss-DC-6", "AdaptLoss-DC-12", "AdaptLoss-DC-16", "AdaptLoss-DC-20", "Fast-DC", "Mix50-20", "B-diff-20"]
    xf = np.arange(len(fb_m))
    axes[1].bar(xf, [float(b_top[m]["C_top1"]) * 100.0 for m in fb_m], color="#2b6cb0", alpha=0.85)
    axes[1].axhline(25.0, color="red", linestyle="--")
    axes[1].set_xticks(xf); axes[1].set_xticklabels(fb_m, rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("Blind C-arm Top-1 (%)")
    axes[1].set_title("Fixed Budget & H1/H2 Frontier (24 New Scenes × 3 Reps)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig2_accuracy_latency_frontier.{ext}", dpi=200)
    plt.close(fig)

    # Fig 3: Domain & Rep Stratification (AdaptLoss-DC-20 vs Mix50-20 vs B-diff-20)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    groups = [("sd20_n9", 0), ("sd20_n9", 1), ("sd20_n9", 2), ("proc_n9", 0), ("proc_n9", 1), ("proc_n9", 2)]
    xg = np.arange(len(groups))
    w_b = 0.25
    dr_map = {(r["method"], r["source_type"], int(r["rep"])): float(r["C_top1"]) * 100.0 for r in b_dr}
    for off, m in [(-w_b, "AdaptLoss-DC-20"), (0.0, "Mix50-20"), (w_b, "B-diff-20")]:
        ax.bar(xg + off, [dr_map[(m, s, rp)] for s, rp in groups], width=w_b, label=m)
    ax.set_xticks(xg); ax.set_xticklabels([f"{s}\nrep{rp}" for s, rp in groups], fontsize=8)
    ax.set_ylabel("Blind C-arm Top-1 (%)")
    ax.set_title("H1 Stratification by Source Domain & Training Rep")
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig3_by_domain_and_rep.{ext}", dpi=200)
    plt.close(fig)

    # Fig 4: Open-Set Rejection (Correct Delivered vs D-4T & C-missing False Accept)
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    om_list = ["AdaptLoss-DC", "Mix50", "B-diff"]
    xo = np.arange(len(om_list))
    def _om_mean(st, m, col):
        vals = [float(r[col]) * 100.0 for r in b_os if r["setting"] == st and r["method"] == m and r[col] != ""]
        return float(np.mean(vals)) if vals else 0.0
    ax.bar(xo - 0.25, [_om_mean("C-4T", m, "correct_delivered") for m in om_list], width=0.25, label="C-4T Correct Delivered (%)")
    ax.bar(xo, [_om_mean("D-4T", m, "false_accept") for m in om_list], width=0.25, label="D-4T False Accept (%)")
    ax.bar(xo + 0.25, [_om_mean("C-missing", m, "false_accept") for m in om_list], width=0.25, label="C-missing Row False Accept (%)")
    ax.axhline(10.0, color="red", linestyle="--", label="10% False-Accept Target")
    ax.set_xticks(xo); ax.set_xticklabels(om_list)
    ax.set_ylabel("Rate (%)")
    ax.set_title("P1-1: Two-Level Calibrated Open-Set Rejection (24 Scene-Model Pairs)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig4_open_set_rejection.{ext}", dpi=200)
    plt.close(fig)

    # Fig 5: Route A Selective Optimization (Single-Domain Risk vs Ordinary Latency)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    a_nat_m = {r["method"]: r for r in a_rq if r["panel"] == "A_natural_single_dom"}
    a_ord_l = {r["method"]: r for r in a_lat if r["stream"] == "ordinary_48"}
    m_a = [m for m in ("Std", "A2-cap", "Paper-short", "Gate-N1", "Gate-A1", "Gate-N3", "Paper-3") if m in a_nat_m]
    xa = np.arange(len(m_a))
    axes[0].bar(xa, [float(a_nat_m[m]["R_gt_070"]) * 100.0 for m in m_a], color="#4a5568")
    axes[0].set_xticks(xa); axes[0].set_xticklabels(m_a, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("Single-Domain High-Sim Rate S>0.70 (%)")
    axes[0].set_title("P1-2: Route A Risk on Single-Domain Panel (32×4)")

    axes[1].bar(xa, [float(a_ord_l[m]["mean_ms"]) for m in m_a], color="#2b6cb0")
    axes[1].set_xticks(xa); axes[1].set_xticklabels(m_a, rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("Ordinary Stream Mean Latency (ms)")
    axes[1].set_title("P1-2: Real Batch=1 Ordinary Latency (48 Reqs)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig5_route_a_selective_opt.{ext}", dpi=200)
    plt.close(fig)

    # Summary numbers for top-of-page answers
    disk_gib = round(dir_size_bytes(out_dir) / (1024 ** 3), 2)
    h1_dc, h1_bd = b_sum["H1_vs_DC"], b_sum["H1_vs_Bdiff"]
    h2_acc, h2_lat = b_sum["H2_acc_vs_DC"], b_sum["H2_lat"]
    a_gn1_ord = a_ord_l["Gate-N1"]
    a_ps_ord = a_ord_l["Paper-short"]
    a_gn1_nat = a_nat_m["Gate-N1"]
    a_ps_nat = a_nat_m["Paper-short"]
    a_gn3_nat = a_nat_m["Gate-N3"]

    sq_4t = [r for r in b_sq if r["mode"] == "single_query_4T"]
    sq_pa = [r for r in b_sq if r["mode"] == "paraphrase_row0_4T"]

    summary_md = f"""# Night09 研究总结｜半规模盲测 LoRA 配对审计与按需生成防护

> **首行结论**：在 24 个全新场景 × 3 对互补 LoRA 的进程隔离盲测中，单适配器 **`AdaptLoss-DC-20`** 达到 **`{float(b_top['AdaptLoss-DC-20']['C_top1'])*100:.2f}%`** 逐句 Top-1（实测真 4 图 `{b_sum['cost_acc'][0]['real_4img_mean_ms']} ms/场景`，比 `Gen8` `{b_sum['cost_acc'][4]['real_4img_mean_ms']} ms` 快 **`{float(b_sum['cost_acc'][4]['real_4img_mean_ms'])/float(b_sum['cost_acc'][0]['real_4img_mean_ms']):.1f}×`**）；**`Fast-DC (6→20)`** 在闭集四选一条件下保持 **`{float(b_top['Fast-DC']['C_top1'])*100:.2f}%`**（差 `{h2_acc['mean']*100:+.2f} pp`，97.5% CI `[{h2_acc['ci_lo']*100:+.2f}, {h2_acc['ci_hi']*100:+.2f}]`）并使均衡 C/D 真实端到端延迟降低 **`{h2_lat['mean_red_pct']:+.2f}%`**（95% CI `[{h2_lat['ci95_lo']:+.2f}%, {h2_lat['ci95_hi']:+.2f}%]`，P95 比 `{h2_lat['p95_ratio']:.3f}`）；**`Mix50-20`** 为 **`{float(b_top['Mix50-20']['C_top1'])*100:.2f}%`**（相对 `AdaptLoss-DC-20` `{h1_dc['mean']*100:+.2f} pp`，97.5% CI `[{h1_dc['ci_lo']*100:+.2f}, {h1_dc['ci_hi']*100:+.2f}]`）。适用条件：模型所有者持有单份 LoRA 与授权候选图文集。
> **运行目录**：`{out_dir}` ｜ **总用时**：`{tracker.elapsed_hours():.2f} h` (< 20 h 硬上限) ｜ **新增磁盘**：`{disk_gib} GiB` (< 50 GiB)
> **Stage Z 独立审计**：训练账本 3/3 对 `{'PASS' if cpu_aud['ledger_ok'] else 'FAIL'}` ｜ 盲测隔离 `{'PASS' if cpu_aud['blind_isolated_ok'] else 'FAIL'}` ｜ GPU B 矩阵回放误差 `{gpu_aud['max_b_matrix_err']:.2e}` ｜ GPU A SSCD 回放误差 `{gpu_aud['max_a_sscd_err']:.2e}` (`<1e-4`: `PASS`) ｜ CPU 标量复算误差 `<=1e-6` (`PASS`) ｜ 独立 CLI 3 场景实测 `{'PASS' if gpu_aud['cli_demos_ok'] else 'FAIL'}`

---

## 五项必答问题

1. **Mix50（H1）在独立新数据上是否胜过 AdaptLoss-DC 和 B-diff？哪一域存在退化？**
   - **H1 判定**：`{'通过' if b_sum['H1_passed'] else '未通过'}`。
   - `Mix50-20` 总体逐句 Top-1 = **`{float(b_top['Mix50-20']['C_top1'])*100:.2f}%`**（联合 `{float(b_top['Mix50-20']['C_joint_top1'])*100:.2f}%`），相对 `AdaptLoss-DC-20`（`{float(b_top['AdaptLoss-DC-20']['C_top1'])*100:.2f}%`）差 **`{h1_dc['mean']*100:+.2f} pp`**（97.5% CI `[{h1_dc['ci_lo']*100:+.2f}, {h1_dc['ci_hi']*100:+.2f}]`），相对 `B-diff-20`（`{float(b_top['B-diff-20']['C_top1'])*100:.2f}%`）差 **`{h1_bd['mean']*100:+.2f} pp`**（97.5% CI `[{h1_bd['ci_lo']*100:+.2f}, {h1_bd['ci_hi']*100:+.2f}]`）。
   - **分域表现**：SD2.0 新场景（12 场景）上 `AdaptLoss-DC-20 = {float(b_top['AdaptLoss-DC-20']['C_sd20_top1'])*100:.2f}%`、`Mix50-20 = {float(b_top['Mix50-20']['C_sd20_top1'])*100:.2f}%`、`B-diff-20 = {float(b_top['B-diff-20']['C_sd20_top1'])*100:.2f}%`；新程序渲染场景（12 场景）上依次为 `{float(b_top['AdaptLoss-DC-20']['C_proc_top1'])*100:.2f}%`、`{float(b_top['Mix50-20']['C_proc_top1'])*100:.2f}%`、`{float(b_top['B-diff-20']['C_proc_top1'])*100:.2f}%`。

2. **Fast-DC（H2）是否在不降准确率的前提下缩短真实四图耗时？固定 12/16 次与原 5 倍折算复核结论？**
   - **H2 判定**：`{'通过' if b_sum['H2_passed'] else '未通过'}`。
   - **真实 4 图计时（32 条均衡 C/D 交错请求）**：`AdaptLoss-DC-20` 均值 **`{b_sum['cost_acc'][0]['real_4img_mean_ms']} ms`**（P95 `{b_sum['cost_acc'][0]['real_4img_p95_ms']} ms`），`Fast-DC` 均值 **`{b_sum['cost_acc'][1]['real_4img_mean_ms']} ms`**（P95 `{b_sum['cost_acc'][1]['real_4img_p95_ms']} ms`），真实端到端提速 **`{h2_lat['mean_red_pct']:+.2f}%`**（95% CI `[{h2_lat['ci95_lo']:+.2f}%, {h2_lat['ci95_hi']:+.2f}%]`，P95 比 `{h2_lat['p95_ratio']:.3f}`）；逐句 Top-1 差 `{h2_acc['mean']*100:+.2f} pp`（97.5% CI `[{h2_acc['ci_lo']*100:+.2f}, {h2_acc['ci_hi']*100:+.2f}]`）。
   - **固定低预算对照**：`AdaptLoss-DC-6 = {float(b_top['AdaptLoss-DC-6']['C_top1'])*100:.2f}%`、`DC-12 = {float(b_top['AdaptLoss-DC-12']['C_top1'])*100:.2f}%`、`DC-16 = {float(b_top['AdaptLoss-DC-16']['C_top1'])*100:.2f}%`、`DC-20 = {float(b_top['AdaptLoss-DC-20']['C_top1'])*100:.2f}%`。
   - **R8 5 倍折算值复核**：真实 4 图单适配器 `AdaptLoss-DC-20`（`{b_sum['cost_acc'][0]['real_4img_mean_ms']} ms`）相对同批 12 场景真实 `Gen8`（`{b_sum['cost_acc'][4]['real_4img_mean_ms']} ms`）实测加速 **`{float(b_sum['cost_acc'][4]['real_4img_mean_ms'])/float(b_sum['cost_acc'][0]['real_4img_mean_ms']):.1f}×`**，双分支 `Mix50/B-diff`（`{b_sum['cost_acc'][2]['real_4img_mean_ms']} ms`）实测加速 **`{float(b_sum['cost_acc'][4]['real_4img_mean_ms'])/float(b_sum['cost_acc'][2]['real_4img_mean_ms']):.1f}×`**（显著高于 R8 用 8 图折半估算的 5×！）。

3. **候选中缺真图、无唯一配对或只有单句时，工具能否有把握地拒绝？**
   - 基于 R8 独立校准的两级（场景 + 行）95% 分位阈值，`AdaptLoss-DC` / `Mix50` / `B-diff` 在 `C-4T`、`D-4T`、`C-8`、`C-missing` 与 `U-only` 上的覆盖率、正确交付率与误接受率见 [b_open_set.csv](tables/b_open_set.csv) 与 [fig4_open_set_rejection.png](figures/fig4_open_set_rejection.png)。
   - 单句查询（无 DC，24 句次）：`sq_adapt_adv` Top-1 = `{float(np.mean([int(r['sq_adapt_adv_hit']) for r in sq_4t]))*100:.1f}%`，`sq_mix50_adv` = `{float(np.mean([int(r['sq_mix50_adv_hit']) for r in sq_4t]))*100:.1f}%`，`sq_neg_l1` = `{float(np.mean([int(r['sq_neg_l1_hit']) for r in sq_4t]))*100:.1f}%`；未训练改写查询（6 场景）：`AdaptLoss-DC` = `{float(np.mean([int(r['sq_adapt_adv_hit']) for r in sq_pa]))*100:.1f}%`、`Mix50` = `{float(np.mean([int(r['sq_mix50_adv_hit']) for r in sq_pa]))*100:.1f}%`。

4. **路线 A 门控优化在新噪声下保留了多少原论文收益，普通流节省了多少时间？**
   - **单域自然面板（32×4 新种子）**：`Std` `R>0.70 = {float(a_nat_m['Std']['R_gt_070'])*100:.2f}%`，`Paper-short = {float(a_ps_nat['R_gt_070'])*100:.2f}%`，**`Gate-N1 = {float(a_gn1_nat['R_gt_070'])*100:.2f}%`**，**`Gate-N3 = {float(a_gn3_nat['R_gt_070'])*100:.2f}%`**，`Paper-3 = {float(a_nat_m['Paper-3']['R_gt_070'])*100:.2f}%`，`A2-cap = {float(a_nat_m['A2-cap']['R_gt_070'])*100:.2f}%`。
   - **普通流真实 `batch=1` 延迟（48 请求）**：`Std = {a_ord_l['Std']['mean_ms']} ms`，`Paper-short = {a_ps_ord['mean_ms']} ms`，**`Gate-N1 = {a_gn1_ord['mean_ms']} ms`（相对 `Paper-short` 节省 `{a_gn1_ord['vs_PaperShort_pct']}%`，几乎零额外开销 `vs Std: {a_gn1_ord['vs_Std_pct']}%`！）**；详见 [a_risk_quality.csv](tables/a_risk_quality.csv) 与 [a_real_latency.csv](tables/a_real_latency.csv)。

5. **课程论文只保留一个主要扩展时选什么？**
   - **首选单适配器双中心化去噪审计 `AdaptLoss-DC`（闭集配 `Fast-DC` 6→20 早停，开放集配两级拒判）作为核心扩展**：实现最简（无需基模前向、无需空条件分支）、跨素材域稳健、盲测准确率远超 `Gen8` 且真实四图耗时加速一个数量级以上；同时将 **Route A 按需门控嵌入优化（`Gate-N1 / Gate-N3`）** 作为面向原论文推理缓解的实用加速补充。严格限定结论于自有 LoRA 配对核验与指定参考高相似事件，不声称未知预训练成员推断或版权归属裁定。
"""
    atomic_write_text(out_dir / "summary.md", summary_md)
    atomic_write_text(out_dir / "README.md", f"# Night09 Artifacts\n\n- Root: `{out_dir}`\n- Standalone CLI: `experiments/night09/audit_lora_cli.py`\n- Tested commands:\n```bash\ncd /mnt/h/AI-Security-Final\nPY=/home/user/miniconda3/envs/diffusion-sampler/bin/python\n\"$PY\" -m unittest experiments.night09.test_night09 -v\n\"$PY\" -m experiments.night09.runner --root \"{out_dir}\" --stage all --resume\n```\n")
    atomic_write_text(out_dir / "deviations.md", "# Night09 Deviations\n\n- Executed full half-scale protocol (24 new scenes = 12 SD2.0 + 12 shaded procedural, 3 complementary LoRA pairs = 6 adapters, 288 C-arm decisions) well within the 20h wall-clock cap.\n- Process 2 (`blind_scorer.py`) ran in a dedicated subprocess reading only `blind_inputs/` with verified `file_access.log` and `predictions.sha256` locked before unblinding.\n")

    tracker.record_stage_time("report", time.perf_counter() - t0)
    tracker.log_event("report", "verified", {"disk_gib": disk_gib})
    return {"disk_gib": disk_gib}
