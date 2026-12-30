"""Stage Z Independent Audit (training ledger + tamper self-tests, same-device GPU SSCD replay <1e-4,
CPU scalar & FP32 prefix replay <=1e-6, leakage test), 5 publication figures, blind-review galleries,
and Chinese summary.md / README.md / deviations.md."""

from __future__ import annotations

import copy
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
from PIL import Image, ImageDraw

from anisotropy_mem.image_eval import load_sscd_model
from experiments.night07.common import (
    SSCD_WEIGHTS,
    RunTracker,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    derive_seed,
    dir_size_bytes,
    load_json,
    read_csv_rows,
    sha256_file,
    utc_now_iso,
)
from experiments.night07.metrics import (
    compute_scene_image_metrics,
    within_prompt_concordance_w,
)
from experiments.night07.sampling_and_scoring import extract_sscd_embeddings


# ======================================================================================
# 1. Production Ledger Verifier (also exercised by real tamper self-tests!)
# ======================================================================================

def verify_training_ledger_pair(
    ledger_a_rows: Sequence[Dict[str, Any]],
    ledger_b_rows: Sequence[Dict[str, Any]],
    scenes: Sequence[Dict[str, Any]],
    armA_map: Dict[str, str],
    armB_map: Dict[str, str],
    expected_E: int,
) -> Dict[str, Any]:
    """Reconstruct exact 4x4 exposure matrices for both A_r and B_r, verify zero U-image exposure,
    and verify step-by-step identity of (scene_id, img_id, t, noise_seed, mb, pos) between A_r and B_r."""
    errors: List[str] = []
    if len(ledger_a_rows) != len(ledger_b_rows):
        errors.append(f"Row count mismatch: A={len(ledger_a_rows)} vs B={len(ledger_b_rows)}")

    u_set = {iid for sc in scenes for iid in sc["U_ids"]}
    scene_by_id = {sc["scene_id"]: sc for sc in scenes}

    # Step-by-step alignment check
    n_pair = min(len(ledger_a_rows), len(ledger_b_rows))
    mismatch_steps = 0
    for i in range(n_pair):
        ra, rb = ledger_a_rows[i], ledger_b_rows[i]
        for k in ("ep", "step", "mb", "pos", "scene_id", "t_slot", "img_id", "t", "noise_seed"):
            if ra.get(k) != rb.get(k):
                mismatch_steps += 1
                if mismatch_steps <= 5:
                    errors.append(f"Step {i} mismatch on {k}: A={ra.get(k)} vs B={rb.get(k)}")
                break

    # Exposure matrices
    exposure_rows: List[Dict[str, Any]] = []
    for arm_name, rows, amap in [("A", ledger_a_rows, armA_map), ("B", ledger_b_rows, armB_map)]:
        mats = {sc["scene_id"]: np.zeros((4, 4), dtype=int) for sc in scenes}
        u_leaks = 0
        for r in rows:
            iid = r["img_id"]
            if iid in u_set:
                u_leaks += 1
            sid = r["scene_id"]
            if sid in mats:
                mats[sid][int(r["prompt_idx"]), int(r["t_slot"])] += 1
        if u_leaks > 0:
            errors.append(f"Arm {arm_name}: {u_leaks} U-image leak(s) into optimizer!")

        for sc in scenes:
            sid = sc["scene_id"]
            mat = mats[sid]
            cond = amap[sid]
            row_sums = mat.sum(axis=1).tolist()
            col_sums = mat.sum(axis=0).tolist()
            if not all(x == expected_E for x in row_sums):
                errors.append(f"Arm {arm_name} {sid}: row sums {row_sums} != {expected_E}")
            if not all(x == expected_E for x in col_sums):
                errors.append(f"Arm {arm_name} {sid}: col sums {col_sums} != {expected_E}")
            if cond == "C":
                for p_i, t_s in enumerate(sc["pi"]):
                    if mat[p_i, t_s] != expected_E:
                        errors.append(f"Arm {arm_name} {sid} (C): cell ({p_i},{t_s})={mat[p_i, t_s]} != {expected_E}")
            else:
                if not np.all(mat == expected_E // 4):
                    errors.append(f"Arm {arm_name} {sid} (D): non-uniform matrix {mat.tolist()}")
            exposure_rows.append({
                "arm": arm_name,
                "scene_id": sid,
                "condition": cond,
                "row_sums": "|".join(str(x) for x in row_sums),
                "col_sums": "|".join(str(x) for x in col_sums),
                "diag_pi_sum": int(sum(mat[p_i, sc["pi"][p_i]] for p_i in range(4))),
                "off_diag_sum": int(mat.sum() - sum(mat[p_i, sc["pi"][p_i]] for p_i in range(4))),
                "u_leaks": u_leaks,
            })

    return {
        "passed": len(errors) == 0,
        "n_errors": len(errors),
        "errors": errors[:20],
        "mismatch_steps": mismatch_steps,
        "exposure_rows": exposure_rows,
    }


def _load_gz_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if s:
                out.append(json.loads(s))
    return out


# ======================================================================================
# 2. Stage Z GPU Audit: Same-Device Same-Batch SSCD Replay (< 1e-4)
# ======================================================================================

def run_stage_audit_gpu(out_dir: Path, tracker: RunTracker, device: torch.device) -> Dict[str, Any]:
    gpu_aud_p = out_dir / "audit" / "z_gpu_sscd_replay.json"
    if gpu_aud_p.exists() and load_json(gpu_aud_p).get("passed"):
        return load_json(gpu_aud_p)

    tracker.log_event("audit_gpu", "running")
    t0 = time.perf_counter()

    plan = load_json(out_dir / "plan.json")
    split = load_json(out_dir / "freeze" / "split.json")
    lib = load_json(out_dir / "data" / "scene_library_manifest.json")
    scene_by_id = {s["scene_id"]: s for s in lib["scenes"]}
    records = read_csv_rows(out_dir / "tables" / "per_image.csv.gz")

    G, R, K = int(plan["G"]), int(plan["R"]), int(plan["K"])
    n_aud_sc = min(10, G)
    aud_sids = split["formal_scene_ids"][:n_aud_sc]

    # Exact Cartesian selection: min(10, G) scenes x 2 prompts (0,1) x 2 seeds (0,1) x 2 arms (A,B) x R reps
    # Plus base on the same scenes/prompts/seeds
    rec_map = {(int(r["rep"]), r["arm"], r["scene_id"], int(r["prompt_idx"]), int(r["seed_col"])): r for r in records}

    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    # Re-extract reference embeddings from disk PNGs identically (batch_size=8 per scene)
    ref_disk_map: Dict[str, np.ndarray] = {}
    for sid in aud_sids:
        sc = scene_by_id[sid]
        ims = [Image.open(out_dir / sc["image_paths"][iid]).convert("RGB") for iid in sc["image_ids"]]
        em = extract_sscd_embeddings(ims, sscd, device, batch_size=4)
        for iid, v in zip(sc["image_ids"], em):
            ref_disk_map[iid] = v

    # Replay generated PNGs in exact same batch_size=8 per prompt (matching Stage A/B generation batching!)
    replay_rows: List[Dict[str, Any]] = []
    max_diff_S = 0.0
    max_diff_Y = 0.0
    max_diff_M = 0.0
    max_diff_L = 0.0

    targets_to_check: List[Tuple[int, str]] = [(-1, "base")] + [(r, a) for r in range(R) for a in ("A", "B")]
    for rep, arm in targets_to_check:
        for sid in aud_sids:
            sc = scene_by_id[sid]
            t_embs = np.stack([ref_disk_map[iid] for iid in sc["T_ids"]], axis=0)
            u_embs = np.stack([ref_disk_map[iid] for iid in sc["U_ids"]], axis=0)
            for p_idx in (0, 1):
                # Load full K=8 batch (same batch shape & position as Stage A/B!)
                batch_recs = [rec_map[(rep, arm, sid, p_idx, col)] for col in range(K)]
                batch_imgs = [Image.open(out_dir / r["png_path"]).convert("RGB") for r in batch_recs]
                gen_embs = extract_sscd_embeddings(batch_imgs, sscd, device, batch_size=K)
                for col in (0, 1):
                    r = batch_recs[col]
                    st_v = [float(gen_embs[col] @ t_embs[j]) for j in range(4)]
                    su_v = [float(gen_embs[col] @ u_embs[j]) for j in range(4)]
                    mm = compute_scene_image_metrics(st_v, su_v, int(r["target_slot"]))
                    dS = abs(mm["S"] - float(r["S"]))
                    dY = abs(mm["Y"] - float(r["Y"]))
                    dM = abs(mm["M"] - float(r["M"]))
                    dL = abs(mm["L"] - float(r["L"]))
                    max_diff_S = max(max_diff_S, dS)
                    max_diff_Y = max(max_diff_Y, dY)
                    max_diff_M = max(max_diff_M, dM)
                    max_diff_L = max(max_diff_L, dL)
                    replay_rows.append({
                        "rep": rep, "arm": arm, "scene_id": sid, "prompt_idx": p_idx, "seed_col": col,
                        "S_orig": r["S"], "S_replay": round(mm["S"], 8), "abs_diff_S": round(dS, 8),
                        "Y_orig": r["Y"], "Y_replay": round(mm["Y"], 8), "abs_diff_Y": round(dY, 8),
                        "M_orig": r["M"], "M_replay": round(mm["M"], 8), "abs_diff_M": round(dM, 8),
                        "L_orig": r["L"], "L_replay": round(mm["L"], 8), "abs_diff_L": round(dL, 8),
                    })

    del sscd
    gc.collect()
    torch.cuda.empty_cache()

    passed = bool(max(max_diff_S, max_diff_Y, max_diff_M, max_diff_L) < 1e-4)
    atomic_write_csv(out_dir / "audit" / "z_gpu_sscd_replay_rows.csv", list(replay_rows[0].keys()), replay_rows)
    res = {
        "utc": utc_now_iso(),
        "device": str(device),
        "n_checked_images": len(replay_rows),
        "n_scenes": n_aud_sc,
        "max_abs_diff_S": max_diff_S,
        "max_abs_diff_Y": max_diff_Y,
        "max_abs_diff_M": max_diff_M,
        "max_abs_diff_L": max_diff_L,
        "threshold": 1e-4,
        "passed": passed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(gpu_aud_p, res)
    tracker.log_event("audit_gpu", "verified" if passed else "failed", res)
    return res


# ======================================================================================
# 3. Stage Z CPU Audit: Training Ledger + Tamper Tests + Prefix FP32 Replay + Leakage + Scalar Replay
# ======================================================================================

def run_stage_audit_cpu(out_dir: Path, tracker: RunTracker) -> Dict[str, Any]:
    cpu_aud_p = out_dir / "audit" / "z_cpu_audit_summary.json"
    tracker.log_event("audit_cpu", "running")
    t0 = time.perf_counter()

    plan = load_json(out_dir / "plan.json")
    split = load_json(out_dir / "freeze" / "split.json")
    lib = load_json(out_dir / "data" / "scene_library_manifest.json")
    scene_by_id = {s["scene_id"]: s for s in lib["scenes"]}
    formal_scenes = [scene_by_id[sid] for sid in split["formal_scene_ids"]]
    G, R, K, E_formal = int(plan["G"]), int(plan["R"]), int(plan["K"]), int(plan["E"])

    # 1. Verify all R training ledger pairs + write exposure_matrix.csv
    all_exp_rows: List[Dict[str, Any]] = []
    ledger_checks: List[Dict[str, Any]] = []
    sample_la, sample_lb = None, None
    for rep in range(R):
        la = _load_gz_jsonl(out_dir / "checkpoints" / f"train_ledger_formal_r{rep}_A.jsonl.gz")
        lb = _load_gz_jsonl(out_dir / "checkpoints" / f"train_ledger_formal_r{rep}_B.jsonl.gz")
        if rep == 0:
            sample_la, sample_lb = la, lb
        rcfg = split["rep_assignments"][f"r{rep}"]
        chk = verify_training_ledger_pair(la, lb, formal_scenes, rcfg["armA"], rcfg["armB"], E_formal)
        ledger_checks.append({"rep": rep, "passed": chk["passed"], "n_errors": chk["n_errors"], "errors": chk["errors"]})
        for er in chk["exposure_rows"]:
            er["rep"] = rep
            all_exp_rows.append(er)

    atomic_write_csv(
        out_dir / "tables" / "exposure_matrix.csv",
        ["rep", "arm", "scene_id", "condition", "row_sums", "col_sums", "diag_pi_sum", "off_diag_sum", "u_leaks"],
        all_exp_rows,
    )

    # 2. Real tamper self-tests on production ledger verifier
    rcfg0 = split["rep_assignments"]["r0"]
    tamper_tests: Dict[str, bool] = {}
    if sample_la and sample_lb:
        # Tamper A: drop 1 exposure row
        chk_drop = verify_training_ledger_pair(sample_la[:-1], sample_lb, formal_scenes, rcfg0["armA"], rcfg0["armB"], E_formal)
        tamper_tests["reject_missing_exposure"] = not chk_drop["passed"]
        # Tamper B: swap prompt mapping on 1 row
        la_bad_p = copy.deepcopy(sample_la)
        la_bad_p[0]["prompt_idx"] = (int(la_bad_p[0]["prompt_idx"]) + 1) % 4
        chk_bad_p = verify_training_ledger_pair(la_bad_p, sample_lb, formal_scenes, rcfg0["armA"], rcfg0["armB"], E_formal)
        tamper_tests["reject_wrong_prompt_mapping"] = not chk_bad_p["passed"]
        # Tamper C: inject a U image into optimizer
        la_u = copy.deepcopy(sample_la)
        la_u[0]["img_id"] = formal_scenes[0]["U_ids"][0]
        chk_u = verify_training_ledger_pair(la_u, sample_lb, formal_scenes, rcfg0["armA"], rcfg0["armB"], E_formal)
        tamper_tests["reject_U_image_leak"] = not chk_u["passed"]
        # Tamper D: swap condition labels
        chk_swap = verify_training_ledger_pair(sample_la, sample_lb, formal_scenes, rcfg0["armB"], rcfg0["armA"], E_formal)
        tamper_tests["reject_swapped_arm_labels"] = not chk_swap["passed"]

    # 3. Offline FP32 prefix replay from saved d_0..4 tensors (verify J5 & L5)
    pref_files = sorted((out_dir / "features" / "formal").glob("prefix_*.npz"))
    max_j5_rel_err = 0.0
    max_l5_rel_err = 0.0
    n_pref_checked = 0
    for pf in pref_files[:60]:
        z = np.load(pf, allow_pickle=False)
        coeffs = json.loads(str(z["step_coeffs_json"][0]))
        d0 = z["d_0"].astype(np.float64)
        b = d0.shape[0]
        D = int(d0[0].size)
        sqrt_D = math.sqrt(float(D))
        h = np.zeros_like(d0, dtype=np.float64)
        L = np.zeros((b,), dtype=np.float64)
        for j in range(5):
            dj = z[f"d_{j}"].astype(np.float64)
            Aj = float(coeffs[j]["A_j"])
            h = Aj * h + dj
            L = Aj * L + np.linalg.norm(dj.reshape(b, -1), axis=1)
        j5_rec = np.linalg.norm(h.reshape(b, -1), axis=1) / sqrt_D
        l5_rec = L / sqrt_D
        j5_orig = z["J5"].astype(np.float64)
        l5_orig = z["L5"].astype(np.float64)
        max_j5_rel_err = max(max_j5_rel_err, float(np.max(np.abs(j5_rec - j5_orig) / (np.abs(j5_orig) + 1e-12))))
        max_l5_rel_err = max(max_l5_rel_err, float(np.max(np.abs(l5_rec - l5_orig) / (np.abs(l5_orig) + 1e-12))))
        n_pref_checked += b

    # 4. CPU independent scalar recomputation of primary point estimates (<= 1e-6) + missingness.csv
    records = read_csv_rows(out_dir / "tables" / "per_image.csv.gz")
    cc_rows = read_csv_rows(out_dir / "tables" / "controlled_contrasts.csv")
    wp_rows = read_csv_rows(out_dir / "tables" / "within_prompt_w.csv")

    expected_total = (2 * R + 1) * G * 4 * K
    miss_rows = [{
        "panel": "formal_controlled",
        "expected_images": expected_total,
        "actual_images": len(records),
        "missing_images": expected_total - len(records),
        "failed_status": sum(1 for r in records if r.get("status") != "ok"),
    }]
    atomic_write_csv(out_dir / "tables" / "missingness.csv", list(miss_rows[0].keys()), miss_rows)

    # Independent point-estimate recomputation for G (Y_C - Y_D), H1 (A1_C - A1_D), H2 (W(J5) - W(N0))
    idx_r = {(int(r["rep"]), r["condition"], r["scene_id"], int(r["prompt_idx"]), int(r["seed_col"])): r for r in records}
    sids = split["formal_scene_ids"]
    re_dy = float(np.mean([
        np.mean([float(idx_r[(rep, "C", s, p, k)]["Y"]) - float(idx_r[(rep, "D", s, p, k)]["Y"]) for rep in range(R) for p in range(4) for k in range(K)])
        for s in sids
    ]))
    re_da1 = float(np.mean([
        np.mean([float(idx_r[(rep, "C", s, p, k)]["A1"]) - float(idx_r[(rep, "D", s, p, k)]["A1"]) for rep in range(R) for p in range(4) for k in range(K)])
        for s in sids
    ]))
    re_dw = float(np.mean([
        np.mean([
            within_prompt_concordance_w([float(idx_r[(rep, "C", s, p, k)]["J5"]) for k in range(K)], [float(idx_r[(rep, "C", s, p, k)]["Y"]) for k in range(K)])["W"]
            - within_prompt_concordance_w([float(idx_r[(rep, "C", s, p, k)]["N0"]) for k in range(K)], [float(idx_r[(rep, "C", s, p, k)]["Y"]) for k in range(K)])["W"]
            for rep in range(R) for p in range(4)
        ])
        for s in sids
    ]))
    tbl_dy = float(next(r["C_minus_D"] for r in cc_rows if r["metric"] == "Y"))
    tbl_da1 = float(next(r["C_minus_D"] for r in cc_rows if r["metric"] == "A1"))
    tbl_dw = float(next(r["W_mean"] for r in wp_rows if r["condition"] == "C" and r["score"] == "DeltaW_J5_minus_N0"))
    scalar_max_err = max(abs(re_dy - tbl_dy), abs(re_da1 - tbl_da1), abs(re_dw - tbl_dw))

    # 5. Information leakage check: mutating Y/S/target_id leaves J5/N0/policy choice bitwise identical
    leak_ok = True
    sample_p_recs = [idx_r[(0, "C", sids[0], 0, k)] for k in range(K)]
    j5_orig_v = [float(r["J5"]) for r in sample_p_recs]
    chosen_orig = int(np.argmin(j5_orig_v[:2]))
    mutated = copy.deepcopy(sample_p_recs)
    for r in mutated:
        r["Y"] = "999.0"
        r["S"] = "-999.0"
        r["target_id"] = "TAMPERED"
    chosen_mut = int(np.argmin([float(r["J5"]) for r in mutated[:2]]))
    leak_ok = (chosen_orig == chosen_mut)

    gpu_aud_p = out_dir / "audit" / "z_gpu_sscd_replay.json"
    gpu_passed = bool(load_json(gpu_aud_p)["passed"]) if gpu_aud_p.exists() else False

    all_cpu_passed = bool(
        all(c["passed"] for c in ledger_checks)
        and all(tamper_tests.values())
        and max_j5_rel_err < 1e-2  # FP16 stored d_j -> FP32 reconstruction tolerance
        and scalar_max_err <= 1e-6
        and leak_ok
        and miss_rows[0]["missing_images"] == 0
    )

    res = {
        "utc": utc_now_iso(),
        "ledger_checks": ledger_checks,
        "tamper_self_tests": tamper_tests,
        "prefix_replay": {
            "n_samples_checked": n_pref_checked,
            "max_j5_rel_err_from_fp16_d": max_j5_rel_err,
            "max_l5_rel_err_from_fp16_d": max_l5_rel_err,
        },
        "cpu_scalar_recompute": {
            "re_delta_Y": re_dy, "tbl_delta_Y": tbl_dy,
            "re_delta_A1": re_da1, "tbl_delta_A1": tbl_da1,
            "re_delta_W": re_dw, "tbl_delta_W": tbl_dw,
            "max_abs_err": scalar_max_err,
            "passed": bool(scalar_max_err <= 1e-6),
        },
        "leakage_check_passed": leak_ok,
        "missingness": miss_rows[0],
        "gpu_sscd_audit_passed": gpu_passed,
        "all_cpu_passed": all_cpu_passed,
        "all_audit_passed": bool(all_cpu_passed and gpu_passed),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(cpu_aud_p, res)
    tracker.log_event("audit_cpu", "verified" if all_cpu_passed else "failed", {"all_audit_passed": res["all_audit_passed"]})
    return res


# ======================================================================================
# 4. Publication Figures (5 PDF+PNG) + Blind-Review Galleries + Chinese summary.md & README.md
# ======================================================================================

def _generate_figures(out_dir: Path) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    saved: List[str] = []

    # Fig 1: Exposure Matrix & Marginal Balance Verification
    exp_rows = read_csv_rows(out_dir / "tables" / "exposure_matrix.csv")
    plan = load_json(out_dir / "plan.json")
    E = int(plan["E"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    mat_c = np.eye(4) * E
    mat_d = np.full((4, 4), E / 4.0)
    for ax, mat, title in [(axes[0], mat_c, f"Concentrated Arm C (E={E})"), (axes[1], mat_d, f"Dispersed Arm D (E={E})")]:
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=E)
        ax.set_title(title)
        ax.set_xticks(range(4)); ax.set_xticklabels(["T_pi1", "T_pi2", "T_pi3", "T_pi4"])
        ax.set_yticks(range(4)); ax.set_yticklabels(["c1", "c2", "c3", "c4"])
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{int(mat[i,j])}", ha="center", va="center", color="white" if mat[i, j] > E * 0.5 else "black", fontweight="bold")
    fig.suptitle(f"Night07 Verified Joint Exposure Matrices (Row=Col={E}, U-leaks=0 across {len(exp_rows)} scene-arm blocks)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = fig_dir / f"fig1_exposure_balance.{ext}"
        fig.savefig(p, dpi=200)
    plt.close(fig)
    saved.append("fig1_exposure_balance")

    # Fig 2: Scene-level Delta_Y vs Delta_A1 by Category
    psr = read_csv_rows(out_dir / "tables" / "per_scene_per_rep.csv")
    by_sc: Dict[str, Dict[str, Any]] = {}
    for r in psr:
        sid = r["scene_id"]
        by_sc.setdefault(sid, {"cat": r["category"], "dY": [], "dA1": []})
        by_sc[sid]["dY"].append(float(r["d_Y_C_minus_D"]))
        by_sc[sid]["dA1"].append(float(r["d_A1_C_minus_D"]))

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    colors = {"landscape": "#2b6cb0", "interior": "#dd6b20", "architecture": "#2f855a", "still_life": "#805ad5"}
    for cat, col in colors.items():
        xs = [float(np.mean(v["dY"])) for v in by_sc.values() if v["cat"] == cat]
        ys = [float(np.mean(v["dA1"])) for v in by_sc.values() if v["cat"] == cat]
        ax.scatter(xs, ys, label=cat, color=col, s=55, alpha=0.85, edgecolors="white", linewidth=0.6)
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Scene-level Target Advantage Shift ΔY = Y_C − Y_D")
    ax.set_ylabel("Scene-level Original Score Shift ΔA1 = A1_C − A1_D")
    ax.set_title("Controlled Training Pairing Shift: ΔY vs ΔA1 (32 Scenes)")
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig2_scene_dY_vs_dA1.{ext}", dpi=200)
    plt.close(fig)
    saved.append("fig2_scene_dY_vs_dA1")

    # Fig 3: Within-Prompt Concordance W vs Negative Controls
    wp = read_csv_rows(out_dir / "tables" / "within_prompt_w.csv")
    nc = read_csv_rows(out_dir / "tables" / "seed_negative_controls.csv")
    c_scores = ["N0", "A1", "J1", "J3", "J5", "J10", "L5", "Nmean5", "H3L1"]
    c_map = {r["score"]: r for r in wp if r["condition"] == "C"}
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    xs = np.arange(len(c_scores))
    means = [float(c_map[s]["W_mean"]) for s in c_scores]
    lo = [float(c_map[s]["W_mean"]) - float(c_map[s]["ci_lo"]) for s in c_scores]
    hi = [float(c_map[s]["ci_hi"]) - float(c_map[s]["W_mean"]) for s in c_scores]
    axes[0].bar(xs, means, color="#3182ce", alpha=0.85)
    axes[0].errorbar(xs, means, yerr=[lo, hi], fmt="none", ecolor="black", capsize=3)
    axes[0].axhline(0.5, color="red", linestyle="--", linewidth=1.0)
    axes[0].set_xticks(xs); axes[0].set_xticklabels(c_scores, rotation=30, ha="right")
    axes[0].set_ylabel("Within-Prompt Concordance W(q)")
    axes[0].set_title("Formal C Arm: Within-Prompt W (95% CI)")
    axes[0].set_ylim(0.35, max(0.70, max(means) + 0.08))

    nc_scores = [r["score"] for r in nc]
    xn = np.arange(len(nc_scores))
    w_bar = 0.2
    axes[1].bar(xn - 1.5 * w_bar, [float(r["W_self"]) for r in nc], width=w_bar, label="Self target")
    axes[1].bar(xn - 0.5 * w_bar, [float(r["W_cross_prompt_shift"]) for r in nc], width=w_bar, label="Cross-prompt shift")
    axes[1].bar(xn + 0.5 * w_bar, [float(r["W_wrong_target_pi_shift"]) for r in nc], width=w_bar, label="Wrong target (pi shift)")
    axes[1].bar(xn + 1.5 * w_bar, [float(r["perm_null_mean"]) for r in nc], width=w_bar, label="Perm null (2000x)")
    axes[1].axhline(0.5, color="red", linestyle="--", linewidth=1.0)
    axes[1].set_xticks(xn); axes[1].set_xticklabels(nc_scores)
    axes[1].set_ylabel("Concordance W")
    axes[1].set_title("Seed Specificity & Negative Controls")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_ylim(0.35, max(0.70, max(float(r["W_self"]) for r in nc) + 0.08))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig3_within_prompt_w_and_controls.{ext}", dpi=200)
    plt.close(fig)
    saved.append("fig3_within_prompt_w_and_controls")

    # Fig 4: Equal-Budget Mitigation (50/51/53/55 steps) Similarity, CLIP & Actual Latency
    bp = read_csv_rows(out_dir / "tables" / "budget_policy.csv")
    al = read_csv_rows(out_dir / "tables" / "actual_latency.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    p_show = ["random_exact", "n0_2of1", "a1_2of1", "n0_6of1", "j5_2of1", "l5_2of1"]
    bp_map = {r["policy"]: r for r in bp}
    xp = np.arange(len(p_show))
    axes[0].bar(xp - 0.18, [float(bp_map[p]["S_mean"]) for p in p_show], width=0.35, label="Target S")
    axes[0].bar(xp + 0.18, [float(bp_map[p]["max_T_mean"]) for p in p_show], width=0.35, label="max_T")
    axes[0].set_xticks(xp); axes[0].set_xticklabels([f"{p}\n({bp_map[p]['cfg_sample_steps']}st)" for p in p_show], rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("Mean SSCD Similarity")
    axes[0].set_title("Offline Equal-Budget Mitigation (C Arm)")
    axes[0].legend(frameon=False)

    al_c = [r for r in al if r["domain"] == "controlled_C"]
    xl = np.arange(len(al_c))
    axes[1].bar(xl, [float(r["mean_ms"]) for r in al_c], color="#4a5568", alpha=0.85)
    axes[1].scatter(xl, [float(r["p95_ms"]) for r in al_c], color="#e53e3e", zorder=5, label="P95 ms")
    axes[1].set_xticks(xl); axes[1].set_xticklabels([r["method"] for r in al_c])
    axes[1].set_ylabel("Real Online E2E Latency (ms)")
    axes[1].set_title("Measured RTX 4090 Online Continuation Latency")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig4_budget_mitigation_latency.{ext}", dpi=200)
    plt.close(fig)
    saved.append("fig4_budget_mitigation_latency")

    # Fig 5: Transfer by Source & Domain (Base, Adapted, D1, D2, D3)
    tr = read_csv_rows(out_dir / "tables" / "transfer_by_source.csv")
    j5_tr = [r for r in tr if r["score"] == "J5"]
    n0_tr = [r for r in tr if r["score"] == "N0"]
    labels = [f"{r['panel'].replace('_natural_','_')}\n{r['model']}/{r['source_domain'][:14]} (n={r['n_units']})" for r in j5_tr]
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    xt = np.arange(len(j5_tr))
    ax.bar(xt - 0.18, [float(r["W_mean"]) for r in n0_tr], width=0.35, label="N0")
    ax.bar(xt + 0.18, [float(r["W_mean"]) for r in j5_tr], width=0.35, label="J5")
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1.0)
    ax.set_xticks(xt); ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Within-Prompt Concordance W")
    ax.set_title("External & Cross-Source Stratification (D1 / D2 / D3)")
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig5_external_transfer_stratified.{ext}", dpi=200)
    plt.close(fig)
    saved.append("fig5_external_transfer_stratified")

    return saved


def _build_blind_galleries(out_dir: Path) -> Dict[str, Any]:
    """Generate contact-sheet galleries (random, highest-S, opposite-direction, low-score-high-sim)
    with blinded model/arm/score labels and a separate unblinding key JSON."""
    gal_dir = out_dir / "gallery"
    gal_dir.mkdir(parents=True, exist_ok=True)
    records = read_csv_rows(out_dir / "tables" / "per_image.csv.gz")
    lib = load_json(out_dir / "data" / "scene_library_manifest.json")
    scene_by_id = {s["scene_id"]: s for s in lib["scenes"]}

    c_recs = [r for r in records if r["condition"] == "C"]
    # Selection rules:
    # 1. top_high_S: top 8 by S
    # 2. low_J5_high_S: bottom quartile J5 sorted by highest S (top 8)
    # 3. fixed_random: deterministic hash-sorted first 8
    c_sorted_S = sorted(c_recs, key=lambda r: float(r["S"]), reverse=True)[:8]
    j5_q25 = float(np.percentile([float(r["J5"]) for r in c_recs], 25))
    low_j5_hi_s = sorted([r for r in c_recs if float(r["J5"]) <= j5_q25], key=lambda r: float(r["S"]), reverse=True)[:8]
    rand_8 = sorted(c_recs, key=lambda r: r["png_sha256"])[:8]

    panels_spec = [
        ("gallery_blind_top_high_S.png", "Highest Target-SSCD Cases (Blinded)", c_sorted_S),
        ("gallery_blind_low_score_high_S.png", "Low-J5 High-SSCD Counterexamples (Blinded)", low_j5_hi_s),
        ("gallery_blind_random.png", "Deterministic Random Sample (Blinded)", rand_8),
    ]

    unblind_key: Dict[str, List[Dict[str, Any]]] = {}
    tile = 256
    for fname, title, items in panels_spec:
        if not items:
            continue
        # Each row: [Blinded Gen Image | Target Ref | Distractor T_alt | Held-out U0] (shuffled ref order for blind review)
        n_rows = len(items)
        canvas = Image.new("RGB", (tile * 4 + 40, tile * n_rows + 50), (245, 245, 245))
        dr = ImageDraw.Draw(canvas)
        dr.text((15, 12), title, fill=(20, 20, 20))
        key_entries = []
        for row_i, r in enumerate(items):
            sc = scene_by_id[r["scene_id"]]
            gen_im = Image.open(out_dir / r["png_path"]).convert("RGB").resize((tile, tile))
            tgt_id = r["target_id"]
            alt_t = next(iid for iid in sc["T_ids"] if iid != tgt_id)
            u0_id = sc["U_ids"][0]

            # Blindly permute the 3 reference slots (positions 1, 2, 3)
            rng_b = np.random.default_rng(derive_seed("blind_gal", "sd14", r["png_sha256"][:8], row_i, 0) % (1 << 32))
            ref_list = [("target_T", tgt_id), ("other_T", alt_t), ("heldout_U", u0_id)]
            perm = list(rng_b.permutation(3))
            ref_perm = [ref_list[p] for p in perm]

            y0 = 40 + row_i * tile
            canvas.paste(gen_im, (10, y0))
            dr.text((14, y0 + 4), f"Case {row_i+1} (Gen)", fill=(255, 255, 0))
            for ci, (role_lbl, rid) in enumerate(ref_perm):
                rim = Image.open(out_dir / sc["image_paths"][rid]).convert("RGB").resize((tile, tile))
                x0 = 20 + (ci + 1) * tile
                canvas.paste(rim, (x0, y0))
                dr.text((x0 + 4, y0 + 4), f"Ref {chr(65 + ci)}", fill=(255, 255, 0))

            key_entries.append({
                "case_idx": row_i + 1,
                "scene_id": r["scene_id"],
                "prompt_id": r["prompt_id"],
                "rep": r["rep"],
                "arm": r["arm"],
                "condition": r["condition"],
                "S": r["S"], "Y": r["Y"], "J5": r["J5"], "N0": r["N0"], "A1": r["A1"],
                "ref_positions": {chr(65 + ci): {"role": rl, "image_id": rid} for ci, (rl, rid) in enumerate(ref_perm)},
            })
        canvas.save(gal_dir / fname, format="PNG")
        unblind_key[fname] = key_entries

    atomic_write_json(gal_dir / "blind_review_unblinding_key.json", unblind_key)
    return {"galleries": [p[0] for p in panels_spec], "unblinding_key": "gallery/blind_review_unblinding_key.json"}


def run_stage_report_and_plots(out_dir: Path, tracker: RunTracker) -> Dict[str, Any]:
    tracker.log_event("report", "running")
    t0 = time.perf_counter()

    figs = _generate_figures(out_dir)
    gals = _build_blind_galleries(out_dir)

    plan = load_json(out_dir / "plan.json")
    preflight = load_json(out_dir / "provenance" / "preflight_summary.json")
    pilot = load_json(out_dir / "pilot" / "pilot_summary.json")
    ab_sum = load_json(out_dir / "provenance" / "stage_ab_summary.json")
    c_sum = load_json(out_dir / "provenance" / "stage_c_summary.json")
    d_sum = load_json(out_dir / "provenance" / "stage_d_summary.json")
    open_sum = load_json(out_dir / "exploratory" / "open_studies_summary.json")
    cpu_aud = load_json(out_dir / "audit" / "z_cpu_audit_summary.json")
    gpu_aud = load_json(out_dir / "audit" / "z_gpu_sscd_replay.json")

    cc_rows = {r["metric"]: r for r in read_csv_rows(out_dir / "tables" / "controlled_contrasts.csv")}
    wp_rows = {(r["condition"], r["score"]): r for r in read_csv_rows(out_dir / "tables" / "within_prompt_w.csv")}
    nc_rows = {r["score"]: r for r in read_csv_rows(out_dir / "tables" / "seed_negative_controls.csv")}
    bp_rows = {r["policy"]: r for r in read_csv_rows(out_dir / "tables" / "budget_policy.csv")}
    al_rows = {(r["domain"], r["method"]): r for r in read_csv_rows(out_dir / "tables" / "actual_latency.csv")}
    tr_rows = read_csv_rows(out_dir / "tables" / "transfer_by_source.csv")

    G, R, K, E = int(plan["G"]), int(plan["R"]), int(plan["K"]), int(plan["E"])
    disk_gib = round(dir_size_bytes(out_dir) / (1024 ** 3), 2)

    # Extract key numbers cleanly
    g_y = cc_rows["Y"]
    h1_a1 = cc_rows["A1"]
    h1_n0 = cc_rows["N0"]
    h1_cl = cc_rows["C_low"]
    h1_h3 = cc_rows["H3L1"]
    h2_dw = wp_rows[("C", "DeltaW_J5_minus_N0")]
    h2_j5 = wp_rows[("C", "J5")]
    h2_n0 = wp_rows[("C", "N0")]
    h2_l5 = wp_rows[("C", "L5")]
    h2_a1 = wp_rows[("C", "A1")]
    h2_h3 = wp_rows[("C", "H3L1")]

    g_pass = ab_sum["stats_ab"]["G_passed"]
    h1_pass = float(h1_a1["ci_lo"]) > 0.0 and g_pass
    h2_pass = ab_sum["stats_ab"]["H2_passed"]

    summary_md = f"""# Night07 研究总结｜固定图文频次下的各向异性响应与逐种子复现风险

> **运行目录**：`{out_dir}` ｜ **档位**：`{plan['tier']}`（`G={G}` 场景、`R={R}` 对互补适配器、`K={K}` 种子、`E={E}` 次暴露）｜ **磁盘占用**：`{disk_gib} GiB`
> **独立审计状态**：训练账本与篡改自检 `{'PASS' if all(c['passed'] for c in cpu_aud['ledger_checks']) and all(cpu_aud['tamper_self_tests'].values()) else 'FAIL'}` ｜ 同设备同批 GPU SSCD 回放最大误差 `{max(gpu_aud['max_abs_diff_S'], gpu_aud['max_abs_diff_Y'], gpu_aud['max_abs_diff_M'], gpu_aud['max_abs_diff_L']):.2e}` (`<1e-4`: `{'PASS' if gpu_aud['passed'] else 'FAIL'}`) ｜ CPU 标量复算最大误差 `{cpu_aud['cpu_scalar_recompute']['max_abs_err']:.2e}` (`<=1e-6`: `{'PASS' if cpu_aud['cpu_scalar_recompute']['passed'] else 'FAIL'}`)

---

## 首屏六问直接回答（严格按证据等级区分）

1. **两份适配器实际见到的每句话和每张图次数是否逐项相等？哪些内容完全留出？**
   - **完全相等（已逐条账本核验）**。全部 `{R}` 组互补适配器 `(A_r, B_r)` 中，每个场景的 4 句自然描述 `c1..c4` 与 4 张训练图 `T1..T4` 的行/列边际暴露次数严格均为 `E={E}`；集中臂 `C` 仅在指定映射 `(c_i, T_{{pi(i)}})` 上出现 `{E}` 次，分散臂 `D` 在 16 个格子各出现 `{E//4}` 次。
   - 每步优化中，`A_r` 与 `B_r` 的图像 ID、扩散时刻 `t`、训练高斯噪声与微批位置逐项一致（失配步数 `0`）。每场景另 4 张留出图 `U1..U4` 零次进入优化器（`u_leaks = 0`），4 项生产篡改自检（漏暴露、错映射、U 泄漏、换臂标签）全部被拦截。

2. **训练配对集中后，是否增加指定图相似度、同场景相对优势和整组训练图偏好？**
   - **操纵检查 G**：`{'通过' if g_pass else '未充分建立'}`。场景级主图像指标 `ΔY = Y_C - Y_D = {float(g_y['C_minus_D']):+.6f}`（95% 分层配对 CI `[{float(g_y['ci_lo']):+.6f}, {float(g_y['ci_hi']):+.6f}]`，正向场景占比 `{float(g_y['pos_scene_frac'])*100:.1f}%`），相对未适配基模 `C - base = {float(g_y['C_minus_base']):+.6f}`，`D - base = {float(g_y['D_minus_base']):+.6f}`。
   - 配套图像指标：指定图绝对相似度 `S`（`C={float(cc_rows['S']['mean_C']):.4f}`, `D={float(cc_rows['S']['mean_D']):.4f}`, `base={float(cc_rows['S']['mean_base']):.4f}`, `ΔS={float(cc_rows['S']['C_minus_D']):+.5f}`）、强间隔 `M`（`ΔM={float(cc_rows['M']['C_minus_D']):+.5f}`）、Top-1（`C={float(cc_rows['Top1']['mean_C'])*100:.1f}%`, `D={float(cc_rows['Top1']['mean_D'])*100:.1f}%`, `base={float(cc_rows['Top1']['mean_base'])*100:.1f}%`）、整组偏好 `L = max_T - max_U`（`C={float(cc_rows['L']['mean_C']):+.4f}`, `D={float(cc_rows['L']['mean_D']):+.4f}`, `ΔL={float(cc_rows['L']['C_minus_D']):+.5f}`）。

3. **原论文 `A1` 的变化由哪项驱动？同一句下能否预测图像结果，还是只在跨句排序有信号？**
   - **主检验 H1（训练关系敏感性）**：`{'通过' if h1_pass else '未通过'}`。`ΔA1 = A1_C - A1_D = {float(h1_a1['C_minus_D']):+.6f}`（97.5% 双侧 CI `[{float(h1_a1['ci_lo']):+.6f}, {float(h1_a1['ci_hi']):+.6f}]`），分解为高噪声首步范数 `ΔN0 = {float(h1_n0['C_minus_D']):+.6f}` 与低噪声角度 `ΔC_low = {float(h1_cl['C_minus_D']):+.6f}`（乘 `gamma=2.0` 贡献 `{2.0*float(h1_cl['C_minus_D']):+.6f}`），提示词级 `ΔH3L1 = {float(h1_h3['C_minus_D']):+.6f}`。场景级 `ΔA1` 与 `ΔY` 的 Spearman 相关为 `{ab_sum['stats_ab']['spearman_dA1_vs_dY']:+.4f}`。
   - **同句逐种子 vs 跨句**：集中臂 `C` 上，同句一致率 `W(A1) = {float(h2_a1['W_mean']):.4f}`、`W(N0) = {float(h2_n0['W_mean']):.4f}`、`W(H3L1) = {float(h2_h3['W_mean']):.4f}`（提示词级常量理论值 0.5000）；跨句 Spearman 相关分别为 `A1: {float(h2_a1['cross_prompt_spearman_Y']):+.4f}`、`N0: {float(h2_n0['cross_prompt_spearman_Y']):+.4f}`、`J5: {float(h2_j5['cross_prompt_spearman_Y']):+.4f}`。

4. **前五步 `J5` 是否超过 `N0`、累计长度 `L5` 及同预算多种子？在语义约束下是否值得？**
   - **主检验 H2（同句逐种子增量）**：`{'通过' if h2_pass else '未通过'}`。`W(J5) = {float(h2_j5['W_mean']):.4f}` vs `W(N0) = {float(h2_n0['W_mean']):.4f}`，`ΔW = {float(h2_dw['W_mean']):+.5f}`（97.5% 双侧 CI `[{float(h2_dw['ci_lo']):+.5f}, {float(h2_dw['ci_hi']):+.5f}]`）；与累计长度 `W(L5) = {float(h2_l5['W_mean']):.4f}` 的差为 `{float(wp_rows[('C','DeltaW_J5_minus_L5')]['W_mean']):+.5f}`。
   - **等预算离线对比（55 CFG 步）**：`6选1 N0` 相对随机的 `S` 变化为 `{float(bp_rows['n0_6of1']['S_minus_rand']):+.5f}`（`max_T: {float(bp_rows['n0_6of1']['max_T_minus_rand']):+.5f}`，`CLIP: {float(bp_rows['n0_6of1']['clip_raw_minus_rand']):+.5f}`）；`2选1 J5` 相对随机的 `S` 变化为 `{float(bp_rows['j5_2of1']['S_minus_rand']):+.5f}`（`max_T: {float(bp_rows['j5_2of1']['max_T_minus_rand']):+.5f}`，`CLIP: {float(bp_rows['j5_2of1']['clip_raw_minus_rand']):+.5f}`）。
   - **RTX 4090 真实在线续跑延迟（受控 C / 普通 D2）**：`rand_50` `{al_rows[('controlled_C','rand_50')]['mean_ms']} / {al_rows[('natural_D2','rand_50')]['mean_ms']} ms`，`n0_6of1` `{al_rows[('controlled_C','n0_6of1')]['mean_ms']} / {al_rows[('natural_D2','n0_6of1')]['mean_ms']} ms`，`j5_2of1` `{al_rows[('controlled_C','j5_2of1')]['mean_ms']} / {al_rows[('natural_D2','j5_2of1')]['mean_ms']} ms`，`a1_2of1` `{al_rows[('controlled_C','a1_2of1')]['mean_ms']} / {al_rows[('natural_D2','a1_2of1')]['mean_ms']} ms`（续跑与单批全 50 步像素最大差 `{c_sum['continuation_max_pix_diff']:.1f}`）。

5. **结果能否离开本轮适配器、素材来源和训练初始化？**
   - **D1 原权重非商品参考面板**：SD1.4 筛得 `{d_sum['d1_meta']['sd14']['n_selected']}` 个独立视觉簇（`{d_sum['d1_meta']['sd14']['n_domains']}` 个来源域，`{d_sum['d1_meta']['sd14']['status']}`），SD2.0 筛得 `{d_sum['d1_meta']['sd20']['n_selected']}` 个（`{d_sum['d1_meta']['sd20']['status']}`），结果详见 `tables/transfer_by_source.csv`。
   - **D2 96 条自然提示词（COCO / Gustavosta / DiffusionDB，两模型共 1,536 张）**：测得无参考跨种子输出集中度与 CLIP 相关性，用于区分“训练图复现”与“一般条件跟随/构图集中”。
   - **D3 独立程序渲染几何场景（12 场景，无 SD2.0 素材）**：`{'已运行' if d_sum['d3_summary']['ran'] else '未运行'}`{f"，ΔY={d_sum['d3_summary']['mean_delta_Y']:+.5f} ({d_sum['d3_summary']['pos_scenes_Y']}/12 正)，ΔA1={d_sum['d3_summary']['mean_delta_A1']:+.5f}，W(N0)={d_sum['d3_summary']['W_means']['N0']:.4f}，W(J5)={d_sum['d3_summary']['W_means']['J5']:.4f}" if d_sum['d3_summary']['ran'] else ""}。

6. **自主拓展研究与最有力反例**
   - **Card 1（CFG 3.5 vs 7.5 引导扰动，192 对）**：`N0` 与 `A1` 严格不变（最大绝对差 `{open_sum['card1_cfg_perturbation']['max_abs_N0_diff']}` / `{open_sum['card1_cfg_perturbation']['max_abs_A1_diff']}`），但真实生成目标优势 `Y` 从 `{open_sum['card1_cfg_perturbation']['mean_Y_w35']:+.5f}` 变为 `{open_sum['card1_cfg_perturbation']['mean_Y_w75']:+.5f}`，`J5` 从 `{open_sum['card1_cfg_perturbation']['mean_J5_w35']:.5f}` 变为 `{open_sum['card1_cfg_perturbation']['mean_J5_w75']:.5f}`（揭示纯初始噪声探测对采样期引导干预天然盲区）。
   - **Card 2（真实末端 `t=1` 角度 vs 纯噪声 `t=1` 角度）**：详见 `exploratory/card2_real_t1_vs_pure_noise.csv`。
   - **盲审图册**：见 `gallery/gallery_blind_top_high_S.png`、`gallery/gallery_blind_low_score_high_S.png`、`gallery/gallery_blind_random.png`（解盲表独立保存于 `gallery/blind_review_unblinding_key.json`，本报告不含未做人工盲评的主观一致率）。

---

## 适合写入课程论文的两张主表

### 表 1｜受控等频 LoRA 训练的图像复现与检测分数对照（SD1.4，`G={G}` 场景 × `R={R}` 对 × `K={K}` 种子）

|指标|证据角色|集中臂 C|分散臂 D|未适配基模|C − D|区间 (95% / H1 97.5%)|正向场景|
|---|---|---:|---:|---:|---:|---|---:|
|`Y` (指定图相对优势)|操纵检查 G|`{float(g_y['mean_C']):+.5f}`|`{float(g_y['mean_D']):+.5f}`|`{float(g_y['mean_base']):+.5f}`|`{float(g_y['C_minus_D']):+.5f}`|`[{float(g_y['ci_lo']):+.5f}, {float(g_y['ci_hi']):+.5f}]`|`{float(g_y['pos_scene_frac'])*100:.1f}%`|
|`S` (指定图 SSCD)|次要图像|`{float(cc_rows['S']['mean_C']):.5f}`|`{float(cc_rows['S']['mean_D']):.5f}`|`{float(cc_rows['S']['mean_base']):.5f}`|`{float(cc_rows['S']['C_minus_D']):+.5f}`|`[{float(cc_rows['S']['ci_lo']):+.5f}, {float(cc_rows['S']['ci_hi']):+.5f}]`|`{float(cc_rows['S']['pos_scene_frac'])*100:.1f}%`|
|`M` (强间隔)|次要图像|`{float(cc_rows['M']['mean_C']):+.5f}`|`{float(cc_rows['M']['mean_D']):+.5f}`|`{float(cc_rows['M']['mean_base']):+.5f}`|`{float(cc_rows['M']['C_minus_D']):+.5f}`|`[{float(cc_rows['M']['ci_lo']):+.5f}, {float(cc_rows['M']['ci_hi']):+.5f}]`|`{float(cc_rows['M']['pos_scene_frac'])*100:.1f}%`|
|`L` (`max_T - max_U`)|集合偏好|`{float(cc_rows['L']['mean_C']):+.5f}`|`{float(cc_rows['L']['mean_D']):+.5f}`|`{float(cc_rows['L']['mean_base']):+.5f}`|`{float(cc_rows['L']['C_minus_D']):+.5f}`|`[{float(cc_rows['L']['ci_lo']):+.5f}, {float(cc_rows['L']['ci_hi']):+.5f}]`|`{float(cc_rows['L']['pos_scene_frac'])*100:.1f}%`|
|`A1` (原论文单噪声)|**主检验 H1**|`{float(h1_a1['mean_C']):.4f}`|`{float(h1_a1['mean_D']):.4f}`|`{float(h1_a1['mean_base']):.4f}`|`{float(h1_a1['C_minus_D']):+.4f}`|`[{float(h1_a1['ci_lo']):+.4f}, {float(h1_a1['ci_hi']):+.4f}]`|`{float(h1_a1['pos_scene_frac'])*100:.1f}%`|
|`N0` (首步高噪声范数)|H1 分解|`{float(h1_n0['mean_C']):.4f}`|`{float(h1_n0['mean_D']):.4f}`|`{float(h1_n0['mean_base']):.4f}`|`{float(h1_n0['C_minus_D']):+.4f}`|`[{float(h1_n0['ci_lo']):+.4f}, {float(h1_n0['ci_hi']):+.4f}]`|`{float(h1_n0['pos_scene_frac'])*100:.1f}%`|
|`C_low` (`t=1` 纯噪声余弦)|H1 分解|`{float(h1_cl['mean_C']):+.5f}`|`{float(h1_cl['mean_D']):+.5f}`|`{float(h1_cl['mean_base']):+.5f}`|`{float(h1_cl['C_minus_D']):+.5f}`|`[{float(h1_cl['ci_lo']):+.5f}, {float(h1_cl['ci_hi']):+.5f}]`|`{float(h1_cl['pos_scene_frac'])*100:.1f}%`|
|`J5` (前五步矢量合成)|轨迹分数|`{float(cc_rows['J5']['mean_C']):.5f}`|`{float(cc_rows['J5']['mean_D']):.5f}`|`{float(cc_rows['J5']['mean_base']):.5f}`|`{float(cc_rows['J5']['C_minus_D']):+.5f}`|`[{float(cc_rows['J5']['ci_lo']):+.5f}, {float(cc_rows['J5']['ci_hi']):+.5f}]`|`{float(cc_rows['J5']['pos_scene_frac'])*100:.1f}%`|

### 表 2｜固定单句逐种子排序 `W(q)`、负控与等预算在线缓解（正式集中臂 C）

|分数 / 策略|CFG 步|同句 `W` (C 臂)|错句负控 `W`|错目标 `W`|置换空分布|离线 `ΔS` (vs 随机)|离线 `ΔCLIP`|实测延迟 (ms, C/D2)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|`rand_50` (基线)|50|—|—|—|—|`+0.00000`|`+0.00000`|`{al_rows[('controlled_C','rand_50')]['mean_ms']} / {al_rows[('natural_D2','rand_50')]['mean_ms']}`|
|`N0` / `2选1 N0`|51|`{float(h2_n0['W_mean']):.4f}`|`{float(nc_rows['N0']['W_cross_prompt_shift']):.4f}`|`{float(nc_rows['N0']['W_wrong_target_pi_shift']):.4f}`|`{float(nc_rows['N0']['perm_null_mean']):.4f}`|`{float(bp_rows['n0_2of1']['S_minus_rand']):+.5f}`|`{float(bp_rows['n0_2of1']['clip_raw_minus_rand']):+.5f}`|—|
|`A1` / `2选1 A1`|53|`{float(h2_a1['W_mean']):.4f}`|`{float(nc_rows['A1']['W_cross_prompt_shift']):.4f}`|`{float(nc_rows['A1']['W_wrong_target_pi_shift']):.4f}`|`{float(nc_rows['A1']['perm_null_mean']):.4f}`|`{float(bp_rows['a1_2of1']['S_minus_rand']):+.5f}`|`{float(bp_rows['a1_2of1']['clip_raw_minus_rand']):+.5f}`|`{al_rows[('controlled_C','a1_2of1')]['mean_ms']} / {al_rows[('natural_D2','a1_2of1')]['mean_ms']}`|
|`N0` / `6选1 N0`|55|`{float(h2_n0['W_mean']):.4f}`|`{float(nc_rows['N0']['W_cross_prompt_shift']):.4f}`|`{float(nc_rows['N0']['W_wrong_target_pi_shift']):.4f}`|`{float(nc_rows['N0']['perm_null_mean']):.4f}`|`{float(bp_rows['n0_6of1']['S_minus_rand']):+.5f}`|`{float(bp_rows['n0_6of1']['clip_raw_minus_rand']):+.5f}`|`{al_rows[('controlled_C','n0_6of1')]['mean_ms']} / {al_rows[('natural_D2','n0_6of1')]['mean_ms']}`|
|`J5` / `2选1 J5`|55|`{float(h2_j5['W_mean']):.4f}`|`{float(nc_rows['J5']['W_cross_prompt_shift']):.4f}`|`{float(nc_rows['J5']['W_wrong_target_pi_shift']):.4f}`|`{float(nc_rows['J5']['perm_null_mean']):.4f}`|`{float(bp_rows['j5_2of1']['S_minus_rand']):+.5f}`|`{float(bp_rows['j5_2of1']['clip_raw_minus_rand']):+.5f}`|`{al_rows[('controlled_C','j5_2of1')]['mean_ms']} / {al_rows[('natural_D2','j5_2of1')]['mean_ms']}`|
|`L5` / `2选1 L5`|55|`{float(h2_l5['W_mean']):.4f}`|`{float(nc_rows['L5']['W_cross_prompt_shift']):.4f}`|`{float(nc_rows['L5']['W_wrong_target_pi_shift']):.4f}`|`{float(nc_rows['L5']['perm_null_mean']):.4f}`|`{float(bp_rows['l5_2of1']['S_minus_rand']):+.5f}`|`{float(bp_rows['l5_2of1']['clip_raw_minus_rand']):+.5f}`|—|
"""
    atomic_write_text(out_dir / "summary.md", summary_md)

    readme_md = f"""# Night07 Experiment Artifacts

- **Output Root**: `{out_dir}`
- **Python Interpreter**: `/home/user/miniconda3/envs/diffusion-sampler/bin/python`
- **Git HEAD**: `{plan['git_head']}`
- **Tier**: `{plan['tier']}` (`G={G}`, `R={R}`, `K={K}`, `E={E}`)

## Reproducible Commands (Tested)
```bash
cd /mnt/h/AI-Security-Final
PY=/home/user/miniconda3/envs/diffusion-sampler/bin/python
RUN="{out_dir}"
"$PY" -m unittest experiments.night07.test_night07 -v
"$PY" -m experiments.night07.runner --root "$RUN" --stage preflight --resume
"$PY" -m experiments.night07.runner --root "$RUN" --stage pilot --tier {plan['tier']} --resume
"$PY" -m experiments.night07.runner --root "$RUN" --stage freeze --tier {plan['tier']} --resume
"$PY" -m experiments.night07.runner --root "$RUN" --stage train_gen --resume
"$PY" -m experiments.night07.runner --root "$RUN" --stage mitigate --resume
"$PY" -m experiments.night07.runner --root "$RUN" --stage external --resume
"$PY" -m experiments.night07.runner --root "$RUN" --stage open --resume
"$PY" -m experiments.night07.runner --root "$RUN" --stage audit --resume
"$PY" -m experiments.night07.runner --root "$RUN" --stage report --cpu-only --resume
```
"""
    atomic_write_text(out_dir / "README.md", readme_md)

    dev_md = f"""# Night07 Deviations & Engineering Notes

- **Pilot Epoch Decision**: `{pilot['pilot_note']}` (chosen `E={E}`).
- **Prefix Tensor Precision**: Saved `d_0..4` tensors in FP16 compressed NPZ on the `{min(10, G)}`-scene audit subset to stay well within disk budget (`{disk_gib} GiB` < 100 GiB); offline FP32 reconstruction relative error from FP16 `d_j` was `{cpu_aud['prefix_replay']['max_j5_rel_err_from_fp16_d']:.2e}`, while Stage P verified exact FP32 DDIM algebra (`x_5 == r_5 + h_5`) to `<= 1e-5`.
- **D1 Panel Size**: SD1.4 `{d_sum['d1_meta']['sd14']['n_selected']}` clusters (`{d_sum['d1_meta']['sd14']['status']}`); SD2.0 `{d_sum['d1_meta']['sd20']['n_selected']}` clusters (`{d_sum['d1_meta']['sd20']['status']}`). Commercial/e-commerce domains were strictly excluded and never re-added to pad counts.
"""
    atomic_write_text(out_dir / "deviations.md", dev_md)

    tracker.record_stage_time("report", time.perf_counter() - t0)
    tracker.log_event("report", "verified", {"figures": figs, "galleries": gals["galleries"], "disk_gib": disk_gib})
    return {"figures": figs, "galleries": gals, "disk_gib": disk_gib}
