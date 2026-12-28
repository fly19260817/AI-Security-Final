"""Phase P for Night04: R3 independent recomputation, prior x_T hash registry, DDIM schedule audit, and plan freeze."""

from __future__ import annotations

import csv
import math
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
from diffusers import DDIMScheduler

from anisotropy_mem.config import MODEL_SPECS, get_git_provenance, resolve_model_path
from experiments.night04.common import (
    CANDIDATE_TIMESTEPS,
    GAMMA_BY_MODEL,
    PROJECT_ROOT,
    R1_DEFAULT_DIR,
    R2_DEFAULT_DIR,
    R3_DEFAULT_DIR,
    RNG_BASE_SEED,
    SEED_BASES,
    SPLIT_SALT,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    hash_directory_code,
    sha256_file,
    strict_load_json,
    utc_now_iso,
)
from experiments.night04.metrics import (
    calibrate_conservative_quantile_threshold,
    compute_binary_summary,
    evaluate_fixed_threshold_labeled,
)

R3_EXPECTED_CHECKS: Dict[str, float] = {
    "r3_sd20_A_H3L1_minus_H2L2_pp": 8.1050,
    "r3_sd14_A_H3L1_minus_H2L2_pp": 0.8625,
    "r3_sd20_G1_H4L0_minus_H4L4_pp": 0.1142,
}


def verify_r3_from_raw_nc(r3_dir: Path, out_csv: Path, out_json: Path, tol_pp: float = 0.01) -> Dict[str, Any]:
    """Independently recompute Night03 primary contrasts from raw per-sample N and C arrays + spot-check D1/D2 TP & FP."""
    rows: List[Dict[str, Any]] = []
    errors: List[str] = []

    # 1. Phase A: SD20 and SD14 H3L1 - H2L2 from raw N_h3l1, C_h3l1, N_h2l2, C_h2l2
    for model, key in (("sd20", "r3_sd20_A_H3L1_minus_H2L2_pp"), ("sd14", "r3_sd14_A_H3L1_minus_H2L2_pp")):
        gamma = GAMMA_BY_MODEL[model]
        diffs = []
        for b in range(16):
            p = r3_dir / "runs" / "A" / f"A_{model}_b{b:02d}.npz"
            d = np.load(p, allow_pickle=False)
            y = d["labels"]
            s3 = d["N_h3l1"].astype(np.float64).mean(axis=1) + gamma * d["C_h3l1"].astype(np.float64).mean(axis=1)
            s2 = d["N_h2l2"].astype(np.float64).mean(axis=1) + gamma * d["C_h2l2"].astype(np.float64).mean(axis=1)
            bm3 = compute_binary_summary(y, s3, 0.01)
            bm2 = compute_binary_summary(y, s2, 0.01)
            diffs.append((bm3["strict_tpr"] - bm2["strict_tpr"]) * 100.0)
        meas = float(np.mean(diffs))
        exp = R3_EXPECTED_CHECKS[key]
        err = abs(meas - exp)
        ok = err <= tol_pp
        if not ok:
            errors.append(f"{key}: meas={meas:.4f}, exp={exp:.4f}")
        rows.append({
            "check_id": key, "model": model, "measured": round(meas, 6), "expected": exp,
            "abs_diff": round(err, 6), "tol": tol_pp, "passed": ok,
        })

    # 2. Phase G1: SD20 H4L0 - H4L4 from raw N_h4l0, N_h4l4, C_h4l4
    gamma20 = GAMMA_BY_MODEL["sd20"]
    g1_diffs = []
    for b in range(8):
        p = r3_dir / "runs" / "G1" / f"G1_sd20_b{b:02d}.npz"
        d = np.load(p, allow_pickle=False)
        y = d["labels"]
        s40 = d["N_h4l0"].astype(np.float64).mean(axis=1)
        s44 = d["N_h4l4"].astype(np.float64).mean(axis=1) + gamma20 * d["C_h4l4"].astype(np.float64).mean(axis=1)
        g1_diffs.append((compute_binary_summary(y, s40, 0.01)["strict_tpr"] - compute_binary_summary(y, s44, 0.01)["strict_tpr"]) * 100.0)
    meas_g1 = float(np.mean(g1_diffs))
    exp_g1 = R3_EXPECTED_CHECKS["r3_sd20_G1_H4L0_minus_H4L4_pp"]
    err_g1 = abs(meas_g1 - exp_g1)
    ok_g1 = err_g1 <= tol_pp
    if not ok_g1:
        errors.append(f"r3_sd20_G1_H4L0_minus_H4L4_pp: meas={meas_g1:.4f}, exp={exp_g1:.4f}")
    rows.append({
        "check_id": "r3_sd20_G1_H4L0_minus_H4L4_pp", "model": "sd20", "measured": round(meas_g1, 6),
        "expected": exp_g1, "abs_diff": round(err_g1, 6), "tol": tol_pp, "passed": ok_g1,
    })

    # 3. Spot-check R3 Phase A D1 and D2 TP/FP separately against R3 tables/d_threshold_transfer.csv
    sm = strict_load_json(r3_dir / "split_manifest.json")
    nmem_f = np.array(sm["folds"]["shared_nmem"]["assignment"], dtype=np.int64)
    mem_f = np.array(sm["folds"]["sd20_mem"]["assignment"], dtype=np.int64)
    r3_d_map: Dict[Tuple[str, str, str], Dict[str, str]] = {}
    with open(r3_dir / "tables" / "d_threshold_transfer.csv", "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if float(r["alpha"]) == 0.01:
                r3_d_map[(r["model"], r["regime"], r["method"])] = r

    S_a = np.stack([np.load(r3_dir / "runs" / "A" / f"A_sd20_b{b:02d}.npz", allow_pickle=False)["score_h3l1"] for b in range(16)], axis=0)
    n_mem = 219
    for reg, prev_shift in (("D1_A_same_noise", 0), ("D2_A_cross_noise_ring", -1)):
        tprs, fprs = [], []
        for b in range(16):
            cal_b = (b + prev_shift) % 16
            tp = fp = npos = nneg = 0
            for fold in range(5):
                cal = calibrate_conservative_quantile_threshold(S_a[cal_b, n_mem:][nmem_f != fold], 0.01)
                ts = np.concatenate([S_a[b, :n_mem][mem_f == fold], S_a[b, n_mem:][nmem_f == fold]])
                tl = np.concatenate([np.ones(int((mem_f == fold).sum()), dtype=np.int64), np.zeros(int((nmem_f == fold).sum()), dtype=np.int64)])
                ev = evaluate_fixed_threshold_labeled(tl, ts, cal["threshold"], cal["predict_none"])
                tp += ev["tp"]; fp += ev["fp"]; npos += ev["n_pos"]; nneg += ev["n_neg"]
            tprs.append(tp / npos)
            fprs.append(fp / nneg)
        ref = r3_d_map[("sd20", reg, "H3L1")]
        e_tpr = abs(float(np.mean(tprs)) - float(ref["mean_tpr"]))
        e_fpr = abs(float(np.mean(fprs)) - float(ref["mean_actual_fpr"]))
        ok_t = e_tpr <= 1e-5
        ok_f = e_fpr <= 1e-5
        if not (ok_t and ok_f):
            errors.append(f"r3_{reg}_mismatch: tpr_err={e_tpr:.2e}, fpr_err={e_fpr:.2e}")
        rows.append({"check_id": f"r3_sd20_{reg}_mean_tpr", "model": "sd20", "measured": round(float(np.mean(tprs)), 6), "expected": float(ref["mean_tpr"]), "abs_diff": round(e_tpr, 8), "tol": 1e-5, "passed": ok_t})
        rows.append({"check_id": f"r3_sd20_{reg}_mean_fpr", "model": "sd20", "measured": round(float(np.mean(fprs)), 6), "expected": float(ref["mean_actual_fpr"]), "abs_diff": round(e_fpr, 8), "tol": 1e-5, "passed": ok_f})

    atomic_write_csv(out_csv, ["check_id", "model", "measured", "expected", "abs_diff", "tol", "passed"], rows)
    summary = {"utc": utc_now_iso(), "passed": len(errors) == 0, "errors": errors, "checks": rows}
    atomic_write_json(out_json, summary)
    return summary


def collect_all_prior_xT_hashes(r3_dir: Path, out_json: Path) -> Dict[str, List[str]]:
    """Collect all x_T hashes from R1, R2 (via R3 provenance) AND all R3 runs."""
    prior = strict_load_json(r3_dir / "provenance" / "prior_xT_hashes.json")
    sets: Dict[str, Set[str]] = {
        "sd14": set(prior.get("sd14", [])),
        "sd20": set(prior.get("sd20", [])),
    }
    for phase_dir in (r3_dir / "runs").glob("*"):
        if not phase_dir.is_dir():
            continue
        for mp in phase_dir.glob("*.meta.json"):
            m = strict_load_json(mp)
            mdl = m.get("model")
            if mdl in sets and isinstance(m.get("col_xT_hashes"), list):
                sets[mdl].update(m["col_xT_hashes"])
            if mdl in sets and m.get("neg_x_hash"):
                sets[mdl].add(m["neg_x_hash"])
    out = {
        "utc": utc_now_iso(),
        "sd14": sorted(sets["sd14"]),
        "sd20": sorted(sets["sd20"]),
        "counts": {k: len(v) for k, v in sets.items()},
    }
    atomic_write_json(out_json, out)
    return {k: sorted(v) for k, v in sets.items()}


def audit_ddim_schedules(out_csv: Path) -> List[Dict[str, Any]]:
    """Audit 50-step DDIM schedules for SD14 & SD20 across all 8 candidate timesteps + t_low=1 (Night04 §5 B1)."""
    rows: List[Dict[str, Any]] = []
    for model in ("sd14", "sd20"):
        spec = MODEL_SPECS[model]
        sched = DDIMScheduler.from_pretrained(resolve_model_path(spec), subfolder="scheduler")
        sched.set_timesteps(50)
        ts_list = [int(x) for x in sched.timesteps.tolist()]
        pred_type = getattr(sched.config, "prediction_type", spec.prediction_type)
        if pred_type != spec.prediction_type:
            raise RuntimeError(f"Schedule pred_type mismatch for {model}: {pred_type} != {spec.prediction_type}")

        for t_val in list(CANDIDATE_TIMESTEPS) + [1]:
            if t_val not in ts_list:
                raise RuntimeError(f"Timestep t={t_val} not in 50-step DDIM schedule for {model}!")
            idx = ts_list.index(t_val)
            ab = float(sched.alphas_cumprod[t_val].item())
            log_snr = float(math.log(max(ab, 1e-12) / max(1.0 - ab, 1e-12)))
            if pred_type == "epsilon":
                a_t = 1.0 / math.sqrt(max(1.0 - ab, 1e-12))
            else:
                a_t = math.sqrt(max(ab, 1e-12) / max(1.0 - ab, 1e-12))
            rows.append({
                "model": model,
                "prediction_type": pred_type,
                "timestep": t_val,
                "schedule_index": idx,
                "alpha_bar": round(ab, 8),
                "log_snr": round(log_snr, 6),
                "analytical_scale_a_t": round(a_t, 8),
                "init_noise_sigma": float(getattr(sched, "init_noise_sigma", 1.0)),
            })
    atomic_write_csv(
        out_csv,
        ["model", "prediction_type", "timestep", "schedule_index", "alpha_bar", "log_snr", "analytical_scale_a_t", "init_noise_sigma"],
        rows,
    )
    return rows


def run_phase_p(
    root_dir: Path,
    stage_hours: float = 12.0,
    disk_budget_gib: float = 100.0,
) -> Dict[str, Any]:
    prov_dir = root_dir / "provenance"
    tables_dir = root_dir / "tables"
    prov_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    r3_chk = verify_r3_from_raw_nc(
        R3_DEFAULT_DIR,
        tables_dir / "p_r3_recompute_check.csv",
        prov_dir / "r3_recompute_check.json",
    )
    if not r3_chk["passed"]:
        raise RuntimeError(f"Phase P R3 recomputation FAILED: {r3_chk['errors']}")

    prior_hashes = collect_all_prior_xT_hashes(R3_DEFAULT_DIR, prov_dir / "prior_xT_hashes.json")
    sched_rows = audit_ddim_schedules(tables_dir / "b1_ddim_schedule_audit.csv")

    gpu_info = {}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info = {
            "name": props.name,
            "total_memory_mib": round(props.total_memory / (1024 ** 2), 1),
            "cuda": torch.version.cuda,
            "bf16": bool(torch.cuda.is_bf16_supported()),
        }
    try:
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    except Exception:
        driver = "unknown"

    env_prov = {
        "utc": utc_now_iso(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "gpu": gpu_info,
        "driver": driver,
        "git": get_git_provenance(PROJECT_ROOT),
        "code_sha256": {
            "night04": hash_directory_code(PROJECT_ROOT / "experiments" / "night04"),
            "night03": hash_directory_code(PROJECT_ROOT / "experiments" / "night03"),
            "anisotropy_mem": hash_directory_code(PROJECT_ROOT / "anisotropy_mem"),
        },
        "prior_xT_counts": {k: len(v) for k, v in prior_hashes.items()},
    }
    atomic_write_json(prov_dir / "env_and_code.json", env_prov)

    seed_manifest = {
        "utc": utc_now_iso(),
        "rng_base_seed": RNG_BASE_SEED,
        "split_salt": SPLIT_SALT,
        "formula": "stage_base + 100 * block + j (n=1 native init per col)",
        "stage_bases": SEED_BASES,
    }
    atomic_write_json(root_dir / "seed_manifest.json", seed_manifest)

    plan = {
        "version": "night04_v1",
        "frozen_utc": utc_now_iso(),
        "root_dir": str(root_dir),
        "budgets": {
            "stage1_hours": stage_hours,
            "stage2_hours": stage_hours,
            "stage3_hours": stage_hours,
            "total_hours": stage_hours * 3.0,
            "disk_budget_gib": disk_budget_gib,
            "min_free_disk_gib": 30.0,
            "reserve_minutes_per_stage": 60.0,
        },
        "candidate_timesteps": list(CANDIDATE_TIMESTEPS),
        "primary_confirmatory": {
            "time_primary": {"model": "sd20", "contrast": "H3L1(t*) - H3L1(981)", "ci_level": 0.975, "n_blocks": 12, "practical_min_pp": 1.0, "max_auc_loss": 0.002, "max_lat_inc_pct": 5.0},
            "efficiency_primary": {"model": "sd20", "contrast": "F1_v3(981) - H3L1(981)", "ci_level": 0.975, "n_blocks": 12, "min_tpr_ci975_lo_pp": -1.0, "min_lat_red_ci975_lo_pct": 15.0},
        },
        "seed_manifest_sha256": sha256_file(root_dir / "seed_manifest.json"),
    }
    atomic_write_json(root_dir / "plan.json", plan)
    atomic_write_text(root_dir / "plan.sha256", sha256_file(root_dir / "plan.json") + "  plan.json\n")

    dlog = root_dir / "decision_log.md"
    if not dlog.exists():
        atomic_write_text(
            dlog,
            f"# Night04 Decision Log\n\n"
            f"- `{utc_now_iso()}` **[Phase P Frozen]**: R3 raw-N/C recomputation PASSED "
            f"(SD20 A `+8.1050 pp`, SD14 A `+0.8625 pp`, SD20 G1 `+0.1142 pp`, D1/D2 TP & FP separate checks passed). "
            f"DDIM 50-step schedules verified for all 8 candidate timesteps `{list(CANDIDATE_TIMESTEPS)}` + `t_low=1`. "
            f"Prior x_T registry loaded: SD14 `{len(prior_hashes['sd14'])}`, SD20 `{len(prior_hashes['sd20'])}`.\n",
        )
    return {"r3_check": r3_chk, "plan": plan, "sched_rows": sched_rows}
