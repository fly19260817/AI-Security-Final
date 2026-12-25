"""Core ROC metrics, rotation indexing, aggregations, and Night01 Phase P known-answer verifier."""

from __future__ import annotations

import csv
import gzip
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve

from anisotropy_mem.evaluation import evaluate_operating_point
from anisotropy_mem.io_utils import atomic_write_json

P_PERM: Tuple[int, ...] = (0, 4, 1, 5, 2, 6, 3, 7)

NIGHT01_EXPECTED_DEV: Dict[str, Dict[str, float]] = {
    "sd14_A": {
        "single_paper": 86.25,
        "pair_norm": 89.53,
        "quad_norm": 95.80,
        "quad_median": 93.33,
        "quad_mean_minus_half_sd": 90.40,
    },
    "sd20_A": {
        "single_paper": 67.66,
        "pair_norm": 81.28,
        "quad_norm": 88.43,
        "quad_median": 84.93,
        "quad_mean_minus_half_sd": 86.91,
    },
    "sd20_E": {
        "single_paper": 62.52,
        "pair_norm": 79.43,
        "quad_norm": 87.21,
        "quad_median": 86.45,
        "quad_mean_minus_half_sd": 84.93,
    },
}

NIGHT01_SEED101_EXPECTED_TP: Dict[str, Dict[int, int]] = {
    "norm": {3: 9, 4: 9, 5: 25, 6: 32, 7: 50, 10: 72},
    "paper": {3: 7, 4: 9, 5: 17, 6: 29, 7: 48, 10: 63},
}


def rotation_indices(r: int, high: int, low: int) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Return (I_h, I_l) for rotation r in 0..7 on P_PERM=[0,4,1,5,2,6,3,7]."""
    if not (0 <= r < 8):
        raise ValueError(f"Rotation r must be in 0..7, got {r}")
    if not (1 <= high <= 8 and 0 <= low <= high):
        raise ValueError(f"Invalid (high, low)=({high}, {low})")
    rot = P_PERM[r:] + P_PERM[:r]
    return rot[:high], rot[:low]


def aggregate_norm_matrix(X: np.ndarray, aggregation: str) -> Tuple[np.ndarray, int]:
    """Aggregate [N_prompts, h] FP64 matrix according to Night02 aggregation rule.

    Returns (scores [N_prompts], clipped_count_for_geomean).
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, h], got {arr.shape}")
    h = arr.shape[1]
    if aggregation == "mean":
        return arr.mean(axis=1), 0
    if aggregation == "median":
        return np.median(arr, axis=1), 0
    if aggregation == "trim1":
        if h < 3:
            raise ValueError(f"trim1 requires h>=3, got h={h}")
        s = np.sort(arr, axis=1)
        return s[:, 1:-1].mean(axis=1), 0
    if aggregation == "mean_minus_half_sd":
        return arr.mean(axis=1) - 0.5 * arr.std(axis=1, ddof=0), 0
    if aggregation == "geomean":
        clipped = int((arr < 1e-12).sum())
        safe = np.maximum(arr, 1e-12)
        return np.exp(np.mean(np.log(safe), axis=1)), clipped
    raise ValueError(f"Unsupported aggregation: {aggregation!r}")


def compute_method_scores(
    N_mat: np.ndarray,
    C_mat: np.ndarray,
    method: Dict[str, Any],
    r: int,
    gamma: float,
) -> Tuple[np.ndarray, int]:
    """Compute per-prompt FP64 score vector for one (method, rotation r) on [N_prompts, 8] bank."""
    high = int(method["high"])
    low = int(method["low"])
    agg = str(method["aggregation"])
    idx_h, idx_l = rotation_indices(r, high, low)
    n_sub = np.asarray(N_mat[:, idx_h], dtype=np.float64)
    n_score, clipped = aggregate_norm_matrix(n_sub, agg)
    if low == 0:
        return n_score, clipped
    if agg != "mean":
        raise ValueError(f"Non-mean aggregation {agg!r} is only allowed when low=0.")
    c_sub = np.asarray(C_mat[:, idx_l], dtype=np.float64)
    c_score = c_sub.mean(axis=1)
    return n_score + float(gamma) * c_score, 0


def strict_roc_operating_point_by_fp_cap(
    labels: np.ndarray,
    scores: np.ndarray,
    fp_cap: int,
) -> Dict[str, Any]:
    """Exact tie-grouped empirical ROC operating point with FP <= fp_cap (no interpolation, no tie split)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite scores passed to strict_roc_operating_point_by_fp_cap.")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Need both positive and negative samples.")

    order = np.argsort(s, kind="mergesort")[::-1]
    s_sorted = s[order]
    y_sorted = y[order]

    # Group tied scores together
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    group_ends = np.r_[distinct_idx, s_sorted.size - 1]
    cum_tp = np.cumsum(y_sorted)[group_ends]
    cum_fp = (group_ends + 1) - cum_tp
    thresholds = s_sorted[group_ends]

    valid = np.where(cum_fp <= fp_cap)[0]
    if len(valid) == 0:
        return {
            "fp_cap": int(fp_cap),
            "tp": 0,
            "fp": 0,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "tpr": 0.0,
            "actual_fpr": 0.0,
            "threshold": None,
            "predict_none": True,
        }
    idx = int(valid[-1])
    tp = int(cum_tp[idx])
    fp = int(cum_fp[idx])
    th = float(thresholds[idx])
    return {
        "fp_cap": int(fp_cap),
        "tp": tp,
        "fp": fp,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tpr": float(tp / n_pos),
        "actual_fpr": float(fp / n_neg),
        "threshold": th if math.isfinite(th) else None,
        "predict_none": not math.isfinite(th),
    }


def compute_binary_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    target_fpr: float = 0.01,
    verify_sklearn: bool = False,
) -> Dict[str, Any]:
    """Compute AUC (ties=0.5), strict TPR@target_fpr (integer FP cap), and upstream argmin TPR."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())

    ranks = rankdata(s)
    auc = float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    fp_cap = int(math.floor(float(target_fpr) * n_neg + 1e-12))
    strict_op = strict_roc_operating_point_by_fp_cap(y, s, fp_cap)
    up_op = evaluate_operating_point(y, s, float(target_fpr), rule="upstream_argmin").to_dict()

    sk_auc_diff = None
    sk_tpr_diff = None
    if verify_sklearn:
        sk_auc = float(roc_auc_score(y, s))
        fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
        valid = np.where(fpr <= float(target_fpr) + 1e-12)[0]
        sk_tpr = float(tpr[valid[-1]]) if len(valid) > 0 else 0.0
        sk_auc_diff = abs(sk_auc - auc)
        sk_tpr_diff = abs(sk_tpr - strict_op["tpr"])
        if sk_auc_diff > 1e-10 or sk_tpr_diff > 1e-10:
            raise AssertionError(
                f"sklearn cross-check failed: auc_diff={sk_auc_diff:.3e}, tpr_diff={sk_tpr_diff:.3e}"
            )

    return {
        "auc": auc,
        "strict_tpr": strict_op["tpr"],
        "strict_actual_fpr": strict_op["actual_fpr"],
        "strict_tp": strict_op["tp"],
        "strict_fp": strict_op["fp"],
        "strict_threshold": strict_op["threshold"],
        "strict_predict_none": strict_op["predict_none"],
        "upstream_tpr": float(up_op["tpr"]),
        "upstream_actual_fpr": float(up_op["actual_fpr"]),
        "upstream_tp": int(up_op["tp"]),
        "upstream_fp": int(up_op["fp"]),
        "upstream_threshold": up_op["threshold"],
        "sk_auc_diff": sk_auc_diff,
        "sk_tpr_diff": sk_tpr_diff,
    }


def _load_r1_feature_csv_gz(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Return (labels, N_mat [N, n], C_mat [N, n], sample_ids) from R1 features csv.gz."""
    rows: List[Dict[str, str]] = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as gz:
        for r in csv.DictReader(gz):
            rows.append(r)
    n_col = int(rows[0]["n"])
    labels = np.array([1 if r["split"] == "mem" else 0 for r in rows], dtype=np.int64)
    sids = [r["sample_id"] for r in rows]
    N_mat = np.array([[float(r[f"N_{k}"]) for k in range(n_col)] for r in rows], dtype=np.float64)
    C_mat = np.array([[float(r[f"C_{k}"]) for k in range(n_col)] for r in rows], dtype=np.float64)
    return labels, N_mat, C_mat, sids


def verify_night01_known_answers(
    r1_dir: Path,
    out_csv: Path,
    out_check_json: Path,
    tol_pp: float = 0.02,
) -> Dict[str, Any]:
    """Phase P: Verify Night01 R1 known-answer development table and seed101 TP ladder."""
    feat_dir = r1_dir / "features"
    rep_dir = r1_dir / "reports"
    gammas = {"sd14": 2.0, "sd20": 0.1}

    groups = [
        ("sd14_A", "sd14", "A", (42, 51, 53)),
        ("sd20_A", "sd20", "A", (42, 51, 53)),
        ("sd20_E", "sd20", "E", (101, 103, 107)),
    ]

    csv_rows: List[Dict[str, Any]] = []
    all_passed = True
    errors: List[str] = []

    for gname, model, phase, seeds in groups:
        gamma = gammas[model]
        single_paper_tprs: List[float] = []
        pair_norm_tprs: List[float] = []
        quad_norm_tprs: List[float] = []
        quad_med_tprs: List[float] = []
        quad_mhsd_tprs: List[float] = []

        for s in seeds:
            jname = f"{phase}_{model}_n4_s{s}_L1_try01"
            fpath = feat_dir / f"{jname}.csv.gz"
            ck_path = rep_dir / f"{jname}.check.json"
            if not fpath.exists() or not ck_path.exists():
                raise FileNotFoundError(f"Missing R1 artifact for Phase P: {fpath} / {ck_path}")
            ck = json.loads(ck_path.read_text(encoding="utf-8"))
            if not ck.get("online_valid"):
                raise RuntimeError(f"R1 job {jname} not online_valid")
            manifest = json.loads((Path(ck["run_dir"]) / "manifest.json").read_text(encoding="utf-8"))
            expected_ids = list(manifest["mem_sample_ids"]) + list(manifest["nmem_sample_ids"])

            labels, N_mat, C_mat, sids = _load_r1_feature_csv_gz(fpath)
            if sids != expected_ids:
                raise ValueError(f"R1 sample_id order mismatch in {jname}")

            # 4 single-column paper combos
            for c in range(4):
                sc = N_mat[:, c] + gamma * C_mat[:, c]
                single_paper_tprs.append(compute_binary_metrics(labels, sc, 0.01, verify_sklearn=True)["strict_tpr"] * 100.0)

            # 6 unordered pairs of Norm
            for i, j in itertools.combinations(range(4), 2):
                sc = 0.5 * (N_mat[:, i] + N_mat[:, j])
                pair_norm_tprs.append(compute_binary_metrics(labels, sc, 0.01, verify_sklearn=True)["strict_tpr"] * 100.0)

            # 4-col Norm, median, mean - 0.5*pop_std
            for agg_name, bucket in (
                ("mean", quad_norm_tprs),
                ("median", quad_med_tprs),
                ("mean_minus_half_sd", quad_mhsd_tprs),
            ):
                sc, _ = aggregate_norm_matrix(N_mat, agg_name)
                bucket.append(compute_binary_metrics(labels, sc, 0.01, verify_sklearn=True)["strict_tpr"] * 100.0)

        measured = {
            "single_paper": float(np.mean(single_paper_tprs)),
            "pair_norm": float(np.mean(pair_norm_tprs)),
            "quad_norm": float(np.mean(quad_norm_tprs)),
            "quad_median": float(np.mean(quad_med_tprs)),
            "quad_mean_minus_half_sd": float(np.mean(quad_mhsd_tprs)),
        }
        exp = NIGHT01_EXPECTED_DEV[gname]
        for k, exp_v in exp.items():
            meas_v = measured[k]
            diff = meas_v - exp_v
            ok = abs(diff) <= tol_pp
            if not ok:
                all_passed = False
                errors.append(f"{gname}:{k}:meas={meas_v:.4f}:exp={exp_v:.2f}:diff={diff:+.4f}")
            csv_rows.append({
                "check_type": "dev_table",
                "group": gname,
                "metric": k,
                "expected": exp_v,
                "measured": meas_v,
                "abs_diff": abs(diff),
                "tolerance": tol_pp,
                "passed": ok,
            })

    # Seed 101 diagnostic case (E_sd20_n1_s101_L1_try01)
    s101_path = feat_dir / "E_sd20_n1_s101_L1_try01.csv.gz"
    labels101, N101, C101, _ = _load_r1_feature_csv_gz(s101_path)
    norm101 = N101[:, 0]
    paper101 = N101[:, 0] + 0.1 * C101[:, 0]
    for branch, vec in (("norm", norm101), ("paper", paper101)):
        for fp_cap, exp_tp in NIGHT01_SEED101_EXPECTED_TP[branch].items():
            op = strict_roc_operating_point_by_fp_cap(labels101, vec, fp_cap)
            ok = (op["tp"] == exp_tp)
            if not ok:
                all_passed = False
                errors.append(f"seed101:{branch}:fp{fp_cap}:meas={op['tp']}:exp={exp_tp}")
            csv_rows.append({
                "check_type": "seed101_diag",
                "group": f"E_sd20_n1_s101_{branch}",
                "metric": f"tp_at_fp_le_{fp_cap}",
                "expected": exp_tp,
                "measured": op["tp"],
                "abs_diff": abs(op["tp"] - exp_tp),
                "tolerance": 0,
                "passed": ok,
            })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["check_type", "group", "metric", "expected", "measured", "abs_diff", "tolerance", "passed"]
        )
        w.writeheader()
        w.writerows(csv_rows)

    result = {
        "passed": all_passed,
        "r1_dir": str(r1_dir),
        "n_checks": len(csv_rows),
        "errors": errors,
        "note": "R1 development set only; median and mean_minus_half_sd already observed weaker than mean on dev.",
    }
    atomic_write_json(out_check_json, result)
    return result
