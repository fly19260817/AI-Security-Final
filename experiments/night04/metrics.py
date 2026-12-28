"""Statistical metrics, naive cross-checkers, unlabeled alert rates, and Night04 bootstrap CIs."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from experiments.night04.common import derive_rng


def strict_roc_operating_point(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> Dict[str, Any]:
    """Exact tie-grouped empirical ROC operating point with FP <= floor(target_fpr * n_neg)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError(f"Shape mismatch: labels={y.shape}, scores={s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite scores passed to strict_roc_operating_point.")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("strict_roc_operating_point requires both positive and negative samples.")

    fp_cap = int(math.floor(float(target_fpr) * n_neg + 1e-12))
    order = np.argsort(s, kind="mergesort")[::-1]
    s_sorted = s[order]
    y_sorted = y[order]

    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    group_ends = np.r_[distinct_idx, s_sorted.size - 1]
    cum_tp = np.cumsum(y_sorted)[group_ends]
    cum_fp = (group_ends + 1) - cum_tp
    thresholds = s_sorted[group_ends]

    valid = np.where(cum_fp <= fp_cap)[0]
    if len(valid) == 0:
        return {
            "target_fpr": float(target_fpr),
            "fp_cap": fp_cap,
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
        "target_fpr": float(target_fpr),
        "fp_cap": fp_cap,
        "tp": tp,
        "fp": fp,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tpr": float(tp / n_pos),
        "actual_fpr": float(fp / n_neg),
        "threshold": th if math.isfinite(th) else None,
        "predict_none": not math.isfinite(th),
    }


def compute_auc_fast(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite scores in compute_auc_fast.")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC requires both positive and negative samples.")
    ranks = rankdata(s)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_binary_summary(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> Dict[str, Any]:
    auc = compute_auc_fast(labels, scores)
    op = strict_roc_operating_point(labels, scores, target_fpr=target_fpr)
    return {
        "auc": auc,
        "strict_tpr": op["tpr"],
        "strict_actual_fpr": op["actual_fpr"],
        "tp": op["tp"],
        "fp": op["fp"],
        "fp_cap": op["fp_cap"],
        "n_pos": op["n_pos"],
        "n_neg": op["n_neg"],
        "threshold": op["threshold"],
        "predict_none": op["predict_none"],
    }


def naive_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return float(wins / (len(pos) * len(neg)))


def naive_strict_tpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> Dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    fp_cap = int(math.floor(float(target_fpr) * n_neg + 1e-12))
    best_tp, best_fp, best_th = 0, 0, None
    for th in sorted(set(float(v) for v in s), reverse=True):
        pred = s >= th
        fp = int(np.sum(pred & (y == 0)))
        if fp <= fp_cap:
            tp = int(np.sum(pred & (y == 1)))
            if best_th is None or tp > best_tp or (tp == best_tp and fp >= best_fp):
                best_tp, best_fp, best_th = tp, fp, th
    return {
        "tp": best_tp,
        "fp": best_fp,
        "tpr": float(best_tp / n_pos),
        "actual_fpr": float(best_fp / n_neg),
        "threshold": best_th,
        "predict_none": best_th is None,
    }


def calibrate_conservative_quantile_threshold(cal_scores: np.ndarray, alpha: float = 0.01) -> Dict[str, Any]:
    """Night04 §8.1 conservative quantile rule: k = floor(alpha * (m + 1)), strictly greater (`s > th`) alerts."""
    arr = np.asarray(cal_scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("cal_scores must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite calibration scores.")
    m = int(arr.size)
    k = int(math.floor(float(alpha) * (m + 1) + 1e-12))
    if k <= 0:
        return {
            "alpha": float(alpha),
            "m_cal": m,
            "k_order_stat": 0,
            "threshold": None,
            "predict_none": True,
            "cal_exceed_count": 0,
            "cal_tie_count": 0,
        }
    k = min(k, m)
    desc = np.sort(arr)[::-1]
    th = float(desc[k - 1])
    return {
        "alpha": float(alpha),
        "m_cal": m,
        "k_order_stat": k,
        "threshold": th,
        "predict_none": False,
        "cal_exceed_count": int(np.sum(arr > th)),
        "cal_tie_count": int(np.sum(arr == th)),
    }


def evaluate_fixed_threshold_labeled(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: Optional[float],
    predict_none: bool = False,
) -> Dict[str, Any]:
    """Evaluate strictly-greater (`s > th`) on labeled data (A1/A2/old)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite scores.")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 and n_neg == 0:
        raise ValueError("Empty test set.")
    pred = np.zeros(y.shape[0], dtype=bool) if (predict_none or threshold is None) else (s > float(threshold))
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    return {
        "tp": tp,
        "fp": fp,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tpr": float(tp / n_pos) if n_pos > 0 else None,
        "actual_fpr": float(fp / n_neg) if n_neg > 0 else None,
        "threshold": float(threshold) if (threshold is not None and not predict_none) else None,
        "predict_none": bool(predict_none or threshold is None),
    }


def evaluate_fixed_threshold_unlabeled(
    scores: np.ndarray,
    threshold: Optional[float],
    predict_none: bool = False,
) -> Dict[str, Any]:
    """Evaluate strictly-greater (`s > th`) on unlabeled A3 data (strictly reports alert_rate, NEVER FPR/TPR)."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("Empty unlabeled scores.")
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite unlabeled scores.")
    pred = np.zeros(s.shape[0], dtype=bool) if (predict_none or threshold is None) else (s > float(threshold))
    n_alerts = int(np.sum(pred))
    return {
        "n_total": int(s.size),
        "n_alerts": n_alerts,
        "alert_rate": float(n_alerts / s.size),
        "score_mean": float(s.mean()),
        "score_p50": float(np.percentile(s, 50)),
        "score_p95": float(np.percentile(s, 95)),
        "score_p99": float(np.percentile(s, 99)),
        "threshold": float(threshold) if (threshold is not None and not predict_none) else None,
        "predict_none": bool(predict_none or threshold is None),
    }


def compute_unit_tail_stats(values: Sequence[float]) -> Dict[str, Any]:
    """Per-unit linear P10, ceil(10%) worst-mean with exact k, min, and <50% failure rate (Night04 §10.1)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Empty values.")
    s = np.sort(arr)
    k_worst = max(1, int(math.ceil(0.10 * arr.size)))
    return {
        "n_units": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(s[0]),
        "max": float(s[-1]),
        "p10": float(np.percentile(arr, 10, method="linear")),
        "p50": float(np.percentile(arr, 50, method="linear")),
        "worst10_k": k_worst,
        "worst10_mean": float(s[:k_worst].mean()),
        "fail_lt50_rate": float(np.mean(arr < 0.50)),
        "fail_lt50_count": int(np.sum(arr < 0.50)),
    }


def paired_block_bootstrap(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    stream_name: str,
    n_boot: int = 10000,
    scale: float = 100.0,
) -> Dict[str, Any]:
    """Paired block bootstrap (95% & 97.5% two-sided CIs, median diff, LOO, top-2 block contribution)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("vals_a and vals_b must be non-empty 1D arrays of equal length.")
    diffs = (a - b) * float(scale)
    n_blocks = int(diffs.size)
    point = float(diffs.mean())

    rng, sub_seed = derive_rng(stream_name)
    idx = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    boot_means = diffs[idx].mean(axis=1)

    ci95_lo, ci95_hi = np.percentile(boot_means, [2.5, 97.5], method="linear")
    ci975_lo, ci975_hi = np.percentile(boot_means, [1.25, 98.75], method="linear")

    if n_blocks > 1:
        loo = [(float(diffs.sum() - diffs[i]) / (n_blocks - 1)) for i in range(n_blocks)]
        loo_min, loo_max = float(min(loo)), float(max(loo))
    else:
        loo_min, loo_max = point, point

    # Top-2 block contribution to total sum (only reported when |point| > 0.5*scale/100 to avoid unstable ratios near 0)
    top2_share = None
    if abs(diffs.sum()) > 1e-6 and abs(point) > (0.5 if scale == 100.0 else 0.005) and n_blocks >= 2:
        top2 = np.sort(diffs)[-2:] if point > 0 else np.sort(diffs)[:2]
        top2_share = float(top2.sum() / diffs.sum())

    return {
        "n_blocks": n_blocks,
        "n_boot": int(n_boot),
        "stream_name": stream_name,
        "sub_seed": int(sub_seed),
        "point_diff": point,
        "median_diff": float(np.median(diffs)),
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
        "ci975_lo": float(ci975_lo),
        "ci975_hi": float(ci975_hi),
        "loo_min": loo_min,
        "loo_max": loo_max,
        "top2_share": top2_share,
        "wins": int(np.sum(diffs > 1e-12)),
        "ties": int(np.sum(np.abs(diffs) <= 1e-12)),
        "losses": int(np.sum(diffs < -1e-12)),
        "per_block_diffs": [float(x) for x in diffs.tolist()],
    }


def paired_latency_savings_bootstrap(
    dyn_block_means: Sequence[float],
    stat_block_means: Sequence[float],
    stream_name: str,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    """Bootstrap 1 - mean(dyn)/mean(stat) in % by resampling complete paired blocks (Night04 §10.1)."""
    d = np.asarray(dyn_block_means, dtype=np.float64)
    s = np.asarray(stat_block_means, dtype=np.float64)
    if d.shape != s.shape or d.size == 0:
        raise ValueError("Invalid latency arrays.")
    n_b = int(d.size)
    point_pct = float((1.0 - d.mean() / s.mean()) * 100.0)
    rng, sub_seed = derive_rng(stream_name)
    idx = rng.integers(0, n_b, size=(n_boot, n_b))
    boot_pct = (1.0 - d[idx].mean(axis=1) / s[idx].mean(axis=1)) * 100.0
    ci95_lo, ci95_hi = np.percentile(boot_pct, [2.5, 97.5], method="linear")
    ci975_lo, ci975_hi = np.percentile(boot_pct, [1.25, 98.75], method="linear")
    return {
        "n_blocks": n_b,
        "stream_name": stream_name,
        "sub_seed": int(sub_seed),
        "point_savings_pct": point_pct,
        "ci95_lo_pct": float(ci95_lo),
        "ci95_hi_pct": float(ci95_hi),
        "ci975_lo_pct": float(ci975_lo),
        "ci975_hi_pct": float(ci975_hi),
    }


def _fast_strict_tpr_batch(y: np.ndarray, scores_2d: np.ndarray, fp_cap: int, n_pos: int) -> np.ndarray:
    out = np.empty(scores_2d.shape[0], dtype=np.float64)
    for r in range(scores_2d.shape[0]):
        s = scores_2d[r]
        order = np.argsort(s, kind="mergesort")[::-1]
        s_sorted = s[order]
        y_sorted = y[order]
        distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
        group_ends = np.r_[distinct_idx, s_sorted.size - 1]
        cum_tp = np.cumsum(y_sorted)[group_ends]
        cum_fp = (group_ends + 1) - cum_tp
        valid = np.where(cum_fp <= fp_cap)[0]
        out[r] = float(cum_tp[valid[-1]] / n_pos) if len(valid) > 0 else 0.0
    return out


def crossed_block_prompt_bootstrap(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    stream_name: str,
    target_fpr: float = 0.01,
    n_boot: int = 2000,
    scale: float = 100.0,
) -> Dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    n_blocks, n_prompts = sa.shape
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = int(pos_idx.size), int(neg_idx.size)
    fp_cap = int(math.floor(float(target_fpr) * n_neg + 1e-12))
    y_boot = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])

    point = float(((_fast_strict_tpr_batch(y, sa, fp_cap, n_pos) - _fast_strict_tpr_batch(y, sb, fp_cap, n_pos)) * scale).mean())
    rng, sub_seed = derive_rng(stream_name)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        blk_sample = rng.integers(0, n_blocks, size=n_blocks)
        p_all = np.concatenate([pos_idx[rng.integers(0, n_pos, size=n_pos)], neg_idx[rng.integers(0, n_neg, size=n_neg)]])
        uniq_b, counts = np.unique(blk_sample, return_counts=True)
        ta = _fast_strict_tpr_batch(y_boot, sa[uniq_b][:, p_all], fp_cap, n_pos)
        tb = _fast_strict_tpr_batch(y_boot, sb[uniq_b][:, p_all], fp_cap, n_pos)
        boot_diffs[b] = float(np.sum((ta - tb) * counts) / n_blocks * scale)

    ci95_lo, ci95_hi = np.percentile(boot_diffs, [2.5, 97.5], method="linear")
    return {
        "n_blocks": n_blocks,
        "n_prompts": n_prompts,
        "n_boot": int(n_boot),
        "stream_name": stream_name,
        "sub_seed": int(sub_seed),
        "point_diff": point,
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
    }
