"""Statistical metrics, naive cross-checkers, fixed-threshold calibration, and bootstrap CIs for Night03."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from experiments.night03.common import derive_rng


def strict_roc_operating_point(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> Dict[str, Any]:
    """Exact tie-grouped empirical ROC operating point with FP <= floor(target_fpr * n_neg).

    No interpolation, ties grouped together, allows predicting all-negative (predict_none=True, threshold=None).
    """
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError(f"Shape mismatch: labels={y.shape}, scores={s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite scores passed to strict_roc_operating_point.")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive and negative classes are required.")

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
    """Mann-Whitney U / ROC-AUC with ties counted as 0.5."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite scores in compute_auc_fast.")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Need both classes for AUC.")
    ranks = rankdata(s)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_binary_summary(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> Dict[str, Any]:
    """Return full Night03 binary metric dictionary (AUC + strict ROC operating point)."""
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
    """Simple readable O(n_pos * n_neg) reference AUC for unit test & independent audit cross-check."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return float(wins / (len(pos) * len(neg)))


def naive_strict_tpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> Dict[str, Any]:
    """Simple readable reference strict ROC operating point by testing every unique score threshold."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    fp_cap = int(math.floor(float(target_fpr) * n_neg + 1e-12))

    best_tp = 0
    best_fp = 0
    best_th: Optional[float] = None
    for th in sorted(set(float(v) for v in s), reverse=True):
        pred = s >= th
        fp = int(np.sum(pred & (y == 0)))
        if fp <= fp_cap:
            tp = int(np.sum(pred & (y == 1)))
            if best_th is None or tp > best_tp or (tp == best_tp and fp >= best_fp):
                best_tp = tp
                best_fp = fp
                best_th = th
    return {
        "tp": best_tp,
        "fp": best_fp,
        "tpr": float(best_tp / n_pos),
        "actual_fpr": float(best_fp / n_neg),
        "threshold": best_th,
        "predict_none": best_th is None,
    }


def calibrate_conservative_quantile_threshold(cal_neg_scores: np.ndarray, alpha: float = 0.01) -> Dict[str, Any]:
    """Night03 §7 conservative negative quantile rule.

    k = floor(alpha * (m + 1)).
    If k == 0: predict all negative (predict_none=True, threshold=None).
    Else: threshold = k-th highest calibration negative score; strictly greater (`s > threshold`) predicts positive.
    """
    neg = np.asarray(cal_neg_scores, dtype=np.float64)
    if neg.ndim != 1 or neg.size == 0:
        raise ValueError("cal_neg_scores must be a non-empty 1D array.")
    if not np.all(np.isfinite(neg)):
        raise ValueError("Non-finite calibration negative scores.")
    m = int(neg.size)
    k = int(math.floor(float(alpha) * (m + 1) + 1e-12))
    if k <= 0:
        return {
            "alpha": float(alpha),
            "m_cal": m,
            "k_order_stat": 0,
            "threshold": None,
            "predict_none": True,
            "cal_strict_exceed_count": 0,
            "cal_tie_at_threshold": 0,
        }
    k = min(k, m)
    desc = np.sort(neg)[::-1]
    th = float(desc[k - 1])
    exceed = int(np.sum(neg > th))
    ties = int(np.sum(neg == th))
    return {
        "alpha": float(alpha),
        "m_cal": m,
        "k_order_stat": k,
        "threshold": th,
        "predict_none": False,
        "cal_strict_exceed_count": exceed,
        "cal_tie_at_threshold": ties,
    }


def evaluate_fixed_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: Optional[float],
    predict_none: bool = False,
) -> Dict[str, Any]:
    """Evaluate strictly-greater (`scores > threshold`) fixed-threshold predictions without reading test labels for calibration."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite test scores.")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if predict_none or threshold is None:
        pred = np.zeros(y.shape[0], dtype=bool)
    else:
        pred = s > float(threshold)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    return {
        "tp": tp,
        "fp": fp,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tpr": float(tp / n_pos) if n_pos > 0 else 0.0,
        "actual_fpr": float(fp / n_neg) if n_neg > 0 else 0.0,
        "threshold": float(threshold) if (threshold is not None and not predict_none) else None,
        "predict_none": bool(predict_none or threshold is None),
    }


def compute_tail_stats(values: Sequence[float]) -> Dict[str, Any]:
    """Compute mean, pop std, linear-interpolated P10, worst-10% mean, and <50% failure rate."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Empty values for compute_tail_stats.")
    s = np.sort(arr)
    k_worst = max(1, int(math.ceil(0.10 * arr.size)))
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(s[0]),
        "max": float(s[-1]),
        "p10": float(np.percentile(arr, 10, method="linear")),
        "p50": float(np.percentile(arr, 50, method="linear")),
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
    """Paired block bootstrap with 95% and 97.5% two-sided percentile CIs + leave-one-out range."""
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

    wins = int(np.sum(diffs > 1e-12))
    ties = int(np.sum(np.abs(diffs) <= 1e-12))
    losses = int(np.sum(diffs < -1e-12))

    return {
        "n_blocks": n_blocks,
        "n_boot": int(n_boot),
        "stream_name": stream_name,
        "sub_seed": int(sub_seed),
        "point_diff": point,
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
        "ci975_lo": float(ci975_lo),
        "ci975_hi": float(ci975_hi),
        "loo_min": loo_min,
        "loo_max": loo_max,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "per_block_diffs": [float(x) for x in diffs.tolist()],
    }


def _fast_strict_tpr_batch(
    y: np.ndarray,
    scores_2d: np.ndarray,
    fp_cap: int,
    n_pos: int,
) -> np.ndarray:
    """Compute strict TPR@fp_cap for each row in scores_2d [B, N] (reused across crossed bootstrap)."""
    n_rows = scores_2d.shape[0]
    out = np.empty(n_rows, dtype=np.float64)
    for r in range(n_rows):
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
    """Crossed (block x stratified prompt) bootstrap for paired ΔStrict TPR.

    scores_a, scores_b: shape [n_blocks, n_prompts].
    All methods share the same sampled blocks and stratified (pos/neg) prompt indices in each draw;
    empirical ROC threshold is recomputed for every sampled block.
    """
    y = np.asarray(labels, dtype=np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    if sa.shape != sb.shape or sa.ndim != 2:
        raise ValueError(f"Expected 2D [B, N] score arrays, got {sa.shape} vs {sb.shape}")
    n_blocks, n_prompts = sa.shape
    if y.shape[0] != n_prompts:
        raise ValueError("labels length must match scores_a.shape[1]")

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = int(pos_idx.size)
    n_neg = int(neg_idx.size)
    fp_cap = int(math.floor(float(target_fpr) * n_neg + 1e-12))
    y_boot = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])

    # Point estimate on original data
    tpr_a_orig = _fast_strict_tpr_batch(y, sa, fp_cap, n_pos)
    tpr_b_orig = _fast_strict_tpr_batch(y, sb, fp_cap, n_pos)
    point = float(((tpr_a_orig - tpr_b_orig) * scale).mean())

    rng, sub_seed = derive_rng(stream_name)
    boot_diffs = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        blk_sample = rng.integers(0, n_blocks, size=n_blocks)
        p_pos = pos_idx[rng.integers(0, n_pos, size=n_pos)]
        p_neg = neg_idx[rng.integers(0, n_neg, size=n_neg)]
        p_all = np.concatenate([p_pos, p_neg])

        # Compute each unique sampled block once and weight by multiplicity
        uniq_b, counts = np.unique(blk_sample, return_counts=True)
        sa_sub = sa[uniq_b][:, p_all]
        sb_sub = sb[uniq_b][:, p_all]
        ta = _fast_strict_tpr_batch(y_boot, sa_sub, fp_cap, n_pos)
        tb = _fast_strict_tpr_batch(y_boot, sb_sub, fp_cap, n_pos)
        boot_diffs[b] = float(np.sum((ta - tb) * counts) / n_blocks * scale)

    ci95_lo, ci95_hi = np.percentile(boot_diffs, [2.5, 97.5], method="linear")
    return {
        "n_blocks": n_blocks,
        "n_prompts": n_prompts,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_boot": int(n_boot),
        "stream_name": stream_name,
        "sub_seed": int(sub_seed),
        "point_diff": point,
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
    }
