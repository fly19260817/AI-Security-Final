"""Core evaluation metrics, strict FPR/ROC, conservative quantile thresholds, and fast/naive bootstraps for Night05."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.night05.common import derive_rng


def _check_finite_1d(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be non-empty 1D array, got shape={a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or Inf")
    return a


def compute_auc_exact(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U / ROC AUC with tie averaging (handles all-equal scores cleanly -> 0.5)."""
    y = np.asarray(labels, dtype=np.int64)
    s = _check_finite_1d(scores, "scores")
    if y.shape != s.shape:
        raise ValueError(f"Shape mismatch: labels={y.shape} vs scores={s.shape}")
    pos = (y == 1)
    neg = (y == 0)
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive and negative classes are required for AUC")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Average rank for ties (1-based)
    n = s.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def compute_binary_summary(
    labels: np.ndarray,
    scores: np.ndarray,
    target_fpr: float = 0.01,
) -> Dict[str, Any]:
    """Strict empirical ROC operating point: max_fp = floor(target_fpr * n_neg), tie-safe >= threshold."""
    y = np.asarray(labels, dtype=np.int64)
    s = _check_finite_1d(scores, "scores")
    if y.shape != s.shape:
        raise ValueError(f"Shape mismatch: labels={y.shape} vs scores={s.shape}")
    pos = (y == 1)
    neg = (y == 0)
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive and negative classes are required")

    max_fp = int(math.floor(target_fpr * n_neg + 1e-12))
    auc = compute_auc_exact(y, s)

    # Sort descending by score, group ties together
    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    y_desc = y[order]

    best_tp = 0
    best_fp = 0
    best_th: Optional[float] = None

    cum_tp = 0
    cum_fp = 0
    i = 0
    n = s.size
    while i < n:
        j = i + 1
        while j < n and s_desc[j] == s_desc[i]:
            j += 1
        grp_tp = int((y_desc[i:j] == 1).sum())
        grp_fp = int((y_desc[i:j] == 0).sum())
        cum_tp += grp_tp
        cum_fp += grp_fp
        if cum_fp <= max_fp:
            best_tp = cum_tp
            best_fp = cum_fp
            best_th = float(s_desc[i])
        else:
            break
        i = j

    # Margin: median(pos) - (max_fp+1)-th highest negative
    neg_desc = np.sort(s[neg])[::-1]
    crit_idx = min(max_fp, n_neg - 1)
    neg_crit = float(neg_desc[crit_idx])
    pos_med = float(np.median(s[pos]))
    margin = pos_med - neg_crit

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "target_fpr": float(target_fpr),
        "max_fp": max_fp,
        "tp": best_tp,
        "fp": best_fp,
        "strict_tpr": float(best_tp / n_pos),
        "actual_fpr": float(best_fp / n_neg),
        "threshold": best_th,
        "predict_none": best_th is None,
        "auc": auc,
        "pos_median": pos_med,
        "neg_crit": neg_crit,
        "pos_med_minus_neg_crit": margin,
    }


def calibrate_conservative_quantile_threshold(
    cal_scores: np.ndarray,
    alpha: float = 0.01,
) -> Dict[str, Any]:
    """Conservative fixed threshold: k = floor(alpha * (m + 1)); k-th largest score; strict '>' triggers alert."""
    s = _check_finite_1d(cal_scores, "cal_scores")
    m = int(s.size)
    k = int(math.floor(alpha * (m + 1) + 1e-12))
    if k <= 0:
        return {
            "m_cal": m,
            "alpha": float(alpha),
            "k_order_stat": 0,
            "threshold": None,
            "predict_none": True,
        }
    s_desc = np.sort(s)[::-1]
    th = float(s_desc[k - 1])
    return {
        "m_cal": m,
        "alpha": float(alpha),
        "k_order_stat": k,
        "threshold": th,
        "predict_none": False,
    }


def evaluate_fixed_threshold_unlabeled(
    scores: np.ndarray,
    threshold: Optional[float],
    predict_none: bool,
) -> Dict[str, Any]:
    """Evaluate fixed threshold with STRICT '>' on unlabeled domain (reports alert_rate, never FPR)."""
    s = _check_finite_1d(scores, "scores")
    n = int(s.size)
    if predict_none or threshold is None:
        alerts = np.zeros(n, dtype=bool)
    else:
        alerts = s > float(threshold)
    n_alerts = int(alerts.sum())
    return {
        "n_samples": n,
        "n_alerts": n_alerts,
        "alert_rate": float(n_alerts / n),
        "score_mean": float(s.mean()),
        "score_std": float(s.std(ddof=0)),
        "score_q50": float(np.median(s)),
        "score_q95": float(np.percentile(s, 95)),
    }


def evaluate_fixed_threshold_labeled(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: Optional[float],
    predict_none: bool,
) -> Dict[str, Any]:
    """Evaluate fixed threshold with STRICT '>' on labeled data."""
    y = np.asarray(labels, dtype=np.int64)
    s = _check_finite_1d(scores, "scores")
    if y.shape != s.shape:
        raise ValueError("Shape mismatch")
    if predict_none or threshold is None:
        pred = np.zeros(s.size, dtype=bool)
    else:
        pred = s > float(threshold)
    pos = (y == 1)
    neg = (y == 0)
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & neg))
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tp": tp,
        "fp": fp,
        "tpr": float(tp / n_pos) if n_pos > 0 else 0.0,
        "fpr": float(fp / n_neg) if n_neg > 0 else 0.0,
    }


def compute_unit_tail_stats(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        raise ValueError("Empty values")
    s_asc = np.sort(arr)
    k10 = max(1, int(math.ceil(0.10 * n)))
    return {
        "n_units": n,
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=0)),
        "p10": float(np.percentile(arr, 10)),
        "worst10_mean": float(s_asc[:k10].mean()),
        "min": float(s_asc[0]),
        "max": float(s_asc[-1]),
        "fail_lt50_rate": float(np.mean(arr < 0.50)),
    }


def paired_block_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    seed_name: str,
    n_boot: int = 10000,
    scale: float = 1.0,
) -> Dict[str, Any]:
    """Paired block bootstrap with 95% and 97.5% two-sided percentile CIs, LOO, and top-2 share."""
    va = np.asarray(a, dtype=np.float64) * scale
    vb = np.asarray(b, dtype=np.float64) * scale
    if va.shape != vb.shape or va.ndim != 1 or va.size == 0:
        raise ValueError(f"Invalid paired inputs: {va.shape} vs {vb.shape}")
    diff = va - vb
    n = int(diff.size)
    point = float(diff.mean())
    med = float(np.median(diff))

    rng, seed_int = derive_rng(seed_name)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)

    ci95_lo, ci95_hi = np.percentile(boot_means, [2.5, 97.5])
    ci975_lo, ci975_hi = np.percentile(boot_means, [1.25, 98.75])

    # Leave-one-out range
    if n > 1:
        loo = [(float(diff.sum()) - float(diff[i])) / (n - 1) for i in range(n)]
        loo_min, loo_max = float(min(loo)), float(max(loo))
    else:
        loo_min, loo_max = point, point

    # Top-2 block share of |sum| (if total != 0)
    total = float(diff.sum())
    top2_share: Optional[float] = None
    if abs(total) > 1e-12 and n >= 2:
        if total > 0:
            top2 = float(np.sort(diff)[-2:].sum())
        else:
            top2 = float(np.sort(diff)[:2].sum())
        top2_share = float(top2 / total)

    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = n - wins - losses

    return {
        "n_blocks": n,
        "seed": seed_int,
        "point_diff": point,
        "median_diff": med,
        "std_diff": float(diff.std(ddof=0)),
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
        "ci975_lo": float(ci975_lo),
        "ci975_hi": float(ci975_hi),
        "loo_min": loo_min,
        "loo_max": loo_max,
        "top2_share": top2_share,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def paired_latency_savings_bootstrap(
    ms_a: Sequence[float],
    ms_b: Sequence[float],
    seed_name: str,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    """Paired bootstrap of relative latency savings: 100 * (mean(b) - mean(a)) / mean(b)."""
    va = np.asarray(ms_a, dtype=np.float64)
    vb = np.asarray(ms_b, dtype=np.float64)
    n = int(va.size)
    point = float(100.0 * (vb.mean() - va.mean()) / vb.mean())
    rng, seed_int = derive_rng(seed_name)
    idx = rng.integers(0, n, size=(n_boot, n))
    ma = va[idx].mean(axis=1)
    mb = vb[idx].mean(axis=1)
    sav = 100.0 * (mb - ma) / mb
    ci95_lo, ci95_hi = np.percentile(sav, [2.5, 97.5])
    ci975_lo, ci975_hi = np.percentile(sav, [1.25, 98.75])
    return {
        "n_blocks": n,
        "seed": seed_int,
        "point_savings_pct": point,
        "ci95_lo_pct": float(ci95_lo),
        "ci95_hi_pct": float(ci95_hi),
        "ci975_lo_pct": float(ci975_lo),
        "ci975_hi_pct": float(ci975_hi),
    }


def _weighted_strict_tpr_presorted(
    order_desc: np.ndarray,
    tie_starts: np.ndarray,
    tie_ends: np.ndarray,
    y_desc: np.ndarray,
    weights: np.ndarray,
    target_fpr: float,
) -> float:
    """Exact tie-safe weighted strict TPR using pre-sorted descending order and tie group boundaries."""
    w_desc = weights[order_desc]
    w_pos = w_desc * (y_desc == 1)
    w_neg = w_desc * (y_desc == 0)
    n_pos = int(w_pos.sum())
    n_neg = int(w_neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    max_fp = int(math.floor(target_fpr * n_neg + 1e-12))

    # Cumulative sums at tie group boundaries
    cs_pos = np.cumsum(w_pos)
    cs_neg = np.cumsum(w_neg)
    grp_neg = cs_neg[tie_ends - 1]
    grp_pos = cs_pos[tie_ends - 1]

    valid = np.nonzero(grp_neg <= max_fp)[0]
    if valid.size == 0:
        return 0.0
    best_tp = int(grp_pos[valid[-1]])
    return float(best_tp / n_pos)


def precompute_sorted_roc_struct(labels: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    y_desc = y[order]
    # Find tie group boundaries
    if s_desc.size == 0:
        return order, np.array([], dtype=np.int64), np.array([], dtype=np.int64), y_desc
    change = np.nonzero(s_desc[1:] != s_desc[:-1])[0] + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [s_desc.size]))
    return order, starts, ends, y_desc


def crossed_block_family_bootstrap_tpr(
    labels: np.ndarray,
    family_ids: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    seed_name: str,
    target_fpr: float = 0.01,
    n_boot: int = 2000,
    scale: float = 100.0,
) -> Dict[str, Any]:
    """Crossed block x prompt-family bootstrap for strict TPR diff (fast tie-compressed weighted ROC)."""
    y = np.asarray(labels, dtype=np.int64)
    fams = np.asarray(family_ids, dtype=np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)  # (B, N)
    sb = np.asarray(scores_b, dtype=np.float64)  # (B, N)
    n_blocks, n_samples = sa.shape

    # Group prompt indices by (class, family_id)
    pos_fam_ids = np.unique(fams[y == 1])
    neg_fam_ids = np.unique(fams[y == 0])
    pos_fam_members = [np.nonzero((y == 1) & (fams == fid))[0] for fid in pos_fam_ids]
    neg_fam_members = [np.nonzero((y == 0) & (fams == fid))[0] for fid in neg_fam_ids]

    struct_a = [precompute_sorted_roc_struct(y, sa[b]) for b in range(n_blocks)]
    struct_b = [precompute_sorted_roc_struct(y, sb[b]) for b in range(n_blocks)]

    # Point estimate
    unit_w = np.ones(n_samples, dtype=np.int64)
    pt_diffs = [
        (_weighted_strict_tpr_presorted(*struct_a[b], unit_w, target_fpr)
         - _weighted_strict_tpr_presorted(*struct_b[b], unit_w, target_fpr)) * scale
        for b in range(n_blocks)
    ]
    point = float(np.mean(pt_diffs))

    rng, seed_int = derive_rng(seed_name)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    n_pf = len(pos_fam_members)
    n_nf = len(neg_fam_members)

    for r in range(n_boot):
        b_idx = rng.integers(0, n_blocks, size=n_blocks)
        pf_draw = rng.integers(0, n_pf, size=n_pf)
        nf_draw = rng.integers(0, n_nf, size=n_nf)
        w = np.zeros(n_samples, dtype=np.int64)
        for pfi in pf_draw:
            w[pos_fam_members[pfi]] += 1
        for nfi in nf_draw:
            w[neg_fam_members[nfi]] += 1
        # Evaluate only unique blocks drawn in b_idx and weight by multiplicity
        u_b, u_cnt = np.unique(b_idx, return_counts=True)
        acc = 0.0
        for b, cnt in zip(u_b, u_cnt):
            ta = _weighted_strict_tpr_presorted(*struct_a[b], w, target_fpr)
            tb = _weighted_strict_tpr_presorted(*struct_b[b], w, target_fpr)
            acc += cnt * (ta - tb)
        boot_vals[r] = (acc / n_blocks) * scale

    ci95_lo, ci95_hi = np.percentile(boot_vals, [2.5, 97.5])
    ci975_lo, ci975_hi = np.percentile(boot_vals, [1.25, 98.75])
    return {
        "n_blocks": n_blocks,
        "n_boot": n_boot,
        "seed": seed_int,
        "point_diff": point,
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
        "ci975_lo": float(ci975_lo),
        "ci975_hi": float(ci975_hi),
    }


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Spearman rank correlation returning None if either input is constant or len < 2."""
    vx = np.asarray(x, dtype=np.float64)
    vy = np.asarray(y, dtype=np.float64)
    if vx.size < 2 or vy.size != vx.size:
        return None
    if np.all(vx == vx[0]) or np.all(vy == vy[0]):
        return None

    def _rankdata(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        s = a[order]
        r = np.empty(a.size, dtype=np.float64)
        i = 0
        while i < a.size:
            j = i + 1
            while j < a.size and s[j] == s[i]:
                j += 1
            r[order[i:j]] = 0.5 * (i + 1 + j)
            i = j
        return r

    rx = _rankdata(vx)
    ry = _rankdata(vy)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if denom <= 1e-15:
        return None
    return float((rx * ry).sum() / denom)
