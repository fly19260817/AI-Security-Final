"""Statistical metrics, strict ROC, pairwise win rate W, cluster & two-level bootstraps for Night06."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.night06.common import derive_rng


def compute_auc_exact(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite scores in compute_auc_exact")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both classes required for AUC")
    order = np.argsort(s, kind="mergesort")
    sd, yd = s[order], y[order]
    n = s.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sd[j] == sd[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    u = float(ranks[yd == 1].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def compute_binary_summary(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> Dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite scores")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    max_fp = int(math.floor(target_fpr * n_neg + 1e-12))
    auc = compute_auc_exact(y, s)
    order = np.argsort(-s, kind="mergesort")
    sd, yd = s[order], y[order]
    best_tp, best_fp, best_th = 0, 0, None
    ctp, cfp, i, n = 0, 0, 0, s.size
    while i < n:
        j = i + 1
        while j < n and sd[j] == sd[i]:
            j += 1
        ctp += int((yd[i:j] == 1).sum())
        cfp += int((yd[i:j] == 0).sum())
        if cfp <= max_fp:
            best_tp, best_fp, best_th = ctp, cfp, float(sd[i])
        else:
            break
        i = j
    return {
        "n_pos": n_pos, "n_neg": n_neg, "max_fp": max_fp,
        "tp": best_tp, "fp": best_fp,
        "strict_tpr": float(best_tp / n_pos),
        "actual_fpr": float(best_fp / n_neg),
        "threshold": best_th, "predict_none": best_th is None,
        "auc": auc,
    }


def calibrate_conservative_quantile_threshold(cal_scores: np.ndarray, alpha: float = 0.01) -> Dict[str, Any]:
    s = np.asarray(cal_scores, dtype=np.float64)
    m = int(s.size)
    k = int(math.floor(alpha * (m + 1) + 1e-12))
    if k <= 0:
        return {"m_cal": m, "alpha": alpha, "k_order_stat": 0, "threshold": None, "predict_none": True}
    th = float(np.sort(s)[::-1][k - 1])
    return {"m_cal": m, "alpha": alpha, "k_order_stat": k, "threshold": th, "predict_none": False}


def pairwise_win_rate(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact average pairwise win rate W = mean_{i,j}[1(p_i > n_j) + 0.5*1(p_i == n_j)] (for matched or pool pairs)."""
    p = np.asarray(pos_scores, dtype=np.float64)
    n = np.asarray(neg_scores, dtype=np.float64)
    # 1:1 paired win rate when called on matched arrays? Provide both paired and pool!
    diff = p[:, None] - n[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def paired_1to1_win_rate(pos_scores: np.ndarray, match_scores: np.ndarray) -> float:
    """1:1 matched pairwise win rate W_match = mean_i [1(s_pos_i > s_match_i) + 0.5*1(tie)]."""
    p = np.asarray(pos_scores, dtype=np.float64)
    m = np.asarray(match_scores, dtype=np.float64)
    if p.shape != m.shape:
        raise ValueError(f"1:1 shape mismatch: {p.shape} vs {m.shape}")
    return float(np.mean((p > m).astype(np.float64) + 0.5 * (p == m).astype(np.float64)))


def rank_with_tie_split(target_sim: float, distractors: Sequence[float]) -> Tuple[float, float]:
    """Return (1-based average rank of target among {target} U distractors, top1_credit)."""
    d = np.asarray(distractors, dtype=np.float64)
    n_greater = int(np.sum(d > target_sim))
    n_equal = int(np.sum(d == target_sim))
    # Average 1-based rank among ties
    rank = 1.0 + n_greater + 0.5 * n_equal
    top1 = (1.0 / (1 + n_equal)) if n_greater == 0 else 0.0
    return float(rank), float(top1)


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    vx = np.asarray(x, dtype=np.float64)
    vy = np.asarray(y, dtype=np.float64)
    if vx.size < 2 or vy.size != vx.size or np.all(vx == vx[0]) or np.all(vy == vy[0]):
        return None
    def _rk(a: np.ndarray) -> np.ndarray:
        o = np.argsort(a, kind="mergesort")
        s = a[o]
        r = np.empty(a.size, dtype=np.float64)
        i = 0
        while i < a.size:
            j = i + 1
            while j < a.size and s[j] == s[i]:
                j += 1
            r[o[i:j]] = 0.5 * (i + 1 + j)
            i = j
        return r
    rx, ry = _rk(vx), _rk(vy)
    rx -= rx.mean(); ry -= ry.mean()
    den = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return None if den <= 1e-15 else float((rx * ry).sum() / den)


def cluster_bootstrap_mean(
    values: Sequence[float],
    cluster_ids: Sequence[Any],
    seed_name: str,
    n_boot: int = 10000,
    scale: float = 1.0,
) -> Dict[str, Any]:
    """Cluster-level bootstrap (equal weight per visual/template cluster) with 95% and 97.5% two-sided CIs."""
    vals = np.asarray(values, dtype=np.float64) * scale
    cids = list(cluster_ids)
    by_c: Dict[Any, List[float]] = {}
    for v, c in zip(vals, cids):
        by_c.setdefault(c, []).append(float(v))
    c_keys = sorted(by_c.keys(), key=str)
    c_means = np.array([float(np.mean(by_c[k])) for k in c_keys], dtype=np.float64)
    n_c = int(c_means.size)
    if n_c == 0:
        raise ValueError("No clusters for bootstrap")
    point = float(c_means.mean())
    rng, seed_int = derive_rng(seed_name)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    bm = c_means[idx].mean(axis=1)
    ci95 = np.percentile(bm, [2.5, 97.5])
    ci975 = np.percentile(bm, [1.25, 98.75])
    loo = [(float(c_means.sum()) - float(c_means[i])) / (n_c - 1) for i in range(n_c)] if n_c > 1 else [point]
    return {
        "n_clusters": n_c,
        "n_items": int(vals.size),
        "seed": seed_int,
        "point": point,
        "median": float(np.median(c_means)),
        "std": float(c_means.std(ddof=0)),
        "ci95_lo": float(ci95[0]), "ci95_hi": float(ci95[1]),
        "ci975_lo": float(ci975[0]), "ci975_hi": float(ci975[1]),
        "loo_min": float(min(loo)), "loo_max": float(max(loo)),
        "frac_pos": float(np.mean(c_means > 0)),
    }


def two_level_cluster_seed_bootstrap(
    per_parent_seed_diffs: Sequence[Sequence[float]],
    cluster_ids: Sequence[Any],
    seed_name: str,
    n_boot: int = 10000,
    scale: float = 1.0,
) -> Dict[str, Any]:
    """Two-level bootstrap: resample visual target clusters, then resample paired seeds within each drawn cluster."""
    by_c: Dict[Any, List[np.ndarray]] = {}
    for arr, c in zip(per_parent_seed_diffs, cluster_ids):
        by_c.setdefault(c, []).append(np.asarray(arr, dtype=np.float64) * scale)
    c_keys = sorted(by_c.keys(), key=str)
    # Concatenate parent rows within cluster -> list of (n_p_in_c, n_s)
    c_mats = [np.stack(by_c[k], axis=0) for k in c_keys]
    n_c = len(c_mats)
    point = float(np.mean([m.mean() for m in c_mats]))
    rng, seed_int = derive_rng(seed_name)
    boot = np.empty(n_boot, dtype=np.float64)
    for r in range(n_boot):
        c_draw = rng.integers(0, n_c, size=n_c)
        acc = 0.0
        for ci in c_draw:
            mat = c_mats[ci]  # (n_p, n_s)
            n_s = mat.shape[1]
            s_draw = rng.integers(0, n_s, size=n_s)
            acc += float(mat[:, s_draw].mean())
        boot[r] = acc / n_c
    ci95 = np.percentile(boot, [2.5, 97.5])
    ci975 = np.percentile(boot, [1.25, 98.75])
    return {
        "n_clusters": n_c, "seed": seed_int, "point": point,
        "ci95_lo": float(ci95[0]), "ci95_hi": float(ci95[1]),
        "ci975_lo": float(ci975[0]), "ci975_hi": float(ci975[1]),
    }


def standardized_mean_diff(a: np.ndarray, b: np.ndarray) -> float:
    va, vb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    sd = math.sqrt(0.5 * (float(va.var(ddof=0)) + float(vb.var(ddof=0))))
    if sd <= 1e-12:
        return 0.0
    return float((va.mean() - vb.mean()) / sd)
