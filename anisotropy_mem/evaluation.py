"""Statistical evaluation utilities with explicit strict-FPR and upstream-compatible ROC rules.

Fixes Audit P0-01:
  - Always distinguishes:
      1. `strict` (`FPR <= target_fpr`): maximum TPR that strictly respects the false-positive bound,
         reporting exact `fp`, `n_neg`, `actual_fpr`, and `threshold`.
      2. `upstream` (`sklearn.metrics.roc_curve(..., drop_intermediate=True)` + `np.argmin(|fpr - target|)`):
         exact reproduction of upstream `memorization-anisotropy/detect_eval.py`, also reporting
         actual `fp`, `n_neg`, `actual_fpr`, and `threshold` so any FPR overshoot is transparent.
  - Primary summary keys (`tpr_1fpr`, `tpr_3fpr`) use the strict FPR-bounded operating point,
    while `upstream_tpr_1fpr`, `upstream_tpr_3fpr`, and `operating_points` are reported alongside.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import entropy, gaussian_kde, rankdata


@dataclass(frozen=True)
class OperatingPoint:
    """Detailed ROC operating point at a target FPR."""

    target_fpr: float
    rule: str  # "strict_le" or "upstream_argmin"
    tpr: float
    actual_fpr: float
    fp: int
    tp: int
    n_neg: int
    n_pos: int
    threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


def roc_auc_score_np(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact ROC AUC via rank-based Mann-Whitney U statistic (tie-aware)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC AUC requires at least one positive and one negative sample.")
    ranks = rankdata(s)
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def roc_curve_np(
    labels: np.ndarray,
    scores: np.ndarray,
    drop_intermediate: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (fpr, tpr, thresholds) matching sklearn.metrics.roc_curve conventions."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    desc = np.argsort(s, kind="mergesort")[::-1]
    s_sorted = s[desc]
    y_sorted = y[desc]

    distinct_idx = np.where(np.diff(s_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    thresholds = s_sorted[threshold_idxs]

    if drop_intermediate and len(fps) > 2:
        # Matches sklearn.metrics._ranking.roc_curve intermediate point pruning
        optimal_idxs = np.where(
            np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True]
        )[0]
        fps = fps[optimal_idxs]
        tps = tps[optimal_idxs]
        thresholds = thresholds[optimal_idxs]

    n_pos = max(int(y.sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)

    if len(tps) == 0 or fps[0] != 0 or tps[0] != 0:
        tps = np.r_[0, tps]
        fps = np.r_[0, fps]
        thresholds = np.r_[np.inf, thresholds]

    tpr = tps / n_pos
    fpr = fps / n_neg
    return fpr, tpr, thresholds


def evaluate_operating_point(
    labels: np.ndarray,
    scores: np.ndarray,
    target_fpr: float,
    rule: str = "strict_le",
) -> OperatingPoint:
    """Evaluate a single ROC operating point under either 'strict_le' or 'upstream_argmin'."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Operating point evaluation requires both positive and negative samples.")

    t = float(target_fpr)
    if rule == "strict_le":
        fpr, tpr, thresholds = roc_curve_np(y, s, drop_intermediate=False)
        valid = np.where(fpr <= t + 1e-12)[0]
        idx = int(valid[-1]) if len(valid) > 0 else 0
    elif rule == "upstream_argmin":
        # Exact reproduction of memorization-anisotropy/detect_eval.py:
        # sklearn.metrics.roc_curve (drop_intermediate=True) + np.argmin(np.abs(fpr - target))
        fpr, tpr, thresholds = roc_curve_np(y, s, drop_intermediate=True)
        idx = int(np.argmin(np.abs(fpr - t)))
    else:
        raise ValueError(f"Unsupported ROC rule: {rule!r}. Expected 'strict_le' or 'upstream_argmin'.")

    actual_fpr = float(fpr[idx])
    actual_tpr = float(tpr[idx])
    fp = int(round(actual_fpr * n_neg))
    tp = int(round(actual_tpr * n_pos))
    thresh = float(thresholds[idx])
    return OperatingPoint(
        target_fpr=t,
        rule=rule,
        tpr=actual_tpr,
        actual_fpr=actual_fpr,
        fp=fp,
        tp=tp,
        n_neg=n_neg,
        n_pos=n_pos,
        threshold=thresh,
    )


def tpr_at_fpr_np(
    labels: np.ndarray,
    scores: np.ndarray,
    target_fprs: Iterable[float] = (0.01, 0.03),
    strict_le: bool = True,
) -> Dict[float, float]:
    """Compute TPR at target FPR levels (defaults to strict FPR <= target)."""
    rule = "strict_le" if strict_le else "upstream_argmin"
    return {
        float(target): evaluate_operating_point(labels, scores, float(target), rule=rule).tpr
        for target in target_fprs
    }


def summarize_binary_scores(
    mem_scores: np.ndarray,
    nmem_scores: np.ndarray,
    target_fprs: Iterable[float] = (0.01, 0.03),
) -> Dict[str, object]:
    """Summarize binary detection performance with BOTH strict (FPR<=target) and upstream ROC rules."""
    mem = np.asarray(mem_scores, dtype=np.float64)
    nmem = np.asarray(nmem_scores, dtype=np.float64)
    scores = np.concatenate([mem, nmem])
    labels = np.concatenate([np.ones(len(mem), dtype=np.int64), np.zeros(len(nmem), dtype=np.int64)])
    auc = roc_auc_score_np(labels, scores)

    summary: Dict[str, object] = {
        "auc": auc,
        "n_pos": int(len(mem)),
        "n_neg": int(len(nmem)),
        "mem_mean": float(mem.mean()),
        "nmem_mean": float(nmem.mean()),
        "operating_points": {"strict_le": {}, "upstream_argmin": {}},
    }
    for fpr_t in target_fprs:
        pct = int(round(float(fpr_t) * 100))
        op_strict = evaluate_operating_point(labels, scores, float(fpr_t), rule="strict_le")
        op_up = evaluate_operating_point(labels, scores, float(fpr_t), rule="upstream_argmin")
        summary[f"tpr_{pct}fpr"] = op_strict.tpr
        summary[f"upstream_tpr_{pct}fpr"] = op_up.tpr
        summary["operating_points"]["strict_le"][f"{pct}%"] = op_strict.to_dict()
        summary["operating_points"]["upstream_argmin"][f"{pct}%"] = op_up.to_dict()
    return summary


def fit_logistic_gammas(
    cos_scores: np.ndarray,
    norm_scores: np.ndarray,
    labels: np.ndarray,
    reg_c: float = 1.0,
) -> Tuple[float, float, float]:
    """Fit L2-regularized Logistic Regression on (cosine, norm) -> (gamma_1, gamma_2, bias).

    Standardizes features during optimization for stable L-BFGS convergence, then maps
    weights back to raw feature units and scales so |gamma_2| = 1.0.
    """
    X_raw = np.column_stack(
        [np.asarray(cos_scores, dtype=np.float64), np.asarray(norm_scores, dtype=np.float64)]
    )
    y = np.asarray(labels, dtype=np.float64)
    mu = X_raw.mean(axis=0)
    sigma = np.where(X_raw.std(axis=0) > 1e-8, X_raw.std(axis=0), 1.0)
    X = (X_raw - mu) / sigma

    n = float(len(y))
    inv_c = 1.0 / (reg_c * n)

    def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:2]
        b = params[2]
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))
        reg = 0.5 * inv_c * float(np.sum(w ** 2))
        diff = (p - y) / n
        grad_w = X.T @ diff + inv_c * w
        grad_b = float(np.sum(diff))
        return float(nll + reg), np.array([grad_w[0], grad_w[1], grad_b], dtype=np.float64)

    res = minimize(loss_and_grad, x0=np.array([0.0, 1.0, 0.0]), jac=True, method="L-BFGS-B")
    w_std = res.x[:2]
    b_std = float(res.x[2])

    w_raw = w_std / sigma
    b_raw = b_std - float(np.dot(w_raw, mu))

    if abs(w_raw[1]) > 1e-8:
        scale = abs(w_raw[1])
        return float(w_raw[0] / scale), float(w_raw[1] / scale), float(b_raw / scale)
    return float(w_raw[0]), float(w_raw[1]), float(b_raw)


def compute_kde_kl(
    mem_vals: np.ndarray,
    nmem_vals: np.ndarray,
    clip_max: Optional[float] = None,
    grid_size: int = 512,
) -> Dict[str, float]:
    """Compute SciPy Gaussian KDE curves and KL divergence (Paper Figure 2 / Appendix A.3.1)."""
    a = np.asarray(mem_vals, dtype=np.float64)
    b = np.asarray(nmem_vals, dtype=np.float64)
    if clip_max is not None:
        a = np.clip(a, None, clip_max)
        b = np.clip(b, None, clip_max)
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    if hi - lo < 1e-8:
        return {"grid_min": lo, "grid_max": hi, "kl_mem_vs_nmem": 0.0, "kl_nmem_vs_mem": 0.0, "sym_kl": 0.0}
    grid = np.linspace(lo, hi, grid_size)
    pa = gaussian_kde(a)(grid) + 1e-12
    pb = gaussian_kde(b)(grid) + 1e-12
    pa /= pa.sum()
    pb /= pb.sum()
    kl_mn = float(entropy(pa, pb))
    kl_nm = float(entropy(pb, pa))
    return {
        "grid_min": lo,
        "grid_max": hi,
        "kl_mem_vs_nmem": kl_mn,
        "kl_nmem_vs_mem": kl_nm,
        "sym_kl": 0.5 * (kl_mn + kl_nm),
    }
