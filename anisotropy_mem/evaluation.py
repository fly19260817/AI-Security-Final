"""Pure NumPy/SciPy statistical evaluation utilities (no scikit-learn required).

Provides:
  - Exact ROC AUC (Mann-Whitney U via tie-aware rankdata)
  - Exact ROC curve and TPR@FPR (matching sklearn.metrics.roc_curve)
  - L2-regularized Logistic Regression calibration for (gamma_1, gamma_2) (Appendix A.3.2)
    with leakage-free train/test split evaluation
  - KDE and KL divergence computation (Figure 2 / Appendix A.3.1)
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import entropy, gaussian_kde, rankdata


def roc_auc_score_np(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact ROC AUC via rank-based Mann-Whitney U statistic (handles ties)."""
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

    n_pos = max(int(tps[-1]), 1)
    n_neg = max(int(fps[-1]), 1)
    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    thresholds = np.r_[np.inf, s_sorted[threshold_idxs]]
    return fpr, tpr, thresholds


def tpr_at_fpr_np(
    labels: np.ndarray,
    scores: np.ndarray,
    target_fprs: Iterable[float] = (0.01, 0.03),
    strict_le: bool = False,
) -> Dict[float, float]:
    """Compute TPR at target FPR levels.

    Args:
        strict_le: When False (default), matches official detect_eval.py (closest FPR index).
                   When True, uses max TPR among points with FPR <= target_fpr.
    """
    fpr, tpr, _ = roc_curve_np(labels, scores)
    out: Dict[float, float] = {}
    for target in target_fprs:
        t = float(target)
        if strict_le:
            valid = np.where(fpr <= t + 1e-12)[0]
            out[t] = float(tpr[valid[-1]]) if len(valid) > 0 else 0.0
        else:
            diffs = np.abs(fpr - t)
            # Among tied closest FPR points, pick the highest TPR (last index on the ROC curve).
            best = np.where(np.isclose(diffs, diffs.min(), atol=1e-12, rtol=0.0))[0]
            out[t] = float(tpr[best[-1]])
    return out


def summarize_binary_scores(
    mem_scores: np.ndarray,
    nmem_scores: np.ndarray,
    target_fprs: Iterable[float] = (0.01, 0.03),
) -> Dict[str, float]:
    """Summarize binary detection performance (memorized=1 vs non-memorized=0)."""
    mem = np.asarray(mem_scores, dtype=np.float64)
    nmem = np.asarray(nmem_scores, dtype=np.float64)
    scores = np.concatenate([mem, nmem])
    labels = np.concatenate([np.ones(len(mem), dtype=np.int64), np.zeros(len(nmem), dtype=np.int64)])
    auc = roc_auc_score_np(labels, scores)
    tprs = tpr_at_fpr_np(labels, scores, target_fprs=target_fprs)
    summary = {
        "auc": auc,
        "mem_mean": float(mem.mean()),
        "nmem_mean": float(nmem.mean()),
    }
    for fpr_t, tpr_val in tprs.items():
        pct = int(round(fpr_t * 100))
        summary[f"tpr_{pct}fpr"] = tpr_val
    return summary


def fit_logistic_gammas(
    cos_scores: np.ndarray,
    norm_scores: np.ndarray,
    labels: np.ndarray,
    reg_c: float = 1.0,
) -> Tuple[float, float, float]:
    """Fit L2-regularized Logistic Regression on (cosine, norm) -> (gamma_1, gamma_2, bias).

    Standardizes features during optimization for stable L-BFGS convergence, then maps
    weights back to raw feature units and scales so |gamma_2| = 1.0 (keeping gamma_2 > 0
    whenever w_norm > 0). Naturally learns the correct sign of gamma_1 (e.g., positive on
    SD v1.4 and negative on SD v2.0 exact-score mode).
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

    # Map back to unstandardized feature space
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
