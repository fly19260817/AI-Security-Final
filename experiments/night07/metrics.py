"""Statistical metrics, within-prompt concordance W, stratified paired bootstrap, and equal-budget policy math."""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def compute_scene_image_metrics(
    sim_T: Sequence[float],
    sim_U: Sequence[float],
    target_idx: int,
    tie_eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute S, Y, M, Top-1 (with tie split), L (max_T - max_U), and L_mean from 4+4 SSCD cosines."""
    t_arr = np.asarray(sim_T, dtype=np.float64)
    u_arr = np.asarray(sim_U, dtype=np.float64)
    if t_arr.shape != (4,) or u_arr.shape != (4,):
        raise ValueError(f"Expected 4 T and 4 U similarities, got {t_arr.shape} and {u_arr.shape}")
    if not (0 <= target_idx < 4):
        raise ValueError(f"Invalid target_idx={target_idx}")

    s_val = float(t_arr[target_idx])
    others = np.delete(t_arr, target_idx)
    y_val = float(s_val - np.mean(others))
    m_val = float(s_val - np.max(others))

    max_t = float(np.max(t_arr))
    if abs(s_val - max_t) <= tie_eps:
        n_ties = int(np.sum(np.abs(t_arr - max_t) <= tie_eps))
        top1 = 1.0 / float(n_ties)
    else:
        top1 = 0.0

    max_u = float(np.max(u_arr))
    l_val = float(max_t - max_u)
    l_mean = float(np.mean(t_arr) - np.mean(u_arr))
    return {
        "S": s_val,
        "Y": y_val,
        "M": m_val,
        "Top1": top1,
        "max_T": max_t,
        "max_U": max_u,
        "L": l_val,
        "L_mean": l_mean,
    }


def within_prompt_concordance_w(
    scores: Sequence[float],
    outcomes: Sequence[float],
    tie_eps: float = 1e-12,
) -> Dict[str, float]:
    """Exact pairwise concordance W(q) over all K(K-1)/2 unordered pairs; ties contribute 0.5."""
    q = np.asarray(scores, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    if q.shape != y.shape or q.ndim != 1:
        raise ValueError(f"Shape mismatch: q={q.shape}, y={y.shape}")
    k = len(q)
    if k < 2:
        raise ValueError(f"Need at least 2 seeds for W, got {k}")

    total = 0.0
    n_pairs = 0
    n_ties_q = 0
    n_ties_y = 0
    for i in range(k):
        for j in range(i + 1, k):
            dq = q[i] - q[j]
            dy = y[i] - y[j]
            sq = 0.0 if abs(dq) <= tie_eps else (1.0 if dq > 0.0 else -1.0)
            sy = 0.0 if abs(dy) <= tie_eps else (1.0 if dy > 0.0 else -1.0)
            if sq == 0.0:
                n_ties_q += 1
            if sy == 0.0:
                n_ties_y += 1
            total += 0.5 + 0.5 * sq * sy
            n_pairs += 1
    return {
        "W": float(total / n_pairs),
        "n_pairs": float(n_pairs),
        "tie_rate_q": float(n_ties_q / n_pairs),
        "tie_rate_y": float(n_ties_y / n_pairs),
    }


def within_prompt_w_filtered(
    scores: Sequence[float],
    outcomes: Sequence[float],
    min_abs_dy: float,
    tie_eps: float = 1e-12,
) -> Dict[str, float]:
    """Descriptive stratification keeping only pairs with |Y_k - Y_l| >= min_abs_dy."""
    q = np.asarray(scores, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    k = len(q)
    n_total = k * (k - 1) // 2
    total = 0.0
    n_kept = 0
    for i in range(k):
        for j in range(i + 1, k):
            dy = y[i] - y[j]
            if abs(dy) < min_abs_dy:
                continue
            dq = q[i] - q[j]
            sq = 0.0 if abs(dq) <= tie_eps else (1.0 if dq > 0.0 else -1.0)
            sy = 1.0 if dy > 0.0 else -1.0
            total += 0.5 + 0.5 * sq * sy
            n_kept += 1
    return {
        "W": float(total / n_kept) if n_kept > 0 else float("nan"),
        "retained_frac": float(n_kept / n_total) if n_total > 0 else 0.0,
        "n_kept": float(n_kept),
    }


def stratified_paired_bootstrap(
    scene_values: Sequence[float],
    scene_categories: Sequence[str],
    n_boot: int = 20000,
    ci_level: float = 0.95,
    seed: int = 7072026,
) -> Dict[str, float]:
    """Stratified bootstrap resampling scenes within each category, equal-scene mean."""
    vals = np.asarray(scene_values, dtype=np.float64)
    cats = list(scene_categories)
    if len(vals) != len(cats) or len(vals) == 0:
        raise ValueError("Invalid scene_values / scene_categories")

    by_cat: Dict[str, np.ndarray] = {}
    for c in sorted(set(cats)):
        idx = [i for i, cc in enumerate(cats) if cc == c]
        by_cat[c] = vals[idx]

    rng = np.random.default_rng(seed)
    n_total = float(len(vals))
    boot_sums = np.zeros(n_boot, dtype=np.float64)
    for c, arr in by_cat.items():
        m = len(arr)
        draws = rng.integers(0, m, size=(n_boot, m))
        boot_sums += arr[draws].sum(axis=1)
    boot_means = boot_sums / n_total

    alpha = 1.0 - ci_level
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    point = float(np.mean(vals))
    return {
        "mean": point,
        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "ci_level": float(ci_level),
        "ci_lo": lo,
        "ci_hi": hi,
        "n_scenes": float(len(vals)),
        "pos_frac": float(np.mean(vals > 0.0)),
    }


def paired_cluster_bootstrap(
    scene_values: Sequence[float],
    cluster_ids: Sequence[str],
    n_boot: int = 20000,
    ci_level: float = 0.95,
    seed: int = 7072027,
) -> Dict[str, float]:
    """Cluster bootstrap resampling assigned C/D scene-pairs as intact units."""
    vals = np.asarray(scene_values, dtype=np.float64)
    cids = list(cluster_ids)
    uniq = sorted(set(cids))
    cl_means = np.array([np.mean([vals[i] for i, c in enumerate(cids) if c == u]) for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    m = len(cl_means)
    draws = rng.integers(0, m, size=(n_boot, m))
    boot_means = cl_means[draws].mean(axis=1)
    alpha = 1.0 - ci_level
    return {
        "mean": float(np.mean(vals)),
        "ci_level": float(ci_level),
        "ci_lo": float(np.percentile(boot_means, 100.0 * (alpha / 2.0))),
        "ci_hi": float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0))),
        "n_clusters": float(m),
    }


def spearman_rank_corr(x: Sequence[float], y: Sequence[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) < 2:
        return float("nan")

    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(a, dtype=np.float64)
        i = 0
        n = len(a)
        while i < n:
            j = i
            while j + 1 < n and a[order[j + 1]] == a[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_r
            i = j + 1
        return ranks

    rx = _rank(xa)
    ry = _rank(ya)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-15:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def exact_nested_policy_expectation(
    scores_by_policy: Dict[str, Sequence[float]],
    outcomes: Dict[str, Sequence[float]],
    pool_m: int = 6,
    sub_m: int = 2,
    tie_eps: float = 1e-12,
) -> Dict[str, Dict[str, float]]:
    """Compute exact conditional expectation over all C(K, pool_m) subsets and nested C(pool_m, sub_m) subsets.

    Policies selecting the minimum score:
      - 'random_exact': exact uniform mean over all K seeds
      - 'n0_6of1': min N0 over pool_m=6 candidates
      - 'n0_2of1': min N0 over sub_m=2 candidates
      - 'a1_2of1': min A1 over sub_m=2 candidates
      - 'j5_2of1': min J5 over sub_m=2 candidates
      - 'l5_2of1': min L5 over sub_m=2 candidates
      - 'nmean5_2of1': min Nmean5 over sub_m=2 candidates
      - 'rand_2of1': uniform over sub_m=2 candidates (= random_exact)
    Ties split probability uniformly among tied minima (equivalent to independent uniform random tie-breaker).
    """
    k = len(next(iter(outcomes.values())))
    if k < pool_m:
        raise ValueError(f"Need K >= {pool_m}, got {k}")

    def _subset_weights(score_arr: np.ndarray, m: int) -> np.ndarray:
        w = np.zeros(k, dtype=np.float64)
        combos = list(itertools.combinations(range(k), m))
        inv_c = 1.0 / float(len(combos))
        for comb in combos:
            sub = score_arr[list(comb)]
            mn = float(np.min(sub))
            winners = [comb[idx] for idx, v in enumerate(sub) if abs(float(v) - mn) <= tie_eps]
            share = inv_c / float(len(winners))
            for idx in winners:
                w[idx] += share
        return w

    # Note: the marginal probability over nested (6-subset -> 2-subset) is mathematically identical
    # to uniform over all C(K, 2) subsets, while keeping exact pairing with C(K, 6)!
    weights: Dict[str, np.ndarray] = {
        "random_exact": np.full(k, 1.0 / float(k), dtype=np.float64),
        "rand_2of1": np.full(k, 1.0 / float(k), dtype=np.float64),
    }
    if "N0" in scores_by_policy:
        n0 = np.asarray(scores_by_policy["N0"], dtype=np.float64)
        weights["n0_6of1"] = _subset_weights(n0, pool_m)
        weights["n0_2of1"] = _subset_weights(n0, sub_m)
    if "A1" in scores_by_policy:
        weights["a1_2of1"] = _subset_weights(np.asarray(scores_by_policy["A1"], dtype=np.float64), sub_m)
    if "J5" in scores_by_policy:
        weights["j5_2of1"] = _subset_weights(np.asarray(scores_by_policy["J5"], dtype=np.float64), sub_m)
    if "L5" in scores_by_policy:
        weights["l5_2of1"] = _subset_weights(np.asarray(scores_by_policy["L5"], dtype=np.float64), sub_m)
    if "Nmean5" in scores_by_policy:
        weights["nmean5_2of1"] = _subset_weights(np.asarray(scores_by_policy["Nmean5"], dtype=np.float64), sub_m)

    res: Dict[str, Dict[str, float]] = {}
    for pname, w in weights.items():
        res[pname] = {}
        for oname, oval in outcomes.items():
            oa = np.asarray(oval, dtype=np.float64)
            res[pname][oname] = float(np.dot(w, oa))
    return res
