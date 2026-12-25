"""Phase A/B/C/F statistical analysis, block bootstrap (10k), and fast crossed bootstrap (2k)."""

from __future__ import annotations

import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from anisotropy_mem.config import MODEL_SPECS, load_prompts, make_prompt_id
from anisotropy_mem.io_utils import atomic_write_json
from experiments.night02.bank import load_block_bank, strict_load_json
from experiments.night02.metrics import (
    compute_binary_metrics,
    compute_method_scores,
    strict_roc_operating_point_by_fp_cap,
)


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    tmp.replace(path)


def _write_csv_gz(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as gz:
        w = csv.DictWriter(gz, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    tmp.replace(path)


class PreSortedScore:
    """Pre-sorted score structure for ultra-fast exact weighted tie-grouped ROC & AUC."""

    __slots__ = ("order", "y_sorted", "group_starts", "n_pos", "n_neg", "fp_cap")

    def __init__(self, labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> None:
        y = np.asarray(labels, dtype=np.int64)
        s = np.asarray(scores, dtype=np.float64)
        order = np.argsort(s, kind="mergesort")[::-1]
        s_sorted = s[order]
        y_sorted = y[order]
        distinct = np.where(np.diff(s_sorted) != 0)[0] + 1
        self.order = order
        self.y_sorted = y_sorted
        self.group_starts = np.r_[0, distinct]
        self.n_pos = int((y == 1).sum())
        self.n_neg = int((y == 0).sum())
        self.fp_cap = int(math.floor(float(target_fpr) * self.n_neg + 1e-12))

    def weighted_metrics(self, prompt_weights: np.ndarray) -> Tuple[float, float]:
        """Return (strict_tpr, exact_tie_aware_auc) for integer prompt multiplicity weights."""
        w_s = prompt_weights[self.order]
        w_pos = w_s * self.y_sorted
        w_neg = w_s - w_pos
        g_pos = np.add.reduceat(w_pos, self.group_starts)
        g_neg = np.add.reduceat(w_neg, self.group_starts)
        cum_tp = np.cumsum(g_pos)
        cum_fp = np.cumsum(g_neg)
        tot_pos = float(cum_tp[-1])
        tot_neg = float(cum_fp[-1])

        valid = np.where(cum_fp <= self.fp_cap)[0]
        tpr = float(cum_tp[valid[-1]] / tot_pos) if len(valid) > 0 else 0.0
        # Exact tie-aware Mann-Whitney AUC: for each pos group, count neg strictly below + 0.5 * tied neg
        neg_below = tot_neg - cum_fp
        auc = float(np.sum(g_pos * (neg_below + 0.5 * g_neg)) / (tot_pos * tot_neg))
        return tpr, auc


def worst_k_mean(vals: np.ndarray, frac: float = 0.1) -> float:
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    k = max(1, int(math.ceil(frac * len(arr))))
    return float(arr[:k].mean())


def run_block_bootstrap(
    tpr_A: np.ndarray,  # [K, 8]
    tpr_B: np.ndarray,  # [K, 8]
    auc_A: np.ndarray,  # [K, 8]
    auc_B: np.ndarray,  # [K, 8]
    n_resamples: int = 10000,
    rng_seed: int = 20261226,
    include_99: bool = False,
) -> Dict[str, Any]:
    """Block bootstrap (resampling K independent blocks with replacement, keeping 8 rotations intact)."""
    K = tpr_A.shape[0]
    blk_tpr_A = tpr_A.mean(axis=1)
    blk_tpr_B = tpr_B.mean(axis=1)
    blk_auc_A = auc_A.mean(axis=1)
    blk_auc_B = auc_B.mean(axis=1)
    blk_diff_tpr = (blk_tpr_A - blk_tpr_B) * 100.0
    blk_diff_auc = blk_auc_A - blk_auc_B

    flat_A = tpr_A.reshape(-1)
    flat_B = tpr_B.reshape(-1)
    pt_mean_tpr = float(blk_diff_tpr.mean())
    pt_mean_auc = float(blk_diff_auc.mean())
    pt_p10 = float((np.percentile(flat_A, 10, method="linear") - np.percentile(flat_B, 10, method="linear")) * 100.0)
    pt_w10 = float((worst_k_mean(flat_A, 0.1) - worst_k_mean(flat_B, 0.1)) * 100.0)
    pt_fail = float(((flat_A < 0.5).mean() - (flat_B < 0.5).mean()) * 100.0)

    wins = int((blk_diff_tpr > 1e-12).sum())
    losses = int((blk_diff_tpr < -1e-12).sum())
    ties = K - wins - losses

    if K < 8:
        return {
            "n_blocks": K,
            "bootstrapped": False,
            "point_tpr_diff_pp": pt_mean_tpr,
            "point_auc_diff": pt_mean_auc,
            "point_p10_diff_pp": pt_p10,
            "point_worst10_diff_pp": pt_w10,
            "point_fail50_diff_pp": pt_fail,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "per_block_tpr_diff_pp": blk_diff_tpr.tolist(),
        }

    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, K, size=(n_resamples, K))

    # Vectorized mean diffs
    b_mean_tpr = blk_diff_tpr[idx].mean(axis=1)
    b_mean_auc = blk_diff_auc[idx].mean(axis=1)

    # Pooled rotation tail stats per resample
    b_p10 = np.empty(n_resamples, dtype=np.float64)
    b_w10 = np.empty(n_resamples, dtype=np.float64)
    b_fail = np.empty(n_resamples, dtype=np.float64)
    w_k = max(1, int(math.ceil(0.1 * K * 8)))

    for b in range(n_resamples):
        fa = tpr_A[idx[b]].reshape(-1)
        fb = tpr_B[idx[b]].reshape(-1)
        b_p10[b] = (np.percentile(fa, 10, method="linear") - np.percentile(fb, 10, method="linear")) * 100.0
        b_w10[b] = (np.sort(fa)[:w_k].mean() - np.sort(fb)[:w_k].mean()) * 100.0
        b_fail[b] = ((fa < 0.5).mean() - (fb < 0.5).mean()) * 100.0

    out: Dict[str, Any] = {
        "n_blocks": K,
        "bootstrapped": True,
        "n_resamples": n_resamples,
        "point_tpr_diff_pp": pt_mean_tpr,
        "tpr_ci95_lo_pp": float(np.percentile(b_mean_tpr, 2.5, method="linear")),
        "tpr_ci95_hi_pp": float(np.percentile(b_mean_tpr, 97.5, method="linear")),
        "point_auc_diff": pt_mean_auc,
        "auc_ci95_lo": float(np.percentile(b_mean_auc, 2.5, method="linear")),
        "auc_ci95_hi": float(np.percentile(b_mean_auc, 97.5, method="linear")),
        "point_p10_diff_pp": pt_p10,
        "p10_ci95_lo_pp": float(np.percentile(b_p10, 2.5, method="linear")),
        "p10_ci95_hi_pp": float(np.percentile(b_p10, 97.5, method="linear")),
        "point_worst10_diff_pp": pt_w10,
        "worst10_ci95_lo_pp": float(np.percentile(b_w10, 2.5, method="linear")),
        "worst10_ci95_hi_pp": float(np.percentile(b_w10, 97.5, method="linear")),
        "point_fail50_diff_pp": pt_fail,
        "fail50_ci95_lo_pp": float(np.percentile(b_fail, 2.5, method="linear")),
        "fail50_ci95_hi_pp": float(np.percentile(b_fail, 97.5, method="linear")),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "per_block_tpr_diff_pp": blk_diff_tpr.tolist(),
    }
    if include_99:
        out["tpr_ci99_lo_pp"] = float(np.percentile(b_mean_tpr, 0.5, method="linear"))
        out["tpr_ci99_hi_pp"] = float(np.percentile(b_mean_tpr, 99.5, method="linear"))
        out["auc_ci99_lo"] = float(np.percentile(b_mean_auc, 0.5, method="linear"))
        out["auc_ci99_hi"] = float(np.percentile(b_mean_auc, 99.5, method="linear"))
    return out


def run_crossed_bootstrap(
    labels: np.ndarray,
    scores_A: List[List[np.ndarray]],  # [K][8] of [N_prompts]
    scores_B: List[List[np.ndarray]],  # [K][8] of [N_prompts]
    n_resamples: int = 2000,
    rng_seed: int = 20261228,
) -> Dict[str, Any]:
    """Crossed (block x stratified prompt) paired bootstrap with shared indices across methods/blocks/rotations."""
    K = len(scores_A)
    if K < 8:
        return {"bootstrapped": False, "n_blocks": K}

    y = np.asarray(labels, dtype=np.int64)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    n_total = len(y)

    # Pre-sort all (block, rot) score vectors once
    ps_A = [[PreSortedScore(y, scores_A[b][r], 0.01) for r in range(8)] for b in range(K)]
    ps_B = [[PreSortedScore(y, scores_B[b][r], 0.01) for r in range(8)] for b in range(K)]

    rng = np.random.default_rng(rng_seed)
    boot_tpr = np.empty(n_resamples, dtype=np.float64)
    boot_auc = np.empty(n_resamples, dtype=np.float64)
    boot_p10 = np.empty(n_resamples, dtype=np.float64)
    w_k = max(1, int(math.ceil(0.1 * K * 8)))
    boot_w10 = np.empty(n_resamples, dtype=np.float64)

    for rep in range(n_resamples):
        blk_draw = rng.integers(0, K, size=K)
        blk_counts = np.bincount(blk_draw, minlength=K)

        # Stratified prompt resampling (with replacement, shared across all blocks/rotations/methods)
        w = np.zeros(n_total, dtype=np.int64)
        p_draw = pos_idx[rng.integers(0, n_pos, size=n_pos)]
        n_draw = neg_idx[rng.integers(0, n_neg, size=n_neg)]
        np.add.at(w, p_draw, 1)
        np.add.at(w, n_draw, 1)

        # Evaluate only blocks that were drawn at least once, weighted by multiplicity
        drawn_tprs_A: List[float] = []
        drawn_tprs_B: List[float] = []
        mean_tpr_sum = 0.0
        mean_auc_sum = 0.0
        for b in range(K):
            cnt = int(blk_counts[b])
            if cnt == 0:
                continue
            b_ta = 0.0
            b_tb = 0.0
            b_aa = 0.0
            b_ab = 0.0
            for r in range(8):
                ta, aa = ps_A[b][r].weighted_metrics(w)
                tb, ab = ps_B[b][r].weighted_metrics(w)
                b_ta += ta
                b_tb += tb
                b_aa += aa
                b_ab += ab
                for _ in range(cnt):
                    drawn_tprs_A.append(ta)
                    drawn_tprs_B.append(tb)
            mean_tpr_sum += cnt * ((b_ta - b_tb) / 8.0) * 100.0
            mean_auc_sum += cnt * ((b_aa - b_ab) / 8.0)

        boot_tpr[rep] = mean_tpr_sum / K
        boot_auc[rep] = mean_auc_sum / K
        fa = np.array(drawn_tprs_A, dtype=np.float64)
        fb = np.array(drawn_tprs_B, dtype=np.float64)
        boot_p10[rep] = (np.percentile(fa, 10, method="linear") - np.percentile(fb, 10, method="linear")) * 100.0
        boot_w10[rep] = (np.sort(fa)[:w_k].mean() - np.sort(fb)[:w_k].mean()) * 100.0

    return {
        "bootstrapped": True,
        "n_blocks": K,
        "n_resamples": n_resamples,
        "tpr_ci95_lo_pp": float(np.percentile(boot_tpr, 2.5, method="linear")),
        "tpr_ci95_hi_pp": float(np.percentile(boot_tpr, 97.5, method="linear")),
        "auc_ci95_lo": float(np.percentile(boot_auc, 2.5, method="linear")),
        "auc_ci95_hi": float(np.percentile(boot_auc, 97.5, method="linear")),
        "p10_ci95_lo_pp": float(np.percentile(boot_p10, 2.5, method="linear")),
        "p10_ci95_hi_pp": float(np.percentile(boot_p10, 97.5, method="linear")),
        "worst10_ci95_lo_pp": float(np.percentile(boot_w10, 2.5, method="linear")),
        "worst10_ci95_hi_pp": float(np.percentile(boot_w10, 97.5, method="linear")),
    }


def _find_truncated_prompt_ids(model: str) -> Set[str]:
    """Identify prompt sample_ids truncated by local CLIPTokenizer (>77 tokens) without altering prompts."""
    spec = MODEL_SPECS[model]
    tok_dir = spec.local_path / "tokenizer"
    if not tok_dir.exists():
        return set()
    try:
        from transformers import CLIPTokenizer
        tok = CLIPTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
        max_len = int(tok.model_max_length)
        trunc: Set[str] = set()
        for p in load_prompts(spec.mem_prompts) + load_prompts(spec.nmem_prompts):
            if len(tok(p, truncation=False)["input_ids"]) > max_len:
                trunc.add(make_prompt_id(p))
        return trunc
    except Exception:
        return set()


def run_all_offline_analysis(
    root_dir: Path,
    design: Dict[str, Any],
    run_crossed: bool = True,
    verify_sklearn_all: bool = True,
) -> Dict[str, Any]:
    """Build all Night02 tables (per_rotation, per_block, budget, gains, paired_ci, LOO, noise, etc.)."""
    banks_dir = root_dir / "banks"
    tables_dir = root_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    matrix: List[Dict[str, Any]] = design["matrix"]
    method_by_id = {m["id"]: m for m in matrix}
    gammas = design["gamma"]
    fpr_grid = [float(x) for x in design["fpr"]]

    per_rot_rows: List[Dict[str, Any]] = []
    per_blk_rows: List[Dict[str, Any]] = []
    budget_rows: List[Dict[str, Any]] = []
    gains_rows: List[Dict[str, Any]] = []
    paired_ci_rows: List[Dict[str, Any]] = []
    loo_rows: List[Dict[str, Any]] = []
    noise_rows: List[Dict[str, Any]] = []
    prompt_stab_rows: List[Dict[str, Any]] = []
    fpr_curve_rows: List[Dict[str, Any]] = []
    tail_id_rows: List[Dict[str, Any]] = []
    robust_rows: List[Dict[str, Any]] = []
    trans_rows: List[Dict[str, Any]] = []
    summary_meta: Dict[str, Any] = {}

    for model in ("sd20", "sd14"):
        gamma = float(gammas[model])
        # Discover formal banks (exclude S_ smoke banks)
        metas: List[Tuple[int, Dict[str, Any], Path]] = []
        for mp in sorted(banks_dir.glob(f"{model}_b*.meta.json")):
            if mp.name.startswith("S_"):
                continue
            md = strict_load_json(mp)
            if md.get("half0_online_valid") and md.get("half1_online_valid"):
                metas.append((int(md["block"]), md, banks_dir / md["npz_file"]))
        metas.sort(key=lambda x: x[0])
        if not metas:
            continue

        K = len(metas)
        trunc_ids = _find_truncated_prompt_ids(model)
        # Load banks for this model
        banks = [load_block_bank(p) for _, _, p in metas]
        labels = banks[0]["labels"]
        sample_ids = [str(x) for x in banks[0]["sample_ids"]]
        n_pos = int((labels == 1).sum())
        n_neg = int((labels == 0).sum())
        block_ids = [b for b, _, _ in metas]

        # Score & metric tensors: [M][K, 8]
        tpr_grid: Dict[str, np.ndarray] = {m["id"]: np.zeros((K, 8), dtype=np.float64) for m in matrix}
        auc_grid: Dict[str, np.ndarray] = {m["id"]: np.zeros((K, 8), dtype=np.float64) for m in matrix}
        up_grid: Dict[str, np.ndarray] = {m["id"]: np.zeros((K, 8), dtype=np.float64) for m in matrix}
        # Retain score vectors for crossed bootstrap on primary & robust focus
        keep_scores_ids = {"H2L0", "H1L1", "H8L0", "H8L0_trim1"}
        kept_scores: Dict[str, List[List[np.ndarray]]] = {
            mid: [[None] * 8 for _ in range(K)] for mid in keep_scores_ids
        }
        geomean_clips: Dict[str, int] = defaultdict(int)

        for b_idx, (blk_num, md, _) in enumerate(metas):
            N_mat = banks[b_idx]["N"].astype(np.float64)
            C_mat = banks[b_idx]["C"].astype(np.float64)

            for m in matrix:
                mid = m["id"]
                for r in range(8):
                    sc, clipped = compute_method_scores(N_mat, C_mat, m, r, gamma)
                    geomean_clips[mid] += clipped
                    if mid in kept_scores:
                        kept_scores[mid][b_idx][r] = sc
                    bm = compute_binary_metrics(labels, sc, 0.01, verify_sklearn=verify_sklearn_all)
                    tpr_grid[mid][b_idx, r] = bm["strict_tpr"]
                    auc_grid[mid][b_idx, r] = bm["auc"]
                    up_grid[mid][b_idx, r] = bm["upstream_tpr"]

                    per_rot_rows.append({
                        "model": model,
                        "block": blk_num,
                        "rotation": r,
                        "method": mid,
                        "budget": m["budget"],
                        "high": m["high"],
                        "low": m["low"],
                        "aggregation": m["aggregation"],
                        "role": m["role"],
                        "both_replay_valid": md["both_replay_valid"],
                        "strict_tpr1": bm["strict_tpr"],
                        "strict_actual_fpr": bm["strict_actual_fpr"],
                        "strict_tp": bm["strict_tp"],
                        "strict_fp": bm["strict_fp"],
                        "strict_threshold": "" if bm["strict_threshold"] is None else bm["strict_threshold"],
                        "strict_predict_none": bm["strict_predict_none"],
                        "upstream_tpr1": bm["upstream_tpr"],
                        "auc": bm["auc"],
                        "geomean_clipped": clipped,
                    })

                per_blk_rows.append({
                    "model": model,
                    "block": blk_num,
                    "method": mid,
                    "budget": m["budget"],
                    "high": m["high"],
                    "low": m["low"],
                    "aggregation": m["aggregation"],
                    "role": m["role"],
                    "both_replay_valid": md["both_replay_valid"],
                    "block_mean_strict_tpr1": float(tpr_grid[mid][b_idx].mean()),
                    "block_std_strict_tpr1": float(tpr_grid[mid][b_idx].std(ddof=0)),
                    "block_min_strict_tpr1": float(tpr_grid[mid][b_idx].min()),
                    "block_mean_upstream_tpr1": float(up_grid[mid][b_idx].mean()),
                    "block_mean_auc": float(auc_grid[mid][b_idx].mean()),
                })

            # Phase C transitions per block for robust methods vs same-budget mean (r=0)
            for h_val, r_methods in ((4, ["H4L0_median", "H4L0_mean_minus_half_sd", "H4L0_geomean"]),
                                     (8, ["H8L0_median", "H8L0_trim1", "H8L0_mean_minus_half_sd", "H8L0_geomean"])):
                base_id = f"H{h_val}L0"
                base_sc, _ = compute_method_scores(N_mat, C_mat, method_by_id[base_id], 0, gamma)
                base_op = strict_roc_operating_point_by_fp_cap(labels, base_sc, int(math.floor(0.01 * n_neg + 1e-12)))
                base_pred = (base_sc >= base_op["threshold"]) if base_op["threshold"] is not None else np.zeros(len(labels), dtype=bool)
                base_neg_top5 = set(np.argsort(base_sc[labels == 0])[::-1][:5].tolist())

                for rmid in r_methods:
                    r_sc, _ = compute_method_scores(N_mat, C_mat, method_by_id[rmid], 0, gamma)
                    r_op = strict_roc_operating_point_by_fp_cap(labels, r_sc, int(math.floor(0.01 * n_neg + 1e-12)))
                    r_pred = (r_sc >= r_op["threshold"]) if r_op["threshold"] is not None else np.zeros(len(labels), dtype=bool)
                    r_neg_top5 = set(np.argsort(r_sc[labels == 0])[::-1][:5].tolist())
                    pos_mask = labels == 1
                    tp_to_fn = int((base_pred[pos_mask] & (~r_pred[pos_mask])).sum())
                    fn_to_tp = int(((~base_pred[pos_mask]) & r_pred[pos_mask]).sum())
                    trans_rows.append({
                        "model": model,
                        "block": blk_num,
                        "base_method": base_id,
                        "robust_method": rmid,
                        "mem_score_delta_mean": float((r_sc[pos_mask] - base_sc[pos_mask]).mean()),
                        "nmem_score_delta_mean": float((r_sc[~pos_mask] - base_sc[~pos_mask]).mean()),
                        "tp_to_fn_count": tp_to_fn,
                        "fn_to_tp_count": fn_to_tp,
                        "net_tp_change": fn_to_tp - tp_to_fn,
                        "neg_top5_replaced_count": len(r_neg_top5 - base_neg_top5),
                    })

        # Budget summary table (18 methods)
        for m in matrix:
            mid = m["id"]
            flat_t = tpr_grid[mid].reshape(-1)
            flat_a = auc_grid[mid].reshape(-1)
            flat_u = up_grid[mid].reshape(-1)
            unique_rot = 1 if (m["high"] == 8 and m["low"] == 0) else 8
            budget_rows.append({
                "model": model,
                "method": mid,
                "budget": m["budget"],
                "high": m["high"],
                "low": m["low"],
                "aggregation": m["aggregation"],
                "role": m["role"],
                "n_blocks": K,
                "n_rotations_total": K * 8,
                "unique_combos_per_block": unique_rot,
                "mean_strict_tpr1": float(flat_t.mean()),
                "std_strict_tpr1": float(flat_t.std(ddof=0)),
                "median_strict_tpr1": float(np.percentile(flat_t, 50, method="linear")),
                "p10_strict_tpr1": float(np.percentile(flat_t, 10, method="linear")),
                "p90_strict_tpr1": float(np.percentile(flat_t, 90, method="linear")),
                "min_strict_tpr1": float(flat_t.min()),
                "worst10pct_mean_tpr1": worst_k_mean(flat_t, 0.1),
                "fail_rate_lt50": float((flat_t < 0.5).mean()),
                "mean_upstream_tpr1": float(flat_u.mean()),
                "mean_auc": float(flat_a.mean()),
                "std_auc": float(flat_a.std(ddof=0)),
                "geomean_total_clipped": geomean_clips.get(mid, 0),
            })

        # Phase A Gains decomposition: k = 1, 2, 4 -> assert G_N - G_C == Delta
        for k in (1, 2, 4):
            id_hk = f"H{k}L0"
            id_h2k = f"H{2*k}L0"
            id_hklk = f"H{k}L{k}"
            for metric_name, grid in (("strict_tpr1_pp", tpr_grid), ("auc", auc_grid)):
                scale = 100.0 if metric_name == "strict_tpr1_pp" else 1.0
                gn_mat = (grid[id_h2k] - grid[id_hk]) * scale
                gc_mat = (grid[id_hklk] - grid[id_hk]) * scale
                delta_mat = (grid[id_h2k] - grid[id_hklk]) * scale
                max_id_err = float(np.max(np.abs((gn_mat - gc_mat) - delta_mat)))
                if max_id_err > 1e-10:
                    raise AssertionError(f"Gains identity failed for {model} k={k}: max_err={max_id_err}")
                gains_rows.append({
                    "model": model,
                    "k": k,
                    "budget_2k": 2 * k,
                    "metric": metric_name,
                    "n_blocks": K,
                    "G_N_mean": float(gn_mat.mean()),
                    "G_C_mean": float(gc_mat.mean()),
                    "Delta_mean": float(delta_mat.mean()),
                    "identity_max_err": max_id_err,
                })

        # Phase F Paired CIs (Primary + Secondary + Robust Focus + Other Robust)
        ci_specs = [
            ("primary" if model == "sd20" else "secondary", "H2L0", "H1L1", model != "sd20", model == "sd20"),
            ("secondary", "H4L0", "H2L2", True, False),
            ("secondary", "H8L0", "H4L4", True, False),
            ("robust_focus" if model == "sd20" else "robust_explore", "H8L0_trim1", "H8L0", False, model == "sd20"),
            ("robust_explore", "H8L0_median", "H8L0", False, False),
            ("robust_explore", "H8L0_mean_minus_half_sd", "H8L0", False, False),
            ("robust_explore", "H8L0_geomean", "H8L0", False, False),
            ("robust_explore", "H4L0_median", "H4L0", False, False),
            ("robust_explore", "H4L0_mean_minus_half_sd", "H4L0", False, False),
            ("robust_explore", "H4L0_geomean", "H4L0", False, False),
        ]

        for role_tag, mA, mB, inc99, do_crossed in ci_specs:
            bb = run_block_bootstrap(
                tpr_grid[mA], tpr_grid[mB], auc_grid[mA], auc_grid[mB],
                n_resamples=int(design["bootstrap"]["blocks"]),
                rng_seed=int(design["bootstrap"]["seed"]),
                include_99=inc99,
            )
            cb = (
                run_crossed_bootstrap(
                    labels, kept_scores[mA], kept_scores[mB],
                    n_resamples=int(design["bootstrap"]["crossed"]),
                    rng_seed=20261228,
                )
                if (do_crossed and run_crossed)
                else {"bootstrapped": False}
            )
            row = {
                "model": model,
                "role": role_tag,
                "method_A": mA,
                "method_B": mB,
                "n_blocks": K,
                "status": "complete" if K == 16 else ("partial_ci" if K >= 8 else "partial_desc_only"),
                "point_tpr_diff_pp": bb["point_tpr_diff_pp"],
                "block_tpr_ci95_lo_pp": bb.get("tpr_ci95_lo_pp", ""),
                "block_tpr_ci95_hi_pp": bb.get("tpr_ci95_hi_pp", ""),
                "block_tpr_ci99_lo_pp": bb.get("tpr_ci99_lo_pp", ""),
                "block_tpr_ci99_hi_pp": bb.get("tpr_ci99_hi_pp", ""),
                "crossed_tpr_ci95_lo_pp": cb.get("tpr_ci95_lo_pp", ""),
                "crossed_tpr_ci95_hi_pp": cb.get("tpr_ci95_hi_pp", ""),
                "point_auc_diff": bb["point_auc_diff"],
                "block_auc_ci95_lo": bb.get("auc_ci95_lo", ""),
                "block_auc_ci95_hi": bb.get("auc_ci95_hi", ""),
                "block_auc_ci99_lo": bb.get("auc_ci99_lo", ""),
                "block_auc_ci99_hi": bb.get("auc_ci99_hi", ""),
                "crossed_auc_ci95_lo": cb.get("auc_ci95_lo", ""),
                "crossed_auc_ci95_hi": cb.get("auc_ci95_hi", ""),
                "point_p10_diff_pp": bb["point_p10_diff_pp"],
                "block_p10_ci95_lo_pp": bb.get("p10_ci95_lo_pp", ""),
                "block_p10_ci95_hi_pp": bb.get("p10_ci95_hi_pp", ""),
                "point_worst10_diff_pp": bb["point_worst10_diff_pp"],
                "block_worst10_ci95_lo_pp": bb.get("worst10_ci95_lo_pp", ""),
                "block_worst10_ci95_hi_pp": bb.get("worst10_ci95_hi_pp", ""),
                "point_fail50_diff_pp": bb["point_fail50_diff_pp"],
                "block_fail50_ci95_lo_pp": bb.get("fail50_ci95_lo_pp", ""),
                "block_fail50_ci95_hi_pp": bb.get("fail50_ci95_hi_pp", ""),
                "wins": bb["wins"],
                "ties": bb["ties"],
                "losses": bb["losses"],
            }
            paired_ci_rows.append(row)

            if role_tag.startswith("robust"):
                # §8.2 criterion: P10 >= +2 pp, mean TPR >= -1 pp, AUC >= -0.002
                passes_pt = (
                    bb["point_p10_diff_pp"] >= 2.0
                    and bb["point_tpr_diff_pp"] >= -1.0
                    and bb["point_auc_diff"] >= -0.002
                )
                robust_rows.append({
                    **row,
                    "passes_point_candidate_rule": passes_pt,
                })

        # Leave-one-block-out for primary contrast (H2L0 - H1L1)
        blk_diffs = (tpr_grid["H2L0"].mean(axis=1) - tpr_grid["H1L1"].mean(axis=1)) * 100.0
        for i in range(K):
            loo_vals = np.delete(blk_diffs, i)
            loo_rows.append({
                "model": model,
                "omitted_block": block_ids[i],
                "omitted_block_diff_pp": float(blk_diffs[i]),
                "loo_mean_diff_pp": float(loo_vals.mean()) if len(loo_vals) > 0 else "",
            })

        # Phase B: 128 single-noise columns diagnostics (noise.csv, prompt_stability.csv.gz, fpr_curve.csv, tail_ids.csv.gz)
        all_N = np.concatenate([b["N"].astype(np.float64) for b in banks], axis=1)  # [N_prompts, 8*K]
        all_C = np.concatenate([b["C"].astype(np.float64) for b in banks], axis=1)
        n_cols = all_N.shape[1]
        pos_mask = labels == 1
        neg_mask = labels == 0
        neg_ids = [sample_ids[i] for i in range(len(sample_ids)) if labels[i] == 0]
        pos_ids = [sample_ids[i] for i in range(len(sample_ids)) if labels[i] == 1]

        top5_neg_sets_N: List[Set[str]] = []
        top5_neg_freq_N: Counter = Counter()
        pos_miss_freq_N = np.zeros(n_pos, dtype=np.int64)
        fp_caps = [int(round(f * n_neg)) for f in fpr_grid]

        for col_idx in range(n_cols):
            b_idx = col_idx // 8
            local_c = col_idx % 8
            blk_num = block_ids[b_idx]
            nv = all_N[:, col_idx]
            cv = all_C[:, col_idx]
            pv = nv + gamma * cv

            # Standardized 6th-highest neg & pos median
            neg_med = float(np.median(nv[neg_mask]))
            neg_iqr = float(np.percentile(nv[neg_mask], 75, method="linear") - np.percentile(nv[neg_mask], 25, method="linear"))
            neg_sorted = np.sort(nv[neg_mask])[::-1]
            n5 = float(neg_sorted[4])
            n6 = float(neg_sorted[5])
            pos_med = float(np.median(nv[pos_mask]))
            pos_p10 = float(np.percentile(nv[pos_mask], 10, method="linear"))
            neg_p99 = float(np.percentile(nv[neg_mask], 99, method="linear"))
            std_n6 = (n6 - neg_med) / neg_iqr if neg_iqr > 0 else "NA"
            std_pmed = (pos_med - neg_med) / neg_iqr if neg_iqr > 0 else "NA"

            for feat_name, vec in (("N", nv), ("C", cv), ("-C", -cv), ("N+gamma*C", pv)):
                bm = compute_binary_metrics(labels, vec, 0.01)
                noise_rows.append({
                    "model": model,
                    "col_index": col_idx,
                    "block": blk_num,
                    "local_col": local_c,
                    "feature": feat_name,
                    "auc": bm["auc"],
                    "strict_tpr1": bm["strict_tpr"],
                    "strict_actual_fpr": bm["strict_actual_fpr"],
                    "strict_tp": bm["strict_tp"],
                    "strict_fp": bm["strict_fp"],
                    "strict_threshold": "" if bm["strict_threshold"] is None else bm["strict_threshold"],
                    "pos_p10": float(np.percentile(vec[pos_mask], 10, method="linear")),
                    "pos_p50": float(np.percentile(vec[pos_mask], 50, method="linear")),
                    "neg_p50": float(np.percentile(vec[neg_mask], 50, method="linear")),
                    "neg_p99": float(np.percentile(vec[neg_mask], 99, method="linear")),
                    "std_6th_neg_N": std_n6 if feat_name == "N" else "",
                    "std_pos_med_N": std_pmed if feat_name == "N" else "",
                })

            # Top-5 negative IDs (including ties at 5th) for N
            neg_vals = nv[neg_mask]
            top5_mask = neg_vals >= n5 - 1e-15
            t5_ids = {neg_ids[i] for i in np.where(top5_mask)[0]}
            top5_neg_sets_N.append(t5_ids)
            for sid in t5_ids:
                top5_neg_freq_N[sid] += 1

            # Positive misses at strict 1% FPR on N
            op5 = strict_roc_operating_point_by_fp_cap(labels, nv, 5)
            th5 = op5["threshold"]
            if th5 is None:
                pos_miss_freq_N += 1
            else:
                pos_miss_freq_N += (nv[pos_mask] < th5).astype(np.int64)

            # FPR curve rows for N and paper combo
            for feat_name, vec in (("N", nv), ("N+gamma*C", pv)):
                ns = np.sort(vec[neg_mask])[::-1]
                v5, v6 = float(ns[4]), float(ns[5])
                near_pos = int(((vec[pos_mask] >= v6) & (vec[pos_mask] <= v5)).sum())
                for fpr_t, fcap in zip(fpr_grid, fp_caps):
                    op = strict_roc_operating_point_by_fp_cap(labels, vec, fcap)
                    fpr_curve_rows.append({
                        "model": model,
                        "col_index": col_idx,
                        "block": blk_num,
                        "feature": feat_name,
                        "target_fpr": fpr_t,
                        "fp_cap": fcap,
                        "strict_tpr": op["tpr"],
                        "actual_fpr": op["actual_fpr"],
                        "tp": op["tp"],
                        "fp": op["fp"],
                        "neg_5th_score": v5,
                        "neg_6th_score": v6,
                        "boundary_gap_5_6": v5 - v6,
                        "pos_between_5_6": near_pos,
                    })

        # Pairwise Jaccard of top-5 negative sets across 128 noise columns
        jacc_vals: List[float] = []
        for i in range(n_cols):
            si = top5_neg_sets_N[i]
            for j in range(i + 1, n_cols):
                sj = top5_neg_sets_N[j]
                jacc_vals.append(len(si & sj) / max(len(si | sj), 1))
        mean_jaccard = float(np.mean(jacc_vals)) if jacc_vals else 0.0

        for sid, cnt in top5_neg_freq_N.most_common():
            tail_id_rows.append({
                "model": model,
                "sample_id": sid,
                "top5_appearances": cnt,
                "n_cols": n_cols,
                "top5_rate": cnt / n_cols,
                "is_r1_truncated": sid in trunc_ids,
                "mean_pairwise_jaccard": mean_jaccard,
            })

        # Prompt stability across 128 noises
        p_idx_map = {pos_ids[i]: i for i in range(n_pos)}
        for i, sid in enumerate(sample_ids):
            vals = all_N[i]
            mu = float(vals.mean())
            sd = float(vals.std(ddof=0))
            med = float(np.median(vals))
            iqr = float(np.percentile(vals, 75, method="linear") - np.percentile(vals, 25, method="linear"))
            mx = float(vals.max())
            is_pos = int(labels[i]) == 1
            prompt_stab_rows.append({
                "model": model,
                "sample_id": sid,
                "split": "mem" if is_pos else "nmem",
                "n_cols": n_cols,
                "mean_N": mu,
                "pop_std_N": sd,
                "cv_N": sd / (mu + 1e-8),
                "median_N": med,
                "iqr_N": iqr,
                "max_over_median_N": mx / med if abs(med) > 1e-12 else "NA",
                "miss_rate_strict1_N": (pos_miss_freq_N[p_idx_map[sid]] / n_cols) if is_pos else "",
                "top5_neg_rate_N": (top5_neg_freq_N.get(sid, 0) / n_cols) if not is_pos else "",
                "is_r1_truncated": sid in trunc_ids,
            })

        summary_meta[model] = {
            "n_blocks": K,
            "n_cols": n_cols,
            "n_both_replay_valid_blocks": sum(1 for _, m, _ in metas if m["both_replay_valid"]),
            "mean_top5_neg_jaccard": mean_jaccard,
            "unique_top5_neg_ids": len(top5_neg_freq_N),
            "h1l1_lt50_cols": int(sum(1 for r in noise_rows if r["model"] == model and r["feature"] == "N+gamma*C" and r["strict_tpr1"] < 0.5)),
        }

    # Write all CSVs / CSV.GZs
    if per_rot_rows:
        _write_csv_gz(tables_dir / "per_rotation.csv.gz", list(per_rot_rows[0].keys()), per_rot_rows)
    if per_blk_rows:
        _write_csv(tables_dir / "per_block.csv", list(per_blk_rows[0].keys()), per_blk_rows)
    if budget_rows:
        _write_csv(tables_dir / "budget.csv", list(budget_rows[0].keys()), budget_rows)
    if gains_rows:
        _write_csv(tables_dir / "gains.csv", list(gains_rows[0].keys()), gains_rows)
    if paired_ci_rows:
        _write_csv(tables_dir / "paired_ci.csv", list(paired_ci_rows[0].keys()), paired_ci_rows)
    if loo_rows:
        _write_csv(tables_dir / "leave_one_out.csv", list(loo_rows[0].keys()), loo_rows)
    if noise_rows:
        _write_csv(tables_dir / "noise.csv", list(noise_rows[0].keys()), noise_rows)
    if prompt_stab_rows:
        _write_csv_gz(tables_dir / "prompt_stability.csv.gz", list(prompt_stab_rows[0].keys()), prompt_stab_rows)
    if fpr_curve_rows:
        _write_csv(tables_dir / "fpr_curve.csv", list(fpr_curve_rows[0].keys()), fpr_curve_rows)
    if tail_id_rows:
        _write_csv_gz(tables_dir / "tail_ids.csv.gz", list(tail_id_rows[0].keys()), tail_id_rows)
    if robust_rows:
        _write_csv(tables_dir / "robust.csv", list(robust_rows[0].keys()), robust_rows)
    if trans_rows:
        _write_csv(tables_dir / "transitions.csv", list(trans_rows[0].keys()), trans_rows)

    atomic_write_json(root_dir / "reports" / "analysis_summary.json", summary_meta)
    return summary_meta
