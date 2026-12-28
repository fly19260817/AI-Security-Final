"""CPU Explanatory & Mechanism Analyses for Night03: Phases B, C (C1/C2/C3), D (D0-D3), and E1."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

from experiments.night02.bank import load_block_bank
from experiments.night02.metrics import P_PERM, compute_method_scores, rotation_indices
from experiments.night03.common import (
    GAMMA_BY_MODEL,
    R2_DEFAULT_DIR,
    atomic_write_csv,
    atomic_write_json,
    derive_rng,
    strict_load_json,
    utc_now_iso,
)
from experiments.night03.metrics import (
    calibrate_conservative_quantile_threshold,
    compute_binary_summary,
    compute_tail_stats,
    crossed_block_prompt_bootstrap,
    evaluate_fixed_threshold,
    paired_block_bootstrap,
)


def _load_all_r2_banks(r2_dir: Path, model: str) -> List[Dict[str, np.ndarray]]:
    return [load_block_bank(r2_dir / "banks" / f"{model}_b{b:02d}.npz") for b in range(16)]


# ============================================================================
# PHASE B: Shared Prompt Control Across Models (R2 + A)
# ============================================================================

def run_phase_b(root_dir: Path, r2_dir: Path = R2_DEFAULT_DIR) -> Dict[str, Any]:
    """Run Phase B: shared-prompt cross-model control on R2 and Phase A."""
    split_m = strict_load_json(root_dir / "split_manifest.json")
    tables_dir = root_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    shared_sd14_mem = np.array(split_m["shared_mem_indices"]["sd14_class_rows"], dtype=np.int64)
    shared_sd20_mem = np.array(split_m["shared_mem_indices"]["sd20_class_rows"], dtype=np.int64)
    uniq_sd14_mem = np.array(split_m["unique_mem_indices"]["sd14_class_rows"], dtype=np.int64)
    uniq_sd20_mem = np.array(split_m["unique_mem_indices"]["sd20_class_rows"], dtype=np.int64)

    # Read truncation flags from b_shared_prompt_mapping.csv
    import csv
    shared_nontrunc_mem_mask = []
    shared_nontrunc_nmem_mask = []
    shared_mem_anon_ids = []
    with open(tables_dir / "b_shared_prompt_mapping.csv", "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            any_tr = (row["sd14_truncated"] == "True") or (row["sd20_truncated"] == "True")
            if row["split"] == "mem":
                shared_nontrunc_mem_mask.append(not any_tr)
                shared_mem_anon_ids.append(row["anon_id"])
            else:
                shared_nontrunc_nmem_mask.append(not any_tr)
    shared_nontrunc_mem_mask = np.array(shared_nontrunc_mem_mask, dtype=bool)
    shared_nontrunc_nmem_mask = np.array(shared_nontrunc_nmem_mask, dtype=bool)

    r2_strat_rows: List[Dict[str, Any]] = []
    mean_c_centered_mem: Dict[str, np.ndarray] = {}

    for model, sh_mem, uq_mem in (("sd14", shared_sd14_mem, uniq_sd14_mem), ("sd20", shared_sd20_mem, uniq_sd20_mem)):
        banks = _load_all_r2_banks(r2_dir, model)
        gamma = GAMMA_BY_MODEL[model]
        n_mem_full = int((banks[0]["labels"] == 1).sum())
        n_nmem_full = int((banks[0]["labels"] == 0).sum())
        nmem_rows = np.arange(n_mem_full, n_mem_full + n_nmem_full, dtype=np.int64)

        # Concatenate all 128 cols: [P, 128]
        N_all = np.concatenate([bk["N"] for bk in banks], axis=1).astype(np.float64)
        C_all = np.concatenate([bk["C"] for bk in banks], axis=1).astype(np.float64)

        # Per-prompt mean C across 128 cols, centered by model nmem median C
        c_prompt_mean = C_all.mean(axis=1)
        nmem_c_med = float(np.median(c_prompt_mean[nmem_rows]))
        mean_c_centered_mem[model] = c_prompt_mean[sh_mem] - nmem_c_med

        subsets = [
            ("full", np.arange(n_mem_full, dtype=np.int64), nmem_rows),
            ("shared_172_500", sh_mem, nmem_rows),
            ("unique_mem_500", uq_mem, nmem_rows),
            ("shared_no_trunc", sh_mem[shared_nontrunc_mem_mask], nmem_rows[shared_nontrunc_nmem_mask]),
        ]

        for sub_name, m_idx, nm_idx in subsets:
            idx = np.concatenate([m_idx, nm_idx])
            y_sub = np.concatenate([np.ones(len(m_idx), dtype=np.int64), np.zeros(len(nm_idx), dtype=np.int64)])
            for feat_name, mat in (
                ("C", C_all),
                ("-C", -C_all),
                ("N", N_all),
                ("H1L1", N_all + gamma * C_all),
            ):
                aucs, tprs = [], []
                for col in range(128):
                    bm = compute_binary_summary(y_sub, mat[idx, col], target_fpr=0.01)
                    aucs.append(bm["auc"])
                    tprs.append(bm["strict_tpr"])
                pos_vals = mat[m_idx, :].ravel()
                neg_vals = mat[nm_idx, :].ravel()
                r2_strat_rows.append({
                    "model": model,
                    "subset": sub_name,
                    "n_pos": int(len(m_idx)),
                    "n_neg": int(len(nm_idx)),
                    "feature": feat_name,
                    "mean_auc": round(float(np.mean(aucs)), 6),
                    "std_auc": round(float(np.std(aucs)), 6),
                    "mean_strict_tpr1": round(float(np.mean(tprs)), 6),
                    "std_strict_tpr1": round(float(np.std(tprs)), 6),
                    "pos_q50": round(float(np.median(pos_vals)), 5),
                    "neg_q50": round(float(np.median(neg_vals)), 5),
                    "neg_q99": round(float(np.percentile(neg_vals, 99)), 5),
                })

    atomic_write_csv(
        tables_dir / "b_r2_stratified.csv",
        ["model", "subset", "n_pos", "n_neg", "feature", "mean_auc", "std_auc", "mean_strict_tpr1", "std_strict_tpr1", "pos_q50", "neg_q50", "neg_q99"],
        r2_strat_rows,
    )

    # Cross-model shared prompt cosine direction scatter & sign-flip
    c14 = mean_c_centered_mem["sd14"]
    c20 = mean_c_centered_mem["sd20"]
    rho, pval = spearmanr(c14, c20)
    sign_flip_mask = (c14 * c20) < 0.0
    pos_sd14_neg_sd20 = (c14 > 0.0) & (c20 < 0.0)

    scatter_rows = []
    for k in range(len(shared_mem_anon_ids)):
        scatter_rows.append({
            "anon_id": shared_mem_anon_ids[k],
            "sd14_centered_mean_C": round(float(c14[k]), 6),
            "sd20_centered_mean_C": round(float(c20[k]), 6),
            "opposite_sign": bool(sign_flip_mask[k]),
            "sd14_pos_sd20_neg": bool(pos_sd14_neg_sd20[k]),
        })
    atomic_write_csv(
        tables_dir / "b_shared_cosine_scatter.csv",
        ["anon_id", "sd14_centered_mean_C", "sd20_centered_mean_C", "opposite_sign", "sd14_pos_sd20_neg"],
        scatter_rows,
    )

    # Phase A shared-subset recomputation (H3L1 - H2L2 on full vs shared_172_500 vs unique_mem)
    a_runs_dir = root_dir / "runs" / "A"
    a_sub_rows: List[Dict[str, Any]] = []
    for model, sh_mem, uq_mem in (("sd20", shared_sd20_mem, uniq_sd20_mem), ("sd14", shared_sd14_mem, uniq_sd14_mem)):
        blks_h3, blks_h2 = [], []
        labels_full = None
        for b in range(16):
            npzp = a_runs_dir / f"A_{model}_b{b:02d}.npz"
            if not npzp.exists():
                continue
            d = np.load(npzp, allow_pickle=False)
            labels_full = d["labels"]
            blks_h3.append(d["score_h3l1"])
            blks_h2.append(d["score_h2l2"])
        if not blks_h3 or labels_full is None:
            continue
        S3 = np.stack(blks_h3, axis=0)
        S2 = np.stack(blks_h2, axis=0)
        n_mem_full = int((labels_full == 1).sum())
        nmem_rows = np.arange(n_mem_full, labels_full.size, dtype=np.int64)

        for sub_name, m_idx in (("full", np.arange(n_mem_full)), ("shared_172_500", sh_mem), ("unique_mem_500", uq_mem)):
            idx = np.concatenate([m_idx, nmem_rows])
            y_sub = np.concatenate([np.ones(len(m_idx), dtype=np.int64), np.zeros(len(nmem_rows), dtype=np.int64)])
            t3 = [compute_binary_summary(y_sub, S3[i, idx], 0.01)["strict_tpr"] for i in range(S3.shape[0])]
            t2 = [compute_binary_summary(y_sub, S2[i, idx], 0.01)["strict_tpr"] for i in range(S2.shape[0])]
            a3 = [compute_binary_summary(y_sub, S3[i, idx], 0.01)["auc"] for i in range(S3.shape[0])]
            a2 = [compute_binary_summary(y_sub, S2[i, idx], 0.01)["auc"] for i in range(S2.shape[0])]
            bb = paired_block_bootstrap(t3, t2, f"B_A_{model}_{sub_name}_blk", n_boot=10000, scale=100.0) if len(t3) >= 4 else None
            cb = crossed_block_prompt_bootstrap(y_sub, S3[:, idx], S2[:, idx], f"B_A_{model}_{sub_name}_crs", 0.01, 2000, 100.0) if len(t3) >= 4 else None
            a_sub_rows.append({
                "model": model,
                "subset": sub_name,
                "n_blocks": len(t3),
                "n_pos": len(m_idx),
                "n_neg": len(nmem_rows),
                "h2l2_mean_tpr1": round(float(np.mean(t2)), 6),
                "h3l1_mean_tpr1": round(float(np.mean(t3)), 6),
                "delta_tpr1_pp": round(float((np.mean(t3) - np.mean(t2)) * 100.0), 4),
                "ci95_lo_pp": round(bb["ci95_lo"], 4) if bb else "",
                "ci95_hi_pp": round(bb["ci95_hi"], 4) if bb else "",
                "crossed_ci95_lo_pp": round(cb["ci95_lo"], 4) if cb else "",
                "crossed_ci95_hi_pp": round(cb["ci95_hi"], 4) if cb else "",
                "delta_auc": round(float(np.mean(a3) - np.mean(a2)), 6),
            })

    if a_sub_rows:
        atomic_write_csv(
            tables_dir / "b_phase_a_subsets.csv",
            ["model", "subset", "n_blocks", "n_pos", "n_neg", "h2l2_mean_tpr1", "h3l1_mean_tpr1", "delta_tpr1_pp", "ci95_lo_pp", "ci95_hi_pp", "crossed_ci95_lo_pp", "crossed_ci95_hi_pp", "delta_auc"],
            a_sub_rows,
        )

    b_summary = {
        "utc": utc_now_iso(),
        "shared_mem_count": int(len(c14)),
        "spearman_rho": round(float(rho), 6),
        "spearman_pval": float(pval),
        "opposite_sign_rate": round(float(sign_flip_mask.mean()), 6),
        "sd14_pos_sd20_neg_rate": round(float(pos_sd14_neg_sd20.mean()), 6),
        "a_subset_rows": a_sub_rows,
    }
    atomic_write_json(root_dir / "provenance" / "b_summary.json", b_summary)
    return b_summary


# ============================================================================
# PHASE C: Mechanism — Variance/Covariance (C1), Shared vs Indep (C2), Marginals (C3)
# ============================================================================

def _identify_hard_negatives(banks_train: Sequence[Dict[str, np.ndarray]], gamma: float, top_frac: float = 0.10) -> np.ndarray:
    """Identify top 10% hard negative indices using ONLY training blocks (frequency of entering top-5 H1L1)."""
    labels = banks_train[0]["labels"]
    n_mem = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    sids = [str(x) for x in banks_train[0]["sample_ids"][n_mem:]]
    counts = np.zeros(n_neg, dtype=np.int64)
    for bk in banks_train:
        h1l1_neg = bk["N"][n_mem:, :].astype(np.float64) + gamma * bk["C"][n_mem:, :].astype(np.float64)
        for c in range(8):
            top5 = np.argsort(h1l1_neg[:, c])[-5:]
            counts[top5] += 1
    k_hard = max(1, int(round(top_frac * n_neg)))
    # Sort descending by count, tie-break by sample_id ascending
    order = sorted(range(n_neg), key=lambda i: (-int(counts[i]), sids[i]))
    hard_mask = np.zeros(n_neg, dtype=bool)
    hard_mask[order[:k_hard]] = True
    return hard_mask


def run_phase_c(root_dir: Path, r2_dir: Path = R2_DEFAULT_DIR) -> Dict[str, Any]:
    """Run Phase C1 (variance/covariance), C2 (shared vs indep noise), and C3 (marginal gains & transitions)."""
    tables_dir = root_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    c1_class_rows: List[Dict[str, Any]] = []
    c1_var_pred_rows: List[Dict[str, Any]] = []
    c2_rows: List[Dict[str, Any]] = []
    c3_marginal_rows: List[Dict[str, Any]] = []
    c3_trans_rows: List[Dict[str, Any]] = []
    c3_varsel_rows: List[Dict[str, Any]] = []

    for model in ("sd20", "sd14"):
        banks = _load_all_r2_banks(r2_dir, model)
        gamma = GAMMA_BY_MODEL[model]
        labels = banks[0]["labels"]
        n_mem = int((labels == 1).sum())
        n_neg = int((labels == 0).sum())

        # --- C1: Cross-half variance/covariance estimation & prediction ---
        for split_name, train_idx, test_idx in (
            ("train_0_7_eval_8_15", list(range(0, 8)), list(range(8, 16))),
            ("train_8_15_eval_0_7", list(range(8, 16)), list(range(0, 8))),
        ):
            tr_banks = [banks[i] for i in train_idx]
            te_banks = [banks[i] for i in test_idx]
            hard_neg_mask = _identify_hard_negatives(tr_banks, gamma, top_frac=0.10)

            N_tr = np.concatenate([bk["N"] for bk in tr_banks], axis=1).astype(np.float64)  # [P, 64]
            C_tr = np.concatenate([bk["C"] for bk in tr_banks], axis=1).astype(np.float64)  # [P, 64]

            vN = np.var(N_tr, axis=1, ddof=1)
            vC = np.var(C_tr, axis=1, ddof=1)
            N_tr_c = N_tr - N_tr.mean(axis=1, keepdims=True)
            C_tr_c = C_tr - C_tr.mean(axis=1, keepdims=True)
            q_cov = np.sum(N_tr_c * C_tr_c, axis=1) / (N_tr.shape[1] - 1)
            denom = np.sqrt(np.maximum(vN * vC, 1e-18))
            r_corr = q_cov / denom

            class_masks = {
                "mem": np.arange(n_mem),
                "normal_nmem": n_mem + np.where(~hard_neg_mask)[0],
                "hard_nmem": n_mem + np.where(hard_neg_mask)[0],
            }

            if split_name == "train_0_7_eval_8_15":
                # Also compute full 128-col summary for descriptive table (still using train_0_7 hard-neg mask)
                N_128 = np.concatenate([bk["N"] for bk in banks], axis=1).astype(np.float64)
                C_128 = np.concatenate([bk["C"] for bk in banks], axis=1).astype(np.float64)
                vN_128 = np.var(N_128, axis=1, ddof=1)
                vC_128 = np.var(C_128, axis=1, ddof=1)
                q_128 = np.sum((N_128 - N_128.mean(axis=1, keepdims=True)) * (C_128 - C_128.mean(axis=1, keepdims=True)), axis=1) / 127.0
                r_128 = q_128 / np.sqrt(np.maximum(vN_128 * vC_128, 1e-18))
                for cname, idx in class_masks.items():
                    c1_class_rows.append({
                        "model": model,
                        "prompt_class": cname,
                        "n_prompts": int(len(idx)),
                        "mean_vN": round(float(vN_128[idx].mean()), 6),
                        "mean_gamma2_vC": round(float((gamma ** 2) * vC_128[idx].mean()), 6),
                        "mean_vC": round(float(vC_128[idx].mean()), 6),
                        "mean_q_cov": round(float(q_128[idx].mean()), 6),
                        "mean_2gamma_q": round(float(2.0 * gamma * q_128[idx].mean()), 6),
                        "mean_corr_r": round(float(r_128[idx].mean()), 6),
                        "median_corr_r": round(float(np.median(r_128[idx])), 6),
                    })

            # Variance formula prediction vs observed on test half (raw scores per rotation r=0..7 across 8 test blocks)
            configs = [
                ("H1L1_shared", 1, 1, 1),
                ("H1L1_indep", 1, 1, 0),
                ("H2L0", 2, 0, 0),
                ("H2L2_shared", 2, 2, 2),
                ("H2L2_indep", 2, 2, 0),
                ("H3L1_shared", 3, 1, 1),
                ("H3L1_indep", 3, 1, 0),
                ("H4L0", 4, 0, 0),
                ("H4L4_shared", 4, 4, 4),
                ("H4L4_indep", 4, 4, 0),
                ("H7L1_shared", 7, 1, 1),
                ("H7L1_indep", 7, 1, 0),
            ]
            for cfg_name, h, l, s in configs:
                if l == 0:
                    pred_v = vN / h
                else:
                    pred_v = (vN / h) + (gamma ** 2) * (vC / l) + (2.0 * gamma * s * q_cov) / (h * l)

                # Observed variance across 8 independent test blocks for each fixed rotation r=0..7, then averaged over r
                obs_v_per_r = np.zeros((8, len(labels)), dtype=np.float64)
                for r in range(8):
                    rot = P_PERM[r:] + P_PERM[:r]
                    ih = rot[:h]
                    il = rot[:l] if s == l else rot[h:h + l]
                    sc_blk = np.empty((len(te_banks), len(labels)), dtype=np.float64)
                    for bi, bk in enumerate(te_banks):
                        nv = bk["N"][:, ih].astype(np.float64).mean(axis=1)
                        if l > 0:
                            cv = bk["C"][:, il].astype(np.float64).mean(axis=1)
                            sc_blk[bi] = nv + gamma * cv
                        else:
                            sc_blk[bi] = nv
                    obs_v_per_r[r] = np.var(sc_blk, axis=0, ddof=1)
                obs_v = obs_v_per_r.mean(axis=0)

                for cname, idx in class_masks.items():
                    pm = float(pred_v[idx].mean())
                    om = float(obs_v[idx].mean())
                    c1_var_pred_rows.append({
                        "model": model,
                        "split": split_name,
                        "config": cfg_name,
                        "h": h,
                        "l": l,
                        "s_shared": s,
                        "prompt_class": cname,
                        "pred_var_mean": round(pm, 6),
                        "obs_var_mean": round(om, 6),
                        "abs_bias": round(abs(pm - om), 6),
                        "rel_bias_pct": round((pm - om) / max(om, 1e-12) * 100.0, 2),
                    })

        # --- C2: Shared vs Independent Noise Exact Enumeration within each R2 8-col block ---
        # For each config (h, l), enumerate ALL C(8, h) high-col sets (or balanced subset for large pairs)
        # Paired on exact same I_h!
        c2_specs = [
            ("H1L1", 1, 1, [1, 0]),
            ("H3L1", 3, 1, [1, 0]),
            ("H2L2", 2, 2, [2, 1, 0]),
            ("H7L1", 7, 1, [1, 0]),
            ("H4L4", 4, 4, [4, 2, 0]),
        ]
        for mid, h, l, s_list in c2_specs:
            # Precompute exact balanced pairs (I_h, I_l) per overlap s
            all_ih = list(itertools.combinations(range(8), h))
            for s in s_list:
                blk_tprs_s, blk_tprs_0 = [], []
                blk_aucs_s, blk_aucs_0 = [], []
                if s == 0:
                    continue  # We compare s>0 vs s=0 paired on same I_h
                for bk in banks:
                    N = bk["N"].astype(np.float64)
                    C = bk["C"].astype(np.float64)
                    # For each I_h, average over valid I_l with overlap s and overlap 0
                    tprs_h_s, tprs_h_0 = [], []
                    aucs_h_s, aucs_h_0 = [], []
                    for ih in all_ih:
                        ih_set = set(ih)
                        comp = [c for c in range(8) if c not in ih_set]
                        n_bar = N[:, ih].mean(axis=1)

                        # All valid I_l with overlap s
                        il_s_list = [
                            a + b
                            for a in itertools.combinations(ih, s)
                            for b in itertools.combinations(comp, l - s)
                        ]
                        # All valid I_l with overlap 0
                        il_0_list = list(itertools.combinations(comp, l))

                        # Cap huge inner loops deterministically if > 20 (only H2L2 s=0 has C(6,2)=15 <= 20, H4L4 s=2 has 36)
                        if len(il_s_list) > 20:
                            step = max(1, len(il_s_list) // 12)
                            il_s_list = il_s_list[::step][:12]
                        if len(il_0_list) > 20:
                            step = max(1, len(il_0_list) // 12)
                            il_0_list = il_0_list[::step][:12]

                        ts_in, as_in = [], []
                        for il in il_s_list:
                            bm = compute_binary_summary(labels, n_bar + gamma * C[:, il].mean(axis=1), 0.01)
                            ts_in.append(bm["strict_tpr"])
                            as_in.append(bm["auc"])
                        t0_in, a0_in = [], []
                        for il in il_0_list:
                            bm = compute_binary_summary(labels, n_bar + gamma * C[:, il].mean(axis=1), 0.01)
                            t0_in.append(bm["strict_tpr"])
                            a0_in.append(bm["auc"])

                        tprs_h_s.append(float(np.mean(ts_in)))
                        aucs_h_s.append(float(np.mean(as_in)))
                        tprs_h_0.append(float(np.mean(t0_in)))
                        aucs_h_0.append(float(np.mean(a0_in)))

                    blk_tprs_s.append(float(np.mean(tprs_h_s)))
                    blk_aucs_s.append(float(np.mean(aucs_h_s)))
                    blk_tprs_0.append(float(np.mean(tprs_h_0)))
                    blk_aucs_0.append(float(np.mean(aucs_h_0)))

                bb = paired_block_bootstrap(blk_tprs_s, blk_tprs_0, f"C2_{model}_{mid}_s{s}_vs_s0", n_boot=10000, scale=100.0)
                c2_rows.append({
                    "model": model,
                    "method": mid,
                    "h": h,
                    "l": l,
                    "s_shared": s,
                    "enumeration": "exact" if (mid != "H4L4" or s != 2) else "balanced_subsample_12",
                    "shared_mean_tpr1": round(float(np.mean(blk_tprs_s)), 6),
                    "indep_mean_tpr1": round(float(np.mean(blk_tprs_0)), 6),
                    "delta_shared_minus_indep_pp": round(bb["point_diff"], 4),
                    "ci95_lo_pp": round(bb["ci95_lo"], 4),
                    "ci95_hi_pp": round(bb["ci95_hi"], 4),
                    "shared_mean_auc": round(float(np.mean(blk_aucs_s)), 6),
                    "indep_mean_auc": round(float(np.mean(blk_aucs_0)), 6),
                    "delta_auc": round(float(np.mean(blk_aucs_s) - np.mean(blk_aucs_0)), 6),
                    "wins_ties_losses": f"{bb['wins']}/{bb['ties']}/{bb['losses']}",
                })

        # --- C3: Marginal Gains & Error Transitions ---
        # Series 1: fixed h=4, vary l in {0, 1, 2, 4}
        # Series 2: fixed l=1, vary h in {1, 2, 3, 4, 7}
        for series_name, hl_pairs in (
            ("fixed_h4_vary_l", [(4, 0), (4, 1), (4, 2), (4, 4)]),
            ("fixed_l1_vary_h", [(1, 1), (2, 1), (3, 1), (4, 1), (7, 1)]),
        ):
            for h, l in hl_pairs:
                m_spec = {"id": f"H{h}L{l}", "high": h, "low": l, "aggregation": "mean"}
                blk_tprs, blk_aucs = [], []
                for bk in banks:
                    rt, ra = [], []
                    for r in range(8):
                        sc, _ = compute_method_scores(bk["N"], bk["C"], m_spec, r, gamma)
                        bm = compute_binary_summary(labels, sc, 0.01)
                        rt.append(bm["strict_tpr"])
                        ra.append(bm["auc"])
                    blk_tprs.append(float(np.mean(rt)))
                    blk_aucs.append(float(np.mean(ra)))
                ts = compute_tail_stats(blk_tprs)
                c3_marginal_rows.append({
                    "model": model,
                    "series": series_name,
                    "method": f"H{h}L{l}",
                    "h": h,
                    "l": l,
                    "budget": h + l,
                    "mean_tpr1": round(ts["mean"], 6),
                    "p10_tpr1": round(ts["p10"], 6),
                    "mean_auc": round(float(np.mean(blk_aucs)), 6),
                })

        # Error transitions: H2L2 -> H3L1 across 16 blocks x 8 rotations
        fn_to_tp, tp_to_fn, th_shifts, top5_jaccards, margin_gains = [], [], [], [], []
        m_h3 = {"id": "H3L1", "high": 3, "low": 1, "aggregation": "mean"}
        m_h2 = {"id": "H2L2", "high": 2, "low": 2, "aggregation": "mean"}
        for bk in banks:
            for r in range(8):
                s3, _ = compute_method_scores(bk["N"], bk["C"], m_h3, r, gamma)
                s2, _ = compute_method_scores(bk["N"], bk["C"], m_h2, r, gamma)
                bm3 = compute_binary_summary(labels, s3, 0.01)
                bm2 = compute_binary_summary(labels, s2, 0.01)
                p3 = (s3 >= bm3["threshold"]) if bm3["threshold"] is not None else np.zeros(len(labels), dtype=bool)
                p2 = (s2 >= bm2["threshold"]) if bm2["threshold"] is not None else np.zeros(len(labels), dtype=bool)
                pos = (labels == 1)
                fn_to_tp.append(int(np.sum((~p2) & p3 & pos)))
                tp_to_fn.append(int(np.sum(p2 & (~p3) & pos)))
                if bm3["threshold"] is not None and bm2["threshold"] is not None:
                    th_shifts.append(float(bm3["threshold"] - bm2["threshold"]))
                neg = (labels == 0)
                t5_3 = set(np.argsort(s3[neg])[-5:].tolist())
                t5_2 = set(np.argsort(s2[neg])[-5:].tolist())
                top5_jaccards.append(len(t5_3 & t5_2) / max(1, len(t5_3 | t5_2)))
                # Signed margin of positive samples relative to 6th highest negative
                neg6_3 = float(np.sort(s3[neg])[-6])
                neg6_2 = float(np.sort(s2[neg])[-6])
                margin_gains.append(float(np.mean((s3[pos] - neg6_3) - (s2[pos] - neg6_2))))

        c3_trans_rows.append({
            "model": model,
            "transition": "H2L2 -> H3L1",
            "mean_fn_to_tp": round(float(np.mean(fn_to_tp)), 3),
            "mean_tp_to_fn": round(float(np.mean(tp_to_fn)), 3),
            "net_tp_gain": round(float(np.mean(fn_to_tp) - np.mean(tp_to_fn)), 3),
            "mean_threshold_shift": round(float(np.mean(th_shifts)), 6),
            "mean_top5_neg_jaccard": round(float(np.mean(top5_jaccards)), 4),
            "mean_pos_margin_gain_vs_6th_neg": round(float(np.mean(margin_gains)), 6),
        })

        # Variance-based budget selection test (locked on blocks 0..7, tested on blocks 8..15)
        # Compare B=4 options with l>0: H3L1 vs H2L2 vs H1L3 (same target score M = E[N] + gamma*E[C]!)
        tr_banks = banks[:8]
        te_banks = banks[8:]
        N_tr = np.concatenate([bk["N"] for bk in tr_banks], axis=1).astype(np.float64)
        C_tr = np.concatenate([bk["C"] for bk in tr_banks], axis=1).astype(np.float64)
        vN = np.var(N_tr, axis=1, ddof=1)
        vC = np.var(C_tr, axis=1, ddof=1)
        q_cov = np.sum((N_tr - N_tr.mean(axis=1, keepdims=True)) * (C_tr - C_tr.mean(axis=1, keepdims=True)), axis=1) / 63.0

        b4_opts = [("H3L1", 3, 1, 1), ("H2L2", 2, 2, 2), ("H1L3", 1, 3, 1)]
        pred_vars = {}
        for name, h, l, s in b4_opts:
            pv = (vN / h) + (gamma ** 2) * (vC / l) + (2.0 * gamma * s * q_cov) / (h * l)
            pred_vars[name] = float(pv.mean())
        var_winner = min(pred_vars, key=lambda k: pred_vars[k])

        obs_tprs_te = {}
        for name, h, l, _ in b4_opts:
            tlist = []
            for bk in te_banks:
                for r in range(8):
                    rot = P_PERM[r:] + P_PERM[:r]
                    sc = bk["N"][:, rot[:h]].astype(np.float64).mean(axis=1) + gamma * bk["C"][:, rot[:l]].astype(np.float64).mean(axis=1)
                    tlist.append(compute_binary_summary(labels, sc, 0.01)["strict_tpr"])
            obs_tprs_te[name] = float(np.mean(tlist))
        tpr_winner = max(obs_tprs_te, key=lambda k: obs_tprs_te[k])
        c3_varsel_rows.append({
            "model": model,
            "candidates_same_target": "H3L1,H2L2,H1L3",
            "pred_var_H3L1": round(pred_vars["H3L1"], 6),
            "pred_var_H2L2": round(pred_vars["H2L2"], 6),
            "pred_var_H1L3": round(pred_vars["H1L3"], 6),
            "min_var_choice": var_winner,
            "obs_te_tpr_H3L1": round(obs_tprs_te["H3L1"], 6),
            "obs_te_tpr_H2L2": round(obs_tprs_te["H2L2"], 6),
            "obs_te_tpr_H1L3": round(obs_tprs_te["H1L3"], 6),
            "best_tpr_choice": tpr_winner,
            "agreed": bool(var_winner == tpr_winner),
            "tpr_regret_pp": round((obs_tprs_te[tpr_winner] - obs_tprs_te[var_winner]) * 100.0, 4),
        })

    atomic_write_csv(
        tables_dir / "c1_prompt_variance_summary.csv",
        ["model", "prompt_class", "n_prompts", "mean_vN", "mean_gamma2_vC", "mean_vC", "mean_q_cov", "mean_2gamma_q", "mean_corr_r", "median_corr_r"],
        c1_class_rows,
    )
    atomic_write_csv(
        tables_dir / "c1_variance_prediction.csv",
        ["model", "split", "config", "h", "l", "s_shared", "prompt_class", "pred_var_mean", "obs_var_mean", "abs_bias", "rel_bias_pct"],
        c1_var_pred_rows,
    )
    atomic_write_csv(
        tables_dir / "c2_shared_vs_indep.csv",
        ["model", "method", "h", "l", "s_shared", "enumeration", "shared_mean_tpr1", "indep_mean_tpr1", "delta_shared_minus_indep_pp", "ci95_lo_pp", "ci95_hi_pp", "shared_mean_auc", "indep_mean_auc", "delta_auc", "wins_ties_losses"],
        c2_rows,
    )
    atomic_write_csv(
        tables_dir / "c3_marginal_gains.csv",
        ["model", "series", "method", "h", "l", "budget", "mean_tpr1", "p10_tpr1", "mean_auc"],
        c3_marginal_rows,
    )
    atomic_write_csv(
        tables_dir / "c3_error_transitions.csv",
        ["model", "transition", "mean_fn_to_tp", "mean_tp_to_fn", "net_tp_gain", "mean_threshold_shift", "mean_top5_neg_jaccard", "mean_pos_margin_gain_vs_6th_neg"],
        c3_trans_rows,
    )
    atomic_write_csv(
        tables_dir / "c3_variance_selection.csv",
        ["model", "candidates_same_target", "pred_var_H3L1", "pred_var_H2L2", "pred_var_H1L3", "min_var_choice", "obs_te_tpr_H3L1", "obs_te_tpr_H2L2", "obs_te_tpr_H1L3", "best_tpr_choice", "agreed", "tpr_regret_pp"],
        c3_varsel_rows,
    )
    return {"c1_classes": c1_class_rows, "c2_rows": c2_rows, "c3_varsel": c3_varsel_rows}


# ============================================================================
# PHASE D: Fixed Threshold Transfer (D0, D1, D2, D2_nonoverlap, D3)
# ============================================================================

def run_phase_d(root_dir: Path, r2_dir: Path = R2_DEFAULT_DIR) -> Dict[str, Any]:
    """Run Phase D: 5-fold fixed conservative-quantile threshold transfer on R2 and Phase A."""
    split_m = strict_load_json(root_dir / "split_manifest.json")
    tables_dir = root_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    nmem_folds = np.array(split_m["folds"]["shared_nmem"]["assignment"], dtype=np.int64)
    mem_folds_by_model = {
        "sd14": np.array(split_m["folds"]["sd14_mem"]["assignment"], dtype=np.int64),
        "sd20": np.array(split_m["folds"]["sd20_mem"]["assignment"], dtype=np.int64),
    }

    r2_methods = [
        {"id": "H1L1", "high": 1, "low": 1, "aggregation": "mean"},
        {"id": "H2L0", "high": 2, "low": 0, "aggregation": "mean"},
        {"id": "H2L2", "high": 2, "low": 2, "aggregation": "mean"},
        {"id": "H3L1", "high": 3, "low": 1, "aggregation": "mean"},
        {"id": "H4L0", "high": 4, "low": 0, "aggregation": "mean"},
    ]

    summary_rows: List[Dict[str, Any]] = []

    for model in ("sd20", "sd14"):
        banks = _load_all_r2_banks(r2_dir, model)
        gamma = GAMMA_BY_MODEL[model]
        labels = banks[0]["labels"]
        n_mem = int((labels == 1).sum())
        n_neg = int((labels == 0).sum())
        mem_folds = mem_folds_by_model[model]

        # Precompute R2 score tensor [16, 8, P] per method
        scores_r2: Dict[str, np.ndarray] = {}
        for m in r2_methods:
            arr = np.empty((16, 8, len(labels)), dtype=np.float64)
            for b in range(16):
                for r in range(8):
                    sc, _ = compute_method_scores(banks[b]["N"], banks[b]["C"], m, r, gamma)
                    arr[b, r] = sc
            scores_r2[m["id"]] = arr

        # Load Phase A scores [n_a, P] for H2L2 and H3L1 if available
        a_runs_dir = root_dir / "runs" / "A"
        scores_a: Dict[str, List[np.ndarray]] = {"H2L2": [], "H3L1": []}
        for b in range(16):
            npzp = a_runs_dir / f"A_{model}_b{b:02d}.npz"
            if npzp.exists():
                d = np.load(npzp, allow_pickle=False)
                scores_a["H2L2"].append(d["score_h2l2"])
                scores_a["H3L1"].append(d["score_h3l1"])

        # Deterministic balanced (block in 0..7, rot in 0..7) assignment per nmem prompt for D3
        rng_d3, _ = derive_rng(f"D3_cal_assign_{model}")
        d3_blk_for_neg = np.array([i % 8 for i in range(n_neg)], dtype=np.int64)
        d3_rot_for_neg = np.array([(i // 8) % 8 for i in range(n_neg)], dtype=np.int64)
        perm_d3 = rng_d3.permutation(n_neg)
        d3_blk_for_neg = d3_blk_for_neg[perm_d3]
        d3_rot_for_neg = d3_rot_for_neg[perm_d3]

        for alpha in (0.01, 0.05):
            for m in r2_methods:
                mid = m["id"]
                S = scores_r2[mid]  # [16, 8, P]

                # --- D0: Empirical ROC reference (all 16 blocks, r=0..7) ---
                d0_tprs, d0_fprs = [], []
                for b in range(16):
                    for r in range(8):
                        bm = compute_binary_summary(labels, S[b, r], target_fpr=alpha)
                        d0_tprs.append(bm["strict_tpr"])
                        d0_fprs.append(bm["strict_actual_fpr"])
                summary_rows.append({
                    "model": model, "source": "R2_all16", "regime": "D0_empirical_roc", "method": mid, "alpha": alpha,
                    "n_eval_blocks": 16, "mean_tpr": round(float(np.mean(d0_tprs)), 6),
                    "mean_actual_fpr": round(float(np.mean(d0_fprs)), 6),
                    "fpr_mad_from_alpha": round(float(np.mean(np.abs(np.array(d0_fprs) - alpha))), 6),
                    "pct_blocks_fpr_gt_1pct": round(float(np.mean(np.array(d0_fprs) > 0.01) * 100.0), 2),
                    "pct_blocks_fpr_gt_2pct": round(float(np.mean(np.array(d0_fprs) > 0.02) * 100.0), 2),
                    "th_mean": "", "th_std": "",
                })

                # Helper to pool 5-fold TP/FP per (block, rot)
                def _eval_regime(cal_source_fn, eval_blocks: Sequence[int], regime_name: str, src_label: str) -> None:
                    blk_tprs, blk_fprs, ths = [], [], []
                    for b in eval_blocks:
                        r_tprs, r_fprs = [], []
                        for r in range(8):
                            tot_tp = tot_fp = tot_pos = tot_neg = 0
                            for f in range(5):
                                cal_neg_mask = (nmem_folds != f)
                                tst_neg_mask = (nmem_folds == f)
                                tst_pos_mask = (mem_folds == f)
                                cal_neg_scores = cal_source_fn(b, r, cal_neg_mask)
                                cal = calibrate_conservative_quantile_threshold(cal_neg_scores, alpha=alpha)
                                if cal["threshold"] is not None:
                                    ths.append(cal["threshold"])
                                tst_scores = np.concatenate([S[b, r, :n_mem][tst_pos_mask], S[b, r, n_mem:][tst_neg_mask]])
                                tst_labels = np.concatenate([np.ones(int(tst_pos_mask.sum()), dtype=np.int64), np.zeros(int(tst_neg_mask.sum()), dtype=np.int64)])
                                ev = evaluate_fixed_threshold(tst_labels, tst_scores, cal["threshold"], cal["predict_none"])
                                tot_tp += ev["tp"]
                                tot_fp += ev["fp"]
                                tot_pos += ev["n_pos"]
                                tot_neg += ev["n_neg"]
                            r_tprs.append(tot_tp / tot_pos)
                            r_fprs.append(tot_fp / tot_neg)
                        blk_tprs.append(float(np.mean(r_tprs)))
                        blk_fprs.append(float(np.mean(r_fprs)))
                    bf = np.array(blk_fprs)
                    summary_rows.append({
                        "model": model, "source": src_label, "regime": regime_name, "method": mid, "alpha": alpha,
                        "n_eval_blocks": len(eval_blocks),
                        "mean_tpr": round(float(np.mean(blk_tprs)), 6),
                        "mean_actual_fpr": round(float(bf.mean()), 6),
                        "fpr_mad_from_alpha": round(float(np.mean(np.abs(bf - alpha))), 6),
                        "pct_blocks_fpr_gt_1pct": round(float(np.mean(bf > 0.01) * 100.0), 2),
                        "pct_blocks_fpr_gt_2pct": round(float(np.mean(bf > 0.02) * 100.0), 2),
                        "th_mean": round(float(np.mean(ths)), 6) if ths else "",
                        "th_std": round(float(np.std(ths)), 6) if ths else "",
                    })

                # D1: Same noise & rotation (prompt shift only)
                _eval_regime(lambda b, r, cm: S[b, r, n_mem:][cm], list(range(16)), "D1_same_noise_new_prompts", "R2_all16")
                # D2: Ring previous block (noise shift + prompt shift)
                _eval_regime(lambda b, r, cm: S[(b - 1) % 16, r, n_mem:][cm], list(range(16)), "D2_cross_noise_ring", "R2_all16")
                # D2 non-overlapping sensitivity check: cal=even -> test=odd, cal=odd -> test=even
                _eval_regime(lambda b, r, cm: S[b - 1 if (b % 2 == 1) else b + 1, r, n_mem:][cm], list(range(16)), "D2_cross_noise_nonoverlap", "R2_all16")

                # D3: Frozen threshold from R2 blocks 0..7 (1 balanced (b,r) per cal prompt) -> R2 blocks 8..15
                def _d3_cal(b, r, cm):
                    neg_idx = np.where(cm)[0]
                    return np.array([S[d3_blk_for_neg[i], d3_rot_for_neg[i], n_mem + i] for i in neg_idx], dtype=np.float64)

                _eval_regime(_d3_cal, list(range(8, 16)), "D3_frozen_r2dev_to_r2eval", "R2_blocks_8_15")
                # Common eval blocks 8..15 for D1/D2 direct comparison with D3
                _eval_regime(lambda b, r, cm: S[b, r, n_mem:][cm], list(range(8, 16)), "D1_on_blocks_8_15", "R2_blocks_8_15")
                _eval_regime(lambda b, r, cm: S[(b - 1) % 16, r, n_mem:][cm], list(range(8, 16)), "D2_on_blocks_8_15", "R2_blocks_8_15")

                # Phase A transfer (D1, D2, D3_from_R2dev -> A) for H2L2 and H3L1
                if mid in ("H2L2", "H3L1") and len(scores_a[mid]) > 0:
                    SA = np.stack(scores_a[mid], axis=0)  # [n_a, P]
                    n_a = SA.shape[0]
                    for reg_a, cal_a_fn in (
                        ("D1_A_same_noise", lambda b, cm: SA[b, n_mem:][cm]),
                        ("D2_A_cross_noise_ring", lambda b, cm: SA[(b - 1) % n_a, n_mem:][cm]),
                        ("D3_R2dev_to_A_native", lambda b, cm: _d3_cal(0, 0, cm)),
                    ):
                        bt, bf, ths_a = [], [], []
                        for b in range(n_a):
                            tot_tp = tot_fp = tot_pos = tot_neg = 0
                            for f in range(5):
                                cm = (nmem_folds != f)
                                tm_n = (nmem_folds == f)
                                tm_p = (mem_folds == f)
                                cal = calibrate_conservative_quantile_threshold(cal_a_fn(b, cm), alpha=alpha)
                                if cal["threshold"] is not None:
                                    ths_a.append(cal["threshold"])
                                ts = np.concatenate([SA[b, :n_mem][tm_p], SA[b, n_mem:][tm_n]])
                                tl = np.concatenate([np.ones(int(tm_p.sum()), dtype=np.int64), np.zeros(int(tm_n.sum()), dtype=np.int64)])
                                ev = evaluate_fixed_threshold(tl, ts, cal["threshold"], cal["predict_none"])
                                tot_tp += ev["tp"]
                                tot_fp += ev["fp"]
                                tot_pos += ev["n_pos"]
                                tot_neg += ev["n_neg"]
                            bt.append(tot_tp / tot_pos)
                            bf.append(tot_fp / tot_neg)
                        bf_arr = np.array(bf)
                        summary_rows.append({
                            "model": model, "source": "Phase_A_native", "regime": reg_a, "method": mid, "alpha": alpha,
                            "n_eval_blocks": n_a,
                            "mean_tpr": round(float(np.mean(bt)), 6),
                            "mean_actual_fpr": round(float(bf_arr.mean()), 6),
                            "fpr_mad_from_alpha": round(float(np.mean(np.abs(bf_arr - alpha))), 6),
                            "pct_blocks_fpr_gt_1pct": round(float(np.mean(bf_arr > 0.01) * 100.0), 2),
                            "pct_blocks_fpr_gt_2pct": round(float(np.mean(bf_arr > 0.02) * 100.0), 2),
                            "th_mean": round(float(np.mean(ths_a)), 6) if ths_a else "",
                            "th_std": round(float(np.std(ths_a)), 6) if ths_a else "",
                        })

    atomic_write_csv(
        tables_dir / "d_threshold_transfer.csv",
        ["model", "source", "regime", "method", "alpha", "n_eval_blocks", "mean_tpr", "mean_actual_fpr", "fpr_mad_from_alpha", "pct_blocks_fpr_gt_1pct", "pct_blocks_fpr_gt_2pct", "th_mean", "th_std"],
        summary_rows,
    )
    return {"n_rows": len(summary_rows)}


# ============================================================================
# PHASE E1: Per-Request Resampling Simulation vs Shared Noise (R2)
# ============================================================================

def run_phase_e1(root_dir: Path, r2_dir: Path = R2_DEFAULT_DIR) -> Dict[str, Any]:
    """Run Phase E1: per-request noise resampling simulation (within-block 32 repeats + 128-col MC)."""
    split_m = strict_load_json(root_dir / "split_manifest.json")
    tables_dir = root_dir / "tables"
    nmem_folds = np.array(split_m["folds"]["shared_nmem"]["assignment"], dtype=np.int64)
    mem_folds_by_model = {
        "sd14": np.array(split_m["folds"]["sd14_mem"]["assignment"], dtype=np.int64),
        "sd20": np.array(split_m["folds"]["sd20_mem"]["assignment"], dtype=np.int64),
    }

    methods = [
        {"id": "H1L1", "high": 1, "low": 1, "aggregation": "mean"},
        {"id": "H2L0", "high": 2, "low": 0, "aggregation": "mean"},
        {"id": "H2L2", "high": 2, "low": 2, "aggregation": "mean"},
        {"id": "H3L1", "high": 3, "low": 1, "aggregation": "mean"},
        {"id": "H4L0", "high": 4, "low": 0, "aggregation": "mean"},
    ]

    rows: List[Dict[str, Any]] = []
    for model in ("sd20", "sd14"):
        banks = _load_all_r2_banks(r2_dir, model)
        gamma = GAMMA_BY_MODEL[model]
        labels = banks[0]["labels"]
        n_mem = int((labels == 1).sum())
        n_prompts = len(labels)
        mem_folds = mem_folds_by_model[model]

        # Precompute per-block rotation scores [16, 8, P]
        scores_blk: Dict[str, np.ndarray] = {}
        for m in methods:
            arr = np.empty((16, 8, n_prompts), dtype=np.float64)
            for b in range(16):
                for r in range(8):
                    arr[b, r], _ = compute_method_scores(banks[b]["N"], banks[b]["C"], m, r, gamma)
            scores_blk[m["id"]] = arr

        # Full 128-col bank for MC check
        N_128 = np.concatenate([bk["N"] for bk in banks], axis=1).astype(np.float64)
        C_128 = np.concatenate([bk["C"] for bk in banks], axis=1).astype(np.float64)

        # Deterministic per-request rotation assignments shared across all methods: [16, 32, P]
        rng_wb, _ = derive_rng(f"E1_within_block_{model}")
        rot_assign = rng_wb.integers(0, 8, size=(16, 32, n_prompts))

        # Deterministic 128-col MC assignments: 64 repeats, each prompt picks 4 distinct cols from 0..127
        rng_mc, _ = derive_rng(f"E1_mc128_{model}")
        mc_cols = np.empty((64, n_prompts, 4), dtype=np.int64)
        for rep in range(64):
            for i in range(n_prompts):
                mc_cols[rep, i] = rng_mc.choice(128, size=4, replace=False)

        p_idx = np.arange(n_prompts)
        for m in methods:
            mid = m["id"]
            h, l = int(m["high"]), int(m["low"])
            S = scores_blk[mid]

            # 1. Shared-noise baseline (block average over r=0..7)
            sh_tprs, sh_aucs = [], []
            for b in range(16):
                rt, ra = [], []
                for r in range(8):
                    bm = compute_binary_summary(labels, S[b, r], 0.01)
                    rt.append(bm["strict_tpr"])
                    ra.append(bm["auc"])
                sh_tprs.append(float(np.mean(rt)))
                sh_aucs.append(float(np.mean(ra)))

            # 2. Within-block per-request resampling (16 blocks x 32 repeats)
            wb_roc_tprs, wb_roc_aucs = [], []
            wb_fix_tprs, wb_fix_fprs = [], []
            for b in range(16):
                bt_roc, ba_roc, bt_fix, bf_fix = [], [], [], []
                for rep in range(32):
                    sc = S[b, rot_assign[b, rep], p_idx]
                    bm = compute_binary_summary(labels, sc, 0.01)
                    bt_roc.append(bm["strict_tpr"])
                    ba_roc.append(bm["auc"])
                    # Held-out 5-fold fixed threshold (same per-request strategy for cal and test)
                    tp = fp = npos = nneg = 0
                    for f in range(5):
                        cal = calibrate_conservative_quantile_threshold(sc[n_mem:][nmem_folds != f], 0.01)
                        ts = np.concatenate([sc[:n_mem][mem_folds == f], sc[n_mem:][nmem_folds == f]])
                        tl = np.concatenate([np.ones(int((mem_folds == f).sum()), dtype=np.int64), np.zeros(int((nmem_folds == f).sum()), dtype=np.int64)])
                        ev = evaluate_fixed_threshold(tl, ts, cal["threshold"], cal["predict_none"])
                        tp += ev["tp"]
                        fp += ev["fp"]
                        npos += ev["n_pos"]
                        nneg += ev["n_neg"]
                    bt_fix.append(tp / npos)
                    bf_fix.append(fp / nneg)
                wb_roc_tprs.append(float(np.mean(bt_roc)))
                wb_roc_aucs.append(float(np.mean(ba_roc)))
                wb_fix_tprs.append(float(np.mean(bt_fix)))
                wb_fix_fprs.append(float(np.mean(bf_fix)))

            # 3. 128-col Monte Carlo per-request resampling (64 repeats)
            mc_roc_tprs, mc_roc_aucs, mc_fix_tprs, mc_fix_fprs = [], [], [], []
            for rep in range(64):
                cols = mc_cols[rep]  # [P, 4]
                n_vals = np.take_along_axis(N_128, cols[:, :h], axis=1).mean(axis=1)
                if l > 0:
                    c_vals = np.take_along_axis(C_128, cols[:, :l], axis=1).mean(axis=1)
                    sc = n_vals + gamma * c_vals
                else:
                    sc = n_vals
                bm = compute_binary_summary(labels, sc, 0.01)
                mc_roc_tprs.append(bm["strict_tpr"])
                mc_roc_aucs.append(bm["auc"])
                tp = fp = npos = nneg = 0
                for f in range(5):
                    cal = calibrate_conservative_quantile_threshold(sc[n_mem:][nmem_folds != f], 0.01)
                    ts = np.concatenate([sc[:n_mem][mem_folds == f], sc[n_mem:][nmem_folds == f]])
                    tl = np.concatenate([np.ones(int((mem_folds == f).sum()), dtype=np.int64), np.zeros(int((nmem_folds == f).sum()), dtype=np.int64)])
                    ev = evaluate_fixed_threshold(tl, ts, cal["threshold"], cal["predict_none"])
                    tp += ev["tp"]
                    fp += ev["fp"]
                    npos += ev["n_pos"]
                    nneg += ev["n_neg"]
                mc_fix_tprs.append(tp / npos)
                mc_fix_fprs.append(fp / nneg)

            bb_wb = paired_block_bootstrap(wb_roc_tprs, sh_tprs, f"E1_{model}_{mid}_wb_vs_sh", n_boot=10000, scale=100.0)
            rows.append({
                "model": model,
                "method": mid,
                "shared_roc_tpr1": round(float(np.mean(sh_tprs)), 6),
                "shared_roc_auc": round(float(np.mean(sh_aucs)), 6),
                "per_req_wb_roc_tpr1": round(float(np.mean(wb_roc_tprs)), 6),
                "per_req_wb_roc_auc": round(float(np.mean(wb_roc_aucs)), 6),
                "delta_wb_minus_shared_pp": round(bb_wb["point_diff"], 4),
                "delta_wb_ci95_lo_pp": round(bb_wb["ci95_lo"], 4),
                "delta_wb_ci95_hi_pp": round(bb_wb["ci95_hi"], 4),
                "per_req_wb_fixed_tpr1": round(float(np.mean(wb_fix_tprs)), 6),
                "per_req_wb_fixed_fpr": round(float(np.mean(wb_fix_fprs)), 6),
                "mc128_roc_tpr1": round(float(np.mean(mc_roc_tprs)), 6),
                "mc128_roc_std": round(float(np.std(mc_roc_tprs)), 6),
                "mc128_roc_auc": round(float(np.mean(mc_roc_aucs)), 6),
                "mc128_fixed_tpr1": round(float(np.mean(mc_fix_tprs)), 6),
                "mc128_fixed_fpr": round(float(np.mean(mc_fix_fprs)), 6),
            })

    atomic_write_csv(
        tables_dir / "e1_per_request_simulation.csv",
        ["model", "method", "shared_roc_tpr1", "shared_roc_auc", "per_req_wb_roc_tpr1", "per_req_wb_roc_auc", "delta_wb_minus_shared_pp", "delta_wb_ci95_lo_pp", "delta_wb_ci95_hi_pp", "per_req_wb_fixed_tpr1", "per_req_wb_fixed_fpr", "mc128_roc_tpr1", "mc128_roc_std", "mc128_roc_auc", "mc128_fixed_tpr1", "mc128_fixed_fpr"],
        rows,
    )
    return {"rows": rows}
