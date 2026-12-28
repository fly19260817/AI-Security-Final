"""Phase B (timestep selection, scale ablation, cross-t) & Phase C (F1/Late-C/Angle-first dev & workload) analyses."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.night02.bank import load_block_bank
from experiments.night02.metrics import compute_method_scores, rotation_indices
from experiments.night04.common import (
    CANDIDATE_TIMESTEPS,
    GAMMA_BY_MODEL,
    R2_DEFAULT_DIR,
    atomic_write_csv,
    atomic_write_json,
    strict_load_json,
    utc_now_iso,
)
from experiments.night04.metrics import (
    compute_binary_summary,
    compute_unit_tail_stats,
    paired_block_bootstrap,
)


def _eval_4col_combos(labels: np.ndarray, N4: np.ndarray, C4: np.ndarray, h: int, l: int, gamma: float, target_fpr: float) -> Tuple[float, float]:
    """Equal-weight average of strict TPR and AUC over all valid (h, l) combinations (l nested in h) on 4 cols."""
    tprs, aucs = [], []
    for ih in itertools.combinations(range(4), h):
        n_bar = N4[:, ih].astype(np.float64).mean(axis=1)
        if l == 0:
            bm = compute_binary_summary(labels, n_bar, target_fpr)
            tprs.append(bm["strict_tpr"])
            aucs.append(bm["auc"])
        else:
            for il in itertools.combinations(ih, l):
                sc = n_bar + gamma * C4[:, il].astype(np.float64).mean(axis=1)
                bm = compute_binary_summary(labels, sc, target_fpr)
                tprs.append(bm["strict_tpr"])
                aucs.append(bm["auc"])
    return float(np.mean(tprs)), float(np.mean(aucs))


def analyze_b_coarse_and_select_shortlist(root_dir: Path) -> Dict[str, Any]:
    """Analyze Phase B2 coarse scan (6 blocks, 8 timesteps, 100+250 prompts) and deterministically shortlist t."""
    runs_dir = root_dir / "runs" / "B_coarse"
    tables_dir = root_dir / "tables"
    sched_rows = {}
    import csv
    with open(tables_dir / "b1_ddim_schedule_audit.csv", "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sched_rows[(r["model"], int(r["timestep"]))] = r

    coarse_rows: List[Dict[str, Any]] = []
    shortlists: Dict[str, List[int]] = {}
    b1_parity_rows: List[Dict[str, Any]] = []

    for model in ("sd20", "sd14"):
        gamma = GAMMA_BY_MODEL[model]
        blks = [np.load(runs_dir / f"time_coarse_{model}_b{b:02d}.npz", allow_pickle=False) for b in range(6) if (runs_dir / f"time_coarse_{model}_b{b:02d}.npz").exists()]
        if not blks:
            continue
        ts_arr = [int(x) for x in blks[0]["timesteps"].tolist()]
        labels = blks[0]["labels"]

        h3l1_tpr2_by_t: Dict[int, float] = {}
        h3l1_auc_by_t: Dict[int, float] = {}
        h2l0_p10_by_t: Dict[int, float] = {}

        for ti, tv in enumerate(ts_arr):
            s_info = sched_rows[(model, tv)]
            a_t = float(s_info["analytical_scale_a_t"])

            # B1 check: single-t pure N_t vs R_t (raw pred norm) ranking parity
            n_aucs, r_aucs, rel_errs = [], [], []
            for d in blks:
                Nt = d["N_mat"][ti].astype(np.float64)
                Rt = d["R_mat"][ti].astype(np.float64)
                rel_errs.append(float(np.max(np.abs(Nt - a_t * Rt) / np.maximum(np.abs(Nt), 1e-8))))
                for col in range(4):
                    n_aucs.append(compute_binary_summary(labels, Nt[:, col], 0.02)["auc"])
                    r_aucs.append(compute_binary_summary(labels, Rt[:, col], 0.02)["auc"])
            b1_parity_rows.append({
                "model": model, "timestep": tv, "analytical_a_t": a_t,
                "max_rel_err_N_vs_aR": round(float(max(rel_errs)), 8),
                "mean_auc_N": round(float(np.mean(n_aucs)), 6),
                "mean_auc_R": round(float(np.mean(r_aucs)), 6),
                "max_abs_auc_diff": round(float(np.max(np.abs(np.array(n_aucs) - np.array(r_aucs)))), 8),
            })

            for mname, h, l in (("H1L0", 1, 0), ("H2L0", 2, 0), ("H3L0", 3, 0), ("H4L0", 4, 0), ("H1L1", 1, 1), ("H2L2", 2, 2), ("H3L1", 3, 1)):
                t1s, t2s, t5s, aucs = [], [], [], []
                for d in blks:
                    Nt = d["N_mat"][ti]
                    Cl = d["C_low"]
                    t1, a1 = _eval_4col_combos(labels, Nt, Cl, h, l, gamma, 0.01)
                    t2, _ = _eval_4col_combos(labels, Nt, Cl, h, l, gamma, 0.02)
                    t5, _ = _eval_4col_combos(labels, Nt, Cl, h, l, gamma, 0.05)
                    t1s.append(t1); t2s.append(t2); t5s.append(t5); aucs.append(a1)
                ts2 = compute_unit_tail_stats(t2s)
                coarse_rows.append({
                    "model": model, "timestep": tv, "log_snr": s_info["log_snr"], "method": mname,
                    "n_blocks": len(blks), "mean_auc": round(float(np.mean(aucs)), 6),
                    "mean_tpr1": round(float(np.mean(t1s)), 6), "mean_tpr2": round(ts2["mean"], 6),
                    "p10_tpr2": round(ts2["p10"], 6), "min_tpr2": round(ts2["min"], 6),
                    "mean_tpr5": round(float(np.mean(t5s)), 6),
                })
                if mname == "H3L1":
                    h3l1_tpr2_by_t[tv] = ts2["mean"]
                    h3l1_auc_by_t[tv] = float(np.mean(aucs))
                if mname == "H2L0":
                    h2l0_p10_by_t[tv] = ts2["p10"]

        # Deterministic §5 B2 shortlist: 981 + best in {961,921,881} + best in {801,701,601,501} + best H2L0 P10 (no dup)
        def _pick_best(cands: Sequence[int], score_map: Dict[int, float]) -> int:
            return sorted(cands, key=lambda t: (-round(score_map[t], 8), -round(h3l1_auc_by_t[t], 8), abs(981 - t)))[0]

        t_near = _pick_best([961, 921, 881], h3l1_tpr2_by_t)
        t_mid = _pick_best([801, 701, 601, 501], h3l1_tpr2_by_t)
        t_h2 = _pick_best([t for t in ts_arr if t != 981], h2l0_p10_by_t)
        sl = [981]
        for cand in (t_near, t_mid, t_h2):
            if cand not in sl:
                sl.append(cand)
        shortlists[model] = sl

    atomic_write_csv(
        tables_dir / "b1_exact_vs_raw_parity.csv",
        ["model", "timestep", "analytical_a_t", "max_rel_err_N_vs_aR", "mean_auc_N", "mean_auc_R", "max_abs_auc_diff"],
        b1_parity_rows,
    )
    atomic_write_csv(
        tables_dir / "b2_coarse_scan.csv",
        ["model", "timestep", "log_snr", "method", "n_blocks", "mean_auc", "mean_tpr1", "mean_tpr2", "p10_tpr2", "min_tpr2", "mean_tpr5"],
        coarse_rows,
    )
    out = {"utc": utc_now_iso(), "shortlists": shortlists}
    atomic_write_json(root_dir / "provenance" / "b2_shortlist.json", out)
    return out


def analyze_b_screening_scale_and_crosst(root_dir: Path) -> Dict[str, Any]:
    """Analyze Phase B2 screening (6 blocks, full prompts), freeze t*, run B3 3-column scale ablation & B4 cross-t."""
    runs_dir = root_dir / "runs" / "B_screen"
    tables_dir = root_dir / "tables"
    split_m = strict_load_json(root_dir / "split_manifest.json")
    clean_dev_200 = np.array(split_m["old_nmem_clean_dev_200"], dtype=np.int64)

    sched_rows = {}
    import csv
    with open(tables_dir / "b1_ddim_schedule_audit.csv", "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sched_rows[(r["model"], int(r["timestep"]))] = r

    screen_rows: List[Dict[str, Any]] = []
    scale_rows: List[Dict[str, Any]] = []
    crosst_rows: List[Dict[str, Any]] = []
    frozen_tstar: Dict[str, Any] = {"utc": utc_now_iso(), "models": {}}

    for model in ("sd20", "sd14"):
        gamma = GAMMA_BY_MODEL[model]
        blks = [np.load(runs_dir / f"time_screen_{model}_b{b:02d}.npz", allow_pickle=False) for b in range(6) if (runs_dir / f"time_screen_{model}_b{b:02d}.npz").exists()]
        if not blks:
            continue
        ts_arr = [int(x) for x in blks[0]["timesteps"].tolist()]
        labels = blks[0]["labels"]
        n_mem = int((labels == 1).sum())
        a_981 = float(sched_rows[(model, 981)]["analytical_scale_a_t"])

        # Reference 981 dev negative median & IQR across the 6 screen blocks (for B3 column 3)
        idx_981 = ts_arr.index(981)
        ref_n981_neg = np.concatenate([d["N_mat"][idx_981, n_mem:, :] for d in blks], axis=1).astype(np.float64).ravel()
        med_981 = float(np.median(ref_n981_neg))
        iqr_981 = float(np.percentile(ref_n981_neg, 75) - np.percentile(ref_n981_neg, 25))

        cand_stats: Dict[int, Dict[str, float]] = {}
        clean_cand_stats: Dict[int, float] = {}

        for ti, tv in enumerate(ts_arr):
            a_t = float(sched_rows[(model, tv)]["analytical_scale_a_t"])
            nt_neg_all = np.concatenate([d["N_mat"][ti, n_mem:, :] for d in blks], axis=1).astype(np.float64).ravel()
            med_t = float(np.median(nt_neg_all))
            iqr_t = float(np.percentile(nt_neg_all, 75) - np.percentile(nt_neg_all, 25))

            # Full screening metrics for H3L1, H2L2, H2L0, H4L0, H1L0
            for mname, h, l in (("H1L0", 1, 0), ("H2L0", 2, 0), ("H4L0", 4, 0), ("H2L2", 2, 2), ("H3L1", 3, 1)):
                t1s, aucs = [], []
                for d in blks:
                    t1, a1 = _eval_4col_combos(labels, d["N_mat"][ti], d["C_low"], h, l, gamma, 0.01)
                    t1s.append(t1); aucs.append(a1)
                ts_u = compute_unit_tail_stats(t1s)
                screen_rows.append({
                    "model": model, "timestep": tv, "method": mname, "n_blocks": len(blks),
                    "mean_tpr1": round(ts_u["mean"], 6), "p10_tpr1": round(ts_u["p10"], 6),
                    "min_tpr1": round(ts_u["min"], 6), "mean_auc": round(float(np.mean(aucs)), 6),
                })
                if mname == "H3L1":
                    cand_stats[tv] = {"mean": ts_u["mean"], "p10": ts_u["p10"], "auc": float(np.mean(aucs))}

            # D-clean independent selection on 200 clean-dev negatives + all mem (strictly excluding 300 clean-cal!)
            clean_idx = np.concatenate([np.arange(n_mem), n_mem + clean_dev_200])
            clean_y = np.concatenate([np.ones(n_mem, dtype=np.int64), np.zeros(len(clean_dev_200), dtype=np.int64)])
            ct_list = []
            for d in blks:
                t1c, _ = _eval_4col_combos(clean_y, d["N_mat"][ti, clean_idx], d["C_low"][clean_idx], 3, 1, gamma, 0.01)
                ct_list.append(t1c)
            clean_cand_stats[tv] = float(np.mean(ct_list))

            # B3 3-column scale ablation for H3L1 + pure N (H3L0)
            for regime in ("pure_N_H3L0", "raw_H3L1", "analytical_rescaled_H3L1", "dev_iqr_matched_H3L1"):
                t1s, aucs = [], []
                for d in blks:
                    Nt = d["N_mat"][ti].astype(np.float64)
                    Cl = d["C_low"].astype(np.float64)
                    if regime == "pure_N_H3L0":
                        t1, a1 = _eval_4col_combos(labels, Nt, Cl, 3, 0, gamma, 0.01)
                    elif regime == "raw_H3L1":
                        t1, a1 = _eval_4col_combos(labels, Nt, Cl, 3, 1, gamma, 0.01)
                    elif regime == "analytical_rescaled_H3L1":
                        Nt_adj = (a_981 / a_t) * Nt
                        t1, a1 = _eval_4col_combos(labels, Nt_adj, Cl, 3, 1, gamma, 0.01)
                    else:
                        Nt_adj = med_981 + (Nt - med_t) * (iqr_981 / max(iqr_t, 1e-12))
                        t1, a1 = _eval_4col_combos(labels, Nt_adj, Cl, 3, 1, gamma, 0.01)
                    t1s.append(t1); aucs.append(a1)
                scale_rows.append({
                    "model": model, "timestep": tv, "regime": regime,
                    "mean_tpr1": round(float(np.mean(t1s)), 6),
                    "p10_tpr1": round(compute_unit_tail_stats(t1s)["p10"], 6),
                    "mean_auc": round(float(np.mean(aucs)), 6),
                })

        # Freeze t* from non-981 shortlisted timesteps (highest H3L1 mean TPR1, tie-break P10, AUC, closest to 981)
        non_981 = [t for t in ts_arr if t != 981]
        t_star = sorted(
            non_981,
            key=lambda t: (-round(cand_stats[t]["mean"], 8), -round(cand_stats[t]["p10"], 8), -round(cand_stats[t]["auc"], 8), abs(981 - t)),
        )[0]
        t_star_clean = sorted(non_981, key=lambda t: (-round(clean_cand_stats[t], 8), abs(981 - t)))[0]

        frozen_tstar["models"][model] = {
            "shortlist": ts_arr,
            "t_star": int(t_star),
            "t_star_clean_200dev": int(t_star_clean),
            "screen_h3l1_981": cand_stats[981],
            "screen_h3l1_tstar": cand_stats[t_star],
            "screen_delta_pp": round((cand_stats[t_star]["mean"] - cand_stats[981]["mean"]) * 100.0, 4),
        }

        # B4 Cross-timestep T0, T1, T2, T3 (B=2 pure high) + B=4 mixtures (981/981/t* and 981/t*/t*)
        idx_ts = ts_arr.index(t_star)
        t_scores: Dict[str, List[float]] = {k: [] for k in ("T0_981_x1x2", "T1_tstar_x1x2", "T2_981x1_ts_x1", "T3_981x1_ts_x2", "B4_H3L1_981_981_ts", "B4_H3L1_981_ts_ts")}
        t_aucs: Dict[str, List[float]] = {k: [] for k in t_scores}
        corrs = []
        for d in blks:
            N981 = d["N_mat"][idx_981].astype(np.float64)
            Nts = d["N_mat"][idx_ts].astype(np.float64)
            Cl = d["C_low"].astype(np.float64)
            # Cross-t correlation per block across prompts & cols
            c_val = float(np.corrcoef(N981.ravel(), Nts.ravel())[0, 1])
            corrs.append(c_val)

            # Balanced over unordered pairs (i, j) in 0..3
            pairs = list(itertools.combinations(range(4), 2))
            for key_m in t_scores:
                sub_t, sub_a = [], []
                if key_m == "T0_981_x1x2":
                    for i, j in pairs:
                        bm = compute_binary_summary(labels, 0.5 * (N981[:, i] + N981[:, j]), 0.01)
                        sub_t.append(bm["strict_tpr"]); sub_a.append(bm["auc"])
                elif key_m == "T1_tstar_x1x2":
                    for i, j in pairs:
                        bm = compute_binary_summary(labels, 0.5 * (Nts[:, i] + Nts[:, j]), 0.01)
                        sub_t.append(bm["strict_tpr"]); sub_a.append(bm["auc"])
                elif key_m == "T2_981x1_ts_x1":
                    for i in range(4):
                        bm = compute_binary_summary(labels, 0.5 * (N981[:, i] + Nts[:, i]), 0.01)
                        sub_t.append(bm["strict_tpr"]); sub_a.append(bm["auc"])
                elif key_m == "T3_981x1_ts_x2":
                    for i, j in pairs:
                        for a_i, b_j in ((i, j), (j, i)):
                            bm = compute_binary_summary(labels, 0.5 * (N981[:, a_i] + Nts[:, b_j]), 0.01)
                            sub_t.append(bm["strict_tpr"]); sub_a.append(bm["auc"])
                elif key_m == "B4_H3L1_981_981_ts":
                    for i, j, k in itertools.combinations(range(4), 3):
                        sc = (N981[:, i] + N981[:, j] + Nts[:, k]) / 3.0 + gamma * Cl[:, i]
                        bm = compute_binary_summary(labels, sc, 0.01)
                        sub_t.append(bm["strict_tpr"]); sub_a.append(bm["auc"])
                elif key_m == "B4_H3L1_981_ts_ts":
                    for i, j, k in itertools.combinations(range(4), 3):
                        sc = (N981[:, i] + Nts[:, j] + Nts[:, k]) / 3.0 + gamma * Cl[:, i]
                        bm = compute_binary_summary(labels, sc, 0.01)
                        sub_t.append(bm["strict_tpr"]); sub_a.append(bm["auc"])
                t_scores[key_m].append(float(np.mean(sub_t)))
                t_aucs[key_m].append(float(np.mean(sub_a)))

        for key_m in t_scores:
            crosst_rows.append({
                "model": model, "t_star": t_star, "method": key_m, "n_blocks": len(blks),
                "mean_tpr1": round(float(np.mean(t_scores[key_m])), 6),
                "p10_tpr1": round(compute_unit_tail_stats(t_scores[key_m])["p10"], 6),
                "mean_auc": round(float(np.mean(t_aucs[key_m])), 6),
                "cross_t_corr_mean": round(float(np.mean(corrs)), 4),
            })

    atomic_write_csv(tables_dir / "b2_screening.csv", ["model", "timestep", "method", "n_blocks", "mean_tpr1", "p10_tpr1", "min_tpr1", "mean_auc"], screen_rows)
    atomic_write_csv(tables_dir / "b3_scale_ablation.csv", ["model", "timestep", "regime", "mean_tpr1", "p10_tpr1", "mean_auc"], scale_rows)
    atomic_write_csv(tables_dir / "b4_cross_timestep.csv", ["model", "t_star", "method", "n_blocks", "mean_tpr1", "p10_tpr1", "mean_auc", "cross_t_corr_mean"], crosst_rows)
    atomic_write_json(root_dir / "provenance" / "frozen_tstar.json", frozen_tstar)
    return frozen_tstar


def build_and_verify_c1_gates(root_dir: Path, r2_dir: Path = R2_DEFAULT_DIR) -> Dict[str, Any]:
    """Phase C1: Reconstruct R3 F1_v2/v3 gates exactly (unrounded) on R2 0-7, screen Late-C & Angle-first on R2 8-15."""
    tables_dir = root_dir / "tables"
    split_m = strict_load_json(root_dir / "split_manifest.json")
    clean_dev_200 = np.array(split_m["old_nmem_clean_dev_200"], dtype=np.int64)

    rows: List[Dict[str, Any]] = []
    frozen_gates: Dict[str, Any] = {"utc": utc_now_iso(), "models": {}}

    for model in ("sd20", "sd14"):
        banks = [load_block_bank(r2_dir / "banks" / f"{model}_b{b:02d}.npz") for b in range(16)]
        dev_banks, scr_banks = banks[:8], banks[8:]
        gamma = GAMMA_BY_MODEL[model]
        labels = banks[0]["labels"]
        n_mem = int((labels == 1).sum())

        dev_N_neg = np.concatenate([bk["N"][n_mem:, :] for bk in dev_banks], axis=1).astype(np.float64)
        dev_C_neg = np.concatenate([bk["C"][n_mem:, :] for bk in dev_banks], axis=1).astype(np.float64)
        c_off = float(np.median(dev_C_neg))

        # Clean-dev 200-negative versions for D-clean panel!
        dev_N_clean = np.concatenate([bk["N"][n_mem + clean_dev_200, :] for bk in dev_banks], axis=1).astype(np.float64)
        dev_C_clean = np.concatenate([bk["C"][n_mem + clean_dev_200, :] for bk in dev_banks], axis=1).astype(np.float64)
        c_off_clean = float(np.median(dev_C_clean))

        # Exact R3 gates
        q70_h1 = float(np.percentile(dev_N_neg.ravel(), 70.0))
        pairs_dev = 0.5 * (dev_N_neg[:, 0::2] + dev_N_neg[:, 1::2])
        q80_h2 = float(np.percentile(pairs_dev.ravel(), 80.0))
        pairs_clean = 0.5 * (dev_N_clean[:, 0::2] + dev_N_clean[:, 1::2])
        q80_h2_clean = float(np.percentile(pairs_clean.ravel(), 80.0))

        # Baseline H3L1 on R2 8-15
        base_tprs, base_aucs = [], []
        h3_spec = {"id": "H3L1", "high": 3, "low": 1, "aggregation": "mean"}
        for bk in scr_banks:
            rt, ra = [], []
            for r in range(8):
                sc, _ = compute_method_scores(bk["N"], bk["C"], h3_spec, r, gamma)
                bm = compute_binary_summary(labels, sc, 0.01)
                rt.append(bm["strict_tpr"]); ra.append(bm["auc"])
            base_tprs.append(float(np.mean(rt))); base_aucs.append(float(np.mean(ra)))
        base_tpr = float(np.mean(base_tprs))
        base_auc = float(np.mean(base_aucs))

        def _eval_offline(kind: str, gate_th: float) -> Dict[str, Any]:
            bt, ba, exits_all, exits_pos, exits_neg, probes_all = [], [], [], [], [], []
            for bk in scr_banks:
                rt, ra = [], []
                for r in range(8):
                    ih, il = rotation_indices(r, 3, 1)
                    N3 = bk["N"][:, ih].astype(np.float64)
                    C1 = bk["C"][:, il[0]].astype(np.float64)
                    if kind == "F1_v2":
                        s1 = N3[:, 0]
                        ex = s1 < gate_th
                        sc = np.where(ex, s1 + gamma * c_off, N3.mean(axis=1) + gamma * C1)
                        pr = np.where(ex, 1, 4)
                    elif kind == "F1_v3":
                        s1 = N3[:, :2].mean(axis=1)
                        ex = s1 < gate_th
                        sc = np.where(ex, s1 + gamma * c_off, N3.mean(axis=1) + gamma * C1)
                        pr = np.where(ex, 2, 4)
                    elif kind == "Late_C":
                        s1 = N3.mean(axis=1)
                        ex = s1 < gate_th
                        sc = np.where(ex, s1 + gamma * c_off, s1 + gamma * C1)
                        pr = np.where(ex, 3, 4)
                    elif kind == "Angle_first":
                        s1 = N3[:, 0] + gamma * C1
                        ex = s1 < gate_th
                        sc = np.where(ex, s1, N3.mean(axis=1) + gamma * C1)
                        pr = np.where(ex, 2, 4)
                    else:
                        raise ValueError(kind)
                    bm = compute_binary_summary(labels, sc, 0.01)
                    rt.append(bm["strict_tpr"]); ra.append(bm["auc"])
                    exits_all.append(float(ex.mean()))
                    exits_pos.append(float(ex[labels == 1].mean()))
                    exits_neg.append(float(ex[labels == 0].mean()))
                    probes_all.append(float(pr.mean()))
                bt.append(float(np.mean(rt))); ba.append(float(np.mean(ra)))
            return {
                "mean_tpr1": float(np.mean(bt)), "delta_tpr_pp": (float(np.mean(bt)) - base_tpr) * 100.0,
                "mean_auc": float(np.mean(ba)), "delta_auc": float(np.mean(ba)) - base_auc,
                "exit_rate": float(np.mean(exits_all)), "continue_rate": 1.0 - float(np.mean(exits_all)),
                "exit_pos": float(np.mean(exits_pos)), "exit_neg": float(np.mean(exits_neg)),
                "mean_probes": float(np.mean(probes_all)),
            }

        # Evaluate F1_v2, F1_v3, Late_C (q50/q70/q85), Angle_first (q50/q70/q85)
        h3_dev_neg = (dev_N_neg[:, 0::4] + dev_N_neg[:, 1::4] + dev_N_neg[:, 2::4]) / 3.0
        h1l1_dev_neg = dev_N_neg + gamma * dev_C_neg

        cands = [
            ("F1_v2", "F1_v2", 70.0, q70_h1),
            ("F1_v3", "F1_v3", 80.0, q80_h2),
        ]
        for qp in (50.0, 70.0, 85.0):
            cands.append((f"Late_C_q{int(qp)}", "Late_C", qp, float(np.percentile(h3_dev_neg.ravel(), qp))))
            cands.append((f"Angle_first_q{int(qp)}", "Angle_first", qp, float(np.percentile(h1l1_dev_neg.ravel(), qp))))

        cand_results: Dict[str, Dict[str, Any]] = {}
        for cid, kind, qp, gth in cands:
            r_ev = _eval_offline(kind, gth)
            cand_results[cid] = {"kind": kind, "q_pct": qp, "gate_th": gth, "exit_c_offset": c_off, **r_ev}
            rows.append({
                "model": model, "candidate": cid, "kind": kind, "q_pct": qp,
                "gate_th": round(gth, 6), "exit_c_offset": round(c_off, 6),
                "scr_mean_tpr1": round(r_ev["mean_tpr1"], 6), "delta_vs_H3L1_pp": round(r_ev["delta_tpr_pp"], 4),
                "delta_auc": round(r_ev["delta_auc"], 6), "mean_probes": round(r_ev["mean_probes"], 3),
                "exit_rate": round(r_ev["exit_rate"], 4), "exit_pos": round(r_ev["exit_pos"], 4), "exit_neg": round(r_ev["exit_neg"], 4),
            })

        # Select best Angle_first variant with delta_tpr >= -1.0 pp and lowest mean_probes (for SD14 dynamic candidate)
        af_cands = [cand_results[f"Angle_first_q{q}"] for q in (85, 70, 50)]
        af_valid = [c for c in af_cands if c["delta_tpr_pp"] >= -1.0]
        best_af = min(af_valid, key=lambda c: c["mean_probes"]) if af_valid else max(af_cands, key=lambda c: c["delta_tpr_pp"])

        lc_cands = [cand_results[f"Late_C_q{q}"] for q in (85, 70, 50)]
        lc_valid = [c for c in lc_cands if c["delta_tpr_pp"] >= -1.0]
        best_lc = min(lc_valid, key=lambda c: c["mean_probes"]) if lc_valid else max(lc_cands, key=lambda c: c["delta_tpr_pp"])

        frozen_gates["models"][model] = {
            "F1_v2": {"id": "F1_v2", "kind": "F1_v2", "gate_th": q70_h1, "exit_c_offset": c_off, "continue_rate": cand_results["F1_v2"]["continue_rate"]},
            "F1_v3": {"id": "F1_v3", "kind": "F1_v3", "gate_th": q80_h2, "exit_c_offset": c_off, "continue_rate": cand_results["F1_v3"]["continue_rate"]},
            "F1_v3_clean200": {"id": "F1_v3_clean200", "kind": "F1_v3", "gate_th": q80_h2_clean, "exit_c_offset": c_off_clean, "continue_rate": cand_results["F1_v3"]["continue_rate"]},
            "best_Angle_first": {"id": "Angle_first", "kind": "Angle_first", "gate_th": best_af["gate_th"], "q_pct": best_af["q_pct"], "exit_c_offset": c_off, "continue_rate": best_af["continue_rate"]},
            "best_Late_C": {"id": "Late_C", "kind": "Late_C", "gate_th": best_lc["gate_th"], "q_pct": best_lc["q_pct"], "exit_c_offset": c_off, "continue_rate": best_lc["continue_rate"]},
        }

    atomic_write_csv(
        tables_dir / "c1_gate_screening_r2.csv",
        ["model", "candidate", "kind", "q_pct", "gate_th", "exit_c_offset", "scr_mean_tpr1", "delta_vs_H3L1_pp", "delta_auc", "mean_probes", "exit_rate", "exit_pos", "exit_neg"],
        rows,
    )
    atomic_write_json(root_dir / "provenance" / "frozen_gates_c1.json", frozen_gates)
    return frozen_gates
