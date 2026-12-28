"""Pure-CPU full statistical analysis for Night05: P, R, G, J, cost amortization, and autonomous cards."""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.night05.common import (
    GAMMA_BY_MODEL,
    R4_DIR,
    atomic_write_csv,
    atomic_write_json,
    derive_rng,
    strict_load_json,
    utc_now_iso,
)
from experiments.night05.metrics import (
    calibrate_conservative_quantile_threshold,
    compute_binary_summary,
    compute_unit_tail_stats,
    crossed_block_family_bootstrap_tpr,
    evaluate_fixed_threshold_labeled,
    evaluate_fixed_threshold_unlabeled,
    paired_block_bootstrap,
    paired_latency_savings_bootstrap,
    spearman_corr,
)
from experiments.night05.models_pr import apply_p_correction, extract_rn_features_single_col, predict_ridge_std


# ---- 1. Phase P: Old-label Q retention & harm + External 3x3 calibration-test matrix ----

def analyze_p_old_labels(out_dir: Path, role_manifest: Dict[str, Any], frozen_p: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate all P variants on 530000 Q (fixed cols 0,1,2 + low 0 native H3L1): ROC, 3-fold fixed-th, flips & harm."""
    run_53 = out_dir / "runs" / "main_530000"
    run_52 = out_dir / "runs" / "cal_520000"
    tables_dir = out_dir / "tables"

    variants = ["P0", "P_Ridge", "P_length", "P_partial", "P_log", "P_scale", "P_no_trunc", "P_gam", "Z_only_pos", "Z_only_neg", "Z_only_len"]
    summary_rows: List[Dict[str, Any]] = []
    contrast_rows: List[Dict[str, Any]] = []
    flip_rows: List[Dict[str, Any]] = []
    var_check_rows: List[Dict[str, Any]] = []

    q_neg = np.array(role_manifest["old_neg_shared"]["Q_neg"], dtype=np.int64)
    neg_fams = np.array(role_manifest["old_neg_shared"]["neg_family_ids"], dtype=np.int64)
    q_neg_3f = {int(k): v for k, v in role_manifest["old_neg_shared"]["Q_neg_3fold"].items()}

    for model in ("sd20", "sd14"):
        blks = sorted(run_53.glob(f"M53_{model}_b*.npz"))
        if not blks:
            continue
        gamma = GAMMA_BY_MODEL[model]
        p_mod = frozen_p["models"][model]
        feats = np.load(out_dir / "features" / f"text_features_{model}.npz", allow_pickle=False)
        q_pos = np.array(role_manifest["old_pos_by_model"][model]["Q_pos"], dtype=np.int64)
        pos_fams = np.array(role_manifest["old_pos_by_model"][model]["pos_family_ids"], dtype=np.int64)
        q_pos_3f = {int(k): v for k, v in role_manifest["old_pos_by_model"][model]["Q_pos_3fold"].items()}

        X_q = np.vstack([feats["old_mem_X"][q_pos], feats["old_nmem_X"][q_neg]]).astype(np.float64)
        # Disjoint family IDs for pos vs neg
        fam_q = np.concatenate([pos_fams[q_pos], neg_fams[q_neg] + 100000]).astype(np.int64)

        # Load native fixed012 H3L1 scores across all 530000 blocks
        nbar_list, cbar_list = [], []
        labels = None
        for p in blks:
            d = np.load(p, allow_pickle=False)
            nbar_list.append(d["nbar__native_P_fixed012_H3L1"].astype(np.float64))
            cbar_list.append(d["cbar__native_P_fixed012_H3L1"].astype(np.float64))
            if labels is None:
                labels = d["labels"].astype(np.int64)
        nbar_mat = np.stack(nbar_list, axis=0)  # (B, N_q)
        cbar_mat = np.stack(cbar_list, axis=0)
        n_blks = nbar_mat.shape[0]

        # Check J2.1: per-prompt Var_z[M_P] == Var_z[M] for additive P_Ridge!
        s_p0_all = nbar_mat + gamma * cbar_mat
        s_pr_all = np.stack([apply_p_correction(nbar_mat[b], cbar_mat[b], X_q, p_mod, "P_Ridge", gamma)[0] for b in range(n_blks)], axis=0)
        max_var_diff = float(np.max(np.abs(s_p0_all.var(axis=0) - s_pr_all.var(axis=0))))
        var_check_rows.append({"model": model, "n_blocks": n_blks, "max_abs_per_prompt_var_diff": round(max_var_diff, 10)})

        # Also check 520000 Q_neg calibration blocks for 3-fold fixed-threshold evaluation
        cal_qneg_blks = sorted(run_52.glob(f"Cal_Q_neg_{model}_b*.npz"))

        scores_by_v: Dict[str, np.ndarray] = {}
        tpr1_by_v: Dict[str, List[float]] = {}
        tpr5_by_v: Dict[str, List[float]] = {}
        auc_by_v: Dict[str, List[float]] = {}

        for v in variants:
            sc_v = np.stack([apply_p_correction(nbar_mat[b], cbar_mat[b], X_q, p_mod, v, gamma)[0] for b in range(n_blks)], axis=0)
            scores_by_v[v] = sc_v
            t1, t5, au, mgn = [], [], [], []
            for b in range(n_blks):
                bm1 = compute_binary_summary(labels, sc_v[b], 0.01)
                bm5 = compute_binary_summary(labels, sc_v[b], 0.05)
                t1.append(bm1["strict_tpr"])
                t5.append(bm5["strict_tpr"])
                au.append(bm1["auc"])
                mgn.append(bm1["pos_med_minus_neg_crit"])
            tpr1_by_v[v] = t1
            tpr5_by_v[v] = t5
            auc_by_v[v] = au

            # 3-fold family-disjoint fixed-threshold evaluation using 520000 calibration noise
            ft_tpr, ft_fpr = "", ""
            if cal_qneg_blks:
                cal_nb = np.stack([np.load(p, allow_pickle=False)["n_bar"].astype(np.float64) for p in cal_qneg_blks], axis=0)
                cal_cb = np.stack([np.load(p, allow_pickle=False)["C1"].astype(np.float64) for p in cal_qneg_blks], axis=0)
                X_qneg = feats["old_nmem_X"][q_neg].astype(np.float64)
                # Map global q_neg indices to local 0..len(q_neg)-1
                g2l_neg = {int(g): i for i, g in enumerate(q_neg)}
                g2l_pos = {int(g): i for i, g in enumerate(q_pos)}
                tp_tot_blks, fp_tot_blks = [], []
                n_cb = cal_nb.shape[0]
                # Precompute corrected cal scores per cal block
                cal_sc_v = np.stack([apply_p_correction(cal_nb[cb], cal_cb[cb], X_qneg, p_mod, v, gamma)[0] for cb in range(n_cb)], axis=0)
                # 1 balanced cal score per q_neg prompt
                cal_1per = np.array([cal_sc_v[i % n_cb, i] for i in range(len(q_neg))], dtype=np.float64)
                for b in range(n_blks):
                    tp_sum, fp_sum = 0, 0
                    for fold in range(3):
                        test_neg_loc = [g2l_neg[g] for g in q_neg_3f[fold]]
                        cal_neg_loc = [i for i in range(len(q_neg)) if i not in set(test_neg_loc)]
                        test_pos_loc = [g2l_pos[g] for g in q_pos_3f[fold]]
                        th_info = calibrate_conservative_quantile_threshold(cal_1per[cal_neg_loc], alpha=0.01)
                        # Test on fold's held-out pos + neg
                        y_f = np.concatenate([np.ones(len(test_pos_loc), dtype=np.int64), np.zeros(len(test_neg_loc), dtype=np.int64)])
                        s_f = np.concatenate([sc_v[b, test_pos_loc], sc_v[b, len(q_pos) + np.array(test_neg_loc)]])
                        ev = evaluate_fixed_threshold_labeled(y_f, s_f, th_info["threshold"], th_info["predict_none"])
                        tp_sum += ev["tp"]
                        fp_sum += ev["fp"]
                    tp_tot_blks.append(tp_sum / len(q_pos))
                    fp_tot_blks.append(fp_sum / len(q_neg))
                ft_tpr = round(float(np.mean(tp_tot_blks)), 6)
                ft_fpr = round(float(np.mean(fp_tot_blks)), 6)

            ts = compute_unit_tail_stats(t1)
            summary_rows.append({
                "model": model, "variant": v, "n_blocks": n_blks,
                "n_q_pos": int(len(q_pos)), "n_q_neg": int(len(q_neg)),
                "mean_strict_tpr1": round(ts["mean"], 6), "p10_strict_tpr1": round(ts["p10"], 6),
                "mean_strict_tpr5": round(float(np.mean(t5)), 6),
                "mean_auc": round(float(np.mean(au)), 6),
                "mean_pos_med_minus_neg_crit": round(float(np.mean(mgn)), 5),
                "fixed_th_3fold_tpr": ft_tpr, "fixed_th_3fold_fpr": ft_fpr,
            })

            # Flip / harm analysis vs P0
            if v != "P0" and not v.startswith("Z_only"):
                lost_tp, gained_tp, top1_neg_repl = [], [], []
                for b in range(n_blks):
                    bm0 = compute_binary_summary(labels, scores_by_v["P0"][b], 0.01)
                    bmv = compute_binary_summary(labels, sc_v[b], 0.01)
                    p0_det = (scores_by_v["P0"][b] >= bm0["threshold"]) if bm0["threshold"] is not None else np.zeros(len(labels), dtype=bool)
                    pv_det = (sc_v[b] >= bmv["threshold"]) if bmv["threshold"] is not None else np.zeros(len(labels), dtype=bool)
                    pos = (labels == 1)
                    neg = (labels == 0)
                    lost_tp.append(int(np.sum(pos & p0_det & (~pv_det))))
                    gained_tp.append(int(np.sum(pos & (~p0_det) & pv_det)))
                    # Top 1% negative replacement rate (top max_fp negatives)
                    k_neg = max(1, bm0["max_fp"])
                    top0 = set(np.argsort(-scores_by_v["P0"][b][neg])[:k_neg].tolist())
                    topv = set(np.argsort(-sc_v[b][neg])[:k_neg].tolist())
                    top1_neg_repl.append(1.0 - len(top0 & topv) / k_neg)

                bt = paired_block_bootstrap(t1, tpr1_by_v["P0"], f"P_old_{model}_{v}_tpr1", n_boot=10000, scale=100.0)
                ba = paired_block_bootstrap(au, auc_by_v["P0"], f"P_old_{model}_{v}_auc", n_boot=10000, scale=1.0)
                crs = crossed_block_family_bootstrap_tpr(labels, fam_q, sc_v, scores_by_v["P0"], f"P_old_{model}_{v}_crossed", target_fpr=0.01, n_boot=2000, scale=100.0) if v == "P_Ridge" else None
                contrast_rows.append({
                    "model": model, "variant": v, "baseline": "P0", "n_blocks": n_blks,
                    "delta_tpr1_pp": round(bt["point_diff"], 4),
                    "ci95_lo_pp": round(bt["ci95_lo"], 4), "ci95_hi_pp": round(bt["ci95_hi"], 4),
                    "ci975_lo_pp": round(bt["ci975_lo"], 4), "ci975_hi_pp": round(bt["ci975_hi"], 4),
                    "crossed_ci975_lo_pp": round(crs["ci975_lo"], 4) if crs else "",
                    "crossed_ci975_hi_pp": round(crs["ci975_hi"], 4) if crs else "",
                    "delta_auc": round(ba["point_diff"], 6),
                    "mean_lost_tp": round(float(np.mean(lost_tp)), 2),
                    "mean_gained_tp": round(float(np.mean(gained_tp)), 2),
                    "top1_neg_replacement_rate": round(float(np.mean(top1_neg_repl)), 4),
                })

    if summary_rows:
        atomic_write_csv(tables_dir / "p3_old_q_summary.csv", list(summary_rows[0].keys()), summary_rows)
    if contrast_rows:
        atomic_write_csv(tables_dir / "p3_old_q_contrasts.csv", list(contrast_rows[0].keys()), contrast_rows)
    if var_check_rows:
        atomic_write_csv(tables_dir / "j2_var_invariance_check.csv", list(var_check_rows[0].keys()), var_check_rows)
    return {"summary": summary_rows, "contrasts": contrast_rows}


def analyze_p_external_transfer(out_dir: Path, role_manifest: Dict[str, Any], frozen_p: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate 3x3 external domain calibration-test matrix (G, D, COCO + old_nmem ref), P-MAE, CIs, and reassignment sensitivity."""
    run_52 = out_dir / "runs" / "cal_520000"
    run_54 = out_dir / "runs" / "ext_540000"
    tables_dir = out_dir / "tables"

    ext_doms = ["G", "D", "COCO"]
    all_cal_doms = ["old_nmem", "G", "D", "COCO"]
    variants = ["P0", "P_Ridge", "P_length", "P_partial", "P_log", "P_scale", "P_no_trunc", "P_gam"]
    m_cap = int(role_manifest["external_holdout"]["unified_m_cal"])
    q_neg_idx = np.array(role_manifest["old_neg_shared"]["Q_neg"], dtype=np.int64)

    matrix_rows: List[Dict[str, Any]] = []
    pmae_rows: List[Dict[str, Any]] = []
    primary_p_rows: List[Dict[str, Any]] = []

    for model in ("sd20", "sd14"):
        gamma = GAMMA_BY_MODEL[model]
        p_mod = frozen_p["models"][model]
        feats = np.load(out_dir / "features" / f"text_features_{model}.npz", allow_pickle=False)

        # Load calibration & test blocks
        cal_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}  # dom -> (nbar [B,M], cbar [B,M], X [M,12])
        tst_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for dom in all_cal_doms:
            dom_file = "Q_neg" if dom == "old_nmem" else dom
            c_files = sorted(run_52.glob(f"Cal_{dom_file}_{model}_b*.npz"))
            if not c_files:
                continue
            nb = np.stack([np.load(p, allow_pickle=False)["n_bar"].astype(np.float64) for p in c_files], axis=0)
            cb = np.stack([np.load(p, allow_pickle=False)["C1"].astype(np.float64) for p in c_files], axis=0)
            X_c = (feats["old_nmem_X"][q_neg_idx] if dom == "old_nmem" else feats[f"ext_{dom}_cal_X"]).astype(np.float64)
            use_m = min(m_cap, nb.shape[1]) if dom != "old_nmem" else nb.shape[1]
            cal_data[dom] = (nb[:, :use_m], cb[:, :use_m], X_c[:use_m])

        for dom in ext_doms:
            t_files = sorted(run_54.glob(f"Ext_{dom}_{model}_b*.npz"))
            if not t_files:
                continue
            nb = np.stack([np.load(p, allow_pickle=False)["n_bar"].astype(np.float64) for p in t_files], axis=0)
            cb = np.stack([np.load(p, allow_pickle=False)["C1"].astype(np.float64) for p in t_files], axis=0)
            X_t = feats[f"ext_{dom}_test_X"].astype(np.float64)
            tst_data[dom] = (nb, cb, X_t)

        if not all(d in cal_data and d in tst_data for d in ext_doms):
            continue

        n_t_blks = min(tst_data[d][0].shape[0] for d in ext_doms)
        offdiag_pairs = [(s, d) for s in ext_doms for d in ext_doms if s != d]

        # Store per-block P-MAE per variant for paired inference
        pmae_per_blk_by_v: Dict[str, np.ndarray] = {}
        cal_1per_by_v: Dict[str, Dict[str, np.ndarray]] = {}
        tst_sc_by_v: Dict[str, Dict[str, np.ndarray]] = {}

        for v in variants:
            cal_1per_by_v[v] = {}
            tst_sc_by_v[v] = {}
            # Compute balanced 1-score-per-prompt calibration array per domain
            for dom, (nb, cb, Xc) in cal_data.items():
                n_cb, m_c = nb.shape
                sc_all = np.stack([apply_p_correction(nb[b], cb[b], Xc, p_mod, v, gamma)[0] for b in range(n_cb)], axis=0)
                cal_1per_by_v[v][dom] = np.array([sc_all[i % n_cb, i] for i in range(m_c)], dtype=np.float64)
            for dom, (nb, cb, Xt) in tst_data.items():
                tst_sc_by_v[v][dom] = np.stack([apply_p_correction(nb[b], cb[b], Xt, p_mod, v, gamma)[0] for b in range(n_t_blks)], axis=0)

            for alpha in (0.01, 0.05):
                # Evaluate full matrix
                err_mat_offdiag = np.empty((n_t_blks, len(offdiag_pairs)), dtype=np.float64)
                rate_mat_offdiag = np.empty((n_t_blks, len(offdiag_pairs)), dtype=np.float64)
                p_idx = 0
                for s_dom in all_cal_doms:
                    if s_dom not in cal_1per_by_v[v]:
                        continue
                    th_info = calibrate_conservative_quantile_threshold(cal_1per_by_v[v][s_dom], alpha=alpha)
                    for t_dom in ext_doms:
                        rates = []
                        for b in range(n_t_blks):
                            ev = evaluate_fixed_threshold_unlabeled(tst_sc_by_v[v][t_dom][b], th_info["threshold"], th_info["predict_none"])
                            rates.append(ev["alert_rate"])
                        r_arr = np.array(rates, dtype=np.float64)
                        ae_arr = np.abs(r_arr - alpha)
                        if s_dom in ext_doms and s_dom != t_dom:
                            err_mat_offdiag[:, p_idx] = ae_arr
                            rate_mat_offdiag[:, p_idx] = r_arr
                            p_idx += 1
                        matrix_rows.append({
                            "model": model, "variant": v, "alpha": alpha,
                            "cal_domain": s_dom, "test_domain": t_dom,
                            "evidence_tier": "A3_unlabeled_natural",
                            "m_cal": th_info["m_cal"], "k_order_stat": th_info["k_order_stat"],
                            "threshold": round(th_info["threshold"], 6) if th_info["threshold"] is not None else "",
                            "n_test_blocks": n_t_blks,
                            "mean_alert_rate": round(float(r_arr.mean()), 6),
                            "std_alert_rate": round(float(r_arr.std(ddof=0)), 6),
                            "mean_abs_err": round(float(ae_arr.mean()), 6),
                        })

                if alpha == 0.01:
                    blk_pmae = err_mat_offdiag.mean(axis=1)  # (n_t_blks,)
                    pmae_per_blk_by_v[v] = blk_pmae
                    pair_mean_rates = rate_mat_offdiag.mean(axis=0)
                    pair_mean_errs = err_mat_offdiag.mean(axis=0)
                    worst_i = int(np.argmax(pair_mean_errs))
                    pmae_rows.append({
                        "model": model, "variant": v, "n_test_blocks": n_t_blks, "m_cal": m_cap,
                        "p_mae_pp": round(float(blk_pmae.mean() * 100.0), 4),
                        "trivial_zero_alert_mae_pp": 1.0,
                        "frac_pairs_lt_0p2pct": round(float(np.mean(pair_mean_rates < 0.002)), 4),
                        "max_pair_alert_pct": round(float(pair_mean_rates.max() * 100.0), 3),
                        "min_pair_alert_pct": round(float(pair_mean_rates.min() * 100.0), 3),
                        "worst_pair": f"{offdiag_pairs[worst_i][0]}->{offdiag_pairs[worst_i][1]}",
                        "worst_pair_mae_pp": round(float(pair_mean_errs[worst_i] * 100.0), 4),
                    })

        # Primary P contrast: P0 - P_Ridge (positive = improvement!) + crossed block x prompt bootstrap (2000) + cal-noise reassignment (2000)
        for v in ("P_Ridge", "P_length", "P_partial", "P_log", "P_scale", "P_no_trunc", "P_gam"):
            bt = paired_block_bootstrap(pmae_per_blk_by_v["P0"], pmae_per_blk_by_v[v], f"P_ext_{model}_{v}", n_boot=10000, scale=100.0)
            p0_m = float(pmae_per_blk_by_v["P0"].mean())
            rel_red = (float(pmae_per_blk_by_v["P0"].mean() - pmae_per_blk_by_v[v].mean()) / p0_m * 100.0) if p0_m > 1e-12 else 0.0

            crs_lo975, crs_hi975, reass_lo95, reass_hi95 = "", "", "", ""
            if v == "P_Ridge":
                # 2000 crossed block x domain-prompt bootstrap (sharing domain indices across all 6 directed pairs!)
                rng, _ = derive_rng(f"P_ext_crossed_{model}")
                boot_imp = np.empty(2000, dtype=np.float64)
                # Precompute thresholds (frozen) + also re-calibrated on resampled cal prompts
                for r in range(2000):
                    b_idx = rng.integers(0, n_t_blks, size=n_t_blks)
                    # Draw per-domain test & cal prompt indices (shared across all pairs!)
                    t_idx_by_d = {d: rng.integers(0, tst_sc_by_v["P0"][d].shape[1], size=tst_sc_by_v["P0"][d].shape[1]) for d in ext_doms}
                    c_idx_by_d = {d: rng.integers(0, cal_1per_by_v["P0"][d].shape[0], size=cal_1per_by_v["P0"][d].shape[0]) for d in ext_doms}
                    pmae_0, pmae_r = [], []
                    for s_dom, t_dom in offdiag_pairs:
                        th0 = calibrate_conservative_quantile_threshold(cal_1per_by_v["P0"][s_dom][c_idx_by_d[s_dom]], 0.01)
                        thr = calibrate_conservative_quantile_threshold(cal_1per_by_v["P_Ridge"][s_dom][c_idx_by_d[s_dom]], 0.01)
                        ti = t_idx_by_d[t_dom]
                        for b in b_idx:
                            r0 = float(np.mean(tst_sc_by_v["P0"][t_dom][b, ti] > th0["threshold"])) if not th0["predict_none"] else 0.0
                            rr = float(np.mean(tst_sc_by_v["P_Ridge"][t_dom][b, ti] > thr["threshold"])) if not thr["predict_none"] else 0.0
                            pmae_0.append(abs(r0 - 0.01))
                            pmae_r.append(abs(rr - 0.01))
                    boot_imp[r] = (float(np.mean(pmae_0)) - float(np.mean(pmae_r))) * 100.0
                crs_lo975, crs_hi975 = [round(float(x), 4) for x in np.percentile(boot_imp, [1.25, 98.75])]

                # 2000 calibration noise reassignment sensitivity
                rng2, _ = derive_rng(f"P_cal_reassign_{model}")
                cal_sc_full = {
                    vv: {
                        d: np.stack([apply_p_correction(cal_data[d][0][b], cal_data[d][1][b], cal_data[d][2], p_mod, vv, gamma)[0] for b in range(cal_data[d][0].shape[0])], axis=0)
                        for d in ext_doms
                    }
                    for vv in ("P0", "P_Ridge")
                }
                reass_imp = np.empty(2000, dtype=np.float64)
                for r in range(2000):
                    e0_l, er_l = [], []
                    for s_dom in ext_doms:
                        n_cb, m_c = cal_sc_full["P0"][s_dom].shape
                        perm = rng2.permutation(m_c)
                        blk_assign = np.arange(m_c) % n_cb
                        blk_assign = blk_assign[perm]
                        c0 = cal_sc_full["P0"][s_dom][blk_assign, np.arange(m_c)]
                        cr = cal_sc_full["P_Ridge"][s_dom][blk_assign, np.arange(m_c)]
                        th0 = calibrate_conservative_quantile_threshold(c0, 0.01)
                        thr = calibrate_conservative_quantile_threshold(cr, 0.01)
                        for t_dom in ext_doms:
                            if t_dom == s_dom:
                                continue
                            for b in range(n_t_blks):
                                r0 = float(np.mean(tst_sc_by_v["P0"][t_dom][b] > th0["threshold"])) if not th0["predict_none"] else 0.0
                                rr = float(np.mean(tst_sc_by_v["P_Ridge"][t_dom][b] > thr["threshold"])) if not thr["predict_none"] else 0.0
                                e0_l.append(abs(r0 - 0.01))
                                er_l.append(abs(rr - 0.01))
                    reass_imp[r] = (float(np.mean(e0_l)) - float(np.mean(er_l))) * 100.0
                reass_lo95, reass_hi95 = [round(float(x), 4) for x in np.percentile(reass_imp, [2.5, 97.5])]

            primary_p_rows.append({
                "model": model, "variant": v, "baseline": "P0",
                "p0_mae_pp": round(p0_m * 100.0, 4),
                "v_mae_pp": round(float(pmae_per_blk_by_v[v].mean() * 100.0), 4),
                "mae_improvement_pp": round(bt["point_diff"], 4),
                "rel_reduction_pct": round(rel_red, 2),
                "block_ci95_lo_pp": round(bt["ci95_lo"], 4), "block_ci95_hi_pp": round(bt["ci95_hi"], 4),
                "block_ci975_lo_pp": round(bt["ci975_lo"], 4), "block_ci975_hi_pp": round(bt["ci975_hi"], 4),
                "crossed_ci975_lo_pp": crs_lo975, "crossed_ci975_hi_pp": crs_hi975,
                "cal_reassign_ci95_lo_pp": reass_lo95, "cal_reassign_ci95_hi_pp": reass_hi95,
            })

    if matrix_rows:
        atomic_write_csv(tables_dir / "p4_external_transfer_matrix.csv", list(matrix_rows[0].keys()), matrix_rows)
    if pmae_rows:
        atomic_write_csv(tables_dir / "p5_external_pmae_summary.csv", list(pmae_rows[0].keys()), pmae_rows)
    if primary_p_rows:
        atomic_write_csv(tables_dir / "p5_primary_p_contrasts.csv", list(primary_p_rows[0].keys()), primary_p_rows)
    return {"pmae_rows": pmae_rows, "primary_p_rows": primary_p_rows}


# ---- 2. Phase R & J: 530000 New-Noise Confirmation & 2x2 Interaction ----

def analyze_r_and_j_530000(out_dir: Path, role_manifest: Dict[str, Any], frozen_p: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze 530000 prospective noise selection (exact 56-triple random expectation, native parity, J 2x2 interaction)."""
    run_53 = out_dir / "runs" / "main_530000"
    pred_53 = out_dir / "predictions_530000"
    tables_dir = out_dir / "tables"

    all_triples = list(itertools.combinations(range(8), 3))  # 56 triples
    per_block_rows: List[Dict[str, Any]] = []
    method_rows: List[Dict[str, Any]] = []
    contrast_rows: List[Dict[str, Any]] = []
    parity_rows: List[Dict[str, Any]] = []
    j_rows: List[Dict[str, Any]] = []
    col_scatter_rows: List[Dict[str, Any]] = []

    q_neg = np.array(role_manifest["old_neg_shared"]["Q_neg"], dtype=np.int64)

    for model in ("sd20", "sd14"):
        blks = sorted(run_53.glob(f"M53_{model}_b*.npz"))
        if not blks:
            continue
        gamma = GAMMA_BY_MODEL[model]
        p_mod = frozen_p["models"][model]
        feats = np.load(out_dir / "features" / f"text_features_{model}.npz", allow_pickle=False)
        q_pos = np.array(role_manifest["old_pos_by_model"][model]["Q_pos"], dtype=np.int64)
        X_q = np.vstack([feats["old_mem_X"][q_pos], feats["old_nmem_X"][q_neg]]).astype(np.float64)

        use_low = (model == "sd14")  # Main R target: SD20 H3L0, SD14 H3L1
        n_blks = len(blks)

        sel_methods = ["R_N16_top3", "R_C16_top3", "R_X_top3", "R_N_simple_top3", "R_N_mean_top3", "R_pair_top3", "R_P_top3", "R0_random3", "R_fixed012"]
        tpr1_m: Dict[str, List[float]] = {m: [] for m in sel_methods + ["R0_rand56_mean", "R_oracle56", "H4L0_fixed0123", "H2L0_fixed01", "native_R_N16", "native_R0_random3"]}
        auc_m: Dict[str, List[float]] = {k: [] for k in tpr1_m}
        tpr5_m: Dict[str, List[float]] = {k: [] for k in tpr1_m}

        # J 2x2 arrays: Y00 (rand56, P0), Y10 (rand56, P_Ridge), Y01 (R_N16, P0), Y11 (R_N16, P_Ridge)
        j_tpr = {k: [] for k in ("Y00", "Y10", "Y01", "Y11")}
        j_auc = {k: [] for k in ("Y00", "Y10", "Y01", "Y11")}
        spearmans_rn16: List[float] = []

        for npz_p in blks:
            b = int(npz_p.stem.split("_b")[1])
            d = np.load(npz_p, allow_pickle=False)
            pred = strict_load_json(pred_53 / f"pred_{model}_b{b:02d}.json")
            Q_N = d["Q_N"].astype(np.float64)  # (N_q, 8)
            Q_C = d["Q_C"].astype(np.float64)  # (N_q, 1 or 8)
            y = d["labels"].astype(np.int64)
            col_hashes = pred["col_xT_hashes"]

            # Single-column true quality & Spearman with R_N16 prediction
            col_true_tpr1 = []
            col_true_auc = []
            rn16_pred = pred["predictions"]["R_N16"]
            for c in range(8):
                bm_c = compute_binary_summary(y, Q_N[:, c], 0.01)
                col_true_tpr1.append(bm_c["strict_tpr"])
                col_true_auc.append(bm_c["auc"])
                col_scatter_rows.append({
                    "model": model, "block": b, "col": c,
                    "pred_R_N16": rn16_pred[c], "pred_R_X": pred["predictions"]["R_X"][c],
                    "pred_R_N_simple": pred["predictions"]["R_N_simple"][c],
                    "pred_R_P": pred["predictions"]["R_P"][c] if pred["predictions"]["R_P"] is not None else "",
                    "true_q_tpr1": round(bm_c["strict_tpr"], 6),
                    "true_q_auc": round(bm_c["auc"], 6),
                    "in_R_N16_top3": int(c in pred["selections_hash_ordered"]["R_N16_top3"]),
                })
            rho_b = spearman_corr(rn16_pred, col_true_tpr1)
            if rho_b is not None:
                spearmans_rn16.append(rho_b)

            def _score_triple(cols: Sequence[int], apply_p: bool = False) -> np.ndarray:
                # Hash-order cols for SD14 low-t selection (matches prospective rule!)
                ordered = sorted(cols, key=lambda c: col_hashes[c])
                nb = Q_N[:, ordered].mean(axis=1)
                cb = Q_C[:, ordered[0]] if use_low else None
                if apply_p:
                    return apply_p_correction(nb, cb, X_q, p_mod, "P_Ridge", gamma)[0]
                return nb + (gamma * cb if cb is not None else 0.0)

            # Exact 56-triple random expectation (compute ROC per triple, THEN average!)
            t56_tpr1, t56_tpr5, t56_auc = [], [], []
            t56_p_tpr1, t56_p_auc = [], []
            for tri in all_triples:
                sc = _score_triple(tri, apply_p=False)
                bm1 = compute_binary_summary(y, sc, 0.01)
                bm5 = compute_binary_summary(y, sc, 0.05)
                t56_tpr1.append(bm1["strict_tpr"])
                t56_tpr5.append(bm5["strict_tpr"])
                t56_auc.append(bm1["auc"])
                sc_p = _score_triple(tri, apply_p=True)
                bmp = compute_binary_summary(y, sc_p, 0.01)
                t56_p_tpr1.append(bmp["strict_tpr"])
                t56_p_auc.append(bmp["auc"])

            tpr1_m["R0_rand56_mean"].append(float(np.mean(t56_tpr1)))
            tpr5_m["R0_rand56_mean"].append(float(np.mean(t56_tpr5)))
            auc_m["R0_rand56_mean"].append(float(np.mean(t56_auc)))
            tpr1_m["R_oracle56"].append(float(np.max(t56_tpr1)))
            tpr5_m["R_oracle56"].append(float(np.max(t56_tpr5)))
            auc_m["R_oracle56"].append(float(np.max(t56_auc)))

            # Selected methods
            for sm in sel_methods:
                cols = pred["selections_hash_ordered"][sm]
                sc = _score_triple(cols, apply_p=False)
                bm1 = compute_binary_summary(y, sc, 0.01)
                bm5 = compute_binary_summary(y, sc, 0.05)
                tpr1_m[sm].append(bm1["strict_tpr"])
                tpr5_m[sm].append(bm5["strict_tpr"])
                auc_m[sm].append(bm1["auc"])

            # Static H4L0 and H2L0 fixed cols
            for k_name, cols_k in (("H4L0_fixed0123", [0, 1, 2, 3]), ("H2L0_fixed01", [0, 1])):
                sc = Q_N[:, cols_k].mean(axis=1)
                bm1 = compute_binary_summary(y, sc, 0.01)
                bm5 = compute_binary_summary(y, sc, 0.05)
                tpr1_m[k_name].append(bm1["strict_tpr"])
                tpr5_m[k_name].append(bm5["strict_tpr"])
                auc_m[k_name].append(bm1["auc"])

            # Native deployment scores & cache vs native parity check
            for nat_k, cache_k in (("native_R_N16", "R_N16_top3"), ("native_R0_random3", "R0_random3")):
                sc_nat = d[f"score__{nat_k}"].astype(np.float64)
                sc_cac = _score_triple(pred["selections_hash_ordered"][cache_k], apply_p=False)
                bm1 = compute_binary_summary(y, sc_nat, 0.01)
                bm5 = compute_binary_summary(y, sc_nat, 0.05)
                tpr1_m[nat_k].append(bm1["strict_tpr"])
                tpr5_m[nat_k].append(bm5["strict_tpr"])
                auc_m[nat_k].append(bm1["auc"])
                parity_rows.append({
                    "model": model, "block": b, "method": nat_k,
                    "max_abs_score_diff": round(float(np.max(np.abs(sc_nat - sc_cac))), 6),
                    "native_tpr1": round(bm1["strict_tpr"], 6),
                    "cache_tpr1": round(tpr1_m[cache_k][-1], 6),
                    "diff_pp": round((bm1["strict_tpr"] - tpr1_m[cache_k][-1]) * 100.0, 4),
                })

            # J 2x2 cells
            j_tpr["Y00"].append(float(np.mean(t56_tpr1)))
            j_auc["Y00"].append(float(np.mean(t56_auc)))
            j_tpr["Y10"].append(float(np.mean(t56_p_tpr1)))
            j_auc["Y10"].append(float(np.mean(t56_p_auc)))
            j_tpr["Y01"].append(tpr1_m["R_N16_top3"][-1])
            j_auc["Y01"].append(auc_m["R_N16_top3"][-1])
            sc_11 = _score_triple(pred["selections_hash_ordered"]["R_N16_top3"], apply_p=True)
            bm11 = compute_binary_summary(y, sc_11, 0.01)
            j_tpr["Y11"].append(bm11["strict_tpr"])
            j_auc["Y11"].append(bm11["auc"])

            per_block_rows.append({
                "model": model, "block": b,
                "R0_rand56_mean": round(tpr1_m["R0_rand56_mean"][-1], 6),
                "R0_random3": round(tpr1_m["R0_random3"][-1], 6),
                "R_N16_top3": round(tpr1_m["R_N16_top3"][-1], 6),
                "native_R_N16": round(tpr1_m["native_R_N16"][-1], 6),
                "R_N_simple_top3": round(tpr1_m["R_N_simple_top3"][-1], 6),
                "R_X_top3": round(tpr1_m["R_X_top3"][-1], 6),
                "R_P_top3": round(tpr1_m["R_P_top3"][-1], 6),
                "R_oracle56": round(tpr1_m["R_oracle56"][-1], 6),
                "H4L0_fixed0123": round(tpr1_m["H4L0_fixed0123"][-1], 6),
                "delta_rn16_vs_rand56_pp": round((tpr1_m["R_N16_top3"][-1] - tpr1_m["R0_rand56_mean"][-1]) * 100.0, 4),
            })

        # Summaries per method
        for m, vals in tpr1_m.items():
            ts = compute_unit_tail_stats(vals)
            method_rows.append({
                "model": model, "method": m, "n_blocks": n_blks,
                "mean_tpr1": round(ts["mean"], 6), "median_tpr1": round(ts["median"], 6),
                "p10_tpr1": round(ts["p10"], 6), "worst10_mean_tpr1": round(ts["worst10_mean"], 6),
                "std_tpr1": round(ts["std"], 6), "fail_lt50_rate": round(ts["fail_lt50_rate"], 4),
                "mean_tpr5": round(float(np.mean(tpr5_m[m])), 6),
                "mean_auc": round(float(np.mean(auc_m[m])), 6),
            })

        # Primary & secondary contrasts
        pairs_to_test = [
            ("R_primary" if model == "sd20" else "R_replication", "R_N16_top3", "R0_rand56_mean"),
            ("R_native_vs_rand3", "native_R_N16", "native_R0_random3"),
            ("R_N16_vs_H4L0", "R_N16_top3", "H4L0_fixed0123"),
            ("R_C16_vs_rand56", "R_C16_top3", "R0_rand56_mean"),
            ("R_N_simple_vs_rand56", "R_N_simple_top3", "R0_rand56_mean"),
            ("R_N_mean_vs_rand56", "R_N_mean_top3", "R0_rand56_mean"),
            ("R_X_vs_rand56", "R_X_top3", "R0_rand56_mean"),
            ("R_pair_vs_rand56", "R_pair_top3", "R0_rand56_mean"),
            ("R_P_upper_vs_rand56", "R_P_top3", "R0_rand56_mean"),
            ("R_oracle_opportunity", "R_oracle56", "R0_rand56_mean"),
        ]
        for role, ma, mb in pairs_to_test:
            bt = paired_block_bootstrap(tpr1_m[ma], tpr1_m[mb], f"R53_{model}_{role}_tpr1", n_boot=10000, scale=100.0)
            ba = paired_block_bootstrap(auc_m[ma], auc_m[mb], f"R53_{model}_{role}_auc", n_boot=10000, scale=1.0)
            contrast_rows.append({
                "model": model, "role": role, "method_a": ma, "method_b": mb, "n_blocks": n_blks,
                "mean_a_tpr1": round(float(np.mean(tpr1_m[ma])), 6),
                "mean_b_tpr1": round(float(np.mean(tpr1_m[mb])), 6),
                "delta_tpr1_pp": round(bt["point_diff"], 4),
                "ci95_lo_pp": round(bt["ci95_lo"], 4), "ci95_hi_pp": round(bt["ci95_hi"], 4),
                "ci975_lo_pp": round(bt["ci975_lo"], 4), "ci975_hi_pp": round(bt["ci975_hi"], 4),
                "loo_min_pp": round(bt["loo_min"], 4), "loo_max_pp": round(bt["loo_max"], 4),
                "top2_share": round(bt["top2_share"], 4) if bt["top2_share"] is not None else "",
                "wins_ties_losses": f"{bt['wins']}/{bt['ties']}/{bt['losses']}",
                "delta_auc": round(ba["point_diff"], 6),
                "mean_col_spearman_rn16": round(float(np.mean(spearmans_rn16)), 4) if (role in ("R_primary", "R_replication") and spearmans_rn16) else "",
                "primary_rule_pass": str(bool(bt["ci975_lo"] > 0.0)) if role == "R_primary" else "",
            })

        # J 2x2 interaction summary
        i_tpr = [(j_tpr["Y11"][i] - j_tpr["Y01"][i]) - (j_tpr["Y10"][i] - j_tpr["Y00"][i]) for i in range(n_blks)]
        b_p = paired_block_bootstrap(j_tpr["Y10"], j_tpr["Y00"], f"J_{model}_P", 10000, 100.0)
        b_r = paired_block_bootstrap(j_tpr["Y01"], j_tpr["Y00"], f"J_{model}_R", 10000, 100.0)
        b_both = paired_block_bootstrap(j_tpr["Y11"], j_tpr["Y00"], f"J_{model}_both", 10000, 100.0)
        b_int = paired_block_bootstrap(i_tpr, np.zeros(n_blks), f"J_{model}_I", 10000, 100.0)
        j_rows.append({
            "model": model, "budget_cfg": "H3L0" if not use_low else "H3L1", "n_blocks": n_blks,
            "Y00_rand_P0": round(float(np.mean(j_tpr["Y00"])), 6),
            "Y10_rand_PRidge": round(float(np.mean(j_tpr["Y10"])), 6),
            "Y01_RN16_P0": round(float(np.mean(j_tpr["Y01"])), 6),
            "Y11_RN16_PRidge": round(float(np.mean(j_tpr["Y11"])), 6),
            "effect_P_pp": round(b_p["point_diff"], 4), "effect_P_ci95": f"[{b_p['ci95_lo']:.2f}, {b_p['ci95_hi']:.2f}]",
            "effect_R_pp": round(b_r["point_diff"], 4), "effect_R_ci95": f"[{b_r['ci95_lo']:.2f}, {b_r['ci95_hi']:.2f}]",
            "effect_both_pp": round(b_both["point_diff"], 4), "effect_both_ci95": f"[{b_both['ci95_lo']:.2f}, {b_both['ci95_hi']:.2f}]",
            "interaction_I_pp": round(b_int["point_diff"], 4),
            "interaction_I_ci95_lo": round(b_int["ci95_lo"], 4), "interaction_I_ci95_hi": round(b_int["ci95_hi"], 4),
        })

    if per_block_rows:
        atomic_write_csv(tables_dir / "r5_530000_per_block.csv", list(per_block_rows[0].keys()), per_block_rows)
    if method_rows:
        atomic_write_csv(tables_dir / "r5_530000_method_summary.csv", list(method_rows[0].keys()), method_rows)
    if contrast_rows:
        atomic_write_csv(tables_dir / "r5_530000_contrasts.csv", list(contrast_rows[0].keys()), contrast_rows)
    if parity_rows:
        atomic_write_csv(tables_dir / "r5_cache_vs_native_parity.csv", list(parity_rows[0].keys()), parity_rows)
    if j_rows:
        atomic_write_csv(tables_dir / "j1_interaction_2x2.csv", list(j_rows[0].keys()), j_rows)
    if col_scatter_rows:
        atomic_write_csv(tables_dir / "r5_col_pred_vs_true.csv", list(col_scatter_rows[0].keys()), col_scatter_rows)
    return {"contrasts": contrast_rows, "j_rows": j_rows}


# ---- 3. Phase G: 550000 Dynamic Confirmation ----

def analyze_g_550000(out_dir: Path) -> Dict[str, Any]:
    """Analyze 550000 reliability-gated early-exit runs: false exits, severe incidents, rescues, and exact permutation baseline."""
    run_55 = out_dir / "runs" / "dyn_550000"
    tables_dir = out_dir / "tables"

    methods = ["H3L1", "F1_r5", "G_main", "G_min2", "G_guard", "G_X", "G_random_disable", "H3L0", "H2L0", "H4L0", "forced_continue"]
    summary_rows: List[Dict[str, Any]] = []
    block_rows: List[Dict[str, Any]] = []
    contrast_rows: List[Dict[str, Any]] = []

    for model in ("sd20", "sd14"):
        blks = sorted(run_55.glob(f"G55_{model}_b*.npz"))
        if not blks:
            continue
        n_blks = len(blks)

        by_m: Dict[str, Dict[str, List[float]]] = {
            m: {"tpr1": [], "auc": [], "ms": [], "probes": [], "exit": [], "missed_exit_own": [], "missed_exit_ref": [], "severe": [], "disabled": []}
            for m in methods
        }

        for p in blks:
            b = int(p.stem.split("_b")[1])
            d = np.load(p, allow_pickle=False)
            y = d["labels"].astype(np.int64)
            pos = (y == 1)
            sc_ref = d["score__H3L1"].astype(np.float64)
            bm_ref = compute_binary_summary(y, sc_ref, 0.01)
            det_ref = (sc_ref >= bm_ref["threshold"]) if bm_ref["threshold"] is not None else np.zeros(len(y), dtype=bool)

            for m in methods:
                if f"score__{m}" not in d.files:
                    continue
                sc = d[f"score__{m}"].astype(np.float64)
                ex = d[f"exited__{m}"].astype(bool)
                bm = compute_binary_summary(y, sc, 0.01)
                det_own = (sc >= bm["threshold"]) if bm["threshold"] is not None else np.zeros(len(y), dtype=bool)
                det_at_ref = (sc >= bm_ref["threshold"]) if bm_ref["threshold"] is not None else np.zeros(len(y), dtype=bool)
                miss_own = int(np.sum(pos & det_ref & (~det_own) & ex))
                miss_ref = int(np.sum(pos & det_ref & (~det_at_ref) & ex))
                sev = int((bm_ref["strict_tpr"] - bm["strict_tpr"]) >= 0.10)
                by_m[m]["tpr1"].append(bm["strict_tpr"])
                by_m[m]["auc"].append(bm["auc"])
                by_m[m]["ms"].append(float(d[f"probe_ms__{m}"].mean()))
                by_m[m]["probes"].append(float(d[f"probes__{m}"].mean()))
                by_m[m]["exit"].append(float(ex.mean()))
                by_m[m]["missed_exit_own"].append(miss_own)
                by_m[m]["missed_exit_ref"].append(miss_ref)
                by_m[m]["severe"].append(sev)
                by_m[m]["disabled"].append(int(ex.sum() == 0))

            block_rows.append({
                "model": model, "block": b,
                "H3L1_tpr1": round(by_m["H3L1"]["tpr1"][-1], 6),
                "F1_r5_tpr1": round(by_m["F1_r5"]["tpr1"][-1], 6),
                "G_main_tpr1": round(by_m["G_main"]["tpr1"][-1], 6),
                "H3L0_tpr1": round(by_m["H3L0"]["tpr1"][-1], 6),
                "F1_missed_exit_own": by_m["F1_r5"]["missed_exit_own"][-1],
                "G_main_missed_exit_own": by_m["G_main"]["missed_exit_own"][-1],
                "G_main_disabled": by_m["G_main"]["disabled"][-1],
                "F1_severe_ge10pp": by_m["F1_r5"]["severe"][-1],
                "G_main_severe_ge10pp": by_m["G_main"]["severe"][-1],
            })

        # Matched-count random permutation expectation for G_main (exact!)
        k_dis = int(sum(by_m["G_main"]["disabled"]))
        perm_tpr_mean, perm_miss_mean = "", ""
        if n_blks > 0:
            # Expected value over all C(n, k_dis) subsets of disabled blocks is simply linear combination!
            p_dis = k_dis / float(n_blks)
            perm_tpr_mean = round(p_dis * float(np.mean(by_m["H3L1"]["tpr1"])) + (1.0 - p_dis) * float(np.mean(by_m["F1_r5"]["tpr1"])), 6)
            perm_miss_mean = round((1.0 - p_dis) * float(sum(by_m["F1_r5"]["missed_exit_own"])), 2)

        for m in methods:
            if not by_m[m]["tpr1"]:
                continue
            ts = compute_unit_tail_stats(by_m[m]["tpr1"])
            summary_rows.append({
                "model": model, "method": m, "n_blocks": len(by_m[m]["tpr1"]),
                "mean_tpr1": round(ts["mean"], 6), "p10_tpr1": round(ts["p10"], 6),
                "worst10_mean_tpr1": round(ts["worst10_mean"], 6),
                "mean_auc": round(float(np.mean(by_m[m]["auc"])), 6),
                "mean_probe_ms": round(float(np.mean(by_m[m]["ms"])), 3),
                "mean_probes": round(float(np.mean(by_m[m]["probes"])), 3),
                "mean_exit_rate": round(float(np.mean(by_m[m]["exit"])), 4),
                "disabled_frac": round(float(np.mean(by_m[m]["disabled"])), 4),
                "total_missed_exit_own_th": int(sum(by_m[m]["missed_exit_own"])),
                "total_missed_exit_ref_th": int(sum(by_m[m]["missed_exit_ref"])),
                "severe_incidents_ge10pp": int(sum(by_m[m]["severe"])),
                "matched_perm_expected_tpr1": perm_tpr_mean if m == "G_main" else "",
                "matched_perm_expected_missed": perm_miss_mean if m == "G_main" else "",
            })

        for role, ma, mb in (
            ("F1_r5_vs_H3L1", "F1_r5", "H3L1"),
            ("G_main_vs_H3L1", "G_main", "H3L1"),
            ("G_main_vs_F1_r5", "G_main", "F1_r5"),
            ("G_main_vs_random_disable", "G_main", "G_random_disable"),
            ("G_main_vs_H3L0", "G_main", "H3L0"),
            ("G_guard_vs_F1_r5", "G_guard", "F1_r5"),
            ("G_X_vs_F1_r5", "G_X", "F1_r5"),
        ):
            if not by_m[ma]["tpr1"] or not by_m[mb]["tpr1"]:
                continue
            bt = paired_block_bootstrap(by_m[ma]["tpr1"], by_m[mb]["tpr1"], f"G55_{model}_{role}_tpr", 10000, 100.0)
            bl = paired_latency_savings_bootstrap(by_m[ma]["ms"], by_m[mb]["ms"], f"G55_{model}_{role}_ms", 10000)
            contrast_rows.append({
                "model": model, "role": role, "method_a": ma, "method_b": mb, "n_blocks": len(by_m[ma]["tpr1"]),
                "delta_tpr1_pp": round(bt["point_diff"], 4),
                "ci95_lo_pp": round(bt["ci95_lo"], 4), "ci95_hi_pp": round(bt["ci95_hi"], 4),
                "ci975_lo_pp": round(bt["ci975_lo"], 4), "ci975_hi_pp": round(bt["ci975_hi"], 4),
                "probe_lat_savings_pct": round(bl["point_savings_pct"], 2),
                "probe_lat_ci95_lo_pct": round(bl["ci95_lo_pct"], 2), "probe_lat_ci95_hi_pct": round(bl["ci95_hi_pct"], 2),
            })

    if summary_rows:
        atomic_write_csv(tables_dir / "g2_550000_method_summary.csv", list(summary_rows[0].keys()), summary_rows)
    if block_rows:
        atomic_write_csv(tables_dir / "g2_550000_per_block.csv", list(block_rows[0].keys()), block_rows)
    if contrast_rows:
        atomic_write_csv(tables_dir / "g2_550000_contrasts.csv", list(contrast_rows[0].keys()), contrast_rows)
    return {"summary": summary_rows, "contrasts": contrast_rows}


# ---- 4. Cost Amortization & Break-Even Analysis (§9) ----

def analyze_cost_amortization(out_dir: Path) -> Dict[str, Any]:
    """Compute amortized E2E latency across Q in {1,10,100,128,500,1000,10000} using real measured screening + E2E times."""
    bench_dir = out_dir / "bench"
    run_53 = out_dir / "runs" / "main_530000"
    run_55 = out_dir / "runs" / "dyn_550000"
    tables_dir = out_dir / "tables"

    q_grid = [1, 10, 100, 128, 500, 1000, 10000]
    rows: List[Dict[str, Any]] = []
    breakeven_rows: List[Dict[str, Any]] = []

    for model in ("sd20", "sd14"):
        # Prefer final512 benchmark if available, fallback to dev128
        b_path = bench_dir / f"e2e_final512_{model}_summary.json"
        if not b_path.exists():
            b_path = bench_dir / f"e2e_dev128_{model}_summary.json"
        if not b_path.exists():
            continue
        bench = strict_load_json(b_path)
        ms_m = bench["methods"]

        # Measured screening times from 530000 & 550000 metas
        m53_metas = [strict_load_json(p) for p in sorted(run_53.glob(f"M53_{model}_b*.meta.json"))]
        m55_metas = [strict_load_json(p) for p in sorted(run_55.glob(f"G55_{model}_b*.meta.json"))]
        a16_8col_ms = float(np.mean([m["anchor16_8col_ms"] for m in m53_metas])) if m53_metas else 0.0
        ru_8col_ms = float(np.mean([m["ru_8col_ms"] for m in m53_metas])) if m53_metas else 0.0
        a16_2col_ms = float(np.mean([m["anchor16_2col_ms"] for m in m55_metas])) if m55_metas else (0.25 * a16_8col_ms)

        # Observed G_main disable rate
        dis_rate = float(np.mean([1.0 if m["g_decisions"]["g_main_disable_exit"] else 0.0 for m in m55_metas])) if m55_metas else 0.25
        g_main_req_ms = dis_rate * ms_m["H3L1_P0"]["mean_e2e_ms"] + (1.0 - dis_rate) * ms_m["F1_r5_P0"]["mean_e2e_ms"]

        strategies = [
            ("H3L0_static", 0.0, ms_m["H3L0_P0"]["mean_e2e_ms"], 3.0, 0.0),
            ("H3L0_P_Ridge", 0.0, ms_m["H3L0_P_Ridge"]["mean_e2e_ms"], 3.0, 0.0),
            ("H3L1_static", 0.0, ms_m["H3L1_P0"]["mean_e2e_ms"], 4.0, 0.0),
            ("H3L1_P_Ridge", 0.0, ms_m["H3L1_P_Ridge"]["mean_e2e_ms"], 4.0, 0.0),
            ("H4L0_static", 0.0, ms_m["H4L0_P0"]["mean_e2e_ms"], 4.0, 0.0),
            ("R_N16_H3L0", a16_8col_ms, ms_m["H3L0_P0"]["mean_e2e_ms"], 3.0, 128.0),
            ("R_U_H3L0", ru_8col_ms, ms_m["H3L0_P0"]["mean_e2e_ms"], 3.0, 4.0),
            ("F1_r5_dynamic", 0.0, ms_m["F1_r5_P0"]["mean_e2e_ms"], ms_m["F1_r5_P0"]["mean_probes"], 0.0),
            ("G_main_dynamic", a16_2col_ms, g_main_req_ms, dis_rate * 4.0 + (1.0 - dis_rate) * ms_m["F1_r5_P0"]["mean_probes"], 32.0),
        ]
        for sname, screen_ms, req_ms, req_probes, screen_probes in strategies:
            for Q in q_grid:
                amort_ms = (screen_ms / Q) + req_ms
                amort_probes = (screen_probes / Q) + req_probes
                rows.append({
                    "model": model, "strategy": sname, "reuse_Q": Q,
                    "screen_ms": round(screen_ms, 2), "req_e2e_ms": round(req_ms, 3),
                    "amortized_e2e_ms": round(amort_ms, 3),
                    "amortized_probes": round(amort_probes, 3),
                    "bench_source": b_path.name,
                })

        # Break-even Q: R_N16_H3L0 vs H4L0_static, and G_main_dynamic vs H3L1_static
        for comp_name, s_ms, r_a, r_b in (
            ("R_N16_H3L0_vs_H4L0_static", a16_8col_ms, ms_m["H3L0_P0"]["mean_e2e_ms"], ms_m["H4L0_P0"]["mean_e2e_ms"]),
            ("G_main_vs_H3L1_static", a16_2col_ms, g_main_req_ms, ms_m["H3L1_P0"]["mean_e2e_ms"]),
        ):
            denom = r_b - r_a
            be_q = (s_ms / denom) if denom > 1e-6 else None
            breakeven_rows.append({
                "model": model, "comparison": comp_name,
                "screen_ms": round(s_ms, 2),
                "req_a_ms": round(r_a, 3), "req_b_ms": round(r_b, 3),
                "per_req_saving_ms": round(denom, 3),
                "breakeven_Q": round(be_q, 1) if be_q is not None else "NO_SPEED_BREAKEVEN",
            })

    if rows:
        atomic_write_csv(tables_dir / "c9_cost_amortization.csv", list(rows[0].keys()), rows)
    if breakeven_rows:
        atomic_write_csv(tables_dir / "c9_breakeven_summary.csv", list(breakeven_rows[0].keys()), breakeven_rows)
    return {"amortization": rows, "breakeven": breakeven_rows}


def run_all_cpu_analyses(out_dir: Path) -> Dict[str, Any]:
    role_manifest = strict_load_json(out_dir / "role_manifest.json")
    frozen_p = strict_load_json(out_dir / "provenance" / "frozen_p_models.json")
    out: Dict[str, Any] = {}
    out["p_old"] = analyze_p_old_labels(out_dir, role_manifest, frozen_p)
    out["p_ext"] = analyze_p_external_transfer(out_dir, role_manifest, frozen_p)
    out["r_j"] = analyze_r_and_j_530000(out_dir, role_manifest, frozen_p)
    out["g"] = analyze_g_550000(out_dir)
    out["cost"] = analyze_cost_amortization(out_dir)
    return out
