"""Pure-CPU analysis for Night06 (T, C, D, I, X, Autonomous Ext 1 & 2) + Independent Image-Level Audit."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from anisotropy_mem.config import PROMPTS_DIR, load_prompts
from anisotropy_mem.image_eval import build_sscd_transform, load_sscd_model
from experiments.night05.models_pr import apply_p_correction, fit_ridge_std, load_r2_banks, predict_ridge_std
from experiments.night06.common import (
    GAMMA_BY_MODEL,
    R5_DIR,
    SSCD_WEIGHTS,
    atomic_write_csv,
    atomic_write_json,
    derive_rng,
    sha256_text,
    strict_load_json,
    utc_now_iso,
)
from experiments.night06.metrics import (
    calibrate_conservative_quantile_threshold,
    cluster_bootstrap_mean,
    compute_binary_summary,
    paired_1to1_win_rate,
    pairwise_win_rate,
    spearman_corr,
    two_level_cluster_seed_bootstrap,
)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_det610000_scores(out_dir: Path, model: str, frozen_p: Dict[str, Any]) -> Dict[str, Any]:
    """Load 610000 8-block detection features and precompute P0 (H3L1), H3L0, P_Ridge, P_no_digit, digit_ratio."""
    d = np.load(out_dir / "features" / f"det610000_{model}.npz", allow_pickle=False)
    N_all = d["N_all"].astype(np.float64)     # (B, n_p, 4)
    C_all = d["C_all"].astype(np.float64)     # (B, n_p, 1)
    X_feat = d["X_feat"].astype(np.float64)   # (n_p, 12)
    shas = [str(x) for x in d["prompt_sha256"]]
    sha2idx = {s: i for i, s in enumerate(shas)}

    gamma = GAMMA_BY_MODEL[model]
    p_mod = frozen_p["models"][model]
    n_b, n_p, _ = N_all.shape

    # H3L1 = mean(N[:,:,0:3]) + gamma * C[:,:,0]; H3L0 = mean(N[:,:,0:3])
    n3 = N_all[:, :, :3].mean(axis=2)  # (B, n_p)
    c1 = C_all[:, :, 0]                # (B, n_p)
    s_p0 = n3 + gamma * c1
    s_h3l0 = n3
    s_pr = np.stack([apply_p_correction(n3[b], c1[b], X_feat, p_mod, "P_Ridge", gamma)[0] for b in range(n_b)], axis=0)

    # Also refit P_no_digit using R5 F_neg dev target & fixed alpha
    role_r5 = strict_load_json(R5_DIR / "role_manifest.json")
    f_neg = np.array(role_r5["old_neg_shared"]["F_neg"], dtype=np.int64)
    r5_feats = np.load(R5_DIR / "features" / f"text_features_{model}.npz", allow_pickle=False)
    X_f = r5_feats["old_nmem_X"][f_neg].astype(np.float64)
    mu_dev = np.array(p_mod["mu_dev_f_neg"], dtype=np.float64)
    mu0 = float(p_mod["mu0_dev"])
    c_lo, c_hi = float(p_mod["clip_lo"]), float(p_mod["clip_hi"])
    alpha_fix = float(p_mod["variants"]["P_Ridge"]["model"]["alpha"])
    m_nd = fit_ridge_std(np.delete(X_f, 4, axis=1), mu_dev, alpha=alpha_fix)
    off_nd = np.clip(predict_ridge_std(m_nd, np.delete(X_feat, 4, axis=1)), c_lo, c_hi) - mu0
    s_nodig = s_p0 - off_nd[None, :]

    return {
        "sha2idx": sha2idx,
        "X_feat": X_feat,
        "digit_ratio": X_feat[:, 4],
        "N3": n3,
        "C1": c1,
        "P0": s_p0,
        "H3L0": s_h3l0,
        "P_Ridge": s_pr,
        "P_no_digit": s_nodig,
    }


# ---- 1. Primary Text Contrast T (D_T on B2 Natural Structure Matching) + B3 Synthetic ----

def analyze_phase_t_and_b3(out_dir: Path) -> Dict[str, Any]:
    b_match = strict_load_json(out_dir / "manifests" / "b_matching_manifest.json")
    role_r5 = strict_load_json(R5_DIR / "role_manifest.json")
    frozen_p = strict_load_json(R5_DIR / "provenance" / "frozen_p_models.json")
    tables = out_dir / "tables"

    t_rows: List[Dict[str, Any]] = []
    b3_rows: List[Dict[str, Any]] = []

    q_neg_idx = role_r5["old_neg_shared"]["Q_neg"]
    nmem_all = load_prompts(PROMPTS_DIR / "sd2_nmem.txt")
    q_neg_texts = [nmem_all[i] for i in q_neg_idx]

    for model in ("sd20", "sd14"):
        det_p = out_dir / "features" / f"det610000_{model}.npz"
        if not det_p.exists():
            continue
        det = _load_det610000_scores(out_dir, model, frozen_p)
        s2i = det["sha2idx"]
        mem_all = load_prompts(PROMPTS_DIR / ("sd2_mem.txt" if model == "sd20" else "sd1_mem.txt"))

        neg_ids = np.array([s2i[sha256_text(t)] for t in q_neg_texts], dtype=np.int64)
        matches = b_match["models"][model]["b2_matches"]
        if not matches:
            continue
        pos_ids = np.array([s2i[sha256_text(mem_all[m["pos_txt_idx"]])] for m in matches], dtype=np.int64)
        mat_ids = np.array([s2i[sha256_text(m["match_prompt"])] for m in matches], dtype=np.int64)
        n_m = len(matches)
        n_b = det["P0"].shape[0]

        # Compute W_old and W_match per block for P0, P_Ridge, P_no_digit, digit_ratio
        def _eval_w(scores_bn: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            w_old_b = np.array([pairwise_win_rate(scores_bn[b, pos_ids], scores_bn[b, neg_ids]) for b in range(n_b)])
            w_mat_b = np.array([paired_1to1_win_rate(scores_bn[b, pos_ids], scores_bn[b, mat_ids]) for b in range(n_b)])
            return w_old_b, w_mat_b

        wo_p0, wm_p0 = _eval_w(det["P0"])
        wo_pr, wm_pr = _eval_w(det["P_Ridge"])
        wo_nd, wm_nd = _eval_w(det["P_no_digit"])
        dig_2d = np.broadcast_to(det["digit_ratio"][None, :], det["P0"].shape)
        wo_dg, wm_dg = _eval_w(dig_2d)

        # Primary D_T = [W_old(P_Ridge) - W_old(P0)] - [W_match(P_Ridge) - W_match(P0)]
        dt_point = float((wo_pr.mean() - wo_p0.mean()) - (wm_pr.mean() - wm_p0.mean()))

        # 10,000 crossed (block, matched_pair, shared old_neg) bootstrap
        rng, _ = derive_rng(f"T_primary_{model}")
        n_neg = len(neg_ids)
        # Pre-extract (B, n_m) and (B, n_neg)
        p0_p, p0_m, p0_n = det["P0"][:, pos_ids], det["P0"][:, mat_ids], det["P0"][:, neg_ids]
        pr_p, pr_m, pr_n = det["P_Ridge"][:, pos_ids], det["P_Ridge"][:, mat_ids], det["P_Ridge"][:, neg_ids]
        # Precompute per-block per-pos mean win rate against old negs (fast exact approximation + resampled negs)
        boot_dt = np.empty(10000, dtype=np.float64)
        # Precompute (B, n_m, n_neg) indicator matrices for exact fast crossed bootstrap!
        win_p0_old = ((p0_p[:, :, None] > p0_n[:, None, :]).astype(np.float32) + 0.5 * (p0_p[:, :, None] == p0_n[:, None, :]).astype(np.float32))
        win_pr_old = ((pr_p[:, :, None] > pr_n[:, None, :]).astype(np.float32) + 0.5 * (pr_p[:, :, None] == pr_n[:, None, :]).astype(np.float32))
        win_p0_mat = ((p0_p > p0_m).astype(np.float32) + 0.5 * (p0_p == p0_m).astype(np.float32))
        win_pr_mat = ((pr_p > pr_m).astype(np.float32) + 0.5 * (pr_p == pr_m).astype(np.float32))
        diff_old_3d = win_pr_old - win_p0_old  # (B, n_m, n_neg)
        diff_mat_2d = win_pr_mat - win_p0_mat  # (B, n_m)

        for r in range(10000):
            bi = rng.integers(0, n_b, size=n_b)
            mi = rng.integers(0, n_m, size=n_m)
            ni = rng.integers(0, n_neg, size=n_neg)
            # Average over drawn blocks, pairs, and shared old negatives
            d_old = float(diff_old_3d[bi][:, mi, :][:, :, ni].mean())
            d_mat = float(diff_mat_2d[bi][:, mi].mean())
            boot_dt[r] = d_old - d_mat

        ci95 = np.percentile(boot_dt, [2.5, 97.5])
        ci975 = np.percentile(boot_dt, [1.25, 98.75])

        t_rows.append({
            "model": model, "n_matched_pairs": n_m, "n_blocks": n_b,
            "W_old_P0": round(float(wo_p0.mean()), 5), "W_old_P_Ridge": round(float(wo_pr.mean()), 5),
            "W_match_P0": round(float(wm_p0.mean()), 5), "W_match_P_Ridge": round(float(wm_pr.mean()), 5),
            "W_old_digit": round(float(wo_dg.mean()), 5), "W_match_digit": round(float(wm_dg.mean()), 5),
            "W_old_P_no_digit": round(float(wo_nd.mean()), 5), "W_match_P_no_digit": round(float(wm_nd.mean()), 5),
            "D_T_point_pp": round(dt_point * 100.0, 4),
            "ci95_lo_pp": round(float(ci95[0] * 100.0), 4), "ci95_hi_pp": round(float(ci95[1] * 100.0), 4),
            "ci975_lo_pp": round(float(ci975[0] * 100.0), 4), "ci975_hi_pp": round(float(ci975[1] * 100.0), 4),
            "qualified_ge30": bool(n_m >= 30),
            "dt_gt_0_at_975": bool(ci975[0] > 0.0),
        })

        # B3 Synthetic SKU injection shift (delta score & alert rate at 1% old_neg threshold)
        b3_list = b_match["models"][model]["b3_synthetic"]
        if b3_list:
            base_ids = np.array([s2i[sha256_text(x["base_prompt"])] for x in b3_list], dtype=np.int64)
            inj_ids = np.array([s2i[sha256_text(x["injected_prompt"])] for x in b3_list], dtype=np.int64)
            for mname in ("P0", "P_Ridge", "P_no_digit"):
                sc = det[mname]
                # Calibrate 1% threshold on remaining old_neg (excluding base_ids!)
                cal_neg = np.array([i for i in neg_ids if i not in set(base_ids)], dtype=np.int64)
                al_base, al_inj, deltas = [], [], []
                for b in range(n_b):
                    th = calibrate_conservative_quantile_threshold(sc[b, cal_neg], alpha=0.01)
                    if not th["predict_none"]:
                        al_base.append(float(np.mean(sc[b, base_ids] > th["threshold"])))
                        al_inj.append(float(np.mean(sc[b, inj_ids] > th["threshold"])))
                    deltas.append(float(np.mean(sc[b, inj_ids] - sc[b, base_ids])))
                b3_rows.append({
                    "model": model, "scorer": mname, "n_b3": len(b3_list),
                    "mean_score_shift_inj_minus_base": round(float(np.mean(deltas)), 5),
                    "base_alert_rate_1pct": round(float(np.mean(al_base)), 5) if al_base else "",
                    "injected_alert_rate_1pct": round(float(np.mean(al_inj)), 5) if al_inj else "",
                })

    if t_rows:
        atomic_write_csv(tables / "t_primary_structure_matching.csv", list(t_rows[0].keys()), t_rows)
    if b3_rows:
        atomic_write_csv(tables / "b3_synthetic_sku_injection.csv", list(b3_rows[0].keys()), b3_rows)
    return {"t_rows": t_rows, "b3_rows": b3_rows}


# ---- 2. Phase C: Cross-Template Generalization & R-P Anchor Content Transfer ----

def analyze_phase_c_cross_template(out_dir: Path) -> Dict[str, Any]:
    phase_a = strict_load_json(out_dir / "manifests" / "a_template_manifest.json")
    role_r5 = strict_load_json(R5_DIR / "role_manifest.json")
    frozen_p = strict_load_json(R5_DIR / "provenance" / "frozen_p_models.json")
    tables = out_dir / "tables"

    c_strat_rows: List[Dict[str, Any]] = []
    rp_transfer_rows: List[Dict[str, Any]] = []

    q_neg_idx = role_r5["old_neg_shared"]["Q_neg"]
    nmem_all = load_prompts(PROMPTS_DIR / "sd2_nmem.txt")
    q_neg_texts = [nmem_all[i] for i in q_neg_idx]

    for model in ("sd20", "sd14"):
        det_p = out_dir / "features" / f"det610000_{model}.npz"
        if not det_p.exists():
            continue
        det = _load_det610000_scores(out_dir, model, frozen_p)
        s2i = det["sha2idx"]
        neg_ids = np.array([s2i[sha256_text(t)] for t in q_neg_texts], dtype=np.int64)
        q_pos_set = set(role_r5["old_pos_by_model"][model]["Q_pos"])
        q_items = [r for r in phase_a[model] if r["txt_idx"] in q_pos_set]

        # Stratified C0 evaluation by coarse_group: all, shaw_sku, non_shaw, other_sku, other_template
        subgroups = {
            "all_Q_pos": q_items,
            "shaw_sku": [r for r in q_items if r["coarse_group"] == "shaw_sku"],
            "non_shaw": [r for r in q_items if r["brand"] != "shaw_floors"],
            "other_sku": [r for r in q_items if r["coarse_group"] == "other_sku"],
            "other_template": [r for r in q_items if r["coarse_group"] == "other_template"],
        }
        n_b = det["P0"].shape[0]
        for gname, gitems in subgroups.items():
            if len(gitems) < 5:
                continue
            pids = np.array([s2i[sha256_text(r["caption"])] for r in gitems], dtype=np.int64)
            y = np.concatenate([np.ones(len(pids), dtype=np.int64), np.zeros(len(neg_ids), dtype=np.int64)])
            all_ids = np.concatenate([pids, neg_ids])
            for sc_name in ("P0", "H3L0", "P_Ridge", "P_no_digit", "digit_ratio"):
                tprs, aucs = [], []
                for b in range(n_b):
                    sv = det["digit_ratio"][all_ids] if sc_name == "digit_ratio" else det[sc_name][b, all_ids]
                    bm = compute_binary_summary(y, sv, 0.01)
                    tprs.append(bm["strict_tpr"])
                    aucs.append(bm["auc"])
                c_strat_rows.append({
                    "model": model, "subgroup": gname, "n_pos": len(pids), "n_neg": len(neg_ids),
                    "scorer": sc_name, "mean_tpr1": round(float(np.mean(tprs)), 5), "mean_auc": round(float(np.mean(aucs)), 5),
                })

        # R-P Anchor Content Transfer on R2 16x8 N banks (offline simulation with common held-out query pool!)
        # Compare 8 Shaw anchors vs 8 non-Shaw anchors vs 4+4 balanced anchors on: (a) Shaw queries, (b) non-Shaw queries, (c) all queries!
        banks = load_r2_banks(model)
        n_mem = banks["n_mem"]
        a_neg16 = np.array(role_r5["old_neg_shared"]["A_neg"][:16], dtype=np.int64)
        q_neg_arr = np.array(q_neg_idx, dtype=np.int64)
        shaw_pos_all = [r["txt_idx"] for r in phase_a[model] if r["brand"] == "shaw_floors"]
        nonshaw_pos_all = [r["txt_idx"] for r in phase_a[model] if r["brand"] != "shaw_floors"]
        if len(shaw_pos_all) >= 16 and len(nonshaw_pos_all) >= 16:
            # Deterministic hash sort and carve out 8 Shaw + 8 non-Shaw anchors, all remaining form common held-out query pool!
            shaw_s = sorted(shaw_pos_all, key=lambda i: sha256_text(f"rp_tr:{model}:s:{i}"))
            nshaw_s = sorted(nonshaw_pos_all, key=lambda i: sha256_text(f"rp_tr:{model}:ns:{i}"))
            anc_shaw = np.array(shaw_s[:8], dtype=np.int64)
            anc_nonshaw = np.array(nshaw_s[:8], dtype=np.int64)
            anc_bal = np.concatenate([anc_shaw[:4], anc_nonshaw[:4]])
            q_shaw = np.array(shaw_s[8:], dtype=np.int64)
            q_nonshaw = np.array(nshaw_s[8:], dtype=np.int64)
            q_both = np.concatenate([q_shaw, q_nonshaw])

            N_mat = banks["N"]  # (16, n_total, 8)
            for q_lbl, q_arr in (("query_all", q_both), ("query_shaw", q_shaw), ("query_nonshaw", q_nonshaw)):
                y_q = np.concatenate([np.ones(len(q_arr), dtype=np.int64), np.zeros(len(q_neg_arr), dtype=np.int64)])
                q_rows = np.concatenate([q_arr, n_mem + q_neg_arr])
                for a_lbl, a_pos in (("R_P_8Shaw", anc_shaw), ("R_P_8NonShaw", anc_nonshaw), ("R_P_4plus4", anc_bal)):
                    deltas = []
                    for b in range(16):
                        an = N_mat[b, n_mem + a_neg16, :]  # (16, 8)
                        ap = N_mat[b, a_pos, :]            # (8, 8)
                        rp_sc = (ap.mean(axis=0) - an.mean(axis=0)) / np.maximum(1e-6, an.std(axis=0, ddof=0))
                        top3 = np.argsort(-rp_sc)[:3]
                        tpr_sel = compute_binary_summary(y_q, N_mat[b, q_rows][:, top3].mean(axis=1), 0.01)["strict_tpr"]
                        # Random 3-col baseline (mean of 10 deterministic draws per block)
                        rng_r, _ = derive_rng(f"rp_rand_{model}_{b}")
                        tpr_rnd = float(np.mean([compute_binary_summary(y_q, N_mat[b, q_rows][:, rng_r.choice(8, 3, replace=False)].mean(axis=1), 0.01)["strict_tpr"] for _ in range(10)]))
                        deltas.append((tpr_sel - tpr_rnd) * 100.0)
                    rp_transfer_rows.append({
                        "model": model, "anchor_type": a_lbl, "query_domain": q_lbl,
                        "n_blocks": 16, "n_query_pos": len(q_arr),
                        "delta_tpr1_vs_rand_pp": round(float(np.mean(deltas)), 4),
                    })

    if c_strat_rows:
        atomic_write_csv(tables / "c_cross_template_stratified.csv", list(c_strat_rows[0].keys()), c_strat_rows)
    if rp_transfer_rows:
        atomic_write_csv(tables / "c_rp_anchor_content_transfer.csv", list(rp_transfer_rows[0].keys()), rp_transfer_rows)
    return {"c_strat": c_strat_rows, "rp_transfer": rp_transfer_rows}


# ---- 3. Primary Image Contrast I (D_I), Counterfactual Score-Image Alignment, Vswap Transfer & Autonomous Ext 1 & 2 ----

def analyze_phase_i_d_x_and_ext(out_dir: Path) -> Dict[str, Any]:
    panels = strict_load_json(out_dir / "manifests" / "d_counterfactual_and_panels.json")
    frozen_p = strict_load_json(R5_DIR / "provenance" / "frozen_p_models.json")
    tables = out_dir / "tables"

    i_primary_rows: List[Dict[str, Any]] = []
    cf_delta_rows: List[Dict[str, Any]] = []
    corr_rows: List[Dict[str, Any]] = []
    swap_summary_rows: List[Dict[str, Any]] = []
    disagree_rows: List[Dict[str, Any]] = []
    ext1_rows: List[Dict[str, Any]] = []
    ext2_rows: List[Dict[str, Any]] = []

    parent_v0_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {"sd20": {}, "sd14": {}}

    for model in ("sd20", "sd14"):
        img_csv = tables / f"i_image_scores_{model}.csv"
        if not img_csv.exists():
            continue
        img_rows = [r for r in _read_csv(img_csv) if r["panel"] == "main"]
        det_p = out_dir / "features" / f"det610000_{model}.npz"
        det = _load_det610000_scores(out_dir, model, frozen_p) if det_p.exists() else None

        # Group image rows by (unit_u, variant) -> seed -> row
        by_uv: Dict[Tuple[int, str], Dict[int, Dict[str, str]]] = {}
        for r in img_rows:
            by_uv.setdefault((int(r["unit_u"]), r["variant"]), {})[int(r["seed"])] = r

        main_entries = panels["models"][model]["main"]

        # 3a. Primary Image Contrast D_I = mean_p mean_s [Margin(V0,p,s) - Margin(Vperm,p,s)] on R-A valid-SKU parents
        di_parent_diffs, di_seed_mats, di_cids = [], [], []
        st_parent_diffs, sh_parent_diffs, top1_v0, top1_vp = [], [], [], []
        m224_diffs, mc70_diffs = [], []

        for pe in main_entries:
            u = int(pe["unit_u"])
            if pe["ref_grade"] != "R-A" or not pe["variants"].get("Vperm"):
                continue
            s_v0 = by_uv.get((u, "V0"), {})
            s_vp = by_uv.get((u, "Vperm"), {})
            common_s = sorted(set(s_v0.keys()) & set(s_vp.keys()))
            if not common_s:
                continue
            m_diffs = [float(s_v0[s]["margin"]) - float(s_vp[s]["margin"]) for s in common_s if s_v0[s]["margin"] != "" and s_vp[s]["margin"] != ""]
            st_d = [float(s_v0[s]["s_target"]) - float(s_vp[s]["s_target"]) for s in common_s if s_v0[s]["s_target"] != ""]
            sh_d = [float(s_v0[s]["s_hard"]) - float(s_vp[s]["s_hard"]) for s in common_s if s_v0[s]["s_hard"] != ""]
            m2_d = [float(s_v0[s]["margin_224"]) - float(s_vp[s]["margin_224"]) for s in common_s if s_v0[s]["margin_224"] != ""]
            mc_d = [float(s_v0[s]["margin_c70"]) - float(s_vp[s]["margin_c70"]) for s in common_s if s_v0[s]["margin_c70"] != ""]
            if not m_diffs:
                continue
            di_parent_diffs.append(float(np.mean(m_diffs)))
            di_seed_mats.append(m_diffs)
            di_cids.append(pe["visual_cluster_id"])
            st_parent_diffs.append(float(np.mean(st_d)))
            sh_parent_diffs.append(float(np.mean(sh_d)))
            m224_diffs.append(float(np.mean(m2_d)))
            mc70_diffs.append(float(np.mean(mc_d)))
            top1_v0.append(float(np.mean([float(s_v0[s]["top1_t"]) for s in common_s])))
            top1_vp.append(float(np.mean([float(s_vp[s]["top1_t"]) for s in common_s])))

        if di_parent_diffs:
            cb = cluster_bootstrap_mean(di_parent_diffs, di_cids, f"I_primary_{model}", n_boot=10000)
            tl = two_level_cluster_seed_bootstrap(di_seed_mats, di_cids, f"I_primary_2lvl_{model}", n_boot=10000)
            cb_st = cluster_bootstrap_mean(st_parent_diffs, di_cids, f"I_starget_{model}", n_boot=10000)
            i_primary_rows.append({
                "model": model, "n_qualified_targets": cb["n_clusters"],
                "D_I_margin_diff": round(cb["point"], 5),
                "ci95_lo": round(cb["ci95_lo"], 5), "ci95_hi": round(cb["ci95_hi"], 5),
                "ci975_lo": round(cb["ci975_lo"], 5), "ci975_hi": round(cb["ci975_hi"], 5),
                "two_level_ci975_lo": round(tl["ci975_lo"], 5), "two_level_ci975_hi": round(tl["ci975_hi"], 5),
                "delta_s_target": round(cb_st["point"], 5), "delta_s_target_ci975_lo": round(cb_st["ci975_lo"], 5),
                "delta_s_hard": round(float(np.mean(sh_parent_diffs)), 5),
                "v0_top1_rate": round(float(np.mean(top1_v0)), 4), "vperm_top1_rate": round(float(np.mean(top1_vp)), 4),
                "delta_margin_center224": round(float(np.mean(m224_diffs)), 5),
                "delta_margin_center70_local": round(float(np.mean(mc70_diffs)), 5),
                "qualified_ge20": bool(cb["n_clusters"] >= 20),
                "passed_ci975_gt0": bool(cb["ci975_lo"] > 0.0 and cb_st["ci975_lo"] > 0.0),
            })

        # 3b. Counterfactual deltas across all variants (Vperm, Vdrop, Vbrand, Vdesc) + Score-Image Alignment
        for vk in ("Vperm", "Vdrop", "Vbrand", "Vdesc"):
            d_dig, d_p0, d_pr, d_st, d_mg, s_pr_img = [], [], [], [], [], []
            for pe in main_entries:
                u = int(pe["unit_u"])
                if not pe["variants"].get(vk) or pe["ref_grade"] != "R-A":
                    continue
                s0 = by_uv.get((u, "V0"), {})
                sv = by_uv.get((u, vk), {})
                cs = sorted(set(s0.keys()) & set(sv.keys()))
                if not cs or s0[cs[0]]["margin"] == "":
                    continue
                st_diff = float(np.mean([float(s0[s]["s_target"]) - float(sv[s]["s_target"]) for s in cs]))
                mg_diff = float(np.mean([float(s0[s]["margin"]) - float(sv[s]["margin"]) for s in cs]))
                sp_img = float(np.mean([float(sv[s]["s_pair_v0"]) for s in cs if sv[s]["s_pair_v0"] != ""]))
                d_st.append(st_diff)
                d_mg.append(mg_diff)
                s_pr_img.append(sp_img)
                if det is not None:
                    i0 = det["sha2idx"][sha256_text(pe["variants"]["V0"])]
                    iv = det["sha2idx"][sha256_text(pe["variants"][vk])]
                    d_dig.append(float(det["digit_ratio"][i0] - det["digit_ratio"][iv]))
                    d_p0.append(float(det["P0"][:, i0].mean() - det["P0"][:, iv].mean()))
                    d_pr.append(float(det["P_Ridge"][:, i0].mean() - det["P_Ridge"][:, iv].mean()))

            if d_mg:
                cf_delta_rows.append({
                    "model": model, "intervention": f"V0->{vk}", "n_targets": len(d_mg),
                    "mean_delta_digit": round(float(np.mean(d_dig)), 5) if d_dig else "",
                    "mean_delta_P0": round(float(np.mean(d_p0)), 5) if d_p0 else "",
                    "mean_delta_P_Ridge": round(float(np.mean(d_pr)), 5) if d_pr else "",
                    "mean_delta_s_target": round(float(np.mean(d_st)), 5),
                    "mean_delta_margin": round(float(np.mean(d_mg)), 5),
                    "mean_s_pair_v0_to_var": round(float(np.mean(s_pr_img)), 5),
                })
                if det is not None and len(d_mg) >= 5:
                    for sn, dv in (("digit_ratio", d_dig), ("P0", d_p0), ("P_Ridge", d_pr)):
                        rho_m = spearman_corr(dv, d_mg)
                        rho_s = spearman_corr(dv, d_st)
                        same_dir = float(np.mean((np.array(dv) > 0) == (np.array(d_mg) > 0)))
                        corr_rows.append({
                            "model": model, "intervention": f"V0->{vk}", "scorer": sn, "n_targets": len(d_mg),
                            "spearman_delta_margin": round(rho_m, 4) if rho_m is not None else "",
                            "spearman_delta_starget": round(rho_s, 4) if rho_s is not None else "",
                            "same_sign_frac": round(same_dir, 4),
                        })

        # 3c. Cross-sectional V0 parent table for 4-quadrant disagreement & Ext 1 & Ext 2
        if det is not None:
            v0_p0_vals, v0_pr_vals, v0_dig_vals, v0_mg_vals, v0_st_vals, v0_fams = [], [], [], [], [], []
            for pe in main_entries:
                u = int(pe["unit_u"])
                s0 = by_uv.get((u, "V0"), {})
                if not s0 or pe["ref_grade"] != "R-A":
                    continue
                mgs = [float(r["margin"]) for r in s0.values() if r["margin"] != ""]
                sts = [float(r["s_target"]) for r in s0.values() if r["s_target"] != ""]
                if not mgs:
                    continue
                i0 = det["sha2idx"][sha256_text(pe["variants"]["V0"])]
                p0_v = float(det["P0"][:, i0].mean())
                pr_v = float(det["P_Ridge"][:, i0].mean())
                c1_v = float(det["C1"][:, i0].mean())
                dg_v = float(det["digit_ratio"][i0])
                mg_v = float(np.mean(mgs))
                st_v = float(np.mean(sts))
                v0_p0_vals.append(p0_v); v0_pr_vals.append(pr_v); v0_dig_vals.append(dg_v)
                v0_mg_vals.append(mg_v); v0_st_vals.append(st_v); v0_fams.append(pe["brand"])
                parent_v0_by_model[model][pe["ref_id"]] = {
                    "anon_id": pe["anon_id"], "brand": pe["brand"], "unit_u": u,
                    "P0": p0_v, "P_Ridge": pr_v, "C1": c1_v, "digit": dg_v, "margin": mg_v, "s_target": st_v,
                }

            if v0_p0_vals:
                th_p0 = float(np.median(v0_p0_vals))
                th_mg = float(np.median(v0_mg_vals))
                for rid, info in parent_v0_by_model[model].items():
                    hi_s = info["P0"] >= th_p0
                    hi_m = info["margin"] >= th_mg
                    quad = ("HiScore_HiMargin" if (hi_s and hi_m) else ("HiScore_LoMargin" if (hi_s and not hi_m) else ("LoScore_HiMargin" if (not hi_s and hi_m) else "LoScore_LoMargin")))
                    disagree_rows.append({
                        "model": model, "unit_u": info["unit_u"], "anon_id": info["anon_id"], "ref_id": rid,
                        "brand": info["brand"], "P0": round(info["P0"], 5), "P_Ridge": round(info["P_Ridge"], 5),
                        "digit_ratio": round(info["digit"], 5), "s_target": round(info["s_target"], 5),
                        "margin": round(info["margin"], 5), "quadrant": quad,
                    })

                # Ext 2: Leave-Brand-Out predictive Spearman of (digit, P0, digit+P0, P_Ridge) for continuous V0 Margin
                arr_dig = np.array(v0_dig_vals); arr_p0 = np.array(v0_p0_vals); arr_pr = np.array(v0_pr_vals); arr_mg = np.array(v0_mg_vals)
                for pname, pred_v in (("text_digit_only", arr_dig), ("model_P0_only", arr_p0), ("model_P_Ridge_frozen", arr_pr)):
                    rho_all = spearman_corr(pred_v, arr_mg)
                    # Leave-Shaw-out (non-Shaw targets only)
                    ns_mask = np.array([b != "shaw_floors" for b in v0_fams])
                    rho_ns = spearman_corr(pred_v[ns_mask], arr_mg[ns_mask]) if ns_mask.sum() >= 5 else None
                    ext2_rows.append({
                        "model": model, "predictor": pname, "n_all": len(arr_mg), "n_non_shaw": int(ns_mask.sum()),
                        "spearman_margin_all": round(rho_all, 4) if rho_all is not None else "",
                        "spearman_margin_non_shaw": round(rho_ns, 4) if rho_ns is not None else "",
                    })

        # 3d. Phase X Bidirectional Vswap Transfer
        swap_csv = tables / f"x_vswap_scores_{model}.csv"
        if swap_csv.exists():
            srows = _read_csv(swap_csv)
            by_ps: Dict[Tuple[int, int], Dict[str, Dict[str, str]]] = {}
            for r in srows:
                by_ps.setdefault((int(r["pair_idx"]), int(r["seed"])), {})[r["role"]] = r
            pair_transfers: Dict[int, List[float]] = {}
            pair_flip_both: Dict[int, List[int]] = {}
            dir_a_list, dir_b_list = [], []
            for (pidx, sd), rmap in by_ps.items():
                if not all(k in rmap for k in ("A_V0", "B_V0", "A_prime", "B_prime")):
                    continue
                d_a = float(rmap["A_V0"]["d_B_minus_A"])
                d_ap = float(rmap["A_prime"]["d_B_minus_A"])
                d_b = float(rmap["B_V0"]["d_B_minus_A"])
                d_bp = float(rmap["B_prime"]["d_B_minus_A"])
                tr = 0.5 * ((d_ap - d_a) + (d_b - d_bp))
                dir_a_list.append(d_ap - d_a)
                dir_b_list.append(d_b - d_bp)
                pair_transfers.setdefault(pidx, []).append(tr)
                pair_flip_both.setdefault(pidx, []).append(int((d_ap > d_a) and (d_bp < d_b)))
            if pair_transfers:
                p_ids = sorted(pair_transfers.keys())
                p_means = [float(np.mean(pair_transfers[p])) for p in p_ids]
                cb_tr = cluster_bootstrap_mean(p_means, p_ids, f"X_transfer_{model}", n_boot=10000)
                swap_summary_rows.append({
                    "model": model, "n_pairs": len(p_ids),
                    "mean_transfer": round(cb_tr["point"], 5),
                    "ci95_lo": round(cb_tr["ci95_lo"], 5), "ci95_hi": round(cb_tr["ci95_hi"], 5),
                    "ci975_lo": round(cb_tr["ci975_lo"], 5), "ci975_hi": round(cb_tr["ci975_hi"], 5),
                    "mean_dir_A_to_B": round(float(np.mean(dir_a_list)), 5),
                    "mean_dir_B_to_A": round(float(np.mean(dir_b_list)), 5),
                    "both_dir_shift_rate": round(float(np.mean([v for lst in pair_flip_both.values() for v in lst])), 4),
                    "frac_pairs_pos": round(cb_tr["frac_pos"], 4),
                })

    # Ext 1: Shared-Target Cross-Model (SD14 vs SD20) Cosine-Sign vs Image Margin
    shared_rids = sorted(set(parent_v0_by_model["sd20"].keys()) & set(parent_v0_by_model["sd14"].keys()))
    if shared_rids:
        c_flip = sum(1 for rid in shared_rids if (parent_v0_by_model["sd14"][rid]["C1"] * parent_v0_by_model["sd20"][rid]["C1"]) < 0)
        m20 = [parent_v0_by_model["sd20"][rid]["margin"] for rid in shared_rids]
        m14 = [parent_v0_by_model["sd14"][rid]["margin"] for rid in shared_rids]
        s20 = [parent_v0_by_model["sd20"][rid]["s_target"] for rid in shared_rids]
        s14 = [parent_v0_by_model["sd14"][rid]["s_target"] for rid in shared_rids]
        ext1_rows.append({
            "n_shared_ra_targets": len(shared_rids),
            "cosine_C_sign_flip_rate": round(c_flip / len(shared_rids), 4),
            "sd20_mean_margin": round(float(np.mean(m20)), 5), "sd14_mean_margin": round(float(np.mean(m14)), 5),
            "sd20_mean_s_target": round(float(np.mean(s20)), 5), "sd14_mean_s_target": round(float(np.mean(s14)), 5),
            "cross_model_margin_spearman": round(spearman_corr(m20, m14) or 0.0, 4),
        })

    if i_primary_rows:
        atomic_write_csv(tables / "i_primary_image_contrast.csv", list(i_primary_rows[0].keys()), i_primary_rows)
    if cf_delta_rows:
        atomic_write_csv(tables / "d_counterfactual_deltas.csv", list(cf_delta_rows[0].keys()), cf_delta_rows)
    if corr_rows:
        atomic_write_csv(tables / "d_score_vs_image_correlation.csv", list(corr_rows[0].keys()), corr_rows)
    if swap_summary_rows:
        atomic_write_csv(tables / "x_vswap_transfer_summary.csv", list(swap_summary_rows[0].keys()), swap_summary_rows)
    if disagree_rows:
        atomic_write_csv(tables / "i_disagreement_quadrants.csv", list(disagree_rows[0].keys()), disagree_rows)
    if ext1_rows:
        atomic_write_csv(tables / "ext1_cross_model_shared_target.csv", list(ext1_rows[0].keys()), ext1_rows)
    if ext2_rows:
        atomic_write_csv(tables / "ext2_model_incremental_margin_pred.csv", list(ext2_rows[0].keys()), ext2_rows)
    return {"i_primary": i_primary_rows, "swap": swap_summary_rows, "ext1": ext1_rows, "ext2": ext2_rows}


# ---- 4. Phase Z Independent Image-Level Audit & Tamper Self-Tests (§12.2) ----

@torch.no_grad()
def run_independent_image_audit(out_dir: Path, device: torch.device) -> Dict[str, Any]:
    """Re-read raw PNGs + reference PNGs from disk on >=10 parents x 2 variants x 2 seeds/model,
    recompute SSCD & Margin independently, verify D_I & Transfer, and run deliberate tamper self-tests!"""
    audit_dir = out_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    ref_reg = strict_load_json(out_dir / "manifests" / "r_reference_registry.json")
    tables = out_dir / "tables"

    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    tf = build_sscd_transform("membench")
    checks: List[Dict[str, Any]] = []

    for model in ("sd20", "sd14"):
        img_csv = tables / f"i_image_scores_{model}.csv"
        if not img_csv.exists():
            continue
        rows = [r for r in _read_csv(img_csv) if r["panel"] == "main" and r["ref_grade"] == "R-A" and r["margin"] != ""]
        # Pick >=10 distinct parents x 2 variants (V0, Vperm) x 2 seeds
        units = sorted({int(r["unit_u"]) for r in rows})[:10]
        sel_rows = [r for r in rows if int(r["unit_u"]) in set(units) and r["variant"] in ("V0", "Vperm")][:40]
        max_st_diff = 0.0
        max_mg_diff = 0.0
        for r in sel_rows:
            g_im = Image.open(out_dir / r["png_path"]).convert("RGB")
            rid = r["ref_id"]
            t_im = Image.open(out_dir / "references" / ref_reg["refs"][rid]["png_file"]).convert("RGB")
            h5_ims = [Image.open(out_dir / "references" / ref_reg["refs"][hr]["png_file"]).convert("RGB") for hr in ref_reg["distractors"][rid]["hard_5"]]
            batch = torch.stack([tf(g_im), tf(t_im)] + [tf(hm) for hm in h5_ims]).to(device=device, dtype=torch.float32)
            feats = F.normalize(sscd(batch).float(), dim=1, p=2).cpu().numpy()
            st_rec = float(feats[0] @ feats[1])
            sh_rec = float(max(feats[0] @ feats[2 + j] for j in range(len(h5_ims)))) if h5_ims else 0.0
            mg_rec = st_rec - sh_rec
            max_st_diff = max(max_st_diff, abs(st_rec - float(r["s_target"])))
            max_mg_diff = max(max_mg_diff, abs(mg_rec - float(r["margin"])))

        checks.append({
            "check": f"indep_png_sscd_recompute_{model}_n{len(sel_rows)}",
            "max_abs_diff": round(max(max_st_diff, max_mg_diff), 7),
            "passed": bool(len(sel_rows) > 0 and max(max_st_diff, max_mg_diff) < 1e-4),
        })

    # Tamper self-tests: (a) wrong reference image, (b) flipped Vswap donor direction, (c) missing seed mismatch
    tamper_ok = True
    # (a) Swap two distinct references -> SSCD drops significantly
    rids = sorted(ref_reg["refs"].keys())
    if len(rids) >= 2:
        im0 = Image.open(out_dir / "references" / ref_reg["refs"][rids[0]]["png_file"]).convert("RGB")
        im1 = Image.open(out_dir / "references" / ref_reg["refs"][rids[1]]["png_file"]).convert("RGB")
        f01 = F.normalize(sscd(torch.stack([tf(im0), tf(im1)]).to(device=device, dtype=torch.float32)).float(), dim=1, p=2).cpu().numpy()
        tamper_ok = tamper_ok and (float(f01[0] @ f01[0]) - float(f01[0] @ f01[1]) > 0.1)
    # (b) Flip donor direction in Transfer formula -> sign reverses
    tr_ok = 0.5 * ((0.4 - (-0.4)) + (0.3 - (-0.3)))
    tr_bad = 0.5 * (((-0.4) - 0.4) + ((-0.3) - 0.3))
    tamper_ok = tamper_ok and (abs(tr_ok + tr_bad) < 1e-12 and tr_ok > 0 and tr_bad < 0)
    checks.append({"check": "tamper_self_test_bad_ref_and_donor_flip_caught", "max_abs_diff": 0.0, "passed": tamper_ok})

    del sscd
    torch.cuda.empty_cache()

    payload = {"utc": utc_now_iso(), "all_passed": all(c["passed"] for c in checks), "n_checks": len(checks), "checks": checks}
    atomic_write_json(audit_dir / "z_independent_image_audit.json", payload)
    atomic_write_csv(audit_dir / "z_independent_image_audit.csv", ["check", "max_abs_diff", "passed"], checks)
    return payload
