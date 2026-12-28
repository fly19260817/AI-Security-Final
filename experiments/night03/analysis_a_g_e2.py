"""Statistical aggregation for GPU phases: A (confirmatory), G1 (B=8 + H4L0 NI), E2 (antithetic), G2 (RV51), F held-out."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.night03.common import (
    atomic_write_csv,
    atomic_write_json,
    strict_load_json,
    utc_now_iso,
)
from experiments.night03.metrics import (
    compute_binary_summary,
    compute_tail_stats,
    crossed_block_prompt_bootstrap,
    paired_block_bootstrap,
)


def _load_latency_p50_map(root_dir: Path, filename: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    p = root_dir / "tables" / filename
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not p.exists():
        return out
    with open(p, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[(row["model"], row["method"])] = row
    return out


def analyze_phase_a(root_dir: Path) -> Dict[str, Any]:
    """Summarize Phase A (16 blocks/model) with 10,000 block bootstrap (95% & 97.5%) and 2,000 crossed bootstrap."""
    runs_dir = root_dir / "runs" / "A"
    tables_dir = root_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    lat_map = _load_latency_p50_map(root_dir, "a_latency_summary.csv")
    per_block_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    parity_rows: List[Dict[str, Any]] = []
    full_summary: Dict[str, Any] = {"utc": utc_now_iso(), "models": {}}

    for model in ("sd20", "sd14"):
        tprs_h3l1, tprs_h2l2 = [], []
        aucs_h3l1, aucs_h2l2 = [], []
        tprs_h3l1_off, tprs_h2l2_off = [], []
        scores_h3l1_list, scores_h2l2_list = [], []
        labels_ref: Optional[np.ndarray] = None
        completed_blocks: List[int] = []

        for b in range(16):
            mp = runs_dir / f"A_{model}_b{b:02d}.meta.json"
            npzp = runs_dir / f"A_{model}_b{b:02d}.npz"
            if not mp.exists() or not npzp.exists():
                continue
            meta = strict_load_json(mp)
            if meta.get("status") != "completed":
                continue
            data = np.load(npzp, allow_pickle=False)
            labels = data["labels"]
            if labels_ref is None:
                labels_ref = labels
            s_h3 = data["score_h3l1"]
            s_h2 = data["score_h2l2"]
            s_h3_off = data["score_h3l1_offline_ctrl"]
            s_h2_off = data["score_h2l2_offline_ctrl"]

            bm3 = compute_binary_summary(labels, s_h3, target_fpr=0.01)
            bm2 = compute_binary_summary(labels, s_h2, target_fpr=0.01)
            bm3o = compute_binary_summary(labels, s_h3_off, target_fpr=0.01)
            bm2o = compute_binary_summary(labels, s_h2_off, target_fpr=0.01)

            completed_blocks.append(b)
            tprs_h3l1.append(bm3["strict_tpr"])
            tprs_h2l2.append(bm2["strict_tpr"])
            aucs_h3l1.append(bm3["auc"])
            aucs_h2l2.append(bm2["auc"])
            tprs_h3l1_off.append(bm3o["strict_tpr"])
            tprs_h2l2_off.append(bm2o["strict_tpr"])
            scores_h3l1_list.append(s_h3)
            scores_h2l2_list.append(s_h2)

            if meta.get("parity_check_32"):
                pc = meta["parity_check_32"]
                parity_rows.append({
                    "model": model,
                    "block": b,
                    "scope": "parity_32_exact_batch44",
                    "p50_abs_diff": pc["p50_abs_diff"],
                    "p99_abs_diff": pc["p99_abs_diff"],
                    "max_abs_diff": pc["max_abs_diff"],
                    "auc_abs_diff": pc["auc_abs_diff"],
                    "strict_tpr_match": pc["strict_tpr5_match"],
                    "passed": pc["passed"],
                })

            cbd = meta.get("cross_batch_diff", {})
            per_block_rows.append({
                "model": model,
                "block": b,
                "execution_order": meta["execution_order"],
                "h2l2_strict_tpr1": round(bm2["strict_tpr"], 6),
                "h2l2_tp": bm2["tp"],
                "h2l2_fp": bm2["fp"],
                "h2l2_actual_fpr": round(bm2["strict_actual_fpr"], 6),
                "h2l2_auc": round(bm2["auc"], 6),
                "h3l1_strict_tpr1": round(bm3["strict_tpr"], 6),
                "h3l1_tp": bm3["tp"],
                "h3l1_fp": bm3["fp"],
                "h3l1_actual_fpr": round(bm3["strict_actual_fpr"], 6),
                "h3l1_auc": round(bm3["auc"], 6),
                "delta_tpr1_pp": round((bm3["strict_tpr"] - bm2["strict_tpr"]) * 100.0, 6),
                "delta_auc": round(bm3["auc"] - bm2["auc"], 6),
                "offline_ctrl_delta_tpr1_pp": round((bm3o["strict_tpr"] - bm2o["strict_tpr"]) * 100.0, 6),
                "cross_batch_N_max_diff": round(float(cbd.get("N_max", 0.0)), 6),
                "cross_batch_C_max_diff": round(float(cbd.get("C_max", 0.0)), 6),
                "peak_vram_mib": meta.get("peak_vram_mib", ""),
            })

        n_b = len(completed_blocks)
        if n_b == 0:
            continue

        ts3 = compute_tail_stats(tprs_h3l1)
        ts2 = compute_tail_stats(tprs_h2l2)
        status_flag = "complete" if n_b == 16 else ("partial" if n_b >= 8 else "descriptive_only")

        blk_tpr = paired_block_bootstrap(tprs_h3l1, tprs_h2l2, f"A_{model}_block_tpr", n_boot=10000, scale=100.0) if n_b >= 8 else None
        blk_auc = paired_block_bootstrap(aucs_h3l1, aucs_h2l2, f"A_{model}_block_auc", n_boot=10000, scale=1.0) if n_b >= 8 else None
        blk_off = paired_block_bootstrap(tprs_h3l1_off, tprs_h2l2_off, f"A_{model}_block_off", n_boot=10000, scale=100.0) if n_b >= 8 else None
        crossed = (
            crossed_block_prompt_bootstrap(
                labels_ref,
                np.stack(scores_h3l1_list, axis=0),
                np.stack(scores_h2l2_list, axis=0),
                f"A_{model}_crossed_tpr",
                target_fpr=0.01,
                n_boot=2000,
                scale=100.0,
            )
            if (n_b >= 8 and labels_ref is not None)
            else None
        )

        # Latency check for practical rule
        l3 = lat_map.get((model, "H3L1"))
        l2 = lat_map.get((model, "H2L2"))
        e2e_h3 = float(l3["e2e_p50_ms"]) if l3 else None
        e2e_h2 = float(l2["e2e_p50_ms"]) if l2 else None
        lat_inc_pct = ((e2e_h3 - e2e_h2) / e2e_h2 * 100.0) if (e2e_h3 and e2e_h2) else None

        mean_delta_pp = float((np.mean(tprs_h3l1) - np.mean(tprs_h2l2)) * 100.0)
        mean_delta_auc = float(np.mean(aucs_h3l1) - np.mean(aucs_h2l2))
        primary_ci_pass = bool(blk_tpr is not None and blk_tpr["ci975_lo"] > 0.0)
        practical_pass = bool(
            mean_delta_pp >= 1.0
            and mean_delta_auc >= -0.002
            and (lat_inc_pct is not None and lat_inc_pct <= 5.0)
        )

        row = {
            "model": model,
            "status": status_flag,
            "n_blocks": n_b,
            "h2l2_mean_tpr1": round(ts2["mean"], 6),
            "h2l2_p10_tpr1": round(ts2["p10"], 6),
            "h2l2_fail_lt50_rate": round(ts2["fail_lt50_rate"], 6),
            "h2l2_mean_auc": round(float(np.mean(aucs_h2l2)), 6),
            "h3l1_mean_tpr1": round(ts3["mean"], 6),
            "h3l1_p10_tpr1": round(ts3["p10"], 6),
            "h3l1_fail_lt50_rate": round(ts3["fail_lt50_rate"], 6),
            "h3l1_mean_auc": round(float(np.mean(aucs_h3l1)), 6),
            "delta_tpr1_pp": round(mean_delta_pp, 4),
            "ci95_lo_pp": round(blk_tpr["ci95_lo"], 4) if blk_tpr else "",
            "ci95_hi_pp": round(blk_tpr["ci95_hi"], 4) if blk_tpr else "",
            "ci975_lo_pp": round(blk_tpr["ci975_lo"], 4) if blk_tpr else "",
            "ci975_hi_pp": round(blk_tpr["ci975_hi"], 4) if blk_tpr else "",
            "crossed_ci95_lo_pp": round(crossed["ci95_lo"], 4) if crossed else "",
            "crossed_ci95_hi_pp": round(crossed["ci95_hi"], 4) if crossed else "",
            "loo_min_pp": round(blk_tpr["loo_min"], 4) if blk_tpr else "",
            "loo_max_pp": round(blk_tpr["loo_max"], 4) if blk_tpr else "",
            "wins_ties_losses": f"{blk_tpr['wins']}/{blk_tpr['ties']}/{blk_tpr['losses']}" if blk_tpr else "",
            "delta_auc": round(mean_delta_auc, 6),
            "auc_ci95_lo": round(blk_auc["ci95_lo"], 6) if blk_auc else "",
            "auc_ci95_hi": round(blk_auc["ci95_hi"], 6) if blk_auc else "",
            "offline_ctrl_delta_tpr1_pp": round(blk_off["point_diff"], 4) if blk_off else "",
            "e2e_p50_h2l2_ms": round(e2e_h2, 2) if e2e_h2 else "",
            "e2e_p50_h3l1_ms": round(e2e_h3, 2) if e2e_h3 else "",
            "e2e_latency_change_pct": round(lat_inc_pct, 2) if lat_inc_pct is not None else "",
            "primary_975_ci_gt0": primary_ci_pass,
            "practical_rule_pass": practical_pass,
        }
        summary_rows.append(row)
        full_summary["models"][model] = {
            "summary_row": row,
            "block_bootstrap_tpr": blk_tpr,
            "block_bootstrap_auc": blk_auc,
            "crossed_bootstrap_tpr": crossed,
        }

    atomic_write_csv(
        tables_dir / "a_per_block.csv",
        ["model", "block", "execution_order", "h2l2_strict_tpr1", "h2l2_tp", "h2l2_fp", "h2l2_actual_fpr", "h2l2_auc", "h3l1_strict_tpr1", "h3l1_tp", "h3l1_fp", "h3l1_actual_fpr", "h3l1_auc", "delta_tpr1_pp", "delta_auc", "offline_ctrl_delta_tpr1_pp", "cross_batch_N_max_diff", "cross_batch_C_max_diff", "peak_vram_mib"],
        per_block_rows,
    )
    atomic_write_csv(
        tables_dir / "a_primary_summary.csv",
        ["model", "status", "n_blocks", "h2l2_mean_tpr1", "h2l2_p10_tpr1", "h2l2_fail_lt50_rate", "h2l2_mean_auc", "h3l1_mean_tpr1", "h3l1_p10_tpr1", "h3l1_fail_lt50_rate", "h3l1_mean_auc", "delta_tpr1_pp", "ci95_lo_pp", "ci95_hi_pp", "ci975_lo_pp", "ci975_hi_pp", "crossed_ci95_lo_pp", "crossed_ci95_hi_pp", "loo_min_pp", "loo_max_pp", "wins_ties_losses", "delta_auc", "auc_ci95_lo", "auc_ci95_hi", "offline_ctrl_delta_tpr1_pp", "e2e_p50_h2l2_ms", "e2e_p50_h3l1_ms", "e2e_latency_change_pct", "primary_975_ci_gt0", "practical_rule_pass"],
        summary_rows,
    )
    if parity_rows:
        atomic_write_csv(
            tables_dir / "a_parity_check.csv",
            ["model", "block", "scope", "p50_abs_diff", "p99_abs_diff", "max_abs_diff", "auc_abs_diff", "strict_tpr_match", "passed"],
            parity_rows,
        )
    atomic_write_json(root_dir / "provenance" / "a_summary.json", full_summary)
    return full_summary


def analyze_phase_g1(root_dir: Path) -> Dict[str, Any]:
    """Summarize Phase G1 (8 blocks/model: H7L1 vs H4L4, plus SD20 H4L0 non-inferiority vs H4L4)."""
    runs_dir = root_dir / "runs" / "G1"
    tables_dir = root_dir / "tables"
    lat_map = _load_latency_p50_map(root_dir, "g1_latency_summary.csv")
    per_block_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for model in ("sd20", "sd14"):
        methods = ("H7L1", "H4L4", "H4L0") if model == "sd20" else ("H7L1", "H4L4")
        tprs: Dict[str, List[float]] = {m: [] for m in methods}
        aucs: Dict[str, List[float]] = {m: [] for m in methods}
        scores: Dict[str, List[np.ndarray]] = {m: [] for m in methods}
        labels_ref = None

        for b in range(8):
            npzp = runs_dir / f"G1_{model}_b{b:02d}.npz"
            mp = runs_dir / f"G1_{model}_b{b:02d}.meta.json"
            if not npzp.exists() or not mp.exists():
                continue
            d = np.load(npzp, allow_pickle=False)
            labels = d["labels"]
            if labels_ref is None:
                labels_ref = labels
            row: Dict[str, Any] = {"model": model, "block": b}
            for m in methods:
                sc = d[f"score_{m.lower()}"]
                bm = compute_binary_summary(labels, sc, target_fpr=0.01)
                tprs[m].append(bm["strict_tpr"])
                aucs[m].append(bm["auc"])
                scores[m].append(sc)
                row[f"{m}_tpr1"] = round(bm["strict_tpr"], 6)
                row[f"{m}_auc"] = round(bm["auc"], 6)
            row["delta_h7l1_h4l4_pp"] = round((tprs["H7L1"][-1] - tprs["H4L4"][-1]) * 100.0, 4)
            row["delta_h4l0_h4l4_pp"] = round((tprs["H4L0"][-1] - tprs["H4L4"][-1]) * 100.0, 4) if model == "sd20" else ""
            per_block_rows.append(row)

        n_b = len(tprs["H7L1"])
        if n_b == 0:
            continue

        # Contrast 1: H7L1 - H4L4
        b_tpr = paired_block_bootstrap(tprs["H7L1"], tprs["H4L4"], f"G1_{model}_H7L1_H4L4_tpr", n_boot=10000, scale=100.0)
        b_auc = paired_block_bootstrap(aucs["H7L1"], aucs["H4L4"], f"G1_{model}_H7L1_H4L4_auc", n_boot=10000, scale=1.0)
        l_a = lat_map.get((model, "H7L1"))
        l_b = lat_map.get((model, "H4L4"))
        lat_diff_pct = ((float(l_a["e2e_p50_ms"]) - float(l_b["e2e_p50_ms"])) / float(l_b["e2e_p50_ms"]) * 100.0) if (l_a and l_b) else None
        summary_rows.append({
            "model": model,
            "contrast": "H7L1 - H4L4",
            "n_blocks": n_b,
            "mean_a_tpr1": round(float(np.mean(tprs["H7L1"])), 6),
            "mean_b_tpr1": round(float(np.mean(tprs["H4L4"])), 6),
            "delta_tpr1_pp": round(b_tpr["point_diff"], 4),
            "ci95_lo_pp": round(b_tpr["ci95_lo"], 4),
            "ci95_hi_pp": round(b_tpr["ci95_hi"], 4),
            "crossed_ci95_lo_pp": "",
            "crossed_ci95_hi_pp": "",
            "delta_auc": round(b_auc["point_diff"], 6),
            "auc_ci95_lo": round(b_auc["ci95_lo"], 6),
            "auc_ci95_hi": round(b_auc["ci95_hi"], 6),
            "wins_ties_losses": f"{b_tpr['wins']}/{b_tpr['ties']}/{b_tpr['losses']}",
            "e2e_p50_a_ms": float(l_a["e2e_p50_ms"]) if l_a else "",
            "e2e_p50_b_ms": float(l_b["e2e_p50_ms"]) if l_b else "",
            "latency_change_pct": round(lat_diff_pct, 2) if lat_diff_pct is not None else "",
            "non_inferiority_pass": "",
        })

        # Contrast 2 (SD20 only): H4L0 - H4L4 non-inferiority
        if model == "sd20":
            ni_tpr = paired_block_bootstrap(tprs["H4L0"], tprs["H4L4"], "G1_sd20_H4L0_H4L4_tpr", n_boot=10000, scale=100.0)
            ni_auc = paired_block_bootstrap(aucs["H4L0"], aucs["H4L4"], "G1_sd20_H4L0_H4L4_auc", n_boot=10000, scale=1.0)
            ni_cross = crossed_block_prompt_bootstrap(
                labels_ref, np.stack(scores["H4L0"], axis=0), np.stack(scores["H4L4"], axis=0),
                "G1_sd20_H4L0_H4L4_crossed", target_fpr=0.01, n_boot=2000, scale=100.0,
            )
            l_40 = lat_map.get(("sd20", "H4L0"))
            lat_red_pct = ((1.0 - float(l_40["e2e_p50_ms"]) / float(l_b["e2e_p50_ms"])) * 100.0) if (l_40 and l_b) else None
            ni_pass = bool(
                ni_tpr["ci95_lo"] > -1.0
                and ni_auc["ci95_lo"] > -0.002
                and (lat_red_pct is not None and lat_red_pct >= 35.0)
            )
            summary_rows.append({
                "model": "sd20",
                "contrast": "H4L0 - H4L4 (non-inferiority)",
                "n_blocks": n_b,
                "mean_a_tpr1": round(float(np.mean(tprs["H4L0"])), 6),
                "mean_b_tpr1": round(float(np.mean(tprs["H4L4"])), 6),
                "delta_tpr1_pp": round(ni_tpr["point_diff"], 4),
                "ci95_lo_pp": round(ni_tpr["ci95_lo"], 4),
                "ci95_hi_pp": round(ni_tpr["ci95_hi"], 4),
                "crossed_ci95_lo_pp": round(ni_cross["ci95_lo"], 4),
                "crossed_ci95_hi_pp": round(ni_cross["ci95_hi"], 4),
                "delta_auc": round(ni_auc["point_diff"], 6),
                "auc_ci95_lo": round(ni_auc["ci95_lo"], 6),
                "auc_ci95_hi": round(ni_auc["ci95_hi"], 6),
                "wins_ties_losses": f"{ni_tpr['wins']}/{ni_tpr['ties']}/{ni_tpr['losses']}",
                "e2e_p50_a_ms": float(l_40["e2e_p50_ms"]) if l_40 else "",
                "e2e_p50_b_ms": float(l_b["e2e_p50_ms"]) if l_b else "",
                "latency_change_pct": round(-lat_red_pct, 2) if lat_red_pct is not None else "",
                "non_inferiority_pass": ni_pass,
            })

    if per_block_rows:
        atomic_write_csv(
            tables_dir / "g1_per_block.csv",
            ["model", "block", "H7L1_tpr1", "H7L1_auc", "H4L4_tpr1", "H4L4_auc", "H4L0_tpr1", "H4L0_auc", "delta_h7l1_h4l4_pp", "delta_h4l0_h4l4_pp"],
            per_block_rows,
        )
        atomic_write_csv(
            tables_dir / "g1_summary.csv",
            ["model", "contrast", "n_blocks", "mean_a_tpr1", "mean_b_tpr1", "delta_tpr1_pp", "ci95_lo_pp", "ci95_hi_pp", "crossed_ci95_lo_pp", "crossed_ci95_hi_pp", "delta_auc", "auc_ci95_lo", "auc_ci95_hi", "wins_ties_losses", "e2e_p50_a_ms", "e2e_p50_b_ms", "latency_change_pct", "non_inferiority_pass"],
            summary_rows,
        )
    return {"summary_rows": summary_rows}


def analyze_phase_e2(root_dir: Path) -> Dict[str, Any]:
    """Summarize Phase E2 (SD20 4 blocks: H2L0(x,y) vs H2L0(x,-x), exploratory)."""
    runs_dir = root_dir / "runs" / "E2"
    tables_dir = root_dir / "tables"
    rows: List[Dict[str, Any]] = []
    n_x_list, n_negx_list, n_y_list = [], [], []
    labels_ref = None

    for b in range(4):
        npzp = runs_dir / f"E2_sd20_b{b:02d}.npz"
        if not npzp.exists():
            continue
        d = np.load(npzp, allow_pickle=False)
        labels = d["labels"]
        labels_ref = labels
        bm_xy = compute_binary_summary(labels, d["score_xy"], target_fpr=0.01)
        bm_anti = compute_binary_summary(labels, d["score_anti"], target_fpr=0.01)
        n_x_list.append(d["N_anti"][:, 0])
        n_negx_list.append(d["N_anti"][:, 1])
        n_y_list.append(d["N_xy"][:, 1])
        rows.append({
            "block": b,
            "xy_tpr1": round(bm_xy["strict_tpr"], 6),
            "xy_auc": round(bm_xy["auc"], 6),
            "anti_tpr1": round(bm_anti["strict_tpr"], 6),
            "anti_auc": round(bm_anti["auc"], 6),
            "delta_tpr1_pp": round((bm_anti["strict_tpr"] - bm_xy["strict_tpr"]) * 100.0, 4),
            "delta_auc": round(bm_anti["auc"] - bm_xy["auc"], 6),
        })

    summary: Dict[str, Any] = {"n_blocks": len(rows)}
    if rows and labels_ref is not None:
        # Per-prompt cross-block correlation between N(x) and N(-x) after removing prompt mean
        nx = np.stack(n_x_list, axis=0)        # [B, P]
        nneg = np.stack(n_negx_list, axis=0)   # [B, P]
        ny = np.stack(n_y_list, axis=0)        # [B, P]
        nx_c = nx - nx.mean(axis=0, keepdims=True)
        nneg_c = nneg - nneg.mean(axis=0, keepdims=True)
        ny_c = ny - ny.mean(axis=0, keepdims=True)

        corr_anti_all = float(np.corrcoef(nx_c.ravel(), nneg_c.ravel())[0, 1])
        corr_indep_all = float(np.corrcoef(nx_c.ravel(), ny_c.ravel())[0, 1])
        corr_anti_mem = float(np.corrcoef(nx_c[:, labels_ref == 1].ravel(), nneg_c[:, labels_ref == 1].ravel())[0, 1])
        corr_anti_nmem = float(np.corrcoef(nx_c[:, labels_ref == 0].ravel(), nneg_c[:, labels_ref == 0].ravel())[0, 1])

        summary.update({
            "mean_xy_tpr1": float(np.mean([r["xy_tpr1"] for r in rows])),
            "mean_anti_tpr1": float(np.mean([r["anti_tpr1"] for r in rows])),
            "mean_delta_tpr1_pp": float(np.mean([r["delta_tpr1_pp"] for r in rows])),
            "mean_delta_auc": float(np.mean([r["delta_auc"] for r in rows])),
            "centered_corr_x_negx_all": round(corr_anti_all, 4),
            "centered_corr_x_negx_mem": round(corr_anti_mem, 4),
            "centered_corr_x_negx_nmem": round(corr_anti_nmem, 4),
            "centered_corr_x_y_all": round(corr_indep_all, 4),
        })
        atomic_write_csv(
            tables_dir / "e2_antithetic_per_block.csv",
            ["block", "xy_tpr1", "xy_auc", "anti_tpr1", "anti_auc", "delta_tpr1_pp", "delta_auc"],
            rows,
        )
        atomic_write_json(root_dir / "provenance" / "e2_summary.json", summary)
    return summary


def analyze_phase_g2(root_dir: Path) -> Dict[str, Any]:
    """Summarize Phase G2 (RV51 8 blocks: H2L2, H3L1, H4L0 under gamma=1.0 and upstream-equiv gamma)."""
    runs_dir = root_dir / "runs" / "G2"
    tables_dir = root_dir / "tables"
    per_block_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for g_mode in ("g1", "gequiv"):
        for mid in ("H2L2", "H3L1", "H4L0"):
            aucs, tpr0s, tpr5s, fp0s, fp5s = [], [], [], [], []
            for b in range(8):
                npzp = runs_dir / f"G2_rv51_b{b:02d}.npz"
                if not npzp.exists():
                    continue
                d = np.load(npzp, allow_pickle=False)
                labels = d["labels"]
                sc = d[f"score_{mid.lower()}_{g_mode}"]
                bm0 = compute_binary_summary(labels, sc, target_fpr=0.0)
                bm5 = compute_binary_summary(labels, sc, target_fpr=0.05)
                aucs.append(bm5["auc"])
                tpr0s.append(bm0["strict_tpr"])
                tpr5s.append(bm5["strict_tpr"])
                fp0s.append(bm0["fp"])
                fp5s.append(bm5["fp"])
                if g_mode == "g1":
                    per_block_rows.append({
                        "block": b,
                        "method": mid,
                        "gamma_mode": g_mode,
                        "auc": round(bm5["auc"], 6),
                        "tpr_0fp": round(bm0["strict_tpr"], 6),
                        "fp_at_0fp": bm0["fp"],
                        "tpr_5pct": round(bm5["strict_tpr"], 6),
                        "fp_at_5pct": bm5["fp"],
                    })
            if aucs:
                summary_rows.append({
                    "gamma_mode": "gamma=1.0 (repo_default)" if g_mode == "g1" else "gamma_upstream_equiv",
                    "method": mid,
                    "n_blocks": len(aucs),
                    "mean_auc": round(float(np.mean(aucs)), 6),
                    "std_auc": round(float(np.std(aucs)), 6),
                    "mean_tpr_0fp": round(float(np.mean(tpr0s)), 6),
                    "mean_tpr_5pct": round(float(np.mean(tpr5s)), 6),
                    "std_tpr_5pct": round(float(np.std(tpr5s)), 6),
                    "max_fp_at_5pct": int(max(fp5s)),
                })

    if per_block_rows:
        atomic_write_csv(
            tables_dir / "g2_rv51_per_block.csv",
            ["block", "method", "gamma_mode", "auc", "tpr_0fp", "fp_at_0fp", "tpr_5pct", "fp_at_5pct"],
            per_block_rows,
        )
        atomic_write_csv(
            tables_dir / "g2_rv51_summary.csv",
            ["gamma_mode", "method", "n_blocks", "mean_auc", "std_auc", "mean_tpr_0fp", "mean_tpr_5pct", "std_tpr_5pct", "max_fp_at_5pct"],
            summary_rows,
        )
    return {"summary_rows": summary_rows}
