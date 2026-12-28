"""Headless publication-grade plotting for Night03 (runs in quant env with matplotlib, reads ONLY tables/*.csv)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _save_fig(fig, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_all(root_dir: Path) -> List[str]:
    tables_dir = root_dir / "tables"
    fig_dir = root_dir / "figures"
    generated: List[str] = []

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
    })

    # 1. Phase A: Native paired diffs + per-block scatter
    a_pb = _read_csv(tables_dir / "a_per_block.csv")
    a_sum = _read_csv(tables_dir / "a_primary_summary.csv")
    if a_pb and a_sum:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        colors = {"sd20": "#1f77b4", "sd14": "#d62728"}
        for ax_i, model in enumerate(("sd20", "sd14")):
            ax = axes[ax_i]
            sub = [r for r in a_pb if r["model"] == model]
            blks = [int(r["block"]) for r in sub]
            diffs = [float(r["delta_tpr1_pp"]) for r in sub]
            off_diffs = [float(r["offline_ctrl_delta_tpr1_pp"]) for r in sub]
            ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
            ax.scatter(blks, diffs, color=colors[model], s=42, zorder=3, label="Native (H3L1 - H2L2)")
            ax.scatter(blks, off_diffs, color="gray", marker="x", s=28, alpha=0.75, label="Common-source offline ctrl")
            srow = [r for r in a_sum if r["model"] == model]
            if srow:
                m_val = float(srow[0]["delta_tpr1_pp"])
                ax.axhline(m_val, color=colors[model], linestyle="-", linewidth=1.6, label=f"Mean = {m_val:+.2f} pp")
                if srow[0]["ci975_lo_pp"] != "":
                    lo = float(srow[0]["ci975_lo_pp"])
                    hi = float(srow[0]["ci975_hi_pp"])
                    ax.axhspan(lo, hi, color=colors[model], alpha=0.14, label=f"97.5% CI [{lo:+.2f}, {hi:+.2f}]")
            ax.set_title(f"{model.upper()} Native B=4: H3L1 - H2L2 ({len(sub)} blocks)")
            ax.set_xlabel("Independent Noise Block Index (b)")
            ax.set_ylabel("ΔStrict TPR@1%FPR (pp)")
            ax.legend(loc="best", frameon=True)
        fig.suptitle("Phase A Confirmatory: Native Paired ΔStrict TPR@1%FPR (Fixed Budget B=4)", y=1.02)
        _save_fig(fig, fig_dir, "a_paired_diffs_scatter")
        generated.append("a_paired_diffs_scatter")

    # 2. Phase B: Shared prompt cross-model cosine scatter + full vs shared subset diffs
    b_sc = _read_csv(tables_dir / "b_shared_cosine_scatter.csv")
    b_sub = _read_csv(tables_dir / "b_phase_a_subsets.csv")
    if b_sc:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        ax0 = axes[0]
        x14 = np.array([float(r["sd14_centered_mean_C"]) for r in b_sc])
        y20 = np.array([float(r["sd20_centered_mean_C"]) for r in b_sc])
        ax0.axhline(0.0, color="black", linestyle="--", lw=0.9)
        ax0.axvline(0.0, color="black", linestyle="--", lw=0.9)
        ax0.scatter(x14, y20, s=18, alpha=0.72, color="#2ca02c")
        flip_pct = float(np.mean((x14 * y20) < 0) * 100.0)
        ax0.set_title(f"172 Shared Mem Prompts: Centered Mean C (Sign-Flip {flip_pct:.1f}%)")
        ax0.set_xlabel("SD1.4 Mean C - Median(SD1.4 nmem C)")
        ax0.set_ylabel("SD2.0 Mean C - Median(SD2.0 nmem C)")

        ax1 = axes[1]
        if b_sub:
            labels_x = []
            vals = []
            bar_cols = []
            for r in b_sub:
                if r["subset"] in ("full", "shared_172_500"):
                    labels_x.append(f"{r['model'].upper()}\n{r['subset']}")
                    vals.append(float(r["delta_tpr1_pp"]))
                    bar_cols.append("#1f77b4" if r["model"] == "sd20" else "#d62728")
            ax1.bar(range(len(vals)), vals, color=bar_cols, alpha=0.85)
            ax1.axhline(0.0, color="black", lw=0.9)
            ax1.set_xticks(range(len(vals)))
            ax1.set_xticklabels(labels_x)
            ax1.set_ylabel("ΔStrict TPR@1%FPR (H3L1 - H2L2, pp)")
            ax1.set_title("Phase A Full vs Shared-Prompt Subset (172 mem + 500 nmem)")
        _save_fig(fig, fig_dir, "b_shared_prompt_cosine")
        generated.append("b_shared_prompt_cosine")

    # 3. Phase C: Marginal gains + predicted vs observed variance
    c3_m = _read_csv(tables_dir / "c3_marginal_gains.csv")
    c1_v = _read_csv(tables_dir / "c1_variance_prediction.csv")
    if c3_m and c1_v:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        ax0 = axes[0]
        for model, col in (("sd20", "#1f77b4"), ("sd14", "#d62728")):
            s_l = [r for r in c3_m if r["model"] == model and r["series"] == "fixed_h4_vary_l"]
            s_h = [r for r in c3_m if r["model"] == model and r["series"] == "fixed_l1_vary_h"]
            if s_l:
                ax0.plot([int(r["l"]) for r in s_l], [float(r["mean_tpr1"]) * 100 for r in s_l], marker="o", color=col, linestyle="-", label=f"{model.upper()} h=4, vary l")
            if s_h:
                ax0.plot([int(r["h"]) for r in s_h], [float(r["mean_tpr1"]) * 100 for r in s_h], marker="s", color=col, linestyle="--", label=f"{model.upper()} l=1, vary h")
        ax0.set_title("Phase C3: Marginal Gains (R2 16 Blocks)")
        ax0.set_xlabel("Probes Varied (l or h)")
        ax0.set_ylabel("Mean Strict TPR@1%FPR (%)")
        ax0.legend(loc="best")

        ax1 = axes[1]
        sub_v = [r for r in c1_v if r["split"] == "train_0_7_eval_8_15"]
        for model, col in (("sd20", "#1f77b4"), ("sd14", "#d62728")):
            mv = [r for r in sub_v if r["model"] == model]
            px = [float(r["pred_var_mean"]) for r in mv]
            oy = [float(r["obs_var_mean"]) for r in mv]
            ax1.scatter(px, oy, color=col, s=24, alpha=0.75, label=model.upper())
        all_vals = [float(r["obs_var_mean"]) for r in sub_v] + [float(r["pred_var_mean"]) for r in sub_v]
        if all_vals:
            lim = max(all_vals) * 1.05
            ax1.plot([0, lim], [0, lim], "k--", lw=1.0, label="y = x")
        ax1.set_title("Phase C1: Predicted vs Observed Score Variance (R2 0-7 -> 8-15)")
        ax1.set_xlabel("Formula Predicted Variance V(h,l,s)")
        ax1.set_ylabel("Observed Cross-Block Variance")
        ax1.legend(loc="best")
        _save_fig(fig, fig_dir, "c_marginal_and_variance")
        generated.append("c_marginal_and_variance")

    # 4. Phase D: Threshold transfer actual FPR vs TPR (alpha=0.01)
    d_rows = _read_csv(tables_dir / "d_threshold_transfer.csv")
    if d_rows:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        reg_styles = {
            "D0_empirical_roc": ("o", "black", "D0 Empirical ROC"),
            "D1_same_noise_new_prompts": ("s", "#2ca02c", "D1 Same Noise"),
            "D2_cross_noise_ring": ("^", "#ff7f0e", "D2 Cross Noise"),
            "D3_frozen_r2dev_to_r2eval": ("D", "#9467bd", "D3 Frozen (0-7->8-15)"),
        }
        for ax_i, model in enumerate(("sd20", "sd14")):
            ax = axes[ax_i]
            ax.axvline(1.0, color="red", linestyle="--", lw=1.0, label="Target 1% FPR")
            for reg, (mk, col, lbl) in reg_styles.items():
                sub = [r for r in d_rows if r["model"] == model and r["regime"] == reg and float(r["alpha"]) == 0.01]
                if not sub:
                    continue
                fx = [float(r["mean_actual_fpr"]) * 100.0 for r in sub]
                ty = [float(r["mean_tpr"]) * 100.0 for r in sub]
                ax.scatter(fx, ty, marker=mk, color=col, s=46, label=lbl, alpha=0.9)
                for r, x, y in zip(sub, fx, ty):
                    if r["method"] in ("H3L1", "H2L2", "H4L0"):
                        ax.annotate(r["method"], (x, y), fontsize=7.5, xytext=(3, 2), textcoords="offset points")
            ax.set_title(f"{model.upper()} Fixed Threshold Transfer (Target α=1%)")
            ax.set_xlabel("Mean Actual Held-Out FPR (%)")
            ax.set_ylabel("Mean Held-Out TPR (%)")
            ax.legend(loc="best", fontsize=7.8)
        _save_fig(fig, fig_dir, "d_threshold_transfer")
        generated.append("d_threshold_transfer")

    # 5. Latency vs TPR (A + G1)
    a_lat = _read_csv(tables_dir / "a_latency_summary.csv")
    g1_lat = _read_csv(tables_dir / "g1_latency_summary.csv")
    g1_sum = _read_csv(tables_dir / "g1_summary.csv")
    if a_lat and a_sum:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        for ax_i, model in enumerate(("sd20", "sd14")):
            ax = axes[ax_i]
            pts = []
            # Phase A points
            as_row = [r for r in a_sum if r["model"] == model]
            if as_row:
                for mid, k_tpr in (("H2L2", "h2l2_mean_tpr1"), ("H3L1", "h3l1_mean_tpr1")):
                    lr = [r for r in a_lat if r["model"] == model and r["method"] == mid]
                    if lr:
                        pts.append((f"A:{mid}", float(lr[0]["e2e_p50_ms"]), float(as_row[0][k_tpr]) * 100.0, "#1f77b4"))
            # Phase G1 points
            for gr in g1_sum:
                if gr["model"] != model:
                    continue
                if gr["contrast"] == "H7L1 - H4L4":
                    for mid, kt in (("H7L1", "mean_a_tpr1"), ("H4L4", "mean_b_tpr1")):
                        lr = [r for r in g1_lat if r["model"] == model and r["method"] == mid]
                        if lr:
                            pts.append((f"G1:{mid}", float(lr[0]["e2e_p50_ms"]), float(gr[kt]) * 100.0, "#d62728"))
                elif "H4L0" in gr["contrast"]:
                    lr = [r for r in g1_lat if r["model"] == model and r["method"] == "H4L0"]
                    if lr:
                        pts.append(("G1:H4L0", float(lr[0]["e2e_p50_ms"]), float(gr["mean_a_tpr1"]) * 100.0, "#2ca02c"))
            for lbl, lx, ty, col in pts:
                ax.scatter([lx], [ty], color=col, s=60, zorder=3)
                ax.annotate(lbl, (lx, ty), xytext=(5, 4), textcoords="offset points", fontsize=8.5)
            ax.set_title(f"{model.upper()} Native E2E Median Latency vs Strict TPR@1%FPR")
            ax.set_xlabel("Measured E2E Median Latency (ms/prompt)")
            ax.set_ylabel("Mean Strict TPR@1%FPR (%)")
        _save_fig(fig, fig_dir, "latency_vs_tpr")
        generated.append("latency_vs_tpr")

    return generated


if __name__ == "__main__":
    figs = plot_all(Path(sys.argv[1]))
    print("GENERATED_FIGURES:", ",".join(figs))
