"""Publication-quality PDF+PNG figure generator for Night05 (runs in `quant` Python env with matplotlib)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _save_fig(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(out_dir: Path) -> List[str]:
    tables = out_dir / "tables"
    fig_dir = out_dir / "figures"
    generated: List[str] = []

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 150,
    })

    # ---- Fig 1: P Conditional Strength Prediction & Residual Diagnostics (R2 F_neg Dev/Screen) ----
    frozen_p_path = out_dir / "provenance" / "frozen_p_models.json"
    if frozen_p_path.exists():
        fp = json.loads(frozen_p_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        for ax, model, title in zip(axes, ("sd20", "sd14"), ("SD2.0 (Old F_neg=136, Dev R2 0-7 -> Scr 8-15)", "SD1.4 (Old F_neg=136, Dev R2 0-7 -> Scr 8-15)")):
            m = fp["models"][model]
            pred = np.array(m["oof_ridge_pred_f_neg"], dtype=float)
            true_scr = np.array(m["mu_scr_f_neg"], dtype=float)
            ax.scatter(pred, true_scr, s=22, alpha=0.7, color="#1f77b4", edgecolors="none", label="F_neg prompts (OOF)")
            lo = min(pred.min(), true_scr.min())
            hi = max(pred.max(), true_scr.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, alpha=0.7, label="y = x")
            # Decile calibration bins
            qs = np.percentile(pred, np.linspace(0, 100, 11))
            bx, by = [], []
            for i in range(10):
                mask = (pred >= qs[i]) & (pred <= qs[i + 1] if i == 9 else pred < qs[i + 1])
                if mask.any():
                    bx.append(pred[mask].mean())
                    by.append(true_scr[mask].mean())
            ax.plot(bx, by, "o-", color="#d62728", lw=1.6, ms=4.5, label="Decile mean")
            r2 = 1.0 - np.sum((true_scr - pred) ** 2) / max(1e-12, np.sum((true_scr - true_scr.mean()) ** 2))
            ax.set_title(f"{title}\nOOF New-Noise R² = {r2:.3f}")
            ax.set_xlabel("Predicted Normal Conditional Strength μ̂(c)")
            ax.set_ylabel("Observed Mean Norm μ_scr(c) (R2 blocks 8-15)")
            ax.grid(alpha=0.25)
            ax.legend(loc="upper left")
        fig.suptitle("Fig 1. Prompt Conditional Strength Prediction & Decile Calibration (Old Text, Dev/Screen)", y=1.02)
        _save_fig(fig, fig_dir, "fig1_p_predict_and_residuals")
        generated.append("fig1_p_predict_and_residuals")

    # ---- Fig 2: Raw vs P-Ridge 3x3 External Alert-Rate Heatmaps + P-MAE vs Q-TPR Tradeoff ----
    mat_rows = _read_csv(tables / "p4_external_transfer_matrix.csv")
    pmae_rows = _read_csv(tables / "p5_external_pmae_summary.csv")
    q_con_rows = _read_csv(tables / "p3_old_q_contrasts.csv")
    if mat_rows and pmae_rows:
        doms = ["G", "D", "COCO"]
        fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
        for ax, var, ttl in zip(axes[:2], ("P0", "P_Ridge"), ("SD2.0 Raw (P0) Alert Rate (%)", "SD2.0 P-Ridge Alert Rate (%)")):
            grid = np.full((3, 3), np.nan)
            for r in mat_rows:
                if r["model"] == "sd20" and r["variant"] == var and r["alpha"] == "0.01" and r["cal_domain"] in doms and r["test_domain"] in doms:
                    grid[doms.index(r["cal_domain"]), doms.index(r["test_domain"])] = float(r["mean_alert_rate"]) * 100.0
            im = ax.imshow(grid, cmap="YlOrRd", vmin=0.0, vmax=max(6.0, float(np.nanmax(grid))))
            ax.set_xticks(range(3)); ax.set_xticklabels(doms)
            ax.set_yticks(range(3)); ax.set_yticklabels(doms)
            ax.set_xlabel("Test Domain (A3 Unlabeled)")
            ax.set_ylabel("Calibration Domain (m=500, α=1%)")
            ax.set_title(ttl)
            for i in range(3):
                for j in range(3):
                    if np.isfinite(grid[i, j]):
                        ax.text(j, i, f"{grid[i, j]:.2f}%", ha="center", va="center", color="black", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax3 = axes[2]
        pm_map = {r["variant"]: float(r["p_mae_pp"]) for r in pmae_rows if r["model"] == "sd20"}
        qt_map = {r["variant"]: float(r["delta_tpr1_pp"]) for r in q_con_rows if r["model"] == "sd20"}
        qt_map["P0"] = 0.0
        for v in ["P0", "P_length", "P_partial", "P_Ridge", "P_log", "P_scale", "P_no_trunc", "P_gam"]:
            if v in pm_map and v in qt_map:
                ax3.scatter(pm_map[v], qt_map[v], s=55, label=v)
                ax3.annotate(v, (pm_map[v], qt_map[v]), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
        ax3.axhline(0.0, color="gray", ls="--", lw=0.8)
        ax3.axhline(-1.0, color="red", ls=":", lw=0.9, label="-1 pp non-inferiority")
        ax3.set_xlabel("External Cross-Domain P-MAE (pp, lower=better)")
        ax3.set_ylabel("Old Q-set ΔStrict TPR@1% vs P0 (pp)")
        ax3.set_title("SD2.0 Drift Reduction vs Recall Tradeoff")
        ax3.grid(alpha=0.25)
        fig.suptitle("Fig 2. External 3×3 Calibration-Test Alert Rates (A3 Unlabeled, New Holdout) & Q-set Recall Cost", y=1.03)
        _save_fig(fig, fig_dir, "fig2_p_domain_heatmap_and_tradeoff")
        generated.append("fig2_p_domain_heatmap_and_tradeoff")

    # ---- Fig 3: Noise Reliability Predicted Score vs True Q-set Quality (530000 Confirm) ----
    sc_rows = _read_csv(tables / "r5_col_pred_vs_true.csv")
    if sc_rows:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        for ax, model, ttl in zip(axes, ("sd20", "sd14"), ("SD2.0 (24 new blocks × 8 cols = 192)", "SD1.4 (12 new blocks × 8 cols = 96)")):
            sub = [r for r in sc_rows if r["model"] == model]
            if not sub:
                continue
            x = np.array([float(r["pred_R_N16"]) for r in sub])
            y = np.array([float(r["true_q_tpr1"]) * 100.0 for r in sub])
            top3 = np.array([int(r["in_R_N16_top3"]) == 1 for r in sub])
            ax.scatter(x[~top3], y[~top3], s=22, alpha=0.55, color="#7f7f7f", label="Not selected")
            ax.scatter(x[top3], y[top3], s=30, alpha=0.85, color="#d62728", label="Selected Top-3 (R_N16)")
            ax.set_title(ttl)
            ax.set_xlabel("Prospective Frozen R-N16 Predicted Score")
            ax.set_ylabel("True Single-Col Q Strict TPR@1% (%)")
            ax.grid(alpha=0.25)
            ax.legend(loc="lower right")
        fig.suptitle("Fig 3. Prospective Noise Reliability Prediction vs True Single-Column Quality (530000 New Noise, Old Q Text)", y=1.02)
        _save_fig(fig, fig_dir, "fig3_r_pred_vs_true_scatter")
        generated.append("fig3_r_pred_vs_true_scatter")

    # ---- Fig 4: Random vs Selected vs Oracle TPR@1% Distributions (530000 Confirm) ----
    pb_rows = _read_csv(tables / "r5_530000_per_block.csv")
    if pb_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
        cols_plot = ["R0_rand56_mean", "R0_random3", "R_X_top3", "R_N_simple_top3", "R_N16_top3", "R_P_top3", "H4L0_fixed0123", "R_oracle56"]
        short_lbl = ["Rand56\nMean", "Rand3\n1-Draw", "R-X", "R-N\nSimple", "R-N16\n(Main)", "R-P\n(Upper)", "H4L0\n(B=4)", "Oracle\n(Post-hoc)"]
        for ax, model, ttl in zip(axes, ("sd20", "sd14"), ("SD2.0 H3L0 (24 New Blocks)", "SD1.4 H3L1 (12 New Blocks)")):
            sub = [r for r in pb_rows if r["model"] == model]
            if not sub:
                continue
            data = [[float(r[c]) * 100.0 for r in sub] for c in cols_plot]
            bp = ax.boxplot(data, tick_labels=short_lbl, patch_artist=True, showmeans=True)
            colors = ["#aec7e8", "#c7c7c7", "#ffbb78", "#98df8a", "#d62728", "#9467bd", "#17becf", "#bcbd22"]
            for patch, col in zip(bp["boxes"], colors):
                patch.set_facecolor(col)
                patch.set_alpha(0.75)
            ax.set_title(ttl)
            ax.set_ylabel("Q-set Strict TPR@1%FPR (%)")
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle("Fig 4. Noise Selection TPR@1% Distributions Across Independent 530000 Blocks (Old Q Text, New Noise)", y=1.02)
        _save_fig(fig, fig_dir, "fig4_r_tpr_distributions")
        generated.append("fig4_r_tpr_distributions")

    # ---- Fig 5: G Dynamic Early-Exit Risk, False Exits & Latency-TPR Pareto (550000 Confirm) ----
    g_sum = _read_csv(tables / "g2_550000_method_summary.csv")
    g_pb = _read_csv(tables / "g2_550000_per_block.csv")
    if g_sum and g_pb:
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
        ax1 = axes[0]
        sub_s = [r for r in g_sum if r["model"] == "sd20" and r["method"] in ("H3L1", "H3L0", "H2L0", "H4L0", "F1_r5", "G_main", "G_guard", "G_X", "G_random_disable")]
        for r in sub_s:
            ms = float(r["mean_probe_ms"])
            tpr = float(r["mean_tpr1"]) * 100.0
            ax1.scatter(ms, tpr, s=60)
            ax1.annotate(r["method"], (ms, tpr), xytext=(4, 3), textcoords="offset points", fontsize=8)
        ax1.set_xlabel("Mean GPU Probe Latency (ms/req)")
        ax1.set_ylabel("Mean Q Strict TPR@1% (%)")
        ax1.set_title("SD2.0 550000 Pareto: Static vs Dynamic Gating")
        ax1.grid(alpha=0.25)

        ax2 = axes[1]
        sub_b = [r for r in g_pb if r["model"] == "sd20"]
        blks = [int(r["block"]) for r in sub_b]
        f1_miss = [int(r["F1_missed_exit_own"]) for r in sub_b]
        gm_miss = [int(r["G_main_missed_exit_own"]) for r in sub_b]
        x = np.arange(len(blks))
        ax2.bar(x - 0.18, f1_miss, width=0.35, color="#ff7f0e", label="F1_r5 false exits")
        ax2.bar(x + 0.18, gm_miss, width=0.35, color="#1f77b4", label="G_main false exits")
        ax2.set_xticks(x); ax2.set_xticklabels([str(b) for b in blks], fontsize=7)
        ax2.set_xlabel("550000 Block ID")
        ax2.set_ylabel("False-Exit Missed Positives (count)")
        ax2.set_title("SD2.0 Per-Block False Exits: F1_r5 vs G_main")
        ax2.legend()
        ax2.grid(axis="y", alpha=0.25)
        fig.suptitle("Fig 5. Reliability-Gated Early Exit (550000 New Noise, Old Q Text)", y=1.02)
        _save_fig(fig, fig_dir, "fig5_g_risk_and_rescue")
        generated.append("fig5_g_risk_and_rescue")

    # ---- Fig 6: Reuse Q vs Amortized Real E2E Latency & J 2x2 Interaction ----
    cost_rows = _read_csv(tables / "c9_cost_amortization.csv")
    j_rows = _read_csv(tables / "j1_interaction_2x2.csv")
    if cost_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
        ax1 = axes[0]
        for strat, ls in (("H3L0_static", "--"), ("H4L0_static", ":"), ("R_N16_H3L0", "-"), ("R_U_H3L0", "-."), ("H3L1_static", "--"), ("G_main_dynamic", "-")):
            sub = [r for r in cost_rows if r["model"] == "sd20" and r["strategy"] == strat]
            if not sub:
                continue
            qs = [int(r["reuse_Q"]) for r in sub]
            ms = [float(r["amortized_e2e_ms"]) for r in sub]
            ax1.plot(qs, ms, marker="o", ms=4, ls=ls, label=strat)
        ax1.set_xscale("log")
        ax1.set_yscale("log")
        ax1.set_xlabel("Noise Reuse Count Q (log scale)")
        ax1.set_ylabel("Amortized Real E2E Latency (ms/req, log)")
        ax1.set_title("SD2.0 Real Amortized E2E Latency vs Reuse Q")
        ax1.grid(True, which="both", alpha=0.25)
        ax1.legend(fontsize=7.5)

        ax2 = axes[1]
        if j_rows:
            x = np.arange(len(j_rows))
            w = 0.18
            for idx, (col, lbl) in enumerate((("Y00_rand_P0", "Rand + P0"), ("Y10_rand_PRidge", "Rand + P-Ridge"), ("Y01_RN16_P0", "R-N16 + P0"), ("Y11_RN16_PRidge", "R-N16 + P-Ridge"))):
                vals = [float(r[col]) * 100.0 for r in j_rows]
                ax2.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl)
            ax2.set_xticks(x)
            ax2.set_xticklabels([f"{r['model'].upper()}\n({r['budget_cfg']}, N={r['n_blocks']})" for r in j_rows])
            ax2.set_ylabel("Q-set Strict TPR@1%FPR (%)")
            ax2.set_title("J 2×2 Interaction: Prompt Correction × Noise Selection")
            ax2.legend(fontsize=7.5)
            ax2.grid(axis="y", alpha=0.25)
        fig.suptitle("Fig 6. Deployment Cost Amortization & P×R 2×2 Interaction (530000 New Noise)", y=1.02)
        _save_fig(fig, fig_dir, "fig6_cost_amortization_and_j")
        generated.append("fig6_cost_amortization_and_j")

    return generated


if __name__ == "__main__":
    batch = Path(sys.argv[1])
    figs = generate_all_figures(batch)
    print("Generated figures:", figs)
