"""Headless publication-grade plotting for Night04 (6 required PDF + PNG figures, reads ONLY tables/*.csv)."""

from __future__ import annotations

import csv
import json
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


def _save(fig, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_all(root_dir: Path) -> List[str]:
    tables = root_dir / "tables"
    fig_dir = root_dir / "figures"
    prov = root_dir / "provenance"
    generated: List[str] = []

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.28})
    tstar_map = {}
    if (prov / "frozen_tstar.json").exists():
        ft = json.loads((prov / "frozen_tstar.json").read_text(encoding="utf-8"))
        tstar_map = {m: int(v["t_star"]) for m, v in ft.get("models", {}).items()}

    # Fig 1: Timestep scan (mean TPR, P10, AUC across 8 timesteps)
    b2 = _read_csv(tables / "b2_coarse_scan.csv")
    if b2:
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.8), sharex=True)
        for row_i, model in enumerate(("sd20", "sd14")):
            sub = [r for r in b2 if r["model"] == model and r["method"] == "H3L1"]
            sub.sort(key=lambda r: int(r["timestep"]), reverse=True)
            ts = [int(r["timestep"]) for r in sub]
            metrics = [("mean_tpr2", "Mean Strict TPR@2% (%)"), ("p10_tpr2", "P10 Strict TPR@2% (%)"), ("mean_auc", "Mean AUC")]
            for col_i, (mk, ylabel) in enumerate(metrics):
                ax = axes[row_i, col_i]
                vals = [float(r[mk]) * (100.0 if "tpr" in mk else 1.0) for r in sub]
                ax.plot(ts, vals, marker="o", linewidth=1.8, color="#1f77b4" if model == "sd20" else "#d62728")
                ax.axvline(981, color="black", linestyle="--", lw=1.0, label="t=981")
                if model in tstar_map:
                    ax.axvline(tstar_map[model], color="green", linestyle=":", lw=1.6, label=f"t*={tstar_map[model]}")
                ax.invert_xaxis()
                if row_i == 0:
                    ax.set_title(ylabel)
                if col_i == 0:
                    ax.set_ylabel(f"{model.upper()}\n{ylabel}")
                if row_i == 1:
                    ax.set_xlabel("High-Noise Timestep t (DDIM 50-step)")
                ax.legend(loc="best", fontsize=7.5)
        fig.suptitle("Figure 1: Coarse Timestep Scan (H3L1 across t=981..501, 6 dev blocks)", y=1.01)
        _save(fig, fig_dir, "fig1_timestep_scan")
        generated.append("fig1_timestep_scan")

    # Fig 2: Scale ablation (Pure N, Raw H3L1, Analytical Rescaled, Dev IQR Matched)
    b3 = _read_csv(tables / "b3_scale_ablation.csv")
    if b3:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        styles = {
            "pure_N_H3L0": ("o--", "gray", "Pure N (H3L0)"),
            "raw_H3L1": ("s-", "#1f77b4", "Raw H3L1 (N_t + γC)"),
            "analytical_rescaled_H3L1": ("^-", "#ff7f0e", "Analytical Rescaled"),
            "dev_iqr_matched_H3L1": ("D-", "#2ca02c", "Dev Median/IQR Matched"),
        }
        for ax_i, model in enumerate(("sd20", "sd14")):
            ax = axes[ax_i]
            for reg, (st, col, lbl) in styles.items():
                sub = [r for r in b3 if r["model"] == model and r["regime"] == reg]
                sub.sort(key=lambda r: int(r["timestep"]), reverse=True)
                if not sub:
                    continue
                ax.plot([int(r["timestep"]) for r in sub], [float(r["mean_tpr1"]) * 100.0 for r in sub], st, color=col, label=lbl, lw=1.6)
            ax.invert_xaxis()
            ax.set_title(f"{model.upper()} Scale vs Ranking Ablation (6 Screen Blocks)")
            ax.set_xlabel("Timestep t")
            ax.set_ylabel("Mean Strict TPR@1%FPR (%)")
            ax.legend(loc="best", fontsize=8)
        _save(fig, fig_dir, "fig2_scale_ablation")
        generated.append("fig2_scale_ablation")

    # Fig 3: External domain transfer heatmap (alpha=0.01, H3L1_981)
    d_rows = _read_csv(tables / "d_external_transfer.csv")
    if d_rows:
        doms = ["old_nmem", "G", "D", "C_flickr30k"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax_i, model in enumerate(("sd20", "sd14")):
            ax = axes[ax_i]
            mat = np.full((len(doms), len(doms)), np.nan)
            for r in d_rows:
                if r["model"] == model and r["panel"] == "standard_m500" and float(r["alpha"]) == 0.01 and r["method"] == "H3L1_981":
                    if r["cal_domain"] in doms and r["test_domain"] in doms:
                        mat[doms.index(r["cal_domain"]), doms.index(r["test_domain"])] = float(r["mean_alert_rate"]) * 100.0
            im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=max(3.0, float(np.nanmax(mat)) if not np.all(np.isnan(mat)) else 3.0))
            ax.set_xticks(range(len(doms))); ax.set_xticklabels(doms, rotation=25)
            ax.set_yticks(range(len(doms))); ax.set_yticklabels(doms)
            ax.set_xlabel("Test Domain (A3 Unlabeled Alert Rate %)")
            ax.set_ylabel("Calibration Domain (Target α=1%)")
            ax.set_title(f"{model.upper()} H3L1(981) Cross-Domain Alert Rate (%)")
            for i in range(len(doms)):
                for j in range(len(doms)):
                    if not np.isnan(mat[i, j]):
                        ax.text(j, i, f"{mat[i,j]:.2f}%", ha="center", va="center", fontsize=8.5, color="black")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        _save(fig, fig_dir, "fig3_external_transfer_heatmap")
        generated.append("fig3_external_transfer_heatmap")

    # Fig 4: Accuracy vs Real Latency Pareto (mean & P95)
    v_sum = _read_csv(tables / "v_method_summary.csv")
    if v_sum:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        for ax_i, model in enumerate(("sd20", "sd14")):
            ax = axes[ax_i]
            sub = [r for r in v_sum if r["model"] == model]
            for r in sub:
                m = r["method"]
                col = "#d62728" if ("F1" in m or "Angle" in m or "Late" in m) else ("#ff7f0e" if "random" in m else "#1f77b4")
                mk = "D" if ("F1" in m or "Angle" in m) else ("x" if "random" in m else "o")
                ax.scatter([float(r["mean_e2e_ms"])], [float(r["mean_tpr1"]) * 100.0], color=col, marker=mk, s=55)
                ax.annotate(m, (float(r["mean_e2e_ms"]), float(r["mean_tpr1"]) * 100.0), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
            ax.set_title(f"{model.upper()} Pareto: Mean E2E Latency vs Strict TPR@1%FPR")
            ax.set_xlabel("Measured Mean E2E Latency (ms/prompt)")
            ax.set_ylabel("Mean Strict TPR@1%FPR (%)")
        _save(fig, fig_dir, "fig4_accuracy_vs_latency")
        generated.append("fig4_accuracy_vs_latency")

    # Fig 5: Gating risk & false-exit attribution
    fe = _read_csv(tables / "v_false_exit_attribution.csv")
    if fe:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        for ax_i, model in enumerate(("sd20", "sd14")):
            ax = axes[ax_i]
            sub = [r for r in fe if r["model"] == model]
            blks = [int(r["block"]) for r in sub]
            ax.bar(blks, [int(r["missed_due_to_early_exit"]) for r in sub], label="Missed TP from early-exit", color="#d62728", alpha=0.85)
            ax.bar(blks, [int(r["gained_tp"]) for r in sub], bottom=[int(r["missed_due_to_early_exit"]) for r in sub], label="Gained TP", color="#2ca02c", alpha=0.7)
            ax.set_title(f"{model.upper()} F1_v3 Early-Exit Attribution per Block")
            ax.set_xlabel("Validation Block b")
            ax.set_ylabel("Positive Prompt Count")
            ax.legend(loc="best", fontsize=8)
        _save(fig, fig_dir, "fig5_gating_risk")
        generated.append("fig5_gating_risk")

    # Fig 6: Primary paired diffs scatter + Phase E 2x2 interaction
    v_pb = _read_csv(tables / "v_per_block.csv")
    e_rows = _read_csv(tables / "e_interaction_2x2.csv")
    if v_pb:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        ax0 = axes[0]
        # SD20 per-block paired diffs for Time primary & Efficiency primary
        b_h3 = {int(r["block"]): float(r["strict_tpr1"]) * 100.0 for r in v_pb if r["model"] == "sd20" and r["method"] == "H3L1_981"}
        b_ts = {int(r["block"]): float(r["strict_tpr1"]) * 100.0 for r in v_pb if r["model"] == "sd20" and r["method"] == "H3L1_tstar"}
        b_f1 = {int(r["block"]): float(r["strict_tpr1"]) * 100.0 for r in v_pb if r["model"] == "sd20" and r["method"] == "F1_v3_981"}
        blks = sorted(b_h3.keys())
        ax0.axhline(0.0, color="black", linestyle="--", lw=1.0)
        if b_ts:
            ax0.scatter(blks, [b_ts[b] - b_h3[b] for b in blks], color="#1f77b4", s=45, label="Time: H3L1(t*) - H3L1(981)")
        if b_f1:
            ax0.scatter(blks, [b_f1[b] - b_h3[b] for b in blks], color="#d62728", marker="^", s=45, label="Eff: F1_v3(981) - H3L1(981)")
        ax0.set_title("SD20 Phase V Primary Paired Diffs (All Blocks Shown)")
        ax0.set_xlabel("Validation Block b")
        ax0.set_ylabel("ΔStrict TPR@1%FPR (pp)")
        ax0.legend(loc="best", fontsize=8)

        ax1 = axes[1]
        if e_rows:
            x = np.arange(len(e_rows))
            w = 0.2
            for k_i, (col, lbl) in enumerate([("H3L1_981_tpr1", "981 Static"), ("Dyn_981_tpr1", "981 Dyn"), ("H3L1_tstar_tpr1", "t* Static"), ("Dyn_tstar_tpr1", "t* Dyn")]):
                ax1.bar(x + (k_i - 1.5) * w, [float(r[col]) * 100.0 for r in e_rows], width=w, label=lbl)
            ax1.set_xticks(x); ax1.set_xticklabels([r["model"].upper() for r in e_rows])
            ax1.set_ylabel("Mean Strict TPR@1%FPR (%)")
            ax1.set_title("Phase E: 2x2 Timestep x Dynamic Routing Interaction")
            ax1.legend(loc="best", fontsize=8)
        _save(fig, fig_dir, "fig6_primary_diffs_and_interaction")
        generated.append("fig6_primary_diffs_and_interaction")

    return generated


if __name__ == "__main__":
    figs = plot_all(Path(sys.argv[1]))
    print("GENERATED_FIGURES:", ",".join(figs))
