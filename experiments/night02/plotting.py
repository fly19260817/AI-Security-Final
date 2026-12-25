"""Headless paper-quality plotting for Night02 (PDF + 300 DPI PNG, rebuilt strictly from CSVs)."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _save_both(fig, figures_dir: Path, stem: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(figures_dir / f"{stem}.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_budget_curve(tables_dir: Path, figures_dir: Path) -> bool:
    rows = _read_csv(tables_dir / "budget.csv")
    if not rows:
        return False
    models = [m for m in ("sd20", "sd14") if any(r["model"] == m for r in rows)]
    if not models:
        return False

    fig, axes = plt.subplots(len(models), 2, figsize=(11.0, 4.0 * len(models)), squeeze=False)
    for ri, m in enumerate(models):
        mrows = [r for r in rows if r["model"] == m and r["role"] in ("norm", "paper", "asymmetric")]
        for ci, (col_k, ylabel) in enumerate((("mean_strict_tpr1", "Strict TPR@1%FPR"), ("mean_auc", "ROC AUC"))):
            ax = axes[ri, ci]
            for role, style, color, label in (
                ("norm", "o-", "#1f77b4", "Norm-only (HhL0)"),
                ("paper", "s-", "#d62728", "Paper Equal (HkLk)"),
                ("asymmetric", "^", "#2ca02c", "Asymmetric (HhLl)"),
            ):
                sub = sorted([r for r in mrows if r["role"] == role], key=lambda x: (int(x["budget"]), int(x["high"])))
                if not sub:
                    continue
                xs = [int(r["budget"]) for r in sub]
                ys = [float(r[col_k]) for r in sub]
                if role == "asymmetric":
                    ax.scatter(xs, ys, marker="^", color=color, s=55, zorder=4, label=label)
                    for r in sub:
                        ax.annotate(r["method"], (int(r["budget"]), float(r[col_k])), fontsize=7.5, xytext=(4, 2), textcoords="offset points")
                else:
                    ax.plot(xs, ys, style, color=color, linewidth=2.0, markersize=6, label=label)
            ax.set_title(f"{m.upper()} Fixed-Budget Allocation - {ylabel}")
            ax.set_xlabel("Probe Budget B = h + l")
            ax.set_ylabel(ylabel)
            ax.set_xticks([1, 2, 4, 8])
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=8.5)
    fig.tight_layout()
    _save_both(fig, figures_dir, "budget_curve")
    return True


def plot_paired_block_diffs(tables_dir: Path, figures_dir: Path) -> bool:
    pb_rows = _read_csv(tables_dir / "per_block.csv")
    ci_rows = _read_csv(tables_dir / "paired_ci.csv")
    if not pb_rows or not ci_rows:
        return False

    by_key: Dict[Tuple[str, int, str], float] = {}
    for r in pb_rows:
        by_key[(r["model"], int(r["block"]), r["method"])] = float(r["block_mean_strict_tpr1"])

    contrasts = [
        ("sd20", "H2L0", "H1L1", "SD20 B=2\n(Primary)"),
        ("sd20", "H4L0", "H2L2", "SD20 B=4"),
        ("sd20", "H8L0", "H4L4", "SD20 B=8"),
        ("sd14", "H2L0", "H1L1", "SD14 B=2"),
        ("sd14", "H4L0", "H2L2", "SD14 B=4"),
        ("sd14", "H8L0", "H4L4", "SD14 B=8"),
    ]
    ci_map = {(r["model"], r["method_A"], r["method_B"]): r for r in ci_rows}

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    rng = np.random.default_rng(0)
    xticks, xlabels = [], []
    for i, (m, mA, mB, lbl) in enumerate(contrasts):
        blks = sorted({b for (mm, b, meth) in by_key if mm == m and meth == mA})
        diffs = [(by_key[(m, b, mA)] - by_key[(m, b, mB)]) * 100.0 for b in blks if (m, b, mB) in by_key]
        if not diffs:
            continue
        xticks.append(i)
        xlabels.append(lbl)
        jitter = rng.uniform(-0.15, 0.15, size=len(diffs))
        color = "#d62728" if m == "sd20" else "#1f77b4"
        ax.scatter(np.full(len(diffs), i) + jitter, diffs, color=color, alpha=0.55, s=28, zorder=3)
        mu = float(np.mean(diffs))
        ci_r = ci_map.get((m, mA, mB))
        if ci_r and ci_r.get("block_tpr_ci95_lo_pp"):
            lo = float(ci_r["block_tpr_ci95_lo_pp"])
            hi = float(ci_r["block_tpr_ci95_hi_pp"])
            ax.errorbar([i], [mu], yerr=[[mu - lo], [hi - mu]], fmt="D", color="black", capsize=5, linewidth=2.0, markersize=6, zorder=5)
        else:
            ax.plot([i], [mu], "D", color="black", markersize=6, zorder=5)

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.2)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Paired ΔStrict TPR@1%FPR (pp): H2kL0 - HkLk")
    ax.set_title("Paired Block Differences Across Budgets (16 Independent Blocks + 95% Block CI)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    _save_both(fig, figures_dir, "paired_block_diffs")
    return True


def plot_fpr_curve(tables_dir: Path, figures_dir: Path) -> bool:
    rows = _read_csv(tables_dir / "fpr_curve.csv")
    if not rows:
        return False
    models = [m for m in ("sd20", "sd14") if any(r["model"] == m for r in rows)]
    if not models:
        return False

    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 4.2), squeeze=False)
    for ci, m in enumerate(models):
        ax = axes[0, ci]
        for feat, color, style in (("N", "#1f77b4", "o-"), ("N+gamma*C", "#d62728", "s--")):
            grp: Dict[int, List[float]] = defaultdict(list)
            for r in rows:
                if r["model"] == m and r["feature"] == feat:
                    grp[int(r["fp_cap"])].append(float(r["strict_tpr"]))
            fps = sorted(grp.keys())
            if not fps:
                continue
            means = [float(np.mean(grp[k])) for k in fps]
            p10s = [float(np.percentile(grp[k], 10)) for k in fps]
            p90s = [float(np.percentile(grp[k], 90)) for k in fps]
            ax.plot(fps, means, style, color=color, linewidth=2.0, label=f"{feat} (mean)")
            ax.fill_between(fps, p10s, p90s, color=color, alpha=0.16)
        ax.axvline(5, color="gray", linestyle=":", linewidth=1.2, label="1% FPR (5/500)")
        ax.set_title(f"{m.upper()} Low-FPR Strict TPR Curve (128 Noises, P10-P90)")
        ax.set_xlabel("Allowed FP Cap (out of 500 nmem)")
        ax.set_ylabel("Strict TPR")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    _save_both(fig, figures_dir, "fpr_curve")
    return True


def plot_noise_distribution(tables_dir: Path, figures_dir: Path) -> bool:
    rows = _read_csv(tables_dir / "noise.csv")
    if not rows:
        return False
    models = [m for m in ("sd20", "sd14") if any(r["model"] == m for r in rows)]
    if not models:
        return False

    fig, axes = plt.subplots(len(models), 2, figsize=(11.0, 3.8 * len(models)), squeeze=False)
    for ri, m in enumerate(models):
        ax_tpr = axes[ri, 0]
        for feat, color in (("N", "#1f77b4"), ("N+gamma*C", "#d62728")):
            vals = [float(r["strict_tpr1"]) for r in rows if r["model"] == m and r["feature"] == feat]
            if vals:
                ax_tpr.hist(vals, bins=25, alpha=0.5, color=color, label=f"{feat} (mean={np.mean(vals):.3f})")
        ax_tpr.axvline(0.50, color="black", linestyle="--", linewidth=1.2, label="50% failure threshold")
        ax_tpr.set_title(f"{m.upper()} Single-Noise Strict TPR@1%FPR (128 Noises)")
        ax_tpr.set_xlabel("Strict TPR@1%FPR")
        ax_tpr.set_ylabel("Count")
        ax_tpr.grid(True, linestyle="--", alpha=0.35)
        ax_tpr.legend(fontsize=8.0)

        ax_c = axes[ri, 1]
        c_aucs = [float(r["auc"]) for r in rows if r["model"] == m and r["feature"] == "C"]
        if c_aucs:
            ax_c.hist(c_aucs, bins=25, alpha=0.7, color="#2ca02c", label=f"AUC(C) mean={np.mean(c_aucs):.3f}")
        ax_c.axvline(0.50, color="gray", linestyle="--", linewidth=1.2)
        ax_c.set_title(f"{m.upper()} Single-Noise Low-t Cosine AUC(C) (128 Noises)")
        ax_c.set_xlabel("AUC(C)")
        ax_c.set_ylabel("Count")
        ax_c.grid(True, linestyle="--", alpha=0.35)
        ax_c.legend(fontsize=8.5)
    fig.tight_layout()
    _save_both(fig, figures_dir, "noise_distribution")
    return True


def plot_robust_mean_p10(tables_dir: Path, figures_dir: Path) -> bool:
    rows = _read_csv(tables_dir / "budget.csv")
    if not rows:
        return False
    models = [m for m in ("sd20", "sd14") if any(r["model"] == m for r in rows)]
    if not models:
        return False

    fig, axes = plt.subplots(1, len(models), figsize=(5.8 * len(models), 4.4), squeeze=False)
    for ci, m in enumerate(models):
        ax = axes[0, ci]
        for h_val, color, marker in ((4, "#1f77b4", "o"), (8, "#d62728", "s")):
            sub = [r for r in rows if r["model"] == m and int(r["high"]) == h_val and int(r["low"]) == 0]
            if not sub:
                continue
            xs = [float(r["mean_strict_tpr1"]) for r in sub]
            ys = [float(r["p10_strict_tpr1"]) for r in sub]
            ax.scatter(xs, ys, color=color, marker=marker, s=65, label=f"H{h_val}L0 family")
            for r in sub:
                ax.annotate(r["aggregation"], (float(r["mean_strict_tpr1"]), float(r["p10_strict_tpr1"])),
                            fontsize=8.0, xytext=(4, 3), textcoords="offset points")
        ax.set_title(f"{m.upper()} Robust Aggregation: Mean vs P10 Strict TPR@1%")
        ax.set_xlabel("Mean Strict TPR@1%FPR")
        ax.set_ylabel("P10 Strict TPR@1%FPR")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    _save_both(fig, figures_dir, "robust_mean_p10")
    return True


def plot_latency_vs_tpr(tables_dir: Path, figures_dir: Path) -> bool:
    lat_rows = _read_csv(tables_dir / "latency.csv")
    bud_rows = _read_csv(tables_dir / "budget.csv")
    if not lat_rows or not bud_rows:
        return False
    tpr_map = {(r["model"], r["method"]): float(r["mean_strict_tpr1"]) for r in bud_rows}
    models = [m for m in ("sd20", "sd14") if any(r["model"] == m for r in lat_rows)]
    if not models:
        return False

    fig, axes = plt.subplots(1, len(models), figsize=(5.8 * len(models), 4.4), squeeze=False)
    for ci, m in enumerate(models):
        ax = axes[0, ci]
        sub = [r for r in lat_rows if r["model"] == m and (m, r["method"]) in tpr_map]
        for r in sub:
            x = float(r["e2e_median_ms"])
            y = tpr_map[(m, r["method"])]
            color = "#1f77b4" if int(r["low"]) == 0 else ("#d62728" if int(r["high"]) == int(r["low"]) else "#2ca02c")
            ax.scatter([x], [y], color=color, s=60)
            ax.annotate(r["method"], (x, y), fontsize=7.5, xytext=(4, 2), textcoords="offset points")
        ax.set_title(f"{m.upper()} Measured E2E Latency vs Strict TPR@1%FPR")
        ax.set_xlabel("Median E2E Latency (ms / prompt, RTX 4090)")
        ax.set_ylabel("Mean Strict TPR@1%FPR")
        ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    _save_both(fig, figures_dir, "latency_vs_tpr")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Night02 PDF + PNG figures from CSVs.")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    tdir = args.root / "tables"
    fdir = args.root / "figures"
    res = {
        "budget_curve": plot_budget_curve(tdir, fdir),
        "paired_block_diffs": plot_paired_block_diffs(tdir, fdir),
        "fpr_curve": plot_fpr_curve(tdir, fdir),
        "noise_distribution": plot_noise_distribution(tdir, fdir),
        "robust_mean_p10": plot_robust_mean_p10(tdir, fdir),
        "latency_vs_tpr": plot_latency_vs_tpr(tdir, fdir),
    }
    print(f"[NIGHT02-PLOTS] {res}", flush=True)


if __name__ == "__main__":
    main()
