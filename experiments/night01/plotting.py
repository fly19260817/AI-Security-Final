"""Headless plotting script for Night01 figures (rebuilt strictly from CSV / CSV.GZ outputs).

Uses matplotlib Agg backend; requires only Python stdlib + numpy + matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_prefix(tables_dir: Path, figures_dir: Path) -> bool:
    rows = _read_csv(tables_dir / "prefix.csv")
    if not rows:
        return False

    grouped: Dict[Tuple[str, str, int], List[Tuple[float, float]]] = defaultdict(list)
    for r in rows:
        grouped[(r["model"], r["variant"], int(r["k"]))].append(
            (float(r["auc"]), float(r["strict_tpr1"]))
        )

    models = [m for m in ("sd20", "sd14") if any(k[0] == m for k in grouped)]
    if not models:
        return False

    fig, axes = plt.subplots(len(models), 2, figsize=(10.5, 4.0 * len(models)), squeeze=False)
    style_map = {
        "N": ("o-", "#1f77b4", "N only"),
        "N+gamma*C": ("s-", "#2ca02c", "Paper (N + gamma*C)"),
        "N-2C": ("^-", "#d62728", "SD20 N - 2C"),
    }

    for row_i, model in enumerate(models):
        variants = [v for v in ("N", "N+gamma*C", "N-2C") if any(k[0] == model and k[1] == v for k in grouped)]
        for col_i, (metric_idx, ylabel) in enumerate(((0, "ROC AUC"), (1, "Strict TPR@1%FPR"))):
            ax = axes[row_i, col_i]
            for v in variants:
                ks = sorted({k[2] for k in grouped if k[0] == model and k[1] == v})
                means = [float(np.mean([x[metric_idx] for x in grouped[(model, v, k)]])) for k in ks]
                stds = [float(np.std([x[metric_idx] for x in grouped[(model, v, k)]])) for k in ks]
                fmt, color, label = style_map.get(v, ("o-", None, v))
                ax.errorbar(ks, means, yerr=stds, fmt=fmt, color=color, capsize=3, linewidth=1.8, label=label)
            ax.set_title(f"{model.upper()} Prefix Curve (n=4, k=1..4) - {ylabel}")
            ax.set_xlabel("Prefix Noise Count k")
            ax.set_ylabel(ylabel)
            ax.set_xticks([1, 2, 3, 4])
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=8.5)

    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "prefix.pdf", format="pdf")
    plt.close(fig)
    return True


def plot_cosine_distribution(features_dir: Path, figures_dir: Path) -> bool:
    # Load A phase features (n=4 preferred, fallback n=1) across available seeds
    data: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(lambda: {"C": [], "P": []})
    for fpath in sorted(features_dir.glob("A_*_n4_*_L1_*.csv.gz")):
        with gzip.open(fpath, "rt", encoding="utf-8", newline="") as gz:
            for r in csv.DictReader(gz):
                key = (r["model"], r["split"])
                data[key]["C"].append(float(r["C"]))
                data[key]["P"].append(float(r["P"]))

    if not data:
        for fpath in sorted(features_dir.glob("A_*_L1_*.csv.gz")):
            with gzip.open(fpath, "rt", encoding="utf-8", newline="") as gz:
                for r in csv.DictReader(gz):
                    key = (r["model"], r["split"])
                    data[key]["C"].append(float(r["C"]))
                    data[key]["P"].append(float(r["P"]))

    models = [m for m in ("sd14", "sd20") if (m, "mem") in data and (m, "nmem") in data]
    if not models:
        return False

    fig, axes = plt.subplots(len(models), 2, figsize=(10.5, 3.8 * len(models)), squeeze=False)
    for row_i, model in enumerate(models):
        for col_i, feat in enumerate(("C", "P")):
            ax = axes[row_i, col_i]
            mem_v = np.array(data[(model, "mem")][feat], dtype=np.float64)
            nmem_v = np.array(data[(model, "nmem")][feat], dtype=np.float64)
            lo = float(min(mem_v.min(), nmem_v.min()))
            hi = float(max(mem_v.max(), nmem_v.max()))
            bins = np.linspace(lo, hi, 40) if hi > lo else 20
            ax.hist(nmem_v, bins=bins, density=True, alpha=0.5, color="#1f77b4", label=f"nmem (mean={nmem_v.mean():.3f})")
            ax.hist(mem_v, bins=bins, density=True, alpha=0.5, color="#d62728", label=f"mem (mean={mem_v.mean():.3f})")
            ax.set_title(f"{model.upper()} {feat} Distribution (Phase A, n=4)")
            ax.set_xlabel("Spatial Mean Cosine C" if feat == "C" else "Max 8x8 Patch Cosine P")
            ax.set_ylabel("Density")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(fontsize=8.5)

    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "cosine_distribution.pdf", format="pdf")
    plt.close(fig)
    return True


def plot_time_factorial(tables_dir: Path, figures_dir: Path) -> bool:
    rows = _read_csv(tables_dir / "time_factorial.csv")
    if not rows:
        return False

    grouped: Dict[Tuple[str, int, str], List[Tuple[float, float]]] = defaultdict(list)
    for r in rows:
        grouped[(r["model"], int(r["t_low"]), r["score_mode"])].append(
            (float(r["auc"]), float(r["strict_tpr1"]))
        )

    models = [m for m in ("sd20", "sd14") if any(k[0] == m for k in grouped)]
    if not models:
        return False

    fig, axes = plt.subplots(len(models), 2, figsize=(10.0, 3.8 * len(models)), squeeze=False)
    for row_i, model in enumerate(models):
        for col_i, (metric_idx, ylabel) in enumerate(((0, "ROC AUC"), (1, "Strict TPR@1%FPR"))):
            ax = axes[row_i, col_i]
            for smode, fmt, color in (("exact", "o-", "#1f77b4"), ("upstream_pipe", "s--", "#ff7f0e")):
                ts = [t for t in (1, 41) if (model, t, smode) in grouped]
                if not ts:
                    continue
                means = [float(np.mean([x[metric_idx] for x in grouped[(model, t, smode)]])) for t in ts]
                stds = [float(np.std([x[metric_idx] for x in grouped[(model, t, smode)]])) for t in ts]
                ax.errorbar(ts, means, yerr=stds, fmt=fmt, color=color, capsize=4, linewidth=1.8, label=smode)
            ax.set_title(f"{model.upper()} 2x2 Time x ScoreMode (n=1) - {ylabel}")
            ax.set_xlabel("Low-Noise Timestep t_low")
            ax.set_ylabel(ylabel)
            ax.set_xticks([1, 41])
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=8.5)

    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "time_factorial.pdf", format="pdf")
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Night01 PDF figures from CSV outputs.")
    parser.add_argument("--root", type=Path, required=True, help="Night01 output root directory R.")
    args = parser.parse_args()
    tables_dir = args.root / "tables"
    features_dir = args.root / "features"
    figures_dir = args.root / "figures"

    p1 = plot_prefix(tables_dir, figures_dir)
    p2 = plot_cosine_distribution(features_dir, figures_dir)
    p3 = plot_time_factorial(tables_dir, figures_dir)
    print(f"[PLOTS] prefix={p1} cosine_distribution={p2} time_factorial={p3}", flush=True)


if __name__ == "__main__":
    main()
