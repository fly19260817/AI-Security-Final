"""CLI entry point for Night07 controlled image-text frequency & per-seed generation risk study."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.night07.audit_plot_report import (
    run_stage_audit_gpu,
    run_stage_audit_cpu,
    run_stage_report_and_plots,
)
from experiments.night07.common import RunTracker
from experiments.night07.stages_core import (
    run_stage_external,
    run_stage_freeze,
    run_stage_mitigate,
    run_stage_open_studies,
    run_stage_pilot,
    run_stage_preflight,
    run_stage_train_and_generate,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Night07 Experiment Runner")
    ap.add_argument("--root", type=str, required=True, help="Output root directory (e.g. outputs/night07/20261228T140000Z)")
    ap.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["preflight", "pilot", "freeze", "train_gen", "mitigate", "external", "open", "audit", "report", "all"],
    )
    ap.add_argument("--tier", type=str, default="default", choices=["minimal", "default", "full"])
    ap.add_argument("--resume", action="store_true", help="Allow resuming an existing root directory")
    ap.add_argument("--cpu-only", action="store_true", help="Run CPU-only audit/report stages without GPU")
    ap.add_argument("--budget-hours", type=float, default=36.0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.root).resolve()
    if out_dir.exists() and not args.resume and args.stage in ("preflight", "all"):
        if (out_dir / "plan.json").exists():
            raise RuntimeError(f"Output dir {out_dir} already exists with plan.json; pass --resume to continue.")

    tracker = RunTracker(out_dir, budget_hours=args.budget_hours)
    device = torch.device("cpu" if args.cpu_only or not torch.cuda.is_available() else "cuda")

    if args.stage == "preflight":
        run_stage_preflight(out_dir, tracker, device)
    elif args.stage == "pilot":
        run_stage_pilot(out_dir, tracker, device, tier=args.tier)
    elif args.stage == "freeze":
        run_stage_freeze(out_dir, tracker, tier=args.tier)
    elif args.stage == "train_gen":
        run_stage_train_and_generate(out_dir, tracker, device)
    elif args.stage == "mitigate":
        run_stage_mitigate(out_dir, tracker, device)
    elif args.stage == "external":
        run_stage_external(out_dir, tracker, device, run_d3=True)
    elif args.stage == "open":
        run_stage_open_studies(out_dir, tracker, device)
    elif args.stage == "audit":
        if not args.cpu_only and torch.cuda.is_available():
            run_stage_audit_gpu(out_dir, tracker, device)
        run_stage_audit_cpu(out_dir, tracker)
    elif args.stage == "report":
        run_stage_report_and_plots(out_dir, tracker)
    elif args.stage == "all":
        run_stage_preflight(out_dir, tracker, device)
        run_stage_pilot(out_dir, tracker, device, tier=args.tier)
        run_stage_freeze(out_dir, tracker, tier=args.tier)
        run_stage_train_and_generate(out_dir, tracker, device)
        run_stage_mitigate(out_dir, tracker, device)
        run_stage_external(out_dir, tracker, device, run_d3=True)
        run_stage_open_studies(out_dir, tracker, device)
        if not args.cpu_only and torch.cuda.is_available():
            run_stage_audit_gpu(out_dir, tracker, device)
        run_stage_audit_cpu(out_dir, tracker)
        run_stage_report_and_plots(out_dir, tracker)


if __name__ == "__main__":
    main()
