"""CLI entry point for Night08 (Routes A, B, C, Stage Z audit & report)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.night08.common import RunTracker
from experiments.night08.stages_n8 import (
    run_stage_audit_cpu,
    run_stage_audit_gpu,
    run_stage_freeze,
    run_stage_pilot,
    run_stage_preflight,
    run_stage_report,
    run_stage_route_a,
    run_stage_route_b,
    run_stage_route_c,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Night08 Experiment Runner")
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["preflight", "pilot", "freeze", "route_a", "route_b", "route_c", "audit", "report", "all"],
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--budget-hours", type=float, default=36.0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.root).resolve()
    tracker = RunTracker(out_dir, budget_hours=args.budget_hours)
    device = torch.device("cpu" if args.cpu_only or not torch.cuda.is_available() else "cuda")

    if args.stage == "preflight":
        run_stage_preflight(out_dir, tracker, device)
    elif args.stage == "pilot":
        run_stage_pilot(out_dir, tracker, device)
    elif args.stage == "freeze":
        run_stage_freeze(out_dir, tracker)
    elif args.stage == "route_a":
        run_stage_route_a(out_dir, tracker, device)
    elif args.stage == "route_b":
        run_stage_route_b(out_dir, tracker, device)
    elif args.stage == "route_c":
        run_stage_route_c(out_dir, tracker, device)
    elif args.stage == "audit":
        if not args.cpu_only and torch.cuda.is_available():
            run_stage_audit_gpu(out_dir, tracker, device)
        run_stage_audit_cpu(out_dir, tracker)
    elif args.stage == "report":
        run_stage_report(out_dir, tracker)
    elif args.stage == "all":
        run_stage_preflight(out_dir, tracker, device)
        run_stage_pilot(out_dir, tracker, device)
        run_stage_freeze(out_dir, tracker)
        run_stage_route_a(out_dir, tracker, device)
        run_stage_route_b(out_dir, tracker, device)
        run_stage_route_c(out_dir, tracker, device)
        if not args.cpu_only and torch.cuda.is_available():
            run_stage_audit_gpu(out_dir, tracker, device)
        run_stage_audit_cpu(out_dir, tracker)
        run_stage_report(out_dir, tracker)


if __name__ == "__main__":
    main()
