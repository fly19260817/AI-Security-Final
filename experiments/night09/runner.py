"""CLI entry point for Night09 (Half-Scale Blind LoRA Pairing Audit & Selective Route A Optimization)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.night09.common import BudgetTracker
from experiments.night09.stages_n9 import (
    run_stage_audit_cpu,
    run_stage_audit_gpu,
    run_stage_develop,
    run_stage_freeze,
    run_stage_preflight,
    run_stage_report,
    run_stage_route_a,
    run_stage_score_and_eval_b,
    run_stage_train_b,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Night09 Experiment Runner")
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["preflight", "develop", "freeze", "train_b", "score_b", "route_a", "audit", "report", "all"],
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cpu-only", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.root).resolve()
    tracker = BudgetTracker(out_dir)
    device = torch.device("cpu" if args.cpu_only or not torch.cuda.is_available() else "cuda")

    if args.stage == "preflight":
        run_stage_preflight(out_dir, tracker, device)
    elif args.stage == "develop":
        run_stage_develop(out_dir, tracker, device)
    elif args.stage == "freeze":
        run_stage_freeze(out_dir, tracker)
    elif args.stage == "train_b":
        run_stage_train_b(out_dir, tracker, device)
    elif args.stage == "score_b":
        run_stage_score_and_eval_b(out_dir, tracker, device)
    elif args.stage == "route_a":
        run_stage_route_a(out_dir, tracker, device)
    elif args.stage == "audit":
        if not args.cpu_only and torch.cuda.is_available():
            run_stage_audit_gpu(out_dir, tracker, device)
        run_stage_audit_cpu(out_dir, tracker)
    elif args.stage == "report":
        run_stage_report(out_dir, tracker)
    elif args.stage == "all":
        run_stage_preflight(out_dir, tracker, device)
        run_stage_develop(out_dir, tracker, device)
        run_stage_freeze(out_dir, tracker)
        run_stage_train_b(out_dir, tracker, device)
        run_stage_score_and_eval_b(out_dir, tracker, device)
        run_stage_route_a(out_dir, tracker, device)
        if not args.cpu_only and torch.cuda.is_available():
            run_stage_audit_gpu(out_dir, tracker, device)
        run_stage_audit_cpu(out_dir, tracker)
        run_stage_report(out_dir, tracker)


if __name__ == "__main__":
    main()
