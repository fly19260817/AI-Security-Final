"""Run denoising-free anisotropy memorization detection (Paper Tables 1, 2, 3, 4, 7, 8).

Examples:
  python scripts/run_detection.py --model sd14 --gen_num 1 --seeds 42 51 53
  python scripts/run_detection.py --model sd20 --gen_num 1 --seeds 42 51 53
  python scripts/run_detection.py --model rv51 --gen_num 1 --seeds 42 51 53
  python scripts/run_detection.py --model sd14 --gen_num 1 --seeds 42 --normalization spatial_l2 --t_low_idx -2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.config import (
    DEFAULT_SEEDS,
    MODEL_SPECS,
    OUTPUT_DIR,
    ModelSpec,
    load_prompts,
)
from anisotropy_mem.evaluation import summarize_binary_scores
from anisotropy_mem.metrics import compute_anisotropy_metric
from anisotropy_mem.pipeline import (
    encode_prompt_pair,
    get_prediction_type,
    load_sd_pipeline,
    sample_initial_latents,
)


def run_split(
    pipe,
    prompts: List[str],
    seed: int,
    gen_num: int,
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    prediction_type: str,
    gamma_1: float,
    gamma_2: float,
    mode: str,
    normalization: str,
    score_mode: str,
    device: torch.device,
    desc: str,
) -> dict:
    # Pre-encode empty negative prompt once (identical across all prompts)
    uncond_single, _ = encode_prompt_pair(pipe, "", num_images_per_prompt=gen_num, device=device)

    norms = torch.zeros(len(prompts), dtype=torch.float32)
    cosines = torch.zeros(len(prompts), dtype=torch.float32)
    timings = torch.zeros(len(prompts), dtype=torch.float32)

    for idx, prompt in enumerate(tqdm(prompts, desc=desc)):
        latents = sample_initial_latents(pipe, num_images=gen_num, seed=seed, device=device)
        _, cond_embeds = encode_prompt_pair(pipe, prompt, num_images_per_prompt=gen_num, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        with torch.no_grad():
            out = compute_anisotropy_metric(
                unet=pipe.unet,
                scheduler=pipe.scheduler,
                latents=latents,
                uncond_embeds=uncond_single,
                cond_embeds=cond_embeds,
                t_high=t_high,
                t_low=t_low,
                prediction_type=prediction_type,
                gamma_1=gamma_1,
                gamma_2=gamma_2,
                mode=mode,
                normalization=normalization,
                score_mode=score_mode,
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        norms[idx] = float(out.norm_score.item())
        cosines[idx] = float(out.cosine_score.item())
        timings[idx] = elapsed

    return {
        "norm": norms,
        "cosine": cosines,
        "timings_sec": timings,
        "time_per_10_sec": float(timings.mean().item() * 10.0),
    }


def warmup_gpu(pipe, gen_num: int, t_high: torch.Tensor, t_low: torch.Tensor, pred_type: str, device: torch.device) -> None:
    lat = sample_initial_latents(pipe, num_images=gen_num, seed=0, device=device)
    uc, c = encode_prompt_pair(pipe, "warmup prompt", num_images_per_prompt=gen_num, device=device)
    with torch.no_grad():
        compute_anisotropy_metric(
            unet=pipe.unet,
            scheduler=pipe.scheduler,
            latents=lat,
            uncond_embeds=uc,
            cond_embeds=c,
            t_high=t_high,
            t_low=t_low,
            prediction_type=pred_type,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run anisotropy memorization detection benchmark.")
    parser.add_argument("--model", choices=list(MODEL_SPECS.keys()), default="sd14")
    parser.add_argument("--mem_prompts", type=Path, default=None)
    parser.add_argument("--nmem_prompts", type=Path, default=None)
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--gen_num", type=int, default=1, help="Number of generations n per prompt (1 or 4).")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--mode", choices=["x,c|x", "x,x|c", "x|c,c|x"], default="x,c|x")
    parser.add_argument("--normalization", choices=["none", "l1", "l2", "spatial_l2"], default="none")
    parser.add_argument("--score_mode", choices=["exact", "raw_pred"], default="exact")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--t_high_idx", type=int, default=None, help="DDIM timestep index for isotropic probe (default: 0).")
    parser.add_argument("--t_low_idx", type=int, default=None, help="DDIM timestep index for anisotropic probe (default: -1, i.e., t=1).")
    parser.add_argument("--gamma_1", type=float, default=None, help="Override cosine weight gamma_1 (Eq. 14).")
    parser.add_argument("--gamma_2", type=float, default=None, help="Override norm weight gamma_2 (Eq. 14).")
    parser.add_argument("--use_paper_gammas", action="store_true", help="Use literal Paper Table 5 gamma values instead of calibrated defaults.")
    parser.add_argument("--prediction_type", choices=["auto", "epsilon", "v_prediction"], default="auto")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR / "detection")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec: ModelSpec = MODEL_SPECS[args.model]
    dtype = getattr(torch, args.dtype)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mem_prompts = load_prompts(args.mem_prompts or spec.mem_prompts, args.max_prompts)
    nmem_prompts = load_prompts(args.nmem_prompts or spec.nmem_prompts, args.max_prompts)

    default_g1 = spec.paper_gamma_1 if args.use_paper_gammas else spec.gamma_1
    default_g2 = spec.paper_gamma_2 if args.use_paper_gammas else spec.gamma_2
    gamma_1 = default_g1 if args.gamma_1 is None else args.gamma_1
    gamma_2 = default_g2 if args.gamma_2 is None else args.gamma_2
    t_high_idx = spec.t_high_idx if args.t_high_idx is None else args.t_high_idx
    t_low_idx = spec.t_low_idx if args.t_low_idx is None else args.t_low_idx

    print(f"[INFO] Loading {spec.key} (dtype={args.dtype}, device={device}) ...", flush=True)
    pipe = load_sd_pipeline(spec, dtype=dtype, device=device)
    pred_type = get_prediction_type(pipe, spec, override=args.prediction_type)

    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps
    t_high = timesteps[t_high_idx]
    t_low = timesteps[t_low_idx]

    print(
        f"[INFO] model={spec.key} pred_type={pred_type} gen_num={args.gen_num} "
        f"t_high={int(t_high.item())} (idx={t_high_idx}) t_low={int(t_low.item())} (idx={t_low_idx}) "
        f"mode={args.mode} norm={args.normalization} score_mode={args.score_mode} "
        f"gamma_1={gamma_1} gamma_2={gamma_2} seeds={args.seeds}",
        flush=True,
    )

    warmup_gpu(pipe, args.gen_num, t_high, t_low, pred_type, device)

    tag = f"gen{args.gen_num}_{args.mode.replace('|', '_')}_{args.normalization}_{args.score_mode}_tlow{int(t_low.item())}"
    out_dir = args.output_dir / spec.key / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    run_summaries = []
    for seed in args.seeds:
        mem_res = run_split(
            pipe, mem_prompts, seed, args.gen_num, t_high, t_low, pred_type,
            gamma_1, gamma_2, args.mode, args.normalization, args.score_mode,
            device, desc=f"{spec.key} mem seed={seed}",
        )
        nmem_res = run_split(
            pipe, nmem_prompts, seed, args.gen_num, t_high, t_low, pred_type,
            gamma_1, gamma_2, args.mode, args.normalization, args.score_mode,
            device, desc=f"{spec.key} nmem seed={seed}",
        )

        torch.save(mem_res["norm"].unsqueeze(1), out_dir / f"mem_norm_seed{seed}.pt")
        torch.save(mem_res["cosine"].unsqueeze(1), out_dir / f"mem_cosine_seed{seed}.pt")
        torch.save(nmem_res["norm"].unsqueeze(1), out_dir / f"nmem_norm_seed{seed}.pt")
        torch.save(nmem_res["cosine"].unsqueeze(1), out_dir / f"nmem_cosine_seed{seed}.pt")
        torch.save(mem_res["timings_sec"], out_dir / f"mem_time_seed{seed}.pt")
        torch.save(nmem_res["timings_sec"], out_dir / f"nmem_time_seed{seed}.pt")

        mem_comb = (gamma_1 * mem_res["cosine"] + gamma_2 * mem_res["norm"]).numpy()
        nmem_comb = (gamma_1 * nmem_res["cosine"] + gamma_2 * nmem_res["norm"]).numpy()

        stats_comb = summarize_binary_scores(mem_comb, nmem_comb)
        stats_norm = summarize_binary_scores(mem_res["norm"].numpy(), nmem_res["norm"].numpy())
        stats_cos = summarize_binary_scores(mem_res["cosine"].numpy(), nmem_res["cosine"].numpy())
        avg_time_10 = float(torch.cat([mem_res["timings_sec"], nmem_res["timings_sec"]]).mean().item() * 10.0)

        entry = {
            "seed": seed,
            "t_high": int(t_high.item()),
            "t_low": int(t_low.item()),
            "combined": stats_comb,
            "norm_only": stats_norm,
            "cosine_only": stats_cos,
            "time_per_10_sec": avg_time_10,
        }
        run_summaries.append(entry)
        print(
            f"[seed={seed}] Combined: AUC={stats_comb['auc']:.4f} TPR@1%={stats_comb['tpr_1fpr']:.4f} TPR@3%={stats_comb['tpr_3fpr']:.4f} | "
            f"Norm: AUC={stats_norm['auc']:.4f} TPR@1%={stats_norm['tpr_1fpr']:.4f} | "
            f"Cos: AUC={stats_cos['auc']:.4f} | Time/10={avg_time_10:.3f}s",
            flush=True,
        )

    def _agg(branch: str, key: str) -> Tuple[float, float]:
        vals = [r[branch][key] for r in run_summaries]
        return float(np.mean(vals)), float(np.std(vals))

    summary = {
        "model": spec.key,
        "gen_num": args.gen_num,
        "mode": args.mode,
        "normalization": args.normalization,
        "score_mode": args.score_mode,
        "prediction_type": pred_type,
        "t_high": int(t_high.item()),
        "t_low": int(t_low.item()),
        "gamma_1": gamma_1,
        "gamma_2": gamma_2,
        "seeds": args.seeds,
        "n_mem_prompts": len(mem_prompts),
        "n_nmem_prompts": len(nmem_prompts),
        "runs": run_summaries,
        "aggregate": {
            "combined_auc": _agg("combined", "auc"),
            "combined_tpr1": _agg("combined", "tpr_1fpr"),
            "combined_tpr3": _agg("combined", "tpr_3fpr"),
            "norm_auc": _agg("norm_only", "auc"),
            "norm_tpr1": _agg("norm_only", "tpr_1fpr"),
            "cosine_auc": _agg("cosine_only", "auc"),
            "time_per_10_sec": (
                float(np.mean([r["time_per_10_sec"] for r in run_summaries])),
                float(np.std([r["time_per_10_sec"] for r in run_summaries])),
            ),
        },
        "paper_reference": spec.paper_ref.get(args.gen_num, {}),
    }

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    agg = summary["aggregate"]
    print(
        f"\n=== Aggregate ({spec.key}, n={args.gen_num}, seeds={args.seeds}) ===\n"
        f"  Combined : AUC={agg['combined_auc'][0]:.3f}±{agg['combined_auc'][1]:.3f} | "
        f"TPR@1%={agg['combined_tpr1'][0]:.3f}±{agg['combined_tpr1'][1]:.3f} | "
        f"Time/10={agg['time_per_10_sec'][0]:.2f}s\n"
        f"  Norm-only: AUC={agg['norm_auc'][0]:.3f}±{agg['norm_auc'][1]:.3f} | "
        f"TPR@1%={agg['norm_tpr1'][0]:.3f}±{agg['norm_tpr1'][1]:.3f}",
        flush=True,
    )
    if summary["paper_reference"]:
        ref = summary["paper_reference"]
        print(
            f"  Paper Ref: AUC={ref['auc']:.3f}±{ref['auc_std']:.3f} | "
            f"TPR@1%={ref['tpr_1fpr']:.3f}±{ref['tpr_1fpr_std']:.3f} | Time/10={ref['time_10']:.2f}s",
            flush=True,
        )
    print(f"[DONE] Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
