"""Run denoising-free anisotropy memorization detection (Paper Tables 1, 2, 3, 4, 7, 8).

Explicitly separates reproduction presets (Audit P0-02 / P1-02 / P1-03):
  - `--preset paper` (default): Paper arXiv:2601.20642v2 spec (t_low=timesteps[-1]=1, exact score,
    Table 5 gamma weights).
  - `--preset upstream_compat`: Upstream memorization-anisotropy commit fdb375d behavior
    (t_low=timesteps[-3]=41, upstream pipe.py score formulas, detect_eval.py weights).

Every run writes a self-contained `manifest.json` (git commit, exact hyperparameters, prompt
hashes, sample IDs, and seed whitelist) into an isolated run directory (Audit P1-05), and
saves per-sample `(N, gen_num)` tensors plus optional raw-prediction tensors (`--save_raw_pred`,
Audit P2-01).
"""

from __future__ import annotations

import argparse
import hashlib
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
    compute_rv51_upstream_equiv_gamma1,
    file_sha256,
    get_git_provenance,
    load_prompts,
    make_prompt_id,
)
from anisotropy_mem.evaluation import summarize_binary_scores
from anisotropy_mem.metrics import compute_anisotropy_metric
from anisotropy_mem.pipeline import (
    encode_prompt_pair,
    get_prediction_type,
    load_sd_pipeline,
    sample_initial_latents,
)


UPSTREAM_SD_VER_MAP = {"sd14": 1, "sd20": 2, "rv51": 99}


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
    upstream_sd_ver: int,
    save_raw_pred: bool,
    device: torch.device,
    desc: str,
) -> dict:
    uncond_single, _ = encode_prompt_pair(pipe, "", num_images_per_prompt=gen_num, device=device)

    norms = torch.zeros((len(prompts), gen_num), dtype=torch.float32)
    cosines = torch.zeros((len(prompts), gen_num), dtype=torch.float32)
    raw_norms = torch.zeros((len(prompts), gen_num), dtype=torch.float32) if save_raw_pred else None
    raw_cosines = torch.zeros((len(prompts), gen_num), dtype=torch.float32) if save_raw_pred else None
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
                upstream_sd_ver=upstream_sd_ver,
                return_raw_pred=save_raw_pred,
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        norms[idx] = out.per_sample_norm.detach().cpu().float()
        cosines[idx] = out.per_sample_cosine.detach().cpu().float()
        if save_raw_pred and out.raw_per_sample_norm is not None and out.raw_per_sample_cosine is not None:
            raw_norms[idx] = out.raw_per_sample_norm.detach().cpu().float()
            raw_cosines[idx] = out.raw_per_sample_cosine.detach().cpu().float()
        timings[idx] = elapsed

    return {
        "norm": norms,
        "cosine": cosines,
        "raw_norm": raw_norms,
        "raw_cosine": raw_cosines,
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
    parser.add_argument(
        "--preset",
        choices=["paper", "upstream_compat"],
        default="paper",
        help="'paper': arXiv:2601.20642v2 (t_low=1, exact score); 'upstream_compat': fdb375d pipe.py/detect_eval.py.",
    )
    parser.add_argument("--mem_prompts", type=Path, default=None)
    parser.add_argument("--nmem_prompts", type=Path, default=None)
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--gen_num", type=int, default=1, help="Number of generations n per prompt (1 or 4).")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--mode", choices=["x,c|x", "x,x|c", "x|c,c|x"], default="x,c|x")
    parser.add_argument("--normalization", choices=["none", "l1", "l2", "spatial_l2"], default="none")
    parser.add_argument("--score_mode", choices=["auto", "exact", "raw_pred", "upstream_pipe"], default="auto")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--t_high_idx", type=int, default=None)
    parser.add_argument("--t_low_idx", type=int, default=None)
    parser.add_argument("--gamma_1", type=float, default=None, help="Override cosine weight gamma_1 (Eq. 14).")
    parser.add_argument("--gamma_2", type=float, default=None, help="Override norm weight gamma_2 (Eq. 14).")
    parser.add_argument(
        "--rv51_upstream_equiv",
        action="store_true",
        help="For RV5.1 under exact epsilon score, dynamically set gamma_1 = 0.5*sqrt((1-alpha_bar)/alpha_bar), gamma_2=1.0.",
    )
    parser.add_argument("--prediction_type", choices=["auto", "epsilon", "v_prediction"], default="auto")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--save_raw_pred", action="store_true", help="Also save raw UNet norm/cosine tensors in same forward pass.")
    parser.add_argument("--run_name", type=str, default=None, help="Optional explicit run subdirectory name.")
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR / "detection")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec: ModelSpec = MODEL_SPECS[args.model]
    dtype = getattr(torch, args.dtype)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mem_path = args.mem_prompts or spec.mem_prompts
    nmem_path = args.nmem_prompts or spec.nmem_prompts
    mem_prompts = load_prompts(mem_path, args.max_prompts)
    nmem_prompts = load_prompts(nmem_path, args.max_prompts)

    score_mode = ("upstream_pipe" if args.preset == "upstream_compat" else "exact") if args.score_mode == "auto" else args.score_mode
    t_high_idx = spec.t_high_idx if args.t_high_idx is None else args.t_high_idx
    default_t_low_idx = spec.upstream_t_low_idx if args.preset == "upstream_compat" else spec.t_low_idx
    t_low_idx = default_t_low_idx if args.t_low_idx is None else args.t_low_idx

    print(f"[INFO] Loading {spec.key} (preset={args.preset}, dtype={args.dtype}, device={device}) ...", flush=True)
    pipe = load_sd_pipeline(spec, dtype=dtype, device=device)
    pred_type = get_prediction_type(pipe, spec, override=args.prediction_type)

    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps
    t_high = timesteps[t_high_idx]
    t_low = timesteps[t_low_idx]
    alpha_bar_high = float(pipe.scheduler.alphas_cumprod[int(t_high.item())].item())

    if args.rv51_upstream_equiv and spec.key == "rv51" and score_mode == "exact":
        default_g1 = compute_rv51_upstream_equiv_gamma1(alpha_bar_high)
        default_g2 = 1.0
    elif args.preset == "upstream_compat":
        default_g1, default_g2 = spec.upstream_gamma_1, spec.upstream_gamma_2
    else:
        default_g1, default_g2 = spec.paper_gamma_1, spec.paper_gamma_2

    gamma_1 = default_g1 if args.gamma_1 is None else args.gamma_1
    gamma_2 = default_g2 if args.gamma_2 is None else args.gamma_2

    print(
        f"[INFO] model={spec.key} preset={args.preset} pred_type={pred_type} score_mode={score_mode} "
        f"gen_num={args.gen_num} t_high={int(t_high.item())} t_low={int(t_low.item())} "
        f"mode={args.mode} norm={args.normalization} gamma_1={gamma_1:.4f} gamma_2={gamma_2:.4f} "
        f"prompts={len(mem_prompts)}/{len(nmem_prompts)} seeds={args.seeds}",
        flush=True,
    )

    warmup_gpu(pipe, args.gen_num, t_high, t_low, pred_type, device)

    if args.run_name:
        run_tag = args.run_name
    else:
        cfg_sig = hashlib.sha1(
            json.dumps(
                {
                    "mem": str(mem_path.resolve()),
                    "nmem": str(nmem_path.resolve()),
                    "n_mem": len(mem_prompts),
                    "n_nmem": len(nmem_prompts),
                    "steps": args.num_inference_steps,
                    "pred_type": pred_type,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:8]
        run_tag = (
            f"{args.preset}_gen{args.gen_num}_{args.mode.replace('|', '_')}_{args.normalization}_"
            f"{score_mode}_th{int(t_high.item())}_tl{int(t_low.item())}_{args.dtype}_{cfg_sig}"
        )

    out_dir = args.output_dir / spec.key / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    run_summaries = []
    seed_files = {}
    for seed in args.seeds:
        mem_res = run_split(
            pipe, mem_prompts, seed, args.gen_num, t_high, t_low, pred_type,
            gamma_1, gamma_2, args.mode, args.normalization, score_mode,
            UPSTREAM_SD_VER_MAP[spec.key], args.save_raw_pred,
            device, desc=f"{spec.key} mem seed={seed}",
        )
        nmem_res = run_split(
            pipe, nmem_prompts, seed, args.gen_num, t_high, t_low, pred_type,
            gamma_1, gamma_2, args.mode, args.normalization, score_mode,
            UPSTREAM_SD_VER_MAP[spec.key], args.save_raw_pred,
            device, desc=f"{spec.key} nmem seed={seed}",
        )

        f_mn = f"mem_norm_seed{seed}.pt"
        f_mc = f"mem_cosine_seed{seed}.pt"
        f_nn = f"nmem_norm_seed{seed}.pt"
        f_nc = f"nmem_cosine_seed{seed}.pt"
        torch.save(mem_res["norm"], out_dir / f_mn)
        torch.save(mem_res["cosine"], out_dir / f_mc)
        torch.save(nmem_res["norm"], out_dir / f_nn)
        torch.save(nmem_res["cosine"], out_dir / f_nc)
        torch.save(mem_res["timings_sec"], out_dir / f"mem_time_seed{seed}.pt")
        torch.save(nmem_res["timings_sec"], out_dir / f"nmem_time_seed{seed}.pt")

        sf = {"mem_norm": f_mn, "mem_cosine": f_mc, "nmem_norm": f_nn, "nmem_cosine": f_nc}
        if args.save_raw_pred and mem_res["raw_norm"] is not None:
            torch.save(mem_res["raw_norm"], out_dir / f"mem_raw_norm_seed{seed}.pt")
            torch.save(mem_res["raw_cosine"], out_dir / f"mem_raw_cosine_seed{seed}.pt")
            torch.save(nmem_res["raw_norm"], out_dir / f"nmem_raw_norm_seed{seed}.pt")
            torch.save(nmem_res["raw_cosine"], out_dir / f"nmem_raw_cosine_seed{seed}.pt")
            sf.update({
                "mem_raw_norm": f"mem_raw_norm_seed{seed}.pt",
                "mem_raw_cosine": f"mem_raw_cosine_seed{seed}.pt",
                "nmem_raw_norm": f"nmem_raw_norm_seed{seed}.pt",
                "nmem_raw_cosine": f"nmem_raw_cosine_seed{seed}.pt",
            })
        seed_files[str(seed)] = sf

        mem_n = mem_res["norm"].mean(dim=1).numpy()
        nmem_n = nmem_res["norm"].mean(dim=1).numpy()
        mem_c = mem_res["cosine"].mean(dim=1).numpy()
        nmem_c = nmem_res["cosine"].mean(dim=1).numpy()

        stats_comb = summarize_binary_scores(gamma_1 * mem_c + gamma_2 * mem_n, gamma_1 * nmem_c + gamma_2 * nmem_n)
        stats_norm = summarize_binary_scores(mem_n, nmem_n)
        stats_cos = summarize_binary_scores(mem_c, nmem_c)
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
        op_s = stats_comb["operating_points"]["strict_le"]["1%"]
        op_u = stats_comb["operating_points"]["upstream_argmin"]["1%"]
        print(
            f"[seed={seed}] Combined: AUC={stats_comb['auc']:.4f} | "
            f"Strict TPR@1%={op_s['tpr']:.4f} (FP={op_s['fp']}/{op_s['n_neg']}, FPR={op_s['actual_fpr']:.4f}) | "
            f"Upstream TPR@1%={op_u['tpr']:.4f} (FP={op_u['fp']}/{op_u['n_neg']}, FPR={op_u['actual_fpr']:.4f}) | "
            f"Norm AUC={stats_norm['auc']:.4f} | Cos AUC={stats_cos['auc']:.4f} | Time/10={avg_time_10:.3f}s",
            flush=True,
        )

    def _agg(branch: str, key: str) -> Tuple[float, float]:
        vals = [r[branch][key] for r in run_summaries]
        return float(np.mean(vals)), float(np.std(vals))

    git_info = get_git_provenance()
    manifest = {
        "git": git_info,
        "model": spec.key,
        "preset": args.preset,
        "gen_num": args.gen_num,
        "mode": args.mode,
        "normalization": args.normalization,
        "score_mode": score_mode,
        "prediction_type": pred_type,
        "dtype": args.dtype,
        "num_inference_steps": args.num_inference_steps,
        "t_high": int(t_high.item()),
        "t_low": int(t_low.item()),
        "alpha_bar_high": alpha_bar_high,
        "gamma_1": gamma_1,
        "gamma_2": gamma_2,
        "seeds": args.seeds,
        "mem_prompts_path": str(mem_path),
        "nmem_prompts_path": str(nmem_path),
        "mem_prompts_sha256": file_sha256(mem_path),
        "nmem_prompts_sha256": file_sha256(nmem_path),
        "n_mem_prompts": len(mem_prompts),
        "n_nmem_prompts": len(nmem_prompts),
        "is_full_benchmark_set": (
            len(mem_prompts) == spec.expected_mem_count and len(nmem_prompts) == spec.expected_nmem_count
        ),
        "mem_sample_ids": [make_prompt_id(p) for p in mem_prompts],
        "nmem_sample_ids": [make_prompt_id(p) for p in nmem_prompts],
        "seed_files": seed_files,
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    summary = {
        "git": git_info,
        "manifest": str(out_dir / "manifest.json"),
        "model": spec.key,
        "preset": args.preset,
        "gen_num": args.gen_num,
        "mode": args.mode,
        "normalization": args.normalization,
        "score_mode": score_mode,
        "prediction_type": pred_type,
        "dtype": args.dtype,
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
            "combined_strict_tpr1": _agg("combined", "tpr_1fpr"),
            "combined_upstream_tpr1": _agg("combined", "upstream_tpr_1fpr"),
            "combined_strict_tpr3": _agg("combined", "tpr_3fpr"),
            "norm_auc": _agg("norm_only", "auc"),
            "norm_strict_tpr1": _agg("norm_only", "tpr_1fpr"),
            "norm_upstream_tpr1": _agg("norm_only", "upstream_tpr_1fpr"),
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
        f"\n=== Aggregate ({spec.key}, preset={args.preset}, n={args.gen_num}, seeds={args.seeds}) ===\n"
        f"  Combined : AUC={agg['combined_auc'][0]:.4f}±{agg['combined_auc'][1]:.4f} | "
        f"Strict TPR@1%={agg['combined_strict_tpr1'][0]:.4f}±{agg['combined_strict_tpr1'][1]:.4f} | "
        f"Upstream TPR@1%={agg['combined_upstream_tpr1'][0]:.4f}±{agg['combined_upstream_tpr1'][1]:.4f} | "
        f"Time/10={agg['time_per_10_sec'][0]:.2f}s\n"
        f"  Norm-only: AUC={agg['norm_auc'][0]:.4f}±{agg['norm_auc'][1]:.4f} | "
        f"Strict TPR@1%={agg['norm_strict_tpr1'][0]:.4f}±{agg['norm_strict_tpr1'][1]:.4f}",
        flush=True,
    )
    print(f"[DONE] Saved manifest and summary to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
