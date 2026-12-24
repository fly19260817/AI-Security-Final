"""Anisotropy diagnostic & paper figure reproduction suite (Figures 1, 2, 3 & t-sweep).

Fixes Audit P1-05, P1-06, P1-07:
  - Figure 1 reports Krylov Ritz eigenvalue approximations with latent_dim, arnoldi_iters,
    score_scale_factor, scale-normalized variance/CV, and imaginary-part diagnostics.
  - All JSON summaries record git provenance, prompt counts, and whether the full benchmark
    prompt set was used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.config import MODEL_SPECS, OUTPUT_DIR, get_git_provenance, load_prompts
from anisotropy_mem.evaluation import compute_kde_kl, summarize_binary_scores
from anisotropy_mem.hessian import estimate_hessian_ritz_summary
from anisotropy_mem.metrics import probe_single_timestep
from anisotropy_mem.pipeline import (
    encode_prompt_pair,
    get_prediction_type,
    load_sd_pipeline,
    sample_initial_latents,
)


def _save_diverging_heatmap(cos_map_2d: np.ndarray, out_path: Path, scale: int = 8) -> None:
    """Render a [-1, 1] cosine similarity map as a blue-white-red PNG using pure NumPy + PIL."""
    v = np.clip(cos_map_2d, -1.0, 1.0)
    r = np.where(v >= 0, 255.0, 255.0 * (1.0 + v))
    g = 255.0 * (1.0 - np.abs(v))
    b = np.where(v <= 0, 255.0, 255.0 * (1.0 - v))
    rgb = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(rgb, mode="RGB")
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), resample=Image.NEAREST)
    im.save(out_path)


def run_fig1(args, pipe, spec, pred_type: str, device: torch.device, out_dir: Path) -> None:
    """Reproduce Paper Figure 1 via k-step Arnoldi Krylov Ritz approximation."""
    prompt = args.prompt or load_prompts(spec.mem_prompts, 1)[0]
    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps

    latents = sample_initial_latents(pipe, num_images=1, seed=args.seed, device=device)
    uncond_emb, cond_emb = encode_prompt_pair(pipe, prompt, num_images_per_prompt=1, device=device)
    prompt_embeds = torch.cat([uncond_emb, cond_emb], dim=0)

    records = []
    for step_idx, t in enumerate(tqdm(timesteps, desc="Fig1 Krylov Ritz Hessian trajectory")):
        if step_idx % args.step_stride == 0 or step_idx == len(timesteps) - 1:
            ritz, _ = estimate_hessian_ritz_summary(
                unet=pipe.unet,
                scheduler=pipe.scheduler,
                latents=latents,
                uncond_embeds=uncond_emb,
                cond_embeds=cond_emb,
                timestep=t,
                guidance_scale=spec.default_guidance_scale,
                prediction_type=pred_type,
                arnoldi_iters=args.arnoldi_iters,
                seed=args.seed,
            )
            entry = {"step_idx": step_idx, **ritz.to_dict()}
            records.append(entry)
            print(
                f"  step={step_idx:2d} (t={ritz.timestep:3d}): raw_var={ritz.eigval_variance:.4e} | "
                f"norm_var={ritz.normalized_eigval_variance:.4f} | cv={ritz.eigval_cv:.4f} | "
                f"imag/real={ritz.imag_to_real_ratio:.4f}",
                flush=True,
            )

        with torch.no_grad():
            pair = torch.cat([latents, latents], dim=0)
            scaled = pipe.scheduler.scale_model_input(pair, t)
            pred = pipe.unet(scaled, t, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
            uc_pred, c_pred = pred.chunk(2, dim=0)
            guided = uc_pred + spec.default_guidance_scale * (c_pred - uc_pred)
            latents = pipe.scheduler.step(guided, t, latents, return_dict=False)[0]

    out_path = out_dir / f"fig1_hessian_ritz_k{args.arnoldi_iters}_stride{args.step_stride}_seed{args.seed}.json"
    payload = {
        "git": get_git_provenance(),
        "approximation": "krylov_ritz_arnoldi",
        "note": "Ritz eigenvalue approximation from k Arnoldi iterations (k << latent_dim), not full Hessian spectrum.",
        "model": spec.key,
        "prompt": prompt,
        "seed": args.seed,
        "arnoldi_iters": args.arnoldi_iters,
        "step_stride": args.step_stride,
        "trajectory": records,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[DONE] Saved Figure 1 Krylov Ritz trajectory to {out_path}")


def run_timestep_sweep(
    args,
    pipe,
    spec,
    pred_type: str,
    step_indices: List[int],
    device: torch.device,
    out_dir: Path,
    tag: str,
) -> None:
    """Single-forward-pass-per-timestep sweep for Figure 2 or multi-timestep analysis."""
    mem_prompts = load_prompts(spec.mem_prompts, args.max_prompts)
    nmem_prompts = load_prompts(spec.nmem_prompts, args.max_prompts)
    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps

    uncond_emb, _ = encode_prompt_pair(pipe, "", num_images_per_prompt=1, device=device)
    results = []

    for step_idx in step_indices:
        t = timesteps[step_idx]
        t_val = int(t.item())
        mem_norm, nmem_norm, mem_cos, nmem_cos = [], [], [], []

        for label, prompts, n_buf, c_buf in (
            ("mem", mem_prompts, mem_norm, mem_cos),
            ("nmem", nmem_prompts, nmem_norm, nmem_cos),
        ):
            for prompt in tqdm(prompts, desc=f"{tag} step={step_idx} (t={t_val}) {label}"):
                latents = sample_initial_latents(pipe, num_images=1, seed=args.seed, device=device)
                _, cond_emb = encode_prompt_pair(pipe, prompt, num_images_per_prompt=1, device=device)
                with torch.no_grad():
                    probe = probe_single_timestep(
                        unet=pipe.unet,
                        scheduler=pipe.scheduler,
                        latents=latents,
                        uncond_embeds=uncond_emb,
                        cond_embeds=cond_emb,
                        timestep=t,
                        prediction_type=pred_type,
                        mode=args.mode,
                        score_mode=args.score_mode,
                    )
                n_buf.append(float(probe.norm_score.item()))
                c_buf.append(float(probe.cosine_score.item()))

        mn, nn_ = np.array(mem_norm), np.array(nmem_norm)
        mc, nc = np.array(mem_cos), np.array(nmem_cos)

        norm_stats = summarize_binary_scores(mn, nn_)
        cos_stats = summarize_binary_scores(mc, nc)
        posthoc_flipped_cos_auc = max(float(cos_stats["auc"]), 1.0 - float(cos_stats["auc"]))

        is_low_noise = t_val < 200
        kl_norm = compute_kde_kl(mn, nn_, clip_max=args.clip_aniso if is_low_noise else None)
        kl_cos = compute_kde_kl(mc, nc, clip_max=None)

        entry = {
            "step_idx": step_idx,
            "timestep": t_val,
            "norm_stats": norm_stats,
            "cosine_stats": cos_stats,
            "posthoc_diagnostic_flipped_cos_auc": posthoc_flipped_cos_auc,
            "norm_kde_kl": kl_norm,
            "cosine_kde_kl": kl_cos,
        }
        results.append(entry)
        np.savez(
            out_dir / f"{tag}_n{len(mn)}x{len(nn_)}_step{step_idx:02d}_t{t_val}_{args.score_mode}.npz",
            mem_norm=mn,
            nmem_norm=nn_,
            mem_cos=mc,
            nmem_cos=nc,
        )
        print(
            f"[step={step_idx:2d}, t={t_val:3d}] "
            f"Norm AUC={norm_stats['auc']:.4f} (KL={kl_norm['kl_mem_vs_nmem']:.3f}) | "
            f"Cos AUC={cos_stats['auc']:.4f} (posthoc_flipped={posthoc_flipped_cos_auc:.4f}, KL={kl_cos['kl_mem_vs_nmem']:.3f})",
            flush=True,
        )

    out_json = out_dir / f"{tag}_n{len(mem_prompts)}x{len(nmem_prompts)}_{args.score_mode}_seed{args.seed}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "git": get_git_provenance(),
                "model": spec.key,
                "prediction_type": pred_type,
                "score_mode": args.score_mode,
                "seed": args.seed,
                "n_mem_prompts": len(mem_prompts),
                "n_nmem_prompts": len(nmem_prompts),
                "is_full_benchmark_set": (
                    len(mem_prompts) == spec.expected_mem_count and len(nmem_prompts) == spec.expected_nmem_count
                ),
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"[DONE] Saved {tag} summary to {out_json}")


def run_fig3(args, pipe, spec, pred_type: str, device: torch.device, out_dir: Path) -> None:
    """Reproduce Paper Figure 3: spatial cosine alignment heatmaps for mem vs nmem prompts."""
    mem_prompts = load_prompts(spec.mem_prompts, args.num_examples)
    nmem_prompts = load_prompts(spec.nmem_prompts, args.num_examples)
    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    t_low = pipe.scheduler.timesteps[spec.t_low_idx]
    uncond_emb, _ = encode_prompt_pair(pipe, "", num_images_per_prompt=1, device=device)

    fig3_dir = out_dir / f"fig3_heatmaps_{args.score_mode}_seed{args.seed}"
    fig3_dir.mkdir(parents=True, exist_ok=True)
    meta = []

    for split, prompts in (("mem", mem_prompts), ("nmem", nmem_prompts)):
        for i, prompt in enumerate(prompts):
            latents = sample_initial_latents(pipe, num_images=1, seed=args.seed, device=device)
            _, cond_emb = encode_prompt_pair(pipe, prompt, num_images_per_prompt=1, device=device)
            with torch.no_grad():
                probe = probe_single_timestep(
                    unet=pipe.unet,
                    scheduler=pipe.scheduler,
                    latents=latents,
                    uncond_embeds=uncond_emb,
                    cond_embeds=cond_emb,
                    timestep=t_low,
                    prediction_type=pred_type,
                    mode=args.mode,
                    score_mode=args.score_mode,
                    return_maps=True,
                )
            cos_2d = probe.cosine_map[0].cpu().numpy()
            png_path = fig3_dir / f"{split}_{i:02d}_t{int(t_low.item())}.png"
            npz_path = fig3_dir / f"{split}_{i:02d}_t{int(t_low.item())}.npz"
            _save_diverging_heatmap(cos_2d, png_path)
            np.savez(
                npz_path,
                cosine_map=cos_2d,
                s_uncond=probe.s_uncond[0].cpu().numpy(),
                s_delta=probe.s_delta[0].cpu().numpy(),
            )
            meta.append({
                "split": split,
                "index": i,
                "prompt": prompt,
                "mean_cosine": float(cos_2d.mean()),
                "png": str(png_path),
                "npz": str(npz_path),
            })
            print(f"  [{split}_{i:02d}] mean_cos={cos_2d.mean():+.4f} -> {png_path.name}", flush=True)

    with open(fig3_dir / "fig3_metadata.json", "w", encoding="utf-8") as f:
        json.dump({"git": get_git_provenance(), "examples": meta}, f, indent=2)
    print(f"[DONE] Saved Figure 3 spatial heatmaps to {fig3_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze isotropy/anisotropy (Paper Figures 1, 2, 3 & t-sweep).")
    parser.add_argument("--task", choices=["fig1", "fig2", "fig3", "sweep"], default="fig2")
    parser.add_argument("--model", choices=list(MODEL_SPECS.keys()), default="sd14")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt for fig1 Hessian trajectory.")
    parser.add_argument("--max_prompts", type=int, default=500, help="Prompt cap for fig2 / sweep.")
    parser.add_argument("--num_examples", type=int, default=4, help="Mem & nmem examples for fig3 heatmaps.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--step_stride", type=int, default=5, help="Timestep stride for fig1 Hessian estimation.")
    parser.add_argument("--arnoldi_iters", type=int, default=12, help="Krylov iterations for fig1 Arnoldi.")
    parser.add_argument("--sweep_steps", type=int, nargs="+", default=[0, 10, 25, 40, 47, 48, 49])
    parser.add_argument("--clip_aniso", type=float, default=None, help="Optional upper clip for low-noise norm KDE (e.g. 2.0 when probing raw eps).")
    parser.add_argument("--mode", choices=["x,c|x", "x,x|c", "x|c,c|x"], default="x,c|x")
    parser.add_argument("--score_mode", choices=["exact", "raw_pred", "upstream_pipe"], default="exact")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR / "analysis")
    return parser.parse_args()


if __name__ == "__main__":
    args = main()
    spec = MODEL_SPECS[args.model]
    dtype = getattr(torch, args.dtype)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pipe = load_sd_pipeline(spec, dtype=dtype, device=device)
    pred_type = get_prediction_type(pipe, spec)
    out_dir = args.output_dir / spec.key
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "fig1":
        run_fig1(args, pipe, spec, pred_type, device, out_dir)
    elif args.task == "fig2":
        run_timestep_sweep(
            args, pipe, spec, pred_type,
            [spec.t_high_idx, spec.t_low_idx % args.num_inference_steps],
            device, out_dir, tag="fig2",
        )
    elif args.task == "fig3":
        run_fig3(args, pipe, spec, pred_type, device, out_dir)
    elif args.task == "sweep":
        run_timestep_sweep(args, pipe, spec, pred_type, args.sweep_steps, device, out_dir, tag="sweep")
