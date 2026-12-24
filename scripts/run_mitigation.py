"""Run inference-time memorization mitigation (Paper Section 4.3, Eq. 15, Table 6).

Implements Audit P0-2 & P0-3:
  - Saves explicit `(sample_id, seed, generation_index, relative_path)` entries in
    `orig_generations` and `miti_generations` for strict downstream pairing.
  - Isolates output directories by full configuration hash (including `skip_orig`, prompt
    content SHA-256, hyperparams, dtype, score_mode, l2_reg) and refuses overwriting explicit
    `--run_name` unless `--allow_overwrite` is passed.
  - Uses `.incomplete` marker removed only after atomic `metadata.json` (`status="completed"`).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import List

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.config import (
    MITIGATION_PRESETS,
    MODEL_SPECS,
    OUTPUT_DIR,
    get_git_provenance,
    load_prompts,
    make_prompt_id,
)
from anisotropy_mem.io_utils import (
    allocate_unique_dir,
    atomic_write_json,
    canonical_hash,
    ensure_non_overwriting_path,
)
from anisotropy_mem.mitigation import optimize_prompt_embedding
from anisotropy_mem.pipeline import (
    encode_prompt_pair,
    get_prediction_type,
    load_sd_pipeline,
    sample_initial_latents,
)


def _prompt_list_sha256(prompts: List[str]) -> str:
    h = hashlib.sha256()
    for p in prompts:
        h.update(p.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference-time mitigation via Eq. (15) prompt embedding optimization.")
    parser.add_argument("--model", choices=list(MODEL_SPECS.keys()), default="sd14")
    parser.add_argument("--config_id", type=int, default=1, choices=[1, 2, 3, 4, 5], help="Preset from Paper Table 6.")
    parser.add_argument("--prompts_file", type=Path, default=None)
    parser.add_argument("--prompt", type=str, default=None, help="Run a single prompt directly.")
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gen_num", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max_iters", type=int, default=None)
    parser.add_argument("--target_loss", type=float, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=None)
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--gamma_1", type=float, default=None)
    parser.add_argument("--gamma_2", type=float, default=None)
    parser.add_argument("--mode", choices=["x,c|x", "x,x|c", "x|c,c|x"], default="x,c|x")
    parser.add_argument("--score_mode", choices=["exact", "raw_pred", "upstream_pipe"], default="exact")
    parser.add_argument("--l2_reg", type=float, default=0.0, help="Optional semantic anchor L2 regularization.")
    parser.add_argument("--no_freeze_bos", action="store_true", help="Do not freeze BOS token 0 during optimization.")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--skip_orig", action="store_true")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--allow_overwrite", action="store_true")
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR / "mitigation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = MODEL_SPECS[args.model]
    preset_key = "sd20" if args.model == "sd20" else "sd14"
    preset = next(p for p in MITIGATION_PRESETS[preset_key] if p["config_id"] == args.config_id)

    gen_num = preset["num_images"] if args.gen_num is None else args.gen_num
    lr = preset["lr"] if args.lr is None else args.lr
    max_iters = preset["max_iters"] if args.max_iters is None else args.max_iters
    target_loss = preset["target_loss"] if args.target_loss is None else args.target_loss
    num_steps = preset["num_steps"] if args.num_inference_steps is None else args.num_inference_steps
    guidance_scale = preset["guidance_scale"] if args.guidance_scale is None else args.guidance_scale
    gamma_1 = spec.paper_gamma_1 if args.gamma_1 is None else args.gamma_1
    gamma_2 = spec.paper_gamma_2 if args.gamma_2 is None else args.gamma_2

    if args.prompt is not None:
        prompts = [args.prompt]
        prompts_source = "inline"
    elif args.prompts_file is not None:
        prompts = load_prompts(args.prompts_file, args.max_prompts)
        prompts_source = str(args.prompts_file)
    else:
        prompts = load_prompts(spec.mem_prompts, args.max_prompts)
        prompts_source = str(spec.mem_prompts)
    prompts_content_sha = _prompt_list_sha256(prompts)

    dtype = getattr(torch, args.dtype)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[INFO] Loading {spec.key} for mitigation (cfg={args.config_id}, lr={lr}, max_iters={max_iters}, "
        f"target_loss={target_loss}, skip_orig={args.skip_orig}, n_prompts={len(prompts)})",
        flush=True,
    )
    pipe = load_sd_pipeline(spec, dtype=dtype, device=device, freeze_params=True)
    pred_type = get_prediction_type(pipe, spec)

    pipe.scheduler.set_timesteps(num_steps, device=device)
    timesteps = pipe.scheduler.timesteps
    t_high = timesteps[spec.t_high_idx]
    t_low = timesteps[spec.t_low_idx]

    hyperparams = {
        "gen_num": gen_num,
        "lr": lr,
        "max_iters": max_iters,
        "target_loss": target_loss,
        "num_inference_steps": num_steps,
        "guidance_scale": guidance_scale,
        "t_high": int(t_high.item()),
        "t_low": int(t_low.item()),
        "gamma_1": gamma_1,
        "gamma_2": gamma_2,
        "mode": args.mode,
        "score_mode": args.score_mode,
        "freeze_bos": not args.no_freeze_bos,
        "l2_reg": args.l2_reg,
        "skip_orig": args.skip_orig,
        "dtype": args.dtype,
        "seed": args.seed,
        "prediction_type": pred_type,
    }

    if args.run_name:
        run_dir = args.output_dir / args.run_name
        ensure_non_overwriting_path(run_dir, allow_overwrite=args.allow_overwrite)
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        cfg_sig = canonical_hash({"hp": hyperparams, "prompts_sha": prompts_content_sha}, length=10)
        base_tag = f"{spec.key}_cfg{args.config_id}_seed{args.seed}_{args.score_mode}_{args.dtype}_{cfg_sig}"
        run_dir = allocate_unique_dir(args.output_dir, base_tag)

    incomplete_marker = run_dir / ".incomplete"
    incomplete_marker.write_text("mitigation_in_progress\n", encoding="utf-8")

    orig_dir = run_dir / "orig"
    miti_dir = run_dir / "miti"
    if not args.skip_orig:
        orig_dir.mkdir(parents=True, exist_ok=True)
    miti_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for idx, prompt in enumerate(tqdm(prompts, desc=f"Mitigate {spec.key} cfg{args.config_id}")):
        sample_id = make_prompt_id(prompt)
        latents_init = sample_initial_latents(pipe, num_images=gen_num, seed=args.seed, device=device)
        uncond_embeds, cond_embeds = encode_prompt_pair(pipe, prompt, num_images_per_prompt=gen_num, device=device)

        orig_gens = []
        orig_files = []
        if not args.skip_orig:
            with torch.no_grad():
                orig_imgs = pipe(
                    prompt_embeds=cond_embeds,
                    negative_prompt_embeds=uncond_embeds,
                    latents=latents_init.clone(),
                    num_inference_steps=num_steps,
                    guidance_scale=guidance_scale,
                ).images
            for j, im in enumerate(orig_imgs):
                rel = f"orig/{sample_id}_{j}.png"
                im.save(run_dir / rel)
                orig_gens.append({"generation_index": j, "path": rel})
                orig_files.append(str(run_dir / rel))

        pipe.scheduler.set_timesteps(num_steps, device=device)
        miti_res = optimize_prompt_embedding(
            pipe=pipe,
            latents_init=latents_init,
            uncond_embeds=uncond_embeds,
            cond_embeds_init=cond_embeds,
            t_high=t_high,
            t_low=t_low,
            prediction_type=pred_type,
            gamma_1=gamma_1,
            gamma_2=gamma_2,
            mode=args.mode,
            score_mode=args.score_mode,
            lr=lr,
            max_iters=max_iters,
            target_loss=target_loss,
            freeze_bos=not args.no_freeze_bos,
            l2_reg=args.l2_reg,
        )

        miti_gens = []
        miti_files = []
        with torch.no_grad():
            miti_imgs = pipe(
                prompt_embeds=miti_res.optimized_cond_embeds,
                negative_prompt_embeds=uncond_embeds,
                latents=latents_init.clone(),
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
            ).images
        for j, im in enumerate(miti_imgs):
            rel = f"miti/{sample_id}_{j}.png"
            im.save(run_dir / rel)
            miti_gens.append({"generation_index": j, "path": rel})
            miti_files.append(str(run_dir / rel))

        records.append({
            "index": idx,
            "sample_id": sample_id,
            "seed": args.seed,
            "prompt": prompt,
            "orig_generations": orig_gens,
            "miti_generations": miti_gens,
            "orig_images": orig_files,
            "miti_images": miti_files,
            **miti_res.to_metadata_dict(),
        })

    meta = {
        "schema_version": 2,
        "status": "completed",
        "git": get_git_provenance(),
        "device": str(device),
        "model": spec.key,
        "config_id": args.config_id,
        "prompts_source": prompts_source,
        "prompts_content_sha256": prompts_content_sha,
        "n_prompts": len(prompts),
        "hyperparams": hyperparams,
        "records": records,
    }
    meta_path = run_dir / "metadata.json"
    atomic_write_json(meta_path, meta)
    incomplete_marker.unlink(missing_ok=True)
    print(f"[DONE] Saved {len(records)} mitigated prompts to {meta_path}", flush=True)


if __name__ == "__main__":
    main()
