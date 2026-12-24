"""Run denoising-free anisotropy memorization detection (Paper Tables 1, 2, 3, 4, 7, 8).

Implements:
  - P0-2: Content-hashed isolated run directories, `.incomplete` marker removed only upon
    atomic `manifest.json` (`status="completed"`) publication, full file SHA-256 digests,
    and refusal to overwrite explicit `--run_name` unless `--allow_overwrite` is passed.
  - F1: Optional `--save_unet_outputs` + `--shard_size` (default 32) saving sharded raw
    two-timestep UNet outputs (uncond_high, cond_high, uncond_low, cond_low), actual `x_T`
    (verified shared `[n,C,H,W]` or per-prompt `[B,n,C,H,W]`), and scaled inputs if scaling
    changes `x_T`. Cache CPU transfer and disk I/O timing are measured separately from GPU
    metric calculation time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    get_git_provenance,
    load_prompts,
    make_prompt_id,
    resolve_model_path,
)
from anisotropy_mem.evaluation import summarize_binary_scores
from anisotropy_mem.io_utils import (
    allocate_unique_dir,
    atomic_torch_save,
    atomic_write_json,
    canonical_hash,
    ensure_non_overwriting_path,
    get_model_weight_identity,
    sha256_file,
)
from anisotropy_mem.metrics import compute_anisotropy_metric
from anisotropy_mem.pipeline import (
    encode_prompt_pair,
    get_prediction_type,
    load_sd_pipeline,
    sample_initial_latents,
)


UPSTREAM_SD_VER_MAP = {"sd14": 1, "sd20": 2, "rv51": 99}
CACHE_SCHEMA_VERSION = "f1_unet_cache_v1"
MANIFEST_SCHEMA_VERSION = 2


class _ShardWriter:
    """Streams per-prompt raw two-timestep UNet outputs to CPU and flushes atomic shards."""

    def __init__(self, split_dir: Path, shard_size: int) -> None:
        self.split_dir = split_dir
        self.shard_size = shard_size
        self.shard_idx = 0
        self.shards_meta: List[Dict[str, Any]] = []
        self.total_bytes = 0
        self.io_time_sec = 0.0
        self._buf_ids: List[str] = []
        self._buf_rows: List[int] = []
        self._buf_uc_h: List[torch.Tensor] = []
        self._buf_c_h: List[torch.Tensor] = []
        self._buf_uc_l: List[torch.Tensor] = []
        self._buf_c_l: List[torch.Tensor] = []
        self._buf_xT: List[torch.Tensor] = []
        self._buf_in_h: List[torch.Tensor] = []
        self._buf_in_l: List[torch.Tensor] = []

    def add(self, sample_id: str, row_idx: int, uo) -> None:
        t0 = time.perf_counter()
        self._buf_ids.append(sample_id)
        self._buf_rows.append(row_idx)
        self._buf_uc_h.append(uo.uncond_high.detach().to("cpu"))
        self._buf_c_h.append(uo.cond_high.detach().to("cpu"))
        self._buf_uc_l.append(uo.uncond_low.detach().to("cpu"))
        self._buf_c_l.append(uo.cond_low.detach().to("cpu"))
        self._buf_xT.append(uo.x_T.detach().to("cpu"))
        self._buf_in_h.append(uo.model_input_high.detach().to("cpu"))
        self._buf_in_l.append(uo.model_input_low.detach().to("cpu"))
        self.io_time_sec += time.perf_counter() - t0
        if len(self._buf_ids) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self._buf_ids:
            return
        t0 = time.perf_counter()
        uc_h = torch.stack(self._buf_uc_h, dim=0)
        c_h = torch.stack(self._buf_c_h, dim=0)
        uc_l = torch.stack(self._buf_uc_l, dim=0)
        c_l = torch.stack(self._buf_c_l, dim=0)

        # Verify bit-equality of x_T across prompts in shard before deduplicating
        x0 = self._buf_xT[0]
        x_shared = all(torch.equal(x0, xi) for xi in self._buf_xT[1:])
        x_T_tensor = x0.clone() if x_shared else torch.stack(self._buf_xT, dim=0)

        in_h_eq_xT = all(torch.equal(xi, ih) for xi, ih in zip(self._buf_xT, self._buf_in_h))
        in_l_eq_xT = all(torch.equal(xi, il) for xi, il in zip(self._buf_xT, self._buf_in_l))

        payload: Dict[str, Any] = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "sample_ids": list(self._buf_ids),
            "row_indices": torch.tensor(self._buf_rows, dtype=torch.long),
            "uncond_high": uc_h,
            "cond_high": c_h,
            "uncond_low": uc_l,
            "cond_low": c_l,
            "x_T": x_T_tensor,
            "x_T_shared": x_shared,
            "model_input_high_equals_x_T": in_h_eq_xT,
            "model_input_low_equals_x_T": in_l_eq_xT,
        }
        if not in_h_eq_xT:
            in_h0 = self._buf_in_h[0]
            in_h_shared = all(torch.equal(in_h0, t) for t in self._buf_in_h[1:])
            payload["model_input_high"] = in_h0.clone() if in_h_shared else torch.stack(self._buf_in_h, dim=0)
            payload["model_input_high_shared"] = in_h_shared
        if not in_l_eq_xT:
            in_l0 = self._buf_in_l[0]
            in_l_shared = all(torch.equal(in_l0, t) for t in self._buf_in_l[1:])
            payload["model_input_low"] = in_l0.clone() if in_l_shared else torch.stack(self._buf_in_l, dim=0)
            payload["model_input_low_shared"] = in_l_shared

        shard_path = self.split_dir / f"shard_{self.shard_idx:05d}.pt"
        atomic_torch_save(payload, shard_path)
        size_bytes = shard_path.stat().st_size
        digest = sha256_file(shard_path)
        self.total_bytes += size_bytes

        self.shards_meta.append({
            "shard_index": self.shard_idx,
            "filename": shard_path.name,
            "sha256": digest,
            "bytes": size_bytes,
            "row_start": int(self._buf_rows[0]),
            "row_end": int(self._buf_rows[-1]) + 1,
            "num_prompts": len(self._buf_ids),
            "output_shape": list(uc_h.shape),
            "output_dtype": str(uc_h.dtype),
            "x_T_shape": list(x_T_tensor.shape),
            "x_T_dtype": str(x_T_tensor.dtype),
            "x_T_shared": x_shared,
            "model_input_high_equals_x_T": in_h_eq_xT,
            "model_input_low_equals_x_T": in_l_eq_xT,
        })
        self.shard_idx += 1
        self._buf_ids.clear()
        self._buf_rows.clear()
        self._buf_uc_h.clear()
        self._buf_c_h.clear()
        self._buf_uc_l.clear()
        self._buf_c_l.clear()
        self._buf_xT.clear()
        self._buf_in_h.clear()
        self._buf_in_l.clear()
        self.io_time_sec += time.perf_counter() - t0


def run_split(
    pipe,
    prompts: List[str],
    sample_ids: List[str],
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
    save_unet_outputs: bool,
    shard_writer: Optional[_ShardWriter],
    device: torch.device,
    desc: str,
) -> dict:
    uncond_single, _ = encode_prompt_pair(pipe, "", num_images_per_prompt=gen_num, device=device)

    norms = torch.zeros((len(prompts), gen_num), dtype=torch.float32)
    cosines = torch.zeros((len(prompts), gen_num), dtype=torch.float32)
    raw_norms = torch.zeros((len(prompts), gen_num), dtype=torch.float32) if save_raw_pred else None
    raw_cosines = torch.zeros((len(prompts), gen_num), dtype=torch.float32) if save_raw_pred else None
    timings = torch.zeros(len(prompts), dtype=torch.float32)

    for idx, (prompt, sid) in enumerate(tqdm(list(zip(prompts, sample_ids)), desc=desc)):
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
                return_unet_outputs=save_unet_outputs,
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

        if save_unet_outputs and shard_writer is not None and out.unet_outputs is not None:
            shard_writer.add(sid, idx, out.unet_outputs)

    if shard_writer is not None:
        shard_writer.flush()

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
    parser.add_argument("--save_raw_pred", action="store_true", help="Save per-sample [N, n] norm & cosine from raw UNet outputs.")
    parser.add_argument("--save_unet_outputs", action="store_true", help="Save sharded raw two-timestep UNet outputs and inputs (F1).")
    parser.add_argument("--shard_size", type=int, default=32, help="Prompts per F1 prediction shard (default: 32).")
    parser.add_argument("--run_name", type=str, default=None, help="Explicit run subdirectory name (refuses overwrite by default).")
    parser.add_argument("--allow_overwrite", action="store_true", help="Allow overwriting an existing --run_name directory.")
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR / "detection")
    return parser.parse_args()


def _prompt_list_sha256(prompts: List[str]) -> str:
    h = hashlib.sha256()
    for p in prompts:
        h.update(p.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def main() -> None:
    args = parse_args()
    if args.shard_size < 1:
        raise ValueError("--shard_size must be >= 1.")

    spec: ModelSpec = MODEL_SPECS[args.model]
    dtype = getattr(torch, args.dtype)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mem_path = args.mem_prompts or spec.mem_prompts
    nmem_path = args.nmem_prompts or spec.nmem_prompts
    mem_prompts = load_prompts(mem_path, args.max_prompts)
    nmem_prompts = load_prompts(nmem_path, args.max_prompts)
    mem_sample_ids = [make_prompt_id(p) for p in mem_prompts]
    nmem_sample_ids = [make_prompt_id(p) for p in nmem_prompts]
    mem_content_sha = _prompt_list_sha256(mem_prompts)
    nmem_content_sha = _prompt_list_sha256(nmem_prompts)

    score_mode = ("upstream_pipe" if args.preset == "upstream_compat" else "exact") if args.score_mode == "auto" else args.score_mode
    t_high_idx = spec.t_high_idx if args.t_high_idx is None else args.t_high_idx
    default_t_low_idx = spec.upstream_t_low_idx if args.preset == "upstream_compat" else spec.t_low_idx
    t_low_idx = default_t_low_idx if args.t_low_idx is None else args.t_low_idx

    model_source = resolve_model_path(spec)
    weight_identity = get_model_weight_identity(model_source)

    print(f"[INFO] Loading {spec.key} (preset={args.preset}, dtype={args.dtype}, device={device}) ...", flush=True)
    pipe = load_sd_pipeline(spec, dtype=dtype, device=device)
    pred_type = get_prediction_type(pipe, spec, override=args.prediction_type)
    scheduler_config = {k: v for k, v in dict(pipe.scheduler.config).items() if not k.startswith("_")}

    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps
    t_high = timesteps[t_high_idx]
    t_low = timesteps[t_low_idx]
    t_high_int = int(t_high.item())
    t_low_int = int(t_low.item())
    alpha_bar_high = float(pipe.scheduler.alphas_cumprod[t_high_int].item())
    alpha_bar_low = float(pipe.scheduler.alphas_cumprod[t_low_int].item())

    if args.rv51_upstream_equiv and spec.key == "rv51" and score_mode == "exact":
        default_g1 = compute_rv51_upstream_equiv_gamma1(alpha_bar_high)
        default_g2 = 1.0
    elif args.preset == "upstream_compat":
        default_g1, default_g2 = spec.upstream_gamma_1, spec.upstream_gamma_2
    else:
        default_g1, default_g2 = spec.paper_gamma_1, spec.paper_gamma_2

    gamma_1 = float(default_g1 if args.gamma_1 is None else args.gamma_1)
    gamma_2 = float(default_g2 if args.gamma_2 is None else args.gamma_2)

    identity_payload = {
        "model": spec.key,
        "weight_sha": weight_identity.get("config_sha256"),
        "preset": args.preset,
        "prediction_type": pred_type,
        "score_mode": score_mode,
        "normalization": args.normalization,
        "mode": args.mode,
        "dtype": args.dtype,
        "gen_num": args.gen_num,
        "seeds": list(args.seeds),
        "num_inference_steps": args.num_inference_steps,
        "t_high": t_high_int,
        "t_low": t_low_int,
        "gamma_1": gamma_1,
        "gamma_2": gamma_2,
        "mem_content_sha256": mem_content_sha,
        "nmem_content_sha256": nmem_content_sha,
        "save_raw_pred": args.save_raw_pred,
        "save_unet_outputs": args.save_unet_outputs,
        "shard_size": args.shard_size if args.save_unet_outputs else None,
    }
    cfg_hash = canonical_hash(identity_payload, length=10)
    base_tag = (
        f"{args.preset}_gen{args.gen_num}_{args.mode.replace('|', '_')}_{args.normalization}_"
        f"{score_mode}_th{t_high_int}_tl{t_low_int}_{args.dtype}_{cfg_hash}"
    )

    model_out_root = args.output_dir / spec.key
    if args.run_name:
        out_dir = model_out_root / args.run_name
        ensure_non_overwriting_path(out_dir, allow_overwrite=args.allow_overwrite)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = allocate_unique_dir(model_out_root, base_tag)

    incomplete_marker = out_dir / ".incomplete"
    incomplete_marker.write_text("run_in_progress\n", encoding="utf-8")

    print(
        f"[INFO] out_dir={out_dir}\n"
        f"       model={spec.key} preset={args.preset} pred_type={pred_type} score_mode={score_mode} "
        f"gen_num={args.gen_num} t_high={t_high_int} t_low={t_low_int} mode={args.mode} norm={args.normalization} "
        f"gamma_1={gamma_1:.6f} gamma_2={gamma_2:.6f} prompts={len(mem_prompts)}/{len(nmem_prompts)} "
        f"seeds={args.seeds} save_raw_pred={args.save_raw_pred} save_unet_outputs={args.save_unet_outputs}",
        flush=True,
    )

    warmup_gpu(pipe, args.gen_num, t_high, t_low, pred_type, device)

    run_summaries = []
    seed_files: Dict[str, Dict[str, str]] = {}
    file_digests: Dict[str, str] = {}
    predictions_meta: Dict[str, Any] = {}
    total_cache_bytes = 0
    total_cache_io_sec = 0.0

    for seed in args.seeds:
        mem_writer = (
            _ShardWriter(out_dir / "predictions" / f"seed{seed}" / "mem", args.shard_size)
            if args.save_unet_outputs
            else None
        )
        nmem_writer = (
            _ShardWriter(out_dir / "predictions" / f"seed{seed}" / "nmem", args.shard_size)
            if args.save_unet_outputs
            else None
        )

        mem_res = run_split(
            pipe, mem_prompts, mem_sample_ids, seed, args.gen_num, t_high, t_low, pred_type,
            gamma_1, gamma_2, args.mode, args.normalization, score_mode,
            UPSTREAM_SD_VER_MAP[spec.key], args.save_raw_pred, args.save_unet_outputs, mem_writer,
            device, desc=f"{spec.key} mem seed={seed}",
        )
        nmem_res = run_split(
            pipe, nmem_prompts, nmem_sample_ids, seed, args.gen_num, t_high, t_low, pred_type,
            gamma_1, gamma_2, args.mode, args.normalization, score_mode,
            UPSTREAM_SD_VER_MAP[spec.key], args.save_raw_pred, args.save_unet_outputs, nmem_writer,
            device, desc=f"{spec.key} nmem seed={seed}",
        )

        f_mn = f"mem_norm_seed{seed}.pt"
        f_mc = f"mem_cosine_seed{seed}.pt"
        f_nn = f"nmem_norm_seed{seed}.pt"
        f_nc = f"nmem_cosine_seed{seed}.pt"
        for fname, tensor in (
            (f_mn, mem_res["norm"]),
            (f_mc, mem_res["cosine"]),
            (f_nn, nmem_res["norm"]),
            (f_nc, nmem_res["cosine"]),
            (f"mem_time_seed{seed}.pt", mem_res["timings_sec"]),
            (f"nmem_time_seed{seed}.pt", nmem_res["timings_sec"]),
        ):
            fpath = out_dir / fname
            atomic_torch_save(tensor, fpath)
            file_digests[fname] = sha256_file(fpath)

        sf = {"mem_norm": f_mn, "mem_cosine": f_mc, "nmem_norm": f_nn, "nmem_cosine": f_nc}
        if args.save_raw_pred and mem_res["raw_norm"] is not None:
            raw_map = {
                "mem_raw_norm": (f"mem_raw_norm_seed{seed}.pt", mem_res["raw_norm"]),
                "mem_raw_cosine": (f"mem_raw_cosine_seed{seed}.pt", mem_res["raw_cosine"]),
                "nmem_raw_norm": (f"nmem_raw_norm_seed{seed}.pt", nmem_res["raw_norm"]),
                "nmem_raw_cosine": (f"nmem_raw_cosine_seed{seed}.pt", nmem_res["raw_cosine"]),
            }
            for k, (fname, tensor) in raw_map.items():
                fpath = out_dir / fname
                atomic_torch_save(tensor, fpath)
                file_digests[fname] = sha256_file(fpath)
                sf[k] = fname
        seed_files[str(seed)] = sf

        if args.save_unet_outputs and mem_writer is not None and nmem_writer is not None:
            predictions_meta[str(seed)] = {
                "mem": {
                    "dir": f"predictions/seed{seed}/mem",
                    "num_prompts": len(mem_prompts),
                    "total_bytes": mem_writer.total_bytes,
                    "io_time_sec": mem_writer.io_time_sec,
                    "shards": mem_writer.shards_meta,
                },
                "nmem": {
                    "dir": f"predictions/seed{seed}/nmem",
                    "num_prompts": len(nmem_prompts),
                    "total_bytes": nmem_writer.total_bytes,
                    "io_time_sec": nmem_writer.io_time_sec,
                    "shards": nmem_writer.shards_meta,
                },
            }
            total_cache_bytes += mem_writer.total_bytes + nmem_writer.total_bytes
            total_cache_io_sec += mem_writer.io_time_sec + nmem_writer.io_time_sec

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
            "t_high": t_high_int,
            "t_low": t_low_int,
            "combined": stats_comb,
            "norm_only": stats_norm,
            "cosine_only": stats_cos,
            "time_per_10_sec": avg_time_10,
        }
        run_summaries.append(entry)
        op_s = stats_comb["operating_points"]["strict_le"]["1%"]
        op_u = stats_comb["operating_points"]["upstream_argmin"]["1%"]
        print(
            f"[seed={seed}] Combined: AUC={stats_comb['auc']:.5f} | "
            f"Strict TPR@1%={op_s['tpr']:.5f} (FP={op_s['fp']}/{op_s['n_neg']}, FPR={op_s['actual_fpr']:.4f}) | "
            f"Upstream TPR@1%={op_u['tpr']:.5f} (FP={op_u['fp']}/{op_u['n_neg']}, FPR={op_u['actual_fpr']:.4f}) | "
            f"Time/10={avg_time_10:.3f}s",
            flush=True,
        )

    def _agg(branch: str, key: str) -> Tuple[float, float]:
        vals = [r[branch][key] for r in run_summaries]
        return float(np.mean(vals)), float(np.std(vals))

    git_info = get_git_provenance()
    summary = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "git": git_info,
        "run_dir": str(out_dir),
        "model": spec.key,
        "preset": args.preset,
        "gen_num": args.gen_num,
        "mode": args.mode,
        "normalization": args.normalization,
        "score_mode": score_mode,
        "prediction_type": pred_type,
        "dtype": args.dtype,
        "device": str(device),
        "t_high": t_high_int,
        "t_low": t_low_int,
        "gamma_1": gamma_1,
        "gamma_2": gamma_2,
        "seeds": list(args.seeds),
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
        "cache_stats": {
            "save_unet_outputs": args.save_unet_outputs,
            "total_cache_bytes": total_cache_bytes,
            "cache_io_time_sec": total_cache_io_sec,
        },
        "paper_reference": spec.paper_ref.get(args.gen_num, {}),
    }
    summary_path = out_dir / "summary.json"
    atomic_write_json(summary_path, summary)
    file_digests["summary.json"] = sha256_file(summary_path)

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "status": "completed",
        "git": git_info,
        "device": str(device),
        "model": spec.key,
        "weight_identity": weight_identity,
        "preset": args.preset,
        "upstream_sd_ver": UPSTREAM_SD_VER_MAP[spec.key],
        "gen_num": args.gen_num,
        "mode": args.mode,
        "normalization": args.normalization,
        "score_mode": score_mode,
        "prediction_type": pred_type,
        "dtype": args.dtype,
        "scheduler_class": type(pipe.scheduler).__name__,
        "scheduler_config": scheduler_config,
        "num_inference_steps": args.num_inference_steps,
        "t_high_idx": t_high_idx,
        "t_low_idx": t_low_idx,
        "t_high": t_high_int,
        "t_low": t_low_int,
        "alpha_bar_high": alpha_bar_high,
        "alpha_bar_low": alpha_bar_low,
        "gamma_1": gamma_1,
        "gamma_2": gamma_2,
        "seeds": list(args.seeds),
        "mem_prompts_path": str(mem_path),
        "nmem_prompts_path": str(nmem_path),
        "mem_prompts_content_sha256": mem_content_sha,
        "nmem_prompts_content_sha256": nmem_content_sha,
        "n_mem_prompts": len(mem_prompts),
        "n_nmem_prompts": len(nmem_prompts),
        "prompt_count_matches_reference": (
            len(mem_prompts) == spec.expected_mem_count and len(nmem_prompts) == spec.expected_nmem_count
        ),
        "prompt_verification_note": "count_only_unless_content_sha_matched_externally",
        "mem_sample_ids": mem_sample_ids,
        "nmem_sample_ids": nmem_sample_ids,
        "save_raw_pred": args.save_raw_pred,
        "save_unet_outputs": args.save_unet_outputs,
        "seed_files": seed_files,
        "file_sha256": file_digests,
        "predictions": (
            {
                "schema_version": CACHE_SCHEMA_VERSION,
                "shard_size": args.shard_size,
                "raw_dtype": args.dtype,
                "total_cache_bytes": total_cache_bytes,
                "cache_io_time_sec": total_cache_io_sec,
                "by_seed": predictions_meta,
            }
            if args.save_unet_outputs
            else None
        ),
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    incomplete_marker.unlink(missing_ok=True)
    print(f"[DONE] Published completed run at {out_dir}", flush=True)


if __name__ == "__main__":
    main()
