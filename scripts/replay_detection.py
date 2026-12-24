"""Pure-CPU offline replay of F1 sharded UNet prediction caches (zero model loading).

Verifies:
  - Manifest completeness (`status == "completed"`) and presence of `predictions` shards.
  - Every shard exists, matches recorded SHA-256 digest, has exact shapes, finite values,
    and contiguous non-overlapping row_indices matching manifest sample_ids order.
  - Reconstructs per-sample `[N, n]` Norm, Cosine, combined scores, and strict + upstream
    ROC operating points via `compute_anisotropy_metric_from_outputs` on CPU.
  - Cross-checks reconstructed tensors against online scalar `.pt` files (when present) and
    reports exact `max_abs_diff` and operating-point agreement.
  - Demonstrates downstream cache usability without calling any model:
      (a) Recovers spatial low-noise cosine map and computes local patch pooling (max 8x8 patch cosine).
      (b) Recovers high- and low-noise guidance vectors (s_delta_high, s_delta_low) and computes
          cross-timestep guidance cosine alignment.
  - Writes an isolated strict JSON report under `<run_dir>/evaluations/<replay_id>/replay.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.config import get_git_provenance
from anisotropy_mem.evaluation import METRIC_RULE_VERSION, summarize_binary_scores
from anisotropy_mem.io_utils import (
    allocate_unique_dir,
    atomic_write_json,
    canonical_hash,
    ensure_non_overwriting_path,
    sha256_file,
)
from anisotropy_mem.metrics import compute_anisotropy_metric_from_outputs


def _expand_shared(tensor: torch.Tensor, batch_size: int, is_shared: bool) -> torch.Tensor:
    if is_shared:
        return tensor.unsqueeze(0).expand(batch_size, *tensor.shape)
    if tensor.shape[0] != batch_size:
        raise ValueError(f"Non-shared tensor batch dim {tensor.shape[0]} != shard batch_size {batch_size}")
    return tensor


def _replay_split(
    run_dir: Path,
    split_meta: dict,
    expected_sample_ids: List[str],
    expected_gen_num: int,
    alpha_bar_high: float,
    alpha_bar_low: float,
    t_high: int,
    t_low: int,
    prediction_type: str,
    gamma_1: float,
    gamma_2: float,
    mode: str,
    normalization: str,
    score_mode: str,
    upstream_sd_ver: Optional[int],
    patch_size: int = 8,
) -> dict:
    split_dir = run_dir / split_meta["dir"]
    shards = split_meta["shards"]
    n_expected = len(expected_sample_ids)

    all_norms: List[torch.Tensor] = []
    all_cos: List[torch.Tensor] = []
    all_patch_max_cos: List[float] = []
    all_cross_t_cos: List[float] = []
    seen_rows: List[int] = []
    seen_ids: List[str] = []

    for sm in shards:
        shard_path = split_dir / sm["filename"]
        if not shard_path.exists():
            raise FileNotFoundError(f"Missing F1 prediction shard: {shard_path}")
        actual_sha = sha256_file(shard_path)
        if actual_sha != sm["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch in shard {shard_path}: expected {sm['sha256']}, got {actual_sha}"
            )

        shard = torch.load(shard_path, map_location="cpu", weights_only=True)
        uc_h = shard["uncond_high"]
        c_h = shard["cond_high"]
        uc_l = shard["uncond_low"]
        c_l = shard["cond_low"]
        x_T = shard["x_T"]
        row_indices = shard["row_indices"].tolist()
        sample_ids = list(shard["sample_ids"])

        B = len(sample_ids)
        if B != sm["num_prompts"]:
            raise ValueError(f"Shard {shard_path.name} num_prompts mismatch: {B} vs {sm['num_prompts']}")
        if list(uc_h.shape) != sm["output_shape"] or uc_h.shape != c_h.shape or uc_h.shape != uc_l.shape or uc_h.shape != c_l.shape:
            raise ValueError(f"Shard {shard_path.name} output tensor shape mismatch: got {list(uc_h.shape)}, expected {sm['output_shape']}")
        if uc_h.shape[1] != expected_gen_num:
            raise ValueError(f"Shard {shard_path.name} gen_num {uc_h.shape[1]} != expected {expected_gen_num}")

        for name, t in (("uncond_high", uc_h), ("cond_high", c_h), ("uncond_low", uc_l), ("cond_low", c_l), ("x_T", x_T)):
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite values in shard {shard_path.name} field {name}")

        x_T_exp = _expand_shared(x_T, B, bool(shard.get("x_T_shared", False)))
        if shard.get("model_input_high_equals_x_T", True):
            in_h_exp = x_T_exp
        else:
            in_h_exp = _expand_shared(shard["model_input_high"], B, bool(shard.get("model_input_high_shared", False)))
        if shard.get("model_input_low_equals_x_T", True):
            in_l_exp = x_T_exp
        else:
            in_l_exp = _expand_shared(shard["model_input_low"], B, bool(shard.get("model_input_low_shared", False)))

        seen_rows.extend(row_indices)
        seen_ids.extend(sample_ids)

        for b in range(B):
            out = compute_anisotropy_metric_from_outputs(
                uncond_high=uc_h[b],
                cond_high=c_h[b],
                model_input_high=in_h_exp[b],
                alpha_bar_high=alpha_bar_high,
                t_high=t_high,
                uncond_low=uc_l[b],
                cond_low=c_l[b],
                model_input_low=in_l_exp[b],
                alpha_bar_low=alpha_bar_low,
                t_low=t_low,
                prediction_type=prediction_type,
                gamma_1=gamma_1,
                gamma_2=gamma_2,
                mode=mode,
                normalization=normalization,
                score_mode=score_mode,
                upstream_sd_ver=upstream_sd_ver,
                return_cosine_map=True,
                return_guidance_vectors=True,
            )
            all_norms.append(out.per_sample_norm.float())
            all_cos.append(out.per_sample_cosine.float())

            # Cache usability demo 1: local patch pooling over low-noise spatial cosine map
            cmap = out.cosine_map.unsqueeze(1)  # [n, 1, H, W]
            kh = min(patch_size, cmap.shape[2])
            kw = min(patch_size, cmap.shape[3])
            patch_means = F.avg_pool2d(cmap, kernel_size=(kh, kw), stride=(kh, kw))
            all_patch_max_cos.append(float(patch_means.amax(dim=(1, 2, 3)).mean().item()))

            # Cache usability demo 2: cross-timestep guidance vector alignment cos(s_delta_high, s_delta_low)
            sh = out.s_delta_high.reshape(expected_gen_num, -1)
            sl = out.s_delta_low.reshape(expected_gen_num, -1)
            cross_c = F.cosine_similarity(sh, sl, dim=1).mean().item()
            all_cross_t_cos.append(float(cross_c))

    expected_rows = list(range(n_expected))
    if seen_rows != expected_rows:
        raise ValueError(
            f"Shard row_indices coverage/order invalid in {split_dir}: "
            f"got {len(seen_rows)} rows (min={min(seen_rows) if seen_rows else None}, max={max(seen_rows) if seen_rows else None}), "
            f"expected contiguous 0..{n_expected - 1}."
        )
    if seen_ids != expected_sample_ids:
        raise ValueError(f"Shard sample_ids order mismatch against manifest in {split_dir}.")

    return {
        "norm": torch.stack(all_norms, dim=0),      # [N, n]
        "cosine": torch.stack(all_cos, dim=0),      # [N, n]
        "patch_max_cosine": np.array(all_patch_max_cos, dtype=np.float64),
        "cross_t_guidance_cosine": np.array(all_cross_t_cos, dtype=np.float64),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure-CPU offline replay of F1 sharded UNet prediction caches.")
    parser.add_argument("--run_dir", type=Path, required=True, help="Detection run directory containing manifest.json & predictions/.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Optional subset of seeds to replay.")
    parser.add_argument("--gamma_1", type=float, default=None, help="Override gamma_1 (defaults to manifest value).")
    parser.add_argument("--gamma_2", type=float, default=None, help="Override gamma_2 (defaults to manifest value).")
    parser.add_argument("--score_mode", choices=["exact", "raw_pred", "upstream_pipe"], default=None, help="Override score_mode for offline ablation.")
    parser.add_argument("--normalization", choices=["none", "l1", "l2", "spatial_l2"], default=None)
    parser.add_argument("--mode", choices=["x,c|x", "x,x|c", "x|c,c|x"], default=None)
    parser.add_argument("--patch_size", type=int, default=8, help="Patch size for local cosine map pooling demo.")
    parser.add_argument("--out_json", type=Path, default=None)
    parser.add_argument("--allow_overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    if (run_dir / ".incomplete").exists():
        raise RuntimeError(f"Run directory {run_dir} is incomplete (.incomplete marker present).")

    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {run_dir}; offline replay requires a valid manifest.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise RuntimeError(f"Manifest status is {manifest.get('status')!r}, expected 'completed'.")

    preds = manifest.get("predictions")
    if not preds or not preds.get("by_seed"):
        raise FileNotFoundError(
            f"No F1 full UNet prediction cache found in {run_dir} (manifest['predictions'] is empty). "
            f"Run scripts/run_detection.py with --save_unet_outputs to generate replayable shards."
        )

    if args.out_json is not None:
        ensure_non_overwriting_path(args.out_json, allow_overwrite=args.allow_overwrite)

    manifest_seeds = [int(s) for s in manifest["seeds"]]
    if args.seeds is not None:
        missing = [s for s in args.seeds if s not in manifest_seeds]
        if missing:
            raise ValueError(f"Requested replay seeds {missing} not in manifest seeds {manifest_seeds}.")
        selected_seeds = [int(s) for s in args.seeds]
    else:
        selected_seeds = manifest_seeds

    eff_g1 = float(manifest["gamma_1"] if args.gamma_1 is None else args.gamma_1)
    eff_g2 = float(manifest["gamma_2"] if args.gamma_2 is None else args.gamma_2)
    eff_score_mode = manifest["score_mode"] if args.score_mode is None else args.score_mode
    eff_norm = manifest["normalization"] if args.normalization is None else args.normalization
    eff_mode = manifest["mode"] if args.mode is None else args.mode
    matches_online_cfg = (
        eff_score_mode == manifest["score_mode"]
        and eff_norm == manifest["normalization"]
        and eff_mode == manifest["mode"]
    )

    gen_num = int(manifest["gen_num"])
    pred_type = manifest["prediction_type"]
    t_high = int(manifest["t_high"])
    t_low = int(manifest["t_low"])
    alpha_bar_high = float(manifest["alpha_bar_high"])
    alpha_bar_low = float(manifest["alpha_bar_low"])
    upstream_sd_ver = manifest.get("upstream_sd_ver")
    mem_ids = list(manifest["mem_sample_ids"])
    nmem_ids = list(manifest["nmem_sample_ids"])

    results = []
    for seed in selected_seeds:
        seed_pred = preds["by_seed"].get(str(seed))
        if seed_pred is None:
            raise FileNotFoundError(f"Prediction shards for seed {seed} missing in manifest.")

        mem_rep = _replay_split(
            run_dir, seed_pred["mem"], mem_ids, gen_num, alpha_bar_high, alpha_bar_low, t_high, t_low,
            pred_type, eff_g1, eff_g2, eff_mode, eff_norm, eff_score_mode, upstream_sd_ver, args.patch_size,
        )
        nmem_rep = _replay_split(
            run_dir, seed_pred["nmem"], nmem_ids, gen_num, alpha_bar_high, alpha_bar_low, t_high, t_low,
            pred_type, eff_g1, eff_g2, eff_mode, eff_norm, eff_score_mode, upstream_sd_ver, args.patch_size,
        )

        mn = mem_rep["norm"].mean(dim=1).numpy()
        nn = nmem_rep["norm"].mean(dim=1).numpy()
        mc = mem_rep["cosine"].mean(dim=1).numpy()
        nc = nmem_rep["cosine"].mean(dim=1).numpy()

        comb_stats = summarize_binary_scores(eff_g1 * mc + eff_g2 * mn, eff_g1 * nc + eff_g2 * nn)
        norm_stats = summarize_binary_scores(mn, nn)
        cos_stats = summarize_binary_scores(mc, nc)
        patch_stats = summarize_binary_scores(mem_rep["patch_max_cosine"], nmem_rep["patch_max_cosine"])
        cross_t_stats = summarize_binary_scores(
            mem_rep["cross_t_guidance_cosine"], nmem_rep["cross_t_guidance_cosine"]
        )

        # Cross-check against online saved scalar .pt tensors when score/norm/mode match
        online_diff: Optional[Dict[str, Any]] = None
        if matches_online_cfg and str(seed) in manifest.get("seed_files", {}):
            sf = manifest["seed_files"][str(seed)]
            on_mn = torch.load(run_dir / sf["mem_norm"], map_location="cpu", weights_only=True).float()
            on_nn = torch.load(run_dir / sf["nmem_norm"], map_location="cpu", weights_only=True).float()
            on_mc = torch.load(run_dir / sf["mem_cosine"], map_location="cpu", weights_only=True).float()
            on_nc = torch.load(run_dir / sf["nmem_cosine"], map_location="cpu", weights_only=True).float()

            diff_mn = (mem_rep["norm"] - on_mn).abs()
            diff_nn = (nmem_rep["norm"] - on_nn).abs()
            diff_mc = (mem_rep["cosine"] - on_mc).abs()
            diff_nc = (nmem_rep["cosine"] - on_nc).abs()

            on_comb = summarize_binary_scores(
                eff_g1 * on_mc.mean(dim=1).numpy() + eff_g2 * on_mn.mean(dim=1).numpy(),
                eff_g1 * on_nc.mean(dim=1).numpy() + eff_g2 * on_nn.mean(dim=1).numpy(),
            )
            online_diff = {
                "max_abs_diff_mem_norm": float(diff_mn.max().item()),
                "max_abs_diff_nmem_norm": float(diff_nn.max().item()),
                "max_abs_diff_mem_cosine": float(diff_mc.max().item()),
                "max_abs_diff_nmem_cosine": float(diff_nc.max().item()),
                "max_abs_diff_overall": float(max(diff_mn.max().item(), diff_nn.max().item(), diff_mc.max().item(), diff_nc.max().item())),
                "auc_abs_diff": float(abs(comb_stats["auc"] - on_comb["auc"])),
                "strict_tpr1_match": comb_stats["tpr_1fpr"] == on_comb["tpr_1fpr"],
                "upstream_tpr1_match": comb_stats["upstream_tpr_1fpr"] == on_comb["upstream_tpr_1fpr"],
            }

        results.append({
            "seed": seed,
            "combined": comb_stats,
            "norm_only": norm_stats,
            "cosine_only": cos_stats,
            "online_parity_check": online_diff,
            "downstream_cache_demos": {
                "local_patch_max_cosine": {
                    "patch_size": args.patch_size,
                    "auc": patch_stats["auc"],
                    "mem_mean": patch_stats["mem_mean"],
                    "nmem_mean": patch_stats["nmem_mean"],
                },
                "cross_timestep_guidance_cosine": {
                    "auc": cross_t_stats["auc"],
                    "mem_mean": cross_t_stats["mem_mean"],
                    "nmem_mean": cross_t_stats["nmem_mean"],
                },
            },
        })

        diff_msg = (
            f" | online_max_diff={online_diff['max_abs_diff_overall']:.3e}, auc_diff={online_diff['auc_abs_diff']:.3e}"
            if online_diff
            else ""
        )
        print(
            f"[replay seed={seed}] AUC={comb_stats['auc']:.6f} | "
            f"Strict TPR@1%={comb_stats['tpr_1fpr']:.6f} | Upstream TPR@1%={comb_stats['upstream_tpr_1fpr']:.6f} | "
            f"PatchMaxCos AUC={patch_stats['auc']:.4f} | CrossT-Cos AUC={cross_t_stats['auc']:.4f}{diff_msg}",
            flush=True,
        )

    replay_params = {
        "seeds": selected_seeds,
        "gamma_1": eff_g1,
        "gamma_2": eff_g2,
        "score_mode": eff_score_mode,
        "normalization": eff_norm,
        "mode": eff_mode,
        "patch_size": args.patch_size,
        "metric_rule_version": METRIC_RULE_VERSION,
    }
    payload = {
        "git": get_git_provenance(),
        "device": "cpu_offline_no_model",
        "source_run": str(run_dir.resolve()),
        "model": manifest["model"],
        "gen_num": gen_num,
        "replay_params": replay_params,
        "cache_total_bytes": preds.get("total_cache_bytes"),
        "results": results,
    }

    if args.out_json is not None:
        out_path = args.out_json
    else:
        sig = canonical_hash({"replay": replay_params, "source": str(run_dir.resolve())}, length=10)
        out_dir = allocate_unique_dir(run_dir / "evaluations", f"replay_{sig}")
        out_path = out_dir / "replay.json"

    atomic_write_json(out_path, payload)
    print(f"[DONE] Wrote offline CPU replay report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
