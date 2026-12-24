"""Evaluate saved detection tensors with strict-FPR & upstream ROC operating points.

Fixes Audit P0-01, P1-01, P1-05:
  - Always reports BOTH `strict_le` (FPR <= target) and `upstream_argmin` (detect_eval.py)
    with exact `fp`, `n_neg`, `actual_fpr`, and `threshold`.
  - Respects `manifest.json` seed whitelist when present (never silently mixing stray seeds),
    and supports explicit `--seeds` filtering or legacy directory / direct file inputs.
  - Under `--calibrate_n > 0`, freezes BOTH `(gamma_1, gamma_2)` and cosine polarity sign
    strictly on the calibration training split before scoring the held-out test split (no test
    label peeking!). Any full-set flipped cosine metric is explicitly marked post-hoc diagnostic.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.config import MODEL_SPECS, get_git_provenance
from anisotropy_mem.evaluation import (
    fit_logistic_gammas,
    roc_auc_score_np,
    summarize_binary_scores,
)


def load_1d(path: Path) -> np.ndarray:
    t = torch.load(path, weights_only=True)
    if t.ndim == 2:
        t = t.mean(dim=1)
    return t.float().cpu().numpy()


def resolve_seed_pairs(
    run_dir: Optional[Path],
    seeds_filter: Optional[List[int]],
    mem_norm: Optional[Path],
    nmem_norm: Optional[Path],
    mem_cos: Optional[Path],
    nmem_cos: Optional[Path],
    use_raw_pred: bool = False,
) -> Tuple[List[Tuple[str, Path, Path, Path, Path]], Optional[dict]]:
    if run_dir is None:
        return [("single", mem_norm, nmem_norm, mem_cos, nmem_cos)], None

    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None

    pairs: List[Tuple[str, Path, Path, Path, Path]] = []
    if manifest is not None and "seed_files" in manifest:
        allowed_seeds = [str(s) for s in (seeds_filter if seeds_filter is not None else manifest["seeds"])]
        k_mn = "mem_raw_norm" if use_raw_pred else "mem_norm"
        k_nn = "nmem_raw_norm" if use_raw_pred else "nmem_norm"
        k_mc = "mem_raw_cosine" if use_raw_pred else "mem_cosine"
        k_nc = "nmem_raw_cosine" if use_raw_pred else "nmem_cosine"
        for s in allowed_seeds:
            sf = manifest["seed_files"].get(s)
            if sf is None:
                raise FileNotFoundError(f"Seed {s} not found in {manifest_path}")
            if k_mn not in sf:
                raise FileNotFoundError(f"{k_mn} not recorded in manifest for seed {s} (re-run with --save_raw_pred).")
            pairs.append((f"seed{s}", run_dir / sf[k_mn], run_dir / sf[k_nn], run_dir / sf[k_mc], run_dir / sf[k_nc]))
        return pairs, manifest

    # Fallback for legacy output directories without manifest.json
    prefix = "mem_raw_norm_seed" if use_raw_pred else "mem_norm_seed"
    for p in sorted(run_dir.glob(f"{prefix}*.pt")):
        seed_str = p.stem.replace(prefix, "")
        if seeds_filter is not None and int(seed_str) not in seeds_filter:
            continue
        seed_tag = f"seed{seed_str}"
        if use_raw_pred:
            pairs.append((
                seed_tag,
                p,
                run_dir / f"nmem_raw_norm_{seed_tag}.pt",
                run_dir / f"mem_raw_cosine_{seed_tag}.pt",
                run_dir / f"nmem_raw_cosine_{seed_tag}.pt",
            ))
        else:
            pairs.append((
                seed_tag,
                p,
                run_dir / f"nmem_norm_{seed_tag}.pt",
                run_dir / f"mem_cosine_{seed_tag}.pt",
                run_dir / f"nmem_cosine_{seed_tag}.pt",
            ))
    return pairs, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved memorization detection outputs.")
    parser.add_argument("--model", choices=list(MODEL_SPECS.keys()), default="sd14")
    parser.add_argument("--preset", choices=["paper", "upstream_compat"], default="paper")
    parser.add_argument("--gen_num", type=int, default=1)
    parser.add_argument("--run_dir", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Optional explicit seed whitelist.")
    parser.add_argument("--use_raw_pred", action="store_true", help="Evaluate raw UNet tensors saved with --save_raw_pred.")
    parser.add_argument("--mem_norm", type=Path, default=None)
    parser.add_argument("--nmem_norm", type=Path, default=None)
    parser.add_argument("--mem_cos", type=Path, default=None)
    parser.add_argument("--nmem_cos", type=Path, default=None)
    parser.add_argument("--gamma_1", type=float, default=None, help="Cosine weight gamma_1 (Eq. 14).")
    parser.add_argument("--gamma_2", type=float, default=None, help="Norm weight gamma_2 (Eq. 14).")
    parser.add_argument("--calibrate_n", type=int, default=0, help="Fit Logistic Regression & cosine sign on N mem + N nmem train split, evaluate held-out.")
    parser.add_argument("--cal_seed", type=int, default=42)
    parser.add_argument("--out_json", type=Path, default=None, help="Optional explicit output JSON path.")
    args = parser.parse_args()

    if args.run_dir is None and not all([args.mem_norm, args.nmem_norm, args.mem_cos, args.nmem_cos]):
        parser.error("Provide either --run_dir or all four of --mem_norm, --nmem_norm, --mem_cos, --nmem_cos.")

    spec = MODEL_SPECS[args.model]
    default_g1 = spec.upstream_gamma_1 if args.preset == "upstream_compat" else spec.paper_gamma_1
    default_g2 = spec.upstream_gamma_2 if args.preset == "upstream_compat" else spec.paper_gamma_2
    gamma_1 = default_g1 if args.gamma_1 is None else args.gamma_1
    gamma_2 = default_g2 if args.gamma_2 is None else args.gamma_2

    pairs, manifest = resolve_seed_pairs(
        args.run_dir, args.seeds, args.mem_norm, args.nmem_norm, args.mem_cos, args.nmem_cos, args.use_raw_pred
    )
    if not pairs:
        raise FileNotFoundError(f"No matching detection .pt files found in {args.run_dir}")

    all_results = []
    for tag, p_mn, p_nn, p_mc, p_nc in pairs:
        mn, nn = load_1d(p_mn), load_1d(p_nn)
        mc, nc = load_1d(p_mc), load_1d(p_nc)

        g1, g2 = gamma_1, gamma_2
        eval_mn, eval_nn, eval_mc, eval_nc = mn, nn, mc, nc
        cal_info = None
        cos_sign_frozen: Optional[int] = None

        if args.calibrate_n > 0:
            rng = np.random.default_rng(args.cal_seed)
            k_m = min(args.calibrate_n, len(mn) - 1)
            k_n = min(args.calibrate_n, len(nn) - 1)
            idx_m = rng.permutation(len(mn))
            idx_n = rng.permutation(len(nn))
            tr_m, te_m = idx_m[:k_m], idx_m[k_m:]
            tr_n, te_n = idx_n[:k_n], idx_n[k_n:]

            cos_tr = np.concatenate([mc[tr_m], nc[tr_n]])
            norm_tr = np.concatenate([mn[tr_m], nn[tr_n]])
            y_tr = np.concatenate([np.ones(k_m, dtype=np.int64), np.zeros(k_n, dtype=np.int64)])

            g1, g2, bias = fit_logistic_gammas(cos_tr, norm_tr, y_tr)
            # Freeze cosine sign strictly on calibration training split (Audit P1-01)
            train_cos_auc = roc_auc_score_np(y_tr, cos_tr)
            cos_sign_frozen = -1 if train_cos_auc < 0.5 else 1

            eval_mn, eval_nn = mn[te_m], nn[te_n]
            eval_mc, eval_nc = mc[te_m], nc[te_n]
            cal_info = {
                "cal_seed": args.cal_seed,
                "train_mem": k_m,
                "train_nmem": k_n,
                "test_mem": len(te_m),
                "test_nmem": len(te_n),
                "gamma_1": g1,
                "gamma_2": g2,
                "bias": bias,
                "train_cosine_auc": train_cos_auc,
                "frozen_cosine_sign": cos_sign_frozen,
            }
            print(
                f"[{tag}] Held-out calibration ({k_m}+{k_n} train -> {len(te_m)}+{len(te_n)} test): "
                f"gamma_1={g1:.4f}, gamma_2={g2:.4f}, bias={bias:.4f}, frozen_cos_sign={cos_sign_frozen:+d}"
            )

        res_comb = summarize_binary_scores(g1 * eval_mc + g2 * eval_mn, g1 * eval_nc + g2 * eval_nn)
        res_norm = summarize_binary_scores(eval_mn, eval_nn)
        res_cos_raw = summarize_binary_scores(eval_mc, eval_nc)
        res_cos_cal = (
            summarize_binary_scores(cos_sign_frozen * eval_mc, cos_sign_frozen * eval_nc)
            if cos_sign_frozen is not None
            else None
        )
        posthoc_flipped_auc = max(float(res_cos_raw["auc"]), 1.0 - float(res_cos_raw["auc"]))

        entry = {
            "tag": tag,
            "gamma_1": g1,
            "gamma_2": g2,
            "calibration": cal_info,
            "combined": res_comb,
            "norm_only": res_norm,
            "cosine_only_raw": res_cos_raw,
            "cosine_only_cal_oriented": res_cos_cal,
            "posthoc_diagnostic_flipped_cos_auc": posthoc_flipped_auc,
        }
        all_results.append(entry)

        op_s = res_comb["operating_points"]["strict_le"]["1%"]
        op_u = res_comb["operating_points"]["upstream_argmin"]["1%"]
        op_ns = res_norm["operating_points"]["strict_le"]["1%"]
        print(
            f"[{tag}] Combined : AUC={res_comb['auc']:.5f} | "
            f"Strict TPR@1%={op_s['tpr']:.5f} (FP={op_s['fp']}/{op_s['n_neg']}, FPR={op_s['actual_fpr']:.4f}, th={op_s['threshold']:.4f}) | "
            f"Upstream TPR@1%={op_u['tpr']:.5f} (FP={op_u['fp']}/{op_u['n_neg']}, FPR={op_u['actual_fpr']:.4f})\n"
            f"        NormOnly : AUC={res_norm['auc']:.5f} | "
            f"Strict TPR@1%={op_ns['tpr']:.5f} (FP={op_ns['fp']}/{op_ns['n_neg']})\n"
            f"        CosRaw   : AUC={res_cos_raw['auc']:.5f} (post-hoc diagnostic flipped AUC={posthoc_flipped_auc:.5f})"
            + (
                f" | CalFrozenCos({cos_sign_frozen:+d}): AUC={res_cos_cal['auc']:.5f}, Strict TPR@1%={res_cos_cal['tpr_1fpr']:.5f}"
                if res_cos_cal is not None
                else ""
            )
        )

    if len(all_results) > 1:
        print("\n=== Aggregate (Mean ± Std) ===")
        for label, branch in (
            ("combined", "combined"),
            ("norm_only", "norm_only"),
            ("cosine_only_raw", "cosine_only_raw"),
            ("cosine_only_cal", "cosine_only_cal_oriented"),
        ):
            if all_results[0][branch] is None:
                continue
            aucs = [r[branch]["auc"] for r in all_results]
            ts = [r[branch]["tpr_1fpr"] for r in all_results]
            tu = [r[branch]["upstream_tpr_1fpr"] for r in all_results]
            print(
                f"  {label:18s}: AUC={np.mean(aucs):.5f}±{np.std(aucs):.5f} | "
                f"Strict TPR@1%={np.mean(ts):.5f}±{np.std(ts):.5f} | "
                f"Upstream TPR@1%={np.mean(tu):.5f}±{np.std(tu):.5f}"
            )

    payload = {
        "git": get_git_provenance(),
        "model": spec.key,
        "preset": args.preset,
        "run_dir": str(args.run_dir) if args.run_dir else None,
        "manifest_used": manifest is not None,
        "gamma_1_default": gamma_1,
        "gamma_2_default": gamma_2,
        "calibrate_n": args.calibrate_n,
        "results": all_results,
    }
    if args.out_json is not None:
        out_path = args.out_json
    elif args.run_dir is not None:
        fname = "eval_calibrated.json" if args.calibrate_n > 0 else f"eval_summary_g1_{gamma_1:g}_g2_{gamma_2:g}.json"
        out_path = args.run_dir / fname
    else:
        out_path = None

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[DONE] Wrote {out_path}")


if __name__ == "__main__":
    main()
