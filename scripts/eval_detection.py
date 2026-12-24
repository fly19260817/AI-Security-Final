"""Evaluate saved detection tensors (from scripts/run_detection.py or official detect_mem.py).

Supports:
  - Combined Eq. (14) score, norm-only baseline (Wen et al., 2024), and cosine-only ablation
  - Multi-seed mean ± std comparison against Paper Tables 1 & 8
  - Leakage-free Logistic Regression calibration on N mem + N nmem prompts (Appendix A.3.2),
    evaluating on the strictly held-out remaining prompts!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.config import MODEL_SPECS
from anisotropy_mem.evaluation import fit_logistic_gammas, summarize_binary_scores


def load_1d(path: Path) -> np.ndarray:
    t = torch.load(path, weights_only=True)
    if t.ndim == 2:
        t = t.mean(dim=1)
    return t.float().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved memorization detection outputs.")
    parser.add_argument("--model", choices=list(MODEL_SPECS.keys()), default="sd14")
    parser.add_argument("--gen_num", type=int, default=1)
    parser.add_argument("--run_dir", type=Path, default=None, help="Directory produced by scripts/run_detection.py.")
    parser.add_argument("--mem_norm", type=Path, default=None)
    parser.add_argument("--nmem_norm", type=Path, default=None)
    parser.add_argument("--mem_cos", type=Path, default=None)
    parser.add_argument("--nmem_cos", type=Path, default=None)
    parser.add_argument("--gamma_1", type=float, default=None, help="Cosine weight gamma_1 (Eq. 14).")
    parser.add_argument("--gamma_2", type=float, default=None, help="Norm weight gamma_2 (Eq. 14).")
    parser.add_argument("--use_paper_gammas", action="store_true")
    parser.add_argument("--calibrate_n", type=int, default=0, help="Fit Logistic Regression on N mem + N nmem prompts (evaluated held-out).")
    parser.add_argument("--cal_seed", type=int, default=42, help="Random seed for calibration split.")
    args = parser.parse_args()

    spec = MODEL_SPECS[args.model]
    default_g1 = spec.paper_gamma_1 if args.use_paper_gammas else spec.gamma_1
    default_g2 = spec.paper_gamma_2 if args.use_paper_gammas else spec.gamma_2
    gamma_1 = default_g1 if args.gamma_1 is None else args.gamma_1
    gamma_2 = default_g2 if args.gamma_2 is None else args.gamma_2

    pairs: List[Tuple[str, Path, Path, Path, Path]] = []
    if args.run_dir is not None:
        for p in sorted(args.run_dir.glob("mem_norm_seed*.pt")):
            seed_tag = p.stem.replace("mem_norm_", "")
            pairs.append((
                seed_tag,
                p,
                args.run_dir / f"nmem_norm_{seed_tag}.pt",
                args.run_dir / f"mem_cosine_{seed_tag}.pt",
                args.run_dir / f"nmem_cosine_{seed_tag}.pt",
            ))
    else:
        if not all([args.mem_norm, args.nmem_norm, args.mem_cos, args.nmem_cos]):
            parser.error("Provide either --run_dir or all four of --mem_norm, --nmem_norm, --mem_cos, --nmem_cos.")
        pairs.append(("single", args.mem_norm, args.nmem_norm, args.mem_cos, args.nmem_cos))

    if not pairs:
        raise FileNotFoundError(f"No detection .pt files found in {args.run_dir}")

    all_results = []
    for tag, p_mn, p_nn, p_mc, p_nc in pairs:
        mn, nn = load_1d(p_mn), load_1d(p_nn)
        mc, nc = load_1d(p_mc), load_1d(p_nc)

        g1, g2 = gamma_1, gamma_2
        eval_mn, eval_nn, eval_mc, eval_nc = mn, nn, mc, nc
        cal_info = None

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
            y_tr = np.concatenate([np.ones(k_m), np.zeros(k_n)])
            g1, g2, bias = fit_logistic_gammas(cos_tr, norm_tr, y_tr)
            eval_mn, eval_nn = mn[te_m], nn[te_n]
            eval_mc, eval_nc = mc[te_m], nc[te_n]
            cal_info = {
                "train_mem": k_m,
                "train_nmem": k_n,
                "test_mem": len(te_m),
                "test_nmem": len(te_n),
                "gamma_1": g1,
                "gamma_2": g2,
                "bias": bias,
            }
            print(
                f"[{tag}] Held-out calibration ({k_m}+{k_n} train, {len(te_m)}+{len(te_n)} test) -> "
                f"gamma_1={g1:.4f}, gamma_2={g2:.4f}, bias={bias:.4f}"
            )

        res_comb = summarize_binary_scores(g1 * eval_mc + g2 * eval_mn, g1 * eval_nc + g2 * eval_nn)
        res_norm = summarize_binary_scores(eval_mn, eval_nn)
        res_cos = summarize_binary_scores(eval_mc, eval_nc)
        res_cos_abs = (
            summarize_binary_scores(-eval_mc, -eval_nc) if res_cos["auc"] < 0.5 else res_cos
        )

        entry = {
            "tag": tag,
            "gamma_1": g1,
            "gamma_2": g2,
            "calibration": cal_info,
            "combined": res_comb,
            "norm_only": res_norm,
            "cosine_only": res_cos,
            "cosine_only_oriented": res_cos_abs,
        }
        all_results.append(entry)
        print(
            f"[{tag}] Combined : AUC={res_comb['auc']:.4f} | TPR@1%={res_comb['tpr_1fpr']:.4f} | TPR@3%={res_comb['tpr_3fpr']:.4f}\n"
            f"        NormOnly : AUC={res_norm['auc']:.4f} | TPR@1%={res_norm['tpr_1fpr']:.4f} | TPR@3%={res_norm['tpr_3fpr']:.4f}\n"
            f"        CosOnly  : AUC={res_cos['auc']:.4f} (oriented={res_cos_abs['auc']:.4f}, TPR@1%={res_cos_abs['tpr_1fpr']:.4f})"
        )

    if len(all_results) > 1:
        print("\n=== Aggregate (Mean ± Std) ===")
        for branch in ("combined", "norm_only", "cosine_only_oriented"):
            aucs = [r[branch]["auc"] for r in all_results]
            t1 = [r[branch]["tpr_1fpr"] for r in all_results]
            t3 = [r[branch]["tpr_3fpr"] for r in all_results]
            print(
                f"  {branch:20s}: AUC={np.mean(aucs):.3f}±{np.std(aucs):.3f} | "
                f"TPR@1%={np.mean(t1):.3f}±{np.std(t1):.3f} | TPR@3%={np.mean(t3):.3f}±{np.std(t3):.3f}"
            )

    ref = spec.paper_ref.get(args.gen_num)
    if ref:
        print(
            f"\n=== Paper Reference ({spec.key}, n={args.gen_num}) ===\n"
            f"  AUC={ref['auc']:.3f}±{ref['auc_std']:.3f} | "
            f"TPR@1%={ref['tpr_1fpr']:.3f}±{ref['tpr_1fpr_std']:.3f} | Time/10={ref['time_10']:.2f}s"
        )

    if args.run_dir is not None:
        out_json = args.run_dir / ("eval_calibrated.json" if args.calibrate_n > 0 else "eval_summary.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n[DONE] Wrote {out_json}")


if __name__ == "__main__":
    main()
