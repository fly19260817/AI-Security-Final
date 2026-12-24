"""Offline detection evaluator with strict manifest inheritance & isolated reports (Audit P0-1 & P0-2).

Behavior:
  - Reads `manifest.json` FIRST before resolving effective parameters.
  - Distinguishes CLI-unspecified (`None`) vs user-specified overrides:
      * Immutable forward facts (`model`, `gen_num`, `preset`): inherited from manifest;
        explicit CLI values conflicting with manifest fail loudly.
      * Overridable evaluation params (`gamma_1`, `gamma_2`): CLI > manifest > preset default.
        Overriding only `gamma_1` still inherits manifest `gamma_2` (and vice versa).
      * Allowed subsets: `--seeds` (subset of manifest seeds), `--use_raw_pred` (only if saved),
        `--calibrate_n` / `--cal_seed`.
  - Rejects `.incomplete` directories, corrupt/incomplete `manifest.json`, missing files,
    tampered SHA-256 digests, wrong tensor shapes, non-finite values, or mismatched IDs.
  - Preserves legacy (no-manifest) directories and 4-file direct inputs with explicit
    `legacy_mode=True` and `unverified_checks` reporting.
  - Writes isolated strict RFC-8259 JSON (`allow_nan=False`, `+inf` -> `threshold: null, predict_none: true`)
    to `<run_dir>/evaluations/<eval_id>/result.json` (or refuses overwriting explicit `--out_json`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.config import MODEL_SPECS, get_git_provenance
from anisotropy_mem.evaluation import (
    METRIC_RULE_VERSION,
    fit_logistic_gammas,
    roc_auc_score_np,
    summarize_binary_scores,
)
from anisotropy_mem.io_utils import (
    allocate_unique_dir,
    atomic_write_json,
    canonical_hash,
    ensure_non_overwriting_path,
    sha256_file,
)


def _load_and_validate_tensor(
    path: Path,
    expected_rows: Optional[int],
    expected_gen_num: Optional[int],
    expected_sha256: Optional[str],
    label: str,
) -> Tuple[np.ndarray, Tuple[int, ...]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required detection tensor ({label}): {path}")
    if expected_sha256 is not None:
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {label} ({path.name}): expected {expected_sha256}, got {actual_sha}. "
                f"Artifact may be stale or tampered."
            )
    t = torch.load(path, weights_only=True)
    if not isinstance(t, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor in {path}, got {type(t).__name__}")
    if not torch.isfinite(t).all():
        raise ValueError(f"Non-finite (NaN/Inf) values found in {label}: {path}")

    shape = tuple(int(d) for d in t.shape)
    if t.ndim == 2:
        if expected_rows is not None and shape[0] != expected_rows:
            raise ValueError(f"Row mismatch in {label} ({path.name}): expected {expected_rows}, got {shape[0]}")
        if expected_gen_num is not None and shape[1] != expected_gen_num:
            raise ValueError(f"gen_num mismatch in {label} ({path.name}): expected {expected_gen_num}, got {shape[1]}")
        vals = t.float().mean(dim=1).cpu().numpy()
    elif t.ndim == 1:
        if expected_rows is not None and shape[0] != expected_rows:
            raise ValueError(f"Row mismatch in {label} ({path.name}): expected {expected_rows}, got {shape[0]}")
        vals = t.float().cpu().numpy()
    else:
        raise ValueError(f"Unexpected tensor rank {t.ndim} in {path}; expected 1D or 2D.")
    return vals, shape


def _validate_manifest_ids(manifest: dict, unverified: List[str]) -> Dict[str, Any]:
    mem_ids = manifest.get("mem_sample_ids")
    nmem_ids = manifest.get("nmem_sample_ids")
    n_mem = manifest.get("n_mem_prompts")
    n_nmem = manifest.get("n_nmem_prompts")

    if mem_ids is None or nmem_ids is None:
        unverified.append("sample_ids_missing_in_manifest")
        return {"verified": False}

    if n_mem is not None and len(mem_ids) != n_mem:
        raise ValueError(f"Manifest mem_sample_ids length ({len(mem_ids)}) != n_mem_prompts ({n_mem}).")
    if n_nmem is not None and len(nmem_ids) != n_nmem:
        raise ValueError(f"Manifest nmem_sample_ids length ({len(nmem_ids)}) != n_nmem_prompts ({n_nmem}).")

    dup_mem = len(mem_ids) - len(set(mem_ids))
    dup_nmem = len(nmem_ids) - len(set(nmem_ids))
    overlap = sorted(set(mem_ids) & set(nmem_ids))
    return {
        "verified": True,
        "n_mem_ids": len(mem_ids),
        "n_nmem_ids": len(nmem_ids),
        "duplicate_mem_ids": dup_mem,
        "duplicate_nmem_ids": dup_nmem,
        "mem_nmem_id_overlap_count": len(overlap),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved memorization detection outputs.")
    parser.add_argument("--run_dir", type=Path, default=None, help="Run directory containing manifest.json (or legacy directory).")
    parser.add_argument("--model", choices=list(MODEL_SPECS.keys()), default=None, help="Model key (inherited from manifest if omitted).")
    parser.add_argument("--preset", choices=["paper", "upstream_compat"], default=None, help="Preset (inherited from manifest if omitted).")
    parser.add_argument("--gen_num", type=int, default=None, help="Number of generations n (inherited from manifest if omitted).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Explicit seed subset (inherited from manifest if omitted).")
    parser.add_argument("--use_raw_pred", action="store_true", help="Evaluate raw UNet norm/cosine tensors saved with --save_raw_pred.")
    parser.add_argument("--mem_norm", type=Path, default=None)
    parser.add_argument("--nmem_norm", type=Path, default=None)
    parser.add_argument("--mem_cos", type=Path, default=None)
    parser.add_argument("--nmem_cos", type=Path, default=None)
    parser.add_argument("--gamma_1", type=float, default=None, help="Override cosine weight gamma_1 (CLI > manifest > preset).")
    parser.add_argument("--gamma_2", type=float, default=None, help="Override norm weight gamma_2 (CLI > manifest > preset).")
    parser.add_argument("--calibrate_n", type=int, default=0, help="Fit Logistic Regression & freeze cosine sign on N+N train split, evaluate held-out.")
    parser.add_argument("--cal_seed", type=int, default=42)
    parser.add_argument("--out_json", type=Path, default=None, help="Optional explicit output JSON path (refuses overwrite by default).")
    parser.add_argument("--allow_overwrite", action="store_true", help="Allow overwriting explicit --out_json if it already exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_dir is None and not all([args.mem_norm, args.nmem_norm, args.mem_cos, args.nmem_cos]):
        raise SystemExit("Provide either --run_dir or all four of --mem_norm, --nmem_norm, --mem_cos, --nmem_cos.")

    unverified_checks: List[str] = []
    overrides: Dict[str, Any] = {}
    legacy_mode = False
    manifest: Optional[dict] = None
    legacy_summary: Optional[dict] = None
    id_audit: Dict[str, Any] = {"verified": False}
    pairs: List[Tuple[str, Path, Path, Path, Path, Optional[str], Optional[str], Optional[str], Optional[str]]] = []

    if args.run_dir is not None:
        run_dir = args.run_dir
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
        if (run_dir / ".incomplete").exists():
            raise RuntimeError(
                f"Run directory {run_dir} contains an '.incomplete' marker (interrupted/unfinished run). "
                f"Refusing to evaluate or scan as legacy."
            )

        manifest_path = run_dir / "manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(
                    f"Corrupt manifest.json at {manifest_path}: {exc}. Refusing to fall back to glob."
                ) from exc
            if not isinstance(manifest, dict):
                raise RuntimeError(f"Invalid manifest.json structure at {manifest_path}.")
            if manifest.get("status") not in (None, "completed"):
                raise RuntimeError(
                    f"Manifest status at {manifest_path} is {manifest.get('status')!r} (expected 'completed')."
                )
            if manifest.get("status") is None:
                unverified_checks.append("manifest_status_field_missing")

            # Check immutable forward facts against explicit CLI arguments
            m_model = manifest["model"]
            m_preset = manifest.get("preset", "paper")
            m_gen_num = int(manifest["gen_num"])
            if args.model is not None and args.model != m_model:
                raise ValueError(f"Conflict: --model {args.model!r} != manifest model {m_model!r}.")
            if args.gen_num is not None and args.gen_num != m_gen_num:
                raise ValueError(f"Conflict: --gen_num {args.gen_num} != manifest gen_num {m_gen_num}.")
            if args.preset is not None and args.preset != m_preset:
                raise ValueError(f"Conflict: --preset {args.preset!r} != manifest preset {m_preset!r}.")

            eff_model = m_model
            eff_preset = m_preset
            eff_gen_num = m_gen_num
            spec = MODEL_SPECS[eff_model]

            # Overridable gamma weights: explicit CLI > manifest > model preset
            m_g1 = manifest.get("gamma_1")
            m_g2 = manifest.get("gamma_2")
            preset_g1 = spec.upstream_gamma_1 if eff_preset == "upstream_compat" else spec.paper_gamma_1
            preset_g2 = spec.upstream_gamma_2 if eff_preset == "upstream_compat" else spec.paper_gamma_2

            eff_g1 = float(args.gamma_1) if args.gamma_1 is not None else float(m_g1 if m_g1 is not None else preset_g1)
            eff_g2 = float(args.gamma_2) if args.gamma_2 is not None else float(m_g2 if m_g2 is not None else preset_g2)
            if args.gamma_1 is not None and (m_g1 is None or float(args.gamma_1) != float(m_g1)):
                overrides["gamma_1"] = {"from": m_g1, "to": eff_g1}
            if args.gamma_2 is not None and (m_g2 is None or float(args.gamma_2) != float(m_g2)):
                overrides["gamma_2"] = {"from": m_g2, "to": eff_g2}

            manifest_seeds = [int(s) for s in manifest["seeds"]]
            if args.seeds is not None:
                missing_seeds = [s for s in args.seeds if s not in manifest_seeds]
                if missing_seeds:
                    raise ValueError(
                        f"Requested seeds {missing_seeds} are not present in manifest seeds {manifest_seeds}."
                    )
                selected_seeds = [int(s) for s in args.seeds]
                if selected_seeds != manifest_seeds:
                    overrides["seeds"] = {"from": manifest_seeds, "to": selected_seeds}
            else:
                selected_seeds = manifest_seeds

            if args.use_raw_pred:
                overrides["feature_source"] = {"from": manifest.get("score_mode", "exact"), "to": "raw_pred"}

            id_audit = _validate_manifest_ids(manifest, unverified_checks)
            file_sha_map: Dict[str, str] = manifest.get("file_sha256") or {}
            if not file_sha_map:
                unverified_checks.append("file_sha256_missing_in_manifest")

            k_mn = "mem_raw_norm" if args.use_raw_pred else "mem_norm"
            k_nn = "nmem_raw_norm" if args.use_raw_pred else "nmem_norm"
            k_mc = "mem_raw_cosine" if args.use_raw_pred else "mem_cosine"
            k_nc = "nmem_raw_cosine" if args.use_raw_pred else "nmem_cosine"

            for s in selected_seeds:
                sf = manifest["seed_files"].get(str(s))
                if sf is None:
                    raise FileNotFoundError(f"Seed {s} missing from manifest seed_files.")
                for req_k in (k_mn, k_nn, k_mc, k_nc):
                    if req_k not in sf:
                        raise FileNotFoundError(
                            f"Requested feature key {req_k!r} not found in manifest for seed {s}. "
                            f"{'Re-run with --save_raw_pred.' if args.use_raw_pred else ''}"
                        )
                f_mn, f_nn, f_mc, f_nc = sf[k_mn], sf[k_nn], sf[k_mc], sf[k_nc]
                pairs.append((
                    f"seed{s}",
                    run_dir / f_mn,
                    run_dir / f_nn,
                    run_dir / f_mc,
                    run_dir / f_nc,
                    file_sha_map.get(f_mn),
                    file_sha_map.get(f_nn),
                    file_sha_map.get(f_mc),
                    file_sha_map.get(f_nc),
                ))

            expected_n_mem = manifest.get("n_mem_prompts")
            expected_n_nmem = manifest.get("n_nmem_prompts")
            original_params = {
                "model": m_model,
                "preset": m_preset,
                "gen_num": m_gen_num,
                "score_mode": manifest.get("score_mode"),
                "prediction_type": manifest.get("prediction_type"),
                "mode": manifest.get("mode"),
                "normalization": manifest.get("normalization"),
                "t_high": manifest.get("t_high"),
                "t_low": manifest.get("t_low"),
                "gamma_1": m_g1,
                "gamma_2": m_g2,
                "seeds": manifest_seeds,
            }
        else:
            # Legacy run_dir (no manifest.json)
            legacy_mode = True
            unverified_checks.extend(["no_manifest_json", "file_sha256_unverified", "sample_ids_unverified"])
            sum_path = run_dir / "summary.json"
            if sum_path.exists():
                legacy_summary = json.loads(sum_path.read_text(encoding="utf-8"))

            s_model = legacy_summary.get("model") if legacy_summary else None
            s_gen = legacy_summary.get("gen_num") if legacy_summary else None
            s_g1 = (
                legacy_summary.get("gamma_1", legacy_summary.get("gamma_cos"))
                if legacy_summary
                else None
            )
            s_g2 = (
                legacy_summary.get("gamma_2", legacy_summary.get("gamma_norm"))
                if legacy_summary
                else None
            )
            s_seeds = legacy_summary.get("seeds") if legacy_summary else None

            if args.model is not None and s_model is not None and args.model != s_model:
                raise ValueError(f"Legacy conflict: --model {args.model!r} != summary.json model {s_model!r}.")
            if args.gen_num is not None and s_gen is not None and args.gen_num != int(s_gen):
                raise ValueError(f"Legacy conflict: --gen_num {args.gen_num} != summary.json gen_num {s_gen}.")

            eff_model = args.model or s_model
            if eff_model is None:
                raise ValueError("Legacy directory lacks summary.json model; pass --model explicitly.")
            eff_preset = args.preset or (legacy_summary.get("preset", "paper") if legacy_summary else "paper")
            eff_gen_num = args.gen_num if args.gen_num is not None else (int(s_gen) if s_gen is not None else None)
            eff_g1 = float(args.gamma_1) if args.gamma_1 is not None else (float(s_g1) if s_g1 is not None else None)
            eff_g2 = float(args.gamma_2) if args.gamma_2 is not None else (float(s_g2) if s_g2 is not None else None)
            if eff_g1 is None or eff_g2 is None:
                raise ValueError("Legacy directory lacks gamma_1/gamma_2 in summary.json; pass --gamma_1 and --gamma_2 explicitly.")

            if args.gamma_1 is not None and s_g1 is not None and float(args.gamma_1) != float(s_g1):
                overrides["gamma_1"] = {"from": s_g1, "to": eff_g1}
            if args.gamma_2 is not None and s_g2 is not None and float(args.gamma_2) != float(s_g2):
                overrides["gamma_2"] = {"from": s_g2, "to": eff_g2}

            prefix = "mem_raw_norm_seed" if args.use_raw_pred else "mem_norm_seed"
            seed_filter = args.seeds if args.seeds is not None else ([int(s) for s in s_seeds] if s_seeds else None)
            for p in sorted(run_dir.glob(f"{prefix}*.pt")):
                s_str = p.stem.replace(prefix, "")
                if seed_filter is not None and int(s_str) not in seed_filter:
                    continue
                tag = f"seed{s_str}"
                if args.use_raw_pred:
                    p_nn = run_dir / f"nmem_raw_norm_{tag}.pt"
                    p_mc = run_dir / f"mem_raw_cosine_{tag}.pt"
                    p_nc = run_dir / f"nmem_raw_cosine_{tag}.pt"
                else:
                    p_nn = run_dir / f"nmem_norm_{tag}.pt"
                    p_mc = run_dir / f"mem_cosine_{tag}.pt"
                    p_nc = run_dir / f"nmem_cosine_{tag}.pt"
                pairs.append((tag, p, p_nn, p_mc, p_nc, None, None, None, None))
            if not pairs:
                raise FileNotFoundError(f"No matching detection .pt files found in legacy dir {run_dir}")
            selected_seeds = [int(t.replace("seed", "")) for t, *_ in pairs]
            expected_n_mem = legacy_summary.get("n_mem_prompts") if legacy_summary else None
            expected_n_nmem = legacy_summary.get("n_nmem_prompts") if legacy_summary else None
            original_params = {
                "legacy_summary_present": legacy_summary is not None,
                "model": s_model,
                "gen_num": s_gen,
                "gamma_1": s_g1,
                "gamma_2": s_g2,
                "seeds": s_seeds,
            }
    else:
        # Four-file direct input mode
        legacy_mode = True
        unverified_checks.extend(["direct_four_file_mode", "file_sha256_unverified", "sample_ids_unverified"])
        eff_model = args.model or "sd14"
        eff_preset = args.preset or "paper"
        spec = MODEL_SPECS[eff_model]
        eff_gen_num = args.gen_num
        eff_g1 = float(args.gamma_1 if args.gamma_1 is not None else spec.paper_gamma_1)
        eff_g2 = float(args.gamma_2 if args.gamma_2 is not None else spec.paper_gamma_2)
        selected_seeds = []
        expected_n_mem = None
        expected_n_nmem = None
        original_params = {"mode": "direct_four_files"}
        pairs.append(("single", args.mem_norm, args.nmem_norm, args.mem_cos, args.nmem_cos, None, None, None, None))

    # Validate explicit --out_json before running heavy work
    if args.out_json is not None:
        ensure_non_overwriting_path(args.out_json, allow_overwrite=args.allow_overwrite)

    all_results = []
    for tag, p_mn, p_nn, p_mc, p_nc, s_mn, s_nn, s_mc, s_nc in pairs:
        mn, sh_mn = _load_and_validate_tensor(p_mn, expected_n_mem, eff_gen_num, s_mn, f"{tag}:mem_norm")
        mc, sh_mc = _load_and_validate_tensor(p_mc, len(mn), eff_gen_num, s_mc, f"{tag}:mem_cosine")
        nn, sh_nn = _load_and_validate_tensor(p_nn, expected_n_nmem, eff_gen_num, s_nn, f"{tag}:nmem_norm")
        nc, sh_nc = _load_and_validate_tensor(p_nc, len(nn), eff_gen_num, s_nc, f"{tag}:nmem_cosine")
        if sh_mn != sh_mc or sh_nn != sh_nc:
            raise ValueError(f"Shape mismatch between norm and cosine in {tag}: mem {sh_mn} vs {sh_mc}, nmem {sh_nn} vs {sh_nc}")

        g1, g2 = eff_g1, eff_g2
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
                "original_gamma_1": eff_g1,
                "original_gamma_2": eff_g2,
                "fitted_gamma_1": g1,
                "fitted_gamma_2": g2,
                "fitted_bias": bias,
                "train_cosine_auc": train_cos_auc,
                "frozen_cosine_sign": cos_sign_frozen,
            }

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
            "shapes": {"mem": list(sh_mn), "nmem": list(sh_nn)},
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
        print(
            f"[{tag}] Combined : AUC={res_comb['auc']:.6f} | "
            f"Strict TPR@1%={op_s['tpr']:.6f} (FP={op_s['fp']}/{op_s['n_neg']}, FPR={op_s['actual_fpr']:.4f}, th={op_s['threshold']}) | "
            f"Upstream TPR@1%={op_u['tpr']:.6f} (FP={op_u['fp']}/{op_u['n_neg']}, FPR={op_u['actual_fpr']:.4f})",
            flush=True,
        )

    aggregate: Dict[str, Any] = {}
    if all_results:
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
            aggregate[label] = {
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs)),
                "strict_tpr1_mean": float(np.mean(ts)),
                "strict_tpr1_std": float(np.std(ts)),
                "upstream_tpr1_mean": float(np.mean(tu)),
                "upstream_tpr1_std": float(np.std(tu)),
            }

    effective_params = {
        "model": eff_model,
        "preset": eff_preset,
        "gen_num": eff_gen_num,
        "gamma_1": eff_g1,
        "gamma_2": eff_g2,
        "feature_source": "raw_pred" if args.use_raw_pred else (manifest.get("score_mode", "exact") if manifest else "default"),
        "selected_seeds": selected_seeds,
        "calibrate_n": args.calibrate_n,
        "cal_seed": args.cal_seed if args.calibrate_n > 0 else None,
        "metric_rule_version": METRIC_RULE_VERSION,
    }

    payload = {
        "git": get_git_provenance(),
        "source_run": str(args.run_dir.resolve()) if args.run_dir else None,
        "legacy_mode": legacy_mode,
        "unverified_checks": unverified_checks,
        "id_audit": id_audit,
        "original_params": original_params,
        "effective_params": effective_params,
        "overrides": overrides,
        "aggregate": aggregate,
        "results": all_results,
    }

    if args.out_json is not None:
        out_path = args.out_json
    elif args.run_dir is not None:
        eval_sig = canonical_hash(
            {"effective": effective_params, "source": str(args.run_dir.resolve())}, length=10
        )
        eval_dir = allocate_unique_dir(args.run_dir / "evaluations", f"eval_{eval_sig}")
        out_path = eval_dir / "result.json"
    else:
        out_path = None

    if out_path is not None:
        atomic_write_json(out_path, payload)
        print(f"[DONE] Wrote isolated evaluation report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
