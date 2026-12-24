"""Evaluate mitigation outputs with strict paired (sample_id, seed, generation_index) comparison (Audit P0-2 & P0-3).

Every evaluation writes an isolated strict JSON report under
`<run_dir>/evaluations/<eval_id>/eval_mitigation.json` keyed by GT manifest/dir,
SSCD checkpoint & preprocessing style, and CLIP/Aesthetic paths.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.config import EVAL_PATHS, get_git_provenance, make_prompt_id, resolve_sscd_path
from anisotropy_mem.image_eval import (
    build_sscd_transform,
    evaluate_clip_and_aesthetic,
    evaluate_sscd_paired_direct,
    evaluate_sscd_similarity,
    load_clip_and_aesthetic,
    load_sscd_model,
)
from anisotropy_mem.io_utils import (
    allocate_unique_dir,
    atomic_write_json,
    canonical_hash,
    ensure_non_overwriting_path,
    sha256_file,
)
from anisotropy_mem.mitigation_eval import evaluate_mitigation_records


def load_gt_manifest(path: Optional[Path]) -> Dict[str, List[Path]]:
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    mapping: Dict[str, List[Path]] = {}
    base = path.parent
    for k, v in raw.items():
        items = [v] if isinstance(v, str) else list(v)
        resolved = [Path(p) if Path(p).is_absolute() else (base / p) for p in items]
        mapping[k] = resolved
        mapping[make_prompt_id(k)] = resolved
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict paired mitigation evaluator (SSCD, CLIP, Aesthetic v2).")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, default=None, help="Directory with GT training images named {sample_id}.png/.jpg.")
    parser.add_argument("--gt_manifest", type=Path, default=None, help="JSON mapping sample_id or prompt -> GT image path(s).")
    parser.add_argument("--allow_index_gt_match", action="store_true", help="Opt-in fallback to legacy {idx:04d}.png matching.")
    parser.add_argument("--clip_dir", type=Path, default=EVAL_PATHS["clip_l14"])
    parser.add_argument("--sscd_path", type=Path, default=None)
    parser.add_argument("--sscd_style", choices=["membench", "center224"], default="membench")
    parser.add_argument("--aesthetic_path", type=Path, default=EVAL_PATHS["aesthetic_head"])
    parser.add_argument("--out_json", type=Path, default=None)
    parser.add_argument("--allow_overwrite", action="store_true")
    args = parser.parse_args()

    meta_dir = args.metadata.parent
    if (meta_dir / ".incomplete").exists():
        raise RuntimeError(f"Mitigation directory {meta_dir} contains '.incomplete' marker; refusing evaluation.")
    if args.out_json is not None:
        ensure_non_overwriting_path(args.out_json, allow_overwrite=args.allow_overwrite)

    meta = json.loads(args.metadata.read_text(encoding="utf-8"))
    if meta.get("status") not in (None, "completed"):
        raise RuntimeError(f"Metadata status is {meta.get('status')!r}, expected 'completed'.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gt_manifest = load_gt_manifest(args.gt_manifest)

    clip_model, clip_proc, aesthetic = load_clip_and_aesthetic(args.clip_dir, args.aesthetic_path, device)
    sscd_path = resolve_sscd_path(args.sscd_path)
    sscd_model = load_sscd_model(sscd_path, device) if sscd_path is not None else None
    sscd_tf = build_sscd_transform(args.sscd_style)

    sscd_sim_fn = (
        (lambda ref_imgs, gen_imgs: evaluate_sscd_similarity(ref_imgs, gen_imgs, sscd_model, sscd_tf, device))
        if sscd_model is not None
        else None
    )
    sscd_direct_fn = (
        (lambda o_imgs, m_imgs: evaluate_sscd_paired_direct(o_imgs, m_imgs, sscd_model, sscd_tf, device))
        if sscd_model is not None
        else None
    )
    clip_aes_fn = lambda imgs, prompt: evaluate_clip_and_aesthetic(imgs, prompt, clip_model, clip_proc, aesthetic, device)

    eval_result = evaluate_mitigation_records(
        meta=meta,
        meta_dir=meta_dir,
        gt_dir=args.gt_dir,
        gt_manifest=gt_manifest,
        sscd_sim_fn=sscd_sim_fn,
        sscd_direct_fn=sscd_direct_fn,
        clip_aes_fn=clip_aes_fn,
        allow_index_gt_match=args.allow_index_gt_match,
    )

    eval_config = {
        "metadata_path": str(args.metadata.resolve()),
        "metadata_sha256": sha256_file(args.metadata),
        "gt_dir": str(args.gt_dir.resolve()) if args.gt_dir else None,
        "gt_manifest": str(args.gt_manifest.resolve()) if args.gt_manifest else None,
        "gt_manifest_sha256": sha256_file(args.gt_manifest) if args.gt_manifest and args.gt_manifest.exists() else None,
        "allow_index_gt_match": args.allow_index_gt_match,
        "sscd_checkpoint": str(sscd_path.resolve()) if sscd_path else None,
        "sscd_style": args.sscd_style,
        "clip_dir": str(args.clip_dir.resolve()) if args.clip_dir.exists() else str(args.clip_dir),
        "aesthetic_path": str(args.aesthetic_path.resolve()) if args.aesthetic_path.exists() else None,
    }

    summary = {
        "git": get_git_provenance(),
        "device": str(device),
        "eval_config": eval_config,
        **eval_result,
    }

    if args.out_json is not None:
        out_path = args.out_json
    else:
        eval_sig = canonical_hash(eval_config, length=10)
        eval_dir = allocate_unique_dir(meta_dir / "evaluations", f"eval_miti_{eval_sig}")
        out_path = eval_dir / "eval_mitigation.json"

    atomic_write_json(out_path, summary)

    cov = summary["coverage"]
    gt_eff = summary["paired_gt_effect"]
    om = summary["paired_orig_miti_comparison"]
    print(f"[DONE] Saved isolated paired mitigation evaluation to {out_path}")
    print(
        f"  Coverage: records={cov['n_records']}, with_gt={cov['n_with_gt_prompts']}, "
        f"with_orig={cov['n_with_orig_prompts']}, with_miti={cov['n_with_miti_prompts']}, "
        f"paired_om={cov['n_paired_om_prompts']} prompts ({cov['n_paired_om_generations']} gens), "
        f"paired_gt={cov['n_paired_gt_prompts']} prompts ({cov['n_paired_gt_generations']} gens), "
        f"exclusions={cov['n_excluded_events']}"
    )
    if gt_eff["status"] != "ok":
        print(f"  Paired GT SSCD effect : null (reason={gt_eff['status']})")
    else:
        pm = gt_eff["prompt_mean"]
        print(
            f"  Paired GT SSCD (prompt mean, n={gt_eff['n_paired_prompts']}): "
            f"orig={pm['orig_sscd']['mean']:.4f}, miti={pm['miti_sscd']['mean']:.4f}, "
            f"delta(orig-miti)={pm['delta_orig_minus_miti']['mean']:+.4f}"
        )
    if om["orig_vs_miti_direct_sscd_prompt_mean"] is not None:
        d = om["orig_vs_miti_direct_sscd_prompt_mean"]
        print(f"  Orig-vs-Miti direct SSCD (self-divergence only, n={d['n']}): {d['mean']:.4f} ± {d['std']:.4f}")
    if om["orig_clip_prompt_mean"] is not None and om["miti_clip_prompt_mean"] is not None:
        print(
            f"  Paired CLIP (n={om['orig_clip_prompt_mean']['n']}): "
            f"orig={om['orig_clip_prompt_mean']['mean']:.4f} -> miti={om['miti_clip_prompt_mean']['mean']:.4f} "
            f"(delta={om['delta_miti_minus_orig_clip']['mean']:+.4f})"
        )
    if om["orig_aesthetic_prompt_mean"] is not None and om["miti_aesthetic_prompt_mean"] is not None:
        print(
            f"  Paired Aesthetic (n={om['orig_aesthetic_prompt_mean']['n']}): "
            f"orig={om['orig_aesthetic_prompt_mean']['mean']:.4f} -> miti={om['miti_aesthetic_prompt_mean']['mean']:.4f} "
            f"(delta={om['delta_miti_minus_orig_aesthetic']['mean']:+.4f})"
        )


if __name__ == "__main__":
    main()
