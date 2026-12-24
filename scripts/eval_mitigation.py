"""Evaluate mitigation outputs with strictly separated SSCD reference groups, CLIP, and Aesthetic v2.

Fixes Audit P0-03:
  - Matches ground-truth training images by stable `sample_id` (or `--gt_manifest` mapping
    sample_id/prompt -> path); legacy row-index matching is disabled by default unless
    `--allow_index_gt_match` is explicitly passed.
  - NEVER mixes `miti-vs-GT` and `orig-vs-miti` in the same aggregate.
  - Reports three strictly separated SSCD groups with valid sample counts:
      1. `orig_vs_gt_sscd`: unmitigated baseline vs training GT (`None` if no GT)
      2. `miti_vs_gt_sscd`: mitigated image vs training GT (`None` if no GT)
      3. `orig_vs_miti_sscd`: self-divergence between unmitigated and mitigated generation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.config import EVAL_PATHS, get_git_provenance, make_prompt_id, resolve_sscd_path
from anisotropy_mem.image_eval import (
    build_sscd_transform,
    evaluate_clip_and_aesthetic,
    evaluate_sscd_similarity,
    load_clip_and_aesthetic,
    load_sscd_model,
)


def load_gt_manifest(path: Optional[Path]) -> Dict[str, List[Path]]:
    """Load optional JSON manifest mapping sample_id or prompt -> path or list of paths."""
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


def find_gt_images(
    gt_dir: Optional[Path],
    gt_manifest: Dict[str, List[Path]],
    sample_id: str,
    prompt: str,
    idx: int,
    allow_index_fallback: bool = False,
) -> List[Image.Image]:
    paths: List[Path] = []
    for key in (sample_id, prompt):
        if key in gt_manifest:
            paths.extend([p for p in gt_manifest[key] if p.exists()])
            break

    if not paths and gt_dir is not None:
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            cand = gt_dir / f"{sample_id}{ext}"
            if cand.exists():
                paths.append(cand)
            paths.extend(sorted(gt_dir.glob(f"{sample_id}_*{ext}")))

    if not paths and allow_index_fallback and gt_dir is not None:
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            cand = gt_dir / f"{idx:04d}{ext}"
            if cand.exists():
                paths.append(cand)
            paths.extend(sorted(gt_dir.glob(f"{idx:04d}_*{ext}")))

    seen = set()
    imgs: List[Image.Image] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            imgs.append(Image.open(rp).convert("RGB"))
    return imgs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate mitigation outputs (SSCD, CLIP, Aesthetic v2).")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, default=None, help="Directory with GT training images named {sample_id}.png/.jpg.")
    parser.add_argument("--gt_manifest", type=Path, default=None, help="JSON mapping sample_id or prompt -> GT image path(s).")
    parser.add_argument("--allow_index_gt_match", action="store_true", help="Opt-in fallback to legacy {idx:04d}.png matching.")
    parser.add_argument("--clip_dir", type=Path, default=EVAL_PATHS["clip_l14"])
    parser.add_argument("--sscd_path", type=Path, default=None)
    parser.add_argument("--sscd_style", choices=["membench", "center224"], default="membench")
    parser.add_argument("--aesthetic_path", type=Path, default=EVAL_PATHS["aesthetic_head"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads(args.metadata.read_text(encoding="utf-8"))
    gt_manifest = load_gt_manifest(args.gt_manifest)

    clip_model, clip_proc, aesthetic = load_clip_and_aesthetic(args.clip_dir, args.aesthetic_path, device)
    sscd_path = resolve_sscd_path(args.sscd_path)
    sscd_model = load_sscd_model(sscd_path, device) if sscd_path is not None else None
    sscd_tf = build_sscd_transform(args.sscd_style)

    miti_clip_all: List[float] = []
    miti_aes_all: List[float] = []
    orig_clip_all: List[float] = []
    orig_aes_all: List[float] = []

    orig_vs_gt_max: List[float] = []
    miti_vs_gt_max: List[float] = []
    orig_vs_miti_mean: List[float] = []
    orig_vs_miti_max: List[float] = []

    per_record = []
    for rec in tqdm(meta["records"], desc="Evaluating mitigation"):
        prompt = rec["prompt"]
        idx = rec["index"]
        sample_id = rec.get("sample_id") or make_prompt_id(prompt)
        rec_out = {"index": idx, "sample_id": sample_id, "prompt": prompt}

        gt_imgs = find_gt_images(
            args.gt_dir, gt_manifest, sample_id, prompt, idx, allow_index_fallback=args.allow_index_gt_match
        )
        orig_imgs = [Image.open(p).convert("RGB") for p in rec.get("orig_images", []) if Path(p).exists()]
        miti_imgs = [Image.open(p).convert("RGB") for p in rec.get("miti_images", []) if Path(p).exists()]
        rec_out["has_gt"] = bool(gt_imgs)

        if miti_imgs:
            c_vals, a_vals = evaluate_clip_and_aesthetic(miti_imgs, prompt, clip_model, clip_proc, aesthetic, device)
            miti_clip_all.extend(c_vals)
            rec_out["miti_clip_mean"] = float(np.mean(c_vals))
            if a_vals:
                miti_aes_all.extend(a_vals)
                rec_out["miti_aesthetic_mean"] = float(np.mean(a_vals))

        if orig_imgs:
            c_o, a_o = evaluate_clip_and_aesthetic(orig_imgs, prompt, clip_model, clip_proc, aesthetic, device)
            orig_clip_all.extend(c_o)
            rec_out["orig_clip_mean"] = float(np.mean(c_o))
            if a_o:
                orig_aes_all.extend(a_o)
                rec_out["orig_aesthetic_mean"] = float(np.mean(a_o))

        if sscd_model is not None:
            if gt_imgs and orig_imgs:
                s_og = evaluate_sscd_similarity(gt_imgs, orig_imgs, sscd_model, sscd_tf, device)
                rec_out["orig_vs_gt_sscd_max"] = float(np.max(s_og))
                orig_vs_gt_max.append(rec_out["orig_vs_gt_sscd_max"])
            if gt_imgs and miti_imgs:
                s_mg = evaluate_sscd_similarity(gt_imgs, miti_imgs, sscd_model, sscd_tf, device)
                rec_out["miti_vs_gt_sscd_max"] = float(np.max(s_mg))
                miti_vs_gt_max.append(rec_out["miti_vs_gt_sscd_max"])
            if orig_imgs and miti_imgs:
                s_om = evaluate_sscd_similarity(orig_imgs, miti_imgs, sscd_model, sscd_tf, device)
                rec_out["orig_vs_miti_sscd_mean"] = float(np.mean(s_om))
                rec_out["orig_vs_miti_sscd_max"] = float(np.max(s_om))
                orig_vs_miti_mean.append(rec_out["orig_vs_miti_sscd_mean"])
                orig_vs_miti_max.append(rec_out["orig_vs_miti_sscd_max"])

        per_record.append(rec_out)

    def _stats(vals: List[float]):
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)} if vals else None

    summary = {
        "git": get_git_provenance(),
        "metadata": str(args.metadata),
        "n_records": len(meta["records"]),
        "sscd_checkpoint": str(sscd_path) if sscd_path else None,
        "sscd_style": args.sscd_style,
        "orig_vs_gt_sscd": _stats(orig_vs_gt_max),
        "orig_vs_gt_above_0.5_rate": float(np.mean([v > 0.5 for v in orig_vs_gt_max])) if orig_vs_gt_max else None,
        "miti_vs_gt_sscd": _stats(miti_vs_gt_max),
        "miti_vs_gt_above_0.5_rate": float(np.mean([v > 0.5 for v in miti_vs_gt_max])) if miti_vs_gt_max else None,
        "orig_vs_miti_sscd_mean": _stats(orig_vs_miti_mean),
        "orig_vs_miti_sscd_max": _stats(orig_vs_miti_max),
        "miti_clip": _stats(miti_clip_all),
        "miti_aesthetic": _stats(miti_aes_all),
        "orig_clip": _stats(orig_clip_all),
        "orig_aesthetic": _stats(orig_aes_all),
        "per_record": per_record,
    }

    out_path = args.metadata.parent / "eval_mitigation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[DONE] Saved evaluation summary to {out_path}")
    if summary["miti_vs_gt_sscd"] is None:
        print("  [NOTE] No GT training images matched -> orig_vs_gt_sscd and miti_vs_gt_sscd are unavailable.")
        print("         orig_vs_miti_sscd below measures divergence from unmitigated generation only.")
    for key in (
        "orig_vs_gt_sscd",
        "miti_vs_gt_sscd",
        "orig_vs_miti_sscd_mean",
        "orig_vs_miti_sscd_max",
        "miti_clip",
        "miti_aesthetic",
        "orig_clip",
        "orig_aesthetic",
    ):
        val = summary[key]
        if val is None:
            print(f"  {key:24s}: unavailable (n=0)")
        else:
            print(f"  {key:24s}: {val['mean']:.4f} ± {val['std']:.4f} (n={val['n']})")


if __name__ == "__main__":
    main()
