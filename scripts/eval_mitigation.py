"""Evaluate mitigation outputs with SSCD Similarity, CLIP Score, and LAION Aesthetic v2.

Evaluates ALL generated images per prompt (not just index 0) and supports comparing against:
  - Ground-truth training images (`--gt_dir`, matched as {idx:04d}.png/.jpg or {idx:04d}_*.png)
  - Or unmitigated generated baseline images (`orig_images` in metadata.json)

Examples:
  python scripts/eval_mitigation.py --metadata outputs/mitigation/sd14_cfg1_seed42/metadata.json
  python scripts/eval_mitigation.py --metadata ... --gt_dir /path/to/gt_images --sscd_style membench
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

from anisotropy_mem.config import EVAL_PATHS, resolve_sscd_path
from anisotropy_mem.image_eval import (
    build_sscd_transform,
    evaluate_clip_and_aesthetic,
    evaluate_sscd_similarity,
    load_clip_and_aesthetic,
    load_sscd_model,
)


def find_gt_images(gt_dir: Path, idx: int) -> List[Image.Image]:
    imgs: List[Image.Image] = []
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        exact = gt_dir / f"{idx:04d}{ext}"
        if exact.exists():
            imgs.append(Image.open(exact).convert("RGB"))
        for cand in sorted(gt_dir.glob(f"{idx:04d}_*{ext}")):
            imgs.append(Image.open(cand).convert("RGB"))
    return imgs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate mitigation outputs (SSCD, CLIP, Aesthetic v2).")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, default=None)
    parser.add_argument("--clip_dir", type=Path, default=EVAL_PATHS["clip_l14"])
    parser.add_argument("--sscd_path", type=Path, default=None)
    parser.add_argument("--sscd_style", choices=["membench", "center224"], default="membench")
    parser.add_argument("--aesthetic_path", type=Path, default=EVAL_PATHS["aesthetic_head"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.metadata, "r", encoding="utf-8") as f:
        meta = json.load(f)

    clip_model, clip_proc, aesthetic = load_clip_and_aesthetic(args.clip_dir, args.aesthetic_path, device)
    sscd_path = resolve_sscd_path(args.sscd_path)
    sscd_model = load_sscd_model(sscd_path, device) if sscd_path is not None else None
    sscd_tf = build_sscd_transform(args.sscd_style)

    miti_clip_all: List[float] = []
    miti_aes_all: List[float] = []
    miti_sscd_mean_all: List[float] = []
    miti_sscd_max_all: List[float] = []
    orig_clip_all: List[float] = []
    orig_aes_all: List[float] = []

    per_record = []
    for rec in tqdm(meta["records"], desc="Evaluating mitigation"):
        prompt = rec["prompt"]
        idx = rec["index"]
        rec_out = {"index": idx, "prompt": prompt}

        gt_imgs = find_gt_images(args.gt_dir, idx) if args.gt_dir is not None else []
        orig_imgs = [Image.open(p).convert("RGB") for p in rec.get("orig_images", []) if Path(p).exists()]
        miti_imgs = [Image.open(p).convert("RGB") for p in rec.get("miti_images", []) if Path(p).exists()]

        if miti_imgs:
            c_vals, a_vals = evaluate_clip_and_aesthetic(miti_imgs, prompt, clip_model, clip_proc, aesthetic, device)
            miti_clip_all.extend(c_vals)
            rec_out["miti_clip_mean"] = float(np.mean(c_vals))
            if a_vals:
                miti_aes_all.extend(a_vals)
                rec_out["miti_aesthetic_mean"] = float(np.mean(a_vals))

            ref_imgs = gt_imgs if gt_imgs else orig_imgs
            if sscd_model is not None and ref_imgs:
                s_vals = evaluate_sscd_similarity(ref_imgs, miti_imgs, sscd_model, sscd_tf, device)
                rec_out["sscd_ref"] = "gt" if gt_imgs else "orig"
                rec_out["miti_sscd_mean"] = float(np.mean(s_vals))
                rec_out["miti_sscd_max"] = float(np.max(s_vals))
                miti_sscd_mean_all.append(rec_out["miti_sscd_mean"])
                miti_sscd_max_all.append(rec_out["miti_sscd_max"])

        if orig_imgs:
            c_o, a_o = evaluate_clip_and_aesthetic(orig_imgs, prompt, clip_model, clip_proc, aesthetic, device)
            orig_clip_all.extend(c_o)
            rec_out["orig_clip_mean"] = float(np.mean(c_o))
            if a_o:
                orig_aes_all.extend(a_o)
                rec_out["orig_aesthetic_mean"] = float(np.mean(a_o))

        per_record.append(rec_out)

    def _stats(vals: List[float]):
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)} if vals else None

    summary = {
        "metadata": str(args.metadata),
        "sscd_checkpoint": str(sscd_path) if sscd_path else None,
        "sscd_style": args.sscd_style,
        "miti_sscd_mean": _stats(miti_sscd_mean_all),
        "miti_sscd_max": _stats(miti_sscd_max_all),
        "miti_sscd_above_0.5_rate": float(np.mean([v > 0.5 for v in miti_sscd_max_all])) if miti_sscd_max_all else None,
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
    for key in ("miti_sscd_mean", "miti_sscd_max", "miti_clip", "miti_aesthetic", "orig_clip", "orig_aesthetic"):
        if summary[key] is not None:
            print(f"  {key:18s}: {summary[key]['mean']:.4f} ± {summary[key]['std']:.4f}")
    if summary["miti_sscd_above_0.5_rate"] is not None:
        print(f"  {'sscd > 0.5 rate':18s}: {summary['miti_sscd_above_0.5_rate']:.4f}")


if __name__ == "__main__":
    main()
