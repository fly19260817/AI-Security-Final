"""Strict paired mitigation evaluation logic (Audit P0-3).

Guarantees:
  - Matches orig and miti images strictly by (sample_id, seed, generation_index), keeping
    indices BEFORE filtering missing files (never zipping filtered lists).
  - Detects and excludes duplicate sample_ids, duplicate generation_indices, or unrecoverable
    indices with explicit exclusion logs.
  - Shares the exact same GT image set across orig and miti for each prompt; never substitutes
    orig when GT is missing.
  - Computes paired per-generation D_j = O_j - M_j (positive = training-similarity reduction),
    aggregating first within each prompt and then equally across paired prompts (plus separate
    per-generation mean and per-prompt max stats with identical denominators).
  - Returns `null` (`None`) for GT effect fields with an explicit status reason whenever
    paired GT count is zero (never filling 0).
  - Computes CLIP/Aesthetic paired deltas over the exact (orig, miti) generation-index
    intersection, plus direct 1-to-1 orig-vs-miti SSCD (never max across different indices),
    and optional tri-paired (GT + orig + miti) trade-off summaries.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .config import make_prompt_id


_LEGACY_GEN_RE = re.compile(r"_(\d+)\.[^.]+$")


def _resolve_img_path(raw_path: str, meta_dir: Path) -> Tuple[Optional[Path], str]:
    p = Path(raw_path)
    if not p.is_absolute():
        cand = meta_dir / p
        return (cand if cand.exists() else None), "relative_to_metadata"
    if p.exists():
        return p, "absolute"
    # Fallback: try relative by last two path segments inside meta_dir (e.g. orig/foo_0.png)
    if len(p.parts) >= 2:
        cand = meta_dir / p.parts[-2] / p.parts[-1]
        if cand.exists():
            return cand, "legacy_basename_fallback"
    return None, "missing"


def _extract_generation_map(
    rec: dict,
    structured_key: str,
    legacy_key: str,
    meta_dir: Path,
) -> Tuple[Dict[int, Path], List[dict], bool]:
    """Return {generation_index: existing_path}, issues list, and legacy_fallback flag."""
    issues: List[dict] = []
    used_legacy = False
    raw_entries: List[Tuple[Optional[int], str]] = []

    if structured_key in rec and rec[structured_key] is not None:
        for item in rec[structured_key]:
            gen_idx = item.get("generation_index")
            raw_entries.append((int(gen_idx) if gen_idx is not None else None, str(item["path"])))
    elif legacy_key in rec and rec[legacy_key]:
        used_legacy = True
        for raw_p in rec[legacy_key]:
            m = _LEGACY_GEN_RE.search(Path(raw_p).name)
            gen_idx = int(m.group(1)) if m else None
            raw_entries.append((gen_idx, str(raw_p)))

    seen_indices: Dict[int, int] = {}
    parsed: List[Tuple[int, str]] = []
    for gen_idx, raw_p in raw_entries:
        if gen_idx is None:
            issues.append({"kind": "unrecoverable_generation_index", "path": raw_p})
            continue
        seen_indices[gen_idx] = seen_indices.get(gen_idx, 0) + 1
        parsed.append((gen_idx, raw_p))

    dup_indices = {idx for idx, cnt in seen_indices.items() if cnt > 1}
    for d in sorted(dup_indices):
        issues.append({"kind": "duplicate_generation_index", "generation_index": d})

    valid_map: Dict[int, Path] = {}
    for gen_idx, raw_p in parsed:
        if gen_idx in dup_indices:
            continue
        resolved, how = _resolve_img_path(raw_p, meta_dir)
        if how == "legacy_basename_fallback":
            used_legacy = True
        if resolved is None:
            issues.append({"kind": "missing_image_file", "generation_index": gen_idx, "path": raw_p})
            continue
        valid_map[gen_idx] = resolved

    return valid_map, issues, used_legacy


def find_gt_image_paths(
    gt_dir: Optional[Path],
    gt_manifest: Dict[str, List[Path]],
    sample_id: str,
    prompt: str,
    idx: int,
    allow_index_fallback: bool = False,
) -> List[Path]:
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
    unique: List[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(rp)
    return unique


def _stats(vals: List[float]) -> Optional[dict]:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std()), "n": int(len(arr))}


def evaluate_mitigation_records(
    meta: dict,
    meta_dir: Path,
    gt_dir: Optional[Path],
    gt_manifest: Dict[str, List[Path]],
    sscd_sim_fn: Optional[Callable[[List[Image.Image], List[Image.Image]], List[float]]],
    sscd_direct_fn: Optional[Callable[[List[Image.Image], List[Image.Image]], List[float]]],
    clip_aes_fn: Optional[Callable[[List[Image.Image], str], Tuple[List[float], List[float]]]],
    allow_index_gt_match: bool = False,
) -> dict:
    """Strictly evaluate mitigation records on matched (sample_id, seed, generation_index) pairs."""
    records = meta.get("records", [])
    default_seed = meta.get("hyperparams", {}).get("seed")

    # Detect duplicate (sample_id, seed) keys across records -> exclude ambiguous duplicates
    key_counts: Dict[Tuple[str, object], int] = {}
    rec_keys: List[Tuple[str, object]] = []
    for rec in records:
        sid = rec.get("sample_id") or make_prompt_id(rec["prompt"])
        seed = rec.get("seed", default_seed)
        k = (sid, seed)
        key_counts[k] = key_counts.get(k, 0) + 1
        rec_keys.append(k)

    exclusions: List[dict] = []
    per_record_out: List[dict] = []

    n_with_gt_prompts = 0
    n_with_orig_prompts = 0
    n_with_miti_prompts = 0
    n_paired_om_prompts = 0
    n_paired_om_gens = 0
    n_paired_gt_prompts = 0
    n_paired_gt_gens = 0

    # Paired GT SSCD accumulators
    prompt_mean_O: List[float] = []
    prompt_mean_M: List[float] = []
    prompt_mean_D: List[float] = []
    gen_O_all: List[float] = []
    gen_M_all: List[float] = []
    gen_D_all: List[float] = []
    prompt_max_O: List[float] = []
    prompt_max_M: List[float] = []
    prompt_max_D: List[float] = []

    # Paired orig-miti (independent of GT) accumulators
    om_direct_sscd_prompt: List[float] = []
    om_direct_sscd_gen: List[float] = []
    om_orig_clip_prompt: List[float] = []
    om_miti_clip_prompt: List[float] = []
    om_delta_clip_prompt: List[float] = []
    om_orig_aes_prompt: List[float] = []
    om_miti_aes_prompt: List[float] = []
    om_delta_aes_prompt: List[float] = []

    # Tri-paired (GT + orig + miti) CLIP/Aesthetic for joint SSCD-quality trade-off
    tri_orig_clip_prompt: List[float] = []
    tri_miti_clip_prompt: List[float] = []
    tri_orig_aes_prompt: List[float] = []
    tri_miti_aes_prompt: List[float] = []

    # Unpaired one-sided descriptive stats (kept separate!)
    unpaired_orig_clip: List[float] = []
    unpaired_miti_clip: List[float] = []
    unpaired_orig_aes: List[float] = []
    unpaired_miti_aes: List[float] = []

    any_legacy_fallback = False

    for rec, (sample_id, seed) in zip(records, rec_keys):
        idx = rec.get("index", -1)
        prompt = rec["prompt"]

        if key_counts[(sample_id, seed)] > 1:
            exclusions.append({
                "index": idx,
                "sample_id": sample_id,
                "seed": seed,
                "reason": "duplicate_sample_id_and_seed",
            })
            continue

        orig_map, orig_issues, orig_leg = _extract_generation_map(rec, "orig_generations", "orig_images", meta_dir)
        miti_map, miti_issues, miti_leg = _extract_generation_map(rec, "miti_generations", "miti_images", meta_dir)
        any_legacy_fallback = any_legacy_fallback or orig_leg or miti_leg

        for iss in orig_issues:
            exclusions.append({"index": idx, "sample_id": sample_id, "seed": seed, "side": "orig", **iss})
        for iss in miti_issues:
            exclusions.append({"index": idx, "sample_id": sample_id, "seed": seed, "side": "miti", **iss})

        gt_paths = find_gt_image_paths(gt_dir, gt_manifest, sample_id, prompt, idx, allow_index_gt_match)
        gt_imgs = [Image.open(p).convert("RGB") for p in gt_paths]

        if gt_imgs:
            n_with_gt_prompts += 1
        if orig_map:
            n_with_orig_prompts += 1
        if miti_map:
            n_with_miti_prompts += 1

        paired_indices = sorted(set(orig_map.keys()) & set(miti_map.keys()))

        # One-sided CLIP/Aesthetic descriptive stats
        orig_clip_by_idx: Dict[int, float] = {}
        orig_aes_by_idx: Dict[int, float] = {}
        miti_clip_by_idx: Dict[int, float] = {}
        miti_aes_by_idx: Dict[int, float] = {}

        if clip_aes_fn is not None and orig_map:
            o_keys = sorted(orig_map.keys())
            o_imgs = [Image.open(orig_map[k]).convert("RGB") for k in o_keys]
            c_o, a_o = clip_aes_fn(o_imgs, prompt)
            for k, cv in zip(o_keys, c_o):
                orig_clip_by_idx[k] = float(cv)
                unpaired_orig_clip.append(float(cv))
            for k, av in zip(o_keys, a_o):
                orig_aes_by_idx[k] = float(av)
                unpaired_orig_aes.append(float(av))

        if clip_aes_fn is not None and miti_map:
            m_keys = sorted(miti_map.keys())
            m_imgs = [Image.open(miti_map[k]).convert("RGB") for k in m_keys]
            c_m, a_m = clip_aes_fn(m_imgs, prompt)
            for k, cv in zip(m_keys, c_m):
                miti_clip_by_idx[k] = float(cv)
                unpaired_miti_clip.append(float(cv))
            for k, av in zip(m_keys, a_m):
                miti_aes_by_idx[k] = float(av)
                unpaired_miti_aes.append(float(av))

        rec_entry: dict = {
            "index": idx,
            "sample_id": sample_id,
            "seed": seed,
            "prompt": prompt,
            "n_gt_images": len(gt_imgs),
            "orig_gen_indices": sorted(orig_map.keys()),
            "miti_gen_indices": sorted(miti_map.keys()),
            "paired_gen_indices": paired_indices,
            "pairs": [],
        }

        if paired_indices:
            n_paired_om_prompts += 1
            n_paired_om_gens += len(paired_indices)
            o_paired_imgs = [Image.open(orig_map[j]).convert("RGB") for j in paired_indices]
            m_paired_imgs = [Image.open(miti_map[j]).convert("RGB") for j in paired_indices]

            direct_sims: Optional[List[float]] = None
            if sscd_direct_fn is not None:
                direct_sims = [float(x) for x in sscd_direct_fn(o_paired_imgs, m_paired_imgs)]
                om_direct_sscd_gen.extend(direct_sims)
                om_direct_sscd_prompt.append(float(np.mean(direct_sims)))

            o_gt_sims: Optional[List[float]] = None
            m_gt_sims: Optional[List[float]] = None
            if gt_imgs and sscd_sim_fn is not None:
                o_gt_sims = [float(x) for x in sscd_sim_fn(gt_imgs, o_paired_imgs)]
                m_gt_sims = [float(x) for x in sscd_sim_fn(gt_imgs, m_paired_imgs)]
                d_gt_sims = [o - m for o, m in zip(o_gt_sims, m_gt_sims)]

                n_paired_gt_prompts += 1
                n_paired_gt_gens += len(paired_indices)
                gen_O_all.extend(o_gt_sims)
                gen_M_all.extend(m_gt_sims)
                gen_D_all.extend(d_gt_sims)

                prompt_mean_O.append(float(np.mean(o_gt_sims)))
                prompt_mean_M.append(float(np.mean(m_gt_sims)))
                prompt_mean_D.append(float(np.mean(d_gt_sims)))

                o_max = float(np.max(o_gt_sims))
                m_max = float(np.max(m_gt_sims))
                prompt_max_O.append(o_max)
                prompt_max_M.append(m_max)
                prompt_max_D.append(o_max - m_max)

            p_oc = [orig_clip_by_idx[j] for j in paired_indices if j in orig_clip_by_idx and j in miti_clip_by_idx]
            p_mc = [miti_clip_by_idx[j] for j in paired_indices if j in orig_clip_by_idx and j in miti_clip_by_idx]
            if p_oc:
                om_orig_clip_prompt.append(float(np.mean(p_oc)))
                om_miti_clip_prompt.append(float(np.mean(p_mc)))
                om_delta_clip_prompt.append(float(np.mean([m - o for o, m in zip(p_oc, p_mc)])))
                if o_gt_sims is not None:
                    tri_orig_clip_prompt.append(float(np.mean(p_oc)))
                    tri_miti_clip_prompt.append(float(np.mean(p_mc)))

            p_oa = [orig_aes_by_idx[j] for j in paired_indices if j in orig_aes_by_idx and j in miti_aes_by_idx]
            p_ma = [miti_aes_by_idx[j] for j in paired_indices if j in orig_aes_by_idx and j in miti_aes_by_idx]
            if p_oa:
                om_orig_aes_prompt.append(float(np.mean(p_oa)))
                om_miti_aes_prompt.append(float(np.mean(p_ma)))
                om_delta_aes_prompt.append(float(np.mean([m - o for o, m in zip(p_oa, p_ma)])))
                if o_gt_sims is not None:
                    tri_orig_aes_prompt.append(float(np.mean(p_oa)))
                    tri_miti_aes_prompt.append(float(np.mean(p_ma)))

            for pos, j in enumerate(paired_indices):
                pair_item: dict = {"generation_index": j}
                if o_gt_sims is not None and m_gt_sims is not None:
                    pair_item["orig_vs_gt_sscd"] = o_gt_sims[pos]
                    pair_item["miti_vs_gt_sscd"] = m_gt_sims[pos]
                    pair_item["delta_orig_minus_miti_sscd"] = o_gt_sims[pos] - m_gt_sims[pos]
                if direct_sims is not None:
                    pair_item["orig_vs_miti_direct_sscd"] = direct_sims[pos]
                if j in orig_clip_by_idx and j in miti_clip_by_idx:
                    pair_item["orig_clip"] = orig_clip_by_idx[j]
                    pair_item["miti_clip"] = miti_clip_by_idx[j]
                if j in orig_aes_by_idx and j in miti_aes_by_idx:
                    pair_item["orig_aesthetic"] = orig_aes_by_idx[j]
                    pair_item["miti_aesthetic"] = miti_aes_by_idx[j]
                rec_entry["pairs"].append(pair_item)

        per_record_out.append(rec_entry)

    # Determine explicit GT effect status (never filling 0 when paired count is 0!)
    if sscd_sim_fn is None:
        gt_status = "no_sscd_model"
    elif n_with_gt_prompts == 0:
        gt_status = "no_gt_provided"
    elif n_paired_gt_prompts == 0:
        gt_status = "gt_present_but_zero_paired_samples"
    else:
        gt_status = "ok"

    if gt_status == "ok":
        paired_gt_effect = {
            "status": "ok",
            "n_paired_prompts": n_paired_gt_prompts,
            "n_paired_generations": n_paired_gt_gens,
            "prompt_mean": {
                "aggregation": "mean_over_paired_generations_within_prompt_then_equal_weight_across_prompts",
                "orig_sscd": _stats(prompt_mean_O),
                "miti_sscd": _stats(prompt_mean_M),
                "delta_orig_minus_miti": _stats(prompt_mean_D),
            },
            "generation_mean": {
                "aggregation": "equal_weight_across_all_paired_generations",
                "orig_sscd": _stats(gen_O_all),
                "miti_sscd": _stats(gen_M_all),
                "delta_orig_minus_miti": _stats(gen_D_all),
            },
            "prompt_max": {
                "aggregation": "max_over_paired_generations_within_prompt_then_equal_weight_across_prompts",
                "orig_sscd": _stats(prompt_max_O),
                "miti_sscd": _stats(prompt_max_M),
                "delta_orig_minus_miti": _stats(prompt_max_D),
                "orig_above_0.5_rate": float(np.mean([v > 0.5 for v in prompt_max_O])),
                "miti_above_0.5_rate": float(np.mean([v > 0.5 for v in prompt_max_M])),
                "denominator_n_prompts": n_paired_gt_prompts,
            },
        }
    else:
        paired_gt_effect = {
            "status": gt_status,
            "n_paired_prompts": 0,
            "n_paired_generations": 0,
            "prompt_mean": None,
            "generation_mean": None,
            "prompt_max": None,
        }

    return {
        "legacy_path_fallback_used": any_legacy_fallback,
        "coverage": {
            "n_records": len(records),
            "n_excluded_events": len(exclusions),
            "n_with_gt_prompts": n_with_gt_prompts,
            "n_with_orig_prompts": n_with_orig_prompts,
            "n_with_miti_prompts": n_with_miti_prompts,
            "n_paired_om_prompts": n_paired_om_prompts,
            "n_paired_om_generations": n_paired_om_gens,
            "n_paired_gt_prompts": n_paired_gt_prompts,
            "n_paired_gt_generations": n_paired_gt_gens,
        },
        "paired_gt_effect": paired_gt_effect,
        "paired_orig_miti_comparison": {
            "note": "Computed strictly over identical (sample_id, seed, generation_index) intersection. orig_vs_miti_direct_sscd measures self-divergence only, NOT training copy reduction.",
            "n_paired_prompts": n_paired_om_prompts,
            "n_paired_generations": n_paired_om_gens,
            "orig_vs_miti_direct_sscd_prompt_mean": _stats(om_direct_sscd_prompt),
            "orig_vs_miti_direct_sscd_gen_mean": _stats(om_direct_sscd_gen),
            "orig_clip_prompt_mean": _stats(om_orig_clip_prompt),
            "miti_clip_prompt_mean": _stats(om_miti_clip_prompt),
            "delta_miti_minus_orig_clip": _stats(om_delta_clip_prompt),
            "orig_aesthetic_prompt_mean": _stats(om_orig_aes_prompt),
            "miti_aesthetic_prompt_mean": _stats(om_miti_aes_prompt),
            "delta_miti_minus_orig_aesthetic": _stats(om_delta_aes_prompt),
        },
        "tri_paired_tradeoff_subset": (
            {
                "n_prompts": len(tri_orig_clip_prompt),
                "orig_clip_prompt_mean": _stats(tri_orig_clip_prompt),
                "miti_clip_prompt_mean": _stats(tri_miti_clip_prompt),
                "orig_aesthetic_prompt_mean": _stats(tri_orig_aes_prompt),
                "miti_aesthetic_prompt_mean": _stats(tri_miti_aes_prompt),
            }
            if tri_orig_clip_prompt
            else None
        ),
        "unpaired_descriptive_stats": {
            "orig_clip_all": _stats(unpaired_orig_clip),
            "miti_clip_all": _stats(unpaired_miti_clip),
            "orig_aesthetic_all": _stats(unpaired_orig_aes),
            "miti_aesthetic_all": _stats(unpaired_miti_aes),
        },
        "exclusions": exclusions,
        "per_record": per_record_out,
    }
