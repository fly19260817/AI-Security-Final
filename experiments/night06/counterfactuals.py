"""Phase D (counterfactual text interventions V0/Veq/Vperm/Vdrop/Vmask/Vbrand/Vdesc) & Phase X (Vswap A/B pairs)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from transformers import CLIPTokenizer

from anisotropy_mem.config import MODEL_SPECS, resolve_model_path
from experiments.night06.common import (
    atomic_write_csv,
    atomic_write_json,
    derive_rng,
    normalize_text,
    sha256_text,
    strict_load_json,
    utc_now_iso,
)

_COLORS = ["linen", "cream", "oak", "gray", "grey", "beige", "brown", "white", "black", "blue", "sand", "tan", "silver", "gold", "golden", "taupe", "ivory", "charcoal", "walnut", "cherry", "maple", "ash", "slate", "stone", "sandstone", "pebble", "mist", "fog", "cloud", "pearl", "smoke", "graphite"]
_COLOR_REPLACE = {"linen": "cobalt", "cream": "crimson", "oak": "ebony", "gray": "emerald", "grey": "emerald", "beige": "indigo", "brown": "teal", "white": "scarlet", "black": "amber", "blue": "ochre", "sand": "violet", "tan": "magenta", "silver": "olive", "gold": "navy", "golden": "navy"}


def _tok_ids(tok: CLIPTokenizer, text: str) -> Tuple[List[int], List[int], bool]:
    max_len = int(tok.model_max_length)
    full = tok.encode(text, add_special_tokens=True, truncation=False)
    t = tok(text, padding="max_length", max_length=max_len, truncation=True)
    return list(t["input_ids"]), list(t["attention_mask"]), len(full) > max_len


def _vis_digit_ratio(tok: CLIPTokenizer, text: str) -> float:
    max_len = int(tok.model_max_length)
    full = tok.encode(text, add_special_tokens=True, truncation=False)
    vis = tok.decode(full[1 : min(len(full), max_len) - 1], skip_special_tokens=True)
    return sum(1 for c in vis if c.isdigit()) / max(1, len(vis))


def _make_vperm_sku(sku: str, known_skus: Set[str], seed_key: str) -> Optional[str]:
    """Permute digits within SKU preserving digit multiset, separators, and non-digit chars; avoid known SKUs."""
    rng, _ = derive_rng(f"vperm:{seed_key}")
    digit_pos = [i for i, ch in enumerate(sku) if ch.isdigit()]
    if len(digit_pos) < 2:
        return None
    digits = [sku[i] for i in digit_pos]
    if len(set(digits)) < 2:
        return None
    for _ in range(30):
        perm = digits.copy()
        rng.shuffle(perm)
        if perm == digits:
            continue
        chars = list(sku)
        for pos, d in zip(digit_pos, perm):
            chars[pos] = d
        cand = "".join(chars)
        if cand != sku and cand not in known_skus:
            return cand
    return None


def _make_vmask_sku(sku: str) -> str:
    return "".join("X" if ch.isdigit() else ch for ch in sku)


def _make_vbrand(text: str, brand: str) -> Optional[str]:
    if brand == "shaw_floors":
        out = re.sub(r"(?i)\bshaw\s+floors\b", "Generic Flooring", text, count=1)
        if out == text:
            out = re.sub(r"(?i)\bshaw\b", "Generic", text, count=1)
        return out if out != text else None
    if brand == "floorforce_hardwood":
        out = re.sub(r"(?i)\bhardwood\b", "Surface", text, count=1)
        return out if out != text else None
    if brand in ("momeni", "mohawk"):
        out = re.sub(rf"(?i)\b{brand}\b", "Generic", text, count=1)
        return out if out != text else None
    # Generic fallback: drop first word if >4 words
    toks = text.split()
    if len(toks) > 4:
        return " ".join(toks[1:])
    return None


def _make_vdesc(text: str, sku_str: str) -> Optional[str]:
    """Replace a color/material descriptor while keeping brand & SKU intact."""
    words = text.split()
    changed = False
    out = []
    for w in words:
        wl = re.sub(r"[^a-z]", "", w.lower())
        if not changed and wl in _COLOR_REPLACE and (not sku_str or w != sku_str):
            rep = _COLOR_REPLACE[wl]
            if w[0].isupper():
                rep = rep.capitalize()
            out.append(rep)
            changed = True
        else:
            out.append(w)
    if changed:
        return " ".join(out)
    # Fallback: replace a non-SKU middle descriptive word with 'emerald'
    if len(words) >= 5:
        mid = len(words) // 2
        if not sku_str or sku_str not in words[mid]:
            words[mid] = "emerald"
            return " ".join(words)
    return None


def _make_veq(text: str, tok14: CLIPTokenizer, tok20: CLIPTokenizer) -> Optional[str]:
    """Construct whitespace/case equivalent prompt verified to produce IDENTICAL token IDs & mask on both models."""
    i14_0, m14_0, _ = _tok_ids(tok14, text)
    i20_0, m20_0, _ = _tok_ids(tok20, text)
    for cand in (f"  {text}  ", text.lower(), text.replace(" ", "  ")):
        if cand == text:
            continue
        i14_c, m14_c, _ = _tok_ids(tok14, cand)
        i20_c, m20_c, _ = _tok_ids(tok20, cand)
        if i14_c == i14_0 and m14_c == m14_0 and i20_c == i20_0 and m20_c == m20_0:
            return cand
    return None


def build_frozen_panels_and_counterfactuals(
    out_dir: Path,
    phase_a: Dict[str, Any],
    ref_reg: Dict[str, Any],
    b_match: Dict[str, Any],
    n_pilot: int = 8,
    n_main_target: int = 48,
    n_swap_pairs: int = 12,
) -> Dict[str, Any]:
    """Freeze pilot parents (8/model), main paired parents (up to 48/model), counterfactuals (V0..Vdesc, Veq), and Vswap A/B pairs BEFORE any formal generation!"""
    man_dir = out_dir / "manifests"
    out_path = man_dir / "d_counterfactual_and_panels.json"
    if out_path.exists():
        return strict_load_json(out_path)

    tok14 = CLIPTokenizer.from_pretrained(str(Path(resolve_model_path(MODEL_SPECS["sd14"])) / "tokenizer"))
    tok20 = CLIPTokenizer.from_pretrained(str(Path(resolve_model_path(MODEL_SPECS["sd20"])) / "tokenizer"))
    toks = {"sd14": tok14, "sd20": tok20}

    known_skus: Set[str] = {r["sku_str"] for m in ("sd20", "sd14") for r in phase_a[m] if r["sku_str"]}
    refs_meta = ref_reg["refs"]
    distractors = ref_reg["distractors"]

    result: Dict[str, Any] = {"utc": utc_now_iso(), "models": {}}

    # Identify shared cross-model R-A captions first so both models prioritize identical visual targets!
    sd20_ra_caps = {
        r["caption_norm"]
        for r in phase_a["sd20"]
        if ref_reg["model_links"]["sd20"][r["anon_id"]]["grade"] == "R-A"
    }
    sd14_ra_caps = {
        r["caption_norm"]
        for r in phase_a["sd14"]
        if ref_reg["model_links"]["sd14"][r["anon_id"]]["grade"] == "R-A"
    }
    shared_ra_caps = sd20_ra_caps & sd14_ra_caps

    for model in ("sd20", "sd14"):
        tok = toks[model]
        links = ref_reg["model_links"][model]
        items = phase_a[model]

        # Filter to distinct visual clusters with R-A reference (or all items if R-A is sparse, graded clearly!)
        # Deterministic hash-ordered selection stratified by (shared_RA first, coarse_group)
        candidates = []
        for r in items:
            lk = links[r["anon_id"]]
            rid = lk["ref_id"]
            grade = lk["grade"]
            vclust = refs_meta[rid]["visual_cluster_id"] if rid else f"noref_{r['anon_id']}"
            n_hard = len(distractors[rid]["hard_5"]) if rid else 0
            candidates.append({
                **r,
                "ref_id": rid,
                "ref_grade": grade,
                "visual_cluster_id": vclust,
                "n_hard": n_hard,
                "is_shared_ra": r["caption_norm"] in shared_ra_caps,
            })

        # Deduplicate by visual_cluster_id (keep first by deterministic hash)
        candidates.sort(key=lambda x: (0 if x["ref_grade"] == "R-A" else 1, 0 if x["is_shared_ra"] else 1, sha256_text(f"panel:{model}:{x['anon_id']}")))
        unique_cands: List[Dict[str, Any]] = []
        seen_vclust: Set[str] = set()
        for c in candidates:
            if c["visual_cluster_id"] in seen_vclust:
                continue
            seen_vclust.add(c["visual_cluster_id"])
            unique_cands.append(c)

        # Reserve pilot parents (8 distinct visual clusters, mix of shaw_sku & other_sku/other_template)
        pilot_parents: List[Dict[str, Any]] = []
        used_pilot_clust: Set[str] = set()
        for grp, quota in (("shaw_sku", 4), ("other_sku", 2), ("other_template", 2)):
            for c in unique_cands:
                if len([p for p in pilot_parents if p["coarse_group"] == grp]) >= quota:
                    break
                if c["coarse_group"] == grp and c["visual_cluster_id"] not in used_pilot_clust and c["ref_grade"] == "R-A":
                    pilot_parents.append(c)
                    used_pilot_clust.add(c["visual_cluster_id"])
        # Backfill pilot to n_pilot if needed
        for c in unique_cands:
            if len(pilot_parents) >= n_pilot:
                break
            if c["visual_cluster_id"] not in used_pilot_clust:
                pilot_parents.append(c)
                used_pilot_clust.add(c["visual_cluster_id"])

        # Main formal panel (up to 48 distinct visual clusters, strictly disjoint from pilot!):
        # Target quotas: 24 shaw_sku, 12 other_sku, 12 other_template (prioritizing R-A & shared_ra)
        main_pool = [c for c in unique_cands if c["visual_cluster_id"] not in used_pilot_clust]
        main_parents: List[Dict[str, Any]] = []
        used_main: Set[str] = set()
        for grp, quota in (("shaw_sku", 24), ("other_sku", 12), ("other_template", 12)):
            for c in main_pool:
                if sum(1 for p in main_parents if p["coarse_group"] == grp) >= quota:
                    break
                if c["coarse_group"] == grp and c["visual_cluster_id"] not in used_main:
                    main_parents.append(c)
                    used_main.add(c["visual_cluster_id"])
        # Backfill up to n_main_target with remaining R-A items
        for c in main_pool:
            if len(main_parents) >= n_main_target:
                break
            if c["visual_cluster_id"] not in used_main and c["ref_grade"] == "R-A":
                main_parents.append(c)
                used_main.add(c["visual_cluster_id"])

        def _build_variants(parent: Dict[str, Any], unit_u: int) -> Dict[str, Any]:
            v0 = parent["caption"]
            ids0, _, tr0 = _tok_ids(tok, v0)
            dig0 = _vis_digit_ratio(tok, v0)
            sku = parent["sku_str"]
            s0, s1 = parent["sku_span"]

            variants: Dict[str, Optional[str]] = {"V0": v0}
            meta_v: Dict[str, Dict[str, Any]] = {}

            # Veq (for negative control)
            variants["Veq"] = _make_veq(v0, tok14, tok20)

            # Vperm & Vdrop & Vmask ONLY when parent has a valid non-semantic SKU slot!
            if parent["has_valid_sku"] and sku and s0 >= 0:
                vp_sku = _make_vperm_sku(sku, known_skus, f"{model}:{parent['anon_id']}")
                variants["Vperm"] = (v0[:s0] + vp_sku + v0[s1:]) if vp_sku else None
                vd = re.sub(r"\s+", " ", (v0[:s0] + " " + v0[s1:]).strip())
                variants["Vdrop"] = vd if vd != v0 else None
                variants["Vmask"] = v0[:s0] + _make_vmask_sku(sku) + v0[s1:]
            else:
                variants["Vperm"] = None
                variants["Vdrop"] = None
                variants["Vmask"] = None

            variants["Vbrand"] = _make_vbrand(v0, parent["brand"])
            variants["Vdesc"] = _make_vdesc(v0, sku)

            for vk, vt in list(variants.items()):
                if vt is None:
                    meta_v[vk] = {"valid": False, "reason": "not_applicable"}
                    continue
                idsk, _, trk = _tok_ids(tok, vt)
                digk = _vis_digit_ratio(tok, vt)
                tok_changed = (idsk != ids0)
                if vk == "Veq":
                    valid = not tok_changed
                    reason = "ok" if valid else "token_mismatch"
                elif vk == "V0":
                    valid, reason = True, "ok"
                else:
                    valid = tok_changed
                    reason = "ok" if valid else "invisible_after_trunc_or_norm"
                meta_v[vk] = {
                    "valid": valid,
                    "reason": reason,
                    "digit_ratio": round(digk, 5),
                    "delta_digit": round(digk - dig0, 5),
                    "is_trunc": trk,
                    "tok_changed": tok_changed,
                }
                if not valid:
                    variants[vk] = None

            return {
                "unit_u": unit_u,
                "anon_id": parent["anon_id"],
                "txt_idx": parent["txt_idx"],
                "brand": parent["brand"],
                "series": parent["series"],
                "coarse_group": parent["coarse_group"],
                "template_family": parent["template_family"],
                "has_valid_sku": parent["has_valid_sku"],
                "sku_str": sku,
                "ref_id": parent["ref_id"],
                "ref_grade": parent["ref_grade"],
                "visual_cluster_id": parent["visual_cluster_id"],
                "is_shared_ra": parent["is_shared_ra"],
                "variants": variants,
                "variant_meta": meta_v,
            }

        pilot_entries = [_build_variants(p, u) for u, p in enumerate(pilot_parents)]
        main_entries = [_build_variants(p, u) for u, p in enumerate(main_parents)]

        # Phase X: Bidirectional Vswap A/B pairs (target 12 pairs/model, same brand & SKU type, distinct R-A visual targets)
        swap_cands = [e for e in main_entries if e["has_valid_sku"] and e["ref_grade"] == "R-A" and e["ref_id"] is not None]
        swap_pairs: List[Dict[str, Any]] = []
        used_swap: Set[str] = set()
        # Group by brand so pairs share brand & template syntax
        by_b: Dict[str, List[Dict[str, Any]]] = {}
        for e in swap_cands:
            by_b.setdefault(e["brand"], []).append(e)
        pair_u = 200  # unit numbers 200..299 in gen_main band (disjoint from main 0..99!)
        for br, lst in sorted(by_b.items()):
            i = 0
            while i + 1 < len(lst) and len(swap_pairs) < n_swap_pairs:
                ea, eb = lst[i], lst[i + 1]
                i += 2
                if ea["anon_id"] in used_swap or eb["anon_id"] in used_swap:
                    continue
                va0, vb0 = ea["variants"]["V0"], eb["variants"]["V0"]
                sa, sb = ea["sku_str"], eb["sku_str"]
                if not sa or not sb or sa == sb:
                    continue
                va_prime = va0.replace(sa, sb, 1)
                vb_prime = vb0.replace(sb, sa, 1)
                if va_prime == va0 or vb_prime == vb0:
                    continue
                used_swap.add(ea["anon_id"])
                used_swap.add(eb["anon_id"])
                swap_pairs.append({
                    "pair_idx": len(swap_pairs),
                    "unit_u": pair_u,
                    "brand": br,
                    "A_anon_id": ea["anon_id"], "B_anon_id": eb["anon_id"],
                    "A_ref_id": ea["ref_id"], "B_ref_id": eb["ref_id"],
                    "A_vclust": ea["visual_cluster_id"], "B_vclust": eb["visual_cluster_id"],
                    "A_sku": sa, "B_sku": sb,
                    "A_V0": va0, "B_V0": vb0,
                    "A_prime": va_prime, "B_prime": vb_prime,
                })
                pair_u += 1

        # 16 natural B2 matched controls for image generation (unit_u 400..415)
        b2_gen = []
        for k, mrec in enumerate(b_match["models"][model]["b2_matches"][:16]):
            b2_gen.append({
                "unit_u": 400 + k,
                "match_anon_id": mrec["match_anon_id"],
                "pos_anon_id": mrec["pos_anon_id"],
                "prompt": mrec["match_prompt"],
                "match_digit": mrec["match_digit"],
            })

        result["models"][model] = {
            "n_pilot": len(pilot_entries),
            "n_main": len(main_entries),
            "n_main_ra_sku": sum(1 for e in main_entries if e["ref_grade"] == "R-A" and e["variants"].get("Vperm") is not None),
            "n_swap_pairs": len(swap_pairs),
            "n_b2_gen": len(b2_gen),
            "pilot": pilot_entries,
            "main": main_entries,
            "swap_pairs": swap_pairs,
            "b2_gen": b2_gen,
        }

        # Export anonymous counterfactual audit CSV (zero raw captions in public table!)
        cf_rows = []
        for e in main_entries:
            for vk in ("V0", "Vperm", "Vdrop", "Vmask", "Vbrand", "Vdesc", "Veq"):
                mv = e["variant_meta"][vk]
                cf_rows.append({
                    "model": model, "unit_u": e["unit_u"], "anon_id": e["anon_id"],
                    "coarse_group": e["coarse_group"], "ref_grade": e["ref_grade"],
                    "variant": vk, "valid": mv["valid"], "reason": mv["reason"],
                    "digit_ratio": mv.get("digit_ratio", ""), "delta_digit": mv.get("delta_digit", ""),
                })
        atomic_write_csv(man_dir / f"d_counterfactual_audit_{model}.csv", list(cf_rows[0].keys()), cf_rows)

    sha = atomic_write_json(out_path, result)
    result["manifest_sha256"] = sha
    return result
