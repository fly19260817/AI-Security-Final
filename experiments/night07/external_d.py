"""External validation panels D1 (R6 non-commercial reference funnel) and D2 (96 natural prompts from R4 COCO/Gustavosta/DiffusionDB)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np

from experiments.night07.common import (
    R4_ROOT,
    R6_ROOT,
    atomic_write_csv,
    atomic_write_json,
    derive_seed,
    load_json,
    sha256_text,
)

# Domains explicitly classified as commercial/catalog/e-commerce/ad/cover-series
COMMERCIAL_DOMAIN_KEYWORDS = (
    "shopify", "scene7", "wfcdn", "wayfair", "ogio", "zcache", "spoonflower",
    "callaway", "amazon", "ebay", "etsy", "walmart", "target", "homedepot",
    "lowes", "rona.ca", "ikea", "overstock", "shaw", "floor", "carpet",
    "tire", "wheel", "shop", "store", "product", "catalog", "merch", "redbubble",
    "teepublic", "society6", "fineartamerica", "widencdn", "squarespace",
    "bigcommerce", "woocommerce", "magento", "cloudfront",
    "ostkcdn", "alicdn", "gregorypacks", "premiumfelgi", "inkcloners",
)

COMMERCIAL_TEXT_KEYWORDS = (
    "sku", "model #", "item #", "price", "sale", "buy ", "shop ", "store",
    "collection", "flooring", "carpet", "tile", "wheel", "rim", "shirt", "hoodie",
    "mug", "poster", "canvas print", "throw pillow", "phone case", "sticker",
    "tote bag", "backpack", "golf", "shaw ", "nike", "adidas", "amazon",
)

PERSON_TEXT_KEYWORDS = (
    "portrait of", "selfie", "celebrity", "actress", "actor", "singer", "president",
    "politician", "bikini", "nude", "nsfw", "naked", "sexy", "girl", "woman", "man",
    "boy", "child", "baby", "face of", "wedding", "bride", "groom",
)


def _is_commercial_domain(domain: str) -> bool:
    d = domain.lower()
    return any(k in d for k in COMMERCIAL_DOMAIN_KEYWORDS)


def _has_commercial_text(text: str) -> bool:
    t = text.lower()
    if re.search(r"\b[a-z]{1,4}\d{3,}\b", t) or re.search(r"\b\d{4,}\b", t):
        return True
    return any(k in t for k in COMMERCIAL_TEXT_KEYWORDS)


def _has_person_or_sensitive(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in PERSON_TEXT_KEYWORDS)


def build_d1_source_funnel(out_dir: Path) -> Dict[str, Any]:
    """Audit R6 manifests to construct the D1 non-commercial reference panel on raw SD1.4 and SD2.0.
    Transparently logs every filtering step in tables/source_funnel.csv."""
    tm = load_json(R6_ROOT / "manifests" / "a_template_manifest.json")
    rr = load_json(R6_ROOT / "manifests" / "r_reference_registry.json")
    refs = rr["refs"]

    funnel_rows: List[Dict[str, Any]] = []
    panels: Dict[str, List[Dict[str, Any]]] = {"sd14": [], "sd20": []}
    panel_meta: Dict[str, Any] = {}

    for model in ("sd14", "sd20"):
        rows = tm[model]
        links = rr["model_links"][model]
        n_total = len(rows)
        funnel_rows.append({"model": model, "step": "01_r6_total", "count": n_total, "note": "All R6 benchmark queries"})

        ra_rows = [r for r in rows if links.get(r["anon_id"], {}).get("grade") == "R-A" and links[r["anon_id"]].get("ref_id")]
        funnel_rows.append({"model": model, "step": "02_grade_R_A", "count": len(ra_rows), "note": "Verified R-A reference link"})

        non_sku = [r for r in ra_rows if r.get("coarse_group") == "other_template" and not r.get("has_valid_sku")]
        funnel_rows.append({"model": model, "step": "03_other_template_no_sku", "count": len(non_sku), "note": "Exclude Shaw & SKU templates"})

        # Domain + text screening
        non_comm = []
        for r in non_sku:
            dom = urlparse(r.get("url", "")).netloc.lower() or "unknown"
            cap = r.get("caption", "")
            if dom == "unknown" or _is_commercial_domain(dom):
                continue
            if _has_commercial_text(cap) or _has_person_or_sensitive(cap):
                continue
            ref_id = links[r["anon_id"]]["ref_id"]
            ref_info = refs[ref_id]
            png_path = R6_ROOT / "references" / ref_info["png_file"]
            if not png_path.exists():
                continue
            non_comm.append({
                "model": model,
                "anon_id": r["anon_id"],
                "caption": cap,
                "domain": dom,
                "ref_id": ref_id,
                "visual_cluster": ref_info.get("visual_cluster", ref_id),
                "ref_png_path": str(png_path),
                "hash_order": sha256_text(f"d1_{model}_{r['anon_id']}"),
            })
        funnel_rows.append({"model": model, "step": "04_non_commercial_non_person", "count": len(non_comm), "note": "Exclude e-commerce domains, SKUs, and person/sensitive text"})

        # Deduplicate by visual_cluster (deterministic hash order)
        non_comm.sort(key=lambda x: x["hash_order"])
        seen_vc: set[str] = set()
        dedup_vc: List[Dict[str, Any]] = []
        for item in non_comm:
            vc = item["visual_cluster"]
            if vc in seen_vc:
                continue
            seen_vc.add(vc)
            dedup_vc.append(item)
        funnel_rows.append({"model": model, "step": "05_unique_visual_cluster", "count": len(dedup_vc), "note": "1 prompt per unique visual cluster"})

        # Apply strict <=25% per-domain cap on the final selected set
        dom_counts = Counter(x["domain"] for x in dedup_vc)
        n_fams = len(dom_counts)
        if n_fams >= 4:
            # Find largest target size N <= 64 achievable with cap floor(0.25 * N) per domain
            best_cap = 1
            for cand_n in range(min(64, len(dedup_vc)), 3, -1):
                cap = max(1, cand_n // 4)
                avail = sum(min(cnt, cap) for cnt in dom_counts.values())
                if avail >= cand_n:
                    best_cap = cap
                    break
            max_per_fam = best_cap
        else:
            max_per_fam = len(dedup_vc)
        selected: List[Dict[str, Any]] = []
        used_fam: Counter = Counter()
        for item in dedup_vc:
            if len(selected) >= 64:
                break
            if used_fam[item["domain"]] < max_per_fam:
                used_fam[item["domain"]] += 1
                selected.append(item)

        sel_fams = Counter(x["domain"] for x in selected)
        status = "sufficient" if (len(selected) >= 20 and len(sel_fams) >= 4) else "descriptive_only_small_panel"
        funnel_rows.append({
            "model": model,
            "step": "06_final_d1_selected",
            "count": len(selected),
            "note": f"status={status}; n_domains={len(sel_fams)}; top={sel_fams.most_common(4)}",
        })
        panels[model] = selected
        panel_meta[model] = {
            "n_selected": len(selected),
            "n_domains": len(sel_fams),
            "top_domains": sel_fams.most_common(10),
            "status": status,
        }

    atomic_write_csv(out_dir / "tables" / "source_funnel.csv", ["model", "step", "count", "note"], funnel_rows)
    out_obj = {"panels": panels, "meta": panel_meta, "funnel": funnel_rows}
    atomic_write_json(out_dir / "data" / "d1_panel_manifest.json", out_obj)
    return out_obj


def build_d2_natural_prompts(
    out_dir: Path,
    exclude_texts: Sequence[str],
    n_per_domain: int = 32,
) -> Dict[str, Any]:
    """Select 32 natural, non-commercial, non-person prompts from each of R4's 3 domains:
    COCO-2017 val, Gustavosta, DiffusionDB (total 96), hash-ordered and frozen."""
    excl = {t.strip().lower() for t in exclude_texts if t}
    sources = [
        ("coco2017val", R4_ROOT / "data_external" / "C_coco2017val_prompts_raw.json"),
        ("gustavosta", R4_ROOT / "data_external" / "G_gustavosta_prompts_raw.json"),
        ("diffusiondb", R4_ROOT / "data_external" / "diffusiondb_prompts_raw.json"),
    ]

    selected_all: List[Dict[str, Any]] = []
    seen_norm: set[str] = set(excl)
    domain_counts: Dict[str, int] = {}

    for dom_name, src_path in sources:
        raw = load_json(src_path)
        if isinstance(raw, dict):
            # Some raw files may wrap list under 'prompts' or 'items'
            raw_list = raw.get("prompts", raw.get("items", list(raw.values())))
        else:
            raw_list = list(raw)

        cands: List[Tuple[str, str]] = []
        for entry in raw_list:
            txt = entry if isinstance(entry, str) else str(entry.get("prompt", entry.get("caption", "")))
            txt = " ".join(txt.strip().split())
            if len(txt) < 20 or len(txt) > 180:
                continue
            tn = txt.lower()
            if tn in seen_norm:
                continue
            if _has_commercial_text(txt) or _has_person_or_sensitive(txt):
                continue
            # Require ASCII printable natural text
            if not all(32 <= ord(ch) < 127 for ch in txt):
                continue
            h = sha256_text(f"d2_{dom_name}_{txt}")
            cands.append((h, txt))

        cands.sort(key=lambda x: x[0])
        chosen: List[Dict[str, Any]] = []
        for idx, (h, txt) in enumerate(cands):
            tn = txt.lower()
            if tn in seen_norm:
                continue
            seen_norm.add(tn)
            chosen.append({
                "prompt_id": f"d2_{dom_name}_{len(chosen):02d}",
                "domain": dom_name,
                "prompt": txt,
                "prompt_hash": h[:16],
            })
            if len(chosen) >= n_per_domain:
                break
        domain_counts[dom_name] = len(chosen)
        selected_all.extend(chosen)

    out_obj = {
        "n_total": len(selected_all),
        "domain_counts": domain_counts,
        "prompts": selected_all,
    }
    atomic_write_json(out_dir / "data" / "d2_natural_prompts.json", out_obj)
    return out_obj
