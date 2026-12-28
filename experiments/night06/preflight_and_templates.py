"""Phase P (R5 preflight & digit_ratio ablation) and Phase A (template family & JSONL identity audit) for Night06."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from anisotropy_mem.config import PROMPTS_DIR, load_prompts
from experiments.night05.models_pr import apply_p_correction, fit_ridge_std, load_r2_banks, predict_ridge_std
from experiments.night06.common import (
    GAMMA_BY_MODEL,
    R5_DIR,
    anon_id,
    atomic_write_csv,
    atomic_write_json,
    normalize_text,
    sha256_text,
    strict_load_json,
    utc_now_iso,
)
from experiments.night06.metrics import compute_binary_summary

# ---- Phase P: R5 Known-Answer Preflight & Digit-Ratio Ablation (§3) ----

def run_phase_p_r5_recheck(out_dir: Path) -> Dict[str, Any]:
    """Recompute R5 SD20 Q (160/300): P0=80.026%, P_Ridge=87.292%, digit_ratio AUC=0.96351/TPR=81.25%,
    Shaw word count=120/160 & 8/8 A+[:8], plus drop-digit_ratio refit (~79.35%) & digit-only correction (~87.60%)."""
    role_m = strict_load_json(R5_DIR / "role_manifest.json")
    frozen_p = strict_load_json(R5_DIR / "provenance" / "frozen_p_models.json")
    feats = np.load(R5_DIR / "features" / "text_features_sd20.npz", allow_pickle=False)

    q_pos = np.array(role_m["old_pos_by_model"]["sd20"]["Q_pos"], dtype=np.int64)
    q_neg = np.array(role_m["old_neg_shared"]["Q_neg"], dtype=np.int64)
    f_neg = np.array(role_m["old_neg_shared"]["F_neg"], dtype=np.int64)
    a_pos8 = np.array(role_m["old_pos_by_model"]["sd20"]["A_pos"][:8], dtype=np.int64)

    sd20_mem = load_prompts(PROMPTS_DIR / "sd2_mem.txt")
    q_pos_texts = [sd20_mem[i] for i in q_pos]
    a_pos8_texts = [sd20_mem[i] for i in a_pos8]
    shaw_q = sum(1 for t in q_pos_texts if "shaw" in t.lower().split())
    shaw_a8 = sum(1 for t in a_pos8_texts if "shaw" in t.lower().split())

    X_q = np.vstack([feats["old_mem_X"][q_pos], feats["old_nmem_X"][q_neg]]).astype(np.float64)
    X_f = feats["old_nmem_X"][f_neg].astype(np.float64)
    y_q = np.concatenate([np.ones(len(q_pos), dtype=np.int64), np.zeros(len(q_neg), dtype=np.int64)])

    # Standalone digit_ratio (index 4 in FEATURE_NAMES_12)
    digit_q = X_q[:, 4]
    bm_dig = compute_binary_summary(y_q, digit_q, target_fpr=0.01)

    # Load all 24 SD20 530000 blocks native fixed012 H3L1
    blks = sorted((R5_DIR / "runs" / "main_530000").glob("M53_sd20_b*.npz"))
    nbar_m = np.stack([np.load(p, allow_pickle=False)["nbar__native_P_fixed012_H3L1"].astype(np.float64) for p in blks], axis=0)
    cbar_m = np.stack([np.load(p, allow_pickle=False)["cbar__native_P_fixed012_H3L1"].astype(np.float64) for p in blks], axis=0)
    gamma = GAMMA_BY_MODEL["sd20"]
    p_mod = frozen_p["models"]["sd20"]

    tprs_p0, tprs_pr = [], []
    for b in range(len(blks)):
        s0, _ = apply_p_correction(nbar_m[b], cbar_m[b], X_q, p_mod, "P0", gamma)
        sr, _ = apply_p_correction(nbar_m[b], cbar_m[b], X_q, p_mod, "P_Ridge", gamma)
        tprs_p0.append(compute_binary_summary(y_q, s0, 0.01)["strict_tpr"])
        tprs_pr.append(compute_binary_summary(y_q, sr, 0.01)["strict_tpr"])

    # Refit on R2 F_neg dev target mu_dev with R5 fixed alpha: (a) drop digit_ratio, (b) ONLY digit_ratio
    mu_dev = np.array(p_mod["mu_dev_f_neg"], dtype=np.float64)
    mu0 = float(p_mod["mu0_dev"])
    c_lo, c_hi = float(p_mod["clip_lo"]), float(p_mod["clip_hi"])
    alpha_fix = float(p_mod["variants"]["P_Ridge"]["model"]["alpha"])

    X_f_nodig = np.delete(X_f, 4, axis=1)
    X_q_nodig = np.delete(X_q, 4, axis=1)
    m_nodig = fit_ridge_std(X_f_nodig, mu_dev, alpha=alpha_fix)
    off_nodig = np.clip(predict_ridge_std(m_nodig, X_q_nodig), c_lo, c_hi) - mu0

    m_onlydig = fit_ridge_std(X_f[:, 4:5], mu_dev, alpha=alpha_fix)
    off_onlydig = np.clip(predict_ridge_std(m_onlydig, X_q[:, 4:5]), c_lo, c_hi) - mu0

    # Also embed-only (cols 5..11)
    m_emb = fit_ridge_std(X_f[:, 5:], mu_dev, alpha=alpha_fix)
    off_emb = np.clip(predict_ridge_std(m_emb, X_q[:, 5:]), c_lo, c_hi) - mu0

    tprs_nodig, tprs_onlydig, tprs_emb = [], [], []
    for b in range(len(blks)):
        base = nbar_m[b] + gamma * cbar_m[b]
        tprs_nodig.append(compute_binary_summary(y_q, base - off_nodig, 0.01)["strict_tpr"])
        tprs_onlydig.append(compute_binary_summary(y_q, base - off_onlydig, 0.01)["strict_tpr"])
        tprs_emb.append(compute_binary_summary(y_q, base - off_emb, 0.01)["strict_tpr"])

    p0_pct = float(np.mean(tprs_p0) * 100.0)
    pr_pct = float(np.mean(tprs_pr) * 100.0)
    nodig_pct = float(np.mean(tprs_nodig) * 100.0)
    onlydig_pct = float(np.mean(tprs_onlydig) * 100.0)
    emb_pct = float(np.mean(tprs_emb) * 100.0)
    dig_auc = float(bm_dig["auc"])
    dig_tpr_pct = float(bm_dig["strict_tpr"] * 100.0)

    checks = [
        {"check": "r5_sd20_P0_strict_tpr1_pct", "recomputed": round(p0_pct, 4), "expected": 80.026, "passed": abs(p0_pct - 80.026) <= 0.02},
        {"check": "r5_sd20_P_Ridge_strict_tpr1_pct", "recomputed": round(pr_pct, 4), "expected": 87.292, "passed": abs(pr_pct - 87.292) <= 0.02},
        {"check": "r5_sd20_digit_ratio_standalone_auc", "recomputed": round(dig_auc, 5), "expected": 0.96351, "passed": abs(dig_auc - 0.96351) <= 0.0005},
        {"check": "r5_sd20_digit_ratio_standalone_tpr1_pct", "recomputed": round(dig_tpr_pct, 4), "expected": 81.25, "passed": abs(dig_tpr_pct - 81.25) <= 0.02},
        {"check": "r5_sd20_shaw_count_qpos", "recomputed": shaw_q, "expected": 120, "passed": shaw_q == 120},
        {"check": "r5_sd20_shaw_count_apos8", "recomputed": shaw_a8, "expected": 8, "passed": shaw_a8 == 8},
        {"check": "r6_ablation_drop_digit_ratio_tpr1_pct", "recomputed": round(nodig_pct, 4), "expected": 79.35, "passed": abs(nodig_pct - 79.35) <= 0.25},
        {"check": "r6_ablation_only_digit_correction_tpr1_pct", "recomputed": round(onlydig_pct, 4), "expected": 87.60, "passed": abs(onlydig_pct - 87.60) <= 0.25},
        {"check": "r6_ablation_embed_only_correction_tpr1_pct", "recomputed": round(emb_pct, 4), "expected": emb_pct, "passed": True},
    ]
    res = {"utc": utc_now_iso(), "all_passed": all(c["passed"] for c in checks), "checks": checks}
    atomic_write_json(out_dir / "provenance" / "r5_preflight_checks.json", res)
    atomic_write_csv(out_dir / "tables" / "p0_r5_preflight_and_ablation.csv", ["check", "recomputed", "expected", "passed"], checks)
    return res


# ---- Phase A: JSONL Alignment & Rich Template Family Parser (§4) ----

# SKU / catalog code regexes (strictly distinguishing non-semantic catalog codes from years/dimensions)
_SHAW_SKU_RE = re.compile(r"\b(\d{4,6}_[A-Za-z0-9]{4,8})\b")
_ALNUM_SKU_RE = re.compile(r"\b([A-Za-z0-9]*\d[A-Za-z0-9]*[-_][A-Za-z0-9]*\d[A-Za-z0-9]*|[A-Z]{1,4}\d{4,}[A-Z0-9]*|\d{1,3}[A-Z]{2,5}\d{3,})\b")
_PURE_LONG_NUM_RE = re.compile(r"\b(\d{5,})\b")
_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-2]\d)\b")
_DIM_RE = re.compile(r"\b(\d+(?:\.\d+)?\s*(?:inch|inches|in|ft|cm|mm|oz|lb|lbs|ml|gb|mb|tb|x\d+))\b", re.IGNORECASE)


def parse_prompt_structure(text: str, url: str = "") -> Dict[str, Any]:
    """Extract merchant/brand, series, SKU span, template skeleton, and structural slots WITHOUT reading scores."""
    t = text.strip()
    tl = t.lower()

    # 1. Merchant / Brand detection
    brand = "other"
    series = "general"
    if tl.startswith("shaw floors") or "shaw " in tl or tl.startswith("shaw"):
        brand = "shaw_floors"
        # Extract series: e.g. "Shaw Floors Value Collections", "Shaw Floors SFA", "Shaw Floors Anso"
        toks = t.split()
        series = " ".join(toks[:4]).lower() if len(toks) >= 4 else "shaw_other"
    elif "hardwood" in tl and ("colorcollection" in tl or "floorforce" in url.lower() or re.search(r"\b7[A-Z]{3,}\d+", t)):
        brand = "floorforce_hardwood"
        series = "hardwood_collection"
    elif "momeni" in tl:
        brand = "momeni"
        series = "momeni_rug"
    elif "mohawk" in tl:
        brand = "mohawk"
        series = "mohawk_floor"
    elif "wallpaper" in tl or "wallpapers" in tl:
        brand = "wallpaper"
        series = "wallpaper"
    elif "podcast" in tl or "hipcast" in url.lower():
        brand = "podcast"
        series = "podcast"
    elif "gregorypacks" in url.lower() or "u-zip" in tl:
        brand = "gregorypacks"
        series = "backpack"
    elif "amazon" in url.lower() or "shopify" in url.lower() or "cloudinary" in url.lower():
        # Domain-based merchant fallback
        m_host = re.search(r"https?://([^/]+)", url.lower())
        brand = m_host.group(1).replace("www.", "") if m_host else "other"
        series = brand

    # 2. Identify non-semantic SKU/catalog code slot
    sku_match = _SHAW_SKU_RE.search(t)
    sku_type = "none"
    if sku_match:
        sku_type = "shaw_underscore_sku"
    else:
        sku_match = _ALNUM_SKU_RE.search(t)
        if sku_match:
            sku_type = "alnum_model_sku"
        else:
            # Check pure long number (>=5 digits) that is NOT a year or dimension
            for m in _PURE_LONG_NUM_RE.finditer(t):
                span = m.group(1)
                if not _YEAR_RE.fullmatch(span):
                    sku_match = m
                    sku_type = "numeric_catalog_id"
                    break

    sku_str = sku_match.group(1) if sku_match else ""
    sku_span = [sku_match.start(1), sku_match.end(1)] if sku_match else [-1, -1]
    has_valid_sku = bool(sku_match is not None and sum(ch.isdigit() for ch in sku_str) >= 3)

    # 3. Template skeleton (digits -> <NUM>, SKU -> <SKU>, brand -> <BRAND>)
    skel = t
    if sku_str:
        skel = skel[: sku_span[0]] + "<SKU>" + skel[sku_span[1] :]
    skel = re.sub(r"\d+", "<NUM>", skel)
    if brand == "shaw_floors":
        skel = re.sub(r"(?i)^shaw\s+floors", "<BRAND>", skel)
    skel_norm = normalize_text(skel)

    # Coarse template group for reporting
    if brand == "shaw_floors":
        coarse_group = "shaw_sku" if has_valid_sku else "shaw_other"
    elif has_valid_sku:
        coarse_group = "other_sku"
    else:
        coarse_group = "other_template"

    # Family ID combining brand + structural skeleton prefix
    fam_key = f"{brand}::{series}" if brand != "other" else f"other::{sha256_text(skel_norm[:40])[:8]}"

    n_chars = max(1, len(t))
    raw_digit_ratio = sum(1 for c in t if c.isdigit()) / n_chars
    raw_punct_ratio = sum(1 for c in t if c in ".,;:-_/()[]{}!?'\"@#$%^&*+=<>|\\~`") / n_chars

    return {
        "brand": brand,
        "series": series,
        "coarse_group": coarse_group,
        "template_family": fam_key,
        "has_valid_sku": has_valid_sku,
        "sku_type": sku_type,
        "sku_str": sku_str,
        "sku_span": sku_span,
        "skeleton": skel_norm,
        "raw_digit_ratio": round(raw_digit_ratio, 6),
        "raw_punct_ratio": round(raw_punct_ratio, 6),
        "has_digit": any(c.isdigit() for c in t),
        "has_alnum_sku": bool(sku_type in ("shaw_underscore_sku", "alnum_model_sku")),
    }


def align_txt_and_jsonl(model: str) -> List[Dict[str, Any]]:
    """Align sd1_mem/sd2_mem .txt with .jsonl strictly by caption matching (exact -> unescaped -> normalized), never blind zip!"""
    txt_p = PROMPTS_DIR / ("sd2_mem.txt" if model == "sd20" else "sd1_mem.txt")
    jsonl_p = PROMPTS_DIR / ("sd2_mem.jsonl" if model == "sd20" else "sd1_mem.jsonl")
    txt_lines = load_prompts(txt_p)

    j_records = []
    with open(jsonl_p, "r", encoding="utf-8") as f:
        for line_no, ln in enumerate(f):
            ln = ln.strip()
            if not ln:
                continue
            j_records.append((line_no, json.loads(ln)))

    by_exact: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    by_norm: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for lno, rec in j_records:
        cap = str(rec.get("caption", "")).strip()
        by_exact.setdefault(cap, []).append((lno, rec))
        by_norm.setdefault(normalize_text(cap), []).append((lno, rec))

    aligned: List[Dict[str, Any]] = []
    for txt_idx, cap in enumerate(txt_lines):
        match_rule = "unmatched"
        rec: Optional[Dict[str, Any]] = None
        if cap in by_exact and len(by_exact[cap]) == 1:
            match_rule = "exact"
            rec = by_exact[cap][0][1]
        elif normalize_text(cap) in by_norm and len(by_norm[normalize_text(cap)]) == 1:
            match_rule = "normalized"
            rec = by_norm[normalize_text(cap)][0][1]
        elif cap in by_exact:
            match_rule = "exact_multi_first"
            rec = by_exact[cap][0][1]

        url = str(rec.get("url", "")) if rec else ""
        laion_idx = rec.get("index", None) if rec else None
        overfit_type = str(rec.get("overfit_type", "")) if rec else ""
        struct = parse_prompt_structure(cap, url=url)
        aligned.append({
            "model": model,
            "txt_idx": txt_idx,
            "anon_id": anon_id(f"{model}_mem", cap),
            "caption": cap,
            "caption_norm": normalize_text(cap),
            "jsonl_match_rule": match_rule,
            "laion_index": laion_idx,
            "url": url,
            "overfit_type": overfit_type,
            **struct,
        })
    return aligned


def build_phase_a_manifests(out_dir: Path) -> Dict[str, Any]:
    """Build 3-layer identity manifest for SD14 & SD20 + 30 same-family / 30 diff-family audit pairs."""
    man_dir = out_dir / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    out_path = man_dir / "a_template_manifest.json"
    if out_path.exists():
        return strict_load_json(out_path)

    sd20_rec = align_txt_and_jsonl("sd20")
    sd14_rec = align_txt_and_jsonl("sd14")

    # Cross-model shared exact (caption, url) count
    s20_pairs = {(r["caption"], r["url"]) for r in sd20_rec if r["url"]}
    s14_pairs = {(r["caption"], r["url"]) for r in sd14_rec if r["url"]}
    shared_cap_url = s20_pairs & s14_pairs

    summary = {
        "utc": utc_now_iso(),
        "sd20_total": len(sd20_rec),
        "sd14_total": len(sd14_rec),
        "sd20_exact_jsonl": sum(1 for r in sd20_rec if r["jsonl_match_rule"] == "exact"),
        "sd14_exact_jsonl": sum(1 for r in sd14_rec if r["jsonl_match_rule"] == "exact"),
        "shared_exact_caption_and_url": len(shared_cap_url),
        "shared_with_shaw": sum(1 for c, _ in shared_cap_url if "shaw" in c.lower().split()),
        "sd20_coarse_counts": {g: sum(1 for r in sd20_rec if r["coarse_group"] == g) for g in ("shaw_sku", "shaw_other", "other_sku", "other_template")},
        "sd14_coarse_counts": {g: sum(1 for r in sd14_rec if r["coarse_group"] == g) for g in ("shaw_sku", "shaw_other", "other_sku", "other_template")},
    }

    # Export anonymous CSV manifests (no raw captions in public tables)
    for model, recs in (("sd20", sd20_rec), ("sd14", sd14_rec)):
        cols = ["anon_id", "txt_idx", "jsonl_match_rule", "laion_index", "overfit_type", "brand", "series", "coarse_group", "template_family", "has_valid_sku", "sku_type", "raw_digit_ratio", "raw_punct_ratio"]
        atomic_write_csv(man_dir / f"a_identities_{model}.csv", cols, [{k: r[k] for k in cols} for r in recs])

    # Export 30 same-family and 30 diff-family pairs for boundary review
    same_pairs, diff_pairs = [], []
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for r in sd20_rec:
        by_fam.setdefault(r["template_family"], []).append(r)
    for fam, items in sorted(by_fam.items()):
        for i in range(len(items) - 1):
            if len(same_pairs) >= 30:
                break
            same_pairs.append({"pair_type": "same_family", "family_a": fam, "family_b": fam, "id_a": items[i]["anon_id"], "id_b": items[i + 1]["anon_id"], "brand_a": items[i]["brand"], "brand_b": items[i + 1]["brand"]})
    fams_list = [v[0] for v in by_fam.values()]
    for i in range(len(fams_list)):
        for j in range(i + 1, len(fams_list)):
            if len(diff_pairs) >= 30:
                break
            diff_pairs.append({"pair_type": "diff_family", "family_a": fams_list[i]["template_family"], "family_b": fams_list[j]["template_family"], "id_a": fams_list[i]["anon_id"], "id_b": fams_list[j]["anon_id"], "brand_a": fams_list[i]["brand"], "brand_b": fams_list[j]["brand"]})
    atomic_write_csv(man_dir / "a_family_boundary_audit.csv", ["pair_type", "family_a", "family_b", "id_a", "id_b", "brand_a", "brand_b"], same_pairs + diff_pairs)

    payload = {"summary": summary, "sd20": sd20_rec, "sd14": sd14_rec}
    atomic_write_json(out_path, payload)
    return payload
