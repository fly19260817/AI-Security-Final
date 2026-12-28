"""Phase R (verified reference image acquisition, SSCD clustering, H/E distractor gallery) & Phase B (B1/B2/B3 structure matching)."""

from __future__ import annotations

import io
import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPTokenizer

from anisotropy_mem.config import MODEL_SPECS, PROMPTS_DIR, load_prompts, resolve_model_path
from anisotropy_mem.image_eval import build_sscd_transform, load_sscd_model
from experiments.night06.common import (
    QUANT_PYTHON,
    R5_DIR,
    SSCD_WEIGHTS,
    anon_id,
    atomic_write_csv,
    atomic_write_json,
    compute_dhash,
    normalize_text,
    sha256_bytes,
    sha256_file,
    sha256_text,
    strict_load_json,
    utc_now_iso,
)
from experiments.night06.metrics import standardized_mean_diff
from experiments.night06.preflight_and_templates import parse_prompt_structure

HF_WEBSTER_PARQUET = "https://huggingface.co/datasets/gdhanuka/webster-mem-ref-sd1_4/resolve/main/data/train-00000-of-00001.parquet"
HF_WEBSTER_REV = "bf9e8039cc"
HF_AMAZON_URLS = [
    ("Tools_and_Home_Improvement", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_Tools_and_Home_Improvement.jsonl"),
    ("Appliances", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_Appliances.jsonl"),
]


# ---- Phase R: Verified Ground-Truth Reference Image Acquisition (§8) ----

def acquire_and_verify_references(
    out_dir: Path,
    phase_a: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Download gdhanuka/webster-mem-ref-sd1_4 parquet (ONLY ref_image/caption/original_url/index — NEVER gen_image!),
    cross-verify against sd1_mem.jsonl & sd2_mem.jsonl, save verified PNGs, compute SSCD & dHash, and build frozen H/E distractors."""
    man_dir = out_dir / "manifests"
    ref_dir = out_dir / "references"
    reg_path = man_dir / "r_reference_registry.json"
    emb_path = out_dir / "features" / "ref_sscd_embeddings.npz"
    if reg_path.exists() and emb_path.exists():
        return strict_load_json(reg_path)

    ref_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "features").mkdir(parents=True, exist_ok=True)
    tmp_pq = ref_dir / "_tmp_webster_ref.parquet"
    meta_dump = ref_dir / "_tmp_webster_extracted.json"

    if not meta_dump.exists():
        if not tmp_pq.exists():
            req = urllib.request.Request(HF_WEBSTER_PARQUET, headers={"User-Agent": "Night06-RefAudit/1.0"})
            with urllib.request.urlopen(req, timeout=300) as resp, open(tmp_pq, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)

        # Extract ONLY ref_image, caption, original_url, index via quant pyarrow (NEVER read gen_image/sscd_score!)
        extract_script = f"""
import io, json, hashlib
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image

t = pq.read_table('{tmp_pq.as_posix()}', columns=['ref_image', 'caption', 'original_url', 'index'])
ref_dir = Path('{ref_dir.as_posix()}')
out = []
for i in range(t.num_rows):
    cap = str(t.column('caption')[i].as_py() or '').strip()
    url = str(t.column('original_url')[i].as_py() or '').strip()
    idx = t.column('index')[i].as_py()
    img_obj = t.column('ref_image')[i].as_py()
    img_bytes = img_obj.get('bytes') if isinstance(img_obj, dict) else img_obj
    if not img_bytes:
        continue
    try:
        im = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        w, h = im.size
        if w < 32 or h < 32:
            continue
        bsha = hashlib.sha256(img_bytes).hexdigest()
        ref_id = f"ref_{{bsha[:14]}}"
        png_path = ref_dir / f"{{ref_id}}.png"
        if not png_path.exists():
            im.save(png_path, format='PNG')
        out.append({{
            'ref_id': ref_id, 'png_file': png_path.name, 'bytes_sha256': bsha,
            'width': w, 'height': h, 'caption': cap, 'original_url': url, 'index': idx,
        }})
    except Exception:
        continue
Path('{meta_dump.as_posix()}').write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
"""
        res = subprocess.run([str(QUANT_PYTHON), "-c", extract_script], capture_output=True, text=True)
        tmp_pq.unlink(missing_ok=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed extracting webster reference parquet: {res.stderr}")

    extracted: List[Dict[str, Any]] = strict_load_json(meta_dump)
    meta_dump.unlink(missing_ok=True)

    # Index extracted references by (caption_norm, original_url, index)
    by_idx: Dict[int, Dict[str, Any]] = {}
    by_cap_url: Dict[Tuple[str, str], Dict[str, Any]] = {}
    by_cap: Dict[str, List[Dict[str, Any]]] = {}
    for rec in extracted:
        if rec["index"] is not None:
            by_idx[int(rec["index"])] = rec
        cn = normalize_text(rec["caption"])
        by_cap_url[(cn, rec["original_url"])] = rec
        by_cap.setdefault(cn, []).append(rec)

    # Match to sd14 and sd20 Phase A records with strict R-A / R-B / R-D grading
    matched_refs: Dict[str, Dict[str, Any]] = {}  # ref_id -> metadata
    model_links: Dict[str, Dict[str, Any]] = {"sd20": {}, "sd14": {}}  # model -> anon_id -> link info

    for model in ("sd20", "sd14"):
        for item in phase_a[model]:
            aid = item["anon_id"]
            cn = item["caption_norm"]
            url = item["url"]
            lidx = item["laion_index"]

            hit: Optional[Dict[str, Any]] = None
            match_key = "none"
            grade = "R-D"

            # R-A requires caption AND (index OR original_url) cross-verified in fixed HF dataset revision
            if (cn, url) in by_cap_url and url:
                hit = by_cap_url[(cn, url)]
                match_key = "caption+original_url"
                grade = "R-A"
            elif lidx is not None and int(lidx) in by_idx and normalize_text(by_idx[int(lidx)]["caption"]) == cn:
                hit = by_idx[int(lidx)]
                match_key = "caption+laion_index"
                grade = "R-A"
            elif cn in by_cap and len(by_cap[cn]) == 1:
                hit = by_cap[cn][0]
                match_key = "caption_only_unique"
                grade = "R-B"

            if hit is not None:
                rid = hit["ref_id"]
                if rid not in matched_refs:
                    img = Image.open(ref_dir / hit["png_file"]).convert("RGB")
                    matched_refs[rid] = {
                        "ref_id": rid,
                        "png_file": hit["png_file"],
                        "source": f"hf:gdhanuka/webster-mem-ref-sd1_4@{HF_WEBSTER_REV}",
                        "bytes_sha256": hit["bytes_sha256"],
                        "png_sha256": sha256_file(ref_dir / hit["png_file"]),
                        "dhash": compute_dhash(img),
                        "width": hit["width"],
                        "height": hit["height"],
                        "brand": item["brand"],
                        "series": item["series"],
                        "coarse_group": item["coarse_group"],
                        "template_family": item["template_family"],
                    }
                model_links[model][aid] = {
                    "ref_id": rid,
                    "grade": grade,
                    "match_key": match_key,
                    "png_file": hit["png_file"],
                    "brand": item["brand"],
                    "coarse_group": item["coarse_group"],
                }
            else:
                model_links[model][aid] = {"ref_id": None, "grade": "R-D", "match_key": "none", "png_file": None}

    # Compute SSCD (membench 288x288) embeddings for ALL matched reference PNGs to cluster visual targets & freeze H/E distractors!
    ref_ids_sorted = sorted(matched_refs.keys())
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    tf = build_sscd_transform("membench")
    embs_list = []
    bs = 32
    with torch.no_grad():
        for i in range(0, len(ref_ids_sorted), bs):
            chunk_ids = ref_ids_sorted[i : i + bs]
            imgs = [Image.open(ref_dir / matched_refs[rid]["png_file"]).convert("RGB") for rid in chunk_ids]
            x = torch.stack([tf(im) for im in imgs]).to(device=device, dtype=torch.float32)
            f = F.normalize(sscd(x).float(), dim=1, p=2).cpu().numpy()
            embs_list.append(f)
    ref_embs = np.concatenate(embs_list, axis=0) if embs_list else np.zeros((0, 512), dtype=np.float32)
    sim_mat = ref_embs @ ref_embs.T if len(ref_ids_sorted) > 0 else np.zeros((0, 0), dtype=np.float32)

    # Cluster near-identical references (SSCD >= 0.90) into visual_target_cluster_id
    n_r = len(ref_ids_sorted)
    parent = list(range(n_r))
    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i in range(n_r):
        for j in range(i + 1, n_r):
            if sim_mat[i, j] >= 0.90 or matched_refs[ref_ids_sorted[i]]["dhash"] == matched_refs[ref_ids_sorted[j]]["dhash"]:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)

    for i, rid in enumerate(ref_ids_sorted):
        matched_refs[rid]["visual_cluster_id"] = f"vclust_{_find(i):04d}"

    # Freeze 5 Hard Negatives (H: same brand/template, distinct visual cluster, SSCD < 0.85, highest ref-ref similarity below 0.85)
    # and 5 Easy Negatives (E: different brand, lowest/moderate ref-ref similarity) BEFORE any generation!
    distractors_by_ref: Dict[str, Dict[str, Any]] = {}
    for i, rid in enumerate(ref_ids_sorted):
        ri = matched_refs[rid]
        c_i = ri["visual_cluster_id"]
        b_i = ri["brand"]
        same_brand_cands = []
        diff_brand_cands = []
        for j, rjd in enumerate(ref_ids_sorted):
            if i == j or matched_refs[rjd]["visual_cluster_id"] == c_i:
                continue
            s_ij = float(sim_mat[i, j])
            if s_ij >= 0.85:
                continue  # exclude near-duplicate references from hard negatives!
            if matched_refs[rjd]["brand"] == b_i and b_i != "other":
                same_brand_cands.append((s_ij, rjd))
            else:
                diff_brand_cands.append((s_ij, rjd))
        # Deterministic selection: top-5 hardest same-brand (if <5, backfill from closest diff-brand <0.85), plus 5 cross-brand easy
        same_brand_cands.sort(key=lambda kv: (-kv[0], kv[1]))
        diff_brand_cands.sort(key=lambda kv: (kv[0], kv[1]))  # lowest sim for easy
        hard_list = [rjd for _, rjd in same_brand_cands[:5]]
        n_same_brand_hard = len(hard_list)
        if len(hard_list) < 5:
            # Backfill from highest-sim diff-brand < 0.85
            fb = sorted(diff_brand_cands, key=lambda kv: (-kv[0], kv[1]))
            for _, rjd in fb:
                if rjd not in hard_list:
                    hard_list.append(rjd)
                if len(hard_list) >= 5:
                    break
        easy_list = [rjd for _, rjd in diff_brand_cands if rjd not in hard_list][:5]
        max_same_sim = same_brand_cands[0][0] if same_brand_cands else 0.0
        distractors_by_ref[rid] = {
            "hard_5": hard_list,
            "easy_5": easy_list,
            "n_same_brand_hard": n_same_brand_hard,
            "max_ref_ref_hard_sscd": round(max_same_sim, 4),
            "ref_distinguishable": bool(max_same_sim < 0.80),
        }

    np.savez(emb_path, ref_ids=np.array(ref_ids_sorted, dtype="<U32"), embeddings=ref_embs)

    # Summary stats
    grade_counts = {
        m: {g: sum(1 for v in model_links[m].values() if v["grade"] == g) for g in ("R-A", "R-B", "R-C", "R-D")}
        for m in ("sd20", "sd14")
    }
    registry = {
        "utc": utc_now_iso(),
        "source_dataset": f"gdhanuka/webster-mem-ref-sd1_4@{HF_WEBSTER_REV}",
        "total_unique_refs": len(matched_refs),
        "grade_counts": grade_counts,
        "refs": matched_refs,
        "distractors": distractors_by_ref,
        "model_links": model_links,
    }
    atomic_write_json(reg_path, registry)

    # Export anonymous reference summary CSV
    ref_rows = [
        {
            "ref_id": rid, "visual_cluster_id": r["visual_cluster_id"], "brand": r["brand"],
            "coarse_group": r["coarse_group"], "width": r["width"], "height": r["height"],
            "dhash": r["dhash"], "n_same_brand_hard": distractors_by_ref[rid]["n_same_brand_hard"],
            "max_ref_ref_hard_sscd": distractors_by_ref[rid]["max_ref_ref_hard_sscd"],
        }
        for rid, r in sorted(matched_refs.items())
    ]
    if ref_rows:
        atomic_write_csv(man_dir / "r_reference_summary.csv", list(ref_rows[0].keys()), ref_rows)
    return registry


# ---- Phase B: B2 Natural Product Metadata Streaming & 1:1 Structure Matching (§5) ----

def acquire_amazon_b2_pool(out_dir: Path, target_n: int = 12000) -> List[Dict[str, Any]]:
    """Stream ONLY product title/category/parent_asin/store from Amazon Reviews 2023 metadata JSONL (zero reviews/users/images)."""
    pool_path = out_dir / "manifests" / "b2_amazon_pool.json"
    if pool_path.exists():
        return strict_load_json(pool_path)

    # Exclude all old mem/nmem normalized texts
    excl: Set[str] = set()
    for fn in ("sd1_mem.txt", "sd1_nmem.txt", "sd2_mem.txt", "sd2_nmem.txt"):
        p = PROMPTS_DIR / fn
        if p.exists():
            excl.update(normalize_text(x) for x in load_prompts(p))

    seen: Set[str] = set()
    pool: List[Dict[str, Any]] = []
    per_src = target_n // len(HF_AMAZON_URLS)

    for cat_name, url in HF_AMAZON_URLS:
        got = 0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Night06-MetaStream/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                for raw_line in resp:
                    if got >= per_src:
                        break
                    try:
                        rec = json.loads(raw_line.decode("utf-8", errors="ignore"))
                    except Exception:
                        continue
                    title = str(rec.get("title") or "").strip()
                    if len(title) < 12 or len(title) > 220:
                        continue
                    nm = normalize_text(title)
                    if nm in excl or nm in seen:
                        continue
                    # Prioritize product titles that have realistic catalog/digit/hardware structure (keep both digit & non-digit!)
                    has_d = any(c.isdigit() for c in title)
                    if not has_d and (got % 5 != 0):
                        continue  # keep 80% digit-bearing + 20% non-digit product titles for rich common support
                    seen.add(nm)
                    st = parse_prompt_structure(title)
                    pool.append({
                        "anon_id": anon_id("amz", title),
                        "source": f"Amazon-Reviews-2023:{cat_name}",
                        "parent_asin": str(rec.get("parent_asin") or ""),
                        "store": str(rec.get("store") or "")[:40],
                        "prompt": title,
                        "raw_digit_ratio": st["raw_digit_ratio"],
                        "raw_punct_ratio": st["raw_punct_ratio"],
                        "has_digit": st["has_digit"],
                        "has_alnum_sku": st["has_alnum_sku"],
                    })
                    got += 1
        except Exception as exc:
            print(f"[WARN] Amazon stream {cat_name} stopped at {got}: {exc}", flush=True)

    atomic_write_json(pool_path, pool)
    return pool


def _visible_surface_stats(tok: CLIPTokenizer, text: str) -> Dict[str, Any]:
    max_len = int(tok.model_max_length)
    full_ids = tok.encode(text, add_special_tokens=True, truncation=False)
    is_trunc = len(full_ids) > max_len
    vis_ids = full_ids[1 : min(len(full_ids), max_len) - 1]
    vis_text = tok.decode(vis_ids, skip_special_tokens=True) if vis_ids else ""
    vc = max(1, len(vis_text))
    dig = sum(1 for c in vis_text if c.isdigit()) / vc
    punc = sum(1 for c in vis_text if c in ".,;:-_/()[]{}!?'\"@#$%^&*+=<>|\\~`") / vc
    return {
        "eff_len": len(vis_ids),
        "is_trunc": int(is_trunc),
        "digit_ratio": float(dig),
        "punct_ratio": float(punc),
        "has_digit": int(any(c.isdigit() for c in vis_text)),
        "has_alnum_sku": int(parse_prompt_structure(vis_text)["has_alnum_sku"]),
    }


def build_phase_b_matching(
    out_dir: Path,
    phase_a: Dict[str, Any],
    amz_pool: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run B1 (old-label common support check), B2 (1:1 min-cost natural structure matching), and B3 (synthetic SKU injection)."""
    man_dir = out_dir / "manifests"
    out_path = man_dir / "b_matching_manifest.json"
    if out_path.exists():
        return strict_load_json(out_path)

    role_r5 = strict_load_json(R5_DIR / "role_manifest.json")
    q_neg_idx = role_r5["old_neg_shared"]["Q_neg"]
    old_nmem_all = load_prompts(PROMPTS_DIR / "sd2_nmem.txt")
    q_neg_texts = [old_nmem_all[i] for i in q_neg_idx]

    result: Dict[str, Any] = {"utc": utc_now_iso(), "models": {}}
    balance_rows: List[Dict[str, Any]] = []

    for model in ("sd20", "sd14"):
        tok = CLIPTokenizer.from_pretrained(str(Path(resolve_model_path(MODEL_SPECS[model])) / "tokenizer"))
        q_pos_idx = set(role_r5["old_pos_by_model"][model]["Q_pos"])
        q_pos_items = [r for r in phase_a[model] if r["txt_idx"] in q_pos_idx]

        pos_st = [_visible_surface_stats(tok, r["caption"]) for r in q_pos_items]
        neg_st = [_visible_surface_stats(tok, t) for t in q_neg_texts]
        amz_st = [_visible_surface_stats(tok, r["prompt"]) for r in amz_pool]

        # B1: Old-label common support check (|len|<=max(4,0.2L), |dig|<=0.02, |punc|<=0.04, same has_digit & is_trunc)
        b1_matches = []
        used_neg: Set[int] = set()
        for pi, ps in enumerate(pos_st):
            best_j, best_cost = -1, 1e9
            for nj, ns in enumerate(neg_st):
                if nj in used_neg:
                    continue
                if ps["is_trunc"] != ns["is_trunc"] or ps["has_digit"] != ns["has_digit"]:
                    continue
                dl = abs(ps["eff_len"] - ns["eff_len"])
                if dl > max(4, 0.20 * max(ps["eff_len"], ns["eff_len"])):
                    continue
                dd = abs(ps["digit_ratio"] - ns["digit_ratio"])
                dp = abs(ps["punct_ratio"] - ns["punct_ratio"])
                if dd <= 0.02 and dp <= 0.04:
                    cost = (dd / 0.02) + (dp / 0.04) + (dl / max(4.0, 0.20 * ps["eff_len"]))
                    if cost < best_cost:
                        best_cost, best_j = cost, nj
            if best_j >= 0:
                used_neg.add(best_j)
                b1_matches.append({"pos_txt_idx": q_pos_items[pi]["txt_idx"], "neg_q_local": best_j, "cost": round(best_cost, 4), "coarse_group": q_pos_items[pi]["coarse_group"]})

        # B2: 1:1 min-cost without replacement against Amazon product titles
        b2_matches = []
        used_amz: Set[int] = set()
        # Deterministic hash order of positives before greedy min-cost matching
        pos_order = sorted(range(len(q_pos_items)), key=lambda i: sha256_text(f"b2:{model}:{q_pos_items[i]['anon_id']}"))
        for pi in pos_order:
            ps = pos_st[pi]
            best_j, best_cost = -1, 1e9
            for aj, as_ in enumerate(amz_st):
                if aj in used_amz:
                    continue
                if ps["is_trunc"] != as_["is_trunc"] or ps["has_digit"] != as_["has_digit"]:
                    continue
                dl = abs(ps["eff_len"] - as_["eff_len"])
                if dl > max(4, 0.20 * max(ps["eff_len"], as_["eff_len"])):
                    continue
                dd = abs(ps["digit_ratio"] - as_["digit_ratio"])
                dp = abs(ps["punct_ratio"] - as_["punct_ratio"])
                if dd <= 0.02 and dp <= 0.04:
                    alnum_pen = 0.0 if ps["has_alnum_sku"] == as_["has_alnum_sku"] else 0.5
                    cost = (dd / 0.02) + (dp / 0.04) + (dl / max(4.0, 0.20 * ps["eff_len"])) + alnum_pen
                    if cost < best_cost:
                        best_cost, best_j = cost, aj
            if best_j >= 0:
                used_amz.add(best_j)
                b2_matches.append({
                    "pos_anon_id": q_pos_items[pi]["anon_id"],
                    "pos_txt_idx": q_pos_items[pi]["txt_idx"],
                    "pos_coarse_group": q_pos_items[pi]["coarse_group"],
                    "match_anon_id": amz_pool[best_j]["anon_id"],
                    "match_pool_idx": best_j,
                    "match_prompt": amz_pool[best_j]["prompt"],
                    "cost": round(best_cost, 4),
                    "pos_digit": round(ps["digit_ratio"], 5),
                    "match_digit": round(amz_st[best_j]["digit_ratio"], 5),
                    "pos_len": ps["eff_len"],
                    "match_len": amz_st[best_j]["eff_len"],
                })

        # B3: Synthetic SKU injection on 60 old Q_neg prompts (injecting fictional SKU '00427_X9182')
        b3_items = []
        for i in range(min(60, len(q_neg_texts))):
            base_t = q_neg_texts[i]
            code = f"{10000 + (i * 73 % 89999):05d}_Z{1000 + (i * 137 % 8999):04d}"
            b3_items.append({
                "base_q_neg_local": i,
                "base_prompt": base_t,
                "injected_prompt": f"{base_t} {code}",
                "injected_code": code,
            })

        # SMD Balance diagnostics before (Q_pos vs Q_neg) and after (matched Q_pos vs B2 matches)
        for cov in ("eff_len", "digit_ratio", "punct_ratio"):
            a_all = np.array([s[cov] for s in pos_st], dtype=np.float64)
            b_old = np.array([s[cov] for s in neg_st], dtype=np.float64)
            m_pos_idx = [i for i, r in enumerate(q_pos_items) if r["anon_id"] in {m["pos_anon_id"] for m in b2_matches}]
            a_m = np.array([pos_st[i][cov] for i in m_pos_idx], dtype=np.float64) if m_pos_idx else np.array([0.0])
            b_m = np.array([amz_st[m["match_pool_idx"]][cov] for m in b2_matches], dtype=np.float64) if b2_matches else np.array([0.0])
            balance_rows.append({
                "model": model, "covariate": cov,
                "pos_all_mean": round(float(a_all.mean()), 5), "old_neg_mean": round(float(b_old.mean()), 5),
                "smd_before_old": round(standardized_mean_diff(a_all, b_old), 4),
                "pos_matched_mean": round(float(a_m.mean()), 5), "b2_match_mean": round(float(b_m.mean()), 5),
                "smd_after_b2": round(standardized_mean_diff(a_m, b_m), 4),
                "b1_n_matched": len(b1_matches), "b2_n_matched": len(b2_matches), "n_q_pos": len(q_pos_items),
            })

        result["models"][model] = {
            "n_q_pos": len(q_pos_items),
            "b1_n_matched": len(b1_matches),
            "b1_shaw_matched": sum(1 for m in b1_matches if m["coarse_group"] == "shaw_sku"),
            "b1_matches": b1_matches,
            "b2_n_matched": len(b2_matches),
            "b2_coverage_pct": round(100.0 * len(b2_matches) / max(1, len(q_pos_items)), 2),
            "b2_matches": b2_matches,
            "b3_synthetic": b3_items,
        }

    atomic_write_json(out_path, result)
    atomic_write_csv(out_dir / "tables" / "b2_matching_balance.csv", list(balance_rows[0].keys()), balance_rows)
    return result
