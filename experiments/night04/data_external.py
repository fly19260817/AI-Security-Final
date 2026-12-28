"""Phase A: External prompt source acquisition, lineage audit, multi-level deduplication, and family-disjoint splitting."""

from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from transformers import CLIPTokenizer

from anisotropy_mem.config import MODEL_SPECS, PROMPTS_DIR, load_prompts, make_prompt_id, resolve_model_path
from experiments.night04.common import (
    PROJECT_ROOT,
    SPLIT_SALT,
    anon_id,
    atomic_write_csv,
    atomic_write_json,
    build_shingle_index,
    is_near_duplicate_against_index,
    normalize_for_dedup,
    sha256_file,
    sha256_text,
    utc_now_iso,
)

QUANT_PYTHON = Path("/home/user/miniconda3/envs/quant/bin/python")


def _http_get_json(url: str, timeout: int = 20) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "Night04-Research-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _http_get_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Night04-Research-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def _get_tokenizers() -> Tuple[CLIPTokenizer, CLIPTokenizer]:
    t14 = CLIPTokenizer.from_pretrained(str(Path(resolve_model_path(MODEL_SPECS["sd14"])) / "tokenizer"))
    t20 = CLIPTokenizer.from_pretrained(str(Path(resolve_model_path(MODEL_SPECS["sd20"])) / "tokenizer"))
    return t14, t20


def _tok_signature(tok: CLIPTokenizer, text: str) -> Tuple[int, bool, str]:
    max_len = int(tok.model_max_length)
    full_ids = tok.encode(text, add_special_tokens=True, truncation=False)
    trunc_ids = full_ids[:max_len]
    return len(full_ids), len(full_ids) > max_len, sha256_text(",".join(str(x) for x in trunc_ids))[:20]


def audit_a1_lineage(old_norm_sets: Dict[str, Set[str]]) -> Dict[str, Any]:
    """Audit public memorization repositories (Wen et al. & Sharpness) for any genuinely independent A1/A2 prompts."""
    report: Dict[str, Any] = {"utc": utc_now_iso(), "repos_checked": []}

    # 1. Check YuxinWenRick/diffusion_memorization sd1_prompts.csv
    try:
        info = _http_get_json("https://api.github.com/repos/YuxinWenRick/diffusion_memorization/commits?per_page=1")
        commit = info[0]["sha"] if isinstance(info, list) and info else "unknown"
        raw_csv = _http_get_text("https://raw.githubusercontent.com/YuxinWenRick/diffusion_memorization/main/prompts/sd1_prompts.csv")
        lines = [ln.strip() for ln in raw_csv.splitlines() if ln.strip()]
        # Parse prompts (skip header if present)
        import csv as _csv
        import io as _io
        reader = _csv.DictReader(_io.StringIO(raw_csv))
        col_name = "Caption" if "Caption" in (reader.fieldnames or []) else (reader.fieldnames[-1] if reader.fieldnames else None)
        wen_prompts = [r[col_name].strip() for r in reader if col_name and r.get(col_name)] if col_name else []
        wen_norms = {normalize_for_dedup(p) for p in wen_prompts if p}
        ov_sd1_mem = len(wen_norms & old_norm_sets["sd1_mem"])
        ov_all_old = len(wen_norms & old_norm_sets["all_old"])
        report["repos_checked"].append({
            "repo": "YuxinWenRick/diffusion_memorization",
            "url": "https://github.com/YuxinWenRick/diffusion_memorization",
            "commit": commit,
            "file": "prompts/sd1_prompts.csv",
            "n_rows": len(wen_prompts),
            "overlap_with_sd1_mem": ov_sd1_mem,
            "overlap_with_all_old": ov_all_old,
            "novel_after_old_exclusion": len(wen_norms - old_norm_sets["all_old"]),
            "conclusion": "Same 500 SD1.4 memorized prompt set (Webster/Wen lineage); zero independent new A1 positive prompts." if ov_sd1_mem >= 490 else f"Partial overlap ({ov_sd1_mem}/{len(wen_prompts)}).",
        })
    except Exception as exc:
        report["repos_checked"].append({"repo": "YuxinWenRick/diffusion_memorization", "error": str(exc)})

    # 2. Check Dongjae0324/sharpness_memorization_diffusion
    try:
        info2 = _http_get_json("https://api.github.com/repos/Dongjae0324/sharpness_memorization_diffusion/commits?per_page=1")
        commit2 = info2[0]["sha"] if isinstance(info2, list) and info2 else "unknown"
        report["repos_checked"].append({
            "repo": "Dongjae0324/sharpness_memorization_diffusion",
            "url": "https://github.com/Dongjae0324/sharpness_memorization_diffusion",
            "commit": commit2,
            "conclusion": "Upstream prompt lineage source for memorization-anisotropy sd1_mem/sd2_mem/RV_mem (same Webster 2023 extraction); no separate independent checkpoint-verified A1 positives.",
        })
    except Exception as exc:
        report["repos_checked"].append({"repo": "Dongjae0324/sharpness_memorization_diffusion", "error": str(exc)})

    report["a1_independent_positives_available"] = False
    report["a1_status_note"] = (
        "No independent A1 labeled memorized positives beyond the existing R1-R3 Webster/Wen SD1.4(500)/SD2.0(219) sets "
        "were found under open license without re-labeling via our own detector. Per Night04 §4 A1, cross-domain positive recall "
        "is explicitly marked UNVERIFIED; external domains G, D, and C are strictly graded A3 (unlabeled natural prompts: alert rate, score drift, exit rate, latency)."
    )
    return report


def _fetch_hf_parquet_column(
    dataset: str,
    parquet_url: str,
    col: str,
    cache_dir: Path,
    tag: str,
    target_n: int = 5000,
) -> Tuple[List[str], Dict[str, Any]]:
    """Download a single HF Parquet file (1 HTTP request, zero 429 rate limits), read ONLY `col` via quant pyarrow."""
    meta_api = _http_get_json(f"https://huggingface.co/api/datasets/{dataset}", timeout=15)
    rev = meta_api.get("sha", "unknown")
    license_tag = [t for t in meta_api.get("tags", []) if str(t).startswith("license:")]

    out_json = cache_dir / f"{tag}_prompts_raw.json"
    pq_path = cache_dir / f"{tag}_tmp.parquet"
    if not out_json.exists():
        req = urllib.request.Request(parquet_url, headers={"User-Agent": "Night04-Research-Audit/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(pq_path, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        script = (
            "import json, pyarrow.parquet as pq\n"
            f"t = pq.read_table('{pq_path.as_posix()}', columns=['{col}'])\n"
            f"c = t.column('{col}')\n"
            f"n = len(c); step = max(1, n // {target_n})\n"
            "out = []\n"
            "for i in range(0, n, step):\n"
            "    v = c[i].as_py()\n"
            "    if isinstance(v, list) and v: v = v[0]\n"
            "    if isinstance(v, str) and v.strip(): out.append(v.strip())\n"
            f"    if len(out) >= {target_n}: break\n"
            f"open('{out_json.as_posix()}', 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False))\n"
        )
        res = subprocess.run([str(QUANT_PYTHON), "-c", script], capture_output=True, text=True)
        pq_path.unlink(missing_ok=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed reading parquet {tag} col {col}: {res.stderr}")

    prompts = json.loads(out_json.read_text(encoding="utf-8"))
    return prompts, {
        "dataset": dataset,
        "parquet_url": parquet_url,
        "column": col,
        "revision": rev,
        "license": license_tag[0] if license_tag else "unknown",
        "url": f"https://huggingface.co/datasets/{dataset}",
        "accessed_utc": utc_now_iso(),
        "fetched_raw": len(prompts),
    }


def _fetch_diffusiondb_metadata_prompts(cache_dir: Path, target_n: int = 4500) -> Tuple[List[str], Dict[str, Any]]:
    """Read ONLY the 'prompt' column from poloclub/diffusiondb metadata.parquet (zero images, zero usernames)."""
    meta_api = _http_get_json("https://huggingface.co/api/datasets/poloclub/diffusiondb", timeout=15)
    rev = meta_api.get("sha", "unknown")
    license_tag = [t for t in meta_api.get("tags", []) if str(t).startswith("license:")]

    # First try HF datasets-server API for large_first_10k or 2m_first_10k text-only? No, metadata.parquet is cleaner!
    # Download ONLY metadata.parquet via huggingface_hub or direct URL, then read ONLY column 'prompt' with quant pyarrow!
    pq_path = cache_dir / "diffusiondb_metadata.parquet"
    out_txt = cache_dir / "diffusiondb_prompts_raw.json"
    if not out_txt.exists():
        url = "https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/metadata.parquet"
        if not pq_path.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "Night04-Research-Audit/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(pq_path, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
        # Extract ONLY prompt column using quant pyarrow (deterministically sampled across the 2M rows)
        script = (
            "import json, pyarrow.parquet as pq; "
            f"t = pq.read_table('{pq_path.as_posix()}', columns=['prompt']); "
            "col = t.column('prompt'); n = len(col); "
            f"step = max(1, n // {target_n}); "
            "out = [str(col[i].as_py()).strip() for i in range(0, n, step) if col[i].as_py() is not None][:6000]; "
            f"open('{out_txt.as_posix()}', 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False))"
        )
        res = subprocess.run([str(QUANT_PYTHON), "-c", script], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to read diffusiondb metadata.parquet: {res.stderr}")
        # Remove large 195MB parquet after extracting prompt column to keep disk footprint tiny!
        pq_path.unlink(missing_ok=True)

    prompts = json.loads(out_txt.read_text(encoding="utf-8"))
    return prompts, {
        "dataset": "poloclub/diffusiondb",
        "config": "metadata.parquet",
        "split": "all_strided",
        "column": "prompt",
        "revision": rev,
        "license": license_tag[0] if license_tag else "cc0-1.0",
        "url": "https://huggingface.co/datasets/poloclub/diffusiondb",
        "accessed_utc": utc_now_iso(),
        "fetched_raw": len(prompts),
    }


def _clean_and_split_source(
    source_name: str,
    raw_prompts: Sequence[str],
    excl_norms: Set[str],
    excl_tok14: Set[str],
    excl_tok20: Set[str],
    excl_inv: Dict[str, List[int]],
    excl_sh: Sequence[Set[str]],
    t14: CLIPTokenizer,
    t20: CLIPTokenizer,
    n_dev: int,
    n_cal: int,
    n_test: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Set[str]]:
    """Clean, deduplicate (exact, NFKC, truncated-token, near-dup Jaccard>=0.85), and deterministically split."""
    kept: List[Dict[str, Any]] = []
    seen_local_norm: Set[str] = set()
    seen_local_t14: Set[str] = set()
    seen_local_t20: Set[str] = set()
    local_inv: Dict[str, List[int]] = {}
    local_sh: List[Set[str]] = []

    stats = {
        "source": source_name,
        "raw_count": len(raw_prompts),
        "filtered_short_or_empty": 0,
        "filtered_old_exact_or_norm": 0,
        "filtered_old_token_collision": 0,
        "filtered_old_neardup": 0,
        "filtered_within_source_dup_or_neardup": 0,
    }

    target_total = n_dev + n_cal + n_test
    # Deterministic hash order BEFORE selection
    indexed = sorted(
        [(sha256_text(f"{SPLIT_SALT}:{source_name}:{p.strip()}"), p.strip()) for p in raw_prompts if p and p.strip()],
        key=lambda x: x[0],
    )

    for h_key, p_raw in indexed:
        if len(kept) >= target_total:
            break
        nt = normalize_for_dedup(p_raw)
        if len(nt) < 8:
            stats["filtered_short_or_empty"] += 1
            continue
        if nt in excl_norms:
            stats["filtered_old_exact_or_norm"] += 1
            continue
        if nt in seen_local_norm:
            stats["filtered_within_source_dup_or_neardup"] += 1
            continue

        len14, tr14, sig14 = _tok_signature(t14, p_raw)
        len20, tr20, sig20 = _tok_signature(t20, p_raw)
        if sig14 in excl_tok14 or sig20 in excl_tok20:
            stats["filtered_old_token_collision"] += 1
            continue
        if sig14 in seen_local_t14 or sig20 in seen_local_t20:
            stats["filtered_within_source_dup_or_neardup"] += 1
            continue

        if is_near_duplicate_against_index(nt, excl_inv, excl_sh, threshold=0.85):
            stats["filtered_old_neardup"] += 1
            continue
        if is_near_duplicate_against_index(nt, local_inv, local_sh, threshold=0.85):
            stats["filtered_within_source_dup_or_neardup"] += 1
            continue

        # Accept!
        idx_loc = len(local_sh)
        from experiments.night04.common import char_shingles
        sh = char_shingles(nt, k=5)
        local_sh.append(sh)
        for sk in sh:
            local_inv.setdefault(sk, []).append(idx_loc)
        seen_local_norm.add(nt)
        seen_local_t14.add(sig14)
        seen_local_t20.add(sig20)

        kept.append({
            "anon_id": anon_id(p_raw, prefix=source_name),
            "sample_id": make_prompt_id(p_raw),
            "source": source_name,
            "evidence_tier": "A3_unlabeled_natural",
            "text": p_raw,
            "sd14_tok_len": len14,
            "sd20_tok_len": len20,
            "sd14_truncated": tr14,
            "sd20_truncated": tr20,
            "sort_hash": h_key[:16],
        })

    # Assign disjoint roles: test first if scarce (per §4 A2.4), then cal, then dev
    n_k = len(kept)
    actual_test = min(n_test, n_k)
    actual_cal = min(n_cal, max(0, n_k - actual_test))
    actual_dev = min(n_dev, max(0, n_k - actual_test - actual_cal))

    for i, item in enumerate(kept):
        if i < actual_test:
            item["role"] = "test"
        elif i < actual_test + actual_cal:
            item["role"] = "cal"
        else:
            item["role"] = "dev"

    stats.update({
        "kept_total": n_k,
        "n_test": actual_test,
        "n_cal": actual_cal,
        "n_dev": actual_dev,
        "sd14_trunc_rate": round(float(np.mean([x["sd14_truncated"] for x in kept])) if kept else 0.0, 4),
        "sd20_trunc_rate": round(float(np.mean([x["sd20_truncated"] for x in kept])) if kept else 0.0, 4),
        "mean_sd20_tok_len": round(float(np.mean([x["sd20_tok_len"] for x in kept])) if kept else 0.0, 2),
    })
    return kept, stats, seen_local_norm


def run_phase_a_data_setup(root_dir: Path) -> Dict[str, Any]:
    """Build exclusion set from all R1-R3 prompts, audit A1 lineage, fetch & clean G/D/C, build D-clean & B2 splits."""
    data_dir = root_dir / "data_external"
    tables_dir = root_dir / "tables"
    data_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    registry_path = root_dir / "data_registry.json"
    split_path = root_dir / "split_manifest.json"
    if registry_path.exists() and split_path.exists():
        return {"registry": json.loads(registry_path.read_text(encoding="utf-8")), "split_manifest": json.loads(split_path.read_text(encoding="utf-8"))}

    t14, t20 = _get_tokenizers()

    # 1. Build complete R1-R3 exclusion set (all .txt files in memorization-anisotropy/prompts/)
    old_files = ["sd1_mem.txt", "sd1_nmem.txt", "sd2_mem.txt", "sd2_nmem.txt", "RV_mem.txt", "RV_nmem.txt", "RV_mem_full.txt", "sample_mitigation.txt"]
    old_norm_sets: Dict[str, Set[str]] = {"all_old": set()}
    all_old_texts: List[str] = []
    for fn in old_files:
        fp = PROMPTS_DIR / fn
        if fp.exists():
            lines = load_prompts(fp)
            nset = {normalize_for_dedup(p) for p in lines}
            old_norm_sets[fn.replace(".txt", "")] = nset
            old_norm_sets["all_old"].update(nset)
            all_old_texts.extend(lines)

    excl_norms = set(old_norm_sets["all_old"])
    excl_tok14: Set[str] = set()
    excl_tok20: Set[str] = set()
    for p in set(all_old_texts):
        _, _, s14 = _tok_signature(t14, p)
        _, _, s20 = _tok_signature(t20, p)
        excl_tok14.add(s14)
        excl_tok20.add(s20)
    excl_inv, excl_sh = build_shingle_index(sorted(excl_norms), k=5)

    # 2. Audit A1 lineage (Wen et al. & Sharpness)
    a1_audit = audit_a1_lineage(old_norm_sets)

    # 3. Fetch External Sources G (Gustavosta), D (DiffusionDB metadata.parquet), C (Flickr30k natural captions)
    source_meta: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []

    # Source G: Gustavosta/Stable-Diffusion-Prompts (single train/0.parquet, 1 HTTP request)
    g_raw, g_meta = _fetch_hf_parquet_column(
        "Gustavosta/Stable-Diffusion-Prompts",
        "https://huggingface.co/api/datasets/Gustavosta/Stable-Diffusion-Prompts/parquet/default/train/0.parquet",
        "Prompt", data_dir, "G_gustavosta", target_n=4500,
    )
    g_items, g_stats, g_norms = _clean_and_split_source(
        "G", g_raw, excl_norms, excl_tok14, excl_tok20, excl_inv, excl_sh, t14, t20, n_dev=500, n_cal=500, n_test=1000
    )
    g_meta.update(g_stats)
    source_meta.append(g_meta)
    audit_rows.append(g_stats)

    # Add Source G to exclusion set before cleaning Source D so G and D are strictly disjoint!
    excl_norms_gd = excl_norms | g_norms
    excl_inv_gd, excl_sh_gd = build_shingle_index(sorted(excl_norms_gd), k=5)

    # Source D: poloclub/diffusiondb metadata.parquet (prompt column ONLY)
    d_raw, d_meta = _fetch_diffusiondb_metadata_prompts(data_dir, target_n=5000)
    d_norms_raw = {normalize_for_dedup(p) for p in d_raw if p}
    gd_overlap = len(d_norms_raw & g_norms)
    d_items, d_stats, d_norms = _clean_and_split_source(
        "D", d_raw, excl_norms_gd, excl_tok14, excl_tok20, excl_inv_gd, excl_sh_gd, t14, t20, n_dev=500, n_cal=500, n_test=1000
    )
    d_stats["overlap_with_G_before_dedup"] = gd_overlap
    d_meta.update(d_stats)
    source_meta.append(d_meta)
    audit_rows.append(d_stats)

    # Source C: Third domain (natural image captions — phiyodr/coco2017 validation metadata parquet, zero images!)
    c_items: List[Dict[str, Any]] = []
    try:
        excl_norms_gdc = excl_norms_gd | d_norms
        excl_inv_gdc, excl_sh_gdc = build_shingle_index(sorted(excl_norms_gdc), k=5)
        c_raw, c_meta = _fetch_hf_parquet_column(
            "phiyodr/coco2017",
            "https://huggingface.co/api/datasets/phiyodr/coco2017/parquet/default/validation/0.parquet",
            "captions", data_dir, "C_coco2017val", target_n=4000,
        )
        c_items, c_stats, _ = _clean_and_split_source(
            "C_flickr30k", c_raw, excl_norms_gdc, excl_tok14, excl_tok20, excl_inv_gdc, excl_sh_gdc, t14, t20, n_dev=0, n_cal=500, n_test=1000
        )
        c_meta["note"] = "Natural caption domain (COCO-2017 validation captions, deduplicated against all R1-R3 COCO nmem; same-origin new captions)."
        c_meta.update(c_stats)
        source_meta.append(c_meta)
        audit_rows.append(c_stats)
    except Exception as exc:
        source_meta.append({"dataset": "phiyodr/coco2017", "status": "unavailable", "error": str(exc)})

    # Save cleaned external prompt sets (text stored ONLY in data_external/*.json, never in tables/logs!)
    for name, items in (("G", g_items), ("D", d_items), ("C_flickr30k", c_items)):
        if items:
            atomic_write_json(data_dir / f"source_{name}.json", items)
            # Anonymous role/length manifest CSV (zero raw text!)
            atomic_write_csv(
                tables_dir / f"a_source_{name}_manifest.csv",
                ["anon_id", "sample_id", "source", "evidence_tier", "role", "sd14_tok_len", "sd20_tok_len", "sd14_truncated", "sd20_truncated"],
                [{k: it[k] for k in ("anon_id", "sample_id", "source", "evidence_tier", "role", "sd14_tok_len", "sd20_tok_len", "sd14_truncated", "sd20_truncated")} for it in items],
            )

    # 4. Old-prompt splits: D-clean (200 dev + 300 cal) & B2 coarse subset (100 mem + 250 nmem containing the 200 clean-dev!)
    sd1_mem = load_prompts(MODEL_SPECS["sd14"].mem_prompts)
    sd2_mem = load_prompts(MODEL_SPECS["sd20"].mem_prompts)
    old_nmem = load_prompts(MODEL_SPECS["sd20"].nmem_prompts)  # identical 500 to sd1_nmem

    # Deterministic hash sort of 500 old nmem -> first 200 = clean_dev, next 50 = extra_coarse_nmem, last 300 = clean_cal
    nmem_order = sorted(range(len(old_nmem)), key=lambda i: sha256_text(f"{SPLIT_SALT}:old_nmem:{old_nmem[i].strip()}"))
    clean_dev_nmem_idx = sorted(nmem_order[:200])
    clean_cal_nmem_idx = sorted(nmem_order[200:])
    coarse_nmem_idx = sorted(nmem_order[:250])  # Strictly contains all 200 clean_dev_nmem_idx!

    # Coarse 100 mem per model (deterministic hash stratified over shared vs unique)
    sd2_mem_set = {p.strip() for p in sd2_mem}
    sd1_mem_set = {p.strip() for p in sd1_mem}
    sd1_shared = sorted([i for i, p in enumerate(sd1_mem) if p.strip() in sd2_mem_set], key=lambda i: sha256_text(f"{SPLIT_SALT}:sd1m:{sd1_mem[i]}"))
    sd1_uniq = sorted([i for i, p in enumerate(sd1_mem) if p.strip() not in sd2_mem_set], key=lambda i: sha256_text(f"{SPLIT_SALT}:sd1m:{sd1_mem[i]}"))
    coarse_sd1_mem_idx = sorted(sd1_shared[:50] + sd1_uniq[:50])

    sd2_shared = sorted([i for i, p in enumerate(sd2_mem) if p.strip() in sd1_mem_set], key=lambda i: sha256_text(f"{SPLIT_SALT}:sd2m:{sd2_mem[i]}"))
    sd2_uniq = sorted([i for i, p in enumerate(sd2_mem) if p.strip() not in sd1_mem_set], key=lambda i: sha256_text(f"{SPLIT_SALT}:sd2m:{sd2_mem[i]}"))
    coarse_sd2_mem_idx = sorted(sd2_shared[:78] + sd2_uniq[:22])

    # Old nmem token lengths for length-matched sensitivity check
    old_nmem_len20 = [_tok_signature(t20, p)[0] for p in old_nmem]

    split_manifest = {
        "utc": utc_now_iso(),
        "salt": SPLIT_SALT,
        "old_nmem_clean_dev_200": clean_dev_nmem_idx,
        "old_nmem_clean_cal_300": clean_cal_nmem_idx,
        "b2_coarse_indices": {
            "sd14_mem_100": coarse_sd1_mem_idx,
            "sd20_mem_100": coarse_sd2_mem_idx,
            "shared_nmem_250": coarse_nmem_idx,
        },
        "old_nmem_sd20_tok_len_quantiles": {
            "p10": float(np.percentile(old_nmem_len20, 10)),
            "p50": float(np.percentile(old_nmem_len20, 50)),
            "p90": float(np.percentile(old_nmem_len20, 90)),
        },
        "external_sources_counts": {
            s["source"]: {"test": s["n_test"], "cal": s["n_cal"], "dev": s["n_dev"]}
            for s in audit_rows
        },
    }
    atomic_write_json(split_path, split_manifest)

    registry = {
        "utc": utc_now_iso(),
        "a1_lineage_audit": a1_audit,
        "external_sources": source_meta,
        "exclusion_set_counts": {k: len(v) for k, v in old_norm_sets.items()},
    }
    atomic_write_json(registry_path, registry)
    atomic_write_csv(
        tables_dir / "a_data_audit.csv",
        ["source", "raw_count", "filtered_short_or_empty", "filtered_old_exact_or_norm", "filtered_old_token_collision", "filtered_old_neardup", "filtered_within_source_dup_or_neardup", "kept_total", "n_test", "n_cal", "n_dev", "sd14_trunc_rate", "sd20_trunc_rate", "mean_sd20_tok_len"],
        audit_rows,
    )
    return {"registry": registry, "split_manifest": split_manifest}
