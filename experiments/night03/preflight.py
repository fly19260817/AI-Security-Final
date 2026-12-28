"""Phase P: Preflight verification, R2 known-answer recomputation, prompt/hash audits, and plan freezing."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from transformers import CLIPTokenizer

from anisotropy_mem.config import (
    MODEL_SPECS,
    PROMPTS_DIR,
    WEIGHTS_DIR,
    get_git_provenance,
    load_prompts,
    make_prompt_id,
    resolve_model_path,
)
from experiments.night02.bank import collect_r1_xT_hashes, load_block_bank
from experiments.night02.metrics import compute_method_scores
from experiments.night03.common import (
    GAMMA_BY_MODEL,
    PROJECT_ROOT,
    R1_DEFAULT_DIR,
    R2_DEFAULT_DIR,
    RNG_BASE_SEED,
    SPLIT_SALT,
    anon_prompt_key,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    build_deterministic_5fold_assignment,
    hash_directory_python_files,
    normalize_prompt_key,
    sha256_file,
    strict_load_json,
    tensor_col_hashes_np,
    utc_now_iso,
)
from experiments.night03.metrics import compute_binary_summary

R2_EXPECTED_PP: Dict[str, float] = {
    "sd20_H2L0_minus_H1L1": 14.6761,
    "sd14_H3L1_minus_H2L2": 2.0313,
    "sd20_H3L1_minus_H2L2": 5.1584,
}


def verify_r2_banks_and_recompute(
    r2_dir: Path,
    out_csv: Path,
    out_json: Path,
    tol_pp: float = 0.01,
) -> Dict[str, Any]:
    """Recompute all 16 complete R2 blocks per model, verify known answers, per_block table, and x_T uniqueness."""
    banks_dir = r2_dir / "banks"
    r2_per_block_csv = r2_dir / "tables" / "per_block.csv"
    if not banks_dir.exists():
        raise FileNotFoundError(f"R2 banks directory not found: {banks_dir}")

    # Load R2 per_block.csv for exact block-level cross-check
    r2_pb_map: Dict[Tuple[str, int, str], Dict[str, float]] = {}
    if r2_per_block_csv.exists():
        import csv
        with open(r2_per_block_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key = (row["model"], int(row["block"]), row["method"])
                r2_pb_map[key] = {
                    "mean_strict_tpr1": float(row["block_mean_strict_tpr1"]),
                    "mean_auc": float(row["block_mean_auc"]),
                }

    methods_to_check = [
        {"id": "H1L1", "high": 1, "low": 1, "aggregation": "mean"},
        {"id": "H2L0", "high": 2, "low": 0, "aggregation": "mean"},
        {"id": "H2L2", "high": 2, "low": 2, "aggregation": "mean"},
        {"id": "H3L1", "high": 3, "low": 1, "aggregation": "mean"},
        {"id": "H4L0", "high": 4, "low": 0, "aggregation": "mean"},
    ]

    r2_xT_hashes: Dict[str, Set[str]] = {"sd14": set(), "sd20": set()}
    block_means: Dict[Tuple[str, str], List[float]] = {}
    block_aucs: Dict[Tuple[str, str], List[float]] = {}
    errors: List[str] = []
    max_pb_tpr_err = 0.0
    max_pb_auc_err = 0.0
    check_rows: List[Dict[str, Any]] = []

    for model in ("sd20", "sd14"):
        spec = MODEL_SPECS[model]
        gamma = GAMMA_BY_MODEL[model]
        exp_mem_ids = [make_prompt_id(p) for p in load_prompts(spec.mem_prompts)]
        exp_nmem_ids = [make_prompt_id(p) for p in load_prompts(spec.nmem_prompts)]
        exp_ids = exp_mem_ids + exp_nmem_ids
        exp_labels = np.array([1] * len(exp_mem_ids) + [0] * len(exp_nmem_ids), dtype=np.int64)

        for b in range(16):
            bp = banks_dir / f"{model}_b{b:02d}.npz"
            mp = banks_dir / f"{model}_b{b:02d}.meta.json"
            if not bp.exists() or not mp.exists():
                errors.append(f"missing_r2_bank:{model}_b{b:02d}")
                continue
            meta = strict_load_json(mp)
            if not bool(meta.get("both_replay_valid", False)):
                errors.append(f"r2_bank_not_replay_valid:{model}_b{b:02d}")
                continue
            bk = load_block_bank(bp)
            if [str(x) for x in bk["sample_ids"]] != exp_ids:
                errors.append(f"r2_sample_id_mismatch:{model}_b{b:02d}")
                continue
            if not np.array_equal(bk["labels"], exp_labels):
                errors.append(f"r2_labels_mismatch:{model}_b{b:02d}")
                continue

            hashes = tensor_col_hashes_np(bk["x_T"])
            if len(set(hashes)) != 8:
                errors.append(f"r2_duplicate_xT_within_block:{model}_b{b:02d}")
            overlap = r2_xT_hashes[model].intersection(hashes)
            if overlap:
                errors.append(f"r2_duplicate_xT_across_blocks:{model}_b{b:02d}:{len(overlap)}")
            r2_xT_hashes[model].update(hashes)

            for m in methods_to_check:
                mid = m["id"]
                tprs = []
                aucs = []
                for r in range(8):
                    sc, _ = compute_method_scores(bk["N"], bk["C"], m, r, gamma)
                    bm = compute_binary_summary(bk["labels"], sc, target_fpr=0.01)
                    tprs.append(bm["strict_tpr"])
                    aucs.append(bm["auc"])
                m_tpr = float(np.mean(tprs))
                m_auc = float(np.mean(aucs))
                block_means.setdefault((model, mid), []).append(m_tpr)
                block_aucs.setdefault((model, mid), []).append(m_auc)

                ref = r2_pb_map.get((model, b, mid))
                if ref is not None:
                    e_tpr = abs(m_tpr - ref["mean_strict_tpr1"])
                    e_auc = abs(m_auc - ref["mean_auc"])
                    max_pb_tpr_err = max(max_pb_tpr_err, e_tpr)
                    max_pb_auc_err = max(max_pb_auc_err, e_auc)
                    if e_tpr > 1e-6 or e_auc > 1e-6:
                        errors.append(f"r2_per_block_mismatch:{model}_b{b:02d}_{mid}:tpr={e_tpr:.2e}:auc={e_auc:.2e}")

    # Known-answer checks
    contrasts = [
        ("sd20_H2L0_minus_H1L1", "sd20", "H2L0", "H1L1"),
        ("sd14_H3L1_minus_H2L2", "sd14", "H3L1", "H2L2"),
        ("sd20_H3L1_minus_H2L2", "sd20", "H3L1", "H2L2"),
    ]
    for cname, model, m_a, m_b in contrasts:
        va = np.array(block_means.get((model, m_a), []), dtype=np.float64)
        vb = np.array(block_means.get((model, m_b), []), dtype=np.float64)
        if va.size != 16 or vb.size != 16:
            errors.append(f"incomplete_r2_blocks:{cname}:got={va.size}/{vb.size}")
            continue
        meas_pp = float((va - vb).mean() * 100.0)
        exp_pp = R2_EXPECTED_PP[cname]
        diff_pp = abs(meas_pp - exp_pp)
        ok = diff_pp <= tol_pp
        if not ok:
            errors.append(f"known_answer_mismatch:{cname}:meas={meas_pp:.4f}:exp={exp_pp:.4f}")
        check_rows.append({
            "check_id": cname,
            "model": model,
            "method_a": m_a,
            "method_b": m_b,
            "n_blocks": int(va.size),
            "measured_diff_pp": round(meas_pp, 6),
            "expected_diff_pp": exp_pp,
            "abs_diff_pp": round(diff_pp, 6),
            "tol_pp": tol_pp,
            "passed": ok,
        })

    atomic_write_csv(
        out_csv,
        ["check_id", "model", "method_a", "method_b", "n_blocks", "measured_diff_pp", "expected_diff_pp", "abs_diff_pp", "tol_pp", "passed"],
        check_rows,
    )
    summary = {
        "utc": utc_now_iso(),
        "r2_dir": str(r2_dir),
        "passed": len(errors) == 0,
        "errors": errors,
        "max_per_block_tpr_abs_err": max_pb_tpr_err,
        "max_per_block_auc_abs_err": max_pb_auc_err,
        "r2_xT_counts": {k: len(v) for k, v in r2_xT_hashes.items()},
        "checks": check_rows,
    }
    atomic_write_json(out_json, summary)
    return {
        "summary": summary,
        "r2_xT_hashes": {k: sorted(v) for k, v in r2_xT_hashes.items()},
    }


def _tokenizer_lengths_and_truncated_keys(model_key: str, prompts: Sequence[str]) -> Tuple[List[int], List[bool], List[str]]:
    """Compute untruncated token lengths and truncated-77 token sequence hashes using local CLIPTokenizer."""
    spec = MODEL_SPECS[model_key]
    tok_dir = Path(resolve_model_path(spec)) / "tokenizer"
    tok = CLIPTokenizer.from_pretrained(str(tok_dir))
    max_len = int(tok.model_max_length)
    lengths: List[int] = []
    truncated: List[bool] = []
    trunc_keys: List[str] = []
    # Quietly tokenize without emitting max-length warnings by encoding ids via internal call
    for p in prompts:
        ids_full = tok.encode(p, add_special_tokens=True, truncation=False)
        lengths.append(len(ids_full))
        truncated.append(len(ids_full) > max_len)
        ids_trunc = tok.encode(p, add_special_tokens=True, truncation=True, max_length=max_len)
        trunc_keys.append(",".join(str(x) for x in ids_trunc))
    return lengths, truncated, trunc_keys


def audit_prompts_and_build_splits(
    out_manifest_json: Path,
    out_shared_csv: Path,
) -> Dict[str, Any]:
    """Audit SD14, SD20, RV51 prompts; build exact shared-prompt mapping and deterministic 5-fold splits."""
    sd1_mem = load_prompts(MODEL_SPECS["sd14"].mem_prompts)
    sd1_nmem = load_prompts(MODEL_SPECS["sd14"].nmem_prompts)
    sd2_mem = load_prompts(MODEL_SPECS["sd20"].mem_prompts)
    sd2_nmem = load_prompts(MODEL_SPECS["sd20"].nmem_prompts)
    rv_mem = load_prompts(MODEL_SPECS["rv51"].mem_prompts)
    rv_nmem = load_prompts(MODEL_SPECS["rv51"].nmem_prompts)

    # Exact stripped case-sensitive keys
    k_sd1_mem = [normalize_prompt_key(p) for p in sd1_mem]
    k_sd1_nmem = [normalize_prompt_key(p) for p in sd1_nmem]
    k_sd2_mem = [normalize_prompt_key(p) for p in sd2_mem]
    k_sd2_nmem = [normalize_prompt_key(p) for p in sd2_nmem]
    k_rv_mem = [normalize_prompt_key(p) for p in rv_mem]
    k_rv_nmem = [normalize_prompt_key(p) for p in rv_nmem]

    # Verify uniqueness within each file
    assert len(set(k_sd1_mem)) == len(k_sd1_mem), "Duplicate in sd1_mem"
    assert len(set(k_sd1_nmem)) == len(k_sd1_nmem), "Duplicate in sd1_nmem"
    assert len(set(k_sd2_mem)) == len(k_sd2_mem), "Duplicate in sd2_mem"
    assert len(set(k_sd2_nmem)) == len(k_sd2_nmem), "Duplicate in sd2_nmem"
    assert len(set(k_rv_mem)) == len(k_rv_mem), "Duplicate in rv_mem"
    assert len(set(k_rv_nmem)) == len(k_rv_nmem), "Duplicate in rv_nmem"

    # Cross-class disjoint checks
    assert len(set(k_sd1_mem) & set(k_sd1_nmem)) == 0, "sd1 mem/nmem overlap"
    assert len(set(k_sd2_mem) & set(k_sd2_nmem)) == 0, "sd2 mem/nmem overlap"
    assert len(set(k_rv_mem) & set(k_rv_nmem)) == 0, "rv mem/nmem overlap"

    # Exact nmem order comparison SD14 vs SD20
    nmem_exact_same_order = (k_sd1_nmem == k_sd2_nmem)
    shared_nmem_set = set(k_sd1_nmem) & set(k_sd2_nmem)

    # Shared mem 1-to-1 join
    sd2_mem_pos = {k: i for i, k in enumerate(k_sd2_mem)}
    sd1_mem_pos = {k: i for i, k in enumerate(k_sd1_mem)}
    shared_mem_rows: List[Dict[str, Any]] = []
    for i1, k in enumerate(k_sd1_mem):
        if k in sd2_mem_pos:
            i2 = sd2_mem_pos[k]
            shared_mem_rows.append({
                "split": "mem",
                "anon_id": anon_prompt_key(k),
                "sample_id": make_prompt_id(k),
                "sd14_class_row": i1,
                "sd20_class_row": i2,
                "sd14_full_row": i1,
                "sd20_full_row": i2,
            })

    shared_nmem_rows: List[Dict[str, Any]] = []
    sd2_nmem_pos = {k: i for i, k in enumerate(k_sd2_nmem)}
    for i1, k in enumerate(k_sd1_nmem):
        if k in sd2_nmem_pos:
            i2 = sd2_nmem_pos[k]
            shared_nmem_rows.append({
                "split": "nmem",
                "anon_id": anon_prompt_key(k),
                "sample_id": make_prompt_id(k),
                "sd14_class_row": i1,
                "sd20_class_row": i2,
                "sd14_full_row": len(sd1_mem) + i1,
                "sd20_full_row": len(sd2_mem) + i2,
            })

    # Tokenizer audits
    sd1_mem_len, sd1_mem_tr, sd1_mem_tkey = _tokenizer_lengths_and_truncated_keys("sd14", sd1_mem)
    sd1_nmem_len, sd1_nmem_tr, sd1_nmem_tkey = _tokenizer_lengths_and_truncated_keys("sd14", sd1_nmem)
    sd2_mem_len, sd2_mem_tr, sd2_mem_tkey = _tokenizer_lengths_and_truncated_keys("sd20", sd2_mem)
    sd2_nmem_len, sd2_nmem_tr, sd2_nmem_tkey = _tokenizer_lengths_and_truncated_keys("sd20", sd2_nmem)

    # Attach tokenizer lengths to shared rows
    for r in shared_mem_rows:
        i1, i2 = r["sd14_class_row"], r["sd20_class_row"]
        r["sd14_tok_len"] = sd1_mem_len[i1]
        r["sd20_tok_len"] = sd2_mem_len[i2]
        r["sd14_truncated"] = sd1_mem_tr[i1]
        r["sd20_truncated"] = sd2_mem_tr[i2]
    for r in shared_nmem_rows:
        i1, i2 = r["sd14_class_row"], r["sd20_class_row"]
        r["sd14_tok_len"] = sd1_nmem_len[i1]
        r["sd20_tok_len"] = sd2_nmem_len[i2]
        r["sd14_truncated"] = sd1_nmem_tr[i1]
        r["sd20_truncated"] = sd2_nmem_tr[i2]

    all_shared_rows = shared_mem_rows + shared_nmem_rows
    atomic_write_csv(
        out_shared_csv,
        ["split", "anon_id", "sample_id", "sd14_class_row", "sd20_class_row", "sd14_full_row", "sd20_full_row", "sd14_tok_len", "sd20_tok_len", "sd14_truncated", "sd20_truncated"],
        all_shared_rows,
    )

    # Deterministic 5-fold splits (checking combined SD14+SD20 truncated token collision on shared nmem)
    nmem_combined_tkey = [f"{a}||{b}" for a, b in zip(sd1_nmem_tkey, sd2_nmem_tkey)]
    nmem_folds, nmem_fold_meta = build_deterministic_5fold_assignment(
        sd1_nmem, [make_prompt_id(p) for p in sd1_nmem], salt=SPLIT_SALT, n_folds=5, extra_collision_keys=nmem_combined_tkey
    )
    sd1_mem_folds, sd1_mem_fold_meta = build_deterministic_5fold_assignment(
        sd1_mem, [make_prompt_id(p) for p in sd1_mem], salt=SPLIT_SALT, n_folds=5, extra_collision_keys=sd1_mem_tkey
    )
    sd2_mem_folds, sd2_mem_fold_meta = build_deterministic_5fold_assignment(
        sd2_mem, [make_prompt_id(p) for p in sd2_mem], salt=SPLIT_SALT, n_folds=5, extra_collision_keys=sd2_mem_tkey
    )

    # RV51 overlap check
    rv_nmem_in_sd2_nmem = sum(1 for k in k_rv_nmem if k in set(k_sd2_nmem))
    rv_nmem_in_sd1_nmem = sum(1 for k in k_rv_nmem if k in set(k_sd1_nmem))
    rv_mem_in_sd1_mem = sum(1 for k in k_rv_mem if k in set(k_sd1_mem))
    rv_mem_in_sd2_mem = sum(1 for k in k_rv_mem if k in set(k_sd2_mem))

    manifest = {
        "utc": utc_now_iso(),
        "salt": SPLIT_SALT,
        "counts": {
            "sd14_mem": len(sd1_mem),
            "sd14_nmem": len(sd1_nmem),
            "sd20_mem": len(sd2_mem),
            "sd20_nmem": len(sd2_nmem),
            "rv51_mem": len(rv_mem),
            "rv51_nmem": len(rv_nmem),
            "shared_mem": len(shared_mem_rows),
            "shared_nmem": len(shared_nmem_rows),
            "sd14_unique_mem": len(sd1_mem) - len(shared_mem_rows),
            "sd20_unique_mem": len(sd2_mem) - len(shared_mem_rows),
            "nmem_exact_same_order": nmem_exact_same_order,
        },
        "rv51_overlap": {
            "rv_nmem_in_sd2_nmem": rv_nmem_in_sd2_nmem,
            "rv_nmem_in_sd1_nmem": rv_nmem_in_sd1_nmem,
            "rv_mem_in_sd1_mem": rv_mem_in_sd1_mem,
            "rv_mem_in_sd2_mem": rv_mem_in_sd2_mem,
        },
        "truncation_counts": {
            "sd14_mem_truncated": int(sum(sd1_mem_tr)),
            "sd14_nmem_truncated": int(sum(sd1_nmem_tr)),
            "sd20_mem_truncated": int(sum(sd2_mem_tr)),
            "sd20_nmem_truncated": int(sum(sd2_nmem_tr)),
            "shared_mem_any_truncated": int(sum(1 for r in shared_mem_rows if r["sd14_truncated"] or r["sd20_truncated"])),
            "shared_nmem_any_truncated": int(sum(1 for r in shared_nmem_rows if r["sd14_truncated"] or r["sd20_truncated"])),
        },
        "folds": {
            "shared_nmem": {"assignment": nmem_folds, "meta": nmem_fold_meta},
            "sd14_mem": {"assignment": sd1_mem_folds, "meta": sd1_mem_fold_meta},
            "sd20_mem": {"assignment": sd2_mem_folds, "meta": sd2_mem_fold_meta},
        },
        "shared_mem_indices": {
            "sd14_class_rows": [r["sd14_class_row"] for r in shared_mem_rows],
            "sd20_class_rows": [r["sd20_class_row"] for r in shared_mem_rows],
        },
        "unique_mem_indices": {
            "sd14_class_rows": [i for i in range(len(sd1_mem)) if k_sd1_mem[i] not in sd2_mem_pos],
            "sd20_class_rows": [i for i in range(len(sd2_mem)) if k_sd2_mem[i] not in sd1_mem_pos],
        },
        "prompt_files_sha256": {
            p.name: sha256_file(p)
            for p in sorted(PROMPTS_DIR.glob("*.txt"))
        },
    }
    atomic_write_json(out_manifest_json, manifest)
    return manifest


def build_frozen_jobs_list() -> List[Dict[str, Any]]:
    """Build deterministic frozen GPU job queue for Stage 1 (A) and Stage 2 (G1, E2, G2; F added after freeze)."""
    jobs: List[Dict[str, Any]] = []

    # Stage 1: Phase A (16 blocks per model, SD20 then SD14 interleaved by block so partial runs stay balanced)
    for b in range(16):
        order = "H2L2_then_H3L1" if (b % 2 == 0) else "H3L1_then_H2L2"
        seeds = [310000 + 10 * b + j for j in range(3)]
        for model in ("sd20", "sd14"):
            jobs.append({
                "stage": 1,
                "phase": "A",
                "job_id": f"A_{model}_b{b:02d}",
                "model": model,
                "block": b,
                "seeds": ",".join(str(s) for s in seeds),
                "methods": "H2L2,H3L1",
                "execution_order": order,
                "n_cols": 3,
                "priority": 1,
            })

    # Stage 1: Phase A native latency & VRAM benchmark
    for model in ("sd20", "sd14"):
        jobs.append({
            "stage": 1,
            "phase": "A_bench",
            "job_id": f"A_bench_{model}",
            "model": model,
            "block": 0,
            "seeds": "310000,310001,310002",
            "methods": "H2L2,H3L1",
            "execution_order": "interleaved_3rounds",
            "n_cols": 3,
            "priority": 1,
        })

    # Stage 2: Phase G1 (8 blocks per model, alternating models by block index)
    for b in range(8):
        seeds = [320000 + 10 * b + j for j in range(7)]
        for model in ("sd20", "sd14"):
            methods = "H7L1,H4L4,H4L0" if model == "sd20" else "H7L1,H4L4"
            order = "H4L4_first" if (b % 2 == 0) else "H7L1_first"
            jobs.append({
                "stage": 2,
                "phase": "G1",
                "job_id": f"G1_{model}_b{b:02d}",
                "model": model,
                "block": b,
                "seeds": ",".join(str(s) for s in seeds),
                "methods": methods,
                "execution_order": order,
                "n_cols": 7,
                "priority": 2,
            })

    for model in ("sd20", "sd14"):
        methods = "H7L1,H4L4,H4L0" if model == "sd20" else "H7L1,H4L4"
        jobs.append({
            "stage": 2,
            "phase": "G1_bench",
            "job_id": f"G1_bench_{model}",
            "model": model,
            "block": 0,
            "seeds": ",".join(str(320000 + j) for j in range(7)),
            "methods": methods,
            "execution_order": "interleaved_3rounds",
            "n_cols": 7,
            "priority": 2,
        })

    # Stage 2: Phase E2 (SD20 antithetic noise x vs -x, 4 blocks)
    for b in range(4):
        seeds = [330000 + 10 * b + j for j in range(2)]
        order = "indep_then_anti" if (b % 2 == 0) else "anti_then_indep"
        jobs.append({
            "stage": 2,
            "phase": "E2",
            "job_id": f"E2_sd20_b{b:02d}",
            "model": "sd20",
            "block": b,
            "seeds": ",".join(str(s) for s in seeds),
            "methods": "H2L0_xy,H2L0_x_negx",
            "execution_order": order,
            "n_cols": 2,
            "priority": 3,
        })

    # Stage 2: Phase G2 (RV51 external check, 8 blocks)
    for b in range(8):
        seeds = [350000 + 10 * b + j for j in range(4)]
        order = "H2L2_H3L1_H4L0" if (b % 2 == 0) else "H4L0_H3L1_H2L2"
        jobs.append({
            "stage": 2,
            "phase": "G2",
            "job_id": f"G2_rv51_b{b:02d}",
            "model": "rv51",
            "block": b,
            "seeds": ",".join(str(s) for s in seeds),
            "methods": "H2L2,H3L1,H4L0",
            "execution_order": order,
            "n_cols": 4,
            "priority": 4,
        })

    return jobs


def run_phase_p_preflight(
    root_dir: Path,
    r1_dir: Path = R1_DEFAULT_DIR,
    r2_dir: Path = R2_DEFAULT_DIR,
    stage1_hours: float = 12.0,
    stage2_hours: float = 12.0,
    disk_budget_gib: float = 80.0,
) -> Dict[str, Any]:
    """Execute Phase P: R2 verification, prior x_T hash collection, prompt/split audit, plan & provenance freeze."""
    prov_dir = root_dir / "provenance"
    tables_dir = root_dir / "tables"
    prov_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Recompute & verify R2
    r2_res = verify_r2_banks_and_recompute(
        r2_dir=r2_dir,
        out_csv=tables_dir / "p_r2_recompute_check.csv",
        out_json=prov_dir / "r2_recompute_check.json",
    )
    if not r2_res["summary"]["passed"]:
        raise RuntimeError(f"Phase P R2 known-answer verification FAILED: {r2_res['summary']['errors']}")

    # 2. Collect R1 + R2 prior x_T hashes
    r1_hashes = collect_r1_xT_hashes(r1_dir)
    prior_hashes = {
        "utc": utc_now_iso(),
        "r1_dir": str(r1_dir),
        "r2_dir": str(r2_dir),
        "sd14": sorted(set(r1_hashes.get("sd14", set())) | set(r2_res["r2_xT_hashes"].get("sd14", []))),
        "sd20": sorted(set(r1_hashes.get("sd20", set())) | set(r2_res["r2_xT_hashes"].get("sd20", []))),
        "rv51": [],
    }
    atomic_write_json(prov_dir / "prior_xT_hashes.json", prior_hashes)

    # 3. Prompt & 5-fold split audit
    split_manifest = audit_prompts_and_build_splits(
        out_manifest_json=root_dir / "split_manifest.json",
        out_shared_csv=tables_dir / "b_shared_prompt_mapping.csv",
    )

    # 4. Code & environment provenance
    gpu_info = {}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info = {
            "name": props.name,
            "total_memory_mib": round(props.total_memory / (1024 ** 2), 1),
            "cuda_version": torch.version.cuda,
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        }
    try:
        nvidia_driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        nvidia_driver = "unknown"

    env_prov = {
        "utc": utc_now_iso(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "gpu": gpu_info,
        "nvidia_driver": nvidia_driver,
        "git": get_git_provenance(PROJECT_ROOT),
        "code_sha256": {
            "night03": hash_directory_python_files(PROJECT_ROOT / "experiments" / "night03"),
            "anisotropy_mem": hash_directory_python_files(PROJECT_ROOT / "anisotropy_mem"),
        },
        "weights_present": {
            k: {
                "path": resolve_model_path(spec),
                "prediction_type_expected": spec.prediction_type,
                "gamma": GAMMA_BY_MODEL[k],
            }
            for k, spec in MODEL_SPECS.items()
        },
    }
    atomic_write_json(prov_dir / "env_and_code.json", env_prov)

    # 5. Freeze jobs.csv & plan.json
    jobs = build_frozen_jobs_list()
    atomic_write_csv(
        root_dir / "jobs.csv",
        ["stage", "phase", "job_id", "model", "block", "seeds", "methods", "execution_order", "n_cols", "priority"],
        jobs,
    )

    plan = {
        "version": "night03_v1",
        "frozen_utc": utc_now_iso(),
        "root_dir": str(root_dir),
        "r1_dir": str(r1_dir),
        "r2_dir": str(r2_dir),
        "budgets": {
            "stage1_hours": stage1_hours,
            "stage2_hours": stage2_hours,
            "total_hours": stage1_hours + stage2_hours,
            "disk_budget_gib": disk_budget_gib,
            "min_free_disk_gib": 30.0,
            "reserve_minutes_per_stage": 60.0,
        },
        "rng_base_seed": RNG_BASE_SEED,
        "split_salt": SPLIT_SALT,
        "global_protocol": {
            "dtype": "bfloat16",
            "scheduler": "DDIMScheduler(50 steps)",
            "t_high": 981,
            "t_low": 1,
            "score_mode": "exact",
            "alignment_mode": "x,c|x",
            "normalization": "none",
            "gamma": GAMMA_BY_MODEL,
            "rv51_gamma_note": "gamma=1.0 is local repository default convention; dynamic upstream equivalent reported separately.",
        },
        "primary_confirmatory": {
            "phase": "A",
            "contrast": "H3L1 - H2L2",
            "budget": 4,
            "models": ["sd20", "sd14"],
            "n_blocks_per_model": 16,
            "seed_formula": "310000 + 10*b + j (b=0..15, j=0..2, n=1 native init per col)",
            "primary_metric": "strict_tpr_1pct",
            "primary_ci_level": 0.975,
            "block_bootstrap_draws": 10000,
            "crossed_bootstrap_draws": 2000,
            "practical_rule": {
                "min_mean_tpr_gain_pp": 1.0,
                "max_auc_loss": 0.002,
                "max_e2e_median_latency_increase_pct": 5.0,
            },
        },
        "f_promotion_rules": {
            "priority_order": ["accuracy", "stability", "deployment", "efficiency"],
            "accuracy": {"min_mean_tpr_gain_pp": 1.0, "max_auc_loss": 0.002},
            "stability": {"min_p10_gain_pp": 2.0, "max_mean_tpr_loss_pp": 1.0},
            "deployment": {"min_fpr_mad_rel_reduction_pct": 20.0, "max_tpr_loss_pp": 1.0},
            "efficiency": {"min_latency_reduction_pct": 15.0, "max_tpr_loss_pp": 1.0},
            "max_promoted": 1,
        },
        "g1_non_inferiority": {
            "contrast": "SD20 H4L0 - H4L4",
            "tpr_tol_pp": 1.0,
            "auc_tol": 0.002,
            "min_latency_reduction_pct": 35.0,
        },
        "jobs_count": len(jobs),
        "jobs_sha256": sha256_file(root_dir / "jobs.csv"),
        "split_manifest_sha256": sha256_file(root_dir / "split_manifest.json"),
    }
    atomic_write_json(root_dir / "plan.json", plan)
    atomic_write_text(root_dir / "plan.sha256", sha256_file(root_dir / "plan.json") + "  plan.json\n")

    # Initialize decision_log.md if not present
    dlog = root_dir / "decision_log.md"
    if not dlog.exists():
        atomic_write_text(
            dlog,
            f"# Night03 Decision Log\n\n"
            f"- `{utc_now_iso()}` **[Phase P Frozen]**: R2 known-answer recomputation passed "
            f"(max per-block TPR err `{r2_res['summary']['max_per_block_tpr_abs_err']:.2e}`, "
            f"AUC err `{r2_res['summary']['max_per_block_auc_abs_err']:.2e}`). "
            f"Shared prompts verified: `shared_mem={split_manifest['counts']['shared_mem']}`, "
            f"`shared_nmem={split_manifest['counts']['shared_nmem']}` "
            f"(exact same order: `{split_manifest['counts']['nmem_exact_same_order']}`). "
            f"Frozen `plan.json` SHA-256: `{sha256_file(root_dir / 'plan.json')[:16]}`.\n",
        )

    return {
        "r2_check": r2_res["summary"],
        "split_manifest": split_manifest,
        "plan": plan,
    }
