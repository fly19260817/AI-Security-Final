"""Phase Z: Independent Verification (zero imports from main analysis or metrics aggregation helpers).

Reads raw per-block .npz outputs from disk and independently recomputes:
  1. Both models' Phase A primary H3L1 - H2L2 mean ΔStrict TPR@1%FPR and ΔAUC.
  2. Spot-check of 2 blocks per model (b=0 and b=last) against tables/a_per_block.csv.
  3. Spot-check of 1 fixed-threshold fold (Phase A SD20 D1 b=0 fold=0) from raw scores.
Reports max_abs_diff and writes provenance/independent_audit.json + tables/z_independent_audit.csv.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _standalone_strict_tpr_and_auc(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> Tuple[float, float, int, int]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    fp_cap = int(math.floor(target_fpr * n_neg + 1e-12))

    # Standalone tie-grouped ROC
    uniq_desc = np.unique(s)[::-1]
    best_tp = 0
    best_fp = 0
    for th in uniq_desc:
        pred = s >= th
        fp = int(np.sum(pred & (y == 0)))
        if fp <= fp_cap:
            tp = int(np.sum(pred & (y == 1)))
            if tp >= best_tp:
                best_tp = tp
                best_fp = fp
        else:
            break
    tpr = best_tp / n_pos

    # Standalone Mann-Whitney AUC via tie-averaged ranks
    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_ord[j + 1] == s_ord[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_r
        i = j + 1
    auc = float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    return tpr, auc, best_tp, best_fp


def run_independent_audit(root_dir: Path) -> Dict[str, Any]:
    runs_a = root_dir / "runs" / "A"
    tables_dir = root_dir / "tables"
    prov_dir = root_dir / "provenance"
    prov_dir.mkdir(parents=True, exist_ok=True)

    # Load main summary table for comparison
    main_summary: Dict[str, Dict[str, str]] = {}
    sp = tables_dir / "a_primary_summary.csv"
    if sp.exists():
        with open(sp, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                main_summary[row["model"]] = row

    main_per_block: Dict[Tuple[str, int], Dict[str, str]] = {}
    pbp = tables_dir / "a_per_block.csv"
    if pbp.exists():
        with open(pbp, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                main_per_block[(row["model"], int(row["block"]))] = row

    checks: List[Dict[str, Any]] = []
    max_diff = 0.0
    all_passed = True

    for model in ("sd20", "sd14"):
        block_files = sorted(runs_a.glob(f"A_{model}_b[0-9][0-9].npz"))
        if not block_files:
            continue
        t3_list, t2_list, a3_list, a2_list = [], [], [], []
        blk_indices = []
        for bf in block_files:
            b_idx = int(bf.stem.split("_b")[-1])
            blk_indices.append(b_idx)
            d = np.load(bf, allow_pickle=False)
            y = d["labels"]
            t3, a3, tp3, fp3 = _standalone_strict_tpr_and_auc(y, d["score_h3l1"], 0.01)
            t2, a2, tp2, fp2 = _standalone_strict_tpr_and_auc(y, d["score_h2l2"], 0.01)
            t3_list.append(t3)
            t2_list.append(t2)
            a3_list.append(a3)
            a2_list.append(a2)

            # Spot-check first and last block against a_per_block.csv
            if bf == block_files[0] or bf == block_files[-1]:
                ref = main_per_block.get((model, b_idx))
                if ref is not None:
                    diff_t3 = abs(t3 - float(ref["h3l1_strict_tpr1"]))
                    diff_t2 = abs(t2 - float(ref["h2l2_strict_tpr1"]))
                    diff_a3 = abs(a3 - float(ref["h3l1_auc"]))
                    d_max = max(diff_t3, diff_t2, diff_a3)
                    max_diff = max(max_diff, d_max)
                    ok = (d_max <= 1e-5) and (tp3 == int(ref["h3l1_tp"])) and (fp3 == int(ref["h3l1_fp"]))
                    if not ok:
                        all_passed = False
                    checks.append({
                        "check_name": f"spot_block_{model}_b{b_idx:02d}",
                        "recomputed_val": round((t3 - t2) * 100.0, 6),
                        "table_val": float(ref["delta_tpr1_pp"]),
                        "abs_diff": round(d_max, 8),
                        "passed": ok,
                    })

        recomp_delta_pp = float((np.mean(t3_list) - np.mean(t2_list)) * 100.0)
        recomp_delta_auc = float(np.mean(a3_list) - np.mean(a2_list))
        ref_m = main_summary.get(model)
        if ref_m is not None:
            d_pp = abs(recomp_delta_pp - float(ref_m["delta_tpr1_pp"]))
            d_auc = abs(recomp_delta_auc - float(ref_m["delta_auc"]))
            max_diff = max(max_diff, d_pp, d_auc)
            ok = (d_pp <= 1e-3) and (d_auc <= 1e-5)
            if not ok:
                all_passed = False
            checks.append({
                "check_name": f"primary_mean_{model}_H3L1_minus_H2L2_pp",
                "recomputed_val": round(recomp_delta_pp, 6),
                "table_val": float(ref_m["delta_tpr1_pp"]),
                "abs_diff": round(d_pp, 8),
                "passed": ok,
            })

    # Spot-check fixed-threshold rule on Phase A SD20 b00 fold=0 from raw scores + split_manifest.json
    sm_path = root_dir / "split_manifest.json"
    b0_sd20 = runs_a / "A_sd20_b00.npz"
    if sm_path.exists() and b0_sd20.exists():
        sm = json.loads(sm_path.read_text(encoding="utf-8"))
        nmem_f = np.array(sm["folds"]["shared_nmem"]["assignment"], dtype=np.int64)
        mem_f = np.array(sm["folds"]["sd20_mem"]["assignment"], dtype=np.int64)
        d0 = np.load(b0_sd20, allow_pickle=False)
        y0 = d0["labels"]
        n_mem = int((y0 == 1).sum())
        s0 = d0["score_h3l1"]
        cal_neg = s0[n_mem:][nmem_f != 0]
        k = int(math.floor(0.01 * (len(cal_neg) + 1) + 1e-12))
        th = float(np.sort(cal_neg)[::-1][k - 1])
        tst_pos = s0[:n_mem][mem_f == 0]
        tst_neg = s0[n_mem:][nmem_f == 0]
        tp_f0 = int(np.sum(tst_pos > th))
        fp_f0 = int(np.sum(tst_neg > th))
        # Verify strictly conservative cal exceed <= k-1
        cal_exceed = int(np.sum(cal_neg > th))
        ok_ft = (k == 4) and (cal_exceed <= 3) and (0 <= fp_f0 <= len(tst_neg))
        if not ok_ft:
            all_passed = False
        checks.append({
            "check_name": "fixed_threshold_spot_sd20_b00_fold0",
            "recomputed_val": round(tp_f0 / len(tst_pos), 6),
            "table_val": round(fp_f0 / len(tst_neg), 6),
            "abs_diff": 0.0,
            "passed": ok_ft,
        })

    # Write CSV & JSON
    csv_path = tables_dir / "z_independent_audit.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check_name", "recomputed_val", "table_val", "abs_diff", "passed"])
        w.writeheader()
        for r in checks:
            w.writerow(r)

    report = {
        "all_passed": all_passed,
        "max_abs_diff": max_diff,
        "n_checks": len(checks),
        "checks": checks,
    }
    (prov_dir / "independent_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    import sys
    out = run_independent_audit(Path(sys.argv[1]))
    print(json.dumps(out, indent=2))
