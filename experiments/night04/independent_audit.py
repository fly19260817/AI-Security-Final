"""Phase Z Independent Audit for Night04 (zero imports from analysis/metrics; includes mandatory tamper self-test)."""

from __future__ import annotations

import csv
import json
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _standalone_tpr1(labels: np.ndarray, scores: np.ndarray) -> Tuple[float, int, int]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    fp_cap = int(math.floor(0.01 * n_neg + 1e-12))
    best_tp, best_fp = 0, 0
    for th in np.unique(s)[::-1]:
        pred = s >= th
        fp = int(np.sum(pred & (y == 0)))
        if fp <= fp_cap:
            tp = int(np.sum(pred & (y == 1)))
            if tp >= best_tp:
                best_tp, best_fp = tp, fp
        else:
            break
    return best_tp / n_pos, best_tp, best_fp


def _audit_once(root_dir: Path, override_npz: Dict[str, Path] | None = None) -> Dict[str, Any]:
    tables_dir = root_dir / "tables"
    runs_v = root_dir / "runs" / "V"
    runs_d = root_dir / "runs" / "D"
    override_npz = override_npz or {}

    checks: List[Dict[str, Any]] = []
    all_passed = True
    max_diff = 0.0

    # 1. Recompute Phase V primary contrasts directly from raw .npz files
    vp_path = tables_dir / "v_paired_contrasts.csv"
    if vp_path.exists():
        ref_v = {}
        with open(vp_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                ref_v[(r["model"], r["role"])] = r

        for model, role, ma, mb in (
            ("sd20", "time_primary", "H3L1_tstar", "H3L1_981"),
            ("sd20", "efficiency_primary", "F1_v3_981", "H3L1_981"),
        ):
            if (model, role) not in ref_v:
                continue
            ref = ref_v[(model, role)]
            ta, tb, msa, msb = [], [], [], []
            for b in range(12):
                key = f"V_{model}_b{b:02d}"
                p = override_npz.get(key, runs_v / f"{key}.npz")
                if not p.exists():
                    continue
                d = np.load(p, allow_pickle=False)
                if f"score__{ma}" not in d.files or f"score__{mb}" not in d.files:
                    continue
                y = d["labels"]
                t_a, _, _ = _standalone_tpr1(y, d[f"score__{ma}"])
                t_b, _, _ = _standalone_tpr1(y, d[f"score__{mb}"])
                ta.append(t_a); tb.append(t_b)
                msa.append(float(d[f"ms__{ma}"].mean()))
                msb.append(float(d[f"ms__{mb}"].mean()))
            if ta:
                recomp_pp = float((np.mean(ta) - np.mean(tb)) * 100.0)
                ref_pp = float(ref["delta_tpr1_pp"])
                err_pp = abs(recomp_pp - ref_pp)
                max_diff = max(max_diff, err_pp)
                ok = err_pp <= 1e-3
                if not ok:
                    all_passed = False
                checks.append({
                    "check_id": f"V_{model}_{role}_delta_tpr1_pp",
                    "recomputed": round(recomp_pp, 6), "reference": ref_pp,
                    "abs_diff": round(err_pp, 8), "tol": 1e-3, "passed": ok,
                })
                if role == "efficiency_primary":
                    recomp_lat = float((1.0 - np.mean(msa) / np.mean(msb)) * 100.0)
                    ref_lat = float(ref["lat_savings_pct"])
                    err_lat = abs(recomp_lat - ref_lat)
                    max_diff = max(max_diff, err_lat)
                    ok_l = err_lat <= 0.05
                    if not ok_l:
                        all_passed = False
                    checks.append({
                        "check_id": f"V_{model}_{role}_lat_savings_pct",
                        "recomputed": round(recomp_lat, 4), "reference": ref_lat,
                        "abs_diff": round(err_lat, 6), "tol": 0.05, "passed": ok_l,
                    })

        # 2. Verify dynamic route budget integrity on 2 blocks (F1_v3_981: exited=1 => probes=2,calls=1; exited=0 => probes=4,calls=3)
        for b in (0, 1):
            p = override_npz.get(f"V_sd20_b{b:02d}", runs_v / f"V_sd20_b{b:02d}.npz")
            if not p.exists():
                continue
            d = np.load(p, allow_pickle=False)
            if "exited__F1_v3_981" in d.files:
                ex = d["exited__F1_v3_981"]
                pr = d["probes__F1_v3_981"]
                ca = d["calls__F1_v3_981"]
                bad_exit = int(np.sum((ex == 1) & ((pr != 2) | (ca != 1))))
                bad_cont = int(np.sum((ex == 0) & ((pr != 4) | (ca != 3))))
                ok_rt = (bad_exit == 0 and bad_cont == 0)
                if not ok_rt:
                    all_passed = False
                checks.append({
                    "check_id": f"V_sd20_b{b:02d}_F1_v3_route_integrity",
                    "recomputed": bad_exit + bad_cont, "reference": 0,
                    "abs_diff": bad_exit + bad_cont, "tol": 0, "passed": ok_rt,
                })

    # 3. Independently verify external domain fixed-threshold alert rate (SEPARATE from labeled TPR/FPR!)
    dt_path = tables_dir / "d_external_transfer.csv"
    if dt_path.exists():
        ref_d = {}
        with open(dt_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["panel"] == "standard_m500" and float(r["alpha"]) == 0.01:
                    ref_d[(r["model"], r["cal_domain"], r["test_domain"], r["method"])] = r
        for t_dom in ("G", "D"):
            key_d = ("sd20", "old_nmem", t_dom, "H3L1_981")
            if key_d not in ref_d:
                continue
            c_blks = [np.load(runs_d / f"Dcal_old_nmem_sd20_b{b:02d}.npz", allow_pickle=False) for b in range(8) if (runs_d / f"Dcal_old_nmem_sd20_b{b:02d}.npz").exists()]
            t_blks = [np.load(runs_d / f"Dtest_{t_dom}_sd20_b{b:02d}.npz", allow_pickle=False) for b in range(6) if (runs_d / f"Dtest_{t_dom}_sd20_b{b:02d}.npz").exists()]
            if not c_blks or not t_blks:
                continue
            cal_sc = np.array([float(c_blks[i % len(c_blks)]["score__H3L1_981"][i]) for i in range(500)], dtype=np.float64)
            k = int(math.floor(0.01 * (len(cal_sc) + 1) + 1e-12))
            th = float(np.sort(cal_sc)[::-1][k - 1])
            rates = [float(np.mean(d["score__H3L1_981"] > th)) for d in t_blks]
            recomp_rate = float(np.mean(rates))
            ref_rate = float(ref_d[key_d]["mean_alert_rate"])
            err_r = abs(recomp_rate - ref_rate)
            max_diff = max(max_diff, err_r)
            ok_r = err_r <= 1e-5
            if not ok_r:
                all_passed = False
            checks.append({
                "check_id": f"D_sd20_old_to_{t_dom}_H3L1_alert_rate",
                "recomputed": round(recomp_rate, 6), "reference": ref_rate,
                "abs_diff": round(err_r, 8), "tol": 1e-5, "passed": ok_r,
            })

    return {"all_passed": all_passed, "max_abs_diff": max_diff, "n_checks": len(checks), "checks": checks}


def run_independent_audit_with_tamper_test(root_dir: Path) -> Dict[str, Any]:
    """Run Phase Z independent audit AND mandatory tamper self-test (Night04 §1.3.2)."""
    res = _audit_once(root_dir)

    # Mandatory tamper self-test: copy V_sd20_b00.npz to temp, flip scores of H3L1_tstar, verify audit FAILS!
    tamper_caught = None
    b0_src = root_dir / "runs" / "V" / "V_sd20_b00.npz"
    if b0_src.exists() and res["n_checks"] > 0:
        with tempfile.TemporaryDirectory() as td:
            tampered_p = Path(td) / "V_sd20_b00_tampered.npz"
            d = dict(np.load(b0_src, allow_pickle=False))
            if "score__H3L1_tstar" in d:
                d["score__H3L1_tstar"] = -d["score__H3L1_tstar"]  # deliberate tamper!
                np.savez(tampered_p, **d)
                res_t = _audit_once(root_dir, override_npz={"V_sd20_b00": tampered_p})
                tamper_caught = not bool(res_t["all_passed"])

    res["tamper_self_test_caught"] = tamper_caught
    if tamper_caught is False:
        res["all_passed"] = False

    tables_dir = root_dir / "tables"
    prov_dir = root_dir / "provenance"
    tables_dir.mkdir(parents=True, exist_ok=True)
    prov_dir.mkdir(parents=True, exist_ok=True)

    with open(tables_dir / "z_independent_audit.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check_id", "recomputed", "reference", "abs_diff", "tol", "passed"])
        w.writeheader()
        for r in res["checks"]:
            w.writerow(r)
        if tamper_caught is not None:
            w.writerow({
                "check_id": "tamper_self_test_deliberate_corruption_caught",
                "recomputed": int(bool(tamper_caught)), "reference": 1,
                "abs_diff": 0 if tamper_caught else 1, "tol": 0, "passed": bool(tamper_caught),
            })

    (prov_dir / "independent_audit.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    import sys
    out = run_independent_audit_with_tamper_test(Path(sys.argv[1]))
    print(json.dumps(out, indent=2))
