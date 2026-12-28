"""Unified CLI orchestrator for Night03 (Stage 1, Stage 2, CPU-only, dry-run, smoke, resume)."""

from __future__ import annotations

import argparse
import gc
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import torch

from anisotropy_mem.config import MODEL_SPECS, load_prompts, make_prompt_id
from experiments.night03.analysis_a_g_e2 import (
    analyze_phase_a,
    analyze_phase_e2,
    analyze_phase_g1,
    analyze_phase_g2,
)
from experiments.night03.analysis_bcd import (
    run_phase_b,
    run_phase_c,
    run_phase_d,
    run_phase_e1,
)
from experiments.night03.analysis_f import run_phase_f_screening
from experiments.night03.common import (
    PROJECT_ROOT,
    R1_DEFAULT_DIR,
    R2_DEFAULT_DIR,
    ExclusiveLock,
    HeartbeatManager,
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    dir_size_bytes,
    free_disk_gib,
    strict_load_json,
    utc_batch_id,
    utc_now_iso,
)
from experiments.night03.gpu_runner import (
    _load_and_verify_pipeline,
    _preencode_all_prompts,
    run_latency_benchmark,
    run_phase_a_block,
    run_phase_e2_block,
    run_phase_f_heldout_anchor_norm,
    run_phase_f_heldout_early_exit,
    run_phase_g1_block,
    run_phase_g2_block,
)
from experiments.night03.independent_audit import run_independent_audit
from experiments.night03.metrics import paired_block_bootstrap
from experiments.night03.preflight import run_phase_p_preflight
from experiments.night03.report import write_readme, write_summary_report

QUANT_PYTHON = Path("/home/user/miniconda3/envs/quant/bin/python")


def _load_forbidden_hashes(root_dir: Path) -> Dict[str, Set[str]]:
    p = root_dir / "provenance" / "prior_xT_hashes.json"
    d = strict_load_json(p)
    out = {k: set(v) for k, v in d.items() if isinstance(v, list)}
    # Also scan any already-completed Night03 meta.json files on resume
    for phase_dir in (root_dir / "runs").glob("*"):
        if not phase_dir.is_dir():
            continue
        for mp in phase_dir.glob("*.meta.json"):
            try:
                m = strict_load_json(mp)
                mdl = m.get("model")
                if mdl in out and isinstance(m.get("col_xT_hashes"), list):
                    out[mdl].update(m["col_xT_hashes"])
            except Exception:
                pass
    return out


def _budget_ok(deadline_epoch: float, reserve_min: float, root_dir: Path, disk_budget_gib: float) -> Tuple[bool, str]:
    rem_min = (deadline_epoch - time.time()) / 60.0
    if rem_min <= reserve_min:
        return False, f"time_budget_reserve_reached (remaining={rem_min:.1f}m <= reserve={reserve_min:.1f}m)"
    used_gib = dir_size_bytes(root_dir) / (1024.0 ** 3)
    if used_gib >= disk_budget_gib:
        return False, f"disk_budget_reached (used={used_gib:.2f}GiB >= {disk_budget_gib:.2f}GiB)"
    free_g = free_disk_gib(root_dir)
    if free_g < 30.0:
        return False, f"min_free_disk_reached (free={free_g:.2f}GiB < 30GiB)"
    return True, "ok"


def _run_plotting(root_dir: Path) -> None:
    py = str(QUANT_PYTHON) if QUANT_PYTHON.exists() else sys.executable
    cmd = [py, str(PROJECT_ROOT / "experiments" / "night03" / "plotting.py"), str(root_dir)]
    env = __import__("os").environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[WARN] plotting failed: {res.stderr}", flush=True)
    else:
        print(f"[PLOT] {res.stdout.strip()}", flush=True)


def _run_smoke(root_dir: Path, device: torch.device) -> None:
    print("[SMOKE] Running small 16+16 prompt smoke test on SD20 and SD14...", flush=True)
    forbidden = _load_forbidden_hashes(root_dir)
    for model in ("sd20", "sd14"):
        pipe, spec, pred_type, t_high, t_low = _load_and_verify_pipeline(model, device)
        mem = load_prompts(spec.mem_prompts, 16)
        nmem = load_prompts(spec.nmem_prompts, 16)
        prompts = mem + nmem
        ids = [make_prompt_id(p) for p in prompts]
        labels = np.array([1] * len(mem) + [0] * len(nmem), dtype=np.int64)
        uc, conds = _preencode_all_prompts(pipe, prompts, device)
        meta = run_phase_a_block(
            pipe, model, 0, [309990, 309991, 309992], "H2L2_then_H3L1",
            pred_type, t_high, t_low, prompts, ids, labels, uc, conds,
            set(forbidden[model]), root_dir / "runs" / "smoke", device,
            save_raw_32=True, smoke_mode=True,
        )
        pc = meta.get("parity_check_32") or {}
        print(f"[SMOKE] {model}: elapsed={meta['elapsed_sec']}s, parity_passed={pc.get('passed')}, max_diff={pc.get('max_abs_diff'):.2e}", flush=True)
        if not pc.get("passed", False):
            raise RuntimeError(f"Smoke parity check FAILED for {model}: {pc}")
        del pipe, conds
        gc.collect()
        torch.cuda.empty_cache()
    print("[SMOKE] ALL SMOKE CHECKS PASSED!", flush=True)


def run_stage1_gpu(root_dir: Path, hb: HeartbeatManager, deadline_epoch: float, disk_budget_gib: float, device: torch.device) -> None:
    """Stage 1 GPU: Phase A (16 blocks/model) + Phase A native latency benchmark."""
    ledger = root_dir / "ledger.jsonl"
    forbidden = _load_forbidden_hashes(root_dir)
    runs_a = root_dir / "runs" / "A"

    # Run per model keeping pipeline resident (saves 30 model reloads while maintaining balanced order within each model!)
    # Check if all 16 blocks for a model are already done
    for model in ("sd20", "sd14"):
        pending_blocks = [
            b for b in range(16)
            if not (runs_a / f"A_{model}_b{b:02d}.meta.json").exists()
        ]
        bench_csv = root_dir / "tables" / "a_latency_summary.csv"
        bench_done = False
        if bench_csv.exists():
            txt = bench_csv.read_text(encoding="utf-8")
            bench_done = (f"\n{model},H2L2," in txt and f"\n{model},H3L1," in txt)

        if not pending_blocks and bench_done:
            print(f"[Stage1] {model}: all 16 A blocks & latency bench already completed.", flush=True)
            continue

        ok, reason = _budget_ok(deadline_epoch, 60.0, root_dir, disk_budget_gib)
        if not ok:
            print(f"[Stage1] Stopping before {model}: {reason}", flush=True)
            break

        hb.update("A", f"loading_{model}", force=True)
        pipe, spec, pred_type, t_high, t_low = _load_and_verify_pipeline(model, device)
        mem = load_prompts(spec.mem_prompts)
        nmem = load_prompts(spec.nmem_prompts)
        prompts = mem + nmem
        ids = [make_prompt_id(p) for p in prompts]
        labels = np.array([1] * len(mem) + [0] * len(nmem), dtype=np.int64)
        uc, conds = _preencode_all_prompts(pipe, prompts, device)

        try:
            for b in pending_blocks:
                ok, reason = _budget_ok(deadline_epoch, 60.0, root_dir, disk_budget_gib)
                if not ok:
                    print(f"[Stage1] Budget pause at A_{model}_b{b:02d}: {reason}", flush=True)
                    break
                hb.update("A", f"A_{model}_b{b:02d}", force=True)
                seeds = [310000 + 10 * b + j for j in range(3)]
                order = "H2L2_then_H3L1" if (b % 2 == 0) else "H3L1_then_H2L2"
                meta = run_phase_a_block(
                    pipe, model, b, seeds, order, pred_type, t_high, t_low,
                    prompts, ids, labels, uc, conds, forbidden[model],
                    runs_a, device, save_raw_32=(b == 0), smoke_mode=False,
                )
                append_jsonl(ledger, {
                    "utc": utc_now_iso(), "phase": "A", "job_id": f"A_{model}_b{b:02d}",
                    "status": "completed", "elapsed_sec": meta["elapsed_sec"],
                    "delta_tpr1_pp": meta["metrics"]["delta_tpr1_pp"],
                    "peak_vram_mib": meta["peak_vram_mib"],
                })
                print(
                    f"[A] {model} b{b:02d} done ({meta['elapsed_sec']:.1f}s) | "
                    f"H2L2={meta['metrics']['H2L2']['strict_tpr']*100:.2f}% H3L1={meta['metrics']['H3L1']['strict_tpr']*100:.2f}% "
                    f"Δ={meta['metrics']['delta_tpr1_pp']:+.2f}pp",
                    flush=True,
                )
                if (b + 1) % 4 == 0:
                    analyze_phase_a(root_dir)

            # Latency benchmark for this model (uses b00 actual x_T)
            if not bench_done and (runs_a / f"A_{model}_b00.npz").exists():
                hb.update("A_bench", f"A_bench_{model}", force=True)
                b0_xt = torch.from_numpy(np.load(runs_a / f"A_{model}_b00.npz", allow_pickle=False)["x_T"])
                rows = run_latency_benchmark(
                    pipe, model, pred_type, t_high, t_low, prompts, ids, labels, b0_xt,
                    [{"id": "H2L2", "high": 2, "low": 2}, {"id": "H3L1", "high": 3, "low": 1}],
                    root_dir / "bench" / f"a_raw_{model}.csv",
                    root_dir / "bench" / f"a_summary_{model}.csv",
                    device,
                )
                # Merge both models into tables/a_latency_summary.csv
                merged = []
                for m_k in ("sd20", "sd14"):
                    sp = root_dir / "bench" / f"a_summary_{m_k}.csv"
                    if sp.exists():
                        import csv
                        with open(sp, "r", encoding="utf-8", newline="") as f:
                            merged.extend(list(csv.DictReader(f)))
                if merged:
                    atomic_write_csv(root_dir / "tables" / "a_latency_summary.csv", list(merged[0].keys()), merged)
                append_jsonl(ledger, {"utc": utc_now_iso(), "phase": "A_bench", "model": model, "status": "completed", "rows": rows})
                print(f"[A_bench] {model} done: " + ", ".join(f"{r['method']}={r['e2e_p50_ms']}ms" for r in rows), flush=True)
        finally:
            del pipe, conds
            gc.collect()
            torch.cuda.empty_cache()


def run_stage2_gpu(root_dir: Path, hb: HeartbeatManager, deadline_epoch: float, disk_budget_gib: float, device: torch.device) -> None:
    """Stage 2 GPU: G1 (B=8 + H4L0) -> E2 (antithetic) -> F held-out (if promoted) -> G2 (RV51)."""
    ledger = root_dir / "ledger.jsonl"
    forbidden = _load_forbidden_hashes(root_dir)

    # --- G1: 8 blocks per model, alternating models by block index (per §10) ---
    runs_g1 = root_dir / "runs" / "G1"
    for b in range(8):
        for model in ("sd20", "sd14"):
            if (runs_g1 / f"G1_{model}_b{b:02d}.meta.json").exists():
                continue
            ok, reason = _budget_ok(deadline_epoch, 60.0, root_dir, disk_budget_gib)
            if not ok:
                print(f"[Stage2] Budget pause before G1_{model}_b{b:02d}: {reason}", flush=True)
                return
            hb.update("G1", f"G1_{model}_b{b:02d}", force=True)
            pipe, spec, pred_type, t_high, t_low = _load_and_verify_pipeline(model, device)
            mem = load_prompts(spec.mem_prompts)
            nmem = load_prompts(spec.nmem_prompts)
            prompts = mem + nmem
            ids = [make_prompt_id(p) for p in prompts]
            labels = np.array([1] * len(mem) + [0] * len(nmem), dtype=np.int64)
            uc, conds = _preencode_all_prompts(pipe, prompts, device)
            try:
                seeds = [320000 + 10 * b + j for j in range(7)]
                order = "H4L4_first" if (b % 2 == 0) else "H7L1_first"
                meta = run_phase_g1_block(
                    pipe, model, b, seeds, order, pred_type, t_high, t_low,
                    prompts, ids, labels, uc, conds, forbidden[model], runs_g1, device,
                )
                append_jsonl(ledger, {"utc": utc_now_iso(), "phase": "G1", "job_id": f"G1_{model}_b{b:02d}", "status": "completed", "elapsed_sec": meta["elapsed_sec"]})
                print(f"[G1] {model} b{b:02d} done ({meta['elapsed_sec']:.1f}s)", flush=True)

                # Run G1 latency bench on b=0 while model is loaded!
                if b == 0 and not (root_dir / "bench" / f"g1_summary_{model}.csv").exists():
                    b0_xt = torch.from_numpy(np.load(runs_g1 / f"G1_{model}_b00.npz", allow_pickle=False)["x_T"])
                    mspecs = [{"id": "H7L1", "high": 7, "low": 1}, {"id": "H4L4", "high": 4, "low": 4}]
                    if model == "sd20":
                        mspecs.append({"id": "H4L0", "high": 4, "low": 0})
                    run_latency_benchmark(
                        pipe, model, pred_type, t_high, t_low, prompts, ids, labels, b0_xt, mspecs,
                        root_dir / "bench" / f"g1_raw_{model}.csv",
                        root_dir / "bench" / f"g1_summary_{model}.csv",
                        device,
                    )
                    merged = []
                    for m_k in ("sd20", "sd14"):
                        sp = root_dir / "bench" / f"g1_summary_{m_k}.csv"
                        if sp.exists():
                            import csv
                            with open(sp, "r", encoding="utf-8", newline="") as f:
                                merged.extend(list(csv.DictReader(f)))
                    if merged:
                        atomic_write_csv(root_dir / "tables" / "g1_latency_summary.csv", list(merged[0].keys()), merged)
            finally:
                del pipe, conds
                gc.collect()
                torch.cuda.empty_cache()
        if (b + 1) % 4 == 0:
            analyze_phase_g1(root_dir)
    analyze_phase_g1(root_dir)

    # --- E2: SD20 Antithetic noise x vs -x (4 blocks) ---
    runs_e2 = root_dir / "runs" / "E2"
    pending_e2 = [b for b in range(4) if not (runs_e2 / f"E2_sd20_b{b:02d}.meta.json").exists()]
    if pending_e2:
        ok, reason = _budget_ok(deadline_epoch, 60.0, root_dir, disk_budget_gib)
        if ok:
            pipe, spec, pred_type, t_high, t_low = _load_and_verify_pipeline("sd20", device)
            mem = load_prompts(spec.mem_prompts)
            nmem = load_prompts(spec.nmem_prompts)
            prompts = mem + nmem
            ids = [make_prompt_id(p) for p in prompts]
            labels = np.array([1] * len(mem) + [0] * len(nmem), dtype=np.int64)
            uc, conds = _preencode_all_prompts(pipe, prompts, device)
            try:
                for b in pending_e2:
                    ok, _ = _budget_ok(deadline_epoch, 60.0, root_dir, disk_budget_gib)
                    if not ok:
                        break
                    hb.update("E2", f"E2_sd20_b{b:02d}", force=True)
                    seeds = [330000 + 10 * b + j for j in range(2)]
                    order = "indep_then_anti" if (b % 2 == 0) else "anti_then_indep"
                    meta = run_phase_e2_block(
                        pipe, b, seeds, order, pred_type, t_high, t_low,
                        prompts, ids, labels, uc, conds, forbidden["sd20"], runs_e2, device,
                    )
                    append_jsonl(ledger, {"utc": utc_now_iso(), "phase": "E2", "job_id": f"E2_sd20_b{b:02d}", "status": "completed", "delta_tpr1_pp": meta["metrics"]["delta_tpr1_pp"]})
                    print(f"[E2] sd20 b{b:02d} done ({meta['elapsed_sec']:.1f}s) Δ={meta['metrics']['delta_tpr1_pp']:+.2f}pp", flush=True)
            finally:
                del pipe, conds
                gc.collect()
                torch.cuda.empty_cache()
            analyze_phase_e2(root_dir)

    # --- F Held-Out (if a candidate was promoted in F screening!) ---
    f_path = root_dir / "frozen_f_candidate.json"
    if f_path.exists():
        f_frozen = strict_load_json(f_path)
        if f_frozen.get("promoted") and f_frozen.get("winner"):
            wcfg = f_frozen["winner"]["config"]
            if wcfg["candidate"] == "F2_anchor_norm":
                f_model = wcfg["model"]
                k_anc = int(wcfg["K_anchor"])
                mode = str(wcfg["mode"])
                runs_f = root_dir / "runs" / "F_heldout"
                pending_f = [b for b in range(8) if not (runs_f / f"F_heldout_{f_model}_b{b:02d}.meta.json").exists()]
                if pending_f:
                    ok, _ = _budget_ok(deadline_epoch, 60.0, root_dir, disk_budget_gib)
                    if ok:
                        pipe, spec, pred_type, t_high, t_low = _load_and_verify_pipeline(f_model, device)
                        mem = load_prompts(spec.mem_prompts)
                        nmem = load_prompts(spec.nmem_prompts)
                        prompts = mem + nmem
                        ids = [make_prompt_id(p) for p in prompts]
                        labels = np.array([1] * len(mem) + [0] * len(nmem), dtype=np.int64)
                        uc, conds = _preencode_all_prompts(pipe, prompts, device)
                        try:
                            for b in pending_f:
                                ok, _ = _budget_ok(deadline_epoch, 60.0, root_dir, disk_budget_gib)
                                if not ok:
                                    break
                                hb.update("F_heldout", f"F_heldout_{f_model}_b{b:02d}", force=True)
                                seeds = [340000 + 10 * b + j for j in range(3)]
                                meta = run_phase_f_heldout_anchor_norm(
                                    pipe, f_model, b, seeds, pred_type, t_high, t_low,
                                    prompts, ids, labels, uc, conds, forbidden[f_model],
                                    k_anchor=k_anc, out_dir=runs_f, device=device,
                                )
                                append_jsonl(ledger, {"utc": utc_now_iso(), "phase": "F_heldout", "job_id": f"F_{f_model}_b{b:02d}", "status": "completed", "elapsed_sec": meta["elapsed_sec"]})
                                print(f"[F_heldout] {f_model} b{b:02d} done ({meta['elapsed_sec']:.1f}s) H3L1 ROC TPR={meta['metrics_h3l1_roc']['strict_tpr']*100:.2f}%", flush=True)
                        finally:
                            del pipe, conds
                            gc.collect()
                            torch.cuda.empty_cache()

                # Evaluate F2_anchor_norm on the 8 held-out native blocks (D2 ring cross-noise transfer, alpha=1%)
                from experiments.night03.metrics import calibrate_conservative_quantile_threshold, evaluate_fixed_threshold
                split_m = strict_load_json(root_dir / "split_manifest.json")
                nmem_folds = np.array(split_m["folds"]["shared_nmem"]["assignment"], dtype=np.int64)
                mem_folds = np.array(split_m["folds"][f"{f_model}_mem"]["assignment"], dtype=np.int64)
                S_ho = []
                labels_ho = None
                anc_secs = []
                for b in range(8):
                    npzp = runs_f / f"F_heldout_{f_model}_b{b:02d}.npz"
                    mp = runs_f / f"F_heldout_{f_model}_b{b:02d}.meta.json"
                    if npzp.exists() and mp.exists():
                        d = np.load(npzp, allow_pickle=False)
                        S_ho.append(d["score_h3l1"])
                        labels_ho = d["labels"]
                        anc_secs.append(strict_load_json(mp).get("anchor_onetime_est_sec", 0.0))
                if len(S_ho) >= 2 and labels_ho is not None:
                    S_mat = np.stack(S_ho, axis=0)
                    n_ho = S_mat.shape[0]
                    n_mem = int((labels_ho == 1).sum())
                    res_by_mode = {}
                    for eval_m in ("none", mode):
                        bt, bf = [], []
                        for bi in range(n_ho):
                            prev_bi = (bi - 1) % n_ho
                            tp = fp = npos = nneg = 0
                            for f in range(5):
                                cal_neg_idx = np.where(nmem_folds != f)[0]
                                tst_neg_mask = (nmem_folds == f)
                                tst_pos_mask = (mem_folds == f)
                                anc_idx = cal_neg_idx[:k_anc]
                                rest_cal_idx = cal_neg_idx[k_anc:]
                                if eval_m == "none":
                                    c_s = S_mat[prev_bi, n_mem + cal_neg_idx]
                                    t_p = S_mat[bi, :n_mem][tst_pos_mask]
                                    t_n = S_mat[bi, n_mem:][tst_neg_mask]
                                else:
                                    cal_anc = S_mat[prev_bi, n_mem + anc_idx]
                                    tst_anc = S_mat[bi, n_mem + anc_idx]
                                    c_s = S_mat[prev_bi, n_mem + rest_cal_idx] - cal_anc.mean()
                                    t_p = S_mat[bi, :n_mem][tst_pos_mask] - tst_anc.mean()
                                    t_n = S_mat[bi, n_mem:][tst_neg_mask] - tst_anc.mean()
                                cal = calibrate_conservative_quantile_threshold(c_s, alpha=0.01)
                                ts = np.concatenate([t_p, t_n])
                                tl = np.concatenate([np.ones(t_p.size, dtype=np.int64), np.zeros(t_n.size, dtype=np.int64)])
                                ev = evaluate_fixed_threshold(tl, ts, cal["threshold"], cal["predict_none"])
                                tp += ev["tp"]; fp += ev["fp"]; npos += ev["n_pos"]; nneg += ev["n_neg"]
                            bt.append(tp / npos)
                            bf.append(fp / nneg)
                        res_by_mode[eval_m] = (np.array(bt), np.array(bf))
                    base_t, base_f = res_by_mode["none"]
                    cand_t, cand_f = res_by_mode[mode]
                    base_mad = float(np.mean(np.abs(base_f - 0.01)))
                    cand_mad = float(np.mean(np.abs(cand_f - 0.01)))
                    mad_red_pct = ((base_mad - cand_mad) / base_mad * 100.0) if base_mad > 1e-12 else 0.0
                    bb_tpr = paired_block_bootstrap(cand_t, base_t, f"F_heldout_{f_model}_f2_tpr", n_boot=10000, scale=100.0)
                    bb_mad = paired_block_bootstrap(np.abs(cand_f - 0.01), np.abs(base_f - 0.01), f"F_heldout_{f_model}_f2_mad", n_boot=10000, scale=100.0)
                    atomic_write_csv(
                        root_dir / "tables" / "f_heldout_summary.csv",
                        ["model", "candidate", "variant", "n_blocks", "base_d2_tpr", "cand_d2_tpr", "delta_tpr_pp", "ci95_lo_pp", "ci95_hi_pp", "base_actual_fpr", "cand_actual_fpr", "base_fpr_mad", "cand_fpr_mad", "fpr_mad_rel_red_pct", "delta_mad_ci95_lo_pp", "delta_mad_ci95_hi_pp", "base_pct_gt2", "cand_pct_gt2", "anchor_onetime_sec", "anchor_probes_onetime"],
                        [{
                            "model": f_model, "candidate": wcfg["candidate"], "variant": wcfg["variant"], "n_blocks": n_ho,
                            "base_d2_tpr": round(float(base_t.mean()), 6), "cand_d2_tpr": round(float(cand_t.mean()), 6),
                            "delta_tpr_pp": round(bb_tpr["point_diff"], 4), "ci95_lo_pp": round(bb_tpr["ci95_lo"], 4), "ci95_hi_pp": round(bb_tpr["ci95_hi"], 4),
                            "base_actual_fpr": round(float(base_f.mean()), 6), "cand_actual_fpr": round(float(cand_f.mean()), 6),
                            "base_fpr_mad": round(base_mad, 6), "cand_fpr_mad": round(cand_mad, 6),
                            "fpr_mad_rel_red_pct": round(mad_red_pct, 2),
                            "delta_mad_ci95_lo_pp": round(bb_mad["ci95_lo"], 4), "delta_mad_ci95_hi_pp": round(bb_mad["ci95_hi"], 4),
                            "base_pct_gt2": round(float(np.mean(base_f > 0.02) * 100.0), 2),
                            "cand_pct_gt2": round(float(np.mean(cand_f > 0.02) * 100.0), 2),
                            "anchor_onetime_sec": round(float(np.mean(anc_secs)), 3),
                            "anchor_probes_onetime": k_anc * 4,
                        }],
                    )
            elif wcfg["candidate"] == "F1_early_exit":
                f_model = wcfg["model"]
                runs_f = root_dir / "runs" / "F_heldout"
                pending_f = [b for b in range(8) if not (runs_f / f"F_heldout_{f_model}_b{b:02d}.meta.json").exists()]
                if pending_f:
                    ok, _ = _budget_ok(deadline_epoch, 60.0, root_dir, disk_budget_gib)
                    if ok:
                        pipe, spec, pred_type, t_high, t_low = _load_and_verify_pipeline(f_model, device)
                        mem = load_prompts(spec.mem_prompts)
                        nmem = load_prompts(spec.nmem_prompts)
                        prompts = mem + nmem
                        ids = [make_prompt_id(p) for p in prompts]
                        labels = np.array([1] * len(mem) + [0] * len(nmem), dtype=np.int64)
                        uc, conds = _preencode_all_prompts(pipe, prompts, device)
                        try:
                            for b in pending_f:
                                ok, _ = _budget_ok(deadline_epoch, 60.0, root_dir, disk_budget_gib)
                                if not ok:
                                    break
                                hb.update("F_heldout", f"F_heldout_{f_model}_b{b:02d}", force=True)
                                seeds = [340000 + 10 * b + j for j in range(4)]
                                meta = run_phase_f_heldout_early_exit(
                                    pipe, f_model, b, seeds, pred_type, t_high, t_low,
                                    prompts, ids, labels, uc, conds, forbidden[f_model],
                                    gate_threshold=float(wcfg["gate_threshold"]),
                                    stage1_h=int(wcfg["stage1_h"]),
                                    stage2_extra_h=int(wcfg["stage2_extra_h"]),
                                    stage2_l=int(wcfg["stage2_l"]),
                                    exit_c_offset=float(wcfg["exit_c_offset"]),
                                    out_dir=runs_f, device=device,
                                )
                                append_jsonl(ledger, {"utc": utc_now_iso(), "phase": "F_heldout", "job_id": f"F_{f_model}_b{b:02d}", "status": "completed", "wall_red_pct": meta["wall_time_reduction_pct"], "delta_tpr1_pp": meta["metrics"]["delta_tpr1_pp"]})
                                print(f"[F_heldout] {f_model} b{b:02d} done | ΔTPR={meta['metrics']['delta_tpr1_pp']:+.2f}pp, time_red={meta['wall_time_reduction_pct']:.1f}%, mean_probes={meta['mean_probes_used']:.2f}", flush=True)
                        finally:
                            del pipe, conds
                            gc.collect()
                            torch.cuda.empty_cache()

                # Summarize F held-out
                t_base, t_cand, a_base, a_cand, reds, probes, exits = [], [], [], [], [], [], []
                for b in range(8):
                    mp = runs_f / f"F_heldout_{f_model}_b{b:02d}.meta.json"
                    if not mp.exists():
                        continue
                    m = strict_load_json(mp)
                    t_base.append(m["metrics"]["H3L1"]["strict_tpr"])
                    t_cand.append(m["metrics"]["F1"]["strict_tpr"])
                    a_base.append(m["metrics"]["H3L1"]["auc"])
                    a_cand.append(m["metrics"]["F1"]["auc"])
                    reds.append(m["wall_time_reduction_pct"])
                    probes.append(m["mean_probes_used"])
                    exits.append(m["exit_rate"])
                if t_base:
                    bb = paired_block_bootstrap(t_cand, t_base, f"F_heldout_{f_model}_tpr", n_boot=10000, scale=100.0)
                    atomic_write_csv(
                        root_dir / "tables" / "f_heldout_summary.csv",
                        ["model", "candidate", "variant", "n_blocks", "h3l1_mean_tpr1", "cand_mean_tpr1", "delta_tpr1_pp", "ci95_lo_pp", "ci95_hi_pp", "delta_auc", "mean_wall_time_red_pct", "mean_probes_used", "mean_exit_rate"],
                        [{
                            "model": f_model, "candidate": wcfg["candidate"], "variant": wcfg["variant"], "n_blocks": len(t_base),
                            "h3l1_mean_tpr1": round(float(np.mean(t_base)), 6),
                            "cand_mean_tpr1": round(float(np.mean(t_cand)), 6),
                            "delta_tpr1_pp": round(bb["point_diff"], 4),
                            "ci95_lo_pp": round(bb["ci95_lo"], 4),
                            "ci95_hi_pp": round(bb["ci95_hi"], 4),
                            "delta_auc": round(float(np.mean(a_cand) - np.mean(a_base)), 6),
                            "mean_wall_time_red_pct": round(float(np.mean(reds)), 2),
                            "mean_probes_used": round(float(np.mean(probes)), 3),
                            "mean_exit_rate": round(float(np.mean(exits)), 4),
                        }],
                    )

    # --- G2: RV5.1 External Check (8 blocks, 90/90) ---
    runs_g2 = root_dir / "runs" / "G2"
    pending_g2 = [b for b in range(8) if not (runs_g2 / f"G2_rv51_b{b:02d}.meta.json").exists()]
    if pending_g2:
        ok, _ = _budget_ok(deadline_epoch, 60.0, root_dir, disk_budget_gib)
        if ok:
            pipe, spec, pred_type, t_high, t_low = _load_and_verify_pipeline("rv51", device)
            mem = load_prompts(spec.mem_prompts)
            nmem = load_prompts(spec.nmem_prompts)
            prompts = mem + nmem
            ids = [make_prompt_id(p) for p in prompts]
            labels = np.array([1] * len(mem) + [0] * len(nmem), dtype=np.int64)
            uc, conds = _preencode_all_prompts(pipe, prompts, device)
            try:
                for b in pending_g2:
                    ok, _ = _budget_ok(deadline_epoch, 60.0, root_dir, disk_budget_gib)
                    if not ok:
                        break
                    hb.update("G2", f"G2_rv51_b{b:02d}", force=True)
                    seeds = [350000 + 10 * b + j for j in range(4)]
                    order = "H2L2_H3L1_H4L0" if (b % 2 == 0) else "H4L0_H3L1_H2L2"
                    meta = run_phase_g2_block(
                        pipe, b, seeds, order, pred_type, t_high, t_low,
                        prompts, ids, labels, uc, conds, forbidden.setdefault("rv51", set()), runs_g2, device,
                    )
                    append_jsonl(ledger, {"utc": utc_now_iso(), "phase": "G2", "job_id": f"G2_rv51_b{b:02d}", "status": "completed", "elapsed_sec": meta["elapsed_sec"]})
                    print(f"[G2] rv51 b{b:02d} done ({meta['elapsed_sec']:.1f}s)", flush=True)
            finally:
                del pipe, conds
                gc.collect()
                torch.cuda.empty_cache()
            analyze_phase_g2(root_dir)


def run_all_cpu_analyses(root_dir: Path, hb: HeartbeatManager) -> None:
    """Run all CPU explanatory, screening, aggregation, independent audit, and plotting steps."""
    hb.update("CPU", "analyze_A_G1_E2_G2", force=True)
    analyze_phase_a(root_dir)
    analyze_phase_g1(root_dir)
    analyze_phase_e2(root_dir)
    analyze_phase_g2(root_dir)

    hb.update("CPU", "phase_B", force=True)
    print("[CPU] Running Phase B (Shared Prompt Control)...", flush=True)
    run_phase_b(root_dir, R2_DEFAULT_DIR)

    hb.update("CPU", "phase_C", force=True)
    print("[CPU] Running Phase C (Variance/Covariance, Shared vs Indep, Marginals)...", flush=True)
    run_phase_c(root_dir, R2_DEFAULT_DIR)

    hb.update("CPU", "phase_D", force=True)
    print("[CPU] Running Phase D (Fixed Threshold Transfer D0-D3)...", flush=True)
    run_phase_d(root_dir, R2_DEFAULT_DIR)

    hb.update("CPU", "phase_E1", force=True)
    print("[CPU] Running Phase E1 (Per-Request Resampling Simulation)...", flush=True)
    run_phase_e1(root_dir, R2_DEFAULT_DIR)

    hb.update("CPU", "phase_F_screen", force=True)
    print("[CPU] Running Phase F (Research Cards + Screening on R2 8-15)...", flush=True)
    run_phase_f_screening(root_dir, R2_DEFAULT_DIR)

    hb.update("CPU", "phase_Z_audit", force=True)
    print("[CPU] Running Phase Z Independent Verification...", flush=True)
    audit = run_independent_audit(root_dir)
    print(f"[Z] Independent Audit: all_passed={audit['all_passed']}, max_abs_diff={audit['max_abs_diff']:.2e}", flush=True)

    hb.update("CPU", "plotting", force=True)
    _run_plotting(root_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Night03 Experiment Orchestrator")
    parser.add_argument("--root", type=str, default=None, help="Output batch root directory")
    parser.add_argument("--stage", type=str, choices=["1", "2", "all"], default="all")
    parser.add_argument("--budget-hours", type=float, default=12.0, help="Wall-clock budget per stage (hours)")
    parser.add_argument("--disk-budget-gib", type=float, default=80.0)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.root is None:
        root_dir = PROJECT_ROOT / "outputs" / "night03" / utc_batch_id()
    else:
        root_dir = Path(args.root)
    root_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    deadline_epoch = t_start + args.budget_hours * 3600.0
    hb = HeartbeatManager(root_dir / "heartbeat.json", args.stage, deadline_epoch, args.disk_budget_gib, root_dir)

    with ExclusiveLock(root_dir / ".runner.lock"):
        # Phase P always runs if plan.json is not yet frozen
        if not (root_dir / "plan.json").exists():
            hb.update("P", "preflight_and_freeze", force=True)
            print("[P] Running Phase P preflight, R2 recomputation, prompt/split audit, and plan freeze...", flush=True)
            p_out = run_phase_p_preflight(
                root_dir, R1_DEFAULT_DIR, R2_DEFAULT_DIR,
                stage1_hours=args.budget_hours, stage2_hours=args.budget_hours,
                disk_budget_gib=args.disk_budget_gib,
            )
            print(f"[P] Preflight PASSED! Frozen {p_out['plan']['jobs_count']} jobs -> {root_dir / 'plan.json'}", flush=True)
        write_readme(root_dir)

        if args.dry_run:
            print(f"[DRY-RUN] Plan frozen at {root_dir / 'plan.json'}. Exiting cleanly.", flush=True)
            return

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if args.smoke:
            if device.type != "cuda":
                raise RuntimeError("Smoke test requires CUDA GPU.")
            _run_smoke(root_dir, device)
            return

        if args.cpu_only:
            run_all_cpu_analyses(root_dir, hb)
            write_summary_report(root_dir, stage_label="final", elapsed_min=(time.time() - t_start) / 60.0)
            hb.update("DONE", "cpu_only_complete", status="completed", force=True)
            return

        if device.type != "cuda":
            raise RuntimeError("GPU execution requires CUDA.")

        if args.stage in ("1", "all"):
            run_stage1_gpu(root_dir, hb, deadline_epoch, args.disk_budget_gib, device)
            run_all_cpu_analyses(root_dir, hb)
            s1_path = write_summary_report(root_dir, stage_label="stage1", elapsed_min=(time.time() - t_start) / 60.0)
            print(f"[Stage1] Completed! Summary written to {s1_path}", flush=True)

        if args.stage in ("2", "all"):
            # Reset stage 2 deadline to up to 12h from Stage 2 start
            s2_deadline = time.time() + args.budget_hours * 3600.0
            hb.stage = "2"
            hb.deadline_epoch = s2_deadline
            run_stage2_gpu(root_dir, hb, s2_deadline, args.disk_budget_gib, device)
            run_all_cpu_analyses(root_dir, hb)
            fin_path = write_summary_report(root_dir, stage_label="final", elapsed_min=(time.time() - t_start) / 60.0)
            print(f"[Stage2] Completed! Final summary written to {fin_path}", flush=True)

        hb.update("DONE", "all_complete", status="completed", force=True)


if __name__ == "__main__":
    main()
