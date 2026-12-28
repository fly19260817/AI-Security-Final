"""Unified 3-stage CLI orchestrator for Night04 (Stage I, II, III, CPU-only, dry-run, smoke, resume)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from anisotropy_mem.config import MODEL_SPECS, load_prompts, make_prompt_id
from experiments.night04.analysis_bc import (
    analyze_b_coarse_and_select_shortlist,
    analyze_b_screening_scale_and_crosst,
    build_and_verify_c1_gates,
)
from experiments.night04.analysis_vdef import (
    analyze_c4_workloads,
    analyze_phase_d_external,
    analyze_phase_e_interaction,
    analyze_phase_v,
    write_phase_f_research_cards,
)
from experiments.night04.common import (
    CANDIDATE_TIMESTEPS,
    GAMMA_BY_MODEL,
    PROJECT_ROOT,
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
from experiments.night04.data_external import run_phase_a_data_setup
from experiments.night04.gpu_engine import (
    load_verified_pipeline,
    preencode_prompts,
    run_c4_microbenchmark,
    run_multi_method_block,
    run_timestep_scan_block,
)
from experiments.night04.independent_audit import run_independent_audit_with_tamper_test
from experiments.night04.metrics import calibrate_conservative_quantile_threshold, compute_binary_summary, evaluate_fixed_threshold_unlabeled
from experiments.night04.preflight import run_phase_p
from experiments.night04.report import write_readme, write_summary

QUANT_PYTHON = Path("/home/user/miniconda3/envs/quant/bin/python")


def _load_forbidden(root_dir: Path) -> Dict[str, Set[str]]:
    d = strict_load_json(root_dir / "provenance" / "prior_xT_hashes.json")
    out = {"sd14": set(d.get("sd14", [])), "sd20": set(d.get("sd20", []))}
    for mp in (root_dir / "runs").rglob("*.meta.json"):
        try:
            m = strict_load_json(mp)
            mdl = m.get("model")
            if mdl in out and isinstance(m.get("col_xT_hashes"), list):
                out[mdl].update(m["col_xT_hashes"])
        except Exception:
            pass
    return out


def _budget_ok(deadline_epoch: float, reserve_min: float, root_dir: Path, disk_budget_gib: float) -> Tuple[bool, str]:
    rem = (deadline_epoch - time.time()) / 60.0
    if rem <= reserve_min:
        return False, f"time_reserve_reached ({rem:.1f}m <= {reserve_min:.1f}m)"
    used = dir_size_bytes(root_dir) / (1024.0 ** 3)
    if used >= disk_budget_gib:
        return False, f"disk_budget_reached ({used:.2f} >= {disk_budget_gib:.2f})"
    if free_disk_gib(root_dir) < 30.0:
        return False, "free_disk_below_30GiB"
    return True, "ok"


def _run_plotting(root_dir: Path) -> None:
    py = str(QUANT_PYTHON) if QUANT_PYTHON.exists() else sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    res = subprocess.run([py, str(PROJECT_ROOT / "experiments" / "night04" / "plotting.py"), str(root_dir)], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[WARN] plotting failed: {res.stderr}", flush=True)
    else:
        print(f"[PLOT] {res.stdout.strip()}", flush=True)


def _load_old_prompts(model: str) -> Tuple[List[str], List[str], np.ndarray]:
    spec = MODEL_SPECS[model]
    mem = load_prompts(spec.mem_prompts)
    nmem = load_prompts(spec.nmem_prompts)
    prompts = mem + nmem
    ids = [make_prompt_id(p) for p in prompts]
    labels = np.array([1] * len(mem) + [0] * len(nmem), dtype=np.int64)
    return prompts, ids, labels


def _run_smoke(root_dir: Path, device: torch.device) -> None:
    print("[SMOKE] Running Night04 smoke test (12+12 prompts, non-981 t=801, 2 dynamic routes, resume)...", flush=True)
    forbidden = _load_forbidden(root_dir)
    gates = build_and_verify_c1_gates(root_dir)
    for model in ("sd20", "sd14"):
        pipe, spec, pred_type, t_map = load_verified_pipeline(model, device)
        mem = load_prompts(spec.mem_prompts, 12)
        nmem = load_prompts(spec.nmem_prompts, 12)
        prompts = mem + nmem
        ids = [make_prompt_id(p) for p in prompts]
        labels = np.array([1] * 12 + [0] * 12, dtype=np.int64)
        uc, conds = preencode_prompts(pipe, prompts, device)
        g_m = gates["models"][model]
        cfgs = [
            {"id": "H3L1_981", "kind": "static", "high": 3, "low": 1, "t_high": 981},
            {"id": "H3L1_801", "kind": "static", "high": 3, "low": 1, "t_high": 801},
            {**g_m["F1_v3"], "id": "F1_v3_981", "t_high": 981},
            {**g_m["best_Angle_first"], "id": "Angle_first_981", "t_high": 981},
        ]
        m1 = run_multi_method_block(
            pipe, model, "smoke", "smoke", 0, cfgs, pred_type, t_map,
            prompts, ids, labels, uc, conds, set(forbidden[model]), root_dir / "runs" / "smoke", device,
        )
        # Verify resume skip returns exact same sha256 instantaneously
        m2 = run_multi_method_block(
            pipe, model, "smoke", "smoke", 0, cfgs, pred_type, t_map,
            prompts, ids, labels, uc, conds, set(forbidden[model]), root_dir / "runs" / "smoke", device,
        )
        assert m1["npz_sha256"] == m2["npz_sha256"]
        print(f"[SMOKE] {model} OK ({m1['elapsed_sec']}s) | F1_v3 exit={m1['methods']['F1_v3_981']['exit_rate']} probes={m1['methods']['F1_v3_981']['mean_probes']}", flush=True)
        del pipe, conds
        gc.collect()
        torch.cuda.empty_cache()
    print("[SMOKE] ALL NIGHT04 SMOKE CHECKS PASSED!", flush=True)


def run_stage_1(root_dir: Path, hb: HeartbeatManager, deadline: float, disk_gib: float, device: torch.device) -> None:
    """Stage I: B2 coarse (6 blks x 8 t) -> shortlist -> B2 screen (6 blks x shortlisted t) -> freeze t* -> C1 gates -> C4 microbench."""
    ledger = root_dir / "ledger.jsonl"
    forbidden = _load_forbidden(root_dir)
    split_m = strict_load_json(root_dir / "split_manifest.json")
    write_phase_f_research_cards(root_dir)
    gates = build_and_verify_c1_gates(root_dir)

    # 1. B2 Coarse Scan (6 blocks x 8 timesteps on 100 mem + 250 nmem per model)
    for model in ("sd20", "sd14"):
        pending = [b for b in range(6) if not (root_dir / "runs" / "B_coarse" / f"time_coarse_{model}_b{b:02d}.meta.json").exists()]
        if not pending:
            continue
        ok, why = _budget_ok(deadline, 60.0, root_dir, disk_gib)
        if not ok:
            print(f"[Stage1] Pause before B_coarse {model}: {why}", flush=True)
            return
        pipe, spec, pred_type, t_map = load_verified_pipeline(model, device)
        mem_all = load_prompts(spec.mem_prompts)
        nmem_all = load_prompts(spec.nmem_prompts)
        m_idx = split_m["b2_coarse_indices"][f"{model}_mem_100"]
        n_idx = split_m["b2_coarse_indices"]["shared_nmem_250"]
        prompts = [mem_all[i] for i in m_idx] + [nmem_all[i] for i in n_idx]
        ids = [make_prompt_id(p) for p in prompts]
        labels = np.array([1] * len(m_idx) + [0] * len(n_idx), dtype=np.int64)
        uc, conds = preencode_prompts(pipe, prompts, device)
        try:
            for b in pending:
                ok, why = _budget_ok(deadline, 60.0, root_dir, disk_gib)
                if not ok:
                    print(f"[Stage1] Pause at B_coarse {model} b{b:02d}: {why}", flush=True)
                    break
                hb.update("B_coarse", f"{model}_b{b:02d}", force=True)
                meta = run_timestep_scan_block(
                    pipe, model, "time_coarse", b, CANDIDATE_TIMESTEPS, pred_type, t_map,
                    prompts, ids, labels, uc, conds, forbidden[model], root_dir / "runs" / "B_coarse", device, save_raw_32=(b == 0),
                )
                append_jsonl(ledger, {"utc": utc_now_iso(), "phase": "B_coarse", "model": model, "block": b, "elapsed_sec": meta["elapsed_sec"]})
                print(f"[B_coarse] {model} b{b:02d} done ({meta['elapsed_sec']:.1f}s)", flush=True)
        finally:
            del pipe, conds
            gc.collect()
            torch.cuda.empty_cache()

    shortlist_info = analyze_b_coarse_and_select_shortlist(root_dir)
    print(f"[B_coarse] Shortlists: {shortlist_info['shortlists']}", flush=True)

    # 2. B2 Screening (6 blocks x shortlisted timesteps on FULL old prompts) + C4 Microbenchmark
    for model in ("sd20", "sd14"):
        sl_ts = shortlist_info["shortlists"][model]
        pending = [b for b in range(6) if not (root_dir / "runs" / "B_screen" / f"time_screen_{model}_b{b:02d}.meta.json").exists()]
        c4_done = (root_dir / "bench" / f"c4_summary_{model}.csv").exists()
        if not pending and c4_done:
            continue
        ok, why = _budget_ok(deadline, 60.0, root_dir, disk_gib)
        if not ok:
            print(f"[Stage1] Pause before B_screen {model}: {why}", flush=True)
            return
        pipe, spec, pred_type, t_map = load_verified_pipeline(model, device)
        prompts, ids, labels = _load_old_prompts(model)
        uc, conds = preencode_prompts(pipe, prompts, device)
        try:
            for b in pending:
                ok, why = _budget_ok(deadline, 60.0, root_dir, disk_gib)
                if not ok:
                    break
                hb.update("B_screen", f"{model}_b{b:02d}", force=True)
                meta = run_timestep_scan_block(
                    pipe, model, "time_screen", b, sl_ts, pred_type, t_map,
                    prompts, ids, labels, uc, conds, forbidden[model], root_dir / "runs" / "B_screen", device, save_raw_32=(b == 0),
                )
                append_jsonl(ledger, {"utc": utc_now_iso(), "phase": "B_screen", "model": model, "block": b, "elapsed_sec": meta["elapsed_sec"]})
                print(f"[B_screen] {model} b{b:02d} done ({meta['elapsed_sec']:.1f}s)", flush=True)

            # C4 Microbenchmark (128 prompts x 3 rounds) while model is resident!
            if not c4_done and (root_dir / "runs" / "B_screen" / f"time_screen_{model}_b00.npz").exists():
                hb.update("C4_bench", model, force=True)
                b0_xt = torch.from_numpy(np.load(root_dir / "runs" / "B_screen" / f"time_screen_{model}_b00.npz", allow_pickle=False)["x_T"])
                g_m = gates["models"][model]
                m_cfgs = [
                    {"id": "H2L0_981", "kind": "static", "high": 2, "low": 0, "t_high": 981},
                    {"id": "H3L0_981", "kind": "static", "high": 3, "low": 0, "t_high": 981},
                    {"id": "H3L1_981", "kind": "static", "high": 3, "low": 1, "t_high": 981},
                    {"id": "H4L0_981", "kind": "static", "high": 4, "low": 0, "t_high": 981},
                    {**g_m["F1_v3"], "id": "F1_v3_981", "t_high": 981},
                    {**g_m["F1_v2"], "id": "F1_v2_981", "t_high": 981},
                    {"id": "forced_continue_v3_981", "kind": "forced_continue_v3", "t_high": 981},
                    {**g_m["F1_v3"], "id": "random_exit_v3_981", "kind": "random_exit_v3", "t_high": 981},
                    {**g_m["best_Angle_first"], "id": "Angle_first_981", "t_high": 981},
                ]
                run_c4_microbenchmark(
                    pipe, model, pred_type, t_map, prompts, ids, labels, b0_xt, m_cfgs,
                    root_dir / "bench" / f"c4_raw_{model}.csv",
                    root_dir / "bench" / f"c4_summary_{model}.csv",
                    device,
                )
                print(f"[C4_bench] {model} completed!", flush=True)
        finally:
            del pipe, conds
            gc.collect()
            torch.cuda.empty_cache()

    ft = analyze_b_screening_scale_and_crosst(root_dir)
    analyze_c4_workloads(root_dir)
    print(f"[B_screen] Frozen t*: { {m: v['t_star'] for m, v in ft['models'].items()} }", flush=True)


def run_stage_2(root_dir: Path, hb: HeartbeatManager, deadline: float, disk_gib: float, device: torch.device) -> None:
    """Stage II: Phase V native validation (SD20 12 blks, SD14 8 blks) + Phase D external cal & first batch."""
    ledger = root_dir / "ledger.jsonl"
    forbidden = _load_forbidden(root_dir)
    ft = strict_load_json(root_dir / "provenance" / "frozen_tstar.json")
    gates = strict_load_json(root_dir / "provenance" / "frozen_gates_c1.json")

    # 1. Phase V Native Validation
    for model, n_blocks in (("sd20", 12), ("sd14", 8)):
        pending = [b for b in range(n_blocks) if not (root_dir / "runs" / "V" / f"V_{model}_b{b:02d}.meta.json").exists()]
        if not pending:
            continue
        ok, why = _budget_ok(deadline, 60.0, root_dir, disk_gib)
        if not ok:
            print(f"[Stage2] Pause before V {model}: {why}", flush=True)
            return
        t_star = int(ft["models"][model]["t_star"])
        g_m = gates["models"][model]
        pipe, spec, pred_type, t_map = load_verified_pipeline(model, device)
        prompts, ids, labels = _load_old_prompts(model)
        uc, conds = preencode_prompts(pipe, prompts, device)
        try:
            for b in pending:
                ok, why = _budget_ok(deadline, 60.0, root_dir, disk_gib)
                if not ok:
                    print(f"[Stage2] Pause at V {model} b{b:02d}: {why}", flush=True)
                    break
                hb.update("V", f"{model}_b{b:02d}", force=True)
                cfgs = [
                    {"id": "H3L1_981", "kind": "static", "high": 3, "low": 1, "t_high": 981},
                    {"id": "H3L1_tstar", "kind": "static", "high": 3, "low": 1, "t_high": t_star},
                    {**g_m["F1_v3"], "id": "F1_v3_981", "t_high": 981},
                    {"id": "H2L0_981", "kind": "static", "high": 2, "low": 0, "t_high": 981},
                    {"id": "H3L0_981", "kind": "static", "high": 3, "low": 0, "t_high": 981},
                    {"id": "H4L0_981", "kind": "static", "high": 4, "low": 0, "t_high": 981},
                ]
                if model == "sd14" or b < 4:
                    cfgs.append({"id": "H2L2_981", "kind": "static", "high": 2, "low": 2, "t_high": 981})
                if b < 4:
                    cfgs.extend([
                        {"id": "H3L0_tstar", "kind": "static", "high": 3, "low": 0, "t_high": t_star},
                        {"id": "H2L0_tstar", "kind": "static", "high": 2, "low": 0, "t_high": t_star},
                        {"id": "forced_continue_v3_981", "kind": "forced_continue_v3", "t_high": 981},
                        {**g_m["F1_v3"], "id": "random_exit_v3_981", "kind": "random_exit_v3", "t_high": 981},
                        {**g_m["best_Angle_first"], "id": "Angle_first_981", "t_high": 981},
                    ])
                meta = run_multi_method_block(
                    pipe, model, "V", "native_val", b, cfgs, pred_type, t_map,
                    prompts, ids, labels, uc, conds, forbidden[model], root_dir / "runs" / "V", device,
                )
                append_jsonl(ledger, {"utc": utc_now_iso(), "phase": "V", "model": model, "block": b, "elapsed_sec": meta["elapsed_sec"]})
                print(
                    f"[V] {model} b{b:02d} done ({meta['elapsed_sec']:.1f}s) | "
                    f"H3L1(981)={meta['methods']['H3L1_981']['strict_tpr1']*100:.2f}% "
                    f"H3L1({t_star})={meta['methods']['H3L1_tstar']['strict_tpr1']*100:.2f}% "
                    f"F1_v3={meta['methods']['F1_v3_981']['strict_tpr1']*100:.2f}% ({meta['methods']['F1_v3_981']['mean_ms']:.1f}ms vs {meta['methods']['H3L1_981']['mean_ms']:.1f}ms)",
                    flush=True,
                )
                if (b + 1) % 4 == 0:
                    analyze_phase_v(root_dir)
        finally:
            del pipe, conds
            gc.collect()
            torch.cuda.empty_cache()
    analyze_phase_v(root_dir)

    # 2. Phase D First Batch (SD20: cal 8 blocks on old_nmem, G, D; test 6 blocks on G, D)
    _run_d_domain_suite(root_dir, hb, deadline, disk_gib, device, forbidden, ft, gates, models=("sd20",), domains=("old_nmem", "G", "D"), n_test_blks=6)


def _run_d_domain_suite(
    root_dir: Path, hb: HeartbeatManager, deadline: float, disk_gib: float, device: torch.device,
    forbidden: Dict[str, Set[str]], ft: Dict[str, Any], gates: Dict[str, Any],
    models: Sequence[str], domains: Sequence[str], n_test_blks: int,
) -> None:
    ledger = root_dir / "ledger.jsonl"
    data_dir = root_dir / "data_external"
    runs_d = root_dir / "runs" / "D"

    for model in models:
        t_star = int(ft["models"][model]["t_star"])
        g_m = gates["models"][model]
        cfgs = [
            {"id": "H3L1_981", "kind": "static", "high": 3, "low": 1, "t_high": 981},
            {"id": "H3L1_tstar", "kind": "static", "high": 3, "low": 1, "t_high": t_star},
            {**g_m["F1_v3"], "id": "F1_v3_981", "t_high": 981},
            {"id": "H4L0_981", "kind": "static", "high": 4, "low": 0, "t_high": 981},
        ]
        if model == "sd14":
            cfgs.append({"id": "H2L2_981", "kind": "static", "high": 2, "low": 2, "t_high": 981})
            cfgs.append({**g_m["best_Angle_first"], "id": "Angle_first_981", "t_high": 981})

        # Check if anything pending for this model
        any_pending = False
        for dom in domains:
            if any(not (runs_d / f"Dcal_{dom}_{model}_b{b:02d}.meta.json").exists() for b in range(8)):
                any_pending = True
            if dom != "old_nmem" and any(not (runs_d / f"Dtest_{dom}_{model}_b{b:02d}.meta.json").exists() for b in range(n_test_blks)):
                any_pending = True
        if not any_pending:
            continue

        ok, why = _budget_ok(deadline, 60.0, root_dir, disk_gib)
        if not ok:
            print(f"[D] Pause before {model}: {why}", flush=True)
            return

        pipe, spec, pred_type, t_map = load_verified_pipeline(model, device)
        try:
            for dom in domains:
                if dom == "old_nmem":
                    cal_prompts = load_prompts(spec.nmem_prompts)
                    cal_ids = [make_prompt_id(p) for p in cal_prompts]
                    test_prompts, test_ids = [], []
                else:
                    sp = data_dir / f"source_{dom}.json"
                    if not sp.exists():
                        continue
                    items = strict_load_json(sp)
                    cal_it = [x for x in items if x["role"] == "cal"]
                    tst_it = [x for x in items if x["role"] == "test"]
                    if model == "sd14":
                        tst_it = tst_it[:500]  # per §8 D2: SD14 >= 500 prompts x 4 blocks
                    cal_prompts = [x["text"] for x in cal_it]
                    cal_ids = [x["anon_id"] for x in cal_it]
                    test_prompts = [x["text"] for x in tst_it]
                    test_ids = [x["anon_id"] for x in tst_it]

                # 8 calibration blocks (450000) — reuse exact same x_T across domains for the same block b!
                if cal_prompts:
                    pend_c = [b for b in range(8) if not (runs_d / f"Dcal_{dom}_{model}_b{b:02d}.meta.json").exists()]
                    if pend_c:
                        uc, conds_c = preencode_prompts(pipe, cal_prompts, device)
                        for b in pend_c:
                            ok, why = _budget_ok(deadline, 60.0, root_dir, disk_gib)
                            if not ok:
                                break
                            hb.update("D_cal", f"{dom}_{model}_b{b:02d}", force=True)
                            ref_xt = runs_d / f"Dcal_old_nmem_{model}_b{b:02d}.npz" if dom != "old_nmem" else None
                            meta = run_multi_method_block(
                                pipe, model, f"Dcal_{dom}", "ext_cal", b, cfgs, pred_type, t_map,
                                cal_prompts, cal_ids, None, uc, conds_c, forbidden[model], runs_d, device,
                                reuse_xT_from=ref_xt if (ref_xt and ref_xt.exists()) else None,
                            )
                            append_jsonl(ledger, {"utc": utc_now_iso(), "phase": "D_cal", "domain": dom, "model": model, "block": b, "elapsed_sec": meta["elapsed_sec"]})
                            print(f"[D_cal] {dom} {model} b{b:02d} done ({meta['elapsed_sec']:.1f}s)", flush=True)
                        del conds_c

                # Test blocks (460000)
                if test_prompts:
                    pend_t = [b for b in range(n_test_blks) if not (runs_d / f"Dtest_{dom}_{model}_b{b:02d}.meta.json").exists()]
                    if pend_t:
                        uc, conds_t = preencode_prompts(pipe, test_prompts, device)
                        for b in pend_t:
                            ok, why = _budget_ok(deadline, 60.0, root_dir, disk_gib)
                            if not ok:
                                break
                            hb.update("D_test", f"{dom}_{model}_b{b:02d}", force=True)
                            ref_xt = runs_d / f"Dtest_G_{model}_b{b:02d}.npz" if dom != "G" else None
                            meta = run_multi_method_block(
                                pipe, model, f"Dtest_{dom}", "ext_val", b, cfgs, pred_type, t_map,
                                test_prompts, test_ids, None, uc, conds_t, forbidden[model], runs_d, device,
                                reuse_xT_from=ref_xt if (ref_xt and ref_xt.exists()) else None,
                            )
                            append_jsonl(ledger, {"utc": utc_now_iso(), "phase": "D_test", "domain": dom, "model": model, "block": b, "elapsed_sec": meta["elapsed_sec"]})
                            print(f"[D_test] {dom} {model} b{b:02d} done ({meta['elapsed_sec']:.1f}s)", flush=True)
                        del conds_t
        finally:
            del pipe
            gc.collect()
            torch.cuda.empty_cache()


def _run_f_autonomous_analyses_and_gpu(root_dir: Path, hb: HeartbeatManager, deadline: float, disk_gib: float, device: torch.device) -> None:
    """Phase F autonomous prototypes: F-Domain (length-stratified cal on D runs) & F-Time (adaptive 981/t* switch)."""
    tables = root_dir / "tables"
    data_dir = root_dir / "data_external"
    runs_d = root_dir / "runs" / "D"

    # 1. F-Domain: Token-length-stratified vs global fixed-threshold calibration (identical total m=500!)
    f_dom_rows: List[Dict[str, Any]] = []
    for model in ("sd20", "sd14"):
        for cal_dom, test_dom in (("G", "D"), ("D", "G"), ("G", "C_flickr30k")):
            c_blks = [np.load(runs_d / f"Dcal_{cal_dom}_{model}_b{b:02d}.npz", allow_pickle=False) for b in range(8) if (runs_d / f"Dcal_{cal_dom}_{model}_b{b:02d}.npz").exists()]
            t_blks = [np.load(runs_d / f"Dtest_{test_dom}_{model}_b{b:02d}.npz", allow_pickle=False) for b in range(6) if (runs_d / f"Dtest_{test_dom}_{model}_b{b:02d}.npz").exists()]
            if not c_blks or not t_blks:
                continue
            cal_items = [x for x in strict_load_json(data_dir / f"source_{cal_dom}.json") if x["role"] == "cal"]
            tst_items = [x for x in strict_load_json(data_dir / f"source_{test_dom}.json") if x["role"] == "test"]
            if model == "sd14":
                tst_items = tst_items[:500]
            len_k = f"{model}_tok_len"
            cal_lens = np.array([x[len_k] for x in cal_items], dtype=np.float64)
            tst_lens = np.array([x[len_k] for x in tst_items], dtype=np.float64)
            med_len = float(np.median(cal_lens))

            cal_sc = np.array([float(c_blks[i % len(c_blks)]["score__H3L1_981"][i]) for i in range(len(cal_lens))], dtype=np.float64)
            g_cal = calibrate_conservative_quantile_threshold(cal_sc, 0.01)
            s_lo = calibrate_conservative_quantile_threshold(cal_sc[cal_lens <= med_len], 0.01)
            s_hi = calibrate_conservative_quantile_threshold(cal_sc[cal_lens > med_len], 0.01)

            g_rates, s_rates = [], []
            for d in t_blks:
                sc = d["score__H3L1_981"]
                g_rates.append(evaluate_fixed_threshold_unlabeled(sc, g_cal["threshold"], g_cal["predict_none"])["alert_rate"])
                pred_s = np.zeros(len(sc), dtype=bool)
                m_lo = tst_lens <= med_len
                if s_lo["threshold"] is not None:
                    pred_s[m_lo] = sc[m_lo] > s_lo["threshold"]
                if s_hi["threshold"] is not None:
                    pred_s[~m_lo] = sc[~m_lo] > s_hi["threshold"]
                s_rates.append(float(pred_s.mean()))
            g_err = float(np.mean(np.abs(np.array(g_rates) - 0.01)))
            s_err = float(np.mean(np.abs(np.array(s_rates) - 0.01)))
            rel_red = ((g_err - s_err) / g_err * 100.0) if g_err > 1e-12 else 0.0
            f_dom_rows.append({
                "model": model, "cal_domain": cal_dom, "test_domain": test_dom,
                "med_cal_tok_len": med_len, "global_alert_rate": round(float(np.mean(g_rates)), 6),
                "strat_alert_rate": round(float(np.mean(s_rates)), 6),
                "global_abs_err": round(g_err, 6), "strat_abs_err": round(s_err, 6),
                "rel_red_pct": round(rel_red, 2),
            })
    if f_dom_rows:
        atomic_write_csv(tables / "f_domain_len_strat.csv", list(f_dom_rows[0].keys()), f_dom_rows)

    # 2. F-Time: Two-stage adaptive timestep-vs-noise switching (B=2) evaluated on B_screen 6 blocks
    ft = strict_load_json(root_dir / "provenance" / "frozen_tstar.json")
    f_time_rows: List[Dict[str, Any]] = []
    for model in ("sd20", "sd14"):
        t_star = int(ft["models"][model]["t_star"])
        blks = [np.load(root_dir / "runs" / "B_screen" / f"time_screen_{model}_b{b:02d}.npz", allow_pickle=False) for b in range(6) if (root_dir / "runs" / "B_screen" / f"time_screen_{model}_b{b:02d}.npz").exists()]
        if not blks:
            continue
        ts_arr = [int(x) for x in blks[0]["timesteps"].tolist()]
        i981, its = ts_arr.index(981), ts_arr.index(t_star)
        labels = blks[0]["labels"]
        n_mem = int((labels == 1).sum())
        # Fit band [q50, q95] on first 3 blocks negatives, eval on last 3 blocks
        neg_n981 = np.concatenate([d["N_mat"][i981, n_mem:, :] for d in blks[:3]], axis=1).astype(np.float64).ravel()
        q50, q95 = float(np.percentile(neg_n981, 50)), float(np.percentile(neg_n981, 95))
        t0s, t1s, t_sw = [], [], []
        for d in blks[3:]:
            N981 = d["N_mat"][i981].astype(np.float64)
            Nts = d["N_mat"][its].astype(np.float64)
            s_t0 = 0.5 * (N981[:, 0] + N981[:, 1])
            s_t1 = 0.5 * (Nts[:, 0] + Nts[:, 1])
            in_band = (N981[:, 0] >= q50) & (N981[:, 0] <= q95)
            s_sw = np.where(in_band, 0.5 * (N981[:, 0] + Nts[:, 1]), s_t0)
            t0s.append(compute_binary_summary(labels, s_t0, 0.01)["strict_tpr"])
            t1s.append(compute_binary_summary(labels, s_t1, 0.01)["strict_tpr"])
            t_sw.append(compute_binary_summary(labels, s_sw, 0.01)["strict_tpr"])
        f_time_rows.append({
            "model": model, "variant": "F_time_band_q50_q95", "t_star": t_star,
            "T0_tpr1": round(float(np.mean(t0s)), 6), "T1_tpr1": round(float(np.mean(t1s)), 6),
            "switch_tpr1": round(float(np.mean(t_sw)), 6),
            "delta_vs_T0_pp": round((float(np.mean(t_sw)) - float(np.mean(t0s))) * 100.0, 4),
            "delta_vs_T1_pp": round((float(np.mean(t_sw)) - float(np.mean(t1s))) * 100.0, 4),
        })
    if f_time_rows:
        atomic_write_csv(tables / "f_time_adaptive_switch.csv", list(f_time_rows[0].keys()), f_time_rows)


def run_stage_3(root_dir: Path, hb: HeartbeatManager, deadline: float, disk_gib: float, device: torch.device) -> None:
    """Stage III: D remaining domains (SD20 C_flickr30k + SD14 G/D/C_flickr30k) + E 2x2 interaction + F autonomous."""
    ledger = root_dir / "ledger.jsonl"
    forbidden = _load_forbidden(root_dir)
    ft = strict_load_json(root_dir / "provenance" / "frozen_tstar.json")
    gates = strict_load_json(root_dir / "provenance" / "frozen_gates_c1.json")

    # 1. Remaining D external domains (finish any paused D block + C_flickr30k + SD14)
    _run_d_domain_suite(root_dir, hb, deadline, disk_gib, device, forbidden, ft, gates, models=("sd20",), domains=("D", "C_flickr30k"), n_test_blks=6)
    _run_d_domain_suite(root_dir, hb, deadline, disk_gib, device, forbidden, ft, gates, models=("sd14",), domains=("old_nmem", "G", "D", "C_flickr30k"), n_test_blks=4)
    analyze_phase_d_external(root_dir)

    # 2. Phase E: 2x2 Timestep x Dynamic Routing Interaction (470000: SD20 6 blks, SD14 4 blks)
    for model, n_blocks in (("sd20", 6), ("sd14", 4)):
        pending = [b for b in range(n_blocks) if not (root_dir / "runs" / "E" / f"E_{model}_b{b:02d}.meta.json").exists()]
        if not pending:
            continue
        ok, why = _budget_ok(deadline, 60.0, root_dir, disk_gib)
        if not ok:
            print(f"[Stage3] Pause before E {model}: {why}", flush=True)
            break
        t_star = int(ft["models"][model]["t_star"])
        g_m = gates["models"][model]

        # Fit t*-specific gate strictly from B_screen 6 blocks negatives (same q80/q_af rule, zero leakage!)
        b_scr_blks = [np.load(root_dir / "runs" / "B_screen" / f"time_screen_{model}_b{b:02d}.npz", allow_pickle=False) for b in range(6)]
        ts_arr = [int(x) for x in b_scr_blks[0]["timesteps"].tolist()]
        its = ts_arr.index(t_star)
        n_mem = int((b_scr_blks[0]["labels"] == 1).sum())
        gamma = GAMMA_BY_MODEL[model]
        nts_neg = np.concatenate([d["N_mat"][its, n_mem:, :] for d in b_scr_blks], axis=1).astype(np.float64)
        c_neg = np.concatenate([d["C_low"][n_mem:, :] for d in b_scr_blks], axis=1).astype(np.float64)
        c_off_ts = float(np.median(c_neg))

        if model == "sd20":
            pairs_ts = 0.5 * (nts_neg[:, 0::2] + nts_neg[:, 1::2])
            dyn_981 = {**g_m["F1_v3"], "id": "Dyn_981", "t_high": 981}
            dyn_ts = {"id": "Dyn_tstar", "kind": "F1_v3", "t_high": t_star, "gate_th": float(np.percentile(pairs_ts.ravel(), 80.0)), "exit_c_offset": c_off_ts}
        else:
            af_q = float(g_m["best_Angle_first"]["q_pct"])
            h1l1_ts = nts_neg + gamma * c_neg
            dyn_981 = {**g_m["best_Angle_first"], "id": "Dyn_981", "t_high": 981}
            dyn_ts = {"id": "Dyn_tstar", "kind": "Angle_first", "t_high": t_star, "gate_th": float(np.percentile(h1l1_ts.ravel(), af_q)), "exit_c_offset": c_off_ts}

        cfgs = [
            {"id": "H3L1_981", "kind": "static", "high": 3, "low": 1, "t_high": 981},
            dyn_981,
            {"id": "H3L1_tstar", "kind": "static", "high": 3, "low": 1, "t_high": t_star},
            dyn_ts,
        ]
        pipe, spec, pred_type, t_map = load_verified_pipeline(model, device)
        prompts, ids, labels = _load_old_prompts(model)
        uc, conds = preencode_prompts(pipe, prompts, device)
        try:
            for b in pending:
                ok, why = _budget_ok(deadline, 60.0, root_dir, disk_gib)
                if not ok:
                    break
                hb.update("E", f"{model}_b{b:02d}", force=True)
                meta = run_multi_method_block(
                    pipe, model, "E", "interaction_e", b, cfgs, pred_type, t_map,
                    prompts, ids, labels, uc, conds, forbidden[model], root_dir / "runs" / "E", device,
                )
                append_jsonl(ledger, {"utc": utc_now_iso(), "phase": "E", "model": model, "block": b, "elapsed_sec": meta["elapsed_sec"]})
                print(f"[E] {model} b{b:02d} done ({meta['elapsed_sec']:.1f}s)", flush=True)
        finally:
            del pipe, conds
            gc.collect()
            torch.cuda.empty_cache()

    analyze_phase_e_interaction(root_dir)
    _run_f_autonomous_analyses_and_gpu(root_dir, hb, deadline, disk_gib, device)


def run_all_cpu_and_audit(root_dir: Path, hb: HeartbeatManager) -> None:
    hb.update("CPU", "recompute_all_tables", force=True)
    if (root_dir / "runs" / "B_coarse").exists():
        analyze_b_coarse_and_select_shortlist(root_dir)
    if (root_dir / "runs" / "B_screen").exists():
        analyze_b_screening_scale_and_crosst(root_dir)
    build_and_verify_c1_gates(root_dir)
    analyze_c4_workloads(root_dir)
    analyze_phase_v(root_dir)
    analyze_phase_d_external(root_dir)
    analyze_phase_e_interaction(root_dir)
    if (root_dir / "runs" / "D").exists():
        _run_f_autonomous_analyses_and_gpu(root_dir, hb, time.time() + 3600, 100.0, torch.device("cpu"))

    hb.update("Z_audit", "independent_audit_and_tamper_test", force=True)
    aud = run_independent_audit_with_tamper_test(root_dir)
    print(f"[Z] Independent Audit: all_passed={aud['all_passed']}, tamper_caught={aud['tamper_self_test_caught']}, max_diff={aud['max_abs_diff']:.2e}", flush=True)

    hb.update("PLOT", "plotting_6_figures", force=True)
    _run_plotting(root_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Night04 Unified 3-Stage Orchestrator")
    parser.add_argument("--root", type=str, default=None)
    parser.add_argument("--stage", type=str, choices=["1", "2", "3", "all"], default="all")
    parser.add_argument("--budget-hours", type=float, default=12.0)
    parser.add_argument("--disk-budget-gib", type=float, default=100.0)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    root_dir = Path(args.root) if args.root else (PROJECT_ROOT / "outputs" / "night04" / utc_batch_id())
    root_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    deadline = t_start + args.budget_hours * 3600.0
    hb = HeartbeatManager(root_dir / "heartbeat.json", args.stage, deadline, args.disk_budget_gib, root_dir)

    with ExclusiveLock(root_dir / ".runner.lock"):
        if not (root_dir / "plan.json").exists():
            hb.update("P", "preflight", force=True)
            print("[P] Running Night04 Phase P preflight & R3 independent recomputation...", flush=True)
            run_phase_p(root_dir, stage_hours=args.budget_hours, disk_budget_gib=args.disk_budget_gib)
            print("[P] Phase P PASSED!", flush=True)

        if not (root_dir / "data_registry.json").exists():
            hb.update("A", "external_data_audit", force=True)
            print("[A] Running Phase A external prompt acquisition, lineage & dedup audit...", flush=True)
            run_phase_a_data_setup(root_dir)
            print("[A] Phase A Data Registry & Splits FROZEN!", flush=True)

        write_readme(root_dir)

        if args.dry_run:
            print(f"[DRY-RUN] Night04 plan & external data frozen at {root_dir}. Exiting cleanly.", flush=True)
            return

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if args.smoke:
            _run_smoke(root_dir, device)
            return

        if args.cpu_only:
            run_all_cpu_and_audit(root_dir, hb)
            write_summary(root_dir, "final", (time.time() - t_start) / 60.0)
            return

        if args.stage in ("1", "all"):
            run_stage_1(root_dir, hb, deadline, args.disk_budget_gib, device)
            run_all_cpu_and_audit(root_dir, hb)
            p1 = write_summary(root_dir, "stage1", (time.time() - t_start) / 60.0)
            print(f"[Stage1] Complete! Summary -> {p1}", flush=True)

        if args.stage in ("2", "all"):
            s2_deadline = time.time() + args.budget_hours * 3600.0
            hb.stage = "2"; hb.deadline_epoch = s2_deadline
            run_stage_2(root_dir, hb, s2_deadline, args.disk_budget_gib, device)
            run_all_cpu_and_audit(root_dir, hb)
            p2 = write_summary(root_dir, "stage2", (time.time() - t_start) / 60.0)
            print(f"[Stage2] Complete! Summary -> {p2}", flush=True)

        if args.stage in ("3", "all"):
            s3_deadline = time.time() + args.budget_hours * 3600.0
            hb.stage = "3"; hb.deadline_epoch = s3_deadline
            run_stage_3(root_dir, hb, s3_deadline, args.disk_budget_gib, device)
            run_all_cpu_and_audit(root_dir, hb)
            pf = write_summary(root_dir, "final", (time.time() - t_start) / 60.0)
            print(f"[Stage3] Complete! Final summary -> {pf}", flush=True)

        hb.update("DONE", "all_complete", status="completed", force=True)


if __name__ == "__main__":
    main()
