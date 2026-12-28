"""Master unattended runner for Night05 (Stages I, II, III, smoke, preview, cpu_report, audit, plot) with strict wall-clock & resume."""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from anisotropy_mem.config import PROMPTS_DIR, load_prompts
from experiments.night05.analysis import run_all_cpu_analyses
from experiments.night05.common import (
    GAMMA_BY_MODEL,
    NIGHT05_OUT_BASE,
    PROJECT_ROOT,
    QUANT_PYTHON,
    Heartbeat,
    ProcessLock,
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    block_seeds,
    derive_rng,
    sha256_file,
    strict_load_json,
    utc_batch_id,
    utc_now_iso,
)
from experiments.night05.gpu_engine import (
    generate_n1_latents,
    load_verified_pipeline,
    preencode_prompts,
    probe_exact,
    run_dynamic_550000_block,
    run_e2e_timing_benchmark,
    run_h3l1_native_block,
    run_prospective_530000_block,
    run_smoke_test,
)
from experiments.night05.independent_audit import run_independent_audit
from experiments.night05.metrics import compute_binary_summary
from experiments.night05.models_pr import (
    develop_and_freeze_p_models,
    develop_and_freeze_r_and_g_models,
    extract_rn_features_single_col,
    predict_ridge_std,
)
from experiments.night05.report import write_final_deliverables, write_research_cards_j3, write_stage_summary
from experiments.night05.roles_and_data import (
    build_role_and_external_manifests,
    collect_prior_xT_hashes,
    run_r4_preflight_checks,
)
from experiments.night05.text_features import extract_and_cache_all_text_features


def _update_runtime_ledger(out_dir: Path, stage_label: str, elapsed_sec: float) -> Dict[str, Any]:
    p = out_dir / "runtime_ledger.json"
    data = strict_load_json(p) if p.exists() else {"sessions": [], "cumulative_sec": 0.0}
    data["sessions"].append({"utc": utc_now_iso(), "stage": stage_label, "elapsed_sec": round(elapsed_sec, 2)})
    data["cumulative_sec"] = round(sum(s["elapsed_sec"] for s in data["sessions"]), 2)
    data["cumulative_min"] = round(data["cumulative_sec"] / 60.0, 2)
    atomic_write_json(p, data)
    return data


def _load_q_prompts_and_labels(model: str, role_m: Dict[str, Any]) -> Tuple[List[str], np.ndarray, List[str]]:
    mem_all = load_prompts(PROMPTS_DIR / ("sd2_mem.txt" if model == "sd20" else "sd1_mem.txt"))
    nmem_all = load_prompts(PROMPTS_DIR / ("sd2_nmem.txt" if model == "sd20" else "sd1_nmem.txt"))
    q_pos = role_m["old_pos_by_model"][model]["Q_pos"]
    q_neg = role_m["old_neg_shared"]["Q_neg"]
    prompts = [mem_all[i] for i in q_pos] + [nmem_all[i] for i in q_neg]
    labels = np.concatenate([np.ones(len(q_pos), dtype=np.int64), np.zeros(len(q_neg), dtype=np.int64)])
    sids = [f"{model}_qpos_{i:04d}" for i in q_pos] + [f"{model}_qneg_{i:04d}" for i in q_neg]
    return prompts, labels, sids


def _load_anchor_prompts(model: str, role_m: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    mem_all = load_prompts(PROMPTS_DIR / ("sd2_mem.txt" if model == "sd20" else "sd1_mem.txt"))
    nmem_all = load_prompts(PROMPTS_DIR / ("sd2_nmem.txt" if model == "sd20" else "sd1_nmem.txt"))
    a_neg = [nmem_all[i] for i in role_m["old_neg_shared"]["A_neg"]]
    a_pos = [mem_all[i] for i in role_m["old_pos_by_model"][model]["A_pos"]]
    return a_neg, a_pos


def _run_plotting(out_dir: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    res = subprocess.run(
        [str(QUANT_PYTHON), str(PROJECT_ROOT / "experiments" / "night05" / "plotting.py"), str(out_dir)],
        env=env,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Plotting failed: {res.stderr}\n{res.stdout}")


def _release_pipe(pipe) -> None:
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---- Stage I: Preflight, Roles, Text Features, R2 Dev/Screen, Freeze P/R/G, Smoke & Dev Timing ----

def run_stage_1(out_dir: Path, hb: Heartbeat, deadline_ts: float) -> Dict[str, Any]:
    t0 = time.time()
    hb.beat("stage1", "Preflight R4 known-answer checks & role manifest", force=True)
    preflight = run_r4_preflight_checks(out_dir)
    if not preflight["all_passed"]:
        raise RuntimeError(f"R4 preflight checks FAILED: {preflight}")
    append_jsonl(out_dir / "ledger.jsonl", {"utc": utc_now_iso(), "event": "preflight_passed"})

    forbidden = collect_prior_xT_hashes(out_dir)
    role_m = build_role_and_external_manifests(out_dir)
    write_research_cards_j3(out_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for model in ("sd20", "sd14"):
        hb.beat("stage1", f"Extracting text features & smoke test for {model}", force=True)
        pipe, _spec, pred_type, t_map = load_verified_pipeline(model, device)
        extract_and_cache_all_text_features(pipe, model, out_dir, device)
        run_smoke_test(pipe, model, pred_type, t_map, forbidden, out_dir, device)
        _release_pipe(pipe)

    hb.beat("stage1", "Fitting & freezing P, R, G models on R2 F/A roles", force=True)
    frozen_p = develop_and_freeze_p_models(out_dir, role_m)
    frozen_rg = develop_and_freeze_r_and_g_models(out_dir, role_m, frozen_p)

    # Dev timing (128 real requests per model from Q, using smoke-band throwaway x_T so zero formal leakage!)
    timing_forecast: Dict[str, Any] = {}
    for model in ("sd20", "sd14"):
        if time.time() > deadline_ts:
            break
        hb.beat("stage1", f"Running 128-req real E2E timing benchmark for {model}", force=True)
        pipe, _spec, pred_type, t_map = load_verified_pipeline(model, device)
        q_prompts, q_labels, _ = _load_q_prompts_and_labels(model, role_m)
        rng, _ = derive_rng(f"dev128_order_{model}")
        idx128 = rng.choice(len(q_prompts), size=128, replace=False)
        p128 = [q_prompts[i] for i in idx128]
        y128 = q_labels[idx128]
        xT_dev, _ = generate_n1_latents(pipe, block_seeds("dev_extra", 0 if model == "sd20" else 1, 4), device, set())
        bench = run_e2e_timing_benchmark(
            pipe, model, pred_type, t_map, p128, y128, frozen_p, frozen_rg,
            xT_dev.detach().cpu(), out_dir, device, tag="dev128", n_warmup=16,
        )
        timing_forecast[model] = bench["methods"]
        _release_pipe(pipe)

    # Freeze Stage II & III execution plan with auditable time estimate (+30% margin)
    plan = {
        "utc": utc_now_iso(),
        "batch_dir": str(out_dir),
        "stage2_targets": {
            "cal_520000_blocks": {"sd20": 8, "sd14": 8},
            "main_530000_blocks": {"sd20": 24, "sd14": 12},
            "ext_540000_blocks": {"sd20": 6, "sd14": 4},
        },
        "stage3_targets": {
            "dyn_550000_blocks": {"sd20": 24, "sd14": 8},
            "ext_560000_card_blocks": {"sd20_R16x8": 6, "sd20_G_anchor_tau": 6},
            "final_e2e_bench_requests": {"sd20": 512, "sd14": 512},
        },
        "dev128_timing_ms": timing_forecast,
    }
    plan_sha = atomic_write_json(out_dir / "plan.json", plan)
    (out_dir / "plan.sha256").write_text(plan_sha + "\n", encoding="utf-8")

    rt = _update_runtime_ledger(out_dir, "stage1", time.time() - t0)
    write_stage_summary(out_dir, 1, rt["cumulative_min"], "Stage II: 530000 prospective R+P+J (SD20 24b, SD14 12b), 520000 cal (8b/model), 540000 ext test (SD20 6b, SD14 4b).")
    append_jsonl(out_dir / "ledger.jsonl", {"utc": utc_now_iso(), "event": "stage1_completed", "elapsed_sec": round(time.time() - t0, 2)})
    return plan


# ---- Stage II: 530000 Main Confirm (R + P-old + J), 520000 Cal, 540000 External Test ----

def run_stage_2(out_dir: Path, hb: Heartbeat, deadline_ts: float) -> bool:
    t0 = time.time()
    role_m = strict_load_json(out_dir / "role_manifest.json")
    frozen_rg = strict_load_json(out_dir / "provenance" / "frozen_rg_models.json")
    plan = strict_load_json(out_dir / "plan.json")
    prior_d = strict_load_json(out_dir / "provenance" / "prior_xT_hashes_r1_r4.json")
    forbidden: Set[str] = set(prior_d["hashes"])

    # Also add any already-completed Night05 block hashes so resume never collides
    for mp in (out_dir / "runs").rglob("*.meta.json"):
        try:
            m = strict_load_json(mp)
            forbidden.update(str(h) for h in m.get("col_xT_hashes", []))
        except Exception:
            pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_done = True

    # Priority order: SD20 first (530000 -> 520000 -> 540000), then SD14 (530000 -> 520000 -> 540000)
    for model in ("sd20", "sd14"):
        if time.time() > deadline_ts:
            all_done = False
            break
        pipe, _spec, pred_type, t_map = load_verified_pipeline(model, device)
        q_prompts, q_labels, q_sids = _load_q_prompts_and_labels(model, role_m)
        a_neg_p, a_pos_p = _load_anchor_prompts(model, role_m)

        hb.beat("stage2", f"Pre-encoding {model} prompts", force=True)
        uncond_1, q_conds = preencode_prompts(pipe, q_prompts, device)
        _, a_neg_conds = preencode_prompts(pipe, a_neg_p, device)
        _, a_pos_conds = preencode_prompts(pipe, a_pos_p, device)

        # 1. 530000 Main Confirmation
        n_m53 = int(plan["stage2_targets"]["main_530000_blocks"][model])
        for b in range(n_m53):
            if time.time() > deadline_ts:
                all_done = False
                break
            hb.beat("stage2", f"530000 main confirm {model} b{b:02d}/{n_m53}")
            meta = run_prospective_530000_block(
                pipe, model, b, pred_type, t_map, uncond_1,
                a_neg_conds, a_pos_conds, q_conds, q_labels, q_sids,
                frozen_rg, forbidden, out_dir, device, save_raw_32=(b == 0),
            )
            append_jsonl(out_dir / "ledger.jsonl", {"utc": utc_now_iso(), "event": "530000_block", "model": model, "block": b, "sec": meta["elapsed_sec"]})
            if (b + 1) % 4 == 0:
                run_all_cpu_analyses(out_dir)

        if not all_done:
            _release_pipe(pipe)
            break

        # Pre-encode external cal & test prompts for this model
        ext_dir = out_dir / "data_external"
        ext_cal_conds: Dict[str, Tuple[List[torch.Tensor], List[str]]] = {}
        ext_tst_conds: Dict[str, Tuple[List[torch.Tensor], List[str]]] = {}
        # Also Q_neg for old_nmem calibration reference
        n_qpos = int((q_labels == 1).sum())
        ext_cal_conds["Q_neg"] = (q_conds[n_qpos:], q_sids[n_qpos:])
        for dom in ("G", "D", "COCO"):
            items = strict_load_json(ext_dir / f"source_{dom}.json")
            cal_it = [it for it in items if it["split"] == "cal"]
            tst_it = [it for it in items if it["split"] == "test"]
            _, cc = preencode_prompts(pipe, [it["prompt"] for it in cal_it], device)
            _, tc = preencode_prompts(pipe, [it["prompt"] for it in tst_it], device)
            ext_cal_conds[dom] = (cc, [it["anon_id"] for it in cal_it])
            ext_tst_conds[dom] = (tc, [it["anon_id"] for it in tst_it])

        # 2. 520000 Calibration (8 blocks, shared x_T across Q_neg/G/D/COCO per block!)
        n_cal = int(plan["stage2_targets"]["cal_520000_blocks"][model])
        for b in range(n_cal):
            if time.time() > deadline_ts:
                all_done = False
                break
            seeds = block_seeds("cal", b, 3)
            # Check if all 4 domains already done for this block
            doms_cal = ("Q_neg", "G", "D", "COCO")
            if all((out_dir / "runs" / "cal_520000" / f"Cal_{d}_{model}_b{b:02d}.meta.json").exists() for d in doms_cal):
                continue
            xT_gpu, col_hashes = generate_n1_latents(pipe, seeds, device, forbidden)
            for dom in doms_cal:
                hb.beat("stage2", f"520000 cal {model} {dom} b{b:02d}/{n_cal}")
                c_list, sid_list = ext_cal_conds[dom]
                run_h3l1_native_block(
                    pipe, model, "cal", dom, b, pred_type, t_map, uncond_1,
                    c_list, sid_list, xT_gpu, seeds, col_hashes,
                    out_dir / "runs" / "cal_520000", "Cal", device,
                )
            forbidden.update(col_hashes)

        if not all_done:
            _release_pipe(pipe)
            break

        # 3. 540000 External Test (6 blocks SD20, 4 blocks SD14, shared x_T across G/D/COCO per block!)
        n_ext = int(plan["stage2_targets"]["ext_540000_blocks"][model])
        for b in range(n_ext):
            if time.time() > deadline_ts:
                all_done = False
                break
            seeds = block_seeds("ext_test", b, 3)
            doms_tst = ("G", "D", "COCO")
            if all((out_dir / "runs" / "ext_540000" / f"Ext_{d}_{model}_b{b:02d}.meta.json").exists() for d in doms_tst):
                continue
            xT_gpu, col_hashes = generate_n1_latents(pipe, seeds, device, forbidden)
            for dom in doms_tst:
                hb.beat("stage2", f"540000 ext test {model} {dom} b{b:02d}/{n_ext}")
                c_list, sid_list = ext_tst_conds[dom]
                run_h3l1_native_block(
                    pipe, model, "ext_test", dom, b, pred_type, t_map, uncond_1,
                    c_list, sid_list, xT_gpu, seeds, col_hashes,
                    out_dir / "runs" / "ext_540000", "Ext", device,
                )
            forbidden.update(col_hashes)

        _release_pipe(pipe)

    run_all_cpu_analyses(out_dir)
    rt = _update_runtime_ledger(out_dir, "stage2", time.time() - t0)
    write_stage_summary(out_dir, 2, rt["cumulative_min"], "Stage III: 550000 dynamic G confirmation (SD20 24b, SD14 8b), 512-req real E2E timing, 560000 autonomous cards, Phase Z independent audit & plots.")
    append_jsonl(out_dir / "ledger.jsonl", {"utc": utc_now_iso(), "event": "stage2_completed", "all_done": all_done, "elapsed_sec": round(time.time() - t0, 2)})
    return all_done


# ---- Stage III: 550000 Dynamic G, 512-req E2E Bench, 560000 Autonomous Cards, Audit & Plots ----

def _run_560000_autonomous_cards(
    pipe,
    pred_type: str,
    t_map: Dict[int, torch.Tensor],
    uncond_1: torch.Tensor,
    a_neg16_conds: Sequence[torch.Tensor],
    q_conds: Sequence[torch.Tensor],
    q_labels: np.ndarray,
    frozen_rg: Dict[str, Any],
    forbidden: Set[str],
    out_dir: Path,
    device: torch.device,
    hb: Heartbeat,
    deadline_ts: float,
) -> None:
    """Validate Card 2 (R_16x8 vs R_8x16 on 560000 b00..b05) and Card 3 (G_anchor_tau on 560000 b10..b15) on SD20."""
    ext_dir = out_dir / "runs" / "ext_560000"
    ext_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "tables" / "ext56_autonomous_cards.csv"
    t981, t1 = t_map[981], t_map[1]
    gamma = GAMMA_BY_MODEL["sd20"]
    cfg = frozen_rg["models"]["sd20"]
    hist_med16 = np.asarray(cfg["hist_anchor_med_16"], dtype=np.float64)
    hist_med8 = hist_med16[:8]
    rn16_model = cfg["R_N16"]["model"]
    c0_r5 = float(cfg["G"]["c0_r5"])
    tau_r5 = float(cfg["G"]["tau_r5"])

    card_rows: List[Dict[str, Any]] = []

    # Card 2: 16 candidates x 8 anchors vs 8 candidates x 16 anchors (6 blocks: b00..b05)
    c2_tprs_16x8, c2_tprs_8x16, c2_tprs_rand = [], [], []
    for b in range(6):
        if time.time() > deadline_ts:
            break
        npz_p = ext_dir / f"Card2_R16x8_sd20_b{b:02d}.npz"
        if npz_p.exists():
            d = np.load(npz_p, allow_pickle=False)
            Q_N = d["Q_N"].astype(np.float64)
            A_N = d["A16_N"].astype(np.float64)
        else:
            hb.beat("stage3", f"560000 Card2 R_16x8 sd20 b{b:02d}/6")
            seeds = block_seeds("ext_cards", b, 16)
            xT_gpu, col_h = generate_n1_latents(pipe, seeds, device, forbidden)
            A_N = np.empty((16, 16), dtype=np.float32)
            for i in range(16):
                for ch in range(4):
                    nv, _, _ = probe_exact(pipe, uncond_1, a_neg16_conds[i], xT_gpu[4*ch : 4*(ch+1)], t981, pred_type)
                    A_N[i, 4*ch : 4*(ch+1)] = nv
            Q_N = np.empty((len(q_conds), 16), dtype=np.float32)
            for i in range(len(q_conds)):
                for ch in range(4):
                    nv, _, _ = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[4*ch : 4*(ch+1)], t981, pred_type)
                    Q_N[i, 4*ch : 4*(ch+1)] = nv
            np.savez(npz_p, Q_N=Q_N, A16_N=A_N, labels=q_labels)
            forbidden.update(col_h)

        # Prospective scores: 8x16 uses first 8 cols & all 16 anchors; 16x8 uses all 16 cols & first 8 anchors
        X_8x16 = np.array([extract_rn_features_single_col(A_N[:, c], hist_med16) for c in range(8)])
        X_16x8 = np.array([extract_rn_features_single_col(A_N[:8, c], hist_med8) for c in range(16)])
        p_8x16 = predict_ridge_std(rn16_model, X_8x16)
        p_16x8 = predict_ridge_std(rn16_model, X_16x8)
        top3_8x16 = np.argsort(-p_8x16)[:3]
        top3_16x8 = np.argsort(-p_16x8)[:3]
        c2_tprs_8x16.append(compute_binary_summary(q_labels, Q_N[:, top3_8x16].mean(axis=1), 0.01)["strict_tpr"])
        c2_tprs_16x8.append(compute_binary_summary(q_labels, Q_N[:, top3_16x8].mean(axis=1), 0.01)["strict_tpr"])
        # Sample 100 random triples from 16 cols
        rng, _ = derive_rng(f"card2_rand_{b}")
        r_tprs = [compute_binary_summary(q_labels, Q_N[:, rng.choice(16, 3, replace=False)].mean(axis=1), 0.01)["strict_tpr"] for _ in range(100)]
        c2_tprs_rand.append(float(np.mean(r_tprs)))

    if c2_tprs_16x8:
        card_rows.append({
            "card": "Card2_R_16x8_vs_8x16", "model": "sd20", "n_blocks": len(c2_tprs_16x8),
            "summary": f"16x8 TPR1={np.mean(c2_tprs_16x8)*100:.2f}% vs 8x16={np.mean(c2_tprs_8x16)*100:.2f}% vs Rand={np.mean(c2_tprs_rand)*100:.2f}% (delta 16x8-8x16={(np.mean(c2_tprs_16x8)-np.mean(c2_tprs_8x16))*100:+.2f} pp)",
        })

    # Card 3: Anchor-calibrated per-block early-exit threshold tau_b = q80(A_neg16_s1_b) (6 blocks: b10..b15)
    c3_h3l1, c3_f1, c3_atau, c3_miss_f1, c3_miss_atau, c3_ex_atau = [], [], [], [], [], []
    for b in range(10, 16):
        if time.time() > deadline_ts:
            break
        npz_p = ext_dir / f"Card3_G_anchor_tau_sd20_b{b:02d}.npz"
        if npz_p.exists():
            d = np.load(npz_p, allow_pickle=False)
            Q_N3, Q_C1, A_N2 = d["Q_N3"].astype(np.float64), d["Q_C1"].astype(np.float64), d["A16_N2"].astype(np.float64)
        else:
            hb.beat("stage3", f"560000 Card3 G_anchor_tau sd20 b{b:02d}")
            seeds = block_seeds("ext_cards", b, 3)
            xT_gpu, col_h = generate_n1_latents(pipe, seeds, device, forbidden)
            A_N2 = np.empty((16, 2), dtype=np.float32)
            for i in range(16):
                nv, _, _ = probe_exact(pipe, uncond_1, a_neg16_conds[i], xT_gpu[:2], t981, pred_type)
                A_N2[i] = nv
            Q_N3 = np.empty((len(q_conds), 3), dtype=np.float32)
            Q_C1 = np.empty((len(q_conds),), dtype=np.float32)
            for i in range(len(q_conds)):
                nv, _, _ = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[:3], t981, pred_type)
                _, cv, _ = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[:1], t1, pred_type)
                Q_N3[i] = nv
                Q_C1[i] = cv[0]
            np.savez(npz_p, Q_N3=Q_N3, Q_C1=Q_C1, A16_N2=A_N2, labels=q_labels)
            forbidden.update(col_h)

        tau_b = float(np.percentile(A_N2.mean(axis=1), 80))
        s1 = Q_N3[:, :2].mean(axis=1)
        s_h3l1 = Q_N3.mean(axis=1) + gamma * Q_C1
        ex_f1 = s1 < tau_r5
        ex_at = s1 < tau_b
        s_f1 = np.where(ex_f1, s1 + gamma * c0_r5, s_h3l1)
        s_at = np.where(ex_at, s1 + gamma * c0_r5, s_h3l1)
        bm_r = compute_binary_summary(q_labels, s_h3l1, 0.01)
        bm_f = compute_binary_summary(q_labels, s_f1, 0.01)
        bm_a = compute_binary_summary(q_labels, s_at, 0.01)
        pos = (q_labels == 1)
        det_r = s_h3l1 >= bm_r["threshold"]
        det_f = s_f1 >= bm_f["threshold"]
        det_a = s_at >= bm_a["threshold"]
        c3_h3l1.append(bm_r["strict_tpr"])
        c3_f1.append(bm_f["strict_tpr"])
        c3_atau.append(bm_a["strict_tpr"])
        c3_miss_f1.append(int(np.sum(pos & det_r & (~det_f) & ex_f1)))
        c3_miss_atau.append(int(np.sum(pos & det_r & (~det_a) & ex_at)))
        c3_ex_atau.append(float(ex_at.mean()))

    if c3_atau:
        card_rows.append({
            "card": "Card3_G_anchor_tau", "model": "sd20", "n_blocks": len(c3_atau),
            "summary": f"H3L1={np.mean(c3_h3l1)*100:.2f}%, F1_r5={np.mean(c3_f1)*100:.2f}% (miss={sum(c3_miss_f1)}), G_anchor_tau={np.mean(c3_atau)*100:.2f}% (miss={sum(c3_miss_atau)}, exit={np.mean(c3_ex_atau)*100:.1f}%)",
        })

    if card_rows:
        atomic_write_csv(res_path, ["card", "model", "n_blocks", "summary"], card_rows)


def run_stage_3(out_dir: Path, hb: Heartbeat, deadline_ts: float) -> bool:
    t0 = time.time()
    role_m = strict_load_json(out_dir / "role_manifest.json")
    frozen_p = strict_load_json(out_dir / "provenance" / "frozen_p_models.json")
    frozen_rg = strict_load_json(out_dir / "provenance" / "frozen_rg_models.json")
    plan = strict_load_json(out_dir / "plan.json")
    prior_d = strict_load_json(out_dir / "provenance" / "prior_xT_hashes_r1_r4.json")
    forbidden: Set[str] = set(prior_d["hashes"])
    for mp in (out_dir / "runs").rglob("*.meta.json"):
        try:
            forbidden.update(str(h) for h in strict_load_json(mp).get("col_xT_hashes", []))
        except Exception:
            pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_done = True

    for model in ("sd20", "sd14"):
        if time.time() > deadline_ts:
            all_done = False
            break
        pipe, _spec, pred_type, t_map = load_verified_pipeline(model, device)
        q_prompts, q_labels, q_sids = _load_q_prompts_and_labels(model, role_m)
        a_neg_p, _ = _load_anchor_prompts(model, role_m)
        uncond_1, q_conds = preencode_prompts(pipe, q_prompts, device)
        _, a_neg16_conds = preencode_prompts(pipe, a_neg_p[:16], device)

        # 1. 550000 Dynamic Confirmation
        n_dyn = int(plan["stage3_targets"]["dyn_550000_blocks"][model])
        for b in range(n_dyn):
            if time.time() > deadline_ts:
                all_done = False
                break
            hb.beat("stage3", f"550000 dynamic G {model} b{b:02d}/{n_dyn}")
            meta = run_dynamic_550000_block(
                pipe, model, b, pred_type, t_map, uncond_1,
                a_neg16_conds, q_conds, q_labels, q_sids,
                frozen_rg, forbidden, out_dir, device, full_baselines=(b < 8),
            )
            append_jsonl(out_dir / "ledger.jsonl", {"utc": utc_now_iso(), "event": "550000_block", "model": model, "block": b, "sec": meta["elapsed_sec"]})

        # 2. Final 512-request real E2E timing benchmark
        if time.time() < deadline_ts:
            hb.beat("stage3", f"Running 512-req final E2E timing benchmark for {model}", force=True)
            rng, _ = derive_rng(f"final512_stream_{model}")
            idx512 = rng.integers(0, len(q_prompts), size=512)
            p512 = [q_prompts[i] for i in idx512]
            y512 = q_labels[idx512]
            xT_b, _ = generate_n1_latents(pipe, block_seeds("dev_extra", 10 if model == "sd20" else 11, 4), device, set())
            run_e2e_timing_benchmark(
                pipe, model, pred_type, t_map, p512, y512, frozen_p, frozen_rg,
                xT_b.detach().cpu(), out_dir, device, tag="final512", n_warmup=16,
            )

        # 3. 560000 Autonomous Research Cards on SD20
        if model == "sd20" and time.time() < deadline_ts:
            _run_560000_autonomous_cards(
                pipe, pred_type, t_map, uncond_1, a_neg16_conds, q_conds, q_labels,
                frozen_rg, forbidden, out_dir, device, hb, deadline_ts,
            )

        _release_pipe(pipe)

    # Full CPU recomputation + Phase Z independent audit + publication plots + final deliverables
    hb.beat("stage3", "Running full CPU analysis, Phase Z independent audit, and plotting", force=True)
    run_all_cpu_analyses(out_dir)
    audit = run_independent_audit(out_dir)
    _run_plotting(out_dir)
    rt = _update_runtime_ledger(out_dir, "stage3", time.time() - t0)
    write_final_deliverables(out_dir, rt)
    append_jsonl(out_dir / "ledger.jsonl", {"utc": utc_now_iso(), "event": "stage3_completed", "all_done": all_done, "audit_passed": audit["all_passed"]})
    return all_done


def main() -> None:
    ap = argparse.ArgumentParser(description="Night05 Research Runner")
    ap.add_argument("--mode", required=True, choices=["preview", "smoke", "stage1", "stage2", "stage3", "all", "cpu_report", "audit", "plot"])
    ap.add_argument("--batch-dir", type=str, default="")
    ap.add_argument("--max-stage-hours", type=float, default=12.0)
    ap.add_argument("--reserve-min", type=float, default=60.0)
    args = ap.parse_args()

    out_dir = Path(args.batch_dir) if args.batch_dir else (NIGHT05_OUT_BASE / utc_batch_id())
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "preview":
        print(f"Night05 Preview | batch_dir={out_dir} | max_stage_hours={args.max_stage_hours} | reserve_min={args.reserve_min}")
        print("Stages: stage1 (preflight+roles+features+dev+smoke+dev128), stage2 (530000+520000+540000), stage3 (550000+final512+560000+audit+plots)")
        return

    if args.mode == "cpu_report":
        run_all_cpu_analyses(out_dir)
        rt = strict_load_json(out_dir / "runtime_ledger.json") if (out_dir / "runtime_ledger.json").exists() else {}
        write_final_deliverables(out_dir, rt)
        print("CPU report recomputation completed.")
        return

    if args.mode == "audit":
        res = run_independent_audit(out_dir)
        print(f"Independent audit completed: all_passed={res['all_passed']} ({res['n_checks']} checks)")
        if not res["all_passed"]:
            sys.exit(1)
        return

    if args.mode == "plot":
        _run_plotting(out_dir)
        print("Plotting completed.")
        return

    hb = Heartbeat(out_dir / "heartbeat.json", interval_sec=60.0)
    with ProcessLock(out_dir / ".runner.lock"):
        stage_budget_sec = max(600.0, (args.max_stage_hours * 3600.0) - (args.reserve_min * 60.0))
        deadline = time.time() + stage_budget_sec

        if args.mode == "smoke":
            forbidden = collect_prior_xT_hashes(out_dir)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            for m in ("sd20", "sd14"):
                pipe, _, pt, t_map = load_verified_pipeline(m, device)
                run_smoke_test(pipe, m, pt, t_map, forbidden, out_dir, device)
                _release_pipe(pipe)
            print("Smoke test passed for both models.")
        elif args.mode == "stage1":
            run_stage_1(out_dir, hb, deadline)
        elif args.mode == "stage2":
            run_stage_2(out_dir, hb, deadline)
        elif args.mode == "stage3":
            run_stage_3(out_dir, hb, deadline)
        elif args.mode == "all":
            run_stage_1(out_dir, hb, time.time() + stage_budget_sec)
            run_stage_2(out_dir, hb, time.time() + stage_budget_sec)
            run_stage_3(out_dir, hb, time.time() + stage_budget_sec)


if __name__ == "__main__":
    main()
