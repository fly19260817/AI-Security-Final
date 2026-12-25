"""Phase L: Real GPU forward score parity verification and native latency/VRAM benchmarking."""

from __future__ import annotations

import csv
import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from anisotropy_mem.config import MODEL_SPECS, load_prompts, make_prompt_id
from anisotropy_mem.io_utils import atomic_write_json
from anisotropy_mem.metrics import compute_anisotropy_metric, probe_single_timestep
from anisotropy_mem.pipeline import encode_prompt_pair, get_prediction_type, load_sd_pipeline
from experiments.night02.bank import load_block_bank
from experiments.night02.metrics import (
    aggregate_norm_matrix,
    compute_binary_metrics,
    compute_method_scores,
    rotation_indices,
    strict_roc_operating_point_by_fp_cap,
)


def _select_evenly_spaced_indices(n_total: int, k: int) -> List[int]:
    if k >= n_total:
        return list(range(n_total))
    return [int(round(i * (n_total - 1) / (k - 1))) for i in range(k)]


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    tmp.replace(path)


def _probe_method_native(
    pipe,
    uncond_1: torch.Tensor,
    cond_1: torch.Tensor,
    xT_h: torch.Tensor,
    xT_l: Optional[torch.Tensor],
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    pred_type: str,
    gamma: float,
    aggregation: str,
    chunk_size: Optional[int] = None,
) -> float:
    """Run native UNet forward pass(es) for one prompt under (h, l, aggregation) using inference_mode."""
    h = xT_h.shape[0]
    with torch.inference_mode():
        if chunk_size is not None and h > chunk_size:
            n_parts = []
            for start in range(0, h, chunk_size):
                sub_x = xT_h[start:start + chunk_size]
                bh = sub_x.shape[0]
                uc = uncond_1.repeat(bh, 1, 1)
                c = cond_1.repeat(bh, 1, 1)
                hp = probe_single_timestep(
                    pipe.unet, pipe.scheduler, sub_x, uc, c, t_high,
                    prediction_type=pred_type, mode="x,c|x", normalization="none", score_mode="exact",
                )
                n_parts.append(hp.per_sample_norm.float().cpu().numpy())
            per_n = np.concatenate(n_parts, axis=0)
        else:
            uc_h = uncond_1.repeat(h, 1, 1)
            c_h = cond_1.repeat(h, 1, 1)
            hp = probe_single_timestep(
                pipe.unet, pipe.scheduler, xT_h, uc_h, c_h, t_high,
                prediction_type=pred_type, mode="x,c|x", normalization="none", score_mode="exact",
            )
            per_n = hp.per_sample_norm.float().cpu().numpy()

        n_agg, _ = aggregate_norm_matrix(per_n.reshape(1, -1), aggregation)
        score = float(n_agg[0])

        if xT_l is not None and xT_l.shape[0] > 0:
            l = xT_l.shape[0]
            uc_l = uncond_1.repeat(l, 1, 1)
            c_l = cond_1.repeat(l, 1, 1)
            lp = probe_single_timestep(
                pipe.unet, pipe.scheduler, xT_l, uc_l, c_l, t_low,
                prediction_type=pred_type, mode="x,c|x", normalization="none", score_mode="exact",
            )
            c_val = float(lp.per_sample_cosine.float().mean().item())
            score = score + float(gamma) * c_val

    return score


def run_phase_l_benchmark(
    root_dir: Path,
    design: Dict[str, Any],
    models: Sequence[str] = ("sd20", "sd14"),
    smoke_mode: bool = False,
) -> Dict[str, Any]:
    """Run Phase L native score parity and latency/VRAM measurements on RTX 4090."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Phase L requires CUDA GPU.")

    banks_dir = root_dir / "banks"
    bench_dir = root_dir / "bench"
    tables_dir = root_dir / "tables"
    bench_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    matrix = design["matrix"]
    method_by_id = {m["id"]: m for m in matrix}
    budget_methods = [m for m in matrix if m["role"] in ("norm", "paper", "asymmetric")]
    bench_methods = budget_methods + [method_by_id["H8L0_trim1"]]

    parity_rows: List[Dict[str, Any]] = []
    latency_rows: List[Dict[str, Any]] = []
    raw_bench_rows: List[Dict[str, Any]] = []
    bench_prompt_manifest: Dict[str, Any] = {}
    summary: Dict[str, Any] = {}

    for model in models:
        bank_prefix = "S_" if smoke_mode else ""
        b0_path = banks_dir / f"{bank_prefix}{model}_b00.npz"
        if not b0_path.exists():
            continue

        spec = MODEL_SPECS[model]
        gamma = float(design["gamma"][model])
        max_p = 16 if smoke_mode else None
        mem_prompts = load_prompts(spec.mem_prompts, max_p)
        nmem_prompts = load_prompts(spec.nmem_prompts, max_p)
        all_prompts = mem_prompts + nmem_prompts
        all_ids = [make_prompt_id(p) for p in all_prompts]

        b0 = load_block_bank(b0_path)
        if [str(x) for x in b0["sample_ids"]] != all_ids:
            raise ValueError(f"Prompt ID mismatch between bank {b0_path} and prompt files.")

        pipe = load_sd_pipeline(spec, dtype=torch.bfloat16, device=device)
        pred_type = get_prediction_type(pipe, spec, override="auto")
        pipe.scheduler.set_timesteps(50, device=device)
        t_high = pipe.scheduler.timesteps[0]
        t_low = pipe.scheduler.timesteps[-1]

        # Register UNet input batch hook
        recorded_batches: List[int] = []

        def _hook(_mod, inputs):
            recorded_batches.append(int(inputs[0].shape[0]))

        hook_handle = pipe.unet.register_forward_pre_hook(_hook)

        # Select 32 fixed prompts (16 mem + 16 nmem evenly spaced)
        sel_m = _select_evenly_spaced_indices(len(mem_prompts), min(16, len(mem_prompts)))
        sel_n = _select_evenly_spaced_indices(len(nmem_prompts), min(16, len(nmem_prompts)))
        sel_idx = sel_m + [len(mem_prompts) + j for j in sel_n]
        bench_prompt_manifest[model] = {
            "indices": sel_idx,
            "sample_ids": [all_ids[i] for i in sel_idx],
            "n_mem": len(sel_m),
            "n_nmem": len(sel_n),
        }

        uncond_1, _ = encode_prompt_pair(pipe, "", num_images_per_prompt=1, device=device)
        xT_b0_cpu = torch.from_numpy(b0["x_T"]).to(dtype=torch.bfloat16)  # [8, C, H, W]

        # 1. Exact n=4 batch check (half0 original order 0..3) on 32 fixed prompts
        xT_h0_gpu = xT_b0_cpu[:4].to(device)
        n4_diffs = []
        for idx in sel_idx:
            _, cond_1 = encode_prompt_pair(pipe, all_prompts[idx], num_images_per_prompt=1, device=device)
            with torch.inference_mode():
                out = compute_anisotropy_metric(
                    pipe.unet, pipe.scheduler, xT_h0_gpu,
                    uncond_1.repeat(4, 1, 1), cond_1.repeat(4, 1, 1),
                    t_high, t_low, prediction_type=pred_type, gamma_1=gamma, gamma_2=1.0,
                    mode="x,c|x", normalization="none", score_mode="exact",
                )
            d_n = float(np.max(np.abs(out.per_sample_norm.float().cpu().numpy() - b0["N"][idx, :4])))
            d_c = float(np.max(np.abs(out.per_sample_cosine.float().cpu().numpy() - b0["C"][idx, :4])))
            n4_diffs.append(max(d_n, d_c))
        n4_max_diff = float(max(n4_diffs))
        parity_rows.append({
            "model": model,
            "block": 0,
            "scope": "exact_n4_half0_32prompts",
            "method": "n4_half0_exact",
            "n_prompts": len(sel_idx),
            "p50_abs_diff": float(np.percentile(n4_diffs, 50)),
            "p99_abs_diff": float(np.percentile(n4_diffs, 99)),
            "max_abs_diff": n4_max_diff,
            "pearson_r": "",
            "native_auc": "",
            "cached_auc": "",
            "delta_auc": "",
            "native_strict_tpr1": "",
            "cached_strict_tpr1": "",
            "delta_strict_tpr1_pp": "",
            "tp_flip_count": "",
            "fp_flip_count": "",
            "note": "PASS<=1e-4" if n4_max_diff <= 1e-4 else "EXCEEDED_1e-4",
        })

        # 2. Full-dataset native parity for H1L1 and H2L0 on b=0, r=0 (plus b=1,2 if triggered)
        blocks_to_check = [0]
        checked_blocks = 0
        while checked_blocks < len(blocks_to_check):
            blk = blocks_to_check[checked_blocks]
            checked_blocks += 1
            bpath = banks_dir / f"{bank_prefix}{model}_b{blk:02d}.npz"
            if not bpath.exists():
                continue
            bk = load_block_bank(bpath)
            labels = bk["labels"]
            xT_cpu = torch.from_numpy(bk["x_T"]).to(dtype=torch.bfloat16)
            native_tprs: Dict[str, float] = {}
            cached_tprs: Dict[str, float] = {}
            trigger_extra = False

            for mid in ("H1L1", "H2L0"):
                m = method_by_id[mid]
                idx_h, idx_l = rotation_indices(0, int(m["high"]), int(m["low"]))
                xT_h_gpu = xT_cpu[list(idx_h)].to(device)
                xT_l_gpu = xT_cpu[list(idx_l)].to(device) if len(idx_l) > 0 else None

                native_scores = np.empty(len(all_prompts), dtype=np.float64)
                for i, ptxt in enumerate(all_prompts):
                    _, c1 = encode_prompt_pair(pipe, ptxt, num_images_per_prompt=1, device=device)
                    native_scores[i] = _probe_method_native(
                        pipe, uncond_1, c1, xT_h_gpu, xT_l_gpu, t_high, t_low, pred_type, gamma, m["aggregation"]
                    )
                cached_scores, _ = compute_method_scores(bk["N"], bk["C"], m, 0, gamma)
                diffs = np.abs(native_scores - cached_scores)
                corr = float(np.corrcoef(native_scores, cached_scores)[0, 1]) if np.std(native_scores) > 0 else 1.0
                bm_nat = compute_binary_metrics(labels, native_scores, 0.01)
                bm_cac = compute_binary_metrics(labels, cached_scores, 0.01)
                native_tprs[mid] = bm_nat["strict_tpr"]
                cached_tprs[mid] = bm_cac["strict_tpr"]

                # Count TP/FP flips at strict 1% threshold
                th_n = bm_nat["strict_threshold"]
                th_c = bm_cac["strict_threshold"]
                pred_n = (native_scores >= th_n) if th_n is not None else np.zeros(len(labels), dtype=bool)
                pred_c = (cached_scores >= th_c) if th_c is not None else np.zeros(len(labels), dtype=bool)
                tp_flips = int((pred_n[labels == 1] != pred_c[labels == 1]).sum())
                fp_flips = int((pred_n[labels == 0] != pred_c[labels == 0]).sum())

                d_auc = bm_nat["auc"] - bm_cac["auc"]
                d_tpr_pp = (bm_nat["strict_tpr"] - bm_cac["strict_tpr"]) * 100.0
                if abs(d_auc) > 0.002 or abs(d_tpr_pp) > 1.0:
                    trigger_extra = True

                parity_rows.append({
                    "model": model,
                    "block": blk,
                    "scope": "full_dataset_r0",
                    "method": mid,
                    "n_prompts": len(all_prompts),
                    "p50_abs_diff": float(np.percentile(diffs, 50)),
                    "p99_abs_diff": float(np.percentile(diffs, 99)),
                    "max_abs_diff": float(diffs.max()),
                    "pearson_r": corr,
                    "native_auc": bm_nat["auc"],
                    "cached_auc": bm_cac["auc"],
                    "delta_auc": d_auc,
                    "native_strict_tpr1": bm_nat["strict_tpr"],
                    "cached_strict_tpr1": bm_cac["strict_tpr"],
                    "delta_strict_tpr1_pp": d_tpr_pp,
                    "tp_flip_count": tp_flips,
                    "fp_flip_count": fp_flips,
                    "note": "full_r0",
                })

            if blk == 0 and not smoke_mode:
                sign_nat = np.sign(native_tprs["H2L0"] - native_tprs["H1L1"])
                sign_cac = np.sign(cached_tprs["H2L0"] - cached_tprs["H1L1"])
                if sign_nat != sign_cac:
                    trigger_extra = True
                if trigger_extra:
                    for extra_b in (1, 2):
                        if (banks_dir / f"{model}_b{extra_b:02d}.npz").exists():
                            blocks_to_check.append(extra_b)

        # 3. Remaining budget methods parity on 32 fixed prompts (b=0, r=0)
        for m in budget_methods:
            mid = m["id"]
            if mid in ("H1L1", "H2L0"):
                continue
            idx_h, idx_l = rotation_indices(0, int(m["high"]), int(m["low"]))
            xT_h_gpu = xT_b0_cpu[list(idx_h)].to(device)
            xT_l_gpu = xT_b0_cpu[list(idx_l)].to(device) if len(idx_l) > 0 else None
            cached_full, _ = compute_method_scores(b0["N"], b0["C"], m, 0, gamma)
            cached_32 = cached_full[sel_idx]
            nat_32 = np.empty(len(sel_idx), dtype=np.float64)
            chunk_sz = None
            for k_i, idx in enumerate(sel_idx):
                _, c1 = encode_prompt_pair(pipe, all_prompts[idx], num_images_per_prompt=1, device=device)
                try:
                    nat_32[k_i] = _probe_method_native(
                        pipe, uncond_1, c1, xT_h_gpu, xT_l_gpu, t_high, t_low, pred_type, gamma, m["aggregation"], chunk_sz
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    chunk_sz = 4
                    nat_32[k_i] = _probe_method_native(
                        pipe, uncond_1, c1, xT_h_gpu, xT_l_gpu, t_high, t_low, pred_type, gamma, m["aggregation"], chunk_sz
                    )
            diffs = np.abs(nat_32 - cached_32)
            corr = float(np.corrcoef(nat_32, cached_32)[0, 1]) if np.std(nat_32) > 0 else 1.0
            parity_rows.append({
                "model": model,
                "block": 0,
                "scope": "fixed_32prompts_r0",
                "method": mid,
                "n_prompts": len(sel_idx),
                "p50_abs_diff": float(np.percentile(diffs, 50)),
                "p99_abs_diff": float(np.percentile(diffs, 99)),
                "max_abs_diff": float(diffs.max()),
                "pearson_r": corr,
                "native_auc": "",
                "cached_auc": "",
                "delta_auc": "",
                "native_strict_tpr1": "",
                "cached_strict_tpr1": "",
                "delta_strict_tpr1_pp": "",
                "tp_flip_count": "",
                "fp_flip_count": "",
                "note": "chunked_4" if chunk_sz else "native",
            })

        # 4. Latency & VRAM benchmarking: 12 methods, 5 warmups, 3 rounds x 32 prompts (shuffled per round with 20261227)
        pre_conds = [encode_prompt_pair(pipe, all_prompts[idx], num_images_per_prompt=1, device=device)[1] for idx in sel_idx]
        n_rounds = 1 if smoke_mode else 3
        n_warmup = 2 if smoke_mode else 5
        rng = np.random.default_rng(20261227)

        method_timings: Dict[str, Dict[str, Any]] = {
            m["id"]: {
                "probe_ms": [], "probe_event_ms": [], "e2e_ms": [],
                "calls": None, "batches": None, "chunked": False,
                "peak_alloc_mib": 0.0, "peak_reserved_mib": 0.0,
            }
            for m in bench_methods
        }

        for rnd in range(n_rounds):
            perm = rng.permutation(len(bench_methods))
            for mi in perm:
                m = bench_methods[int(mi)]
                mid = m["id"]
                idx_h, idx_l = rotation_indices(0, int(m["high"]), int(m["low"]))
                xT_h_cpu = xT_b0_cpu[list(idx_h)].contiguous()
                xT_l_cpu = xT_b0_cpu[list(idx_l)].contiguous() if len(idx_l) > 0 else None
                xT_h_gpu = xT_h_cpu.to(device)
                xT_l_gpu = xT_l_cpu.to(device) if xT_l_cpu is not None else None
                chunk_sz = 4 if method_timings[mid]["chunked"] else None

                # Warmup on first round
                if rnd == 0:
                    for w_i in range(n_warmup):
                        try:
                            _probe_method_native(
                                pipe, uncond_1, pre_conds[w_i % len(pre_conds)],
                                xT_h_gpu, xT_l_gpu, t_high, t_low, pred_type, gamma, m["aggregation"], chunk_sz
                            )
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            chunk_sz = 4
                            method_timings[mid]["chunked"] = True
                            _probe_method_native(
                                pipe, uncond_1, pre_conds[w_i % len(pre_conds)],
                                xT_h_gpu, xT_l_gpu, t_high, t_low, pred_type, gamma, m["aggregation"], chunk_sz
                            )
                    torch.cuda.synchronize(device)

                torch.cuda.reset_peak_memory_stats(device)
                for p_i, idx in enumerate(sel_idx):
                    # (a) Probe + aggregation only (pre-encoded, GPU x_T)
                    recorded_batches.clear()
                    ev_start = torch.cuda.Event(enable_timing=True)
                    ev_end = torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    ev_start.record()
                    _ = _probe_method_native(
                        pipe, uncond_1, pre_conds[p_i], xT_h_gpu, xT_l_gpu,
                        t_high, t_low, pred_type, gamma, m["aggregation"], chunk_sz
                    )
                    ev_end.record()
                    torch.cuda.synchronize(device)
                    probe_ms = (time.perf_counter() - t0) * 1000.0
                    ev_ms = float(ev_start.elapsed_time(ev_end))

                    if method_timings[mid]["calls"] is None:
                        method_timings[mid]["calls"] = len(recorded_batches)
                        method_timings[mid]["batches"] = list(recorded_batches)

                    # (b) End-to-end (tokenize + encode + CPU->GPU x_T copy + probe + scalar)
                    torch.cuda.synchronize(device)
                    t1 = time.perf_counter()
                    xh_d = xT_h_cpu.to(device, non_blocking=False)
                    xl_d = xT_l_cpu.to(device, non_blocking=False) if xT_l_cpu is not None else None
                    _, c_live = encode_prompt_pair(pipe, all_prompts[idx], num_images_per_prompt=1, device=device)
                    _ = _probe_method_native(
                        pipe, uncond_1, c_live, xh_d, xl_d,
                        t_high, t_low, pred_type, gamma, m["aggregation"], chunk_sz
                    )
                    torch.cuda.synchronize(device)
                    e2e_ms = (time.perf_counter() - t1) * 1000.0

                    method_timings[mid]["probe_ms"].append(probe_ms)
                    method_timings[mid]["probe_event_ms"].append(ev_ms)
                    method_timings[mid]["e2e_ms"].append(e2e_ms)
                    raw_bench_rows.append({
                        "model": model,
                        "method": mid,
                        "round": rnd,
                        "prompt_idx": idx,
                        "sample_id": all_ids[idx],
                        "probe_ms": probe_ms,
                        "probe_event_ms": ev_ms,
                        "e2e_ms": e2e_ms,
                        "chunked": method_timings[mid]["chunked"],
                    })

                method_timings[mid]["peak_alloc_mib"] = max(
                    method_timings[mid]["peak_alloc_mib"], torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                )
                method_timings[mid]["peak_reserved_mib"] = max(
                    method_timings[mid]["peak_reserved_mib"], torch.cuda.max_memory_reserved(device) / (1024 ** 2)
                )

        for m in bench_methods:
            mid = m["id"]
            mt = method_timings[mid]
            p_arr = np.array(mt["probe_ms"], dtype=np.float64)
            ev_arr = np.array(mt["probe_event_ms"], dtype=np.float64)
            e_arr = np.array(mt["e2e_ms"], dtype=np.float64)
            batches = mt["batches"] or []
            latency_rows.append({
                "model": model,
                "method": mid,
                "budget": m["budget"],
                "high": m["high"],
                "low": m["low"],
                "aggregation": m["aggregation"],
                "n_runs": len(p_arr),
                "chunked": mt["chunked"],
                "unet_calls": mt["calls"],
                "unet_batch_shapes": str(batches),
                "total_unet_samples": int(sum(batches)),
                "probe_median_ms": float(np.median(p_arr)),
                "probe_p95_ms": float(np.percentile(p_arr, 95)),
                "probe_mean_ms": float(p_arr.mean()),
                "probe_event_median_ms": float(np.median(ev_arr)),
                "e2e_median_ms": float(np.median(e_arr)),
                "e2e_p95_ms": float(np.percentile(e_arr, 95)),
                "e2e_mean_ms": float(e_arr.mean()),
                "peak_alloc_mib": mt["peak_alloc_mib"],
                "peak_reserved_mib": mt["peak_reserved_mib"],
            })

        hook_handle.remove()
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        summary[model] = {"n4_max_diff": n4_max_diff, "bench_methods_done": len(bench_methods)}

    atomic_write_json(bench_dir / "bench_prompts.json", bench_prompt_manifest)
    if raw_bench_rows:
        _write_csv(bench_dir / "raw.csv", list(raw_bench_rows[0].keys()), raw_bench_rows)
    if latency_rows:
        _write_csv(tables_dir / "latency.csv", list(latency_rows[0].keys()), latency_rows)
    if parity_rows:
        _write_csv(tables_dir / "native_parity.csv", list(parity_rows[0].keys()), parity_rows)

    atomic_write_json(root_dir / "reports" / "phase_l_summary.json", summary)
    return summary
