"""Native GPU inference, parity verification, and latency/VRAM benchmarking for Night03 (A, G1, E2, F, G2)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from anisotropy_mem.config import (
    MODEL_SPECS,
    compute_rv51_upstream_equiv_gamma1,
    load_prompts,
    make_prompt_id,
)
from anisotropy_mem.metrics import compute_anisotropy_metric, probe_single_timestep
from anisotropy_mem.pipeline import (
    encode_prompt_pair,
    get_prediction_type,
    load_sd_pipeline,
    sample_initial_latents,
)
from experiments.night03.common import (
    GAMMA_BY_MODEL,
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    sha256_file,
    strict_load_json,
    tensor_col_hashes_np,
    utc_now_iso,
)
from experiments.night03.metrics import compute_binary_summary


def _select_evenly_spaced(n_total: int, k: int) -> List[int]:
    if k >= n_total:
        return list(range(n_total))
    return [int(round(i * (n_total - 1) / (k - 1))) for i in range(k)]


def generate_n1_stacked_latents(
    pipe,
    seeds: Sequence[int],
    device: torch.device,
    forbidden_hashes: Set[str],
) -> Tuple[torch.Tensor, List[str]]:
    """Generate K columns independently via n=1 native init and verify zero x_T hash collision."""
    cols: List[torch.Tensor] = []
    hashes: List[str] = []
    seen_local: Set[str] = set()
    for s in seeds:
        x1 = sample_initial_latents(pipe, num_images=1, seed=int(s), device=device)  # [1, C, H, W]
        h = tensor_col_hashes_np(x1.detach().cpu().float().numpy())[0]
        if h in seen_local:
            raise RuntimeError(f"Duplicate x_T hash within block for seed={s}: {h}")
        if h in forbidden_hashes:
            raise RuntimeError(f"x_T hash collision with prior R1/R2/Night03 run for seed={s}: {h}")
        seen_local.add(h)
        hashes.append(h)
        cols.append(x1)
    x_stack = torch.cat(cols, dim=0)  # [K, C, H, W]
    return x_stack, hashes


def _load_and_verify_pipeline(model: str, device: torch.device):
    """Load pipeline, verify prediction_type and 50-step DDIM timesteps (981, 1)."""
    spec = MODEL_SPECS[model]
    pipe = load_sd_pipeline(spec, dtype=torch.bfloat16, device=device)
    pred_type = get_prediction_type(pipe, spec, override="auto")
    if pred_type != spec.prediction_type:
        raise RuntimeError(
            f"Model {model} prediction_type mismatch: got {pred_type!r}, expected {spec.prediction_type!r}."
        )
    pipe.scheduler.set_timesteps(50, device=device)
    t_high = pipe.scheduler.timesteps[0]
    t_low = pipe.scheduler.timesteps[-1]
    if int(t_high.item()) != 981 or int(t_low.item()) != 1:
        raise RuntimeError(f"Unexpected 50-step DDIM timesteps: t_high={int(t_high)}, t_low={int(t_low)}")
    return pipe, spec, pred_type, t_high, t_low


def _preencode_all_prompts(pipe, prompts: Sequence[str], device: torch.device) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Encode uncond once and each prompt once (identical deterministic embeddings; timing bench encodes fresh)."""
    uncond_1, _ = encode_prompt_pair(pipe, "", num_images_per_prompt=1, device=device)
    conds: List[torch.Tensor] = []
    with torch.inference_mode():
        for p in prompts:
            _, c1 = encode_prompt_pair(pipe, p, num_images_per_prompt=1, device=device)
            conds.append(c1)
    return uncond_1, conds


def _run_native_method_one_prompt(
    pipe,
    uncond_1: torch.Tensor,
    cond_1: torch.Tensor,
    xT_h: torch.Tensor,
    xT_l: Optional[torch.Tensor],
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    pred_type: str,
    gamma: float,
    return_unet_outputs: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], float, Optional[Dict[str, torch.Tensor]]]:
    """Run exact native UNet forward call(s) for one prompt under (xT_h, xT_l)."""
    h = int(xT_h.shape[0])
    raw_out: Optional[Dict[str, torch.Tensor]] = {} if return_unet_outputs else None
    with torch.inference_mode():
        hp = probe_single_timestep(
            pipe.unet,
            pipe.scheduler,
            xT_h,
            uncond_1.repeat(h, 1, 1),
            cond_1.repeat(h, 1, 1),
            t_high,
            prediction_type=pred_type,
            mode="x,c|x",
            normalization="none",
            score_mode="exact",
            return_unet_outputs=return_unet_outputs,
        )
        n_vec = hp.per_sample_norm.float().cpu().numpy()
        score = float(np.mean(n_vec, dtype=np.float64))
        if return_unet_outputs and raw_out is not None:
            raw_out["uncond_high"] = hp.raw_uncond.detach().cpu()
            raw_out["cond_high"] = hp.raw_cond.detach().cpu()

        c_vec: Optional[np.ndarray] = None
        if xT_l is not None and int(xT_l.shape[0]) > 0:
            l = int(xT_l.shape[0])
            lp = probe_single_timestep(
                pipe.unet,
                pipe.scheduler,
                xT_l,
                uncond_1.repeat(l, 1, 1),
                cond_1.repeat(l, 1, 1),
                t_low,
                prediction_type=pred_type,
                mode="x,c|x",
                normalization="none",
                score_mode="exact",
                return_unet_outputs=return_unet_outputs,
            )
            c_vec = lp.per_sample_cosine.float().cpu().numpy()
            score = score + float(gamma) * float(np.mean(c_vec, dtype=np.float64))
            if return_unet_outputs and raw_out is not None:
                raw_out["uncond_low"] = lp.raw_uncond.detach().cpu()
                raw_out["cond_low"] = lp.raw_cond.detach().cpu()

    return n_vec, c_vec, score, raw_out


def verify_phase_a_parity_32prompts(
    pipe,
    model: str,
    pred_type: str,
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    gamma: float,
    all_prompts: Sequence[str],
    labels: np.ndarray,
    xT_gpu: torch.Tensor,
    sel_idx: Sequence[int],
    native_scores_h2l2_32: np.ndarray,
    native_n_h2l2_32: np.ndarray,
    native_c_h2l2_32: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Verify native H2L2 against original compute_anisotropy_metric on fixed 32 prompts with same tensor & batch [4,4]."""
    uncond_1, _ = encode_prompt_pair(pipe, "", num_images_per_prompt=1, device=device)
    xT_2 = xT_gpu[:2]
    ref_scores = np.empty(len(sel_idx), dtype=np.float64)
    ref_n = np.empty((len(sel_idx), 2), dtype=np.float32)
    ref_c = np.empty((len(sel_idx), 2), dtype=np.float32)

    with torch.inference_mode():
        for k, idx in enumerate(sel_idx):
            _, cond_1 = encode_prompt_pair(pipe, all_prompts[idx], num_images_per_prompt=1, device=device)
            out = compute_anisotropy_metric(
                pipe.unet,
                pipe.scheduler,
                xT_2,
                uncond_1.repeat(2, 1, 1),
                cond_1.repeat(2, 1, 1),
                t_high,
                t_low,
                prediction_type=pred_type,
                gamma_1=gamma,
                gamma_2=1.0,
                mode="x,c|x",
                normalization="none",
                score_mode="exact",
            )
            ref_n[k] = out.per_sample_norm.float().cpu().numpy()
            ref_c[k] = out.per_sample_cosine.float().cpu().numpy()
            ref_scores[k] = float(out.combined_score.float().item())

    score_diffs = np.abs(native_scores_h2l2_32 - ref_scores)
    n_diffs = np.abs(native_n_h2l2_32 - ref_n)
    c_diffs = np.abs(native_c_h2l2_32 - ref_c)
    max_abs = float(max(score_diffs.max(), n_diffs.max(), c_diffs.max()))

    y_32 = labels[list(sel_idx)]
    bm_nat = compute_binary_summary(y_32, native_scores_h2l2_32, target_fpr=0.05)
    bm_ref = compute_binary_summary(y_32, ref_scores, target_fpr=0.05)
    auc_diff = abs(bm_nat["auc"] - bm_ref["auc"])
    tpr_match = (bm_nat["strict_tpr"] == bm_ref["strict_tpr"])

    return {
        "model": model,
        "method": "H2L2",
        "batch_shapes": [4, 4],
        "n_prompts": len(sel_idx),
        "p50_abs_diff": float(np.percentile(score_diffs, 50)),
        "p99_abs_diff": float(np.percentile(score_diffs, 99)),
        "max_abs_diff": max_abs,
        "auc_native": bm_nat["auc"],
        "auc_ref": bm_ref["auc"],
        "auc_abs_diff": auc_diff,
        "strict_tpr5_match": tpr_match,
        "passed": bool(max_abs <= 1e-4 and auc_diff <= 1e-6 and tpr_match),
    }


def run_phase_a_block(
    pipe,
    model: str,
    block: int,
    seeds: Sequence[int],
    execution_order: str,
    pred_type: str,
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    all_prompts: Sequence[str],
    all_ids: Sequence[str],
    labels: np.ndarray,
    uncond_1: torch.Tensor,
    conds: Sequence[torch.Tensor],
    forbidden_hashes: Set[str],
    out_dir: Path,
    device: torch.device,
    save_raw_32: bool = False,
    smoke_mode: bool = False,
) -> Dict[str, Any]:
    """Execute one Phase A native paired block (H2L2 [4,4] & H3L1 [6,2]) and save compact verifiable .npz + .meta.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "S_" if smoke_mode else ""
    npz_path = out_dir / f"{prefix}A_{model}_b{block:02d}.npz"
    meta_path = out_dir / f"{prefix}A_{model}_b{block:02d}.meta.json"
    if npz_path.exists() and meta_path.exists():
        meta = strict_load_json(meta_path)
        if meta.get("status") == "completed" and sha256_file(npz_path) == meta.get("npz_sha256"):
            return meta

    gamma = GAMMA_BY_MODEL[model]
    n_prompts = len(all_prompts)
    t0 = time.time()

    xT_gpu, col_hashes = generate_n1_stacked_latents(pipe, seeds, device, forbidden_hashes)
    xT_np = xT_gpu.detach().cpu().float().numpy()  # [3, C, H, W]

    n_mem = int((labels == 1).sum())
    n_nmem = int((labels == 0).sum())
    sel_m = _select_evenly_spaced(n_mem, min(16, n_mem))
    sel_n = _select_evenly_spaced(n_nmem, min(16, n_nmem))
    sel_32 = sel_m + [n_mem + j for j in sel_n]
    sel_32_set = set(sel_32)

    recorded_batches: List[int] = []

    def _hook(_mod, inputs):
        recorded_batches.append(int(inputs[0].shape[0]))

    hook_handle = pipe.unet.register_forward_pre_hook(_hook)
    torch.cuda.reset_peak_memory_stats(device)

    N_h2l2 = np.empty((n_prompts, 2), dtype=np.float32)
    C_h2l2 = np.empty((n_prompts, 2), dtype=np.float32)
    S_h2l2 = np.empty(n_prompts, dtype=np.float64)

    N_h3l1 = np.empty((n_prompts, 3), dtype=np.float32)
    C_h3l1 = np.empty((n_prompts, 1), dtype=np.float32)
    S_h3l1 = np.empty(n_prompts, dtype=np.float64)

    raw_32_store: Dict[str, List[Dict[str, torch.Tensor]]] = {"H2L2": [], "H3L1": []}
    method_order = ("H2L2", "H3L1") if execution_order == "H2L2_then_H3L1" else ("H3L1", "H2L2")
    batch_shapes_seen: Dict[str, List[int]] = {}
    method_elapsed: Dict[str, float] = {}

    try:
        for mid in method_order:
            recorded_batches.clear()
            tm0 = time.time()
            if mid == "H2L2":
                xh, xl = xT_gpu[:2], xT_gpu[:2]
                for i in range(n_prompts):
                    cap = save_raw_32 and (i in sel_32_set)
                    nv, cv, sc, raw_o = _run_native_method_one_prompt(
                        pipe, uncond_1, conds[i], xh, xl, t_high, t_low, pred_type, gamma, return_unet_outputs=cap
                    )
                    N_h2l2[i] = nv
                    C_h2l2[i] = cv
                    S_h2l2[i] = sc
                    if cap and raw_o is not None:
                        raw_32_store["H2L2"].append(raw_o)
                batch_shapes_seen["H2L2"] = recorded_batches[:2]
            else:
                xh, xl = xT_gpu[:3], xT_gpu[:1]
                for i in range(n_prompts):
                    cap = save_raw_32 and (i in sel_32_set)
                    nv, cv, sc, raw_o = _run_native_method_one_prompt(
                        pipe, uncond_1, conds[i], xh, xl, t_high, t_low, pred_type, gamma, return_unet_outputs=cap
                    )
                    N_h3l1[i] = nv
                    C_h3l1[i] = cv
                    S_h3l1[i] = sc
                    if cap and raw_o is not None:
                        raw_32_store["H3L1"].append(raw_o)
                batch_shapes_seen["H3L1"] = recorded_batches[:2]
            torch.cuda.synchronize(device)
            method_elapsed[mid] = round(time.time() - tm0, 3)
    finally:
        hook_handle.remove()

    # Validate shapes and finiteness
    assert batch_shapes_seen["H2L2"] == [4, 4], f"H2L2 batch mismatch: {batch_shapes_seen['H2L2']}"
    assert batch_shapes_seen["H3L1"] == [6, 2], f"H3L1 batch mismatch: {batch_shapes_seen['H3L1']}"
    for arr in (N_h2l2, C_h2l2, S_h2l2, N_h3l1, C_h3l1, S_h3l1):
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values detected in A_{model}_b{block:02d}")

    # Common-source offline control (H3L1 N[0:3] + H2L2 C[0:1] vs H3L1 N[0:2] + H2L2 C[0:2])
    S_h3l1_off = N_h3l1.astype(np.float64).mean(axis=1) + gamma * C_h2l2[:, 0].astype(np.float64)
    S_h2l2_off = N_h3l1[:, :2].astype(np.float64).mean(axis=1) + gamma * C_h2l2.astype(np.float64).mean(axis=1)

    parity_check = None
    if save_raw_32:
        parity_check = verify_phase_a_parity_32prompts(
            pipe, model, pred_type, t_high, t_low, gamma, all_prompts, labels, xT_gpu, sel_32,
            S_h2l2[sel_32], N_h2l2[sel_32], C_h2l2[sel_32], device,
        )
        # Save raw UNet outputs for fixed 32 prompts for independent replay audit
        raw_pt_path = out_dir / f"{prefix}A_{model}_b{block:02d}_raw32.pt"
        torch.save(
            {
                "model": model,
                "block": block,
                "sel_indices": sel_32,
                "sel_sample_ids": [all_ids[i] for i in sel_32],
                "x_T": xT_gpu.detach().cpu(),
                "H2L2": {
                    k: torch.stack([d[k] for d in raw_32_store["H2L2"]], dim=0)
                    for k in ("uncond_high", "cond_high", "uncond_low", "cond_low")
                },
                "H3L1": {
                    k: torch.stack([d[k] for d in raw_32_store["H3L1"]], dim=0)
                    for k in ("uncond_high", "cond_high", "uncond_low", "cond_low")
                },
            },
            raw_pt_path,
        )

    # Atomic save .npz (no pickle)
    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_npz,
        N_h2l2=N_h2l2,
        C_h2l2=C_h2l2,
        score_h2l2=S_h2l2,
        N_h3l1=N_h3l1,
        C_h3l1=C_h3l1,
        score_h3l1=S_h3l1,
        score_h2l2_offline_ctrl=S_h2l2_off,
        score_h3l1_offline_ctrl=S_h3l1_off,
        x_T=xT_np,
        labels=labels.astype(np.int64),
        sample_ids=np.array(all_ids, dtype="<U32"),
        row_indices=np.arange(n_prompts, dtype=np.int64),
    )
    tmp_npz.replace(npz_path)

    bm_h2l2 = compute_binary_summary(labels, S_h2l2, target_fpr=0.01)
    bm_h3l1 = compute_binary_summary(labels, S_h3l1, target_fpr=0.01)
    bm_h2l2_off = compute_binary_summary(labels, S_h2l2_off, target_fpr=0.01)
    bm_h3l1_off = compute_binary_summary(labels, S_h3l1_off, target_fpr=0.01)

    # Cross-batch numerical diff between N_h2l2 (batch=4) and N_h3l1[:, :2] (batch=6)
    n_cross_diff = np.abs(N_h2l2 - N_h3l1[:, :2])
    c_cross_diff = np.abs(C_h2l2[:, 0] - C_h3l1[:, 0])

    peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    meta = {
        "status": "completed",
        "utc": utc_now_iso(),
        "phase": "A",
        "model": model,
        "block": block,
        "seeds": list(seeds),
        "execution_order": execution_order,
        "prediction_type": pred_type,
        "gamma": gamma,
        "n_prompts": n_prompts,
        "n_mem": n_mem,
        "n_nmem": n_nmem,
        "col_xT_hashes": col_hashes,
        "batch_shapes_seen": batch_shapes_seen,
        "elapsed_sec": round(time.time() - t0, 3),
        "method_elapsed_sec": method_elapsed,
        "peak_vram_mib": round(peak_mib, 2),
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "metrics": {
            "H2L2": bm_h2l2,
            "H3L1": bm_h3l1,
            "H2L2_offline_ctrl": bm_h2l2_off,
            "H3L1_offline_ctrl": bm_h3l1_off,
            "delta_tpr1_pp": round((bm_h3l1["strict_tpr"] - bm_h2l2["strict_tpr"]) * 100.0, 6),
            "delta_auc": round(bm_h3l1["auc"] - bm_h2l2["auc"], 6),
        },
        "cross_batch_diff": {
            "N_p50": float(np.percentile(n_cross_diff, 50)),
            "N_p99": float(np.percentile(n_cross_diff, 99)),
            "N_max": float(n_cross_diff.max()),
            "C_p50": float(np.percentile(c_cross_diff, 50)),
            "C_p99": float(np.percentile(c_cross_diff, 99)),
            "C_max": float(c_cross_diff.max()),
        },
        "parity_check_32": parity_check,
    }
    atomic_write_json(meta_path, meta)
    forbidden_hashes.update(col_hashes)
    return meta


def run_latency_benchmark(
    pipe,
    model: str,
    pred_type: str,
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    all_prompts: Sequence[str],
    all_ids: Sequence[str],
    labels: np.ndarray,
    xT_cpu: torch.Tensor,
    method_specs: Sequence[Dict[str, Any]],
    out_raw_csv: Path,
    out_summary_csv: Path,
    device: torch.device,
    n_warmup: int = 5,
    n_rounds: int = 3,
    include_rng_in_e2e: bool = False,
) -> List[Dict[str, Any]]:
    """Night03 §4.3 latency & VRAM benchmark: 16 mem + 16 nmem fixed prompts, 3 interleaved rounds (=96/method)."""
    gamma = GAMMA_BY_MODEL[model]
    n_mem = int((labels == 1).sum())
    n_nmem = int((labels == 0).sum())
    sel_m = _select_evenly_spaced(n_mem, min(16, n_mem))
    sel_n = _select_evenly_spaced(n_nmem, min(16, n_nmem))
    sel_idx = sel_m + [n_mem + j for j in sel_n]

    uncond_1, _ = encode_prompt_pair(pipe, "", num_images_per_prompt=1, device=device)

    recorded_batches: List[int] = []

    def _hook(_mod, inputs):
        recorded_batches.append(int(inputs[0].shape[0]))

    hook_handle = pipe.unet.register_forward_pre_hook(_hook)

    raw_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    peak_alloc_by_method: Dict[str, float] = {}
    shapes_by_method: Dict[str, List[int]] = {}
    calls_by_method: Dict[str, int] = {}

    try:
        # Warmup each method (>=5 prompts) and record exact batch shapes & peak alloc VRAM
        for ms in method_specs:
            mid = ms["id"]
            h, l = int(ms["high"]), int(ms["low"])
            xT_h_gpu = xT_cpu[:h].to(device=device, dtype=torch.bfloat16)
            xT_l_gpu = xT_cpu[:l].to(device=device, dtype=torch.bfloat16) if l > 0 else None

            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            for w_i in range(max(n_warmup, 5)):
                p_txt = all_prompts[sel_idx[w_i % len(sel_idx)]]
                recorded_batches.clear()
                _, c1 = encode_prompt_pair(pipe, p_txt, num_images_per_prompt=1, device=device)
                _run_native_method_one_prompt(pipe, uncond_1, c1, xT_h_gpu, xT_l_gpu, t_high, t_low, pred_type, gamma)
                if w_i == 0:
                    shapes_by_method[mid] = list(recorded_batches)
                    calls_by_method[mid] = len(recorded_batches)
            torch.cuda.synchronize(device)
            peak_alloc_by_method[mid] = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))

        # 3 interleaved rounds x 32 prompts = 96 measurements per method
        for rnd in range(n_rounds):
            order = list(method_specs) if (rnd % 2 == 0) else list(reversed(method_specs))
            for p_pos, idx in enumerate(sel_idx):
                p_txt = all_prompts[idx]
                sid = all_ids[idx]
                for ms in order:
                    mid = ms["id"]
                    h, l = int(ms["high"]), int(ms["low"])
                    xT_h_src = xT_cpu[:h]
                    xT_l_src = xT_cpu[:l] if l > 0 else None

                    torch.cuda.synchronize(device)
                    t_e2e_0 = time.perf_counter()
                    # Full E2E includes tokenizer, text_encoder, noise H2D copy, probe, aggregation, scalar pull
                    _, c1 = encode_prompt_pair(pipe, p_txt, num_images_per_prompt=1, device=device)
                    xT_h_gpu = xT_h_src.to(device=device, dtype=torch.bfloat16, non_blocking=False)
                    xT_l_gpu = xT_l_src.to(device=device, dtype=torch.bfloat16, non_blocking=False) if xT_l_src is not None else None

                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    _, _, score_val, _ = _run_native_method_one_prompt(
                        pipe, uncond_1, c1, xT_h_gpu, xT_l_gpu, t_high, t_low, pred_type, gamma
                    )
                    ev1.record()
                    torch.cuda.synchronize(device)
                    t_e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0
                    t_probe_ms = float(ev0.elapsed_time(ev1))

                    raw_rows.append({
                        "model": model,
                        "method": mid,
                        "round": rnd,
                        "prompt_pos": p_pos,
                        "prompt_idx": idx,
                        "sample_id": sid,
                        "label": int(labels[idx]),
                        "probe_ms": round(t_probe_ms, 4),
                        "e2e_ms": round(t_e2e_ms, 4),
                        "include_rng_in_e2e": include_rng_in_e2e,
                        "score": round(score_val, 6),
                    })
    finally:
        hook_handle.remove()

    # Aggregate summary rows
    for ms in method_specs:
        mid = ms["id"]
        sub = [r for r in raw_rows if r["method"] == mid]
        p_ms = np.array([r["probe_ms"] for r in sub], dtype=np.float64)
        e_ms = np.array([r["e2e_ms"] for r in sub], dtype=np.float64)
        rnd_medians = [
            float(np.median([r["e2e_ms"] for r in sub if r["round"] == rnd]))
            for rnd in range(n_rounds)
        ]
        summary_rows.append({
            "model": model,
            "method": mid,
            "budget": int(ms["high"]) + int(ms["low"]),
            "high": int(ms["high"]),
            "low": int(ms["low"]),
            "unet_calls": calls_by_method[mid],
            "batch_shapes": str(shapes_by_method[mid]),
            "n_samples": len(sub),
            "include_rng_in_e2e": include_rng_in_e2e,
            "probe_p50_ms": round(float(np.percentile(p_ms, 50)), 3),
            "probe_p95_ms": round(float(np.percentile(p_ms, 95)), 3),
            "probe_mean_ms": round(float(p_ms.mean()), 3),
            "e2e_p50_ms": round(float(np.percentile(e_ms, 50)), 3),
            "e2e_p95_ms": round(float(np.percentile(e_ms, 95)), 3),
            "e2e_mean_ms": round(float(e_ms.mean()), 3),
            "e2e_round_medians_ms": ";".join(f"{v:.2f}" for v in rnd_medians),
            "peak_alloc_mib": round(peak_alloc_by_method[mid], 2),
        })

    atomic_write_csv(
        out_raw_csv,
        ["model", "method", "round", "prompt_pos", "prompt_idx", "sample_id", "label", "probe_ms", "e2e_ms", "include_rng_in_e2e", "score"],
        raw_rows,
    )
    atomic_write_csv(
        out_summary_csv,
        ["model", "method", "budget", "high", "low", "unet_calls", "batch_shapes", "n_samples", "include_rng_in_e2e", "probe_p50_ms", "probe_p95_ms", "probe_mean_ms", "e2e_p50_ms", "e2e_p95_ms", "e2e_mean_ms", "e2e_round_medians_ms", "peak_alloc_mib"],
        summary_rows,
    )
    return summary_rows


def run_phase_g1_block(
    pipe,
    model: str,
    block: int,
    seeds: Sequence[int],
    execution_order: str,
    pred_type: str,
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    all_prompts: Sequence[str],
    all_ids: Sequence[str],
    labels: np.ndarray,
    uncond_1: torch.Tensor,
    conds: Sequence[torch.Tensor],
    forbidden_hashes: Set[str],
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Execute one Phase G1 block: H7L1 [14,2], H4L4 [8,8], plus H4L0 [8] on SD20."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"G1_{model}_b{block:02d}.npz"
    meta_path = out_dir / f"G1_{model}_b{block:02d}.meta.json"
    if npz_path.exists() and meta_path.exists():
        meta = strict_load_json(meta_path)
        if meta.get("status") == "completed" and sha256_file(npz_path) == meta.get("npz_sha256"):
            return meta

    gamma = GAMMA_BY_MODEL[model]
    n_prompts = len(all_prompts)
    t0 = time.time()

    xT_gpu, col_hashes = generate_n1_stacked_latents(pipe, seeds, device, forbidden_hashes)
    xT_np = xT_gpu.detach().cpu().float().numpy()

    methods = ["H4L4", "H7L1"] if execution_order == "H4L4_first" else ["H7L1", "H4L4"]
    if model == "sd20":
        methods.append("H4L0")

    recorded_batches: List[int] = []

    def _hook(_mod, inputs):
        recorded_batches.append(int(inputs[0].shape[0]))

    hook_handle = pipe.unet.register_forward_pre_hook(_hook)
    torch.cuda.reset_peak_memory_stats(device)

    arrays: Dict[str, np.ndarray] = {
        "x_T": xT_np,
        "labels": labels.astype(np.int64),
        "sample_ids": np.array(all_ids, dtype="<U32"),
        "row_indices": np.arange(n_prompts, dtype=np.int64),
    }
    batch_shapes_seen: Dict[str, List[int]] = {}
    metrics_out: Dict[str, Any] = {}

    try:
        for mid in methods:
            recorded_batches.clear()
            if mid == "H7L1":
                h, l = 7, 1
            elif mid == "H4L4":
                h, l = 4, 4
            elif mid == "H4L0":
                h, l = 4, 0
            else:
                raise ValueError(mid)
            xh = xT_gpu[:h]
            xl = xT_gpu[:l] if l > 0 else None
            N_arr = np.empty((n_prompts, h), dtype=np.float32)
            C_arr = np.empty((n_prompts, l), dtype=np.float32) if l > 0 else None
            S_arr = np.empty(n_prompts, dtype=np.float64)

            for i in range(n_prompts):
                nv, cv, sc, _ = _run_native_method_one_prompt(
                    pipe, uncond_1, conds[i], xh, xl, t_high, t_low, pred_type, gamma
                )
                N_arr[i] = nv
                if C_arr is not None and cv is not None:
                    C_arr[i] = cv
                S_arr[i] = sc

            expected_calls = 2 if l > 0 else 1
            batch_shapes_seen[mid] = recorded_batches[:expected_calls]
            arrays[f"N_{mid.lower()}"] = N_arr
            if C_arr is not None:
                arrays[f"C_{mid.lower()}"] = C_arr
            arrays[f"score_{mid.lower()}"] = S_arr
            metrics_out[mid] = compute_binary_summary(labels, S_arr, target_fpr=0.01)
    finally:
        hook_handle.remove()

    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(npz_path)

    peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    meta = {
        "status": "completed",
        "utc": utc_now_iso(),
        "phase": "G1",
        "model": model,
        "block": block,
        "seeds": list(seeds),
        "methods": methods,
        "col_xT_hashes": col_hashes,
        "batch_shapes_seen": batch_shapes_seen,
        "elapsed_sec": round(time.time() - t0, 3),
        "peak_vram_mib": round(peak_mib, 2),
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "metrics": metrics_out,
    }
    atomic_write_json(meta_path, meta)
    forbidden_hashes.update(col_hashes)
    return meta


def run_phase_e2_block(
    pipe,
    block: int,
    seeds: Sequence[int],
    execution_order: str,
    pred_type: str,
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    all_prompts: Sequence[str],
    all_ids: Sequence[str],
    labels: np.ndarray,
    uncond_1: torch.Tensor,
    conds: Sequence[torch.Tensor],
    forbidden_hashes: Set[str],
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Execute one Phase E2 SD20 block: native H2L0(x, y) vs H2L0(x, -x), both shape [4]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"E2_sd20_b{block:02d}.npz"
    meta_path = out_dir / f"E2_sd20_b{block:02d}.meta.json"
    if npz_path.exists() and meta_path.exists():
        meta = strict_load_json(meta_path)
        if meta.get("status") == "completed" and sha256_file(npz_path) == meta.get("npz_sha256"):
            return meta

    n_prompts = len(all_prompts)
    t0 = time.time()
    xT_xy, col_hashes = generate_n1_stacked_latents(pipe, seeds, device, forbidden_hashes)
    x = xT_xy[0:1]
    neg_x = -x
    assert torch.equal(x + neg_x, torch.zeros_like(x)), "Antithetic -x verification failed!"
    xT_anti = torch.cat([x, neg_x], dim=0)  # [2, C, H, W]
    neg_x_hash = tensor_col_hashes_np(neg_x.detach().cpu().float().numpy())[0]
    assert neg_x_hash != col_hashes[0], "neg_x hash unexpectedly equals x hash!"

    recorded_batches: List[int] = []

    def _hook(_mod, inputs):
        recorded_batches.append(int(inputs[0].shape[0]))

    hook_handle = pipe.unet.register_forward_pre_hook(_hook)
    order = ("H2L0_xy", "H2L0_x_negx") if execution_order == "indep_then_anti" else ("H2L0_x_negx", "H2L0_xy")

    N_xy = np.empty((n_prompts, 2), dtype=np.float32)
    S_xy = np.empty(n_prompts, dtype=np.float64)
    N_anti = np.empty((n_prompts, 2), dtype=np.float32)
    S_anti = np.empty(n_prompts, dtype=np.float64)
    batch_shapes: Dict[str, List[int]] = {}

    try:
        for mid in order:
            recorded_batches.clear()
            xt = xT_xy if mid == "H2L0_xy" else xT_anti
            for i in range(n_prompts):
                nv, _, sc, _ = _run_native_method_one_prompt(
                    pipe, uncond_1, conds[i], xt, None, t_high, t_low, pred_type, 0.1
                )
                if mid == "H2L0_xy":
                    N_xy[i] = nv
                    S_xy[i] = sc
                else:
                    N_anti[i] = nv
                    S_anti[i] = sc
            batch_shapes[mid] = recorded_batches[:1]
    finally:
        hook_handle.remove()

    assert batch_shapes["H2L0_xy"] == [4] and batch_shapes["H2L0_x_negx"] == [4]

    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_npz,
        N_xy=N_xy,
        score_xy=S_xy,
        N_anti=N_anti,
        score_anti=S_anti,
        x_T_xy=xT_xy.detach().cpu().float().numpy(),
        x_T_anti=xT_anti.detach().cpu().float().numpy(),
        labels=labels.astype(np.int64),
        sample_ids=np.array(all_ids, dtype="<U32"),
    )
    tmp_npz.replace(npz_path)

    bm_xy = compute_binary_summary(labels, S_xy, target_fpr=0.01)
    bm_anti = compute_binary_summary(labels, S_anti, target_fpr=0.01)

    meta = {
        "status": "completed",
        "utc": utc_now_iso(),
        "phase": "E2",
        "model": "sd20",
        "block": block,
        "seeds": list(seeds),
        "col_xT_hashes": col_hashes,
        "neg_x_hash": neg_x_hash,
        "batch_shapes_seen": batch_shapes,
        "elapsed_sec": round(time.time() - t0, 3),
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "metrics": {
            "H2L0_xy": bm_xy,
            "H2L0_x_negx": bm_anti,
            "delta_tpr1_pp": round((bm_anti["strict_tpr"] - bm_xy["strict_tpr"]) * 100.0, 6),
            "delta_auc": round(bm_anti["auc"] - bm_xy["auc"], 6),
        },
    }
    atomic_write_json(meta_path, meta)
    forbidden_hashes.update(col_hashes)
    forbidden_hashes.add(neg_x_hash)
    return meta


def run_phase_g2_block(
    pipe,
    block: int,
    seeds: Sequence[int],
    execution_order: str,
    pred_type: str,
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    all_prompts: Sequence[str],
    all_ids: Sequence[str],
    labels: np.ndarray,
    uncond_1: torch.Tensor,
    conds: Sequence[torch.Tensor],
    forbidden_hashes: Set[str],
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Execute one Phase G2 RV5.1 block: native H2L2 [4,4], H3L1 [6,2], H4L0 [8]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"G2_rv51_b{block:02d}.npz"
    meta_path = out_dir / f"G2_rv51_b{block:02d}.meta.json"
    if npz_path.exists() and meta_path.exists():
        meta = strict_load_json(meta_path)
        if meta.get("status") == "completed" and sha256_file(npz_path) == meta.get("npz_sha256"):
            return meta

    gamma_default = 1.0  # Local repo default convention
    alpha_bar_high = float(pipe.scheduler.alphas_cumprod[int(t_high.item())].item())
    gamma_equiv = float(compute_rv51_upstream_equiv_gamma1(alpha_bar_high))

    n_prompts = len(all_prompts)
    t0 = time.time()
    xT_gpu, col_hashes = generate_n1_stacked_latents(pipe, seeds, device, forbidden_hashes)
    xT_np = xT_gpu.detach().cpu().float().numpy()

    methods = ["H2L2", "H3L1", "H4L0"] if execution_order == "H2L2_H3L1_H4L0" else ["H4L0", "H3L1", "H2L2"]
    arrays: Dict[str, np.ndarray] = {
        "x_T": xT_np,
        "labels": labels.astype(np.int64),
        "sample_ids": np.array(all_ids, dtype="<U32"),
    }
    metrics_default: Dict[str, Any] = {}
    metrics_equiv: Dict[str, Any] = {}

    for mid in methods:
        h, l = {"H2L2": (2, 2), "H3L1": (3, 1), "H4L0": (4, 0)}[mid]
        xh = xT_gpu[:h]
        xl = xT_gpu[:l] if l > 0 else None
        N_arr = np.empty((n_prompts, h), dtype=np.float32)
        C_arr = np.empty((n_prompts, l), dtype=np.float32) if l > 0 else None
        S_def = np.empty(n_prompts, dtype=np.float64)
        for i in range(n_prompts):
            nv, cv, sc, _ = _run_native_method_one_prompt(
                pipe, uncond_1, conds[i], xh, xl, t_high, t_low, pred_type, gamma_default
            )
            N_arr[i] = nv
            if C_arr is not None and cv is not None:
                C_arr[i] = cv
            S_def[i] = sc
        S_eq = N_arr.astype(np.float64).mean(axis=1) + (gamma_equiv * C_arr.astype(np.float64).mean(axis=1) if C_arr is not None else 0.0)
        arrays[f"N_{mid.lower()}"] = N_arr
        if C_arr is not None:
            arrays[f"C_{mid.lower()}"] = C_arr
        arrays[f"score_{mid.lower()}_g1"] = S_def
        arrays[f"score_{mid.lower()}_gequiv"] = S_eq

        metrics_default[mid] = {
            "tpr_0fp": compute_binary_summary(labels, S_def, target_fpr=0.0),
            "tpr_5pct": compute_binary_summary(labels, S_def, target_fpr=0.05),
        }
        metrics_equiv[mid] = {
            "tpr_0fp": compute_binary_summary(labels, S_eq, target_fpr=0.0),
            "tpr_5pct": compute_binary_summary(labels, S_eq, target_fpr=0.05),
        }

    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(npz_path)

    meta = {
        "status": "completed",
        "utc": utc_now_iso(),
        "phase": "G2",
        "model": "rv51",
        "block": block,
        "seeds": list(seeds),
        "prediction_type": pred_type,
        "gamma_default": gamma_default,
        "gamma_upstream_equiv": gamma_equiv,
        "alpha_bar_high": alpha_bar_high,
        "col_xT_hashes": col_hashes,
        "elapsed_sec": round(time.time() - t0, 3),
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "metrics_gamma1": metrics_default,
        "metrics_gamma_equiv": metrics_equiv,
    }
    atomic_write_json(meta_path, meta)
    forbidden_hashes.update(col_hashes)
    return meta


def run_phase_f_heldout_early_exit(
    pipe,
    model: str,
    block: int,
    seeds: Sequence[int],
    pred_type: str,
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    all_prompts: Sequence[str],
    all_ids: Sequence[str],
    labels: np.ndarray,
    uncond_1: torch.Tensor,
    conds: Sequence[torch.Tensor],
    forbidden_hashes: Set[str],
    gate_threshold: float,
    stage1_h: int,
    stage2_extra_h: int,
    stage2_l: int,
    exit_c_offset: float,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Native held-out GPU execution for F1 Cascaded Early-Exit vs static H3L1 baseline on same x_T.

    Proves zero future-feature reads: stage-2 UNet calls are physically skipped for exited prompts!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"F_heldout_{model}_b{block:02d}.npz"
    meta_path = out_dir / f"F_heldout_{model}_b{block:02d}.meta.json"
    if npz_path.exists() and meta_path.exists():
        meta = strict_load_json(meta_path)
        if meta.get("status") == "completed" and sha256_file(npz_path) == meta.get("npz_sha256"):
            return meta

    gamma = GAMMA_BY_MODEL[model]
    n_prompts = len(all_prompts)
    total_h = stage1_h + stage2_extra_h
    xT_gpu, col_hashes = generate_n1_stacked_latents(pipe, seeds[:total_h], device, forbidden_hashes)

    # 1. Static H3L1 baseline (same x_T)
    torch.cuda.synchronize(device)
    t_base0 = time.perf_counter()
    S_base = np.empty(n_prompts, dtype=np.float64)
    for i in range(n_prompts):
        _, _, sc, _ = _run_native_method_one_prompt(
            pipe, uncond_1, conds[i], xT_gpu[:3], xT_gpu[:1], t_high, t_low, pred_type, gamma
        )
        S_base[i] = sc
    torch.cuda.synchronize(device)
    base_sec = time.perf_counter() - t_base0

    # 2. Online Cascaded Early-Exit (physically skips stage-2 UNet calls when exited!)
    torch.cuda.synchronize(device)
    t_f0 = time.perf_counter()
    S_f1 = np.empty(n_prompts, dtype=np.float64)
    exited = np.zeros(n_prompts, dtype=np.int8)
    probes_used = np.empty(n_prompts, dtype=np.int32)
    unet_calls_used = np.empty(n_prompts, dtype=np.int32)

    xh1 = xT_gpu[:stage1_h]
    xh2 = xT_gpu[stage1_h:total_h]
    xl2 = xT_gpu[:stage2_l] if stage2_l > 0 else None

    for i in range(n_prompts):
        # Stage 1: ONLY run stage1_h high probes
        n1_vec, _, _, _ = _run_native_method_one_prompt(
            pipe, uncond_1, conds[i], xh1, None, t_high, t_low, pred_type, gamma
        )
        s1 = float(np.mean(n1_vec, dtype=np.float64))
        if s1 < gate_threshold:
            # Physically early-exit! No stage-2 UNet call executed!
            exited[i] = 1
            probes_used[i] = stage1_h
            unet_calls_used[i] = 1
            S_f1[i] = s1 + gamma * exit_c_offset
        else:
            # Stage 2: run remaining high probes + low probe
            n2_vec, c2_vec, _, _ = _run_native_method_one_prompt(
                pipe, uncond_1, conds[i], xh2, xl2, t_high, t_low, pred_type, gamma
            )
            all_n = np.concatenate([n1_vec, n2_vec], axis=0)
            c_mean = float(np.mean(c2_vec, dtype=np.float64)) if c2_vec is not None else 0.0
            exited[i] = 0
            probes_used[i] = total_h + stage2_l
            unet_calls_used[i] = 1 + (2 if stage2_l > 0 else 1)
            S_f1[i] = float(np.mean(all_n, dtype=np.float64)) + gamma * c_mean
    torch.cuda.synchronize(device)
    f1_sec = time.perf_counter() - t_f0

    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_npz,
        score_h3l1=S_base,
        score_f1=S_f1,
        exited=exited,
        probes_used=probes_used,
        unet_calls_used=unet_calls_used,
        x_T=xT_gpu.detach().cpu().float().numpy(),
        labels=labels.astype(np.int64),
        sample_ids=np.array(all_ids, dtype="<U32"),
    )
    tmp_npz.replace(npz_path)

    bm_base = compute_binary_summary(labels, S_base, target_fpr=0.01)
    bm_f1 = compute_binary_summary(labels, S_f1, target_fpr=0.01)

    meta = {
        "status": "completed",
        "utc": utc_now_iso(),
        "phase": "F_heldout",
        "model": model,
        "block": block,
        "seeds": list(seeds[:total_h]),
        "col_xT_hashes": col_hashes,
        "gate_threshold": gate_threshold,
        "stage1_h": stage1_h,
        "stage2_extra_h": stage2_extra_h,
        "stage2_l": stage2_l,
        "exit_rate": float(exited.mean()),
        "mean_probes_used": float(probes_used.mean()),
        "max_probes_used": int(probes_used.max()),
        "mean_unet_calls": float(unet_calls_used.mean()),
        "baseline_h3l1_sec": round(base_sec, 3),
        "f1_sec": round(f1_sec, 3),
        "wall_time_reduction_pct": round((1.0 - f1_sec / base_sec) * 100.0, 2),
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "metrics": {
            "H3L1": bm_base,
            "F1": bm_f1,
            "delta_tpr1_pp": round((bm_f1["strict_tpr"] - bm_base["strict_tpr"]) * 100.0, 6),
            "delta_auc": round(bm_f1["auc"] - bm_base["auc"], 6),
        },
    }
    atomic_write_json(meta_path, meta)
    forbidden_hashes.update(col_hashes)
    return meta


def run_phase_f_heldout_anchor_norm(
    pipe,
    model: str,
    block: int,
    seeds: Sequence[int],
    pred_type: str,
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    all_prompts: Sequence[str],
    all_ids: Sequence[str],
    labels: np.ndarray,
    uncond_1: torch.Tensor,
    conds: Sequence[torch.Tensor],
    forbidden_hashes: Set[str],
    k_anchor: int,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Native held-out GPU execution for F2_anchor_norm (H3L1 [6,2] on brand-new seeds 340000+10*b+j).

    Measures exact one-time K-anchor evaluation time vs full-dataset query time transparently.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"F_heldout_{model}_b{block:02d}.npz"
    meta_path = out_dir / f"F_heldout_{model}_b{block:02d}.meta.json"
    if npz_path.exists() and meta_path.exists():
        meta = strict_load_json(meta_path)
        if meta.get("status") == "completed" and sha256_file(npz_path) == meta.get("npz_sha256"):
            return meta

    gamma = GAMMA_BY_MODEL[model]
    n_prompts = len(all_prompts)
    xT_gpu, col_hashes = generate_n1_stacked_latents(pipe, seeds[:3], device, forbidden_hashes)
    xh, xl = xT_gpu[:3], xT_gpu[:1]

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    N_arr = np.empty((n_prompts, 3), dtype=np.float32)
    C_arr = np.empty((n_prompts, 1), dtype=np.float32)
    S_arr = np.empty(n_prompts, dtype=np.float64)
    for i in range(n_prompts):
        nv, cv, sc, _ = _run_native_method_one_prompt(
            pipe, uncond_1, conds[i], xh, xl, t_high, t_low, pred_type, gamma
        )
        N_arr[i] = nv
        C_arr[i] = cv
        S_arr[i] = sc

    torch.cuda.synchronize(device)
    total_sec = time.perf_counter() - t0
    anchor_est_sec = total_sec * (float(k_anchor) / float(n_prompts))
    peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))

    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_npz,
        N_h3l1=N_arr,
        C_h3l1=C_arr,
        score_h3l1=S_arr,
        x_T=xT_gpu.detach().cpu().float().numpy(),
        labels=labels.astype(np.int64),
        sample_ids=np.array(all_ids, dtype="<U32"),
    )
    tmp_npz.replace(npz_path)

    bm = compute_binary_summary(labels, S_arr, target_fpr=0.01)
    meta = {
        "status": "completed",
        "utc": utc_now_iso(),
        "phase": "F_heldout",
        "candidate": "F2_anchor_norm",
        "model": model,
        "block": block,
        "seeds": list(seeds[:3]),
        "col_xT_hashes": col_hashes,
        "k_anchor": k_anchor,
        "elapsed_sec": round(total_sec, 3),
        "anchor_onetime_est_sec": round(anchor_est_sec, 3),
        "peak_vram_mib": round(peak_mib, 2),
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "metrics_h3l1_roc": bm,
    }
    atomic_write_json(meta_path, meta)
    forbidden_hashes.update(col_hashes)
    return meta
