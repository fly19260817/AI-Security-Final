"""Native GPU execution engine for Night04: timestep scans, real dynamic branching, microbenchmarks, V/D/E/F runs."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from anisotropy_mem.config import MODEL_SPECS, load_prompts, make_prompt_id
from anisotropy_mem.metrics import probe_single_timestep
from anisotropy_mem.pipeline import (
    encode_prompt_pair,
    get_prediction_type,
    load_sd_pipeline,
    sample_initial_latents,
)
from experiments.night04.common import (
    GAMMA_BY_MODEL,
    atomic_write_csv,
    atomic_write_json,
    block_seeds,
    derive_rng,
    sha256_file,
    strict_load_json,
    tensor_col_hashes_np,
    utc_now_iso,
)
from experiments.night04.metrics import compute_binary_summary


def load_verified_pipeline(model: str, device: torch.device):
    spec = MODEL_SPECS[model]
    pipe = load_sd_pipeline(spec, dtype=torch.bfloat16, device=device)
    pred_type = get_prediction_type(pipe, spec, override="auto")
    if pred_type != spec.prediction_type:
        raise RuntimeError(f"Model {model} pred_type mismatch: {pred_type} != {spec.prediction_type}")
    pipe.scheduler.set_timesteps(50, device=device)
    t_map = {int(t.item()): t for t in pipe.scheduler.timesteps}
    if 981 not in t_map or 1 not in t_map:
        raise RuntimeError(f"Expected 981 and 1 in 50-step DDIM schedule for {model}")
    return pipe, spec, pred_type, t_map


def preencode_prompts(pipe, prompts: Sequence[str], device: torch.device) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    uncond_1, _ = encode_prompt_pair(pipe, "", num_images_per_prompt=1, device=device)
    conds: List[torch.Tensor] = []
    with torch.inference_mode():
        for p in prompts:
            _, c1 = encode_prompt_pair(pipe, p, num_images_per_prompt=1, device=device)
            conds.append(c1)
    return uncond_1, conds


def generate_n1_latents(
    pipe,
    seeds: Sequence[int],
    device: torch.device,
    forbidden_hashes: Set[str],
) -> Tuple[torch.Tensor, List[str]]:
    cols: List[torch.Tensor] = []
    hashes: List[str] = []
    seen: Set[str] = set()
    for s in seeds:
        x1 = sample_initial_latents(pipe, num_images=1, seed=int(s), device=device)
        h = tensor_col_hashes_np(x1.detach().cpu().float().numpy())[0]
        if h in seen:
            raise RuntimeError(f"Duplicate x_T within block for seed={s}")
        if h in forbidden_hashes:
            raise RuntimeError(f"x_T collision with prior R1-R4 run for seed={s}: {h}")
        seen.add(h)
        hashes.append(h)
        cols.append(x1)
    return torch.cat(cols, dim=0), hashes


def probe_timestep_exact_and_raw(
    pipe,
    uncond_1: torch.Tensor,
    cond_1: torch.Tensor,
    xT: torch.Tensor,
    t_tensor: torch.Tensor,
    pred_type: str,
    return_unet_outputs: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[Dict[str, torch.Tensor]]]:
    """Run one UNet forward at t_tensor returning (N_exact, R_raw_pred, C_exact, optional_raw_outputs)."""
    n = int(xT.shape[0])
    with torch.inference_mode():
        out = probe_single_timestep(
            pipe.unet,
            pipe.scheduler,
            xT,
            uncond_1.repeat(n, 1, 1),
            cond_1.repeat(n, 1, 1),
            t_tensor,
            prediction_type=pred_type,
            mode="x,c|x",
            normalization="none",
            score_mode="exact",
            return_raw_pred=True,
            return_unet_outputs=return_unet_outputs,
        )
        n_vec = out.per_sample_norm.float().cpu().numpy()
        r_vec = out.raw_per_sample_norm.float().cpu().numpy()
        c_vec = out.per_sample_cosine.float().cpu().numpy()
        raw_d = None
        if return_unet_outputs:
            raw_d = {
                "raw_uncond": out.raw_uncond.detach().cpu(),
                "raw_cond": out.raw_cond.detach().cpu(),
                "model_input": out.model_input.detach().cpu(),
            }
    return n_vec, r_vec, c_vec, raw_d


def run_timestep_scan_block(
    pipe,
    model: str,
    stage_key: str,
    block: int,
    timesteps: Sequence[int],
    pred_type: str,
    t_map: Dict[int, torch.Tensor],
    prompts: Sequence[str],
    sample_ids: Sequence[str],
    labels: np.ndarray,
    uncond_1: torch.Tensor,
    conds: Sequence[torch.Tensor],
    forbidden_hashes: Set[str],
    out_dir: Path,
    device: torch.device,
    save_raw_32: bool = False,
) -> Dict[str, Any]:
    """Run one 4-column timestep scan block (coarse or screen) across `timesteps` + t_low=1."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{stage_key}_{model}_b{block:02d}.npz"
    meta_path = out_dir / f"{stage_key}_{model}_b{block:02d}.meta.json"
    if npz_path.exists() and meta_path.exists():
        meta = strict_load_json(meta_path)
        if meta.get("status") == "completed" and sha256_file(npz_path) == meta.get("npz_sha256"):
            return meta

    t0 = time.time()
    seeds = block_seeds(stage_key, block, 4)
    xT_gpu, col_hashes = generate_n1_latents(pipe, seeds, device, forbidden_hashes)
    n_p = len(prompts)
    n_t = len(timesteps)

    N_mat = np.empty((n_t, n_p, 4), dtype=np.float32)
    R_mat = np.empty((n_t, n_p, 4), dtype=np.float32)
    C_low = np.empty((n_p, 4), dtype=np.float32)

    sel_32 = list(range(min(16, int((labels == 1).sum())))) + list(range(int((labels == 1).sum()), int((labels == 1).sum()) + min(16, int((labels == 0).sum()))))
    sel_32_set = set(sel_32)
    raw_32_t0: List[Dict[str, torch.Tensor]] = []

    torch.cuda.reset_peak_memory_stats(device)
    # 1. Low timestep t=1 once for all 4 cols
    t_low = t_map[1]
    for i in range(n_p):
        _, _, c_v, _ = probe_timestep_exact_and_raw(pipe, uncond_1, conds[i], xT_gpu, t_low, pred_type)
        C_low[i] = c_v

    # 2. All candidate high timesteps with identical 4 cols (n=4 native batch=8)
    for ti, tv in enumerate(timesteps):
        t_ten = t_map[int(tv)]
        cap_this_t = save_raw_32 and (ti == len(timesteps) // 2)  # save non-981 raw32 for parity!
        for i in range(n_p):
            cap = cap_this_t and (i in sel_32_set)
            n_v, r_v, _, raw_d = probe_timestep_exact_and_raw(pipe, uncond_1, conds[i], xT_gpu, t_ten, pred_type, return_unet_outputs=cap)
            N_mat[ti, i] = n_v
            R_mat[ti, i] = r_v
            if cap and raw_d is not None:
                raw_32_t0.append(raw_d)

    if save_raw_32 and raw_32_t0:
        torch.save(
            {
                "model": model,
                "stage_key": stage_key,
                "block": block,
                "timestep": int(timesteps[len(timesteps) // 2]),
                "sel_indices": sel_32,
                "x_T": xT_gpu.detach().cpu(),
                "raw_uncond": torch.stack([d["raw_uncond"] for d in raw_32_t0], dim=0),
                "raw_cond": torch.stack([d["raw_cond"] for d in raw_32_t0], dim=0),
                "model_input": torch.stack([d["model_input"] for d in raw_32_t0], dim=0),
            },
            out_dir / f"{stage_key}_{model}_b{block:02d}_raw32.pt",
        )

    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_npz,
        timesteps=np.array(timesteps, dtype=np.int64),
        N_mat=N_mat,
        R_mat=R_mat,
        C_low=C_low,
        x_T=xT_gpu.detach().cpu().float().numpy(),
        labels=labels.astype(np.int64),
        sample_ids=np.array(sample_ids, dtype="<U32"),
    )
    tmp_npz.replace(npz_path)

    meta = {
        "status": "completed",
        "utc": utc_now_iso(),
        "stage_key": stage_key,
        "model": model,
        "block": block,
        "seeds": seeds,
        "timesteps": list(timesteps),
        "n_prompts": n_p,
        "col_xT_hashes": col_hashes,
        "elapsed_sec": round(time.time() - t0, 3),
        "peak_vram_mib": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 2),
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
    }
    atomic_write_json(meta_path, meta)
    forbidden_hashes.update(col_hashes)
    return meta


def run_one_method_native_prompt(
    pipe,
    uncond_1: torch.Tensor,
    cond_1: torch.Tensor,
    xT_gpu: torch.Tensor,
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    pred_type: str,
    gamma: float,
    method_cfg: Dict[str, Any],
    rand_u: float = 0.5,
) -> Dict[str, Any]:
    """Execute one prompt with REAL conditional branching (zero future-feature reads!).

    Supported kinds:
      - static: (high, low) -> runs native batch [2*h] (+ [2*l] if l>0)
      - F1_v2: stage1 H1L0 [2]; if s1 < gate -> exit (s1 + gamma*c_off); else stage2 xT[1:3] [4] + xT[0:1] low [2]
      - F1_v3: stage1 H2L0 [4]; if s1 < gate -> exit (s1 + gamma*c_off); else stage2 xT[2:3] [2] + xT[0:1] low [2]
      - forced_continue_v3: same split-batch [4] + [2] + [2] as F1_v3 but NEVER exits
      - random_exit_v3: same split-batch as F1_v3, exits if rand_u >= continue_rate (independent of score!)
      - Late_C: stage1 H3L0 [6]; if s1 < gate -> exit (s1 + gamma*c_off); else stage2 xT[0:1] low [2]
      - Angle_first: stage1 H1L1 [2,2]; if s1 < gate -> exit (s1); else stage2 xT[1:3] high [4]
    """
    kind = method_cfg["kind"]

    if kind == "static":
        h = int(method_cfg["high"])
        l = int(method_cfg["low"])
        n_v, _, _, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[:h], t_high, pred_type)
        score = float(np.mean(n_v, dtype=np.float64))
        calls = 1
        if l > 0:
            _, _, c_v, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[:l], t_low, pred_type)
            score += gamma * float(np.mean(c_v, dtype=np.float64))
            calls = 2
        return {"score": score, "exited": 0, "probes": h + l, "unet_calls": calls, "stage1_score": score}

    if kind in ("F1_v3", "forced_continue_v3", "random_exit_v3"):
        gate = float(method_cfg.get("gate_th", 0.0))
        c_off = float(method_cfg.get("exit_c_offset", 0.0))
        cont_rate = float(method_cfg.get("continue_rate", 1.0))
        n1, _, _, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[:2], t_high, pred_type)
        s1 = float(np.mean(n1, dtype=np.float64))
        if kind == "F1_v3":
            do_exit = s1 < gate
        elif kind == "forced_continue_v3":
            do_exit = False
        else:
            do_exit = rand_u >= cont_rate
        if do_exit:
            return {"score": s1 + gamma * c_off, "exited": 1, "probes": 2, "unet_calls": 1, "stage1_score": s1}
        n2, _, _, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[2:3], t_high, pred_type)
        _, _, c1, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[:1], t_low, pred_type)
        n_all = np.concatenate([n1, n2])
        sc = float(np.mean(n_all, dtype=np.float64)) + gamma * float(c1[0])
        return {"score": sc, "exited": 0, "probes": 4, "unet_calls": 3, "stage1_score": s1}

    if kind == "F1_v2":
        gate = float(method_cfg["gate_th"])
        c_off = float(method_cfg["exit_c_offset"])
        n1, _, _, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[:1], t_high, pred_type)
        s1 = float(n1[0])
        if s1 < gate:
            return {"score": s1 + gamma * c_off, "exited": 1, "probes": 1, "unet_calls": 1, "stage1_score": s1}
        n2, _, _, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[1:3], t_high, pred_type)
        _, _, c1, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[:1], t_low, pred_type)
        sc = float(np.mean(np.concatenate([n1, n2]), dtype=np.float64)) + gamma * float(c1[0])
        return {"score": sc, "exited": 0, "probes": 4, "unet_calls": 3, "stage1_score": s1}

    if kind == "Late_C":
        gate = float(method_cfg["gate_th"])
        c_off = float(method_cfg["exit_c_offset"])
        n1, _, _, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[:3], t_high, pred_type)
        s1 = float(np.mean(n1, dtype=np.float64))
        if s1 < gate:
            return {"score": s1 + gamma * c_off, "exited": 1, "probes": 3, "unet_calls": 1, "stage1_score": s1}
        _, _, c1, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[:1], t_low, pred_type)
        return {"score": s1 + gamma * float(c1[0]), "exited": 0, "probes": 4, "unet_calls": 2, "stage1_score": s1}

    if kind == "Angle_first":
        gate = float(method_cfg["gate_th"])
        n1, _, _, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[:1], t_high, pred_type)
        _, _, c1, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[:1], t_low, pred_type)
        s1 = float(n1[0]) + gamma * float(c1[0])
        if s1 < gate:
            return {"score": s1, "exited": 1, "probes": 2, "unet_calls": 2, "stage1_score": s1}
        n2, _, _, _ = probe_timestep_exact_and_raw(pipe, uncond_1, cond_1, xT_gpu[1:3], t_high, pred_type)
        sc = float(np.mean(np.concatenate([n1, n2]), dtype=np.float64)) + gamma * float(c1[0])
        return {"score": sc, "exited": 0, "probes": 4, "unet_calls": 3, "stage1_score": s1}

    raise ValueError(f"Unsupported method kind: {kind!r}")


def run_multi_method_block(
    pipe,
    model: str,
    phase_tag: str,
    stage_key: str,
    block: int,
    method_cfgs: Sequence[Dict[str, Any]],
    pred_type: str,
    t_map: Dict[int, torch.Tensor],
    prompts: Sequence[str],
    sample_ids: Sequence[str],
    labels: Optional[np.ndarray],
    uncond_1: torch.Tensor,
    conds: Sequence[torch.Tensor],
    forbidden_hashes: Set[str],
    out_dir: Path,
    device: torch.device,
    reuse_xT_from: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run a list of static/dynamic native methods on the exact same 4-col x_T, recording per-request latency & routing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{phase_tag}_{model}_b{block:02d}.npz"
    meta_path = out_dir / f"{phase_tag}_{model}_b{block:02d}.meta.json"
    if npz_path.exists() and meta_path.exists():
        meta = strict_load_json(meta_path)
        if meta.get("status") == "completed" and sha256_file(npz_path) == meta.get("npz_sha256"):
            return meta

    t0 = time.time()
    gamma = GAMMA_BY_MODEL[model]
    n_p = len(prompts)
    seeds = block_seeds(stage_key, block, 4)

    if reuse_xT_from is not None and reuse_xT_from.exists():
        xT_np = np.load(reuse_xT_from, allow_pickle=False)["x_T"]
        xT_gpu = torch.from_numpy(xT_np).to(device=device, dtype=torch.bfloat16)
        col_hashes = tensor_col_hashes_np(xT_np)
    else:
        xT_gpu, col_hashes = generate_n1_latents(pipe, seeds, device, forbidden_hashes)
        xT_np = xT_gpu.detach().cpu().float().numpy()

    # Deterministic per-request uniform draws for random_exit baseline (independent of labels & scores!)
    rng_rand, _ = derive_rng(f"rand_exit:{phase_tag}:{model}:b{block}")
    rand_u = rng_rand.random(n_p)

    # Alternate method order on odd blocks to balance thermal/order effects
    ordered_cfgs = list(method_cfgs) if (block % 2 == 0) else list(reversed(method_cfgs))

    arrays: Dict[str, np.ndarray] = {
        "x_T": xT_np,
        "sample_ids": np.array(sample_ids, dtype="<U32"),
    }
    if labels is not None:
        arrays["labels"] = labels.astype(np.int64)

    method_summaries: Dict[str, Any] = {}
    t_low = t_map[1]
    torch.cuda.reset_peak_memory_stats(device)

    for mcfg in ordered_cfgs:
        mid = mcfg["id"]
        t_high = t_map[int(mcfg.get("t_high", 981))]
        scores = np.empty(n_p, dtype=np.float64)
        s1_scores = np.empty(n_p, dtype=np.float64)
        exited = np.empty(n_p, dtype=np.int8)
        probes = np.empty(n_p, dtype=np.int32)
        calls = np.empty(n_p, dtype=np.int32)
        e2e_ms = np.empty(n_p, dtype=np.float32)

        for i in range(n_p):
            torch.cuda.synchronize(device)
            ts0 = time.perf_counter()
            res = run_one_method_native_prompt(
                pipe, uncond_1, conds[i], xT_gpu, t_high, t_low, pred_type, gamma, mcfg, rand_u=float(rand_u[i])
            )
            torch.cuda.synchronize(device)
            e2e_ms[i] = (time.perf_counter() - ts0) * 1000.0
            scores[i] = res["score"]
            s1_scores[i] = res["stage1_score"]
            exited[i] = res["exited"]
            probes[i] = res["probes"]
            calls[i] = res["unet_calls"]

        arrays[f"score__{mid}"] = scores
        arrays[f"s1__{mid}"] = s1_scores
        arrays[f"exited__{mid}"] = exited
        arrays[f"probes__{mid}"] = probes
        arrays[f"calls__{mid}"] = calls
        arrays[f"ms__{mid}"] = e2e_ms

        msum: Dict[str, Any] = {
            "t_high": int(mcfg.get("t_high", 981)),
            "kind": mcfg["kind"],
            "mean_ms": round(float(e2e_ms.mean()), 3),
            "p50_ms": round(float(np.percentile(e2e_ms, 50)), 3),
            "p95_ms": round(float(np.percentile(e2e_ms, 95)), 3),
            "mean_probes": round(float(probes.mean()), 3),
            "max_probes": int(probes.max()),
            "exit_rate": round(float(exited.mean()), 4),
        }
        if labels is not None and int((labels == 1).sum()) > 0 and int((labels == 0).sum()) > 0:
            bm = compute_binary_summary(labels, scores, 0.01)
            msum["strict_tpr1"] = round(bm["strict_tpr"], 6)
            msum["auc"] = round(bm["auc"], 6)
        method_summaries[mid] = msum

    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(npz_path)

    meta = {
        "status": "completed",
        "utc": utc_now_iso(),
        "phase_tag": phase_tag,
        "stage_key": stage_key,
        "model": model,
        "block": block,
        "seeds": seeds,
        "n_prompts": n_p,
        "col_xT_hashes": col_hashes,
        "elapsed_sec": round(time.time() - t0, 3),
        "peak_vram_mib": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 2),
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "methods": method_summaries,
    }
    atomic_write_json(meta_path, meta)
    if reuse_xT_from is None:
        forbidden_hashes.update(col_hashes)
    return meta


def run_c4_microbenchmark(
    pipe,
    model: str,
    pred_type: str,
    t_map: Dict[int, torch.Tensor],
    prompts: Sequence[str],
    sample_ids: Sequence[str],
    labels: np.ndarray,
    xT_cpu: torch.Tensor,
    method_cfgs: Sequence[Dict[str, Any]],
    out_raw_csv: Path,
    out_summary_csv: Path,
    device: torch.device,
    n_warmup: int = 10,
    n_rounds: int = 3,
) -> List[Dict[str, Any]]:
    """Night04 §6 C4: 128 fixed requests (64 mem + 64 nmem), 10 warmups, 3 interleaved rounds, CUDA Event + full E2E."""
    gamma = GAMMA_BY_MODEL[model]
    n_mem = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    sel_m = [int(round(i * (n_mem - 1) / 63)) for i in range(min(64, n_mem))]
    sel_n = [n_mem + int(round(i * (n_neg - 1) / 63)) for i in range(min(64, n_neg))]
    sel_idx = sel_m + sel_n
    rng_ord, _ = derive_rng(f"C4_microbench_order_{model}")
    rng_ord.shuffle(sel_idx)
    rand_u = rng_ord.random(len(sel_idx))

    uncond_1, _ = encode_prompt_pair(pipe, "", num_images_per_prompt=1, device=device)
    t_low = t_map[1]

    recorded_batches: List[int] = []

    def _hook(_mod, inputs):
        recorded_batches.append(int(inputs[0].shape[0]))

    hook_h = pipe.unet.register_forward_pre_hook(_hook)
    peak_vram: Dict[str, float] = {}
    shapes_seen: Dict[str, str] = {}
    raw_rows: List[Dict[str, Any]] = []

    try:
        # Warmup 10 prompts per method
        for mcfg in method_cfgs:
            mid = mcfg["id"]
            t_high = t_map[int(mcfg.get("t_high", 981))]
            xT_gpu = xT_cpu.to(device=device, dtype=torch.bfloat16)
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            seen_set = set()
            for w in range(n_warmup):
                idx = sel_idx[w % len(sel_idx)]
                recorded_batches.clear()
                _, c1 = encode_prompt_pair(pipe, prompts[idx], num_images_per_prompt=1, device=device)
                run_one_method_native_prompt(pipe, uncond_1, c1, xT_gpu, t_high, t_low, pred_type, gamma, mcfg, rand_u=0.0)
                seen_set.add(tuple(recorded_batches))
            torch.cuda.synchronize(device)
            peak_vram[mid] = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            shapes_seen[mid] = ";".join(str(list(s)) for s in sorted(seen_set))

        # 3 interleaved rounds x 128 prompts
        for rnd in range(n_rounds):
            order = list(method_cfgs) if (rnd % 2 == 0) else list(reversed(method_cfgs))
            for pos, idx in enumerate(sel_idx):
                ptxt = prompts[idx]
                sid = sample_ids[idx]
                lbl = int(labels[idx])
                ru = float(rand_u[pos])
                for mcfg in order:
                    mid = mcfg["id"]
                    t_high = t_map[int(mcfg.get("t_high", 981))]
                    torch.cuda.synchronize(device)
                    t_e2e_0 = time.perf_counter()
                    # Full E2E: tokenizer + text_encoder + H2D noise copy + routing + probe + scalar return (RNG excluded)
                    _, c1 = encode_prompt_pair(pipe, ptxt, num_images_per_prompt=1, device=device)
                    xT_gpu = xT_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=False)
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    res = run_one_method_native_prompt(pipe, uncond_1, c1, xT_gpu, t_high, t_low, pred_type, gamma, mcfg, rand_u=ru)
                    ev1.record()
                    torch.cuda.synchronize(device)
                    e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0
                    probe_ms = float(ev0.elapsed_time(ev1))

                    raw_rows.append({
                        "model": model, "method": mid, "round": rnd, "pos": pos, "sample_id": sid, "label": lbl,
                        "exited": res["exited"], "probes": res["probes"], "unet_calls": res["unet_calls"],
                        "probe_ms": round(probe_ms, 4), "e2e_ms": round(e2e_ms, 4), "score": round(res["score"], 6),
                        "include_rng": False,
                    })
    finally:
        hook_h.remove()

    summary_rows: List[Dict[str, Any]] = []
    for mcfg in method_cfgs:
        mid = mcfg["id"]
        sub = [r for r in raw_rows if r["method"] == mid]
        p_ms = np.array([r["probe_ms"] for r in sub], dtype=np.float64)
        e_ms = np.array([r["e2e_ms"] for r in sub], dtype=np.float64)
        pos_ms = np.array([r["e2e_ms"] for r in sub if r["label"] == 1], dtype=np.float64)
        neg_ms = np.array([r["e2e_ms"] for r in sub if r["label"] == 0], dtype=np.float64)
        summary_rows.append({
            "model": model, "method": mid, "kind": mcfg["kind"], "t_high": int(mcfg.get("t_high", 981)),
            "n_queries": len(sub), "batch_shapes": shapes_seen[mid], "include_rng": False,
            "mean_probes": round(float(np.mean([r["probes"] for r in sub])), 3),
            "exit_rate_all": round(float(np.mean([r["exited"] for r in sub])), 4),
            "exit_rate_pos": round(float(np.mean([r["exited"] for r in sub if r["label"] == 1])), 4),
            "exit_rate_neg": round(float(np.mean([r["exited"] for r in sub if r["label"] == 0])), 4),
            "probe_mean_ms": round(float(p_ms.mean()), 3), "probe_p50_ms": round(float(np.percentile(p_ms, 50)), 3),
            "e2e_mean_ms": round(float(e_ms.mean()), 3), "e2e_p50_ms": round(float(np.percentile(e_ms, 50)), 3),
            "e2e_p95_ms": round(float(np.percentile(e_ms, 95)), 3), "e2e_p99_ms": round(float(np.percentile(e_ms, 99)), 3),
            "e2e_pos_mean_ms": round(float(pos_ms.mean()), 3), "e2e_neg_mean_ms": round(float(neg_ms.mean()), 3),
            "peak_vram_mib": round(peak_vram[mid], 2),
        })

    atomic_write_csv(
        out_raw_csv,
        ["model", "method", "round", "pos", "sample_id", "label", "exited", "probes", "unet_calls", "probe_ms", "e2e_ms", "score", "include_rng"],
        raw_rows,
    )
    atomic_write_csv(
        out_summary_csv,
        ["model", "method", "kind", "t_high", "n_queries", "batch_shapes", "include_rng", "mean_probes", "exit_rate_all", "exit_rate_pos", "exit_rate_neg", "probe_mean_ms", "probe_p50_ms", "e2e_mean_ms", "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms", "e2e_pos_mean_ms", "e2e_neg_mean_ms", "peak_vram_mib"],
        summary_rows,
    )
    return summary_rows
