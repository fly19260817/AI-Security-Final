"""Route B Core: Strictly separated real execution paths (AdaptLoss-DC-only, Dual-branch B-diff/Mix50,
Real Fast-DC 6->20 early stopping, Real Gen8, and Single-Query without DC).
Zero shared unused branches! Exact FP32 probe storage & FP64 matrix aggregation."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from diffusers import DDPMScheduler
from PIL import Image

from anisotropy_mem.pipeline import encode_prompt_pair
from experiments.night07.sampling_and_scoring import (
    extract_sscd_embeddings,
    run_ddim_prefix_or_full,
    sample_single_latent,
)
from experiments.night09.common import (
    check_fast_stop_4x4,
    derive_seed,
    double_center_fp64,
    tensor_bytes_hash,
)

# Exact Section 5.1 20-probe schedule:
# First 6: (100,0),(300,0),(500,0),(100,1),(300,1),(500,1)
# Remaining 14: sorted by (noise_idx, t) ascending
ALL_T: Tuple[int, ...] = (100, 300, 500, 700, 900)
PREFIX_6: List[Tuple[int, int]] = [(100, 0), (300, 0), (500, 0), (100, 1), (300, 1), (500, 1)]
REMAINING_14: List[Tuple[int, int]] = [
    (t, b) for b in range(4) for t in ALL_T if (t, b) not in PREFIX_6
]
PROBE_SCHEDULE_20: List[Tuple[int, int]] = PREFIX_6 + REMAINING_14
assert len(PROBE_SCHEDULE_20) == 20 and len(set(PROBE_SCHEDULE_20)) == 20

# Fixed budget index subsets in PROBE_SCHEDULE_20
IDX_6: List[int] = list(range(6))
IDX_12: List[int] = [i for i, (t, _) in enumerate(PROBE_SCHEDULE_20) if t in (100, 300, 500)]
IDX_16: List[int] = [i for i, (t, _) in enumerate(PROBE_SCHEDULE_20) if t in (100, 300, 500, 700)]
IDX_20: List[int] = list(range(20))


@torch.no_grad()
def encode_images_vae_fp32(pipe: Any, img_paths: Sequence[Path], device: torch.device) -> torch.Tensor:
    sf = float(pipe.vae.config.scaling_factor)
    lats = []
    for p in img_paths:
        im = Image.open(p).convert("RGB")
        if im.size != (512, 512):
            im = im.resize((512, 512), Image.Resampling.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=pipe.vae.dtype)
        lats.append((pipe.vae.encode(x).latent_dist.mode() * sf).squeeze(0).detach().float())
    return torch.stack(lats, dim=0)  # (N, 4, 64, 64) FP32 on device


def _make_shared_eps(
    scene_key: str,
    t_val: int,
    b_idx: int,
    device: torch.device,
    purpose: str = "n9_b_probe",
) -> Tuple[torch.Tensor, str]:
    """Single shared epsilon (1, 4, 64, 64) FP32 for (scene_key, t_val, b_idx).
    Independent of arm label, file path, or column permutation!"""
    s = derive_seed(purpose, "sd14", scene_key, "shared", t_val, b_idx)
    g = torch.Generator(device="cpu").manual_seed(int(s))
    eps_cpu = torch.randn((1, 4, 64, 64), generator=g, dtype=torch.float32)
    h = tensor_bytes_hash(eps_cpu.numpy())[:16]
    return eps_cpu.to(device=device), h


def compute_p_lambda_fp64(
    loss1: np.ndarray,
    loss0: Optional[np.ndarray] = None,
    lam: float = 0.0,
    probe_indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Exact FP64 P_lam = DC(mean_p(lam * L0[p] - L1[p]))."""
    idx = list(range(loss1.shape[0])) if probe_indices is None else list(probe_indices)
    l1 = np.asarray(loss1[idx], dtype=np.float64)
    if lam == 0.0 or loss0 is None:
        raw = -l1.mean(axis=0)
    else:
        l0 = np.asarray(loss0[idx], dtype=np.float64)
        raw = (float(lam) * l0 - l1).mean(axis=0)
    return double_center_fp64(raw)


# ======================================================================================
# PATH 1: AdaptLoss-DC ONLY (Adapter UNet ONLY — ZERO base calls, ZERO empty-prompt calls!)
# ======================================================================================

@torch.no_grad()
def run_adapt_dc_only(
    pipe: Any,
    peft_unet: Any,
    scene_key: str,
    prompts: Sequence[str],
    img_paths: Sequence[Path],
    device: torch.device,
    probe_schedule: Sequence[Tuple[int, int]] = PROBE_SCHEDULE_20,
    purpose: str = "n9_b_probe",
) -> Dict[str, Any]:
    """Strictly adapter-only forward path for AdaptLoss-DC (never calls disable_adapter(), never calls empty prompt!).
    Batches all M*N (caption, image) pairs per probe when M*N <= 16 for maximum RTX 4090 efficiency."""
    torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    M, N = len(prompts), len(img_paths)
    train_sched = DDPMScheduler.from_config(pipe.scheduler.config)
    z_imgs = encode_images_vae_fp32(pipe, img_paths, device)  # (N, 4, 64, 64)
    c_embs = torch.cat([encode_prompt_pair(pipe, p, 1, device)[1] for p in prompts], dim=0)  # (M, 77, 768)

    n_p = len(probe_schedule)
    loss1 = np.zeros((n_p, M, N), dtype=np.float32)
    eps_hashes: List[str] = []
    n_unet_samples = 0
    n_unet_calls = 0

    # Pre-expand caption embeddings for M*N merged batch when M*N <= 16, else per-prompt N batch
    merge_mn = (M * N <= 16)
    if merge_mn:
        c_mn = c_embs.repeat_interleave(N, dim=0)  # (M*N, 77, 768)

    for p_idx, (t_val, b_idx) in enumerate(probe_schedule):
        eps_1, eh = _make_shared_eps(scene_key, t_val, b_idx, device, purpose=purpose)
        eps_hashes.append(eh)
        eps_N = eps_1.repeat(N, 1, 1, 1)
        t_N = torch.full((N,), t_val, device=device, dtype=torch.long)
        x_jt = train_sched.add_noise(z_imgs, eps_N, t_N).to(dtype=torch.bfloat16)

        if merge_mn:
            x_mn = x_jt.repeat(M, 1, 1, 1)
            t_mn = t_N.repeat(M)
            e1 = peft_unet(x_mn, t_mn, encoder_hidden_states=c_mn).sample.float()
            eps_mn = eps_N.repeat(M, 1, 1, 1)
            l1 = ((eps_mn - e1) ** 2).flatten(1).mean(dim=1).view(M, N)
            loss1[p_idx] = l1.detach().cpu().numpy()
            n_unet_samples += M * N
            n_unet_calls += 1
        else:
            for i in range(M):
                ci_N = c_embs[i : i + 1].repeat(N, 1, 1)
                e1 = peft_unet(x_jt, t_N, encoder_hidden_states=ci_N).sample.float()
                l1 = ((eps_N - e1) ** 2).flatten(1).mean(dim=1)
                loss1[p_idx, i] = l1.detach().cpu().numpy()
                n_unet_samples += N
                n_unet_calls += 1

    score_mat = compute_p_lambda_fp64(loss1, None, lam=0.0) if (M >= 2 and N >= 2) else (-loss1.astype(np.float64).mean(axis=0))
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "loss1": loss1,
        "score_mat": score_mat,
        "eps_hashes": eps_hashes,
        "n_probes": n_p,
        "n_unet_samples": n_unet_samples,
        "n_unet_calls": n_unet_calls,
        "n_base_samples": 0,
        "elapsed_ms": elapsed_ms,
    }


# ======================================================================================
# PATH 2: Real Fast-DC (6 -> 20 Early Stopping on Adapter UNet ONLY!)
# ======================================================================================

@torch.no_grad()
def run_fast_dc_real(
    pipe: Any,
    peft_unet: Any,
    scene_key: str,
    prompts: Sequence[str],
    img_paths: Sequence[Path],
    device: torch.device,
    purpose: str = "n9_b_probe",
) -> Dict[str, Any]:
    """True online Fast-DC (6 -> 20):
    1) Encodes images & prompts ONCE.
    2) Runs ONLY PREFIX_6 (6 probes = 96 UNet samples on 4x4).
    3) Computes DC(mean_6(-loss1)). If check_fast_stop_4x4 is True, STOPS IMMEDIATELY and returns!
    4) Otherwise runs ONLY REMAINING_14 (14 probes = 224 samples), concatenates with first 6, and returns!
    Zero wasted probes, zero base calls, zero empty-prompt calls!
    """
    torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    M, N = len(prompts), len(img_paths)
    train_sched = DDPMScheduler.from_config(pipe.scheduler.config)
    z_imgs = encode_images_vae_fp32(pipe, img_paths, device)
    c_embs = torch.cat([encode_prompt_pair(pipe, p, 1, device)[1] for p in prompts], dim=0)
    merge_mn = (M * N <= 16)
    c_mn = c_embs.repeat_interleave(N, dim=0) if merge_mn else None

    def _run_subset(sub_sched: Sequence[Tuple[int, int]]) -> Tuple[np.ndarray, int, int]:
        l1_arr = np.zeros((len(sub_sched), M, N), dtype=np.float32)
        ns, nc = 0, 0
        for p_idx, (t_val, b_idx) in enumerate(sub_sched):
            eps_1, _ = _make_shared_eps(scene_key, t_val, b_idx, device, purpose=purpose)
            eps_N = eps_1.repeat(N, 1, 1, 1)
            t_N = torch.full((N,), t_val, device=device, dtype=torch.long)
            x_jt = train_sched.add_noise(z_imgs, eps_N, t_N).to(dtype=torch.bfloat16)
            if merge_mn:
                e1 = peft_unet(x_jt.repeat(M, 1, 1, 1), t_N.repeat(M), encoder_hidden_states=c_mn).sample.float()
                l1_arr[p_idx] = ((eps_N.repeat(M, 1, 1, 1) - e1) ** 2).flatten(1).mean(dim=1).view(M, N).detach().cpu().numpy()
                ns += M * N
                nc += 1
            else:
                for i in range(M):
                    e1 = peft_unet(x_jt, t_N, encoder_hidden_states=c_embs[i : i + 1].repeat(N, 1, 1)).sample.float()
                    l1_arr[p_idx, i] = ((eps_N - e1) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
                    ns += N
                    nc += 1
        return l1_arr, ns, nc

    # Step 1: Prefix 6 probes
    l1_6, ns6, nc6 = _run_subset(PREFIX_6)
    mat_6 = compute_p_lambda_fp64(l1_6, None, lam=0.0) if (M == 4 and N == 4) else (-l1_6.astype(np.float64).mean(axis=0))

    if M == 4 and N == 4 and check_fast_stop_4x4(mat_6):
        torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "stopped_early": True,
            "n_probes": 6,
            "n_unet_samples": ns6,
            "n_unet_calls": nc6,
            "n_base_samples": 0,
            "score_mat": mat_6,
            "loss1_used": l1_6,
            "elapsed_ms": elapsed_ms,
        }

    # Step 2: Run remaining 14 probes and reuse l1_6
    l1_14, ns14, nc14 = _run_subset(REMAINING_14)
    l1_20 = np.concatenate([l1_6, l1_14], axis=0)
    mat_20 = compute_p_lambda_fp64(l1_20, None, lam=0.0) if (M >= 2 and N >= 2) else (-l1_20.astype(np.float64).mean(axis=0))
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "stopped_early": False,
        "n_probes": 20,
        "n_unet_samples": ns6 + ns14,
        "n_unet_calls": nc6 + nc14,
        "n_base_samples": 0,
        "score_mat": mat_20,
        "loss1_used": l1_20,
        "elapsed_ms": elapsed_ms,
    }


# ======================================================================================
# PATH 3: Dual-Branch Base + Adapter (for Mix50-20 & B-diff-20 — ZERO empty-prompt calls!)
# ======================================================================================

@torch.no_grad()
def run_dual_branch(
    pipe: Any,
    peft_unet: Any,
    scene_key: str,
    prompts: Sequence[str],
    img_paths: Sequence[Path],
    device: torch.device,
    probe_schedule: Sequence[Tuple[int, int]] = PROBE_SCHEDULE_20,
    purpose: str = "n9_b_probe",
) -> Dict[str, Any]:
    """Dual-branch base (disable_adapter) + adapter forward path for Mix50 & B-diff (ZERO empty-prompt calls)."""
    torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    M, N = len(prompts), len(img_paths)
    train_sched = DDPMScheduler.from_config(pipe.scheduler.config)
    z_imgs = encode_images_vae_fp32(pipe, img_paths, device)
    c_embs = torch.cat([encode_prompt_pair(pipe, p, 1, device)[1] for p in prompts], dim=0)

    n_p = len(probe_schedule)
    loss0 = np.zeros((n_p, M, N), dtype=np.float32)
    loss1 = np.zeros((n_p, M, N), dtype=np.float32)
    eps_hashes: List[str] = []
    merge_mn = (M * N <= 16)
    c_mn = c_embs.repeat_interleave(N, dim=0) if merge_mn else None
    n_adapt_samples, n_base_samples, n_calls = 0, 0, 0

    for p_idx, (t_val, b_idx) in enumerate(probe_schedule):
        eps_1, eh = _make_shared_eps(scene_key, t_val, b_idx, device, purpose=purpose)
        eps_hashes.append(eh)
        eps_N = eps_1.repeat(N, 1, 1, 1)
        t_N = torch.full((N,), t_val, device=device, dtype=torch.long)
        x_jt = train_sched.add_noise(z_imgs, eps_N, t_N).to(dtype=torch.bfloat16)

        if merge_mn:
            x_mn = x_jt.repeat(M, 1, 1, 1)
            t_mn = t_N.repeat(M)
            eps_mn = eps_N.repeat(M, 1, 1, 1)
            with peft_unet.disable_adapter():
                e0 = peft_unet(x_mn, t_mn, encoder_hidden_states=c_mn).sample.float()
            e1 = peft_unet(x_mn, t_mn, encoder_hidden_states=c_mn).sample.float()
            loss0[p_idx] = ((eps_mn - e0) ** 2).flatten(1).mean(dim=1).view(M, N).detach().cpu().numpy()
            loss1[p_idx] = ((eps_mn - e1) ** 2).flatten(1).mean(dim=1).view(M, N).detach().cpu().numpy()
            n_base_samples += M * N
            n_adapt_samples += M * N
            n_calls += 2
        else:
            for i in range(M):
                ci_N = c_embs[i : i + 1].repeat(N, 1, 1)
                with peft_unet.disable_adapter():
                    e0 = peft_unet(x_jt, t_N, encoder_hidden_states=ci_N).sample.float()
                e1 = peft_unet(x_jt, t_N, encoder_hidden_states=ci_N).sample.float()
                loss0[p_idx, i] = ((eps_N - e0) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
                loss1[p_idx, i] = ((eps_N - e1) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
                n_base_samples += N
                n_adapt_samples += N
                n_calls += 2

    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "loss0": loss0,
        "loss1": loss1,
        "eps_hashes": eps_hashes,
        "n_probes": n_p,
        "n_unet_samples": n_adapt_samples + n_base_samples,
        "n_adapt_samples": n_adapt_samples,
        "n_base_samples": n_base_samples,
        "n_unet_calls": n_calls,
        "elapsed_ms": elapsed_ms,
    }


# ======================================================================================
# PATH 4: Single-Query Conditional Advantage (NO DC! Uses empty-prompt contrast)
# ======================================================================================

@torch.no_grad()
def run_single_query_probe(
    pipe: Any,
    peft_unet: Any,
    scene_key: str,
    prompt: str,
    img_paths: Sequence[Path],
    device: torch.device,
    probe_schedule: Sequence[Tuple[int, int]] = PROBE_SCHEDULE_20,
    purpose: str = "n9_b_single",
) -> Dict[str, Any]:
    """Single-query mode (Section 7.2): NO double-centering!
    Computes:
      - sq_adapt_adv = mean_p [L1(empty, j) - L1(c, j)]
      - sq_mix50_adv = mean_p [(L1(empty, j) - L1(c, j)) - 0.5 * (L0(empty, j) - L0(c, j))]
      - sq_neg_l1    = mean_p [-L1(c, j)]
    """
    torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    N = len(img_paths)
    train_sched = DDPMScheduler.from_config(pipe.scheduler.config)
    z_imgs = encode_images_vae_fp32(pipe, img_paths, device)
    uc1, c1 = encode_prompt_pair(pipe, prompt, 1, device)
    uc_N = uc1.repeat(N, 1, 1)
    c_N = c1.repeat(N, 1, 1)

    n_p = len(probe_schedule)
    l0_e = np.zeros((n_p, N), dtype=np.float64)
    l0_c = np.zeros((n_p, N), dtype=np.float64)
    l1_e = np.zeros((n_p, N), dtype=np.float64)
    l1_c = np.zeros((n_p, N), dtype=np.float64)

    for p_idx, (t_val, b_idx) in enumerate(probe_schedule):
        eps_1, _ = _make_shared_eps(scene_key, t_val, b_idx, device, purpose=purpose)
        eps_N = eps_1.repeat(N, 1, 1, 1)
        t_N = torch.full((N,), t_val, device=device, dtype=torch.long)
        x_jt = train_sched.add_noise(z_imgs, eps_N, t_N).to(dtype=torch.bfloat16)

        with peft_unet.disable_adapter():
            e0e = peft_unet(x_jt, t_N, encoder_hidden_states=uc_N).sample.float()
            e0c = peft_unet(x_jt, t_N, encoder_hidden_states=c_N).sample.float()
        e1e = peft_unet(x_jt, t_N, encoder_hidden_states=uc_N).sample.float()
        e1c = peft_unet(x_jt, t_N, encoder_hidden_states=c_N).sample.float()

        l0_e[p_idx] = ((eps_N - e0e) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
        l0_c[p_idx] = ((eps_N - e0c) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
        l1_e[p_idx] = ((eps_N - e1e) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
        l1_c[p_idx] = ((eps_N - e1c) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()

    adv1 = (l1_e - l1_c).mean(axis=0)
    adv0 = (l0_e - l0_c).mean(axis=0)
    torch.cuda.synchronize(device)
    return {
        "sq_adapt_adv": adv1,
        "sq_mix50_adv": adv1 - 0.5 * adv0,
        "sq_neg_l1": -l1_c.mean(axis=0),
        "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
    }


# ======================================================================================
# PATH 5: Real Gen8 (Full 50-step DDIM 8 seeds x 4 prompts + VAE + SSCD)
# ======================================================================================

@torch.no_grad()
def run_gen8_real(
    pipe: Any,
    meta: Dict[str, Any],
    scene_key: str,
    prompts: Sequence[str],
    img_paths: Sequence[Path],
    sscd: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Full end-to-end Gen8 timing & scoring: reference SSCD encoding + 4 prompts x 8 seeds x 50-step DDIM + VAE + SSCD."""
    torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    M, N = len(prompts), len(img_paths)
    ref_embs = extract_sscd_embeddings([Image.open(p).convert("RGB") for p in img_paths], sscd, device, batch_size=N)
    gmat = np.zeros((M, N), dtype=np.float64)
    for p_i, pr in enumerate(prompts):
        uc1, c1 = encode_prompt_pair(pipe, pr, 1, device)
        seeds8 = [derive_seed("n9_gen8", "sd14", scene_key, 0, p_i, k) for k in range(8)]
        xb = torch.cat([sample_single_latent(pipe, s, device)[0] for s in seeds8], dim=0)
        out = run_ddim_prefix_or_full(
            pipe, xb, uc1, c1, meta["prediction_type"], meta["gamma"],
            num_steps=50, guidance_scale=7.5, compute_c_low=False, record_prefix_steps=0, decode_images=True,
        )
        gembs = extract_sscd_embeddings(out["images"], sscd, device, batch_size=8)
        gmat[p_i] = (gembs @ ref_embs.T).mean(axis=0)
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "gen8_raw": gmat,
        "gen8_colc": gmat - gmat.mean(axis=0, keepdims=True),
        "n_unet_samples": M * 8 * 50 * 2,
        "elapsed_ms": elapsed_ms,
    }
