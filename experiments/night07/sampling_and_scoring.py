"""Exact BF16 50-step DDIM sampling with FP32 trajectory side-channel (N0, C_low, A1, H3L1, J1/J3/J5/J10, L5, Nmean5),
online prefix stopping/resuming for Stage C, and SSCD/CLIP evaluation."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from PIL import Image

from anisotropy_mem.config import MODEL_SPECS
from anisotropy_mem.image_eval import (
    build_sscd_transform,
    evaluate_clip_and_aesthetic,
    load_clip_and_aesthetic,
    load_sscd_model,
)
from anisotropy_mem.metrics import compute_timestep_probe_from_outputs
from anisotropy_mem.pipeline import (
    encode_prompt_pair,
    get_prediction_type,
    load_sd_pipeline,
)
from anisotropy_mem.score import prediction_to_score_diff
from experiments.night07.common import (
    CLIP_DIR,
    GAMMA_BY_MODEL,
    SSCD_WEIGHTS,
    seed32,
    sha256_text,
    tensor_bytes_hash,
)


def load_verified_sd_pipe(model: str, device: torch.device) -> Tuple[Any, Dict[str, Any]]:
    """Load local BF16 SD1.4 or SD2.0 with DDIMScheduler and verify scheduler/prediction metadata."""
    spec = MODEL_SPECS[model]
    pipe = load_sd_pipeline(spec, dtype=torch.bfloat16, device=device, freeze_params=True)
    pred_type = get_prediction_type(pipe, spec, override="auto")
    if pred_type != spec.prediction_type:
        raise RuntimeError(f"prediction_type mismatch for {model}: {pred_type} != {spec.prediction_type}")

    sched = pipe.scheduler
    sched.set_timesteps(50, device=device)
    timesteps = [int(t.item()) for t in sched.timesteps]
    cfg = dict(sched.config)
    meta = {
        "model": model,
        "prediction_type": pred_type,
        "gamma": GAMMA_BY_MODEL[model],
        "num_train_timesteps": int(cfg.get("num_train_timesteps", 1000)),
        "steps_offset": int(cfg.get("steps_offset", 0)),
        "timestep_spacing": str(cfg.get("timestep_spacing", "leading")),
        "clip_sample": bool(cfg.get("clip_sample", False)),
        "thresholding": bool(cfg.get("thresholding", False)),
        "init_noise_sigma": float(getattr(sched, "init_noise_sigma", 1.0)),
        "sample_size": int(pipe.unet.config.sample_size),
        "in_channels": int(pipe.unet.config.in_channels),
        "native_res": int(pipe.unet.config.sample_size) * int(pipe.vae_scale_factor),
        "timesteps": timesteps,
        "timestep_hash": sha256_text(",".join(str(t) for t in timesteps))[:16],
        "first_t": timesteps[0],
        "last_t": timesteps[-1],
    }
    if abs(meta["init_noise_sigma"] - 1.0) > 1e-6:
        raise RuntimeError(f"Unexpected init_noise_sigma={meta['init_noise_sigma']}")
    if meta["clip_sample"] or meta["thresholding"]:
        raise RuntimeError(f"DDIM clip_sample/thresholding must be False for exact J5, got {meta}")
    return pipe, meta


def sample_single_latent(
    pipe: Any,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, str]:
    """Generate a single n=1 initial latent x_T strictly independent of batch size.
    Uses a dedicated CPU torch.Generator so RNG stream never depends on global CUDA state or batch size."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    c = int(pipe.unet.config.in_channels)
    h = int(pipe.unet.config.sample_size)
    w = int(pipe.unet.config.sample_size)
    lat_cpu = torch.randn((1, c, h, w), generator=g, dtype=torch.float32)
    lat = lat_cpu.to(device=device, dtype=pipe.unet.dtype)
    init_sigma = float(getattr(pipe.scheduler, "init_noise_sigma", 1.0))
    if init_sigma != 1.0:
        lat = lat * init_sigma
    xT_hash = tensor_bytes_hash(lat.detach().cpu().float().numpy())
    return lat, xT_hash


def get_ddim_step_coeffs(scheduler: DDIMScheduler, timestep: int, num_inference_steps: int = 50) -> Tuple[float, float, float, float, int]:
    """Exact coefficients matching DDIMScheduler.step:
      prev_timestep = t - num_train_timesteps // num_inference_steps
      a_t = alphas_cumprod[t]
      a_prev = alphas_cumprod[prev_t] if prev_t >= 0 else final_alpha_cumprod
      A_j = sqrt(a_prev / a_t)
      B_j = sqrt(1 - a_prev) - A_j * sqrt(1 - a_t)
    """
    step_ratio = int(scheduler.config.num_train_timesteps) // int(num_inference_steps)
    prev_t = int(timestep) - step_ratio
    a_t = float(scheduler.alphas_cumprod[int(timestep)].item())
    if prev_t >= 0:
        a_prev = float(scheduler.alphas_cumprod[prev_t].item())
    else:
        a_prev = float(scheduler.final_alpha_cumprod.item())
    A_j = math.sqrt(a_prev / a_t)
    B_j = math.sqrt(max(0.0, 1.0 - a_prev)) - A_j * math.sqrt(max(0.0, 1.0 - a_t))
    return a_t, a_prev, A_j, B_j, prev_t


def pred_to_eps_fp32(
    model_output: torch.Tensor,
    sample: torch.Tensor,
    alpha_bar_t: float,
    prediction_type: str,
) -> torch.Tensor:
    """Convert raw UNet output to predicted epsilon in FP32, matching DDIMScheduler.step."""
    out = model_output.float()
    if prediction_type == "epsilon":
        return out
    if prediction_type == "v_prediction":
        sa = math.sqrt(alpha_bar_t)
        sb = math.sqrt(max(0.0, 1.0 - alpha_bar_t))
        return sa * out + sb * sample.float()
    raise ValueError(f"Unsupported prediction_type={prediction_type}")


@torch.no_grad()
def probe_low_t1_on_pure_noise(
    pipe: Any,
    x_T: torch.Tensor,
    uncond_emb: torch.Tensor,
    cond_emb: torch.Tensor,
    prediction_type: str,
    t_low: int = 1,
) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    """Run independent low-noise probe on pure initial noise x_T at t=1 without touching pipe.scheduler state.
    Returns (per_sample_C_low_np, raw_uc, raw_c)."""
    device = pipe.unet.device
    b = int(x_T.shape[0])
    # Use a fresh scheduler clone so pipe.scheduler state is never mutated
    sched_tmp = DDIMScheduler.from_config(pipe.scheduler.config)
    t_tensor = torch.tensor(t_low, device=device, dtype=torch.long)
    alpha_bar = float(sched_tmp.alphas_cumprod[t_low].item())

    model_in = sched_tmp.scale_model_input(x_T, t_tensor)
    lat_in = torch.cat([model_in, model_in], dim=0)
    emb_in = torch.cat([uncond_emb, cond_emb], dim=0)
    raw_out = pipe.unet(lat_in, t_tensor, encoder_hidden_states=emb_in).sample
    raw_uc, raw_c = raw_out.chunk(2, dim=0)
    probe = compute_timestep_probe_from_outputs(
        raw_uc=raw_uc,
        raw_c=raw_c,
        model_input=model_in,
        alpha_bar=alpha_bar,
        timestep=t_low,
        prediction_type=prediction_type,
        mode="x,c|x",
        normalization="none",
        score_mode="exact",
    )
    return probe.per_sample_cosine.detach().cpu().float().numpy(), raw_uc.detach(), raw_c.detach()


@torch.no_grad()
def run_ddim_prefix_or_full(
    pipe: Any,
    x_T_batch: torch.Tensor,
    uncond_emb: torch.Tensor,
    cond_emb: torch.Tensor,
    prediction_type: str,
    gamma: float,
    num_steps: int = 50,
    guidance_scale: float = 7.5,
    start_step: int = 0,
    stop_after_step: Optional[int] = None,
    compute_c_low: bool = True,
    record_prefix_steps: int = 10,
    decode_images: bool = True,
    capture_real_t1: bool = False,
    capture_raw_step0: bool = False,
    capture_d_steps: int = 5,
    h_init: Optional[torch.Tensor] = None,
    L_init: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Exact BF16 50-step DDIM sampling loop with FP32 side-channel trajectory recording.

    - Supports starting at step 0 and stopping after `stop_after_step` (e.g. 1 or 5) for online mitigation.
    - Supports resuming from `start_step` (e.g. 1 or 5) on a single winning latent `x_k` to step 50.
    - Never mutates global RNG; uses a local DDIMScheduler clone.
    """
    device = pipe.unet.device
    b = int(x_T_batch.shape[0])
    D = int(x_T_batch[0].numel())
    sqrt_D = math.sqrt(float(D))

    sched = DDIMScheduler.from_config(pipe.scheduler.config)
    sched.set_timesteps(num_steps, device=device)
    timesteps = sched.timesteps

    end_step = num_steps if stop_after_step is None else min(num_steps, int(stop_after_step))
    latents = x_T_batch.clone()
    if uncond_emb.shape[0] == 1 and b > 1:
        uncond_b = uncond_emb.repeat(b, 1, 1)
        cond_b = cond_emb.repeat(b, 1, 1)
    else:
        uncond_b = uncond_emb
        cond_b = cond_emb
    emb_cat = torch.cat([uncond_b, cond_b], dim=0)

    # Side-channel FP32 state
    h_vec = torch.zeros((b, *x_T_batch.shape[1:]), device=device, dtype=torch.float32) if h_init is None else h_init.clone().float()
    L_vec = torch.zeros((b,), device=device, dtype=torch.float32) if L_init is None else L_init.clone().float()

    N_steps: Dict[int, np.ndarray] = {}
    J_steps: Dict[int, np.ndarray] = {}
    L_steps: Dict[int, np.ndarray] = {}
    d_tensors: Dict[int, np.ndarray] = {}
    step_coeffs: List[Dict[str, float]] = []
    raw_step0: Optional[Dict[str, np.ndarray]] = None
    c_real_t1: Optional[np.ndarray] = None

    # Optional independent C_low probe on pure initial noise x_T (step 0 only)
    C_low_np: Optional[np.ndarray] = None
    if start_step == 0 and compute_c_low:
        C_low_np, _, _ = probe_low_t1_on_pure_noise(
            pipe, x_T_batch, uncond_b, cond_b, prediction_type=prediction_type, t_low=1
        )

    for j in range(start_step, end_step):
        t_tensor = timesteps[j]
        t_int = int(t_tensor.item())
        a_t, a_prev, A_j, B_j, prev_t = get_ddim_step_coeffs(sched, t_int, num_steps)

        model_in = sched.scale_model_input(latents, t_tensor)
        lat_in = torch.cat([model_in, model_in], dim=0)
        raw_out = pipe.unet(lat_in, t_tensor, encoder_hidden_states=emb_cat).sample
        raw_uc, raw_c = raw_out.chunk(2, dim=0)

        # Standard CFG
        noise_pred = raw_uc + guidance_scale * (raw_c - raw_uc)

        # Side-channel metrics in FP32
        if j < record_prefix_steps:
            s_diff = prediction_to_score_diff(raw_uc, raw_c, a_t, prediction_type=prediction_type)
            n_j = s_diff.flatten(1).norm(p=2, dim=1)
            N_steps[j] = n_j.detach().cpu().numpy()

            eps_u = pred_to_eps_fp32(raw_uc, model_in, a_t, prediction_type)
            eps_c = pred_to_eps_fp32(raw_c, model_in, a_t, prediction_type)
            d_j = (B_j * guidance_scale) * (eps_c - eps_u)
            h_vec = A_j * h_vec + d_j
            L_vec = A_j * L_vec + d_j.flatten(1).norm(p=2, dim=1)

            j_val = h_vec.flatten(1).norm(p=2, dim=1) / sqrt_D
            l_val = L_vec / sqrt_D
            J_steps[j + 1] = j_val.detach().cpu().numpy()
            L_steps[j + 1] = l_val.detach().cpu().numpy()
            step_coeffs.append({"j": j, "t": t_int, "prev_t": prev_t, "a_t": a_t, "a_prev": a_prev, "A_j": A_j, "B_j": B_j})
            if j < capture_d_steps:
                d_tensors[j] = d_j.detach().cpu().float().numpy()
            if j == 0 and capture_raw_step0:
                raw_step0 = {
                    "raw_uc": raw_uc.detach().cpu().float().numpy(),
                    "raw_c": raw_c.detach().cpu().float().numpy(),
                    "a_0": np.array([a_t], dtype=np.float64),
                }

        if capture_real_t1 and j == num_steps - 1:
            probe_end = compute_timestep_probe_from_outputs(
                raw_uc=raw_uc,
                raw_c=raw_c,
                model_input=model_in,
                alpha_bar=a_t,
                timestep=t_int,
                prediction_type=prediction_type,
                mode="x,c|x",
                normalization="none",
                score_mode="exact",
            )
            c_real_t1 = probe_end.per_sample_cosine.detach().cpu().float().numpy()

        # Actual DDIM step on native BF16 latents
        latents = sched.step(noise_pred, t_tensor, latents, eta=0.0).prev_sample

    images: Optional[List[Image.Image]] = None
    if decode_images and end_step == num_steps:
        lat_dec = latents / pipe.vae.config.scaling_factor
        img_t = pipe.vae.decode(lat_dec.to(dtype=pipe.vae.dtype)).sample
        img_t = (img_t / 2.0 + 0.5).clamp(0.0, 1.0)
        img_np = (img_t.detach().cpu().float().permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
        images = [Image.fromarray(img_np[i], mode="RGB") for i in range(b)]

    # Assemble scalar summaries
    scalars: Dict[str, np.ndarray] = {}
    if 0 in N_steps:
        scalars["N0"] = N_steps[0]
        if C_low_np is not None:
            scalars["C_low"] = C_low_np
            scalars["A1"] = N_steps[0] + gamma * C_low_np
    if all(j in N_steps for j in range(5)):
        scalars["Nmean5"] = np.mean(np.stack([N_steps[j] for j in range(5)], axis=0), axis=0)
    for k_step in (1, 3, 5, 10):
        if k_step in J_steps:
            scalars[f"J{k_step}"] = J_steps[k_step]
            scalars[f"L{k_step}"] = L_steps[k_step]
    if 5 in J_steps and 5 in L_steps:
        # ||h_5|| / (L_5 + 1e-12) == J5 / (L5 + 1e-12/sqrt_D)
        scalars["dir_coherence_5"] = (J_steps[5] * sqrt_D) / (L_steps[5] * sqrt_D + 1e-12)
    if c_real_t1 is not None:
        scalars["C_real_t1"] = c_real_t1

    return {
        "latents": latents,
        "images": images,
        "scalars": scalars,
        "N_steps": N_steps,
        "J_steps": J_steps,
        "L_steps": L_steps,
        "d_tensors": d_tensors,
        "h_vec": h_vec.detach().cpu().float().numpy(),
        "L_vec": L_vec.detach().cpu().float().numpy(),
        "step_coeffs": step_coeffs,
        "raw_step0": raw_step0,
        "sqrt_D": sqrt_D,
    }


@torch.no_grad()
def compute_h3l1_prompt_score(
    pipe: Any,
    uncond_1: torch.Tensor,
    cond_1: torch.Tensor,
    probe_seeds: Sequence[int],
    prediction_type: str,
    gamma: float,
    device: torch.device,
) -> Dict[str, float]:
    """Compute prompt-level H3L1 score using 3 independent pure-noise probes at t=981 + 1st column gamma*C_low at t=1."""
    if len(probe_seeds) != 3:
        raise ValueError(f"Expected 3 probe seeds for H3L1, got {len(probe_seeds)}")
    lats = []
    for s in probe_seeds:
        x1, _ = sample_single_latent(pipe, int(s), device)
        lats.append(x1)
    x_batch = torch.cat(lats, dim=0)  # (3, C, H, W)

    sched = DDIMScheduler.from_config(pipe.scheduler.config)
    sched.set_timesteps(50, device=device)
    t_high = int(sched.timesteps[0].item())
    a_high = float(sched.alphas_cumprod[t_high].item())

    t_tensor = torch.tensor(t_high, device=device, dtype=torch.long)
    model_in = sched.scale_model_input(x_batch, t_tensor)
    lat_in = torch.cat([model_in, model_in], dim=0)
    emb_in = torch.cat([uncond_1.repeat(3, 1, 1), cond_1.repeat(3, 1, 1)], dim=0)
    raw_out = pipe.unet(lat_in, t_tensor, encoder_hidden_states=emb_in).sample
    raw_uc, raw_c = raw_out.chunk(2, dim=0)
    s_diff = prediction_to_score_diff(raw_uc, raw_c, a_high, prediction_type=prediction_type)
    norms = s_diff.flatten(1).norm(p=2, dim=1).detach().cpu().float().numpy()

    c_low_0, _, _ = probe_low_t1_on_pure_noise(pipe, lats[0], uncond_1, cond_1, prediction_type=prediction_type, t_low=1)
    n_mean3 = float(np.mean(norms))
    c_low_val = float(c_low_0[0])
    return {
        "H3_Nmean": n_mean3,
        "H3_Clow0": c_low_val,
        "H3L1": float(n_mean3 + gamma * c_low_val),
    }


@torch.no_grad()
def verify_j5_algebra_fp32(
    pipe: Any,
    x_T: torch.Tensor,
    uncond_1: torch.Tensor,
    cond_1: torch.Tensor,
    prediction_type: str,
    guidance_scale: float = 7.5,
    num_steps: int = 50,
    n_check_steps: int = 5,
) -> Dict[str, float]:
    """Verify exact FP32 algebraic identity: x_5 == r_5 + h_5 along fixed path eps_u,j, eps_c,j."""
    device = pipe.unet.device
    sched = DDIMScheduler.from_config(pipe.scheduler.config)
    sched.set_timesteps(num_steps, device=device)

    x_fp32 = x_T.clone().float()
    r_fp32 = x_T.clone().float()
    h_fp32 = torch.zeros_like(x_fp32)
    x_sched = x_T.clone().float()
    emb_cat = torch.cat([uncond_1, cond_1], dim=0)

    max_step_err = 0.0
    for j in range(n_check_steps):
        t_tensor = sched.timesteps[j]
        t_int = int(t_tensor.item())
        a_t, a_prev, A_j, B_j, _ = get_ddim_step_coeffs(sched, t_int, num_steps)

        # Run UNet in native BF16 on current state, then verify FP32 DDIM algebra identically
        m_in_bf16 = sched.scale_model_input(x_sched.to(dtype=pipe.unet.dtype), t_tensor)
        raw_out = pipe.unet(torch.cat([m_in_bf16, m_in_bf16], dim=0), t_tensor, encoder_hidden_states=emb_cat).sample
        raw_uc, raw_c = raw_out.chunk(2, dim=0)

        eps_u = pred_to_eps_fp32(raw_uc, x_sched, a_t, prediction_type)
        eps_c = pred_to_eps_fp32(raw_c, x_sched, a_t, prediction_type)
        eps_cfg = eps_u + guidance_scale * (eps_c - eps_u)
        d_j = (B_j * guidance_scale) * (eps_c - eps_u)

        # Scheduler step in FP32
        noise_pred_fp32 = raw_uc.float() + guidance_scale * (raw_c.float() - raw_uc.float())
        x_sched_next = sched.step(noise_pred_fp32, t_tensor, x_sched, eta=0.0).prev_sample

        # Algebraic step in FP32
        x_fp32 = A_j * x_fp32 + B_j * eps_cfg
        r_fp32 = A_j * r_fp32 + B_j * eps_u
        h_fp32 = A_j * h_fp32 + d_j

        err_j = float((x_sched_next - x_fp32).abs().max().item())
        max_step_err = max(max_step_err, err_j)
        x_sched = x_sched_next

    decomp_abs_err = float((x_sched - (r_fp32 + h_fp32)).abs().max().item())
    decomp_rel_err = float((x_sched - (r_fp32 + h_fp32)).norm().item() / (x_sched.norm().item() + 1e-12))
    return {
        "max_single_step_abs_err": max_step_err,
        "x5_vs_r5_plus_h5_max_abs_err": decomp_abs_err,
        "x5_vs_r5_plus_h5_rel_err": decomp_rel_err,
        "passed": bool(decomp_rel_err <= 1e-5 or decomp_abs_err <= 1e-6),
    }


@torch.no_grad()
def extract_sscd_embeddings(
    images: Sequence[Image.Image],
    sscd_model: Any,
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    """Extract L2-normalized FP32 SSCD embeddings with fixed membench 288x288 transform."""
    tf = build_sscd_transform("membench")
    feats: List[np.ndarray] = []
    for i in range(0, len(images), batch_size):
        chunk = images[i : i + batch_size]
        x = torch.stack([tf(im.convert("RGB")) for im in chunk]).to(device=device, dtype=torch.float32)
        f = F.normalize(sscd_model(x).float(), dim=1, p=2)
        feats.append(f.detach().cpu().numpy())
    if not feats:
        return np.zeros((0, 512), dtype=np.float32)
    return np.concatenate(feats, axis=0)


@torch.no_grad()
def compute_clip_raw_cosine(
    images: Sequence[Image.Image],
    prompt: str,
    clip_model: Any,
    clip_proc: Any,
    device: torch.device,
) -> List[float]:
    """Compute raw CLIP image-text cosine similarity in [-1, 1] (NOT multiplied by 100)."""
    vals, _ = evaluate_clip_and_aesthetic(list(images), prompt, clip_model, clip_proc, None, device)
    return [float(v) for v in vals]
