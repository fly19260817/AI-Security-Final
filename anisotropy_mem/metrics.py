"""Differentiable anisotropy-based memorization detection metric (Paper Eq. 14).

Eq. (14):
    M(x_T, c) = gamma_1 * cos(s_delta(x_T, t_low, c), s_uncond(x_T, t_low))
              + gamma_2 * ||s_delta(x_T, t_high, c)||_2

where:
    s_uncond(x_T, t) = s_theta(x_T, t, empty)
    s_cond(x_T, t, c) = s_theta(x_T, t, c)
    s_delta(x_T, t, c) = s_cond(x_T, t, c) - s_uncond(x_T, t)

Computed directly on pure Gaussian noise x_T ~ N(0, I) in two batched UNet forward
passes (one at t_high ≈ T, one at t_low ≈ 0) without any iterative denoising.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .score import normalize_field, prediction_to_score


@dataclass
class TimestepProbeOutput:
    """Output of probing the UNet at a single timestep on pure noise x_T."""

    timestep: int
    per_sample_norm: torch.Tensor      # shape (n,)
    per_sample_cosine: torch.Tensor    # shape (n,)
    norm_score: torch.Tensor           # scalar mean over n
    cosine_score: torch.Tensor         # scalar mean over n
    cosine_map: Optional[torch.Tensor] = None  # shape (n, H, W)
    s_uncond: Optional[torch.Tensor] = None    # shape (n, C, H, W)
    s_delta: Optional[torch.Tensor] = None     # shape (n, C, H, W)


@dataclass
class AnisotropyMetricOutput:
    """Output of Eq. (14) combined detection metric M(x_T, c)."""

    norm_score: torch.Tensor           # ||s_delta(x_T, t_high, c)||_2 averaged over n
    cosine_score: torch.Tensor         # cos(s_delta, s_uncond) at t_low averaged over n
    combined_score: torch.Tensor       # gamma_1 * cosine_score + gamma_2 * norm_score
    per_sample_norm: torch.Tensor      # shape (n,)
    per_sample_cosine: torch.Tensor    # shape (n,)
    t_high: int
    t_low: int
    cosine_map: Optional[torch.Tensor] = None  # shape (n, H, W) if requested


def compute_cosine_alignment(
    s_uncond: torch.Tensor,
    s_cond: torch.Tensor,
    mode: str = "x,c|x",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute spatial cosine similarity map along the channel dimension (dim=1).

    Formulations from Paper Appendix A.2.1 (Table 2):
      - 'x,c|x'   (main Eq. 14): cos(grad log p_t(x_t),   grad log p_t(c|x_t)) = cos(s_u, s_c - s_u)
      - 'x,x|c'   (ablation):    cos(grad log p_t(x_t),   grad log p_t(x_t|c)) = cos(s_u, s_c)
      - 'x|c,c|x' (ablation):    cos(grad log p_t(x_t|c), grad log p_t(c|x_t)) = cos(s_c, s_c - s_u)
    """
    if mode == "x,c|x":
        a, b = s_uncond, (s_cond - s_uncond)
    elif mode == "x,x|c":
        a, b = s_uncond, s_cond
    elif mode == "x|c,c|x":
        a, b = s_cond, (s_cond - s_uncond)
    else:
        raise ValueError(f"Unsupported alignment mode {mode!r}. Expected 'x,c|x', 'x,x|c', or 'x|c,c|x'.")
    return F.cosine_similarity(a.float(), b.float(), dim=1, eps=eps)


def _get_alpha_bar(scheduler, timestep: torch.Tensor | int) -> torch.Tensor:
    t_idx = int(timestep.item()) if isinstance(timestep, torch.Tensor) else int(timestep)
    return scheduler.alphas_cumprod[t_idx]


def probe_single_timestep(
    unet,
    scheduler,
    latents: torch.Tensor,
    uncond_embeds: torch.Tensor,
    cond_embeds: torch.Tensor,
    timestep: torch.Tensor,
    prediction_type: str = "epsilon",
    mode: str = "x,c|x",
    normalization: str = "none",
    score_mode: str = "exact",
    return_maps: bool = False,
    eps: float = 1e-8,
) -> TimestepProbeOutput:
    """Probe the UNet at ONE timestep with a single batched (uncond, cond) forward pass.

    Useful both as a building block for Eq. (14) and for single-timestep analysis
    (Figure 2 KDE/KL, Figure 3 cosine heatmaps, multi-timestep sweeps) without
    running redundant forward passes.

    Args:
        score_mode:
            - 'exact' (default): convert UNet output via exact score formula
              (epsilon -> -eps/sqrt(1-a), v_prediction -> -(sqrt(a)/sqrt(1-a))*v - x_t).
            - 'raw_pred': use raw UNet outputs directly for cosine similarity and
              exact score scaling for norm (matches official repo pipe.py cosine behavior).
    """
    n = latents.shape[0]
    prompt_embeds = torch.cat([uncond_embeds, cond_embeds], dim=0)
    latent_pair = torch.cat([latents, latents], dim=0)
    lat_scaled = scheduler.scale_model_input(latent_pair, timestep)

    raw_out = unet(
        lat_scaled,
        timestep,
        encoder_hidden_states=prompt_embeds,
        return_dict=False,
    )[0]
    raw_uc, raw_c = raw_out.chunk(2, dim=0)
    alpha_bar = _get_alpha_bar(scheduler, timestep)

    s_uc = prediction_to_score(raw_uc, lat_scaled[:n], alpha_bar, prediction_type)
    s_c = prediction_to_score(raw_c, lat_scaled[n:], alpha_bar, prediction_type)

    s_uc_n = normalize_field(s_uc, normalization)
    s_c_n = normalize_field(s_c, normalization)
    s_delta = s_c_n - s_uc_n
    per_sample_norm = torch.norm(s_delta.reshape(n, -1), p=2, dim=1)

    if score_mode == "exact":
        cos_a, cos_b = s_uc_n, s_c_n
    elif score_mode == "raw_pred":
        cos_a = normalize_field(raw_uc.float(), normalization)
        cos_b = normalize_field(raw_c.float(), normalization)
    else:
        raise ValueError(f"Unsupported score_mode: {score_mode!r}. Expected 'exact' or 'raw_pred'.")

    cos_map = compute_cosine_alignment(cos_a, cos_b, mode=mode, eps=eps)  # (n, H, W)
    per_sample_cosine = cos_map.mean(dim=(1, 2))

    return TimestepProbeOutput(
        timestep=int(timestep.item()) if isinstance(timestep, torch.Tensor) else int(timestep),
        per_sample_norm=per_sample_norm,
        per_sample_cosine=per_sample_cosine,
        norm_score=per_sample_norm.mean(),
        cosine_score=per_sample_cosine.mean(),
        cosine_map=cos_map if return_maps else None,
        s_uncond=s_uc_n if return_maps else None,
        s_delta=s_delta if return_maps else None,
    )


def compute_anisotropy_metric(
    unet,
    scheduler,
    latents: torch.Tensor,
    uncond_embeds: torch.Tensor,
    cond_embeds: torch.Tensor,
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    prediction_type: str = "epsilon",
    gamma_1: float = 2.0,
    gamma_2: float = 1.0,
    mode: str = "x,c|x",
    normalization: str = "none",
    score_mode: str = "exact",
    return_cosine_map: bool = False,
    eps: float = 1e-8,
) -> AnisotropyMetricOutput:
    """Compute Eq. (14) metric M(x_T, c) in two batched UNet forward passes.

    Fully differentiable w.r.t. `cond_embeds` (and `latents`) when called with gradients
    enabled, so the exact same function drives both detection and Eq. (15) mitigation.
    """
    # 1. Isotropic high-noise probe (t_high ≈ T) -> score-difference norm
    high_probe = probe_single_timestep(
        unet=unet,
        scheduler=scheduler,
        latents=latents,
        uncond_embeds=uncond_embeds,
        cond_embeds=cond_embeds,
        timestep=t_high,
        prediction_type=prediction_type,
        mode=mode,
        normalization=normalization,
        score_mode=score_mode,
        return_maps=False,
        eps=eps,
    )

    # 2. Anisotropic low-noise probe (t_low ≈ 0) on the SAME pure noise x_T -> angular alignment
    low_probe = probe_single_timestep(
        unet=unet,
        scheduler=scheduler,
        latents=latents,
        uncond_embeds=uncond_embeds,
        cond_embeds=cond_embeds,
        timestep=t_low,
        prediction_type=prediction_type,
        mode=mode,
        normalization=normalization,
        score_mode=score_mode,
        return_maps=return_cosine_map,
        eps=eps,
    )

    combined = gamma_1 * low_probe.cosine_score + gamma_2 * high_probe.norm_score

    return AnisotropyMetricOutput(
        norm_score=high_probe.norm_score,
        cosine_score=low_probe.cosine_score,
        combined_score=combined,
        per_sample_norm=high_probe.per_sample_norm,
        per_sample_cosine=low_probe.per_sample_cosine,
        t_high=high_probe.timestep,
        t_low=low_probe.timestep,
        cosine_map=low_probe.cosine_map,
    )
