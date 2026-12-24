"""Differentiable anisotropy-based memorization detection metric (Paper Eq. 14).

Provides:
  - Pure-tensor metric builders (`compute_timestep_probe_from_outputs` and
    `compute_anisotropy_metric_from_outputs`) shared identically by online UNet inference
    and offline F1 cache replay (CPU, zero model calls).
  - Optional detached raw UNet output capture (`return_unet_outputs=True`) immediately
    after `raw_out.chunk(2, dim=0)`, preserving original dtype and leaving gradients
    on `cond_embeds` intact for inference-time mitigation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .score import normalize_field, prediction_to_score


@dataclass
class TwoTimestepUNetOutputs:
    """Raw UNet outputs and actual scaled inputs at high- and low-noise timesteps (detached)."""

    uncond_high: torch.Tensor       # [n, C, H, W], original UNet dtype
    cond_high: torch.Tensor         # [n, C, H, W], original UNet dtype
    uncond_low: torch.Tensor        # [n, C, H, W], original UNet dtype
    cond_low: torch.Tensor          # [n, C, H, W], original UNet dtype
    x_T: torch.Tensor               # [n, C, H, W], original latent dtype
    model_input_high: torch.Tensor  # [n, C, H, W], actual input passed to UNet at t_high
    model_input_low: torch.Tensor   # [n, C, H, W], actual input passed to UNet at t_low


@dataclass
class TimestepProbeOutput:
    """Output of probing the UNet at a single timestep on pure noise x_T."""

    timestep: int
    per_sample_norm: torch.Tensor      # shape (n,)
    per_sample_cosine: torch.Tensor    # shape (n,)
    norm_score: torch.Tensor           # scalar mean over n
    cosine_score: torch.Tensor         # scalar mean over n
    raw_per_sample_norm: Optional[torch.Tensor] = None
    raw_per_sample_cosine: Optional[torch.Tensor] = None
    cosine_map: Optional[torch.Tensor] = None             # shape (n, H, W)
    s_uncond: Optional[torch.Tensor] = None               # shape (n, C, H, W)
    s_delta: Optional[torch.Tensor] = None                # shape (n, C, H, W)
    raw_uncond: Optional[torch.Tensor] = None             # detached [n, C, H, W] if return_unet_outputs
    raw_cond: Optional[torch.Tensor] = None               # detached [n, C, H, W] if return_unet_outputs
    model_input: Optional[torch.Tensor] = None            # detached [n, C, H, W] if return_unet_outputs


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
    raw_per_sample_norm: Optional[torch.Tensor] = None
    raw_per_sample_cosine: Optional[torch.Tensor] = None
    cosine_map: Optional[torch.Tensor] = None
    s_delta_high: Optional[torch.Tensor] = None
    s_delta_low: Optional[torch.Tensor] = None
    unet_outputs: Optional[TwoTimestepUNetOutputs] = None


def compute_cosine_alignment(
    s_uncond: torch.Tensor,
    s_cond: torch.Tensor,
    mode: str = "x,c|x",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute spatial cosine similarity map along channel dim (dim=1)."""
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


def compute_timestep_probe_from_outputs(
    raw_uc: torch.Tensor,
    raw_c: torch.Tensor,
    model_input: torch.Tensor,
    alpha_bar: torch.Tensor | float,
    timestep: int,
    prediction_type: str = "epsilon",
    mode: str = "x,c|x",
    normalization: str = "none",
    score_mode: str = "exact",
    upstream_sd_ver: Optional[int] = None,
    return_maps: bool = False,
    return_raw_pred: bool = False,
    return_unet_outputs: bool = False,
    eps: float = 1e-8,
) -> TimestepProbeOutput:
    """Pure-tensor computation of single-timestep norm/cosine from raw UNet outputs.

    Shared identically by online detection/mitigation and offline F1 CPU replay.
    """
    n = raw_uc.shape[0]
    raw_uc_n = normalize_field(raw_uc.float(), normalization)
    raw_c_n = normalize_field(raw_c.float(), normalization)

    if score_mode == "exact":
        s_uc = prediction_to_score(raw_uc, model_input, alpha_bar, prediction_type)
        s_c = prediction_to_score(raw_c, model_input, alpha_bar, prediction_type)
        s_uc_n = normalize_field(s_uc, normalization)
        s_c_n = normalize_field(s_c, normalization)
        s_delta = s_c_n - s_uc_n
        cos_a, cos_b = s_uc_n, s_c_n
    elif score_mode == "raw_pred":
        s_uc_n = raw_uc_n
        s_c_n = raw_c_n
        s_delta = s_c_n - s_uc_n
        cos_a, cos_b = raw_uc_n, raw_c_n
    elif score_mode == "upstream_pipe":
        is_sd1_branch = (upstream_sd_ver == 1) if upstream_sd_ver is not None else (prediction_type == "epsilon")
        if is_sd1_branch:
            s_uc_n = raw_uc_n
            s_c_n = raw_c_n
            s_delta = s_c_n - s_uc_n
        else:
            alpha = torch.as_tensor(alpha_bar, device=raw_uc.device, dtype=torch.float32)
            sqrt_a = torch.sqrt(alpha.clamp(min=1e-12))
            one_minus_a = (1.0 - alpha).clamp(min=1e-12)
            s_uc_n = (sqrt_a * raw_uc.float() - model_input.float()) / one_minus_a
            s_c_n = (sqrt_a * raw_c.float() - model_input.float()) / one_minus_a
            s_uc_n = normalize_field(s_uc_n, normalization)
            s_c_n = normalize_field(s_c_n, normalization)
            s_delta = s_c_n - s_uc_n
        cos_a, cos_b = raw_uc_n, raw_c_n
    else:
        raise ValueError(
            f"Unsupported score_mode: {score_mode!r}. Expected 'exact', 'raw_pred', or 'upstream_pipe'."
        )

    per_sample_norm = torch.norm(s_delta.reshape(n, -1), p=2, dim=1)
    cos_map = compute_cosine_alignment(cos_a, cos_b, mode=mode, eps=eps)  # (n, H, W)
    per_sample_cosine = cos_map.mean(dim=(1, 2))

    raw_ps_norm = None
    raw_ps_cos = None
    if return_raw_pred:
        raw_ps_norm = torch.norm((raw_c_n - raw_uc_n).reshape(n, -1), p=2, dim=1)
        raw_ps_cos = compute_cosine_alignment(raw_uc_n, raw_c_n, mode=mode, eps=eps).mean(dim=(1, 2))

    return TimestepProbeOutput(
        timestep=int(timestep),
        per_sample_norm=per_sample_norm,
        per_sample_cosine=per_sample_cosine,
        norm_score=per_sample_norm.mean(),
        cosine_score=per_sample_cosine.mean(),
        raw_per_sample_norm=raw_ps_norm,
        raw_per_sample_cosine=raw_ps_cos,
        cosine_map=cos_map if return_maps else None,
        s_uncond=s_uc_n if return_maps else None,
        s_delta=s_delta if return_maps else None,
        raw_uncond=raw_uc.detach() if return_unet_outputs else None,
        raw_cond=raw_c.detach() if return_unet_outputs else None,
        model_input=model_input.detach() if return_unet_outputs else None,
    )


def compute_anisotropy_metric_from_outputs(
    uncond_high: torch.Tensor,
    cond_high: torch.Tensor,
    model_input_high: torch.Tensor,
    alpha_bar_high: torch.Tensor | float,
    t_high: int,
    uncond_low: torch.Tensor,
    cond_low: torch.Tensor,
    model_input_low: torch.Tensor,
    alpha_bar_low: torch.Tensor | float,
    t_low: int,
    prediction_type: str = "epsilon",
    gamma_1: float = 2.0,
    gamma_2: float = 1.0,
    mode: str = "x,c|x",
    normalization: str = "none",
    score_mode: str = "exact",
    upstream_sd_ver: Optional[int] = None,
    return_cosine_map: bool = False,
    return_guidance_vectors: bool = False,
    return_raw_pred: bool = False,
    eps: float = 1e-8,
) -> AnisotropyMetricOutput:
    """Pure-tensor Eq. (14) metric computation from cached/captured raw UNet outputs."""
    high_probe = compute_timestep_probe_from_outputs(
        raw_uc=uncond_high,
        raw_c=cond_high,
        model_input=model_input_high,
        alpha_bar=alpha_bar_high,
        timestep=t_high,
        prediction_type=prediction_type,
        mode=mode,
        normalization=normalization,
        score_mode=score_mode,
        upstream_sd_ver=upstream_sd_ver,
        return_maps=return_guidance_vectors,
        return_raw_pred=return_raw_pred,
        eps=eps,
    )
    low_probe = compute_timestep_probe_from_outputs(
        raw_uc=uncond_low,
        raw_c=cond_low,
        model_input=model_input_low,
        alpha_bar=alpha_bar_low,
        timestep=t_low,
        prediction_type=prediction_type,
        mode=mode,
        normalization=normalization,
        score_mode=score_mode,
        upstream_sd_ver=upstream_sd_ver,
        return_maps=(return_cosine_map or return_guidance_vectors),
        return_raw_pred=return_raw_pred,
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
        raw_per_sample_norm=high_probe.raw_per_sample_norm,
        raw_per_sample_cosine=low_probe.raw_per_sample_cosine,
        cosine_map=low_probe.cosine_map if return_cosine_map else None,
        s_delta_high=high_probe.s_delta if return_guidance_vectors else None,
        s_delta_low=low_probe.s_delta if return_guidance_vectors else None,
    )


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
    upstream_sd_ver: Optional[int] = None,
    return_maps: bool = False,
    return_raw_pred: bool = False,
    return_unet_outputs: bool = False,
    eps: float = 1e-8,
) -> TimestepProbeOutput:
    """Probe the UNet at ONE timestep with a single batched (uncond, cond) forward pass."""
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
    # Capture directly after chunk(2, dim=0), before any normalization/score/CFG/pooling
    raw_uc, raw_c = raw_out.chunk(2, dim=0)
    alpha_bar = _get_alpha_bar(scheduler, timestep)
    t_int = int(timestep.item()) if isinstance(timestep, torch.Tensor) else int(timestep)

    return compute_timestep_probe_from_outputs(
        raw_uc=raw_uc,
        raw_c=raw_c,
        model_input=lat_scaled[:n],
        alpha_bar=alpha_bar,
        timestep=t_int,
        prediction_type=prediction_type,
        mode=mode,
        normalization=normalization,
        score_mode=score_mode,
        upstream_sd_ver=upstream_sd_ver,
        return_maps=return_maps,
        return_raw_pred=return_raw_pred,
        return_unet_outputs=return_unet_outputs,
        eps=eps,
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
    upstream_sd_ver: Optional[int] = None,
    return_cosine_map: bool = False,
    return_raw_pred: bool = False,
    return_unet_outputs: bool = False,
    eps: float = 1e-8,
) -> AnisotropyMetricOutput:
    """Compute Eq. (14) metric M(x_T, c) in two batched UNet forward passes."""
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
        upstream_sd_ver=upstream_sd_ver,
        return_maps=False,
        return_raw_pred=return_raw_pred,
        return_unet_outputs=return_unet_outputs,
        eps=eps,
    )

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
        upstream_sd_ver=upstream_sd_ver,
        return_maps=return_cosine_map,
        return_raw_pred=return_raw_pred,
        return_unet_outputs=return_unet_outputs,
        eps=eps,
    )

    combined = gamma_1 * low_probe.cosine_score + gamma_2 * high_probe.norm_score
    unet_outputs = None
    if return_unet_outputs:
        unet_outputs = TwoTimestepUNetOutputs(
            uncond_high=high_probe.raw_uncond,
            cond_high=high_probe.raw_cond,
            uncond_low=low_probe.raw_uncond,
            cond_low=low_probe.raw_cond,
            x_T=latents.detach(),
            model_input_high=high_probe.model_input,
            model_input_low=low_probe.model_input,
        )

    return AnisotropyMetricOutput(
        norm_score=high_probe.norm_score,
        cosine_score=low_probe.cosine_score,
        combined_score=combined,
        per_sample_norm=high_probe.per_sample_norm,
        per_sample_cosine=low_probe.per_sample_cosine,
        t_high=high_probe.timestep,
        t_low=low_probe.timestep,
        raw_per_sample_norm=high_probe.raw_per_sample_norm,
        raw_per_sample_cosine=low_probe.raw_per_sample_cosine,
        cosine_map=low_probe.cosine_map,
        unet_outputs=unet_outputs,
    )
