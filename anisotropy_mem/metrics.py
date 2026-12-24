"""Differentiable anisotropy-based memorization detection metric (Paper Eq. 14).

Eq. (14):
    M(x_T, c) = gamma_1 * cos(s_delta(x_T, t_low, c), s_uncond(x_T, t_low))
              + gamma_2 * ||s_delta(x_T, t_high, c)||_2

Score modes (explicitly separated to avoid conflating paper spec, upstream code, and ablations):
  - 'exact' (default):
      Exact score conversion for BOTH norm and cosine:
        epsilon      -> s = -eps / sqrt(1 - alpha_bar)
        v_prediction -> s = -(sqrt(alpha_bar) / sqrt(1 - alpha_bar)) * v - x_t
  - 'raw_pred':
      Raw UNet predictions (eps or v) used consistently for BOTH norm and cosine.
  - 'upstream_pipe':
      Faithfully reproduces upstream memorization-anisotropy/local_model/pipe.py (commit fdb375d):
        * sd_ver == 1 (epsilon): unscaled ||eps_c - eps_uc|| for norm; raw eps for cosine.
        * sd_ver != 1 (v_prediction / RV5.1): (sqrt(alpha_bar) * (out_c - out_uc)) / (1 - alpha_bar)
          for norm; raw UNet outputs for cosine.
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
    raw_per_sample_norm: Optional[torch.Tensor] = None    # shape (n,), raw UNet diff norm
    raw_per_sample_cosine: Optional[torch.Tensor] = None  # shape (n,), raw UNet cosine
    cosine_map: Optional[torch.Tensor] = None             # shape (n, H, W)
    s_uncond: Optional[torch.Tensor] = None               # shape (n, C, H, W)
    s_delta: Optional[torch.Tensor] = None                # shape (n, C, H, W)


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
    upstream_sd_ver: Optional[int] = None,
    return_maps: bool = False,
    return_raw_pred: bool = False,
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
    raw_uc, raw_c = raw_out.chunk(2, dim=0)
    raw_uc_n = normalize_field(raw_uc.float(), normalization)
    raw_c_n = normalize_field(raw_c.float(), normalization)

    alpha_bar = _get_alpha_bar(scheduler, timestep)

    if score_mode == "exact":
        s_uc = prediction_to_score(raw_uc, lat_scaled[:n], alpha_bar, prediction_type)
        s_c = prediction_to_score(raw_c, lat_scaled[n:], alpha_bar, prediction_type)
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
        # Matches memorization-anisotropy/local_model/pipe.py (commit fdb375d)
        is_sd1_branch = (upstream_sd_ver == 1) if upstream_sd_ver is not None else (prediction_type == "epsilon")
        if is_sd1_branch:
            s_uc_n = raw_uc_n
            s_c_n = raw_c_n
            s_delta = s_c_n - s_uc_n
        else:
            alpha = torch.as_tensor(alpha_bar, device=raw_uc.device, dtype=torch.float32)
            sqrt_a = torch.sqrt(alpha.clamp(min=1e-12))
            one_minus_a = (1.0 - alpha).clamp(min=1e-12)
            s_uc_n = (sqrt_a * raw_uc.float() - lat_scaled[:n].float()) / one_minus_a
            s_c_n = (sqrt_a * raw_c.float() - lat_scaled[n:].float()) / one_minus_a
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
        timestep=int(timestep.item()) if isinstance(timestep, torch.Tensor) else int(timestep),
        per_sample_norm=per_sample_norm,
        per_sample_cosine=per_sample_cosine,
        norm_score=per_sample_norm.mean(),
        cosine_score=per_sample_cosine.mean(),
        raw_per_sample_norm=raw_ps_norm,
        raw_per_sample_cosine=raw_ps_cos,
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
    upstream_sd_ver: Optional[int] = None,
    return_cosine_map: bool = False,
    return_raw_pred: bool = False,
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
        cosine_map=low_probe.cosine_map,
    )
