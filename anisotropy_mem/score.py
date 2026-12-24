"""Exact score-function conversion and normalization utilities.

Forward diffusion process (Eq. 1):
    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps,  eps ~ N(0, I).

Score function definition:
    s_theta(x_t, t) := grad_{x_t} log p_t(x_t) = -eps_theta(x_t, t) / sqrt(1 - alpha_bar_t).

Parameterizations:
1. epsilon-prediction (SD v1.4, SD v1.5, Realistic Vision v5.1):
    eps_theta = model_output
    s_theta   = -model_output / sqrt(1 - alpha_bar_t)
    s_c - s_u = -(eps_c - eps_u) / sqrt(1 - alpha_bar_t)

2. v-prediction (SD v2.0, Salimans & Ho 2022):
    v = sqrt(alpha_bar_t) * eps - sqrt(1 - alpha_bar_t) * x_0
    => eps_theta = sqrt(alpha_bar_t) * v_theta + sqrt(1 - alpha_bar_t) * x_t
    => s_theta   = -(sqrt(alpha_bar_t) / sqrt(1 - alpha_bar_t)) * v_theta - x_t
    => s_c - s_u = -(sqrt(alpha_bar_t) / sqrt(1 - alpha_bar_t)) * (v_c - v_u)
"""

from __future__ import annotations

import torch


def _alpha_scalars(
    alpha_bar_t: torch.Tensor | float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    alpha = torch.as_tensor(alpha_bar_t, device=device, dtype=dtype)
    sqrt_alpha = torch.sqrt(alpha.clamp(min=1e-12))
    sqrt_one_minus_alpha = torch.sqrt((1.0 - alpha).clamp(min=1e-12))
    return sqrt_alpha, sqrt_one_minus_alpha


def prediction_to_score(
    model_output: torch.Tensor,
    latents: torch.Tensor,
    alpha_bar_t: torch.Tensor | float,
    prediction_type: str = "epsilon",
) -> torch.Tensor:
    """Convert raw UNet output to exact score estimate s_theta(x_t, t) in float32."""
    out = model_output.float()
    xt = latents.float()
    sqrt_alpha, sqrt_one_minus_alpha = _alpha_scalars(alpha_bar_t, out.device, out.dtype)

    if prediction_type == "epsilon":
        return -out / sqrt_one_minus_alpha
    if prediction_type == "v_prediction":
        return -(sqrt_alpha / sqrt_one_minus_alpha) * out - xt
    if prediction_type == "sample":
        # x_0 prediction: eps = (x_t - sqrt(alpha_bar) * x_0) / sqrt(1 - alpha_bar)
        return (sqrt_alpha * out - xt) / (sqrt_one_minus_alpha ** 2)
    raise ValueError(f"Unsupported prediction_type: {prediction_type!r}")


def prediction_to_score_diff(
    uncond_output: torch.Tensor,
    cond_output: torch.Tensor,
    alpha_bar_t: torch.Tensor | float,
    prediction_type: str = "epsilon",
) -> torch.Tensor:
    """Compute exact score difference s_delta = s_theta(x_t, t, c) - s_theta(x_t, t, empty).

    Note that the additive x_t term cancels out identically in the difference.
    """
    diff = (cond_output - uncond_output).float()
    sqrt_alpha, sqrt_one_minus_alpha = _alpha_scalars(alpha_bar_t, diff.device, diff.dtype)

    if prediction_type == "epsilon":
        return -diff / sqrt_one_minus_alpha
    if prediction_type == "v_prediction":
        return -(sqrt_alpha / sqrt_one_minus_alpha) * diff
    if prediction_type == "sample":
        return (sqrt_alpha / (sqrt_one_minus_alpha ** 2)) * diff
    raise ValueError(f"Unsupported prediction_type: {prediction_type!r}")


def normalize_field(
    x: torch.Tensor,
    normalization: str = "none",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply Table 4 ablation normalizations to a 4D score/prediction field (B, C, H, W).

    Supported modes (case-insensitive):
      - 'none':       identity
      - 'l1':         per-sample global L1 normalization over (C, H, W)
      - 'l2':         per-sample global L2 normalization over (C, H, W)
      - 'spatial_l2': per-channel spatial L2 normalization over (H, W)
    """
    mode = (normalization or "none").lower()
    if mode == "none":
        return x
    xf = x.float()
    if mode == "l1":
        denom = xf.flatten(1).abs().sum(dim=1).view(-1, 1, 1, 1) + eps
        return xf / denom
    if mode == "l2":
        denom = xf.flatten(1).norm(p=2, dim=1).view(-1, 1, 1, 1) + eps
        return xf / denom
    if mode in ("spatial_l2", "spatial-l2"):
        denom = xf.norm(p=2, dim=(2, 3), keepdim=True) + eps
        return xf / denom
    raise ValueError(
        f"Unsupported normalization {normalization!r}. Expected one of: none, l1, l2, spatial_l2."
    )
