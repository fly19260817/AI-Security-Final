"""Krylov-subspace (Arnoldi + JVP) Ritz eigenvalue diagnostics for Paper Figure 1.

Fixes Audit P1-06:
  - Explicitly distinguishes Krylov Ritz approximations (k << latent_dim) from the full
    Hessian spectrum.
  - Preserves complex Ritz eigenvalues and reports `max_abs_imag` and `imag_to_real_ratio`
    to diagnose non-symmetry / numerical drift.
  - Reports scale-normalized anisotropy metrics (`normalized_eigval_variance` and `eigval_cv`)
    alongside raw variance and `score_scale_factor = 1 / sqrt(1 - alpha_bar_t)`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Callable, Tuple

import numpy as np
import torch
from torch.func import jvp

from .score import prediction_to_score


@dataclass(frozen=True)
class HessianRitzSummary:
    """Ritz eigenvalue spectrum statistics from k-step Arnoldi iteration."""

    timestep: int
    latent_dim: int
    arnoldi_iters: int
    score_scale_factor: float       # 1 / sqrt(1 - alpha_bar_t)
    eigval_variance: float          # Var(Re(lambda_k)), scale-sensitive
    normalized_eigval_variance: float  # Var(Re(lambda_k)) / mean(|Re(lambda_k)|)^2
    eigval_cv: float                # std(Re(lambda_k)) / |mean(Re(lambda_k))|
    eigval_min: float
    eigval_max: float
    eigval_mean: float
    max_abs_imag: float
    imag_to_real_ratio: float

    def to_dict(self) -> dict:
        return asdict(self)


@contextmanager
def jvp_sdpa_context(device: torch.device):
    """Enable PyTorch math SDPA backend required for forward-mode JVP through attention."""
    if device.type != "cuda":
        yield
        return
    prev_flash = torch.backends.cuda.flash_sdp_enabled()
    prev_mem = torch.backends.cuda.mem_efficient_sdp_enabled()
    prev_math = torch.backends.cuda.math_sdp_enabled()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    try:
        yield
    finally:
        torch.backends.cuda.enable_flash_sdp(prev_flash)
        torch.backends.cuda.enable_mem_efficient_sdp(prev_mem)
        torch.backends.cuda.enable_math_sdp(prev_math)


def arnoldi_hessian_eigenvalues(
    jvp_fn: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    num_iters: int = 20,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
    eps: float = 1e-12,
    return_complex: bool = False,
) -> np.ndarray:
    """Estimate k Ritz eigenvalues of a linear operator via re-orthogonalized Arnoldi iteration."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    b = torch.randn(dim, device=device, dtype=torch.float32, generator=gen)
    b = b / b.norm(p=2).clamp(min=eps)

    H = torch.zeros((num_iters + 1, num_iters), dtype=torch.float64, device=device)
    Q = torch.zeros((dim, num_iters + 1), dtype=torch.float32, device=device)
    Q[:, 0] = b

    actual_k = num_iters
    for k in range(num_iters):
        v = jvp_fn(Q[:, k]).reshape(-1).float()
        for _ in range(2):
            for j in range(k + 1):
                proj = torch.dot(Q[:, j], v)
                H[j, k] += proj.double()
                v = v - proj * Q[:, j]
        norm_v = v.norm(p=2)
        H[k + 1, k] = norm_v.double()
        if norm_v.item() <= eps:
            actual_k = k + 1
            break
        Q[:, k + 1] = v / norm_v

    H_small = H[:actual_k, :actual_k].cpu().numpy()
    eigvals = np.linalg.eigvals(H_small)
    return eigvals if return_complex else np.real(eigvals)


@torch.no_grad()
def estimate_hessian_ritz_summary(
    unet,
    scheduler,
    latents: torch.Tensor,
    uncond_embeds: torch.Tensor,
    cond_embeds: torch.Tensor,
    timestep: torch.Tensor,
    guidance_scale: float = 7.5,
    prediction_type: str = "epsilon",
    arnoldi_iters: int = 16,
    seed: int = 42,
) -> Tuple[HessianRitzSummary, np.ndarray]:
    """Compute Ritz eigenvalue summary (raw + scale-normalized + imaginary diagnostics)."""
    assert latents.shape[0] == 1, "Hessian JVP probe expects batch size 1."
    device = latents.device
    orig_dtype = unet.dtype
    switched_dtype = orig_dtype != torch.float32
    if switched_dtype:
        unet.to(dtype=torch.float32)

    t_int = int(timestep.item())
    alpha_bar = scheduler.alphas_cumprod[t_int]
    score_scale = float(1.0 / max((1.0 - float(alpha_bar)) ** 0.5, 1e-12))

    try:
        prompt_embeds = torch.cat([uncond_embeds[:1], cond_embeds[:1]], dim=0).float()
        shape = latents.shape

        def guided_score_fn(x: torch.Tensor) -> torch.Tensor:
            pair = torch.cat([x, x], dim=0)
            scaled = scheduler.scale_model_input(pair, timestep)
            out = unet(scaled, timestep, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
            uc_out, c_out = out.chunk(2, dim=0)
            s_uc = prediction_to_score(uc_out, scaled[:1], alpha_bar, prediction_type)
            s_c = prediction_to_score(c_out, scaled[1:], alpha_bar, prediction_type)
            return s_uc + guidance_scale * (s_c - s_uc)

        x_base = latents.float()

        def jvp_op(vec_flat: torch.Tensor) -> torch.Tensor:
            vec = vec_flat.view(shape).float()
            _, jvp_out = jvp(guided_score_fn, (x_base,), (vec,))
            return jvp_out

        with jvp_sdpa_context(device):
            eigvals_c = arnoldi_hessian_eigenvalues(
                jvp_op,
                dim=latents.numel(),
                num_iters=arnoldi_iters,
                device=device,
                seed=seed,
                return_complex=True,
            )
    finally:
        if switched_dtype:
            unet.to(dtype=orig_dtype)

    re = np.real(eigvals_c)
    im = np.imag(eigvals_c)
    raw_var = float(np.var(re))
    mean_abs = float(np.mean(np.abs(re)))
    abs_mean = abs(float(np.mean(re)))
    norm_var = float(raw_var / (mean_abs ** 2 + 1e-12))
    cv = float(np.sqrt(raw_var) / (abs_mean + 1e-12))
    max_imag = float(np.max(np.abs(im)))
    max_real = float(np.max(np.abs(re)))

    summary = HessianRitzSummary(
        timestep=t_int,
        latent_dim=int(latents.numel()),
        arnoldi_iters=int(arnoldi_iters),
        score_scale_factor=score_scale,
        eigval_variance=raw_var,
        normalized_eigval_variance=norm_var,
        eigval_cv=cv,
        eigval_min=float(re.min()),
        eigval_max=float(re.max()),
        eigval_mean=float(re.mean()),
        max_abs_imag=max_imag,
        imag_to_real_ratio=float(max_imag / (max_real + 1e-12)),
    )
    return summary, eigvals_c


def estimate_hessian_eigenvalue_variance(*args, **kwargs) -> Tuple[float, np.ndarray]:
    """Backwards-compatible wrapper returning (raw_variance, real_eigenvalues)."""
    summary, eigvals_c = estimate_hessian_ritz_summary(*args, **kwargs)
    return summary.eigval_variance, np.real(eigvals_c)
