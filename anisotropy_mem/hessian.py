"""Hessian eigenvalue variance estimation via JVP + Arnoldi iteration (Paper Figure 1).

Paper Section 4.1:
  The Hessian H(x_t, c) := grad^2_{x_t} log p_t(x_t | c) = J_{x_t} s_tilde(x_t, t, c)
  characterizes the curvature of the conditional log-probability landscape:
    - Isotropic regime (high noise, t ≈ T): H ≈ -lambda * I => small eigenvalue variance.
    - Anisotropic regime (low noise, t ≈ 0): H has unequal eigenvalues => large variance.

We estimate top-k Ritz eigenvalues of H(x_t, c) via Krylov-subspace Arnoldi iteration
using forward-mode Jacobian-vector products (`torch.func.jvp`) with math SDPA enabled.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Tuple

import numpy as np
import torch
from torch.func import jvp

from .score import prediction_to_score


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
) -> np.ndarray:
    """Estimate top Ritz eigenvalues of a linear operator via Arnoldi iteration."""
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
        # Modified Gram-Schmidt orthogonalization (with re-orthogonalization for stability)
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
    return np.real(eigvals)


@torch.no_grad()
def estimate_hessian_eigenvalue_variance(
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
) -> Tuple[float, np.ndarray]:
    """Compute Ritz eigenvalues and variance of H(x_t, c) = J_{x_t} s_tilde(x_t, t, c)."""
    assert latents.shape[0] == 1, "Hessian JVP probe expects batch size 1."
    device = latents.device
    orig_dtype = unet.dtype
    switched_dtype = orig_dtype != torch.float32
    if switched_dtype:
        unet.to(dtype=torch.float32)

    try:
        prompt_embeds = torch.cat([uncond_embeds[:1], cond_embeds[:1]], dim=0).float()
        alpha_bar = scheduler.alphas_cumprod[int(timestep.item())]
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
            eigvals = arnoldi_hessian_eigenvalues(
                jvp_op,
                dim=latents.numel(),
                num_iters=arnoldi_iters,
                device=device,
                seed=seed,
            )
    finally:
        if switched_dtype:
            unet.to(dtype=orig_dtype)
    return float(np.var(eigvals)), eigvals
