"""Inference-time memorization mitigation via Eq. (15) prompt embedding optimization.

Paper Section 4.3 & Appendix A.3.3 (Table 6):
    L(x_T, c) = M(x_T, c)
    c* = argmin_c L(x_T, c)

Follows Wen et al. (2024) / MemBench (Hong et al., 2025) standardized prompt augmentation:
  - Optimizes a SINGLE shared prompt embedding c of shape (1, seq_len, dim) even when
    generating n > 1 images per prompt (repeated across the batch of n noise latents).
  - Keeps trainable parameters in float32 for numerical stability with bfloat16/float16 UNet.
  - Uses AdamW and freezes the BOS token (index 0: grad[:, 0, :] = 0), matching
    YuxinWenRick/diffusion_memorization and chunsanHong/MemBench_code.
  - Stops early once loss <= target_loss (or after max_iters steps).
  - Optional research extension hook: `l2_reg` adds lambda * ||c - c_0||_2^2 (over non-BOS tokens)
    to directly control the SSCD vs CLIP/Aesthetic Pareto trade-off.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import torch
from diffusers import StableDiffusionPipeline

from .metrics import compute_anisotropy_metric


@dataclass
class MitigationResult:
    """Result and optimization trajectory for one mitigated prompt."""

    optimized_cond_embeds: torch.Tensor  # shape (n, seq_len, dim), dtype = unet.dtype
    steps_run: int
    init_loss: float
    final_loss: float
    init_norm: float
    final_norm: float
    init_cosine: float
    final_cosine: float
    embed_l2_shift: float
    opt_time_sec: float
    loss_history: List[float] = field(default_factory=list)
    norm_history: List[float] = field(default_factory=list)
    cosine_history: List[float] = field(default_factory=list)

    def to_metadata_dict(self) -> dict:
        return {
            "steps_run": self.steps_run,
            "init_loss": self.init_loss,
            "final_loss": self.final_loss,
            "init_norm": self.init_norm,
            "final_norm": self.final_norm,
            "init_cosine": self.init_cosine,
            "final_cosine": self.final_cosine,
            "embed_l2_shift": self.embed_l2_shift,
            "opt_time_sec": self.opt_time_sec,
            "loss_history": self.loss_history,
        }


def optimize_prompt_embedding(
    pipe: StableDiffusionPipeline,
    latents_init: torch.Tensor,
    uncond_embeds: torch.Tensor,
    cond_embeds_init: torch.Tensor,
    t_high: torch.Tensor,
    t_low: torch.Tensor,
    prediction_type: str = "epsilon",
    gamma_1: float = 2.0,
    gamma_2: float = 1.0,
    mode: str = "x,c|x",
    normalization: str = "none",
    score_mode: str = "exact",
    lr: float = 0.05,
    max_iters: int = 50,
    target_loss: Optional[float] = -1.0,
    freeze_bos: bool = True,
    l2_reg: float = 0.0,
    weight_decay: float = 0.01,
) -> MitigationResult:
    """Optimize prompt embedding c via AdamW minimizing Eq. (15) L(x_T, c) = M(x_T, c)."""
    n = latents_init.shape[0]
    # Optimize a single shared prompt embedding [1, seq_len, dim] in float32.
    # When freeze_bos=True, only optimize tokens 1..seq_len-1 so BOS token 0 is strictly invariant
    # even under decoupled AdamW weight decay.
    base_embed = cond_embeds_init[:1].detach().float().clone()
    if freeze_bos:
        bos_fixed = base_embed[:, :1, :].clone()
        opt_param = torch.nn.Parameter(base_embed[:, 1:, :].clone())
    else:
        bos_fixed = None
        opt_param = torch.nn.Parameter(base_embed.clone())

    optimizer = torch.optim.AdamW([opt_param], lr=lr, weight_decay=weight_decay)

    uncond_detached = uncond_embeds.detach()
    latents_detached = latents_init.detach()

    loss_hist: List[float] = []
    norm_hist: List[float] = []
    cos_hist: List[float] = []

    if latents_detached.device.type == "cuda":
        torch.cuda.synchronize(latents_detached.device)
    t0 = time.perf_counter()

    def _assemble_embed() -> torch.Tensor:
        if bos_fixed is not None:
            return torch.cat([bos_fixed, opt_param], dim=1)
        return opt_param

    for _step in range(max_iters):
        optimizer.zero_grad(set_to_none=True)
        full_embed = _assemble_embed()
        cond_batch = full_embed.to(dtype=pipe.unet.dtype).repeat(n, 1, 1)

        out = compute_anisotropy_metric(
            unet=pipe.unet,
            scheduler=pipe.scheduler,
            latents=latents_detached,
            uncond_embeds=uncond_detached,
            cond_embeds=cond_batch,
            t_high=t_high,
            t_low=t_low,
            prediction_type=prediction_type,
            gamma_1=gamma_1,
            gamma_2=gamma_2,
            mode=mode,
            normalization=normalization,
            score_mode=score_mode,
        )

        metric_val = float(out.combined_score.item())
        loss_hist.append(metric_val)
        norm_hist.append(float(out.norm_score.item()))
        cos_hist.append(float(out.cosine_score.item()))

        if target_loss is not None and metric_val <= target_loss:
            break

        total_loss = out.combined_score
        if l2_reg > 0.0:
            delta_tokens = full_embed[:, 1:, :] - base_embed[:, 1:, :]
            total_loss = total_loss + l2_reg * delta_tokens.pow(2).mean()

        total_loss.backward()
        optimizer.step()

    if latents_detached.device.type == "cuda":
        torch.cuda.synchronize(latents_detached.device)
    elapsed = time.perf_counter() - t0

    with torch.no_grad():
        final_full = _assemble_embed()
        shift = float((final_full[:, 1:, :] - base_embed[:, 1:, :]).norm(dim=-1).mean().item())
        final_embeds = final_full.detach().to(dtype=pipe.unet.dtype).repeat(n, 1, 1)

    return MitigationResult(
        optimized_cond_embeds=final_embeds,
        steps_run=len(loss_hist),
        init_loss=loss_hist[0] if loss_hist else 0.0,
        final_loss=loss_hist[-1] if loss_hist else 0.0,
        init_norm=norm_hist[0] if norm_hist else 0.0,
        final_norm=norm_hist[-1] if norm_hist else 0.0,
        init_cosine=cos_hist[0] if cos_hist else 0.0,
        final_cosine=cos_hist[-1] if cos_hist else 0.0,
        embed_l2_shift=shift,
        opt_time_sec=elapsed,
        loss_history=loss_hist,
        norm_history=norm_hist,
        cosine_history=cos_hist,
    )
