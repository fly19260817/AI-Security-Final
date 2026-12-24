"""Inference-time memorization mitigation via Eq. (15) prompt embedding optimization.

Fixes Audit P1-04:
  - Explicitly separates `num_evals` (forward evaluations), `num_updates` (actual
    optimizer.step() calls), and `stop_reason` ('target_loss_reached', 'max_iters_reached',
    or 'zero_iters').
  - Always performs a final post-update evaluation on the returned embedding `c*` so
    `final_loss`, `final_norm`, and `final_cosine` accurately reflect `c*` (including for
    single-step presets such as Table 6 Configs 4 & 5).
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
    num_updates: int                     # actual optimizer.step() calls executed
    num_evals: int                       # total metric evaluations (initial + post-update checks)
    stop_reason: str                     # "target_loss_reached" | "max_iters_reached" | "zero_iters"
    init_loss: float
    final_loss: float                    # exact M(x_T, c*) evaluated on returned optimized_cond_embeds
    init_norm: float
    final_norm: float
    init_cosine: float
    final_cosine: float
    embed_l2_shift: float
    opt_time_sec: float
    loss_history: List[float] = field(default_factory=list)   # length == num_updates + 1 (step 0..num_updates)
    norm_history: List[float] = field(default_factory=list)
    cosine_history: List[float] = field(default_factory=list)

    def to_metadata_dict(self) -> dict:
        return {
            "num_updates": self.num_updates,
            "num_evals": self.num_evals,
            "stop_reason": self.stop_reason,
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

    def _eval_metric(full_embed: torch.Tensor):
        cond_batch = full_embed.to(dtype=pipe.unet.dtype).repeat(n, 1, 1)
        return compute_anisotropy_metric(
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

    num_updates = 0
    stop_reason = "zero_iters" if max_iters <= 0 else "max_iters_reached"
    needs_final_eval = False

    if max_iters <= 0:
        with torch.no_grad():
            out0 = _eval_metric(_assemble_embed())
        loss_hist.append(float(out0.combined_score.item()))
        norm_hist.append(float(out0.norm_score.item()))
        cos_hist.append(float(out0.cosine_score.item()))
    else:
        for _step in range(max_iters):
            optimizer.zero_grad(set_to_none=True)
            full_embed = _assemble_embed()
            out = _eval_metric(full_embed)

            metric_val = float(out.combined_score.item())
            loss_hist.append(metric_val)
            norm_hist.append(float(out.norm_score.item()))
            cos_hist.append(float(out.cosine_score.item()))

            if target_loss is not None and metric_val <= target_loss:
                stop_reason = "target_loss_reached"
                needs_final_eval = False
                break

            total_loss = out.combined_score
            if l2_reg > 0.0:
                delta_tokens = full_embed[:, 1:, :] - base_embed[:, 1:, :]
                total_loss = total_loss + l2_reg * delta_tokens.pow(2).mean()

            total_loss.backward()
            optimizer.step()
            num_updates += 1
            needs_final_eval = True

        # Re-evaluate on the final post-step embedding so final_* reflects c* accurately
        if needs_final_eval:
            with torch.no_grad():
                out_final = _eval_metric(_assemble_embed())
            final_val = float(out_final.combined_score.item())
            loss_hist.append(final_val)
            norm_hist.append(float(out_final.norm_score.item()))
            cos_hist.append(float(out_final.cosine_score.item()))
            if target_loss is not None and final_val <= target_loss:
                stop_reason = "target_loss_reached"

    if latents_detached.device.type == "cuda":
        torch.cuda.synchronize(latents_detached.device)
    elapsed = time.perf_counter() - t0

    with torch.no_grad():
        final_full = _assemble_embed()
        shift = float((final_full[:, 1:, :] - base_embed[:, 1:, :]).norm(dim=-1).mean().item())
        final_embeds = final_full.detach().to(dtype=pipe.unet.dtype).repeat(n, 1, 1)

    return MitigationResult(
        optimized_cond_embeds=final_embeds,
        num_updates=num_updates,
        num_evals=len(loss_hist),
        stop_reason=stop_reason,
        init_loss=loss_hist[0],
        final_loss=loss_hist[-1],
        init_norm=norm_hist[0],
        final_norm=norm_hist[-1],
        init_cosine=cos_hist[0],
        final_cosine=cos_hist[-1],
        embed_l2_shift=shift,
        opt_time_sec=elapsed,
        loss_history=loss_hist,
        norm_history=norm_hist,
        cosine_history=cos_hist,
    )
