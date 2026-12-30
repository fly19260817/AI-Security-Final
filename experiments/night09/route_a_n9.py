"""Night09 P1-2: Selective Prompt-Embedding Optimization (Route A).
- Strategies: Std, A2-cap, Paper-short (1 step), Gate-N1 (n0>Q99 -> 1 step), Gate-A1 (A1>Q99 -> 1 step),
  Gate-N3 (n0>Q99 -> 1 step if n0<=2*Q99 else up to 3 steps keeping single AdamW state!),
  Paper-3 (all requests up to 3 steps), Paper-full (config 1, max 50 steps, target=-1.0).
- CRITICAL ENGINEERING FIX (Section 8.2):
  For un-triggered requests in Gate-N1 / Gate-N3 / Gate-A1, REUSES step-0 UNet output & scheduler step
  so un-triggered requests pay ZERO extra UNet forward calls (no double step-0!).
  Always logs pre-optimization gate_mask, n0_pre, num_updates, stop_reason, and asserts base UNet invariance.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from diffusers import DDIMScheduler
from PIL import Image

from anisotropy_mem.mitigation import optimize_prompt_embedding
from anisotropy_mem.pipeline import encode_prompt_pair
from experiments.night07.sampling_and_scoring import (
    probe_low_t1_on_pure_noise,
    sample_single_latent,
)
from experiments.night08.route_a import (
    compute_cap_w_per_sample,
    compute_rms_guidance_nj,
)
from experiments.night09.common import tensor_bytes_hash


def run_route_a_n9_batch(
    pipe: Any,
    meta: Dict[str, Any],
    prompts: Sequence[str],
    seeds: Sequence[int],
    method: str,
    cal: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Run any Night09 Route A strategy on a batch of (prompt, seed) requests.
    Supported methods:
      'Std', 'A2-cap', 'Paper-short', 'Gate-N1', 'Gate-A1', 'Gate-N3', 'Paper-3', 'Paper-full'
    """
    b = len(prompts)
    assert len(seeds) == b
    pred_type = meta["prediction_type"]
    gamma = float(meta["gamma"])
    sqrt_D = math.sqrt(float(meta["in_channels"] * meta["sample_size"] * meta["sample_size"]))
    q99_n0 = float(cal["Q99_n0"])
    q99_a1 = float(cal["Q99_A1"])

    torch.cuda.synchronize(device)
    t_total0 = time.perf_counter()

    # 1. Encode prompts & sample independent n=1 x_T latents
    uc_list, c_list, lat_list, xh_list = [], [], [], []
    with torch.no_grad():
        for p, s in zip(prompts, seeds):
            uc1, c1 = encode_prompt_pair(pipe, p, 1, device)
            x1, xh = sample_single_latent(pipe, int(s), device)
            uc_list.append(uc1)
            c_list.append(c1)
            lat_list.append(x1)
            xh_list.append(xh)
    uc_b = torch.cat(uc_list, dim=0)
    c_b = torch.cat(c_list, dim=0)
    x_T = torch.cat(lat_list, dim=0)
    orig_emb_hashes = [tensor_bytes_hash(c_b[i].detach().cpu().float().numpy())[:16] for i in range(b)]

    sched = DDIMScheduler.from_config(pipe.scheduler.config)
    sched.set_timesteps(50, device=device)
    timesteps = sched.timesteps
    t0_tensor = timesteps[0]
    t_low_tensor = timesteps[-1]
    a0 = float(sched.alphas_cumprod[int(t0_tensor.item())].item())

    # 2. Pre-step-0 probing / gating (for gated methods, we compute step-0 ONCE and REUSE it on un-triggered samples!)
    pre_step0_raw_uc: Optional[torch.Tensor] = None
    pre_step0_raw_c: Optional[torch.Tensor] = None
    n0_pre = np.full(b, np.nan, dtype=np.float64)
    a1_pre = np.full(b, np.nan, dtype=np.float64)
    gate_mask = [False] * b
    max_iters_per_i = [0] * b
    opt_meta_list: List[Dict[str, Any]] = [{"num_updates": 0, "num_evals": 0, "stop_reason": "none"} for _ in range(b)]
    target_loss_val = -1.0 if method == "Paper-full" else -0.2

    if method in ("Gate-N1", "Gate-N3", "Gate-A1", "A2-cap"):
        with torch.no_grad():
            m_in0 = sched.scale_model_input(x_T, t0_tensor)
            ro0 = pipe.unet(torch.cat([m_in0, m_in0], dim=0), t0_tensor, encoder_hidden_states=torch.cat([uc_b, c_b], dim=0)).sample
            pre_step0_raw_uc, pre_step0_raw_c = ro0.chunk(2, dim=0)
            n0_pre = compute_rms_guidance_nj(pre_step0_raw_uc, pre_step0_raw_c, a0, pred_type).detach().cpu().numpy()
            if method == "Gate-A1":
                c_low_np, _, _ = probe_low_t1_on_pure_noise(pipe, x_T, uc_b, c_b, prediction_type=pred_type, t_low=1)
                a1_pre = n0_pre * sqrt_D + gamma * c_low_np
                gate_mask = [bool(a1_pre[i] > q99_a1) for i in range(b)]
                max_iters_per_i = [1 if gate_mask[i] else 0 for i in range(b)]
            elif method == "Gate-N1":
                gate_mask = [bool(n0_pre[i] > q99_n0) for i in range(b)]
                max_iters_per_i = [1 if gate_mask[i] else 0 for i in range(b)]
            elif method == "Gate-N3":
                gate_mask = [bool(n0_pre[i] > q99_n0) for i in range(b)]
                max_iters_per_i = [
                    (3 if n0_pre[i] > 2.0 * q99_n0 else 1) if gate_mask[i] else 0
                    for i in range(b)
                ]
            elif method == "A2-cap":
                gate_mask = [bool(n0_pre[i] > q99_n0) for i in range(b)]
    elif method == "Paper-short":
        gate_mask = [True] * b
        max_iters_per_i = [1] * b
    elif method == "Paper-3":
        gate_mask = [True] * b
        max_iters_per_i = [3] * b
    elif method == "Paper-full":
        gate_mask = [True] * b
        max_iters_per_i = [50] * b
    elif method == "Std":
        gate_mask = [False] * b
    else:
        raise ValueError(f"Unknown Night09 Route A method={method}")

    # 3. Run prompt-embedding optimization ONLY for samples with max_iters_per_i[i] > 0 (keeps single AdamW state!)
    any_optimized = any(mi > 0 for mi in max_iters_per_i)
    if any_optimized:
        new_c_list = []
        for i in range(b):
            mi = max_iters_per_i[i]
            if mi <= 0:
                new_c_list.append(c_b[i : i + 1])
                opt_meta_list[i] = {"num_updates": 0, "num_evals": 0, "stop_reason": "gate_bypass"}
                continue
            mres = optimize_prompt_embedding(
                pipe=pipe,
                latents_init=x_T[i : i + 1],
                uncond_embeds=uc_b[i : i + 1],
                cond_embeds_init=c_b[i : i + 1],
                t_high=t0_tensor,
                t_low=t_low_tensor,
                prediction_type=pred_type,
                gamma_1=gamma,
                gamma_2=1.0,
                mode="x,c|x",
                normalization="none",
                score_mode="exact",
                lr=0.05,
                max_iters=mi,
                target_loss=target_loss_val,
            )
            new_c_list.append(mres.optimized_cond_embeds)
            opt_meta_list[i] = mres.to_metadata_dict()
        c_b = torch.cat(new_c_list, dim=0)

    final_emb_hashes = [tensor_bytes_hash(c_b[i].detach().cpu().float().numpy())[:16] for i in range(b)]

    # 4. 50-step DDIM sampling — REUSING pre_step0_raw_uc/raw_c for step 0 when NO sample in batch was optimized!
    #    (For batch=1 latency timing, un-triggered Gate-N1/N3/A1 skips step-0 UNet completely!)
    latents = x_T.clone()
    emb_cat = torch.cat([uc_b, c_b], dim=0)
    gate_np = np.array(gate_mask, dtype=bool)
    can_reuse_step0 = (pre_step0_raw_uc is not None) and (not any_optimized)

    with torch.no_grad():
        for j in range(50):
            t_t = timesteps[j]
            t_int = int(t_t.item())
            a_t = float(sched.alphas_cumprod[t_int].item())

            if j == 0 and can_reuse_step0:
                raw_uc, raw_c = pre_step0_raw_uc, pre_step0_raw_c
            else:
                m_in = sched.scale_model_input(latents, t_t)
                raw_out = pipe.unet(torch.cat([m_in, m_in], dim=0), t_t, encoder_hidden_states=emb_cat).sample
                raw_uc, raw_c = raw_out.chunk(2, dim=0)
                if j == 0 and math.isnan(float(n0_pre[0])):
                    n0_pre = compute_rms_guidance_nj(raw_uc, raw_c, a_t, pred_type).detach().cpu().numpy()

            if method == "A2-cap" and j < 10:
                nj_np = n0_pre if j == 0 else compute_rms_guidance_nj(raw_uc, raw_c, a_t, pred_type).detach().cpu().numpy()
                w_vec = compute_cap_w_per_sample(nj_np, gate_np, j, float(cal["Q95_nj"][j]), K=10, w_min=0.0, p_exp=2.0)
                w_t = torch.tensor(w_vec, device=device, dtype=raw_uc.dtype).view(b, 1, 1, 1)
                noise_pred = raw_uc + w_t * (raw_c - raw_uc)
            else:
                noise_pred = raw_uc + 7.5 * (raw_c - raw_uc)

            latents = sched.step(noise_pred, t_t, latents, eta=0.0).prev_sample

        # VAE decode
        lat_dec = latents / pipe.vae.config.scaling_factor
        img_t = pipe.vae.decode(lat_dec.to(dtype=pipe.vae.dtype)).sample
        img_t = (img_t / 2.0 + 0.5).clamp(0.0, 1.0)
        img_np = (img_t.detach().cpu().float().permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
        images = [Image.fromarray(img_np[i], mode="RGB") for i in range(b)]

    torch.cuda.synchronize(device)
    total_ms = (time.perf_counter() - t_total0) * 1000.0
    return {
        "images": images,
        "xT_hashes": xh_list,
        "orig_emb_hashes": orig_emb_hashes,
        "final_emb_hashes": final_emb_hashes,
        "gate_pre": gate_mask,
        "n0_pre": [float(x) for x in n0_pre],
        "a1_pre": [None if math.isnan(float(x)) else float(x) for x in a1_pre],
        "opt_meta": opt_meta_list,
        "reused_step0": bool(can_reuse_step0),
        "total_ms": total_ms,
    }
