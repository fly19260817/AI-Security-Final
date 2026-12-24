"""Pipeline loading, seeding, prompt encoding, and latent preparation utilities."""

from __future__ import annotations

import random
from typing import Optional, Tuple

import diffusers
import numpy as np
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline

from .config import ModelSpec, resolve_model_path


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch (CPU & CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _supports_dtype_kwarg() -> bool:
    parts = diffusers.__version__.split(".")
    try:
        return (int(parts[0]), int(parts[1])) >= (0, 36)
    except (IndexError, ValueError):
        return False


def load_sd_pipeline(
    spec: ModelSpec,
    dtype: torch.dtype = torch.bfloat16,
    device: Optional[torch.device] = None,
    freeze_params: bool = True,
) -> StableDiffusionPipeline:
    """Load a Stable Diffusion pipeline with DDIMScheduler (diffusers 0.3x & 0.4x compatible)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_path = resolve_model_path(spec)
    dtype_kw = "dtype" if _supports_dtype_kwarg() else "torch_dtype"
    load_kwargs = {
        dtype_kw: dtype,
        "safety_checker": None,
        "requires_safety_checker": False,
    }

    pipe = StableDiffusionPipeline.from_pretrained(model_path, **load_kwargs)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(device)

    for comp_name in ("unet", "text_encoder", "vae"):
        comp = getattr(pipe, comp_name, None)
        if comp is not None:
            comp.eval()
            if freeze_params:
                for p in comp.parameters():
                    p.requires_grad_(False)
    return pipe


def get_prediction_type(pipe: StableDiffusionPipeline, spec: ModelSpec, override: str = "auto") -> str:
    """Resolve prediction_type ('epsilon' or 'v_prediction') from scheduler config."""
    if override != "auto":
        return override
    return getattr(pipe.scheduler.config, "prediction_type", spec.prediction_type)


@torch.no_grad()
def encode_prompt_pair(
    pipe: StableDiffusionPipeline,
    prompt: str,
    num_images_per_prompt: int = 1,
    device: Optional[torch.device] = None,
    negative_prompt: str = "",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode (negative_prompt, prompt) respecting text_encoder `use_attention_mask`."""
    if device is None:
        device = pipe.unet.device
    max_len = pipe.tokenizer.model_max_length
    use_mask = bool(getattr(pipe.text_encoder.config, "use_attention_mask", False))

    def _encode_one(text: str) -> torch.Tensor:
        tok = pipe.tokenizer(
            text,
            padding="max_length",
            max_length=max_len,
            truncation=True,
            return_tensors="pt",
        )
        attn_mask = tok.attention_mask.to(device) if use_mask else None
        emb = pipe.text_encoder(tok.input_ids.to(device), attention_mask=attn_mask)[0]
        return emb.to(dtype=pipe.unet.dtype, device=device)

    uncond = _encode_one(negative_prompt).repeat(num_images_per_prompt, 1, 1)
    cond = _encode_one(prompt).repeat(num_images_per_prompt, 1, 1)
    return uncond, cond


def sample_initial_latents(
    pipe: StableDiffusionPipeline,
    num_images: int,
    seed: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Sample deterministic initial Gaussian noise latents x_T ~ N(0, sigma^2 I)."""
    if device is None:
        device = pipe.unet.device
    set_seed(seed)
    h = pipe.unet.config.sample_size
    w = pipe.unet.config.sample_size
    c = pipe.unet.config.in_channels
    latents = torch.randn((num_images, c, h, w), device=device, dtype=pipe.unet.dtype)
    init_sigma = getattr(pipe.scheduler, "init_noise_sigma", 1.0)
    return latents * init_sigma
