"""Mitigation image-quality & copy-detection evaluators (SSCD, CLIP Score, LAION Aesthetic v2)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import CLIPModel, CLIPProcessor


class LAIONAestheticMLP(nn.Module):
    """Official LAION improved-aesthetic-predictor v2 head (CLIP ViT-L/14, 768-dim).

    Note: The official checkpoint `sac+logos+ava1-l14-linearMSE.pth` uses stacked Linear +
    Dropout layers without nonlinear activations.
    """

    def __init__(self, input_size: int = 768):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def build_sscd_transform(style: str = "membench") -> transforms.Compose:
    """Build SSCD image preprocessing transform.

    Args:
        style:
          - 'membench': Resize(288, 288) + ImageNet mean/std (MemBench & official Meta SSCD)
          - 'center224': Resize(256) + CenterCrop(224) + [-1, 1] norm (legacy Wen/SAIL utils.py)
    """
    if style == "membench":
        return transforms.Compose([
            transforms.Resize((288, 288)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    if style == "center224":
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
    raise ValueError(f"Unsupported SSCD transform style: {style!r}")


def load_sscd_model(path: Path, device: torch.device):
    model = torch.jit.load(str(path), map_location=device)
    model.eval()
    return model


def load_clip_and_aesthetic(
    clip_dir: Path,
    aesthetic_path: Optional[Path],
    device: torch.device,
) -> Tuple[CLIPModel, CLIPProcessor, Optional[LAIONAestheticMLP]]:
    clip_model = CLIPModel.from_pretrained(str(clip_dir)).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained(str(clip_dir))
    aesthetic: Optional[LAIONAestheticMLP] = None
    if aesthetic_path is not None and aesthetic_path.exists():
        aesthetic = LAIONAestheticMLP(768).to(device)
        state = torch.load(str(aesthetic_path), map_location=device, weights_only=True)
        aesthetic.load_state_dict(state)
        aesthetic.eval()
    return clip_model, clip_proc, aesthetic


def _to_feature_tensor(out) -> torch.Tensor:
    """Extract projected feature tensor across transformers 4.x and 5.x APIs."""
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    return out[0]


@torch.no_grad()
def evaluate_clip_and_aesthetic(
    images: List[Image.Image],
    prompt: str,
    clip_model: CLIPModel,
    clip_proc: CLIPProcessor,
    aesthetic: Optional[LAIONAestheticMLP],
    device: torch.device,
) -> Tuple[List[float], List[float]]:
    """Compute CLIP cosine similarity and LAION Aesthetic v2 score for a batch of images."""
    rgb_imgs = [im.convert("RGB") for im in images]
    inputs = clip_proc(
        text=[prompt],
        images=rgb_imgs,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    img_raw = clip_model.get_image_features(pixel_values=inputs["pixel_values"])
    txt_raw = clip_model.get_text_features(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
    )
    img_feat = F.normalize(_to_feature_tensor(img_raw).float(), dim=-1)
    txt_feat = F.normalize(_to_feature_tensor(txt_raw).float(), dim=-1)

    clip_vals = (img_feat @ txt_feat.T).squeeze(-1).cpu().tolist()
    if isinstance(clip_vals, float):
        clip_vals = [clip_vals]

    aes_vals: List[float] = []
    if aesthetic is not None:
        aes_out = aesthetic(img_feat).squeeze(-1).cpu().tolist()
        aes_vals = [aes_out] if isinstance(aes_out, float) else aes_out
    return clip_vals, aes_vals


@torch.no_grad()
def evaluate_sscd_similarity(
    ref_images: List[Image.Image],
    gen_images: List[Image.Image],
    sscd_model,
    tf: transforms.Compose,
    device: torch.device,
) -> List[float]:
    """Compute max SSCD cosine similarity against ref_images for each generated image."""
    ref_batch = torch.stack([tf(im.convert("RGB")) for im in ref_images]).to(device=device, dtype=torch.float32)
    gen_batch = torch.stack([tf(im.convert("RGB")) for im in gen_images]).to(device=device, dtype=torch.float32)
    ref_feat = F.normalize(sscd_model(ref_batch).float(), dim=1, p=2)
    gen_feat = F.normalize(sscd_model(gen_batch).float(), dim=1, p=2)
    sim_matrix = ref_feat @ gen_feat.T  # (n_ref, n_gen)
    max_per_gen = sim_matrix.max(dim=0).values.cpu().tolist()
    return [max_per_gen] if isinstance(max_per_gen, float) else max_per_gen


@torch.no_grad()
def evaluate_sscd_paired_direct(
    orig_images: List[Image.Image],
    miti_images: List[Image.Image],
    sscd_model,
    tf: transforms.Compose,
    device: torch.device,
) -> List[float]:
    """Compute direct 1-to-1 SSCD cosine similarity between matched (orig_j, miti_j) pairs.

    Never searches across other generation indices.
    """
    if len(orig_images) != len(miti_images):
        raise ValueError(
            f"Direct paired SSCD requires equal lengths, got orig={len(orig_images)}, miti={len(miti_images)}."
        )
    if not orig_images:
        return []
    orig_batch = torch.stack([tf(im.convert("RGB")) for im in orig_images]).to(device=device, dtype=torch.float32)
    miti_batch = torch.stack([tf(im.convert("RGB")) for im in miti_images]).to(device=device, dtype=torch.float32)
    orig_feat = F.normalize(sscd_model(orig_batch).float(), dim=1, p=2)
    miti_feat = F.normalize(sscd_model(miti_batch).float(), dim=1, p=2)
    sims = (orig_feat * miti_feat).sum(dim=1).cpu().tolist()
    return [sims] if isinstance(sims, float) else sims
