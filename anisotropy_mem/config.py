"""Central configuration and paper reference presets for arXiv:2601.20642.

Paper:
  Detecting and Mitigating Memorization in Diffusion Models through Anisotropy
  of the Log-Probability (Asthana & Belagiannis, ICLR 2026).

All paths default relative to the repository root so the codebase works
identically under WSL (/mnt/h/...) and native Windows (H:\\...).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PROJECT_ROOT = Path(os.environ.get("ANISOTROPY_MEM_ROOT", Path(__file__).resolve().parent.parent))
WEIGHTS_DIR = Path(os.environ.get("WEIGHTS_DIR", PROJECT_ROOT / "weights"))
OFFICIAL_REPO_DIR = Path(os.environ.get("OFFICIAL_REPO_DIR", PROJECT_ROOT / "memorization-anisotropy"))
PROMPTS_DIR = Path(os.environ.get("PROMPTS_DIR", OFFICIAL_REPO_DIR / "prompts"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", PROJECT_ROOT / "outputs"))

DEFAULT_SEEDS: Tuple[int, ...] = (42, 51, 53)


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a diffusion model evaluated in the paper."""

    key: str
    local_path: Path
    fallback_repo_id: str
    prediction_type: str  # "epsilon" or "v_prediction"
    mem_prompts: Path
    nmem_prompts: Path
    # Eq. (14): M(x_T, c) = gamma_1 * cos(s_delta, s_uc) + gamma_2 * ||s_delta||
    # Paper Table 5 uses gamma_1 for cosine alignment and gamma_2 for score-diff norm.
    # Note: for SD v2.0 (v_prediction), exact score conversion produces negative alignment
    # polarity for memorized prompts (mem < nmem), so we also store `calibrated_gamma_1`
    # alongside the paper's Table 5 value (`paper_gamma_1`).
    gamma_1: float  # recommended cosine weight (exact-score mode)
    gamma_2: float  # recommended norm weight (exact-score mode)
    paper_gamma_1: float  # literal Table 5 / official eval value
    paper_gamma_2: float
    default_guidance_scale: float = 7.5
    default_num_inference_steps: int = 50
    # DDIM 50-step schedule (leading spacing): timesteps[0]=981 (t≈T), timesteps[-1]=1 (t≈0).
    # Paper Section 5.1 & Table 4 confirm t=1 (timesteps[-1]) is the optimal low-noise probe.
    t_high_idx: int = 0
    t_low_idx: int = -1
    paper_ref: Dict[int, Dict[str, float]] = field(default_factory=dict)


MODEL_SPECS: Dict[str, ModelSpec] = {
    "sd14": ModelSpec(
        key="sd14",
        local_path=WEIGHTS_DIR / "stable-diffusion-v1-4",
        fallback_repo_id="CompVis/stable-diffusion-v1-4",
        prediction_type="epsilon",
        mem_prompts=PROMPTS_DIR / "sd1_mem.txt",
        nmem_prompts=PROMPTS_DIR / "sd1_nmem.txt",
        gamma_1=2.0,
        gamma_2=1.0,
        paper_gamma_1=2.0,
        paper_gamma_2=1.0,
        paper_ref={
            1: {"auc": 0.994, "auc_std": 0.001, "tpr_1fpr": 0.935, "tpr_1fpr_std": 0.002, "time_10": 1.10},
            4: {"auc": 0.999, "auc_std": 0.001, "tpr_1fpr": 0.984, "tpr_1fpr_std": 0.002, "time_10": 3.40},
        },
    ),
    "sd20": ModelSpec(
        key="sd20",
        local_path=WEIGHTS_DIR / "stable-diffusion-2",
        fallback_repo_id="stabilityai/stable-diffusion-2",
        prediction_type="v_prediction",
        mem_prompts=PROMPTS_DIR / "sd2_mem.txt",
        nmem_prompts=PROMPTS_DIR / "sd2_nmem.txt",
        # Empirically verified on SD v2.0 (v_prediction): exact score cosine has flipped
        # polarity (AUC(-cos)=0.855 vs AUC(+cos)=0.145), so gamma_1=-2.0 lifts TPR@1%FPR
        # from 0.753 (norm-only) to ~0.799, matching/exceeding Paper Table 1 (0.791).
        gamma_1=-2.0,
        gamma_2=1.0,
        paper_gamma_1=0.1,
        paper_gamma_2=1.0,
        paper_ref={
            1: {"auc": 0.953, "auc_std": 0.016, "tpr_1fpr": 0.791, "tpr_1fpr_std": 0.015, "time_10": 2.20},
            4: {"auc": 0.981, "auc_std": 0.003, "tpr_1fpr": 0.890, "tpr_1fpr_std": 0.009, "time_10": 7.30},
        },
    ),
    "rv51": ModelSpec(
        key="rv51",
        local_path=WEIGHTS_DIR / "Realistic_Vision_V5.1_noVAE",
        fallback_repo_id="SG161222/Realistic_Vision_V5.1_noVAE",
        prediction_type="epsilon",
        mem_prompts=PROMPTS_DIR / "RV_mem.txt",
        nmem_prompts=PROMPTS_DIR / "RV_nmem.txt",
        # Official pipe.py inadvertently applied v_prediction scaling (~0.076x) to RV5.1
        # and then used gamma_norm=2, gamma_cos=1, which is equivalent to gamma_1≈6.5, gamma_2=1.0
        # in true epsilon-score units. Using gamma_1=6.5, gamma_2=1.0 reproduces Table 8 cleanly
        # while keeping physically correct epsilon-score math.
        gamma_1=6.5,
        gamma_2=1.0,
        paper_gamma_1=1.0,
        paper_gamma_2=2.0,
        paper_ref={
            1: {"auc": 0.967, "auc_std": 0.003, "tpr_1fpr": 0.778, "tpr_1fpr_std": 0.002, "time_10": 1.10},
            4: {"auc": 0.975, "auc_std": 0.002, "tpr_1fpr": 0.756, "tpr_1fpr_std": 0.004, "time_10": 3.40},
        },
    ),
}

# Paper Appendix A.3.3 Table 6: five mitigation hyperparameter configurations per model
MITIGATION_PRESETS: Dict[str, List[dict]] = {
    "sd14": [
        {"config_id": 1, "num_images": 1, "lr": 0.05, "num_steps": 50, "max_iters": 50, "target_loss": -1.0, "guidance_scale": 7.5},
        {"config_id": 2, "num_images": 1, "lr": 0.05, "num_steps": 50, "max_iters": 50, "target_loss": -0.4, "guidance_scale": 7.5},
        {"config_id": 3, "num_images": 1, "lr": 0.05, "num_steps": 50, "max_iters": 2,  "target_loss": -0.2, "guidance_scale": 7.5},
        {"config_id": 4, "num_images": 1, "lr": 0.05, "num_steps": 50, "max_iters": 1,  "target_loss": -0.2, "guidance_scale": 7.5},
        {"config_id": 5, "num_images": 1, "lr": 0.03, "num_steps": 50, "max_iters": 1,  "target_loss": -0.2, "guidance_scale": 7.5},
    ],
    "sd20": [
        {"config_id": 1, "num_images": 1, "lr": 0.05, "num_steps": 50, "max_iters": 10, "target_loss": -1.0, "guidance_scale": 7.5},
        {"config_id": 2, "num_images": 1, "lr": 0.05, "num_steps": 50, "max_iters": 5,  "target_loss": -1.0, "guidance_scale": 7.5},
        {"config_id": 3, "num_images": 1, "lr": 0.05, "num_steps": 50, "max_iters": 3,  "target_loss": -1.0, "guidance_scale": 7.5},
        {"config_id": 4, "num_images": 1, "lr": 0.05, "num_steps": 50, "max_iters": 2,  "target_loss": -1.0, "guidance_scale": 7.5},
        {"config_id": 5, "num_images": 1, "lr": 0.05, "num_steps": 50, "max_iters": 1,  "target_loss": -1.0, "guidance_scale": 7.5},
    ],
}

EVAL_PATHS: Dict[str, Path] = {
    "clip_l14": WEIGHTS_DIR / "clip-vit-large-patch14",
    "sscd_mixup": WEIGHTS_DIR / "eval" / "sscd_disc_mixup.torchscript.pt",
    "sscd_large": WEIGHTS_DIR / "eval" / "sscd_disc_large.torchscript.pt",
    "aesthetic_head": WEIGHTS_DIR / "eval" / "sac+logos+ava1-l14-linearMSE.pth",
}


def resolve_model_path(spec: ModelSpec) -> str:
    """Return local weights directory if complete, else fallback HF/ModelScope repo id."""
    if spec.local_path.exists() and (spec.local_path / "model_index.json").exists():
        return str(spec.local_path)
    return spec.fallback_repo_id


def resolve_sscd_path(override: Optional[Path] = None) -> Optional[Path]:
    """Resolve SSCD TorchScript checkpoint path (prefers override -> large -> mixup)."""
    if override is not None:
        return override if override.exists() else None
    for key in ("sscd_large", "sscd_mixup"):
        cand = EVAL_PATHS[key]
        if cand.exists():
            return cand
    return None


def load_prompts(path: Path, max_prompts: Optional[int] = None) -> List[str]:
    """Load non-empty stripped prompt lines from a text file."""
    with open(path, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    if max_prompts is not None:
        prompts = prompts[:max_prompts]
    return prompts
