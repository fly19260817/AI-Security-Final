"""Central configuration, presets, and provenance utilities for arXiv:2601.20642.

Paper:
  Detecting and Mitigating Memorization in Diffusion Models through Anisotropy
  of the Log-Probability (Asthana & Belagiannis, ICLR 2026).

All paths default relative to the repository root so the codebase works
identically under WSL (/mnt/h/...) and native Windows (H:\\...).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PROJECT_ROOT = Path(os.environ.get("ANISOTROPY_MEM_ROOT", Path(__file__).resolve().parent.parent))
WEIGHTS_DIR = Path(os.environ.get("WEIGHTS_DIR", PROJECT_ROOT / "weights"))
OFFICIAL_REPO_DIR = Path(os.environ.get("OFFICIAL_REPO_DIR", PROJECT_ROOT / "memorization-anisotropy"))
PROMPTS_DIR = Path(os.environ.get("PROMPTS_DIR", OFFICIAL_REPO_DIR / "prompts"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", PROJECT_ROOT / "outputs"))

DEFAULT_SEEDS: Tuple[int, ...] = (42, 51, 53)
UPSTREAM_REPO_URL = "https://github.com/rohanasthana/memorization-anisotropy.git"
UPSTREAM_REPO_COMMIT = "fdb375d"


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a diffusion model evaluated in the paper."""

    key: str
    local_path: Path
    fallback_repo_id: str
    prediction_type: str  # "epsilon" or "v_prediction"
    mem_prompts: Path
    nmem_prompts: Path
    expected_mem_count: int
    expected_nmem_count: int
    # Paper Eq. (14) & Table 5 weights: M = gamma_1 * cos + gamma_2 * norm
    paper_gamma_1: float
    paper_gamma_2: float
    # Upstream detect_eval.py (fdb375d) weights:
    # (note upstream swapped variable names: gamma_1=norm, gamma_2=cos; normalized here to gamma_1=cos, gamma_2=norm)
    upstream_gamma_1: float
    upstream_gamma_2: float
    default_guidance_scale: float = 7.5
    default_num_inference_steps: int = 50
    # Paper Section 5.1 & Table 4: t_high = timesteps[0] (981), t_low = timesteps[-1] (1)
    t_high_idx: int = 0
    t_low_idx: int = -1
    # Upstream pipe.py (fdb375d) line 614 uses timesteps[-3] (41)
    upstream_t_low_idx: int = -3
    paper_ref: Dict[int, Dict[str, float]] = field(default_factory=dict)


MODEL_SPECS: Dict[str, ModelSpec] = {
    "sd14": ModelSpec(
        key="sd14",
        local_path=WEIGHTS_DIR / "stable-diffusion-v1-4",
        fallback_repo_id="CompVis/stable-diffusion-v1-4",
        prediction_type="epsilon",
        mem_prompts=PROMPTS_DIR / "sd1_mem.txt",
        nmem_prompts=PROMPTS_DIR / "sd1_nmem.txt",
        expected_mem_count=500,
        expected_nmem_count=500,
        paper_gamma_1=2.0,
        paper_gamma_2=1.0,
        upstream_gamma_1=2.0,
        upstream_gamma_2=1.0,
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
        expected_mem_count=219,
        expected_nmem_count=500,
        paper_gamma_1=0.1,
        paper_gamma_2=1.0,
        upstream_gamma_1=0.1,
        upstream_gamma_2=1.0,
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
        expected_mem_count=90,
        expected_nmem_count=90,
        # Paper Appendix A.6 does not list a separate Table 5 gamma row for RV5.1;
        # default paper preset uses unit weights (1.0, 1.0) per Appendix A.5 recommendation,
        # while upstream_compat reproduces fdb375d (gamma_1=1.0, gamma_2=2.0 with v-formula norm),
        # and compute_upstream_equiv_gamma1(alpha_bar_t) computes the exact dynamic equivalent.
        paper_gamma_1=1.0,
        paper_gamma_2=1.0,
        upstream_gamma_1=1.0,
        upstream_gamma_2=2.0,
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


def compute_rv51_upstream_equiv_gamma1(alpha_bar_t: float) -> float:
    """Exact dynamic gamma_1 (with gamma_2=1.0) matching upstream RV5.1 v-formula scaling at alpha_bar_t.

    Upstream pipe.py (fdb375d) applied v-pred norm scaling sqrt(alpha_bar)/(1-alpha_bar) to RV5.1's
    epsilon prediction (a factor of sqrt(alpha_bar)/sqrt(1-alpha_bar) relative to true epsilon score)
    with detect_eval.py weights gamma_cos=1, gamma_norm=2. Thus the exact linear equivalent with
    gamma_2=1.0 on true epsilon score norm is 0.5 * sqrt((1 - alpha_bar) / alpha_bar).
    """
    a = max(min(float(alpha_bar_t), 1.0 - 1e-12), 1e-12)
    return 0.5 * ((1.0 - a) / a) ** 0.5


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


def make_prompt_id(prompt: str) -> str:
    """Deterministic stable identifier derived from prompt text."""
    return hashlib.sha1(prompt.strip().encode("utf-8")).hexdigest()[:12]


def file_sha256(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def get_git_provenance(repo_dir: Path = PROJECT_ROOT) -> Dict[str, Optional[str | bool]]:
    """Record current git commit hash and dirty state for output traceability."""
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return {"commit": sha, "dirty": bool(status)}
    except Exception:
        return {"commit": None, "dirty": None}


def load_prompts(path: Path, max_prompts: Optional[int] = None) -> List[str]:
    """Load non-empty stripped prompt lines from a text file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {path}\n"
            f"Clone the upstream reference prompts ({UPSTREAM_REPO_URL}, commit {UPSTREAM_REPO_COMMIT}) "
            f"into {OFFICIAL_REPO_DIR} or set PROMPTS_DIR / --mem_prompts / --nmem_prompts."
        )
    with open(path, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    if max_prompts is not None:
        prompts = prompts[:max_prompts]
    return prompts
