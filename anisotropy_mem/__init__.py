"""Core library for reproducing and extending:
  'Detecting and Mitigating Memorization in Diffusion Models through Anisotropy of the Log-Probability'
  (Rohan Asthana & Vasileios Belagiannis, ICLR 2026, arXiv:2601.20642)
"""

from .config import (
    DEFAULT_SEEDS,
    EVAL_PATHS,
    MITIGATION_PRESETS,
    MODEL_SPECS,
    PROJECT_ROOT,
    ModelSpec,
    compute_rv51_upstream_equiv_gamma1,
    get_git_provenance,
    load_prompts,
    make_prompt_id,
    resolve_model_path,
)
from .evaluation import (
    OperatingPoint,
    compute_kde_kl,
    evaluate_operating_point,
    fit_logistic_gammas,
    roc_auc_score_np,
    roc_curve_np,
    summarize_binary_scores,
    tpr_at_fpr_np,
)
from .metrics import (
    AnisotropyMetricOutput,
    TimestepProbeOutput,
    compute_anisotropy_metric,
    compute_cosine_alignment,
    probe_single_timestep,
)
from .score import (
    normalize_field,
    prediction_to_score,
    prediction_to_score_diff,
)

__all__ = [
    "PROJECT_ROOT",
    "DEFAULT_SEEDS",
    "EVAL_PATHS",
    "MITIGATION_PRESETS",
    "MODEL_SPECS",
    "ModelSpec",
    "compute_rv51_upstream_equiv_gamma1",
    "get_git_provenance",
    "make_prompt_id",
    "load_prompts",
    "resolve_model_path",
    "normalize_field",
    "prediction_to_score",
    "prediction_to_score_diff",
    "TimestepProbeOutput",
    "AnisotropyMetricOutput",
    "compute_cosine_alignment",
    "probe_single_timestep",
    "compute_anisotropy_metric",
    "OperatingPoint",
    "evaluate_operating_point",
    "roc_auc_score_np",
    "roc_curve_np",
    "tpr_at_fpr_np",
    "summarize_binary_scores",
    "fit_logistic_gammas",
    "compute_kde_kl",
]
