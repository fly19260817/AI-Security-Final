"""Frozen experiment matrix, formulas, thresholds, and plan.json builder for Night01."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from anisotropy_mem.io_utils import atomic_write_json, canonical_hash, sha256_file

PLAN_SCHEMA_VERSION = "night01_plan_v1"

PAPER_TABLE1_REF: Dict[str, Dict[int, Dict[str, Any]]] = {
    "sd14": {
        1: {"auc": 0.994, "auc_std": 0.001, "tpr_1fpr": 0.935, "tpr_1fpr_std": 0.002, "note": "Table 1"},
        4: {"auc": 0.999, "auc_std": 0.001, "tpr_1fpr": 0.984, "tpr_1fpr_std": 0.002, "note": "Table 1"},
    },
    "sd20": {
        1: {"auc": 0.953, "auc_std": 0.016, "tpr_1fpr": 0.791, "tpr_1fpr_std": 0.015, "note": "Table 1"},
        4: {
            "auc": 0.981,
            "auc_std": 0.003,
            "tpr_1fpr": 0.890,
            "tpr_1fpr_std": 0.009,
            "note": "Table 1 fixes 0.890; Appendix ablation table separately lists 0.900",
        },
    },
}

MODEL_EXPECTED_SPECS: Dict[str, Dict[str, Any]] = {
    "sd14": {
        "prediction_type": "epsilon",
        "paper_gamma_1": 2.0,
        "paper_gamma_2": 1.0,
        "expected_mem": 500,
        "expected_nmem": 500,
        "total_prompts": 1000,
    },
    "sd20": {
        "prediction_type": "v_prediction",
        "paper_gamma_1": 0.1,
        "paper_gamma_2": 1.0,
        "expected_mem": 219,
        "expected_nmem": 500,
        "total_prompts": 719,
    },
}

PARITY_THRESHOLDS = {
    "max_abs_diff_overall": 1e-4,
    "auc_abs_diff": 1e-6,
    "strict_tpr1_match": True,
    "upstream_tpr1_match": True,
}

PAPER_DIAGNOSTIC_THRESHOLDS = {
    "auc_abs_diff_flag": 0.005,
    "tpr_abs_diff_flag": 0.02,
}

BOOTSTRAP_CONFIG = {
    "rng_seed": 20270105,
    "n_resamples": 2000,
    "ci_percentiles": [2.5, 97.5],
    "stratified_by_class": True,
    "cluster_duplicate_stripped_text": True,
    "shared_indices_across_methods_and_seeds": True,
}

BUDGET_DEFAULTS = {
    "budget_hours": 12.0,
    "reserve_summary_minutes": 30.0,
    "max_new_disk_gib": 30.0,
    "min_free_disk_gib": 20.0,
    "disk_safety_margin": 1.30,
    "smoke_time_safety_margin": 1.30,
    "formal_time_safety_margin": 1.20,
    "hang_timeout_minutes": 20.0,
    "gpu_wait_interval_sec": 300,
    "gpu_wait_max_sec": 1800,
    "max_retries_per_job": 1,
    "max_consecutive_shared_root_failures": 2,
    "heartbeat_interval_sec": 60,
}


@dataclass(frozen=True)
class JobSpec:
    job_key: str
    phase: str          # S, A, D, E
    model: str          # sd20, sd14
    gen_num: int        # 1, 4
    seed: int
    t_high_idx: int     # 0 -> t=981
    t_low_idx: int      # -1 -> t=1, -3 -> t=41
    expected_t_high: int
    expected_t_low: int
    shard_size: int
    max_prompts: Optional[int]
    num_inference_steps: int = 50
    preset: str = "paper"
    mode: str = "x,c|x"
    normalization: str = "none"
    score_mode: str = "exact"
    dtype: str = "bfloat16"
    prediction_type: str = "auto"
    save_raw_pred: bool = True
    save_unet_outputs: bool = True
    patch_size: int = 8

    def job_name(self, attempt: int = 1) -> str:
        return f"{self.phase}_{self.model}_n{self.gen_num}_s{self.seed}_L{self.expected_t_low}_try{attempt:02d}"

    def config_payload(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "model": self.model,
            "gen_num": self.gen_num,
            "seed": self.seed,
            "t_high_idx": self.t_high_idx,
            "t_low_idx": self.t_low_idx,
            "expected_t_high": self.expected_t_high,
            "expected_t_low": self.expected_t_low,
            "shard_size": self.shard_size,
            "max_prompts": self.max_prompts,
            "num_inference_steps": self.num_inference_steps,
            "preset": self.preset,
            "mode": self.mode,
            "normalization": self.normalization,
            "score_mode": self.score_mode,
            "dtype": self.dtype,
            "prediction_type": self.prediction_type,
            "save_raw_pred": self.save_raw_pred,
            "save_unet_outputs": self.save_unet_outputs,
        }

    def config_hash(self) -> str:
        return canonical_hash(self.config_payload(), length=12)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["config_hash"] = self.config_hash()
        d["default_job_name"] = self.job_name(1)
        return d


def build_gpu_queue() -> List[JobSpec]:
    """Build the exact ordered GPU job queue from Night01_Agent.md Section 3."""
    queue: List[JobSpec] = []

    # Phase S: Smoke tests (4 small jobs, 16 per class, shard_size=7)
    for model in ("sd20", "sd14"):
        for gen_num in (1, 4):
            queue.append(
                JobSpec(
                    job_key=f"S_{model}_n{gen_num}_s42_L1",
                    phase="S",
                    model=model,
                    gen_num=gen_num,
                    seed=42,
                    t_high_idx=0,
                    t_low_idx=-1,
                    expected_t_high=981,
                    expected_t_low=1,
                    shard_size=7,
                    max_prompts=16,
                )
            )

    # Phase A: Main Table 1 reproduction (12 jobs: seed outer loop, sd20/1, sd20/4, sd14/1, sd14/4)
    for seed in (42, 51, 53):
        for model, gen_num in (("sd20", 1), ("sd20", 4), ("sd14", 1), ("sd14", 4)):
            queue.append(
                JobSpec(
                    job_key=f"A_{model}_n{gen_num}_s{seed}_L1",
                    phase="A",
                    model=model,
                    gen_num=gen_num,
                    seed=seed,
                    t_high_idx=0,
                    t_low_idx=-1,
                    expected_t_high=981,
                    expected_t_low=1,
                    shard_size=32,
                    max_prompts=None,
                )
            )

    # Phase D: Timestep & upstream decomposition (6 jobs: sd20 all 3 seeds first, then sd14)
    for model in ("sd20", "sd14"):
        for seed in (42, 51, 53):
            queue.append(
                JobSpec(
                    job_key=f"D_{model}_n1_s{seed}_L41",
                    phase="D",
                    model=model,
                    gen_num=1,
                    seed=seed,
                    t_high_idx=0,
                    t_low_idx=-3,
                    expected_t_high=981,
                    expected_t_low=41,
                    shard_size=32,
                    max_prompts=None,
                )
            )

    # Phase E: New noise seeds replication for SD20 (6 jobs: seeds 101, 103, 107; n=1, 4)
    for seed in (101, 103, 107):
        for gen_num in (1, 4):
            queue.append(
                JobSpec(
                    job_key=f"E_sd20_n{gen_num}_s{seed}_L1",
                    phase="E",
                    model="sd20",
                    gen_num=gen_num,
                    seed=seed,
                    t_high_idx=0,
                    t_low_idx=-1,
                    expected_t_high=981,
                    expected_t_low=1,
                    shard_size=32,
                    max_prompts=None,
                )
            )

    return queue


def build_plan_dict(
    root_dir: Path,
    start_utc: str,
    deadline_utc: str,
    budget_hours: float,
    provenance_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    queue = build_gpu_queue()
    return {
        "schema_version": PLAN_SCHEMA_VERSION,
        "root_dir": str(root_dir),
        "start_utc": start_utc,
        "deadline_utc": deadline_utc,
        "budget": {**BUDGET_DEFAULTS, "budget_hours": float(budget_hours)},
        "formulas": {
            "combined_score": "M = N + gamma * C (raw scale, no z-score)",
            "sd14_gamma": 2.0,
            "sd20_gamma": 0.1,
            "ablation_variants_all": ["N", "C", "-C", "N+gamma*C", "N-gamma*C", "raw_combined", "raw_N", "raw_C"],
            "ablation_variants_sd20_extra": ["N-2C", "N+2C"],
            "primary_exploratory_contrast": "SD20 n=4: (N - 2*C) vs N (data-inspired from prior n=1 observation)",
            "secondary_exploratory_contrast": "SD20 n=4: (N - 2*C) vs (N + 0.1*C)",
            "spatial_P": "mean over n of max over non-overlapping 8x8 latent patches of low-t cosine map",
            "spatial_Q": "mean over n of min over non-overlapping 8x8 latent patches of low-t cosine map",
            "spatial_range": "P - Q",
            "cross_t_T": "mean over n of F.cosine_similarity(s_delta_high.flatten(1), s_delta_low.flatten(1), dim=1)",
            "spatial_replacement_contrast": "(N + gamma*P) vs (N + gamma*C)",
            "time_factorial_2x2": {
                "delta_time_exact": "Y(41, exact) - Y(1, exact)",
                "delta_score_L1": "Y(1, upstream_pipe) - Y(1, exact)",
                "interaction": "(Y(41, upstream_pipe) - Y(1, upstream_pipe)) - (Y(41, exact) - Y(1, exact))",
            },
        },
        "model_specs": MODEL_EXPECTED_SPECS,
        "paper_table1_ref": PAPER_TABLE1_REF,
        "parity_thresholds": PARITY_THRESHOLDS,
        "paper_diagnostic_thresholds": PAPER_DIAGNOSTIC_THRESHOLDS,
        "bootstrap_config": BOOTSTRAP_CONFIG,
        "gpu_queue": [j.to_dict() for j in queue],
        "counts": {
            "S_jobs": sum(1 for j in queue if j.phase == "S"),
            "A_jobs": sum(1 for j in queue if j.phase == "A"),
            "D_jobs": sum(1 for j in queue if j.phase == "D"),
            "E_jobs": sum(1 for j in queue if j.phase == "E"),
            "A_prompt_seed_n_records": 10314,
            "A_total_noise_samples": 25785,
        },
        "provenance_summary": provenance_summary or {},
    }


def write_plan_with_hash(plan_dict: Dict[str, Any], root_dir: Path) -> str:
    plan_path = root_dir / "plan.json"
    atomic_write_json(plan_path, plan_dict)
    digest = sha256_file(plan_path)
    (root_dir / "plan.sha256").write_text(f"{digest}  plan.json\n", encoding="utf-8")
    return digest
