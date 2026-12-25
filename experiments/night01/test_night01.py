"""Lightweight unit tests for Night01 verification, analysis, bootstrap, and resume logic."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.evaluation import evaluate_operating_point, summarize_binary_scores
from anisotropy_mem.io_utils import atomic_torch_save, atomic_write_json, sha256_file
from experiments.night01.analysis import (
    compute_patch_stats_from_cosine_map,
    extract_job_features,
    sklearn_strict_check,
    stratified_paired_bootstrap,
)
from experiments.night01.plan import build_gpu_queue
from experiments.night01.runner import discover_verified_jobs
from experiments.night01.verify import strict_load_json
from scripts.run_detection import CACHE_SCHEMA_VERSION


def test_tied_roc_and_5_vs_6_of_500_boundary() -> None:
    """Verify tied scores at threshold are handled as a group and 5/500 vs 6/500 strict boundary."""
    n_pos, n_neg = 200, 500
    # 5 negatives at score 0.9, 1 negative at score 0.85, rest at 0.1
    nmem = np.full(n_neg, 0.1, dtype=np.float64)
    nmem[:5] = 0.90
    nmem[5] = 0.85
    # 100 positives at 0.95 (above 5 neg), 50 positives at 0.85 (tied with 6th neg), 50 at 0.2
    mem = np.full(n_pos, 0.2, dtype=np.float64)
    mem[:100] = 0.95
    mem[100:150] = 0.85

    res = summarize_binary_scores(mem, nmem)
    op_s = res["operating_points"]["strict_le"]["1%"]
    # At threshold 0.95: FP=0, TP=100; at 0.90: FP=5 (1.0%), TP=100; at 0.85: FP=6 (1.2% > 1%)!
    assert op_s["fp"] == 5 and op_s["actual_fpr"] == 0.01
    assert op_s["tp"] == 100 and abs(op_s["tpr"] - 0.5) < 1e-12

    sk_auc, sk_tpr = sklearn_strict_check(mem, nmem)
    assert abs(sk_auc - float(res["auc"])) < 1e-12
    assert abs(sk_tpr - float(op_s["tpr"])) < 1e-12

    # If all 6 top negatives are tied at 0.90, strict FPR<=1% must reject the tie group -> FP=0
    nmem_tied = np.full(n_neg, 0.1, dtype=np.float64)
    nmem_tied[:6] = 0.90
    mem_tied = np.full(n_pos, 0.2, dtype=np.float64)
    mem_tied[:100] = 0.95
    mem_tied[100:150] = 0.90
    op_t = evaluate_operating_point(
        np.concatenate([np.ones(n_pos), np.zeros(n_neg)]),
        np.concatenate([mem_tied, nmem_tied]),
        0.01,
        rule="strict_le",
    )
    assert op_t.fp == 0 and op_t.tp == 100


def test_patch_stats_constant_and_single_bright_patch() -> None:
    """Verify constant map and single-bright-patch map satisfy Q <= C <= P and mean recovery."""
    # Constant map: C = P = Q = 0.42
    cmap_const = torch.full((4, 64, 64), 0.42, dtype=torch.float32)
    c_val, p_val, q_val = compute_patch_stats_from_cosine_map(cmap_const, patch_size=8)
    assert abs(c_val - 0.42) < 1e-6
    assert abs(p_val - 0.42) < 1e-6
    assert abs(q_val - 0.42) < 1e-6

    # Single bright 8x8 patch (=1.0) on 64x64 (64 patches total), rest 0.0
    cmap_bright = torch.zeros((2, 64, 64), dtype=torch.float32)
    cmap_bright[:, 0:8, 0:8] = 1.0
    c_b, p_b, q_b = compute_patch_stats_from_cosine_map(cmap_bright, patch_size=8)
    assert abs(c_b - (1.0 / 64.0)) < 1e-6
    assert abs(p_b - 1.0) < 1e-6
    assert abs(q_b - 0.0) < 1e-6
    assert q_b <= c_b <= p_b

    # Non-divisible dims must raise
    try:
        compute_patch_stats_from_cosine_map(torch.zeros((1, 60, 64)), patch_size=8)
        raise AssertionError("Expected ValueError for non-divisible H=60")
    except ValueError:
        pass


def test_n_prefix_and_synchronized_cluster_bootstrap() -> None:
    """Verify n-prefix averaging and cross-seed synchronized cluster-aware bootstrap."""
    rng = np.random.default_rng(7)
    n_mem, n_nmem = 30, 100
    # Include a duplicate sample_id in mem and a cross-class overlap
    mem_ids = [f"m{i}" for i in range(n_mem - 1)] + ["m0"]
    nmem_ids = [f"n{i}" for i in range(n_nmem - 1)] + ["m1"]

    # Prefix consistency check on synthetic [N, 4] matrix
    mat = rng.normal(size=(n_mem, 4))
    assert np.allclose(mat[:, :1].mean(axis=1), mat[:, 0])
    assert np.allclose(mat[:, :4].mean(axis=1), mat.mean(axis=1))

    # Synchronized bootstrap across 3 seeds where A = B + 0.5 on mem -> A strictly beats B
    sa, sb = {}, {}
    for s in (42, 51, 53):
        base_m = rng.normal(1.0, 0.3, size=n_mem)
        base_n = rng.normal(0.0, 0.3, size=n_nmem)
        sb[s] = (base_m, base_n)
        sa[s] = (base_m + 0.8, base_n)

    res1 = stratified_paired_bootstrap(mem_ids, nmem_ids, sa, sb, n_resamples=200, rng_seed=20270105)
    res2 = stratified_paired_bootstrap(mem_ids, nmem_ids, sa, sb, n_resamples=200, rng_seed=20270105)
    assert res1["bootstrapped"] is True
    assert res1["n_mem_clusters"] == n_mem - 1
    assert res1["cross_class_overlap"] == 1
    assert res1["tpr_ci_low_pp"] == res2["tpr_ci_low_pp"]
    assert res1["point_auc_diff"] > 0 and res1["auc_ci_low"] > 0

    # Fewer than 3 seeds -> descriptive only
    res_partial = stratified_paired_bootstrap(mem_ids, nmem_ids, {42: sa[42]}, {42: sb[42]}, n_resamples=100)
    assert res_partial["bootstrapped"] is False and res_partial["tpr_ci_low_pp"] is None


def test_shard_tail_batch_and_id_misalignment_rejection() -> None:
    """Verify tail shard (5 prompts, shard_size=2 -> 2+2+1) extraction and ID misalignment rejection."""
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "fake_run"
        run_dir.mkdir(parents=True)
        n_prompts = 5
        ids_mem = [f"mem_{i}" for i in range(n_prompts)]
        ids_nmem = [f"nmem_{i}" for i in range(n_prompts)]

        def _make_split(split: str, ids: list[str]) -> dict:
            sdir = run_dir / "predictions" / "seed42" / split
            sdir.mkdir(parents=True, exist_ok=True)
            shards_meta = []
            for s_idx, start in enumerate(range(0, len(ids), 2)):
                sub_ids = ids[start:start + 2]
                B = len(sub_ids)
                uc_h = torch.randn(B, 2, 4, 16, 16, dtype=torch.bfloat16)
                c_h = uc_h + 0.5
                uc_l = torch.randn(B, 2, 4, 16, 16, dtype=torch.bfloat16)
                c_l = uc_l + 0.2
                xT = torch.randn(2, 4, 16, 16, dtype=torch.bfloat16)
                sp = sdir / f"shard_{s_idx:05d}.pt"
                atomic_torch_save({
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "sample_ids": sub_ids,
                    "row_indices": torch.arange(start, start + B, dtype=torch.long),
                    "uncond_high": uc_h, "cond_high": c_h,
                    "uncond_low": uc_l, "cond_low": c_l,
                    "x_T": xT, "x_T_shared": True,
                    "model_input_high_equals_x_T": True,
                    "model_input_low_equals_x_T": True,
                }, sp)
                shards_meta.append({
                    "shard_index": s_idx, "filename": sp.name, "sha256": sha256_file(sp),
                    "bytes": sp.stat().st_size, "row_start": start, "row_end": start + B,
                    "num_prompts": B, "output_shape": list(uc_h.shape),
                })
            return {"dir": f"predictions/seed42/{split}", "num_prompts": len(ids), "shards": shards_meta}

        mem_meta = _make_split("mem", ids_mem)
        nmem_meta = _make_split("nmem", ids_nmem)
        manifest = {
            "status": "completed", "model": "sd14", "preset": "paper", "score_mode": "exact",
            "mode": "x,c|x", "normalization": "none", "prediction_type": "epsilon",
            "t_high": 981, "t_low": 1, "alpha_bar_high": 0.00466, "alpha_bar_low": 0.99915,
            "gen_num": 2, "gamma_1": 2.0, "gamma_2": 1.0, "seeds": [42], "upstream_sd_ver": 1,
            "mem_sample_ids": ids_mem, "nmem_sample_ids": ids_nmem,
            "seed_files": {"42": {}},
            "predictions": {"by_seed": {"42": {"mem": mem_meta, "nmem": nmem_meta}}},
        }
        atomic_write_json(run_dir / "manifest.json", manifest)

        out_gz = Path(tmp) / "feat.csv.gz"
        stats = extract_job_features(run_dir, out_gz, patch_size=8)
        assert stats["num_rows"] == 10
        assert stats["manual_check_max_diff"] < 1e-5
        assert stats["patch_mean_vs_C_max_diff"] < 1e-5
        assert stats["q_le_c_le_p_violations"] == 0

        # Misalign sample_ids in manifest -> must reject
        manifest["mem_sample_ids"] = list(reversed(ids_mem))
        atomic_write_json(run_dir / "manifest.json", manifest)
        try:
            extract_job_features(run_dir, Path(tmp) / "feat2.csv.gz", patch_size=8)
            raise AssertionError("Expected ValueError for misaligned sample_ids")
        except ValueError:
            pass


def test_strict_json_and_resume_skip() -> None:
    """Verify strict JSON rejects NaN/Infinity and discover_verified_jobs skips passed matching jobs."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bad_json = root / "bad.json"
        bad_json.write_text('{"x": NaN}', encoding="utf-8")
        try:
            strict_load_json(bad_json)
            raise AssertionError("Expected ValueError for NaN JSON")
        except ValueError:
            pass

        queue = build_gpu_queue()
        j0 = queue[0]
        rdir = root / "runs" / j0.model / j0.job_name(1)
        rdir.mkdir(parents=True)
        atomic_write_json(rdir / "manifest.json", {"status": "completed"})
        (root / "reports").mkdir(parents=True)
        atomic_write_json(
            root / "reports" / f"{j0.job_name(1)}.check.json",
            {
                "job_key": j0.job_key,
                "config_hash": j0.config_hash(),
                "run_dir": str(rdir),
                "online_valid": True,
                "replay_valid": True,
                "passed": True,
            },
        )
        found = discover_verified_jobs(root, queue)
        assert j0.job_key in found and found[j0.job_key]["passed"] is True

        # Wrong config_hash must NOT be skipped
        atomic_write_json(
            root / "reports" / f"{j0.job_name(1)}.check.json",
            {
                "job_key": j0.job_key,
                "config_hash": "deadbeef0000",
                "run_dir": str(rdir),
                "online_valid": True,
                "replay_valid": True,
                "passed": True,
            },
        )
        assert j0.job_key not in discover_verified_jobs(root, queue)


def main() -> None:
    test_tied_roc_and_5_vs_6_of_500_boundary()
    test_patch_stats_constant_and_single_bright_patch()
    test_n_prefix_and_synchronized_cluster_bootstrap()
    test_shard_tail_batch_and_id_misalignment_rejection()
    test_strict_json_and_resume_skip()
    print("ALL NIGHT01 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
