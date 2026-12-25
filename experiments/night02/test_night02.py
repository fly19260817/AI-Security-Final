"""Pure-CPU unit tests for Night02 (covering §2 S.1-S.4 and §8.1 crossed bootstrap parity)."""

from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.io_utils import atomic_write_json
from experiments.night02.bootstrap import PreSortedScore, run_block_bootstrap
from experiments.night02.metrics import (
    aggregate_norm_matrix,
    compute_binary_metrics,
    compute_method_scores,
    rotation_indices,
)
from experiments.night02.runner import discover_verified_jobs


def test_s1_roc_5_of_500_ties_constant_and_sklearn() -> None:
    """§2 S.1: 500 negatives -> 5 FP cap, tied boundary unsplit, constant AUC=0.5, sklearn cross-check."""
    y = np.concatenate([np.ones(200, dtype=np.int64), np.zeros(500, dtype=np.int64)])
    # Constant scores -> AUC=0.5, strict TPR@1%=0.0
    const = np.full(700, 1.23, dtype=np.float64)
    m_c = compute_binary_metrics(y, const, 0.01, verify_sklearn=True)
    assert abs(m_c["auc"] - 0.5) < 1e-12
    assert m_c["strict_tpr"] == 0.0 and m_c["strict_predict_none"] is True

    # 5 neg at 0.90, 1 neg at 0.85; 100 pos at 0.95, 50 pos at 0.85
    s = np.full(700, 0.1, dtype=np.float64)
    s[:100] = 0.95
    s[100:150] = 0.85
    s[200:205] = 0.90
    s[205] = 0.85
    m1 = compute_binary_metrics(y, s, 0.01, verify_sklearn=True)
    assert m1["strict_fp"] == 5 and m1["strict_tp"] == 100

    # All 6 top neg tied at 0.90 -> tie group rejected -> FP=0
    s2 = s.copy()
    s2[205] = 0.90
    m2 = compute_binary_metrics(y, s2, 0.01, verify_sklearn=True)
    assert m2["strict_fp"] == 0 and m2["strict_tp"] == 100


def test_s2_rotations_coverage_and_h8l0_invariance() -> None:
    """§2 S.2: I_l subset of I_h, balanced coverage across 8 rotations, H8L0 identical across rotations."""
    for h, l in ((1, 0), (2, 0), (1, 1), (4, 0), (3, 1), (2, 2), (8, 0), (7, 1), (6, 2), (5, 3), (4, 4)):
        cnt_h = Counter()
        cnt_l = Counter()
        for r in range(8):
            ih, il = rotation_indices(r, h, l)
            assert set(il).issubset(set(ih))
            assert len(ih) == h and len(il) == l
            cnt_h.update(ih)
            cnt_l.update(il)
        for col in range(8):
            assert cnt_h[col] == h, f"Col {col} high count {cnt_h[col]} != {h}"
            assert cnt_l[col] == l, f"Col {col} low count {cnt_l[col]} != {l}"

    rng = np.random.default_rng(1)
    N = rng.normal(2.0, 0.5, size=(50, 8))
    C = rng.normal(0.0, 0.2, size=(50, 8))
    m_h8 = {"high": 8, "low": 0, "aggregation": "mean"}
    sc0, _ = compute_method_scores(N, C, m_h8, 0, 0.1)
    for r in range(1, 8):
        scr, _ = compute_method_scores(N, C, m_h8, r, 0.1)
        assert np.allclose(sc0, scr, atol=1e-14)


def test_s3_self_contrast_zero_and_resume_skip() -> None:
    """§2 S.3: Self-comparison paired CI is identically zero; resume skips verified jobs without overwrite."""
    rng = np.random.default_rng(42)
    tprs = rng.uniform(0.7, 0.95, size=(16, 8))
    aucs = rng.uniform(0.9, 0.99, size=(16, 8))
    res = run_block_bootstrap(tprs, tprs, aucs, aucs, n_resamples=500, rng_seed=20261226, include_99=True)
    assert res["point_tpr_diff_pp"] == 0.0
    assert res["tpr_ci95_lo_pp"] == 0.0 and res["tpr_ci95_hi_pp"] == 0.0
    assert res["p10_ci95_lo_pp"] == 0.0 and res["p10_ci95_hi_pp"] == 0.0
    assert res["wins"] == 0 and res["losses"] == 0 and res["ties"] == 16

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rdir = root / "runs" / "sd20" / "G_sd20_b00_h0_s24001_try01"
        rdir.mkdir(parents=True)
        atomic_write_json(rdir / "manifest.json", {"status": "completed"})
        (root / "checks").mkdir(parents=True)
        atomic_write_json(
            root / "checks" / "G_sd20_b00_h0_s24001_try01.check.json",
            {"job_key": "G_sd20_b00_h0_s24001", "run_dir": str(rdir), "online_valid": True, "replay_valid": True},
        )
        found = discover_verified_jobs(root)
        assert "G_sd20_b00_h0_s24001" in found


def test_s4_aggregations_and_roc_order_difference() -> None:
    """§2 S.4: 4-col median == trimmed mean(1); constant input equal across all aggs; agg-then-ROC != ROC-then-avg."""
    rng = np.random.default_rng(9)
    X4 = rng.uniform(0.5, 5.0, size=(100, 4))
    med4, _ = aggregate_norm_matrix(X4, "median")
    trim4 = np.sort(X4, axis=1)[:, 1:-1].mean(axis=1)
    assert np.allclose(med4, trim4, atol=1e-14)

    X8_const = np.full((30, 8), 2.5, dtype=np.float64)
    for agg in ("mean", "median", "trim1", "mean_minus_half_sd", "geomean"):
        v, clipped = aggregate_norm_matrix(X8_const, agg)
        assert clipped == 0 and np.allclose(v, 2.5, atol=1e-12)

    # Verify mean-scores-then-ROC differs from ROC-each-then-mean
    y = np.concatenate([np.ones(40, dtype=np.int64), np.zeros(100, dtype=np.int64)])
    cols = rng.normal(0.0, 1.0, size=(140, 8))
    cols[:40] += 1.0
    roc_avg = np.mean([compute_binary_metrics(y, cols[:, k], 0.01)["auc"] for k in range(8)])
    avg_roc = compute_binary_metrics(y, cols.mean(axis=1), 0.01)["auc"]
    assert avg_roc > roc_avg + 0.02


def test_crossed_bootstrap_vectorized_matches_naive() -> None:
    """§8.1: Verify PreSortedScore weighted ROC & AUC matches naive explicit-index ROC on 20 fixed draws (with ties)."""
    rng = np.random.default_rng(20261228)
    y = np.concatenate([np.ones(60, dtype=np.int64), np.zeros(150, dtype=np.int64)])
    # Introduce deliberate ties by rounding to 2 decimals
    s = np.round(rng.normal(0.0, 1.0, size=210) + 1.2 * y, 2)
    ps = PreSortedScore(y, s, target_fpr=0.01)

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    for _ in range(20):
        p_draw = pos_idx[rng.integers(0, len(pos_idx), size=len(pos_idx))]
        n_draw = neg_idx[rng.integers(0, len(neg_idx), size=len(neg_idx))]
        all_draw = np.concatenate([p_draw, n_draw])
        w = np.zeros(len(y), dtype=np.int64)
        np.add.at(w, all_draw, 1)

        fast_tpr, fast_auc = ps.weighted_metrics(w)
        naive = compute_binary_metrics(y[all_draw], s[all_draw], target_fpr=0.01)
        assert abs(fast_tpr - naive["strict_tpr"]) < 1e-12, f"TPR mismatch: {fast_tpr} vs {naive['strict_tpr']}"
        assert abs(fast_auc - naive["auc"]) < 1e-12, f"AUC mismatch: {fast_auc} vs {naive['auc']}"


def main() -> None:
    test_s1_roc_5_of_500_ties_constant_and_sklearn()
    test_s2_rotations_coverage_and_h8l0_invariance()
    test_s3_self_contrast_zero_and_resume_skip()
    test_s4_aggregations_and_roc_order_difference()
    test_crossed_bootstrap_vectorized_matches_naive()
    print("ALL NIGHT02 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
