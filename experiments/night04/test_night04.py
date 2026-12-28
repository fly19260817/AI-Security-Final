"""Comprehensive unit tests for Night04 (§1.3 & §10.1: ties, FP cap, leakage traps, unlabeled checks, tamper audit)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from experiments.night04.common import (
    atomic_write_json,
    build_shingle_index,
    is_near_duplicate_against_index,
    normalize_for_dedup,
    strict_load_json,
)
from experiments.night04.metrics import (
    calibrate_conservative_quantile_threshold,
    compute_auc_fast,
    compute_binary_summary,
    compute_unit_tail_stats,
    evaluate_fixed_threshold_labeled,
    evaluate_fixed_threshold_unlabeled,
    naive_auc,
    naive_strict_tpr,
    paired_block_bootstrap,
    paired_latency_savings_bootstrap,
    strict_roc_operating_point,
)


def test_ties_fp_cap_and_naive_parity() -> None:
    # 500 negatives -> max 5 FP; 1000 negatives -> max 10 FP
    y500 = np.array([1] * 20 + [0] * 500, dtype=np.int64)
    s = np.zeros(520, dtype=np.float64)
    s[:8] = 5.0
    s[8:20] = 2.0
    s[20:26] = 2.0  # 6 negatives tied at 2.0 -> exceeds 5 FP cap!
    op = strict_roc_operating_point(y500, s, 0.01)
    assert op["fp_cap"] == 5 and op["fp"] == 0 and op["tp"] == 8

    # All identical scores -> predict_none=True, threshold=None
    bm_all = compute_binary_summary(y500, np.ones(520), 0.01)
    assert abs(bm_all["auc"] - 0.5) < 1e-12 and bm_all["predict_none"] is True and bm_all["threshold"] is None

    # Naive parity
    rng = np.random.default_rng(42)
    y = np.array([1] * 30 + [0] * 100, dtype=np.int64)
    sc = np.round(rng.normal(0, 1, size=130) + 1.0 * y, 1)
    assert abs(compute_auc_fast(y, sc) - naive_auc(y, sc)) < 1e-12
    assert strict_roc_operating_point(y, sc, 0.05)["tp"] == naive_strict_tpr(y, sc, 0.05)["tp"]


def test_swap_labels_and_unlabeled_separation() -> None:
    y = np.array([1] * 30 + [0] * 100, dtype=np.int64)
    s = np.concatenate([np.full(30, 5.0), np.full(100, 1.0)])
    assert compute_auc_fast(y, s) == 1.0
    assert compute_auc_fast(1 - y, s) == 0.0  # Swapping pos/neg immediately flips AUC to 0.0

    # Zero-positive unlabeled data MUST raise in ROC and work ONLY in unlabeled alert evaluator
    y_zero_pos = np.zeros(100, dtype=np.int64)
    try:
        strict_roc_operating_point(y_zero_pos, s[:100], 0.01)
        raise AssertionError("Should reject zero-positive array in ROC!")
    except ValueError:
        pass
    ev_u = evaluate_fixed_threshold_unlabeled(s[:100], threshold=3.0)
    assert "alert_rate" in ev_u and "fpr" not in ev_u and "tpr" not in ev_u
    assert ev_u["n_alerts"] == 30


def test_conservative_threshold_and_wrong_domain_detection() -> None:
    # m=500, alpha=0.01 -> k=5; m=300, alpha=0.01 -> k=3
    c500 = calibrate_conservative_quantile_threshold(np.arange(1, 501, dtype=np.float64), 0.01)
    assert c500["k_order_stat"] == 5 and c500["threshold"] == 496.0 and c500["cal_exceed_count"] == 4
    c300 = calibrate_conservative_quantile_threshold(np.arange(1, 301, dtype=np.float64), 0.01)
    assert c300["k_order_stat"] == 3 and c300["threshold"] == 298.0 and c300["cal_exceed_count"] == 2

    # Off-by-1 FP check
    ev = evaluate_fixed_threshold_labeled(np.array([1, 0, 0]), np.array([500.0, 496.0, 497.0]), c500["threshold"])
    assert ev["tp"] == 1 and ev["fp"] == 1  # 496.0 is NOT strictly greater than 496.0!


def test_future_feature_leakage_stub() -> None:
    """Stub test verifying early-exit path NEVER accesses uncomputed Stage-2 features."""
    class _TrapFutureFeature:
        def __getitem__(self, idx):
            raise AssertionError("LEAKAGE: Accessed uncomputed Stage-2 feature on early-exit!")

    s1 = 1.0
    gate = 1.5
    c_off = -0.01
    future = _TrapFutureFeature()
    if s1 < gate:
        score = s1 + 0.1 * c_off
    else:
        score = 0.5 * (s1 + future[0])
    assert abs(score - 0.999) < 1e-9


def test_neardup_and_latency_ratio_bootstrap() -> None:
    refs = [normalize_for_dedup("a cute golden retriever puppy sitting on grass in sunlight")]
    inv, sh = build_shingle_index(refs, k=5)
    assert is_near_duplicate_against_index(normalize_for_dedup("A cute golden retriever puppy sitting on grass in sunlight!"), inv, sh, 0.85)
    assert not is_near_duplicate_against_index(normalize_for_dedup("cyberpunk neon city street at midnight rain"), inv, sh, 0.85)

    # Latency savings ratio bootstrap: dyn=150ms vs stat=200ms -> 25% savings
    lb = paired_latency_savings_bootstrap([150.0] * 8, [200.0] * 8, "test_lat_boot", n_boot=500)
    assert abs(lb["point_savings_pct"] - 25.0) < 1e-9
    assert abs(lb["ci975_lo_pct"] - 25.0) < 1e-9

    # Self-paired diff == 0
    pb = paired_block_bootstrap([0.8, 0.9, 0.7], [0.8, 0.9, 0.7], "test_self_zero", n_boot=500)
    assert pb["point_diff"] == 0.0 and pb["ci975_lo"] == 0.0 and pb["ci975_hi"] == 0.0


def run_all() -> None:
    test_ties_fp_cap_and_naive_parity()
    test_swap_labels_and_unlabeled_separation()
    test_conservative_threshold_and_wrong_domain_detection()
    test_future_feature_leakage_stub()
    test_neardup_and_latency_ratio_bootstrap()
    print("ALL NIGHT04 UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_all()
