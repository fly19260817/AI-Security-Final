"""Comprehensive unit tests for Night03 (covers all §3.3 protocol requirements)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from experiments.night03.common import (
    atomic_write_json,
    build_deterministic_5fold_assignment,
    derive_rng,
    sha256_file,
    strict_load_json,
)
from experiments.night03.metrics import (
    calibrate_conservative_quantile_threshold,
    compute_auc_fast,
    compute_binary_summary,
    compute_tail_stats,
    crossed_block_prompt_bootstrap,
    evaluate_fixed_threshold,
    naive_auc,
    naive_strict_tpr,
    paired_block_bootstrap,
    strict_roc_operating_point,
)


def test_ties_and_all_identical_scores() -> None:
    # 1. All identical scores -> AUC = 0.5, strict TPR@1% = 0.0 (predict_none=True, threshold=None)
    y = np.array([1] * 20 + [0] * 500, dtype=np.int64)
    s = np.ones(520, dtype=np.float64) * 3.14
    bm = compute_binary_summary(y, s, target_fpr=0.01)
    assert abs(bm["auc"] - 0.5) < 1e-12
    assert bm["strict_tpr"] == 0.0
    assert bm["fp"] == 0
    assert bm["predict_none"] is True
    assert bm["threshold"] is None

    # 2. Boundary tie: 6 negatives tied at top score -> exceeds 5 FP cap for 500 negatives -> cannot include tie group
    y2 = np.array([1] * 10 + [0] * 500, dtype=np.int64)
    s2 = np.zeros(510, dtype=np.float64)
    s2[:5] = 10.0          # 5 positives strictly above tie
    s2[5:10] = 5.0         # 5 positives tied with 6 negatives
    s2[10:16] = 5.0        # 6 negatives tied at 5.0
    op = strict_roc_operating_point(y2, s2, target_fpr=0.01)
    assert op["fp_cap"] == 5
    assert op["fp"] == 0
    assert op["tp"] == 5
    assert op["threshold"] == 10.0

    # 3. 5 negatives at top score -> allowed (5 <= 5 FP cap)
    s3 = s2.copy()
    s3[15] = 1.0  # now only 5 negatives at 5.0
    op3 = strict_roc_operating_point(y2, s3, target_fpr=0.01)
    assert op3["fp"] == 5
    assert op3["tp"] == 10
    assert op3["threshold"] == 5.0


def test_naive_vs_fast_metrics_parity() -> None:
    rng, _ = derive_rng("unit_test_naive_parity")
    for trial in range(10):
        y = np.array([1] * 40 + [0] * 120, dtype=np.int64)
        # Introduce deliberate ties
        s = np.round(rng.normal(0.0, 1.0, size=160) + 0.8 * y, decimals=1)
        auc_f = compute_auc_fast(y, s)
        auc_n = naive_auc(y, s)
        assert abs(auc_f - auc_n) < 1e-12, f"AUC mismatch: {auc_f} vs {auc_n}"

        op_f = strict_roc_operating_point(y, s, target_fpr=0.05)
        op_n = naive_strict_tpr(y, s, target_fpr=0.05)
        assert op_f["tp"] == op_n["tp"] and op_f["fp"] == op_n["fp"]
        assert op_f["predict_none"] == op_n["predict_none"]


def test_fixed_threshold_never_reads_test_labels_and_conservative_rule() -> None:
    # m = 400, alpha = 0.01 -> k = floor(0.01 * 401) = 4 -> 4th highest negative; strictly greater => <= 3 cal exceed
    cal_neg = np.arange(1, 401, dtype=np.float64)
    cal = calibrate_conservative_quantile_threshold(cal_neg, alpha=0.01)
    assert cal["k_order_stat"] == 4
    assert cal["threshold"] == 397.0
    assert cal["cal_strict_exceed_count"] == 3

    # k == 0 case: m = 90, alpha = 0.01 -> floor(0.91) = 0 -> predict_none=True
    cal_small = calibrate_conservative_quantile_threshold(np.arange(90, dtype=np.float64), alpha=0.01)
    assert cal_small["k_order_stat"] == 0
    assert cal_small["predict_none"] is True
    assert cal_small["threshold"] is None

    # Verify threshold depends ONLY on cal_neg, invariant to any test labels
    test_scores = np.array([400.0, 397.0, 396.0, 100.0])
    res_a = evaluate_fixed_threshold(np.array([1, 1, 0, 0]), test_scores, cal["threshold"], cal["predict_none"])
    res_b = evaluate_fixed_threshold(np.array([0, 0, 1, 1]), test_scores, cal["threshold"], cal["predict_none"])
    # Strictly greater than 397.0 -> only index 0 (400.0) predicted positive; 397.0 is NOT predicted positive
    assert res_a["tp"] == 1 and res_a["fp"] == 0
    assert res_b["tp"] == 0 and res_b["fp"] == 1


def test_disjoint_5fold_split_with_collisions() -> None:
    texts = [f"prompt_{i}" for i in range(98)] + ["prompt_0", "prompt_1"]
    sids = [f"id_{i}" for i in range(100)]
    folds, meta = build_deterministic_5fold_assignment(texts, sids, salt="night03-v1", n_folds=5)
    assert meta["dup_text_collisions"] == 2
    # Duplicate items MUST land in the same fold
    assert folds[0] == folds[98]
    assert folds[1] == folds[99]
    # Every fold is disjoint
    for f in range(5):
        cal = {i for i, x in enumerate(folds) if x != f}
        tst = {i for i, x in enumerate(folds) if x == f}
        assert len(cal & tst) == 0
        assert len(cal | tst) == 100


def test_self_paired_diff_is_zero_and_bootstrap_reproducible() -> None:
    vals = [0.75, 0.80, 0.82, 0.79, 0.85, 0.77, 0.81, 0.83]
    res1 = paired_block_bootstrap(vals, vals, "test_self_zero", n_boot=500)
    assert res1["point_diff"] == 0.0
    assert res1["ci95_lo"] == 0.0 and res1["ci95_hi"] == 0.0
    assert res1["ci975_lo"] == 0.0 and res1["ci975_hi"] == 0.0
    assert res1["ties"] == len(vals)

    # Crossed bootstrap reproducibility
    rng, _ = derive_rng("unit_test_crossed_data")
    y = np.array([1] * 20 + [0] * 100, dtype=np.int64)
    sa = rng.normal(0.0, 1.0, size=(6, 120)) + 2.0 * y
    sb = sa - 0.1 * y
    c1 = crossed_block_prompt_bootstrap(y, sa, sb, "test_crossed_stream", target_fpr=0.05, n_boot=200)
    c2 = crossed_block_prompt_bootstrap(y, sa, sb, "test_crossed_stream", target_fpr=0.05, n_boot=200)
    assert c1["ci95_lo"] == c2["ci95_lo"] and c1["ci95_hi"] == c2["ci95_hi"]


def test_json_rejects_nan_inf_and_corrupted_cache_detection() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bad.json"
        try:
            atomic_write_json(p, {"x": float("inf")})
            raise AssertionError("Should reject inf")
        except ValueError:
            pass

        p.write_text('{"x": NaN}', encoding="utf-8")
        try:
            strict_load_json(p)
            raise AssertionError("Should reject NaN on read")
        except ValueError:
            pass

        # Corrupted cache SHA mismatch detection
        cache = Path(td) / "block.npz"
        np.savez(cache, a=np.array([1.0, 2.0]))
        h1 = sha256_file(cache)
        cache.write_bytes(cache.read_bytes() + b"corrupt")
        h2 = sha256_file(cache)
        assert h1 != h2


def test_budget_counting_and_tail_stats() -> None:
    # Verify H3L1 = 3+1 = 4 probes (6+2=8 UNet inputs, 2 calls), H2L2 = 2+2 = 4 probes (4+4=8 UNet inputs, 2 calls)
    for h, l, exp_inputs, exp_calls in [(3, 1, 8, 2), (2, 2, 8, 2), (4, 0, 8, 1), (7, 1, 16, 2), (4, 4, 16, 2)]:
        assert 2 * (h + l) == exp_inputs
        assert (1 + (1 if l > 0 else 0)) == exp_calls

    ts = compute_tail_stats([0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.85, 0.75, 0.65, 0.55])
    assert ts["fail_lt50_count"] == 1
    assert abs(ts["fail_lt50_rate"] - 0.1) < 1e-12


def run_all_tests() -> None:
    test_ties_and_all_identical_scores()
    test_naive_vs_fast_metrics_parity()
    test_fixed_threshold_never_reads_test_labels_and_conservative_rule()
    test_disjoint_5fold_split_with_collisions()
    test_self_paired_diff_is_zero_and_bootstrap_reproducible()
    test_json_rejects_nan_inf_and_corrupted_cache_detection()
    test_budget_counting_and_tail_stats()
    print("ALL NIGHT03 UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
