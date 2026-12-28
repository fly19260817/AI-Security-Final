"""Comprehensive unit tests for Night05 covering all §1.3 edge cases, leakage checks, fast/naive bootstrap parity, and tamper detection."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from experiments.night05.common import (
    atomic_write_json,
    block_seeds,
    cluster_prompt_families,
    strict_load_json,
    tensor_col_hashes_np,
)
from experiments.night05.metrics import (
    _weighted_strict_tpr_presorted,
    calibrate_conservative_quantile_threshold,
    compute_auc_exact,
    compute_binary_summary,
    crossed_block_family_bootstrap_tpr,
    evaluate_fixed_threshold_unlabeled,
    precompute_sorted_roc_struct,
    spearman_corr,
)
from experiments.night05.models_pr import (
    apply_p_correction,
    extract_rn_features_single_col,
    fit_ridge_std,
    predict_ridge_std,
)


def test_boundary_ties_and_all_equal_scores() -> None:
    y = np.array([1, 1, 0, 0, 0, 0], dtype=np.int64)
    # All equal scores -> AUC=0.5, strict TPR@1% (max_fp=0) must be 0.0 because tie group has 4 FPs
    s_eq = np.ones(6, dtype=np.float64)
    bm = compute_binary_summary(y, s_eq, target_fpr=0.01)
    assert abs(bm["auc"] - 0.5) < 1e-12
    assert bm["max_fp"] == 0
    assert bm["tp"] == 0 and bm["fp"] == 0 and bm["predict_none"] is True

    # Boundary tie: 1 pos and 1 neg tied at top -> cannot accept without 1 FP when max_fp=0
    s_tie = np.array([5.0, 4.0, 5.0, 1.0, 1.0, 1.0], dtype=np.float64)
    bm2 = compute_binary_summary(y, s_tie, target_fpr=0.01)
    assert bm2["max_fp"] == 0 and bm2["tp"] == 0 and bm2["fp"] == 0
    # At 25% FPR (max_fp=1), accepting top tie group gives tp=1, fp=1, and then 4.0 gives tp=2, fp=1
    bm3 = compute_binary_summary(y, s_tie, target_fpr=0.25)
    assert bm3["max_fp"] == 1 and bm3["tp"] == 2 and bm3["fp"] == 1


def test_strict_fpr_integer_cap_and_fixed_threshold_strict_gt() -> None:
    # 300 negatives -> 1% max_fp = 3; 299 negatives -> 1% max_fp = 2
    y300 = np.concatenate([np.ones(50, dtype=np.int64), np.zeros(300, dtype=np.int64)])
    s300 = np.arange(350, dtype=np.float64)
    bm = compute_binary_summary(y300, s300, target_fpr=0.01)
    assert bm["max_fp"] == 3 and bm["fp"] <= 3

    # Fixed threshold conservative quantile: m=500, alpha=0.01 -> k=5, strict '>'
    cal = np.arange(1, 501, dtype=np.float64)  # 5th largest is 496.0
    th_info = calibrate_conservative_quantile_threshold(cal, alpha=0.01)
    assert th_info["k_order_stat"] == 5 and th_info["threshold"] == 496.0
    # Score exactly equal to threshold (496.0) MUST NOT alert (strict '>')
    ev = evaluate_fixed_threshold_unlabeled(np.array([495.9, 496.0, 496.0001]), th_info["threshold"], th_info["predict_none"])
    assert ev["n_alerts"] == 1 and abs(ev["alert_rate"] - 1.0 / 3.0) < 1e-12

    # k=0 when m=50, alpha=0.01 -> predict_none=True, 0 alerts
    th0 = calibrate_conservative_quantile_threshold(np.arange(50, dtype=np.float64), alpha=0.01)
    assert th0["k_order_stat"] == 0 and th0["predict_none"] is True
    ev0 = evaluate_fixed_threshold_unlabeled(np.array([1e9, 2e9]), th0["threshold"], th0["predict_none"])
    assert ev0["n_alerts"] == 0


def test_correction_direction_and_constant_shift_invariance() -> None:
    # If prompt has higher predicted normal response mu_hat > mu0, P-Ridge MUST subtract positive offset (lowering score)
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]], dtype=np.float64)
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    m = fit_ridge_std(X, y, alpha=0.001)
    p_bundle = {"variants": {"P_Ridge": {"model": m, "mu0": 3.0, "clip_lo": 1.0, "clip_hi": 5.0, "strength": 1.0}}}
    raw_n = np.array([5.0, 5.0])
    sc, off = apply_p_correction(raw_n, None, np.array([[1.0], [5.0]]), p_bundle, "P_Ridge", gamma=0.1)
    assert off[1] > 0 and off[0] < 0
    assert sc[1] < raw_n[1] and sc[0] > raw_n[0]

    # Constant shift invariance: adding +10 to all scores & recalibrating preserves exact ROC & fixed-threshold alerts
    y_bin = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    s_base = np.array([9.0, 8.0, 3.0, 7.0, 6.0, 5.0, 4.0, 2.0, 1.0, 0.5])
    bm1 = compute_binary_summary(y_bin, s_base, 0.10)
    bm2 = compute_binary_summary(y_bin, s_base + 10.0, 0.10)
    assert bm1["tp"] == bm2["tp"] and abs(bm1["auc"] - bm2["auc"]) < 1e-12


def test_j2_anchor_mean_shift_rank_invariance() -> None:
    # Subtracting fixed per-anchor offset changes mean by identical constant across all columns -> rank invariant!
    rng = np.random.default_rng(42)
    A = rng.normal(1.5, 0.2, size=(16, 8))
    off = rng.normal(0.0, 0.1, size=(16, 1))
    m_raw = A.mean(axis=0)
    m_shift = (A - off).mean(axis=0)
    assert np.allclose(m_raw - m_shift, off.mean(), atol=1e-12)
    assert np.array_equal(np.argsort(m_raw), np.argsort(m_shift))


def test_zero_variance_and_constant_spearman() -> None:
    assert spearman_corr([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    X = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]], dtype=np.float64)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    m = fit_ridge_std(X, y, alpha=0.01)
    assert m["active_mask"] == [False, True]
    pred = predict_ridge_std(m, X)
    assert np.all(np.isfinite(pred))


def test_fast_vs_naive_crossed_bootstrap_20_cases() -> None:
    """Night05 §10.5: verify pre-sorted tie-compressed weighted ROC against naive expanded ROC on 20 fixed cases."""
    rng = np.random.default_rng(20261229)
    for case in range(20):
        n_pos, n_neg = 40, 120
        y = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])
        # Deliberately inject ties by rounding to 2 decimals
        s = np.round(rng.normal(0.0, 1.0, size=n_pos + n_neg) + 0.8 * y, 2)
        w = rng.integers(0, 4, size=n_pos + n_neg)
        if w[y == 1].sum() == 0 or w[y == 0].sum() == 0:
            w[0] = 1
            w[-1] = 1
        struct = precompute_sorted_roc_struct(y, s)
        fast_tpr = _weighted_strict_tpr_presorted(*struct, w, target_fpr=0.05)
        # Naive expansion
        y_exp = np.repeat(y, w)
        s_exp = np.repeat(s, w)
        naive_tpr = compute_binary_summary(y_exp, s_exp, target_fpr=0.05)["strict_tpr"]
        assert abs(fast_tpr - naive_tpr) < 1e-12, f"Case {case}: fast={fast_tpr} vs naive={naive_tpr}"


def test_family_clustering_and_no_duplicate_seeds() -> None:
    texts = [
        "a red cat sitting on a wooden table near window",
        "A red cat sitting on a wooden table near window!",  # NFKC/norm near-dup
        "completely different mountain landscape at sunset",
    ]
    fams = cluster_prompt_families(texts, jaccard_th=0.85)
    assert fams[0] == fams[1] and fams[0] != fams[2]

    s0 = block_seeds("main_confirm", 0, 8)
    s1 = block_seeds("main_confirm", 1, 8)
    assert len(set(s0) & set(s1)) == 0
    assert s0[0] == 530000 and s1[0] == 530100


def test_duplicate_xT_hash_and_strict_json_rejection() -> None:
    x = np.ones((2, 4, 8, 8), dtype=np.float32)
    h = tensor_col_hashes_np(x)
    assert h[0] == h[1]  # duplicate detector catches identical tensors

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bad.json"
        try:
            atomic_write_json(p, {"v": float("nan")})
            raise AssertionError("Should reject NaN in strict JSON")
        except ValueError:
            pass


def run_all_tests() -> None:
    tests = [
        test_boundary_ties_and_all_equal_scores,
        test_strict_fpr_integer_cap_and_fixed_threshold_strict_gt,
        test_correction_direction_and_constant_shift_invariance,
        test_j2_anchor_mean_shift_rank_invariance,
        test_zero_variance_and_constant_spearman,
        test_fast_vs_naive_crossed_bootstrap_20_cases,
        test_family_clustering_and_no_duplicate_seeds,
        test_duplicate_xT_hash_and_strict_json_rejection,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} NIGHT05 UNIT TESTS PASSED.")


if __name__ == "__main__":
    run_all_tests()
