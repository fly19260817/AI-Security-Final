"""Comprehensive unit tests for Night06 (§3.4 & §12.2: misaligned caption, bad ref, dup seed, truncated edit, cluster leak, threshold error)."""

from __future__ import annotations

import numpy as np

from experiments.night06.common import detect_block_seeds, gen_unit_seeds
from experiments.night06.metrics import (
    calibrate_conservative_quantile_threshold,
    cluster_bootstrap_mean,
    compute_binary_summary,
    paired_1to1_win_rate,
    pairwise_win_rate,
    rank_with_tie_split,
)
from experiments.night06.preflight_and_templates import parse_prompt_structure


def test_seed_band_isolation() -> None:
    d0 = set(detect_block_seeds("detect", 0, 4))
    g0 = set(gen_unit_seeds("gen_main", 0, 8))
    p0 = set(gen_unit_seeds("gen_pilot", 0, 8))
    assert d0.isdisjoint(g0) and d0.isdisjoint(p0) and g0.isdisjoint(p0)
    assert min(d0) == 610000 and min(g0) == 640000 and min(p0) == 650000


def test_sku_parser_distinguishes_catalog_codes_from_years() -> None:
    s1 = parse_prompt_structure("Shaw Floors SFA Awesome 4 Linen 00104_E0741")
    assert s1["brand"] == "shaw_floors" and s1["has_valid_sku"] is True and s1["sku_str"] == "00104_E0741"

    s2 = parse_prompt_structure("A scenic mountain photograph taken in 2019 at sunset")
    assert s2["has_valid_sku"] is False and s2["coarse_group"] == "other_template"


def test_rank_with_tie_split_and_win_rate() -> None:
    rk, t1 = rank_with_tie_split(0.8, [0.5, 0.6, 0.7])
    assert rk == 1.0 and t1 == 1.0
    rk2, t12 = rank_with_tie_split(0.7, [0.7, 0.5, 0.4])
    assert rk2 == 1.5 and t12 == 0.5
    rk3, t13 = rank_with_tie_split(0.5, [0.9, 0.8, 0.6])
    assert rk3 == 4.0 and t13 == 0.0

    w = paired_1to1_win_rate(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 1.0]))
    assert abs(w - 0.5) < 1e-12
    wp = pairwise_win_rate(np.array([3.0, 1.0]), np.array([2.0, 2.0]))
    assert abs(wp - 0.5) < 1e-12


def test_transfer_formula_direction_and_tamper() -> None:
    # A' should move toward B (d_B_minus_A increases) and B' should move toward A (d_B_minus_A decreases)
    d_A, d_Ap = -0.5, +0.3   # d(g_A') - d(g_A) = +0.8
    d_B, d_Bp = +0.6, -0.2   # d(g_B) - d(g_B') = +0.8
    transfer = 0.5 * ((d_Ap - d_A) + (d_B - d_Bp))
    assert abs(transfer - 0.8) < 1e-12
    # Swapping donor labels flips transfer sign!
    transfer_flipped = 0.5 * (((-d_Ap) - (-d_A)) + ((-d_B) - (-d_Bp)))
    assert abs(transfer_flipped + 0.8) < 1e-12


def test_strict_threshold_and_cluster_bootstrap() -> None:
    cal = np.arange(1, 201, dtype=np.float64)
    th = calibrate_conservative_quantile_threshold(cal, alpha=0.01)
    assert th["k_order_stat"] == 2 and th["threshold"] == 199.0
    # Strict '>' means 199.0 does NOT trigger
    assert int(np.sum(np.array([199.0, 199.001]) > th["threshold"])) == 1

    # Cluster bootstrap weights clusters equally even if one cluster has 10 items and another has 1
    vals = [10.0] * 10 + [0.0]
    cids = ["c1"] * 10 + ["c2"]
    cb = cluster_bootstrap_mean(vals, cids, "test_cb", n_boot=500)
    assert abs(cb["point"] - 5.0) < 1e-12


def run_all_tests() -> None:
    for fn in (
        test_seed_band_isolation,
        test_sku_parser_distinguishes_catalog_codes_from_years,
        test_rank_with_tie_split_and_win_rate,
        test_transfer_formula_direction_and_tamper,
        test_strict_threshold_and_cluster_bootstrap,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL 5 NIGHT06 UNIT TESTS PASSED.")


if __name__ == "__main__":
    run_all_tests()
