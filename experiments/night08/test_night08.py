"""Unit tests for Night08 (Section 9.3: Route A cap/gate math, Route B 4x4 equivariance & G-identity, Route C edge cases)."""

from __future__ import annotations

import unittest

import numpy as np

from experiments.night08.common import (
    double_center_matrix,
    empirical_order_quantile,
    eval_4x4_matrix_metrics,
)
from experiments.night08.route_a import compute_cap_w_per_sample, compute_delay_w_scalar
from experiments.night08.route_c import run_c_edge_case_tests


class TestNight08Core(unittest.TestCase):
    def test_route_a_cap_gate_and_batch_independence(self) -> None:
        # Gate off -> w == 7.5 even for huge n_j; Gate on -> strictly capped per sample
        n_j = np.array([10.0, 10.0, 0.5, 0.0])
        gate = np.array([False, True, True, True])
        w = compute_cap_w_per_sample(n_j, gate, step_j=0, cap_j=2.0, K=5, w_min=0.0, p_exp=1.0)
        self.assertAlmostEqual(w[0], 7.5, places=12)
        self.assertAlmostEqual(w[1], 7.5 * 0.2, places=12)
        self.assertLessEqual(w[1] * n_j[1], 7.5 * 2.0 + 1e-9)
        self.assertAlmostEqual(w[2], 7.5, places=12)  # n_j <= cap_j -> r_j=1 -> w=7.5
        self.assertAlmostEqual(w[3], 7.5, places=12)  # zero vector -> safe

        # After K=5 -> always 7.5
        w_after = compute_cap_w_per_sample(n_j, gate, step_j=5, cap_j=2.0, K=5, w_min=0.0, p_exp=1.0)
        self.assertTrue(np.allclose(w_after, 7.5))

        # Delay schedule check
        self.assertEqual([compute_delay_w_scalar(j) for j in range(11)], [0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 3.0, 4.5, 6.0, 7.5, 7.5])

    def test_route_b_4x4_known_equivariance_and_ties(self) -> None:
        # Known strong diagonal with pi=[2, 0, 3, 1]
        pi = [2, 0, 3, 1]
        mat = np.zeros((4, 4), dtype=np.float64)
        for i, j in enumerate(pi):
            mat[i, j] = 1.0
        mm = eval_4x4_matrix_metrics(mat, pi)
        self.assertAlmostEqual(mm["top1"], 1.0, places=12)
        self.assertAlmostEqual(mm["joint_top1"], 1.0, places=12)
        self.assertAlmostEqual(mm["exact_4of4"], 1.0, places=12)

        # Row/column permutation equivariance & double-centering zero row/col sums
        rng = np.random.default_rng(42)
        raw = rng.normal(size=(4, 4))
        dc = double_center_matrix(raw)
        self.assertTrue(np.allclose(dc.sum(axis=0), 0.0, atol=1e-12))
        self.assertTrue(np.allclose(dc.sum(axis=1), 0.0, atol=1e-12))

        # Joint assignment invariance to row/col offsets
        offset = raw + np.array([[10.0], [-5.0], [3.0], [1.0]]) + np.array([[2.0, -7.0, 4.0, 9.0]])
        self.assertAlmostEqual(
            eval_4x4_matrix_metrics(raw, pi)["joint_top1"],
            eval_4x4_matrix_metrics(offset, pi)["joint_top1"],
            places=12,
        )

        # Constant (E0) matrix -> exact 0.25 random tie-split!
        mm0 = eval_4x4_matrix_metrics(np.zeros((4, 4)), pi)
        self.assertAlmostEqual(mm0["top1"], 0.25, places=12)
        self.assertAlmostEqual(mm0["joint_top1"], 0.25, places=12)
        self.assertAlmostEqual(mm0["mean_margin"], 0.0, places=12)

    def test_route_b_G_algebraic_identity(self) -> None:
        rng = np.random.default_rng(7)
        eps = rng.normal(size=(4, 16384))
        e0 = rng.normal(size=(4, 16384))
        e1 = e0 + 0.05 * rng.normal(size=(4, 16384))
        l0 = np.mean((eps - e0) ** 2, axis=1)
        l1 = np.mean((eps - e1) ** 2, axis=1)
        G = l0 - l1
        r = eps - e0
        d = e1 - e0
        G_id = (2.0 * np.sum(r * d, axis=1) - np.sum(d * d, axis=1)) / 16384.0
        self.assertLess(float(np.max(np.abs(G - G_id))), 1e-12)

    def test_route_c_edge_cases(self) -> None:
        res = run_c_edge_case_tests()
        for k, v in res.items():
            self.assertTrue(v, msg=f"Route C edge case failed: {k}")

    def test_empirical_quantile(self) -> None:
        arr = list(range(1, 101))
        self.assertEqual(empirical_order_quantile(arr, 0.99), 99.0)
        self.assertEqual(empirical_order_quantile(arr, 0.95), 95.0)


if __name__ == "__main__":
    unittest.main()
