"""Unit tests for Night09 (Section 10.2: FP64 exact tie-split Top-1/Top-2/MRR, Fast-DC stopping,
double-centering invariants, single-prompt invalidation, CLI validation, and permutation equivariance)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.night09.audit_lora_cli import validate_audit_inputs
from experiments.night09.b_core import IDX_6, IDX_12, IDX_16, IDX_20, PROBE_SCHEDULE_20, compute_p_lambda_fp64
from experiments.night09.common import (
    check_fast_stop_4x4,
    compute_auroc_auprc,
    double_center_fp64,
    eval_matrix_fp64,
)
from experiments.night09.scenes_n9 import build_n9_scene_catalog


class TestNight09Core(unittest.TestCase):
    def test_schedule_and_subsets(self) -> None:
        self.assertEqual(len(PROBE_SCHEDULE_20), 20)
        self.assertEqual(len(IDX_6), 6)
        self.assertEqual(len(IDX_12), 12)
        self.assertEqual(len(IDX_16), 16)
        self.assertEqual(len(IDX_20), 20)

    def test_fp64_exact_tie_rules_and_invariance(self) -> None:
        # All-equal 4x4 matrix -> exact Top-1=0.25, Top-2=0.50, MRR=(1 + 1/2 + 1/3 + 1/4)/4 = 25/48
        m0 = np.zeros((4, 4), dtype=np.float64)
        pi = [2, 0, 3, 1]
        ev0 = eval_matrix_fp64(m0, pi)
        self.assertAlmostEqual(ev0["top1"], 0.25, places=12)
        self.assertAlmostEqual(ev0["top2"], 0.50, places=12)
        self.assertAlmostEqual(ev0["mrr"], (1.0 + 0.5 + 1.0 / 3.0 + 0.25) / 4.0, places=12)
        self.assertAlmostEqual(ev0["joint_top1"], 0.25, places=12)
        self.assertFalse(check_fast_stop_4x4(m0))

        # Known diagonal + row/col offsets -> joint_top1 invariant, DC row/col sums == 0
        rng = np.random.default_rng(909)
        base = np.eye(4)[pi] * 2.0 + 0.05 * rng.normal(size=(4, 4))
        self.assertTrue(check_fast_stop_4x4(base))
        dc = double_center_fp64(base)
        self.assertTrue(np.allclose(dc.sum(axis=0), 0.0, atol=1e-12))
        self.assertTrue(np.allclose(dc.sum(axis=1), 0.0, atol=1e-12))

        shifted = base + np.array([[5.0], [-2.0], [1.0], [3.0]]) + np.array([[9.0, -4.0, 2.0, 0.5]])
        self.assertAlmostEqual(
            eval_matrix_fp64(base, pi)["joint_top1"],
            eval_matrix_fp64(shifted, pi)["joint_top1"],
            places=12,
        )

        # Single-row double centering is identically zero!
        dc1 = double_center_fp64(np.array([[1.0, 2.0, 3.0, 4.0]]))
        self.assertTrue(np.allclose(dc1, 0.0, atol=1e-12))

    def test_column_permutation_equivariance(self) -> None:
        rng = np.random.default_rng(123)
        l0 = rng.uniform(0.1, 0.5, size=(20, 4, 4)).astype(np.float32)
        l1 = rng.uniform(0.1, 0.5, size=(20, 4, 4)).astype(np.float32)
        perm = [2, 0, 3, 1]
        p_orig = compute_p_lambda_fp64(l1, l0, lam=0.5)
        p_perm = compute_p_lambda_fp64(l1[:, :, perm], l0[:, :, perm], lam=0.5)
        self.assertTrue(np.allclose(p_orig[:, perm], p_perm, atol=1e-12))
        self.assertEqual(check_fast_stop_4x4(p_orig), check_fast_stop_4x4(p_perm))

    def test_cli_input_validation_rejects_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "a.png"
            p2 = Path(td) / "b.png"
            p1.write_bytes(b"img_a")
            p2.write_bytes(b"img_a")  # duplicate!
            self.assertFalse(validate_audit_inputs([], [p1], "dc20", "open")["ok"])
            self.assertFalse(validate_audit_inputs(["p"], [p1], "dc20", "open")["ok"])
            self.assertFalse(validate_audit_inputs(["p1", "p2"], [p1, p2], "dc20", "open")["ok"])
            p2.write_bytes(b"img_b")
            # Single prompt with dc20 rejected
            self.assertFalse(validate_audit_inputs(["p1"], [p1, p2], "dc20", "open")["ok"])
            # Single prompt with single_query accepted
            self.assertTrue(validate_audit_inputs(["p1"], [p1, p2], "single_query", "open")["ok"])
            # fast_dc requires closed_4x4
            self.assertFalse(validate_audit_inputs(["p1"] * 4, [p1, p2], "fast_dc", "open")["ok"])

    def test_scene_catalog_24_balanced(self) -> None:
        cat = build_n9_scene_catalog()
        self.assertEqual(len(cat), 24)
        self.assertEqual(sum(1 for s in cat if s["source_type"] == "sd20_n9"), 12)
        self.assertEqual(sum(1 for s in cat if s["source_type"] == "proc_n9"), 12)
        auroc, _ = compute_auroc_auprc([0.9, 0.8], [0.1, 0.2])
        self.assertAlmostEqual(auroc, 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
