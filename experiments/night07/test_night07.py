"""Unit tests for Night07 statistical edge cases, exposure matrix balance, exact policy math, and tamper checks."""

from __future__ import annotations

import math
import unittest

import numpy as np

from experiments.night07.common import derive_seed
from experiments.night07.lora_train import build_epoch_schedule_for_pair, build_scene_arm_assignments
from experiments.night07.metrics import (
    compute_scene_image_metrics,
    exact_nested_policy_expectation,
    stratified_paired_bootstrap,
    within_prompt_concordance_w,
)
from experiments.night07.scene_bank import assign_scene_T_U_pi, build_scene_catalog, validate_scene_catalog


class TestNight07Core(unittest.TestCase):
    def test_w_edge_cases(self) -> None:
        # Constant score -> W = 0.5
        self.assertAlmostEqual(within_prompt_concordance_w([1.0, 1.0, 1.0, 1.0], [0.1, 0.2, 0.3, 0.4])["W"], 0.5, places=12)
        # Strictly monotone -> W = 1.0
        self.assertAlmostEqual(within_prompt_concordance_w([1.0, 2.0, 3.0, 4.0], [0.1, 0.2, 0.3, 0.4])["W"], 1.0, places=12)
        # Strictly reversed -> W = 0.0
        self.assertAlmostEqual(within_prompt_concordance_w([4.0, 3.0, 2.0, 1.0], [0.1, 0.2, 0.3, 0.4])["W"], 0.0, places=12)
        # All Y equal -> W = 0.5
        self.assertAlmostEqual(within_prompt_concordance_w([1.0, 2.0, 3.0, 4.0], [0.5, 0.5, 0.5, 0.5])["W"], 0.5, places=12)

    def test_identical_four_images_metrics_zero(self) -> None:
        m = compute_scene_image_metrics([0.7, 0.7, 0.7, 0.7], [0.7, 0.7, 0.7, 0.7], target_idx=2)
        self.assertAlmostEqual(m["Y"], 0.0, places=12)
        self.assertAlmostEqual(m["M"], 0.0, places=12)
        self.assertAlmostEqual(m["L"], 0.0, places=12)
        self.assertAlmostEqual(m["Top1"], 0.25, places=12)

    def test_seed_derivation_deterministic_and_distinct(self) -> None:
        s1 = derive_seed("formal_gen", "sd14", "land_f01", "shared", 0)
        s2 = derive_seed("formal_gen", "sd14", "land_f01", "shared", 0)
        s3 = derive_seed("formal_gen", "sd14", "land_f01", "shared", 1)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertGreaterEqual(s1, 0)
        self.assertLess(s1, 1 << 63)

    def test_exposure_matrices_exact_balance(self) -> None:
        cat = build_scene_catalog()
        formal = [s for s in cat if s["role"] == "formal"][:12]
        for sc in formal:
            a = assign_scene_T_U_pi(sc["scene_id"], [f"{sc['scene_id']}_i{k}" for k in range(8)])
            sc["T_ids"], sc["U_ids"], sc["pi"] = a["T_ids"], a["U_ids"], a["pi"]

        armA, armB, _ = build_scene_arm_assignments(formal, rep=0)
        self.assertEqual(sum(v == "C" for v in armA.values()), 6)
        self.assertEqual(sum(v == "D" for v in armA.values()), 6)
        for sid in armA:
            self.assertNotEqual(armA[sid], armB[sid])

        E = 16
        schA, _ = build_epoch_schedule_for_pair(formal, armA, rep=0, total_epochs=E)
        schB, _ = build_epoch_schedule_for_pair(formal, armB, rep=0, total_epochs=E)
        # Verify identical image sequence at every step between A and B!
        for ep in range(E):
            for (sA, tA, _), (sB, tB, _) in zip(schA[ep], schB[ep]):
                self.assertEqual((sA, tA), (sB, tB))

        # Verify exact 4x4 joint exposure matrices for C (diagonal E) and D (uniform E/4)
        for arm_map, sch in [(armA, schA), (armB, schB)]:
            counts = {sc["scene_id"]: np.zeros((4, 4), dtype=int) for sc in formal}
            for ep in range(E):
                for sid, t_slot, p_idx in sch[ep]:
                    counts[sid][p_idx, t_slot] += 1
            for sc in formal:
                sid = sc["scene_id"]
                mat = counts[sid]
                self.assertTrue(np.all(mat.sum(axis=0) == E))
                self.assertTrue(np.all(mat.sum(axis=1) == E))
                if arm_map[sid] == "C":
                    for p_idx, t_slot in enumerate(sc["pi"]):
                        self.assertEqual(mat[p_idx, t_slot], E)
                else:
                    self.assertTrue(np.all(mat == E // 4))

    def test_exact_policy_expectation(self) -> None:
        # 8 seeds where score == outcome: min-selector should strictly reduce expected outcome
        scores = {"N0": [1, 2, 3, 4, 5, 6, 7, 8], "J5": [1, 2, 3, 4, 5, 6, 7, 8]}
        outcomes = {"S": [1, 2, 3, 4, 5, 6, 7, 8]}
        res = exact_nested_policy_expectation(scores, outcomes, pool_m=6, sub_m=2)
        self.assertAlmostEqual(res["random_exact"]["S"], 4.5, places=12)
        self.assertAlmostEqual(res["rand_2of1"]["S"], 4.5, places=12)
        self.assertLess(res["n0_6of1"]["S"], res["n0_2of1"]["S"])
        self.assertLess(res["j5_2of1"]["S"], res["random_exact"]["S"])

    def test_scene_catalog_valid(self) -> None:
        val = validate_scene_catalog(build_scene_catalog())
        self.assertTrue(val["valid"], msg=str(val["issues"]))
        self.assertEqual(val["n_pilot"], 8)
        self.assertEqual(val["n_formal"], 32)
        self.assertEqual(val["n_backup"], 8)


if __name__ == "__main__":
    unittest.main()
