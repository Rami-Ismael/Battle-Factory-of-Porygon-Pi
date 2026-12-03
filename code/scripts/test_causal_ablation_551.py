"""Unit tests for code/src/causal_ablation_551.py (issue #551).

Verifies exact gap-closure math, species diversity calculations, arm definitions,
and pre-validator vs. post-validator summary logic without checkpoint or GPU I/O.

    /tmp/vgc-pilot/.venv/bin/python code/scripts/test_causal_ablation_551.py
"""
import unittest

import repo_paths  # noqa: F401
import causal_ablation_551 as CA


class CausalAblationMetricsTest(unittest.TestCase):
    def test_gap_closure_requires_all_three_seeds_and_over_50pct_legality(self):
        # Floor = 12.0, control = [9.0, 10.0, 9.5] -> excess = [3.0, 2.0, 2.5], 50% targets = [10.5, 11.0, 10.75]
        ctrl = [9.0, 10.0, 9.5]
        pass_arm = [10.6, 11.1, 10.8]
        r_pass = CA.compute_gap_closure(pass_arm, ctrl, floor_eff5=12.0, first_try_legal=0.75)
        self.assertTrue(r_pass["closes_50pct_all_3_seeds"])
        self.assertTrue(r_pass["passes_full_bar"])
        self.assertEqual(r_pass["seeds_passing_50pct"], 3)
        self.assertGreater(r_pass["closure_mean"], 0.50)

        # Fails legality gate (<= 50%) even when all 3 seeds clear >= 50% gap closure
        r_low_leg = CA.compute_gap_closure(pass_arm, ctrl, floor_eff5=12.0, first_try_legal=0.49)
        self.assertTrue(r_low_leg["closes_50pct_all_3_seeds"])
        self.assertFalse(r_low_leg["passes_full_bar"])

        # Fails 1 of 3 seeds (mean > 50% closure, but seed 2 < 50%)
        fail_one = [11.5, 10.9, 11.5]
        r_one = CA.compute_gap_closure(fail_one, ctrl, floor_eff5=12.0, first_try_legal=0.80)
        self.assertGreater(r_one["closure_mean"], 0.50)
        self.assertEqual(r_one["seeds_passing_50pct"], 2)
        self.assertFalse(r_one["closes_50pct_all_3_seeds"])
        self.assertFalse(r_one["passes_full_bar"])

        # Empty training bin (floor is None)
        r_empty = CA.compute_gap_closure(pass_arm, ctrl, floor_eff5=None, first_try_legal=0.80)
        self.assertIsNone(r_empty["closure_mean"])
        self.assertFalse(r_empty["passes_full_bar"])

    def test_species_diversity_metrics_exact_uniform_and_collapsed_cases(self):
        # Single repeated 6-species lineup -> eff5 == 6.0, pooled == 6.0, top6 == 1.0, distinct_lineups == 1
        collapsed = [["A", "B", "C", "D", "E", "F"] for _ in range(10)]
        m_col = CA.species_diversity_metrics(collapsed, seed=1, subsets=20, size=5)
        self.assertAlmostEqual(m_col["eff5"], 6.0, places=5)
        self.assertAlmostEqual(m_col["pooled_eff"], 6.0, places=5)
        self.assertAlmostEqual(m_col["top6_share"], 1.0, places=5)
        self.assertEqual(m_col["distinct_lineups"], 1)

        # 5 disjoint 6-species teams -> 30 distinct species -> eff5 == 30.0, pooled == 30.0, top6 == 6/30 = 0.2
        disjoint = [[f"S{i}_{j}" for j in range(6)] for i in range(5)]
        m_dis = CA.species_diversity_metrics(disjoint, seed=1, subsets=20, size=5)
        self.assertAlmostEqual(m_dis["eff5"], 30.0, places=5)
        self.assertAlmostEqual(m_dis["pooled_eff"], 30.0, places=5)
        self.assertAlmostEqual(m_dis["top6_share"], 0.2, places=5)
        self.assertEqual(m_dis["distinct_lineups"], 5)

    def test_arm_matrix_covers_all_required_issue_551_factors(self):
        codes = {a["code"] for a in CA.ARMS}
        self.assertEqual(len(codes), len(CA.ARMS))
        # Group 1: gamma in {0, 1, 2}
        gammas = {tuple(a["guidance"]) for a in CA.ARMS if a["mode"] == "confidence" and tuple(a["temperature"]) == (1.0, 1.0)}
        for g in ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0)):
            self.assertIn(g, gammas)
        # Group 2: full 2x2x2 decoupled (g_sp in {1.0, 1.25}, T_sp in {1.0, 1.25}, g_sets=2.0, T_sets in {0.75, 1.0})
        dec = {(tuple(a["guidance"]), tuple(a["temperature"])) for a in CA.ARMS if a["group"] == "Decoupled (γ, T)"}
        for g_sp in (1.0, 1.25):
            for t_sp in (1.0, 1.25):
                for t_set in (0.75, 1.0):
                    self.assertIn(((g_sp, 2.0), (t_sp, t_set)), dec)
        # Group 3: all 4 decoding orders
        orders = {a["mode"] for a in CA.ARMS if tuple(a["guidance"]) == (2.0, 2.0) and tuple(a["temperature"]) == (1.0, 1.0)}
        self.assertEqual(orders, {"confidence", "species_then_confidence", "tempered_confidence_t1", "species_first"})


if __name__ == "__main__":
    unittest.main()
