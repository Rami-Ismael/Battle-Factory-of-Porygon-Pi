"""Unit tests for code/src/causal_ablation_551.py (issue #551).

Verifies gap-closure math (including zero-excess & diagnostic-role edge cases),
species diversity calculations, arm definitions, resume-cache config matching,
and pre-validator vs. post-validator summary logic without checkpoint or GPU I/O.

    /tmp/vgc-pilot/.venv/bin/python code/scripts/test_causal_ablation_551.py
"""
import unittest

import repo_paths  # noqa: F401
import causal_ablation_551 as CA


class CausalAblationMetricsTest(unittest.TestCase):
    def test_gap_closure_requires_all_three_seeds_over_50pct_legality_and_non_diagnostic(self):
        # Floor = 12.0, control = [9.0, 10.0, 9.5] -> excess = [3.0, 2.0, 2.5], 50% targets = [10.5, 11.0, 10.75]
        ctrl = [9.0, 10.0, 9.5]
        pass_arm = [10.6, 11.1, 10.8]
        r_pass = CA.compute_gap_closure(pass_arm, ctrl, floor_eff5=12.0, first_try_legal=0.75)
        self.assertTrue(r_pass["closes_50pct_all_3_seeds"])
        self.assertTrue(r_pass["passes_full_bar"])
        self.assertEqual(r_pass["seeds_passing_50pct"], 3)
        self.assertGreater(r_pass["closure_mean"], 0.50)

        # Diagnostic reference arm (e.g., unconditional gamma=0) never passes candidate bar
        r_diag = CA.compute_gap_closure(pass_arm, ctrl, floor_eff5=12.0, first_try_legal=0.75, diagnostic=True)
        self.assertTrue(r_diag["is_diagnostic"])
        self.assertTrue(r_diag["closes_50pct_all_3_seeds"])
        self.assertFalse(r_diag["passes_full_bar"])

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

        # Zero-excess edge case: control already above floor; arm below control must NOT score 1.0
        r_below = CA.compute_gap_closure([12.1, 12.1, 12.1], [12.5, 12.5, 12.5], floor_eff5=12.0, first_try_legal=0.80)
        self.assertEqual(r_below["closures"], [0.0, 0.0, 0.0])
        self.assertFalse(r_below["passes_full_bar"])

        # Empty training bin (floor is None)
        r_empty = CA.compute_gap_closure(pass_arm, ctrl, floor_eff5=None, first_try_legal=0.80)
        self.assertIsNone(r_empty["closure_mean"])
        self.assertFalse(r_empty["passes_full_bar"])

    def test_species_diversity_metrics_exact_uniform_and_collapsed_cases(self):
        collapsed = [["A", "B", "C", "D", "E", "F"] for _ in range(10)]
        m_col = CA.species_diversity_metrics(collapsed, seed=1, subsets=20, size=5)
        self.assertAlmostEqual(m_col["eff5"], 6.0, places=5)
        self.assertAlmostEqual(m_col["pooled_eff"], 6.0, places=5)
        self.assertAlmostEqual(m_col["top6_share"], 1.0, places=5)
        self.assertEqual(m_col["distinct_lineups"], 1)

        disjoint = [[f"S{i}_{j}" for j in range(6)] for i in range(5)]
        m_dis = CA.species_diversity_metrics(disjoint, seed=1, subsets=20, size=5)
        self.assertAlmostEqual(m_dis["eff5"], 30.0, places=5)
        self.assertAlmostEqual(m_dis["pooled_eff"], 30.0, places=5)
        self.assertAlmostEqual(m_dis["top6_share"], 0.2, places=5)
        self.assertEqual(m_dis["distinct_lineups"], 5)

    def test_summarize_arm_uses_unbiased_first_batch_pool_for_both_validator_deltas(self):
        # Kept teams collapsed to eff5=6.0; unbiased first-batch 6-distinct drafts have eff5=10.0;
        # censored checked pool artificially set to eff5=6.0 to prove summary uses first_batch_drafts.
        team_a = ["A", "B", "C", "D", "E", "F"]
        team_b = ["G", "H", "I", "J", "K", "L"]
        cell = dict(
            first_batch_n=2,
            first_legal_count=1,
            first_try_legal=0.5,
            first_errors_per_team=0.5,
            first_rule_counts={r: 0 for r in CA.RULE_ORDER},
            first_species_pass=1.0,
            sixth_species_pass=6.0,
            redraw_tries=2,
            cap_hit=False,
            heldout_dropped=0,
            kept_div=dict(eff5=6.0, pooled_eff=6.0, top6_share=1.0, distinct_lineups=1),
            pre_val_first_batch_six_div=dict(eff5=10.0, pooled_eff=12.0),
            pre_val_checked_six_div=dict(eff5=6.0, pooled_eff=6.0),
            first_batch_drafts=[
                dict(status="kept", reason=None, sp=team_a, sp_ids=(1, 2, 3, 4, 5, 6)),
                dict(status="rejected", reason="move", sp=team_b, sp_ids=(7, 8, 9, 10, 11, 12)),
            ],
            kept_sp_lists=[team_a],
            kept_rows=[[1, 1, 1, 1, 1, 1, 1, 1] * 6 + [1] * 36],
            kept_sp_totals=[[66] * 6],
            sample_seconds=1.0,
            sampled_teams=2,
        )
        summary = CA._summarize_arm_for_ask([cell], {(1, 2, 3, 4, 5, 6)}, set(), ask_seed=1)
        self.assertAlmostEqual(summary["pre_val_six_eff5_mean"], 10.0, places=4)
        self.assertAlmostEqual(summary["validator_delta_eff5"], -4.0, places=4)
        self.assertAlmostEqual(summary["validator_delta_pooled_eff"], -6.0, places=4)
        self.assertAlmostEqual(summary["pre_val_copied_legal_share"], 1.0, places=4)
        self.assertAlmostEqual(summary["pre_val_novel_legal_share"], 0.0, places=4)

    def test_resume_cache_invalidates_on_config_drift(self):
        cfg_full = dict(asks=["12/24", "0.531", "14/24", "16/24"], seeds=[1, 2, 3], keep=64, batch=96, max_tries=512)
        cached = dict(cfg_sig=CA._cfg_signature(cfg_full), by_ask={k: {} for k in cfg_full["asks"]})
        self.assertTrue(CA._cached_arm_matches(cached, cfg_full))
        cfg_other_keep = {**cfg_full, "keep": 32}
        self.assertFalse(CA._cached_arm_matches(cached, cfg_other_keep))

    def test_arm_matrix_covers_all_required_issue_551_factors_and_single_role_system(self):
        codes = {a["code"] for a in CA.ARMS}
        self.assertEqual(len(codes), len(CA.ARMS))
        self.assertEqual(CA.ARM_BY_CODE["conf_g0_t1"]["role"], "diagnostic")
        gammas = {tuple(a["guidance"]) for a in CA.ARMS if a["mode"] == "confidence" and tuple(a["temperature"]) == (1.0, 1.0)}
        for g in ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0)):
            self.assertIn(g, gammas)
        dec = {(tuple(a["guidance"]), tuple(a["temperature"])) for a in CA.ARMS if a["group"] == "Decoupled (γ, T)"}
        for g_sp in (1.0, 1.25):
            for t_sp in (1.0, 1.25):
                for t_set in (0.75, 1.0):
                    self.assertIn(((g_sp, 2.0), (t_sp, t_set)), dec)
        orders = {a["mode"] for a in CA.ARMS if tuple(a["guidance"]) == (2.0, 2.0) and tuple(a["temperature"]) == (1.0, 1.0)}
        self.assertEqual(orders, {"confidence", "species_then_confidence", "tempered_confidence_t1", "species_first"})
        # No unexpanded "STC" shorthand in any reader name
        for a in CA.ARMS:
            self.assertNotIn("STC", a["reader"])


if __name__ == "__main__":
    unittest.main()
