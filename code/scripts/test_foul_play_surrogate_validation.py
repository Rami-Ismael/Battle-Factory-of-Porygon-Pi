"""Unit tests for policy_id=15 surrogate validation CLI (code/src/foul_play_surrogate_validation.py)."""
from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import foul_play_matchup_predictor as MP
import foul_play_surrogate_validation as FSV
import test_foul_play_surrogates as TS


class TestSurrogateValidation(unittest.TestCase):
    def test_aggregate_panel_wr_weighted_and_unweighted(self):
        cells = {
            (1, 10): (2, 0, 0, 2),
            (1, 20): (0, 2, 0, 2),
            (2, 10): (1, 1, 0, 2),
            (2, 20): (1, 0, 1, 2),
        }
        opp_w = {10: 1.0, 20: 2.0}
        wr_w, cov, bats = FSV.aggregate_panel_wr(cells, [1, 2], opp_w, weighted=True)
        wr_u, _, _ = FSV.aggregate_panel_wr(cells, [1, 2], opp_w, weighted=False)
        self.assertAlmostEqual(wr_w[1], 1.0 / 3.0)
        self.assertAlmostEqual(wr_u[1], 0.5)
        self.assertAlmostEqual(wr_w[2], (0.5 + 2.0 * 0.75) / 3.0)
        self.assertEqual((cov[1], bats[1]), (2, 4))

    def test_calibration_and_shift_stats(self):
        rng = np.random.default_rng(709)
        y = rng.uniform(0.1, 0.7, 80)
        pred = np.clip(y + rng.normal(0.0, 0.05, 80), 0.0, 1.0)
        sd = np.full(80, 0.05)
        cal = FSV._calibration_metrics(pred, sd, y)
        self.assertTrue(0.5 < cal["z_std"] < 1.6)
        self.assertTrue(0.85 <= cal["within_2sd"] <= 1.0)
        sh = FSV._pair_shift_stats(y + 0.02, y)
        self.assertAlmostEqual(sh["mean_shift_pp"], 2.0, places=3)
        self.assertAlmostEqual(sh["pearson_r"], 1.0, places=5)

    def test_regime_cv_and_prompt_grouped_mixed_cv_synthetic(self):
        tids, teams, wr49, turns49 = TS.make_synthetic_dataset(30, seed=709)
        rng = np.random.default_rng(709)
        bc2 = {t: float(np.clip(0.08 + 0.85 * wr49[t] + rng.normal(0.0, 0.03), 0.01, 0.99)) for t in tids}
        bc1 = {t: float(np.clip(bc2[t] + rng.normal(0.0, 0.04), 0.01, 0.99)) for t in tids}
        panel = {
            "team_ids": tids,
            "teams": teams,
            "wr49": wr49,
            "turns49": turns49,
            "bc_wr49": bc2,
            "bc_wr49_1b": bc1,
            "top50_weights": {i: 1.0 for i in range(1, 50)},
            "battle_noise_floor": {"wr49_noise_var": 0.001, "wr49_rmse_floor": 0.0316, "wr49_split_r": 0.88},
        }
        folds = MP.make_folds(tids, k=3, seed=709)
        cv_to, _ = FSV.evaluate_regime_cv(panel, folds, ("surr_ridge_bag49", "surr_ridge_species_bound"), use_bc=False, boot=100, seed=709)
        cv_bc, _ = FSV.evaluate_regime_cv(panel, folds, ("surr_ridge_bag49_bc", "surr_ridge_species_bound_bc", "surr_bc_identity"), use_bc=True, boot=100, seed=709)
        self.assertIn("wr49", cv_to["arms"]["surr_ridge_species_bound"])
        self.assertIn("wr49_deploy_1b", cv_bc["arms"]["surr_ridge_species_bound_bc"])

        # Synthetic OOD panel with prompt groups (3 teams per task_id)
        o_tids = list(range(5000, 5015))
        py_rng = random.Random(710)
        o_teams = {t: TS.make_realistic_team(i, py_rng) for i, t in enumerate(o_tids)}
        o_wr15 = {t: float(np.clip(0.45 + rng.normal(0.0, 0.08), 0.05, 0.95)) for t in o_tids}
        o_wr14 = {t: float(np.clip(o_wr15[t] + rng.normal(0.0, 0.02), 0.05, 0.95)) for t in o_tids}
        o_bc = {t: float(np.clip(0.05 + 0.9 * o_wr15[t] + rng.normal(0.0, 0.04), 0.05, 0.95)) for t in o_tids}
        olmo = {
            "team_ids": o_tids,
            "teams": o_teams,
            "task_of": {t: f"task_{i // 3}" for i, t in enumerate(o_tids)},
            "wr15_weighted": o_wr15,
            "wr15_unweighted": o_wr15,
            "wr14_unweighted": o_wr14,
            "turns15": {t: 8.5 for t in o_tids},
            "bc_wr49": o_bc,
            "bc_bats": {t: 49 for t in o_tids},
            "old_p10_pred": {t: 0.22 for t in o_tids},
            "n_tasks": 5,
        }
        mixed = FSV.evaluate_prompt_grouped_mixed_cv(panel, olmo, folds, ("surr_ridge_species_bound",), use_bc=False, boot=100, seed=709)
        self.assertIn("pilot_500_oof", mixed["arms"]["surr_ridge_species_bound"])
        self.assertIn("olmo_522_oof_vs_p15", mixed["arms"]["surr_ridge_species_bound"])

        # Verify figure & report builders with minimal payload
        with tempfile.TemporaryDirectory() as td:
            res_payload = {
                "target_policy_id": 15,
                "battle_noise_floor": panel["battle_noise_floor"],
                "contamination": {
                    "held_out_ranks_51_100_in_training": 0,
                    "policy_15_held_out_cells_in_db": 0,
                    "mask_lab_unmasked_starts_checked": 5,
                    "mask_lab_unmasked_starts_hits": 0,
                    "olmo_521_source_teams_checked": 40,
                    "olmo_521_source_teams_hits": 0,
                    "passed": True,
                },
                "policy_shift": {
                    "pilot_500": {"p15_vs_p11": FSV._pair_shift_stats(np.ones(10) * 0.26, np.ones(10) * 0.265)},
                    "meta_49": {},
                    "olmo_522_131": {},
                },
                "cv_p15_500_team_only": {"arms": {a: cv_to["arms"]["surr_ridge_species_bound"] for a in (*FSV.SR.PRIMARY_ARMS, "surr_train_mean")}},
                "cv_p15_500_team_bc": {"arms": {a: cv_bc["arms"]["surr_ridge_species_bound_bc"] for a in (*FSV.SR.BC_PRIMARY_ARMS, *FSV.SR.BC_CONTROL_ARMS)}},
                "speed": {
                    "p15_500_team_only": {a: {"fit_seconds": 0.5, "predict_8000_seconds": 0.4} for a in (*FSV.SR.PRIMARY_ARMS, "surr_train_mean")},
                    "p15_500_team_bc": {a: {"fit_seconds": 0.5, "predict_8000_seconds": 0.4} for a in (*FSV.SR.BC_PRIMARY_ARMS, *FSV.SR.BC_CONTROL_ARMS)},
                },
                "ood_522": {
                    "historical_p10_baseline": {
                        "vs_p14_unweighted": cv_to["arms"]["surr_ridge_species_bound"]["wr49"],
                        "vs_p15_unweighted": cv_to["arms"]["surr_ridge_species_bound"]["wr49"],
                    },
                    "models": {},
                },
                "mixed_prompt_grouped_cv": {},
            }
            paths = FSV.write_validation_figures(res_payload, Path(td))
            self.assertEqual(len(paths), 4)
            self.assertTrue(all(p.exists() and "echarts" in p.read_text() for p in paths))
            md = FSV.format_validation_report(res_payload)
            self.assertIn("Headline:", md)

    def test_primal_loocv_matches_dual_loocv_exactly(self):
        # Synthetic dataset with N=160 > P (triggers primal Cholesky path inside SR._fit_ridge_head)
        tids, teams, wr49, _turns49 = TS.make_synthetic_dataset(160, seed=709)
        t_list = [teams[t] for t in tids]
        y_wr = np.array([wr49[t] for t in tids], dtype=np.float64)
        rng = np.random.default_rng(709)
        bc_wr = np.clip(0.1 + 0.85 * y_wr + rng.normal(0.0, 0.03, len(y_wr)), 0.01, 0.99)

        fmap = FSV.MP.FeatureMap.fit(t_list, min_pair=FSV.SR.MIN_PAIR)
        X_pen = fmap.transform(t_list)
        self.assertGreater(len(t_list), X_pen.shape[1] + 2)
        grid = [(lam, lam * FSV.SR.PAIR_MULT, lam) for lam in FSV.SR.LAM_GRID]
        pen_fn = lambda ls, lp, _lf: fmap.penalty_vector(ls, lp)

        for use_bc in (False, True):
            bc_in = bc_wr if use_bc else None
            head_primal = FSV.SR._fit_ridge_head(
                X_pen, y_wr, pen_fn, grid, bc_wr=bc_in, use_bc=use_bc, target_noise_var=0.001
            )
            U = FSV.MP._unpenalized_matrix(len(t_list), bc_in, use_bc)
            best_dual = min(
                ((*FSV.MP.solve_ridge_with_loocv(U, X_pen, y_wr, pen_fn(ls, lp, lf)), ls) for ls, lp, lf in grid),
                key=lambda r: r[0],
            )
            mse_d, wu_d, wp_d, ls_d = best_dual
            self.assertAlmostEqual(head_primal.lam_s, ls_d)
            self.assertAlmostEqual(head_primal.loocv_mse, mse_d, places=10)
            np.testing.assert_allclose(head_primal.w_unpen, wu_d, atol=1e-9)
            np.testing.assert_allclose(head_primal.w_pen, wp_d, atol=1e-9)

    def test_sql_turns_loader_contamination_and_overwrite_guard(self):
        import heldout as HO
        import matchup_db as M
        import foul_play_surrogate_scale_p15 as SC

        with tempfile.TemporaryDirectory() as td:
            con = M.connect(Path(td) / "t.sqlite")
            try:
                p_base = (
                    "Incineroar @ Sitrus Berry\nAbility: Intimidate\nEVs: 252 HP / 4 Atk / 252 SpD\nCareful Nature\n"
                    "- Fake Out\n- Flare Blitz\n- Parting Shot\n- Protect\n\n"
                    "Flutter Mane @ Booster Energy\nAbility: Protosynthesis\nEVs: 4 HP / 252 SpA / 252 Spe\nTimid Nature\n"
                    "- Moonblast\n- Shadow Ball\n- Dazzling Gleam\n- Protect\n\n"
                    "Rillaboom @ Assault Vest\nAbility: Grassy Surge\nEVs: 252 HP / 252 Atk / 4 SpD\nAdamant Nature\n"
                    "- Fake Out\n- Grassy Glide\n- Wood Hammer\n- U-turn\n\n"
                    "Urshifu @ Focus Sash\nAbility: Unseen Fist\nEVs: 4 HP / 252 Atk / 252 Spe\nJolly Nature\n"
                    "- Wicked Blow\n- Close Combat\n- Sucker Punch\n- Detect\n\n"
                    "Tornadus @ Covert Cloak\nAbility: Prankster\nEVs: 252 HP / 4 SpA / 252 Spe\nTimid Nature\n"
                    "- Tailwind\n- Bleakwind Storm\n- Taunt\n- Protect\n\n"
                    "Gholdengo @ Life Orb\nAbility: Good as Gold\nEVs: 4 HP / 252 SpA / 252 Spe\nTimid Nature\n"
                    "- Make It Rain\n- Shadow Ball\n- Nasty Plot\n- Protect\n"
                )
                opp_paste = p_base.replace("Incineroar @ Sitrus Berry", "Amoonguss @ Rocky Helmet").replace("Intimidate", "Regenerator")
                t_row, _ = M.add_team(con, p_base, "vgcpastes")
                t_opp, _ = M.add_team(con, opp_paste, "top50")
                with con:
                    con.execute("UPDATE team SET legal=1")
                    con.execute("INSERT INTO team_set VALUES ('top50', ?, 1.0)", (t_opp,))
                    con.execute("INSERT INTO policy (policy_id, format_id, row_policy, col_policy, simulator) VALUES (8, ?, 'bc', 'bc', 'sim')", (M.FORMAT,))
                    con.execute("INSERT INTO policy (policy_id, format_id, row_policy, col_policy, simulator) VALUES (15, ?, 'fp', 'fp', 'sim')", (M.FORMAT,))
                M.record(con, 8, [(t_row, t_opp, 1, 0, 0)])
                M.record(con, 15, [(t_row, t_opp, 1, 0, 0, 10.5)])

                panel = SC._load_sql_only_panel(con, [t_row], {t_opp: 1.0}, policy_id=15)
                self.assertAlmostEqual(panel["turns49"][t_row], 10.5)
                self.assertAlmostEqual(panel["wr49"][t_row], 1.0)

                # Fail-closed check_contamination raises when require_benchmark_files=True and files are missing
                with mock.patch.object(HO, "identities", return_value=frozenset()):
                    with self.assertRaises(FileNotFoundError) as ctx:
                        FSV.check_contamination(
                            con, {t_row: panel["grid_hashes"][t_row]}, {t_row: panel["pastes"][t_row]},
                            mask_lab_json=Path(td) / "missing_ml.json",
                            olmo_bench_json=Path(td) / "missing_olmo.json",
                            olmo_csv=Path(td) / "missing_522.csv",
                            require_benchmark_files=True,
                        )
                    self.assertIn("Required benchmark contamination file(s) missing", str(ctx.exception))

                    # #522 fill overlap is caught by check_contamination
                    olmo_csv = Path(td) / "battles_per_team.csv"
                    olmo_csv.write_text(
                        "format,team_id,task_id,n_visible,predictor_team_only,win_rate,canon_hash\n"
                        f"{FSV.REGMB_FORMAT},{t_row},task0,5,0.2,0.5,dummyhash\n"
                    )
                    c_res = FSV.check_contamination(
                        con, {t_row: panel["grid_hashes"][t_row]}, {t_row: panel["pastes"][t_row]},
                        mask_lab_json=Path(td) / "missing_ml.json",
                        olmo_bench_json=Path(td) / "missing_olmo.json",
                        olmo_csv=olmo_csv,
                    )
                    self.assertFalse(c_res["passed"])
                    self.assertGreater(c_res["olmo_522_fills_hits"], 0)
            finally:
                con.close()


if __name__ == "__main__":
    unittest.main()
