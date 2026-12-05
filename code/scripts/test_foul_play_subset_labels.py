"""Unit tests for Foul Play subset-size labels, train84 registration, and Modal launcher integration."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR / "src"))
sys.path.insert(0, str(CODE_DIR / "scripts"))

import lossdata84_foul_play_subset as FPS
import train84 as TR
import train84_modal as TM


class TestFoulPlaySubsetLabels(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.n_rows = 32
        self.n_opp = 39
        self.pred_fp = rng.uniform(0.05, 0.60, size=self.n_rows).astype(np.float32)
        games = np.ones((self.n_rows, self.n_opp), dtype=np.int32)
        games[0, 5] = 0  # one row with 38 battled opponents (like a training meta team)
        wins = rng.integers(0, 2, size=(self.n_rows, self.n_opp), dtype=np.int32) * games
        self.C = np.stack([wins, games], axis=-1)
        self.bc_dev, self.battled = FPS.compute_bc_deviation(self.C)
        raw_d = rng.normal(0.0, 0.1, size=self.n_opp)
        self.opp_diff = (raw_d - raw_d.mean()).astype(np.float32)
        self.beta = 0.0425

    def test_bc_deviation_centered_and_masked(self):
        self.assertEqual(self.bc_dev.shape, (self.n_rows, self.n_opp))
        self.assertEqual(float(self.bc_dev[0, 5]), 0.0)
        self.assertFalse(bool(self.battled[0, 5]))
        # Mean across battled cells is zero for every row
        row_means = (self.bc_dev * self.battled).sum(axis=1) / self.battled.sum(axis=1)
        np.testing.assert_allclose(row_means, 0.0, atol=1e-6)

    def test_all_39_recovers_pred_fp_for_full_coverage_rows(self):
        mask, y = FPS.subset_foul_play_labels(
            self.pred_fp, self.bc_dev, self.opp_diff, self.battled, self.beta, np.random.default_rng(0), 39, 39
        )
        self.assertEqual(int(mask[0].sum()), 38)
        self.assertFalse(bool(mask[0, 5]))
        self.assertTrue((mask[1:].sum(axis=1) == 39).all())
        np.testing.assert_allclose(y[1:], self.pred_fp[1:], atol=1e-6)

    def test_subset_size_bounds_and_epoch_variation(self):
        m0, y0 = FPS.subset_foul_play_labels(
            self.pred_fp, self.bc_dev, self.opp_diff, self.battled, self.beta, np.random.default_rng(6500), 10, 39
        )
        _, y1 = FPS.subset_foul_play_labels(
            self.pred_fp, self.bc_dev, self.opp_diff, self.battled, self.beta, np.random.default_rng(6501), 10, 39
        )
        sizes = m0.sum(axis=1)
        self.assertTrue((sizes >= 10).all() and (sizes <= 39).all())
        self.assertTrue((m0 <= self.battled).all())
        self.assertTrue(((y0 >= 0.0) & (y0 <= 1.0)).all())
        self.assertFalse(np.allclose(y0, y1))

    def test_fit_opponent_difficulty_centered(self):
        rng = np.random.default_rng(7)
        pred = rng.uniform(0.1, 0.5, size=100)
        true_d = rng.normal(0.0, 0.08, size=39)
        true_d -= true_d.mean()
        # Doubly-centered bc_dev so column mean is 0 and stage-1/stage-2 recovery is exact
        raw = rng.normal(0.0, 0.25, size=(100, 39))
        raw -= raw.mean(axis=1, keepdims=True)
        raw -= raw.mean(axis=0, keepdims=True)
        Y_bc = np.clip(0.3 + raw, 0.0, 1.0)
        bc_dev = Y_bc - Y_bc.mean(axis=1, keepdims=True)
        bc_dev -= bc_dev.mean(axis=0, keepdims=True)
        Y_fp = pred[:, None] + true_d[None, :] + 0.05 * bc_dev
        d_hat, beta_hat = FPS.fit_opponent_difficulty_and_beta(Y_fp, bc_dev, pred)
        self.assertAlmostEqual(float(d_hat.mean()), 0.0, places=6)
        np.testing.assert_allclose(d_hat, true_d, atol=1e-5)
        self.assertAlmostEqual(beta_hat, 0.05, places=5)

    def test_train84_and_modal_registration(self):
        for arm in ("fp_subset_39", "fp_subset_10_39", "fp_subset_1_39"):
            self.assertIn(arm, TR.FOUL_PLAY_SUBSET_ARMS)
            self.assertIn(arm, TR.NAMES)
            self.assertNotIn(arm, TR.TABLES_IN_THE_LOSS_ARMS)
            self.assertNotIn(arm, TR.PER_FIELD_ARMS)
            self.assertIn(arm, TM.ARMS)
            self.assertEqual(TM.ARMS[arm]["checkpoint"], TR.NAMES[arm])
            cmd = TM.trainer_command(arm)
            self.assertIn(arm, cmd)
            self.assertEqual(TM.run_name(arm, smoke=True), TM.SMOKE_PREFIX + TR.NAMES[arm])
        self.assertIn("lossdata84_foul_play_subset.npz", TM.EXTRA_TABLES)

    def test_modal_resume_command_and_smoke_guard(self):
        cmd = TM.trainer_command("fp_subset_39", resume_epoch=61)
        self.assertIn("--resume-epoch", cmd)
        self.assertIn("61", cmd)
        self.assertTrue(any(arg.endswith("_ep61.pt") for arg in cmd))
        with self.assertRaises(ValueError):
            TM.run_in_container("fp_subset_39", smoke=True, legality_teams=64, resume_epoch=61)

    def test_cluster_bootstrap_ci(self):
        import foul_play_subset_eval as FSE

        out = FSE.diff_ci_cluster_bootstrap(
            [0.4, 0.4, 0.5, 0.5],
            ["a", "a", "b", "b"],
            [0.6, 0.6, 0.7, 0.7],
            ["c", "c", "d", "d"],
            boot=500,
            seed=0,
        )
        self.assertAlmostEqual(out["diff"], -0.2, places=6)
        self.assertLessEqual(out["lo"], out["diff"])
        self.assertGreaterEqual(out["hi"], out["diff"])
        self.assertEqual(out["clusters_a"], 2)
        self.assertEqual(out["clusters_b"], 2)


if __name__ == "__main__":
    unittest.main()
