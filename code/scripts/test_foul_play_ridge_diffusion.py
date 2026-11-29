"""Unit tests for the ridge-predicted Foul Play 84-field training arm, table builder, and evaluation helpers.

    /tmp/vgc-pilot/.venv/bin/python code/scripts/test_foul_play_ridge_diffusion.py
"""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

import repo_paths  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
LAPTOP = Path("/tmp/vgc-pilot/data/pokedex.json").exists()
if LAPTOP:
    sys.path.insert(1, "/tmp/vgc-pilot/src")
    import ask_grid84 as AG84
    import foul_play_ridge_eval as FPE
    import lossdata84_foul_play_ridge as LFP
    import nats_check as NC
    import train84 as TR
    import train84_modal as TM


SAMPLE_PASTE = """Basculegion @ Choice Scarf
Ability: Adaptability
Level: 50
EVs: 1 HP / 18 Atk / 14 Def / 1 SpD / 32 Spe
Adamant Nature
- Aqua Jet
- Flip Turn
- Last Respects
- Wave Crash

Excadrill @ Focus Sash
Ability: Sand Rush
Level: 50
EVs: 1 HP / 32 Atk / 1 Def / 32 Spe
Adamant Nature
- Earthquake
- Iron Head
- Protect
- Rock Slide

Raichu @ Shuca Berry
Ability: Lightning Rod
Level: 50
EVs: 17 HP / 17 Def / 32 Spe
Timid Nature
- Charm
- Encore
- Fake Out
- Volt Switch

Sinistcha @ Sitrus Berry
Ability: Hospitality
Level: 50
EVs: 32 HP / 4 Def / 30 SpD
Calm Nature
- Life Dew
- Matcha Gotcha
- Rage Powder
- Trick Room

Staraptor @ Staraptite
Ability: Intimidate
Level: 50
EVs: 32 HP / 4 Atk / 30 Spe
Jolly Nature
- Brave Bird
- Close Combat
- Protect
- Tailwind

Tyranitar @ Tyranitarite
Ability: Sand Stream
Level: 50
EVs: 27 HP / 26 Atk / 1 Def / 12 Spe
Quirky Nature
- Knock Off
- Low Kick
- Protect
- Rock Slide
"""


@unittest.skipUnless(LAPTOP, "needs laptop /tmp/vgc-pilot data")
class FoulPlayRidgeDiffusionTests(unittest.TestCase):
    def test_fast_parser_matches_reference_and_normalizes_neutral_nature(self):
        Vreg = LFP.T.regulation_vocab()
        slots = LFP.parse_canonical_paste_fast(SAMPLE_PASTE)
        self.assertEqual(len(slots), 6)
        self.assertEqual(slots[-1]["nature"], "Serious")
        self.assertEqual(LFP.verify_fast_parser(Vreg, [SAMPLE_PASTE]), 1)

    def test_arm_wiring_uses_foul_play_ridge_table_and_table_free_gidd_recipe(self):
        arm = "foul_play_ridge_gidd_lr_no_table_loss"
        self.assertEqual(TR.NAMES[arm], "stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80")
        self.assertEqual(TM.ARMS[arm]["checkpoint"], TR.NAMES[arm])
        self.assertEqual(AG84.MODELS[arm]["checkpoint"], TR.NAMES[arm])
        self.assertEqual(AG84.MODELS[arm]["table"], "lossdata84_foul_play_ridge.npz")
        self.assertEqual(NC.MODELS["foul_play_ridge_no_table_loss"]["checkpoint"], TR.NAMES[arm])
        self.assertNotIn(arm, TR.TABLES_IN_THE_LOSS_ARMS)
        self.assertNotIn(arm, TR.PER_FIELD_ARMS)
        self.assertNotIn(arm, TR.OLDER_TABLE_ARMS)

        fake = dict(
            all_X=np.arange(6 * 84).reshape(6, 84),
            all_W=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32),
            all_val=np.array([False, False, False, False, True, True]),
            sha256="deadbeef",
            table="lossdata84_foul_play_ridge.npz",
        )
        with (
            mock.patch.object(TR, "train") as mock_train,
            mock.patch.object(TR, "load", return_value=fake) as mock_load,
            mock.patch.object(TR, "check_rows"),
            mock.patch.object(TR, "refuse_wrong_stones", return_value=dict(method="mock", rows=dict(all=6), rejected=0)),
            redirect_stdout(io.StringIO()),
        ):
            TR.main([arm])
        mock_load.assert_called_once_with(TR.FOUL_PLAY_RIDGE)
        mock_train.assert_called_once()
        kw = mock_train.call_args.kwargs
        self.assertEqual(kw["epochs"], 80)
        self.assertEqual(kw["patience"], 3)
        self.assertEqual(kw["early_stopping_threshold"], 0.0)
        self.assertAlmostEqual(kw["label_noise"], 1 / 48)
        self.assertEqual(kw["sched"], "1,1,1,1,1")
        self.assertFalse(kw["table_loss"])
        self.assertFalse(kw["legality_tables"])
        self.assertTrue(kw["legality_copies"])
        self.assertEqual(kw["lr"], 5e-4)
        self.assertEqual(kw["min_lr"], 5e-5)
        self.assertEqual(kw["warmup"], 1000)
        self.assertEqual(kw["lr_schedule"], "gidd_cosine")

    def test_matched_214k_arm_wiring_uses_matched_table_and_same_recipe(self):
        arm = "foul_play_ridge_214k_gidd_lr_no_table_loss"
        self.assertEqual(TR.NAMES[arm], "stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_es3_cap80")
        self.assertEqual(TM.ARMS[arm]["checkpoint"], TR.NAMES[arm])
        self.assertEqual(AG84.MODELS[arm]["checkpoint"], TR.NAMES[arm])
        self.assertEqual(AG84.MODELS[arm]["table"], "lossdata84_foul_play_ridge_214k.npz")
        self.assertEqual(NC.MODELS["foul_play_ridge_214k_no_table_loss"]["checkpoint"], TR.NAMES[arm])
        self.assertNotIn(arm, TR.TABLES_IN_THE_LOSS_ARMS)
        self.assertNotIn(arm, TR.PER_FIELD_ARMS)
        self.assertNotIn(arm, TR.OLDER_TABLE_ARMS)

    def test_bootstrap_metrics_helpers(self):
        by_ask = {4: [0.15, 0.17, 0.19], 12: [0.48, 0.50, 0.52]}
        res = FPE.ask_mse_bootstrap(by_ask, (4, 12), boot=200, seed=0)
        self.assertLess(res["mse"], 0.001)
        self.assertLessEqual(res["lo"], res["mse"])
        self.assertGreaterEqual(res["hi"], res["mse"])
        diff = FPE.diff_ci_bootstrap([0.40, 0.42, 0.44], [0.30, 0.32, 0.34], boot=200, seed=0)
        self.assertAlmostEqual(diff["diff"], 0.10, places=6)
        self.assertGreater(diff["lo"], 0.0)

    def test_resume_from_preserves_prior_log_and_continues_epochs(self):
        import tempfile
        import asked_vs_got as A
        import diffusion84 as M
        import team84 as T

        V = T.regulation_vocab()
        corpus = A.setup()[0]
        rows = np.tile(T.encode(V, LFP.parse_canonical_paste_fast(SAMPLE_PASTE)), (8, 1))
        labels = np.full(8, 0.4, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ep1.pt"
            with redirect_stdout(io.StringIO()):
                m1 = M.Model84.train_new(
                    V, corpus, rows, labels, epochs=3, stop_after=1, val=(rows[:4], labels[:4]),
                    batch=4, d=32, nlayer=1, nhead=4, table_loss=False, lr=5e-4, min_lr=5e-5,
                    warmup=2, lr_schedule="gidd_cosine", legality_teams=0,
                )
            m1.save(ckpt)
            prior_curve = list(m1.info["curves"])
            with redirect_stdout(io.StringIO()):
                m2 = M.Model84.train_new(
                    V, corpus, rows, labels, epochs=3, val=(rows[:4], labels[:4]),
                    batch=4, d=32, nlayer=1, nhead=4, table_loss=False, lr=5e-4, min_lr=5e-5,
                    warmup=2, lr_schedule="gidd_cosine", legality_teams=0,
                    resume_from=ckpt, resume_epoch=1, resume_warmup=2, resume_log=prior_curve,
                )
            self.assertEqual([e["epoch"] for e in m2.info["curves"]], [1, 2, 3])
            self.assertEqual(m2.info["stopped_epoch"], 3)
            self.assertEqual(m2.info["resumed_from_epoch"], 1)


if __name__ == "__main__":
    unittest.main()
