"""Laptop integration tests for Net84 EDM2 training-dynamics instrumentation, non-invasive
post-hoc EMA snapshotting, and the single-run EMA sweep (issue #541).

    /tmp/vgc-pilot/.venv/bin/python code/scripts/test_net84_edm2_diagnostics.py
"""
from __future__ import annotations

import io
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

import repo_paths  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
LAPTOP = Path("/tmp/vgc-pilot/data/pokedex.json").exists()
if LAPTOP:
    sys.path.insert(1, "/tmp/vgc-pilot/src")
    import asked_vs_got as X
    import diffusion84 as M
    import eval_net84_phema_sweep as SWEEP
    import lossdata84_foul_play_ridge as LFP
    import phema as PH
    import team84 as T
    import test_foul_play_ridge_diffusion as TFPR
    import train84 as TR
    import train84_modal as TM


@unittest.skipUnless(LAPTOP, "needs laptop /tmp/vgc-pilot data")
class Net84Edm2DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.V = T.regulation_vocab()
        cls.corpus = X.setup()[0]
        row = T.encode(cls.V, LFP.parse_canonical_paste_fast(TFPR.SAMPLE_PASTE))
        cls.rows = np.tile(row, (16, 1))
        cls.labels = np.linspace(0.25, 0.75, 16, dtype=np.float32)

    def test_diagnostics_and_phema_are_strictly_non_invasive_bit_for_bit(self):
        common = dict(
            epochs=2, seed=7, batch=4, d=32, nlayer=2, nhead=4,
            lr=5e-4, min_lr=5e-5, warmup=2, lr_schedule="gidd_cosine",
            table_loss=False, legality_teams=0, amp=False,
        )
        orig_dev = M.DEV
        M.DEV = "cpu"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                snap_dir = Path(tmp) / "phema"
                with redirect_stdout(io.StringIO()):
                    m_plain = M.Model84.train_new(self.V, self.corpus, self.rows, self.labels, val=(self.rows[:8], self.labels[:8]), **common)
                    m_inst = M.Model84.train_new(
                        self.V, self.corpus, self.rows, self.labels, val=(self.rows[:8], self.labels[:8]),
                        phema_stds=(0.015, 0.050, 0.100), phema_dir=snap_dir, phema_every=1,
                        diagnostics=dict(probe_size=8, step_samples=2), **common,
                    )

                for k, v in m_plain.net.state_dict().items():
                    self.assertTrue(torch.equal(v, m_inst.net.state_dict()[k]), f"fixed EMA tensor mismatch on {k}")
                for e_plain, e_inst in zip(m_plain.info["curves"], m_inst.info["curves"]):
                    self.assertEqual(e_plain["train_loss"], e_inst["train_loss"])
                    self.assertEqual(e_plain["val_loss"], e_inst["val_loss"])
                    self.assertIn("raw_val_loss", e_inst)
                    diag = e_inst["diagnostics"]
                    self.assertEqual(len(diag["per_t"]), 8)
                    self.assertGreater(diag["summary"]["global_weight_rms"], 0.0)
                    self.assertGreater(diag["summary"]["max_block_act_rms"], 0.0)
                    self.assertGreaterEqual(diag["summary"]["grad_norm_ratio_max_min"], 1.0)
                    self.assertTrue(math.isfinite(diag["summary"]["step_update_ratio_global"]))
                    self.assertTrue(math.isfinite(diag["summary"]["epoch_update_ratio_global"]))

                for mod in m_inst.net.modules():
                    self.assertEqual(len(mod._forward_hooks), 0)
                    self.assertEqual(len(mod._forward_pre_hooks), 0)
                for p in m_inst.net.parameters():
                    self.assertIsNone(p.grad)

                manifest = PH.load_manifest(snap_dir)
                kinds = {r["kind"] for r in manifest["snapshots"]}
                self.assertEqual(kinds, {"phema_snapshot", "raw_snapshot", "fixed_ema_snapshot"})

                # Restore real device before end-to-end mini sweep check
                M.DEV = orig_dev
                ckpt = Path(tmp) / "mini.pt"
                out_json = Path(tmp) / "sweep.json"
                m_inst.save(ckpt)
                orig_ck = TR.CK
                try:
                    SWEEP.L.CK = Path(tmp)
                    with redirect_stdout(io.StringIO()):
                        res = SWEEP.run_sweep(
                            "mini",
                            snap_dir=snap_dir,
                            out_path=out_json,
                            table_path=TR.FOUL_PLAY_RIDGE_214K,
                            target_epoch=2,
                            sweep_stds=(0.015, 0.050, 0.100),
                            guidances=(1.0, 2.0),
                            nats_teams=8,
                            legality_teams=4,
                            traj_epochs=(),
                        )
                finally:
                    SWEEP.L.CK = orig_ck
                self.assertTrue(out_json.exists())
                codes = [p["code"] for p in res["profiles"]]
                self.assertEqual(codes, ["no_ema", "fixed_ema_0999", "phema_0015", "phema_0050", "phema_0100"])
                for prof in res["profiles"]:
                    self.assertIn("fixed_ema_0999", prof["nats_off_vs"])
                    self.assertIn("no_ema", prof["nats_off_vs"])
                    self.assertEqual(sorted(prof["cfg_legality"].keys()), ["1", "2"])
        finally:
            M.DEV = orig_dev

    def test_edm2_diag_arm_wiring(self):
        arm = "foul_play_ridge_214k_edm2_diag"
        self.assertEqual(TR.NAMES[arm], "stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_edm2_diag_cap80")
        self.assertEqual(TM.ARMS[arm]["checkpoint"], TR.NAMES[arm])
        self.assertEqual(TR.FOUL_PLAY_RIDGE_TABLES[arm], TR.FOUL_PLAY_RIDGE_214K)
        self.assertTrue(TR.FOUL_PLAY_RIDGE_ARMS[arm]["diagnostics"])
        self.assertEqual(TR.FOUL_PLAY_RIDGE_ARMS[arm]["phema_stds"], (0.005, 0.015, 0.050, 0.100))
        self.assertNotIn(arm, TR.TABLES_IN_THE_LOSS_ARMS)
        cmd = TM.phema_sweep_command(TR.NAMES[arm], nats_teams=1024, legality_teams=256)
        self.assertIn(f"{TM.REMOTE_CODE}/scripts/eval_net84_phema_sweep.py", cmd)


if __name__ == "__main__":
    unittest.main()
