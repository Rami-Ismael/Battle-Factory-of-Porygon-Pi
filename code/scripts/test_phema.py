"""Clean-machine unit tests for EDM2 post-hoc power-function EMA (src/phema.py),
W&B diagnostics flattening, and ECharts diagnostic plotting (issue #541).

Runs on CPU with no /tmp/vgc-pilot data, so GitHub Actions CI runs it.

    /tmp/vgc-pilot/.venv/bin/python code/scripts/test_phema.py
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import repo_paths  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
import echarts_chart as EC
import phema as PH
import plot_net84_edm2_diagnostics as PLOT
import wandb_tracking as WT


class PhemaMathTests(unittest.TestCase):
    def test_std_to_exp_roundtrip_and_reference_values(self):
        self.assertAlmostEqual(PH.std_to_exp(0.050), 16.9722, places=3)
        self.assertAlmostEqual(PH.std_to_exp(0.100), 6.9372, places=3)
        for std in (0.002, 0.005, 0.015, 0.025, 0.050, 0.075, 0.100, 0.150, 0.200, 0.280):
            gamma = PH.std_to_exp(std)
            self.assertAlmostEqual(PH.exp_to_std(gamma), std, places=11)
        for bad in (-0.1, 0.0, PH.MAX_REL_STD, 0.30):
            with self.assertRaises(ValueError):
                PH.std_to_exp(bad)

    def test_power_function_beta_zero_warmup_bias(self):
        gamma = PH.std_to_exp(0.050)
        self.assertEqual(PH.power_function_beta(gamma, step=1, delta=1), 0.0)
        b10 = PH.power_function_beta(gamma, step=10, delta=1)
        b1000 = PH.power_function_beta(gamma, step=1000, delta=1)
        self.assertTrue(0.0 < b10 < b1000 < 1.0)

    def test_p_dot_p_matches_numerical_quadrature(self):
        t_a, t_b = 40.0, 80.0
        g_a, g_b = PH.std_to_exp(0.050), PH.std_to_exp(0.100)
        exact = float(PH.p_dot_p(t_a, g_a, t_b, g_b))
        sym = float(PH.p_dot_p(t_b, g_b, t_a, g_a))
        self.assertAlmostEqual(exact, sym, places=14)
        grid = np.linspace(0.0, min(t_a, t_b), 200_001)
        p_a = ((g_a + 1.0) / t_a) * ((grid / t_a) ** g_a)
        p_b = ((g_b + 1.0) / t_b) * ((grid / t_b) ** g_b)
        numeric = float(np.trapezoid(p_a * p_b, grid))
        self.assertAlmostEqual(exact, numeric, places=6)

    def test_posthoc_reconstruction_matches_direct_ema_on_synthetic_trajectory(self):
        """Synthesizing sigma_rel=0.075 from snapshots of [0.050, 0.100] matches a directly tracked 0.075 EMA."""
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 4))
        direct = PH.PowerFunctionEMA(net, stds=(0.075,))
        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "snaps"
            tracked = PH.PowerFunctionEMA(
                net,
                stds=(0.050, 0.100),
                snapshot_dir=snap_dir,
                snapshot_every_epochs=2,
                snapshot_dtype=torch.float32,
            )
            total_epochs, steps_per_epoch = 20, 20
            step = 0
            for ep in range(1, total_epochs + 1):
                for _ in range(steps_per_epoch):
                    step += 1
                    with torch.no_grad():
                        for idx, p in enumerate(net.parameters()):
                            drift = 0.002 * math.cos(step / (30.0 + 7.0 * idx))
                            p.add_(drift)
                    tracked.update(net, step, delta=1)
                    direct.update(net, step, delta=1)
                if tracked.should_save(ep, total_epochs):
                    tracked.save_epoch(epoch=ep, step=step, net=net, fixed_ema=direct.emas[0])

            recon_sds, diags = PH.reconstruct_state_dicts(snap_dir, target_step=step, target_stds=(0.050, 0.075, 0.100))
            self.assertLess(diags[0.050]["rel_l2_error"], 1e-6)
            self.assertLess(diags[0.075]["rel_l2_error"], 1e-2)
            self.assertLess(diags[0.100]["rel_l2_error"], 1e-6)

            direct_sd = direct.emas[0].state_dict()
            max_err = max(float((recon_sds[0.075][k] - direct_sd[k]).abs().max()) for k in direct_sd)
            self.assertLess(max_err, 5e-4)

            raw_sd, raw_rec = PH.load_named_snapshot(snap_dir, kind="raw_snapshot", epoch=total_epochs)
            self.assertEqual(raw_rec["step"], step)
            for k, v in net.state_dict().items():
                self.assertTrue(torch.allclose(raw_sd[k], v.cpu().float(), atol=1e-6))

    def test_causal_guard_rejects_future_snapshots(self):
        with self.assertRaises(ValueError):
            PH.solve_posthoc_coefficients([10, 20], [0.05, 0.10], [15], [0.075])


class WandbAndChartTests(unittest.TestCase):
    def test_wandb_epoch_metrics_flattens_diagnostics(self):
        entry = {
            "epoch": 5,
            "train_loss": 1.5,
            "val_loss": 1.4,
            "raw_val_loss": 1.45,
            "diagnostics": {
                "summary": {"global_weight_rms": 0.042, "grad_norm_ratio_max_min": 4.5},
                "per_t": [{"t": 0.0625, "grad_norm": 12.0, "loss_std": 0.9}, {"t": 0.9375, "grad_norm": 2.5, "loss_std": 0.2}],
            },
        }
        got = WT.epoch_metrics(entry)
        self.assertAlmostEqual(got["diagnostics/global_weight_rms"], 0.042)
        self.assertAlmostEqual(got["diagnostics/grad_norm_ratio_max_min"], 4.5)
        self.assertAlmostEqual(got["diagnostics/t_grad_norm/t_0.0625"], 12.0)
        self.assertAlmostEqual(got["diagnostics/t_loss_std/t_0.9375"], 0.2)
        self.assertAlmostEqual(got["raw_val_loss"], 1.45)

    def test_echarts_diagnostic_plotter_emits_four_pages(self):
        run_data = {
            "curves": [
                {
                    "epoch": ep,
                    "val_loss": 2.0 - 0.1 * ep,
                    "raw_val_loss": 2.05 - 0.1 * ep,
                    "illegal_share": 0.8 - 0.1 * ep,
                    "rule_shares": {"wrong Mega Stone": 0.2, "Stat Points over 66": 0.5 - 0.05 * ep},
                    "diagnostics": {
                        "summary": {"step_update_ratio_global": 1e-3 / ep},
                        "act_rms": {"emb_sum": 1.0, "block_0": 1.2, "block_2": 1.4, "block_5": 1.6, "final_ln": 1.0, "head_logits": 2.1},
                        "weight_rms": {"emb": 0.05, "block_0_attn": 0.04, "block_5_attn": 0.04, "block_0_ffn": 0.04,
                                       "block_5_ffn": 0.04, "head": 0.05, "stat_head": 0.05},
                        "step_update_ratio": {"emb": 1e-3, "block_0_ffn": 8e-4, "block_5_ffn": 7e-4, "head": 9e-4, "stat_head": 1e-3},
                        "per_t": [{"t": (k + 0.5) / 8.0, "grad_norm": 10.0 / (k + 1), "loss_std": 1.0 / (k + 1)} for k in range(8)],
                    },
                }
                for ep in (1, 2, 3)
            ],
        }
        sweep_data = {
            "target_epoch": 3,
            "target_step": 100,
            "legality_teams": 64,
            "guidances": [1.0, 2.0, 4.0],
            "profiles": [
                {"code": "no_ema", "kind": "no_ema", "std": 0.0, "nats_off": {"nats": 99.5},
                 "cfg_legality": {"1": {"legal_share": 0.80}, "2": {"legal_share": 0.85}, "4": {"legal_share": 0.82}}},
                {"code": "fixed_ema_0999", "kind": "fixed_ema_0999", "std": 0.015, "nats_off": {"nats": 98.6},
                 "cfg_legality": {"1": {"legal_share": 0.83}, "2": {"legal_share": 0.88}, "4": {"legal_share": 0.85}}},
                {"code": "phema_0050", "kind": "phema", "std": 0.050, "nats_off": {"nats": 97.9},
                 "cfg_legality": {"1": {"legal_share": 0.86}, "2": {"legal_share": 0.91}, "4": {"legal_share": 0.88}}},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            run_p, sweep_p, out_dir = Path(tmp) / "run.json", Path(tmp) / "sweep.json", Path(tmp) / "charts"
            run_p.write_text(json.dumps(run_data))
            sweep_p.write_text(json.dumps(sweep_data))
            captured = []
            prev = EC.CAPTURE
            EC.CAPTURE = captured
            try:
                paths = PLOT.generate_all(run_p, sweep_p, out_dir)
            finally:
                EC.CAPTURE = prev
            self.assertEqual(len(paths), 4)
            self.assertEqual(len(captured), 4)
            for _path, opt, _texts, _kw in captured:
                self.assertEqual(opt["tooltip"]["trigger"], "axis")
                self.assertTrue(len(opt["series"]) >= 2)


if __name__ == "__main__":
    unittest.main()
