"""CPU-only unit tests for Ettin 17M learning-rate sweep comparison & ECharts report (#547)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import ettin_lr_sweep_report as lr_rep


def _synthetic_arm(
    run_name: str,
    reader_name: str,
    peak_lr: float,
    val20: float,
    legal_per_ep: int,
    *,
    max_ep: int = 20,
    val30: float | None = None,
) -> dict:
    curves = []
    for ep in range(1, max_ep + 1):
        vl = (val30 if (val30 is not None and ep == 30) else val20 + 0.002 * (20 - ep))
        ill = 1.0 - (legal_per_ep / 64.0)
        curves.append({
            'epoch': ep,
            'val_loss': vl,
            'guided_legality_evaluated': False,
            'unguided_legality': {
                'illegal_share': ill,
                'legality_teams': 64,
                'rule_shares': {
                    'Stat Points over 66': 0.35,
                    'item used more than once': 0.28,
                    'not a Reg M-B item': 0.26,
                    'a name Showdown does not know': 0.25,
                    'species used more than once': 0.02,
                    "move the species can't learn": 0.02,
                    "ability the species can't have": 0.0,
                },
            },
        })
    return {
        'run_name': run_name,
        'reader_name': reader_name,
        'stop_reason': 'scheduled_stop',
        'stopped_epoch': max_ep,
        'best_epoch': max_ep,
        'best_val_loss': val30 if val30 is not None else val20,
        'config': {'peak_lr': peak_lr, 'min_lr': peak_lr * 0.1},
        'curves': curves,
    }


class EttinLrSweepReportTest(unittest.TestCase):
    def test_wilson_and_newcombe_intervals_are_ordered_and_detect_clear_drop(self):
        lo, hi = lr_rep.wilson_ci(81, 320)
        self.assertAlmostEqual(lo, 0.2086, places=3)
        self.assertAlmostEqual(hi, 0.3035, places=3)
        # Same rate -> CI straddles 0 (no clear drop)
        diff_same, lo_same, hi_same = lr_rep.newcombe_diff_ci(81, 320, 81, 320)
        self.assertAlmostEqual(diff_same, 0.0)
        self.assertLess(lo_same, 0.0)
        self.assertGreater(hi_same, 0.0)
        # Sharp drop (40/320 vs 81/320) -> upper bound strictly below 0
        diff_drop, _lo_drop, hi_drop = lr_rep.newcombe_diff_ci(40, 320, 81, 320)
        self.assertLess(diff_drop, 0.0)
        self.assertLess(hi_drop, 0.0)

    def test_build_report_judges_pass_fail_includes_all_active_rules_and_writes_per_epoch_curves(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_ctrl = root / 'ctrl.json'
            p_pass = root / 'lr5e4.json'
            p_fail_drop = root / 'lr1e3.json'
            p_ctrl.write_text(json.dumps(_synthetic_arm(
                'enc_mdlm_full_17m', 'Peak 3e-4, floor 3e-5 (control)', 3e-4, 0.3200, 16, max_ep=30, val30=0.300631,
            )))
            # Beats 0.300631 and keeps legality (~25% -> 16/64 = 80/320)
            p_pass.write_text(json.dumps(_synthetic_arm(
                'enc_mdlm_full_17m_lr5e4', 'Peak 5e-4, floor 5e-5 (enc_mdlm_full_17m_lr5e4)', 5e-4, 0.2995, 16,
            )))
            # Beats 0.300631 on loss, but legality collapses (8/64 = 40/320)
            p_fail_drop.write_text(json.dumps(_synthetic_arm(
                'enc_mdlm_full_17m_lr1e3', 'Peak 1e-3, floor 1e-4 (enc_mdlm_full_17m_lr1e3)', 1e-3, 0.2990, 8,
            )))
            out_dir = root / 'report'
            rep = lr_rep.build_report([p_pass, p_fail_drop], control_path=p_ctrl, out_dir=out_dir)

            self.assertEqual(rep['passing_arms'], ['enc_mdlm_full_17m_lr5e4'])
            self.assertEqual(rep['control_ep16_20_legal'], 80)
            self.assertEqual(rep['control_ep16_20_total'], 320)
            self.assertIn('not a Reg M-B item', rep['active_rules'])
            self.assertIn('not a Reg M-B item', rep['arms'][0]['rule_shares_by_epoch'])
            for fname in (
                'lr_sweep_val_loss.html',
                'lr_sweep_legality.html',
                'lr_sweep_rule_breaks.html',
                'lr_sweep_rule_curves.html',
            ):
                fp = out_dir / 'figures' / fname
                self.assertTrue(fp.exists(), f'missing {fname}')
                txt = fp.read_text()
                self.assertIn('echarts', txt)
                self.assertNotIn('Gate A', txt)
            md = (out_dir / 'lr_sweep_summary.md').read_text()
            self.assertIn('Clears loss bar, holds legality', md)
            self.assertIn('Clears loss bar, loses legality', md)

            # A control JSON lacking unguided_legality must fail fast instead of emitting a bogus 0/0 verdict.
            bad_ctrl = root / 'legacy_ctrl.json'
            bad_ctrl.write_text(json.dumps({
                'run_name': 'enc_mdlm_full_17m',
                'curves': [{'epoch': ep, 'val_loss': 0.3, 'illegal_share': 0.5} for ep in range(1, 31)],
            }))
            with self.assertRaisesRegex(ValueError, 'no unguided_legality data'):
                lr_rep.build_report([p_pass], control_path=bad_ctrl, out_dir=root / 'bad_out')


if __name__ == '__main__':
    unittest.main()
