"""CPU-only unit tests for the batch-size-256 scaling & legality parity report (`ettin_batch256_report.py`)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import ettin_batch256_report as rep


def _make_run_json(
    *,
    run_name: str,
    reader_name: str,
    global_batch: int,
    micro_batch: int,
    peak_lr: float,
    warmup_steps: int,
    ema_decay: float,
    val_offset: float,
    ep_seconds: float,
    legal_per_ep: int,
    dup_species_share: float = 0.25,
    unreadable_share: float = 0.0,
    copied_share: float = 0.0,
    peak_reserved_pct: float = 48.0,
) -> dict:
    curves = [
        {
            'epoch': 0,
            'step': 0,
            'val_loss': 9.534,
            'val_value_ce': 10.1,
            'val_pad_ce': 8.2,
            'epoch_seconds': 28.0,
            'train_seconds': 0.0,
            'val_seconds': 18.0,
            'unguided_legality_seconds': 9.8,
            'guided_legality_seconds': 0.0,
            'probe_seconds': 0.1,
            'checkpoint_seconds': 0.1,
            'unguided_legality': {
                'legality_teams': 64,
                'legal_count': 0,
                'illegal_share': 1.0,
                'unreadable_share': 1.0,
                'copied_share': 0.0,
                'errors_per_team': 6.0,
                'rule_shares': {
                    'species used more than once': 0.0,
                    'Stat Points over 66': 0.0,
                },
            },
        }
    ]
    steps_per_ep = 1673 if global_batch == 128 else 837
    for ep in range(1, 21):
        val_loss = 0.45 - 0.004 * ep + val_offset
        lc = legal_per_ep if ep >= 16 else max(0, legal_per_ep - 6)
        ill = 1.0 - (lc / 64.0)
        curves.append({
            'epoch': ep,
            'step': ep * steps_per_ep,
            'val_loss': val_loss,
            'val_value_ce': val_loss * 2.0,
            'val_pad_ce': val_loss * 0.1,
            'train_loss': val_loss + 0.02,
            'epoch_seconds': ep_seconds,
            'train_seconds': ep_seconds - 28.0,
            'val_seconds': 18.0,
            'unguided_legality_seconds': 9.5,
            'guided_legality_seconds': 0.0,
            'probe_seconds': 0.2,
            'checkpoint_seconds': 0.3,
            'micro_batch': micro_batch,
            'val_batch': 256,
            'legality_batch': 64,
            'cuda_max_mem_allocated_mib': 10500.0 if global_batch == 256 else 5500.0,
            'cuda_max_mem_reserved_mib': 11000.0 if global_batch == 256 else 5800.0,
            'cuda_max_mem_reserved_pct': peak_reserved_pct,
            'unguided_legality': {
                'legality_teams': 64,
                'legal_count': lc,
                'illegal_share': ill,
                'unreadable_share': unreadable_share if ep >= 16 else 0.0,
                'copied_share': copied_share,
                'errors_per_team': 1.5,
                'rule_shares': {
                    'species used more than once': dup_species_share,
                    'Stat Points over 66': 0.35,
                    'item used more than once': 0.15,
                    "move the species can't learn": 0.10,
                    'not a Reg M-B move': 0.08,
                    'a name Showdown does not know': 0.05,
                },
            },
        })
    best_ill = 1.0 - (legal_per_ep / 64.0)
    return {
        'run_name': run_name,
        'reader_name': reader_name,
        'stop_reason': 'scheduled_stop',
        'stopped_epoch': 20,
        'best_epoch': 16,
        'best_metric': 'unguided_illegal_share',
        'best_metric_value': best_ill,
        'best_val_loss': curves[-1]['val_loss'],
        'best_val_loss_epoch': 20,
        'config': {
            'global_batch': global_batch,
            'micro_batch': micro_batch,
            'val_batch': 256,
            'legality_batch': 64,
            'peak_lr': peak_lr,
            'min_lr': peak_lr,
            'warmup_steps': warmup_steps,
            'ema_decay': ema_decay,
            'lr_schedule': 'wsd_constant',
        },
        'curves': curves,
    }


class TestEttinBatch256Report(unittest.TestCase):
    def test_interpolate_at_minutes_computes_exact_linear_value(self) -> None:
        pts = [(10.0, 0.40), (20.0, 0.38), (30.0, 0.37)]
        self.assertAlmostEqual(rep.interpolate_at_minutes(pts, 15.0), 0.39)
        self.assertAlmostEqual(rep.interpolate_at_minutes(pts, 10.0), 0.40)
        self.assertAlmostEqual(rep.interpolate_at_minutes(pts, 30.0), 0.37)
        self.assertIsNone(rep.interpolate_at_minutes(pts, 5.0))
        self.assertIsNone(rep.interpolate_at_minutes(pts, 35.0))

    def test_build_report_selects_winning_batch256_arm_and_writes_four_echarts_htmls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctrl_p = root / 'ctrl.json'
            m3_p = root / 'b256_3e4.json'
            s424_p = root / 'b256_424e4.json'

            ctrl_p.write_text(json.dumps(_make_run_json(
                run_name='enc_mdlm_full_17m_b128_lr3e4',
                reader_name='Control 3e-4, batch 128',
                global_batch=128,
                micro_batch=128,
                peak_lr=3e-4,
                warmup_steps=1000,
                ema_decay=0.999,
                val_offset=0.0,
                ep_seconds=519.0,
                legal_per_ep=16,
            )))
            m3_p.write_text(json.dumps(_make_run_json(
                run_name='enc_mdlm_full_17m_b256_lr3e4',
                reader_name='Matched 3e-4, batch 256',
                global_batch=256,
                micro_batch=256,
                peak_lr=3e-4,
                warmup_steps=500,
                ema_decay=0.998,
                val_offset=0.0018,
                ep_seconds=473.0,
                legal_per_ep=15,
            )))
            s424_p.write_text(json.dumps(_make_run_json(
                run_name='enc_mdlm_full_17m_b256_lr424e4',
                reader_name='Sqrt-scaled 4.24e-4, batch 256',
                global_batch=256,
                micro_batch=256,
                peak_lr=4.24e-4,
                warmup_steps=500,
                ema_decay=0.998,
                val_offset=-0.0005,
                ep_seconds=473.0,
                legal_per_ep=17,
            )))

            out_dir = root / 'report'
            report = rep.build_report([m3_p, s424_p], control_path=ctrl_p, out_dir=out_dir)

            self.assertEqual(report['winner_run_name'], 'enc_mdlm_full_17m_b256_lr424e4')
            self.assertIn('enc_mdlm_full_17m_b256_lr424e4', report['passing_arms'])
            self.assertAlmostEqual(report['matched_wall_minutes'], (20 * 473.0) / 60.0, places=2)
            for fname in (
                'batch256_val_loss_epoch_and_time.html',
                'batch256_unguided_legality_epoch_and_time.html',
                'batch256_rule_breaks_16_20.html',
                'batch256_rule_curves_1_20.html',
            ):
                p = out_dir / 'figures' / fname
                self.assertTrue(p.is_file(), f'Missing figure {fname}')
                html = p.read_text()
                self.assertIn('echarts', html)
            self.assertTrue((out_dir / 'batch256_summary.json').is_file())
            self.assertTrue((out_dir / 'batch256_summary.md').is_file())

    def test_build_report_flags_legality_drop_and_val_loss_miss(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctrl_p = root / 'ctrl.json'
            bad_p = root / 'bad.json'
            ctrl_p.write_text(json.dumps(_make_run_json(
                run_name='enc_mdlm_full_17m_b128_lr3e4',
                reader_name='Control 3e-4, batch 128',
                global_batch=128,
                micro_batch=128,
                peak_lr=3e-4,
                warmup_steps=1000,
                ema_decay=0.999,
                val_offset=0.0,
                ep_seconds=519.0,
                legal_per_ep=24,
            )))
            bad_p.write_text(json.dumps(_make_run_json(
                run_name='enc_mdlm_full_17m_b256_lr3e4',
                reader_name='Matched 3e-4, batch 256',
                global_batch=256,
                micro_batch=256,
                peak_lr=3e-4,
                warmup_steps=500,
                ema_decay=0.998,
                val_offset=0.0050,
                ep_seconds=473.0,
                legal_per_ep=8,
            )))
            report = rep.build_report([bad_p], control_path=ctrl_p, out_dir=root / 'report')
            arm = next(a for a in report['arms'] if a['run_name'] == 'enc_mdlm_full_17m_b256_lr3e4')
            self.assertFalse(arm['val_loss_parity_passed'])
            self.assertFalse(arm['legality_parity_passed'])
            self.assertFalse(arm['passes_all'])
            self.assertIsNone(report['winner_run_name'])


if __name__ == '__main__':
    unittest.main()
