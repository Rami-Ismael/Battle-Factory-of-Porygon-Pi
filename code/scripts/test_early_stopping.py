"""CPU tests for the shared EarlyStopper extracted from diffusion84.Model84.train_new (#409).

Verifies best-loss tracking, threshold-gated patience resets, mid-epoch/interval stopping,
non-finite loss failure, and exact state_dict save/restore for checkpoint resume.
"""
import json
import math
import unittest

import repo_paths  # noqa: F401
from early_stopping import (
    CheckpointSelector,
    EarlyStopper,
    TrainingSelection,
    selection_key_from_entry,
)


class EarlyStopperTest(unittest.TestCase):
    def test_improves_stalls_three_intervals_and_stops_identifying_best(self):
        stopper = EarlyStopper(patience=3, threshold=0.001)
        # Index 0 baseline, improves at 1 and 2, stalls at 3, 4, 5 -> stops at 5 with best at 2.
        trace = [
            (0, 9.50, True, False),
            (1, 5.00, True, False),
            (2, 4.00, True, False),
            (3, 4.10, False, False),
            (4, 4.05, False, False),
            (5, 4.02, False, True),
        ]
        for idx, loss, exp_best, exp_stop in trace:
            is_best, should_stop = stopper.observe(idx, loss, meta={'update': idx * 5})
            self.assertEqual((is_best, should_stop), (exp_best, exp_stop), f'index {idx}')
        self.assertEqual(stopper.best_index, 2)
        self.assertAlmostEqual(stopper.best, 4.00)
        self.assertEqual(stopper.best_meta, {'update': 10})

    def test_gain_below_threshold_updates_best_without_resetting_patience(self):
        stopper = EarlyStopper(patience=3, threshold=0.01)
        self.assertEqual(stopper.observe(1, 5.00), (True, False))   # best=5.00, reset=1
        self.assertEqual(stopper.observe(2, 4.995), (True, False))  # smaller than 0.01 -> best=4.995, reset stays 1
        self.assertEqual(stopper.observe(3, 4.994), (True, False))  # best=4.994, reset stays 1
        self.assertEqual(stopper.observe(4, 4.993), (True, True))   # 4 - 1 >= 3 -> stops, keeping index 4 as best
        self.assertEqual(stopper.best_index, 4)
        self.assertAlmostEqual(stopper.best, 4.993)

    def test_zero_threshold_resets_patience_on_any_strict_improvement(self):
        stopper = EarlyStopper(patience=2, threshold=0.0)
        self.assertEqual(stopper.observe(1, 5.00), (True, False))
        self.assertEqual(stopper.observe(2, 4.9999), (True, False))
        self.assertEqual(stopper.observe(3, 5.01), (False, False))
        self.assertEqual(stopper.observe(4, 5.02), (False, True))
        self.assertEqual(stopper.best_index, 2)

    def test_patience_none_tracks_best_without_stopping(self):
        stopper = EarlyStopper(patience=None, threshold=0.001)
        for idx, loss in enumerate([4.0, 5.0, 6.0, 7.0, 8.0], start=1):
            is_best, should_stop = stopper.observe(idx, loss)
            self.assertEqual(is_best, idx == 1)
            self.assertFalse(should_stop)
        self.assertEqual(stopper.best_index, 1)

    def test_non_finite_loss_raises(self):
        stopper = EarlyStopper(patience=3, threshold=0.001)
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(RuntimeError):
                stopper.observe(1, bad)

    def test_state_dict_roundtrip_matches_uninterrupted_trace(self):
        full = EarlyStopper(patience=3, threshold=0.01)
        resumed = EarlyStopper(patience=3, threshold=0.01)
        first_half = [(0, 6.0), (1, 4.0), (2, 4.05)]
        second_half = [(3, 4.04), (4, 4.03)]

        for idx, loss in first_half:
            full.observe(idx, loss, meta={'update': idx * 4})
            resumed.observe(idx, loss, meta={'update': idx * 4})

        saved = resumed.state_dict()
        restored = EarlyStopper()
        restored.load_state_dict(saved)

        for idx, loss in second_half:
            self.assertEqual(
                full.observe(idx, loss, meta={'update': idx * 4}),
                restored.observe(idx, loss, meta={'update': idx * 4}),
            )
        self.assertEqual(full.state_dict(), restored.state_dict())


class CheckpointSelectorTest(unittest.TestCase):
    def test_lexicographic_ordering_illegal_unreadable_errors_then_val_loss(self):
        sel = CheckpointSelector('unguided_illegal_share')
        # Ep 0: untrained all-unreadable baseline (illegal=1.0, unreadable=1.0, errors=1.0, val=4.0)
        self.assertTrue(sel.observe(0, (1.0, 1.0, 1.0, 4.0), meta={'val_loss': 4.0}))
        # Ep 1: readable but still 100% illegal with 6 Showdown errors/team -> MUST beat unreadable ep 0 (H1)!
        self.assertTrue(sel.observe(1, (1.0, 0.0, 6.0, 4.5), meta={'val_loss': 4.5}))
        # Ep 2: tied illegal & unreadable, fewer errors/team (even though val_loss rose) -> wins!
        self.assertTrue(sel.observe(2, (1.0, 0.0, 3.5, 4.7), meta={'val_loss': 4.7}))
        # Ep 3: tied illegal, unreadable & errors_per_team, lower val_loss -> wins!
        self.assertTrue(sel.observe(3, (1.0, 0.0, 3.5, 3.9), meta={'val_loss': 3.9}))
        # Ep 4: exact 4-way tie -> keep earlier epoch (3)
        self.assertFalse(sel.observe(4, (1.0, 0.0, 3.5, 3.9), meta={'val_loss': 3.9}))
        self.assertEqual(sel.best_index, 3)
        # Ep 5: strictly lower illegal_share wins even if errors and val_loss worsen
        self.assertTrue(sel.observe(5, (0.50, 0.0, 4.0, 4.8), meta={'val_loss': 4.8}))
        # Ep 6: same illegal_share but higher unreadable_share (mid-training [EOS] truncation) loses despite fewer errors!
        self.assertFalse(sel.observe(6, (0.50, 0.25, 1.5, 1.0), meta={'val_loss': 1.0}))
        self.assertEqual(sel.best_index, 5)
        self.assertAlmostEqual(sel.best_value, 0.50)

        summary = sel.summary_fields()
        self.assertEqual(summary['best_epoch'], 5)
        self.assertEqual(summary['best_metric'], 'unguided_illegal_share')
        self.assertAlmostEqual(summary['best_metric_value'], 0.50)
        self.assertEqual(summary['best_selection_key'], [0.50, 0.0, 4.0, 4.8])
        self.assertAlmostEqual(summary['best_illegal_share'], 0.50)
        self.assertAlmostEqual(summary['best_unreadable_share'], 0.0)
        self.assertAlmostEqual(summary['best_errors_per_team'], 4.0)
        self.assertAlmostEqual(summary['best_val_loss_at_best_epoch'], 4.8)

    def test_non_finite_key_raises_without_mutating_state(self):
        sel = CheckpointSelector('unguided_illegal_share')
        self.assertTrue(sel.observe(0, (0.5, 0.0, 2.0, 1.5)))
        for bad in ((math.nan, 0.0, 1.0, 1.0), (0.4, math.inf, 1.0, 1.0), (0.4, 0.0, 1.0, -math.inf)):
            with self.assertRaises(RuntimeError):
                sel.observe(1, bad)
        self.assertEqual(sel.best_index, 0)
        self.assertEqual(sel.best_key, (0.5, 0.0, 2.0, 1.5))

    def test_state_dict_json_roundtrip_and_resume_parity(self):
        full = CheckpointSelector('unguided_illegal_share')
        resumed = CheckpointSelector('unguided_illegal_share')
        first_half = [(0, (1.0, 1.0, 1.0, 3.0)), (1, (0.75, 0.0, 5.0, 2.5)), (2, (0.75, 0.0, 5.0, 2.6))]
        second_half = [(3, (0.75, 0.0, 4.0, 2.7)), (4, (0.50, 0.0, 2.0, 2.8))]

        for idx, key in first_half:
            full.observe(idx, key, meta={'step': idx * 10})
            resumed.observe(idx, key, meta={'step': idx * 10})

        encoded = json.loads(json.dumps(resumed.state_dict()))
        restored = CheckpointSelector()
        restored.load_state_dict(encoded)

        for idx, key in second_half:
            self.assertEqual(
                full.observe(idx, key, meta={'step': idx * 10}),
                restored.observe(idx, key, meta={'step': idx * 10}),
            )
        self.assertEqual(full.state_dict(), restored.state_dict())

    def test_selection_key_from_entry_supports_both_unguided_schemas_and_rejects_missing(self):
        ettin_entry = {
            'val_loss': 1.25,
            'val_unweighted_ce': 2.0,
            'illegal_share': 0.25,
            'unreadable_share': 0.0,
            'errors_per_team': 0.5,
            'unguided_legality': {'illegal_share': 0.5, 'unreadable_share': 0.125, 'errors_per_team': 1.5},
        }
        bpe_entry = {
            'val_loss': 1.25,
            'illegal_share': 0.25,
            'unreadable_share': 0.0,
            'errors_per_team': 0.5,
            'unguided': {'illegal_share': 0.625, 'unreadable_share': 0.25, 'errors_per_team': 2.0},
        }
        self.assertEqual(selection_key_from_entry(ettin_entry, 'unguided_illegal_share'), (0.5, 0.125, 1.5, 1.25))
        self.assertEqual(selection_key_from_entry(bpe_entry, 'unguided_illegal_share'), (0.625, 0.25, 2.0, 1.25))
        self.assertEqual(selection_key_from_entry(ettin_entry, 'guided_illegal_share'), (0.25, 0.0, 0.5, 1.25))
        self.assertEqual(selection_key_from_entry(ettin_entry, 'val_loss'), (1.25,))
        self.assertEqual(selection_key_from_entry(ettin_entry, 'val_unweighted_ce'), (2.0,))

        with self.assertRaises(ValueError):
            selection_key_from_entry({'val_loss': 1.0, 'illegal_share': 0.2, 'unreadable_share': 0.0, 'errors_per_team': 0.4}, 'unguided_illegal_share')

    def test_training_selection_coordinator_tracks_true_min_val_loss_and_guards_legacy_hydration(self):
        ts = TrainingSelection(best_metric='unguided_illegal_share', stop_metric='val_unweighted_ce', patience=2)
        d0 = ts.observe_entry(0, {
            'val_loss': 1.5, 'val_unweighted_ce': 4.0,
            'unguided_legality': {'illegal_share': 1.0, 'unreadable_share': 1.0, 'errors_per_team': 1.0},
        }, step=0)
        self.assertEqual((d0.is_best, d0.should_stop, d0.non_finite), (True, False, False))

        # Epoch 1 lowers val_unweighted_ce (stop metric) AND becomes readable illegal, while val_loss rises to 2.0.
        d1 = ts.observe_entry(1, {
            'val_loss': 2.0, 'val_unweighted_ce': 3.0,
            'unguided_legality': {'illegal_share': 1.0, 'unreadable_share': 0.0, 'errors_per_team': 5.0},
        }, step=10, train_loss=2.5)
        self.assertEqual((d1.is_best, d1.should_stop, d1.non_finite), (True, False, False))

        # Non-finite entry returns non_finite=True without mutating state.
        d_bad = ts.observe_entry(2, {
            'val_loss': math.nan, 'val_unweighted_ce': 2.0,
            'unguided_legality': {'illegal_share': 0.0, 'unreadable_share': 0.0, 'errors_per_team': 0.0},
        }, step=20, train_loss=2.0)
        self.assertEqual((d_bad.is_best, d_bad.should_stop, d_bad.non_finite), (False, False, True))

        summary = ts.summary()
        self.assertEqual(summary['best_epoch'], 1)
        self.assertEqual(summary['best_stop_metric_epoch'], 1)
        self.assertAlmostEqual(summary['best_stop_metric_value'], 3.0)
        self.assertEqual(summary['best_val_loss_epoch'], 0)
        self.assertAlmostEqual(summary['best_val_loss'], 1.5)

        # Round-trip state_dict through JSON.
        restored = TrainingSelection(best_metric='unguided_illegal_share', stop_metric='val_unweighted_ce', patience=2)
        restored.load_state_dict(json.loads(json.dumps(ts.state_dict())))
        self.assertEqual(restored.summary(), summary)

        # Loss-based selection with unguided-only curves (guided_legality_mode='off') still records unguided legality metadata.
        ts_val = TrainingSelection(best_metric='val_loss', stop_metric='val_loss', patience=2)
        ts_val.observe_entry(1, {
            'val_loss': 1.25,
            'guided_legality_evaluated': False,
            'unguided_legality': {'illegal_share': 0.375, 'unreadable_share': 0.0, 'errors_per_team': 0.75},
        }, step=10, train_loss=1.5)
        val_sum = ts_val.summary()
        self.assertAlmostEqual(val_sum['best_illegal_share'], 0.375)
        self.assertAlmostEqual(val_sum['best_unreadable_share'], 0.0)
        self.assertAlmostEqual(val_sum['best_errors_per_team'], 0.75)

        # Legacy stopper-only hydration must reject illegal-share metrics.
        with self.assertRaisesRegex(ValueError, 'Cannot hydrate'):
            ts.load_legacy_stopper_state(ts.stopper.state_dict())


if __name__ == '__main__':
    unittest.main()
