"""CPU-only unit tests for the five-stage Ettin MDLM evaluation harness (`code/scripts/ettin_mdlm_eval.py`)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import ettin_mdlm_eval as eeval
import ettin_mdlm_report as ereport


def _fake_team(offset: int = 0) -> list[dict]:
    species = ['Incineroar', 'Flutter Mane', 'Rillaboom', 'Urshifu', 'Amoonguss', 'Pelipper']
    items = ['Sitrus Berry', 'Booster Energy', 'Assault Vest', 'Choice Scarf', 'Rocky Helmet', 'Focus Sash']
    abilities = ['Intimidate', 'Protosynthesis', 'Grassy Surge', 'Unseen Fist', 'Regenerator', 'Drizzle']
    team = []
    for i in range(6):
        idx = (i + offset) % 6
        team.append({
            'slot': i + 1,
            'species': species[idx],
            'item': items[idx],
            'ability': abilities[idx],
            'moves': ['Protect', 'Fake Out', 'Flare Blitz', 'Parting Shot'],
            'nature': 'Careful' if i % 2 == 0 else 'Serious',
            'statPoints': {'HP': 20, 'Atk': 10, 'Def': 10, 'SpA': 0, 'SpD': 16, 'Spe': 10},
            'ivs': {'HP': 31, 'Atk': 31, 'Def': 31, 'SpA': 31, 'SpD': 31, 'Spe': 31},
            'level': 50,
        })
    return team


class EttinEvalHarnessTests(unittest.TestCase):
    def test_wilson_ci_and_paired_diff_bootstrap(self) -> None:
        ci = eeval.wilson_ci(128, 256)
        self.assertAlmostEqual(ci['rate'], 0.5, places=6)
        self.assertGreater(ci['lo'], 0.43)
        self.assertLess(ci['lo'], 0.50)
        self.assertGreater(ci['hi'], 0.50)
        self.assertLess(ci['hi'], 0.57)
        empty = eeval.wilson_ci(0, 0)
        self.assertIsNone(empty['rate'])

        boot = eeval.paired_diff_bootstrap([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], n_boot=500)
        self.assertAlmostEqual(boot['diff'], 1.0, places=6)
        self.assertAlmostEqual(boot['lo'], 1.0, places=6)
        self.assertAlmostEqual(boot['hi'], 1.0, places=6)

    def test_stage1_matched_epochs_and_early_deltas(self) -> None:
        def _make_run(reader: str, move_err: float, sp_err: float) -> dict:
            curves = []
            for ep in range(1, 11):
                curves.append({
                    'epoch': ep,
                    'step': ep * 1673,
                    'val_loss': 5.0 - 0.1 * ep,
                    'val_value_ce': 4.0 - 0.1 * ep,
                    'val_pad_ce': 0.5,
                    'train_loss': 5.2 - 0.1 * ep,
                    'guided_legality_evaluated': False,
                    'unguided_legality': {
                        'illegal_share': 0.8 - 0.02 * ep,
                        'rule_shares': {
                            "move the species can't learn": move_err,
                            "ability the species can't have": move_err * 0.5,
                            'wrong Mega Stone': 0.05,
                            'Stat Points over 66': sp_err,
                        },
                    },
                })
            return {
                'reader_name': reader,
                'best_epoch': 10,
                'best_val_loss': 4.0,
                'stopped_epoch': 10,
                'stop_reason': 'early_stopping',
                'curves': curves,
            }

        out = eeval.summarize_stage1({
            'enc_mdlm_full_17m': _make_run('Pretrained Ettin 17M', 0.20, 0.40),
            'enc_mdlm_rand_17m': _make_run('Random-init Ettin 17M', 0.55, 0.42),
        })
        self.assertIn('1', out['arms']['enc_mdlm_full_17m']['matched_epochs'])
        self.assertIn('10', out['arms']['enc_mdlm_full_17m']['matched_epochs'])
        self.assertEqual(out['arms']['enc_mdlm_full_17m']['best_metric'], 'val_loss')
        self.assertEqual(out['arms']['enc_mdlm_full_17m']['best_val_loss_epoch'], 10)
        deltas = out['pretrained_vs_random_early']['early_ep1_10_gen3_9_rules_delta_pre_minus_rand']
        self.assertAlmostEqual(deltas["move the species can't learn"], -0.35, places=6)
        sp_deltas = out['pretrained_vs_random_early']['early_ep1_10_champions_rules_delta_pre_minus_rand']
        self.assertAlmostEqual(sp_deltas['Stat Points over 66'], -0.02, places=6)

    def test_gate_a_enforced(self) -> None:
        diverse_fields = {
            'effective_species': 24.5,
            'distinct_lineups': 64,
            'effective_species_legal': 21.0,
            'distinct_lineups_legal': 42,
        }
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            low = tmp / 'stage2_low.json'
            low.write_text(json.dumps({
                'checkpoint': {'checkpoint_sha256': 'sha_a'},
                'unconstrained_256': {
                    'first_try_legal': {'k': 108, 'n': 256, 'rate': 108 / 256},
                    **diverse_fields,
                    'gate_a_passed': False,
                },
            }))
            with self.assertRaisesRegex(RuntimeError, 'Gate A FAILED'):
                eeval.check_gate_a(low, expected_checkpoint_sha256='sha_a')

            over = eeval.check_gate_a(low, expected_checkpoint_sha256='sha_a', ignore_gate=True)
            self.assertTrue(over['override'])
            self.assertFalse(over['gate_a_passed'])
            self.assertFalse(over['legality_passed'])
            self.assertTrue(over['diversity_passed'])

            # Single-line-up CFG mode collapse (e.g. 90% legal, eff_sp=6.0, 1 lineup) MUST FAIL Gate A.
            collapsed = tmp / 'stage2_collapsed.json'
            collapsed.write_text(json.dumps({
                'checkpoint': {'checkpoint_sha256': 'sha_c'},
                'unconstrained_256': {
                    'first_try_legal': {'k': 230, 'n': 256, 'rate': 230 / 256},
                    'effective_species': 6.0,
                    'distinct_lineups': 1,
                    'effective_species_legal': 6.0,
                    'distinct_lineups_legal': 1,
                    'gate_a_passed': False,
                },
            }))
            with self.assertRaisesRegex(RuntimeError, 'effective_species=6.00.*distinct_lineups=1'):
                eeval.check_gate_a(collapsed, expected_checkpoint_sha256='sha_c')
            over_c = eeval.check_gate_a(collapsed, expected_checkpoint_sha256='sha_c', ignore_gate=True)
            self.assertTrue(over_c['legality_passed'])
            self.assertFalse(over_c['diversity_passed'])
            self.assertFalse(over_c['gate_a_passed'])

            # Split collapse: diverse illegal draws, but 100% of legal teams are 1 repeated line-up -> MUST FAIL.
            split_collapsed = tmp / 'stage2_split_collapsed.json'
            split_collapsed.write_text(json.dumps({
                'checkpoint': {'checkpoint_sha256': 'sha_s'},
                'unconstrained_256': {
                    'first_try_legal': {'k': 130, 'n': 256, 'rate': 130 / 256},
                    'effective_species': 22.0,
                    'distinct_lineups': 127,
                    'effective_species_legal': 6.0,
                    'distinct_lineups_legal': 1,
                },
            }))
            with self.assertRaisesRegex(RuntimeError, 'effective_species_legal=6.00.*distinct_lineups_legal=1'):
                eeval.check_gate_a(split_collapsed, expected_checkpoint_sha256='sha_s')

            # Missing diversity metadata MUST fail closed.
            missing_div = tmp / 'stage2_missing_div.json'
            missing_div.write_text(json.dumps({
                'checkpoint': {'checkpoint_sha256': 'sha_m'},
                'unconstrained_256': {'first_try_legal': {'k': 150, 'n': 256, 'rate': 150 / 256}},
            }))
            with self.assertRaisesRegex(RuntimeError, 'missing diversity metrics'):
                eeval.check_gate_a(missing_div, expected_checkpoint_sha256='sha_m')

            high = tmp / 'stage2_high.json'
            high.write_text(json.dumps({
                'checkpoint': {'checkpoint_sha256': 'sha_b'},
                'unconstrained_256': {
                    'first_try_legal': {'k': 141, 'n': 256, 'rate': 141 / 256},
                    **diverse_fields,
                    'gate_a_passed': True,
                },
            }))
            ok = eeval.check_gate_a(high, expected_checkpoint_sha256='sha_b')
            self.assertTrue(ok['gate_a_passed'])
            self.assertTrue(ok['legality_passed'])
            self.assertTrue(ok['diversity_passed'])
            self.assertEqual(ok['failure_reasons'], [])
            self.assertFalse(ok['override'])
            with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
                eeval.check_gate_a(high, expected_checkpoint_sha256='sha_wrong')

            tiny = tmp / 'stage2_tiny.json'
            tiny.write_text(json.dumps({
                'checkpoint': {'checkpoint_sha256': 'sha_b'},
                'unconstrained_256': {
                    'first_try_legal': {'k': 4, 'n': 4, 'rate': 1.0},
                    **diverse_fields,
                    'gate_a_passed': True,
                },
            }))
            with self.assertRaisesRegex(RuntimeError, 'too few draws'):
                eeval.check_gate_a(tiny, expected_checkpoint_sha256='sha_b')

    def test_heldout_48_keys_format_and_repo_example_match(self) -> None:
        import team_codec

        heldout = eeval.load_heldout_48_keys()
        self.assertEqual(len(heldout), 50)
        self.assertTrue(all(isinstance(k, str) and len(k) == 40 for k in heldout))

        groups = team_codec.load_excluded_groups(team_codec.EXCLUDED_TEAMS_FILE)
        self.assertEqual(heldout, groups['ranks51_100'])
        self.assertTrue(groups['heldout_grid'].issubset(heldout))

        example_path = Path(__file__).resolve().parents[1] / 'data/inplace-example-team.json'
        example_team = json.loads(example_path.read_text())['team']
        example_key = team_codec.team_48_key(example_team)
        self.assertIn(example_key, groups['top50'])
        self.assertNotIn(example_key, heldout)

        t1 = _fake_team(0)
        t2 = [dict(m) for m in reversed(_fake_team(0))]
        for i, mon in enumerate(t2):
            mon['slot'] = i + 1
            mon['moves'] = list(reversed(mon['moves']))
            mon['statPoints'] = dict.fromkeys(mon['statPoints'], 0)
            if mon['nature'] == 'Serious':
                mon['nature'] = 'Hardy'
        self.assertEqual(team_codec.team_48_key(t1), team_codec.team_48_key(t2))

    def test_heldout_48_keys_match_mask_lab_teams(self) -> None:
        import jev_fill
        import team_codec

        tasks_path = jev_fill.GRIDS[eeval.ipg.GRID] / 'eval2.tasks.json'
        if not tasks_path.exists():
            self.skipTest(f'needs local vault Mask Lab grid ({tasks_path})')
        heldout = eeval.load_heldout_48_keys()
        self.assertGreater(len(heldout), 0)
        base_teams = eeval._default_heldout_base_teams()
        self.assertGreaterEqual(len(base_teams), 5)
        for src, team in base_teams.items():
            key = team_codec.team_48_key(team)
            self.assertIn(key, heldout, f'Held-out Mask Lab team {src} did not match load_heldout_48_keys()')

    def test_duplicate_probe_task_builder_and_summary(self) -> None:
        base = {'MB198': _fake_team(0)}
        tasks = eeval.build_duplicate_probe_tasks(base)
        self.assertEqual(len(tasks), 48)
        adj = [t for t in tasks if t['distance_group'] == 'adjacent']
        dist = [t for t in tasks if t['distance_group'] == 'distant']
        self.assertEqual(len(adj), 24)
        self.assertEqual(len(dist), 24)
        self.assertEqual({t['pair_key'] for t in adj}, {t['pair_key'] for t in dist})
        for t in adj:
            self.assertEqual(abs(t['target_slot'] - t['anchor_slot']), 1)
        for t in dist:
            self.assertGreaterEqual(abs(t['target_slot'] - t['anchor_slot']), 3)

        fake_rows = []
        for t in tasks:
            is_dist = t['distance_group'] == 'distant'
            fake_rows.append({
                'id': f"{t['id']}_d0",
                'pair_key': t['pair_key'],
                'probe_mode': t['probe_mode'],
                'distance_group': t['distance_group'],
                'draw_seed': 0,
                'token_distance': 420 if is_dist else 104,
                'legal': not is_dist,
                'dup_anchor_species': is_dist and t['probe_mode'] == 'whole_pokemon',
                'dup_anchor_item': is_dist,
                'any_species_clause_broken': is_dist and t['probe_mode'] == 'whole_pokemon',
                'any_item_clause_broken': is_dist,
            })
        summary = eeval.summarize_duplicate_probe(fake_rows)
        wp = summary['whole_pokemon']
        self.assertAlmostEqual(wp['groups']['adjacent']['mean_token_distance'], 104.0, places=6)
        self.assertAlmostEqual(wp['groups']['distant']['mean_token_distance'], 420.0, places=6)
        self.assertAlmostEqual(
            wp['paired_distant_minus_adjacent']['dup_anchor_species_distant_minus_adjacent']['diff'], 1.0, places=6
        )
        self.assertAlmostEqual(
            wp['paired_distant_minus_adjacent']['legal_distant_minus_adjacent']['diff'], -1.0, places=6
        )

    def test_mask_lab_summary_by_family_and_size(self) -> None:
        base_rules = dict.fromkeys(eeval.ipg.RULES, False)
        rows = [
            {'id': 'a', 'task': 'items', 'k': 1, 'legal': True, 'showdown_accepts': True, 'recovered': True,
             'copied_visible': 0, 'rules': dict(base_rules)},
            {'id': 'b', 'task': 'items', 'k': 2, 'legal': False, 'showdown_accepts': False, 'recovered': False,
             'copied_visible': 1, 'rules': {**base_rules, 'item used more than once': True}},
            {'id': 'c', 'task': 'pokemon', 'k': 1, 'legal': True, 'showdown_accepts': True, 'recovered': False,
             'copied_visible': 0, 'rules': dict(base_rules)},
        ]
        s = eeval.summarize_mask_lab_rows(rows)
        self.assertEqual(s['overall']['legal']['k'], 2)
        self.assertEqual(s['overall']['legal']['n'], 3)
        self.assertAlmostEqual(s['by_family']['items']['legal']['rate'], 0.5, places=6)
        self.assertAlmostEqual(s['by_family']['pokemon']['legal']['rate'], 1.0, places=6)
        self.assertAlmostEqual(s['by_size']['1']['legal']['rate'], 1.0, places=6)
        self.assertAlmostEqual(s['by_family_and_size']['items:k=2']['legal']['rate'], 0.0, places=6)

    def test_report_writes_all_echarts_pages(self) -> None:
        base_rules = dict.fromkeys(eeval.ipg.RULES, 0.2)
        raw_runs = {
            'enc_mdlm_full_17m': {
                'reader_name': 'Pretrained Ettin 17M',
                'best_epoch': 2,
                'best_val_loss': 3.5,
                'stopped_epoch': 2,
                'stop_reason': 'epoch_cap',
                'curves': [
                    {
                        'epoch': 1, 'step': 1673, 'val_loss': 4.0, 'val_value_ce': 3.2, 'val_pad_ce': 0.4,
                        'guided_legality_evaluated': False,
                        'unguided_legality': {'illegal_share': 0.7, 'rule_shares': base_rules},
                    },
                    {
                        'epoch': 2, 'step': 3346, 'val_loss': 3.5, 'val_value_ce': 2.8, 'val_pad_ce': 0.3,
                        'guided_legality_evaluated': False,
                        'unguided_legality': {'illegal_share': 0.4, 'rule_shares': base_rules},
                    },
                ],
            },
        }
        stage3 = {
            'enc_mdlm_full_17m': {
                'mask_lab_270': {
                    'summary': {
                        'by_family': {
                            f: {'legal': {'rate': 0.6}}
                            for f in ('items', 'abilities', 'natures', 'stats', 'moves', 'pokemon')
                        }
                    }
                }
            }
        }
        fp_cells = [
            {
                'arm': 'net84_foul_play_ridge_214k_conf_notables',
                'numerator': 12,
                'ask': 0.5,
                'seed': 1,
                'tried': 40,
                'rejected': 8,
                'pastes': ['p1', 'p2'],
                'y': [0.48, 0.52],
                'battles': 98,
                'cache_metrics': {'recalled_unique_battles': 49, 'new_battles_simulated': 49, 'db_cache_hit_rate': 0.5,
                                  'duplicate_teams': 0, 'total_teams': 2, 'exact_training_copies': 0},
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            out = ereport.build_report(
                raw_runs=raw_runs,
                stage2_by_arm={},
                stage3_by_arm=stage3,
                stage4_cells_by_arm={'net84_foul_play_ridge_214k_conf_notables': fp_cells},
                stage5_cells_by_arm={'net84_foul_play_ridge_214k_conf_notables': fp_cells},
                out_dir=Path(td),
            )
            self.assertEqual(len(out['figures']), 5)
            yc = out['stage4']['arms']['net84_foul_play_ridge_214k_conf_notables']['yield_and_cache']
            self.assertAlmostEqual(yc['db_cache_hit_rate'], 0.5, places=6)
            self.assertEqual(yc['new_battles'], 49)
            self.assertTrue((Path(td) / 'ettin_eval_report.md').exists())
            for fig_path in out['figures']:
                html = Path(fig_path).read_text()
                self.assertIn('echarts@6.1.0', html)
                self.assertIn('focus', html)
            stage1_main = (Path(td) / 'figures' / 'stage1_training_and_rules.html').read_text()
            self.assertIn('0.7', stage1_main)
            self.assertIn('0.4', stage1_main)
            stage1_rules = (Path(td) / 'figures' / 'stage1_rule_breakdown.html').read_text()
            self.assertIn('0.2', stage1_rules)

    def test_sort_task_moves_meta_and_eval_origins(self) -> None:
        import matchup_cache_metrics as mcm

        self.assertTrue(mcm._is_eval_origin('ettin_fp:enc_mdlm_full_17m_a12of24_s1'))
        self.assertTrue(mcm._is_eval_origin('ettin_bc:enc_mdlm_rand_17m_a12of24_s1'))

        team = _fake_team(0)
        team[0]['moves'] = ['Protect', 'Fake Out', 'Wave Crash', 'Aqua Jet']
        team[1]['moves'] = ['Protect', '', 'Wave Crash', '']
        masked = [dict(m) for m in team]
        masked[0] = {**team[0], 'moves': ['Protect', None, 'Wave Crash', 'Aqua Jet']}
        masked[1] = {**team[1], 'moves': ['Protect', '', None, '']}
        task = {'id': 'm1', 'masked_paths': ['team[0].moves[1]', 'team[1].moves[2]'], 'masked_team': masked, 'original': team}
        sorted_t = eeval.sort_task_moves_alphabetically(task)
        self.assertEqual(sorted_t['original'][0]['moves'], ['Aqua Jet', 'Fake Out', 'Protect', 'Wave Crash'])
        self.assertEqual(sorted_t['masked_team'][0]['moves'], ['Aqua Jet', None, 'Protect', 'Wave Crash'])
        self.assertEqual(sorted_t['original'][1]['moves'], ['Protect', 'Wave Crash', '', ''])
        self.assertEqual(sorted_t['masked_team'][1]['moves'], ['Protect', None, '', ''])
        self.assertEqual(sorted_t['masked_paths'], ['team[0].moves[1]', 'team[1].moves[1]'])

        # Stage 2 CLI defaults to matching the checkpoint's shuffling config, with explicit override flags.
        p = eeval.build_arg_parser()
        args_default = p.parse_args(['stage2', '--checkpoint', 'c.pt', '--table', 't.npz', '--out', 'o.json'])
        self.assertIsNone(args_default.shuffle_heldout_order)
        args_on = p.parse_args(
            ['stage2', '--checkpoint', 'c.pt', '--table', 't.npz', '--out', 'o.json', '--shuffle-heldout-order']
        )
        self.assertTrue(args_on.shuffle_heldout_order)
        args_off = p.parse_args(
            ['stage2', '--checkpoint', 'c.pt', '--table', 't.npz', '--out', 'o.json', '--no-shuffle-heldout-order']
        )
        self.assertFalse(args_off.shuffle_heldout_order)
        self.assertEqual(eeval._resolve_stage2_shuffle_flags({'val_shuffle_slots': True, 'shuffle_moves': True}, None), (True, True))
        self.assertEqual(eeval._resolve_stage2_shuffle_flags({'val_shuffle_slots': False, 'shuffle_moves': False}, None), (False, False))
        self.assertEqual(eeval._resolve_stage2_shuffle_flags({}, True), (True, True))
        self.assertEqual(eeval._resolve_stage2_shuffle_flags({'val_shuffle_slots': True, 'shuffle_moves': True}, False), (False, False))
        # Missing/unknown metadata (legacy or in-between checkpoints) must require an explicit CLI flag.
        with self.assertRaisesRegex(ValueError, 'shuffle-heldout-order'):
            eeval._resolve_stage2_shuffle_flags({}, None)
        with self.assertRaisesRegex(ValueError, 'shuffle-heldout-order'):
            eeval._resolve_stage2_shuffle_flags({'val_shuffle_slots': None, 'shuffle_moves': None}, None)

    def test_stage2_checkpoint_metadata_and_shuffle_wiring_end_to_end(self) -> None:
        from unittest import mock

        import ettin_mdlm_checkpoint as eckpt
        import ettin_mdlm_data as edata
        import ettin_mdlm_objective as eobj
        import numpy as np
        import torch
        from test_ettin_mdlm import FakeEttinTokenizer
        from test_ettin_mdlm_checkpoint import FakeHubModelAdapter

        tok = FakeEttinTokenizer()
        hub = FakeHubModelAdapter(vocab_size=2048, dim=8)
        model = eckpt.build_model('17m', init_mode='random', seed=0, hub=hub)

        with tempfile.TemporaryDirectory() as td:
            new_ckpt = Path(td) / 'new.pt'
            legacy_ckpt = Path(td) / 'legacy.pt'
            eckpt.atomic_save_torch(
                new_ckpt,
                {
                    'scale': '17m',
                    'init_mode': 'pretrained',
                    'null_ask': edata.NULL_ASK,
                    'epoch': 5,
                    'step': 100,
                    'model_state_dict': model.state_dict(),
                    'config': {'shuffle_slots': True, 'shuffle_moves': True, 'val_shuffle_slots': True},
                },
            )
            eckpt.atomic_save_torch(
                legacy_ckpt,
                {
                    'scale': '17m',
                    'init_mode': 'pretrained',
                    'null_ask': edata.NULL_ASK,
                    'epoch': 5,
                    'step': 100,
                    'model_state_dict': model.state_dict(),
                    'config': {'shuffle_slots': True},
                },
            )

            _, new_meta = eckpt.load_ema_checkpoint(new_ckpt, device=torch.device('cpu'), hub=hub)
            _, legacy_meta = eckpt.load_ema_checkpoint(legacy_ckpt, device=torch.device('cpu'), hub=hub)

            self.assertIs(new_meta['shuffle_moves'], True)
            self.assertIs(new_meta['val_shuffle_slots'], True)
            self.assertIsNone(legacy_meta['shuffle_moves'])
            self.assertIsNone(legacy_meta['val_shuffle_slots'])

            # Verify run_stage2_ettin actually forwards resolved shuffle flags into EttinMdlmObjective.evaluate_val.
            fake_data = {
                'sha256': edata.EXPECTED_TABLE_SHA256,
                'train_x': np.zeros((2, 84), dtype=np.int16),
                'val_x': np.zeros((2, 84), dtype=np.int16),
            }
            seen_calls: list[tuple[bool, bool]] = []

            def _spy_det_val(*_a, **kw):
                seen_calls.append((bool(kw['shuffle_slots']), bool(kw['shuffle_moves'])))
                return {'loss': 1.0, 'value_ce': 1.0, 'pad_ce': 0.1, 'by_stratum': {}}

            fake_rules = dict.fromkeys(eeval.ipg.RULES, 0.0)
            guided_legality = {
                'legal_count': 3, 'legality_teams': 4, 'illegal_share': 0.25, 'copied_share': 0.0,
                'effective_species': 6.0, 'distinct_lineups': 1,
                'effective_species_legal': 6.0, 'distinct_lineups_legal': 1,
                'top_lineup_share': 1.0, 'rule_shares': fake_rules,
            }
            unguided_legality = {
                'legal_count': 2, 'legality_teams': 4, 'illegal_share': 0.50, 'copied_share': 0.25,
                'effective_species': 14.2, 'distinct_lineups': 4,
                'effective_species_legal': 11.5, 'distinct_lineups_legal': 2,
                'top_lineup_share': 0.25, 'rule_shares': fake_rules,
            }
            leg_calls: list[dict] = []

            def _spy_legality(*_a, **kw):
                leg_calls.append(dict(kw))
                return unguided_legality if kw.get('ask') is None else guided_legality

            with (
                mock.patch.object(edata, 'load_214k_npz', return_value=fake_data),
                mock.patch.object(edata, 'canonical_team_keys_from_npz', return_value=set()),
                mock.patch.object(edata, 'canonical_lineups_from_npz', return_value={('a', 'b', 'c', 'd', 'e', 'f')}),
                mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=_spy_det_val),
                mock.patch.object(eeval.esample, 'evaluate_epoch_legality', side_effect=_spy_legality),
            ):
                res = eeval.run_stage2_ettin(
                    new_ckpt, table_path=Path('dummy.npz'), device=torch.device('cpu'),
                    use_amp_bf16=False, n_teams=4, validate_fn=lambda _p: None,
                    model_and_meta=(model, new_meta), tokenizer=tok,
                )
                self.assertEqual(seen_calls, [(True, True)])
                self.assertEqual(len(leg_calls), 2)
                self.assertEqual(leg_calls[0]['steps'], 324)
                self.assertEqual(leg_calls[0]['ask'], eeval.STAGE2_LEGALITY_ASK)
                self.assertEqual(leg_calls[0]['guidance'], 2.0)
                self.assertEqual(leg_calls[0]['known_train_lineups'], {('a', 'b', 'c', 'd', 'e', 'f')})
                self.assertEqual(leg_calls[1]['steps'], 324)
                self.assertIsNone(leg_calls[1]['ask'])
                self.assertEqual(leg_calls[1]['guidance'], 1.0)
                self.assertTrue(res['nats_check_1024']['shuffle_slots'])
                self.assertTrue(res['nats_check_1024']['shuffle_moves'])

                # Guided block has 75% legality yet MUST fail Gate A due to CFG single-line-up collapse.
                u = res['unconstrained_256']
                self.assertEqual(u['steps'], 324)
                self.assertAlmostEqual(u['first_try_legal']['rate'], 0.75)
                self.assertAlmostEqual(u['effective_species'], 6.0)
                self.assertEqual(u['distinct_lineups'], 1)
                self.assertAlmostEqual(u['copied_share'], 0.0)
                self.assertEqual(len(u['rule_shares']), len(eeval.ipg.RULES))
                self.assertTrue(u['gate_a_diversity_guard']['legality_passed'])
                self.assertFalse(u['gate_a_diversity_guard']['diversity_passed'])
                self.assertFalse(u['gate_a_passed'])

                # Paired unguided block is recorded with all diversity, copied_share, and 17 rule_shares.
                ung = res['unguided_256']
                self.assertIsNone(ung['ask'])
                self.assertEqual(ung['guidance'], 1.0)
                self.assertEqual(ung['steps'], 324)
                self.assertAlmostEqual(ung['first_try_legal']['rate'], 0.50)
                self.assertAlmostEqual(ung['effective_species'], 14.2)
                self.assertEqual(ung['distinct_lineups'], 4)
                self.assertAlmostEqual(ung['copied_share'], 0.25)
                self.assertEqual(len(ung['rule_shares']), len(eeval.ipg.RULES))

                # Stage 2 CLI defaults to 324 steps and paired unguided draws.
                s2_args = eeval.build_arg_parser().parse_args(
                    ['stage2', '--checkpoint', 'c.pt', '--table', 't.npz', '--out', 'o.json']
                )
                self.assertEqual(s2_args.steps, 324)
                self.assertEqual(s2_args.n_teams, 256)
                self.assertIsNone(s2_args.unguided_teams)

                with self.assertRaisesRegex(ValueError, 'shuffle-heldout-order'):
                    eeval.run_stage2_ettin(
                        legacy_ckpt, table_path=Path('dummy.npz'), device=torch.device('cpu'),
                        use_amp_bf16=False, n_teams=4, validate_fn=lambda _p: None,
                        model_and_meta=(model, legacy_meta), tokenizer=tok,
                    )

        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / 'meta.json'
            eeval._check_or_write_stage3_meta(mp, {'checkpoint_sha256': 'aaa', 'sort_moves': True})
            eeval._check_or_write_stage3_meta(mp, {'checkpoint_sha256': 'aaa', 'sort_moves': True})
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                eeval._check_or_write_stage3_meta(mp, {'checkpoint_sha256': 'bbb', 'sort_moves': True})

    def test_stage2_contamination_keys_match_same_representation(self) -> None:
        import ettin_mdlm_data as edata

        nats_rows, _ = edata.load_nats_check_1024()
        vocab = edata.load_regmb_vocab()
        k_sub = edata.canonical_team_keys_from_npz(nats_rows[:3], vocab)
        k_all = edata.canonical_team_keys_from_npz(nats_rows, vocab)
        self.assertEqual(len(k_sub & k_all), len(k_sub))

    def test_fixed_infill_canvas_matches_training_layout(self) -> None:
        import ettin_mdlm_data as edata
        import masked_diffusion_text as dt
        from test_ettin_mdlm import FakeEttinTokenizer

        tok = FakeEttinTokenizer()
        batcher = edata.EttinFastBatcher(tok)
        team = _fake_team(0)
        for masked_paths, expected_n_slots in (
            (['team[3].statPoints'], 6),
            (['team[4].item'], 1),
            (['team[0]'], 14),
        ):
            masked_team = [dict(m) for m in team]
            if masked_paths == ['team[0]']:
                masked_team[0] = None
            elif masked_paths == ['team[4].item']:
                masked_team[4]['item'] = None
            else:
                masked_team[3]['statPoints'] = None
            task = {'id': 'test', 'masked_paths': masked_paths, 'masked_team': masked_team, 'original': team}
            ids, spans, mslots = batcher.infill_canvas(task)
            self.assertEqual(len(ids), batcher.seq_len)
            self.assertEqual(len(mslots), expected_n_slots)
            self.assertGreater(ids.count(batcher.pad_id), 0)
            flat = [p for sp in spans for p in sp]
            self.assertEqual(ids.count(batcher.mask_id), len(flat))
            self.assertTrue(all(ids[p] == batcher.mask_id for p in flat))
            built = dt.in_place_text(task, None, tok, edata.TEXT_LIMIT, null_ask=edata.NULL_ASK)
            self.assertEqual([s.path for s in mslots], [s.path for s in built.slots])

            # Numeric ask preserves identical slot length and mask positions with numeric header.
            ids_ask, spans_ask, _ = batcher.infill_canvas(task, ask=0.53)
            self.assertEqual(len(ids_ask), batcher.seq_len)
            self.assertEqual(spans_ask, spans)
            self.assertEqual(ids_ask[batcher.prefix_end:], ids[batcher.prefix_end:])
            self.assertNotEqual(ids_ask[:batcher.prefix_end], ids[:batcher.prefix_end])

    def test_324step_audit_helpers(self):
        import ettin_324step_audit as audit

        lo, hi = audit.wilson_ci(32, 32)
        self.assertGreater(lo, 0.85)
        self.assertEqual(hi, 1.0)
        previews = [
            {'legal': True, 'text': '{"species":"A"}{"species":"B"}{"species":"C"}{"species":"D"}{"species":"E"}{"species":"F"}'},
            {'legal': False, 'text': '{"species":"A"}{"species":"B"}{"species":"C"}{"species":"D"}{"species":"E"}{"species":"F"}'},
        ]
        div = audit.diversity_stats(previews)
        self.assertEqual(div['distinct_lineups_all'], 1)
        self.assertEqual(div['effective_species_all'], 6.0)
        self.assertEqual(div['distinct_lineups_legal'], 1)
        parsed = audit.parse_checkpoint_args(['arm1=/tmp/a.pt', '/tmp/b.pt'])
        self.assertEqual(parsed, [('arm1', Path('/tmp/a.pt')), ('b', Path('/tmp/b.pt'))])
        modes = audit._mode_specs(['unguided', 'guided'], ask=0.53, guidance=2.0, steps=324, n_teams=32)
        self.assertEqual(modes, [('unguided_324_n32', None, 1.0), ('guided_324_n32', 0.53, 2.0)])

    def test_stage1_compact_epoch_row_preserves_diversity_novelty_and_unguided(self):
        row = {
            'epoch': 5,
            'step': 500,
            'val_loss': 0.45,
            'illegal_share': 0.25,
            'distinct_lineups': 40,
            'effective_species': 24.5,
            'distinct_lineups_legal': 32,
            'effective_species_legal': 21.0,
            'novel_lineup_share': 0.85,
            'novel_legal_lineup_share': 0.80,
            'novel_legal_team_share': 0.60,
            'distinct_novel_lineups': 34,
            'distinct_novel_lineups_legal': 26,
            'rule_shares': {},
            'unguided_legality': {
                'illegal_share': 0.50,
                'distinct_lineups': 28,
                'effective_species': 30.1,
                'distinct_lineups_legal': 15,
                'effective_species_legal': 18.2,
                'novel_lineup_share': 0.90,
                'novel_legal_lineup_share': 0.88,
                'novel_legal_team_share': 0.44,
                'distinct_novel_lineups_legal': 14,
            },
        }
        compact = eeval._compact_epoch_row(row)
        self.assertEqual(compact['distinct_lineups'], 40)
        self.assertAlmostEqual(compact['effective_species'], 24.5)
        self.assertEqual(compact['distinct_novel_lineups_legal'], 26)
        self.assertAlmostEqual(compact['novel_legal_team_share'], 0.60)
        self.assertAlmostEqual(compact['unguided_legality']['legal_share'], 0.50)
        self.assertEqual(compact['unguided_legality']['distinct_novel_lineups_legal'], 14)

    def test_324step_audit_records_novel_lineup_fields(self):
        from unittest import mock

        import torch
        import ettin_324step_audit as audit

        fake_meta = {'repo': 'fake', 'revision': 'rev', 'scale': '17m'}
        fake_batcher = mock.MagicMock()
        fake_res = {
            'legal_count': 2,
            'legality_teams': 4,
            'copied_share': 0.0,
            'novel_lineup_share': 0.75,
            'novel_legal_lineup_share': 1.0,
            'novel_legal_team_share': 0.5,
            'distinct_novel_lineups': 3,
            'distinct_novel_lineups_legal': 2,
            'rule_shares': {},
            'sample_previews': [
                {'legal': True, 'text': '{"species":"A"}{"species":"B"}{"species":"C"}{"species":"D"}{"species":"E"}{"species":"F"}'},
                {'legal': True, 'text': '{"species":"G"}{"species":"H"}{"species":"I"}{"species":"J"}{"species":"K"}{"species":"L"}'},
            ],
        }
        known_lu = {('x', 'y', 'z', 'u', 'v', 'w')}
        with (
            mock.patch.object(audit.eckpt, 'load_ema_checkpoint', return_value=(mock.MagicMock(), fake_meta)),
            mock.patch.object(audit.esample, 'evaluate_epoch_legality', return_value=fake_res) as spy_eval,
        ):
            rec, _, _, out_lu = audit._audit_one_checkpoint(
                Path('/tmp/ckpt.pt'),
                batcher=fake_batcher,
                known_keys=set(),
                known_lineups=known_lu,
                train_x=None,
                validator=lambda _p: None,
                device=torch.device('cpu'),
                modes=[('unguided_324_n4', None, 1.0)],
                steps=324,
                n_teams=4,
                batch_size=2,
                temperature=1.0,
                seed=12345,
                use_amp_bf16=False,
            )
        self.assertEqual(out_lu, known_lu)
        self.assertEqual(spy_eval.call_args.kwargs['known_train_lineups'], known_lu)
        mode_rec = rec['unguided_324_n4']
        self.assertAlmostEqual(mode_rec['novel_lineup_share'], 0.75)
        self.assertAlmostEqual(mode_rec['novel_legal_lineup_share'], 1.0)
        self.assertAlmostEqual(mode_rec['novel_legal_team_share'], 0.5)
        self.assertEqual(mode_rec['distinct_novel_lineups'], 3)
        self.assertEqual(mode_rec['distinct_novel_lineups_legal'], 2)

    def test_stage2_defaults_unguided_random_guided_confidence_and_honors_overrides(self) -> None:
        from typing import Any
        from unittest import mock

        import numpy as np
        import torch

        args_default = eeval.build_arg_parser().parse_args([
            'stage2', '--checkpoint', 'ck.pt', '--table', 't.npz', '--out', 'out.json',
        ])
        self.assertEqual(args_default.guided_decoding_order, 'confidence')
        self.assertEqual(args_default.unguided_decoding_order, 'random')

        args_override = eeval.build_arg_parser().parse_args([
            'stage2', '--checkpoint', 'ck.pt', '--table', 't.npz', '--out', 'out.json',
            '--guided-decoding-order', 'random', '--unguided-decoding-order', 'confidence',
        ])
        self.assertEqual(args_override.guided_decoding_order, 'random')
        self.assertEqual(args_override.unguided_decoding_order, 'confidence')

        calls: list[dict[str, Any]] = []

        def _fake_legality(*_a, **kw):
            calls.append({
                'ask': kw.get('ask'),
                'guidance': kw.get('guidance'),
                'decoding_order': kw.get('decoding_order'),
                'n_teams': kw.get('n_teams'),
            })
            return {
                'legal_count': 2,
                'legality_teams': int(kw['n_teams']),
                'illegal_share': 0.5,
                'decoding_order': kw['decoding_order'],
                'effective_species': 20.0,
                'effective_species_legal': 18.0,
                'distinct_lineups': 4,
                'distinct_lineups_legal': 2,
                'copied_share': 0.0,
                'top_lineup_share': 0.25,
                'rule_shares': {},
            }

        fake_meta = {
            'scale': '17m', 'checkpoint_sha256': 'sha',
            'val_shuffle_slots': True, 'shuffle_moves': True,
        }
        fake_data = {
            'sha256': eeval.edata.EXPECTED_TABLE_SHA256,
            'train_x': np.zeros((2, 84), dtype=np.int64),
            'val_x': np.zeros((2, 84), dtype=np.int64),
        }
        with (
            mock.patch.object(eeval.edata, 'EttinFastBatcher', return_value=mock.MagicMock(vocab=None)),
            mock.patch.object(eeval.eobj, 'EttinMdlmObjective', return_value=mock.MagicMock(evaluate_val=mock.MagicMock(return_value={'loss': 0.5, 'value_ce': 0.4, 'pad_ce': 0.1}))),
            mock.patch.object(eeval.edata, 'load_nats_check_1024', return_value=(np.zeros((2, 84), dtype=np.int64), eeval.edata.NATS_CHECK_1024_SHA256)),
            mock.patch.object(eeval.edata, 'load_214k_npz', return_value=fake_data),
            mock.patch.object(eeval.edata, 'canonical_team_keys_from_npz', return_value=set()),
            mock.patch.object(eeval.edata, 'canonical_lineups_from_npz', return_value=set()),
            mock.patch.object(eeval.edata, 'training_name_length_reference', return_value={}),
            mock.patch.object(eeval.esample, 'evaluate_epoch_legality', side_effect=_fake_legality),
        ):
            res_def = eeval.run_stage2_ettin(
                Path('ck.pt'), table_path=Path('t.npz'), device=torch.device('cpu'),
                use_amp_bf16=False, n_teams=4, validate_fn=lambda _p: None,
                model_and_meta=(mock.MagicMock(), fake_meta), tokenizer=mock.MagicMock(),
            )
            self.assertEqual(res_def['unconstrained_256']['decoding_order'], 'confidence')
            self.assertEqual(res_def['unguided_256']['decoding_order'], 'random')
            self.assertEqual([c['decoding_order'] for c in calls], ['confidence', 'random'])

            # ask=None, guidance=1.0 with differing orders MUST NOT alias the streams.
            calls.clear()
            res_diff = eeval.run_stage2_ettin(
                Path('ck.pt'), table_path=Path('t.npz'), device=torch.device('cpu'),
                use_amp_bf16=False, n_teams=4, ask=None, guidance=1.0,
                validate_fn=lambda _p: None,
                model_and_meta=(mock.MagicMock(), fake_meta), tokenizer=mock.MagicMock(),
            )
            self.assertEqual([c['decoding_order'] for c in calls], ['confidence', 'random'])
            self.assertEqual(res_diff['unconstrained_256']['decoding_order'], 'confidence')
            self.assertEqual(res_diff['unguided_256']['decoding_order'], 'random')

            # Explicit overrides propagate cleanly, and matching orders reuse when ask=None, guidance=1.0.
            calls.clear()
            res_ov = eeval.run_stage2_ettin(
                Path('ck.pt'), table_path=Path('t.npz'), device=torch.device('cpu'),
                use_amp_bf16=False, n_teams=4,
                guided_decoding_order='random', unguided_decoding_order='confidence',
                validate_fn=lambda _p: None,
                model_and_meta=(mock.MagicMock(), fake_meta), tokenizer=mock.MagicMock(),
            )
            self.assertEqual([c['decoding_order'] for c in calls], ['random', 'confidence'])
            self.assertEqual(res_ov['unconstrained_256']['decoding_order'], 'random')
            self.assertEqual(res_ov['unguided_256']['decoding_order'], 'confidence')

    def test_run_stage2_ettin_compiles_eval_model_and_cleans_up_on_exit(self) -> None:
        from unittest import mock

        import numpy as np
        import torch

        fake_rows = np.zeros((4, 84), dtype=np.int16)
        fake_data = {'sha256': eeval.edata.EXPECTED_TABLE_SHA256, 'train_x': fake_rows, 'val_x': fake_rows}
        fake_meta = {'scale': '17m', 'init_mode': 'pretrained', 'config': {'val_shuffle_slots': True, 'shuffle_moves': True}}
        fake_model = mock.MagicMock()

        def _fake_legality(*_a, **kw):
            return {
                'legality_teams': int(kw['n_teams']), 'legal_count': 4, 'illegal_share': 0.0,
                'unreadable_share': 0.0, 'errors_per_team': 0.0, 'copied_share': 0.0,
                'readable_teams': 4, 'distinct_lineups': 4, 'distinct_species': 12,
                'effective_species': 10.0, 'effective_lineups': 4.0, 'top_species_share': 0.25,
                'top_lineup_share': 0.25, 'distinct_lineups_legal': 4, 'distinct_species_legal': 12,
                'effective_species_legal': 10.0, 'effective_lineups_legal': 4.0,
                'rule_shares': {}, 'rule_counts': {}, 'rejection_reasons': [],
                'pad_diagnostics': {}, 'pad_token_share': 0.0, 'mid_slot_pad_rate': 0.0,
                'leading_slot_pad_rate': 0.0, 'mean_pad_commit_rank_norm': None,
                'mean_content_commit_rank_norm': None, 'legality_seconds': 0.01,
                'decoding_order': str(kw.get('decoding_order', 'confidence')),
            }

        with (
            mock.patch.object(eeval.edata, 'EttinFastBatcher', return_value=mock.MagicMock(vocab={})),
            mock.patch.object(eeval.edata, 'load_nats_check_1024', return_value=(fake_rows, eeval.edata.NATS_CHECK_1024_SHA256)),
            mock.patch.object(eeval.edata, 'load_214k_npz', return_value=fake_data),
            mock.patch.object(eeval.edata, 'canonical_team_keys_from_npz', side_effect=[{('t',)}, {('v',)}, {('n',)}]),
            mock.patch.object(eeval.edata, 'canonical_lineups_from_npz', return_value=set()),
            mock.patch.object(eeval.edata, 'training_name_length_reference', return_value={}),
            mock.patch.object(eeval.eobj, 'EttinMdlmObjective', return_value=mock.MagicMock(evaluate_val=mock.MagicMock(return_value={'loss': 0.5, 'value_ce': 0.4, 'pad_ce': 0.1}))),
            mock.patch.object(eeval.esample, 'evaluate_epoch_legality', side_effect=_fake_legality),
            mock.patch.object(eeval.eckpt, 'compile_model', return_value={'compiled': False, 'reason': 'eager_fallback_cpu', 'mode': 'default', 'compile_lm_head_chunk': False}) as spy_comp,
            mock.patch.object(eeval.eckpt, 'uncompile_model') as spy_uncomp,
        ):
            res = eeval.run_stage2_ettin(
                Path('ck.pt'), table_path=Path('t.npz'), device=torch.device('cpu'),
                use_amp_bf16=False, n_teams=4, shuffle_heldout_order=False, compile_model=True,
                validate_fn=lambda _p: None,
                model_and_meta=(fake_model, fake_meta), tokenizer=mock.MagicMock(),
            )
        spy_comp.assert_called_once()
        spy_uncomp.assert_called_once_with(fake_model)
        self.assertIn('torch_compile', res)
        self.assertEqual(res['torch_compile_reason'], 'eager_fallback_cpu')


if __name__ == '__main__':
    unittest.main()
