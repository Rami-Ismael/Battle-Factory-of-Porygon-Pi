"""Round-trip contract tests for `ettin_mdlm_launch` (`TrainConfig`, `EttinLaunch`, `ReceiptStatus`).

Tests cross the three-type public interface directly — verifying:
  - Full `TrainConfig` `asdict` round-trip parity across all scales (`17m`, `68m`, `150m`) and non-default knobs
  - Supervisor CLI -> `TrainConfig.from_args(...)` -> `EttinLaunch` -> trainer CLI parity and scope isolation
  - Preflight and Stage 2 rendered commands parse cleanly in `ettin_mdlm_preflight` and `ettin_mdlm_eval`
  - `ReceiptStatus` hard validity (`valid`) vs. GPU/scale/attention/grad-checkpointing/malformed batch checks
  - Fail-closed `train_cmd` behavior on invalid receipts and non-renderable `TrainConfig` field overrides
  - Notebook recipe persistence across kernel restarts and generator parity
  - Full AST import-closure guard ensuring `build_ettin_colab_bundle.py` covers all Colab dependencies
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import build_ettin_colab_bundle as colab_bundle
import colab_ettin_supervisor as colab_sup
import ettin_mdlm_data as edata
import ettin_mdlm_eval as eeval
import ettin_mdlm_launch as elaunch
import ettin_mdlm_preflight as epreflight
import ettin_mdlm_train as etrain
from ettin_mdlm_launch import EttinLaunch, ReceiptStatus, TrainConfig

_RUNTIME_LAYOUT_FIELDS = frozenset({
    'table_path', 'out_dir', 'device', 'amp_bf16', 'resume', 'showdown_dir',
    'micro_batch', 'val_batch', 'legality_batch',
    'auto_batch', 'auto_batch_fields', 'target_vram_frac', 'vram_receipt_path',
})

_EXPLICIT_NON_CLI_FIELDS = frozenset({
    'early_stopping_threshold',
    'shuffle_slots',
    'label_noise',
    'ask_dropout',
    'legality_seed',
    'val_strata_t',
    'auto_batch_fields',
})


def _recipe_dict(cfg: TrainConfig) -> dict[str, Any]:
    return {k: v for k, v in asdict(cfg).items() if k not in _RUNTIME_LAYOUT_FIELDS}


def _valid_receipt(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        'passed': True,
        'scale': '17m',
        'gpu_name': 'NVIDIA L4',
        'bundle_sha256': 'sha_bundle_ok',
        'global_attn_every_n_layers': 1,
        'grad_checkpointing': False,
        'compile_model': True,
        'ce_chunk_tokens': 2048,
        'guided_legality_mode': 'off',
        'ordering_bias_check': {'passed': True},
        'recommended_batches': {
            'passed': True,
            'global_batch': 128,
            'target_vram_frac': 0.85,
            'micro_batch': 64,
            'micro_batch_vram_pct': 79.4,
            'val_batch': 96,
            'val_batch_vram_pct': 76.2,
            'legality_batch': 48,
            'legality_batch_vram_pct': 81.1,
            'probes': {'legality_batch': [{'batch_size': 16}, {'batch_size': 48}]},
        },
        'sample_previews': [{'ask': 0.53, 'legal': False, 'raw_text': 'preview'}],
    }
    base.update(overrides)
    return base


class EttinLaunchRoundTripTest(unittest.TestCase):
    def _parse_train_cmd(self, cmd: list[str], *, device_type: str = 'cuda') -> TrainConfig:
        self.assertTrue(cmd[2].endswith('ettin_mdlm_train.py'))
        parsed = etrain.build_arg_parser().parse_args(cmd[3:])
        return TrainConfig.from_args(parsed, device_type=device_type)

    def test_all_scales_paired_arm_train_cmd_round_trips_full_recipe_and_exact_min_lr(self) -> None:
        for scale, spec in edata.ETTIN_SCALES.items():
            base = EttinLaunch.for_colab_vm(TrainConfig(scale=scale))
            for init_mode in ('pretrained', 'random'):
                arm = base.for_arm(init_mode)
                self.assertEqual(arm.arm, spec.arm_code(init_mode))
                self.assertEqual(arm.config.min_lr, spec.min_lr)
                cmd = arm.train_cmd()
                self.assertEqual(cmd[cmd.index('--min-lr') + 1], str(spec.min_lr))
                parsed = self._parse_train_cmd(cmd)
                self.assertEqual(_recipe_dict(parsed), _recipe_dict(arm.config))
                self.assertTrue(parsed.amp_bf16)
                self.assertTrue(parsed.resume)
                self.assertTrue(parsed.auto_batch)

    def test_every_renderable_knob_non_default_round_trips_identically(self) -> None:
        cfg = TrainConfig(
            scale='68m',
            init_mode='random',
            run_name='custom_68m_arm',
            reader_name='Custom 68M WSD arm',
            epochs=40,
            stop_after_epoch=25,
            global_batch=64,
            peak_lr=1.5e-4,
            min_lr=1.5e-4,
            lr_schedule='wsd_constant',
            warmup_steps=500,
            weight_decay=0.02,
            adam_beta2=0.95,
            grad_clip=0.5,
            ema_decay=0.995,
            patience=5,
            best_metric='val_unweighted_ce',
            stop_metric='val_unweighted_ce',
            global_attn_every_n_layers=1,
            mask_mix=(0.5, 0.2, 0.3),
            loss_weighting='uniform',
            init_from_checkpoint='/content/prev.pt',
            cooldown_epochs=10,
            cooldown_beta2=0.995,
            cooldown_run_name='custom_68m_cd',
            cooldown_stop_after_epoch=6,
            constraint_probe_teams=32,
            control_curve_path='/content/ctrl.json',
            worse_than_control_after_epoch=8,
            worse_than_control_patience=4,
            shuffle_moves=False,
            val_shuffle_slots=False,
            seed=7,
            tf32=False,
            pin_memory=False,
            prefetch_batches=0,
            grad_checkpointing=True,
            legality_teams=32,
            legality_steps=160,
            legality_ask=0.60,
            legality_guidance=1.5,
            unguided_legality_teams=16,
            guided_legality_mode='stride',
            guided_legality_every=5,
            matched_epochs=(1, 10, 25),
        )
        launch = EttinLaunch.for_colab_vm(cfg)
        self.assertEqual(launch.cooldown_arm, 'custom_68m_cd')
        parsed = self._parse_train_cmd(launch.train_cmd())
        self.assertEqual(_recipe_dict(parsed), _recipe_dict(launch.config))

    def test_wsd_cooldown_and_custom_recipe_round_trip_through_supervisor_and_trainer(self) -> None:
        sup_argv = [
            '--session', 'l4-wsd',
            '--bundle', '/tmp/bundle.tar.gz',
            '--runs-root', '/tmp/runs',
            '--scale', '17m',
            '--init-mode', 'pretrained',
            '--arm', 'ettin_17m_wsd',
            '--lr-schedule', 'wsd_constant',
            '--adam-beta2', '0.95',
            '--global-attn-every-n-layers', '1',
            '--cooldown-epochs', '15',
            '--cooldown-beta2', '0.995',
            '--cooldown-run-name', 'ettin_17m_wsd_cd',
            '--mask-mix', '0.5,0.2,0.3',
            '--loss-weighting', 'uniform',
            '--weight-decay', '0.02',
            '--no-shuffle-moves',
            '--no-val-shuffle-slots',
            '--unguided-legality-teams', '32',
            '--guided-legality-mode', 'matched',
            '--matched-epochs', '1,10,40',
            '--grad-checkpointing',
            '--wandb-group', 'wsd-group',
        ]
        sup_args = colab_sup.build_arg_parser().parse_args(sup_argv)
        launch = EttinLaunch.for_colab_vm(TrainConfig.from_args(sup_args), wandb_group=sup_args.wandb_group)
        self.assertEqual(launch.cooldown_arm, 'ettin_17m_wsd_cd')
        receipt = _valid_receipt(grad_checkpointing=True, guided_legality_mode='matched')
        cmd = launch.train_cmd(
            preflight_receipt=receipt,
            live_gpu_name='NVIDIA L4',
            bundle_sha256='sha_bundle_ok',
            require_valid_receipt=True,
        )
        round_tripped = self._parse_train_cmd(cmd)
        self.assertEqual(_recipe_dict(round_tripped), _recipe_dict(launch.config))
        self.assertEqual((round_tripped.micro_batch, round_tripped.val_batch, round_tripped.legality_batch), (64, 96, 48))
        self.assertFalse(round_tripped.auto_batch)
        # Even when receipt_path is omitted, reusing preflight batches always stamps --vram-receipt.
        self.assertEqual(round_tripped.vram_receipt_path, launch.preflight_receipt_path)

    def test_supervisor_cli_rejects_trainer_only_single_shot_and_local_path_flags(self) -> None:
        parser = colab_sup.build_arg_parser()
        base = ['--session', 's', '--bundle', 'b.tgz', '--runs-root', '/tmp/r']
        for flag, val in (
            ('--stop-after-epoch', '5'),
            ('--cooldown-stop-after-epoch', '3'),
            ('--init-from-checkpoint', '/tmp/a.pt'),
            ('--control-curve-json', '/tmp/c.json'),
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args([*base, flag, val])
        self.assertEqual(colab_sup._detect_fatal_stop_reason({'stop_reason': 'scheduled_stop'}), 'scheduled_stop')
        self.assertEqual(colab_sup._detect_fatal_stop_reason({'stop_reason': 'non_finite_loss'}), 'non_finite_loss')
        self.assertEqual(
            colab_sup._detect_fatal_stop_reason({'stop_reason': 'epoch_cap', 'cooldown': {'stop_reason': 'non_finite_loss'}}),
            'cooldown:non_finite_loss',
        )
        self.assertIsNone(colab_sup._detect_fatal_stop_reason({'stop_reason': 'early_stopping'}))

    def test_preflight_and_stage2_commands_parse_through_real_downstream_parsers(self) -> None:
        cfg = TrainConfig(
            scale='68m', global_attn_every_n_layers=1, grad_checkpointing=True,
            legality_steps=324, target_vram_frac=0.85,
        )
        launch = EttinLaunch.for_colab_vm(cfg)

        pf_cmd = launch.preflight_cmd()
        self.assertTrue(pf_cmd[2].endswith('ettin_mdlm_preflight.py'))
        pf_parsed = epreflight.build_arg_parser().parse_args(pf_cmd[3:])
        self.assertEqual(pf_parsed.mode, 'cuda-preflight')
        self.assertEqual(pf_parsed.scale, '68m')
        self.assertEqual(pf_parsed.global_attn_every_n_layers, 1)
        self.assertTrue(pf_parsed.grad_checkpointing)
        self.assertEqual(pf_parsed.global_batch, 128)
        self.assertEqual(pf_parsed.legality_teams, 64)
        self.assertAlmostEqual(pf_parsed.target_vram_frac, 0.85)

        s2_cmd = launch.stage2_cmd(checkpoint_name='enc_mdlm_full_68m_cooldown.pt')
        self.assertTrue(s2_cmd[2].endswith('ettin_mdlm_eval.py'))
        s2_parsed = eeval.build_arg_parser().parse_args(s2_cmd[3:])
        self.assertEqual(s2_parsed.cmd, 'stage2')
        self.assertEqual(s2_parsed.steps, 324)
        self.assertTrue(s2_parsed.auto_batch)
        self.assertAlmostEqual(s2_parsed.target_vram_frac, 0.85)
        self.assertTrue(s2_parsed.checkpoint.endswith('/enc_mdlm_full_68m_cooldown.pt'))
        self.assertTrue(s2_parsed.out.endswith('/stage2_enc_mdlm_full_68m_cooldown.json'))

        env = launch.cuda_env(wandb_mode='offline', base_env={'PYTORCH_CUDA_ALLOC_CONF': ''})
        self.assertEqual(env['PYTORCH_CUDA_ALLOC_CONF'], 'expandable_segments:True')
        self.assertEqual(env['WANDB_MODE'], 'offline')
        self.assertEqual(env['WANDB_DIR'], '/content/outputs/wandb')

    def test_train_config_invariants_override_ordering_and_unrenderable_field_guard(self) -> None:
        # Non-CLI field allowlist stays explicit so new TrainConfig fields cannot silently drop off the CLI.
        knob_fields = {k.field for k in elaunch._TRAIN_KNOBS}
        config_fields = {f.name for f in fields(TrainConfig)}
        self.assertEqual(config_fields - knob_fields, _EXPLICIT_NON_CLI_FIELDS)

        # Unknown overrides fail fast.
        args = etrain.build_arg_parser().parse_args(['--table', 't.npz', '--out-dir', 'o'])
        with self.assertRaises(KeyError):
            TrainConfig.from_args(args, unknown_knob=123)

        # Override ordering: overriding scale='68m' derives 68M peak_lr, min_lr, micro_batch, and run_name.
        cfg_68 = TrainConfig.from_args(args, scale='68m')
        spec_68 = edata.ETTIN_SCALES['68m']
        self.assertEqual(cfg_68.peak_lr, spec_68.peak_lr)
        self.assertEqual(cfg_68.min_lr, spec_68.min_lr)
        self.assertEqual(cfg_68.micro_batch, spec_68.default_micro_batch)
        self.assertEqual(cfg_68.run_name, spec_68.arm_code('pretrained'))

        # Negative numeric CLI flags are rejected at parse time.
        for bad_flag in (['--peak-lr', '-1e-4'], ['--micro-batch', '-4'], ['--val-batch', '-2'], ['--legality-batch', '-1']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                etrain.build_arg_parser().parse_args(['--table', 't.npz', '--out-dir', 'o', *bad_flag])

        # Direct TrainConfig invariant enforcement.
        for bad_kw in (
            {'peak_lr': 0.0},
            {'peak_lr': 1e-4, 'min_lr': 2e-4},
            {'lr_schedule': 'cosine', 'warmup_steps': 0},
            {'lr_schedule': 'cosine', 'min_lr': 1e-5},
            {'weight_decay': -0.01},
            {'grad_clip': 0.0},
            {'ema_decay': 1.5},
        ):
            with self.assertRaises(ValueError, msg=str(bad_kw)):
                TrainConfig(**bad_kw)

        # Non-renderable overrides raise ValueError instead of silently dropping in train_cmd().
        for bad_override in ({'shuffle_slots': False}, {'label_noise': 0.1}, {'smoke': True}, {'max_train_rows': 100}):
            with self.assertRaises(ValueError, msg=str(bad_override)):
                EttinLaunch.for_colab_vm(TrainConfig(**bad_override)).train_cmd()

        # JSON list deserialization normalizes tuple fields cleanly.
        reloaded = TrainConfig(**json.loads(json.dumps({'scale': '17m', 'mask_mix': [0.5, 0.2, 0.3], 'matched_epochs': [1, 5]})))
        self.assertEqual(reloaded.mask_mix, (0.5, 0.2, 0.3))
        self.assertEqual(reloaded.matched_epochs, (1, 5))


class ReceiptStatusContractTest(unittest.TestCase):
    def test_valid_matching_receipt_reuses_batches_and_gpu_change_falls_back_to_auto_batch(self) -> None:
        launch = EttinLaunch.for_colab_vm(TrainConfig(scale='17m', global_attn_every_n_layers=1))
        receipt = _valid_receipt()

        same = launch.check_receipt(receipt, gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok')
        self.assertIsInstance(same, ReceiptStatus)
        self.assertTrue(same.valid)
        self.assertTrue(same.batches_reusable)
        self.assertEqual(same.batches, (64, 96, 48))
        self.assertEqual(same.reasons, ())
        self.assertEqual(len(same.preview_digest), 12)
        self.assertIn('micro=64', same.batch_summary)

        # GPU changed (L4 -> A100): receipt is still valid, but batches are NOT reusable -> --auto-batch.
        diff = launch.check_receipt(receipt, gpu_name='NVIDIA A100-SXM4-40GB', bundle_sha256='sha_bundle_ok')
        self.assertTrue(diff.valid)
        self.assertFalse(diff.batches_reusable)
        self.assertIsNone(diff.batches)
        self.assertTrue(any('GPU changed' in r for r in diff.reasons))
        fallback_cmd = launch.train_cmd(
            preflight_receipt=receipt,
            live_gpu_name='NVIDIA A100-SXM4-40GB',
            receipt_path=launch.preflight_receipt_path,
            bundle_sha256='sha_bundle_ok',
            require_valid_receipt=True,
        )
        self.assertIn('--auto-batch', fallback_cmd)
        self.assertNotIn('--micro-batch', fallback_cmd)

    def test_fail_closed_invalid_receipt_and_tuning_or_malformed_mismatches(self) -> None:
        launch = EttinLaunch.for_colab_vm(TrainConfig(scale='17m', global_attn_every_n_layers=1, target_vram_frac=0.85))
        good = _valid_receipt()

        for bad_receipt, expected_substr in (
            ({**good, 'passed': False}, 'passed'),
            ({k: v for k, v in good.items() if k != 'ordering_bias_check'}, 'ordering_bias_check'),
            (good, 'bundle_sha256'),
        ):
            sha = 'sha_bundle_stale' if expected_substr == 'bundle_sha256' else 'sha_bundle_ok'
            status = launch.check_receipt(bad_receipt, gpu_name='NVIDIA L4', bundle_sha256=sha)
            self.assertFalse(status.valid)
            self.assertFalse(status.batches_reusable)
            self.assertTrue(any(expected_substr in r for r in status.reasons), status.reasons)
            with self.assertRaises(ValueError):
                status.require_valid()
            # Fails closed even without passing require_valid_receipt=True.
            with self.assertRaises(ValueError):
                launch.train_cmd(preflight_receipt=bad_receipt, live_gpu_name='NVIDIA L4', bundle_sha256=sha)

        # Scale mismatch, stock-attn (None -> 3) vs all-global (1), grad_checkpointing mismatch, and non-divisor micro_batch.
        self.assertFalse(EttinLaunch.for_colab_vm(TrainConfig(scale='68m', global_attn_every_n_layers=1)).check_receipt(
            good, gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok',
        ).batches_reusable)
        stock_launch = EttinLaunch.for_colab_vm(TrainConfig(scale='17m'))
        self.assertFalse(stock_launch.check_receipt(good, gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok').batches_reusable)
        self.assertTrue(stock_launch.check_receipt(
            _valid_receipt(global_attn_every_n_layers=3), gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok',
        ).batches_reusable)
        self.assertFalse(EttinLaunch.for_colab_vm(
            TrainConfig(scale='17m', global_attn_every_n_layers=1, grad_checkpointing=True),
        ).check_receipt(good, gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok').batches_reusable)
        bad_div = _valid_receipt(recommended_batches={**good['recommended_batches'], 'micro_batch': 48})
        self.assertFalse(launch.check_receipt(bad_div, gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok').batches_reusable)

        # Malformed receipt types never raise; they cleanly disable batch reuse.
        for bad_rec in (
            {**good['recommended_batches'], 'global_batch': 'oops'},
            {**good['recommended_batches'], 'target_vram_frac': 'nan'},
            {**good['recommended_batches'], 'micro_batch': True},
            {**good['recommended_batches'], 'probes': {'legality_batch': [{'bad': 1}]}},
        ):
            st = launch.check_receipt(_valid_receipt(recommended_batches=bad_rec), gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok')
            self.assertTrue(st.valid)
            self.assertFalse(st.batches_reusable)


_OFF_COLAB_LEGACY_IMPORTS = frozenset({
    'asked_vs_got',
    'count_masked_diffusion_text',
    'diffusion84',
    'epoch_legality',
    'foul_play_ridge_eval',
    'heldout',
    'hps_generate',
    'jev_fill',
    'matchup_db',
    'rust_matchup_runner',
    'sampler84',
    'team84',
})


def _all_import_names(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(), filename=str(py_file))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(al.name.split('.')[0] for al in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split('.')[0])
    return names - _OFF_COLAB_LEGACY_IMPORTS


class BundleImportClosureAndNotebookTest(unittest.TestCase):
    def test_colab_bundle_manifest_covers_full_ast_import_closure_of_ettin_entrypoints(self) -> None:
        code_dir = Path(__file__).resolve().parents[1]
        scripts_dir, src_dir = code_dir / 'scripts', code_dir / 'src'
        bundled_scripts, bundled_src = set(colab_bundle.REPO_SCRIPT_FILES), set(colab_bundle.REPO_SRC_FILES)
        seed_names = (
            'ettin_mdlm_launch.py',
            'ettin_mdlm_train.py',
            'ettin_mdlm_preflight.py',
            'ettin_mdlm_eval.py',
        )
        for seed in seed_names:
            self.assertIn(seed, bundled_scripts, f'Seed entrypoint missing from REPO_SCRIPT_FILES: {seed}')
        queue = [scripts_dir / seed for seed in seed_names]
        visited: set[Path] = set()
        missing_scripts: set[str] = set()
        missing_src: set[str] = set()
        while queue:
            cur = queue.pop()
            if cur in visited or not cur.exists():
                continue
            visited.add(cur)
            for mod in _all_import_names(cur):
                s_path, src_path = scripts_dir / f'{mod}.py', src_dir / f'{mod}.py'
                if s_path.exists():
                    if s_path.name not in bundled_scripts:
                        missing_scripts.add(s_path.name)
                    queue.append(s_path)
                elif src_path.exists():
                    if src_path.name not in bundled_src:
                        missing_src.add(src_path.name)
                    queue.append(src_path)
        self.assertEqual(missing_scripts, set(), f'Missing script(s) in REPO_SCRIPT_FILES: {sorted(missing_scripts)}')
        self.assertEqual(missing_src, set(), f'Missing src module(s) in REPO_SRC_FILES: {sorted(missing_src)}')
        self.assertIn(src_dir / 'showdown_validator.py', visited)
        self.assertIn(src_dir / 'matchup_cache_metrics.py', visited)

    def test_modal_image_file_lists_cover_full_ast_import_closure_of_ettin_entrypoints(self) -> None:
        import ettin_mdlm_modal as modal_runner

        code_dir = Path(__file__).resolve().parents[1]
        scripts_dir, src_dir = code_dir / 'scripts', code_dir / 'src'
        shipped_scripts, shipped_src = set(modal_runner.SCRIPT_FILES), set(modal_runner.SRC_FILES)
        seed_names = ('ettin_mdlm_train.py', 'ettin_mdlm_preflight.py', 'ettin_mdlm_eval.py', 'ettin_mdlm_profile.py')
        for seed in seed_names:
            self.assertIn(seed, shipped_scripts, f'Seed entrypoint missing from Modal SCRIPT_FILES: {seed}')
        queue = [scripts_dir / seed for seed in seed_names]
        visited: set[Path] = set()
        missing_scripts: set[str] = set()
        missing_src: set[str] = set()
        while queue:
            cur = queue.pop()
            if cur in visited or not cur.exists():
                continue
            visited.add(cur)
            for name in _all_import_names(cur):
                s_path, src_path = scripts_dir / f'{name}.py', src_dir / f'{name}.py'
                if s_path.exists():
                    if s_path.name not in shipped_scripts:
                        missing_scripts.add(s_path.name)
                    queue.append(s_path)
                elif src_path.exists():
                    if src_path.name not in shipped_src:
                        missing_src.add(src_path.name)
                    queue.append(src_path)
        self.assertEqual(missing_scripts, set(), f'Missing script(s) in Modal SCRIPT_FILES: {sorted(missing_scripts)}')
        self.assertEqual(missing_src, set(), f'Missing src module(s) in Modal SRC_FILES: {sorted(missing_src)}')
        self.assertIn(src_dir / 'phase_timer.py', visited)

    def test_committed_colab_notebook_matches_generator_and_persists_recipe(self) -> None:
        committed = Path(__file__).resolve().parents[1] / 'notebooks/train_ettin_17m_mdlm_colab.ipynb'
        with tempfile.TemporaryDirectory() as tmp:
            fresh = colab_bundle.build_notebook(Path(tmp) / 'generated.ipynb', scale='17m')
            nb = json.loads(fresh.read_text())
            self.assertEqual(json.loads(committed.read_text()), nb)
            joined = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
            self.assertIn('launch_recipe_17m.json', joined)
            self.assertNotIn("globals().get('LAUNCH') or EttinLaunch.for_colab_notebook", joined)

    def test_decoding_order_flags_omitted_by_default_and_forwarded_when_overridden(self) -> None:
        default_cfg = TrainConfig(scale='17m')
        self.assertEqual(default_cfg.guided_decoding_order, 'confidence')
        self.assertEqual(default_cfg.unguided_decoding_order, 'random')
        default_launch = EttinLaunch.for_colab_vm(default_cfg)
        t_cmd = default_launch.train_cmd()
        s2_cmd = default_launch.stage2_cmd()
        self.assertNotIn('--guided-decoding-order', t_cmd)
        self.assertNotIn('--unguided-decoding-order', t_cmd)
        self.assertNotIn('--guided-decoding-order', s2_cmd)
        self.assertNotIn('--unguided-decoding-order', s2_cmd)

        override_cfg = TrainConfig(
            scale='17m', guided_decoding_order='random', unguided_decoding_order='confidence',
            cooldown_epochs=5, lr_schedule='wsd_constant',
        )
        override_launch = EttinLaunch.for_colab_vm(override_cfg)
        t_ov = override_launch.train_cmd()
        s2_ov = override_launch.stage2_cmd()
        self.assertEqual(t_ov[t_ov.index('--guided-decoding-order') + 1], 'random')
        self.assertEqual(t_ov[t_ov.index('--unguided-decoding-order') + 1], 'confidence')
        self.assertEqual(s2_ov[s2_ov.index('--guided-decoding-order') + 1], 'random')
        self.assertEqual(s2_ov[s2_ov.index('--unguided-decoding-order') + 1], 'confidence')

        cd_cfg = etrain.build_wsd_cooldown_config(override_cfg, trunk_checkpoint=Path('/tmp/trunk.pt'))
        self.assertEqual(cd_cfg.guided_decoding_order, 'random')
        self.assertEqual(cd_cfg.unguided_decoding_order, 'confidence')

    def test_compile_and_ce_chunk_tokens_round_trip_and_invalidate_legacy_receipts(self) -> None:
        default_cfg = TrainConfig(scale='17m')
        self.assertTrue(default_cfg.compile_model)
        self.assertEqual(default_cfg.ce_chunk_tokens, 2048)
        default_launch = EttinLaunch.for_colab_vm(default_cfg)
        self.assertNotIn('--no-compile', default_launch.train_cmd())
        self.assertNotIn('--ce-chunk-tokens', default_launch.train_cmd())

        override_cfg = TrainConfig(scale='17m', compile_model=False, ce_chunk_tokens=0)
        override_launch = EttinLaunch.for_colab_vm(override_cfg)
        pf_cmd = override_launch.preflight_cmd()
        tr_cmd = override_launch.train_cmd()
        self.assertIn('--no-compile', pf_cmd)
        self.assertIn('--ce-chunk-tokens', pf_cmd)
        self.assertIn('--no-compile', tr_cmd)
        self.assertIn('--ce-chunk-tokens', tr_cmd)
        parsed = TrainConfig.from_args(etrain.build_arg_parser().parse_args(tr_cmd[3:]), device_type='cuda')
        self.assertFalse(parsed.compile_model)
        self.assertEqual(parsed.ce_chunk_tokens, 0)

        # Legacy pre-#622 receipts omitting compile_model/ce_chunk_tokens force fresh autotuning.
        legacy_receipt = _valid_receipt()
        legacy_receipt.pop('compile_model')
        legacy_receipt.pop('ce_chunk_tokens')
        st_legacy = EttinLaunch.for_colab_vm(
            TrainConfig(scale='17m', global_attn_every_n_layers=1)
        ).check_receipt(legacy_receipt, gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok')
        self.assertTrue(st_legacy.valid)
        self.assertFalse(st_legacy.batches_reusable)

    def test_guided_legality_cadence_round_trip_invariants_and_receipt_safety(self) -> None:
        default_cfg = TrainConfig(scale='17m')
        self.assertEqual(default_cfg.guided_legality_mode, 'off')
        self.assertIsNone(default_cfg.guided_legality_every)
        self.assertFalse(default_cfg.guided_legality_enabled)
        default_launch = EttinLaunch.for_colab_vm(default_cfg)
        self.assertNotIn('--guided-legality-mode', default_launch.train_cmd())
        self.assertNotIn('--guided-legality-every', default_launch.train_cmd())
        self.assertNotIn('--guided-legality-mode', default_launch.preflight_cmd())

        # Explicit stride mode via CLI and direct construction.
        stride_args = etrain.build_arg_parser().parse_args([
            '--table', 't.npz', '--out-dir', 'o',
            '--guided-legality-mode', 'stride', '--guided-legality-every', '5',
        ])
        stride_cfg = TrainConfig.from_args(stride_args)
        self.assertEqual(stride_cfg.guided_legality_mode, 'stride')
        self.assertEqual(stride_cfg.guided_legality_every, 5)
        self.assertTrue(stride_cfg.guided_legality_enabled)

        # Round-trip through supervisor -> train_cmd -> preflight_cmd -> cooldown config.
        sup_args = colab_sup.build_arg_parser().parse_args([
            '--session', 's', '--bundle', 'b.tgz', '--runs-root', '/tmp/r',
            '--lr-schedule', 'wsd_constant', '--cooldown-epochs', '10',
            '--guided-legality-mode', 'stride', '--guided-legality-every', '5',
        ])
        sup_launch = EttinLaunch.for_colab_vm(TrainConfig.from_args(sup_args))
        pf_parsed = epreflight.build_arg_parser().parse_args(sup_launch.preflight_cmd()[3:])
        self.assertEqual(pf_parsed.guided_legality_mode, 'stride')
        tr_parsed = TrainConfig.from_args(etrain.build_arg_parser().parse_args(sup_launch.train_cmd()[3:]), device_type='cuda')
        self.assertEqual(tr_parsed.guided_legality_mode, 'stride')
        self.assertEqual(tr_parsed.guided_legality_every, 5)
        cd_cfg = etrain.build_wsd_cooldown_config(tr_parsed, trunk_checkpoint=Path('/tmp/trunk.pt'))
        self.assertEqual(cd_cfg.guided_legality_mode, 'stride')
        self.assertEqual(cd_cfg.guided_legality_every, 5)

        # Cadence evaluation schedule (and invariance to stop_after_epoch).
        cfg_off = TrainConfig(epochs=12, matched_epochs=(1, 5, 10), guided_legality_mode='off')
        self.assertEqual([e for e in range(13) if cfg_off.should_evaluate_guided_legality(e)], [])

        cfg_every = TrainConfig(epochs=4, guided_legality_mode='every')
        self.assertEqual([e for e in range(5) if cfg_every.should_evaluate_guided_legality(e)], [0, 1, 2, 3, 4])

        cfg_matched = TrainConfig(
            epochs=12, stop_after_epoch=4, matched_epochs=(1, 5, 10), guided_legality_mode='matched',
        )
        self.assertEqual([e for e in range(13) if cfg_matched.should_evaluate_guided_legality(e)], [1, 5, 10, 12])

        cfg_stride = TrainConfig(epochs=12, stop_after_epoch=3, guided_legality_mode='stride', guided_legality_every=5)
        self.assertEqual([e for e in range(13) if cfg_stride.should_evaluate_guided_legality(e)], [5, 10, 12])

        # Invariant guards (no implicit promotion, no unguided_legality_teams=0 escape hatch).
        self.assertEqual(
            TrainConfig(best_metric='guided_illegal_share', guided_legality_mode='every').guided_legality_mode,
            'every',
        )
        for bad_kw in (
            {'guided_legality_mode': 'stride'},
            {'guided_legality_every': 5},
            {'guided_legality_mode': 'off', 'guided_legality_every': 5},
            {'guided_legality_mode': 'matched', 'guided_legality_every': 5},
            {'guided_legality_mode': 'every', 'guided_legality_every': 5},
            {'best_metric': 'guided_illegal_share'},
            {'best_metric': 'guided_illegal_share', 'guided_legality_mode': 'off'},
            {'best_metric': 'guided_illegal_share', 'guided_legality_mode': 'matched'},
            {'best_metric': 'val_loss', 'unguided_legality_teams': 0, 'guided_legality_mode': 'off'},
            {'best_metric': 'val_loss', 'unguided_legality_teams': 0, 'guided_legality_mode': 'every'},
        ):
            with self.assertRaises(ValueError, msg=str(bad_kw)):
                TrainConfig(**bad_kw)

        # Receipt safety: unguided-tuned receipt (mode='off', batch=64) must NEVER be reused for guided runs.
        ung_receipt = _valid_receipt(
            guided_legality_mode='off',
            recommended_batches={
                **_valid_receipt()['recommended_batches'],
                'legality_batch': 64,
                'probes': {'legality_batch': [{'batch_size': 16}, {'batch_size': 64}]},
            },
        )
        self.assertTrue(
            EttinLaunch.for_colab_vm(TrainConfig(scale='17m', global_attn_every_n_layers=1)).check_receipt(
                ung_receipt, gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok',
            ).batches_reusable
        )
        for guided_mode in ('matched', 'every'):
            st_guided = EttinLaunch.for_colab_vm(
                TrainConfig(scale='17m', global_attn_every_n_layers=1, guided_legality_mode=guided_mode)
            ).check_receipt(ung_receipt, gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok')
            self.assertTrue(st_guided.valid)
            self.assertFalse(st_guided.batches_reusable)

        # Receipts missing guided_legality_mode are rejected for all modes (no legacy fallback).
        missing_mode_receipt = _valid_receipt()
        missing_mode_receipt.pop('guided_legality_mode')
        for mode in ('off', 'matched', 'every'):
            self.assertFalse(
                EttinLaunch.for_colab_vm(
                    TrainConfig(scale='17m', global_attn_every_n_layers=1, guided_legality_mode=mode)
                ).check_receipt(missing_mode_receipt, gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok').batches_reusable
            )


if __name__ == '__main__':
    unittest.main()
