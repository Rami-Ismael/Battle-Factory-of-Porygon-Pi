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
import hashlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import asdict, fields, replace
from unittest import mock
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import build_ettin_colab_bundle as colab_bundle
import colab_ettin_supervisor as colab_sup
import colab_transport
import ettin_mdlm_data as edata
import ettin_mdlm_precision as eprec
import ettin_mdlm_eval as eeval
import ettin_mdlm_launch as elaunch
import ettin_mdlm_preflight as epreflight
import ettin_mdlm_train as etrain
from ettin_mdlm_launch import EttinLaunch, ReceiptStatus, TrainConfig

_RUNTIME_LAYOUT_FIELDS = frozenset({
    'table_path', 'out_dir', 'device', 'amp_bf16', 'resume', 'showdown_dir',
    'micro_batch', 'val_batch', 'legality_batch',
    'auto_batch', 'auto_batch_fields', 'target_vram_frac', 'vram_receipt_path',
    'micro_batch_overrides_receipt',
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
            loss_weighting='weighted_ce',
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
            '--loss-weighting', 'weighted_ce',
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
        # --init-from-checkpoint is accepted: the supervisor uploads the local file (see WeightsModeLaunchTest).
        # --stop-after-epoch stays trainer-only: the supervisor treats stop_reason='scheduled_stop' as fatal.
        for flag, val in (
            ('--stop-after-epoch', '5'),
            ('--cooldown-stop-after-epoch', '3'),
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
        invalid_configs: tuple[dict[str, Any], ...] = (
            {'peak_lr': 0.0},
            {'peak_lr': 1e-4, 'min_lr': 2e-4},
            {'lr_schedule': 'cosine', 'warmup_steps': 0},
            {'lr_schedule': 'cosine', 'min_lr': 1e-5},
            {'weight_decay': -0.01},
            {'grad_clip': 0.0},
            {'ema_decay': 1.5},
        )
        for bad_kw in invalid_configs:
            with self.assertRaises(ValueError, msg=str(bad_kw)):
                TrainConfig(**bad_kw)

        # Non-renderable overrides raise ValueError instead of silently dropping in train_cmd().
        invalid_overrides: tuple[dict[str, Any], ...] = (
            {'shuffle_slots': False}, {'label_noise': 0.1}, {'smoke': True}, {'max_val_rows': 100},
        )
        for bad_override in invalid_overrides:
            with self.assertRaises(ValueError, msg=str(bad_override)):
                EttinLaunch.for_colab_vm(TrainConfig(**bad_override)).train_cmd()

        # JSON list deserialization normalizes tuple fields cleanly.
        reloaded = TrainConfig(**json.loads(json.dumps({'scale': '17m', 'mask_mix': [0.5, 0.2, 0.3], 'matched_epochs': [1, 5]})))
        self.assertEqual(reloaded.mask_mix, (0.5, 0.2, 0.3))
        self.assertEqual(reloaded.matched_epochs, (1, 5))


class _FakeColabVm(colab_transport.ColabSession):
    """Records uploads and answers the supervisor's remote SHA-256 probe from an in-memory file table."""

    name = 'fake-vm'

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.uploads: list[tuple[str, str]] = []

    def exec_python(self, code: str, **_kwargs: Any) -> colab_transport.CliResult:
        out = ''
        for remote, data in self.files.items():
            if repr(remote) in code and 'hashlib' in code:
                out = 'SHA256 ' + hashlib.sha256(data).hexdigest()
        if 'hashlib' in code and not out:
            out = 'SHA256 NONE'
        return colab_transport.CliResult(argv=('exec',), returncode=0, stdout=out + '\n', stderr='')

    def upload(self, local: Path, remote: str, *, chunk_bytes: int = colab_transport.DEFAULT_CHUNK_BYTES) -> None:
        self.uploads.append((str(local), remote))
        self.files[remote] = Path(local).read_bytes()


class WeightsModeLaunchTest(unittest.TestCase):
    """`--weights-mode` (#629) passthrough and the supervisor's branch-from-trunk arm."""

    def _parse_train_cmd(self, cmd: list[str]) -> TrainConfig:
        return TrainConfig.from_args(etrain.build_arg_parser().parse_args(cmd[3:]), device_type='cuda')

    def test_default_launch_omits_weights_mode_and_bf16_modes_round_trip(self) -> None:
        default_cmd = EttinLaunch.for_colab_vm(TrainConfig(scale='17m')).train_cmd()
        self.assertNotIn('--weights-mode', default_cmd)
        self.assertIn('--amp-bf16', default_cmd)
        self.assertEqual(self._parse_train_cmd(default_cmd).weights_mode, 'fp32')
        for mode in eprec.WEIGHTS_MODES[1:]:
            with self.subTest(mode=mode):
                launch = EttinLaunch.for_colab_vm(TrainConfig(scale='17m', weights_mode=mode))
                cmd = launch.train_cmd()
                self.assertEqual(cmd[cmd.index('--weights-mode') + 1], mode)
                self.assertIn('--amp-bf16', cmd)  # evaluation of the EMA keeps autocast
                parsed = self._parse_train_cmd(cmd)
                self.assertEqual(parsed.weights_mode, mode)
                self.assertEqual(_recipe_dict(parsed), _recipe_dict(launch.config))
                self.assertNotIn('--weights-mode', launch.preflight_cmd())
        with self.assertRaises(ValueError):
            TrainConfig(weights_mode='fp16')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            etrain.build_arg_parser().parse_args(['--table', 't', '--out-dir', 'o', '--weights-mode', 'fp16'])

    def test_wsd_cooldown_inherits_weights_mode(self) -> None:
        trunk = TrainConfig(scale='17m', lr_schedule='wsd_constant', cooldown_epochs=3, weights_mode='bf16_master')
        cooldown = etrain.build_wsd_cooldown_config(trunk, trunk_checkpoint=Path('/tmp/trunk.pt'))
        self.assertEqual(cooldown.weights_mode, 'bf16_master')

    def _arm_argv(self, local_ckpt: Path, mode: str) -> list[str]:
        return [
            '--session', 'l4-629', '--bundle', '/tmp/bundle.tar.gz', '--runs-root', '/tmp/runs',
            '--scale', '17m', '--init-mode', 'pretrained', '--arm', f'ettin_17m_629_{mode}_s0',
            '--init-from-checkpoint', str(local_ckpt), '--weights-mode', mode,
            '--lr-schedule', 'wsd_sqrt', '--peak-lr', '3e-4', '--min-lr', '0', '--warmup-steps', '0',
            '--adam-beta2', '0.99', '--patience', '0', '--epochs', '5', '--max-train-rows', '50000',
            '--global-batch', '256', '--seed', '0',
        ]

    def test_supervisor_branch_arm_uploads_local_checkpoint_and_renders_full_train_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local_ckpt = Path(tmp) / 'trunk_ep40.pt'
            local_ckpt.write_bytes(b'trunk-weights')
            for mode in ('bf16_sr', 'bf16_master', 'bf16_nearest', 'bf16_full', 'fp32'):
                with self.subTest(mode=mode):
                    args = colab_sup.build_arg_parser().parse_args(self._arm_argv(local_ckpt, mode))
                    launch = EttinLaunch.for_colab_vm(TrainConfig.from_args(args))
                    self.assertEqual(launch.config.init_from_checkpoint, str(local_ckpt))
                    launch, local_path = colab_sup.resolve_init_checkpoint(launch)
                    self.assertEqual(local_path, local_ckpt.resolve())
                    remote = '/content/outputs/init_checkpoints/trunk_ep40.pt'
                    self.assertEqual(launch.config.init_from_checkpoint, remote)
                    cmd = launch.train_cmd(
                        preflight_receipt=_valid_receipt(global_attn_every_n_layers=3, recommended_batches={
                            **_valid_receipt()['recommended_batches'], 'global_batch': 256, 'micro_batch': 256,
                        }),
                        live_gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok', require_valid_receipt=True,
                    )
                    self.assertEqual(cmd[cmd.index('--init-from-checkpoint') + 1], remote)
                    self.assertEqual(cmd[cmd.index('--max-train-rows') + 1], '50000')
                    self.assertEqual('--weights-mode' in cmd, mode != 'fp32')
                    parsed = self._parse_train_cmd(cmd)
                    self.assertEqual(_recipe_dict(parsed), _recipe_dict(launch.config))
                    self.assertEqual(
                        (parsed.weights_mode, parsed.lr_schedule, parsed.peak_lr, parsed.min_lr, parsed.warmup_steps),
                        (mode, 'wsd_sqrt', 3e-4, 0.0, 0),
                    )
                    self.assertEqual(
                        (parsed.adam_beta2, parsed.patience, parsed.epochs, parsed.max_train_rows, parsed.global_batch),
                        (0.99, 0, 5, 50000, 256),
                    )
                    self.assertEqual((parsed.micro_batch, parsed.run_name), (256, f'ettin_17m_629_{mode}_s0'))

            vm = _FakeColabVm()
            remote = '/content/outputs/init_checkpoints/trunk_ep40.pt'
            self.assertTrue(colab_sup.ensure_remote_init_checkpoint(vm, local_ckpt, remote))
            self.assertFalse(colab_sup.ensure_remote_init_checkpoint(vm, local_ckpt, remote))
            self.assertEqual(vm.uploads, [(str(local_ckpt), remote)])
            vm.files[remote] = b'stale'
            self.assertTrue(colab_sup.ensure_remote_init_checkpoint(vm, local_ckpt, remote))
            self.assertEqual(len(vm.uploads), 2)

            missing = EttinLaunch.for_colab_vm(TrainConfig(init_from_checkpoint=str(Path(tmp) / 'missing.pt')))
            with self.assertRaises(colab_sup.FatalSupervisorError):
                colab_sup.resolve_init_checkpoint(missing)
            no_init = EttinLaunch.for_colab_vm(TrainConfig())
            self.assertEqual(colab_sup.resolve_init_checkpoint(no_init), (no_init, None))


class _FakeProfileVm:
    """Fake Colab VM for `--profile-args`: a ready VM whose profiler exits with `exit_code`."""

    name = 'fake-profile-vm'

    def __init__(self, *, exit_code: int | None, probe_state: str = 'PROFILE_CLEAN') -> None:
        self.exit_code = exit_code
        self.probe_state = probe_state
        self.launched: list[dict[str, Any]] = []
        self.waited: list[str] = []
        self.downloads: list[str] = []
        self.stops = 0

    def provision(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def exec_python(self, code: str, **_kwargs: Any) -> colab_transport.CliResult:
        if "'READY' if ok" in code:
            out = 'READY|NVIDIA L4\n'
        elif 'PROFILE_CLEAN' in code:
            out = self.probe_state + '\n'
        else:  # log tail
            out = 'step 3/3 done\n' + (f'PROFILE_EXIT_CODE={self.exit_code}\n' if self.exit_code is not None else '')
        return colab_transport.CliResult(argv=('exec',), returncode=0, stdout=out, stderr='')

    def launch_detached(self, cmd: list[str], **kwargs: Any) -> colab_transport.LaunchResult:
        self.launched.append({'cmd': list(cmd), **kwargs})
        return colab_transport.LaunchResult(pid='4242', already_running=None, stdout='LAUNCHED_PID 4242')

    def wait_pid(self, pid: str, **_kwargs: Any) -> None:
        self.waited.append(pid)

    def download(self, remote: str, local: Path, *, required: bool = True, timeout: float = 300) -> bool:
        self.downloads.append(remote)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps({'weights_mode_sweep': [{}, {}]}) if remote.endswith('.json') else 'text\n')
        return True

    def stop(self) -> colab_transport.CliResult:
        self.stops += 1
        return colab_transport.CliResult(argv=('stop',), returncode=0, stdout='', stderr='')


class ProfileArgsSupervisorTest(unittest.TestCase):
    """`--profile-args` (#629) runs `ettin_mdlm_profile.py` on the Colab VM instead of preflight, training and Stage 2."""

    _ARGV_TAIL: tuple[str, ...] = ('--arm', 'weights_mode_sweep_l4', '--profile-args', '--phases none --weights-mode-sweep')

    def _run_main(self, vm: _FakeProfileVm, runs_root: Path) -> None:
        argv = ['--session', 's', '--bundle', str(runs_root / 'missing_bundle.tar.gz'), '--runs-root', str(runs_root), *self._ARGV_TAIL]
        trainer_path = AssertionError('trainer path must not run in profile mode')
        with (
            mock.patch.object(colab_sup, 'SubprocessColabCli'),
            mock.patch.object(colab_sup, 'ColabSession', return_value=vm),
            mock.patch.object(colab_sup, '_ensure_preflight', side_effect=trainer_path),
            mock.patch.object(colab_sup, '_monitor_training_loop', side_effect=trainer_path),
            mock.patch.object(colab_sup, 'log'),
        ):
            colab_sup.main(argv)

    def test_profile_cmd_renders_remote_paths_and_reaches_the_real_profiler_parser(self) -> None:
        launch = EttinLaunch.for_colab_vm(TrainConfig(run_name='weights_mode_sweep_l4'))
        tokens = colab_sup.parse_profile_args('--phases none --weights-mode-sweep')
        cmd = colab_sup.profile_cmd(launch, tokens)
        self.assertEqual(cmd[:3], ['/usr/bin/python3', '-u', '/content/ettin_work/repo/code/scripts/ettin_mdlm_profile.py'])
        self.assertEqual(cmd[3:], [
            '--device', 'cuda', '--amp-bf16',
            '--table', '/content/ettin_work/results/lossdata84_foul_play_ridge_214k.npz',
            '--out-dir', '/content/outputs/weights_mode_sweep_l4',
            '--phases', 'none', '--weights-mode-sweep',
        ])
        import ettin_mdlm_profile as eprofile
        cfg = eprofile.config_from_args(eprofile.build_arg_parser().parse_args(cmd[3:]))
        self.assertEqual((cfg.phases, cfg.weights_mode_sweep, cfg.device, cfg.amp_bf16), ((), True, 'cuda', True))
        self.assertIsNone(cfg.showdown_dir)  # no legality phase, so no validator needed
        wrapped = colab_sup.profile_shell_cmd(cmd)
        self.assertEqual(wrapped[:2], ['bash', '-c'])
        self.assertTrue(wrapped[2].endswith('; echo "PROFILE_EXIT_CODE=$?"'))
        for bad in ('--out-dir /tmp/x', '--table=/tmp/t.npz', '--device cpu'):
            with self.subTest(bad=bad), self.assertRaises(colab_sup.FatalSupervisorError):
                colab_sup.parse_profile_args(bad)
        self.assertEqual(colab_sup.parse_profile_exit_code('PROFILE_EXIT_CODE=1\nretry\nPROFILE_EXIT_CODE=0\n'), 0)
        self.assertIsNone(colab_sup.parse_profile_exit_code('Killed\n'))
        compile(colab_sup._profile_prepare_script(launch), '<prepare>', 'exec')

    def test_success_skips_trainer_downloads_receipt_marks_done_and_stops_vm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp)
            vm = _FakeProfileVm(exit_code=0)
            self._run_main(vm, runs_root)
            self.assertEqual(len(vm.launched), 1)
            launched = vm.launched[0]
            self.assertIn('/content/outputs/weights_mode_sweep_l4 --phases none --weights-mode-sweep', launched['cmd'][2])
            self.assertNotIn('ettin_mdlm_train', launched['cmd'][2])
            self.assertEqual(launched['env']['PYTORCH_CUDA_ALLOC_CONF'], 'expandable_segments:True')
            self.assertFalse(launched['append'])
            self.assertEqual(vm.waited, ['4242'])
            self.assertIn('/content/outputs/weights_mode_sweep_l4/profile_receipt.json', vm.downloads)
            self.assertIn('/content/outputs/weights_mode_sweep_l4/profile_summary.md', vm.downloads)
            self.assertIn('/content/outputs/logs/weights_mode_sweep_l4.log', vm.downloads)
            arm_dir = runs_root / 'weights_mode_sweep_l4'
            self.assertTrue((arm_dir / 'profile_receipt.json').exists())
            self.assertIn('weights_mode_rows=2', (arm_dir / 'SUPERVISOR_DONE').read_text())
            self.assertEqual(vm.stops, 1)

            rerun = _FakeProfileVm(exit_code=0)
            self._run_main(rerun, runs_root)  # SUPERVISOR_DONE short-circuits before any VM call
            self.assertEqual((rerun.launched, rerun.stops), ([], 0))

    def test_failure_or_missing_exit_code_stops_vm_with_log_tail_and_no_done_marker(self) -> None:
        for exit_code in (1, None):
            with self.subTest(exit_code=exit_code), tempfile.TemporaryDirectory() as tmp:
                vm = _FakeProfileVm(exit_code=exit_code)
                with self.assertRaises(colab_sup.FatalSupervisorError) as ctx:
                    self._run_main(vm, Path(tmp))
                self.assertIn(f'exited with code {exit_code}', str(ctx.exception))
                self.assertIn('step 3/3 done', str(ctx.exception))
                self.assertEqual(vm.stops, 1)
                self.assertNotIn('/content/outputs/weights_mode_sweep_l4/profile_receipt.json', vm.downloads)
                self.assertFalse((Path(tmp) / 'weights_mode_sweep_l4' / 'SUPERVISOR_DONE').exists())

    def test_retry_reattaches_to_running_profiler_or_skips_finished_run(self) -> None:
        for probe_state, waited in (('PROFILE_RUNNING 777', ['777']), ('PROFILE_FINISHED', [])):
            with self.subTest(probe_state=probe_state), tempfile.TemporaryDirectory() as tmp:
                vm = _FakeProfileVm(exit_code=0, probe_state=probe_state)
                self._run_main(vm, Path(tmp))
                self.assertEqual((vm.launched, vm.waited, vm.stops), ([], waited, 1))
                self.assertTrue((Path(tmp) / 'weights_mode_sweep_l4' / 'SUPERVISOR_DONE').exists())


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



class MicroBatchOverrideTest(unittest.TestCase):
    """Supervisor `--micro-batch N` replaces the receipt's micro batch without touching receipt validity."""

    _BASE_ARGV = (
        '--session', 's', '--bundle', '/tmp/bundle.tar.gz', '--runs-root', '/tmp/runs',
        '--scale', '17m', '--global-batch', '512', '--weights-mode', 'bf16_master',
    )

    @staticmethod
    def _receipt_512() -> dict[str, Any]:
        rec = {
            **_valid_receipt()['recommended_batches'],
            'global_batch': 512, 'micro_batch': 256, 'micro_batch_vram_pct': 70.0,
            'probes': {
                'micro_batch': [
                    {'batch_size': 128, 'fits_target': True, 'oom': False, 'vram_pct': 40.0},
                    {'batch_size': 256, 'fits_target': True, 'oom': False, 'vram_pct': 70.0},
                    {'batch_size': 512, 'fits_target': False, 'oom': True, 'vram_pct': None},
                ],
                'legality_batch': [{'batch_size': 16}, {'batch_size': 48}],
            },
        }
        return _valid_receipt(global_attn_every_n_layers=3, recommended_batches=rec)

    def _launch(self, *extra: str) -> tuple[Any, EttinLaunch]:
        args = colab_sup.build_arg_parser().parse_args([*self._BASE_ARGV, *extra])
        return args, EttinLaunch.for_colab_vm(
            TrainConfig.from_args(args), wandb_group=args.wandb_group, micro_batch_override=args.micro_batch,
        )

    def _train_cmd(self, launch: EttinLaunch, gpu: str = 'NVIDIA L4') -> list[str]:
        return launch.train_cmd(
            preflight_receipt=self._receipt_512(), live_gpu_name=gpu,
            receipt_path='/content/outputs/cuda_preflight_17m.json',
            bundle_sha256='sha_bundle_ok', require_valid_receipt=True,
        )

    @staticmethod
    def _parse(cmd: list[str]) -> TrainConfig:
        return TrainConfig.from_args(etrain.build_arg_parser().parse_args(cmd[3:]), device_type='cuda')

    def test_omitted_flag_keeps_receipt_batches_and_command_unchanged(self) -> None:
        args, launch = self._launch()
        self.assertEqual((args.micro_batch, launch.micro_batch_override), (0, 0))
        self.assertEqual(launch.config.micro_batch, edata.ETTIN_SCALES['17m'].default_micro_batch)
        legacy = EttinLaunch.for_colab_vm(TrainConfig.from_args(args), wandb_group=args.wandb_group)
        self.assertEqual(launch, legacy)
        cmd = self._train_cmd(launch)
        self.assertEqual(cmd[-9:], [
            '--micro-batch', '256', '--val-batch', '96', '--legality-batch', '48',
            '--no-auto-batch', '--vram-receipt', '/content/outputs/cuda_preflight_17m.json',
        ])
        self.assertNotIn('--micro-batch-overrides-receipt', cmd)
        status = launch.check_receipt(self._receipt_512(), gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok')
        self.assertIn('micro=256 (70.0%)', status.batch_summary)
        parsed = self._parse(cmd)
        self.assertFalse(parsed.micro_batch_overrides_receipt)

    def test_explicit_override_renders_into_trainer_command_and_keeps_receipt_valid(self) -> None:
        _, plain = self._launch()
        _, launch = self._launch('--micro-batch', '512')
        self.assertEqual(launch.micro_batch_override, 512)
        receipt = self._receipt_512()
        status = launch.check_receipt(receipt, gpu_name='NVIDIA L4', bundle_sha256='sha_bundle_ok')
        self.assertTrue(status.valid)
        self.assertTrue(status.batches_reusable)
        self.assertEqual(status.batches, (256, 96, 48))
        self.assertIn('micro=512 (explicit --micro-batch override, not covered by the preflight probe', status.batch_summary)
        self.assertIn('largest fitting probe 256', status.batch_summary)
        self.assertEqual(status.preview_digest, plain.check_receipt(receipt).preview_digest)

        cmd = self._train_cmd(launch)
        self.assertEqual(cmd[-10:], [
            '--micro-batch', '512', '--val-batch', '96', '--legality-batch', '48',
            '--no-auto-batch', '--vram-receipt', '/content/outputs/cuda_preflight_17m.json',
            '--micro-batch-overrides-receipt',
        ])
        self.assertEqual(cmd[cmd.index('--weights-mode') + 1], 'bf16_master')
        parsed = self._parse(cmd)
        self.assertEqual((parsed.global_batch, parsed.micro_batch, parsed.val_batch, parsed.legality_batch), (512, 512, 96, 48))
        self.assertFalse(parsed.auto_batch)
        self.assertEqual(parsed.auto_batch_fields, ())
        self.assertTrue(parsed.micro_batch_overrides_receipt)
        self.assertEqual(_recipe_dict(parsed), _recipe_dict(launch.config))

        # The trainer accepts the receipt for val/legality and records the override instead of failing.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cuda_preflight_17m.json'
            path.write_text(json.dumps(receipt))
            loaded = etrain._load_active_vram_receipt(replace(parsed, vram_receipt_path=str(path)), strict=True)
            assert loaded is not None
            self.assertEqual(loaded['source'], 'preflight_receipt')
            self.assertEqual(loaded['explicit_batch_overrides'], {'micro_batch': {'active': 512, 'receipt': 256}})
            # Without the override marker the strict receipt guard still rejects the mismatch.
            with self.assertRaises(ValueError):
                etrain._load_active_vram_receipt(
                    replace(parsed, vram_receipt_path=str(path), micro_batch_overrides_receipt=False), strict=True,
                )
            # A stale val batch is still caught with the override on.
            with self.assertRaises(ValueError):
                etrain._load_active_vram_receipt(replace(parsed, vram_receipt_path=str(path), val_batch=32), strict=True)

        # Override equal to the receipt's recommendation is a plain receipt reuse.
        _, same = self._launch('--micro-batch', '256')
        self.assertNotIn('--micro-batch-overrides-receipt', self._train_cmd(same))

        # GPU changed: live --auto-batch tunes val/legality only and leaves the explicit micro batch alone.
        fallback = self._train_cmd(launch, gpu='NVIDIA A100-SXM4-40GB')
        self.assertEqual(fallback[fallback.index('--micro-batch') + 1], '512')
        self.assertIn('--auto-batch', fallback)
        fb_parsed = self._parse(fallback)
        self.assertEqual(fb_parsed.micro_batch, 512)
        self.assertTrue(fb_parsed.auto_batch)
        self.assertEqual(fb_parsed.auto_batch_fields, ('val_batch', 'legality_batch'))

    def test_non_divisor_override_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, r'--micro-batch 384 must exactly divide --global-batch 512'):
            self._launch('--micro-batch', '384')
        with tempfile.TemporaryDirectory() as tmp:
            argv = [*self._BASE_ARGV, '--micro-batch', '384']
            argv[argv.index('--runs-root') + 1] = tmp
            with self.assertRaisesRegex(ValueError, 'must exactly divide'):
                colab_sup.main(argv)
            self.assertEqual(list(Path(tmp).iterdir()), [])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            colab_sup.build_arg_parser().parse_args([*self._BASE_ARGV, '--micro-batch', '-4'])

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


    def test_stage2_extra_args_are_appended_last_and_parse(self) -> None:
        import ettin_mdlm_eval as eeval
        launch = EttinLaunch.for_colab_vm(TrainConfig(scale='17m'))
        extra = ['--n-teams', '2048', '--ask', 'n/a', '--guidance', '1.0']
        s2_cmd = launch.stage2_cmd(checkpoint_name=f'{launch.arm}_final.pt', extra_args=extra)
        self.assertEqual(s2_cmd[-len(extra):], extra)
        parsed = eeval.build_arg_parser().parse_args(s2_cmd[s2_cmd.index('stage2'):])
        self.assertEqual(parsed.n_teams, 2048)
        self.assertIsNone(parsed.ask)
        self.assertTrue(parsed.checkpoint.endswith('_final.pt'))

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
        invalid_configs: tuple[dict[str, Any], ...] = (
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
        )
        for bad_kw in invalid_configs:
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
