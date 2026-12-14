"""CPU-only unit tests for #620 per-phase epoch timing and Ettin MDLM diagnostic profiling CLI.

Uses zero pretrained weights, zero network access, zero GPU, and zero vault files so it runs in CI
(`code/scripts/ci_tests.txt`).
"""
from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import unittest
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import ettin_mdlm_data as edata
import ettin_mdlm_profile as eprof
import ettin_mdlm_profile_modal as eprof_modal
import ettin_mdlm_train as etrain
import wandb_tracking as wandb_track
from test_ettin_mdlm import FakeEttinTokenizer, TinyModernBertForMaskedLM, VOCAB_PATH, _synthetic_row


def _make_dataset(n_train: int = 8, n_val: int = 4) -> dict[str, Any]:
    vocab = edata.load_regmb_vocab(VOCAB_PATH)
    train_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(n_train)], axis=0)
    train_w = np.linspace(0.15, 0.85, n_train, dtype=np.float32)
    val_x = np.stack([_synthetic_row(vocab, offset=100 + i) for i in range(n_val)], axis=0)
    val_w = np.linspace(0.20, 0.80, n_val, dtype=np.float32)
    return {'train_x': train_x, 'train_w': train_w, 'val_x': val_x, 'val_w': val_w, 'sha256': 'synthetic'}


class _RecordingTracker:
    """Minimal stand-in mirroring `WandbTracker.log_epoch` through `wandb_tracking.epoch_metrics`."""

    def __init__(self) -> None:
        self.logged_raw: list[dict[str, Any]] = []
        self.logged_wandb: list[dict[str, Any]] = []
        self.run = None

    def start(self, config=None):
        del config
        return self

    def metadata(self):
        return None

    def log_epoch(self, entry, *, lr=None, step=None, grad_norm=None, best_val_loss=None):
        self.logged_raw.append(dict(entry))
        self.logged_wandb.append(
            wandb_track.epoch_metrics(entry, lr=lr, step=step, grad_norm=grad_norm, best_val_loss=best_val_loss)
        )

    def log_summary(self, info, *, stop_reason=None, checkpoint_name=None):
        del info, stop_reason, checkpoint_name


class _RecordingPhaseTimer:
    """Deterministic zero-sync in-memory `PhaseTimer` for CPU/MPS interface tests."""

    def __init__(
        self,
        *,
        initial_keys: Sequence[str] = (),
        step_ms: float = 1.0,
        durations_ms: Mapping[str, float] | None = None,
    ) -> None:
        self.step_ms = float(step_ms)
        self._durations_ms = {str(k): float(v) for k, v in (durations_ms or {}).items()}
        self.totals_ms: dict[str, float] = {str(k): 0.0 for k in initial_keys}
        self.counts: dict[str, int] = {str(k): 0 for k in initial_keys}

    @contextlib.contextmanager
    def span(self, name: str) -> Iterator[None]:
        yield
        dt = self._durations_ms.get(name, self.step_ms)
        self.totals_ms[name] = self.totals_ms.get(name, 0.0) + dt
        self.counts[name] = self.counts.get(name, 0) + 1


class PerPhaseEpochTimingTest(unittest.TestCase):
    def test_train_ettin_mdlm_records_all_phase_timings_in_json_and_wandb(self) -> None:
        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        tracker = _RecordingTracker()

        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m',
                init_mode='random',
                table_path='synthetic',
                out_dir=tmp,
                run_name='phase_timing_arm',
                epochs=1,
                global_batch=4,
                micro_batch=2,
                val_batch=2,
                legality_teams=2,
                unguided_legality_teams=2,
                guided_legality_mode='every',
                legality_steps=2,
                legality_batch=2,
                constraint_probe_teams=2,
                val_strata_t=(0.25, 0.75),
                patience=0,
                device='cpu',
                amp_bf16=False,
                resume=False,
                smoke=True,
                shuffle_slots=False,
                shuffle_moves=False,
                val_shuffle_slots=False,
            )
            rec = etrain.train_ettin_mdlm(
                cfg,
                model=model,
                tokenizer=tok,
                dataset=ds,
                validate_fn=lambda _paste: None,
                tracker=tracker,  # type: ignore[arg-type]
            )
            disk_rec = json.loads((Path(tmp) / 'phase_timing_arm.json').read_text())

        self.assertEqual(len(rec['curves']), 2)
        self.assertEqual(len(disk_rec['curves']), 2)
        self.assertEqual(len(tracker.logged_wandb), 2)

        for ep_idx, (curve, disk_curve, wb_metrics) in enumerate(
            zip(rec['curves'], disk_rec['curves'], tracker.logged_wandb, strict=True)
        ):
            for key in etrain.EPOCH_TIMING_KEYS:
                self.assertIn(key, curve, f'missing {key} in returned curve ep {ep_idx}')
                self.assertIn(key, disk_curve, f'missing {key} in JSON curve ep {ep_idx}')
                self.assertIn(key, wb_metrics, f'missing {key} in W&B epoch metrics ep {ep_idx}')
                self.assertGreaterEqual(float(curve[key]), 0.0)
                self.assertEqual(float(curve[key]), float(disk_curve[key]))
                self.assertEqual(float(curve[key]), float(wb_metrics[key]))

        # Epoch 0 does no training; epoch 1 runs training + validation + guided + unguided + probe + checkpoint.
        self.assertEqual(rec['curves'][0]['train_seconds'], 0.0)
        ep1 = rec['curves'][1]
        phase_sum = (
            ep1['train_seconds']
            + ep1['val_seconds']
            + ep1['guided_legality_seconds']
            + ep1['unguided_legality_seconds']
            + ep1['probe_seconds']
            + ep1['checkpoint_seconds']
        )
        self.assertLessEqual(phase_sum, ep1['epoch_seconds'] + 0.05)

    def test_disabled_guided_and_probe_record_zero_seconds(self) -> None:
        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        tracker = _RecordingTracker()

        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m',
                init_mode='random',
                table_path='synthetic',
                out_dir=tmp,
                run_name='no_guided_probe',
                epochs=1,
                global_batch=4,
                micro_batch=2,
                val_batch=2,
                best_metric='val_loss',
                legality_teams=2,
                unguided_legality_teams=2,
                guided_legality_mode='off',
                legality_steps=2,
                legality_batch=2,
                constraint_probe_teams=0,
                val_strata_t=(0.5,),
                patience=0,
                device='cpu',
                amp_bf16=False,
                resume=False,
                smoke=True,
                shuffle_slots=False,
                shuffle_moves=False,
                val_shuffle_slots=False,
            )
            rec = etrain.train_ettin_mdlm(
                cfg,
                model=model,
                tokenizer=tok,
                dataset=ds,
                validate_fn=lambda _paste: None,
                tracker=tracker,  # type: ignore[arg-type]
            )

        for curve, wb in zip(rec['curves'], tracker.logged_wandb, strict=True):
            self.assertEqual(curve['guided_legality_seconds'], 0.0)
            self.assertEqual(curve['probe_seconds'], 0.0)
            self.assertEqual(wb['guided_legality_seconds'], 0.0)
            self.assertEqual(wb['probe_seconds'], 0.0)


class DiagnosticProfilerCliTest(unittest.TestCase):
    def test_run_profile_emits_receipt_traces_cprofile_and_ranked_bottlenecks(self) -> None:
        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=8, n_val=4)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / 'prof_out'
            cfg = eprof.ProfileConfig(
                scale='17m',
                init_mode='random',
                table_path='synthetic',
                out_dir=str(out_dir),
                device='cpu',
                amp_bf16=False,
                global_attn_every_n_layers=None,
                global_batch=4,
                micro_batch=2,
                val_batch=2,
                legality_batch=2,
                auto_batch=False,
                train_warmup_steps=1,
                train_timing_steps=2,
                train_profile_steps=1,
                val_rows=4,
                val_profile_rows=2,
                val_profile_strata=1,
                val_strata_t=(0.25, 0.75),
                legality_teams=2,
                legality_steps=4,
                profile_decode_steps=2,
                constraint_probe_teams=2,
                smoke=True,
                top_n=8,
            )
            receipt = eprof.run_profile(
                cfg,
                model=model,
                tokenizer=tok,
                dataset=ds,
                validate_fn=lambda _paste: None,
            )
            receipt_file = out_dir / 'profile_receipt.json'
            summary_file = out_dir / 'profile_summary.md'
            self.assertTrue(receipt_file.is_file())
            self.assertTrue(summary_file.is_file())
            disk = json.loads(receipt_file.read_text())

            self.assertTrue(disk['passed'])
            self.assertEqual(receipt['summary'], disk['summary'])
            for phase in eprof.ALL_PHASES:
                self.assertIn(phase, disk['phases'])

            for profiled_phase in ('train', 'val', 'guided_legality', 'unguided_legality'):
                p_rec = disk['phases'][profiled_phase]
                self.assertGreater(p_rec['measured_wall_seconds'], 0.0)
                tp = p_rec['torch_profiler']
                self.assertTrue(Path(tp['trace_path']).is_file())
                self.assertGreater(len(tp['top_cpu_ops']), 0)
                self.assertFalse(any(r['name'].startswith('ettin::') for r in tp['top_cpu_ops']))
                self.assertIn('record_function_scopes', tp)
                self.assertIn('host_device_sync', tp)
                cp = p_rec['cprofile']
                self.assertTrue(Path(cp['report_path']).is_file())
                if profiled_phase.endswith('_legality'):
                    # The breakdown times the whole 4-pass schedule, not the 2 traced passes.
                    self.assertEqual(p_rec['profile_decode_steps'], 2)
                    self.assertEqual(p_rec['component_breakdown']['steps'], 4)
                self.assertGreater(len(cp['top_cumtime']), 0)
                self.assertGreater(len(cp['top_tottime']), 0)
                comp = p_rec['component_breakdown']['components']
                self.assertAlmostEqual(sum(v['share_pct'] for v in comp.values()), 100.0, delta=0.2)

            summary = disk['summary']
            self.assertEqual(len(summary['phases_ranked']), len(eprof.ALL_PHASES))
            self.assertGreater(summary['projected_total_epoch_seconds'], 0.0)
            self.assertGreater(len(summary['components_ranked']), 0)
            md_text = summary_file.read_text()
            self.assertIn('Ranked phase breakdown', md_text)
            self.assertIn('Ranked sub-component bottlenecks', md_text)

    def test_analyze_chrome_trace_gpu_busy_merges_overlapping_kernels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / 'trace.json'
            trace.write_text(json.dumps({
                'traceEvents': [
                    {'ph': 'X', 'cat': 'cpu_op', 'ts': 100.0, 'dur': 200.0},
                    {'ph': 'X', 'cat': 'kernel', 'ts': 110.0, 'dur': 50.0},
                    {'ph': 'X', 'cat': 'kernel', 'ts': 140.0, 'dur': 40.0},  # overlaps [110,160] -> [110,180] = 70us
                    {'ph': 'X', 'cat': 'gpu_memcpy', 'ts': 200.0, 'dur': 20.0},
                    {'ph': 'X', 'cat': 'kernel', 'ts': 250.0, 'dur': 30.0},  # +30us -> 100us total kernel busy
                ]
            }))
            stats = eprof.analyze_chrome_trace_gpu_busy(trace)
        self.assertIsNotNone(stats)
        assert stats is not None
        self.assertAlmostEqual(stats['trace_wall_ms'], 0.2, places=3)
        self.assertAlmostEqual(stats['kernel_busy_ms'], 0.1, places=3)
        self.assertAlmostEqual(stats['kernel_busy_pct'], 50.0, places=2)
        self.assertAlmostEqual(stats['gpu_active_pct'], 60.0, places=2)
        self.assertEqual(stats['kernel_count'], 3)
        self.assertEqual(stats['memcpy_count'], 1)

    def test_cli_arg_parser_supports_smoke_and_phase_subset(self) -> None:
        args = eprof.build_arg_parser().parse_args([
            '--smoke', '--phases', 'train,val', '--global-attn-every-n-layers', '1', '--global-batch', '64',
        ])
        cfg = eprof.config_from_args(args)
        self.assertTrue(cfg.smoke)
        self.assertEqual(cfg.phases, ('train', 'val'))
        self.assertEqual(cfg.global_attn_every_n_layers, 1)
        self.assertEqual(cfg.global_batch, 64)
        self.assertEqual(cfg.legality_teams, 4)

    def test_modal_runner_lists_existing_repo_files_and_builds_valid_cmd(self) -> None:
        code_dir = Path(__file__).resolve().parents[1]
        for rel in eprof_modal.SCRIPT_FILES:
            self.assertTrue((code_dir / 'scripts' / rel).is_file(), f'Missing modal script file: {rel}')
        for rel in eprof_modal.SRC_FILES:
            self.assertTrue((code_dir / 'src' / rel).is_file(), f'Missing modal src file: {rel}')
        for rel in eprof_modal.DATA_FILES:
            self.assertTrue((code_dir / 'data' / rel).is_file(), f'Missing modal data file: {rel}')
        cmd = eprof_modal.build_profile_cmd(out_dir='/vol/test', smoke=False)
        self.assertIn('--amp-bf16', cmd)
        self.assertIn('--global-attn-every-n-layers', cmd)
        self.assertIn('324', cmd)


    def test_train_batch_sweep_runs_with_phases_none(self) -> None:
        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=8, n_val=2)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        args = eprof.build_arg_parser().parse_args([
            '--smoke', '--device', 'cpu', '--phases', 'none',
            '--train-batch-sweep', '2,4,4:2',
        ])
        with tempfile.TemporaryDirectory() as tmp:
            cfg = eprof.config_from_args(args).model_copy(
                update={
                    'out_dir': tmp,
                    'global_attn_every_n_layers': None,
                    'train_warmup_steps': 1,
                    'train_timing_steps': 1,
                }
            )
            receipt = eprof.run_profile(cfg, model=model, tokenizer=tok, dataset=ds)
            md = (Path(tmp) / 'profile_summary.md').read_text()
        self.assertEqual(receipt['phases'], {})
        self.assertEqual(len(receipt['train_sweep']), 3)
        self.assertEqual([(r['global_batch'], r['micro_batch']) for r in receipt['train_sweep']], [(2, 2), (4, 4), (4, 2)])
        self.assertIn('Training optimization, batch-size, and precision sweep', md)
        self.assertNotIn('% res)', md)
        self.assertNotIn('no accum', md)
        self.assertNotIn('Ranked phase breakdown', md)


    def test_zero_private_cross_module_leaks_and_shadow_functions_removed(self) -> None:
        import ast

        profile_path = Path(__file__).resolve().parent / 'ettin_mdlm_profile.py'
        tree = ast.parse(profile_path.read_text())
        scripts_dir = Path(__file__).resolve().parent
        src_dir = scripts_dir.parent / 'src'
        project_modules = {p.stem for p in scripts_dir.glob('*.py')} | {p.stem for p in src_dir.glob('*.py')}

        def _root_name(node: ast.AST) -> str | None:
            cur = node
            while isinstance(cur, ast.Attribute):
                cur = cur.value
            return cur.id if isinstance(cur, ast.Name) else None

        from_leaks = [
            f'L{node.lineno}: from {node.module} import {alias.name}'
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split('.')[0] in project_modules
            for alias in node.names
            if alias.name.startswith('_')
        ]
        non_torch_private_attrs = [
            f'L{node.lineno}: {ast.unparse(node)}'
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr.startswith('_')
            and not node.attr.startswith('__')
            and _root_name(node.value) != 'torch'
        ]

        self.assertEqual(from_leaks, [], f'Private cross-module imports leaked: {from_leaks}')
        self.assertEqual(
            non_torch_private_attrs, [], f'Private cross-module attribute accesses leaked: {non_torch_private_attrs}',
        )

        removed_shadows = (
            'chunked_lm_head_ce_backward',
            '_dissect_chunked_head_ce',
            '_dissect_backbone_backward',
            '_dissect_train_microbatch',
            '_dissect_train_steps',
            '_dissect_val_phase',
            '_dissect_head_and_cfg',
            '_dissect_scatter_commit',
            '_dissect_decode_step_random',
            '_dissect_decode_step_confidence',
            '_run_decode_dissection_step',
            '_dissect_decode_passes',
        )
        for name in removed_shadows:
            self.assertFalse(hasattr(eprof, name), f'Deleted shadow function {name!r} still present')

    def test_objective_accumulate_step_numerical_gradient_and_bucket_parity_under_timer(self) -> None:
        import copy
        import torch
        import ettin_mdlm_objective as eobj
        from phase_timer import DevicePhaseTimer

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        batcher = edata.EttinFastBatcher(tok, edata.load_regmb_vocab(VOCAB_PATH))
        step_batch, _, _ = batcher.assemble(ds['train_x'][:4], ds['train_w'][:4])

        for ce_chunk_tokens in (0, 17):
            for timer_kind in ('recording', 'device'):
                torch.manual_seed(101 + ce_chunk_tokens)
                m_plain = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
                m_timed = copy.deepcopy(m_plain)
                obj = eobj.EttinMdlmObjective(
                    batcher, device=torch.device('cpu'), use_amp_bf16=False,
                    loss_weighting='weighted_ce', ce_chunk_tokens=ce_chunk_tokens,
                )
                acc_plain = eobj.LossAccumulator()
                acc_timed = eobj.LossAccumulator()
                timer = (
                    _RecordingPhaseTimer()
                    if timer_kind == 'recording'
                    else DevicePhaseTimer(torch.device('cpu'))
                )

                res_plain = obj.accumulate_step(
                    m_plain, step_batch, micro_batch=2,
                    generator=torch.Generator().manual_seed(77),
                    acc=acc_plain, backward=True, track_strata=True, timer=None,
                )
                res_timed = obj.accumulate_step(
                    m_timed, step_batch, micro_batch=2,
                    generator=torch.Generator().manual_seed(77),
                    acc=acc_timed, backward=True, track_strata=True, timer=timer,
                )
                self.assertEqual(res_plain.finite, res_timed.finite)
                self.assertEqual(res_plain.loss, res_timed.loss)
                self.assertEqual(res_plain.unweighted_ce, res_timed.unweighted_ce)
                self.assertEqual(res_plain.value_ce, res_timed.value_ce)
                self.assertEqual(res_plain.pad_ce, res_timed.pad_ce)
                self.assertEqual(res_plain.masked_count, res_timed.masked_count)
                self.assertEqual(res_plain.eligible_count, res_timed.eligible_count)
                self.assertEqual(res_plain.metrics, res_timed.metrics)
                self.assertEqual(acc_plain.finalize(), acc_timed.finalize())
                for (name, p_plain), (_, p_timed) in zip(
                    m_plain.named_parameters(), m_timed.named_parameters(), strict=True
                ):
                    assert p_plain.grad is not None and p_timed.grad is not None, f'missing grad on {name}'
                    self.assertTrue(
                        torch.equal(p_plain.grad, p_timed.grad),
                        f'grad drift with {timer_kind} timer on {name} (ce_chunk_tokens={ce_chunk_tokens})',
                    )
                for expected_span in (
                    'noise_and_mask_prep',
                    'h2d_transfer',
                    'modernbert_backbone_fwd',
                    'lm_head_and_ce_fwd',
                    'backward',
                    'loss_sync_and_stratum_bucketing',
                ):
                    self.assertGreater(
                        timer.counts.get(expected_span, 0), 0,
                        f'missing span {expected_span!r} for ce_chunk_tokens={ce_chunk_tokens}',
                    )

        # Zero-masked micro-batch (fixed_t=0.0) under chunked CE with timer attached stays finite with zero grads.
        m_zero = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        obj_zero = eobj.EttinMdlmObjective(
            batcher, device=torch.device('cpu'), use_amp_bf16=False, loss_weighting='weighted_ce', ce_chunk_tokens=8,
        )
        zero_timer = _RecordingPhaseTimer()
        res_zero = obj_zero.accumulate_step(
            m_zero, step_batch.slice(0, 2), micro_batch=2, backward=True, fixed_t=0.0, timer=zero_timer,
        )
        self.assertTrue(res_zero.finite)
        self.assertEqual(res_zero.loss, 0.0)
        self.assertEqual(res_zero.masked_count, 0)
        self.assertGreater(zero_timer.counts.get('lm_head_and_ce_fwd', 0), 0)
        self.assertGreater(zero_timer.counts.get('backward', 0), 0)
        for name, param in m_zero.named_parameters():
            assert param.grad is not None, f'expected zero grad on {name}'
            self.assertEqual(float(param.grad.abs().max().item()), 0.0)

    def test_opt_sweep_routes_chunked_and_baseline_variants_through_objective_accumulate_step(self) -> None:
        from unittest import mock
        import torch
        import ettin_mdlm_objective as eobj

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        batcher = edata.EttinFastBatcher(tok, edata.load_regmb_vocab(VOCAB_PATH))
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        cfg = eprof.ProfileConfig(
            scale='17m', init_mode='random', table_path='synthetic', out_dir='.', device='cpu',
            global_attn_every_n_layers=None, train_warmup_steps=1, train_timing_steps=1,
            ce_chunk_tokens=16, smoke=True,
        )

        seen_chunks: list[int] = []
        orig_accumulate = eobj.EttinMdlmObjective.accumulate_step

        def _spy_accumulate(self_obj, *args, **kwargs):
            seen_chunks.append(int(self_obj.ce_chunk_tokens))
            return orig_accumulate(self_obj, *args, **kwargs)

        with mock.patch.object(eobj.EttinMdlmObjective, 'accumulate_step', _spy_accumulate):
            row_full = eprof._benchmark_one_opt_variant(
                model, batcher, ds['train_x'], ds['train_w'], cfg,
                device=torch.device('cpu'), label='Baseline full LM-head cross-entropy',
                batch_size=2, weights_dtype='float32', use_amp_bf16=False,
                use_chunked_ce=False, use_compile=False, full_train_rows=4,
            )
            row_chunk = eprof._benchmark_one_opt_variant(
                model, batcher, ds['train_x'], ds['train_w'], cfg,
                device=torch.device('cpu'), label='Chunked LM-head cross-entropy',
                batch_size=2, weights_dtype='float32', use_amp_bf16=False,
                use_chunked_ce=True, use_compile=False, full_train_rows=4,
            )
        self.assertFalse(row_full['oom'])
        self.assertFalse(row_chunk['oom'])
        self.assertFalse(row_full['chunked_ce'])
        self.assertTrue(row_chunk['chunked_ce'])
        self.assertIn(0, seen_chunks)
        self.assertIn(16, seen_chunks)

    def test_train_timing_runs_outside_cuda_memory_snapshot(self) -> None:
        import contextlib
        from unittest import mock

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        snapshot_active = [False]
        timed_inside_snapshot: list[bool] = []
        orig_timed = eprof._timed_block

        @contextlib.contextmanager
        def _fake_snapshot(_dev, _path):
            snapshot_active[0] = True
            try:
                yield
            finally:
                snapshot_active[0] = False

        def _spy_timed(dev, fn):
            timed_inside_snapshot.append(snapshot_active[0])
            return orig_timed(dev, fn)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = eprof.ProfileConfig(
                scale='17m', init_mode='random', table_path='synthetic', out_dir=tmp, device='cpu',
                global_attn_every_n_layers=None, global_batch=4, micro_batch=2, auto_batch=False,
                train_warmup_steps=0, train_timing_steps=1, train_profile_steps=1, phases=('train',), smoke=True,
            )
            with (
                mock.patch.object(eprof, '_maybe_cuda_memory_snapshot', _fake_snapshot),
                mock.patch.object(eprof, '_timed_block', _spy_timed),
            ):
                eprof.run_profile(cfg, model=model, tokenizer=tok, dataset=ds)
        self.assertTrue(timed_inside_snapshot)
        self.assertFalse(any(timed_inside_snapshot))

    def test_sampler_max_steps_decode_parity_and_subset_projection(self) -> None:
        import torch
        import ettin_mdlm_sample as esample

        tok = FakeEttinTokenizer()
        batcher = edata.EttinFastBatcher(tok, edata.load_regmb_vocab(VOCAB_PATH))
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id).eval()

        cond = torch.from_numpy(batcher.blank_canvas_ids(0.53)).unsqueeze(0).expand(2, -1)
        uncond = torch.from_numpy(batcher.blank_canvas_ids(None)).unsqueeze(0).expand(2, -1)
        row_seeds = [101, 102]

        # 1. Bit-for-bit decode parity under _RecordingPhaseTimer for both confidence-order (CFG) and random-order.
        for order, use_uncond, guidance in (('confidence', True, 2.0), ('random', False, 1.0)):
            for steps, max_steps in ((4, None), (324, 3)):
                timer = _RecordingPhaseTimer()
                res_plain = esample.sample_ettin_mdlm(
                    model, cond, batcher.slot_indices, mask_id=batcher.mask_id,
                    canvas_uncond=(uncond if use_uncond else None), guidance=guidance,
                    temperature=1.0, steps=steps, max_steps=max_steps, row_seeds=row_seeds,
                    decoding_order=order, timer=None,
                )
                res_timed = esample.sample_ettin_mdlm(
                    model, cond, batcher.slot_indices, mask_id=batcher.mask_id,
                    canvas_uncond=(uncond if use_uncond else None), guidance=guidance,
                    temperature=1.0, steps=steps, max_steps=max_steps, row_seeds=row_seeds,
                    decoding_order=order, timer=timer,
                )
                expected_steps = steps if max_steps is None else max_steps
                self.assertEqual(res_plain.steps_run, expected_steps)
                self.assertEqual(res_timed.steps_run, expected_steps)
                self.assertTrue(torch.equal(res_plain.ids, res_timed.ids), f'ids mismatch ({order}, {steps}, {max_steps})')
                self.assertTrue(torch.equal(res_plain.commit_rank, res_timed.commit_rank))
                self.assertTrue(torch.equal(res_plain.commit_step, res_timed.commit_step))
                for bucket in (
                    'decode_backbone_fwd',
                    'decode_lm_head_and_cfg',
                    'decode_vectorized_sampling',
                    'decode_topk_scatter',
                ):
                    self.assertEqual(
                        timer.counts.get(bucket, 0), expected_steps,
                        f'expected exactly 1 span per step for {bucket!r} (order={order})',
                    )

        # 2. Prefix exactness: max_steps=2 on 324-pass schedule matches the first 2 commits of max_steps=4.
        prefix2 = esample.sample_ettin_mdlm(
            model, cond, batcher.slot_indices, mask_id=batcher.mask_id,
            canvas_uncond=uncond, guidance=2.0, steps=324, max_steps=2,
            row_seeds=row_seeds, decoding_order='confidence',
        )
        prefix4 = esample.sample_ettin_mdlm(
            model, cond, batcher.slot_indices, mask_id=batcher.mask_id,
            canvas_uncond=uncond, guidance=2.0, steps=324, max_steps=4,
            row_seeds=row_seeds, decoding_order='confidence',
        )
        committed_in_2 = prefix2.commit_step >= 0
        self.assertTrue(torch.equal(committed_in_2.sum(dim=1), torch.tensor([2, 2])))
        self.assertTrue(torch.equal(prefix2.commit_rank[committed_in_2], prefix4.commit_rank[committed_in_2]))
        slot_idx = torch.as_tensor(batcher.slot_indices, dtype=torch.long)
        self.assertTrue(
            torch.equal(prefix2.ids.index_select(1, slot_idx)[committed_in_2], prefix4.ids.index_select(1, slot_idx)[committed_in_2])
        )

        # 3. max_steps=0 no-op and negative max_steps validation.
        zero_res = esample.sample_ettin_mdlm(
            model, cond, batcher.slot_indices, mask_id=batcher.mask_id, steps=324, max_steps=0, row_seeds=row_seeds,
        )
        self.assertEqual(zero_res.steps_run, 0)
        self.assertTrue(torch.equal(zero_res.ids, cond))
        with self.assertRaises(ValueError):
            esample.sample_ettin_mdlm(
                model, cond, batcher.slot_indices, mask_id=batcher.mask_id, steps=324, max_steps=-1,
            )

        # 4. Subset-then-scale decode projection scales per-step buckets to 324 passes, unmasks all slots before judging,
        # and leaves decode_d2h_and_showdown_judge unscaled.
        seen_pastes: list[str] = []

        def _record_validate(paste: str) -> str | None:
            seen_pastes.append(paste)
            return None

        fixed_timer = _RecordingPhaseTimer(
            initial_keys=eprof._DECODE_COMPONENT_KEYS,
            durations_ms={
                'decode_backbone_fwd': 5.0,
                'decode_lm_head_and_cfg': 2.0,
                'decode_vectorized_sampling': 1.0,
                'decode_topk_scatter': 1.0,
                'decode_d2h_and_showdown_judge': 12.0,
            },
        )
        comp = eprof._measure_decode_component_breakdown(
            model, batcher, _record_validate, device=torch.device('cpu'), use_amp_bf16=False,
            ask=None, guidance=1.0, batch_size=2, steps=324, max_steps=4, seed=0,
            full_steps=324, decoding_order='random', timer=fixed_timer,
        )
        self.assertEqual(comp['steps'], 4)
        self.assertEqual(comp['scaled_to_steps'], 324)
        self.assertEqual(comp['decoding_order'], 'random')
        self.assertEqual(fixed_timer.counts['decode_backbone_fwd'], 4)
        self.assertAlmostEqual(comp['judge_ms_per_team'], 6.0, places=3)
        self.assertAlmostEqual(comp['components']['decode_d2h_and_showdown_judge']['ms'], 12.0, places=3)
        self.assertAlmostEqual(comp['components']['decode_backbone_fwd']['ms'], 5.0 * 4 * (324.0 / 4.0), places=3)
        self.assertAlmostEqual(sum(v['share_pct'] for v in comp['components'].values()), 100.0, delta=0.2)
        for paste in seen_pastes:
            self.assertNotIn('[MASK]', paste)

    def test_sync_op_filter_excludes_casts_and_dedupes_nested_calls(self) -> None:
        self.assertFalse(eprof._is_sync_op('aten::to'))
        self.assertFalse(eprof._is_sync_op('aten::_to_copy'))
        self.assertFalse(eprof._is_sync_op('aten::copy_'))
        self.assertTrue(eprof._is_sync_op('aten::item'))
        self.assertTrue(eprof._is_sync_op('cudaStreamSynchronize'))

        # 5 aten::item + 3 direct bool(tensor) calls => 8 aten::_local_scalar_dense total; + 2 nonzero = 10.
        cpu_rows = [
            {'name': 'aten::item', 'count': 5},
            {'name': 'aten::_local_scalar_dense', 'count': 8},
            {'name': 'aten::nonzero', 'count': 2},
        ]
        self.assertEqual(eprof._count_sync_calls(cpu_rows), 10)

        cuda_rows = [*cpu_rows, {'name': 'cudaStreamSynchronize', 'count': 6}]
        self.assertEqual(eprof._count_sync_calls(cuda_rows), 6)

    def test_sweep_records_oom_and_non_oom_error_without_losing_phases(self) -> None:
        from unittest import mock
        import torch

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)

        calls = [0]

        def _flaky_accumulate(*_args, **_kwargs):
            calls[0] += 1
            if calls[0] == 1:
                raise torch.OutOfMemoryError('CUDA out of memory')
            raise RuntimeError('inductor backend failure')

        with tempfile.TemporaryDirectory() as tmp:
            cfg = eprof.ProfileConfig(
                scale='17m', init_mode='random', table_path='synthetic', out_dir=tmp, device='cpu',
                global_attn_every_n_layers=None, global_batch=4, micro_batch=2, auto_batch=False,
                train_warmup_steps=1, train_timing_steps=1, phases=('probe',), constraint_probe_teams=2,
                train_batch_sweep=((2, 2), (4, 4)), smoke=True,
            )
            with mock.patch.object(eprof.eobj.EttinMdlmObjective, 'accumulate_step', side_effect=_flaky_accumulate):
                receipt = eprof.run_profile(cfg, model=model, tokenizer=tok, dataset=ds)
            disk = json.loads((Path(tmp) / 'profile_receipt.json').read_text())
            md = (Path(tmp) / 'profile_summary.md').read_text()

        self.assertIn('probe', disk['phases'])
        self.assertEqual(len(receipt['train_sweep']), 2)
        self.assertTrue(receipt['train_sweep'][0]['oom'])
        self.assertFalse(receipt['train_sweep'][1]['oom'])
        self.assertIn('RuntimeError: inductor backend failure', receipt['train_sweep'][1]['error'])
        self.assertIn('OOM', md)
        self.assertIn('Error', md)

    def test_format_profile_markdown_uses_standard_ml_terminology(self) -> None:
        fake_receipt = {
            'scale': '17m', 'device': 'cuda', 'device_name': 'NVIDIA L4', 'amp_bf16': True,
            'torch_version': '2.7.1', 'global_attn_every_n_layers': 1, 'n_train': 214_055, 'n_val': 3_344,
            'batches': {'global_batch': 128, 'micro_batch': 64, 'val_batch': 128, 'legality_batch': 64},
            'config': {'val_strata_t': (0.1,) * 8, 'legality_teams': 64, 'legality_steps': 324},
            'summary': {
                'projected_total_epoch_seconds': 900.0, 'projected_total_epoch_minutes': 15.0,
                'phases_ranked': [{
                    'phase': 'train', 'full_epoch_seconds': 900.0, 'epoch_share_pct': 100.0,
                    'measured_wall_seconds': 5.0, 'is_full_epoch_measured': False,
                    'gpu_kernel_busy_pct': 92.0, 'host_device_sync_pct': 2.0,
                    'peak_alloc_mib': 8000.0, 'peak_reserved_pct': 54.0,
                }],
                'components_ranked': [],
            },
            'train_sweep': [{
                'label': 'Chunked LM-head cross-entropy (2,048-token chunks, eager, BF16 mixed precision)',
                'global_batch': 256, 'micro_batch': 256, 'oom': False, 'full_epoch_steps': 837,
                'ms_per_step': 900.0, 'teams_per_sec': 284.4, 'projected_epoch_seconds': 753.3,
                'peak_alloc_mib': 9000.0, 'peak_reserved_pct': 54.1,
            }],
        }
        md = eprof.format_profile_markdown(fake_receipt)
        self.assertIn('reserved GPU memory', md)
        self.assertNotIn('% res)', md)
        self.assertNotIn('no accum', md)
        self.assertNotIn('#1 Chunked CE', md)

    def test_cli_validation_rejects_invalid_phases_and_batches(self) -> None:
        import argparse

        with self.assertRaises(argparse.ArgumentTypeError):
            eprof._parse_phases('train,bogus_phase')
        with self.assertRaises(argparse.ArgumentTypeError):
            eprof._parse_batch_sweep('64:128')
        with self.assertRaises(argparse.ArgumentTypeError):
            eprof._parse_batch_sweep('128:96')
        bad_args = eprof.build_arg_parser().parse_args(['--global-batch', '0'])
        with self.assertRaises(ValueError):
            eprof.config_from_args(bad_args)

    def test_resume_reconciles_finalized_checkpoint_and_epoch_timings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res_json = Path(tmp) / 'run.json'
            res_json.write_text(json.dumps({
                'curves': [{'epoch': 1, 'step': 10, 'checkpoint_seconds': 1.25, 'epoch_seconds': 20.5}],
            }))
            resumed_curves = [{'epoch': 1, 'step': 10, 'checkpoint_seconds': 0.40, 'epoch_seconds': 19.65}]
            etrain._reconcile_resumed_curve_timings(resumed_curves, res_json)
        self.assertEqual(resumed_curves[0]['checkpoint_seconds'], 1.25)
        self.assertEqual(resumed_curves[0]['epoch_seconds'], 20.5)

    def test_train_phase_restores_initial_weights_before_val(self) -> None:
        import copy
        import torch

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        initial_weights = copy.deepcopy(model.state_dict())

        with tempfile.TemporaryDirectory() as tmp:
            cfg = eprof.ProfileConfig(
                scale='17m', init_mode='random', table_path='synthetic', out_dir=tmp, device='cpu',
                global_attn_every_n_layers=None, global_batch=4, micro_batch=2, val_batch=2, auto_batch=False,
                train_warmup_steps=1, train_timing_steps=1, train_profile_steps=1,
                val_rows=2, val_profile_rows=2, val_profile_strata=1, val_strata_t=(0.25, 0.75),
                phases=('train', 'val'), smoke=True,
            )
            eprof.run_profile(cfg, model=model, tokenizer=tok, dataset=ds)

        for key, ref in initial_weights.items():
            self.assertTrue(torch.equal(model.state_dict()[key], ref), f'weight {key} was not restored after train')

    def test_standalone_checkpoint_phase_populates_optimizer_state(self) -> None:
        tok = FakeEttinTokenizer()
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        opt = etrain.build_optimizer(model, lr=1e-4, weight_decay=0.01, beta2=0.98)
        self.assertEqual(len(opt.state), 0)
        cfg = eprof.ProfileConfig(scale='17m', init_mode='random', out_dir='.', device='cpu')
        _, populated_opt = eprof._ensure_populated_optimizer(model, opt, cfg)
        self.assertGreater(len(populated_opt.state), 0)
        self.assertEqual(len(opt.state), 0)

    def test_val_timing_seam_parity_and_subset_stratum_scaling(self) -> None:
        import torch
        import ettin_mdlm_objective as eobj

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=4)
        batcher = edata.EttinFastBatcher(tok, edata.load_regmb_vocab(VOCAB_PATH))
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id).eval()

        # 1. Exact validation parity under _RecordingPhaseTimer for both cached & uncached, chunked & unchunked.
        for use_cache in (True, False):
            for ce_chunk_tokens in (0, 17):
                obj = eobj.EttinMdlmObjective(
                    batcher, device=torch.device('cpu'), use_amp_bf16=False, ce_chunk_tokens=ce_chunk_tokens,
                )
                timer = _RecordingPhaseTimer()
                val_plain = obj.evaluate_val(
                    model, ds['val_x'], ds['val_w'], batch_size=2, strata_t=(0.25, 0.75),
                    shuffle_slots=False, use_cache=use_cache, timer=None,
                )
                val_timed = obj.evaluate_val(
                    model, ds['val_x'], ds['val_w'], batch_size=2, strata_t=(0.25, 0.75),
                    shuffle_slots=False, use_cache=use_cache, timer=timer,
                )
                self.assertEqual(val_plain, val_timed)
                self.assertGreater(timer.counts.get('val_h2d_transfer', 0), 0)
                self.assertGreater(timer.counts.get('val_model_fwd_and_ce', 0), 0)
                if use_cache:
                    self.assertEqual(timer.counts.get('val_cache_lookup', 0), 1)
                self.assertNotIn('lm_head_and_ce_fwd', timer.counts)

        # 2. Subset-then-scale validation projection scales H2D + forward/CE by 8x while leaving cache lookup unscaled.
        obj = eobj.EttinMdlmObjective(batcher, device=torch.device('cpu'), use_amp_bf16=False)
        fixed_timer = _RecordingPhaseTimer(
            initial_keys=eprof._VAL_COMPONENT_KEYS,
            durations_ms={'val_cache_lookup': 10.0, 'val_h2d_transfer': 2.0, 'val_model_fwd_and_ce': 8.0},
        )
        comp = eprof._measure_val_component_breakdown(
            model, obj, ds['val_x'], ds['val_w'], batch_size=2,
            strata_t=(0.25,), val_slots=False, val_moves=False, full_strata=8,
            timer=fixed_timer,
        )
        self.assertEqual(comp['strata'], 1)
        self.assertEqual(comp['scaled_to_strata'], 8)
        self.assertAlmostEqual(comp['components']['val_cache_lookup']['ms'], 10.0, places=3)
        self.assertAlmostEqual(comp['components']['val_h2d_transfer']['ms'], 2.0 * 2 * 8.0, places=3)
        self.assertAlmostEqual(comp['components']['val_model_fwd_and_ce']['ms'], 8.0 * 2 * 8.0, places=3)
        self.assertAlmostEqual(sum(v['share_pct'] for v in comp['components'].values()), 100.0, delta=0.2)

    def test_timer_none_zero_overhead_sync_safety_and_public_helpers(self) -> None:
        import torch
        import cuda_vram_autotune as vram_tune
        import ettin_mdlm_objective as eobj
        import ettin_mdlm_sample as esample

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        batcher = edata.EttinFastBatcher(tok, edata.load_regmb_vocab(VOCAB_PATH))
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        obj = eobj.EttinMdlmObjective(batcher, device=torch.device('cpu'), use_amp_bf16=False, ce_chunk_tokens=16)
        step_batch, _, _ = batcher.assemble(ds['train_x'][:4], ds['train_w'][:4])
        cond = torch.from_numpy(batcher.blank_canvas_ids(None)).unsqueeze(0).expand(2, -1)
        obj.prepare_val_cache(ds['val_x'], ds['val_w'], strata_t=(0.25,))

        sync_ops = ('aten::item', 'aten::_local_scalar_dense', 'aten::nonzero')

        def _sync_op_counts(prof: torch.profiler.profile) -> dict[str, int]:
            return {str(ev.key): int(ev.count) for ev in prof.key_averages() if str(ev.key) in sync_ops}

        cpu = torch.profiler.ProfilerActivity.CPU
        with torch.profiler.profile(activities=[cpu]) as prof_train:
            res = obj.accumulate_step(
                model, step_batch, micro_batch=2, generator=torch.Generator().manual_seed(5),
                backward=True, track_strata=True, materialize_metrics=False, timer=None,
            )
        self.assertTrue(res.finite)
        with torch.profiler.profile(activities=[cpu]) as prof_val:
            _ = obj.evaluate_val(model, ds['val_x'], ds['val_w'], batch_size=2, strata_t=(0.25,), timer=None)

        # Counts measured with this exact setup. Training and validation match the pre-refactor code (d953e537):
        # one host read per optimizer step, none in validation. Decoding makes none; before #649 the step
        # schedule's float32 arithmetic made one CPU `.item()` per planned pass.
        self.assertEqual(
            _sync_op_counts(prof_train),
            {'aten::item': 1, 'aten::_local_scalar_dense': 1, 'aten::nonzero': 2},
        )
        self.assertEqual(_sync_op_counts(prof_val), {})
        for steps in (2, 4):
            for order in ('random', 'confidence'):
                for timer in (None, _RecordingPhaseTimer()):
                    with torch.profiler.profile(activities=[cpu]) as prof_sample:
                        _ = esample.sample_ettin_mdlm(
                            model, cond, batcher.slot_indices, mask_id=batcher.mask_id,
                            steps=steps, row_seeds=[1, 2], decoding_order=order, timer=timer,
                        )
                    self.assertEqual(
                        _sync_op_counts(prof_sample),
                        {},
                        f'steps={steps} order={order} timer={type(timer).__name__}',
                    )

        # Public utility helpers promoted out of private module internals.
        sliced_x, sliced_w = etrain.tile_rows(ds['train_x'], ds['train_w'], 2)
        self.assertEqual((len(sliced_x), len(sliced_w)), (2, 2))
        tiled_x, tiled_w = etrain.tile_rows(ds['train_x'][:2], ds['train_w'][:2], 5)
        self.assertEqual((len(tiled_x), len(tiled_w)), (5, 5))
        self.assertTrue(np.array_equal(tiled_x[0], tiled_x[2]))
        self.assertTrue(vram_tune.is_cuda_oom(torch.OutOfMemoryError('CUDA out of memory')))
        self.assertTrue(vram_tune.is_cuda_oom(RuntimeError('CUDA out of memory while allocating')))
        self.assertFalse(vram_tune.is_cuda_oom(RuntimeError('unrelated inductor failure')))

    def test_cuda_device_phase_timer_parity_for_objective_val_and_sampler(self) -> None:
        import copy
        import torch
        import ettin_mdlm_objective as eobj
        import ettin_mdlm_sample as esample
        from phase_timer import DevicePhaseTimer

        if not torch.cuda.is_available():
            self.skipTest('requires CUDA')

        dev = torch.device('cuda')
        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        batcher = edata.EttinFastBatcher(tok, edata.load_regmb_vocab(VOCAB_PATH))
        step_batch, _, _ = batcher.assemble(ds['train_x'][:4], ds['train_w'][:4])

        torch.manual_seed(2026)
        m_plain = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id).to(dev)
        m_timed = copy.deepcopy(m_plain)
        obj = eobj.EttinMdlmObjective(batcher, device=dev, use_amp_bf16=False, ce_chunk_tokens=16)

        train_timer = DevicePhaseTimer(dev)
        r_plain = obj.accumulate_step(
            m_plain, step_batch, micro_batch=2, generator=torch.Generator(device=dev).manual_seed(7),
            backward=True, track_strata=True, timer=None,
        )
        r_timed = obj.accumulate_step(
            m_timed, step_batch, micro_batch=2, generator=torch.Generator(device=dev).manual_seed(7),
            backward=True, track_strata=True, timer=train_timer,
        )
        self.assertEqual(r_plain.loss, r_timed.loss)
        for (_, p1), (_, p2) in zip(m_plain.named_parameters(), m_timed.named_parameters(), strict=True):
            assert p1.grad is not None and p2.grad is not None
            self.assertTrue(torch.equal(p1.grad, p2.grad))
        self.assertGreater(train_timer.totals_ms['modernbert_backbone_fwd'], 0.0)

        val_timer = DevicePhaseTimer(dev)
        v_plain = obj.evaluate_val(m_plain, ds['val_x'], ds['val_w'], batch_size=2, strata_t=(0.25,), timer=None)
        v_timed = obj.evaluate_val(m_plain, ds['val_x'], ds['val_w'], batch_size=2, strata_t=(0.25,), timer=val_timer)
        self.assertEqual(v_plain, v_timed)
        self.assertGreater(val_timer.totals_ms['val_model_fwd_and_ce'], 0.0)

        cond = torch.from_numpy(batcher.blank_canvas_ids(0.53)).to(dev).unsqueeze(0).expand(2, -1)
        uncond = torch.from_numpy(batcher.blank_canvas_ids(None)).to(dev).unsqueeze(0).expand(2, -1)
        for order, use_u, g in (('confidence', True, 2.0), ('random', False, 1.0)):
            dec_timer = DevicePhaseTimer(dev)
            s_plain = esample.sample_ettin_mdlm(
                m_plain.eval(), cond, batcher.slot_indices, mask_id=batcher.mask_id,
                canvas_uncond=(uncond if use_u else None), guidance=g, steps=324, max_steps=2,
                row_seeds=[11, 12], decoding_order=order, timer=None,
            )
            s_timed = esample.sample_ettin_mdlm(
                m_plain.eval(), cond, batcher.slot_indices, mask_id=batcher.mask_id,
                canvas_uncond=(uncond if use_u else None), guidance=g, steps=324, max_steps=2,
                row_seeds=[11, 12], decoding_order=order, timer=dec_timer,
            )
            self.assertTrue(torch.equal(s_plain.ids, s_timed.ids))
            self.assertEqual(dec_timer.counts['decode_topk_scatter'], 2)

    def test_format_markdown_sanitizes_multiline_errors_and_init_mode(self) -> None:
        fake_receipt = {
            'scale': '17m', 'init_mode': 'random', 'device': 'cuda', 'device_name': 'NVIDIA L4', 'amp_bf16': True,
            'torch_version': '2.7.1', 'global_attn_every_n_layers': 1, 'n_train': 8, 'n_val': 4,
            'batches': {'global_batch': 4, 'micro_batch': 4, 'val_batch': 2, 'legality_batch': 2},
            'summary': {'projected_total_epoch_seconds': 0.0, 'projected_total_epoch_minutes': 0.0,
                        'phases_ranked': [], 'components_ranked': []},
            'train_sweep': [{
                'label': 'Compiled variant', 'global_batch': 64, 'micro_batch': 64,
                'oom': False, 'error': 'InductorError: bad | pipe\nline2 `backtick`',
            }],
        }
        md = eprof.format_profile_markdown(fake_receipt)
        self.assertIn('# Random-init Ettin 17M', md)
        error_lines = [ln for ln in md.splitlines() if 'Compiled variant' in ln]
        self.assertEqual(len(error_lines), 1)
        self.assertNotIn('`backtick`', error_lines[0])
        self.assertEqual(error_lines[0].count('|'), 8)

    def test_modal_stream_periodic_commit_fires_while_subprocess_is_silent(self) -> None:
        commits = [0]
        with tempfile.TemporaryDirectory() as tmp:
            rc = eprof_modal._stream(
                [sys.executable, '-c', 'import time; time.sleep(0.15)'],
                Path(tmp) / 'silent.log',
                {},
                lambda: commits.__setitem__(0, commits[0] + 1),
                commit_interval=0.04,
                cwd=tmp,
            )
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(commits[0], 2)

    def test_foreach_ema_prefetch_determinism_and_accelerator_metadata_parity(self) -> None:
        import copy
        import torch
        import checkpoints as ckpt_io
        import ettin_mdlm_checkpoint as eckpt

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=12, n_val=2)

        # 1. Vectorized _foreach_lerp_ EMA matches per-parameter loop & preserves tied weights.
        m_live = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        eckpt.enforce_model_invariants(m_live)
        ema_vec = copy.deepcopy(m_live)
        ema_ref = copy.deepcopy(m_live)
        with torch.no_grad():
            for p in m_live.parameters():
                p.add_(torch.randn(p.shape, generator=torch.Generator().manual_seed(5), dtype=p.dtype).to(p.device) * 0.1)
        for step in (1, 2, 10):
            etrain.update_ema(ema_vec, m_live, step=step, decay=0.999)
            d = min(0.999, (1.0 + float(step)) / (10.0 + float(step)))
            with torch.no_grad():
                for ep, p in zip(ema_ref.parameters(), m_live.parameters(), strict=True):
                    ep.data.mul_(d).add_(p.data, alpha=1.0 - d)
        self.assertEqual(
            ema_vec.model.embeddings.tok_embeddings.weight.data_ptr(),
            ema_vec.decoder.weight.data_ptr(),
        )
        for (n, pv), (_, pr) in zip(ema_vec.named_parameters(), ema_ref.named_parameters(), strict=True):
            self.assertTrue(torch.allclose(pv, pr, atol=1e-6, rtol=1e-6), f'EMA mismatch on {n}')

        # 2. Training with prefetch_batches=2 vs prefetch_batches=0 produces identical losses, strata, weights, EMA & resume.
        base_model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        eckpt.enforce_model_invariants(base_model)
        with tempfile.TemporaryDirectory() as tmp:
            recs = {}
            models = {}
            for pf in (0, 2):
                m_run = copy.deepcopy(base_model)
                cfg = etrain.TrainConfig(
                    scale='17m', init_mode='random', table_path='in_memory',
                    out_dir=str(Path(tmp) / f'pf_{pf}'), run_name=f'pf_{pf}',
                    epochs=1, global_batch=4, micro_batch=2, val_batch=2,
                    peak_lr=3e-4, min_lr=3e-5, warmup_steps=1, patience=0, seed=11,
                    device='cpu', legality_teams=2, unguided_legality_teams=2,
                    legality_steps=2, legality_batch=2, val_strata_t=(0.25, 0.75),
                    matched_epochs=(1,), constraint_probe_teams=0,
                    shuffle_slots=True, shuffle_moves=True, val_shuffle_slots=True,
                    prefetch_batches=pf,
                )
                recs[pf] = etrain.train_ettin_mdlm(
                    cfg, model=m_run, tokenizer=tok, dataset=ds, validate_fn=lambda _p: None,
                )
                models[pf] = m_run

            ep_sync = recs[0]['curves'][1]
            ep_pref = recs[2]['curves'][1]
            self.assertAlmostEqual(ep_sync['train_loss'], ep_pref['train_loss'], places=6)
            self.assertAlmostEqual(ep_sync['train_value_ce'], ep_pref['train_value_ce'], places=6)
            self.assertAlmostEqual(ep_sync['train_pad_ce'], ep_pref['train_pad_ce'], places=6)
            self.assertAlmostEqual(ep_sync['grad_norm'], ep_pref['grad_norm'], places=6)
            self.assertEqual(ep_sync['train_by_stratum'], ep_pref['train_by_stratum'])
            for (n, p0), (_, p2) in zip(models[0].named_parameters(), models[2].named_parameters(), strict=True):
                self.assertTrue(torch.equal(p0, p2), f'weight mismatch on {n}')
            ck0 = ckpt_io.load_checkpoint(Path(tmp) / 'pf_0/pf_0_final.pt', trusted_objects=True, map_location='cpu')
            ck2 = ckpt_io.load_checkpoint(Path(tmp) / 'pf_2/pf_2_final.pt', trusted_objects=True, map_location='cpu')
            for k in ck0['model_state_dict']:
                self.assertTrue(torch.equal(ck0['model_state_dict'][k], ck2['model_state_dict'][k]), f'EMA ckpt mismatch on {k}')

            # 3. Accelerator metadata is recorded cleanly in run JSON.
            acc_meta = recs[2].get('accelerator')
            self.assertIsInstance(acc_meta, dict)
            for key in (
                'device', 'amp_bf16', 'tf32_matmul', 'tf32_cudnn',
                'fused_adamw', 'foreach_ema', 'pinned_memory', 'non_blocking_h2d',
                'batch_prefetch', 'prefetch_batches', 'device_loss_accum',
            ):
                self.assertIn(key, acc_meta)
            self.assertTrue(acc_meta['device_loss_accum'])
            self.assertTrue(acc_meta['foreach_ema'])
            self.assertTrue(acc_meta['batch_prefetch'])
            self.assertEqual(acc_meta['prefetch_batches'], 2)
            self.assertFalse(recs[0]['accelerator']['batch_prefetch'])

    def test_step_batch_prefetcher_error_propagation_early_exit_and_profiler_decoding_order(self) -> None:
        import torch

        # 1. Worker exception propagates cleanly to consumer and thread terminates.
        def _boom(idx: int) -> Any:
            if idx == 1:
                raise ValueError('synthetic worker failure')
            return idx

        pf_err = etrain.StepBatchPrefetcher(4, _boom, device=torch.device('cpu'), prefetch_batches=2)
        with self.assertRaisesRegex(ValueError, 'synthetic worker failure'):
            with pf_err as it:
                list(it)
        self.assertIsNone(pf_err._thread)

        # 2. Consumer exception / early break mid-loop cleanly stops and joins worker thread.
        produced: list[int] = []

        def _slow_make(idx: int) -> int:
            produced.append(idx)
            return idx

        pf_abort = etrain.StepBatchPrefetcher(10, _slow_make, device=torch.device('cpu'), prefetch_batches=2)
        with self.assertRaisesRegex(RuntimeError, 'consumer stop'):
            with pf_abort as it:
                for item in it:
                    if item == 1:
                        raise RuntimeError('consumer stop')
        self.assertIsNone(pf_abort._thread)

        # 3. Profiler uses production decoding orders (confidence for guided, random for unguided).
        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        args = eprof.build_arg_parser().parse_args([
            '--smoke', '--device', 'cpu', '--phases', 'guided_legality,unguided_legality',
            '--legality-teams', '2', '--legality-steps', '2', '--profile-decode-steps', '2',
        ])
        with tempfile.TemporaryDirectory() as tmp:
            cfg = eprof.config_from_args(args).model_copy(update={'out_dir': tmp, 'global_attn_every_n_layers': None})
            receipt = eprof.run_profile(cfg, model=model, tokenizer=tok, dataset=ds, validate_fn=lambda _p: None)
        self.assertEqual(receipt['phases']['guided_legality']['decoding_order'], 'confidence')
        self.assertEqual(receipt['phases']['unguided_legality']['decoding_order'], 'random')
        self.assertEqual(receipt['phases']['unguided_legality']['component_breakdown']['decoding_order'], 'random')


class WeightsModeSweepTest(unittest.TestCase):
    """`#629`: the weights-mode sweep times every weights mode with an optimizer split and a copy-op table."""

    def _cfg(self, out_dir: str, **overrides: Any) -> eprof.ProfileConfig:
        base = eprof.ProfileConfig(
            scale='17m', init_mode='random', table_path='synthetic', out_dir=out_dir, device='cpu',
            global_attn_every_n_layers=None, train_warmup_steps=1, train_timing_steps=1, train_profile_steps=1,
            ce_chunk_tokens=16, phases=(), auto_batch=False, smoke=True, top_n=5,
        )
        return base.model_copy(update=overrides)

    def _capture_variant_steps(self) -> tuple[list[dict[str, Any]], Any]:
        """Patch `_make_variant_step` to record the model, precision, EMA and objective each arm trains with."""
        from unittest import mock

        captured: list[dict[str, Any]] = []
        original = eprof._make_variant_step

        def _spy(model, precision, ema_model, objective, *args, **kwargs):
            captured.append({'model': model, 'precision': precision, 'ema': ema_model, 'objective': objective})
            return original(model, precision, ema_model, objective, *args, **kwargs)

        return captured, mock.patch.object(eprof, '_make_variant_step', _spy)

    def test_sweep_yields_one_row_per_arm_with_expected_fields(self) -> None:
        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=8, n_val=2)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg(tmp, weights_mode_sweep=True, weights_mode_batch=4, weights_mode_reference_batch=2)
            receipt = eprof.run_profile(cfg, model=model, tokenizer=tok, dataset=ds)
            disk = json.loads((Path(tmp) / 'profile_receipt.json').read_text())
            md = (Path(tmp) / 'profile_summary.md').read_text()
            traces = sorted(p.name for p in (Path(tmp) / 'traces').glob('weights_mode_*_trace.json'))

        rows = receipt['weights_mode_sweep']
        self.assertEqual(receipt['train_sweep'], [])
        self.assertEqual(len(disk['weights_mode_sweep']), 10)
        order = list(eprof.WEIGHTS_MODE_SWEEP_ORDER)
        self.assertEqual(order, ['fp32', eprof.UNSAFE_BF16_REFERENCE_MODE, 'bf16_master', 'bf16_sr', 'fp32'])
        self.assertEqual([r['weights_mode'] for r in rows], order * 2)
        self.assertEqual([r['global_batch'] for r in rows], [4] * 5 + [2] * 5)
        self.assertEqual([r['chunked_ce'] for r in rows], [True] * 5 + [False] * 5)
        self.assertEqual([r['repeat'] for r in rows], [False, False, False, False, True] * 2)
        self.assertEqual(len(traces), 10)
        for row in rows:
            self.assertFalse(row['oom'], row.get('error'))
            self.assertNotIn('error', row)
            for key in ('ms_per_step', 'projected_epoch_seconds', 'teams_per_sec', 'speedup_vs_first_baseline',
                        'optimizer_ms_per_step', 'synchronized_split_ms_per_step', 'copy_ops', 'torch_profiler'):
                self.assertIn(key, row)
            self.assertGreater(row['optimizer_ms_per_step'], 0.0)
            self.assertEqual(set(row['synchronized_split_ms_per_step']), {'batch_assembly', 'forward_backward', 'optimizer'})
            copy_ops = row['copy_ops']
            self.assertGreater(copy_ops['aten_copy_calls_per_step'], 0.0)
            self.assertIsNone(copy_ops['aten_copy_cuda_ms_per_step'])  # CPU: no CUDA time
            self.assertIn('bfloat16_copy_kernel_calls_per_step', copy_ops)
            self.assertTrue(all(eprof._is_copy_op(r['name']) for r in row['torch_profiler']['watched_ops']))
        self.assertEqual(rows[0]['speedup_vs_first_baseline'], 1.0)
        self.assertEqual(rows[5]['speedup_vs_first_baseline'], 1.0)
        self.assertEqual(rows[0]['label'], 'float32 weights (baseline)')  # CPU runs the baseline without autocast
        self.assertEqual(rows[4]['label'], 'float32 weights (baseline, repeated last)')
        self.assertIn('## Weight precision sweep (`#629`)', md)
        self.assertIn('| Arm | Batch size, model setup | ms per step |', md)
        self.assertIn('`aten::copy_` calls per step', md)
        for label in ('bf16 weights + float32 master weights', 'bf16 weights + stochastic rounding',
                      'bf16 weights, bf16 AdamW state, round to nearest (unsafe reference)'):
            self.assertEqual(md.count(f'| {label} |'), 2)
        self.assertIn('eager model (torch.compile skipped) + chunked LM-head cross-entropy', md)
        self.assertNotIn('micro-batch', md)

    def test_bf16_arms_keep_float32_ema_and_bf16_params_without_autocast(self) -> None:
        import torch

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        batcher = edata.EttinFastBatcher(tok, edata.load_regmb_vocab(VOCAB_PATH))
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        captured, patch = self._capture_variant_steps()
        modes = ('fp32', eprof.UNSAFE_BF16_REFERENCE_MODE, 'bf16_master', 'bf16_sr')
        with tempfile.TemporaryDirectory() as tmp, patch:
            cfg = self._cfg(tmp)
            rows = [
                eprof._benchmark_one_weights_mode_arm(
                    model, batcher, ds['train_x'], ds['train_w'], cfg, device=torch.device('cpu'),
                    weights_mode=mode, batch_size=2, production_stack=False, baseline_amp=True,
                    repeat=False, out_dir=Path(tmp), full_train_rows=4,
                )
                for mode in modes
            ]
        self.assertTrue(all(not r['oom'] and 'error' not in r for r in rows), rows)
        by_mode = dict(zip(modes, captured, strict=True))
        for mode in ('bf16_master', 'bf16_sr'):
            seen = by_mode[mode]
            self.assertEqual(seen['precision'].mode, mode)
            self.assertFalse(seen['objective'].use_amp_bf16)
            self.assertTrue(all(p.dtype == torch.bfloat16 for p in seen['model'].parameters()))
            self.assertTrue(all(p.dtype == torch.float32 for p in seen['ema'].parameters()))
        unsafe = by_mode[eprof.UNSAFE_BF16_REFERENCE_MODE]
        self.assertFalse(unsafe['objective'].use_amp_bf16)
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in unsafe['ema'].parameters()))
        moments = [s['exp_avg'] for s in unsafe['precision'].optimizer.state.values()]
        self.assertTrue(moments and all(m.dtype == torch.bfloat16 for m in moments))
        baseline = by_mode['fp32']
        self.assertTrue(baseline['objective'].use_amp_bf16)
        self.assertTrue(all(p.dtype == torch.float32 for p in baseline['model'].parameters()))
        self.assertEqual([r['amp_bf16'] for r in rows], [True, False, False, False])
        self.assertEqual([r['weights_dtype'] for r in rows], ['float32', 'bfloat16', 'bfloat16', 'bfloat16'])

    def test_float32_arm_trains_exactly_like_the_pre_629_loop(self) -> None:
        import copy
        import torch
        import ettin_mdlm_objective as eobj

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        batcher = edata.EttinFastBatcher(tok, edata.load_regmb_vocab(VOCAB_PATH))
        torch.manual_seed(5)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        cfg = self._cfg('.', train_warmup_steps=2, train_timing_steps=2)
        captured, patch = self._capture_variant_steps()
        with patch:
            row = eprof._benchmark_one_opt_variant(
                model, batcher, ds['train_x'], ds['train_w'], cfg, device=torch.device('cpu'),
                label='Baseline', batch_size=2, weights_dtype='float32', use_amp_bf16=False,
                use_chunked_ce=True, use_compile=False, full_train_rows=4,
            )
        self.assertFalse(row['oom'], row.get('error'))
        self.assertEqual(row['weights_mode'], 'fp32')

        # The loop `_run_train_variant_benchmark` ran before `#629`, written out by hand.
        ref = copy.deepcopy(model).train()
        ref_ema = copy.deepcopy(ref).eval()
        ref_params, ref_ema_params = tuple(ref.parameters()), tuple(ref_ema.parameters())
        optimizer = etrain.build_optimizer(ref, lr=edata.ETTIN_SCALES['17m'].peak_lr, weight_decay=0.01, beta2=0.98)
        objective = eobj.EttinMdlmObjective(
            batcher, device=torch.device('cpu'), mask_mix=cfg.mask_mix, loss_weighting=cfg.loss_weighting,
            use_amp_bf16=False, ce_chunk_tokens=cfg.ce_chunk_tokens,
        )
        rng = np.random.default_rng(cfg.seed + 60_001)
        mask_gen = torch.Generator().manual_seed(cfg.seed + 60_002)
        for step in range(1, 5):  # 2 warmup + 2 timed
            sx, sw = etrain.tile_rows(ds['train_x'], ds['train_w'], 2)
            batch, _, _ = batcher.assemble(
                sx, sw, shuffle_slots=cfg.shuffle_slots, shuffle_moves=cfg.shuffle_moves,
                label_noise=edata.LABEL_NOISE_DEFAULT, ask_dropout=edata.ASK_DROPOUT_DEFAULT, rng=rng, pin_memory=False,
            )
            optimizer.zero_grad(set_to_none=True)
            objective.accumulate_step(ref, batch, micro_batch=2, generator=mask_gen, backward=True,
                                      track_strata=False, materialize_metrics=False)
            torch.nn.utils.clip_grad_norm_(ref_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            etrain.update_ema(ref_ema, ref, step=step, decay=0.999, ema_params=ref_ema_params, model_params=ref_params)

        (seen,) = captured
        for got, want in zip(seen['model'].parameters(), ref_params, strict=True):
            self.assertTrue(torch.equal(got, want))
        for got, want in zip(seen['ema'].parameters(), ref_ema_params, strict=True):
            self.assertTrue(torch.equal(got, want))

    def test_markdown_table_marks_oom_errors_and_missing_cuda_times(self) -> None:
        base = {
            'stack': 'compiled model + chunked LM-head cross-entropy', 'global_batch': 256, 'micro_batch': 256,
            'chunked_ce': True, 'compiled': True,
        }
        rows = [
            {**base, 'label': 'float32 weights + bf16 autocast (baseline)', 'oom': False, 'ms_per_step': 900.0,
             'projected_epoch_seconds': 753.5, 'teams_per_sec': 284.4, 'speedup_vs_first_baseline': 1.0,
             'optimizer_ms_per_step': 3.2,
             'copy_ops': {'aten_copy_cuda_ms_per_step': 41.25, 'aten_copy_calls_per_step': 612.0}},
            {**base, 'label': 'bf16 weights + stochastic rounding', 'oom': False, 'ms_per_step': 840.0,
             'projected_epoch_seconds': 703.1, 'teams_per_sec': 304.8, 'speedup_vs_first_baseline': 1.071,
             'optimizer_ms_per_step': 5.0, 'copy_ops': {'aten_copy_cuda_ms_per_step': None,
                                                         'aten_copy_calls_per_step': 300.0}},
            {**base, 'label': 'bf16 weights + float32 master weights', 'oom': True},
            {**base, 'label': 'bf16 weights, bf16 AdamW state, round to nearest (unsafe reference)', 'oom': False,
             'error': 'RuntimeError: boom | `x`'},
        ]
        md = '\n'.join(eprof._format_weights_mode_sweep_markdown(rows))
        self.assertIn(
            '| float32 weights + bf16 autocast (baseline) | 256, compiled model + chunked LM-head cross-entropy '
            '| 900.0 | 753.5 | 284.4 | 1.000× | 3.2 | 41.25 | 612.0 |', md,
        )
        self.assertIn('| 1.071× | 5.0 | n/a | 300.0 |', md)
        self.assertIn('| bf16 weights + float32 master weights | 256, compiled model + chunked LM-head cross-entropy | OOM |', md)
        self.assertIn("Error: `RuntimeError: boom / 'x'`", md)
        self.assertEqual(eprof._format_weights_mode_sweep_markdown([]), [])

    def test_cli_and_modal_command_pass_the_weights_mode_sweep(self) -> None:
        args = eprof.build_arg_parser().parse_args(['--weights-mode-sweep', '--weights-mode-reference-batch', '0'])
        cfg = eprof.config_from_args(args)
        self.assertTrue(cfg.weights_mode_sweep)
        self.assertEqual((cfg.weights_mode_batch, cfg.weights_mode_reference_batch), (256, 0))
        self.assertFalse(eprof.config_from_args(eprof.build_arg_parser().parse_args([])).weights_mode_sweep)
        with self.assertRaises(ValueError):
            eprof.config_from_args(eprof.build_arg_parser().parse_args(['--weights-mode-batch', '-1']))
        cmd = eprof_modal.build_profile_cmd(out_dir='/vol/test', phases='none', weights_mode_sweep=True)
        self.assertIn('--weights-mode-sweep', cmd)
        self.assertEqual(cmd[cmd.index('--phases') + 1], 'none')
        self.assertNotIn('--weights-mode-sweep', eprof_modal.build_profile_cmd(out_dir='/vol/test'))
        self.assertIn('ettin_mdlm_precision.py', eprof_modal.SCRIPT_FILES)


if __name__ == '__main__':
    unittest.main()
