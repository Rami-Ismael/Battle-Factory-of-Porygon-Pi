"""CPU-only unit tests for #620 per-phase epoch timing and Ettin MDLM diagnostic profiling CLI.

Uses zero pretrained weights, zero network access, zero GPU, and zero vault files so it runs in CI
(`code/scripts/ci_tests.txt`).
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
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

    def test_disabled_unguided_and_probe_record_zero_seconds(self) -> None:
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
                run_name='no_unguided_probe',
                epochs=1,
                global_batch=4,
                micro_batch=2,
                val_batch=2,
                best_metric='val_loss',
                legality_teams=2,
                unguided_legality_teams=0,
                guided_legality_mode='every',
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
            self.assertEqual(curve['unguided_legality_seconds'], 0.0)
            self.assertEqual(curve['probe_seconds'], 0.0)
            self.assertEqual(wb['unguided_legality_seconds'], 0.0)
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
            cfg = eprof.config_from_args(args)
            cfg = eprof.replace(
                cfg, out_dir=tmp, global_attn_every_n_layers=None, train_warmup_steps=1, train_timing_steps=1,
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


    def test_chunked_lm_head_ce_backward_matches_full_loss_and_tied_gradients(self) -> None:
        import copy
        import torch
        import ettin_mdlm_objective as eobj

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=2)
        batcher = edata.EttinFastBatcher(tok, edata.load_regmb_vocab(VOCAB_PATH))
        batch, _, _ = batcher.assemble(ds['train_x'][:4], ds['train_w'][:4])
        m_full = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        m_chunk = copy.deepcopy(m_full)
        t_vals = torch.tensor([0.25, 0.50, 0.75, 0.90], dtype=torch.float32)
        u_mask = torch.Generator().manual_seed(7)
        u = torch.rand(batch.input_ids.shape, generator=u_mask, dtype=torch.float32)

        out = eobj.compute_mdlm_loss(
            m_full, batch, mask_id=batcher.mask_id, t_values=t_vals, u_mask=u, loss_weighting='inv_t',
        )
        out.loss.backward()
        chunk_loss = eprof.chunked_lm_head_ce_backward(
            m_chunk, batch, mask_id=batcher.mask_id, t_values=t_vals, u_mask=u,
            use_amp_bf16=False, loss_weighting='inv_t', chunk_tokens=17,
        )
        self.assertAlmostEqual(float(out.loss.item()), chunk_loss, places=5)
        for (name, p_full), (_, p_chunk) in zip(m_full.named_parameters(), m_chunk.named_parameters(), strict=True):
            assert p_full.grad is not None and p_chunk.grad is not None, f'missing grad for {name}'
            self.assertTrue(
                torch.allclose(p_full.grad, p_chunk.grad, rtol=1e-4, atol=1e-4),
                f'grad mismatch on {name}: max_diff={float((p_full.grad - p_chunk.grad).abs().max().item())}',
            )

    def test_chunked_lm_head_ce_backward_handles_zero_masked_and_backbone_fn(self) -> None:
        import torch

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=2, n_val=2)
        batcher = edata.EttinFastBatcher(tok, edata.load_regmb_vocab(VOCAB_PATH))
        batch, _, _ = batcher.assemble(ds['train_x'][:2], ds['train_w'][:2])
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)

        # u_mask=1.0 with t=0.0 produces zero masked tokens.
        loss_zero = eprof.chunked_lm_head_ce_backward(
            model, batch, mask_id=batcher.mask_id,
            t_values=torch.zeros(2, dtype=torch.float32),
            u_mask=torch.ones(batch.input_ids.shape, dtype=torch.float32),
            use_amp_bf16=False, loss_weighting='uniform', chunk_tokens=8,
        )
        self.assertEqual(loss_zero, 0.0)

        called = [0]

        def _backbone(ids, mask):
            called[0] += 1
            return model.model(input_ids=ids, attention_mask=mask).last_hidden_state

        loss_uni = eprof.chunked_lm_head_ce_backward(
            model, batch, mask_id=batcher.mask_id,
            t_values=torch.full((2,), 0.5, dtype=torch.float32),
            u_mask=torch.zeros(batch.input_ids.shape, dtype=torch.float32),
            use_amp_bf16=False, loss_weighting='uniform', chunk_tokens=16, backbone_fn=_backbone,
        )
        self.assertEqual(called[0], 1)
        self.assertGreater(loss_uni, 0.0)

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

    def test_dissect_decode_passes_scales_per_step_cost_and_unmasks_all_slots(self) -> None:
        import torch

        tok = FakeEttinTokenizer()
        batcher = edata.EttinFastBatcher(tok, edata.load_regmb_vocab(VOCAB_PATH))
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        seen_pastes: list[str] = []

        def _record_validate(paste: str) -> str | None:
            seen_pastes.append(paste)
            return None

        comp = eprof._dissect_decode_passes(
            model, batcher, _record_validate, device=torch.device('cpu'), use_amp_bf16=False,
            ask=None, guidance=1.0, batch_size=2, steps=4, seed=0, full_steps=40,
        )
        self.assertEqual(comp['steps'], 4)
        self.assertEqual(comp['scaled_to_steps'], 40)
        self.assertIn('judge_ms_per_team', comp)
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

    def test_dissect_val_phase_scales_strata_without_scaling_shuffle(self) -> None:
        import torch
        import ettin_mdlm_objective as eobj

        tok = FakeEttinTokenizer()
        ds = _make_dataset(n_train=4, n_val=4)
        batcher = edata.EttinFastBatcher(tok, edata.load_regmb_vocab(VOCAB_PATH))
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        obj = eobj.EttinMdlmObjective(batcher, device=torch.device('cpu'), use_amp_bf16=False)
        comp = eprof._dissect_val_phase(
            model, batcher, obj, ds['val_x'], ds['val_w'], batch_size=2,
            strata_t=(0.25,), val_slots=False, val_moves=False, full_strata=8,
        )
        self.assertEqual(comp['strata'], 1)
        self.assertEqual(comp['scaled_to_strata'], 8)
        self.assertAlmostEqual(sum(v['share_pct'] for v in comp['components'].values()), 100.0, delta=0.2)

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
                p.add_(torch.randn_like(p, generator=torch.Generator().manual_seed(5)) * 0.1)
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
            cfg = eprof.replace(eprof.config_from_args(args), out_dir=tmp, global_attn_every_n_layers=None)
            receipt = eprof.run_profile(cfg, model=model, tokenizer=tok, dataset=ds, validate_fn=lambda _p: None)
        self.assertEqual(receipt['phases']['guided_legality']['decoding_order'], 'confidence')
        self.assertEqual(receipt['phases']['unguided_legality']['decoding_order'], 'random')
        self.assertEqual(receipt['phases']['unguided_legality']['component_breakdown']['decoding_order'], 'random')


if __name__ == '__main__':
    unittest.main()
