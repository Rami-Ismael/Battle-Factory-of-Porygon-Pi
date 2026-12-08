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
        self.assertIn('Training batch-size (no gradient accumulation) & precision sweep', md)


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
