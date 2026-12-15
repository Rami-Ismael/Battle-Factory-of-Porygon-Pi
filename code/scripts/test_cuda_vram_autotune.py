"""Interface-level CPU-only tests for the model-agnostic CUDA VRAM autotuner (`code/src/cuda_vram_autotune.py`)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn

_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import cuda_vram_autotune as vram_tune


class FakeCudaMemoryAdapter:
    """Deterministic in-memory `CudaMemoryAdapter` recording peak bytes or OOM per workload call."""

    def __init__(
        self,
        *,
        gpu_name: str,
        total_bytes: int,
        peak_for_tag: Callable[[tuple[str, int]], tuple[int, int] | None],
    ) -> None:
        self._gpu_name = gpu_name
        self._total_bytes = int(total_bytes)
        self._peak_for_tag = peak_for_tag
        self.current_tag: tuple[str, int] | None = None
        self.measured: list[tuple[str, int]] = []
        self.release_calls = 0

    def gpu_name(self) -> str:
        return self._gpu_name

    def total_bytes(self) -> int:
        return self._total_bytes

    def measure_step(self, workload: Callable[[], None]) -> tuple[int, int] | None:
        self.current_tag = None
        workload()
        if self.current_tag is None:
            raise AssertionError('Fake workload did not record (knob, batch_size)')
        self.measured.append(self.current_tag)
        return self._peak_for_tag(self.current_tag)

    def release_cache(self) -> None:
        self.release_calls += 1


def _tag_workload(adapter: FakeCudaMemoryAdapter, name: str) -> Callable[[int], None]:
    def _run(bsz: int) -> None:
        adapter.current_tag = (name, int(bsz))

    return _run


class CudaVramAutotuneTest(unittest.TestCase):
    def test_candidate_generators_exact_divisors_and_eval_ladder(self) -> None:
        self.assertEqual(vram_tune.exact_divisors(128), [1, 2, 4, 8, 16, 32, 64, 128])
        self.assertEqual(vram_tune.exact_divisors(12), [1, 2, 3, 4, 6, 12])
        self.assertEqual(vram_tune.eval_batch_ladder(base=20, cap=64), [1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64])
        self.assertEqual(vram_tune.eval_batch_ladder(base=32, cap=10), [1, 2, 4, 8, 10])

    def test_scales_up_on_l4_ceiling_and_preserves_flat_receipt_format(self) -> None:
        gib = 1024 ** 3

        def _peaks(tag: tuple[str, int]) -> tuple[int, int] | None:
            name, b = tag
            if name == 'micro_batch':
                if b >= 128:
                    return None
                val = int((0.28 * b + 1.2) * gib)
                return val, val
            if name == 'val_batch':
                val = int((0.175 * b + 0.5) * gib)
                return val, val
            if name == 'legality_batch':
                if b >= 64:
                    return None
                val = int((0.375 * b + 0.2) * gib)
                return val, val
            raise KeyError(name)

        adapter = FakeCudaMemoryAdapter(gpu_name='NVIDIA L4', total_bytes=int(22.5 * gib), peak_for_tag=_peaks)
        knobs = [
            vram_tune.BatchKnob(
                name='micro_batch',
                base=32,
                candidates=tuple(vram_tune.exact_divisors(128)),
                workload=_tag_workload(adapter, 'micro_batch'),
            ),
            vram_tune.BatchKnob(
                name='val_batch',
                base=32,
                candidates=tuple(vram_tune.eval_batch_ladder(32, 256)),
                workload=_tag_workload(adapter, 'val_batch'),
            ),
            vram_tune.BatchKnob(
                name='legality_batch',
                base=16,
                candidates=tuple(vram_tune.eval_batch_ladder(16, 64)),
                workload=_tag_workload(adapter, 'legality_batch'),
            ),
        ]
        report = vram_tune.autotune_cuda_batches(
            knobs,
            target_vram_frac=0.85,
            adapter=adapter,
            metadata={'global_batch': 128},
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.batch_for('micro_batch'), 64)
        self.assertEqual(report.batch_for('val_batch'), 96)
        self.assertEqual(report.batch_for('legality_batch'), 48)
        self.assertEqual(adapter.release_calls, 1)

        rec = report.to_receipt_dict()
        self.assertTrue(rec['passed'])
        self.assertEqual(rec['gpu_name'], 'NVIDIA L4')
        self.assertEqual(rec['global_batch'], 128)
        self.assertEqual(rec['micro_batch'], 64)
        self.assertEqual(rec['val_batch'], 96)
        self.assertEqual(rec['legality_batch'], 48)
        self.assertEqual(rec['tuned_fields'], ['legality_batch', 'micro_batch', 'val_batch'])
        self.assertGreaterEqual(rec['peak_vram_pct'], 75.0)
        self.assertLessEqual(rec['peak_vram_pct'], 85.0)
        self.assertIn('micro_batch', rec['probes'])

    def test_caps_at_largest_candidate_and_tracks_alloc_vs_reserved_with_overhead(self) -> None:
        gib = 1024 ** 3

        def _peaks(tag: tuple[str, int]) -> tuple[int, int] | None:
            name, b = tag
            if name == 'micro_batch':
                return int((0.20 * b + 1.0) * gib), int((0.25 * b + 1.0) * gib)
            if name == 'val_batch':
                return int((0.15 * b + 1.0) * gib), int((0.15 * b + 1.0) * gib)
            return int((0.35 * b + 1.0) * gib), int((0.35 * b + 1.0) * gib)

        adapter = FakeCudaMemoryAdapter(gpu_name='NVIDIA A100-SXM4-80GB', total_bytes=80 * gib, peak_for_tag=_peaks)
        knobs = [
            vram_tune.BatchKnob(
                name='micro_batch',
                base=32,
                candidates=tuple(vram_tune.exact_divisors(128)),
                workload=_tag_workload(adapter, 'micro_batch'),
                extra_overhead_bytes=int(0.5 * gib),
            ),
            vram_tune.BatchKnob(
                name='val_batch',
                base=32,
                candidates=tuple(vram_tune.eval_batch_ladder(32, 256)),
                workload=_tag_workload(adapter, 'val_batch'),
            ),
            vram_tune.BatchKnob(
                name='legality_batch',
                base=16,
                candidates=tuple(vram_tune.eval_batch_ladder(16, 64)),
                workload=_tag_workload(adapter, 'legality_batch'),
            ),
        ]
        report = vram_tune.autotune_cuda_batches(knobs, target_vram_frac=0.85, adapter=adapter)
        rec = report.to_receipt_dict()
        self.assertTrue(rec['passed'])
        self.assertEqual(rec['micro_batch'], 128)
        self.assertEqual(rec['val_batch'], 256)
        self.assertEqual(rec['legality_batch'], 64)
        self.assertLess(rec['micro_batch_peak_alloc_mib'], rec['micro_batch_peak_reserved_mib'])
        # Extra overhead (0.5 GiB = 512 MiB) is included in the measured peak.
        expected_res_mib = round(((0.25 * 128 + 1.0) + 0.5) * 1024, 1)
        self.assertAlmostEqual(rec['micro_batch_peak_reserved_mib'], expected_res_mib, places=1)

    def test_steps_down_on_oom_flags_over_ceiling_and_raises_on_all_oom(self) -> None:
        gib = 1024 ** 3

        def _peaks(tag: tuple[str, int]) -> tuple[int, int] | None:
            name, b = tag
            if name == 'micro_batch':
                return None if b >= 8 else (int((2.5 * b + 2.0) * gib), int((2.5 * b + 2.0) * gib))
            if name == 'val_batch':
                return int(15.0 * gib), int(15.0 * gib)  # exceeds 85% even at b=1 without OOM
            return None if b >= 8 else (int((2.0 * b + 1.0) * gib), int((2.0 * b + 1.0) * gib))

        adapter = FakeCudaMemoryAdapter(gpu_name='Tesla T4', total_bytes=16 * gib, peak_for_tag=_peaks)
        knobs = [
            vram_tune.BatchKnob(
                name='micro_batch', base=8, candidates=tuple(vram_tune.exact_divisors(128)),
                workload=_tag_workload(adapter, 'micro_batch'),
            ),
            vram_tune.BatchKnob(
                name='val_batch', base=32, candidates=tuple(vram_tune.eval_batch_ladder(32, 256)),
                workload=_tag_workload(adapter, 'val_batch'),
            ),
            vram_tune.BatchKnob(
                name='legality_batch', base=16, candidates=tuple(vram_tune.eval_batch_ladder(16, 64)),
                workload=_tag_workload(adapter, 'legality_batch'),
            ),
        ]
        report = vram_tune.autotune_cuda_batches(knobs, target_vram_frac=0.85, adapter=adapter)
        rec = report.to_receipt_dict()
        self.assertEqual(rec['micro_batch'], 4)
        self.assertEqual(rec['val_batch'], 1)
        self.assertEqual(rec['legality_batch'], 4)
        self.assertTrue(rec['micro_batch_fits_target'])
        self.assertFalse(rec['val_batch_fits_target'])
        self.assertFalse(rec['passed'])

        oom_adapter = FakeCudaMemoryAdapter(gpu_name='Tesla T4', total_bytes=16 * gib, peak_for_tag=lambda _t: None)
        oom_knobs = [
            vram_tune.BatchKnob(
                name='micro_batch', base=8, candidates=(1, 2, 4, 8),
                workload=_tag_workload(oom_adapter, 'micro_batch'),
            ),
        ]
        with self.assertRaises(RuntimeError):
            vram_tune.autotune_cuda_batches(oom_knobs, target_vram_frac=0.85, adapter=oom_adapter)

    def test_pinned_knobs_do_not_invoke_probe_and_invalid_ceiling_rejected(self) -> None:
        gib = 1024 ** 3
        adapter = FakeCudaMemoryAdapter(
            gpu_name='NVIDIA L4',
            total_bytes=24 * gib,
            peak_for_tag=lambda tag: (int(tag[1] * 0.2 * gib), int(tag[1] * 0.2 * gib)),
        )
        knobs = [
            vram_tune.BatchKnob(name='micro_batch', base=32, candidates=(16, 32, 64), workload=None, tune=False),
            vram_tune.BatchKnob(
                name='val_batch', base=16, candidates=(16, 32, 64),
                workload=_tag_workload(adapter, 'val_batch'), tune=True,
            ),
        ]
        report = vram_tune.autotune_cuda_batches(knobs, target_vram_frac=0.85, adapter=adapter)
        self.assertEqual(report.batch_for('micro_batch'), 32)
        self.assertEqual(report.batch_for('val_batch'), 64)
        self.assertTrue(all(name == 'val_batch' for name, _ in adapter.measured))
        self.assertEqual(report.to_receipt_dict()['tuned_fields'], ['val_batch'])

        for bad_frac in (0.0, -0.1, 0.96):
            with self.assertRaises(ValueError):
                vram_tune.autotune_cuda_batches(knobs, target_vram_frac=bad_frac, adapter=adapter)

    def test_resolve_auto_batch_tri_state_matrix(self) -> None:
        cuda = torch.device('cuda')
        cpu = torch.device('cpu')
        all_omitted = {'micro_batch': 0, 'val_batch': 0, 'legality_batch': 0}

        self.assertEqual(
            vram_tune.resolve_auto_batch(None, device=cuda, batch_args=all_omitted),
            (True, ('micro_batch', 'val_batch', 'legality_batch')),
        )
        self.assertEqual(
            vram_tune.resolve_auto_batch(None, device=cuda, batch_args={'micro_batch': 0, 'val_batch': 8, 'legality_batch': 0}),
            (True, ('micro_batch', 'legality_batch')),
        )
        self.assertEqual(
            vram_tune.resolve_auto_batch(None, device=cuda, batch_args={'micro_batch': 64, 'val_batch': 64, 'legality_batch': 32}),
            (False, ()),
        )
        self.assertEqual(
            vram_tune.resolve_auto_batch(True, device=cuda, batch_args={'micro_batch': 64, 'val_batch': 64, 'legality_batch': 32}),
            (True, ('micro_batch', 'val_batch', 'legality_batch')),
        )
        self.assertEqual(
            vram_tune.resolve_auto_batch(True, device=cuda, batch_args={'micro_batch': 32, 'val_batch': 0, 'legality_batch': 0}),
            (True, ('val_batch', 'legality_batch')),
        )
        self.assertEqual(
            vram_tune.resolve_auto_batch(False, device=cuda, batch_args=all_omitted),
            (False, ()),
        )
        self.assertEqual(
            vram_tune.resolve_auto_batch(None, device=cuda, batch_args=all_omitted, smoke=True),
            (False, ()),
        )
        self.assertEqual(
            vram_tune.resolve_auto_batch(None, device=cpu, batch_args=all_omitted),
            (False, ()),
        )

    def test_estimate_unallocated_overhead_tracks_ema_adamw_and_grads(self) -> None:
        model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 8))
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        self.assertEqual(
            vram_tune.estimate_unallocated_overhead_bytes(
                model, optimizer=opt, include_ema=True, include_optim=True, include_grad=True
            ),
            4 * param_bytes,
        )
        self.assertEqual(
            vram_tune.estimate_unallocated_overhead_bytes(
                model, optimizer=opt, include_ema=False, include_optim=True, include_grad=False
            ),
            2 * param_bytes,
        )
        loss = model(torch.ones((2, 16))).sum()
        loss.backward()
        opt.step()
        self.assertEqual(
            vram_tune.estimate_unallocated_overhead_bytes(
                model, optimizer=opt, include_ema=False, include_optim=True, include_grad=True
            ),
            0,
        )

    def test_load_vram_receipt_strict_and_lenient_validation(self) -> None:
        active = {'micro_batch': 64, 'val_batch': 96, 'legality_batch': 48}
        self.assertIsNone(vram_tune.load_vram_receipt(None, active_batches=active, strict=True))
        with self.assertRaises(FileNotFoundError):
            vram_tune.load_vram_receipt('/nonexistent/cuda_preflight_17m.json', active_batches=active, strict=True)
        self.assertIsNone(
            vram_tune.load_vram_receipt('/nonexistent/cuda_preflight_17m.json', active_batches=active, strict=False)
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / 'good.json'
            good.write_text(json.dumps({
                'recommended_batches': {'micro_batch': 64, 'val_batch': 96, 'legality_batch': 48, 'peak_vram_pct': 81.2},
            }))
            loaded = vram_tune.load_vram_receipt(good, active_batches=active, strict=True)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded['source'], 'preflight_receipt')
            self.assertEqual(loaded['receipt_path'], 'good.json')
            self.assertEqual(loaded['peak_vram_pct'], 81.2)

            bad_mismatch = root / 'bad_mismatch.json'
            bad_mismatch.write_text(json.dumps({
                'recommended_batches': {'micro_batch': 32, 'val_batch': 96, 'legality_batch': 48},
            }))
            with self.assertRaises(ValueError):
                vram_tune.load_vram_receipt(bad_mismatch, active_batches=active, strict=True)
            # Even with strict=False, a mismatched receipt must return None rather than stale data.
            self.assertIsNone(vram_tune.load_vram_receipt(bad_mismatch, active_batches=active, strict=False))

            bad_json = root / 'corrupt.json'
            bad_json.write_text('{not valid json')
            with self.assertRaises(json.JSONDecodeError):
                vram_tune.load_vram_receipt(bad_json, active_batches=active, strict=True)
            self.assertIsNone(vram_tune.load_vram_receipt(bad_json, active_batches=active, strict=False))

            with self.assertRaisesRegex(ValueError, 'candidates'):
                vram_tune.BatchKnob(name='micro_batch', base=16, candidates=(), workload=lambda _b: None, tune=True)

            # Missing active batch keys or null values must raise ValueError under strict=True.
            bad_missing = root / 'bad_missing.json'
            bad_missing.write_text(json.dumps({'recommended_batches': {'micro_batch': 64}}))
            with self.assertRaisesRegex(ValueError, 'missing'):
                vram_tune.load_vram_receipt(bad_missing, active_batches=active, strict=True)

            bad_empty = root / 'bad_empty.json'
            bad_empty.write_text(json.dumps({'recommended_batches': {}}))
            with self.assertRaisesRegex(ValueError, 'missing'):
                vram_tune.load_vram_receipt(bad_empty, active_batches=active, strict=True)

            bad_null = root / 'bad_null.json'
            bad_null.write_text(json.dumps({
                'recommended_batches': {'micro_batch': None, 'val_batch': 96, 'legality_batch': 48},
            }))
            with self.assertRaisesRegex(ValueError, 'invalid'):
                vram_tune.load_vram_receipt(bad_null, active_batches=active, strict=True)

            bad_schema = root / 'bad_schema.json'
            bad_schema.write_text(json.dumps({'unrelated': 1}))
            with self.assertRaises(ValueError):
                vram_tune.load_vram_receipt(bad_schema, active_batches=active, strict=True)
            self.assertIsNone(vram_tune.load_vram_receipt(bad_schema, active_batches=active, strict=False))

    def test_cuda_epoch_vram_stats_empty_on_non_cuda(self) -> None:
        self.assertEqual(vram_tune.cuda_epoch_vram_stats(torch.device('cpu')), {})


if __name__ == '__main__':
    unittest.main()
