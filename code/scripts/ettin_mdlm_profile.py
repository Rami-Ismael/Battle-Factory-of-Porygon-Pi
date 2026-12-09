"""Standard PyTorch Profiler, CUDA event, CUDA memory, and cProfile diagnostic harness for Ettin MDLM (#620).

Profiles Pretrained (or random-init) Ettin training, deterministic 8-stratum validation, 324-pass
guided and unguided legality decoding, constraint probes, and checkpoint saving without altering
training or sampling semantics. Produces:
  - `profile_receipt.json`: structured per-phase timings, full-epoch projections, GPU kernel
    utilization, peak VRAM / allocator stats, `torch.profiler` top CUDA/CPU/memory op tables,
    host-device synchronization breakdown, `cProfile` host hotspots, and ranked bottlenecks.
  - `profile_summary.md`: skim-ready Markdown bottleneck report for GitHub issues and before/after
    optimization checks (`#621`, `#623`, `#624`).
  - `traces/<phase>_trace.json`: Chrome / TensorBoard PyTorch Profiler traces.
  - `cprofile/<phase>_cprofile.txt`: sorted `pstats` host hotspot tables.
  - `memory/<phase>_memory_summary.txt` (plus CUDA allocator history snapshot when supported).
"""
from __future__ import annotations

import argparse
import cProfile
import contextlib
import copy
import gc
import io
import json
import math
import pstats
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import cuda_vram_autotune as vram_tune
import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_data as edata
import ettin_mdlm_objective as eobj
import ettin_mdlm_sample as esample
import ettin_mdlm_train as etrain
import masked_diffusion_memory_bench as memory_bench
import masked_diffusion_text as diffusion_text

ALL_PHASES: tuple[str, ...] = (
    'train',
    'val',
    'guided_legality',
    'unguided_legality',
    'probe',
    'checkpoint',
)
DEFAULT_FULL_TRAIN_ROWS = 214_055
DEFAULT_FULL_VAL_ROWS = 3_344
DEFAULT_FULL_LEGALITY_TEAMS = 64
DEFAULT_CONSTRAINT_PROBE_TEAMS = 64

_SYNC_EXACT_OPS: frozenset[str] = frozenset({
    'aten::item',
    'aten::_local_scalar_dense',
    'aten::nonzero',
    'aten::masked_select',
})
_SYNC_SUBSTRINGS: tuple[str, ...] = (
    'cudastreamsynchronize',
    'cudadevicesynchronize',
    'mps::synchronize',
)


@dataclass(frozen=True)
class ProfileConfig:
    """Repeatable configuration for Ettin MDLM diagnostic profiling."""

    scale: str = '17m'
    init_mode: str = 'pretrained'
    table_path: str = ''
    out_dir: str = ''
    device: str = 'auto'
    amp_bf16: bool = False
    tf32: bool = True
    compile_model: bool = True
    compile_lm_head_chunk: bool = True
    global_attn_every_n_layers: int | None = 1
    grad_checkpointing: bool = False
    global_batch: int = 128
    micro_batch: int = 0
    val_batch: int = 0
    legality_batch: int = 0
    auto_batch: bool | None = None
    target_vram_frac: float = vram_tune.DEFAULT_TARGET_VRAM_FRAC
    mask_mix: tuple[float, float, float] = eobj.DEFAULT_MASK_MIX
    loss_weighting: str = 'inv_t'
    shuffle_slots: bool = True
    shuffle_moves: bool = True
    val_shuffle_slots: bool = True
    train_warmup_steps: int = 2
    train_timing_steps: int = 12
    train_profile_steps: int = 4
    val_rows: int = 0
    val_profile_rows: int = 256
    val_profile_strata: int = 2
    val_strata_t: tuple[float, ...] = edata.VAL_STRATA_T
    legality_teams: int = esample.DEFAULT_LEGALITY_TEAMS
    legality_steps: int = esample.DEFAULT_STEPS
    legality_ask: float = esample.DEFAULT_LEGALITY_ASK
    legality_guidance: float = esample.DEFAULT_GUIDANCE
    profile_decode_steps: int = 16
    profile_decode_batch: int = 0
    constraint_probe_teams: int = 64
    phases: tuple[str, ...] = ALL_PHASES
    train_batch_sweep: tuple[tuple[int, int], ...] = ()
    precision_sweep: bool = False
    opt_sweep: bool = False
    ce_chunk_tokens: int = 2048
    showdown_dir: str | None = None
    with_stack: bool = False
    top_n: int = 20
    smoke: bool = False
    seed: int = 0


def _sync_device(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def _timed_block(device: torch.device, fn: Callable[[], Any]) -> tuple[Any, float, float | None]:
    """Run `fn()` returning `(result, wall_ms, cuda_event_ms_or_none)`."""
    _sync_device(device)
    if device.type == 'cuda':
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start_ev.record()
        out = fn()
        end_ev.record()
        torch.cuda.synchronize(device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return out, wall_ms, float(start_ev.elapsed_time(end_ev))
    t0 = time.perf_counter()
    out = fn()
    _sync_device(device)
    return out, (time.perf_counter() - t0) * 1000.0, None


def _reset_memory_stats(device: torch.device) -> dict[str, int]:
    if device.type != 'cuda':
        return {}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    stats = torch.cuda.memory_stats(device)
    return {
        'num_alloc_retries': int(stats.get('num_alloc_retries', 0)),
        'num_ooms': int(stats.get('num_ooms', 0)),
    }


def _capture_memory_stats(
    device: torch.device,
    summary_path: Path | None = None,
    *,
    baseline_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    if device.type == 'cuda':
        stats = torch.cuda.memory_stats(device)
        base = baseline_counts or {}
        total_bytes = float(torch.cuda.get_device_properties(device).total_memory)
        mib = float(1024 ** 2)
        peak_alloc = float(stats.get('allocated_bytes.all.peak', 0))
        peak_res = float(stats.get('reserved_bytes.all.peak', 0))
        peak_active = float(stats.get('active_bytes.all.peak', 0))
        if summary_path is not None:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(torch.cuda.memory_summary(device=device, abbreviated=True))
        return {
            'device': 'cuda',
            'total_mem_mib': round(total_bytes / mib, 1),
            'peak_alloc_mib': round(peak_alloc / mib, 1),
            'peak_reserved_mib': round(peak_res / mib, 1),
            'peak_active_mib': round(peak_active / mib, 1),
            'peak_alloc_pct': round(100.0 * peak_alloc / max(total_bytes, 1.0), 2),
            'peak_reserved_pct': round(100.0 * peak_res / max(total_bytes, 1.0), 2),
            'num_alloc_retries': max(0, int(stats.get('num_alloc_retries', 0)) - int(base.get('num_alloc_retries', 0))),
            'num_ooms': max(0, int(stats.get('num_ooms', 0)) - int(base.get('num_ooms', 0))),
        }
    if device.type == 'mps':
        mib = float(1024 ** 2)
        return {
            'device': 'mps',
            'current_alloc_mib': round(float(torch.mps.current_allocated_memory()) / mib, 1),
            'driver_alloc_mib': round(float(torch.mps.driver_allocated_memory()) / mib, 1),
        }
    return {'device': device.type}


@contextlib.contextmanager
def _maybe_cuda_memory_snapshot(device: torch.device, snapshot_path: Path | None):
    if device.type != 'cuda' or snapshot_path is None:
        yield
        return
    record_fn = getattr(torch.cuda.memory, '_record_memory_history', None)
    dump_fn = getattr(torch.cuda.memory, '_dump_snapshot', None)
    if record_fn is None or dump_fn is None:
        yield
        return
    started = False
    try:
        record_fn(max_entries=100_000)
        started = True
    except Exception:
        started = False
    try:
        yield
    finally:
        if started:
            try:
                snapshot_path.parent.mkdir(parents=True, exist_ok=True)
                dump_fn(str(snapshot_path))
            except Exception:
                pass
            try:
                record_fn(enabled=None)
            except Exception:
                pass


def _evt_attr_float(evt: Any, *names: str) -> float:
    for name in names:
        val = getattr(evt, name, None)
        if val is not None:
            return float(val)
    return 0.0


def _op_row(evt: Any) -> dict[str, Any]:
    mib = float(1024 ** 2)
    return {
        'name': str(evt.key),
        'count': int(evt.count),
        'self_cpu_ms': round(_evt_attr_float(evt, 'self_cpu_time_total') / 1000.0, 3),
        'cpu_total_ms': round(_evt_attr_float(evt, 'cpu_time_total') / 1000.0, 3),
        'self_cuda_ms': round(_evt_attr_float(evt, 'self_device_time_total', 'self_cuda_time_total') / 1000.0, 3),
        'cuda_total_ms': round(_evt_attr_float(evt, 'device_time_total', 'cuda_time_total') / 1000.0, 3),
        'self_cpu_mem_mib': round(_evt_attr_float(evt, 'self_cpu_memory_usage') / mib, 2),
        'self_cuda_mem_mib': round(
            _evt_attr_float(evt, 'self_device_memory_usage', 'self_cuda_memory_usage') / mib, 2
        ),
    }


def _is_runtime_sync_op(name: str) -> bool:
    low = name.lower()
    return any(kw in low for kw in _SYNC_SUBSTRINGS)


def _is_sync_op(name: str) -> bool:
    low = name.lower()
    return low in _SYNC_EXACT_OPS or _is_runtime_sync_op(low)


def _count_sync_calls(sync_rows: Sequence[dict[str, Any]]) -> int:
    """Count host-device sync calls without double-counting nested ATen/runtime wrappers."""
    runtime_rows = [r for r in sync_rows if _is_runtime_sync_op(r['name'])]
    if runtime_rows:
        return sum(int(r['count']) for r in runtime_rows)
    # On CPU/MPS, every aten::item calls aten::_local_scalar_dense, while bool(tensor) calls
    # aten::_local_scalar_dense directly; prefer _local_scalar_dense to include both without double-counting.
    has_dense = any(r['name'].lower() == 'aten::_local_scalar_dense' for r in sync_rows)
    return sum(
        int(r['count'])
        for r in sync_rows
        if not (has_dense and r['name'].lower() == 'aten::item')
    )


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    total = 0.0
    cur_s, cur_e = ordered[0]
    for s, e in ordered[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += max(0.0, cur_e - cur_s)
            cur_s, cur_e = s, e
    total += max(0.0, cur_e - cur_s)
    return total


def analyze_chrome_trace_gpu_busy(trace_path: Path) -> dict[str, Any] | None:
    """Compute exact non-overlapping CUDA kernel busy time from an exported PyTorch Chrome trace."""
    if not trace_path.is_file():
        return None
    raw = json.loads(trace_path.read_text())
    events = raw.get('traceEvents') if isinstance(raw, dict) else None
    if not isinstance(events, list):
        return None
    kernel_spans: list[tuple[float, float]] = []
    memcpy_spans: list[tuple[float, float]] = []
    min_ts: float | None = None
    max_ts: float | None = None
    for ev in events:
        if not isinstance(ev, dict) or ev.get('ph') != 'X':
            continue
        ts, dur = ev.get('ts'), ev.get('dur')
        if ts is None or dur is None or float(dur) <= 0.0:
            continue
        s, e = float(ts), float(ts) + float(dur)
        min_ts = s if min_ts is None else min(min_ts, s)
        max_ts = e if max_ts is None else max(max_ts, e)
        cat = str(ev.get('cat') or '').lower()
        if cat == 'kernel':
            kernel_spans.append((s, e))
        elif cat in ('gpu_memcpy', 'gpu_memset'):
            memcpy_spans.append((s, e))
    if not kernel_spans or min_ts is None or max_ts is None or max_ts <= min_ts:
        return None
    wall_us = max_ts - min_ts
    kernel_us = _merge_intervals(kernel_spans)
    memcpy_us = _merge_intervals(memcpy_spans)
    active_us = _merge_intervals([*kernel_spans, *memcpy_spans])
    return {
        'trace_wall_ms': round(wall_us / 1000.0, 3),
        'kernel_busy_ms': round(kernel_us / 1000.0, 3),
        'kernel_busy_pct': round(100.0 * kernel_us / wall_us, 2),
        'memcpy_busy_ms': round(memcpy_us / 1000.0, 3),
        'gpu_active_ms': round(active_us / 1000.0, 3),
        'gpu_active_pct': round(100.0 * active_us / wall_us, 2),
        'kernel_count': len(kernel_spans),
        'memcpy_count': len(memcpy_spans),
    }


def _summarize_torch_profiler(
    prof: torch.profiler.profile,
    *,
    wall_ms: float,
    trace_path: Path,
    top_n: int,
    is_cuda: bool,
) -> dict[str, Any]:
    all_rows = [_op_row(e) for e in prof.key_averages()]
    scopes = [r for r in all_rows if r['name'].startswith('ettin::')]
    rows = [r for r in all_rows if not r['name'].startswith('ettin::')]
    top_cuda = sorted(rows, key=lambda r: r['self_cuda_ms'], reverse=True)[:top_n] if is_cuda else []
    top_cpu = sorted(rows, key=lambda r: r['self_cpu_ms'], reverse=True)[:top_n]
    mem_key = 'self_cuda_mem_mib' if is_cuda else 'self_cpu_mem_mib'
    top_mem = sorted((r for r in rows if r[mem_key] > 0.0), key=lambda r: r[mem_key], reverse=True)[:top_n]
    sync_rows = sorted((r for r in rows if _is_sync_op(r['name'])), key=lambda r: r['self_cpu_ms'], reverse=True)
    sync_self_ms = sum(r['self_cpu_ms'] for r in sync_rows)
    sync_calls = _count_sync_calls(sync_rows)
    total_self_cuda_ms = sum(r['self_cuda_ms'] for r in rows) if is_cuda else 0.0
    trace_gpu = analyze_chrome_trace_gpu_busy(trace_path) if is_cuda else None
    return {
        'profiled_wall_ms': round(wall_ms, 3),
        'trace_path': str(trace_path),
        'total_self_cuda_ms': round(total_self_cuda_ms, 3) if is_cuda else None,
        'gpu_busy_from_trace': trace_gpu,
        'record_function_scopes': sorted(scopes, key=lambda r: r['cpu_total_ms'], reverse=True),
        'host_device_sync': {
            'total_calls': int(sync_calls),
            'total_self_cpu_ms': round(sync_self_ms, 3),
            'share_of_wall_pct': round(100.0 * sync_self_ms / max(wall_ms, 1e-6), 2),
            'ops': sync_rows[:top_n],
        },
        'top_cuda_ops': top_cuda,
        'top_cpu_ops': top_cpu,
        'top_memory_ops': top_mem,
    }


def _run_torch_profiler(
    device: torch.device,
    fn: Callable[[], Any],
    *,
    trace_path: Path,
    top_n: int = 20,
    with_stack: bool = False,
) -> dict[str, Any]:
    activities = [torch.profiler.ProfilerActivity.CPU]
    is_cuda = device.type == 'cuda'
    if is_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    _sync_device(device)
    t0 = time.perf_counter()
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=with_stack,
    ) as prof:
        fn()
    _sync_device(device)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    prof.export_chrome_trace(str(trace_path))
    return _summarize_torch_profiler(prof, wall_ms=wall_ms, trace_path=trace_path, top_n=top_n, is_cuda=is_cuda)


def _extract_cprofile_hotspots(
    profiler: cProfile.Profile,
    *,
    sort_key: str,
    wall_ms: float,
    top_n: int,
) -> list[dict[str, Any]]:
    stats = pstats.Stats(profiler)
    items = list(stats.stats.items())
    idx = 2 if sort_key == 'tottime' else 3
    items.sort(key=lambda kv: kv[1][idx], reverse=True)
    out: list[dict[str, Any]] = []
    for (filename, lineno, func_name), (cc, nc, tt, ct, _callers) in items[:top_n]:
        out.append({
            'function': f'{Path(filename).name}:{lineno}:{func_name}',
            'primitive_calls': int(cc),
            'total_calls': int(nc),
            'tottime_ms': round(tt * 1000.0, 3),
            'cumtime_ms': round(ct * 1000.0, 3),
            'tottime_pct': round(100.0 * tt * 1000.0 / max(wall_ms, 1e-6), 2),
            'cumtime_pct': round(100.0 * ct * 1000.0 / max(wall_ms, 1e-6), 2),
        })
    return out


def _run_cprofile(
    device: torch.device,
    fn: Callable[[], Any],
    *,
    out_txt: Path,
    top_n: int = 20,
) -> dict[str, Any]:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    pr = cProfile.Profile()
    _sync_device(device)
    t0 = time.perf_counter()
    pr.enable()
    try:
        fn()
    finally:
        pr.disable()
    _sync_device(device)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    buf = io.StringIO()
    buf.write('=== Sorted by cumtime ===\n')
    pstats.Stats(pr, stream=buf).sort_stats('cumtime').print_stats(top_n)
    buf.write('\n=== Sorted by tottime ===\n')
    pstats.Stats(pr, stream=buf).sort_stats('tottime').print_stats(top_n)
    out_txt.write_text(buf.getvalue())
    return {
        'wall_ms': round(wall_ms, 3),
        'report_path': str(out_txt),
        'top_cumtime': _extract_cprofile_hotspots(pr, sort_key='cumtime', wall_ms=wall_ms, top_n=top_n),
        'top_tottime': _extract_cprofile_hotspots(pr, sort_key='tottime', wall_ms=wall_ms, top_n=top_n),
    }


def _component_shares(totals_ms: dict[str, float]) -> dict[str, dict[str, float]]:
    grand = max(sum(totals_ms.values()), 1e-6)
    return {
        name: {'ms': round(val, 3), 'share_pct': round(100.0 * val / grand, 2)}
        for name, val in sorted(totals_ms.items(), key=lambda kv: kv[1], reverse=True)
    }


def _snapshot_dynamo_counters() -> dict[str, int]:
    """Capture PyTorch Dynamo frame, unique-graph, graph-break, and recompile counts."""
    try:
        counters = torch._dynamo.utils.counters
        frames = dict(counters.get('frames', {}))
        stats = dict(counters.get('stats', {}))
        graph_break = dict(counters.get('graph_break', {}))
        return {
            'frames_total': int(frames.get('total', 0)),
            'frames_ok': int(frames.get('ok', 0)),
            'unique_graphs': int(stats.get('unique_graphs', 0)),
            'graph_breaks': int(sum(graph_break.values())),
        }
    except Exception:
        return {'frames_total': 0, 'frames_ok': 0, 'unique_graphs': 0, 'graph_breaks': 0}


def _dissect_chunked_head_ce(
    base: torch.nn.Module,
    h_masked: torch.Tensor,
    labels_m: torch.Tensor,
    token_w: torch.Tensor,
    denom: torch.Tensor,
    *,
    device: torch.device,
    use_amp_bf16: bool,
    chunk_tokens: int,
    scale_w: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    n_m = int(h_masked.shape[0])
    if n_m == 0:
        return h_masked.sum().float() * 0.0, torch.empty((0,), device=device, dtype=torch.float32), None
    step = max(1, int(chunk_tokens))
    compiled_fn = eckpt.get_compiled_chunk_head_ce(base)
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    ce_chunks: list[torch.Tensor] = []
    grad_chunks: list[torch.Tensor] = []
    for start in range(0, n_m, step):
        end = min(start + step, n_m)
        h_c = h_masked[start:end].detach().requires_grad_(True)
        use_comp = compiled_fn is not None and (end - start) == step
        ce_c, loss_c = eobj._chunk_lm_head_ce_step(
            base, compiled_fn, h_c, labels_m[start:end], token_w[start:end], denom,
            device=device, use_amp_bf16=use_amp_bf16, use_compiled=use_comp,
        )
        loss_sum = loss_sum + loss_c.detach()
        (loss_c * scale_w).backward()
        assert h_c.grad is not None
        grad_chunks.append(h_c.grad)
        ce_chunks.append(ce_c.detach())
    return loss_sum, torch.cat(ce_chunks, dim=0), torch.cat(grad_chunks, dim=0)


def _dissect_backbone_backward(h_masked: torch.Tensor | None, grad_h: torch.Tensor | None) -> None:
    assert h_masked is not None
    if grad_h is not None and h_masked.requires_grad:
        h_masked.backward(grad_h)
    elif h_masked.requires_grad:
        (h_masked.sum().float() * 0.0).backward()


def _dissect_train_microbatch(
    model: torch.nn.Module,
    objective: eobj.EttinMdlmObjective,
    chunk: edata.EttinBatch,
    chunk_draw: Any,
    *,
    step_rows: float,
    totals: dict[str, float],
    step_acc: eobj.LossAccumulator,
) -> torch.Tensor:
    device = objective.device
    nb = device.type == 'cuda' and chunk.is_pinned
    chunk_dev, dt_h2d, _ = _timed_block(device, lambda: chunk.to(device, non_blocking=nb))
    totals['h2d_transfer'] += dt_h2d

    def _prep_mask():
        maskable = chunk_dev.labels != -100
        masked = (chunk_draw.u < chunk_draw.t.unsqueeze(1).expand_as(maskable)) & maskable
        noised = torch.where(masked, torch.full_like(chunk_dev.input_ids, objective.batcher.mask_id), chunk_dev.input_ids)
        eligible_t = maskable.sum(dtype=torch.int64)
        masked_t = masked.sum(dtype=torch.int64)
        row_idx, col_idx = torch.nonzero(masked, as_tuple=True)
        return noised, eligible_t, masked_t, row_idx, col_idx

    (noised_ids, eligible_t, masked_t, row_idx, col_idx), dt_mask, _ = _timed_block(device, _prep_mask)
    totals['noise_and_mask_prep'] += dt_mask

    base = eckpt.unwrap_compiled_model(model)
    has_split_head = hasattr(base, 'model') and hasattr(base, 'head') and hasattr(base, 'decoder')

    def _backbone_fwd():
        with eobj._amp_context(device, objective.use_amp_bf16):
            if has_split_head:
                return eckpt.backbone_hidden(
                    model, noised_ids, chunk_dev.attention_mask, unpadded=chunk_dev.all_unpadded,
                )
            return model(input_ids=noised_ids, attention_mask=chunk_dev.attention_mask).logits

    hidden_or_logits, dt_bb, _ = _timed_block(device, _backbone_fwd)
    totals['modernbert_backbone_fwd'] += dt_bb

    labels_m = chunk_dev.labels[row_idx, col_idx]
    token_w = eobj._row_loss_weights(chunk_draw.t, objective.loss_weighting)[row_idx]
    denom = eligible_t.to(dtype=torch.float32).clamp_min(1.0)
    scale_w = float(chunk_dev.input_ids.shape[0]) / step_rows
    use_chunked = eobj._can_chunk_lm_head(model, objective.ce_chunk_tokens)
    h_masked: torch.Tensor | None = None
    grad_h: torch.Tensor | None = None

    if use_chunked:
        h_masked = hidden_or_logits[row_idx, col_idx]
        (loss, token_ce, grad_h), dt_head, _ = _timed_block(
            device,
            lambda: _dissect_chunked_head_ce(
                base, h_masked, labels_m, token_w, denom,
                device=device, use_amp_bf16=objective.use_amp_bf16,
                chunk_tokens=objective.ce_chunk_tokens, scale_w=scale_w,
            ),
        )
        totals['lm_head_and_ce_fwd'] += dt_head
        weighted_nll = token_ce * token_w
    else:
        def _head_and_ce():
            with eobj._amp_context(device, objective.use_amp_bf16):
                logits_m = (
                    base.decoder(base.head(hidden_or_logits[row_idx, col_idx]))
                    if has_split_head
                    else hidden_or_logits[row_idx, col_idx]
                )
            ce_m = F.cross_entropy(logits_m.float(), labels_m, reduction='none')
            wnll_m = ce_m * token_w
            return ce_m, wnll_m, wnll_m.sum() / denom

        (token_ce, weighted_nll, loss), dt_head, _ = _timed_block(device, _head_and_ce)
        totals['lm_head_and_ce_fwd'] += dt_head

    def _device_stats_and_strata():
        is_pad = chunk_dev.slot_pad_mask[row_idx, col_idx]
        is_val = ~is_pad
        acc_dtype = eobj._acc_float_dtype(device)
        ce_acc = token_ce.detach().to(dtype=acc_dtype)
        wnll_acc = weighted_nll.detach().to(dtype=acc_dtype)
        zero_acc = ce_acc.new_zeros(())
        float_sums = torch.stack((
            wnll_acc.sum(),
            ce_acc.sum(),
            torch.where(is_val, ce_acc, zero_acc).sum(),
            torch.where(is_val, wnll_acc, zero_acc).sum(),
            torch.where(is_pad, ce_acc, zero_acc).sum(),
            torch.where(is_pad, wnll_acc, zero_acc).sum(),
        ))
        int_counts = torch.stack((eligible_t, masked_t, is_val.sum(dtype=torch.int64), is_pad.sum(dtype=torch.int64)))
        s_ce, s_cnt = eobj._bucket_stratum_tensors(row_idx, chunk_draw.t, ce_acc, is_pad)
        step_acc.add_device(
            eobj._DeviceLossOutput(
                loss=loss, float_sums=float_sums, int_counts=int_counts,
                stratum_ce=s_ce, stratum_counts=s_cnt, strata_t=edata.VAL_STRATA_T,
            )
        )
        return torch.isfinite(loss.detach())

    chunk_finite, dt_sync, _ = _timed_block(device, _device_stats_and_strata)
    totals['loss_sync_and_stratum_bucketing'] += dt_sync

    bwd_fn = (
        (lambda: _dissect_backbone_backward(h_masked, grad_h))
        if use_chunked
        else (lambda: (loss * scale_w).backward())
    )
    _, dt_bwd, _ = _timed_block(device, bwd_fn)
    totals['backward'] += dt_bwd
    return chunk_finite


def _dissect_train_steps(
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batcher: edata.EttinFastBatcher,
    objective: eobj.EttinMdlmObjective,
    train_x: np.ndarray,
    train_w: np.ndarray,
    cfg: ProfileConfig,
    *,
    n_steps: int,
) -> dict[str, Any]:
    """Measure synchronized per-component wall time across `n_steps` global training steps."""
    device = objective.device
    model.train()
    net_params = tuple(model.parameters())
    ema_params = tuple(ema_model.parameters())
    use_pin = device.type == 'cuda' and torch.cuda.is_available()
    totals: dict[str, float] = {
        'cpu_batch_assembly': 0.0,
        'h2d_transfer': 0.0,
        'noise_and_mask_prep': 0.0,
        'modernbert_backbone_fwd': 0.0,
        'lm_head_and_ce_fwd': 0.0,
        'loss_sync_and_stratum_bucketing': 0.0,
        'backward': 0.0,
        'grad_clip_and_adamw': 0.0,
        'ema_update': 0.0,
    }
    rng = np.random.default_rng(cfg.seed + 91_001)
    mask_gen = torch.Generator(device=device).manual_seed(cfg.seed + 91_002)
    step_count = max(1, int(n_steps))
    epoch_acc = eobj.LossAccumulator()
    for s_idx in range(step_count):
        sx, sw = etrain._tile_rows(train_x, train_w, cfg.global_batch)
        (step_batch, _, _), dt_asm, _ = _timed_block(
            device,
            lambda: batcher.assemble(
                sx, sw, shuffle_slots=cfg.shuffle_slots, shuffle_moves=cfg.shuffle_moves,
                label_noise=edata.LABEL_NOISE_DEFAULT, ask_dropout=edata.ASK_DROPOUT_DEFAULT,
                rng=rng, pin_memory=use_pin,
            ),
        )
        totals['cpu_batch_assembly'] += dt_asm
        optimizer.zero_grad(set_to_none=True)
        step_n, seq_len = int(step_batch.input_ids.shape[0]), int(step_batch.input_ids.shape[1])
        draw, dt_draw, _ = _timed_block(
            device,
            lambda: objective._draw_step_noise(step_n, seq_len, generator=mask_gen, fixed_t=None),
        )
        totals['noise_and_mask_prep'] += dt_draw
        step_acc = eobj.LossAccumulator()
        step_finite: torch.Tensor | None = None
        for m_start in range(0, step_n, cfg.micro_batch):
            m_end = min(m_start + cfg.micro_batch, step_n)
            cf = _dissect_train_microbatch(
                model,
                objective,
                step_batch.slice(m_start, m_end),
                draw.slice(m_start, m_end),
                step_rows=float(step_n),
                totals=totals,
                step_acc=step_acc,
            )
            step_finite = cf if step_finite is None else (step_finite & cf)

        def _step_boundary_check():
            if step_finite is not None and not bool(step_finite.item()):
                raise RuntimeError('Non-finite loss encountered during training dissection')
            epoch_acc.add_accumulator(step_acc)

        _, dt_chk, _ = _timed_block(device, _step_boundary_check)
        totals['loss_sync_and_stratum_bucketing'] += dt_chk

        def _optim_step():
            _ = torch.nn.utils.clip_grad_norm_(net_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        _, dt_opt, _ = _timed_block(device, _optim_step)
        totals['grad_clip_and_adamw'] += dt_opt
        _, dt_ema, _ = _timed_block(
            device,
            lambda: etrain.update_ema(
                ema_model, model, step=s_idx + 1, decay=0.999, ema_params=ema_params, model_params=net_params
            ),
        )
        totals['ema_update'] += dt_ema
    _ = epoch_acc.finalize()
    return {'steps': step_count, 'components': _component_shares(totals)}


def _cleanup_sweep_state(device: torch.device, *, reset_dynamo: bool = False) -> None:
    if reset_dynamo and hasattr(torch, '_dynamo'):
        torch._dynamo.reset()
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def _profile_train_phase(
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batcher: edata.EttinFastBatcher,
    objective: eobj.EttinMdlmObjective,
    train_x: np.ndarray,
    train_w: np.ndarray,
    cfg: ProfileConfig,
    out_dir: Path,
    *,
    full_train_rows: int,
) -> dict[str, Any]:
    """Profile steady-state training steps (bare timing, separate memory snapshot, torch.profiler, cProfile, components)."""
    device = objective.device
    model.train()
    net_params = tuple(model.parameters())
    ema_params = tuple(ema_model.parameters())
    use_pin = device.type == 'cuda' and torch.cuda.is_available()
    rng = np.random.default_rng(cfg.seed + 1001)
    mask_gen = torch.Generator(device=device).manual_seed(cfg.seed + 1002)
    step_counter = [0]

    def _run_steps(n_steps: int) -> None:
        acc = eobj.LossAccumulator()
        last_gn_t: torch.Tensor | None = None

        def _make_batch(_idx: int) -> edata.EttinBatch:
            sx, sw = etrain._tile_rows(train_x, train_w, cfg.global_batch)
            with torch.profiler.record_function('ettin::train_batch_assembly'):
                step_batch, _, _ = batcher.assemble(
                    sx, sw, shuffle_slots=cfg.shuffle_slots, shuffle_moves=cfg.shuffle_moves,
                    label_noise=edata.LABEL_NOISE_DEFAULT, ask_dropout=edata.ASK_DROPOUT_DEFAULT,
                    rng=rng, pin_memory=use_pin,
                )
            return step_batch

        with etrain.StepBatchPrefetcher(n_steps, _make_batch, device=device, prefetch_batches=2) as batches:
            for step_batch in batches:
                optimizer.zero_grad(set_to_none=True)
                with torch.profiler.record_function('ettin::train_accumulate_step'):
                    res = objective.accumulate_step(
                        model, step_batch, micro_batch=cfg.micro_batch, generator=mask_gen,
                        acc=acc, backward=True, track_strata=True, materialize_metrics=False,
                    )
                if not res.finite:
                    raise RuntimeError('Non-finite loss encountered during training profile')
                with torch.profiler.record_function('ettin::train_grad_clip_and_optim'):
                    last_gn_t = torch.nn.utils.clip_grad_norm_(net_params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                step_counter[0] += 1
                with torch.profiler.record_function('ettin::train_ema_update'):
                    etrain.update_ema(
                        ema_model, model, step=step_counter[0], decay=0.999,
                        ema_params=ema_params, model_params=net_params,
                    )
        if last_gn_t is not None:
            _ = float(last_gn_t.item())
        _ = acc.finalize()

    eff_warmup = max(3 if eckpt.is_model_compiled(model) else 0, int(cfg.train_warmup_steps))
    if eff_warmup > 0:
        _run_steps(eff_warmup)

    dynamo_before = _snapshot_dynamo_counters()
    mem_base = _reset_memory_stats(device)
    n_timing = max(1, int(cfg.train_timing_steps))
    _, wall_ms, cuda_ms = _timed_block(device, lambda: _run_steps(n_timing))
    mem_stats = _capture_memory_stats(device, out_dir / 'memory/train_memory_summary.txt', baseline_counts=mem_base)
    dynamo_after = _snapshot_dynamo_counters()
    dynamo_steady = {
        'warmup_steps': int(eff_warmup),
        'total_unique_graphs': int(dynamo_after['unique_graphs']),
        'steady_state_unique_graphs_added': max(0, int(dynamo_after['unique_graphs'] - dynamo_before['unique_graphs'])),
        'steady_state_graph_breaks_added': max(0, int(dynamo_after['graph_breaks'] - dynamo_before['graph_breaks'])),
        'total_graph_breaks': int(dynamo_after['graph_breaks']),
    }

    with _maybe_cuda_memory_snapshot(device, out_dir / 'memory/train_cuda_memory_snapshot.pickle'):
        _run_steps(1)
        _sync_device(device)

    n_prof = max(1, int(cfg.train_profile_steps))
    torch_prof = _run_torch_profiler(
        device,
        lambda: _run_steps(n_prof),
        trace_path=out_dir / 'traces/train_trace.json',
        top_n=cfg.top_n,
        with_stack=cfg.with_stack,
    )
    cprof = _run_cprofile(
        device,
        lambda: _run_steps(n_prof),
        out_txt=out_dir / 'cprofile/train_cprofile.txt',
        top_n=cfg.top_n,
    )
    cprof['main_thread_only'] = True
    cprof['note'] = 'cProfile captures the main thread only; prefetched batch assembly runs on the worker thread.'
    comp = _dissect_train_steps(
        model, ema_model, optimizer, batcher, objective, train_x, train_w, cfg, n_steps=n_prof,
    )
    ms_per_step = wall_ms / float(n_timing)
    full_steps = max(1, math.ceil(int(full_train_rows) / int(cfg.global_batch)))
    projected_epoch_sec = (ms_per_step * full_steps) / 1000.0
    return {
        'timing_steps': n_timing,
        'profile_steps': n_prof,
        'global_batch': int(cfg.global_batch),
        'micro_batch': int(cfg.micro_batch),
        'measured_wall_seconds': round(wall_ms / 1000.0, 3),
        'measured_cuda_event_seconds': round(cuda_ms / 1000.0, 3) if cuda_ms is not None else None,
        'ms_per_step': round(ms_per_step, 3),
        'steps_per_sec': round(1000.0 / max(ms_per_step, 1e-6), 3),
        'teams_per_sec': round(float(cfg.global_batch) * 1000.0 / max(ms_per_step, 1e-6), 2),
        'full_epoch_steps': int(full_steps),
        'projected_full_epoch_seconds': round(projected_epoch_sec, 2),
        'dynamo_stats': dynamo_steady,
        'memory': mem_stats,
        'component_breakdown': comp,
        'torch_profiler': torch_prof,
        'cprofile': cprof,
    }


@torch.no_grad()
def _dissect_val_phase(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    objective: eobj.EttinMdlmObjective,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    batch_size: int,
    strata_t: Sequence[float],
    val_slots: bool,
    val_moves: bool,
    full_strata: int | None = None,
) -> dict[str, Any]:
    device = objective.device
    model.eval()
    totals: dict[str, float] = {
        'val_cache_lookup': 0.0,
        'val_h2d_transfer': 0.0,
        'val_model_fwd_and_ce': 0.0,
    }
    # Ensure static validation cache is warm, then time the steady-state lookup + H2D + forward/CE path.
    objective.prepare_val_cache(val_x, val_w, strata_t=strata_t, shuffle_slots=val_slots, shuffle_moves=val_moves)
    cache, dt_lookup, _ = _timed_block(
        device,
        lambda: objective.prepare_val_cache(
            val_x, val_w, strata_t=strata_t, shuffle_slots=val_slots, shuffle_moves=val_moves,
        ),
    )
    totals['val_cache_lookup'] += dt_lookup
    n_rows = int(cache.input_ids.shape[0])
    can_chunk = eobj._can_chunk_lm_head(model, objective.ce_chunk_tokens)
    nb = cache.pinned
    attn_cache: dict[int, torch.Tensor] = {}
    for stratum in cache.strata:
        w_scalar = eobj._row_loss_weights(
            torch.tensor([stratum.t_val], device=device, dtype=torch.float32), objective.loss_weighting,
        )
        for start in range(0, n_rows, int(batch_size)):
            end = min(start + int(batch_size), n_rows)
            c0 = int(stratum.row_offsets[start])
            c1 = int(stratum.row_offsets[end])
            n_masked = c1 - c0
            if n_masked == 0:
                continue
            bsz = end - start
            attn_mask = attn_cache.get(bsz)
            if attn_mask is None:
                attn_mask = torch.ones((bsz, batcher.seq_len), device=device, dtype=torch.long)
                attn_cache[bsz] = attn_mask

            def _h2d() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                inp_d = cache.input_ids[start:end].to(device=device, non_blocking=nb)
                msk_d = stratum.masked_mask[start:end].to(device=device, non_blocking=nb)
                noised = torch.where(msk_d, torch.full_like(inp_d, int(batcher.mask_id)), inp_d)
                r_d = stratum.row_idx[c0:c1].to(device=device, non_blocking=nb).to(dtype=torch.long) - start
                c_d = stratum.col_idx[c0:c1].to(device=device, non_blocking=nb).to(dtype=torch.long)
                lbl_d = stratum.labels_m[c0:c1].to(device=device, non_blocking=nb).to(dtype=torch.long)
                return noised, r_d, c_d, lbl_d

            (noised_ids, row_idx_d, col_idx_d, labels_m), dt_h2d, _ = _timed_block(device, _h2d)
            totals['val_h2d_transfer'] += dt_h2d

            token_w = w_scalar.expand(n_masked)
            denom = torch.tensor(float(max(1, int(cache.eligible_offsets[end] - cache.eligible_offsets[start]))), device=device, dtype=torch.float32)

            def _fwd_ce() -> torch.Tensor:
                if can_chunk:
                    with eobj._amp_context(device, objective.use_amp_bf16):
                        hidden = eckpt.backbone_hidden(model, noised_ids, attn_mask, unpadded=True)
                    h_masked = hidden[row_idx_d, col_idx_d]
                    _, ce = eobj._chunked_lm_head_ce(
                        model, h_masked, labels_m, token_w, denom,
                        device=device, use_amp_bf16=objective.use_amp_bf16,
                        chunk_tokens=objective.ce_chunk_tokens, backward_scale=None,
                    )
                    return ce
                with eobj._amp_context(device, objective.use_amp_bf16):
                    logits = eckpt.sparse_slot_logits(model, noised_ids, attn_mask, (row_idx_d, col_idx_d), unpadded=True)
                return torch.nn.functional.cross_entropy(logits.float(), labels_m, reduction='none')

            _, dt_fwd, _ = _timed_block(device, _fwd_ce)
            totals['val_model_fwd_and_ce'] += dt_fwd

    n_strata = max(1, len(strata_t))
    target_strata = max(n_strata, int(full_strata) if full_strata is not None else n_strata)
    stratum_scale = float(target_strata) / float(n_strata)
    for key in ('val_h2d_transfer', 'val_model_fwd_and_ce'):
        totals[key] *= stratum_scale
    return {
        'rows': n_rows,
        'strata': len(strata_t),
        'scaled_to_strata': target_strata,
        'components': _component_shares(totals),
    }


def _profile_val_phase(
    ema_model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    objective: eobj.EttinMdlmObjective,
    val_x: np.ndarray,
    val_w: np.ndarray,
    cfg: ProfileConfig,
    out_dir: Path,
    *,
    full_val_rows: int,
) -> dict[str, Any]:
    device = objective.device
    val_slots, val_moves = edata.resolve_val_shuffle_flags(cfg.val_shuffle_slots, cfg.shuffle_moves)
    n_timing = len(val_x) if cfg.val_rows <= 0 else min(int(cfg.val_rows), len(val_x))
    tx, tw = val_x[:n_timing], val_w[:n_timing]

    # Pre-build the static deterministic validation cache once (mirrors epoch 0 setup) and record its cost.
    _, cache_build_ms, _ = _timed_block(
        device,
        lambda: objective.prepare_val_cache(
            tx, tw, strata_t=cfg.val_strata_t, shuffle_slots=val_slots, shuffle_moves=val_moves,
        ),
    )

    if eckpt.is_model_compiled(ema_model) and n_timing > 0:
        w_n = min(int(cfg.val_batch), n_timing)
        objective.evaluate_val(
            ema_model, tx[:w_n], tw[:w_n], batch_size=cfg.val_batch, strata_t=cfg.val_strata_t[:1],
            shuffle_slots=val_slots, shuffle_moves=val_moves,
        )
        tail_n = n_timing % int(cfg.val_batch)
        if tail_n > 0 and tail_n != w_n:
            objective.evaluate_val(
                ema_model, tx[:tail_n], tw[:tail_n], batch_size=cfg.val_batch, strata_t=cfg.val_strata_t[:1],
                shuffle_slots=val_slots, shuffle_moves=val_moves,
            )

    mem_base = _reset_memory_stats(device)
    val_res, wall_ms, cuda_ms = _timed_block(
        device,
        lambda: objective.evaluate_val(
            ema_model, tx, tw, batch_size=cfg.val_batch, strata_t=cfg.val_strata_t,
            shuffle_slots=val_slots, shuffle_moves=val_moves,
        ),
    )
    mem_stats = _capture_memory_stats(device, out_dir / 'memory/val_memory_summary.txt', baseline_counts=mem_base)

    n_prof = min(max(1, int(cfg.val_profile_rows)), len(val_x))
    prof_strata = tuple(cfg.val_strata_t[:max(1, int(cfg.val_profile_strata))])
    px, pw = val_x[:n_prof], val_w[:n_prof]
    objective.prepare_val_cache(px, pw, strata_t=prof_strata, shuffle_slots=val_slots, shuffle_moves=val_moves)

    def _prof_val() -> None:
        objective.evaluate_val(
            ema_model, px, pw, batch_size=cfg.val_batch, strata_t=prof_strata,
            shuffle_slots=val_slots, shuffle_moves=val_moves,
        )

    torch_prof = _run_torch_profiler(
        device, _prof_val, trace_path=out_dir / 'traces/val_trace.json', top_n=cfg.top_n, with_stack=cfg.with_stack,
    )
    cprof = _run_cprofile(device, _prof_val, out_txt=out_dir / 'cprofile/val_cprofile.txt', top_n=cfg.top_n)
    full_strata_n = len(edata.VAL_STRATA_T)
    comp = _dissect_val_phase(
        ema_model, batcher, objective, px, pw, batch_size=cfg.val_batch, strata_t=prof_strata,
        val_slots=val_slots, val_moves=val_moves, full_strata=full_strata_n,
    )
    measured_sec = wall_ms / 1000.0
    scale = (float(full_val_rows) / float(max(n_timing, 1))) * (float(full_strata_n) / float(max(len(cfg.val_strata_t), 1)))
    return {
        'rows_timed': int(n_timing),
        'strata_timed': len(cfg.val_strata_t),
        'val_batch': int(cfg.val_batch),
        'val_loss': float(val_res['loss']),
        'val_cache_build_seconds': round(cache_build_ms / 1000.0, 3),
        'measured_wall_seconds': round(measured_sec, 3),
        'measured_cuda_event_seconds': round(cuda_ms / 1000.0, 3) if cuda_ms is not None else None,
        'projected_full_epoch_seconds': round(measured_sec * scale, 2),
        'is_full_epoch_measured': bool(n_timing == full_val_rows and len(cfg.val_strata_t) == full_strata_n),
        'memory': mem_stats,
        'component_breakdown': comp,
        'torch_profiler': torch_prof,
        'cprofile': cprof,
    }


def _dissect_decode_step_random(
    model: torch.nn.Module,
    hidden_or_logits: torch.Tensor,
    *,
    x_cond: torch.Tensor,
    x_uncond: torch.Tensor | None,
    slot_idx: torch.Tensor,
    chosen: torch.Tensor,
    current: torch.Tensor,
    still_masked: torch.Tensor,
    rem_per_row: torch.Tensor,
    mask_id: int,
    guidance: float,
    row_seeds_t: torch.Tensor,
    step_idx: int,
    device: torch.device,
    use_amp_bf16: bool,
    totals: dict[str, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = int(x_cond.shape[0])
    chosen_pos = slot_idx[chosen]
    row_idx = torch.arange(batch_size, device=device).unsqueeze(1)
    base = eckpt.unwrap_compiled_model(model)

    def _head_cfg():
        with esample._autocast_ctx(device, use_amp_bf16):
            if hasattr(base, 'model') and hasattr(base, 'head') and hasattr(base, 'decoder'):
                sel_h = hidden_or_logits[:batch_size][row_idx, chosen_pos]
                if x_uncond is not None:
                    sel_h = torch.cat([sel_h, hidden_or_logits[batch_size:][row_idx, chosen_pos]], dim=0)
                all_logits = base.decoder(base.head(sel_h))
            else:
                sel_l = hidden_or_logits[:batch_size][row_idx, chosen_pos]
                all_logits = (
                    torch.cat([sel_l, hidden_or_logits[batch_size:][row_idx, chosen_pos]], dim=0)
                    if x_uncond is not None
                    else sel_l
                )
        lc = all_logits[:batch_size]
        lu = all_logits[batch_size:] if x_uncond is not None else None
        if lu is not None and float(guidance) != 1.0:
            return esample.apply_cfg_and_forbid_mask(lc, lu, guidance=guidance, mask_id=mask_id)
        return esample._forbid_mask_raw_scores(lc, mask_id=mask_id)

    guided, dt_hcfg, _ = _timed_block(device, _head_cfg)
    totals['decode_lm_head_and_cfg'] += dt_hcfg
    (picked, _, _), dt_sample, _ = _timed_block(
        device,
        lambda: esample._draw_tokens_and_conf(
            guided, temperature=1.0, row_seeds_t=row_seeds_t, slot_ids=chosen,
            generator=None, step_idx=step_idx, need_guided_conf=False,
        ),
    )
    totals['decode_vectorized_sampling'] += dt_sample

    def _scatter():
        pos_in_step = torch.arange(int(chosen.shape[1]), dtype=torch.long, device=device).unsqueeze(0)
        valid_pick = (pos_in_step < rem_per_row.unsqueeze(1)) & still_masked.gather(1, chosen)
        updated = current.scatter(1, chosen, torch.where(valid_pick, picked, current.gather(1, chosen)))
        x_cond[:, slot_idx] = updated
        if x_uncond is not None:
            x_uncond[:, slot_idx] = updated
        next_sm = still_masked.scatter(1, chosen, still_masked.gather(1, chosen) & (~valid_pick))
        next_rem = rem_per_row - valid_pick.sum(dim=1)
        return updated, next_sm, next_rem

    (updated, next_sm, next_rem), dt_sc, _ = _timed_block(device, _scatter)
    totals['decode_topk_scatter'] += dt_sc
    return updated, next_sm, next_rem


def _dissect_decode_step_confidence(
    model: torch.nn.Module,
    hidden_or_logits: torch.Tensor,
    *,
    x_cond: torch.Tensor,
    x_uncond: torch.Tensor | None,
    slot_idx: torch.Tensor,
    masked_local: torch.Tensor,
    current: torch.Tensor,
    still_masked: torch.Tensor,
    rem_per_row: torch.Tensor,
    mask_id: int,
    guidance: float,
    row_seeds_t: torch.Tensor,
    step_idx: int,
    k_commit: int,
    device: torch.device,
    use_amp_bf16: bool,
    totals: dict[str, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    batch_size = int(x_cond.shape[0])
    eval_positions = slot_idx[masked_local]
    row_idx = torch.arange(batch_size, device=device).unsqueeze(1)
    base = eckpt.unwrap_compiled_model(model)

    def _head_cfg():
        with esample._autocast_ctx(device, use_amp_bf16):
            if hasattr(base, 'model') and hasattr(base, 'head') and hasattr(base, 'decoder'):
                sel_h = hidden_or_logits[:batch_size][row_idx, eval_positions]
                if x_uncond is not None:
                    sel_h = torch.cat([sel_h, hidden_or_logits[batch_size:][row_idx, eval_positions]], dim=0)
                all_logits = base.decoder(base.head(sel_h))
            else:
                sel_l = hidden_or_logits[:batch_size][row_idx, eval_positions]
                all_logits = (
                    torch.cat([sel_l, hidden_or_logits[batch_size:][row_idx, eval_positions]], dim=0)
                    if x_uncond is not None
                    else sel_l
                )
        lc = all_logits[:batch_size]
        lu = all_logits[batch_size:] if x_uncond is not None else None
        if lu is not None and float(guidance) != 1.0:
            return esample.apply_cfg_and_forbid_mask(lc, lu, guidance=guidance, mask_id=mask_id)
        return esample._forbid_mask_raw_scores(lc, mask_id=mask_id)

    guided, dt_hcfg, _ = _timed_block(device, _head_cfg)
    totals['decode_lm_head_and_cfg'] += dt_hcfg
    (x0, conf, _), dt_sample, _ = _timed_block(
        device,
        lambda: esample._draw_tokens_and_conf(
            guided, temperature=1.0, row_seeds_t=row_seeds_t, slot_ids=masked_local,
            generator=None, step_idx=step_idx, need_guided_conf=True,
        ),
    )
    totals['decode_vectorized_sampling'] += dt_sample

    def _conf_scatter():
        assert conf is not None
        k_top = min(int(k_commit), int(conf.shape[1]))
        chosen_eval = conf.topk(k_top, dim=1).indices
        picked = x0.gather(1, chosen_eval)
        chosen = masked_local.gather(1, chosen_eval)
        pos_in_step = torch.arange(k_top, dtype=torch.long, device=device).unsqueeze(0)
        valid_pick = (pos_in_step < rem_per_row.unsqueeze(1)) & still_masked.gather(1, chosen)
        updated = current.scatter(1, chosen, torch.where(valid_pick, picked, current.gather(1, chosen)))
        x_cond[:, slot_idx] = updated
        if x_uncond is not None:
            x_uncond[:, slot_idx] = updated
        next_sm = still_masked.scatter(1, chosen, still_masked.gather(1, chosen) & (~valid_pick))
        next_rem = rem_per_row - valid_pick.sum(dim=1)
        next_ml = esample._remove_chosen_from_masked_local(masked_local, chosen_eval)
        return updated, next_sm, next_rem, next_ml

    (updated, next_sm, next_rem, next_ml), dt_sc, _ = _timed_block(device, _conf_scatter)
    totals['decode_topk_scatter'] += dt_sc
    return updated, next_sm, next_rem, next_ml


def _run_decode_dissection_step(
    model: torch.nn.Module,
    *,
    x_cond: torch.Tensor,
    x_uncond: torch.Tensor | None,
    slot_idx: torch.Tensor,
    attn: torch.Tensor,
    current: torch.Tensor,
    still_masked: torch.Tensor,
    rem_per_row: torch.Tensor,
    masked_local: torch.Tensor | None,
    mask_id: int,
    guidance: float,
    use_amp_bf16: bool,
    row_seeds_t: torch.Tensor,
    step_idx: int,
    k_commit: int,
    order_slice: torch.Tensor | None,
    totals: dict[str, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    device = x_cond.device

    def _bb_fwd():
        inp = torch.cat([x_cond, x_uncond], dim=0) if x_uncond is not None else x_cond
        base = eckpt.unwrap_compiled_model(model)
        with esample._autocast_ctx(device, use_amp_bf16):
            if hasattr(base, 'model') and hasattr(base, 'head') and hasattr(base, 'decoder'):
                return eckpt.backbone_hidden(model, inp, attn, unpadded=True)
            return model(input_ids=inp, attention_mask=attn).logits

    hidden_or_logits, dt_bb, _ = _timed_block(device, _bb_fwd)
    totals['decode_backbone_fwd'] += dt_bb

    if order_slice is not None:
        updated, next_sm, next_rem = _dissect_decode_step_random(
            model, hidden_or_logits, x_cond=x_cond, x_uncond=x_uncond, slot_idx=slot_idx,
            chosen=order_slice, current=current, still_masked=still_masked, rem_per_row=rem_per_row,
            mask_id=mask_id, guidance=guidance, row_seeds_t=row_seeds_t, step_idx=step_idx,
            device=device, use_amp_bf16=use_amp_bf16, totals=totals,
        )
        return updated, next_sm, next_rem, masked_local
    assert masked_local is not None
    return _dissect_decode_step_confidence(
        model, hidden_or_logits, x_cond=x_cond, x_uncond=x_uncond, slot_idx=slot_idx,
        masked_local=masked_local, current=current, still_masked=still_masked, rem_per_row=rem_per_row,
        mask_id=mask_id, guidance=guidance, row_seeds_t=row_seeds_t, step_idx=step_idx,
        k_commit=k_commit, device=device, use_amp_bf16=use_amp_bf16, totals=totals,
    )


@torch.no_grad()
def _dissect_decode_passes(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    validate_fn: Callable[[str], str | None],
    *,
    device: torch.device,
    use_amp_bf16: bool,
    ask: float | None,
    guidance: float,
    batch_size: int,
    steps: int,
    seed: int,
    full_steps: int | None = None,
    decoding_order: str = 'confidence',
) -> dict[str, Any]:
    esample.validate_decoding_order(decoding_order)
    model.eval()
    totals: dict[str, float] = {
        'decode_backbone_fwd': 0.0,
        'decode_lm_head_and_cfg': 0.0,
        'decode_vectorized_sampling': 0.0,
        'decode_topk_scatter': 0.0,
        'decode_d2h_and_showdown_judge': 0.0,
    }
    cond_row = torch.from_numpy(batcher.blank_canvas_ids(ask)).to(device)
    use_cfg = ask is not None and float(guidance) != 1.0
    x_cond = cond_row.unsqueeze(0).expand(batch_size, -1).clone().long()
    x_uncond = (
        torch.from_numpy(batcher.blank_canvas_ids(None)).to(device).unsqueeze(0).expand(batch_size, -1).clone().long()
        if use_cfg
        else None
    )
    slot_idx = torch.as_tensor(batcher.slot_indices, dtype=torch.long, device=device)
    num_slots = int(slot_idx.numel())
    current = x_cond.index_select(1, slot_idx)
    still_masked = current == batcher.mask_id
    rem_per_row = still_masked.sum(dim=1)
    rem_cpu = rem_per_row.tolist() if batch_size > 0 and num_slots > 0 else []
    max_masked = max(rem_cpu, default=0)
    n_steps = max(1, min(int(steps), max(max_masked, 1)))
    plan = memory_bench.schedule(max_masked, n_steps) if max_masked > 0 else []
    row_seeds = [int(seed) + i for i in range(batch_size)]
    row_seeds_t = torch.tensor(row_seeds, dtype=torch.int64, device=device).unsqueeze(1)
    order_perms = (
        esample._deterministic_order_permutations(
            num_slots, batch_size, row_seeds=row_seeds, generator=None, device=device,
        )
        if decoding_order == 'random'
        else None
    )
    masked_local: torch.Tensor | None = (
        torch.arange(num_slots, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
        if (decoding_order == 'confidence' and max_masked == num_slots)
        else None
    )
    attn = torch.ones(((2 * batch_size) if use_cfg else batch_size, int(x_cond.shape[1])), dtype=torch.long, device=device)

    steps_run = 0
    order_cursor = 0
    for step_idx, k_commit in enumerate(plan):
        max_rem = max(rem_cpu, default=0)
        if max_rem == 0:
            break
        k_eff = min(int(k_commit), max_rem)
        order_slice: torch.Tensor | None = None
        if order_perms is not None and order_cursor < num_slots:
            order_slice = order_perms[:, order_cursor:order_cursor + k_eff]
            order_cursor += k_eff
        current, still_masked, rem_per_row, masked_local = _run_decode_dissection_step(
            model, x_cond=x_cond, x_uncond=x_uncond, slot_idx=slot_idx, attn=attn,
            current=current, still_masked=still_masked, rem_per_row=rem_per_row,
            masked_local=masked_local, mask_id=batcher.mask_id, guidance=guidance,
            use_amp_bf16=use_amp_bf16, row_seeds_t=row_seeds_t, step_idx=step_idx,
            k_commit=k_eff, order_slice=order_slice, totals=totals,
        )
        rem_cpu = [max(0, r - k_eff) for r in rem_cpu]
        steps_run += 1

    blank_task = edata.make_blank_all6_task()
    built = diffusion_text.in_place_text(blank_task, ask, batcher.tokenizer, edata.TEXT_LIMIT, null_ask=batcher.null_ask)
    _, dt_judge, _ = _timed_block(
        device,
        lambda: esample.decode_and_judge_samples(x_cond.cpu().numpy(), built, blank_task, batcher.tokenizer, validate_fn),
    )
    totals['decode_d2h_and_showdown_judge'] += dt_judge

    target_steps = max(steps_run, int(full_steps) if full_steps is not None else int(steps))
    pass_scale = float(target_steps) / float(max(steps_run, 1))
    for key in (
        'decode_backbone_fwd',
        'decode_lm_head_and_cfg',
        'decode_vectorized_sampling',
        'decode_topk_scatter',
    ):
        totals[key] *= pass_scale
    return {
        'batch_size': int(batch_size),
        'steps': int(steps_run),
        'scaled_to_steps': int(target_steps),
        'decoding_order': decoding_order,
        'judge_ms_per_team': round(dt_judge / float(max(batch_size, 1)), 3),
        'components': _component_shares(totals),
    }


def _profile_legality_phase(
    ema_model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    validate_fn: Callable[[str], str | None],
    cfg: ProfileConfig,
    out_dir: Path,
    *,
    phase_name: str,
    ask: float | None,
    guidance: float,
    device: torch.device,
    use_amp: bool,
) -> dict[str, Any]:
    n_teams = max(1, int(cfg.legality_teams))
    bsz = min(max(1, int(cfg.legality_batch)), n_teams)
    decoding_order = (
        esample.DEFAULT_UNGUIDED_DECODING_ORDER if ask is None else esample.DEFAULT_GUIDED_DECODING_ORDER
    )
    if eckpt.is_model_compiled(ema_model):
        esample.evaluate_epoch_legality(
            ema_model, batcher, validate_fn, device=device, n_teams=bsz, ask=ask, guidance=guidance,
            steps=2, seed=esample.DEFAULT_LEGALITY_SEED, batch_size=bsz, use_amp_bf16=use_amp,
            decoding_order=decoding_order,
        )
        tail_bsz = n_teams % bsz
        if tail_bsz > 0:
            esample.evaluate_epoch_legality(
                ema_model, batcher, validate_fn, device=device, n_teams=tail_bsz, ask=ask, guidance=guidance,
                steps=2, seed=esample.DEFAULT_LEGALITY_SEED, batch_size=tail_bsz, use_amp_bf16=use_amp,
                decoding_order=decoding_order,
            )
    mem_base = _reset_memory_stats(device)
    leg_res, wall_ms, cuda_ms = _timed_block(
        device,
        lambda: esample.evaluate_epoch_legality(
            ema_model, batcher, validate_fn, device=device, n_teams=n_teams, ask=ask, guidance=guidance,
            steps=cfg.legality_steps, seed=esample.DEFAULT_LEGALITY_SEED, batch_size=bsz, use_amp_bf16=use_amp,
            decoding_order=decoding_order,
        ),
    )
    mem_stats = _capture_memory_stats(device, out_dir / f'memory/{phase_name}_memory_summary.txt', baseline_counts=mem_base)

    prof_bsz = min(bsz, n_teams) if cfg.profile_decode_batch <= 0 else min(int(cfg.profile_decode_batch), n_teams)
    prof_steps = min(max(1, int(cfg.profile_decode_steps)), int(cfg.legality_steps))
    cond_row = torch.from_numpy(batcher.blank_canvas_ids(ask)).to(device)
    uncond_row = (
        torch.from_numpy(batcher.blank_canvas_ids(None)).to(device)
        if ask is not None and float(guidance) != 1.0
        else None
    )
    row_seeds = [esample.DEFAULT_LEGALITY_SEED + i for i in range(prof_bsz)]

    def _short_decode() -> None:
        esample.sample_ettin_mdlm(
            ema_model,
            cond_row.unsqueeze(0).expand(prof_bsz, -1),
            batcher.slot_indices,
            mask_id=batcher.mask_id,
            canvas_uncond=None if uncond_row is None else uncond_row.unsqueeze(0).expand(prof_bsz, -1),
            guidance=guidance,
            temperature=1.0,
            steps=prof_steps,
            row_seeds=row_seeds,
            use_amp_bf16=use_amp,
            decoding_order=decoding_order,
        )

    torch_prof = _run_torch_profiler(
        device, _short_decode, trace_path=out_dir / f'traces/{phase_name}_trace.json',
        top_n=cfg.top_n, with_stack=cfg.with_stack,
    )
    cprof = _run_cprofile(
        device, _short_decode, out_txt=out_dir / f'cprofile/{phase_name}_cprofile.txt', top_n=cfg.top_n,
    )
    comp = _dissect_decode_passes(
        ema_model, batcher, validate_fn, device=device, use_amp_bf16=use_amp, ask=ask, guidance=guidance,
        batch_size=prof_bsz, steps=prof_steps, seed=esample.DEFAULT_LEGALITY_SEED,
        full_steps=esample.DEFAULT_STEPS, decoding_order=decoding_order,
    )
    measured_sec = wall_ms / 1000.0
    judge_est_sec = min(measured_sec, (float(comp.get('judge_ms_per_team', 0.0)) * float(n_teams)) / 1000.0)
    decode_only_sec = max(0.0, measured_sec - judge_est_sec)
    team_scale = float(DEFAULT_FULL_LEGALITY_TEAMS) / float(n_teams)
    step_scale = float(esample.DEFAULT_STEPS) / float(cfg.legality_steps)
    projected_sec = (decode_only_sec * step_scale + judge_est_sec) * team_scale
    return {
        'teams_timed': n_teams,
        'steps_timed': int(cfg.legality_steps),
        'legality_batch': bsz,
        'profile_decode_batch': prof_bsz,
        'profile_decode_steps': prof_steps,
        'ask': ask,
        'guidance': float(guidance),
        'decoding_order': decoding_order,
        'illegal_share': float(leg_res['illegal_share']),
        'measured_wall_seconds': round(measured_sec, 3),
        'measured_cuda_event_seconds': round(cuda_ms / 1000.0, 3) if cuda_ms is not None else None,
        'sec_per_team': round(measured_sec / float(n_teams), 4),
        'projected_full_epoch_seconds': round(projected_sec, 2),
        'is_full_epoch_measured': bool(n_teams == DEFAULT_FULL_LEGALITY_TEAMS and cfg.legality_steps == esample.DEFAULT_STEPS),
        'memory': mem_stats,
        'component_breakdown': comp,
        'torch_profiler': torch_prof,
        'cprofile': cprof,
    }


def _profile_probe_phase(
    ema_model: torch.nn.Module,
    objective: eobj.EttinMdlmObjective,
    val_x: np.ndarray,
    val_w: np.ndarray,
    cfg: ProfileConfig,
    out_dir: Path,
) -> dict[str, Any]:
    device = objective.device
    mem_base = _reset_memory_stats(device)
    res, wall_ms, cuda_ms = _timed_block(
        device,
        lambda: objective.evaluate_constraint_probes(
            ema_model, val_x, val_w, max_teams=cfg.constraint_probe_teams, batch_size=cfg.val_batch,
        ),
    )
    mem_stats = _capture_memory_stats(device, out_dir / 'memory/probe_memory_summary.txt', baseline_counts=mem_base)
    n_timed = int(res.get('n_teams', 0))
    is_full = bool(
        not cfg.smoke
        and int(cfg.constraint_probe_teams) >= DEFAULT_CONSTRAINT_PROBE_TEAMS
        and n_timed >= min(DEFAULT_CONSTRAINT_PROBE_TEAMS, len(val_x))
    )
    measured_sec = wall_ms / 1000.0
    proj_sec = (
        measured_sec
        if (is_full or n_timed <= 0)
        else measured_sec * (float(DEFAULT_CONSTRAINT_PROBE_TEAMS) / float(n_timed))
    )
    return {
        'teams_timed': n_timed,
        'measured_wall_seconds': round(measured_sec, 3),
        'measured_cuda_event_seconds': round(cuda_ms / 1000.0, 3) if cuda_ms is not None else None,
        'projected_full_epoch_seconds': round(proj_sec, 3),
        'is_full_epoch_measured': is_full,
        'memory': mem_stats,
    }


def _ensure_populated_optimizer(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: ProfileConfig,
) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    """Ensure checkpoint timing saves a populated AdamW state even when `--phases checkpoint` runs standalone."""
    if optimizer.state:
        return model, optimizer
    ckpt_model = copy.deepcopy(model)
    spec = edata.ETTIN_SCALES[cfg.scale]
    ckpt_opt = etrain.build_optimizer(ckpt_model, lr=spec.peak_lr, weight_decay=0.01, beta2=0.98)
    for param in ckpt_model.parameters():
        if param.requires_grad:
            param.grad = torch.zeros_like(param)
    ckpt_opt.step()
    ckpt_opt.zero_grad(set_to_none=True)
    return ckpt_model, ckpt_opt


def _profile_checkpoint_phase(
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: ProfileConfig,
    out_dir: Path,
    *,
    device: torch.device,
) -> dict[str, Any]:
    ckpt_dir = out_dir / 'checkpoint_bench'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ema_path = ckpt_dir / 'profile_ema.pt'
    resume_path = ckpt_dir / 'profile_resume.pt'
    sel = etrain.TrainingSelection(best_metric='unguided_illegal_share', stop_metric='val_loss')
    ckpt_model, ckpt_opt = _ensure_populated_optimizer(model, optimizer, cfg)
    _, ema_ms, _ = _timed_block(
        device,
        lambda: eckpt.save_ema_checkpoint(
            ema_path, ema_model, scale=cfg.scale, init_mode=cfg.init_mode, epoch=1, step=1,
            best_epoch=1, best_val_loss=1.0, config=asdict(cfg),
            global_attn_every_n_layers=cfg.global_attn_every_n_layers,
        ),
    )
    _, res_ms, _ = _timed_block(
        device,
        lambda: eckpt.save_resume_state(
            resume_path, ckpt_model, ema_model, ckpt_opt, sel, epoch=1, step=1, curves=[],
            provenance={'scale': cfg.scale},
        ),
    )
    total_sec = (ema_ms + res_ms) / 1000.0
    ema_mb = ema_path.stat().st_size / (1024 ** 2) if ema_path.exists() else 0.0
    res_mb = resume_path.stat().st_size / (1024 ** 2) if resume_path.exists() else 0.0
    ema_path.unlink(missing_ok=True)
    resume_path.unlink(missing_ok=True)
    return {
        'ema_save_seconds': round(ema_ms / 1000.0, 3),
        'resume_save_seconds': round(res_ms / 1000.0, 3),
        'ema_size_mib': round(ema_mb, 2),
        'resume_size_mib': round(res_mb, 2),
        'measured_wall_seconds': round(total_sec, 3),
        'projected_full_epoch_seconds': round(total_sec, 3),
        'is_full_epoch_measured': True,
    }


def chunked_lm_head_ce_backward(
    model: torch.nn.Module,
    batch: edata.EttinBatch,
    *,
    mask_id: int,
    t_values: torch.Tensor,
    u_mask: torch.Tensor,
    use_amp_bf16: bool,
    loss_weighting: str,
    chunk_tokens: int = 2048,
    backbone_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> float:
    """Zero-recomputation chunked LM-head + float32 CE backward preserving exact tied-weight gradients."""
    device = batch.input_ids.device
    batch_size, seq_len = batch.input_ids.shape
    t_values = t_values.to(device=device, dtype=torch.float32)
    u_mask = u_mask.to(device=device, dtype=torch.float32)
    maskable = batch.labels != -100
    masked_mask = (u_mask < t_values.unsqueeze(1).expand(batch_size, seq_len)) & maskable
    noised_ids = torch.where(masked_mask, torch.full_like(batch.input_ids, int(mask_id)), batch.input_ids)
    eligible_count = float(max(int(maskable.sum().item()), 1))
    with eobj._amp_context(device, use_amp_bf16):
        hidden = (
            backbone_fn(noised_ids, batch.attention_mask)
            if backbone_fn is not None
            else model.model(input_ids=noised_ids, attention_mask=batch.attention_mask).last_hidden_state
        )
    h_masked = hidden[masked_mask]
    n_masked = int(h_masked.shape[0])
    if n_masked == 0:
        return 0.0
    labels_m = batch.labels[masked_mask]
    weights_m = eobj._loss_weights_grid(t_values, batch_size, seq_len, loss_weighting)[masked_mask]
    step = max(1, int(chunk_tokens))
    grad_chunks: list[torch.Tensor] = []
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    for start in range(0, n_masked, step):
        end = min(start + step, n_masked)
        h_c = h_masked[start:end].detach().requires_grad_(True)
        with eobj._amp_context(device, use_amp_bf16):
            logits_c = model.decoder(model.head(h_c))
        ce_c = F.cross_entropy(logits_c.float(), labels_m[start:end], reduction='none')
        loss_c = (ce_c * weights_m[start:end]).sum() / eligible_count
        loss_c.backward()
        total_loss = total_loss + loss_c.detach().float()
        assert h_c.grad is not None
        grad_chunks.append(h_c.grad)
    h_masked.backward(torch.cat(grad_chunks, dim=0))
    return float(total_loss.item())


def _is_oom_error(exc: BaseException) -> bool:
    oom_cls = getattr(torch, 'OutOfMemoryError', ())
    return (bool(oom_cls) and isinstance(exc, oom_cls)) or vram_tune._is_cuda_oom(exc)


def _sweep_failure_row(base: dict[str, Any], exc: BaseException) -> dict[str, Any]:
    if _is_oom_error(exc):
        return {**base, 'oom': True}
    return {**base, 'oom': False, 'error': f'{type(exc).__name__}: {exc}'}


def _benchmark_one_opt_variant(
    base_model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    cfg: ProfileConfig,
    *,
    device: torch.device,
    label: str,
    batch_size: int,
    weights_dtype: str,
    use_amp_bf16: bool,
    use_chunked_ce: bool,
    use_compile: bool,
    full_train_rows: int,
) -> dict[str, Any]:
    """Benchmark chunked LM-head CE and/or `torch.compile` at single-pass `batch_size` (no gradient accumulation)."""
    meta = {
        'label': label,
        'global_batch': int(batch_size),
        'micro_batch': int(batch_size),
        'grad_accum_steps': 1,
        'weights_dtype': weights_dtype,
        'amp_bf16': bool(use_amp_bf16),
        'chunked_ce': bool(use_chunked_ce),
        'compiled': bool(use_compile),
    }
    model: torch.nn.Module | None = None
    ema_model: torch.nn.Module | None = None
    optimizer: torch.optim.Optimizer | None = None
    compiled_backbone: Any = None
    try:
        model = copy.deepcopy(base_model).to(device=device, dtype=getattr(torch, weights_dtype)).train()
        ema_model = copy.deepcopy(model).eval()
        spec = edata.ETTIN_SCALES[cfg.scale]
        optimizer = etrain.build_optimizer(model, lr=spec.peak_lr, weight_decay=0.01, beta2=0.98)
        objective = eobj.EttinMdlmObjective(
            batcher,
            device=device,
            mask_mix=cfg.mask_mix,
            loss_weighting=cfg.loss_weighting,
            use_amp_bf16=use_amp_bf16,
            ce_chunk_tokens=0,
        )
        if use_compile and not use_chunked_ce:
            raise ValueError('use_compile=True requires use_chunked_ce=True in _benchmark_one_opt_variant')
        compiled_backbone = (
            torch.compile(lambda x, m: model.model(input_ids=x, attention_mask=m).last_hidden_state)
            if use_compile
            else None
        )
        rng = np.random.default_rng(cfg.seed + 60_001)
        mask_gen = torch.Generator(device=device).manual_seed(cfg.seed + 60_002)
        step_num = [0]

        def _one_step() -> None:
            sx, sw = etrain._tile_rows(train_x, train_w, batch_size)
            step_batch, _, _ = batcher.assemble(
                sx, sw, shuffle_slots=cfg.shuffle_slots, shuffle_moves=cfg.shuffle_moves,
                label_noise=edata.LABEL_NOISE_DEFAULT, ask_dropout=edata.ASK_DROPOUT_DEFAULT, rng=rng,
            )
            optimizer.zero_grad(set_to_none=True)
            if use_chunked_ce:
                draw = objective._draw_step_noise(
                    batch_size, int(step_batch.input_ids.shape[1]), generator=mask_gen, fixed_t=None,
                )
                loss_val = chunked_lm_head_ce_backward(
                    model, step_batch.to(device), mask_id=batcher.mask_id, t_values=draw.t, u_mask=draw.u,
                    use_amp_bf16=use_amp_bf16, loss_weighting=cfg.loss_weighting,
                    chunk_tokens=cfg.ce_chunk_tokens, backbone_fn=compiled_backbone,
                )
                if not math.isfinite(loss_val):
                    raise RuntimeError(f'Non-finite loss in variant {label}')
            else:
                res = objective.accumulate_step(
                    model, step_batch, micro_batch=batch_size, generator=mask_gen,
                    backward=True, track_strata=False,
                )
                if not res.finite:
                    raise RuntimeError(f'Non-finite loss in variant {label}')
            _ = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step_num[0] += 1
            etrain.update_ema(ema_model, model, step=step_num[0], decay=0.999)

        warmup = max(3 if use_compile else 1, int(cfg.train_warmup_steps))
        for _ in range(warmup):
            _one_step()
        mem_base = _reset_memory_stats(device)
        n_steps = max(1, int(cfg.train_timing_steps))
        _, wall_ms, _ = _timed_block(device, lambda: [_one_step() for _ in range(n_steps)])
        mem = _capture_memory_stats(device, baseline_counts=mem_base)
        ms_per_step = wall_ms / float(n_steps)
        full_steps = max(1, math.ceil(int(full_train_rows) / int(batch_size)))
        proj_sec = (ms_per_step * full_steps) / 1000.0
        return {
            **meta,
            'oom': False,
            'ms_per_step': round(ms_per_step, 2),
            'teams_per_sec': round(float(batch_size) * 1000.0 / max(ms_per_step, 1e-6), 1),
            'full_epoch_steps': int(full_steps),
            'projected_epoch_seconds': round(proj_sec, 1),
            'peak_alloc_mib': mem.get('peak_alloc_mib'),
            'peak_reserved_mib': mem.get('peak_reserved_mib'),
            'peak_reserved_pct': mem.get('peak_reserved_pct'),
        }
    except Exception as exc:
        return _sweep_failure_row(meta, exc)
    finally:
        model = ema_model = optimizer = compiled_backbone = None
        _cleanup_sweep_state(device, reset_dynamo=use_compile)


def _log_sweep_progress(row: dict[str, Any]) -> None:
    if row.get('oom'):
        status = 'OOM'
    elif row.get('error'):
        status = f"Error ({row['error'][:80]})"
    else:
        status = f"{row['projected_epoch_seconds']}s/ep ({row['ms_per_step']} ms/step)"
    print(f"[ettin_mdlm_profile] sweep {row['label']} batch={row['global_batch']}/{row['micro_batch']}: {status}", flush=True)


def _run_opt_sweep(
    base_model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    cfg: ProfileConfig,
    *,
    device: torch.device,
    use_amp: bool,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    full_tr = max(len(train_x), DEFAULT_FULL_TRAIN_ROWS) if not cfg.smoke else len(train_x)
    can_compile = device.type == 'cuda'
    amp_tag = 'BF16 mixed precision' if use_amp else 'FP32'
    chunk_tok = f'{int(cfg.ce_chunk_tokens):,}-token chunks'
    variants = [
        (f'Baseline full LM-head cross-entropy (eager, {amp_tag})', 64, 'float32', use_amp, False, False),
        (f'Baseline full LM-head cross-entropy (eager, {amp_tag})', 128, 'float32', use_amp, False, False),
        (f'Chunked LM-head cross-entropy ({chunk_tok}, eager, {amp_tag})', 64, 'float32', use_amp, True, False),
        (f'Chunked LM-head cross-entropy ({chunk_tok}, eager, {amp_tag})', 128, 'float32', use_amp, True, False),
        (f'Chunked LM-head cross-entropy ({chunk_tok}, eager, {amp_tag})', 256, 'float32', use_amp, True, False),
        (f'Chunked LM-head cross-entropy ({chunk_tok}, eager, {amp_tag})', 512, 'float32', use_amp, True, False),
    ]
    if can_compile:
        variants += [
            (f'Chunked LM-head cross-entropy ({chunk_tok}) + torch.compile ({amp_tag})', 64, 'float32', use_amp, True, True),
            (f'Chunked LM-head cross-entropy ({chunk_tok}) + torch.compile ({amp_tag})', 128, 'float32', use_amp, True, True),
            (f'Chunked LM-head cross-entropy ({chunk_tok}) + torch.compile ({amp_tag})', 256, 'float32', use_amp, True, True),
            (f'Chunked LM-head cross-entropy ({chunk_tok}) + torch.compile (pure BF16 weights)', 128, 'bfloat16', False, True, True),
            (f'Chunked LM-head cross-entropy ({chunk_tok}) + torch.compile (pure BF16 weights)', 256, 'bfloat16', False, True, True),
        ]
    rows: list[dict[str, Any]] = []
    for lbl, bsz, wdt, amp, chunk, comp in variants:
        row = _benchmark_one_opt_variant(
            base_model, batcher, train_x, train_w, cfg, device=device, label=lbl,
            batch_size=bsz, weights_dtype=wdt, use_amp_bf16=amp, use_chunked_ce=chunk,
            use_compile=comp, full_train_rows=full_tr,
        )
        rows.append(row)
        _log_sweep_progress(row)
        if on_row is not None:
            on_row(row)
    return rows


def _benchmark_one_train_variant(
    base_model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    cfg: ProfileConfig,
    *,
    device: torch.device,
    label: str,
    global_batch: int,
    micro_batch: int,
    weights_dtype: str,
    use_amp_bf16: bool,
    allow_tf32: bool,
    full_train_rows: int,
) -> dict[str, Any]:
    """Time one `(global_batch, micro_batch, precision)` training configuration cleanly with OOM/error guard."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32 if device.type == 'cuda' else False
    prev_cn = torch.backends.cudnn.allow_tf32 if device.type == 'cuda' else False
    meta: dict[str, Any] = {
        'label': label,
        'global_batch': int(global_batch),
        'micro_batch': int(micro_batch),
        'grad_accum_steps': max(1, math.ceil(int(global_batch) / int(micro_batch))),
        'weights_dtype': weights_dtype,
        'amp_bf16': bool(use_amp_bf16),
        'tf32': bool(allow_tf32) if device.type == 'cuda' else None,
        'compiled': False,
        'ce_chunk_tokens': int(cfg.ce_chunk_tokens),
    }
    model: torch.nn.Module | None = None
    ema_model: torch.nn.Module | None = None
    optimizer: torch.optim.Optimizer | None = None
    did_compile = False
    try:
        if device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
        model = copy.deepcopy(base_model).to(device=device, dtype=getattr(torch, weights_dtype)).train()
        ema_model = copy.deepcopy(model).eval()
        net_params = tuple(model.parameters())
        ema_params = tuple(ema_model.parameters())
        spec = edata.ETTIN_SCALES[cfg.scale]
        optimizer = etrain.build_optimizer(model, lr=spec.peak_lr, weight_decay=0.01, beta2=0.98)
        objective = eobj.EttinMdlmObjective(
            batcher,
            device=device,
            mask_mix=cfg.mask_mix,
            loss_weighting=cfg.loss_weighting,
            use_amp_bf16=use_amp_bf16,
            ce_chunk_tokens=cfg.ce_chunk_tokens,
        )
        use_pin = device.type == 'cuda' and torch.cuda.is_available()
        compile_info = eckpt.compile_model(
            model,
            device=device,
            enabled=cfg.compile_model,
            compile_lm_head_chunk=(cfg.compile_lm_head_chunk and cfg.ce_chunk_tokens > 0),
        )
        did_compile = bool(compile_info['compiled'])
        meta['compiled'] = did_compile
        rng = np.random.default_rng(cfg.seed + 50_001)
        mask_gen = torch.Generator(device=device).manual_seed(cfg.seed + 50_002)
        step_num = [0]

        def _one_step() -> None:
            sx, sw = etrain._tile_rows(train_x, train_w, global_batch)
            step_batch, _, _ = batcher.assemble(
                sx, sw, shuffle_slots=cfg.shuffle_slots, shuffle_moves=cfg.shuffle_moves,
                label_noise=edata.LABEL_NOISE_DEFAULT, ask_dropout=edata.ASK_DROPOUT_DEFAULT,
                rng=rng, pin_memory=use_pin,
            )
            optimizer.zero_grad(set_to_none=True)
            res = objective.accumulate_step(
                model, step_batch, micro_batch=micro_batch, generator=mask_gen,
                backward=True, track_strata=True, materialize_metrics=False,
            )
            if not res.finite:
                raise RuntimeError(f'Non-finite loss in variant {label}')
            _ = torch.nn.utils.clip_grad_norm_(net_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step_num[0] += 1
            etrain.update_ema(ema_model, model, step=step_num[0], decay=0.999, ema_params=ema_params, model_params=net_params)

        warmup = max(3 if did_compile else 1, int(cfg.train_warmup_steps))
        for _ in range(warmup):
            _one_step()
        mem_base = _reset_memory_stats(device)
        n_steps = max(1, int(cfg.train_timing_steps))
        _, wall_ms, _ = _timed_block(device, lambda: [_one_step() for _ in range(n_steps)])
        mem = _capture_memory_stats(device, baseline_counts=mem_base)
        ms_per_step = wall_ms / float(n_steps)
        full_steps = max(1, math.ceil(int(full_train_rows) / int(global_batch)))
        proj_sec = (ms_per_step * full_steps) / 1000.0
        return {
            **meta,
            'oom': False,
            'ms_per_step': round(ms_per_step, 2),
            'teams_per_sec': round(float(global_batch) * 1000.0 / max(ms_per_step, 1e-6), 1),
            'full_epoch_steps': int(full_steps),
            'projected_epoch_seconds': round(proj_sec, 1),
            'peak_alloc_mib': mem.get('peak_alloc_mib'),
            'peak_reserved_mib': mem.get('peak_reserved_mib'),
            'peak_reserved_pct': mem.get('peak_reserved_pct'),
        }
    except Exception as exc:
        return _sweep_failure_row(meta, exc)
    finally:
        if model is not None:
            eckpt.uncompile_model(model)
        model = ema_model = optimizer = None
        if device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cn
        _cleanup_sweep_state(device, reset_dynamo=did_compile)


def _run_train_sweeps(
    base_model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    cfg: ProfileConfig,
    *,
    device: torch.device,
    use_amp: bool,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    full_tr = max(len(train_x), DEFAULT_FULL_TRAIN_ROWS) if not cfg.smoke else len(train_x)
    amp_tag = 'FP32 weights + BF16 mixed precision' if use_amp else 'FP32 weights'
    specs: list[tuple[str, int, int, str, bool, bool]] = []
    for gb, mb in cfg.train_batch_sweep:
        accum_tag = (
            'no gradient accumulation'
            if gb == mb
            else f'{math.ceil(gb / mb)}x gradient accumulation (step batch {mb})'
        )
        specs.append((f'Batch size {gb} ({accum_tag}), {amp_tag}', gb, mb, 'float32', use_amp, cfg.tf32))
    if cfg.precision_sweep and device.type == 'cuda':
        specs.extend((
            ('Batch size 64 (no gradient accumulation), FP32 weights + BF16 mixed precision + TF32', 64, 64, 'float32', True, True),
            ('Batch size 64 (no gradient accumulation), pure BF16 weights', 64, 64, 'bfloat16', False, False),
            ('Batch size 128 (no gradient accumulation), pure BF16 weights', 128, 128, 'bfloat16', False, False),
            ('Batch size 64 (no gradient accumulation), FP32 weights + TF32', 64, 64, 'float32', False, True),
            ('Batch size 64 (no gradient accumulation), pure FP32 weights', 64, 64, 'float32', False, False),
        ))
    rows: list[dict[str, Any]] = []
    for label, gb, mb, wdt, amp, tf32 in specs:
        row = _benchmark_one_train_variant(
            base_model, batcher, train_x, train_w, cfg, device=device,
            label=label, global_batch=gb, micro_batch=mb, weights_dtype=wdt,
            use_amp_bf16=amp, allow_tf32=tf32, full_train_rows=full_tr,
        )
        rows.append(row)
        _log_sweep_progress(row)
        if on_row is not None:
            on_row(row)
    return rows


def _build_ranked_bottlenecks(phases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    phase_rows: list[dict[str, Any]] = []
    total_epoch_sec = 0.0
    for name in ALL_PHASES:
        if name not in phases:
            continue
        p = phases[name]
        sec = float(p.get('projected_full_epoch_seconds', p.get('measured_wall_seconds', 0.0)))
        total_epoch_sec += sec
        gpu_busy = ((p.get('torch_profiler') or {}).get('gpu_busy_from_trace') or {}).get('kernel_busy_pct')
        sync_pct = ((p.get('torch_profiler') or {}).get('host_device_sync') or {}).get('share_of_wall_pct')
        mem = p.get('memory') or {}
        phase_rows.append({
            'phase': name,
            'full_epoch_seconds': round(sec, 2),
            'measured_wall_seconds': p.get('measured_wall_seconds'),
            'is_full_epoch_measured': bool(p.get('is_full_epoch_measured', False)),
            'gpu_kernel_busy_pct': gpu_busy,
            'host_device_sync_pct': sync_pct,
            'peak_alloc_mib': mem.get('peak_alloc_mib'),
            'peak_reserved_pct': mem.get('peak_reserved_pct'),
            'mps_driver_alloc_mib': mem.get('driver_alloc_mib'),
        })
    for row in phase_rows:
        row['epoch_share_pct'] = round(100.0 * row['full_epoch_seconds'] / max(total_epoch_sec, 1e-6), 2)
    phase_rows.sort(key=lambda r: r['full_epoch_seconds'], reverse=True)

    component_rows: list[dict[str, Any]] = []
    for name, p in phases.items():
        phase_sec = float(p.get('projected_full_epoch_seconds', 0.0))
        comps = (p.get('component_breakdown') or {}).get('components') or {}
        for comp_name, info in comps.items():
            est_sec = phase_sec * float(info['share_pct']) / 100.0
            component_rows.append({
                'phase': name,
                'component': comp_name,
                'phase_share_pct': float(info['share_pct']),
                'est_full_epoch_seconds': round(est_sec, 2),
                'est_epoch_share_pct': round(100.0 * est_sec / max(total_epoch_sec, 1e-6), 2),
            })
    component_rows.sort(key=lambda r: r['est_full_epoch_seconds'], reverse=True)
    return {
        'projected_total_epoch_seconds': round(total_epoch_sec, 2),
        'projected_total_epoch_minutes': round(total_epoch_sec / 60.0, 2),
        'phases_ranked': phase_rows,
        'components_ranked': component_rows,
    }


def _sanitize_markdown_cell(text: str, *, max_len: int = 140) -> str:
    clean = ' '.join(str(text).split()).replace('|', '/').replace('`', "'")
    return clean if len(clean) <= max_len else clean[: max_len - 3] + '...'


def _format_train_sweep_markdown(sweep_rows: Sequence[dict[str, Any]]) -> list[str]:
    if not sweep_rows:
        return []
    out = [
        '',
        '## Training optimization, batch-size, and precision sweep',
        '',
        '| Variant | Batch size (global / step) | Steps per epoch | ms per step | Teams per second | Estimated train epoch (s) | Peak GPU memory |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for r in sweep_rows:
        b_str = f"{r['global_batch']}/{r['micro_batch']}"
        if r.get('oom'):
            out.append(f"| {r['label']} | `{b_str}` | — | OOM | — | — | OOM |")
            continue
        if r.get('error'):
            err_cell = _sanitize_markdown_cell(str(r['error']))
            out.append(f"| {r['label']} | `{b_str}` | — | Error | — | — | `{err_cell}` |")
            continue
        if r.get('peak_alloc_mib') is not None:
            vram = f"{r['peak_alloc_mib']:.0f} MiB allocated ({r['peak_reserved_pct']:.1f}% reserved GPU memory)"
        else:
            vram = 'n/a'
        out.append(
            f"| {r['label']} | `{b_str}` | {r['full_epoch_steps']:,} | {r['ms_per_step']:.1f} | "
            f"{r['teams_per_sec']:.1f} | {r['projected_epoch_seconds']:.1f} | {vram} |"
        )
    return out


def format_profile_markdown(receipt: dict[str, Any]) -> str:
    """Render a skim-ready Markdown bottleneck report from a `profile_receipt.json` dict."""
    summary = receipt['summary']
    acc = receipt.get('accelerator') or {}
    init_label = 'Pretrained' if receipt.get('init_mode', 'pretrained') == 'pretrained' else 'Random-init'
    val_strata_n = len(edata.VAL_STRATA_T)
    lines = [
        f"# {init_label} Ettin {receipt['scale'].upper()} Diagnostic Profile (`#620`)",
        '',
        f"- **Device:** `{receipt['device_name']}` (`{receipt['device']}`, `amp_bf16={receipt['amp_bf16']}`, "
        f"`torch={receipt['torch_version']}`)",
        f"- **Recipe:** `global_attn_every_n_layers={receipt['global_attn_every_n_layers']}`, "
        f"batch size `{receipt['batches']['global_batch']}` (step batch `{receipt['batches']['micro_batch']}`), "
        f"validation batch `{receipt['batches']['val_batch']}`, legality batch `{receipt['batches']['legality_batch']}`, "
        f"`ce_chunk_tokens={acc.get('ce_chunk_tokens', 0)}`, `torch_compile={acc.get('torch_compile', False)}`",
    ]
    if summary['phases_ranked']:
        lines += [
            f"- **Estimated full epoch (`{receipt['n_train']:,}` train / `{receipt['n_val']:,}` validation × {val_strata_n} / "
            f"`{DEFAULT_FULL_LEGALITY_TEAMS}` guided + `{DEFAULT_FULL_LEGALITY_TEAMS}` unguided {esample.DEFAULT_STEPS}-pass):** "
            f"**{summary['projected_total_epoch_seconds']:.1f} s ({summary['projected_total_epoch_minutes']:.2f} min)**",
            '',
            '## Ranked phase breakdown',
            '',
            '| Phase | Full-epoch estimate (s) | Epoch share | Measured | GPU kernel busy | Host-device sync | Peak GPU memory |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ]
        for row in summary['phases_ranked']:
            g_busy = f"{row['gpu_kernel_busy_pct']:.1f}%" if row['gpu_kernel_busy_pct'] is not None else 'n/a'
            s_pct = f"{row['host_device_sync_pct']:.1f}%" if row['host_device_sync_pct'] is not None else 'n/a'
            if row['peak_alloc_mib'] is not None:
                vram = f"{row['peak_alloc_mib']:.0f} MiB allocated ({row['peak_reserved_pct']:.1f}% reserved GPU memory)"
            elif row.get('mps_driver_alloc_mib') is not None:
                vram = f"{row['mps_driver_alloc_mib']:.0f} MiB (MPS)"
            else:
                vram = 'n/a'
            meas = 'exact' if row['is_full_epoch_measured'] else f"{row['measured_wall_seconds']}s sample"
            lines.append(
                f"| `{row['phase']}` | {row['full_epoch_seconds']:.1f} | {row['epoch_share_pct']:.1f}% | "
                f"{meas} | {g_busy} | {s_pct} | {vram} |"
            )
    if summary['components_ranked']:
        lines += [
            '',
            '## Ranked sub-component bottlenecks across one full epoch',
            '',
            '| Rank | Phase | Component | Share of phase | Estimated epoch (s) | Estimated epoch share |',
            '|---:|---|---|---:|---:|---:|',
        ]
        for idx, row in enumerate(summary['components_ranked'][:15], start=1):
            lines.append(
                f"| {idx} | `{row['phase']}` | `{row['component']}` | {row['phase_share_pct']:.1f}% | "
                f"{row['est_full_epoch_seconds']:.1f} | {row['est_epoch_share_pct']:.1f}% |"
            )
    lines.extend(_format_train_sweep_markdown(receipt.get('train_sweep') or ()))
    return '\n'.join(lines) + '\n'


def _resolve_profile_batches(
    cfg: ProfileConfig,
    *,
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    val_x: np.ndarray,
    val_w: np.ndarray,
    objective: eobj.EttinMdlmObjective,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[ProfileConfig, dict[str, Any] | None]:
    spec = edata.ETTIN_SCALES[cfg.scale]
    explicit_auto = cfg.auto_batch
    omitted = [
        name
        for name, val in (('micro_batch', cfg.micro_batch), ('val_batch', cfg.val_batch), ('legality_batch', cfg.legality_batch))
        if int(val) <= 0
    ]
    base_micro = int(cfg.micro_batch) if cfg.micro_batch > 0 else min(spec.default_micro_batch, cfg.global_batch)
    base_val = int(cfg.val_batch) if cfg.val_batch > 0 else etrain.DEFAULT_VAL_BATCH
    base_leg = int(cfg.legality_batch) if cfg.legality_batch > 0 else etrain.DEFAULT_LEGALITY_BATCH
    should_auto = (
        bool(cfg.phases)
        and ((explicit_auto is True) or (explicit_auto is None and device.type == 'cuda' and bool(omitted) and not cfg.smoke))
    )
    if not (should_auto and device.type == 'cuda'):
        return replace(cfg, micro_batch=base_micro, val_batch=base_val, legality_batch=base_leg), None
    tune_fields = tuple(omitted) if omitted else etrain.ALL_AUTOBATCH_FIELDS
    knobs = etrain.make_cuda_vram_knobs(
        model, batcher, train_x, train_w, val_x, val_w, objective=objective,
        global_batch=cfg.global_batch, base_micro_batch=base_micro, base_val_batch=base_val,
        base_legality_batch=base_leg, legality_teams=cfg.legality_teams, val_strata_t=cfg.val_strata_t,
        legality_ask=cfg.legality_ask, legality_guidance=cfg.legality_guidance,
        tune_fields=tune_fields, optimizer=optimizer, include_ema_overhead=False, include_optim_overhead=True,
    )
    report = vram_tune.autotune_cuda_batches(
        knobs, device=device, target_vram_frac=cfg.target_vram_frac, metadata={'global_batch': int(cfg.global_batch)},
    )
    tuned = report.to_receipt_dict()
    updated = replace(
        cfg,
        micro_batch=report.batch_for('micro_batch'),
        val_batch=report.batch_for('val_batch'),
        legality_batch=report.batch_for('legality_batch'),
    )
    return updated, tuned


def _open_validator(cfg: ProfileConfig, validate_fn: Callable[[str], str | None] | None):
    if validate_fn is not None:
        return validate_fn, None
    from showdown_validator import Validator

    val = Validator(showdown=Path(cfg.showdown_dir) if cfg.showdown_dir else None)
    return val, val


def _device_display_name(device: torch.device) -> str:
    if device.type == 'cuda':
        return str(torch.cuda.get_device_name(device))
    if device.type == 'mps':
        return 'Apple MPS'
    return 'CPU'


def _verify_cuda_chunked_ce_parity(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    batch: edata.EttinBatch,
    *,
    device: torch.device,
    use_amp_bf16: bool,
    loss_weighting: str,
    ce_chunk_tokens: int,
) -> dict[str, Any]:
    """Verify chunked LM-head CE matches full materialization on CUDA (`amp_bf16`) for loss, strata, & tied grads."""
    base = eckpt.unwrap_compiled_model(model)
    compile_chunk = eckpt.is_model_compiled(base)
    m_full = copy.deepcopy(base).to(device).train()
    m_chunk = copy.deepcopy(base).to(device).train()
    eckpt.enforce_model_invariants(m_full)
    eckpt.enforce_model_invariants(m_chunk)
    probe_chunk = max(1, min(int(ce_chunk_tokens), 512))
    if compile_chunk:
        eckpt.compile_model(
            m_chunk,
            device=device,
            enabled=True,
            compile_lm_head_chunk=(eckpt.get_compiled_chunk_head_ce(base) is not None),
        )

    obj_full = eobj.EttinMdlmObjective(
        batcher, device=device, loss_weighting=loss_weighting, use_amp_bf16=use_amp_bf16, ce_chunk_tokens=0,
    )
    obj_chunk = eobj.EttinMdlmObjective(
        batcher, device=device, loss_weighting=loss_weighting, use_amp_bf16=use_amp_bf16, ce_chunk_tokens=probe_chunk,
    )
    n_rows = int(batch.input_ids.shape[0])
    try:
        res_full = obj_full.accumulate_step(
            m_full, batch, micro_batch=n_rows, generator=torch.Generator(device=device).manual_seed(2026),
            backward=True, track_strata=True,
        )
        res_chunk = obj_chunk.accumulate_step(
            m_chunk, batch, micro_batch=n_rows, generator=torch.Generator(device=device).manual_seed(2026),
            backward=True, track_strata=True,
        )
    finally:
        eckpt.uncompile_model(m_chunk)
    scalar_diffs = {
        k: abs(float(res_full.metrics[k]) - float(res_chunk.metrics[k]))
        for k in ('loss', 'unweighted_ce', 'value_ce', 'pad_ce', 'value_weighted_loss', 'pad_weighted_loss')
    }
    max_stratum_diff = 0.0
    for sk, sv in res_full.metrics.get('by_stratum', {}).items():
        cv = res_chunk.metrics.get('by_stratum', {}).get(sk, {})
        max_stratum_diff = max(
            max_stratum_diff,
            abs(float(sv['value_ce']) - float(cv.get('value_ce', float('nan')))),
            abs(float(sv['pad_ce']) - float(cv.get('pad_ce', float('nan')))),
        )
    max_grad_diff = 0.0
    tied_grad_diff = 0.0
    sq_err_total = 0.0
    sq_ref_total = 0.0
    tied_sq_err = 0.0
    tied_sq_ref = 0.0
    for (name, p1), (_, p2) in zip(m_full.named_parameters(), m_chunk.named_parameters(), strict=True):
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None
        diff_f = (p1.grad.float() - p2.grad.float())
        gdiff = float(diff_f.abs().max().item())
        err2 = float(diff_f.pow(2).sum().item())
        ref2 = float(p1.grad.float().pow(2).sum().item())
        max_grad_diff = max(max_grad_diff, gdiff)
        sq_err_total += err2
        sq_ref_total += ref2
        if 'tok_embeddings' in name or 'decoder.weight' in name:
            tied_grad_diff = max(tied_grad_diff, gdiff)
            tied_sq_err += err2
            tied_sq_ref += ref2
    grad_l2_rel_diff = math.sqrt(sq_err_total) / max(math.sqrt(sq_ref_total), 1e-12)
    tied_grad_l2_rel_diff = math.sqrt(tied_sq_err) / max(math.sqrt(tied_sq_ref), 1e-12)
    del m_full, m_chunk
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    # Compiled Inductor bf16 fuses LayerNorm/GELU/RoPE differently from eager bf16 (7-bit mantissa ~0.008 ULP).
    compiled_bf16 = bool(compile_chunk and use_amp_bf16)
    scalar_limit = 2e-2 if compiled_bf16 else 1e-3
    stratum_limit = 5e-2 if compiled_bf16 else 1e-3
    abs_limit = 5e-1 if compiled_bf16 else (1e-1 if use_amp_bf16 else 1e-4)
    rel_limit = 2e-2 if compiled_bf16 else (5e-3 if use_amp_bf16 else 1e-4)
    passed = bool(
        res_full.finite and res_chunk.finite
        and max(scalar_diffs.values()) < scalar_limit
        and max_stratum_diff < stratum_limit
        and max_grad_diff < abs_limit
        and grad_l2_rel_diff < rel_limit
        and tied_grad_l2_rel_diff < rel_limit
    )
    if not passed:
        raise RuntimeError(
            f'CUDA chunked CE parity failed: scalar_diffs={scalar_diffs}, '
            f'max_stratum_diff={max_stratum_diff:.3e}, max_grad_diff={max_grad_diff:.3e}, '
            f'grad_l2_rel_diff={grad_l2_rel_diff:.3e}, tied_grad_l2_rel_diff={tied_grad_l2_rel_diff:.3e}'
        )
    return {
        'passed': passed,
        'compiled': bool(compile_chunk),
        'amp_bf16': bool(use_amp_bf16),
        'probe_chunk_tokens': int(probe_chunk),
        'max_scalar_diff': float(max(scalar_diffs.values())),
        'max_stratum_diff': float(max_stratum_diff),
        'max_grad_diff': float(max_grad_diff),
        'grad_l2_rel_diff': float(grad_l2_rel_diff),
        'tied_weight_grad_diff': float(tied_grad_diff),
        'tied_weight_grad_l2_rel_diff': float(tied_grad_l2_rel_diff),
    }


def _log_phase_done(name: str, rec: dict[str, Any]) -> None:
    print(
        f"[ettin_mdlm_profile] phase {name} done: measured={rec.get('measured_wall_seconds')}s "
        f"projected_epoch={rec.get('projected_full_epoch_seconds')}s",
        flush=True,
    )


def _run_selected_phases(
    cfg: ProfileConfig,
    *,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    init_state: dict[str, torch.Tensor],
    batcher: edata.EttinFastBatcher,
    objective: eobj.EttinMdlmObjective,
    train_x: np.ndarray,
    train_w: np.ndarray,
    val_x: np.ndarray,
    val_w: np.ndarray,
    val_callable: Callable[[str], str | None],
    out_dir: Path,
    device: torch.device,
    use_amp: bool,
) -> dict[str, dict[str, Any]]:
    phases_out: dict[str, dict[str, Any]] = {}
    full_tr = max(len(train_x), DEFAULT_FULL_TRAIN_ROWS) if not cfg.smoke else len(train_x)
    full_va = len(val_x)
    if 'train' in cfg.phases:
        phases_out['train'] = _profile_train_phase(
            model, ema_model, optimizer, batcher, objective, train_x, train_w, cfg, out_dir, full_train_rows=full_tr,
        )
        _log_phase_done('train', phases_out['train'])
        # Restore exact starting weights so validation, legality, and probes evaluate the unperturbed checkpoint.
        model.load_state_dict(init_state)
        ema_model.load_state_dict(init_state)
    if 'val' in cfg.phases:
        phases_out['val'] = _profile_val_phase(
            ema_model, batcher, objective, val_x, val_w, cfg, out_dir, full_val_rows=full_va,
        )
        _log_phase_done('val', phases_out['val'])
    if 'guided_legality' in cfg.phases:
        phases_out['guided_legality'] = _profile_legality_phase(
            ema_model, batcher, val_callable, cfg, out_dir, phase_name='guided_legality',
            ask=cfg.legality_ask, guidance=cfg.legality_guidance, device=device, use_amp=use_amp,
        )
        _log_phase_done('guided_legality', phases_out['guided_legality'])
    if 'unguided_legality' in cfg.phases:
        phases_out['unguided_legality'] = _profile_legality_phase(
            ema_model, batcher, val_callable, cfg, out_dir, phase_name='unguided_legality',
            ask=None, guidance=1.0, device=device, use_amp=use_amp,
        )
        _log_phase_done('unguided_legality', phases_out['unguided_legality'])
    if 'probe' in cfg.phases and cfg.constraint_probe_teams > 0:
        phases_out['probe'] = _profile_probe_phase(ema_model, objective, val_x, val_w, cfg, out_dir)
        _log_phase_done('probe', phases_out['probe'])
    if 'checkpoint' in cfg.phases:
        phases_out['checkpoint'] = _profile_checkpoint_phase(model, ema_model, optimizer, cfg, out_dir, device=device)
        _log_phase_done('checkpoint', phases_out['checkpoint'])
    return phases_out


def _write_profile_receipt(
    out_dir: Path,
    *,
    cfg: ProfileConfig,
    device: torch.device,
    use_amp: bool,
    tf32_flags: dict[str, bool],
    accelerator_meta: dict[str, Any],
    prov: dict[str, Any],
    data: dict[str, Any],
    n_train: int,
    n_val: int,
    vram_autotune: dict[str, Any] | None,
    t_start: float,
    phases_out: dict[str, dict[str, Any]],
    train_sweep: list[dict[str, Any]],
    bf16_parity: dict[str, Any] | None = None,
    chunked_ce_parity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        'passed': True,
        'scale': cfg.scale,
        'init_mode': cfg.init_mode,
        'device': device.type,
        'device_name': _device_display_name(device),
        'amp_bf16': bool(use_amp),
        'torch_version': str(torch.__version__),
        'cuda_tf32_matmul': bool(tf32_flags['tf32_matmul']) if device.type == 'cuda' else None,
        'accelerator': accelerator_meta,
        'bf16_parity': bf16_parity,
        'chunked_ce_parity': chunked_ce_parity,
        'global_attn_every_n_layers': cfg.global_attn_every_n_layers,
        'git_commit': prov['git_commit'],
        'table_sha256': data.get('sha256'),
        'n_train': int(n_train),
        'n_val': int(n_val),
        'batches': {
            'global_batch': int(cfg.global_batch),
            'micro_batch': int(cfg.micro_batch),
            'val_batch': int(cfg.val_batch),
            'legality_batch': int(cfg.legality_batch),
        },
        'vram_autotune': vram_autotune,
        'elapsed_seconds': round(time.perf_counter() - t_start, 2),
        'config': asdict(cfg),
        'phases': phases_out,
        'train_sweep': train_sweep,
        'summary': _build_ranked_bottlenecks(phases_out),
    }
    eckpt.atomic_write_json(out_dir / 'profile_receipt.json', receipt)
    (out_dir / 'profile_summary.md').write_text(format_profile_markdown(receipt))
    return receipt


def _run_cuda_parity_checks(
    net: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    cfg: ProfileConfig,
    *,
    device: torch.device,
    use_amp: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not (device.type == 'cuda' and use_amp):
        return None, None
    parity_x, parity_w = etrain._tile_rows(train_x, train_w, 8)
    parity_batch, _, _ = batcher.assemble(parity_x, parity_w)
    bf16_parity = eckpt.verify_cuda_bf16_parity(
        net, parity_batch.to(device), mask_id=batcher.mask_id, max_diff_limit=0.5,
    )
    chunked_ce_parity = (
        _verify_cuda_chunked_ce_parity(
            net, batcher, parity_batch, device=device, use_amp_bf16=use_amp,
            loss_weighting=cfg.loss_weighting, ce_chunk_tokens=cfg.ce_chunk_tokens,
        )
        if cfg.ce_chunk_tokens > 0
        else None
    )
    return bf16_parity, chunked_ce_parity


def run_profile(
    cfg: ProfileConfig,
    *,
    model: torch.nn.Module | None = None,
    tokenizer: Any = None,
    dataset: dict[str, Any] | None = None,
    validate_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    """Run the full standard diagnostic profiling suite and write `profile_receipt.json` + `profile_summary.md`."""
    t_start = time.perf_counter()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = eckpt.resolve_device(cfg.device)
    use_amp = eckpt.resolve_amp_bf16(cfg.amp_bf16, device)
    tf32_flags = eckpt.configure_cuda_accelerator(device, enable_tf32=cfg.tf32)
    tok = eckpt.load_tokenizer(cfg.scale) if tokenizer is None else tokenizer
    batcher = edata.EttinFastBatcher(tok)
    data = edata.load_214k_npz(Path(cfg.table_path)) if dataset is None else dataset
    train_x, train_w, val_x, val_w = data['train_x'], data['train_w'], data['val_x'], data['val_w']

    net = (
        eckpt.build_model(
            cfg.scale, init_mode=cfg.init_mode, seed=cfg.seed,
            grad_checkpointing=cfg.grad_checkpointing,
            global_attn_every_n_layers=cfg.global_attn_every_n_layers,
        )
        if model is None
        else model
    )
    eckpt.enforce_model_invariants(net, global_attn_every_n_layers=cfg.global_attn_every_n_layers)
    init_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net = net.to(device)
    ema_net = copy.deepcopy(net).eval()
    objective = eobj.EttinMdlmObjective(
        batcher,
        device=device,
        mask_mix=cfg.mask_mix,
        loss_weighting=cfg.loss_weighting,
        use_amp_bf16=use_amp,
        ce_chunk_tokens=cfg.ce_chunk_tokens,
    )
    spec = edata.ETTIN_SCALES[cfg.scale]
    optimizer = etrain.build_optimizer(net, lr=spec.peak_lr, weight_decay=0.01, beta2=0.98)

    cfg, vram_autotune = _resolve_profile_batches(
        cfg, model=net, batcher=batcher, train_x=train_x, train_w=train_w, val_x=val_x, val_w=val_w,
        objective=objective, optimizer=optimizer, device=device,
    )
    compile_info = eckpt.compile_model(
        net,
        device=device,
        enabled=cfg.compile_model,
        compile_lm_head_chunk=(cfg.compile_lm_head_chunk and cfg.ce_chunk_tokens > 0),
    )
    bf16_parity: dict[str, Any] | None = None
    chunked_ce_parity: dict[str, Any] | None = None
    owned_val = None
    try:
        if compile_info['compiled']:
            eckpt.compile_model(
                ema_net,
                device=device,
                enabled=True,
                compile_lm_head_chunk=(cfg.compile_lm_head_chunk and cfg.ce_chunk_tokens > 0),
            )
        bf16_parity, chunked_ce_parity = _run_cuda_parity_checks(
            net, batcher, train_x, train_w, cfg, device=device, use_amp=use_amp,
        )
        need_val_proc = any(p in cfg.phases for p in ('guided_legality', 'unguided_legality'))
        val_callable, owned_val = _open_validator(cfg, validate_fn) if need_val_proc else ((lambda _p: None), None)
        phases_out = _run_selected_phases(
            cfg, model=net, ema_model=ema_net, optimizer=optimizer, init_state=init_state, batcher=batcher,
            objective=objective, train_x=train_x, train_w=train_w, val_x=val_x, val_w=val_w,
            val_callable=val_callable, out_dir=out_dir, device=device, use_amp=use_amp,
        )
    finally:
        eckpt.uncompile_model(net)
        eckpt.uncompile_model(ema_net)
        if compile_info['compiled'] and hasattr(torch, '_dynamo'):
            torch._dynamo.reset()
        if owned_val is not None:
            owned_val.close()

    prov = eckpt.collect_provenance()
    use_pin = bool(device.type == 'cuda' and torch.cuda.is_available())
    accelerator_meta: dict[str, Any] = {
        'device': device.type,
        'amp_bf16': bool(use_amp),
        'tf32_matmul': bool(tf32_flags['tf32_matmul']),
        'tf32_cudnn': bool(tf32_flags['tf32_cudnn']),
        'fused_adamw': etrain.optimizer_uses_fused(optimizer),
        'foreach_ema': etrain.ema_uses_foreach(device),
        'pinned_memory': use_pin,
        'non_blocking_h2d': use_pin,
        'batch_prefetch': True,
        'batch_prefetch_scope': 'train_timing_and_profiler_only',
        'prefetch_batches': 2,
        'device_loss_accum': True,
        'val_cache': True,
        'sparse_masked_decode': True,
        'vectorized_decode_sampling': True,
        'ce_chunk_tokens': int(cfg.ce_chunk_tokens),
        'sdpa_unpadded_fast_path': eckpt.supports_unpadded_sdpa_fast_path(net),
        'torch_compile': bool(compile_info['compiled']),
        'torch_compile_reason': str(compile_info['reason']),
        'compile_lm_head_chunk': bool(compile_info['compile_lm_head_chunk']),
    }
    train_sweep: list[dict[str, Any]] = []

    def _save_receipt() -> dict[str, Any]:
        return _write_profile_receipt(
            out_dir, cfg=cfg, device=device, use_amp=use_amp, tf32_flags=tf32_flags,
            accelerator_meta=accelerator_meta, prov=prov, data=data, n_train=len(train_x),
            n_val=len(val_x), vram_autotune=vram_autotune, t_start=t_start,
            phases_out=phases_out, train_sweep=train_sweep,
            bf16_parity=bf16_parity, chunked_ce_parity=chunked_ce_parity,
        )

    if phases_out:
        _save_receipt()

    if cfg.train_batch_sweep or cfg.precision_sweep or cfg.opt_sweep:
        base_cpu = copy.deepcopy(net).to('cpu') if model is not None else net.to('cpu')
        base_cpu.load_state_dict(init_state)
        del net, ema_net, optimizer
        _cleanup_sweep_state(device)

        def _on_sweep_row(row: dict[str, Any]) -> None:
            train_sweep.append(row)
            _save_receipt()

        if cfg.train_batch_sweep or cfg.precision_sweep:
            _run_train_sweeps(base_cpu, batcher, train_x, train_w, cfg, device=device, use_amp=use_amp, on_row=_on_sweep_row)
        if cfg.opt_sweep:
            _run_opt_sweep(base_cpu, batcher, train_x, train_w, cfg, device=device, use_amp=use_amp, on_row=_on_sweep_row)

    return _save_receipt()


def _parse_phases(raw: str) -> tuple[str, ...]:
    if raw.strip().lower() in ('', 'none'):
        return ()
    picked = tuple(p.strip() for p in raw.split(',') if p.strip())
    bad = [p for p in picked if p not in ALL_PHASES]
    if bad:
        raise argparse.ArgumentTypeError(f'Unknown phase(s) {bad}; valid: {ALL_PHASES}')
    return picked


def _parse_batch_sweep(raw: str) -> tuple[tuple[int, int], ...]:
    if not raw.strip():
        return ()
    pairs: list[tuple[int, int]] = []
    for item in raw.split(','):
        tok = item.strip()
        if not tok:
            continue
        if ':' in tok:
            g_s, m_s = tok.split(':', 1)
            gb, mb = int(g_s), int(m_s)
        else:
            gb = mb = int(tok)
        if gb < 1 or mb < 1 or mb > gb or gb % mb != 0:
            raise argparse.ArgumentTypeError(
                f'Invalid batch spec {tok!r}; need 1 <= per-pass <= global and global % per-pass == 0'
            )
        pairs.append((gb, mb))
    return tuple(pairs)


def _default_table_path() -> Path:
    return Path.home() / 'Documents/code/vgc-team-generator-pilot/results/lossdata84_foul_play_ridge_214k.npz'


def _default_out_dir() -> Path:
    return Path.home() / 'vgc-data/ettin_17m_profile_620'


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Profile Pretrained Ettin MDLM with torch.profiler, CUDA events, memory stats, and cProfile (#620).')
    p.add_argument('--scale', choices=tuple(edata.ETTIN_SCALES), default='17m')
    p.add_argument('--init-mode', choices=('pretrained', 'random'), default='pretrained')
    p.add_argument('--table', default=str(_default_table_path()))
    p.add_argument('--out-dir', default=str(_default_out_dir()))
    p.add_argument('--device', default='auto')
    p.add_argument('--amp-bf16', action='store_true')
    p.add_argument('--tf32', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True, dest='compile_model')
    p.add_argument('--compile-lm-head-chunk', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--global-attn-every-n-layers', type=int, default=1)
    p.add_argument('--grad-checkpointing', action='store_true')
    p.add_argument('--global-batch', type=int, default=128)
    p.add_argument('--micro-batch', type=int, default=0)
    p.add_argument('--val-batch', type=int, default=0)
    p.add_argument('--legality-batch', type=int, default=0)
    p.add_argument('--auto-batch', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--target-vram-frac', type=float, default=vram_tune.DEFAULT_TARGET_VRAM_FRAC)
    p.add_argument('--loss-weighting', choices=eobj.LOSS_WEIGHTINGS, default='inv_t')
    p.add_argument('--shuffle-slots', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--shuffle-moves', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--val-shuffle-slots', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--train-warmup-steps', type=int, default=None)
    p.add_argument('--train-timing-steps', type=int, default=None)
    p.add_argument('--train-profile-steps', type=int, default=None)
    p.add_argument('--val-rows', type=int, default=None)
    p.add_argument('--val-profile-rows', type=int, default=None)
    p.add_argument('--val-profile-strata', type=int, default=None)
    p.add_argument('--legality-teams', type=int, default=None)
    p.add_argument('--legality-steps', type=int, default=None)
    p.add_argument('--profile-decode-steps', type=int, default=None)
    p.add_argument('--profile-decode-batch', type=int, default=0)
    p.add_argument('--constraint-probe-teams', type=int, default=None)
    p.add_argument('--phases', type=_parse_phases, default=ALL_PHASES)
    p.add_argument('--train-batch-sweep', type=_parse_batch_sweep, default=(),
                   help='Comma-separated batch sizes (e.g. 32,64,96,128 or 128:64 for global:per-pass) to time')
    p.add_argument('--precision-sweep', action='store_true',
                   help='Also time BF16 mixed precision + TF32, pure BF16 weights, FP32 + TF32, and pure FP32 on CUDA')
    p.add_argument('--opt-sweep', action='store_true',
                   help='Benchmark chunked 50k-vocab LM-head cross-entropy and CUDA torch.compile across batch sizes 64..512')
    p.add_argument('--ce-chunk-tokens', type=int, default=2048)
    p.add_argument('--showdown-dir', default=None)
    p.add_argument('--with-stack', action='store_true')
    p.add_argument('--top-n', type=int, default=20)
    p.add_argument('--smoke', action='store_true', help='Short repeatable preset for local MPS/CPU smoke profiling')
    p.add_argument('--seed', type=int, default=0)
    return p


def _pick(val: int | None, *, smoke: bool, smoke_default: int, full_default: int) -> int:
    return int(val) if val is not None else (smoke_default if smoke else full_default)


def _validate_positive_batch_args(args: argparse.Namespace) -> None:
    if int(args.global_batch) < 1:
        raise ValueError(f'--global-batch must be >= 1, got {args.global_batch}')
    if int(args.micro_batch) < 0 or int(args.micro_batch) > int(args.global_batch):
        raise ValueError(f'--micro-batch must be in [0, global_batch], got {args.micro_batch}')
    if int(args.val_batch) < 0 or int(args.legality_batch) < 0:
        raise ValueError('--val-batch and --legality-batch must be >= 0')
    if int(args.ce_chunk_tokens) < 1:
        raise ValueError(f'--ce-chunk-tokens must be >= 1, got {args.ce_chunk_tokens}')


def config_from_args(args: argparse.Namespace) -> ProfileConfig:
    _validate_positive_batch_args(args)
    s = bool(args.smoke)
    return ProfileConfig(
        scale=args.scale,
        init_mode=args.init_mode,
        table_path=str(args.table),
        out_dir=str(args.out_dir),
        device=str(args.device),
        amp_bf16=bool(args.amp_bf16),
        tf32=bool(args.tf32),
        compile_model=bool(args.compile_model),
        compile_lm_head_chunk=bool(args.compile_lm_head_chunk),
        global_attn_every_n_layers=args.global_attn_every_n_layers,
        grad_checkpointing=bool(args.grad_checkpointing),
        global_batch=int(args.global_batch),
        micro_batch=int(args.micro_batch),
        val_batch=int(args.val_batch),
        legality_batch=int(args.legality_batch),
        auto_batch=args.auto_batch,
        target_vram_frac=float(args.target_vram_frac),
        loss_weighting=str(args.loss_weighting),
        shuffle_slots=bool(args.shuffle_slots),
        shuffle_moves=bool(args.shuffle_moves),
        val_shuffle_slots=bool(args.val_shuffle_slots),
        train_warmup_steps=_pick(args.train_warmup_steps, smoke=s, smoke_default=1, full_default=2),
        train_timing_steps=_pick(args.train_timing_steps, smoke=s, smoke_default=3, full_default=12),
        train_profile_steps=_pick(args.train_profile_steps, smoke=s, smoke_default=2, full_default=4),
        val_rows=_pick(args.val_rows, smoke=s, smoke_default=64, full_default=0),
        val_profile_rows=_pick(args.val_profile_rows, smoke=s, smoke_default=32, full_default=256),
        val_profile_strata=_pick(args.val_profile_strata, smoke=s, smoke_default=2, full_default=2),
        legality_teams=_pick(args.legality_teams, smoke=s, smoke_default=4, full_default=esample.DEFAULT_LEGALITY_TEAMS),
        legality_steps=_pick(args.legality_steps, smoke=s, smoke_default=32, full_default=esample.DEFAULT_STEPS),
        profile_decode_steps=_pick(args.profile_decode_steps, smoke=s, smoke_default=8, full_default=16),
        profile_decode_batch=int(args.profile_decode_batch),
        constraint_probe_teams=_pick(args.constraint_probe_teams, smoke=s, smoke_default=16, full_default=64),
        phases=tuple(args.phases),
        train_batch_sweep=tuple(args.train_batch_sweep),
        precision_sweep=bool(args.precision_sweep),
        opt_sweep=bool(args.opt_sweep),
        ce_chunk_tokens=int(args.ce_chunk_tokens),
        showdown_dir=args.showdown_dir,
        with_stack=bool(args.with_stack),
        top_n=int(args.top_n),
        smoke=s,
        seed=int(args.seed),
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg = config_from_args(args)
    receipt = run_profile(cfg)
    print(format_profile_markdown(receipt), flush=True)
    print(f'[ettin_mdlm_profile] Receipt saved to {Path(cfg.out_dir) / "profile_receipt.json"}', flush=True)


if __name__ == '__main__':
    main()
