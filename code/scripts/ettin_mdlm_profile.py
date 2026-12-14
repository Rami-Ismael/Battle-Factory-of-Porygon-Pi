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

`--weights-mode-sweep` (`#629`) times the `ettin_mdlm_precision` weights modes against the float32 + bf16 autocast
baseline and `#620`'s unsafe bf16 arm, with an optimizer-time split and a copy-op table per arm
(`weights_mode_sweep` in the receipt, `traces/weights_mode_<arm>_trace.json`).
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
from pydantic import BaseModel, ConfigDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import cuda_vram_autotune as vram_tune
import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_data as edata
import ettin_mdlm_objective as eobj
import ettin_mdlm_precision as eprec
import ettin_mdlm_sample as esample
import ettin_mdlm_train as etrain
import masked_diffusion_text as diffusion_text
from phase_timer import DevicePhaseTimer, TotalsPhaseTimer, sync_device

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


class ProfileConfig(BaseModel):
    """Repeatable configuration for Ettin MDLM diagnostic profiling."""

    model_config = ConfigDict(frozen=True, extra='forbid')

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
    loss_weighting: str = 'weighted_ce'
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
    weights_mode_sweep: bool = False
    weights_mode_batch: int = 256
    weights_mode_reference_batch: int = 64
    ce_chunk_tokens: int = 2048
    masked_token_selection: str = eobj.DEFAULT_MASKED_TOKEN_SELECTION
    showdown_dir: str | None = None
    with_stack: bool = False
    top_n: int = 20
    smoke: bool = False
    seed: int = 0

    def with_updates(self, **updates: Any) -> ProfileConfig:
        """Return a new validated `ProfileConfig` with `updates` applied."""
        return type(self).model_validate({**self.model_dump(), **updates})


def _timed_block(device: torch.device, fn: Callable[[], Any]) -> tuple[Any, float, float | None]:
    """Run `fn()` returning `(result, wall_ms, cuda_event_ms_or_none)`."""
    sync_device(device)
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
    sync_device(device)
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
    watch: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Op tables for one profiled block; `watch` also lists every op whose name it accepts (`watched_ops`)."""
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
    watched = {'watched_ops': [r for r in rows if watch(r['name'])]} if watch is not None else {}
    return {
        **watched,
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
    watch: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    activities = [torch.profiler.ProfilerActivity.CPU]
    is_cuda = device.type == 'cuda'
    if is_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    sync_device(device)
    t0 = time.perf_counter()
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=with_stack,
    ) as prof:
        fn()
    sync_device(device)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    prof.export_chrome_trace(str(trace_path))
    return _summarize_torch_profiler(
        prof, wall_ms=wall_ms, trace_path=trace_path, top_n=top_n, is_cuda=is_cuda, watch=watch,
    )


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
    sync_device(device)
    t0 = time.perf_counter()
    pr.enable()
    try:
        fn()
    finally:
        pr.disable()
    sync_device(device)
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


_TRAIN_COMPONENT_KEYS: tuple[str, ...] = (
    'cpu_batch_assembly',
    'h2d_transfer',
    'noise_and_mask_prep',
    'modernbert_backbone_fwd',
    'lm_head_and_ce_fwd',
    'loss_sync_and_stratum_bucketing',
    'backward',
    'grad_clip_and_adamw',
    'ema_update',
)
_VAL_COMPONENT_KEYS: tuple[str, ...] = (
    'val_cache_lookup',
    'val_h2d_transfer',
    'val_model_fwd_and_ce',
)
_DECODE_COMPONENT_KEYS: tuple[str, ...] = (
    'decode_backbone_fwd',
    'decode_lm_head_and_cfg',
    'decode_vectorized_sampling',
    'decode_topk_scatter',
    'decode_d2h_and_showdown_judge',
)


def _measure_train_component_breakdown(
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
    """Measure synchronized per-component wall time across `n_steps` training steps via `objective.accumulate_step`."""
    device = objective.device
    model.train()
    net_params = tuple(model.parameters())
    ema_params = tuple(ema_model.parameters())
    use_pin = device.type == 'cuda' and torch.cuda.is_available()
    phase_timer = DevicePhaseTimer(device, initial_keys=_TRAIN_COMPONENT_KEYS)
    rng = np.random.default_rng(cfg.seed + 91_001)
    mask_gen = torch.Generator(device=objective.noise_device).manual_seed(cfg.seed + 91_002)
    step_count = max(1, int(n_steps))
    epoch_acc = eobj.LossAccumulator()
    for s_idx in range(step_count):
        sx, sw = etrain.tile_rows(train_x, train_w, cfg.global_batch)
        with phase_timer.span('cpu_batch_assembly'):
            step_batch, _, _ = batcher.assemble(
                sx, sw, shuffle_slots=cfg.shuffle_slots, shuffle_moves=cfg.shuffle_moves,
                label_noise=edata.LABEL_NOISE_DEFAULT, ask_dropout=edata.ASK_DROPOUT_DEFAULT,
                rng=rng, pin_memory=use_pin,
            )
        optimizer.zero_grad(set_to_none=True)
        res = objective.accumulate_step(
            model,
            step_batch,
            micro_batch=cfg.micro_batch,
            generator=mask_gen,
            acc=epoch_acc,
            backward=True,
            track_strata=True,
            materialize_metrics=False,
            timer=phase_timer,
        )
        if not res.finite:
            raise RuntimeError('Non-finite loss encountered during training dissection')
        with phase_timer.span('grad_clip_and_adamw'):
            _ = torch.nn.utils.clip_grad_norm_(net_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        with phase_timer.span('ema_update'):
            etrain.update_ema(
                ema_model, model, step=s_idx + 1, decay=0.999, ema_params=ema_params, model_params=net_params,
            )
    _ = epoch_acc.finalize()
    return {'steps': step_count, 'components': _component_shares(phase_timer.totals_ms)}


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
    mask_gen = torch.Generator(device=objective.noise_device).manual_seed(cfg.seed + 1002)
    step_counter = [0]

    def _run_steps(n_steps: int) -> None:
        acc = eobj.LossAccumulator()
        last_gn_t: torch.Tensor | None = None

        def _make_batch(_idx: int) -> edata.EttinBatch:
            sx, sw = etrain.tile_rows(train_x, train_w, cfg.global_batch)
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
        sync_device(device)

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
    comp = _measure_train_component_breakdown(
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
def _measure_val_component_breakdown(
    model: torch.nn.Module,
    objective: eobj.EttinMdlmObjective,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    batch_size: int,
    strata_t: Sequence[float],
    val_slots: bool,
    val_moves: bool,
    full_strata: int | None = None,
    timer: TotalsPhaseTimer | None = None,
) -> dict[str, Any]:
    """Measure cached validation phase breakdown via `objective.evaluate_val` and project to `full_strata`."""
    # Ensure static validation cache is warm, then time the steady-state lookup + H2D + forward/CE path.
    objective.prepare_val_cache(val_x, val_w, strata_t=strata_t, shuffle_slots=val_slots, shuffle_moves=val_moves)
    phase_timer: TotalsPhaseTimer = (
        DevicePhaseTimer(objective.device, initial_keys=_VAL_COMPONENT_KEYS)
        if timer is None
        else timer
    )
    objective.evaluate_val(
        model,
        val_x,
        val_w,
        batch_size=int(batch_size),
        strata_t=strata_t,
        shuffle_slots=val_slots,
        shuffle_moves=val_moves,
        timer=phase_timer,
    )
    totals = dict(phase_timer.totals_ms)
    n_strata = max(1, len(strata_t))
    target_strata = max(n_strata, int(full_strata) if full_strata is not None else n_strata)
    stratum_scale = float(target_strata) / float(n_strata)
    for key in ('val_h2d_transfer', 'val_model_fwd_and_ce'):
        totals[key] = totals.get(key, 0.0) * stratum_scale
    return {
        'rows': len(val_x),
        'strata': len(strata_t),
        'scaled_to_strata': target_strata,
        'components': _component_shares(totals),
    }


def _profile_val_phase(
    ema_model: torch.nn.Module,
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
    comp = _measure_val_component_breakdown(
        ema_model, objective, px, pw, batch_size=cfg.val_batch, strata_t=prof_strata,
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


@torch.no_grad()
def _measure_decode_component_breakdown(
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
    max_steps: int | None,
    seed: int,
    full_steps: int | None = None,
    decoding_order: str = 'confidence',
    timer: TotalsPhaseTimer | None = None,
) -> dict[str, Any]:
    """Measure decode phase breakdown via `esample.sample_ettin_mdlm` and project to `full_steps`."""
    esample.validate_decoding_order(decoding_order)
    was_training = model.training
    model.eval()
    phase_timer: TotalsPhaseTimer = (
        DevicePhaseTimer(device, initial_keys=_DECODE_COMPONENT_KEYS)
        if timer is None
        else timer
    )
    cond_row = torch.from_numpy(batcher.blank_canvas_ids(ask)).to(device)
    use_cfg = ask is not None and float(guidance) != 1.0
    uncond_row = torch.from_numpy(batcher.blank_canvas_ids(None)).to(device) if use_cfg else None
    row_seeds = [int(seed) + i for i in range(int(batch_size))]
    cond_batch = cond_row.unsqueeze(0).expand(int(batch_size), -1)
    uncond_batch = None if uncond_row is None else uncond_row.unsqueeze(0).expand(int(batch_size), -1)
    try:
        res = esample.sample_ettin_mdlm(
            model,
            cond_batch,
            batcher.slot_indices,
            mask_id=batcher.mask_id,
            canvas_uncond=uncond_batch,
            guidance=guidance,
            temperature=1.0,
            steps=int(steps),
            max_steps=max_steps,
            row_seeds=row_seeds,
            use_amp_bf16=use_amp_bf16,
            decoding_order=decoding_order,
            timer=phase_timer,
        )
        judge_ids = res.ids
        slot_idx = torch.as_tensor(batcher.slot_indices, dtype=torch.long, device=device)
        if bool((judge_ids.index_select(1, slot_idx) == batcher.mask_id).any().item()):
            uncond_fill = None
            if uncond_batch is not None:
                uncond_fill = uncond_batch.clone()
                uncond_fill[:, slot_idx] = judge_ids.index_select(1, slot_idx)
            judge_ids = esample.sample_ettin_mdlm(
                model,
                judge_ids,
                batcher.slot_indices,
                mask_id=batcher.mask_id,
                canvas_uncond=uncond_fill,
                guidance=guidance,
                temperature=1.0,
                steps=1,
                row_seeds=row_seeds,
                use_amp_bf16=use_amp_bf16,
                decoding_order=decoding_order,
                timer=None,
            ).ids
    finally:
        if was_training:
            model.train()

    blank_task = edata.make_blank_all6_task()
    built = diffusion_text.in_place_text(
        blank_task, ask, batcher.tokenizer, edata.TEXT_LIMIT, null_ask=batcher.null_ask,
    )
    with phase_timer.span('decode_d2h_and_showdown_judge'):
        esample.decode_and_judge_samples(judge_ids.cpu().numpy(), built, blank_task, batcher.tokenizer, validate_fn)

    totals = dict(phase_timer.totals_ms)
    dt_judge = totals.get('decode_d2h_and_showdown_judge', 0.0)
    steps_run = int(res.steps_run)
    target_steps = max(steps_run, int(full_steps) if full_steps is not None else int(steps))
    pass_scale = float(target_steps) / float(max(steps_run, 1))
    for key in (
        'decode_backbone_fwd',
        'decode_lm_head_and_cfg',
        'decode_vectorized_sampling',
        'decode_topk_scatter',
    ):
        totals[key] = totals.get(key, 0.0) * pass_scale
    return {
        'batch_size': int(batch_size),
        'steps': steps_run,
        'scaled_to_steps': int(target_steps),
        'decoding_order': decoding_order,
        'judge_ms_per_team': round(dt_judge / float(max(int(batch_size), 1)), 3),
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
            steps=int(cfg.legality_steps),
            max_steps=prof_steps,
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
    # Time every pass of the schedule, not the first `prof_steps`: in confidence order each pass scores
    # every still-masked slot, so early passes cost more than the run's average and would skew the split.
    comp = _measure_decode_component_breakdown(
        ema_model, batcher, validate_fn, device=device, use_amp_bf16=use_amp, ask=ask, guidance=guidance,
        batch_size=prof_bsz, steps=int(cfg.legality_steps), max_steps=None,
        seed=esample.DEFAULT_LEGALITY_SEED, full_steps=esample.DEFAULT_STEPS, decoding_order=decoding_order,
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
            best_epoch=1, best_val_loss=1.0, config=cfg.model_dump(),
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


def _sweep_failure_row(base: dict[str, Any], exc: BaseException) -> dict[str, Any]:
    if vram_tune.is_cuda_oom(exc):
        return {**base, 'oom': True}
    return {**base, 'oom': False, 'error': f'{type(exc).__name__}: {exc}'}


UNSAFE_BF16_REFERENCE_MODE = 'bf16_unsafe_reference'
_COPY_OP_NAMES: frozenset[str] = frozenset({'aten::copy_', 'aten::to', 'aten::_to_copy'})


class UnsafeBf16Reference(BaseModel):
    """`#620`'s "pure BF16 weights" arm, unchanged: bf16 weights, bf16 AdamW state, round to nearest (unsafe reference).

    `model.to(bfloat16)` casts parameters and floating buffers, `build_optimizer` keeps bf16 AdamW moments, the EMA
    is a bf16 `deepcopy`, and every update rounds to nearest. Kept only as the number the `#629` weights modes are
    timed against; not safe to train with. Same call surface as `ettin_mdlm_precision.WeightPrecision`.
    """

    model_config = ConfigDict(extra='forbid', arbitrary_types_allowed=True)

    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    params: tuple[torch.nn.Parameter, ...]
    mode: str = UNSAFE_BF16_REFERENCE_MODE

    @classmethod
    def build(cls, model: torch.nn.Module, *, lr: float, weight_decay: float, beta2: float) -> UnsafeBf16Reference:
        """Cast `model` to bf16 in place and build the bf16 AdamW over it."""
        model.to(dtype=torch.bfloat16)
        optimizer = etrain.build_optimizer(model, lr=lr, weight_decay=weight_decay, beta2=beta2)
        return cls(model=model, optimizer=optimizer, params=tuple(model.parameters()))

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.optimizer.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def clip_grad_norm(self, max_norm: float) -> torch.Tensor:
        return torch.nn.utils.clip_grad_norm_(self.params, max_norm)

    def step(self) -> None:
        self.optimizer.step()

    def update_ema(
        self,
        ema_model: torch.nn.Module,
        *,
        step: int,
        decay: float,
        ema_params: Sequence[torch.Tensor] | None = None,
    ) -> None:
        etrain.update_ema(
            ema_model, self.model, step=step, decay=decay, ema_params=ema_params, model_params=self.params,
        )

    def build_ema_model(self) -> torch.nn.Module:
        return copy.deepcopy(self.model).eval()


def _build_variant_precision(
    model: torch.nn.Module,
    *,
    weights_mode: str,
    device: torch.device,
    lr: float,
    seed: int,
) -> eprec.WeightPrecision | UnsafeBf16Reference:
    """Optimizer, clipping and EMA for one timed arm; the bf16 modes cast `model` (uncompiled, on device) in place."""
    if weights_mode == UNSAFE_BF16_REFERENCE_MODE:
        return UnsafeBf16Reference.build(model, lr=lr, weight_decay=0.01, beta2=0.98)
    mode = eprec.resolve_weights_mode(weights_mode, device)
    return eprec.build_weight_precision(model, mode=mode, lr=lr, weight_decay=0.01, beta2=0.98, seed=seed)


def _weights_mode_for_dtype(weights_dtype: str) -> str:
    """The `#620` sweeps declare arms by weights dtype: float32 is mode `fp32`, bfloat16 the unsafe reference."""
    if weights_dtype == 'float32':
        return 'fp32'
    if weights_dtype == 'bfloat16':
        return UNSAFE_BF16_REFERENCE_MODE
    raise ValueError(f'weights_dtype must be float32 or bfloat16, got {weights_dtype!r}')


def _no_span(_name: str) -> contextlib.AbstractContextManager[None]:
    return contextlib.nullcontext()


def _make_variant_step(
    model: torch.nn.Module,
    precision: eprec.WeightPrecision | UnsafeBf16Reference,
    ema_model: torch.nn.Module,
    objective: eobj.EttinMdlmObjective,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    cfg: ProfileConfig,
    *,
    global_batch: int,
    micro_batch: int,
    track_strata: bool,
    seed: int,
    label: str,
) -> Callable[..., None]:
    """One training step as `_train_one_epoch` runs it; pass a `DevicePhaseTimer` to split it into timed spans."""
    device = objective.device
    use_pin = device.type == 'cuda' and torch.cuda.is_available()
    rng = np.random.default_rng(seed)
    mask_gen = torch.Generator(device=objective.noise_device).manual_seed(seed + 1)
    ema_params = tuple(ema_model.parameters())
    step_num = [0]

    def _one_step(timer: DevicePhaseTimer | None = None) -> None:
        span = timer.span if timer is not None else _no_span
        with span('batch_assembly'):
            sx, sw = etrain.tile_rows(train_x, train_w, global_batch)
            step_batch, _, _ = batcher.assemble(
                sx, sw, shuffle_slots=cfg.shuffle_slots, shuffle_moves=cfg.shuffle_moves,
                label_noise=edata.LABEL_NOISE_DEFAULT, ask_dropout=edata.ASK_DROPOUT_DEFAULT,
                rng=rng, pin_memory=use_pin,
            )
        with span('forward_backward'):
            precision.zero_grad(set_to_none=True)
            res = objective.accumulate_step(
                model, step_batch, micro_batch=micro_batch, generator=mask_gen,
                backward=True, track_strata=track_strata, materialize_metrics=False,
            )
        if not res.finite:
            raise RuntimeError(f'Non-finite loss in variant {label}')
        with span('optimizer'):
            precision.clip_grad_norm(1.0)
            precision.step()
            precision.zero_grad(set_to_none=True)
            step_num[0] += 1
            precision.update_ema(ema_model, step=step_num[0], decay=0.999, ema_params=ema_params)

    return _one_step


def _is_copy_op(name: str) -> bool:
    """`aten::copy_`, `aten::to`, `aten::_to_copy`, and CUDA kernels such as `bfloat16_copy_kernel_cuda`."""
    return name in _COPY_OP_NAMES or 'copy_kernel' in name


def _copy_op_summary(torch_prof: dict[str, Any], *, n_steps: int) -> dict[str, Any]:
    """Per-step CUDA time and call counts of the copy ops in `torch_prof['watched_ops']`.

    `aten::*` rows use CUDA time including child kernels (`aten::to` contains `aten::_to_copy`, which contains
    `aten::copy_`, so the three overlap); kernel rows use their own CUDA time. CUDA times are None off CUDA.
    """
    is_cuda = torch_prof.get('total_self_cuda_ms') is not None
    rows = torch_prof.get('watched_ops') or []
    groups: dict[str, tuple[Callable[[str], bool], str]] = {
        'aten_copy': (lambda n: n == 'aten::copy_', 'cuda_total_ms'),
        'aten_to': (lambda n: n == 'aten::to', 'cuda_total_ms'),
        'aten_to_copy': (lambda n: n == 'aten::_to_copy', 'cuda_total_ms'),
        'copy_kernel': (lambda n: 'copy_kernel' in n and not n.startswith('aten::'), 'self_cuda_ms'),
        'bfloat16_copy_kernel': (lambda n: 'bfloat16_copy_kernel' in n, 'self_cuda_ms'),
    }
    summary: dict[str, Any] = {
        'total_cuda_ms_per_step': round(float(torch_prof['total_self_cuda_ms']) / n_steps, 3) if is_cuda else None,
    }
    for key, (matches, time_key) in groups.items():
        picked = [r for r in rows if matches(r['name'])]
        cuda_ms = sum(float(r[time_key]) for r in picked) / n_steps
        summary[f'{key}_cuda_ms_per_step'] = round(cuda_ms, 3) if is_cuda else None
        summary[f'{key}_calls_per_step'] = round(sum(int(r['count']) for r in picked) / n_steps, 2)
    return summary


def _measure_variant_detail(
    one_step: Callable[..., None],
    cfg: ProfileConfig,
    *,
    device: torch.device,
    trace_path: Path,
) -> dict[str, Any]:
    """Synchronized forward/backward vs optimizer split, then a `torch.profiler` copy-op table, on separate steps."""
    n_steps = max(1, int(cfg.train_profile_steps))
    timer = DevicePhaseTimer(device)
    for _ in range(n_steps):
        one_step(timer)
    torch_prof = _run_torch_profiler(
        device, lambda: [one_step() for _ in range(n_steps)], trace_path=trace_path,
        top_n=cfg.top_n, with_stack=cfg.with_stack, watch=_is_copy_op,
    )
    split = {
        name: round(timer.totals_ms.get(name, 0.0) / n_steps, 3)
        for name in ('batch_assembly', 'forward_backward', 'optimizer')
    }
    return {
        'detail_steps': n_steps,
        'synchronized_split_ms_per_step': split,
        'optimizer_ms_per_step': split['optimizer'],
        'copy_ops': _copy_op_summary(torch_prof, n_steps=n_steps),
        'torch_profiler': torch_prof,
    }


def _run_train_variant_benchmark(
    base_model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    cfg: ProfileConfig,
    *,
    device: torch.device,
    meta: dict[str, Any],
    global_batch: int,
    micro_batch: int,
    weights_mode: str,
    use_amp_bf16: bool,
    ce_chunk_tokens: int,
    compile_model: bool,
    compile_lm_head_chunk: bool,
    track_strata: bool,
    allow_tf32: bool | None,
    seed_offset: int,
    full_train_rows: int,
    detail_trace_path: Path | None = None,
) -> dict[str, Any]:
    """Time one training variant through `EttinMdlmObjective.accumulate_step` and `eckpt.compile_model`.

    Optimizer, clipping and EMA come from `_build_variant_precision(weights_mode)`. With `detail_trace_path`,
    `_measure_variant_detail` adds the optimizer split and copy-op table from steps after the timed ones.
    """
    prev_mm = torch.backends.cuda.matmul.allow_tf32 if device.type == 'cuda' else False
    prev_cn = torch.backends.cudnn.allow_tf32 if device.type == 'cuda' else False
    meta['weights_mode'] = weights_mode
    model: torch.nn.Module | None = None
    ema_model: torch.nn.Module | None = None
    precision: eprec.WeightPrecision | UnsafeBf16Reference | None = None
    did_compile = False
    try:
        if device.type == 'cuda' and allow_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
        model = copy.deepcopy(base_model).to(device=device).train()
        spec = edata.ETTIN_SCALES[cfg.scale]
        precision = _build_variant_precision(
            model, weights_mode=weights_mode, device=device, lr=spec.peak_lr, seed=cfg.seed + seed_offset + 2,
        )
        ema_model = precision.build_ema_model()
        objective = eobj.EttinMdlmObjective(
            batcher,
            device=device,
            mask_mix=cfg.mask_mix,
            loss_weighting=cfg.loss_weighting,
            use_amp_bf16=use_amp_bf16,
            ce_chunk_tokens=ce_chunk_tokens,
            masked_token_selection=cfg.masked_token_selection,
        )
        compile_info = eckpt.compile_model(
            model,
            device=device,
            enabled=compile_model,
            compile_lm_head_chunk=(compile_lm_head_chunk and ce_chunk_tokens > 0),
        )
        did_compile = bool(compile_info['compiled'])
        meta['compiled'] = did_compile
        one_step = _make_variant_step(
            model, precision, ema_model, objective, batcher, train_x, train_w, cfg,
            global_batch=global_batch, micro_batch=micro_batch, track_strata=track_strata,
            seed=cfg.seed + seed_offset, label=str(meta['label']),
        )
        warmup = max(3 if did_compile else 1, int(cfg.train_warmup_steps))
        for _ in range(warmup):
            one_step()
        mem_base = _reset_memory_stats(device)
        n_steps = max(1, int(cfg.train_timing_steps))
        _, wall_ms, _ = _timed_block(device, lambda: [one_step() for _ in range(n_steps)])
        mem = _capture_memory_stats(device, baseline_counts=mem_base)
        ms_per_step = wall_ms / float(n_steps)
        full_steps = max(1, math.ceil(int(full_train_rows) / int(global_batch)))
        proj_sec = (ms_per_step * full_steps) / 1000.0
        row = {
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
        if detail_trace_path is not None:
            row.update(_measure_variant_detail(one_step, cfg, device=device, trace_path=detail_trace_path))
        return row
    except Exception as exc:
        return _sweep_failure_row(meta, exc)
    finally:
        if model is not None:
            eckpt.uncompile_model(model)
        model = ema_model = precision = None
        if device.type == 'cuda' and allow_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cn
        _cleanup_sweep_state(device, reset_dynamo=did_compile)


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
    meta: dict[str, Any] = {
        'label': label,
        'global_batch': int(batch_size),
        'micro_batch': int(batch_size),
        'grad_accum_steps': 1,
        'weights_dtype': weights_dtype,
        'amp_bf16': bool(use_amp_bf16),
        'chunked_ce': bool(use_chunked_ce),
        'compiled': False,
    }
    return _run_train_variant_benchmark(
        base_model, batcher, train_x, train_w, cfg,
        device=device, meta=meta, global_batch=batch_size, micro_batch=batch_size,
        weights_mode=_weights_mode_for_dtype(weights_dtype), use_amp_bf16=use_amp_bf16,
        ce_chunk_tokens=(cfg.ce_chunk_tokens if use_chunked_ce else 0),
        compile_model=use_compile, compile_lm_head_chunk=(cfg.compile_lm_head_chunk and use_chunked_ce),
        track_strata=False, allow_tf32=None, seed_offset=60_001, full_train_rows=full_train_rows,
    )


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
            (f'Chunked LM-head cross-entropy ({chunk_tok}) + torch.compile (bf16 weights, bf16 AdamW state, round to nearest: unsafe reference)', 128, 'bfloat16', False, True, True),
            (f'Chunked LM-head cross-entropy ({chunk_tok}) + torch.compile (bf16 weights, bf16 AdamW state, round to nearest: unsafe reference)', 256, 'bfloat16', False, True, True),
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
    return _run_train_variant_benchmark(
        base_model, batcher, train_x, train_w, cfg,
        device=device, meta=meta, global_batch=global_batch, micro_batch=micro_batch,
        weights_mode=_weights_mode_for_dtype(weights_dtype), use_amp_bf16=use_amp_bf16,
        ce_chunk_tokens=cfg.ce_chunk_tokens, compile_model=cfg.compile_model,
        compile_lm_head_chunk=cfg.compile_lm_head_chunk, track_strata=True,
        allow_tf32=allow_tf32, seed_offset=50_001, full_train_rows=full_train_rows,
    )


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
            ('Batch size 64 (no gradient accumulation), bf16 weights, bf16 AdamW state, round to nearest (unsafe reference)', 64, 64, 'bfloat16', False, False),
            ('Batch size 128 (no gradient accumulation), bf16 weights, bf16 AdamW state, round to nearest (unsafe reference)', 128, 128, 'bfloat16', False, False),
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


WEIGHTS_MODE_ARM_LABELS: dict[str, str] = {
    'fp32': 'float32 weights + bf16 autocast (baseline)',
    UNSAFE_BF16_REFERENCE_MODE: 'bf16 weights, bf16 AdamW state, round to nearest (unsafe reference)',
    'bf16_master': 'bf16 weights + float32 master weights',
    'bf16_sr': 'bf16 weights + stochastic rounding',
}
# The baseline runs first and last in each group so drift within the process is visible.
WEIGHTS_MODE_SWEEP_ORDER: tuple[str, ...] = ('fp32', UNSAFE_BF16_REFERENCE_MODE, 'bf16_master', 'bf16_sr', 'fp32')
_PRODUCTION_STACK = 'compiled model + chunked LM-head cross-entropy'
_REFERENCE_STACK = 'eager model + full LM-head cross-entropy (#620 setup)'


def _weights_mode_arm_label(weights_mode: str, *, baseline_amp: bool, repeat: bool) -> str:
    if weights_mode != 'fp32':
        return WEIGHTS_MODE_ARM_LABELS[weights_mode]
    weights = 'float32 weights + bf16 autocast' if baseline_amp else 'float32 weights'
    return f"{weights} (baseline{', repeated last' if repeat else ''})"


def _benchmark_one_weights_mode_arm(
    base_model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    cfg: ProfileConfig,
    *,
    device: torch.device,
    weights_mode: str,
    batch_size: int,
    production_stack: bool,
    baseline_amp: bool,
    repeat: bool,
    out_dir: Path,
    full_train_rows: int,
) -> dict[str, Any]:
    """Time one `#629` arm at `batch_size` (no gradient accumulation); only the float32 baseline uses autocast."""
    use_amp = bool(baseline_amp and weights_mode == 'fp32')
    stack_slug = 'compiled_chunked_ce' if production_stack else 'eager_full_ce'
    slug = f"b{batch_size}_{stack_slug}_{weights_mode}{'_repeat' if repeat else ''}"
    meta: dict[str, Any] = {
        'label': _weights_mode_arm_label(weights_mode, baseline_amp=baseline_amp, repeat=repeat),
        'stack': _PRODUCTION_STACK if production_stack else _REFERENCE_STACK,
        'global_batch': int(batch_size),
        'micro_batch': int(batch_size),
        'grad_accum_steps': 1,
        'weights_dtype': 'float32' if weights_mode == 'fp32' else 'bfloat16',
        'amp_bf16': use_amp,
        'chunked_ce': bool(production_stack),
        'compiled': False,
        'repeat': bool(repeat),
    }
    return _run_train_variant_benchmark(
        base_model, batcher, train_x, train_w, cfg,
        device=device, meta=meta, global_batch=batch_size, micro_batch=batch_size,
        weights_mode=weights_mode, use_amp_bf16=use_amp,
        ce_chunk_tokens=(cfg.ce_chunk_tokens if production_stack else 0),
        compile_model=bool(production_stack and cfg.compile_model),
        compile_lm_head_chunk=bool(production_stack and cfg.compile_lm_head_chunk),
        track_strata=False, allow_tf32=None, seed_offset=70_001, full_train_rows=full_train_rows,
        detail_trace_path=out_dir / 'traces' / f'weights_mode_{slug}_trace.json',
    )


def _run_weights_mode_sweep(
    base_model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    cfg: ProfileConfig,
    *,
    device: torch.device,
    out_dir: Path,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """`#629`: time every weights mode in `WEIGHTS_MODE_SWEEP_ORDER` at the production and `#620` batch sizes.

    Every arm draws the same batches and masks (one seed offset). Speedup is the first baseline row's ms per
    step over the arm's, within the same batch size and model setup.
    """
    full_tr = max(len(train_x), DEFAULT_FULL_TRAIN_ROWS) if not cfg.smoke else len(train_x)
    baseline_amp = bool(device.type == 'cuda' and torch.cuda.is_bf16_supported())
    groups = [
        (int(batch), production)
        for batch, production in ((cfg.weights_mode_batch, True), (cfg.weights_mode_reference_batch, False))
        if int(batch) > 0
    ]
    rows: list[dict[str, Any]] = []
    for batch_size, production in groups:
        first_baseline_ms: float | None = None
        for position, weights_mode in enumerate(WEIGHTS_MODE_SWEEP_ORDER):
            row = _benchmark_one_weights_mode_arm(
                base_model, batcher, train_x, train_w, cfg, device=device, weights_mode=weights_mode,
                batch_size=batch_size, production_stack=production, baseline_amp=baseline_amp,
                repeat=(weights_mode == 'fp32' and position > 0), out_dir=out_dir, full_train_rows=full_tr,
            )
            ms = row.get('ms_per_step')
            if position == 0:
                first_baseline_ms = ms
            row['speedup_vs_first_baseline'] = (
                round(float(first_baseline_ms) / float(ms), 3) if first_baseline_ms and ms else None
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


def _fmt_cell(value: float | None, spec: str, *, suffix: str = '') -> str:
    return 'n/a' if value is None else f'{value:{spec}}{suffix}'


def _format_weights_mode_sweep_markdown(sweep_rows: Sequence[dict[str, Any]]) -> list[str]:
    if not sweep_rows:
        return []
    out = [
        '',
        '## Weight precision sweep (`#629`)',
        '',
        'All arms train on the same batches in one process on one GPU, with no gradient accumulation. The baseline '
        'runs first and last at each batch size, so drift within the process shows. Speedup compares against the '
        'first baseline row at the same batch size and model setup. Optimizer time covers gradient clipping, the '
        'AdamW step and the EMA update, timed with device synchronization on separate steps; the `aten::copy_` '
        'columns come from `torch.profiler` on further separate steps, and neither adds time to ms per step.',
        '',
        '| Arm | Batch size, model setup | ms per step | Projected train epoch (s) | Teams per second '
        '| Speedup vs first baseline | Optimizer ms per step | `aten::copy_` CUDA ms per step '
        '| `aten::copy_` calls per step |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in sweep_rows:
        stack = str(r['stack'])
        if r.get('chunked_ce') and not r.get('compiled') and not (r.get('oom') or r.get('error')):
            stack = stack.replace('compiled model', 'eager model (torch.compile skipped)')
        setup = f"{r['global_batch']}, {stack}"
        if r.get('oom') or r.get('error'):
            status = 'OOM' if r.get('oom') else f"Error: `{_sanitize_markdown_cell(str(r['error']))}`"
            out.append(f"| {r['label']} | {setup} | {status} | — | — | — | — | — | — |")
            continue
        copy_ops = r.get('copy_ops') or {}
        out.append(
            f"| {r['label']} | {setup} | {r['ms_per_step']:.1f} | {r['projected_epoch_seconds']:.1f} | "
            f"{r['teams_per_sec']:.1f} | {_fmt_cell(r.get('speedup_vs_first_baseline'), '.3f', suffix='×')} | "
            f"{_fmt_cell(r.get('optimizer_ms_per_step'), '.1f')} | "
            f"{_fmt_cell(copy_ops.get('aten_copy_cuda_ms_per_step'), '.2f')} | "
            f"{_fmt_cell(copy_ops.get('aten_copy_calls_per_step'), '.1f')} |"
        )
    return out


def format_profile_markdown(receipt: dict[str, Any]) -> str:
    """Render a skim-ready Markdown bottleneck report from a `profile_receipt.json` dict."""
    summary = receipt['summary']
    acc = receipt.get('accelerator') or {}
    init_label = 'Pretrained' if receipt.get('init_mode', 'pretrained') == 'pretrained' else 'Random-init'
    val_strata_n = len(edata.VAL_STRATA_T)
    selection = str(acc.get('masked_token_selection', eobj.DEFAULT_MASKED_TOKEN_SELECTION))
    selection_label = eobj.MASKED_TOKEN_SELECTION_DESCRIPTIONS.get(selection, selection)
    lines = [
        f"# {init_label} Ettin {receipt['scale'].upper()} Diagnostic Profile (`#620`)",
        '',
        f"- **Device:** `{receipt['device_name']}` (`{receipt['device']}`, `amp_bf16={receipt['amp_bf16']}`, "
        f"`torch={receipt['torch_version']}`)",
        f"- **Recipe:** `global_attn_every_n_layers={receipt['global_attn_every_n_layers']}`, "
        f"batch size `{receipt['batches']['global_batch']}` (step batch `{receipt['batches']['micro_batch']}`), "
        f"validation batch `{receipt['batches']['val_batch']}`, legality batch `{receipt['batches']['legality_batch']}`, "
        f"`ce_chunk_tokens={acc.get('ce_chunk_tokens', 0)}`, `torch_compile={acc.get('torch_compile', False)}`, "
        f'masked tokens found by {selection_label}',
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
    lines.extend(_format_weights_mode_sweep_markdown(receipt.get('weights_mode_sweep') or ()))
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
        return cfg.with_updates(micro_batch=base_micro, val_batch=base_val, legality_batch=base_leg), None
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
    updated = cfg.with_updates(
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
    masked_token_selection: str = eobj.DEFAULT_MASKED_TOKEN_SELECTION,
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
        masked_token_selection=masked_token_selection,
    )
    obj_chunk = eobj.EttinMdlmObjective(
        batcher, device=device, loss_weighting=loss_weighting, use_amp_bf16=use_amp_bf16, ce_chunk_tokens=probe_chunk,
        masked_token_selection=masked_token_selection,
    )
    n_rows = int(batch.input_ids.shape[0])
    try:
        res_full = obj_full.accumulate_step(
            m_full, batch, micro_batch=n_rows, generator=torch.Generator(device=obj_full.noise_device).manual_seed(2026),
            backward=True, track_strata=True,
        )
        res_chunk = obj_chunk.accumulate_step(
            m_chunk, batch, micro_batch=n_rows, generator=torch.Generator(device=obj_chunk.noise_device).manual_seed(2026),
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
    scalar_limit = 1e-2 if compiled_bf16 else 1e-3
    stratum_limit = 3e-2 if compiled_bf16 else 1e-3
    abs_limit = 3e-1 if compiled_bf16 else (1e-1 if use_amp_bf16 else 1e-4)
    rel_limit = 1e-2 if compiled_bf16 else (5e-3 if use_amp_bf16 else 1e-4)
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
        'masked_token_selection': str(masked_token_selection),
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
            ema_model, objective, val_x, val_w, cfg, out_dir, full_val_rows=full_va,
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
    weights_mode_sweep: list[dict[str, Any]] | None = None,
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
        'config': cfg.model_dump(),
        'phases': phases_out,
        'train_sweep': train_sweep,
        'weights_mode_sweep': list(weights_mode_sweep or ()),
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
    parity_x, parity_w = etrain.tile_rows(train_x, train_w, 8)
    parity_batch, _, _ = batcher.assemble(parity_x, parity_w)
    bf16_parity = eckpt.verify_cuda_bf16_parity(
        net, parity_batch.to(device), mask_id=batcher.mask_id, max_diff_limit=0.5,
    )
    chunked_ce_parity = (
        _verify_cuda_chunked_ce_parity(
            net, batcher, parity_batch, device=device, use_amp_bf16=use_amp,
            loss_weighting=cfg.loss_weighting, ce_chunk_tokens=cfg.ce_chunk_tokens,
            masked_token_selection=cfg.masked_token_selection,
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
        masked_token_selection=cfg.masked_token_selection,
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
        'masked_token_selection': str(cfg.masked_token_selection),
        'sdpa_unpadded_fast_path': eckpt.supports_unpadded_sdpa_fast_path(net),
        'torch_compile': bool(compile_info['compiled']),
        'torch_compile_reason': str(compile_info['reason']),
        'compile_lm_head_chunk': bool(compile_info['compile_lm_head_chunk']),
    }
    train_sweep: list[dict[str, Any]] = []
    weights_mode_sweep: list[dict[str, Any]] = []

    def _save_receipt() -> dict[str, Any]:
        return _write_profile_receipt(
            out_dir, cfg=cfg, device=device, use_amp=use_amp, tf32_flags=tf32_flags,
            accelerator_meta=accelerator_meta, prov=prov, data=data, n_train=len(train_x),
            n_val=len(val_x), vram_autotune=vram_autotune, t_start=t_start,
            phases_out=phases_out, train_sweep=train_sweep,
            bf16_parity=bf16_parity, chunked_ce_parity=chunked_ce_parity,
            weights_mode_sweep=weights_mode_sweep,
        )

    if phases_out:
        _save_receipt()

    if cfg.train_batch_sweep or cfg.precision_sweep or cfg.opt_sweep or cfg.weights_mode_sweep:
        base_cpu = copy.deepcopy(net).to('cpu') if model is not None else net.to('cpu')
        base_cpu.load_state_dict(init_state)
        del net, ema_net, optimizer
        _cleanup_sweep_state(device)
        _run_all_sweeps(
            base_cpu, batcher, train_x, train_w, cfg, device=device, use_amp=use_amp, out_dir=out_dir,
            train_sweep=train_sweep, weights_mode_sweep=weights_mode_sweep, save=_save_receipt,
        )

    return _save_receipt()


def _run_all_sweeps(
    base_model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    cfg: ProfileConfig,
    *,
    device: torch.device,
    use_amp: bool,
    out_dir: Path,
    train_sweep: list[dict[str, Any]],
    weights_mode_sweep: list[dict[str, Any]],
    save: Callable[[], Any],
) -> None:
    """Run the requested sweeps in order, appending each row and rewriting the receipt as it lands."""

    def _on_train_row(row: dict[str, Any]) -> None:
        train_sweep.append(row)
        save()

    def _on_weights_mode_row(row: dict[str, Any]) -> None:
        weights_mode_sweep.append(row)
        save()

    if cfg.train_batch_sweep or cfg.precision_sweep:
        _run_train_sweeps(base_model, batcher, train_x, train_w, cfg, device=device, use_amp=use_amp, on_row=_on_train_row)
    if cfg.opt_sweep:
        _run_opt_sweep(base_model, batcher, train_x, train_w, cfg, device=device, use_amp=use_amp, on_row=_on_train_row)
    if cfg.weights_mode_sweep:
        _run_weights_mode_sweep(
            base_model, batcher, train_x, train_w, cfg, device=device, out_dir=out_dir, on_row=_on_weights_mode_row,
        )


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
    p.add_argument('--loss-weighting', choices=eobj.LOSS_WEIGHTING_CHOICES, default='weighted_ce')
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
    p.add_argument(
        '--profile-decode-steps', type=int, default=None,
        help='Decode passes captured in the torch.profiler and cProfile traces. The component breakdown '
        'always times the full --legality-steps schedule.',
    )
    p.add_argument('--profile-decode-batch', type=int, default=0)
    p.add_argument('--constraint-probe-teams', type=int, default=None)
    p.add_argument('--phases', type=_parse_phases, default=ALL_PHASES)
    p.add_argument('--train-batch-sweep', type=_parse_batch_sweep, default=(),
                   help='Comma-separated batch sizes (e.g. 32,64,96,128 or 128:64 for global:per-pass) to time')
    p.add_argument('--precision-sweep', action='store_true',
                   help='Also time BF16 mixed precision + TF32, bf16 weights with bf16 AdamW state (unsafe reference), '
                   'FP32 + TF32, and pure FP32 on CUDA')
    p.add_argument('--opt-sweep', action='store_true',
                   help='Benchmark chunked 50k-vocab LM-head cross-entropy and CUDA torch.compile across batch sizes 64..512')
    p.add_argument('--weights-mode-sweep', action='store_true',
                   help='#629: time float32 + bf16 autocast (first and last), the unsafe bf16 reference, bf16_master and '
                   'bf16_sr, each with an optimizer-time split and a torch.profiler copy-op table')
    p.add_argument('--weights-mode-batch', type=int, default=256,
                   help='Batch size for the --weights-mode-sweep arms on the compiled model with chunked cross-entropy '
                   '(0 skips them)')
    p.add_argument('--weights-mode-reference-batch', type=int, default=64,
                   help='Batch size for the --weights-mode-sweep arms on the eager model with full cross-entropy, '
                   "matching #620's precision sweep (0 skips them)")
    p.add_argument('--ce-chunk-tokens', type=int, default=2048)
    p.add_argument('--masked-token-selection', choices=eobj.MASKED_TOKEN_SELECTIONS,
                   default=eobj.DEFAULT_MASKED_TOKEN_SELECTION,
                   help='How a training step finds masked tokens (#628): nonzero = GPU noise + torch.nonzero (one '
                   'sync per batch); all_slots = GPU noise, score all 324 slots (no sync, ~2x LM-head tokens); '
                   'host_noise = CPU noise, host-built indices (no sync, different masks per seed)')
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
    if min(int(args.weights_mode_batch), int(args.weights_mode_reference_batch)) < 0:
        raise ValueError('--weights-mode-batch and --weights-mode-reference-batch must be >= 0')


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
        weights_mode_sweep=bool(args.weights_mode_sweep),
        weights_mode_batch=int(args.weights_mode_batch),
        weights_mode_reference_batch=int(args.weights_mode_reference_batch),
        ce_chunk_tokens=int(args.ce_chunk_tokens),
        masked_token_selection=str(args.masked_token_selection),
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
