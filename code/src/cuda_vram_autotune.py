"""Model-agnostic CUDA VRAM batch-size autotuner, CLI resolver, and receipt codec.

Targets ~80% GPU memory allocation (default 85% ceiling, hard max 95%) without changing
optimization semantics. Keeps PyTorch CUDA memory probing behind a 4-method
`CudaMemoryAdapter` seam so batch-selection logic is tested deterministically on CPU.
"""
from __future__ import annotations

import gc
import json
from collections.abc import Callable, Mapping, Sequence
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pathlib import Path
from typing import Any, Protocol

import torch

DEFAULT_TARGET_VRAM_FRAC = 0.85
MAX_TARGET_VRAM_FRAC = 0.95
DEFAULT_EVAL_BATCH_CAP = 256
EVAL_BATCH_LADDER: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


class CudaMemoryAdapter(Protocol):
    """External CUDA memory measurement seam beneath `autotune_cuda_batches`."""

    def gpu_name(self) -> str: ...
    def total_bytes(self) -> int: ...
    def measure_step(self, workload: Callable[[], None]) -> tuple[int, int] | None: ...
    def release_cache(self) -> None: ...


def is_cuda_oom(exc: BaseException) -> bool:
    """Return True when `exc` represents a PyTorch/CUDA out-of-memory error."""
    torch_oom = getattr(torch, 'OutOfMemoryError', ())
    cuda_oom = getattr(torch.cuda, 'OutOfMemoryError', ())
    return bool(
        (torch_oom and isinstance(exc, torch_oom))
        or (cuda_oom and isinstance(exc, cuda_oom))
        or 'out of memory' in str(exc).lower()
    )


class TorchCudaMemoryAdapter:
    """Production `CudaMemoryAdapter` backed by PyTorch CUDA memory APIs."""

    def __init__(self, device: torch.device) -> None:
        if device.type != 'cuda':
            raise ValueError(f'TorchCudaMemoryAdapter requires a CUDA device, got {device}')
        self.device = device

    def gpu_name(self) -> str:
        return str(torch.cuda.get_device_name(self.device))

    def total_bytes(self) -> int:
        return int(torch.cuda.get_device_properties(self.device).total_memory)

    def measure_step(self, workload: Callable[[], None]) -> tuple[int, int] | None:
        self.release_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        try:
            workload()
            torch.cuda.synchronize(self.device)
            return (
                int(torch.cuda.max_memory_allocated(self.device)),
                int(torch.cuda.max_memory_reserved(self.device)),
            )
        except RuntimeError as exc:
            if not is_cuda_oom(exc):
                raise
            return None
        finally:
            self.release_cache()

    def release_cache(self) -> None:
        gc.collect()
        torch.cuda.empty_cache()


class BatchKnob(BaseModel):
    """One named batch-size knob tuned against the CUDA VRAM ceiling."""

    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

    name: str
    base: int
    candidates: tuple[int, ...]
    workload: Callable[[int], None] | None = None
    extra_overhead_bytes: int = 0
    tune: bool = True

    @model_validator(mode='after')
    def _validate_knob(self) -> BatchKnob:
        if not self.name:
            raise ValueError('BatchKnob.name must be non-empty')
        if int(self.base) < 1:
            raise ValueError(f'BatchKnob {self.name!r}: base must be >= 1, got {self.base}')
        if int(self.extra_overhead_bytes) < 0:
            raise ValueError(
                f'BatchKnob {self.name!r}: extra_overhead_bytes must be >= 0, got {self.extra_overhead_bytes}'
            )
        if self.tune and self.workload is None:
            raise ValueError(f'BatchKnob {self.name!r}: workload is required when tune=True')
        if self.tune and len(self.candidates) == 0:
            raise ValueError(f'BatchKnob {self.name!r}: candidates must be non-empty when tune=True')
        return self


class KnobResult(BaseModel):
    """Measured outcome for one `BatchKnob`."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    name: str
    batch_size: int
    peak_alloc_bytes: int
    peak_reserved_bytes: int
    fits_target: bool
    tuned: bool
    probes: tuple[dict[str, Any], ...] = ()

    @property
    def peak_bytes(self) -> int:
        return max(self.peak_alloc_bytes, self.peak_reserved_bytes)


def _mib(n_bytes: int) -> float:
    return round(n_bytes / (1024 ** 2), 1)


def _pct(n_bytes: int, total_bytes: int) -> float:
    return round(100.0 * n_bytes / max(total_bytes, 1), 1)


class AutotuneReport(BaseModel):
    """Structured result of `autotune_cuda_batches`, serializable to the flat receipt JSON format."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    passed: bool
    gpu_name: str
    total_bytes: int
    target_vram_frac: float
    target_bytes: int
    results: dict[str, KnobResult]
    metadata: dict[str, Any] = Field(default_factory=dict)

    def batch_for(self, name: str) -> int:
        return int(self.results[name].batch_size)

    @property
    def peak_vram_pct(self) -> float:
        overall = max((r.peak_bytes for r in self.results.values()), default=0)
        return _pct(overall, self.total_bytes)

    def to_receipt_dict(self) -> dict[str, Any]:
        """Serialize to the flat `recommended_batches` receipt JSON format consumed by Colab and run JSONs."""
        overall_alloc = max((r.peak_alloc_bytes for r in self.results.values()), default=0)
        overall_res = max((r.peak_reserved_bytes for r in self.results.values()), default=0)
        overall_peak = max(overall_alloc, overall_res)
        out: dict[str, Any] = {
            'passed': bool(self.passed),
            'gpu_name': self.gpu_name,
            'total_mem_mib': _mib(self.total_bytes),
            'target_vram_frac': float(self.target_vram_frac),
            'target_mem_mib': _mib(self.target_bytes),
            'tuned_fields': sorted(k for k, r in self.results.items() if r.tuned),
            **self.metadata,
        }
        for name, res in self.results.items():
            out[name] = int(res.batch_size)
            out[f'{name}_fits_target'] = bool(res.fits_target)
            out[f'{name}_peak_alloc_mib'] = _mib(res.peak_alloc_bytes)
            out[f'{name}_peak_reserved_mib'] = _mib(res.peak_reserved_bytes)
            out[f'{name}_peak_mib'] = _mib(res.peak_bytes)
            out[f'{name}_vram_pct'] = _pct(res.peak_bytes, self.total_bytes)
        out.update({
            'peak_alloc_mib': _mib(overall_alloc),
            'peak_reserved_mib': _mib(overall_res),
            'peak_mem_mib': _mib(overall_peak),
            'peak_vram_pct': _pct(overall_peak, self.total_bytes),
            'probes': {name: list(res.probes) for name, res in self.results.items()},
        })
        return out


def exact_divisors(global_batch: int) -> list[int]:
    """Return sorted exact divisors of `global_batch` so gradient accumulation stays exact."""
    gb = max(1, int(global_batch))
    return [d for d in range(1, gb + 1) if gb % d == 0]


def eval_batch_ladder(base: int, cap: int) -> list[int]:
    """Return sorted candidate batch sizes up to `cap`, including 1.5x steps (12/24/48/96/192)."""
    limit = max(1, int(cap))
    vals = {b for b in EVAL_BATCH_LADDER if b <= limit}
    vals.add(max(1, min(int(base), limit)))
    vals.add(limit)
    return sorted(vals)


def resolve_auto_batch(
    auto_batch: bool | None,
    *,
    device: torch.device,
    batch_args: Mapping[str, int],
    smoke: bool = False,
) -> tuple[bool, tuple[str, ...]]:
    """Resolve tri-state `--auto-batch` CLI flags into `(enabled, knob_names_to_tune)`."""
    omitted = tuple(name for name, raw in batch_args.items() if int(raw) == 0)
    if auto_batch is False:
        return False, ()
    if auto_batch is True:
        return True, (omitted if omitted else tuple(batch_args.keys()))
    if device.type == 'cuda' and not smoke and omitted:
        return True, omitted
    return False, ()


def estimate_unallocated_overhead_bytes(
    model: torch.nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    include_ema: bool = False,
    include_optim: bool = False,
    include_grad: bool = False,
) -> int:
    """Estimate GPU bytes for EMA weights, AdamW moments, and accumulated gradients not yet allocated."""
    total_param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    trainable_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    overhead = total_param_bytes if include_ema else 0
    if include_optim and (optimizer is None or len(optimizer.state) == 0):
        overhead += 2 * trainable_bytes
    if include_grad and not any(p.grad is not None for p in model.parameters() if p.requires_grad):
        overhead += trainable_bytes
    return int(overhead)


def _probe_row(
    bsz: int,
    mem_pair: tuple[int, int] | None,
    *,
    target_bytes: int,
    total_bytes: int,
) -> dict[str, Any]:
    if mem_pair is None:
        return {
            'batch_size': int(bsz),
            'peak_alloc_mib': None,
            'peak_reserved_mib': None,
            'peak_mem_mib': None,
            'vram_pct': None,
            'oom': True,
            'fits_target': False,
        }
    alloc_b, reserved_b = mem_pair
    peak_b = max(alloc_b, reserved_b)
    return {
        'batch_size': int(bsz),
        'peak_alloc_mib': _mib(alloc_b),
        'peak_reserved_mib': _mib(reserved_b),
        'peak_mem_mib': _mib(peak_b),
        'vram_pct': _pct(peak_b, total_bytes),
        'oom': False,
        'fits_target': peak_b <= target_bytes,
    }


def _measure_knob_batch(
    adapter: CudaMemoryAdapter,
    knob: BatchKnob,
    bsz: int,
) -> tuple[int, int] | None:
    assert knob.workload is not None
    workload = knob.workload
    measured = adapter.measure_step(lambda: workload(int(bsz)))
    if measured is None:
        return None
    overhead = int(knob.extra_overhead_bytes)
    return int(measured[0]) + overhead, int(measured[1]) + overhead


def _probe_ascending(
    candidates: Sequence[int],
    adapter: CudaMemoryAdapter,
    knob: BatchKnob,
    *,
    target_bytes: int,
    total_bytes: int,
) -> tuple[int | None, tuple[int, int], int | None, tuple[int, int], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    best_b: int | None = None
    best_pair = (0, 0)
    fallback_b: int | None = None
    fallback_pair = (0, 0)
    for bsz in candidates:
        pair = _measure_knob_batch(adapter, knob, bsz)
        rows.append(_probe_row(bsz, pair, target_bytes=target_bytes, total_bytes=total_bytes))
        if pair is None:
            break
        if fallback_b is None:
            fallback_b, fallback_pair = bsz, pair
        if max(pair) <= target_bytes:
            best_b, best_pair = bsz, pair
        else:
            break
    return best_b, best_pair, fallback_b, fallback_pair, rows


def _probe_descending(
    candidates: Sequence[int],
    adapter: CudaMemoryAdapter,
    knob: BatchKnob,
    *,
    target_bytes: int,
    total_bytes: int,
    fallback_b: int | None,
    fallback_pair: tuple[int, int],
) -> tuple[int | None, tuple[int, int], int | None, tuple[int, int], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    best_b: int | None = None
    best_pair = (0, 0)
    for bsz in reversed(candidates):
        pair = _measure_knob_batch(adapter, knob, bsz)
        rows.append(_probe_row(bsz, pair, target_bytes=target_bytes, total_bytes=total_bytes))
        if pair is None:
            continue
        fallback_b, fallback_pair = bsz, pair
        if max(pair) <= target_bytes:
            best_b, best_pair = bsz, pair
            break
    return best_b, best_pair, fallback_b, fallback_pair, rows


def _tune_single_knob(
    knob: BatchKnob,
    adapter: CudaMemoryAdapter,
    *,
    target_bytes: int,
    total_bytes: int,
) -> KnobResult:
    if not knob.tune:
        return KnobResult(
            name=knob.name,
            batch_size=int(knob.base),
            peak_alloc_bytes=0,
            peak_reserved_bytes=0,
            fits_target=True,
            tuned=False,
        )
    ordered = sorted({max(1, int(c)) for c in knob.candidates})
    start_idx = max((i for i, val in enumerate(ordered) if val <= int(knob.base)), default=0)
    best_b, best_pair, fb_b, fb_pair, rows = _probe_ascending(
        ordered[start_idx:], adapter, knob, target_bytes=target_bytes, total_bytes=total_bytes
    )
    if best_b is None and start_idx > 0:
        best_b, best_pair, fb_b, fb_pair, down_rows = _probe_descending(
            ordered[:start_idx],
            adapter,
            knob,
            target_bytes=target_bytes,
            total_bytes=total_bytes,
            fallback_b=fb_b,
            fallback_pair=fb_pair,
        )
        rows.extend(down_rows)
    if best_b is not None:
        return KnobResult(
            name=knob.name,
            batch_size=best_b,
            peak_alloc_bytes=best_pair[0],
            peak_reserved_bytes=best_pair[1],
            fits_target=True,
            tuned=True,
            probes=tuple(rows),
        )
    if fb_b is not None:
        return KnobResult(
            name=knob.name,
            batch_size=fb_b,
            peak_alloc_bytes=fb_pair[0],
            peak_reserved_bytes=fb_pair[1],
            fits_target=False,
            tuned=True,
            probes=tuple(rows),
        )
    raise RuntimeError(
        f'CUDA VRAM autotune failed for {knob.name}: every candidate batch {ordered} ran out of memory'
    )


def autotune_cuda_batches(
    knobs: Sequence[BatchKnob],
    *,
    device: torch.device | None = None,
    target_vram_frac: float = DEFAULT_TARGET_VRAM_FRAC,
    adapter: CudaMemoryAdapter | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> AutotuneReport:
    """Select the largest candidate batch size for each `BatchKnob` within `target_vram_frac` of VRAM."""
    if not (0.0 < float(target_vram_frac) <= MAX_TARGET_VRAM_FRAC):
        raise ValueError(f'target_vram_frac must be in (0, {MAX_TARGET_VRAM_FRAC}], got {target_vram_frac}')
    if adapter is None:
        if device is None or device.type != 'cuda':
            raise ValueError(f'autotune_cuda_batches requires a CUDA device or adapter, got {device}')
        eff_adapter: CudaMemoryAdapter = TorchCudaMemoryAdapter(device)
    else:
        eff_adapter = adapter

    total_bytes = int(eff_adapter.total_bytes())
    gpu_name = str(eff_adapter.gpu_name())
    target_bytes = int(total_bytes * float(target_vram_frac))

    results: dict[str, KnobResult] = {}
    for knob in knobs:
        results[knob.name] = _tune_single_knob(
            knob, eff_adapter, target_bytes=target_bytes, total_bytes=total_bytes
        )
    eff_adapter.release_cache()

    passed = all(r.fits_target for r in results.values())
    return AutotuneReport(
        passed=passed,
        gpu_name=gpu_name,
        total_bytes=total_bytes,
        target_vram_frac=float(target_vram_frac),
        target_bytes=target_bytes,
        results=results,
        metadata=dict(metadata or {}),
    )


def _validate_receipt_batches(rec: Mapping[str, Any], active_batches: Mapping[str, int], path: Path) -> None:
    mismatches: list[str] = []
    for k, v in active_batches.items():
        if k not in rec:
            mismatches.append(f'{k}: missing in receipt (active={v!r})')
            continue
        raw_v = rec[k]
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            mismatches.append(f'{k}: invalid receipt value {raw_v!r} vs active={v!r}')
        elif int(raw_v) != int(v):
            mismatches.append(f'{k}: receipt={raw_v!r} vs active={v!r}')
    if mismatches:
        raise ValueError(f'VRAM receipt {path} does not match active batch sizes: ' + '; '.join(mismatches))


def _read_receipt_json(path: Path, *, strict: bool) -> Any:
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        if strict:
            raise
        return None


def _load_checked_receipt(
    receipt_path: str | Path | None,
    *,
    active_batches: Mapping[str, int] | None,
    strict: bool,
) -> dict[str, Any] | None:
    if not receipt_path:
        return None
    path = Path(receipt_path)
    if not path.exists():
        if strict:
            raise FileNotFoundError(f'VRAM receipt not found: {path}')
        return None
    raw = _read_receipt_json(path, strict=strict)
    rec = raw.get('recommended_batches') if isinstance(raw, dict) else None
    if not isinstance(rec, dict):
        expected_keys = tuple(active_batches.keys()) if active_batches else ('micro_batch',)
        rec = raw if (isinstance(raw, dict) and any(k in raw for k in expected_keys)) else None
    if rec is None:
        if strict:
            raise ValueError(f'VRAM receipt {path} is missing recommended_batches')
        return None
    if active_batches:
        try:
            _validate_receipt_batches(rec, active_batches, path)
        except ValueError:
            if strict:
                raise
            return None
    return {**rec, 'source': 'preflight_receipt', 'receipt_path': path.name}


def load_vram_receipt(
    receipt_path: str | Path | None,
    *,
    active_batches: Mapping[str, int] | None = None,
    strict: bool = True,
    explicit_batches: Mapping[str, int] | None = None,
) -> dict[str, Any] | None:
    """Load a cached preflight VRAM receipt, verifying every active batch size when provided.

    `explicit_batches` are user-forced sizes (e.g. `--micro-batch-overrides-receipt`): they skip validation and
    are recorded under `explicit_batch_overrides` beside the receipt's own recommendation and probe figures.
    """
    explicit = {k: int(v) for k, v in (explicit_batches or {}).items()}
    checked = {k: v for k, v in (active_batches or {}).items() if k not in explicit}
    out = _load_checked_receipt(receipt_path, active_batches=checked or None, strict=strict)
    if out is not None and explicit:
        out['explicit_batch_overrides'] = {k: {'active': v, 'receipt': out.get(k)} for k, v in explicit.items()}
    return out


def cuda_epoch_vram_stats(device: torch.device) -> dict[str, Any]:
    """Return peak CUDA allocated/reserved MiB and VRAM percentage for the current epoch."""
    if device.type != 'cuda':
        return {}
    total_b = int(torch.cuda.get_device_properties(device).total_memory)
    alloc_b = int(torch.cuda.max_memory_allocated(device))
    res_b = int(torch.cuda.max_memory_reserved(device))
    return {
        'gpu_name': torch.cuda.get_device_name(device),
        'cuda_total_mem_mib': _mib(total_b),
        'cuda_max_mem_allocated_mib': _mib(alloc_b),
        'cuda_max_mem_reserved_mib': _mib(res_b),
        'cuda_max_mem_allocated_pct': _pct(alloc_b, total_b),
        'cuda_max_mem_reserved_pct': _pct(res_b, total_b),
    }
