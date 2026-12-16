"""Explicit, zero-overhead phase-timing seam and synchronized device timer.

Shared across the Pretrained Ettin 17M objective, masked diffusion sampler, and
diagnostic profiler so production calls (`timer=None`) execute with zero wrapper
overhead or extra synchronizations while profiler callers inject `DevicePhaseTimer`
at the public interface.
"""
from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator, Sequence
from typing import Protocol, runtime_checkable

import torch


def sync_device(device: torch.device) -> None:
    """Synchronize the given accelerator device (`cuda` or `mps`); no-op on CPU."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


@runtime_checkable
class PhaseTimer(Protocol):
    """Minimal single-operation timing protocol injected at module seams."""

    def span(self, name: str) -> contextlib.AbstractContextManager[None]: ...


@runtime_checkable
class TotalsPhaseTimer(PhaseTimer, Protocol):
    """`PhaseTimer` that exposes accumulated per-phase millisecond totals."""

    totals_ms: dict[str, float]


class DevicePhaseTimer:
    """Synchronized CUDA/MPS/CPU wall-clock timing adapter accumulating per-phase totals in ms."""

    def __init__(
        self,
        device: torch.device,
        *,
        initial_keys: Sequence[str] = (),
    ) -> None:
        self.device = torch.device(device)
        self.totals_ms: dict[str, float] = {str(k): 0.0 for k in initial_keys}
        self.counts: dict[str, int] = {str(k): 0 for k in initial_keys}

    @contextlib.contextmanager
    def span(self, name: str) -> Iterator[None]:
        sync_device(self.device)
        t0 = time.perf_counter()
        yield
        sync_device(self.device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.totals_ms[name] = self.totals_ms.get(name, 0.0) + wall_ms
        self.counts[name] = self.counts.get(name, 0) + 1
