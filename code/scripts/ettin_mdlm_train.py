"""Ettin ModernBERT Masked Diffusion Language Model (MDLM) training orchestrator (#502, #503, #559).

Composes the deep Ettin modules directly:
  - `cuda_vram_autotune`: model-agnostic CUDA VRAM batch-size autotuning, CLI resolution, & receipts
  - `ettin_mdlm_checkpoint`: ModernBERT construction, invariant checks, EMA/resume persistence, & JSON IO
  - `ettin_mdlm_objective`: global-step mixed-granularity MDLM step accumulation, validation, & probes
  - `ettin_mdlm_data` / `ettin_mdlm_sample`: vectorized batching & table-free CFG legality sampling
  - `ettin_mdlm_precision`: flag-selected weight precision (`--weights-mode`, `#629`): optimizer, clipping, EMA

Autocast split: `--amp-bf16` always governs evaluation of the EMA model (validation, legality decoding,
constraint probes; float32 except in the unsafe `bf16_full` diagnostic, whose EMA is bfloat16). With `--weights-mode fp32` it also governs the training forward; bf16 weight modes train
without autocast on native bfloat16 weights.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import queue
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from pydantic import BaseModel, ConfigDict
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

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
import lr_schedule84 as lr_sched
import team_codec
import wandb_tracking as wandb_track
from early_stopping import TrainingSelection
from ettin_mdlm_launch import (
    ALL_AUTOBATCH_FIELDS,
    DEFAULT_LEGALITY_BATCH,
    DEFAULT_VAL_BATCH,
    TrainConfig,
)

PERMANENT_STOP_REASONS = frozenset({'early_stopping', 'non_finite_loss', 'worse_than_control'})
COOLDOWN_TRIGGER_REASONS = frozenset({'early_stopping', 'epoch_cap'})
EPOCH_TIMING_KEYS: tuple[str, ...] = (
    'train_seconds',
    'val_seconds',
    'guided_legality_seconds',
    'unguided_legality_seconds',
    'probe_seconds',
    'checkpoint_seconds',
    'epoch_seconds',
)


def _sync_device(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def _timed_phase(device: torch.device, fn: Callable[[], Any]) -> tuple[Any, float]:
    _sync_device(device)
    t0 = time.perf_counter()
    out = fn()
    _sync_device(device)
    return out, time.perf_counter() - t0


def load_control_val_losses(
    path: str | Path,
    *,
    expected_val_ordering: tuple[bool, bool] | None = None,
) -> dict[int, float]:
    """Load `{epoch: val_loss}` from a control run JSON (`curves` list), verifying validation ordering parity."""
    raw = json.loads(Path(path).read_text())
    if expected_val_ordering is not None:
        ctrl_cfg = raw.get('config') if isinstance(raw, dict) else None
        if not isinstance(ctrl_cfg, dict):
            raise ValueError(
                f'Control curve JSON {path} is missing config metadata; cannot verify validation ordering parity '
                f'(expected val_slots={expected_val_ordering[0]}, val_moves={expected_val_ordering[1]}).'
            )
        ctrl_ordering = edata.resolve_val_shuffle_flags(
            bool(ctrl_cfg.get('val_shuffle_slots', False)),
            bool(ctrl_cfg.get('shuffle_moves', False)),
        )
        if ctrl_ordering != expected_val_ordering:
            raise ValueError(
                f'Control curve JSON {path} validation ordering mismatch: '
                f'control=(val_slots={ctrl_ordering[0]}, val_moves={ctrl_ordering[1]}) vs '
                f'run=(val_slots={expected_val_ordering[0]}, val_moves={expected_val_ordering[1]}). '
                'Refusing to compare incompatible validation losses.'
            )
    curves = raw.get('curves') if isinstance(raw, dict) else None
    out = (
        {
            int(row['epoch']): float(row['val_loss'])
            for row in curves
            if row.get('epoch') is not None and row.get('val_loss') is not None
        }
        if isinstance(curves, list)
        else {}
    )
    if not out:
        raise ValueError(f'Control curve JSON {path} contained no epoch val_loss entries')
    return out


class ControlCurveGuard:
    """Stop an arm if validation loss stays strictly above a control curve for `patience` epochs after `after_epoch`."""

    def __init__(
        self,
        control_val_losses: dict[int, float] | None = None,
        *,
        after_epoch: int = 5,
        patience: int = 3,
    ) -> None:
        self.control_val_losses: dict[int, float] = dict(control_val_losses or {})
        self.after_epoch: int = int(after_epoch)
        self.patience: int = int(patience)
        self.consecutive_worse: int = 0

    def observe(self, epoch: int, val_loss: float) -> tuple[float | None, bool]:
        ctrl = self.control_val_losses.get(int(epoch))
        if ctrl is None:
            return None, False
        if int(epoch) > self.after_epoch:
            self.consecutive_worse = (self.consecutive_worse + 1) if float(val_loss) > ctrl else 0
        return ctrl, self.should_stop()

    def should_stop(self) -> bool:
        return bool(self.control_val_losses and self.patience > 0 and self.consecutive_worse >= self.patience)

    def state_dict(self) -> dict[str, int]:
        return {'consecutive_worse': self.consecutive_worse}

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not isinstance(state, dict):
            return
        self.consecutive_worse = int(state.get('consecutive_worse', 0))


def reader_run_name(scale: str, init_mode: str, run_name: str, custom_name: str = '', *, explicit: str = '') -> str:
    """Descriptive reader-facing label with the code identifier in parentheses (`AGENTS.md`)."""
    chosen = (explicit or custom_name).strip()
    if chosen:
        return chosen
    prefix = 'Pretrained' if init_mode == 'pretrained' else 'Random-init'
    return f'{prefix} Ettin {scale.upper()} masked diffusion ({run_name})'


def build_optimizer(
    model: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float,
    beta2: float = 0.98,
    fused: bool | None = None,
) -> torch.optim.AdamW:
    """AdamW `(0.9, beta2)`, `eps=1e-6`, excluding biases & LayerNorms from weight decay (fused on CUDA, `#621`)."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or 'norm' in name.lower() or name.endswith('.bias'):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups = [
        {'params': decay_params, 'weight_decay': float(weight_decay)},
        {'params': no_decay_params, 'weight_decay': 0.0},
    ]
    all_params = decay_params + no_decay_params
    all_cuda = bool(all_params) and all(p.is_cuda for p in all_params)
    want_fused = all_cuda if fused is None else bool(fused)
    if want_fused:
        try:
            return torch.optim.AdamW(groups, lr=float(lr), betas=(0.9, float(beta2)), eps=1e-6, fused=True)
        except (RuntimeError, TypeError, ValueError):
            if fused is True:
                raise
    return torch.optim.AdamW(groups, lr=float(lr), betas=(0.9, float(beta2)), eps=1e-6)


def optimizer_uses_fused(optimizer: torch.optim.Optimizer) -> bool:
    """Return True when the optimizer runs CUDA fused updates."""
    defaults = getattr(optimizer, 'defaults', None)
    if isinstance(defaults, dict) and 'fused' in defaults:
        return bool(defaults['fused'])
    return any(bool(g.get('fused', False)) for g in optimizer.param_groups)


def ema_uses_foreach(device: torch.device) -> bool:
    """Probe whether vectorized multi-tensor EMA (`torch._foreach_lerp_`) executes on `device`."""
    if not hasattr(torch, '_foreach_lerp_'):
        return False
    try:
        probe_dst = [torch.zeros(1, device=device, dtype=torch.float32)]
        probe_src = [torch.ones(1, device=device, dtype=torch.float32)]
        torch._foreach_lerp_(probe_dst, probe_src, 0.5)
        return True
    except (RuntimeError, NotImplementedError):
        return False


@torch.no_grad()
def update_ema(
    ema_model: torch.nn.Module,
    model: torch.nn.Module,
    *,
    step: int,
    decay: float,
    ema_params: Sequence[torch.Tensor] | None = None,
    model_params: Sequence[torch.Tensor] | None = None,
) -> None:
    """Vectorized EMA update with warmup `min(decay, (1 + step) / (10 + step))` matching `diffusion84.py`."""
    d = min(float(decay), (1.0 + float(step)) / (10.0 + float(step)))
    alpha = 1.0 - d
    dst = list(ema_model.parameters()) if ema_params is None else list(ema_params)
    src = list(model.parameters()) if model_params is None else list(model_params)
    if len(dst) != len(src):
        raise ValueError(f'EMA parameter count mismatch: {len(dst)} vs {len(src)}')
    if not dst:
        return
    if hasattr(torch, '_foreach_lerp_'):
        try:
            torch._foreach_lerp_(dst, src, alpha)
            return
        except (RuntimeError, NotImplementedError):
            pass
    for ema_p, p in zip(dst, src, strict=True):
        ema_p.data.mul_(d).add_(p.data, alpha=alpha)


class StepBatchPrefetcher:
    """Single-worker deterministic batch prefetcher overlapping CPU assembly/pinning with GPU compute (`#621`).

    Calls `make_batch(step_idx)` strictly sequentially in order `0 .. n_steps - 1` on one producer thread so
    stateful `np.random.Generator` calls produce bit-for-bit identical batches to synchronous iteration.
    """

    _SENTINEL = object()

    def __init__(
        self,
        n_steps: int,
        make_batch: Callable[[int], edata.EttinBatch],
        *,
        device: torch.device,
        prefetch_batches: int = 2,
    ) -> None:
        self._n_steps = max(0, int(n_steps))
        self._make_batch = make_batch
        self._device = device
        self._prefetch = max(0, int(prefetch_batches))
        self._use_thread = self._prefetch > 0 and self._n_steps > 1
        self._q: queue.Queue[Any] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _put(self, item: Any) -> bool:
        assert self._q is not None
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _worker(self) -> None:
        try:
            if self._device.type == 'cuda' and torch.cuda.is_available():
                dev_idx = 0 if self._device.index is None else int(self._device.index)
                torch.cuda.set_device(dev_idx)
            for idx in range(self._n_steps):
                if self._stop.is_set():
                    return
                batch = self._make_batch(idx)
                if not self._put(('ok', batch)):
                    return
            self._put(('done', self._SENTINEL))
        except BaseException as exc:
            self._put(('err', exc))

    def __enter__(self) -> Iterator[edata.EttinBatch]:
        if not self._use_thread:
            return (self._make_batch(i) for i in range(self._n_steps))
        self._q = queue.Queue(maxsize=self._prefetch)
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, name='ettin-batch-prefetch', daemon=True)
        self._thread.start()
        return self._iter_queue()

    def _iter_queue(self) -> Iterator[edata.EttinBatch]:
        assert self._q is not None
        while True:
            tag, payload = self._q.get()
            if tag == 'ok':
                yield payload
            elif tag == 'done':
                return
            else:
                raise payload

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._q is not None:
            while True:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                warnings.warn(
                    'StepBatchPrefetcher worker thread did not exit within 5.0s; '
                    'background batch assembly may still be running.',
                    RuntimeWarning,
                    stacklevel=2,
                )
            self._thread = None


def tile_rows(rows_x: np.ndarray, rows_w: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Slice or cyclically tile `(rows_x, rows_w)` to exactly `count` rows."""
    if len(rows_x) >= count:
        return rows_x[:count], rows_w[:count]
    reps = math.ceil(count / max(len(rows_x), 1))
    return np.tile(rows_x, (reps, 1))[:count], np.tile(rows_w, reps)[:count]


def _fork_rng_kwargs(device: torch.device) -> dict[str, Any]:
    if device.type == 'cuda':
        return {'devices': [0 if device.index is None else int(device.index)], 'device_type': 'cuda'}
    return {'devices': []}


def _make_train_vram_workload(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    *,
    objective: eobj.EttinMdlmObjective,
    global_batch: int,
) -> Callable[[int], None]:
    fork_kw = _fork_rng_kwargs(objective.device)

    def _run(bsz: int) -> None:
        was_training = model.training
        model.train()
        model.zero_grad(set_to_none=True)
        try:
            with torch.random.fork_rng(**fork_kw):
                sx, sw = tile_rows(train_x, train_w, bsz)
                batch, _, _ = batcher.assemble(sx, sw, pin_memory=(objective.device.type == 'cuda'))
                objective.accumulate_step(
                    model,
                    batch,
                    micro_batch=bsz,
                    generator=torch.Generator(device=objective.noise_device).manual_seed(2026),
                    backward=True,
                    track_strata=False,
                    fixed_t=eobj.train_probe_t(bsz, global_batch),
                    materialize_metrics=False,
                )
        finally:
            model.zero_grad(set_to_none=True)
            model.train(was_training)

    return _run


def _make_val_vram_workload(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    objective: eobj.EttinMdlmObjective,
    max_val_t: float,
) -> Callable[[int], None]:
    fork_kw = _fork_rng_kwargs(objective.device)

    def _run(bsz: int) -> None:
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad(), torch.random.fork_rng(**fork_kw):
                sx, sw = tile_rows(val_x, val_w, bsz)
                batch, _, _ = batcher.assemble(sx, sw)
                batch = batch.to(objective.device)
                eobj.compute_mdlm_loss(
                    model,
                    batch,
                    mask_id=batcher.mask_id,
                    t_values=torch.full((bsz,), float(max_val_t), device=objective.device, dtype=torch.float32),
                    generator=torch.Generator(device=objective.device).manual_seed(2026),
                    use_amp_bf16=objective.use_amp_bf16,
                    loss_weighting=objective.loss_weighting,
                    ce_chunk_tokens=objective.ce_chunk_tokens,
                )
        finally:
            model.train(was_training)

    return _run


def _make_legality_vram_workload(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    *,
    device: torch.device,
    use_amp_bf16: bool,
    legality_ask: float | None,
    legality_guidance: float,
) -> Callable[[int], None]:
    fork_kw = _fork_rng_kwargs(device)
    cond_row = torch.from_numpy(batcher.blank_canvas_ids(legality_ask)).to(device)
    uncond_row = (
        torch.from_numpy(batcher.blank_canvas_ids(None)).to(device)
        if (legality_ask is not None and float(legality_guidance) != 1.0)
        else None
    )

    def _run(bsz: int) -> None:
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad(), torch.random.fork_rng(**fork_kw):
                esample.sample_ettin_mdlm(
                    model,
                    cond_row.unsqueeze(0).expand(bsz, -1),
                    batcher.slot_indices,
                    mask_id=batcher.mask_id,
                    canvas_uncond=None if uncond_row is None else uncond_row.unsqueeze(0).expand(bsz, -1),
                    guidance=legality_guidance,
                    temperature=1.0,
                    steps=2,
                    row_seeds=list(range(2026, 2026 + bsz)),
                    use_amp_bf16=use_amp_bf16,
                )
        finally:
            model.train(was_training)

    return _run


def make_cuda_vram_knobs(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray | None,
    train_w: np.ndarray | None,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    objective: eobj.EttinMdlmObjective,
    global_batch: int = 128,
    base_micro_batch: int = 32,
    base_val_batch: int = DEFAULT_VAL_BATCH,
    base_legality_batch: int = DEFAULT_LEGALITY_BATCH,
    legality_teams: int = esample.DEFAULT_LEGALITY_TEAMS,
    val_strata_t: Sequence[float] = edata.VAL_STRATA_T,
    legality_ask: float | None = esample.DEFAULT_LEGALITY_ASK,
    legality_guidance: float = esample.DEFAULT_GUIDANCE,
    tune_fields: Sequence[str] = ALL_AUTOBATCH_FIELDS,
    optimizer: torch.optim.Optimizer | None = None,
    include_ema_overhead: bool = False,
    include_optim_overhead: bool = True,
    train_objective: eobj.EttinMdlmObjective | None = None,
    eval_model: torch.nn.Module | None = None,
) -> list[vram_tune.BatchKnob]:
    """Build non-mutating Ettin `BatchKnob` specs for `cuda_vram_autotune.autotune_cuda_batches`.

    `train_objective` (default `objective`) runs the training workload on `model`; `eval_model` (default `model`)
    runs the validation and legality workloads, so a bf16-weights run probes evaluation on its EMA model.
    """
    tune_set = set(tune_fields)
    eval_net = model if eval_model is None else eval_model
    if 'micro_batch' in tune_set and (train_x is None or train_w is None):
        raise ValueError('train_x and train_w are required when tuning micro_batch')
    eval_overhead = vram_tune.estimate_unallocated_overhead_bytes(
        model, optimizer=optimizer, include_ema=include_ema_overhead,
        include_optim=include_optim_overhead, include_grad=False,
    )
    train_overhead = vram_tune.estimate_unallocated_overhead_bytes(
        model, optimizer=optimizer, include_ema=include_ema_overhead,
        include_optim=include_optim_overhead, include_grad=True,
    )
    val_cap = min(vram_tune.DEFAULT_EVAL_BATCH_CAP, max(1, len(val_x)))
    leg_cap = max(1, int(legality_teams))

    micro_workload = (
        _make_train_vram_workload(
            model, batcher, train_x, train_w, objective=train_objective or objective, global_batch=global_batch,
        )
        if ('micro_batch' in tune_set and train_x is not None and train_w is not None)
        else None
    )
    val_workload = (
        _make_val_vram_workload(eval_net, batcher, val_x, val_w, objective=objective, max_val_t=float(max(val_strata_t)))
        if 'val_batch' in tune_set
        else None
    )
    leg_workload = (
        _make_legality_vram_workload(
            eval_net,
            batcher,
            device=objective.device,
            use_amp_bf16=objective.use_amp_bf16,
            legality_ask=legality_ask,
            legality_guidance=legality_guidance,
        )
        if 'legality_batch' in tune_set
        else None
    )
    return [
        vram_tune.BatchKnob(
            name='micro_batch',
            base=int(base_micro_batch),
            candidates=tuple(vram_tune.exact_divisors(global_batch)),
            workload=micro_workload,
            extra_overhead_bytes=train_overhead,
            tune='micro_batch' in tune_set,
        ),
        vram_tune.BatchKnob(
            name='val_batch',
            base=int(base_val_batch),
            candidates=tuple(vram_tune.eval_batch_ladder(base_val_batch, val_cap)),
            workload=val_workload,
            extra_overhead_bytes=eval_overhead,
            tune='val_batch' in tune_set,
        ),
        vram_tune.BatchKnob(
            name='legality_batch',
            base=int(base_legality_batch),
            candidates=tuple(vram_tune.eval_batch_ladder(base_legality_batch, leg_cap)),
            workload=leg_workload,
            extra_overhead_bytes=eval_overhead,
            tune='legality_batch' in tune_set,
        ),
    ]


@runtime_checkable
class RunTracker(Protocol):
    """Minimal experiment-tracker contract satisfied by `WandbTracker` and test doubles."""

    def metadata(self) -> dict[str, Any] | None: ...
    def log_epoch(
        self,
        entry: Mapping[str, Any],
        *,
        lr: float | None = None,
        step: int | None = None,
        grad_norm: float | None = None,
        best_val_loss: float | None = None,
    ) -> Any: ...
    def log_summary(
        self,
        info: Mapping[str, Any],
        *,
        stop_reason: str | None = None,
        checkpoint_name: str | None = None,
    ) -> Any: ...


class _RunContext(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

    cfg: TrainConfig
    spec: edata.EttinScaleSpec
    run_name: str
    display_name: str
    out_dir: Path
    results_path: Path
    resume_path: Path
    device: torch.device
    use_amp: bool
    batcher: edata.EttinFastBatcher
    objective: eobj.EttinMdlmObjective
    train_objective: eobj.EttinMdlmObjective
    data: dict[str, Any]
    train_x: np.ndarray
    train_w: np.ndarray
    val_x: np.ndarray
    val_w: np.ndarray
    known_train_keys: set[tuple[tuple[Any, ...], ...]]
    known_train_lineups: set[tuple[str, ...]]
    train_name_lengths: dict[str, dict[str, float]]
    net: torch.nn.Module
    ema_net: torch.nn.Module
    net_params: tuple[torch.nn.Parameter, ...]
    ema_params: tuple[torch.nn.Parameter, ...]
    precision: eprec.WeightPrecision
    accelerator: dict[str, Any]
    selection: TrainingSelection
    control_guard: ControlCurveGuard
    lr_at: Callable[[int], float]
    provenance: dict[str, Any]
    nats_excluded: int
    tracker: RunTracker | None
    wandb_run_id: str | None
    t_start: float
    vram_autotune: dict[str, Any] | None = None

    @property
    def optimizer(self) -> torch.optim.Optimizer | None:
        """The underlying AdamW (`None` in the flat-buffer bf16 modes); step through `precision` instead."""
        return self.precision.optimizer


class _GradNormTracker(BaseModel):
    """Device-resident pre-clip gradient-norm sum and max over an epoch (no per-step host sync)."""

    model_config = ConfigDict(extra='forbid', arbitrary_types_allowed=True)

    last: torch.Tensor | None = None
    total: torch.Tensor | None = None
    peak: torch.Tensor | None = None
    count: int = 0

    def observe(self, norm: torch.Tensor) -> None:
        value = norm.detach().float()
        self.last = value
        self.total = value.clone() if self.total is None else self.total + value
        self.peak = value.clone() if self.peak is None else torch.maximum(self.peak, value)
        self.count += 1

    def summary(self) -> dict[str, float]:
        """`grad_norm` (last step), `grad_norm_mean`, `grad_norm_max`; zeros for an epoch with no step."""
        if self.last is None or self.total is None or self.peak is None:
            return {'grad_norm': 0.0, 'grad_norm_mean': 0.0, 'grad_norm_max': 0.0}
        last, total, peak = torch.stack((self.last, self.total, self.peak)).tolist()
        return {'grad_norm': float(last), 'grad_norm_mean': float(total) / self.count, 'grad_norm_max': float(peak)}


def _train_one_epoch(
    ctx: _RunContext,
    *,
    step: int,
    epoch_rng: np.random.Generator,
    mask_gen: torch.Generator,
) -> tuple[dict[str, Any], int, float, dict[str, float]]:
    """Run one epoch with device-resident loss/stratum accumulation, pinned async H2D, and the weights mode's step.

    Returns `(train_metrics, step, last_lr, grad_norm_stats)`; `grad_norm_stats` holds the pre-clip gradient norm
    of the last step (`grad_norm`) and the epoch mean and max (`grad_norm_mean`, `grad_norm_max`).
    """
    ctx.net.train()
    precision = ctx.precision
    n_train = len(ctx.train_x)
    perm = epoch_rng.permutation(n_train)
    acc = eobj.LossAccumulator()
    last_lr = float(ctx.lr_at(step))
    grad_norms = _GradNormTracker()
    step_starts = list(range(0, n_train, ctx.cfg.global_batch))
    use_pin = bool(ctx.accelerator.get('pinned_memory', False))

    def _assemble_step(step_i: int) -> edata.EttinBatch:
        step_start = step_starts[step_i]
        step_idx = perm[step_start:step_start + ctx.cfg.global_batch]
        step_batch, _, _ = ctx.batcher.assemble(
            ctx.train_x[step_idx],
            ctx.train_w[step_idx],
            shuffle_slots=ctx.cfg.shuffle_slots,
            shuffle_moves=ctx.cfg.shuffle_moves,
            label_noise=ctx.cfg.label_noise,
            ask_dropout=ctx.cfg.ask_dropout,
            rng=epoch_rng,
            pin_memory=use_pin,
        )
        return step_batch

    with StepBatchPrefetcher(
        len(step_starts), _assemble_step, device=ctx.device, prefetch_batches=ctx.cfg.prefetch_batches
    ) as batches:
        for step_batch in batches:
            precision.zero_grad(set_to_none=True)
            step_res = ctx.train_objective.accumulate_step(
                ctx.net,
                step_batch,
                micro_batch=ctx.cfg.micro_batch,
                generator=mask_gen,
                acc=acc,
                backward=True,
                track_strata=True,
                materialize_metrics=False,
            )
            if not step_res.finite:
                precision.zero_grad(set_to_none=True)
                nan = float('nan')
                return step_res.metrics, step, last_lr, {'grad_norm': nan, 'grad_norm_mean': nan, 'grad_norm_max': nan}

            last_lr = float(ctx.lr_at(step))
            for group in precision.param_groups:
                group['lr'] = last_lr
            grad_norms.observe(precision.clip_grad_norm(ctx.cfg.grad_clip))
            precision.step()
            precision.zero_grad(set_to_none=True)
            step += 1
            precision.update_ema(ctx.ema_net, step=step, decay=ctx.cfg.ema_decay, ema_params=ctx.ema_params)

    return acc.finalize(), step, last_lr, grad_norms.summary()


def _attach_probe_fields(entry: dict[str, Any], val_metrics: dict[str, Any], probe: dict[str, Any] | None) -> None:
    if 'by_t_band_field_value_ce' in val_metrics:
        entry['val_by_t_band_field_value_ce'] = val_metrics['by_t_band_field_value_ce']
        entry['high_t_item_value_ce'] = val_metrics.get('high_t_item_value_ce')
        entry['high_t_statPoints_value_ce'] = val_metrics.get('high_t_statPoints_value_ce')
    if probe:
        entry['constraint_probe'] = probe
        for key in (
            'stat_points_legal_mass',
            'stat_points_valid_int_mass',
            'stat_points_legal_given_valid',
            'dup_item_forbidden_mass',
            'dup_item_valid_item_mass',
            'dup_item_forbidden_valid_share',
        ):
            if key in probe:
                entry[f'probe_{key}'] = float(probe[key])


def _apply_phase_timings(
    entry: dict[str, Any],
    phase_timings: Mapping[str, float] | None,
    *,
    probe: dict[str, Any] | None = None,
) -> None:
    timings = phase_timings or {}
    fallback_probe = float(probe['seconds']) if (probe and 'seconds' in probe) else 0.0
    entry['train_seconds'] = round(float(timings.get('train_seconds', 0.0)), 3)
    entry['val_seconds'] = round(float(timings.get('val_seconds', 0.0)), 3)
    entry['guided_legality_seconds'] = round(float(timings.get('guided_legality_seconds', 0.0)), 3)
    entry['unguided_legality_seconds'] = round(float(timings.get('unguided_legality_seconds', 0.0)), 3)
    entry['probe_seconds'] = round(float(timings.get('probe_seconds', fallback_probe)), 3)
    entry['checkpoint_seconds'] = round(float(timings.get('checkpoint_seconds', 0.0)), 3)


def _flatten_epoch_entry(
    epoch: int,
    val_metrics: dict[str, Any],
    *,
    train_metrics: dict[str, Any] | None = None,
    legality: dict[str, Any] | None = None,
    probe: dict[str, Any] | None = None,
    epoch_seconds: float = 0.0,
    phase_timings: Mapping[str, float] | None = None,
    lr: float | None = None,
    step: int = 0,
    grad_norm: float | None = None,
    cfg: TrainConfig | None = None,
    vram_stats: dict[str, Any] | None = None,
    grad_norm_stats: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        'epoch': int(epoch),
        'step': int(step),
        'val_loss': float(val_metrics['loss']),
        'val_unweighted_ce': float(val_metrics['unweighted_ce']),
        'val_value_ce': float(val_metrics['value_ce']),
        'val_pad_ce': float(val_metrics['pad_ce']),
        'val_value_weighted_loss': float(val_metrics['value_weighted_loss']),
        'val_pad_weighted_loss': float(val_metrics['pad_weighted_loss']),
        'val_by_stratum': val_metrics['by_stratum'],
        'epoch_seconds': round(float(epoch_seconds), 3),
    }
    _attach_probe_fields(entry, val_metrics, probe)
    _apply_phase_timings(entry, phase_timings, probe=probe)
    if cfg is not None:
        entry.update({
            'micro_batch': int(cfg.micro_batch),
            'val_batch': int(cfg.val_batch),
            'legality_batch': int(cfg.legality_batch),
        })
    if vram_stats:
        entry.update(vram_stats)
    if train_metrics is not None:
        entry.update({
            'train_loss': float(train_metrics['loss']),
            'train_unweighted_ce': float(train_metrics['unweighted_ce']),
            'train_value_ce': float(train_metrics['value_ce']),
            'train_pad_ce': float(train_metrics['pad_ce']),
            'train_by_stratum': train_metrics.get('by_stratum', {}),
        })
    if lr is not None:
        entry['learning_rate'] = float(lr)
    if grad_norm is not None:
        entry['grad_norm'] = float(grad_norm)
    for key in ('grad_norm_mean', 'grad_norm_max'):
        if grad_norm_stats is not None and key in grad_norm_stats:
            entry[key] = float(grad_norm_stats[key])
    if legality:
        entry.update(legality)
    return entry


def _wandb_stratum_scalars(entry: dict[str, Any]) -> dict[str, float]:
    extra: dict[str, float] = {}
    for prefix, key in (('val_stratum', 'val_by_stratum'), ('train_stratum', 'train_by_stratum')):
        for k, s_metrics in (entry.get(key) or {}).items():
            extra[f'{prefix}/{k}_value_ce'] = float(s_metrics['value_ce'])
            extra[f'{prefix}/{k}_pad_ce'] = float(s_metrics['pad_ce'])
    return extra


def _wandb_probe_scalars(entry: dict[str, Any]) -> dict[str, float]:
    extra: dict[str, float] = {}
    for band, fields in (entry.get('val_by_t_band_field_value_ce') or {}).items():
        if not isinstance(fields, dict):
            continue
        for field, val in fields.items():
            if val is not None and math.isfinite(float(val)):
                extra[f'probe/{band}_{field}_value_ce'] = float(val)
    probe = entry.get('constraint_probe')
    if isinstance(probe, dict):
        for key, val in probe.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                extra[f'probe/{key}'] = float(val)
    return extra


def _flatten_offset_ranks(
    pad_diag: dict[str, Any],
    map_key: str,
    prefix: str,
    out: dict[str, float],
    *,
    namespace: str = 'pad_diag',
) -> None:
    for field, offsets in (pad_diag.get(map_key) or {}).items():
        for idx, val in enumerate(offsets):
            if val is not None and math.isfinite(float(val)):
                out[f'{namespace}/{prefix}_{field}_off{idx}'] = float(val)


def _flatten_pad_diag_dict(pad_diag: Mapping[str, Any], *, namespace: str = 'pad_diag') -> dict[str, float]:
    extra: dict[str, float] = {}
    for scalar_key in ('mid_slot_pad_rate_multitoken', 'leading_slot_pad_rate_multitoken'):
        val = pad_diag.get(scalar_key)
        if val is not None and math.isfinite(float(val)):
            extra[f'{namespace}/{scalar_key}'] = float(val)
    for map_key, prefix in (
        ('mean_commit_rank_by_field_offset', 'commit_rank'),
        ('mean_pad_commit_rank_by_field_offset', 'pad_commit_rank'),
        ('mean_content_commit_rank_by_field_offset', 'content_commit_rank'),
    ):
        _flatten_offset_ranks(dict(pad_diag), map_key, prefix, extra, namespace=namespace)
    for field, stats in (pad_diag.get('generated_name_lengths') or {}).items():
        if not isinstance(stats, dict):
            continue
        for stat_name in ('mean', 'p50', 'p90', 'train_mean', 'mean_delta_vs_train'):
            val = stats.get(stat_name)
            if val is not None and math.isfinite(float(val)):
                extra[f'{namespace}/name_len_{field}_{stat_name}'] = float(val)
    return extra


def _wandb_pad_diag_scalars(entry: dict[str, Any]) -> dict[str, float]:
    guided_pd = entry.get('pad_diagnostics') if isinstance(entry.get('pad_diagnostics'), Mapping) else None
    ung = entry.get('unguided_legality') if isinstance(entry.get('unguided_legality'), Mapping) else None
    ung_pd = ung.get('pad_diagnostics') if (ung is not None and isinstance(ung.get('pad_diagnostics'), Mapping)) else None
    extra: dict[str, float] = {}
    if ung_pd is not None:
        extra.update(_flatten_pad_diag_dict(ung_pd, namespace='pad_diag'))
    if guided_pd is not None:
        extra.update(_flatten_pad_diag_dict(guided_pd, namespace='guided/pad_diag'))
    return extra


def _resume_provenance(cfg: TrainConfig, spec: edata.EttinScaleSpec, table_sha256: str) -> dict[str, Any]:
    prov: dict[str, Any] = {
        'scale': cfg.scale,
        'init_mode': cfg.init_mode,
        'repo': spec.repo,
        'revision': spec.revision,
        'table_sha256': table_sha256,
        'epochs': int(cfg.epochs),
        'global_batch': int(cfg.global_batch),
        'peak_lr': float(cfg.peak_lr),
        'min_lr': float(cfg.min_lr),
        'lr_schedule': cfg.lr_schedule,
        'warmup_steps': int(cfg.warmup_steps),
        'adam_beta2': float(cfg.adam_beta2),
        'best_metric': cfg.best_metric,
        'stop_metric': cfg.stop_metric,
        'global_attn_every_n_layers': cfg.global_attn_every_n_layers,
        'mask_mix': [float(x) for x in cfg.mask_mix],
        'loss_weighting': eobj.canonical_loss_weighting(cfg.loss_weighting),
        'init_from_checkpoint': Path(cfg.init_from_checkpoint).name if cfg.init_from_checkpoint else None,
        'seed': int(cfg.seed),
        'val_strata_t': [float(t) for t in cfg.val_strata_t],
        'shuffle_slots': bool(cfg.shuffle_slots),
        'shuffle_moves': bool(cfg.shuffle_moves),
        'val_shuffle_slots': bool(cfg.val_shuffle_slots),
        'weights_mode': str(cfg.weights_mode),
        'mask_noise_source': eobj.mask_noise_source(cfg.masked_token_selection),
    }
    if cfg.init_from_checkpoint:
        init_path = Path(cfg.init_from_checkpoint)
        if init_path.is_file():
            prov['init_from_checkpoint_sha256'] = hashlib.sha256(init_path.read_bytes()).hexdigest()
    if cfg.best_metric == 'unguided_illegal_share':
        prov['unguided_legality_teams'] = int(cfg.unguided_legality_teams or 0)
        prov['unguided_decoding_order'] = str(cfg.unguided_decoding_order)
        prov['legality_seed'] = int(cfg.legality_seed)
        prov['legality_steps'] = int(cfg.legality_steps)
    elif cfg.best_metric == 'guided_illegal_share':
        prov['legality_teams'] = int(cfg.legality_teams)
        prov['guided_decoding_order'] = str(cfg.guided_decoding_order)
        prov['legality_seed'] = int(cfg.legality_seed)
        prov['legality_steps'] = int(cfg.legality_steps)
    return prov


def _open_validator(cfg: TrainConfig, custom_validate: Callable[[str], str | None] | None):
    if custom_validate is not None:
        return custom_validate, None
    from showdown_validator import Validator

    val = Validator(showdown=Path(cfg.showdown_dir) if cfg.showdown_dir else None)
    return val, val


def _log_entry(
    tracker: RunTracker | None,
    entry: dict[str, Any],
    *,
    lr: float | None,
    step: int,
    grad_norm: float | None,
    best_val_loss: float | None,
    best_illegal_share: float | None = None,
) -> None:
    if tracker is None:
        return
    merged = {
        **entry,
        **_wandb_stratum_scalars(entry),
        **_wandb_pad_diag_scalars(entry),
        **_wandb_probe_scalars(entry),
    }
    if best_illegal_share is not None:
        merged['best_illegal_share'] = float(best_illegal_share)
    tracker.log_epoch(merged, lr=lr, step=step, grad_norm=grad_norm, best_val_loss=best_val_loss)


def _run_eval_and_legality(
    ctx: _RunContext,
    validate_fn: Callable[[str], str | None],
    *,
    epoch: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, float]]:
    cfg = ctx.cfg
    ung_n = int(cfg.unguided_legality_teams or 0)
    if validate_fn is None or ung_n < 1:
        raise ValueError(
            'validate_fn and unguided_legality_teams >= 1 are required: '
            'every text diffusion training run must log per-epoch unguided rule-breaking shares (AGENTS.md)'
        )
    val_slots, val_moves = edata.resolve_val_shuffle_flags(cfg.val_shuffle_slots, cfg.shuffle_moves)
    val_metrics, val_seconds = _timed_phase(
        ctx.device,
        lambda: ctx.objective.evaluate_val(
            ctx.ema_net,
            ctx.val_x,
            ctx.val_w,
            batch_size=cfg.val_batch,
            strata_t=cfg.val_strata_t,
            shuffle_slots=val_slots,
            shuffle_moves=val_moves,
        ),
    )
    run_guided = cfg.should_evaluate_guided_legality(epoch)
    if run_guided:
        legality, guided_legality_seconds = _timed_phase(
            ctx.device,
            lambda: esample.evaluate_epoch_legality(
                ctx.ema_net,
                ctx.batcher,
                validate_fn,
                device=ctx.device,
                n_teams=cfg.legality_teams,
                ask=cfg.legality_ask,
                guidance=cfg.legality_guidance,
                steps=cfg.legality_steps,
                seed=cfg.legality_seed,
                batch_size=cfg.legality_batch,
                use_amp_bf16=ctx.use_amp,
                known_train_keys=ctx.known_train_keys,
                known_train_lineups=ctx.known_train_lineups,
                train_name_lengths=ctx.train_name_lengths,
                keep_samples=3 if cfg.smoke else 0,
                decoding_order=cfg.guided_decoding_order,
            ),
        )
    else:
        legality, guided_legality_seconds = {}, 0.0
    legality['guided_legality_evaluated'] = bool(run_guided)
    ung_leg, unguided_legality_seconds = _timed_phase(
        ctx.device,
        lambda: esample.evaluate_epoch_legality(
            ctx.ema_net,
            ctx.batcher,
            validate_fn,
            device=ctx.device,
            n_teams=ung_n,
            ask=None,
            guidance=1.0,
            steps=cfg.legality_steps,
            seed=cfg.legality_seed,
            batch_size=min(cfg.legality_batch, ung_n),
            use_amp_bf16=ctx.use_amp,
            known_train_keys=ctx.known_train_keys,
            known_train_lineups=ctx.known_train_lineups,
            train_name_lengths=ctx.train_name_lengths,
            keep_samples=3 if cfg.smoke else 0,
            decoding_order=cfg.unguided_decoding_order,
        ),
    )
    legality['unguided_legality'] = ung_leg
    if cfg.constraint_probe_teams > 0:
        probe, probe_seconds = _timed_phase(
            ctx.device,
            lambda: ctx.objective.evaluate_constraint_probes(
                ctx.ema_net,
                ctx.val_x,
                ctx.val_w,
                max_teams=cfg.constraint_probe_teams,
                batch_size=cfg.val_batch,
            ),
        )
    else:
        probe, probe_seconds = {}, 0.0
    timings = {
        'val_seconds': val_seconds,
        'guided_legality_seconds': guided_legality_seconds,
        'unguided_legality_seconds': unguided_legality_seconds,
        'probe_seconds': probe_seconds,
    }
    return val_metrics, legality, probe, timings


def _build_run_record(
    ctx: _RunContext,
    *,
    stopped_epoch: int,
    stop_reason: str,
    minutes: float,
    curves: list[dict[str, Any]],
) -> dict[str, Any]:
    cfg, spec = ctx.cfg, ctx.spec
    return {
        'run_name': ctx.run_name,
        'reader_name': ctx.display_name,
        'arm_code': spec.arm_code(cfg.init_mode),
        'scale': cfg.scale,
        'init_mode': cfg.init_mode,
        'repo': spec.repo,
        'revision': spec.revision,
        'git_commit': eckpt.collect_provenance()['git_commit'],
        'table_sha256': ctx.data['sha256'],
        'n_train': len(ctx.train_x),
        'val_rows': len(ctx.val_x),
        'val_nats_1024_excluded': int(ctx.nats_excluded),
        'device': ctx.device.type,
        'amp_dtype': 'bfloat16' if ctx.use_amp else 'float32',
        'weights_mode': ctx.precision.mode,
        'accelerator': dict(ctx.accelerator),
        'guided_legality_mode': cfg.guided_legality_mode,
        'guided_legality_every': cfg.guided_legality_every,
        'guided_decoding_order': cfg.guided_decoding_order,
        'unguided_decoding_order': cfg.unguided_decoding_order,
        **ctx.selection.summary(),
        'stopped_epoch': int(stopped_epoch),
        'stop_reason': stop_reason,
        'minutes': round(float(minutes), 3),
        'wandb': ctx.tracker.metadata() if ctx.tracker is not None else None,
        'vram_autotune': ctx.vram_autotune,
        'config': cfg.model_dump(),
        'train_name_lengths': ctx.train_name_lengths,
        'curves': curves,
    }


def _slice_dataset(data: dict[str, Any], cfg: TrainConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_x, train_w = data['train_x'], data['train_w']
    val_x, val_w = data['val_x'], data['val_w']
    if cfg.max_train_rows is not None:
        train_x, train_w = train_x[:cfg.max_train_rows], train_w[:cfg.max_train_rows]
    if cfg.max_val_rows is not None:
        val_x, val_w = val_x[:cfg.max_val_rows], val_w[:cfg.max_val_rows]
    return train_x, train_w, val_x, val_w


def _save_run_ema_checkpoint(
    ctx: _RunContext,
    path: Path,
    *,
    epoch: int,
    step: int,
    best_val_loss: float,
) -> None:
    cfg = ctx.cfg
    sel = ctx.selection.summary()
    eckpt.save_ema_checkpoint(
        path,
        ctx.ema_net,
        scale=cfg.scale,
        init_mode=cfg.init_mode,
        epoch=epoch,
        step=step,
        best_epoch=sel['best_epoch'],
        best_val_loss=best_val_loss,
        best_val_loss_at_best_epoch=sel['best_val_loss_at_best_epoch'],
        best_metric=cfg.best_metric,
        best_metric_value=sel['best_metric_value'],
        best_selection_key=sel['best_selection_key'],
        best_illegal_share=sel['best_illegal_share'],
        best_unreadable_share=sel['best_unreadable_share'],
        best_errors_per_team=sel['best_errors_per_team'],
        guided_decoding_order=cfg.guided_decoding_order,
        unguided_decoding_order=cfg.unguided_decoding_order,
        config=cfg.model_dump(),
        global_attn_every_n_layers=cfg.global_attn_every_n_layers,
    )


def _save_epoch_checkpoints(
    ctx: _RunContext,
    *,
    epoch: int,
    step: int,
    is_best: bool,
    best_val_loss: float,
) -> None:
    cfg = ctx.cfg
    if is_best:
        _save_run_ema_checkpoint(
            ctx, ctx.out_dir / f'{ctx.run_name}.pt', epoch=epoch, step=step, best_val_loss=best_val_loss
        )
    if cfg.is_matched_epoch(epoch):
        ep_dir = ctx.out_dir / ctx.run_name
        _save_run_ema_checkpoint(
            ctx, ep_dir / f'{ctx.run_name}_ep{epoch:02d}.pt', epoch=epoch, step=step, best_val_loss=best_val_loss
        )


def _determine_resume_stop_reason(
    cfg: TrainConfig,
    selection: TrainingSelection,
    control_guard: ControlCurveGuard,
    start_epoch: int,
    saved_term_reason: str | None,
) -> str | None:
    if start_epoch <= 0:
        return None
    if saved_term_reason in PERMANENT_STOP_REASONS:
        return saved_term_reason
    if selection.should_stop(start_epoch):
        return 'early_stopping'
    if control_guard.should_stop():
        return 'worse_than_control'
    end_epoch = cfg.effective_end_epoch()
    if start_epoch >= end_epoch:
        return 'scheduled_stop' if end_epoch < cfg.epochs else 'epoch_cap'
    return None


def _apply_control_guard(entry: dict[str, Any], epoch: int, control_guard: ControlCurveGuard) -> bool:
    ctrl_val, worse_stop = control_guard.observe(epoch, entry['val_loss'])
    if ctrl_val is not None:
        entry['control_val_loss'] = float(ctrl_val)
        entry['val_loss_delta_vs_control'] = float(entry['val_loss']) - float(ctrl_val)
        entry['worse_than_control_streak'] = int(control_guard.consecutive_worse)
    return worse_stop


def _finalize_already_stopped(
    ctx: _RunContext,
    *,
    start_epoch: int,
    step: int,
    curves: list[dict[str, Any]],
    stop_reason: str,
) -> dict[str, Any]:
    """Repair missing final weights or stale run JSON when resuming after a terminal epoch."""
    cfg = ctx.cfg
    best_vl = ctx.selection.best_val_loss
    best_vl_num = float(ctx.selection.stopper.best) if best_vl is None else best_vl
    final_ckpt_path = ctx.out_dir / f'{ctx.run_name}_final.pt'
    existing_ep = eckpt.peek_checkpoint_epoch(final_ckpt_path)
    if existing_ep is None or existing_ep < start_epoch:
        _save_run_ema_checkpoint(
            ctx, final_ckpt_path, epoch=start_epoch, step=step, best_val_loss=best_vl_num
        )
    existing = json.loads(ctx.results_path.read_text()) if ctx.results_path.exists() else None
    stale_json = (
        existing is None
        or existing.get('stop_reason') == 'running'
        or int(existing.get('stopped_epoch', -1)) < start_epoch
        or len(existing.get('curves') or ()) < len(curves)
    )
    if not stale_json:
        return existing
    vram_autotune = (existing or {}).get('vram_autotune') or vram_tune.load_vram_receipt(
        cfg.vram_receipt_path, strict=False
    )
    ctx_final = ctx.model_copy(update={'vram_autotune': vram_autotune})
    final_record = _build_run_record(
        ctx_final,
        stopped_epoch=start_epoch,
        stop_reason=stop_reason,
        minutes=float((existing or {}).get('minutes', 0.0)),
        curves=curves,
    )
    eckpt.atomic_write_json(ctx.results_path, final_record)
    if ctx.tracker is not None:
        ctx.tracker.log_summary(final_record, stop_reason=stop_reason, checkpoint_name=f'{ctx.run_name}.pt')
    return final_record


def _build_or_load_model(
    cfg: TrainConfig,
    model: torch.nn.Module | None,
    *,
    device: torch.device,
) -> tuple[torch.nn.Module, TrainConfig]:
    if cfg.init_from_checkpoint:
        net, meta = eckpt.load_ema_checkpoint(
            cfg.init_from_checkpoint,
            device=device,
            expected_scale=cfg.scale,
            global_attn_every_n_layers=cfg.global_attn_every_n_layers,
            grad_checkpointing=cfg.grad_checkpointing,
            model=model,
            eval_mode=False,
        )
        eff_attn = meta.get('global_attn_every_n_layers')
        effective_cfg = (
            cfg.with_updates(global_attn_every_n_layers=int(eff_attn))
            if (cfg.global_attn_every_n_layers is None and eff_attn is not None)
            else cfg
        )
        return net, effective_cfg

    net = (
        eckpt.build_model(
            cfg.scale,
            init_mode=cfg.init_mode,
            seed=cfg.seed,
            grad_checkpointing=cfg.grad_checkpointing,
            global_attn_every_n_layers=cfg.global_attn_every_n_layers,
        )
        if model is None
        else model
    )
    eckpt.enforce_model_invariants(net, global_attn_every_n_layers=cfg.global_attn_every_n_layers)
    return net.to(device), cfg


def _format_div_novelty_bits(stats: dict[str, Any]) -> str:
    bits: list[str] = []
    if stats.get('distinct_lineups') is not None:
        bits.append(f'lu={int(stats["distinct_lineups"])}/{int(stats.get("legality_teams", 0))}')
    if stats.get('effective_species') is not None:
        bits.append(f'eff_sp={float(stats["effective_species"]):.1f}')
    if stats.get('distinct_novel_lineups_legal') is not None:
        bits.append(f'novel_lu={int(stats["distinct_novel_lineups_legal"])}')
    elif stats.get('distinct_novel_lineups') is not None:
        bits.append(f'novel_lu={int(stats["distinct_novel_lineups"])}')
    return ' '.join(bits)


def _format_phase_timing_bits(entry: dict[str, Any]) -> str:
    parts = [
        (label, entry.get(key))
        for label, key in (
            ('train', 'train_seconds'),
            ('validation', 'val_seconds'),
            ('guided legality', 'guided_legality_seconds'),
            ('unguided legality', 'unguided_legality_seconds'),
            ('probe', 'probe_seconds'),
            ('checkpoint', 'checkpoint_seconds'),
        )
        if entry.get(key) is not None
    ]
    return (' (' + ', '.join(f'{label}={float(val):.1f}s' for label, val in parts) + ')') if parts else ''


def _reconcile_resumed_curve_timings(
    curves: list[dict[str, Any]],
    results_path: Path,
    *,
    resumed: bool = True,
) -> None:
    """Restore finalized checkpoint/epoch timings from `{run_name}.json` after loading `{run_name}_resume.pt`."""
    if not resumed or not curves or not results_path.is_file():
        return
    try:
        raw = json.loads(results_path.read_text())
    except (OSError, ValueError):
        return
    saved_curves = raw.get('curves') if isinstance(raw, dict) else ()
    if not isinstance(saved_curves, list):
        return
    by_key = {
        (int(row['epoch']), int(row.get('step', 0))): row
        for row in saved_curves
        if isinstance(row, dict) and 'epoch' in row
    }
    for row in curves:
        saved = by_key.get((int(row['epoch']), int(row.get('step', 0))))
        if saved is None:
            continue
        for key in ('checkpoint_seconds', 'epoch_seconds'):
            if key in saved:
                row[key] = saved[key]


def _format_epoch_log_line(display_name: str, epoch: int, end_epoch: int, step: int, entry: dict[str, Any]) -> str:
    ctrl_note = ''
    if 'control_val_loss' in entry:
        ctrl_note = f' (ctrl {entry["control_val_loss"]:.4f}, streak {entry["worse_than_control_streak"]})'
    div_bits = _format_div_novelty_bits(entry)
    div_str = f' ({div_bits})' if div_bits else ''
    guided_ill = entry.get('illegal_share')
    guided_str = f'illegal {float(guided_ill):.1%}{div_str}' if guided_ill is not None else 'guided skipped'
    unguided_str = ''
    ung = entry.get('unguided_legality')
    if isinstance(ung, dict) and ung.get('illegal_share') is not None:
        ung_div = _format_div_novelty_bits(ung)
        unguided_str = f' | unguided illegal {ung["illegal_share"]:.1%}' + (f' ({ung_div})' if ung_div else '')
    probe_bits: list[str] = []
    if entry.get('high_t_item_value_ce') is not None:
        probe_bits.append(f'hiT_item={entry["high_t_item_value_ce"]:.3f}')
    if entry.get('high_t_statPoints_value_ce') is not None:
        probe_bits.append(f'hiT_sp={entry["high_t_statPoints_value_ce"]:.3f}')
    if entry.get('probe_stat_points_legal_mass') is not None:
        probe_bits.append(f'sp<=66={entry["probe_stat_points_legal_mass"]:.1%}')
    if entry.get('probe_dup_item_forbidden_valid_share') is not None:
        probe_bits.append(f'dupIt={entry["probe_dup_item_forbidden_valid_share"]:.1%}')
    probe_str = (' | ' + ' '.join(probe_bits)) if probe_bits else ''
    timing_bits = _format_phase_timing_bits(entry)
    return (
        f'[{display_name}] ep {epoch:02d}/{end_epoch} | step {step} | '
        f'train {entry["train_loss"]:.4f} (value-token {entry["train_value_ce"]:.3f}, pad-token {entry["train_pad_ce"]:.3f}) | '
        f'validation {entry["val_loss"]:.4f}{ctrl_note} (unw {entry["val_unweighted_ce"]:.4f}, '
        f'value-token {entry["val_value_ce"]:.3f}, pad-token {entry["val_pad_ce"]:.3f}) | '
        f'{guided_str}{unguided_str}{probe_str} | {entry["epoch_seconds"]:.1f}s{timing_bits}'
    )


def _run_epoch_zero(
    ctx: _RunContext,
    val_callable: Callable[[str], str | None],
    curves: list[dict[str, Any]],
    *,
    end_epoch: int,
) -> str | None:
    t0 = time.perf_counter()
    if ctx.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(ctx.device)
    val_m, leg_m, probe_m, eval_timings = _run_eval_and_legality(ctx, val_callable, epoch=0)
    entry0 = _flatten_epoch_entry(
        0, val_m, legality=leg_m, probe=probe_m, epoch_seconds=time.perf_counter() - t0,
        phase_timings={'train_seconds': 0.0, **eval_timings, 'checkpoint_seconds': 0.0},
        step=0, cfg=ctx.cfg, vram_stats=vram_tune.cuda_epoch_vram_stats(ctx.device),
    )
    decision = ctx.selection.observe_entry(0, entry0, step=0)
    if decision.non_finite:
        _, reason = _abort_non_finite_epoch(
            ctx, entry0, epoch=0, end_epoch=end_epoch, step=0,
            last_lr=0.0, last_gn=None, curves=curves, log_to_wandb=True,
        )
        return reason
    curves.append(entry0)
    best_vl0 = ctx.selection.best_val_loss
    best_vl0_num = float(entry0['val_loss']) if best_vl0 is None else best_vl0
    best_ill0 = ctx.selection.summary()['best_illegal_share']
    _, ckpt_sec = _timed_phase(
        ctx.device,
        lambda: _save_epoch_checkpoints(ctx, epoch=0, step=0, is_best=decision.is_best, best_val_loss=best_vl0_num),
    )
    entry0['checkpoint_seconds'] = round(ckpt_sec, 3)
    entry0['epoch_seconds'] = round(time.perf_counter() - t0, 3)
    eckpt.atomic_write_json(
        ctx.results_path,
        _build_run_record(
            ctx,
            stopped_epoch=0,
            stop_reason='running',
            minutes=(time.perf_counter() - ctx.t_start) / 60.0,
            curves=curves,
        ),
    )
    _log_entry(ctx.tracker, entry0, lr=0.0, step=0, grad_norm=None, best_val_loss=best_vl0_num, best_illegal_share=best_ill0)
    return None


def _abort_non_finite_epoch(
    ctx: _RunContext,
    entry: dict[str, Any],
    *,
    epoch: int,
    end_epoch: int,
    step: int,
    last_lr: float,
    last_gn: float | None,
    curves: list[dict[str, Any]],
    log_to_wandb: bool,
) -> tuple[int, str]:
    entry['non_finite'] = True
    curves.append(entry)
    if log_to_wandb:
        _log_entry(
            ctx.tracker,
            entry,
            lr=last_lr,
            step=step,
            grad_norm=last_gn,
            best_val_loss=ctx.selection.best_val_loss,
            best_illegal_share=ctx.selection.summary()['best_illegal_share'],
        )
    # Note: resume.pt records checkpoint_seconds prior to its own write; normal resumes reconcile from {run_name}.json.
    eckpt.save_resume_state(
        ctx.resume_path, ctx.net, ctx.ema_net, ctx.precision, ctx.selection,
        epoch=epoch, step=step, curves=curves, provenance=ctx.provenance,
        wandb_run_id=ctx.wandb_run_id, control_guard=ctx.control_guard,
        terminal_stop_reason='non_finite_loss',
    )
    print(f'[{ctx.display_name}] ep {epoch:02d}/{end_epoch} | NON-FINITE LOSS — stopping cleanly.', flush=True)
    return step, 'non_finite_loss'


def _step_epoch(
    ctx: _RunContext,
    epoch: int,
    end_epoch: int,
    *,
    val_callable: Callable[[str], str | None],
    step: int,
    curves: list[dict[str, Any]],
) -> tuple[int, str | None]:
    t_ep = time.perf_counter()
    if ctx.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(ctx.device)
    ep_rng = np.random.default_rng(ctx.cfg.seed * 100_003 + epoch)
    mask_gen = torch.Generator(device=ctx.train_objective.noise_device).manual_seed(ctx.cfg.seed * 1_000_003 + epoch)
    (train_m, step, last_lr, grad_norm_stats), train_sec = _timed_phase(
        ctx.device,
        lambda: _train_one_epoch(ctx, step=step, epoch_rng=ep_rng, mask_gen=mask_gen),
    )
    last_gn = grad_norm_stats['grad_norm']
    if train_m.get('non_finite') or not math.isfinite(float(train_m['loss'])):
        entry = {
            'epoch': int(epoch), 'step': int(step), 'train_loss': None, 'val_loss': None,
            'learning_rate': float(last_lr), 'epoch_seconds': round(time.perf_counter() - t_ep, 3),
        }
        _apply_phase_timings(entry, {'train_seconds': train_sec})
        return _abort_non_finite_epoch(
            ctx, entry, epoch=epoch, end_epoch=end_epoch, step=step,
            last_lr=last_lr, last_gn=None, curves=curves, log_to_wandb=False,
        )

    val_m, leg_m, probe_m, eval_timings = _run_eval_and_legality(ctx, val_callable, epoch=epoch)
    entry = _flatten_epoch_entry(
        epoch, val_m, train_metrics=train_m, legality=leg_m, probe=probe_m,
        epoch_seconds=time.perf_counter() - t_ep,
        phase_timings={'train_seconds': train_sec, **eval_timings, 'checkpoint_seconds': 0.0},
        lr=last_lr, step=step, grad_norm=last_gn,
        cfg=ctx.cfg, vram_stats=vram_tune.cuda_epoch_vram_stats(ctx.device), grad_norm_stats=grad_norm_stats,
    )
    decision = ctx.selection.observe_entry(epoch, entry, step=step, train_loss=float(train_m['loss']))
    if decision.non_finite:
        return _abort_non_finite_epoch(
            ctx, entry, epoch=epoch, end_epoch=end_epoch, step=step,
            last_lr=last_lr, last_gn=last_gn, curves=curves, log_to_wandb=True,
        )

    worse_stop = _apply_control_guard(entry, epoch, ctx.control_guard)
    early_reason = 'early_stopping' if decision.should_stop else ('worse_than_control' if worse_stop else None)
    curves.append(entry)
    best_vl = ctx.selection.best_val_loss
    best_vl_num = float(entry['val_loss']) if best_vl is None else best_vl
    best_ill = ctx.selection.summary()['best_illegal_share']
    _sync_device(ctx.device)
    t_ckpt = time.perf_counter()
    _save_epoch_checkpoints(ctx, epoch=epoch, step=step, is_best=decision.is_best, best_val_loss=best_vl_num)
    entry['checkpoint_seconds'] = round(time.perf_counter() - t_ckpt, 3)
    entry['epoch_seconds'] = round(time.perf_counter() - t_ep, 3)
    # Note: resume.pt records checkpoint_seconds prior to its own write; normal resumes reconcile from {run_name}.json.
    eckpt.save_resume_state(
        ctx.resume_path, ctx.net, ctx.ema_net, ctx.precision, ctx.selection,
        epoch=epoch, step=step, curves=curves, provenance=ctx.provenance,
        wandb_run_id=ctx.wandb_run_id, control_guard=ctx.control_guard,
        terminal_stop_reason=early_reason,
    )
    _sync_device(ctx.device)
    entry['checkpoint_seconds'] = round(time.perf_counter() - t_ckpt, 3)
    entry['epoch_seconds'] = round(time.perf_counter() - t_ep, 3)
    record = _build_run_record(
        ctx,
        stopped_epoch=epoch,
        stop_reason=early_reason or 'running',
        minutes=(time.perf_counter() - ctx.t_start) / 60.0,
        curves=curves,
    )
    eckpt.atomic_write_json(ctx.results_path, record)
    _log_entry(ctx.tracker, entry, lr=last_lr, step=step, grad_norm=last_gn, best_val_loss=best_vl_num, best_illegal_share=best_ill)
    print(_format_epoch_log_line(ctx.display_name, epoch, end_epoch, step, entry), flush=True)
    return step, early_reason


def _build_run_context(
    cfg: TrainConfig,
    *,
    model: torch.nn.Module | None,
    tokenizer: Any,
    dataset: dict[str, Any] | None,
    tracker: RunTracker | None,
    t_start: float,
) -> _RunContext:
    spec = edata.ETTIN_SCALES[cfg.scale]
    run_name = cfg.run_name or spec.arm_code(cfg.init_mode)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = eckpt.resolve_device(cfg.device)
    use_amp = eckpt.resolve_amp_bf16(cfg.amp_bf16, device)
    weights_mode = eprec.resolve_weights_mode(cfg.weights_mode, device)
    train_use_amp = bool(use_amp and weights_mode == 'fp32')
    tf32_flags = eckpt.configure_cuda_accelerator(device, enable_tf32=cfg.tf32)
    tok = eckpt.load_tokenizer(cfg.scale) if tokenizer is None else tokenizer
    batcher = edata.EttinFastBatcher(tok)
    data = edata.load_214k_npz(Path(cfg.table_path)) if dataset is None else dataset
    train_x, train_w, val_x, val_w = _slice_dataset(data, cfg)
    net, cfg = _build_or_load_model(cfg, model, device=device)
    assert cfg.peak_lr is not None  # Resolved by TrainConfig validator.
    precision = eprec.build_weight_precision(
        net, mode=weights_mode, lr=cfg.peak_lr, weight_decay=cfg.weight_decay, beta2=cfg.adam_beta2, seed=cfg.seed,
    )
    ema_net = precision.build_ema_model()
    net_params = tuple(net.parameters())
    ema_params = tuple(ema_net.parameters())
    objective = eobj.EttinMdlmObjective(
        batcher,
        device=device,
        mask_mix=cfg.mask_mix,
        loss_weighting=cfg.loss_weighting,
        use_amp_bf16=use_amp,
        ce_chunk_tokens=cfg.ce_chunk_tokens,
        masked_token_selection=cfg.masked_token_selection,
    )
    train_objective = objective if train_use_amp == use_amp else eobj.EttinMdlmObjective(
        batcher,
        device=device,
        mask_mix=cfg.mask_mix,
        loss_weighting=cfg.loss_weighting,
        use_amp_bf16=train_use_amp,
        ce_chunk_tokens=cfg.ce_chunk_tokens,
        masked_token_selection=cfg.masked_token_selection,
    )
    use_pin = bool(device.type == 'cuda' and cfg.pin_memory and torch.cuda.is_available())
    want_compile, compile_reason = eckpt.resolve_torch_compile(cfg.compile_model, device)
    accelerator: dict[str, Any] = {
        'device': device.type,
        'amp_bf16': bool(use_amp),
        'train_amp_bf16': train_use_amp,
        'weights_mode': precision.mode,
        'tf32_matmul': bool(tf32_flags['tf32_matmul']),
        'tf32_cudnn': bool(tf32_flags['tf32_cudnn']),
        'fused_adamw': precision.uses_fused,
        'foreach_ema': ema_uses_foreach(device),
        'pinned_memory': use_pin,
        'non_blocking_h2d': use_pin,
        'batch_prefetch': bool(cfg.prefetch_batches > 0),
        'prefetch_batches': int(cfg.prefetch_batches),
        'device_loss_accum': True,
        'val_cache': True,
        'sparse_masked_decode': True,
        'vectorized_decode_sampling': True,
        'ce_chunk_tokens': int(cfg.ce_chunk_tokens),
        'masked_token_selection': str(cfg.masked_token_selection),
        'sdpa_unpadded_fast_path': eckpt.supports_unpadded_sdpa_fast_path(net),
        'torch_compile': bool(want_compile),
        'torch_compile_reason': compile_reason,
        'compile_lm_head_chunk': bool(want_compile and cfg.ce_chunk_tokens > 0),
    }
    start_fn = getattr(tracker, 'start', None)
    if callable(start_fn):
        start_fn(config={f'accel_{k}': v for k, v in accelerator.items()})
    selection = TrainingSelection(
        best_metric=cfg.best_metric,
        stop_metric=cfg.stop_metric,
        patience=cfg.patience or None,
        threshold=cfg.early_stopping_threshold,
    )
    expected_val_ordering = edata.resolve_val_shuffle_flags(cfg.val_shuffle_slots, cfg.shuffle_moves)
    ctrl_losses = (
        load_control_val_losses(cfg.control_curve_path, expected_val_ordering=expected_val_ordering)
        if cfg.control_curve_path
        else None
    )
    control_guard = ControlCurveGuard(
        ctrl_losses,
        after_epoch=cfg.worse_than_control_after_epoch,
        patience=cfg.worse_than_control_patience,
    )
    steps_per_epoch = max(1, math.ceil(len(train_x) / cfg.global_batch))
    lr_at = lr_sched.make_lr_at(
        cfg.lr_schedule,
        peak_lr=cfg.peak_lr,
        total_steps=max(1, steps_per_epoch * cfg.epochs),
        warmup_steps=cfg.warmup_steps,
        min_lr=cfg.min_lr,
    )
    return _RunContext(
        cfg=cfg,
        spec=spec,
        run_name=run_name,
        display_name=reader_run_name(cfg.scale, cfg.init_mode, run_name, cfg.reader_name),
        out_dir=out_dir,
        results_path=out_dir / f'{run_name}.json',
        resume_path=out_dir / f'{run_name}_resume.pt',
        device=device,
        use_amp=use_amp,
        batcher=batcher,
        objective=objective,
        train_objective=train_objective,
        data=data,
        train_x=train_x,
        train_w=train_w,
        val_x=val_x,
        val_w=val_w,
        known_train_keys=team_codec.canonical_team_keys_from_npz(train_x, batcher.vocab),
        known_train_lineups=team_codec.canonical_lineups_from_npz(train_x, batcher.vocab),
        train_name_lengths=edata.training_name_length_reference(batcher, train_x),
        net=net,
        ema_net=ema_net,
        net_params=net_params,
        ema_params=ema_params,
        precision=precision,
        accelerator=accelerator,
        selection=selection,
        control_guard=control_guard,
        lr_at=lr_at,
        provenance=_resume_provenance(cfg, spec, data['sha256']),
        nats_excluded=int(data.get('n_val_nats_excluded', 0)),
        tracker=tracker,
        wandb_run_id=getattr(getattr(tracker, 'run', None), 'id', None) if tracker is not None else None,
        t_start=t_start,
    )


def _finalize_run(
    ctx: _RunContext,
    *,
    stopped_epoch: int,
    step: int,
    stop_reason: str,
    curves: list[dict[str, Any]],
) -> dict[str, Any]:
    best_vl = ctx.selection.best_val_loss
    best_vl_final = float(ctx.selection.stopper.best) if best_vl is None else best_vl
    _save_run_ema_checkpoint(
        ctx, ctx.out_dir / f'{ctx.run_name}_final.pt', epoch=stopped_epoch, step=step, best_val_loss=best_vl_final
    )
    final_record = _build_run_record(
        ctx,
        stopped_epoch=stopped_epoch,
        stop_reason=stop_reason,
        minutes=(time.perf_counter() - ctx.t_start) / 60.0,
        curves=curves,
    )
    eckpt.atomic_write_json(ctx.results_path, final_record)
    if ctx.tracker is not None:
        ctx.tracker.log_summary(final_record, stop_reason=stop_reason, checkpoint_name=f'{ctx.run_name}.pt')
    return final_record


def _sync_autotune_wandb_config(
    tracker: RunTracker | None,
    cfg: TrainConfig,
    tuned: dict[str, Any] | None,
) -> None:
    if tracker is None or tuned is None:
        return
    start_fn = getattr(tracker, 'start', None)
    if not callable(start_fn):
        return
    start_fn(
        config={
            'micro_batch': cfg.micro_batch,
            'val_batch': cfg.val_batch,
            'legality_batch': cfg.legality_batch,
            'vram_autotune_peak_pct': tuned.get('peak_vram_pct'),
            'vram_autotune_source': tuned.get('source', 'live_autotune'),
        }
    )


def _load_active_vram_receipt(cfg: TrainConfig, *, strict: bool) -> dict[str, Any] | None:
    """Load `--vram-receipt` checked against the active batches; an explicit micro batch override is recorded."""
    micro = int(cfg.micro_batch or 0)
    return vram_tune.load_vram_receipt(
        cfg.vram_receipt_path,
        active_batches={
            'micro_batch': micro,
            'val_batch': int(cfg.val_batch),
            'legality_batch': int(cfg.legality_batch),
        },
        strict=strict,
        explicit_batches={'micro_batch': micro} if cfg.micro_batch_overrides_receipt else None,
    )


def _maybe_autotune_cuda_batches(ctx: _RunContext) -> tuple[TrainConfig, dict[str, Any] | None]:
    cfg = ctx.cfg
    if not (cfg.auto_batch and ctx.device.type == 'cuda' and cfg.auto_batch_fields):
        receipt = _load_active_vram_receipt(cfg, strict=True)
        _sync_autotune_wandb_config(ctx.tracker, cfg, receipt)
        return cfg, receipt
    knobs = make_cuda_vram_knobs(
        ctx.net,
        ctx.batcher,
        ctx.train_x,
        ctx.train_w,
        ctx.val_x,
        ctx.val_w,
        objective=ctx.objective,
        global_batch=cfg.global_batch,
        base_micro_batch=cfg.micro_batch,
        base_val_batch=cfg.val_batch,
        base_legality_batch=cfg.legality_batch,
        legality_teams=cfg.effective_legality_teams_cap(),
        val_strata_t=cfg.val_strata_t,
        legality_ask=cfg.legality_ask if cfg.guided_legality_enabled else None,
        legality_guidance=cfg.legality_guidance if cfg.guided_legality_enabled else 1.0,
        tune_fields=cfg.auto_batch_fields,
        optimizer=ctx.precision.optimizer,
        include_ema_overhead=False,
        include_optim_overhead=True,
        train_objective=ctx.train_objective,
        eval_model=None if ctx.precision.mode == 'fp32' else ctx.ema_net,
    )
    report = vram_tune.autotune_cuda_batches(
        knobs,
        device=ctx.device,
        target_vram_frac=cfg.target_vram_frac,
        metadata={'global_batch': int(cfg.global_batch)},
    )
    tuned = report.to_receipt_dict()
    tuned['source'] = 'live_autotune'
    updated = cfg.with_updates(
        micro_batch=report.batch_for('micro_batch'),
        val_batch=report.batch_for('val_batch'),
        legality_batch=report.batch_for('legality_batch'),
    )
    print(
        f'[{ctx.display_name}] CUDA VRAM autotune ({tuned["gpu_name"]}, '
        f'{tuned["total_mem_mib"]:.0f} MiB, target {cfg.target_vram_frac:.0%}): '
        f'micro_batch={updated.micro_batch} (alloc {tuned["micro_batch_peak_alloc_mib"]:.0f} / res {tuned["micro_batch_peak_reserved_mib"]:.0f} MiB, {tuned["micro_batch_vram_pct"]:.1f}%), '
        f'val_batch={updated.val_batch} ({tuned["val_batch_vram_pct"]:.1f}%), '
        f'legality_batch={updated.legality_batch} ({tuned["legality_batch_vram_pct"]:.1f}%)',
        flush=True,
    )
    if not report.passed:
        print(
            f'[{ctx.display_name}] WARNING: smallest candidate batch exceeded target VRAM ceiling '
            f'({cfg.target_vram_frac:.0%}); peak={tuned["peak_vram_pct"]:.1f}% '
            f'(fits: micro={tuned["micro_batch_fits_target"]}, val={tuned["val_batch_fits_target"]}, '
            f'legality={tuned["legality_batch_fits_target"]})',
            file=sys.stderr,
            flush=True,
        )
    _sync_autotune_wandb_config(ctx.tracker, updated, tuned)
    return updated, tuned


def _assert_runtime_ordering_contract(ctx: _RunContext, *, min_rows: int = 256, sample_rows: int = 4096) -> None:
    """Verify assembled training and deterministic validation rows have no alphabetical bias when shuffling is on."""
    cfg = ctx.cfg
    val_slots, val_moves = edata.resolve_val_shuffle_flags(cfg.val_shuffle_slots, cfg.shuffle_moves)
    if not (cfg.shuffle_slots and cfg.shuffle_moves and val_slots and val_moves):
        print(
            f'[{ctx.display_name}] ordering notice: shuffle_slots={cfg.shuffle_slots}, '
            f'shuffle_moves={cfg.shuffle_moves}, val_shuffle_slots={val_slots}, val_shuffle_moves={val_moves}',
            flush=True,
        )
    if cfg.shuffle_slots and cfg.shuffle_moves and len(ctx.train_x) >= min_rows:
        n_tr = min(int(sample_rows), len(ctx.train_x))
        guard_rng = np.random.default_rng(cfg.seed * 7919 + 17)
        idx = guard_rng.choice(len(ctx.train_x), size=n_tr, replace=False)
        _, shuf_tr, _ = ctx.batcher.assemble(
            ctx.train_x[idx], ctx.train_w[idx],
            shuffle_slots=cfg.shuffle_slots, shuffle_moves=cfg.shuffle_moves, rng=guard_rng,
        )
        edata.assert_no_ordering_bias(shuf_tr, ctx.batcher.vocab)
    if val_slots and val_moves and len(ctx.val_x) >= min_rows:
        n_val = min(int(sample_rows), len(ctx.val_x))
        shuf_val = edata.deterministic_shuffle_rows_84(
            ctx.val_x[:n_val], empty_move_id=ctx.batcher.empty_move_id,
            shuffle_slots=val_slots, shuffle_moves=val_moves,
        )
        edata.assert_no_ordering_bias(shuf_val, ctx.batcher.vocab)


def build_wsd_cooldown_config(
    trunk_cfg: TrainConfig,
    trunk_checkpoint: str | Path,
    *,
    run_name: str | None = None,
    reader_name: str | None = None,
    out_dir: str | Path | None = None,
    micro_batch: int | None = None,
    val_batch: int | None = None,
    legality_batch: int | None = None,
    auto_batch: bool | None = None,
) -> TrainConfig:
    """Build the `1 - sqrt(progress)` WSD cooldown `TrainConfig` branching from the trunk's best EMA checkpoint."""
    if int(trunk_cfg.cooldown_epochs) < 1:
        raise ValueError(f'build_wsd_cooldown_config requires cooldown_epochs >= 1, got {trunk_cfg.cooldown_epochs}')
    spec = edata.ETTIN_SCALES[trunk_cfg.scale]
    trunk_name = trunk_cfg.run_name or spec.arm_code(trunk_cfg.init_mode)
    cd_name = (run_name or trunk_cfg.cooldown_run_name or f'{trunk_name}_cooldown').strip()
    if reader_name is not None:
        cd_reader = reader_name
    elif trunk_cfg.reader_name.strip():
        cd_reader = f'{trunk_cfg.reader_name.strip()} — WSD cooldown ({cd_name})'
    else:
        cd_reader = ''
    cd_epochs = int(trunk_cfg.cooldown_epochs)
    matched = tuple(sorted({e for e in (1, 5, 10, cd_epochs) if 1 <= e <= cd_epochs}))
    return trunk_cfg.with_updates(
        out_dir=str(trunk_cfg.out_dir if out_dir is None else out_dir),
        run_name=cd_name,
        reader_name=cd_reader,
        epochs=cd_epochs,
        stop_after_epoch=trunk_cfg.cooldown_stop_after_epoch,
        micro_batch=trunk_cfg.micro_batch if micro_batch is None else int(micro_batch),
        val_batch=trunk_cfg.val_batch if val_batch is None else int(val_batch),
        legality_batch=trunk_cfg.legality_batch if legality_batch is None else int(legality_batch),
        min_lr=0.0,
        lr_schedule='wsd_sqrt',
        warmup_steps=0,
        adam_beta2=float(trunk_cfg.cooldown_beta2),
        patience=0,
        init_from_checkpoint=str(trunk_checkpoint),
        control_curve_path=None,
        cooldown_epochs=0,
        cooldown_run_name='',
        cooldown_stop_after_epoch=None,
        matched_epochs=matched,
        auto_batch=trunk_cfg.auto_batch if auto_batch is None else bool(auto_batch),
    )


def _cooldown_source_payload(
    ctx: _RunContext,
    trunk_record: dict[str, Any],
    trunk_best_ckpt: Path,
    trunk_ckpt_sha: str,
) -> dict[str, Any]:
    return {
        'trunk_run_name': ctx.run_name,
        'trunk_checkpoint_path': str(trunk_best_ckpt),
        'trunk_checkpoint_sha256': trunk_ckpt_sha,
        'trunk_best_epoch': trunk_record.get('best_epoch'),
        'trunk_best_metric': trunk_record.get('best_metric'),
        'trunk_best_illegal_share': trunk_record.get('best_illegal_share'),
        'trunk_best_selection_key': trunk_record.get('best_selection_key'),
        'trunk_best_val_loss': trunk_record.get('best_val_loss'),
        'trunk_best_val_loss_epoch': trunk_record.get('best_val_loss_epoch'),
        'trunk_stopped_epoch': trunk_record.get('stopped_epoch'),
        'trunk_stop_reason': trunk_record.get('stop_reason'),
    }


def _cooldown_summary_payload(
    cd_cfg: TrainConfig,
    cd_rec: dict[str, Any],
    trunk_record: dict[str, Any],
    trunk_best_ckpt: Path,
    trunk_ckpt_sha: str,
) -> dict[str, Any]:
    cd_out_dir = Path(cd_cfg.out_dir)
    cd_name = str(cd_rec['run_name'])
    return {
        'run_name': cd_name,
        'results_path': str(cd_out_dir / f'{cd_name}.json'),
        'checkpoint_path': str(cd_out_dir / f'{cd_name}.pt'),
        'init_from_checkpoint': str(trunk_best_ckpt),
        'init_from_checkpoint_sha256': trunk_ckpt_sha,
        'init_from_epoch': trunk_record.get('best_epoch'),
        'best_epoch': cd_rec.get('best_epoch'),
        'best_metric': cd_rec.get('best_metric'),
        'best_metric_value': cd_rec.get('best_metric_value'),
        'best_selection_key': cd_rec.get('best_selection_key'),
        'best_illegal_share': cd_rec.get('best_illegal_share'),
        'best_unreadable_share': cd_rec.get('best_unreadable_share'),
        'best_errors_per_team': cd_rec.get('best_errors_per_team'),
        'best_val_loss': cd_rec.get('best_val_loss'),
        'best_val_loss_epoch': cd_rec.get('best_val_loss_epoch'),
        'stopped_epoch': cd_rec.get('stopped_epoch'),
        'stop_reason': cd_rec.get('stop_reason'),
        'curves_count': len(cd_rec.get('curves') or ()),
    }


def _float32_model_copy(model: torch.nn.Module) -> torch.nn.Module:
    """Deep copy with float32 parameters, so a bf16-weights run hands the cooldown a model it can cast again."""
    clone = copy.deepcopy(model)
    for param in clone.parameters():
        if param.dtype != torch.float32:
            param.data = param.data.float()
    return clone


def _maybe_run_auto_wsd_cooldown(
    ctx: _RunContext,
    trunk_record: dict[str, Any],
    *,
    injected_model: torch.nn.Module | None,
    tokenizer: Any,
    validate_fn: Callable[[str], str | None] | None,
    cooldown_tracker_factory: Callable[[TrainConfig], Any] | None,
) -> dict[str, Any]:
    """Branch automatic `1 - sqrt(progress)` WSD cooldown from the trunk's lowest unguided illegal-share checkpoint."""
    if ctx.cfg.cooldown_epochs < 1 or trunk_record.get('stop_reason') not in COOLDOWN_TRIGGER_REASONS:
        return trunk_record
    trunk_best_ckpt = ctx.out_dir / f'{ctx.run_name}.pt'
    if not trunk_best_ckpt.is_file():
        raise FileNotFoundError(
            f'Cannot launch WSD cooldown for {ctx.run_name}: trunk best checkpoint {trunk_best_ckpt} is missing'
        )
    trunk_ckpt_sha = hashlib.sha256(trunk_best_ckpt.read_bytes()).hexdigest()
    reuse_tuned = bool(ctx.vram_autotune is not None)
    cd_cfg = build_wsd_cooldown_config(
        ctx.cfg,
        trunk_best_ckpt,
        micro_batch=ctx.cfg.micro_batch,
        val_batch=ctx.cfg.val_batch,
        legality_batch=ctx.cfg.legality_batch,
        auto_batch=False if reuse_tuned else ctx.cfg.auto_batch,
    )
    print(
        f'[{ctx.display_name}] Trunk stopped ({trunk_record["stop_reason"]} at ep {trunk_record["stopped_epoch"]}); '
        f'launching {cd_cfg.epochs}-epoch WSD 1-sqrt cooldown ({cd_cfg.run_name}, beta2={cd_cfg.adam_beta2}) '
        f'from trunk best ep {trunk_record.get("best_epoch")} ({trunk_best_ckpt.name}).',
        flush=True,
    )
    cd_model_shell = _float32_model_copy(ctx.net) if injected_model is not None else None
    cd_tok = ctx.batcher.tokenizer if tokenizer is None else tokenizer
    if ctx.tracker is not None and cooldown_tracker_factory is not None:
        finish_fn = getattr(ctx.tracker, 'finish', None)
        if callable(finish_fn):
            finish_fn()
    tracker_cm = (
        cooldown_tracker_factory(cd_cfg)
        if cooldown_tracker_factory is not None
        else contextlib.nullcontext(None)
    )
    with tracker_cm as cd_tracker:
        cd_rec = train_ettin_mdlm(
            cd_cfg,
            model=cd_model_shell,
            tokenizer=cd_tok,
            dataset=ctx.data,
            validate_fn=validate_fn,
            tracker=cd_tracker,
        )
    cd_rec['cooldown_source'] = _cooldown_source_payload(ctx, trunk_record, trunk_best_ckpt, trunk_ckpt_sha)
    eckpt.atomic_write_json(Path(cd_cfg.out_dir) / f'{cd_rec["run_name"]}.json', cd_rec)
    updated_trunk = dict(trunk_record)
    updated_trunk['cooldown'] = _cooldown_summary_payload(cd_cfg, cd_rec, trunk_record, trunk_best_ckpt, trunk_ckpt_sha)
    eckpt.atomic_write_json(ctx.results_path, updated_trunk)
    return updated_trunk


def _maybe_compile_run_models(ctx: _RunContext) -> None:
    """Compile `net` and `ema_net` via non-mutating CUDA handles after autotuning (`#622`)."""
    compile_info = eckpt.compile_model(
        ctx.net,
        device=ctx.device,
        enabled=ctx.cfg.compile_model,
        compile_lm_head_chunk=(ctx.cfg.ce_chunk_tokens > 0),
    )
    if compile_info['compiled']:
        eckpt.compile_model(
            ctx.ema_net,
            device=ctx.device,
            enabled=True,
            compile_lm_head_chunk=(ctx.cfg.ce_chunk_tokens > 0),
        )
    ctx.accelerator['torch_compile'] = bool(compile_info['compiled'])
    ctx.accelerator['torch_compile_reason'] = str(compile_info['reason'])
    ctx.accelerator['compile_lm_head_chunk'] = bool(compile_info['compile_lm_head_chunk'])
    start_fn = getattr(ctx.tracker, 'start', None)
    if callable(start_fn):
        start_fn(
            config={
                'accel_torch_compile': bool(compile_info['compiled']),
                'accel_torch_compile_reason': str(compile_info['reason']),
                'accel_compile_lm_head_chunk': bool(compile_info['compile_lm_head_chunk']),
            },
        )


def _cleanup_compiled_run_models(ctx: _RunContext) -> None:
    eckpt.uncompile_model(ctx.net)
    eckpt.uncompile_model(ctx.ema_net)
    if ctx.accelerator.get('torch_compile') and hasattr(torch, '_dynamo'):
        torch._dynamo.reset()


def train_ettin_mdlm(
    cfg: TrainConfig,
    *,
    model: torch.nn.Module | None = None,
    tokenizer: Any = None,
    dataset: dict[str, Any] | None = None,
    validate_fn: Callable[[str], str | None] | None = None,
    tracker: RunTracker | None = None,
    cooldown_tracker_factory: Callable[[TrainConfig], Any] | None = None,
) -> dict[str, Any]:
    """Train one Ettin MDLM arm (`pretrained` or `random`) with deterministic validation & `rule_shares`."""
    ctx = _build_run_context(
        cfg, model=model, tokenizer=tokenizer, dataset=dataset, tracker=tracker, t_start=time.perf_counter(),
    )
    cfg = ctx.cfg
    _assert_runtime_ordering_contract(ctx)
    res_state = (
        eckpt.load_resume_state(
            ctx.resume_path,
            ctx.net,
            ctx.ema_net,
            ctx.precision,
            ctx.selection,
            device=ctx.device,
            expected_provenance=ctx.provenance,
            control_guard=ctx.control_guard,
        )
        if cfg.resume
        else eckpt.ResumeState(epoch=0, step=0, curves=[], terminal_stop_reason=None, resumed=False)
    )
    start_epoch, step, curves, saved_term_reason = (
        res_state.epoch, res_state.step, res_state.curves, res_state.terminal_stop_reason
    )
    _reconcile_resumed_curve_timings(curves, ctx.results_path, resumed=res_state.resumed)
    resume_stop = _determine_resume_stop_reason(cfg, ctx.selection, ctx.control_guard, start_epoch, saved_term_reason)
    if resume_stop is not None:
        if cfg.vram_receipt_path:
            receipt = _load_active_vram_receipt(cfg, strict=False)
            if receipt is not None:
                ctx = ctx.model_copy(update={'vram_autotune': receipt})
                _sync_autotune_wandb_config(ctx.tracker, cfg, receipt)
        trunk_rec = _finalize_already_stopped(
            ctx, start_epoch=start_epoch, step=step, curves=curves, stop_reason=resume_stop,
        )
        return _maybe_run_auto_wsd_cooldown(
            ctx, trunk_rec, injected_model=model, tokenizer=tokenizer,
            validate_fn=validate_fn, cooldown_tracker_factory=cooldown_tracker_factory,
        )

    cfg, vram_autotune = _maybe_autotune_cuda_batches(ctx)
    ctx = ctx.model_copy(update={'cfg': cfg, 'vram_autotune': vram_autotune})
    _maybe_compile_run_models(ctx)
    end_epoch = cfg.effective_end_epoch()
    owned_validator = None
    stop_reason = 'scheduled_stop' if end_epoch < cfg.epochs else 'epoch_cap'
    stopped_epoch = start_epoch

    try:
        val_callable, owned_validator = _open_validator(cfg, validate_fn)
        if start_epoch == 0 and not curves:
            ep0_stop = _run_epoch_zero(ctx, val_callable, curves, end_epoch=end_epoch)
            if ep0_stop is not None:
                return _finalize_run(ctx, stopped_epoch=0, step=0, stop_reason=ep0_stop, curves=curves)

        for epoch in range(start_epoch + 1, end_epoch + 1):
            step, early_reason = _step_epoch(
                ctx, epoch, end_epoch, val_callable=val_callable, step=step, curves=curves,
            )
            stopped_epoch = epoch
            if early_reason is not None:
                stop_reason = early_reason
                break
            if ctx.device.type == 'mps':
                torch.mps.empty_cache()

        trunk_rec = _finalize_run(ctx, stopped_epoch=stopped_epoch, step=step, stop_reason=stop_reason, curves=curves)
    finally:
        _cleanup_compiled_run_models(ctx)
        if owned_validator is not None:
            owned_validator.close()

    return _maybe_run_auto_wsd_cooldown(
        ctx, trunk_rec, injected_model=model, tokenizer=tokenizer,
        validate_fn=validate_fn, cooldown_tracker_factory=cooldown_tracker_factory,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Train Ettin ModernBERT MDLM (pretrained or random-init).')
    return TrainConfig.add_cli_args(p, profile='train')


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig.from_args(args, device_type=eckpt.resolve_device(str(args.device)).type)


@contextlib.contextmanager
def _open_run_tracker(args: argparse.Namespace, cfg: TrainConfig, *, extra_tags: Sequence[str] = ()):
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wandb_id_file = out_dir / f'{cfg.run_name}_wandb_id.txt'
    saved_run_id = wandb_id_file.read_text().strip() if (cfg.resume and wandb_id_file.exists()) else None
    wandb_dir = os.environ.get('WANDB_DIR') or str(out_dir / 'wandb')
    display_name = reader_run_name(cfg.scale, cfg.init_mode, cfg.run_name, cfg.reader_name)
    with wandb_track.from_cli_args(
        args,
        name=display_name,
        job_type='train',
        tags=['ettin', f'ettin-{cfg.scale}', cfg.init_mode, 'mdlm', *extra_tags],
        config=cfg.model_dump(),
        smoke=cfg.smoke,
        run_id=saved_run_id or None,
        resume='allow' if saved_run_id else None,
        dir=wandb_dir,
    ) as tracker:
        if tracker.run is not None and getattr(tracker.run, 'id', None):
            wandb_id_file.write_text(str(tracker.run.id) + '\n')
        yield tracker


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg = config_from_args(args)
    with _open_run_tracker(args, cfg) as tracker:
        train_ettin_mdlm(
            cfg,
            tracker=tracker,
            cooldown_tracker_factory=lambda cd_cfg: _open_run_tracker(args, cd_cfg, extra_tags=('wsd-cooldown',)),
        )


if __name__ == '__main__':
    main()
