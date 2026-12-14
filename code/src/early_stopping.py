"""Shared early-stopping and checkpoint-selection trackers for Pokémon diffusion trainers (#409).

Provides:

- `EarlyStopper`: standalone best-loss and patience tracker retained by legacy trainers
  (`diffusion84.py`, `masked_lora_trainer.py`).
- `CheckpointSelector`: lexicographic best-checkpoint selector for standard Byte-Pair
  Encoding (BPE) text diffusion runs (`code/docs/checkpoint-selection-illegal-share-spec.md`,
  `AGENTS.md` owner decision 2026-12-07), minimizing
  `(illegal_share, unreadable_share, errors_per_team, val_loss)` on the unguided stream.
- `TrainingSelection`: deep coordinator composing `EarlyStopper` + `CheckpointSelector` +
  true run-wide minimum `val_loss` tracking, non-finite guards, canonical summary fields,
  and legacy stopper-only resume hydration behind one narrow interface.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pydantic import BaseModel, ConfigDict
from typing import Any

BEST_METRICS: tuple[str, ...] = (
    'unguided_illegal_share',
    'guided_illegal_share',
    'val_loss',
    'val_unweighted_ce',
)
STOP_METRICS: tuple[str, ...] = ('val_loss', 'val_unweighted_ce')
ILLEGAL_SHARE_METRICS: frozenset[str] = frozenset({'unguided_illegal_share', 'guided_illegal_share'})


class StepDecision(BaseModel):
    """Outcome of observing one epoch's validation and legality metrics."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    is_best: bool
    should_stop: bool
    non_finite: bool


class EarlyStopper:
    """Best-loss and patience state machine with JSON/torch-safe state_dict serialization."""

    def __init__(self, patience: int | None = 3, threshold: float = 0.001) -> None:
        if patience is not None and patience < 0:
            raise ValueError(f'patience must be non-negative or None, got {patience}')
        if threshold < 0:
            raise ValueError(f'threshold must be non-negative, got {threshold}')
        self.patience: int | None = patience
        self.threshold: float = float(threshold)
        self.best: float = math.inf
        self.best_index: int | None = None
        self.reset_index: int = 0
        self.best_meta: dict[str, Any] = {}

    def observe(
        self,
        index: int,
        val_loss: float,
        *,
        meta: dict[str, Any] | None = None,
    ) -> tuple[bool, bool]:
        """Record validation loss at `index` (epoch or validation interval) and return `(is_best, should_stop)`."""
        loss = float(val_loss)
        if not math.isfinite(loss):
            raise RuntimeError(f'non-finite validation loss at index {index}: {val_loss}')
        is_best = loss < self.best
        if is_best:
            if self.best - loss > self.threshold:
                self.reset_index = int(index)
            self.best = loss
            self.best_index = int(index)
            self.best_meta = dict(meta) if meta else {}
        return is_best, self.should_stop(index)

    def should_stop(self, index: int) -> bool:
        """True when patience is enabled and at least `patience` intervals passed since `reset_index`."""
        return bool(self.patience and index > 0 and (int(index) - self.reset_index >= self.patience))

    def state_dict(self) -> dict[str, Any]:
        """Plain Python dict safe for both JSON and `torch.load(..., weights_only=True)`."""
        return {
            'patience': self.patience,
            'threshold': self.threshold,
            'best': self.best,
            'best_index': self.best_index,
            'reset_index': self.reset_index,
            'best_meta': dict(self.best_meta),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact patience and best-loss tracking state from `state_dict()`."""
        self.patience = state['patience']
        self.threshold = float(state['threshold'])
        self.best = float(state['best'])
        self.best_index = None if state['best_index'] is None else int(state['best_index'])
        self.reset_index = int(state['reset_index'])
        self.best_meta = dict(state.get('best_meta') or {})


def _validate_finite_tuple(key: Sequence[float], *, index: int | None = None) -> tuple[float, ...]:
    if not key:
        raise ValueError('selection key must be non-empty')
    out: list[float] = []
    for raw in key:
        val = float(raw)
        if not math.isfinite(val):
            where = f' at index {index}' if index is not None else ''
            raise RuntimeError(f'non-finite checkpoint selection metric{where}: {key!r}')
        out.append(val)
    return tuple(out)


def _require_mapping_float(mapping: Mapping[str, Any], key: str, *, context: str) -> float:
    raw = mapping.get(key)
    if raw is None:
        raise ValueError(f'{context} is missing required metric {key!r}')
    return float(raw)


def _unguided_legality_block(entry: Mapping[str, Any]) -> Mapping[str, Any] | None:
    for block_key in ('unguided_legality', 'unguided'):
        sub = entry.get(block_key)
        if isinstance(sub, Mapping):
            return sub
    return None


def _illegal_share_tuple(src: Mapping[str, Any], entry: Mapping[str, Any], *, context: str) -> tuple[float, ...]:
    return (
        _require_mapping_float(src, 'illegal_share', context=context),
        _require_mapping_float(src, 'unreadable_share', context=context),
        _require_mapping_float(src, 'errors_per_team', context=context),
        _require_mapping_float(entry, 'val_loss', context='epoch entry'),
    )


def selection_key_from_entry(entry: Mapping[str, Any], best_metric: str) -> tuple[float, ...]:
    """Extract the lexicographic minimization tuple for `best_metric` from one epoch curve entry."""
    if best_metric not in BEST_METRICS:
        raise ValueError(f'best_metric must be one of {BEST_METRICS}, got {best_metric!r}')
    if best_metric == 'unguided_illegal_share':
        ung = _unguided_legality_block(entry)
        if ung is None:
            raise ValueError(
                'best_metric="unguided_illegal_share" requires an unguided legality entry '
                '("unguided_legality" or "unguided")'
            )
        return _illegal_share_tuple(ung, entry, context='unguided legality entry')
    if best_metric == 'guided_illegal_share':
        return _illegal_share_tuple(entry, entry, context='guided legality entry')
    return (_require_mapping_float(entry, best_metric, context='epoch entry'),)


def _selection_meta_from_entry(
    entry: Mapping[str, Any],
    best_metric: str,
    *,
    step: int | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if step is not None:
        meta['step'] = int(step)
    if entry.get('val_loss') is not None:
        meta['val_loss'] = float(entry['val_loss'])
    ung = _unguided_legality_block(entry)
    src: Mapping[str, Any] = entry if (best_metric == 'guided_illegal_share' or ung is None) else ung
    for field in ('illegal_share', 'unreadable_share', 'errors_per_team'):
        if src.get(field) is not None:
            meta[field] = float(src[field])
    return meta


class CheckpointSelector:
    """Lexicographic best-checkpoint selector decoupled from validation-loss early stopping."""

    def __init__(self, metric: str = 'unguided_illegal_share') -> None:
        if metric not in BEST_METRICS:
            raise ValueError(f'metric must be one of {BEST_METRICS}, got {metric!r}')
        self.metric: str = metric
        self.best_key: tuple[float, ...] | None = None
        self.best_index: int | None = None
        self.best_meta: dict[str, Any] = {}

    @property
    def best_value(self) -> float | None:
        return None if self.best_key is None else float(self.best_key[0])

    def observe(
        self,
        index: int,
        key: Sequence[float],
        *,
        meta: dict[str, Any] | None = None,
    ) -> bool:
        """Record candidate selection `key` at `index` and return True iff it strictly improves `best_key`."""
        tup = _validate_finite_tuple(key, index=index)
        if self.best_key is not None and len(tup) != len(self.best_key):
            raise ValueError(f'selection key length mismatch: got {len(tup)}, expected {len(self.best_key)}')
        is_best = self.best_key is None or tup < self.best_key
        if is_best:
            self.best_key = tup
            self.best_index = int(index)
            self.best_meta = dict(meta) if meta else {}
        return is_best

    def summary_fields(self) -> dict[str, Any]:
        """Return canonical top-level summary fields for the selected checkpoint."""
        key = self.best_key
        is_illegal = self.metric in ILLEGAL_SHARE_METRICS and key is not None and len(key) >= 4
        best_illegal = float(key[0]) if is_illegal else self.best_meta.get('illegal_share')
        best_unreadable = float(key[1]) if is_illegal else self.best_meta.get('unreadable_share')
        best_errors = float(key[2]) if is_illegal else self.best_meta.get('errors_per_team')
        best_val_at = float(key[3]) if is_illegal else self.best_meta.get('val_loss')
        return {
            'best_epoch': self.best_index,
            'best_metric': self.metric,
            'best_metric_value': self.best_value,
            'best_selection_key': None if key is None else [float(x) for x in key],
            'best_illegal_share': None if best_illegal is None else float(best_illegal),
            'best_unreadable_share': None if best_unreadable is None else float(best_unreadable),
            'best_errors_per_team': None if best_errors is None else float(best_errors),
            'best_val_loss_at_best_epoch': None if best_val_at is None else float(best_val_at),
        }

    def state_dict(self) -> dict[str, Any]:
        """Plain Python dict safe for both JSON and `torch.load(..., weights_only=True)`."""
        return {
            'metric': self.metric,
            'best_key': None if self.best_key is None else [float(x) for x in self.best_key],
            'best_index': self.best_index,
            'best_meta': dict(self.best_meta),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact checkpoint-selection state from `state_dict()`."""
        metric = str(state['metric'])
        if metric not in BEST_METRICS:
            raise ValueError(f'Unknown checkpoint selector metric in state_dict: {metric!r}')
        raw_key = state.get('best_key')
        self.metric = metric
        self.best_key = None if raw_key is None else _validate_finite_tuple(raw_key)
        self.best_index = None if state.get('best_index') is None else int(state['best_index'])
        self.best_meta = dict(state.get('best_meta') or {})


class TrainingSelection:
    """Deep coordinator owning decoupled checkpoint selection, early stopping, and min val_loss."""

    def __init__(
        self,
        *,
        best_metric: str = 'unguided_illegal_share',
        stop_metric: str = 'val_loss',
        patience: int | None = 3,
        threshold: float = 0.0,
    ) -> None:
        if best_metric not in BEST_METRICS:
            raise ValueError(f'best_metric must be one of {BEST_METRICS}, got {best_metric!r}')
        if stop_metric not in STOP_METRICS:
            raise ValueError(f'stop_metric must be one of {STOP_METRICS}, got {stop_metric!r}')
        self.best_metric: str = best_metric
        self.stop_metric: str = stop_metric
        self.stopper: EarlyStopper = EarlyStopper(patience=patience, threshold=threshold)
        self.selector: CheckpointSelector = CheckpointSelector(best_metric)
        self.min_val_loss: float = math.inf
        self.min_val_loss_epoch: int | None = None

    @property
    def best_val_loss(self) -> float | None:
        return None if not math.isfinite(self.min_val_loss) else float(self.min_val_loss)

    def should_stop(self, index: int) -> bool:
        return self.stopper.should_stop(index)

    def observe_entry(
        self,
        index: int,
        entry: Mapping[str, Any],
        *,
        step: int | None = None,
        train_loss: float | None = None,
    ) -> StepDecision:
        """Validate finiteness across all tracked metrics, then update stopper, selector, and min val_loss."""
        val_loss = _require_mapping_float(entry, 'val_loss', context='epoch entry')
        stop_val = _require_mapping_float(entry, self.stop_metric, context='epoch entry')
        sel_key = selection_key_from_entry(entry, self.best_metric)
        if not (
            (train_loss is None or math.isfinite(float(train_loss)))
            and math.isfinite(val_loss)
            and math.isfinite(stop_val)
            and all(math.isfinite(x) for x in sel_key)
        ):
            return StepDecision(is_best=False, should_stop=False, non_finite=True)
        if val_loss < self.min_val_loss:
            self.min_val_loss = val_loss
            self.min_val_loss_epoch = int(index)
        stop_meta = {'val_loss': val_loss, **({'step': int(step)} if step is not None else {})}
        _, should_stop = self.stopper.observe(index, stop_val, meta=stop_meta)
        is_best = self.selector.observe(index, sel_key, meta=_selection_meta_from_entry(entry, self.best_metric, step=step))
        return StepDecision(is_best=is_best, should_stop=should_stop, non_finite=False)

    def summary(self) -> dict[str, Any]:
        """Return canonical flat summary fields for run JSONs, checkpoints, and W&B."""
        stop_best = None if not math.isfinite(self.stopper.best) else float(self.stopper.best)
        return {
            **self.selector.summary_fields(),
            'stop_metric': self.stop_metric,
            'best_stop_metric_value': stop_best,
            'best_stop_metric_epoch': self.stopper.best_index,
            'best_val_loss': self.best_val_loss,
            'best_val_loss_epoch': self.min_val_loss_epoch,
        }

    def state_dict(self) -> dict[str, Any]:
        """Plain Python dict safe for JSON and `torch.load(..., weights_only=True)`."""
        return {
            'best_metric': self.best_metric,
            'stop_metric': self.stop_metric,
            'stopper': self.stopper.state_dict(),
            'selector': self.selector.state_dict(),
            'min_val_loss': self.min_val_loss,
            'min_val_loss_epoch': self.min_val_loss_epoch,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore full coordinator state from `state_dict()`."""
        self.best_metric = str(state['best_metric'])
        self.stop_metric = str(state['stop_metric'])
        self.stopper.load_state_dict(state['stopper'])
        self.selector.load_state_dict(state['selector'])
        self.min_val_loss = float(state.get('min_val_loss', math.inf))
        raw_ep = state.get('min_val_loss_epoch')
        self.min_val_loss_epoch = None if raw_ep is None else int(raw_ep)

    def load_legacy_stopper_state(self, stopper_state: dict[str, Any]) -> None:
        """Hydrate a legacy stopper-only resume checkpoint for scalar loss selection metrics."""
        if self.best_metric in ILLEGAL_SHARE_METRICS:
            raise ValueError(
                f'Cannot hydrate legacy stopper-only resume state under best_metric={self.best_metric!r}'
            )
        self.stopper.load_state_dict(stopper_state)
        if self.stopper.best_index is None or not math.isfinite(self.stopper.best):
            return
        self.selector.load_state_dict({
            'metric': self.best_metric,
            'best_key': [float(self.stopper.best)],
            'best_index': int(self.stopper.best_index),
            'best_meta': dict(self.stopper.best_meta),
        })
        vl = self.stopper.best_meta.get('val_loss') if self.stop_metric != 'val_loss' else self.stopper.best
        if vl is not None and math.isfinite(float(vl)):
            self.min_val_loss = float(vl)
            self.min_val_loss_epoch = int(self.stopper.best_index)
