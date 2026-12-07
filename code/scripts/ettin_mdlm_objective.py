"""Stateful Ettin MDLM objective, micro-batch step accumulation, validation, and `#559` constraint probes.

Owns global-step noise drawing inside `EttinMdlmObjective.accumulate_step`, making it
structurally impossible to bypass mixed-granularity semantic-field / whole-Pokémon masking
(`mask_mix`) while preserving exact gradient invariance across `micro_batch` divisors.
"""
from __future__ import annotations

import contextlib
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_data as edata

LOSS_WEIGHTINGS: tuple[str, ...] = ('inv_t', 'uniform')
DEFAULT_MASK_MIX: tuple[float, float, float] = (0.0, 0.0, 1.0)
PHASE_BUNDLE_MASK_MIX: tuple[float, float, float] = (0.5, 0.2, 0.3)
HIGH_T_THRESHOLD = 0.8125


@dataclass(frozen=True)
class EttinLossOutput:
    """Scalar MDLM loss plus separated value-token, `[PAD]`-token, and `(t_band, field_type)` diagnostics."""

    loss: torch.Tensor
    weighted_nll_sum: float
    eligible_count: int
    masked_count: int
    unweighted_ce_sum: float
    value_ce_sum: float
    value_masked_count: int
    value_weighted_nll_sum: float
    pad_ce_sum: float
    pad_masked_count: int
    pad_weighted_nll_sum: float
    stratum_sums: dict[str, tuple[float, int, float, int]] | None = None
    t_band_field_sums: dict[str, tuple[float, int]] | None = None


@dataclass(frozen=True)
class StepResult:
    """Aggregate outcome of one global-step `EttinMdlmObjective.accumulate_step` call."""

    finite: bool
    loss: float
    unweighted_ce: float
    value_ce: float
    pad_ce: float
    masked_count: int
    eligible_count: int
    metrics: dict[str, Any]


@dataclass(frozen=True)
class _StepNoiseDraw:
    """Internal global-step `(t, u)` draw sliced across micro-batches to preserve exact invariance."""

    t: torch.Tensor
    u: torch.Tensor

    def slice(self, start: int, end: int) -> _StepNoiseDraw:
        return _StepNoiseDraw(t=self.t[start:end], u=self.u[start:end])


def validate_mask_mix(mask_mix: Sequence[float]) -> tuple[float, float, float]:
    """Validate and normalize `(p_field, p_mon, p_token)` probabilities summing to `1.0`."""
    if len(mask_mix) != 3:
        raise ValueError(f'mask_mix must have 3 floats (field, mon, token), got {mask_mix!r}')
    vals = tuple(float(p) for p in mask_mix)
    if any(not math.isfinite(p) or p < 0.0 for p in vals):
        raise ValueError(f'mask_mix entries must be finite and >= 0, got {mask_mix!r}')
    if abs(sum(vals) - 1.0) > 1e-6:
        raise ValueError(f'mask_mix must sum to 1.0, got {mask_mix!r} (sum={sum(vals):.6f})')
    return vals[0], vals[1], vals[2]


def antithetic_t(batch_size: int, device: torch.device, generator: torch.Generator | None = None) -> torch.Tensor:
    """Stratified antithetic `t ~ U(TIME_EPSILON, 1.0)` matching MDLM and `diffusion84.py`."""
    offset = torch.rand(1, device=device, generator=generator, dtype=torch.float32)
    grid = (offset + torch.arange(batch_size, device=device, dtype=torch.float32) / float(batch_size)) % 1.0
    perm = torch.randperm(batch_size, device=device, generator=generator)
    u = grid[perm]
    return edata.TIME_EPSILON + (1.0 - edata.TIME_EPSILON) * u


def train_probe_t(batch_size: int, global_batch: int | None = None) -> float:
    """High-quantile upper bound on mean `t` for a micro-batch sliced from a global-step antithetic draw."""
    mb = max(1, int(batch_size))
    gb = mb if global_batch is None else max(mb, int(global_batch))
    if mb >= gb:
        return min(1.0, 0.5 + 0.5 / mb + 0.01)
    return min(1.0, 0.5 + 5.0 * math.sqrt((1.0 - mb / gb) / (12.0 * mb)) + 0.01)


def _amp_context(device: torch.device, use_amp_bf16: bool) -> contextlib.AbstractContextManager[Any]:
    if use_amp_bf16 and device.type == 'cuda':
        return torch.amp.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _bucket_stratum_sums(
    t: torch.Tensor,
    masked_mask: torch.Tensor,
    token_ce: torch.Tensor,
    is_pad: torch.Tensor,
    strata_t: Sequence[float] = edata.VAL_STRATA_T,
) -> dict[str, tuple[float, int, float, int]]:
    """Bucket per-token value and `[PAD]` CE into equal-width `t` strata matching `VAL_STRATA_T`."""
    n_strata = len(strata_t)
    row_bins = torch.clamp((t * float(n_strata)).long(), 0, n_strata - 1)
    tok_bins = row_bins.unsqueeze(1).expand_as(masked_mask)[masked_mask]
    out: dict[str, tuple[float, int, float, int]] = {}
    for idx, t_mid in enumerate(strata_t):
        in_bin = tok_bins == idx
        if not bool(in_bin.any()):
            continue
        v_mask = in_bin & (~is_pad)
        p_mask = in_bin & is_pad
        out[f't_{t_mid:.4f}'] = (
            float(token_ce[v_mask].sum().item()),
            int(v_mask.sum().item()),
            float(token_ce[p_mask].sum().item()),
            int(p_mask.sum().item()),
        )
    return out


def _bucket_t_band_field_sums(
    t: torch.Tensor,
    masked_mask: torch.Tensor,
    token_ce: torch.Tensor,
    is_pad: torch.Tensor,
    field_type_ids: torch.Tensor,
) -> dict[str, tuple[float, int]]:
    """Zero-cost `(t_band, field_type)` value-token CE breakdown (`low_t < 0.5`, `mid_t`, `high_t >= 0.8125`)."""
    tok_t = t.unsqueeze(1).expand_as(masked_mask)[masked_mask]
    tok_ft = field_type_ids.to(device=masked_mask.device).unsqueeze(0).expand_as(masked_mask)[masked_mask]
    is_val = ~is_pad
    bands = (
        ('low_t', tok_t < 0.5),
        ('mid_t', (tok_t >= 0.5) & (tok_t < HIGH_T_THRESHOLD)),
        ('high_t', tok_t >= HIGH_T_THRESHOLD),
    )
    out: dict[str, tuple[float, int]] = {}
    for band_name, band_mask in bands:
        base = band_mask & is_val
        if not bool(base.any()):
            continue
        for ft_id, ft_name in enumerate(edata.FIELD_TYPES):
            sel = base & (tok_ft == ft_id)
            if bool(sel.any()):
                out[f'{band_name}:{ft_name}'] = (float(token_ce[sel].sum().item()), int(sel.sum().item()))
    return out


def _sample_mixed_u_mask(
    batch_size: int,
    seq_len: int,
    *,
    device: torch.device,
    generator: torch.Generator | None,
    mask_mix: tuple[float, float, float],
    semantic_group_ids: torch.Tensor,
    mon_group_ids: torch.Tensor,
) -> torch.Tensor:
    """Sample `[B, L]` masking uniforms for token-only or `(p_field, p_mon, p_token)` mixed masking (#559)."""
    if mask_mix == DEFAULT_MASK_MIX:
        return torch.rand((batch_size, seq_len), device=device, generator=generator, dtype=torch.float32)
    p_field, p_mon, _ = mask_mix
    mode_u = torch.rand((batch_size,), device=device, generator=generator, dtype=torch.float32)
    u = torch.rand((batch_size, seq_len), device=device, generator=generator, dtype=torch.float32)
    if p_field > 0.0:
        n_grp = int(semantic_group_ids.max().item()) + 1
        u_f = torch.rand((batch_size, n_grp), device=device, generator=generator, dtype=torch.float32)[
            :, semantic_group_ids.clamp(min=0)
        ]
        u = torch.where((mode_u < p_field).unsqueeze(1), u_f, u)
    if p_mon > 0.0:
        n_mon = int(mon_group_ids.max().item()) + 1
        u_m = torch.rand((batch_size, n_mon), device=device, generator=generator, dtype=torch.float32)[
            :, mon_group_ids.clamp(min=0)
        ]
        is_mon = (mode_u >= p_field) & (mode_u < p_field + p_mon)
        u = torch.where(is_mon.unsqueeze(1), u_m, u)
    return u


def _loss_weights_grid(
    t: torch.Tensor,
    batch_size: int,
    seq_len: int,
    loss_weighting: str,
) -> torch.Tensor:
    if loss_weighting == 'inv_t':
        return (1.0 / (t + edata.WEIGHT_EPS)).unsqueeze(1).expand(batch_size, seq_len)
    if loss_weighting == 'uniform':
        return torch.full((batch_size, seq_len), 2.0, device=t.device, dtype=torch.float32)
    raise ValueError(f'Unknown loss_weighting {loss_weighting!r}; choose from {LOSS_WEIGHTINGS}')


def compute_mdlm_loss(
    model: torch.nn.Module,
    batch: edata.EttinBatch,
    *,
    mask_id: int,
    t_values: torch.Tensor | None = None,
    u_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    use_amp_bf16: bool = False,
    track_strata: bool = False,
    loss_weighting: str = 'inv_t',
    field_type_ids: torch.Tensor | None = None,
) -> EttinLossOutput:
    """Single-forward absorbing MDLM loss on `batch` using sparse slot projection.

    Intentionally does not accept `mask_mix`: mixed-granularity masking lives exclusively inside
    `EttinMdlmObjective.accumulate_step` so external noise can never silently bypass `mask_mix`.
    """
    device = batch.input_ids.device
    batch_size, seq_len = batch.input_ids.shape
    maskable = batch.labels != -100
    t = antithetic_t(batch_size, device, generator) if t_values is None else t_values.to(device=device, dtype=torch.float32)
    u = (
        torch.rand((batch_size, seq_len), device=device, generator=generator, dtype=torch.float32)
        if u_mask is None
        else u_mask.to(device=device, dtype=torch.float32)
    )

    masked_mask = (u < t.unsqueeze(1).expand(batch_size, seq_len)) & maskable
    noised_ids = torch.where(masked_mask, torch.full_like(batch.input_ids, int(mask_id)), batch.input_ids)

    eligible_count = int(maskable.sum().item())
    masked_count = int(masked_mask.sum().item())
    if masked_count == 0:
        zero = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
        return EttinLossOutput(zero, 0.0, eligible_count, 0, 0.0, 0.0, 0, 0.0, 0.0, 0, 0.0)

    with _amp_context(device, use_amp_bf16):
        logits_masked = eckpt.sparse_slot_logits(model, noised_ids, batch.attention_mask, masked_mask)

    token_ce = F.cross_entropy(logits_masked.float(), batch.labels[masked_mask], reduction='none')
    token_w = _loss_weights_grid(t, batch_size, seq_len, loss_weighting)[masked_mask]
    weighted_nll = token_ce * token_w
    loss = weighted_nll.sum() / float(max(eligible_count, 1))

    is_pad = batch.slot_pad_mask[masked_mask]
    is_val = ~is_pad
    ce_det = token_ce.detach()
    stratum_sums = _bucket_stratum_sums(t, masked_mask, ce_det, is_pad) if track_strata else None
    tb_field_sums = (
        _bucket_t_band_field_sums(t, masked_mask, ce_det, is_pad, field_type_ids)
        if field_type_ids is not None
        else None
    )
    return EttinLossOutput(
        loss=loss,
        weighted_nll_sum=float(weighted_nll.sum().item()),
        eligible_count=eligible_count,
        masked_count=masked_count,
        unweighted_ce_sum=float(token_ce.sum().item()),
        value_ce_sum=float(token_ce[is_val].sum().item()),
        value_masked_count=int(is_val.sum().item()),
        value_weighted_nll_sum=float(weighted_nll[is_val].sum().item()),
        pad_ce_sum=float(token_ce[is_pad].sum().item()),
        pad_masked_count=int(is_pad.sum().item()),
        pad_weighted_nll_sum=float(weighted_nll[is_pad].sum().item()),
        stratum_sums=stratum_sums,
        t_band_field_sums=tb_field_sums,
    )


class LossAccumulator:
    """Typed running accumulator for total, value-token, `[PAD]`-token, per-`t`-stratum, and `(t_band, field)` losses."""

    def __init__(self) -> None:
        self.weighted_nll_sum = 0.0
        self.eligible_count = 0.0
        self.masked_count = 0.0
        self.unweighted_ce_sum = 0.0
        self.value_ce_sum = 0.0
        self.value_masked_count = 0.0
        self.value_weighted_nll_sum = 0.0
        self.pad_ce_sum = 0.0
        self.pad_masked_count = 0.0
        self.pad_weighted_nll_sum = 0.0
        self._strata: dict[str, list[float]] = {}
        self._t_band_fields: dict[str, list[float]] = {}

    def add(self, out: EttinLossOutput) -> None:
        self.weighted_nll_sum += out.weighted_nll_sum
        self.eligible_count += float(out.eligible_count)
        self.masked_count += float(out.masked_count)
        self.unweighted_ce_sum += out.unweighted_ce_sum
        self.value_ce_sum += out.value_ce_sum
        self.value_masked_count += float(out.value_masked_count)
        self.value_weighted_nll_sum += out.value_weighted_nll_sum
        self.pad_ce_sum += out.pad_ce_sum
        self.pad_masked_count += float(out.pad_masked_count)
        self.pad_weighted_nll_sum += out.pad_weighted_nll_sum
        if out.stratum_sums:
            for key, (v_ce, v_n, p_ce, p_n) in out.stratum_sums.items():
                slot = self._strata.setdefault(key, [0.0, 0.0, 0.0, 0.0])
                slot[0] += v_ce
                slot[1] += float(v_n)
                slot[2] += p_ce
                slot[3] += float(p_n)
        if out.t_band_field_sums:
            for key, (ce_sum, count) in out.t_band_field_sums.items():
                slot = self._t_band_fields.setdefault(key, [0.0, 0.0])
                slot[0] += ce_sum
                slot[1] += float(count)

    def _finalize_t_band_fields(self) -> dict[str, dict[str, float]]:
        nested: dict[str, dict[str, float]] = {}
        for key, (ce_sum, count) in sorted(self._t_band_fields.items()):
            if count <= 0.0:
                continue
            band, field = key.split(':', 1)
            nested.setdefault(band, {})[field] = ce_sum / count
        return nested

    def finalize(self) -> dict[str, Any]:
        elig = max(self.eligible_count, 1.0)
        masked = max(self.masked_count, 1.0)
        val_m = max(self.value_masked_count, 1.0)
        pad_m = max(self.pad_masked_count, 1.0)
        result: dict[str, Any] = {
            'loss': self.weighted_nll_sum / elig,
            'unweighted_ce': self.unweighted_ce_sum / masked,
            'value_ce': self.value_ce_sum / val_m,
            'pad_ce': self.pad_ce_sum / pad_m,
            'value_weighted_loss': self.value_weighted_nll_sum / elig,
            'pad_weighted_loss': self.pad_weighted_nll_sum / elig,
            'masked_count': int(self.masked_count),
            'value_masked_count': int(self.value_masked_count),
            'pad_masked_count': int(self.pad_masked_count),
        }
        if self._strata:
            result['by_stratum'] = {
                k: {
                    'value_ce': v[0] / max(v[1], 1.0),
                    'pad_ce': v[2] / max(v[3], 1.0),
                    'value_masked_count': int(v[1]),
                    'pad_masked_count': int(v[3]),
                }
                for k, v in sorted(self._strata.items())
            }
        if self._t_band_fields:
            by_tb = self._finalize_t_band_fields()
            result['by_t_band_field_value_ce'] = by_tb
            high = by_tb.get('high_t') or {}
            result['high_t_item_value_ce'] = high.get('item')
            result['high_t_statPoints_value_ce'] = high.get('statPoints')
        return result


class EttinMdlmObjective:
    """Stateful MDLM training objective, deterministic validator, and `#559` constraint-mass prober."""

    def __init__(
        self,
        batcher: edata.EttinFastBatcher,
        *,
        device: str | torch.device,
        mask_mix: Sequence[float] = DEFAULT_MASK_MIX,
        loss_weighting: str = 'inv_t',
        use_amp_bf16: bool = False,
    ) -> None:
        if loss_weighting not in LOSS_WEIGHTINGS:
            raise ValueError(f'loss_weighting must be one of {LOSS_WEIGHTINGS}, got {loss_weighting!r}')
        self.batcher = batcher
        self.device = torch.device(device)
        self.mask_mix = validate_mask_mix(mask_mix)
        self.loss_weighting = str(loss_weighting)
        self.use_amp_bf16 = bool(use_amp_bf16)
        self._sem_ids, self._mon_ids, self._field_type_ids = batcher.slot_group_tensors(self.device)

    def _draw_step_noise(
        self,
        step_n: int,
        seq_len: int,
        *,
        generator: torch.Generator | None,
        fixed_t: float | None,
    ) -> _StepNoiseDraw:
        t = (
            torch.full((step_n,), float(fixed_t), device=self.device, dtype=torch.float32)
            if fixed_t is not None
            else antithetic_t(step_n, self.device, generator)
        )
        u = _sample_mixed_u_mask(
            step_n,
            seq_len,
            device=self.device,
            generator=generator,
            mask_mix=self.mask_mix,
            semantic_group_ids=self._sem_ids,
            mon_group_ids=self._mon_ids,
        )
        return _StepNoiseDraw(t=t, u=u)

    def accumulate_step(
        self,
        model: torch.nn.Module,
        step_batch: edata.EttinBatch,
        *,
        micro_batch: int,
        generator: torch.Generator | None = None,
        acc: LossAccumulator | None = None,
        backward: bool = True,
        track_strata: bool = True,
        fixed_t: float | None = None,
    ) -> StepResult:
        """Draw global-step noise once, accumulate gradients across `micro_batch` chunks, and guard NaN/Inf."""
        mb = int(micro_batch)
        if mb < 1:
            raise ValueError(f'micro_batch must be >= 1, got {micro_batch}')
        step_n, seq_len = int(step_batch.input_ids.shape[0]), int(step_batch.input_ids.shape[1])
        draw = self._draw_step_noise(step_n, seq_len, generator=generator, fixed_t=fixed_t)
        step_acc = LossAccumulator()
        step_outputs: list[EttinLossOutput] = []
        step_rows = float(max(step_n, 1))

        for micro_start in range(0, step_n, mb):
            micro_end = min(micro_start + mb, step_n)
            chunk = step_batch.slice(micro_start, micro_end, device=self.device)
            chunk_draw = draw.slice(micro_start, micro_end)
            out = compute_mdlm_loss(
                model,
                chunk,
                mask_id=self.batcher.mask_id,
                t_values=chunk_draw.t,
                u_mask=chunk_draw.u,
                use_amp_bf16=self.use_amp_bf16,
                track_strata=track_strata,
                loss_weighting=self.loss_weighting,
            )
            if not torch.isfinite(out.loss):
                model.zero_grad(set_to_none=True)
                nan_metrics = {
                    'loss': float('nan'),
                    'unweighted_ce': float('nan'),
                    'value_ce': float('nan'),
                    'pad_ce': float('nan'),
                    'non_finite': True,
                }
                return StepResult(
                    finite=False,
                    loss=float('nan'),
                    unweighted_ce=float('nan'),
                    value_ce=float('nan'),
                    pad_ce=float('nan'),
                    masked_count=0,
                    eligible_count=0,
                    metrics=nan_metrics,
                )
            if backward:
                (out.loss * (float(micro_end - micro_start) / step_rows)).backward()
            step_acc.add(out)
            step_outputs.append(out)

        if acc is not None:
            for out in step_outputs:
                acc.add(out)

        metrics = step_acc.finalize()
        return StepResult(
            finite=True,
            loss=float(metrics['loss']),
            unweighted_ce=float(metrics['unweighted_ce']),
            value_ce=float(metrics['value_ce']),
            pad_ce=float(metrics['pad_ce']),
            masked_count=int(metrics['masked_count']),
            eligible_count=int(step_acc.eligible_count),
            metrics=metrics,
        )

    @torch.no_grad()
    def evaluate_val(
        self,
        model: torch.nn.Module,
        val_x: np.ndarray,
        val_w: np.ndarray,
        *,
        batch_size: int = 32,
        strata_t: Sequence[float] = edata.VAL_STRATA_T,
        base_seed: int = 20261130,
        shuffle_slots: bool = True,
        shuffle_moves: bool | None = None,
    ) -> dict[str, Any]:
        """Deterministic 8-stratum fixed-`t` validation invariant to `batch_size`, with `(t_band, field)` CE."""
        was_training = model.training
        model.eval()
        total_acc = LossAccumulator()
        per_stratum: dict[str, dict[str, Any]] = {}
        n_rows = len(val_x)
        eff_shuffle_moves = shuffle_slots if shuffle_moves is None else bool(shuffle_moves)
        eval_x = (
            edata.deterministic_shuffle_rows_84(
                val_x,
                empty_move_id=self.batcher.empty_move_id,
                base_seed=base_seed,
                shuffle_slots=shuffle_slots,
                shuffle_moves=eff_shuffle_moves,
            )
            if (shuffle_slots or eff_shuffle_moves)
            else val_x
        )

        for s_idx, t_val in enumerate(strata_t):
            s_acc = LossAccumulator()
            for start in range(0, n_rows, int(batch_size)):
                end = min(start + int(batch_size), n_rows)
                row_ids = list(range(start, end))
                batch, _, _ = self.batcher.assemble(eval_x[start:end], val_w[start:end])
                u_mask = edata.deterministic_stratum_u_mask(row_ids, s_idx, self.batcher.seq_len, base_seed=base_seed)
                t_vec = torch.full((end - start,), float(t_val), device=self.device, dtype=torch.float32)
                out = compute_mdlm_loss(
                    model,
                    batch.to(self.device),
                    mask_id=self.batcher.mask_id,
                    t_values=t_vec,
                    u_mask=u_mask,
                    use_amp_bf16=self.use_amp_bf16,
                    field_type_ids=self._field_type_ids,
                )
                s_acc.add(out)
                total_acc.add(out)
            per_stratum[f't_{t_val:.4f}'] = s_acc.finalize()

        if was_training:
            model.train()
        summary = total_acc.finalize()
        summary['shuffle_slots'] = bool(shuffle_slots)
        summary['shuffle_moves'] = bool(eff_shuffle_moves)
        summary['by_stratum'] = per_stratum
        return summary

    def _batched_slot_logits(
        self,
        model: torch.nn.Module,
        input_ids: torch.Tensor,
        slot_positions: torch.Tensor,
        *,
        batch_size: int,
    ) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        n = len(input_ids)
        for start in range(0, n, int(batch_size)):
            x = input_ids[start:start + int(batch_size)].to(self.device)
            attn = torch.ones_like(x, dtype=torch.long)
            with _amp_context(self.device, self.use_amp_bf16):
                logits = eckpt.sparse_slot_logits(model, x, attn, slot_positions)
            chunks.append(logits.float())
        return torch.cat(chunks, dim=0)

    def _stat_points_3masked_probe(
        self,
        model: torch.nn.Module,
        clean_ids: torch.Tensor,
        probe_x: np.ndarray,
        *,
        batch_size: int,
    ) -> dict[str, float | int]:
        """Single-pass continuous legal probability mass on 3-masked Stat Points (`SpA, SpD, Spe`, `sum <= 66`)."""
        masked_stats = ('SpA', 'SpD', 'Spe')
        if int(self.batcher.slot_lens['statPoints']) != 1:
            raise ValueError(f'Expected 1 token per statPoints slot, got {self.batcher.slot_lens["statPoints"]}')
        positions = self.batcher.slot_positions(field='statPoints', subfields=masked_stats)
        pos_t = torch.tensor(positions, dtype=torch.long, device=self.device)
        noised = clean_ids.clone()
        noised[:, positions] = self.batcher.mask_id
        logits = self._batched_slot_logits(model, noised, pos_t, batch_size=batch_size)
        probs = F.softmax(logits, dim=-1).view(len(probe_x), 6, 3, -1).cpu()
        tok_tables = [
            torch.tensor(self.batcher.field_token_table('statPoints', subfield=st)[:, 0], dtype=torch.long)
            for st in masked_stats
        ]

        legal_masses: list[float] = []
        valid_masses: list[float] = []
        cond_masses: list[float] = []
        for i in range(len(probe_x)):
            for s in range(6):
                vis_sum = sum(int(probe_x[i, 48 + s * 6 + j]) - 1 for j in range(3))
                budget = 66 - vis_sum
                p0 = probs[i, s, 0, tok_tables[0]].numpy()
                p1 = probs[i, s, 1, tok_tables[1]].numpy()
                p2 = probs[i, s, 2, tok_tables[2]].numpy()
                valid = float(p0.sum() * p1.sum() * p2.sum())
                legal = 0.0 if budget < 0 else float(np.convolve(np.convolve(p0, p1), p2)[: budget + 1].sum())
                legal_masses.append(legal)
                valid_masses.append(valid)
                cond_masses.append(legal / valid if valid > 1e-12 else 0.0)
        return {
            'stat_points_legal_mass': float(np.mean(legal_masses)),
            'stat_points_valid_int_mass': float(np.mean(valid_masses)),
            'stat_points_legal_given_valid': float(np.mean(cond_masses)),
            'stat_points_n_mons': len(legal_masses),
        }

    def _dup_item_3visible_probe(
        self,
        model: torch.nn.Module,
        clean_ids: torch.Tensor,
        probe_x: np.ndarray,
        *,
        batch_size: int,
    ) -> dict[str, float | int]:
        """Single-pass forbidden duplicate-item mass on `team[3..5].item` with `team[0..2]` visible (#559)."""
        noised = clean_ids.clone()
        masked_half = torch.from_numpy(self.batcher.mon_group_ids >= 3)
        noised[:, masked_half] = self.batcher.mask_id

        item_len = int(self.batcher.slot_lens['item'])
        item_positions = self.batcher.slot_positions(mon_indices=(3, 4, 5), field='item')
        pos_t = torch.tensor(item_positions, dtype=torch.long, device=self.device)
        logits = self._batched_slot_logits(model, noised, pos_t, batch_size=batch_size)
        log_probs = F.log_softmax(logits, dim=-1).view(len(probe_x), 3, item_len, -1)
        item_table = torch.tensor(self.batcher.field_token_table('item'), device=self.device, dtype=torch.long)
        item_lp = torch.zeros((len(probe_x), 3, len(item_table)), device=self.device, dtype=torch.float32)
        for off in range(item_len):
            item_lp = item_lp + log_probs[:, :, off, item_table[:, off]]
        item_p = item_lp.exp().cpu()

        forb_masses: list[float] = []
        valid_masses: list[float] = []
        forb_shares: list[float] = []
        for i in range(len(probe_x)):
            forb_ids = sorted({int(probe_x[i, s * 8 + 2]) - 1 for s in (0, 1, 2) if int(probe_x[i, s * 8 + 2]) > 0})
            valid_vec = item_p[i].sum(dim=-1)
            forb_vec = item_p[i, :, forb_ids].sum(dim=-1) if forb_ids else torch.zeros(3)
            share_vec = forb_vec / valid_vec.clamp(min=1e-12)
            forb_masses.extend(forb_vec.tolist())
            valid_masses.extend(valid_vec.tolist())
            forb_shares.extend(share_vec.tolist())
        return {
            'dup_item_forbidden_mass': float(np.mean(forb_masses)),
            'dup_item_valid_item_mass': float(np.mean(valid_masses)),
            'dup_item_forbidden_valid_share': float(np.mean(forb_shares)),
            'dup_item_n_slots': len(forb_masses),
        }

    @torch.no_grad()
    def evaluate_constraint_probes(
        self,
        model: torch.nn.Module,
        val_x: np.ndarray,
        val_w: np.ndarray,
        *,
        max_teams: int = 64,
        batch_size: int = 64,
        seed: int = 20261203,
    ) -> dict[str, Any]:
        """Cheap per-epoch single-pass constraint-mass probes (`<0.5 s/epoch`, #559 Guardrail 4)."""
        n_teams = min(int(max_teams), len(val_x))
        if n_teams < 1:
            return {}
        t0 = time.perf_counter()
        was_training = model.training
        model.eval()
        rng = np.random.default_rng(int(seed))
        clean_batch, probe_x, _ = self.batcher.assemble(
            val_x[:n_teams], val_w[:n_teams], shuffle_slots=True, rng=rng
        )
        sp_res = self._stat_points_3masked_probe(model, clean_batch.input_ids, probe_x, batch_size=batch_size)
        dup_res = self._dup_item_3visible_probe(model, clean_batch.input_ids, probe_x, batch_size=batch_size)
        if was_training:
            model.train()
        return {
            'n_teams': int(n_teams),
            **sp_res,
            **dup_res,
            'seconds': round(time.perf_counter() - t0, 4),
        }
