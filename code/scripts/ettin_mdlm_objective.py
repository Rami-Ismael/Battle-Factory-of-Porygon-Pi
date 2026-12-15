"""Stateful Ettin MDLM objective, micro-batch step accumulation, validation, and `#559` constraint probes.

Owns global-step noise drawing inside `EttinMdlmObjective.accumulate_step`, making it
structurally impossible to bypass mixed-granularity semantic-field / whole-Pokémon masking
(`mask_mix`) while preserving exact gradient invariance across `micro_batch` divisors.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import sys
import time
from collections import OrderedDict
from collections.abc import Sequence
from pydantic import BaseModel, ConfigDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_data as edata
from phase_timer import PhaseTimer

# MDLM's 1/t ELBO weighting only (`-alpha'/(1-alpha)` with alpha_t = 1 - t, SDDC's `weighted_ce`); the flat
# `uniform` w(t) = 2.0 option from #559 was removed 2026-12-11. `inv_t` is the pre-2026-12-12 name, still accepted.
LOSS_WEIGHTINGS: tuple[str, ...] = ('weighted_ce',)
LOSS_WEIGHTING_CHOICES: tuple[str, ...] = LOSS_WEIGHTINGS + tuple(edata.LEGACY_LOSS_WEIGHTING_ALIASES)


def canonical_loss_weighting(name: str) -> str:
    """Return the current name for `name`, mapping a legacy alias such as `inv_t`; raise if unknown."""
    canonical = edata.LEGACY_LOSS_WEIGHTING_ALIASES.get(str(name), str(name))
    if canonical not in LOSS_WEIGHTINGS:
        raise ValueError(f'loss_weighting must be one of {LOSS_WEIGHTING_CHOICES}, got {name!r}')
    return canonical
DEFAULT_MASK_MIX: tuple[float, float, float] = (0.0, 0.0, 1.0)
PHASE_BUNDLE_MASK_MIX: tuple[float, float, float] = (0.5, 0.2, 0.3)
HIGH_T_THRESHOLD = 0.8125
DEFAULT_CE_CHUNK_TOKENS = 2048
IGNORE_LABEL = -100

# How a training step finds its masked tokens (`#628`):
# - `nonzero`: draw noise on the training device, then `torch.nonzero` the mask (one host-device sync per batch).
# - `all_slots`: draw noise on the training device and score all 324 slot tokens, ignoring unmasked ones (no sync,
#   about twice the LM-head tokens).
# - `host_noise`: draw noise on the CPU so the host builds the masked-token indices itself, padded to whole LM-head
#   chunks (no sync, no extra LM-head tokens, but a seed draws different masks than the device generator).
MASKED_TOKEN_SELECTIONS: tuple[str, ...] = ('nonzero', 'all_slots', 'host_noise')
DEFAULT_MASKED_TOKEN_SELECTION = 'nonzero'
MASKED_TOKEN_SELECTION_DESCRIPTIONS: dict[str, str] = {
    'nonzero': 'GPU noise, then torch.nonzero (one sync per batch)',
    'all_slots': 'GPU noise, all 324 slots scored (no sync)',
    'host_noise': 'CPU noise, host-built indices (no sync)',
}


def mask_noise_source(masked_token_selection: str) -> str:
    """Where a selection draws masking noise: `cpu` or `device`. Runs may only resume onto the same source."""
    return 'cpu' if masked_token_selection == 'host_noise' else 'device'


_T_BAND_NAMES: tuple[str, ...] = ('low_t', 'mid_t', 'high_t')


class _MaskedTokens(BaseModel):
    """Coordinates of the tokens a step scores; entries with `labels == IGNORE_LABEL` are fixed-shape padding."""

    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

    row_idx: torch.Tensor  # [N] int64
    col_idx: torch.Tensor  # [N] int64
    labels: torch.Tensor   # [N] int64 target ids, IGNORE_LABEL on padding / unmasked slots
    is_pad: torch.Tensor   # [N] bool, True on in-slot `[PAD]` targets
    valid: torch.Tensor | None = None  # [N] bool, None when every entry is a masked token

    @property
    def size(self) -> int:
        return int(self.labels.shape[0])

    def gather(self, hidden: torch.Tensor) -> torch.Tensor:
        """Select `[N, D]` rows of `[B, L, D]` with integer indices only (no boolean indexing, no `nonzero`)."""
        b, seq_len, dim = hidden.shape
        flat_idx = self.row_idx * seq_len + self.col_idx
        return hidden.reshape(b * seq_len, dim).index_select(0, flat_idx)


def _nonzero_masked_tokens(batch: edata.EttinBatch, masked_mask: torch.Tensor) -> _MaskedTokens:
    row_idx, col_idx = torch.nonzero(masked_mask, as_tuple=True)
    return _MaskedTokens(
        row_idx=row_idx,
        col_idx=col_idx,
        labels=batch.labels[row_idx, col_idx],
        is_pad=batch.slot_pad_mask[row_idx, col_idx],
    )


def _all_slot_masked_tokens(
    batch: edata.EttinBatch,
    masked_mask: torch.Tensor,
    slot_idx: torch.Tensor,
) -> _MaskedTokens:
    """Fixed `[B * S]` selection of every slot token; unmasked slots get `IGNORE_LABEL` (zero loss and counts)."""
    batch_size = int(batch.labels.shape[0])
    n_slots = int(slot_idx.shape[0])
    device = batch.labels.device
    row_idx = torch.arange(batch_size, device=device, dtype=torch.int64).repeat_interleave(n_slots)
    col_idx = slot_idx.to(device=device, dtype=torch.int64).repeat(batch_size)
    masked_slots = masked_mask.index_select(1, col_idx[:n_slots]).reshape(-1)
    slot_labels = batch.labels.index_select(1, col_idx[:n_slots]).reshape(-1)
    return _MaskedTokens(
        row_idx=row_idx,
        col_idx=col_idx,
        labels=torch.where(masked_slots, slot_labels, slot_labels.new_full((), IGNORE_LABEL)),
        is_pad=batch.slot_pad_mask.index_select(1, col_idx[:n_slots]).reshape(-1),
        valid=masked_slots,
    )


def _host_masked_tokens(
    masked_host: torch.Tensor,
    labels_host: torch.Tensor,
    slot_pad_host: torch.Tensor,
    *,
    pad_multiple: int,
    device: torch.device,
    pin: bool,
) -> _MaskedTokens:
    """Build masked-token indices on the host with NumPy (no `aten::nonzero`), padded to `pad_multiple` entries."""
    seq_len = int(masked_host.shape[1])
    flat = np.flatnonzero(masked_host.numpy())
    n_masked = int(flat.shape[0])
    n_total = n_masked + ((-n_masked) % max(1, int(pad_multiple)))
    # Padding points at distinct positions so the `index_select` backward never piles atomic adds on one row.
    flat_pad = np.arange(n_total, dtype=np.int64) % max(1, int(masked_host.numel()))
    flat_pad[:n_masked] = flat
    labels = np.full((n_total,), IGNORE_LABEL, dtype=np.int64)
    labels[:n_masked] = labels_host.numpy().reshape(-1)[flat]
    is_pad = np.zeros((n_total,), dtype=np.bool_)
    is_pad[:n_masked] = slot_pad_host.numpy().reshape(-1)[flat]
    valid = np.zeros((n_total,), dtype=np.bool_)
    valid[:n_masked] = True

    def _to_dev(arr: np.ndarray) -> torch.Tensor:
        t_host = torch.from_numpy(arr)
        if pin and t_host.numel() > 0:
            t_host = t_host.pin_memory()
        return t_host.to(device=device, non_blocking=pin)

    flat_dev = _to_dev(flat_pad)
    return _MaskedTokens(
        row_idx=torch.div(flat_dev, seq_len, rounding_mode='floor'),
        col_idx=torch.remainder(flat_dev, seq_len),
        labels=_to_dev(labels),
        is_pad=_to_dev(is_pad),
        valid=None if n_total == n_masked else _to_dev(valid),
    )


class _HostMaskedStep(BaseModel):
    """Host-drawn masking for one micro-batch: device mask for `[MASK]` substitution plus prebuilt token indices."""

    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

    t: torch.Tensor            # [B] float32 on device
    masked_mask: torch.Tensor  # [B, L] bool on device
    tokens: _MaskedTokens


def _acc_float_dtype(device: torch.device) -> torch.dtype:
    """Use exact float64 on CPU/CUDA (matches Python float across 214k-row epochs) and float32 on MPS."""
    return torch.float32 if device.type == 'mps' else torch.float64


class EttinLossOutput(BaseModel):
    """Scalar MDLM loss plus separated value-token, `[PAD]`-token, and `(t_band, field_type)` diagnostics."""

    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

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


class _DeviceLossOutput(BaseModel):
    """Device-resident MDLM loss and scalar/stratum/field totals accumulated with zero GPU-CPU syncs."""

    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

    loss: torch.Tensor
    float_sums: torch.Tensor  # [6]: wnll, unw_ce, val_ce, val_wnll, pad_ce, pad_wnll
    int_counts: torch.Tensor  # [4]: eligible, masked, val_masked, pad_masked
    stratum_ce: torch.Tensor | None = None          # [S, 2] (col 0=val, col 1=pad)
    stratum_counts: torch.Tensor | None = None      # [S, 2] int64
    strata_t: tuple[float, ...] | None = None
    t_band_field_ce: torch.Tensor | None = None     # [3, F]
    t_band_field_counts: torch.Tensor | None = None  # [3, F] int64


class StepResult(BaseModel):
    """Aggregate outcome of one global-step `EttinMdlmObjective.accumulate_step` call."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    finite: bool
    loss: float
    unweighted_ce: float
    value_ce: float
    pad_ce: float
    masked_count: int
    eligible_count: int
    metrics: dict[str, Any]


class _StepNoiseDraw(BaseModel):
    """Internal global-step `(t, u)` draw sliced across micro-batches to preserve exact invariance."""

    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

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
    """MDLM's antithetic `t ~ U(TIME_EPSILON, 1.0)` (`kuleshov-group/mdlm` `_sample_t`): one independent draw per 1/B slot.

    Rows are then shuffled so a micro-batch slice of the global step is not sorted by `t`; rows are exchangeable,
    so the shuffle leaves MDLM's distribution of `t` unchanged.
    """
    eps_t = torch.rand(batch_size, device=device, generator=generator, dtype=torch.float32)
    offset = torch.arange(batch_size, device=device, dtype=torch.float32) / float(batch_size)
    grid = (eps_t / float(batch_size) + offset) % 1.0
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


def _bucket_stratum_tensors(
    row_idx: torch.Tensor,
    t: torch.Tensor,
    ce_acc: torch.Tensor,
    is_pad: torch.Tensor,
    strata_t: Sequence[float] = edata.VAL_STRATA_T,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized device-resident `[S, 2]` value/`[PAD]` CE sums and counts (zero host-device syncs).

    Entries where `valid` is False add zero CE (their CE is already 0 under `IGNORE_LABEL`) and zero count.
    """
    n_strata = len(strata_t)
    row_bins = torch.clamp((t * float(n_strata)).long(), 0, n_strata - 1)
    tok_bins = row_bins[row_idx]
    buckets = tok_bins * 2 + is_pad.to(dtype=torch.int64)
    ce_flat = torch.zeros(2 * n_strata, device=ce_acc.device, dtype=ce_acc.dtype)
    ce_flat.scatter_add_(0, buckets, ce_acc)
    cnt_flat = torch.zeros(2 * n_strata, device=ce_acc.device, dtype=torch.int64)
    ones = torch.ones_like(buckets) if valid is None else valid.to(dtype=torch.int64)
    cnt_flat.scatter_add_(0, buckets, ones)
    return ce_flat.view(n_strata, 2), cnt_flat.view(n_strata, 2)


def _stratum_tensors_to_dict(
    stratum_ce: torch.Tensor,
    stratum_counts: torch.Tensor,
    strata_t: Sequence[float],
) -> dict[str, tuple[float, int, float, int]]:
    ce_cpu = stratum_ce.detach().cpu().tolist()
    cnt_cpu = stratum_counts.detach().cpu().tolist()
    out: dict[str, tuple[float, int, float, int]] = {}
    for idx, t_mid in enumerate(strata_t):
        v_n, p_n = int(cnt_cpu[idx][0]), int(cnt_cpu[idx][1])
        if v_n + p_n == 0:
            continue
        out[f't_{t_mid:.4f}'] = (float(ce_cpu[idx][0]), v_n, float(ce_cpu[idx][1]), p_n)
    return out


def _bucket_t_band_field_tensors(
    row_idx: torch.Tensor,
    col_idx: torch.Tensor,
    t: torch.Tensor,
    ce_acc: torch.Tensor,
    is_pad: torch.Tensor,
    field_type_ids: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized device-resident `(t_band, field_type)` value-token CE sums and counts (zero syncs)."""
    n_ft = len(edata.FIELD_TYPES)
    tok_t = t[row_idx]
    ft_dev = field_type_ids if field_type_ids.device == col_idx.device else field_type_ids.to(device=col_idx.device)
    tok_ft = ft_dev[col_idx]
    band = (tok_t >= 0.5).to(dtype=torch.int64) + (tok_t >= HIGH_T_THRESHOLD).to(dtype=torch.int64)
    is_value = (~is_pad) & (tok_ft >= 0) & (tok_ft < n_ft)
    if valid is not None:
        is_value = is_value & valid
    buckets = band * n_ft + tok_ft.clamp(0, n_ft - 1)
    ce_flat = torch.zeros(len(_T_BAND_NAMES) * n_ft, device=ce_acc.device, dtype=ce_acc.dtype)
    ce_flat.scatter_add_(0, buckets, torch.where(is_value, ce_acc, ce_acc.new_zeros(())))
    cnt_flat = torch.zeros(len(_T_BAND_NAMES) * n_ft, device=ce_acc.device, dtype=torch.int64)
    cnt_flat.scatter_add_(0, buckets, is_value.to(dtype=torch.int64))
    return ce_flat.view(len(_T_BAND_NAMES), n_ft), cnt_flat.view(len(_T_BAND_NAMES), n_ft)


def _t_band_field_tensors_to_dict(
    tbf_ce: torch.Tensor,
    tbf_counts: torch.Tensor,
) -> dict[str, tuple[float, int]]:
    ce_cpu = tbf_ce.detach().cpu().tolist()
    cnt_cpu = tbf_counts.detach().cpu().tolist()
    out: dict[str, tuple[float, int]] = {}
    for b_idx, band_name in enumerate(_T_BAND_NAMES):
        for ft_id, ft_name in enumerate(edata.FIELD_TYPES):
            count = int(cnt_cpu[b_idx][ft_id])
            if count > 0:
                out[f'{band_name}:{ft_name}'] = (float(ce_cpu[b_idx][ft_id]), count)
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
    n_sem_groups: int | None = None,
    n_mon_groups: int | None = None,
) -> torch.Tensor:
    """Sample `[B, L]` masking uniforms for token-only or `(p_field, p_mon, p_token)` mixed masking (#559)."""
    if mask_mix == DEFAULT_MASK_MIX:
        return torch.rand((batch_size, seq_len), device=device, generator=generator, dtype=torch.float32)
    p_field, p_mon, _ = mask_mix
    mode_u = torch.rand((batch_size,), device=device, generator=generator, dtype=torch.float32)
    u = torch.rand((batch_size, seq_len), device=device, generator=generator, dtype=torch.float32)
    if p_field > 0.0:
        n_grp = int(semantic_group_ids.max().item()) + 1 if n_sem_groups is None else int(n_sem_groups)
        u_f = torch.rand((batch_size, n_grp), device=device, generator=generator, dtype=torch.float32)[
            :, semantic_group_ids.clamp(min=0)
        ]
        u = torch.where((mode_u < p_field).unsqueeze(1), u_f, u)
    if p_mon > 0.0:
        n_mon = int(mon_group_ids.max().item()) + 1 if n_mon_groups is None else int(n_mon_groups)
        u_m = torch.rand((batch_size, n_mon), device=device, generator=generator, dtype=torch.float32)[
            :, mon_group_ids.clamp(min=0)
        ]
        is_mon = (mode_u >= p_field) & (mode_u < p_field + p_mon)
        u = torch.where(is_mon.unsqueeze(1), u_m, u)
    return u


def _row_loss_weights(t: torch.Tensor, loss_weighting: str) -> torch.Tensor:
    if canonical_loss_weighting(loss_weighting) == 'weighted_ce':
        return 1.0 / (t + edata.WEIGHT_EPS)
    raise AssertionError(f'unhandled loss_weighting {loss_weighting!r}')


def _loss_weights_grid(
    t: torch.Tensor,
    batch_size: int,
    seq_len: int,
    loss_weighting: str,
) -> torch.Tensor:
    return _row_loss_weights(t, loss_weighting).unsqueeze(1).expand(batch_size, seq_len)


def _can_chunk_lm_head(model: torch.nn.Module, ce_chunk_tokens: int) -> bool:
    if int(ce_chunk_tokens) <= 0:
        return False
    base = eckpt.unwrap_compiled_model(model)
    return hasattr(base, 'model') and hasattr(base, 'head') and hasattr(base, 'decoder')


def _chunk_lm_head_ce_step(
    base: torch.nn.Module,
    compiled_chunk_fn: Any,
    h_c: torch.Tensor,
    labels_c: torch.Tensor,
    weights_c: torch.Tensor,
    denom: torch.Tensor,
    *,
    device: torch.device,
    use_amp_bf16: bool,
    use_compiled: bool,
    mask_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    with _amp_context(device, use_amp_bf16):
        if use_compiled and compiled_chunk_fn is not None:
            return compiled_chunk_fn(base, h_c, labels_c, weights_c, denom, int(mask_id))
        logits_c = base.decoder(base.head(h_c))
    ce_c = F.cross_entropy(eckpt.block_mask_logit(logits_c.float(), mask_id), labels_c, reduction='none')
    loss_c = (ce_c * weights_c).sum() / denom
    return ce_c, loss_c


def _chunked_head_forward_and_local_backward(
    base: torch.nn.Module,
    compiled_fn: Any,
    h_masked: torch.Tensor,
    labels_m: torch.Tensor,
    weights_m: torch.Tensor,
    denom: torch.Tensor,
    *,
    device: torch.device,
    use_amp_bf16: bool,
    step: int,
    scale_f: float,
    mask_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_masked = int(h_masked.shape[0])
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    ce_chunks: list[torch.Tensor] = []
    grad_chunks: list[torch.Tensor] = []
    for start in range(0, n_masked, step):
        end = min(start + step, n_masked)
        h_c = h_masked[start:end].detach().requires_grad_(True)
        use_comp = compiled_fn is not None and (end - start) == step
        ce_c, loss_c = _chunk_lm_head_ce_step(
            base,
            compiled_fn,
            h_c,
            labels_m[start:end],
            weights_m[start:end],
            denom,
            device=device,
            use_amp_bf16=use_amp_bf16,
            use_compiled=use_comp,
            mask_id=mask_id,
        )
        loss_sum = loss_sum + loss_c.detach()
        (loss_c * scale_f).backward()
        assert h_c.grad is not None
        grad_chunks.append(h_c.grad)
        ce_chunks.append(ce_c.detach())
    return loss_sum, torch.cat(ce_chunks, dim=0), torch.cat(grad_chunks, dim=0)


def _chunked_empty_lm_head_ce(
    base: torch.nn.Module,
    h_masked: torch.Tensor,
    *,
    device: torch.device,
    use_amp_bf16: bool,
    backward_scale: float | None,
    timer: PhaseTimer | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    empty_ce = torch.empty((0,), device=device, dtype=torch.float32)
    if timer is None:
        with _amp_context(device, use_amp_bf16):
            empty_logits = base.decoder(base.head(h_masked))
        zero_loss = empty_logits.sum().float() * 0.0
    else:
        with timer.span('lm_head_and_ce_fwd'):
            with _amp_context(device, use_amp_bf16):
                empty_logits = base.decoder(base.head(h_masked))
            zero_loss = empty_logits.sum().float() * 0.0
    if backward_scale is not None and zero_loss.requires_grad:
        if timer is None:
            zero_loss.backward()
        else:
            with timer.span('backward'):
                zero_loss.backward()
        return zero_loss.detach(), empty_ce
    return zero_loss, empty_ce


def _chunked_lm_head_ce(
    model: torch.nn.Module,
    h_masked: torch.Tensor,
    labels_m: torch.Tensor,
    weights_m: torch.Tensor,
    denom: torch.Tensor,
    *,
    device: torch.device,
    use_amp_bf16: bool,
    chunk_tokens: int,
    backward_scale: float | None,
    mask_id: int,
    timer: PhaseTimer | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-recomputation chunked LM-head + float32 CE over masked tokens with zero per-chunk syncs (`#622`)."""
    base = eckpt.unwrap_compiled_model(model)
    n_masked = int(h_masked.shape[0])
    if n_masked == 0:
        return _chunked_empty_lm_head_ce(
            base, h_masked, device=device, use_amp_bf16=use_amp_bf16,
            backward_scale=backward_scale, timer=timer,
        )

    step = max(1, int(chunk_tokens))
    compiled_fn = eckpt.get_compiled_chunk_head_ce(base)

    if backward_scale is not None:
        scale_f = float(backward_scale)
        if timer is None:
            loss_sum, ce_all, grad_h = _chunked_head_forward_and_local_backward(
                base, compiled_fn, h_masked, labels_m, weights_m, denom,
                device=device, use_amp_bf16=use_amp_bf16, step=step, scale_f=scale_f, mask_id=mask_id,
            )
        else:
            with timer.span('lm_head_and_ce_fwd'):
                loss_sum, ce_all, grad_h = _chunked_head_forward_and_local_backward(
                    base, compiled_fn, h_masked, labels_m, weights_m, denom,
                    device=device, use_amp_bf16=use_amp_bf16, step=step, scale_f=scale_f, mask_id=mask_id,
                )
        if h_masked.requires_grad:
            if timer is None:
                h_masked.backward(grad_h)
            else:
                with timer.span('backward'):
                    h_masked.backward(grad_h)
        return loss_sum, ce_all

    if not torch.is_grad_enabled():
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        ce_chunks = []
        for start in range(0, n_masked, step):
            end = min(start + step, n_masked)
            use_comp = compiled_fn is not None and (end - start) == step
            ce_c, loss_c = _chunk_lm_head_ce_step(
                base,
                compiled_fn,
                h_masked[start:end],
                labels_m[start:end],
                weights_m[start:end],
                denom,
                device=device,
                use_amp_bf16=use_amp_bf16,
                use_compiled=use_comp,
                mask_id=mask_id,
            )
            loss_sum = loss_sum + loss_c
            ce_chunks.append(ce_c)
        return loss_sum, torch.cat(ce_chunks, dim=0)

    # Differentiable forward without eager backward (e.g., direct `compute_mdlm_loss(..., ce_chunk_tokens=...)`):
    # checkpoint per chunk so full `[N_masked, V]` logits are never materialized simultaneously.
    loss_terms: list[torch.Tensor] = []
    ce_chunks = []

    def _ckpt_chunk(h_in: torch.Tensor, lbl_in: torch.Tensor, w_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        use_comp = compiled_fn is not None and int(h_in.shape[0]) == step
        return _chunk_lm_head_ce_step(
            base,
            compiled_fn,
            h_in,
            lbl_in,
            w_in,
            denom,
            device=device,
            use_amp_bf16=use_amp_bf16,
            use_compiled=use_comp,
            mask_id=mask_id,
        )

    for start in range(0, n_masked, step):
        end = min(start + step, n_masked)
        ce_c, loss_c = torch.utils.checkpoint.checkpoint(
            _ckpt_chunk,
            h_masked[start:end],
            labels_m[start:end],
            weights_m[start:end],
            use_reentrant=False,
        )
        loss_terms.append(loss_c)
        ce_chunks.append(ce_c.detach())
    return torch.stack(loss_terms).sum(), torch.cat(ce_chunks, dim=0)


def _prepare_masked_step_tensors(
    batch: edata.EttinBatch,
    *,
    mask_id: int,
    t_values: torch.Tensor | None,
    u_mask: torch.Tensor | None,
    generator: torch.Generator | None,
    loss_weighting: str,
    selection: str = DEFAULT_MASKED_TOKEN_SELECTION,
    slot_idx: torch.Tensor | None = None,
    host_step: _HostMaskedStep | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, _MaskedTokens, torch.Tensor, torch.Tensor]:
    device = batch.input_ids.device
    batch_size, seq_len = batch.input_ids.shape
    maskable = batch.labels != IGNORE_LABEL
    if host_step is not None:
        t = host_step.t
        masked_mask = host_step.masked_mask
    else:
        t = (
            antithetic_t(batch_size, device, generator)
            if t_values is None
            else t_values.to(
                device=device, dtype=torch.float32, non_blocking=(device.type == 'cuda' and t_values.is_pinned()),
            )
        )
        u = (
            torch.rand((batch_size, seq_len), device=device, generator=generator, dtype=torch.float32)
            if u_mask is None
            else u_mask.to(device=device, dtype=torch.float32, non_blocking=(device.type == 'cuda' and u_mask.is_pinned()))
        )
        masked_mask = (u < t.unsqueeze(1).expand(batch_size, seq_len)) & maskable
    noised_ids = torch.where(masked_mask, torch.full_like(batch.input_ids, int(mask_id)), batch.input_ids)
    eligible_count_t = maskable.sum(dtype=torch.int64)
    masked_count_t = masked_mask.sum(dtype=torch.int64)
    if host_step is not None:
        tokens = host_step.tokens
    elif selection == 'all_slots':
        if slot_idx is None:
            raise ValueError("masked_token_selection='all_slots' needs the batcher's slot positions (slot_idx)")
        tokens = _all_slot_masked_tokens(batch, masked_mask, slot_idx)
    else:
        tokens = _nonzero_masked_tokens(batch, masked_mask)
    token_w = _row_loss_weights(t, loss_weighting)[tokens.row_idx]
    denom = eligible_count_t.to(dtype=torch.float32).clamp_min(1.0)
    return t, noised_ids, eligible_count_t, masked_count_t, tokens, token_w, denom


def _build_device_loss_output(
    batch: edata.EttinBatch,
    *,
    loss: torch.Tensor,
    token_ce: torch.Tensor,
    weighted_nll: torch.Tensor,
    t: torch.Tensor,
    tokens: _MaskedTokens,
    eligible_count_t: torch.Tensor,
    masked_count_t: torch.Tensor,
    track_strata: bool,
    strata_t: Sequence[float],
    field_type_ids: torch.Tensor | None,
) -> _DeviceLossOutput:
    device = batch.input_ids.device
    # Padding entries carry IGNORE_LABEL, so their CE (and weighted NLL) is exactly 0; only the counts need `valid`.
    is_pad = tokens.is_pad if tokens.valid is None else (tokens.is_pad & tokens.valid)
    is_val = ~tokens.is_pad if tokens.valid is None else ((~tokens.is_pad) & tokens.valid)
    acc_dtype = _acc_float_dtype(device)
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
    int_counts = torch.stack((
        eligible_count_t,
        masked_count_t,
        is_val.sum(dtype=torch.int64),
        is_pad.sum(dtype=torch.int64),
    ))

    stratum_ce: torch.Tensor | None = None
    stratum_counts: torch.Tensor | None = None
    eff_strata: tuple[float, ...] | None = None
    if track_strata:
        eff_strata = tuple(float(x) for x in strata_t)
        stratum_ce, stratum_counts = _bucket_stratum_tensors(
            tokens.row_idx, t, ce_acc, tokens.is_pad, strata_t=eff_strata, valid=tokens.valid,
        )

    tbf_ce: torch.Tensor | None = None
    tbf_counts: torch.Tensor | None = None
    if field_type_ids is not None:
        tbf_ce, tbf_counts = _bucket_t_band_field_tensors(
            tokens.row_idx, tokens.col_idx, t, ce_acc, tokens.is_pad, field_type_ids, valid=tokens.valid,
        )

    return _DeviceLossOutput(
        loss=loss,
        float_sums=float_sums,
        int_counts=int_counts,
        stratum_ce=stratum_ce,
        stratum_counts=stratum_counts,
        strata_t=eff_strata,
        t_band_field_ce=tbf_ce,
        t_band_field_counts=tbf_counts,
    )


def _compute_mdlm_loss_device(
    model: torch.nn.Module,
    batch: edata.EttinBatch,
    *,
    mask_id: int,
    t_values: torch.Tensor | None = None,
    u_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    use_amp_bf16: bool = False,
    track_strata: bool = False,
    loss_weighting: str = 'weighted_ce',
    field_type_ids: torch.Tensor | None = None,
    strata_t: Sequence[float] = edata.VAL_STRATA_T,
    ce_chunk_tokens: int = 0,
    backward_scale: float | None = None,
    timer: PhaseTimer | None = None,
    selection: str = DEFAULT_MASKED_TOKEN_SELECTION,
    slot_idx: torch.Tensor | None = None,
    host_step: _HostMaskedStep | None = None,
) -> _DeviceLossOutput:
    """Single-forward absorbing MDLM loss with device-resident stat accumulation and optional chunked LM-head CE.

    `selection` picks how masked tokens are found (`MASKED_TOKEN_SELECTIONS`, `#628`); `host_step` carries masks and
    token indices the host already built (`host_noise`). Every path selects hidden states with integer indices, and
    fixed-shape padding entries carry `IGNORE_LABEL` so they add zero loss, gradient, and counts. When
    `ce_chunk_tokens > 0` and `backward_scale` is set, runs zero-recomputation chunked LM-head CE backward in-place
    with zero per-chunk GPU-CPU syncs (`#622`).
    """
    device = batch.input_ids.device
    prep_kw: dict[str, Any] = {
        'mask_id': mask_id,
        't_values': t_values,
        'u_mask': u_mask,
        'generator': generator,
        'loss_weighting': loss_weighting,
        'selection': selection,
        'slot_idx': slot_idx,
        'host_step': host_step,
    }
    if timer is None:
        t, noised_ids, eligible_count_t, masked_count_t, tokens, token_w, denom = (
            _prepare_masked_step_tensors(batch, **prep_kw)
        )
    else:
        with timer.span('noise_and_mask_prep'):
            t, noised_ids, eligible_count_t, masked_count_t, tokens, token_w, denom = (
                _prepare_masked_step_tensors(batch, **prep_kw)
            )
    labels_m = tokens.labels

    if _can_chunk_lm_head(model, ce_chunk_tokens):
        if timer is None:
            with _amp_context(device, use_amp_bf16):
                hidden = eckpt.backbone_hidden(
                    model, noised_ids, batch.attention_mask, unpadded=batch.all_unpadded,
                )
            h_masked = tokens.gather(hidden)
            loss, token_ce = _chunked_lm_head_ce(
                model,
                h_masked,
                labels_m,
                token_w,
                denom,
                device=device,
                use_amp_bf16=use_amp_bf16,
                mask_id=mask_id,
                chunk_tokens=ce_chunk_tokens,
                backward_scale=backward_scale,
            )
        else:
            with timer.span('modernbert_backbone_fwd'):
                with _amp_context(device, use_amp_bf16):
                    hidden = eckpt.backbone_hidden(
                        model, noised_ids, batch.attention_mask, unpadded=batch.all_unpadded,
                    )
            h_masked = tokens.gather(hidden)
            if backward_scale is not None:
                loss, token_ce = _chunked_lm_head_ce(
                    model,
                    h_masked,
                    labels_m,
                    token_w,
                    denom,
                    device=device,
                    use_amp_bf16=use_amp_bf16,
                    mask_id=mask_id,
                    chunk_tokens=ce_chunk_tokens,
                    backward_scale=backward_scale,
                    timer=timer,
                )
            else:
                with timer.span('lm_head_and_ce_fwd'):
                    loss, token_ce = _chunked_lm_head_ce(
                        model,
                        h_masked,
                        labels_m,
                        token_w,
                        denom,
                        device=device,
                        use_amp_bf16=use_amp_bf16,
                        mask_id=mask_id,
                        chunk_tokens=ce_chunk_tokens,
                        backward_scale=None,
                    )
        weighted_nll = token_ce * token_w
    elif timer is None:
        with _amp_context(device, use_amp_bf16):
            logits_masked = eckpt.sparse_slot_logits(
                model, noised_ids, batch.attention_mask, (tokens.row_idx, tokens.col_idx),
                unpadded=batch.all_unpadded,
            )
        token_ce = F.cross_entropy(
            eckpt.block_mask_logit(logits_masked.float(), mask_id), labels_m,
            reduction='none', ignore_index=IGNORE_LABEL,
        )
        weighted_nll = token_ce * token_w
        loss = weighted_nll.sum() / denom
        if backward_scale is not None:
            (loss * float(backward_scale)).backward()
    else:
        base = eckpt.unwrap_compiled_model(model)
        has_split_head = hasattr(base, 'model') and hasattr(base, 'head') and hasattr(base, 'decoder')
        with timer.span('modernbert_backbone_fwd'):
            with _amp_context(device, use_amp_bf16):
                if has_split_head:
                    hidden_or_logits = eckpt.backbone_hidden(
                        base, noised_ids, batch.attention_mask, unpadded=batch.all_unpadded,
                    )
                else:
                    hidden_or_logits = base(input_ids=noised_ids, attention_mask=batch.attention_mask).logits
        with timer.span('lm_head_and_ce_fwd'):
            with _amp_context(device, use_amp_bf16):
                selected = tokens.gather(hidden_or_logits)
                logits_masked = base.decoder(base.head(selected)) if has_split_head else selected
            token_ce = F.cross_entropy(
                eckpt.block_mask_logit(logits_masked.float(), mask_id), labels_m,
                reduction='none', ignore_index=IGNORE_LABEL,
            )
            weighted_nll = token_ce * token_w
            loss = weighted_nll.sum() / denom
        if backward_scale is not None:
            with timer.span('backward'):
                (loss * float(backward_scale)).backward()

    out_kw: dict[str, Any] = {
        'loss': loss,
        'token_ce': token_ce,
        'weighted_nll': weighted_nll,
        't': t,
        'tokens': tokens,
        'eligible_count_t': eligible_count_t,
        'masked_count_t': masked_count_t,
        'track_strata': track_strata,
        'strata_t': strata_t,
        'field_type_ids': field_type_ids,
    }
    if timer is None:
        return _build_device_loss_output(batch, **out_kw)
    with timer.span('loss_sync_and_stratum_bucketing'):
        return _build_device_loss_output(batch, **out_kw)


def _materialize_loss_output(dev_out: _DeviceLossOutput) -> EttinLossOutput:
    f_vals = dev_out.float_sums.detach().cpu().tolist()
    i_vals = dev_out.int_counts.detach().cpu().tolist()
    stratum_sums = (
        _stratum_tensors_to_dict(dev_out.stratum_ce, dev_out.stratum_counts, dev_out.strata_t)
        if (dev_out.stratum_ce is not None and dev_out.stratum_counts is not None and dev_out.strata_t is not None)
        else None
    )
    tb_field_sums = (
        _t_band_field_tensors_to_dict(dev_out.t_band_field_ce, dev_out.t_band_field_counts)
        if (dev_out.t_band_field_ce is not None and dev_out.t_band_field_counts is not None)
        else None
    )
    return EttinLossOutput(
        loss=dev_out.loss,
        weighted_nll_sum=float(f_vals[0]),
        eligible_count=int(i_vals[0]),
        masked_count=int(i_vals[1]),
        unweighted_ce_sum=float(f_vals[1]),
        value_ce_sum=float(f_vals[2]),
        value_masked_count=int(i_vals[2]),
        value_weighted_nll_sum=float(f_vals[3]),
        pad_ce_sum=float(f_vals[4]),
        pad_masked_count=int(i_vals[3]),
        pad_weighted_nll_sum=float(f_vals[5]),
        stratum_sums=stratum_sums,
        t_band_field_sums=tb_field_sums,
    )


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
    loss_weighting: str = 'weighted_ce',
    field_type_ids: torch.Tensor | None = None,
    ce_chunk_tokens: int = 0,
) -> EttinLossOutput:
    """Single-forward absorbing MDLM loss on `batch` using sparse slot projection or chunked LM-head CE.

    Intentionally does not accept `mask_mix`: mixed-granularity masking lives exclusively inside
    `EttinMdlmObjective.accumulate_step` so external noise can never silently bypass `mask_mix`.
    """
    dev_out = _compute_mdlm_loss_device(
        model,
        batch,
        mask_id=mask_id,
        t_values=t_values,
        u_mask=u_mask,
        generator=generator,
        use_amp_bf16=use_amp_bf16,
        track_strata=track_strata,
        loss_weighting=loss_weighting,
        field_type_ids=field_type_ids,
        ce_chunk_tokens=ce_chunk_tokens,
    )
    return _materialize_loss_output(dev_out)


class LossAccumulator:
    """Typed running accumulator supporting zero-sync on-device accumulation and single-boundary CPU finalization."""

    def __init__(self) -> None:
        self.weighted_nll_sum = 0.0
        self._eligible_count = 0.0
        self._masked_count = 0.0
        self.unweighted_ce_sum = 0.0
        self.value_ce_sum = 0.0
        self.value_masked_count = 0.0
        self.value_weighted_nll_sum = 0.0
        self.pad_ce_sum = 0.0
        self.pad_masked_count = 0.0
        self.pad_weighted_nll_sum = 0.0
        self._strata: dict[str, list[float]] = {}
        self._t_band_fields: dict[str, list[float]] = {}
        self._dev_float_sums: torch.Tensor | None = None
        self._dev_int_counts: torch.Tensor | None = None
        self._dev_stratum_ce: torch.Tensor | None = None
        self._dev_stratum_counts: torch.Tensor | None = None
        self._dev_strata_t: tuple[float, ...] | None = None
        self._dev_tbf_ce: torch.Tensor | None = None
        self._dev_tbf_counts: torch.Tensor | None = None

    @property
    def eligible_count(self) -> float:
        self._flush_device()
        return self._eligible_count

    @eligible_count.setter
    def eligible_count(self, value: float) -> None:
        self._eligible_count = float(value)

    @property
    def masked_count(self) -> float:
        self._flush_device()
        return self._masked_count

    @masked_count.setter
    def masked_count(self, value: float) -> None:
        self._masked_count = float(value)

    def add(self, out: EttinLossOutput) -> None:
        self.weighted_nll_sum += out.weighted_nll_sum
        self._eligible_count += float(out.eligible_count)
        self._masked_count += float(out.masked_count)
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

    @staticmethod
    def _accum_tensor(buf: torch.Tensor | None, val: torch.Tensor) -> torch.Tensor:
        if buf is None:
            return val.detach().clone()
        buf.add_(val.detach())
        return buf

    def add_device(self, out: _DeviceLossOutput) -> None:
        """Accumulate a `_DeviceLossOutput` purely on-device with zero GPU-to-CPU synchronization."""
        self._dev_float_sums = self._accum_tensor(self._dev_float_sums, out.float_sums)
        self._dev_int_counts = self._accum_tensor(self._dev_int_counts, out.int_counts)
        if out.stratum_ce is not None and out.stratum_counts is not None:
            self._dev_stratum_ce = self._accum_tensor(self._dev_stratum_ce, out.stratum_ce)
            self._dev_stratum_counts = self._accum_tensor(self._dev_stratum_counts, out.stratum_counts)
            self._dev_strata_t = out.strata_t
        if out.t_band_field_ce is not None and out.t_band_field_counts is not None:
            self._dev_tbf_ce = self._accum_tensor(self._dev_tbf_ce, out.t_band_field_ce)
            self._dev_tbf_counts = self._accum_tensor(self._dev_tbf_counts, out.t_band_field_counts)

    def add_accumulator(self, other: LossAccumulator) -> None:
        """Merge `other` into `self` without triggering host-device syncs on device buffers."""
        self.weighted_nll_sum += other.weighted_nll_sum
        self._eligible_count += other._eligible_count
        self._masked_count += other._masked_count
        self.unweighted_ce_sum += other.unweighted_ce_sum
        self.value_ce_sum += other.value_ce_sum
        self.value_masked_count += other.value_masked_count
        self.value_weighted_nll_sum += other.value_weighted_nll_sum
        self.pad_ce_sum += other.pad_ce_sum
        self.pad_masked_count += other.pad_masked_count
        self.pad_weighted_nll_sum += other.pad_weighted_nll_sum
        for key, vals in other._strata.items():
            slot = self._strata.setdefault(key, [0.0, 0.0, 0.0, 0.0])
            for i in range(4):
                slot[i] += vals[i]
        for key, vals in other._t_band_fields.items():
            slot = self._t_band_fields.setdefault(key, [0.0, 0.0])
            slot[0] += vals[0]
            slot[1] += vals[1]
        if other._dev_float_sums is not None:
            self._dev_float_sums = self._accum_tensor(self._dev_float_sums, other._dev_float_sums)
        if other._dev_int_counts is not None:
            self._dev_int_counts = self._accum_tensor(self._dev_int_counts, other._dev_int_counts)
        if other._dev_stratum_ce is not None and other._dev_stratum_counts is not None:
            self._dev_stratum_ce = self._accum_tensor(self._dev_stratum_ce, other._dev_stratum_ce)
            self._dev_stratum_counts = self._accum_tensor(self._dev_stratum_counts, other._dev_stratum_counts)
            self._dev_strata_t = other._dev_strata_t
        if other._dev_tbf_ce is not None and other._dev_tbf_counts is not None:
            self._dev_tbf_ce = self._accum_tensor(self._dev_tbf_ce, other._dev_tbf_ce)
            self._dev_tbf_counts = self._accum_tensor(self._dev_tbf_counts, other._dev_tbf_counts)

    def _flush_device(self) -> None:
        if self._dev_float_sums is None and self._dev_int_counts is None:
            return
        if self._dev_float_sums is not None:
            f_vals = self._dev_float_sums.detach().cpu().tolist()
            self.weighted_nll_sum += float(f_vals[0])
            self.unweighted_ce_sum += float(f_vals[1])
            self.value_ce_sum += float(f_vals[2])
            self.value_weighted_nll_sum += float(f_vals[3])
            self.pad_ce_sum += float(f_vals[4])
            self.pad_weighted_nll_sum += float(f_vals[5])
            self._dev_float_sums = None
        if self._dev_int_counts is not None:
            i_vals = self._dev_int_counts.detach().cpu().tolist()
            self._eligible_count += float(i_vals[0])
            self._masked_count += float(i_vals[1])
            self.value_masked_count += float(i_vals[2])
            self.pad_masked_count += float(i_vals[3])
            self._dev_int_counts = None
        if self._dev_stratum_ce is not None and self._dev_stratum_counts is not None and self._dev_strata_t is not None:
            for key, (v_ce, v_n, p_ce, p_n) in _stratum_tensors_to_dict(
                self._dev_stratum_ce, self._dev_stratum_counts, self._dev_strata_t
            ).items():
                slot = self._strata.setdefault(key, [0.0, 0.0, 0.0, 0.0])
                slot[0] += v_ce
                slot[1] += float(v_n)
                slot[2] += p_ce
                slot[3] += float(p_n)
            self._dev_stratum_ce = None
            self._dev_stratum_counts = None
        if self._dev_tbf_ce is not None and self._dev_tbf_counts is not None:
            for key, (ce_sum, count) in _t_band_field_tensors_to_dict(
                self._dev_tbf_ce, self._dev_tbf_counts
            ).items():
                slot = self._t_band_fields.setdefault(key, [0.0, 0.0])
                slot[0] += ce_sum
                slot[1] += float(count)
            self._dev_tbf_ce = None
            self._dev_tbf_counts = None

    def _finalize_t_band_fields(self) -> dict[str, dict[str, float]]:
        nested: dict[str, dict[str, float]] = {}
        for key, (ce_sum, count) in sorted(self._t_band_fields.items()):
            if count <= 0.0:
                continue
            band, field = key.split(':', 1)
            nested.setdefault(band, {})[field] = ce_sum / count
        return nested

    def finalize(self) -> dict[str, Any]:
        self._flush_device()
        elig = max(self._eligible_count, 1.0)
        masked = max(self._masked_count, 1.0)
        val_m = max(self.value_masked_count, 1.0)
        pad_m = max(self.pad_masked_count, 1.0)
        result: dict[str, Any] = {
            'loss': self.weighted_nll_sum / elig,
            'unweighted_ce': self.unweighted_ce_sum / masked,
            'value_ce': self.value_ce_sum / val_m,
            'pad_ce': self.pad_ce_sum / pad_m,
            'value_weighted_loss': self.value_weighted_nll_sum / elig,
            'pad_weighted_loss': self.pad_weighted_nll_sum / elig,
            'masked_count': int(self._masked_count),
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


def _nan_step_result() -> StepResult:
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


_VAL_CACHE_MAX_ENTRIES = 4


class _CachedValStratum(BaseModel):
    """Precomputed static per-stratum mask and CSR-indexed masked positions for zero-sync validation (`#624`)."""

    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

    t_val: float
    masked_mask: torch.Tensor   # [N, L] bool (pinned on CUDA)
    row_idx: torch.Tensor       # [M] int32 (pinned on CUDA)
    col_idx: torch.Tensor       # [M] int16 (pinned on CUDA)
    labels_m: torch.Tensor      # [M] int32 (pinned on CUDA)
    is_pad_m: torch.Tensor      # [M] bool (pinned on CUDA)
    row_offsets: np.ndarray     # [N + 1] int64 CPU offsets into [M]


class _CachedValDataset(BaseModel):
    """Static deterministic validation dataset cached once per run (`#624`)."""

    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

    input_ids: torch.Tensor              # [N, L] int64 (pinned on CUDA)
    eligible_offsets: np.ndarray         # [N + 1] int64 CPU cumulative eligible counts
    strata: tuple[_CachedValStratum, ...]
    pinned: bool


def _array_fingerprint(arr: np.ndarray) -> tuple[tuple[int, ...], str, bytes]:
    c_arr = np.ascontiguousarray(arr)
    return (tuple(c_arr.shape), str(c_arr.dtype), hashlib.blake2b(c_arr.tobytes(), digest_size=16).digest())


def _maybe_pin(tensor: torch.Tensor, use_pin: bool) -> torch.Tensor:
    return tensor.pin_memory() if (use_pin and tensor.numel() > 0) else tensor


def _build_cached_val_dataset(
    batcher: edata.EttinFastBatcher,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    strata_t: Sequence[float],
    base_seed: int,
    shuffle_slots: bool,
    shuffle_moves: bool,
    use_pin: bool,
) -> _CachedValDataset:
    n_rows = len(val_x)
    eval_x = (
        edata.deterministic_shuffle_rows_84(
            val_x,
            empty_move_id=batcher.empty_move_id,
            base_seed=base_seed,
            shuffle_slots=shuffle_slots,
            shuffle_moves=shuffle_moves,
        )
        if (shuffle_slots or shuffle_moves)
        else val_x
    )
    if n_rows == 0:
        empty_i64 = torch.empty((0, batcher.seq_len), dtype=torch.long)
        empty_bool = torch.empty((0, batcher.seq_len), dtype=torch.bool)
        empty_off = np.zeros((1,), dtype=np.int64)
        strata = tuple(
            _CachedValStratum(
                t_val=float(t_val),
                masked_mask=empty_bool,
                row_idx=torch.empty((0,), dtype=torch.int32),
                col_idx=torch.empty((0,), dtype=torch.int16),
                labels_m=torch.empty((0,), dtype=torch.int32),
                is_pad_m=torch.empty((0,), dtype=torch.bool),
                row_offsets=empty_off,
            )
            for t_val in strata_t
        )
        return _CachedValDataset(input_ids=empty_i64, eligible_offsets=empty_off, strata=strata, pinned=False)

    clean_batch, _, _ = batcher.assemble(eval_x, val_w, pin_memory=False)
    input_ids = _maybe_pin(clean_batch.input_ids.contiguous(), use_pin)
    labels = clean_batch.labels
    slot_pad_mask = clean_batch.slot_pad_mask
    maskable = labels != -100
    elig_per_row = maskable.sum(dim=1, dtype=torch.int64).numpy()
    eligible_offsets = np.empty((n_rows + 1,), dtype=np.int64)
    eligible_offsets[0] = 0
    np.cumsum(elig_per_row, out=eligible_offsets[1:])

    row_ids = list(range(n_rows))
    cached_strata: list[_CachedValStratum] = []
    for s_idx, t_val in enumerate(strata_t):
        u_mask = edata.deterministic_stratum_u_mask(row_ids, s_idx, batcher.seq_len, base_seed=base_seed)
        t_f32 = float(np.float32(t_val))
        masked_mask = (u_mask < t_f32) & maskable
        row_idx, col_idx = torch.nonzero(masked_mask, as_tuple=True)
        counts_per_row = masked_mask.sum(dim=1, dtype=torch.int64).numpy()
        row_offsets = np.empty((n_rows + 1,), dtype=np.int64)
        row_offsets[0] = 0
        np.cumsum(counts_per_row, out=row_offsets[1:])
        labels_m = labels[row_idx, col_idx].to(dtype=torch.int32).contiguous()
        is_pad_m = slot_pad_mask[row_idx, col_idx].contiguous()
        cached_strata.append(
            _CachedValStratum(
                t_val=float(t_val),
                masked_mask=_maybe_pin(masked_mask.contiguous(), use_pin),
                row_idx=_maybe_pin(row_idx.to(dtype=torch.int32).contiguous(), use_pin),
                col_idx=_maybe_pin(col_idx.to(dtype=torch.int16).contiguous(), use_pin),
                labels_m=_maybe_pin(labels_m, use_pin),
                is_pad_m=_maybe_pin(is_pad_m, use_pin),
                row_offsets=row_offsets,
            )
        )
    return _CachedValDataset(
        input_ids=input_ids,
        eligible_offsets=eligible_offsets,
        strata=tuple(cached_strata),
        pinned=use_pin,
    )


class EttinMdlmObjective:
    """Stateful MDLM training objective, deterministic validator, and `#559` constraint-mass prober."""

    def __init__(
        self,
        batcher: edata.EttinFastBatcher,
        *,
        device: str | torch.device,
        mask_mix: Sequence[float] = DEFAULT_MASK_MIX,
        loss_weighting: str = 'weighted_ce',
        use_amp_bf16: bool = False,
        ce_chunk_tokens: int = DEFAULT_CE_CHUNK_TOKENS,
        masked_token_selection: str = DEFAULT_MASKED_TOKEN_SELECTION,
    ) -> None:
        loss_weighting = canonical_loss_weighting(loss_weighting)
        if int(ce_chunk_tokens) < 0:
            raise ValueError(f'ce_chunk_tokens must be >= 0, got {ce_chunk_tokens}')
        if masked_token_selection not in MASKED_TOKEN_SELECTIONS:
            raise ValueError(
                f'masked_token_selection must be one of {MASKED_TOKEN_SELECTIONS}, got {masked_token_selection!r}'
            )
        self.batcher = batcher
        self.device = torch.device(device)
        self.mask_mix = validate_mask_mix(mask_mix)
        self.loss_weighting = str(loss_weighting)
        self.use_amp_bf16 = bool(use_amp_bf16)
        self.ce_chunk_tokens = int(ce_chunk_tokens)
        self.masked_token_selection = str(masked_token_selection)
        self._sem_ids, self._mon_ids, _ = batcher.slot_group_tensors(self.noise_device)
        _, _, self._field_type_ids = batcher.slot_group_tensors(self.device)
        self._slot_idx = torch.as_tensor(batcher.slot_indices, dtype=torch.int64).to(self.device)
        self._n_sem_groups = int(batcher.semantic_group_ids.max()) + 1
        self._n_mon_groups = int(batcher.mon_group_ids.max()) + 1
        self._val_cache: OrderedDict[Any, _CachedValDataset] = OrderedDict()

    @property
    def noise_device(self) -> torch.device:
        """Device that draws training masking noise; pass `torch.Generator(device=objective.noise_device)`."""
        return torch.device('cpu') if self.masked_token_selection == 'host_noise' else self.device

    def _draw_step_noise(
        self,
        step_n: int,
        seq_len: int,
        *,
        generator: torch.Generator | None,
        fixed_t: float | None,
    ) -> _StepNoiseDraw:
        noise_dev = self.noise_device
        if generator is not None and generator.device.type != noise_dev.type:
            raise ValueError(
                f"masked_token_selection={self.masked_token_selection!r} draws noise on {noise_dev.type}, "
                f'but the generator is on {generator.device.type}; use '
                'torch.Generator(device=objective.noise_device)'
            )
        t = (
            torch.full((step_n,), float(fixed_t), device=noise_dev, dtype=torch.float32)
            if fixed_t is not None
            else antithetic_t(step_n, noise_dev, generator)
        )
        u = _sample_mixed_u_mask(
            step_n,
            seq_len,
            device=noise_dev,
            generator=generator,
            mask_mix=self.mask_mix,
            semantic_group_ids=self._sem_ids,
            mon_group_ids=self._mon_ids,
            n_sem_groups=self._n_sem_groups,
            n_mon_groups=self._n_mon_groups,
        )
        return _StepNoiseDraw(t=t, u=u)

    def _host_masked_step(
        self,
        model: torch.nn.Module,
        step_batch: edata.EttinBatch,
        draw: _StepNoiseDraw,
        micro_start: int,
        micro_end: int,
        *,
        non_blocking: bool,
    ) -> _HostMaskedStep:
        """Apply a CPU noise draw to one micro-batch and build its masked-token indices on the host (`#628`)."""
        if step_batch.labels.device.type != 'cpu':
            raise ValueError("masked_token_selection='host_noise' needs the step batch on the CPU")
        labels = step_batch.labels[micro_start:micro_end]
        t_host = draw.t[micro_start:micro_end]
        masked_host = (draw.u[micro_start:micro_end] < t_host.unsqueeze(1)) & (labels != IGNORE_LABEL)
        pad_multiple = self.ce_chunk_tokens if _can_chunk_lm_head(model, self.ce_chunk_tokens) else 1
        pin = non_blocking and torch.cuda.is_available()
        tokens = _host_masked_tokens(
            masked_host,
            labels,
            step_batch.slot_pad_mask[micro_start:micro_end],
            pad_multiple=pad_multiple,
            device=self.device,
            pin=pin,
        )
        masked_src = masked_host.pin_memory() if pin else masked_host
        t_src = t_host.pin_memory() if pin else t_host
        return _HostMaskedStep(
            t=t_src.to(device=self.device, non_blocking=pin),
            masked_mask=masked_src.to(device=self.device, non_blocking=pin),
            tokens=tokens,
        )

    def _run_step_microbatch(
        self,
        model: torch.nn.Module,
        step_batch: edata.EttinBatch,
        draw: _StepNoiseDraw,
        micro_start: int,
        micro_end: int,
        *,
        step_rows: float,
        non_blocking: bool,
        backward: bool,
        track_strata: bool,
        step_acc: LossAccumulator,
        timer: PhaseTimer | None,
    ) -> torch.Tensor:
        if timer is None:
            chunk = step_batch.slice(micro_start, micro_end, device=self.device, non_blocking=non_blocking)
        else:
            with timer.span('h2d_transfer'):
                chunk = step_batch.slice(micro_start, micro_end, device=self.device, non_blocking=non_blocking)
        bwd_scale = (float(micro_end - micro_start) / step_rows) if backward else None
        host_step: _HostMaskedStep | None = None
        chunk_draw: _StepNoiseDraw | None = None
        if self.masked_token_selection == 'host_noise':
            if timer is None:
                host_step = self._host_masked_step(
                    model, step_batch, draw, micro_start, micro_end, non_blocking=non_blocking,
                )
            else:
                with timer.span('noise_and_mask_prep'):
                    host_step = self._host_masked_step(
                        model, step_batch, draw, micro_start, micro_end, non_blocking=non_blocking,
                    )
        else:
            chunk_draw = draw.slice(micro_start, micro_end)
        dev_out = _compute_mdlm_loss_device(
            model,
            chunk,
            mask_id=self.batcher.mask_id,
            t_values=None if chunk_draw is None else chunk_draw.t,
            u_mask=None if chunk_draw is None else chunk_draw.u,
            use_amp_bf16=self.use_amp_bf16,
            track_strata=track_strata,
            loss_weighting=self.loss_weighting,
            ce_chunk_tokens=self.ce_chunk_tokens,
            backward_scale=bwd_scale,
            timer=timer,
            selection=self.masked_token_selection,
            slot_idx=self._slot_idx,
            host_step=host_step,
        )
        if timer is None:
            step_acc.add_device(dev_out)
            return torch.isfinite(dev_out.loss.detach())
        with timer.span('loss_sync_and_stratum_bucketing'):
            step_acc.add_device(dev_out)
            return torch.isfinite(dev_out.loss.detach())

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
        materialize_metrics: bool = True,
        timer: PhaseTimer | None = None,
    ) -> StepResult:
        """Draw global-step noise once, accumulate gradients/metrics on-device, and check finiteness at step boundary.

        When `materialize_metrics=False`, per-step CPU metric finalization is skipped (caller reads `acc.finalize()`
        at epoch end) and unmaterialized float fields on the returned `StepResult` are `NaN`.
        """
        mb = int(micro_batch)
        if mb < 1:
            raise ValueError(f'micro_batch must be >= 1, got {micro_batch}')
        step_n, seq_len = int(step_batch.input_ids.shape[0]), int(step_batch.input_ids.shape[1])
        if timer is None:
            draw = self._draw_step_noise(step_n, seq_len, generator=generator, fixed_t=fixed_t)
        else:
            with timer.span('noise_and_mask_prep'):
                draw = self._draw_step_noise(step_n, seq_len, generator=generator, fixed_t=fixed_t)
        step_acc = LossAccumulator()
        step_rows = float(max(step_n, 1))
        non_blocking = self.device.type == 'cuda' and step_batch.is_pinned
        step_finite_t: torch.Tensor | None = None

        for micro_start in range(0, step_n, mb):
            micro_end = min(micro_start + mb, step_n)
            chunk_finite = self._run_step_microbatch(
                model, step_batch, draw, micro_start, micro_end,
                step_rows=step_rows, non_blocking=non_blocking,
                backward=backward, track_strata=track_strata, step_acc=step_acc, timer=timer,
            )
            step_finite_t = chunk_finite if step_finite_t is None else (step_finite_t & chunk_finite)

        if timer is None:
            is_finite = step_finite_t is None or bool(step_finite_t.item())
            if is_finite and acc is not None:
                acc.add_accumulator(step_acc)
        else:
            with timer.span('loss_sync_and_stratum_bucketing'):
                is_finite = step_finite_t is None or bool(step_finite_t.item())
                if is_finite and acc is not None:
                    acc.add_accumulator(step_acc)
        if not is_finite:
            model.zero_grad(set_to_none=True)
            return _nan_step_result()

        if not materialize_metrics:
            return StepResult(
                finite=True,
                loss=float('nan'),
                unweighted_ce=float('nan'),
                value_ce=float('nan'),
                pad_ce=float('nan'),
                masked_count=0,
                eligible_count=0,
                metrics={},
            )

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

    def prepare_val_cache(
        self,
        val_x: np.ndarray,
        val_w: np.ndarray,
        *,
        strata_t: Sequence[float] = edata.VAL_STRATA_T,
        base_seed: int = 20261130,
        shuffle_slots: bool = True,
        shuffle_moves: bool | None = None,
    ) -> _CachedValDataset:
        """Build or retrieve the static deterministic validation cache keyed by content fingerprint (`#624`)."""
        eff_shuffle_moves = shuffle_slots if shuffle_moves is None else bool(shuffle_moves)
        key = (
            _array_fingerprint(val_x),
            _array_fingerprint(val_w),
            tuple(float(t) for t in strata_t),
            int(base_seed),
            bool(shuffle_slots),
            bool(eff_shuffle_moves),
        )
        cached = self._val_cache.get(key)
        if cached is not None:
            self._val_cache.move_to_end(key)
            return cached
        use_pin = self.device.type == 'cuda' and torch.cuda.is_available()
        built = _build_cached_val_dataset(
            self.batcher,
            val_x,
            val_w,
            strata_t=strata_t,
            base_seed=base_seed,
            shuffle_slots=bool(shuffle_slots),
            shuffle_moves=bool(eff_shuffle_moves),
            use_pin=use_pin,
        )
        self._val_cache[key] = built
        while len(self._val_cache) > _VAL_CACHE_MAX_ENTRIES:
            self._val_cache.popitem(last=False)
        return built

    def _transfer_cached_val_batch(
        self,
        cache: _CachedValDataset,
        stratum: _CachedValStratum,
        start: int,
        end: int,
        c0: int,
        c1: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = self.device
        nb = cache.pinned
        input_ids_dev = cache.input_ids[start:end].to(device=device, non_blocking=nb)
        masked_dev = stratum.masked_mask[start:end].to(device=device, non_blocking=nb)
        noised_ids = torch.where(masked_dev, torch.full_like(input_ids_dev, int(self.batcher.mask_id)), input_ids_dev)
        row_idx_dev = stratum.row_idx[c0:c1].to(device=device, non_blocking=nb).to(dtype=torch.long) - start
        col_idx_dev = stratum.col_idx[c0:c1].to(device=device, non_blocking=nb).to(dtype=torch.long)
        labels_m = stratum.labels_m[c0:c1].to(device=device, non_blocking=nb).to(dtype=torch.long)
        is_pad = stratum.is_pad_m[c0:c1].to(device=device, non_blocking=nb)
        return noised_ids, row_idx_dev, col_idx_dev, labels_m, is_pad

    def _forward_and_stats_cached_val_batch(
        self,
        model: torch.nn.Module,
        noised_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        row_idx_dev: torch.Tensor,
        col_idx_dev: torch.Tensor,
        labels_m: torch.Tensor,
        is_pad: torch.Tensor,
        token_w: torch.Tensor,
        denom: torch.Tensor,
        *,
        can_chunk: bool,
        acc_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = self.device
        if can_chunk:
            with _amp_context(device, self.use_amp_bf16):
                hidden = eckpt.backbone_hidden(model, noised_ids, attn_mask, unpadded=True)
            h_masked = hidden[row_idx_dev, col_idx_dev]
            _, token_ce = _chunked_lm_head_ce(
                model,
                h_masked,
                labels_m,
                token_w,
                denom,
                device=device,
                use_amp_bf16=self.use_amp_bf16,
                mask_id=self.batcher.mask_id,
                chunk_tokens=self.ce_chunk_tokens,
                backward_scale=None,
            )
        else:
            with _amp_context(device, self.use_amp_bf16):
                logits_masked = eckpt.sparse_slot_logits(
                    model, noised_ids, attn_mask, (row_idx_dev, col_idx_dev), unpadded=True,
                )
            token_ce = F.cross_entropy(eckpt.block_mask_logit(logits_masked.float(), self.batcher.mask_id), labels_m, reduction='none')

        weighted_nll = token_ce * token_w
        is_val = ~is_pad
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
        int_counts = torch.stack((
            is_val.sum(dtype=torch.int64),
            is_pad.sum(dtype=torch.int64),
        ))

        n_ft = len(edata.FIELD_TYPES)
        tok_ft = self._field_type_ids[col_idx_dev]
        valid = is_val & (tok_ft >= 0) & (tok_ft < n_ft)
        buckets = tok_ft.clamp(0, n_ft - 1)
        tbf_ce = torch.zeros(n_ft, device=device, dtype=acc_dtype)
        tbf_ce.scatter_add_(0, buckets, torch.where(valid, ce_acc, zero_acc))
        tbf_cnt = torch.zeros(n_ft, device=device, dtype=torch.int64)
        tbf_cnt.scatter_add_(0, buckets, valid.to(dtype=torch.int64))
        return float_sums, int_counts, tbf_ce, tbf_cnt

    def _eval_cached_val_batch(
        self,
        model: torch.nn.Module,
        cache: _CachedValDataset,
        stratum: _CachedValStratum,
        start: int,
        end: int,
        *,
        w_scalar: torch.Tensor,
        attn_cache: dict[int, torch.Tensor],
        can_chunk: bool,
        acc_dtype: torch.dtype,
        timer: PhaseTimer | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        c0 = int(stratum.row_offsets[start])
        c1 = int(stratum.row_offsets[end])
        n_masked = c1 - c0
        if n_masked == 0:
            return None
        device = self.device
        bsz = end - start
        attn_mask = attn_cache.get(bsz)
        if attn_mask is None:
            attn_mask = torch.ones((bsz, self.batcher.seq_len), device=device, dtype=torch.long)
            attn_cache[bsz] = attn_mask

        if timer is None:
            noised_ids, row_idx_dev, col_idx_dev, labels_m, is_pad = self._transfer_cached_val_batch(
                cache, stratum, start, end, c0, c1,
            )
        else:
            with timer.span('val_h2d_transfer'):
                noised_ids, row_idx_dev, col_idx_dev, labels_m, is_pad = self._transfer_cached_val_batch(
                    cache, stratum, start, end, c0, c1,
                )

        token_w = w_scalar.expand(n_masked)
        elig_b = max(1, int(cache.eligible_offsets[end] - cache.eligible_offsets[start]))
        denom = torch.tensor(float(elig_b), device=device, dtype=torch.float32)

        if timer is None:
            return self._forward_and_stats_cached_val_batch(
                model, noised_ids, attn_mask, row_idx_dev, col_idx_dev, labels_m, is_pad,
                token_w, denom, can_chunk=can_chunk, acc_dtype=acc_dtype,
            )
        with timer.span('val_model_fwd_and_ce'):
            return self._forward_and_stats_cached_val_batch(
                model, noised_ids, attn_mask, row_idx_dev, col_idx_dev, labels_m, is_pad,
                token_w, denom, can_chunk=can_chunk, acc_dtype=acc_dtype,
            )

    def _evaluate_val_cached(
        self,
        model: torch.nn.Module,
        cache: _CachedValDataset,
        *,
        batch_size: int,
        timer: PhaseTimer | None = None,
    ) -> tuple[dict[str, dict[str, Any]], LossAccumulator]:
        device = self.device
        n_rows = int(cache.input_ids.shape[0])
        n_strata = len(cache.strata)
        n_ft = len(edata.FIELD_TYPES)
        acc_dtype = _acc_float_dtype(device)
        can_chunk = _can_chunk_lm_head(model, self.ce_chunk_tokens)
        attn_cache: dict[int, torch.Tensor] = {}

        strata_floats = torch.zeros((n_strata, 6), device=device, dtype=acc_dtype)
        strata_vp_counts = torch.zeros((n_strata, 2), device=device, dtype=torch.int64)
        strata_tbf_ce = torch.zeros((n_strata, n_ft), device=device, dtype=acc_dtype)
        strata_tbf_cnt = torch.zeros((n_strata, n_ft), device=device, dtype=torch.int64)
        stratum_bands: list[int] = []
        stratum_elig = int(cache.eligible_offsets[n_rows]) if n_rows > 0 else 0
        stratum_masked_counts: list[int] = []

        for s_idx, stratum in enumerate(cache.strata):
            t_f32 = float(np.float32(stratum.t_val))
            stratum_bands.append(int(t_f32 >= 0.5) + int(t_f32 >= HIGH_T_THRESHOLD))
            stratum_masked_counts.append(int(stratum.row_offsets[n_rows]) if n_rows > 0 else 0)
            # Validation always scores the canonical 1/t ELBO bound (matching uncached evaluate_val).
            w_scalar = _row_loss_weights(
                torch.tensor([stratum.t_val], device=device, dtype=torch.float32), 'weighted_ce',
            )
            for batch_idx, start in enumerate(range(0, n_rows, int(batch_size))):
                end = min(start + int(batch_size), n_rows)
                res = self._eval_cached_val_batch(
                    model, cache, stratum, start, end,
                    w_scalar=w_scalar, attn_cache=attn_cache, can_chunk=can_chunk, acc_dtype=acc_dtype,
                    timer=timer,
                )
                if res is None:
                    continue
                f_sum, vp_cnt, tbf_ce, tbf_cnt = res
                strata_floats[s_idx].add_(f_sum)
                strata_vp_counts[s_idx].add_(vp_cnt)
                strata_tbf_ce[s_idx].add_(tbf_ce)
                strata_tbf_cnt[s_idx].add_(tbf_cnt)
                if device.type == 'mps' and (batch_idx & 7) == 7:
                    torch.mps.synchronize()

        # Single device-to-host sync across all strata, then float64 Python aggregation (exact on MPS/CUDA/CPU).
        floats_cpu = strata_floats.detach().cpu().tolist()
        vp_cpu = strata_vp_counts.detach().cpu().tolist()
        tbf_ce_cpu = strata_tbf_ce.detach().cpu().tolist()
        tbf_cnt_cpu = strata_tbf_cnt.detach().cpu().tolist()

        total_acc = LossAccumulator()
        per_stratum: dict[str, dict[str, Any]] = {}
        for s_idx, stratum in enumerate(cache.strata):
            f_row = floats_cpu[s_idx]
            val_m, pad_m = int(vp_cpu[s_idx][0]), int(vp_cpu[s_idx][1])
            band_name = _T_BAND_NAMES[stratum_bands[s_idx]]
            tbf_dict: dict[str, tuple[float, int]] = {}
            for ft_id, ft_name in enumerate(edata.FIELD_TYPES):
                cnt = int(tbf_cnt_cpu[s_idx][ft_id])
                if cnt > 0:
                    tbf_dict[f'{band_name}:{ft_name}'] = (float(tbf_ce_cpu[s_idx][ft_id]), cnt)
            s_acc = LossAccumulator()
            s_acc.add(
                EttinLossOutput(
                    loss=torch.zeros((), dtype=torch.float32),
                    weighted_nll_sum=float(f_row[0]),
                    eligible_count=stratum_elig,
                    masked_count=stratum_masked_counts[s_idx],
                    unweighted_ce_sum=float(f_row[1]),
                    value_ce_sum=float(f_row[2]),
                    value_masked_count=val_m,
                    value_weighted_nll_sum=float(f_row[3]),
                    pad_ce_sum=float(f_row[4]),
                    pad_masked_count=pad_m,
                    pad_weighted_nll_sum=float(f_row[5]),
                    t_band_field_sums=tbf_dict or None,
                )
            )
            per_stratum[f't_{stratum.t_val:.4f}'] = s_acc.finalize()
            total_acc.add_accumulator(s_acc)
        return per_stratum, total_acc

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
        use_cache: bool = True,
        timer: PhaseTimer | None = None,
    ) -> dict[str, Any]:
        """Deterministic 8-stratum fixed-`t` validation invariant to `batch_size`, with `(t_band, field)` CE."""
        was_training = model.training
        model.eval()
        eff_shuffle_moves = shuffle_slots if shuffle_moves is None else bool(shuffle_moves)
        if use_cache:
            if timer is None:
                cache = self.prepare_val_cache(
                    val_x,
                    val_w,
                    strata_t=strata_t,
                    base_seed=base_seed,
                    shuffle_slots=shuffle_slots,
                    shuffle_moves=eff_shuffle_moves,
                )
            else:
                with timer.span('val_cache_lookup'):
                    cache = self.prepare_val_cache(
                        val_x,
                        val_w,
                        strata_t=strata_t,
                        base_seed=base_seed,
                        shuffle_slots=shuffle_slots,
                        shuffle_moves=eff_shuffle_moves,
                    )
            per_stratum, total_acc = self._evaluate_val_cached(
                model, cache, batch_size=int(batch_size), timer=timer,
            )
        else:
            total_acc = LossAccumulator()
            per_stratum = {}
            n_rows = len(val_x)
            use_pin = self.device.type == 'cuda' and torch.cuda.is_available()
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
                    batch, _, _ = self.batcher.assemble(eval_x[start:end], val_w[start:end], pin_memory=use_pin)
                    u_mask = edata.deterministic_stratum_u_mask(row_ids, s_idx, self.batcher.seq_len, base_seed=base_seed)
                    if use_pin:
                        u_mask = u_mask.pin_memory()
                    t_vec = torch.full((end - start,), float(t_val), device=self.device, dtype=torch.float32)
                    if timer is None:
                        batch_dev = batch.to(self.device, non_blocking=use_pin)
                        dev_out = _compute_mdlm_loss_device(
                            model,
                            batch_dev,
                            mask_id=self.batcher.mask_id,
                            t_values=t_vec,
                            u_mask=u_mask,
                            use_amp_bf16=self.use_amp_bf16,
                            field_type_ids=self._field_type_ids,
                            ce_chunk_tokens=self.ce_chunk_tokens,
                        )
                    else:
                        with timer.span('val_h2d_transfer'):
                            batch_dev = batch.to(self.device, non_blocking=use_pin)
                        with timer.span('val_model_fwd_and_ce'):
                            dev_out = _compute_mdlm_loss_device(
                                model,
                                batch_dev,
                                mask_id=self.batcher.mask_id,
                                t_values=t_vec,
                                u_mask=u_mask,
                                use_amp_bf16=self.use_amp_bf16,
                                field_type_ids=self._field_type_ids,
                                ce_chunk_tokens=self.ce_chunk_tokens,
                            )
                    s_acc.add_device(dev_out)
                # Finalize each stratum into Python float64 first, then merge into total_acc (0 extra syncs,
                # eliminates cross-stratum float32 drift on Apple MPS).
                per_stratum[f't_{t_val:.4f}'] = s_acc.finalize()
                total_acc.add_accumulator(s_acc)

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
                logits = eckpt.sparse_slot_logits(model, x, attn, slot_positions, unpadded=True)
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
