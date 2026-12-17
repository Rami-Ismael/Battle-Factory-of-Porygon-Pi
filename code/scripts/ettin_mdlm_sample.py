"""Fixed-width `n/a` ask-only CFG confidence-order sampler, `[PAD]` commit-rank diagnostics,
and per-epoch unconstrained `rule_shares` logger for Ettin MDLM (#502, #503).

Sampling invariants (`code/docs/ettin-encoder-diffusion.md`):
  - `right_shift = False`, `start_token = False`, `block_length = None`, `temperature = 1.0`,
    `steps = 324` (`1` token per pass across all `324` maskable value slots), confidence-order
    fill, monotonic carry-over.
  - Ask-only Classifier-Free Guidance (`guidance = 2.0`) between
    `Target win rate vs top meta teams: <ask:.2f>.` and `Target win rate vs top meta teams: n/a.`
    — exact 644-token alignment and identical slot indices `0..643` (zero `-2` shift).
  - `[MASK]` token is forbidden (`-inf`) **after** CFG subtraction so `(-inf) - (-inf)` never
    produces `NaN`, enforcing MDLM SUBS constraint #1.
  - Sparse slot-only head projection (`model.decoder(model.head(h[:, slots]))`) avoids allocating
    full `[2B, 644, 50368]` logits.
  - Logs `[PAD]` commit rank vs. slot offset, mid-slot `[PAD]` rate (`[content][PAD][content]`),
    generated species/move name lengths vs. training data, and all 17 `inplace_prompt_grid.RULES`.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pydantic import BaseModel, ConfigDict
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

import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_data as edata
import inplace_prompt_grid as ipg
import masked_diffusion_memory_bench as memory_bench
import masked_diffusion_text as diffusion_text
from phase_timer import PhaseTimer
import team_codec

DEFAULT_LEGALITY_TEAMS = 64
DEFAULT_LEGALITY_ASK = 0.53
DEFAULT_GUIDANCE = 2.0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_STEPS = 324
DEFAULT_LEGALITY_SEED = 12345
LAYOUT_AGNOSTIC_DECODING_ORDERS: tuple[str, ...] = (
    'confidence',
    'margin',
    'entropy',
    'cond_margin',
    'cond_entropy',
    'tempered_confidence_t1',
    'random_perm',
    'left_to_right',
)
FIELD_STRUCTURED_DECODING_ORDERS: tuple[str, ...] = (
    'species_first',
    'species_then_confidence',
    'species_then_margin',
)
DECODING_ORDERS: tuple[str, ...] = (
    'confidence',
    'random',
    'margin',
    'entropy',
    'cond_margin',
    'cond_entropy',
    'tempered_confidence_t1',
    'random_perm',
    'left_to_right',
    'species_first',
    'species_then_confidence',
    'species_then_margin',
)
SPECIES_FIRST_FIELD_ORDER: tuple[str, ...] = ('species', 'ability', 'item', 'moves', 'nature', 'statPoints')
_FIXED_SCHEDULE_ORDERS = frozenset({'random', 'random_perm', 'left_to_right', 'species_first'})
_COND_BRANCH_ORDERS = frozenset({'cond_margin', 'cond_entropy'})
_SPECIES_STAGE_ORDERS = frozenset({'species_then_confidence', 'species_then_margin'})
_POS_SAMPLE_TAG = 0x7F00_0001
_STAGE1_SCORE_OFFSET = 1e6
DEFAULT_GUIDED_DECODING_ORDER = 'confidence'
DEFAULT_UNGUIDED_DECODING_ORDER = 'random'


def validate_decoding_order(decoding_order: str) -> str:
    """Validate and return a decoding order from `DECODING_ORDERS`."""
    if decoding_order not in DECODING_ORDERS:
        raise ValueError(f'decoding_order must be one of {DECODING_ORDERS}, got {decoding_order!r}')
    return decoding_order


def local_indices_for_positions(
    slot_indices: Sequence[int] | np.ndarray | torch.Tensor,
    positions: Sequence[int],
) -> list[int]:
    """Map sequence token positions to their local indices `0..len(slot_indices)-1`."""
    slot_list = (
        slot_indices.tolist()
        if isinstance(slot_indices, (torch.Tensor, np.ndarray))
        else [int(p) for p in slot_indices]
    )
    pos_to_local = {int(pos): idx for idx, pos in enumerate(slot_list)}
    out: list[int] = []
    for pos in positions:
        p = int(pos)
        if p not in pos_to_local:
            raise ValueError(f'Position {p} is not present in slot_indices')
        out.append(pos_to_local[p])
    return out


def species_first_local_order(
    batcher: edata.EttinFastBatcher,
    slot_indices: Sequence[int] | np.ndarray | torch.Tensor | None = None,
) -> list[int]:
    """Build the fixed field-structured order (`species -> ability -> item -> moves -> nature -> statPoints`)."""
    eff_slots = batcher.slot_indices if slot_indices is None else slot_indices
    ordered_pos: list[int] = []
    for field in SPECIES_FIRST_FIELD_ORDER:
        ordered_pos.extend(batcher.slot_positions(field=field))
    return local_indices_for_positions(eff_slots, ordered_pos)


def species_local_indices(
    batcher: edata.EttinFastBatcher,
    slot_indices: Sequence[int] | np.ndarray | torch.Tensor | None = None,
) -> list[int]:
    """Return local slot indices covering all six species spans via `batcher.slot_positions(field='species')`."""
    eff_slots = batcher.slot_indices if slot_indices is None else slot_indices
    return local_indices_for_positions(eff_slots, batcher.slot_positions(field='species'))


def score_positions_from_probs(
    probs: torch.Tensor,
    *,
    rule: str,
    drawn_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score masked positions `[B, S, V]` under a BPE decoding-order rule (higher score commits first).

    Uncertainty-based orders cite Kim et al. (ICML 2025, `arXiv:2502.06768`) and Dream 7B
    (`DreamLM/Dream`) for top-2 probability margin (`margin`, `cond_margin`, `species_then_margin`)
    and negative Shannon entropy (`entropy`, `cond_entropy`), alongside Pynadath & Zhang (2026,
    `patrickpynadath1/sddc`, `core/samplers/policies.py` & `entropy_bounded.py`) for lowest-entropy
    position selection. `tempered_confidence_t1` uses `max_v p_i(v)` (Olausson et al., COLM 2026).
    """
    if rule in ('confidence', 'species_then_confidence'):
        if drawn_tokens is None:
            return probs.max(dim=-1).values
        return probs.gather(-1, drawn_tokens.unsqueeze(-1)).squeeze(-1)
    if rule in ('margin', 'cond_margin', 'species_then_margin'):
        v1, idx1 = probs.max(dim=-1)
        v2 = probs.scatter(-1, idx1.unsqueeze(-1), -1.0).max(dim=-1).values
        return v1 - v2
    if rule in ('entropy', 'cond_entropy'):
        return (probs * probs.clamp_min(1e-30).log()).sum(dim=-1)
    if rule == 'tempered_confidence_t1':
        return probs.max(dim=-1).values
    raise ValueError(f'Unsupported adaptive scoring rule {rule!r}')


def order_seed_for_row(row_seed: int) -> int:
    """Deterministic 63-bit seed keyed solely by `(row_seed, 'order')` for batch-invariant random permutations."""
    digest = hashlib.blake2b(f'{int(row_seed)}:order'.encode(), digest_size=8).digest()
    return int.from_bytes(digest, 'little') & 0x7FFF_FFFF_FFFF_FFFF


def _deterministic_order_permutations(
    num_slots: int,
    batch_size: int,
    *,
    row_seeds: Sequence[int] | None,
    generator: torch.Generator | None,
    device: torch.device,
) -> torch.Tensor:
    """Build per-row permutations over `0..num_slots-1` keyed solely by `(row_seed, 'order')`."""
    if row_seeds is not None:
        perms = torch.empty((batch_size, num_slots), dtype=torch.long)
        if len(row_seeds) != batch_size:
            raise ValueError(f'row_seeds length ({len(row_seeds)}) != batch size ({batch_size})')
        for idx, rseed in enumerate(row_seeds):
            row_gen = torch.Generator().manual_seed(order_seed_for_row(int(rseed)))
            perms[idx] = torch.randperm(num_slots, generator=row_gen)
        return perms.to(device=device)
    if batch_size == 0:
        return torch.empty((0, num_slots), dtype=torch.long, device=device)
    gen_device = getattr(generator, 'device', None) or torch.device('cpu')
    perms = torch.stack(
        [torch.randperm(num_slots, generator=generator, device=gen_device) for _ in range(batch_size)],
        dim=0,
    )
    return perms.to(device=device)


CONFIDENCE_SOURCES = frozenset({'guided', 'cond', 'uncond', 'random'})


def _resolve_decoding_mode(decoding_order: str, confidence_source: str) -> tuple[bool, str]:
    """Validate `(decoding_order, confidence_source)` and return `(uses_fixed_schedule, effective_order)`."""
    validate_decoding_order(decoding_order)
    if confidence_source not in CONFIDENCE_SOURCES:
        raise ValueError(f'confidence_source must be one of {sorted(CONFIDENCE_SOURCES)}, got {confidence_source!r}')
    if confidence_source == 'random':
        if decoding_order not in ('confidence', 'random', 'random_perm'):
            raise ValueError(
                f'cannot combine decoding_order={decoding_order!r} with confidence_source="random"'
            )
        return True, ('random_perm' if decoding_order == 'random_perm' else 'random')
    if decoding_order in _FIXED_SCHEDULE_ORDERS:
        if confidence_source in ('cond', 'uncond'):
            raise ValueError(
                f'cannot combine decoding_order={decoding_order!r} with confidence_source={confidence_source!r}'
            )
        return True, decoding_order
    if decoding_order in _COND_BRANCH_ORDERS and confidence_source != 'guided':
        raise ValueError(
            f'cannot combine decoding_order={decoding_order!r} with confidence_source={confidence_source!r}'
        )
    return False, decoding_order


def _validate_fixed_order(fixed_order: Sequence[int] | torch.Tensor | None, num_slots: int, device: torch.device) -> torch.Tensor:
    if fixed_order is None:
        raise ValueError('decoding_order="species_first" requires fixed_order (e.g. species_first_local_order(batcher))')
    order_t = torch.as_tensor(fixed_order, dtype=torch.long, device='cpu').reshape(-1)
    if int(order_t.numel()) != num_slots or sorted(order_t.tolist()) != list(range(num_slots)):
        raise ValueError(f'fixed_order must be a permutation of 0..{num_slots - 1}, got length {int(order_t.numel())}')
    return order_t.to(device=device)


def _build_stage1_mask(
    stage1_local_indices: Sequence[int] | torch.Tensor | None,
    num_slots: int,
    decoding_order: str,
    device: torch.device,
) -> torch.Tensor | None:
    if decoding_order not in _SPECIES_STAGE_ORDERS:
        return None
    if stage1_local_indices is None:
        raise ValueError(
            f'decoding_order={decoding_order!r} requires stage1_local_indices (e.g. species_local_indices(batcher))'
        )
    idx_list = (
        stage1_local_indices.tolist()
        if isinstance(stage1_local_indices, torch.Tensor)
        else [int(i) for i in stage1_local_indices]
    )
    if not idx_list or any(not (0 <= int(i) < num_slots) for i in idx_list):
        raise ValueError(f'stage1_local_indices must be non-empty indices in 0..{num_slots - 1}')
    mask = torch.zeros(num_slots, dtype=torch.bool, device=device)
    mask[torch.tensor(idx_list, dtype=torch.long, device=device)] = True
    return mask


class SampleResult(BaseModel):
    """Output of confidence-order sampling with per-slot commit-order diagnostics."""

    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

    ids: torch.Tensor             # [B, L] int64 filled token IDs
    slot_indices: torch.Tensor    # [S] int64 slot token positions
    commit_rank: torch.Tensor     # [B, S] int64 commit order rank 0..S-1
    commit_step: torch.Tensor     # [B, S] int64 pass index 0..steps-1
    steps_run: int
    step_stats: tuple[dict[str, float | int | None], ...] = ()


def apply_cfg_and_forbid_mask(
    logits_cond: torch.Tensor,
    logits_uncond: torch.Tensor | None,
    *,
    guidance: float,
    mask_id: int,
) -> torch.Tensor:
    """Compute float32 log-softmax CFG and forbid `mask_id` strictly AFTER CFG subtraction."""
    log_p_cond = F.log_softmax(logits_cond.float(), dim=-1)
    if logits_uncond is not None and guidance != 1.0:
        log_p_uncond = F.log_softmax(logits_uncond.float(), dim=-1)
        # In-place on freshly allocated log_p_cond avoids a third [B, S, V] float32 buffer.
        guided = log_p_cond.sub_(log_p_uncond).mul_(float(guidance)).add_(log_p_uncond)
    else:
        guided = log_p_cond
    guided[..., mask_id] = -math.inf
    return guided


def _forbid_mask_raw_scores(logits_cond: torch.Tensor, *, mask_id: int) -> torch.Tensor:
    """Return a fresh float32 logit tensor with `mask_id = -inf` (skips redundant `log_softmax` when unguided)."""
    scores = logits_cond.clone() if logits_cond.dtype == torch.float32 else logits_cond.float()
    scores[..., mask_id] = -math.inf
    return scores


def _autocast_ctx(device: torch.device, use_amp_bf16: bool):
    if use_amp_bf16 and device.type in ('cuda', 'mps'):
        return torch.amp.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _select_hidden_positions(tensor: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    if positions.ndim == 1:
        return tensor.index_select(1, positions)
    batch_idx = torch.arange(tensor.shape[0], device=tensor.device).unsqueeze(1)
    return tensor[batch_idx, positions]


def _finalize_branch_scores(
    logits_cond: torch.Tensor,
    logits_uncond: torch.Tensor | None,
    *,
    guidance: float,
    mask_id: int,
    need_branches: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if not need_branches:
        if logits_uncond is not None and float(guidance) != 1.0:
            guided = apply_cfg_and_forbid_mask(logits_cond, logits_uncond, guidance=guidance, mask_id=mask_id)
        else:
            guided = _forbid_mask_raw_scores(logits_cond, mask_id=mask_id)
        return guided, None, None

    lp_cond_raw = F.log_softmax(logits_cond.float(), dim=-1)
    if logits_uncond is not None:
        lp_uncond_raw = F.log_softmax(logits_uncond.float(), dim=-1)
        if float(guidance) != 1.0:
            guided = lp_uncond_raw + float(guidance) * (lp_cond_raw - lp_uncond_raw)
        else:
            guided = lp_cond_raw.clone()
        lp_uncond_nomask = lp_uncond_raw.clone()
        lp_uncond_nomask[..., mask_id] = -math.inf
        lp_uncond_nomask = F.log_softmax(lp_uncond_nomask, dim=-1)
    else:
        guided = lp_cond_raw.clone()
        lp_uncond_nomask = None

    guided[..., mask_id] = -math.inf
    lp_cond_nomask = lp_cond_raw
    lp_cond_nomask[..., mask_id] = -math.inf
    lp_cond_nomask = F.log_softmax(lp_cond_nomask, dim=-1)
    return guided, lp_cond_nomask, lp_uncond_nomask


def _step_branch_log_probs(
    model: torch.nn.Module,
    x_cond: torch.Tensor,
    x_uncond: torch.Tensor | None,
    positions: torch.Tensor,
    *,
    guidance: float,
    mask_id: int,
    use_amp_bf16: bool,
    need_branches: bool = False,
    attn_mask: torch.Tensor | None = None,
    timer: PhaseTimer | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute guided scores (or raw no-mask logits when unguided) and optional normalized branch log-probs."""
    device = x_cond.device
    batch_size, seq_len = x_cond.shape
    if x_uncond is not None:
        inp = torch.cat([x_cond, x_uncond], dim=0)
        attn = (
            attn_mask
            if (attn_mask is not None and attn_mask.shape == (2 * batch_size, seq_len))
            else torch.ones((2 * batch_size, seq_len), dtype=torch.long, device=device)
        )
        pos_eff = positions if positions.ndim == 1 else torch.cat([positions, positions], dim=0)
    else:
        inp = x_cond
        attn = (
            attn_mask
            if (attn_mask is not None and attn_mask.shape == (batch_size, seq_len))
            else torch.ones((batch_size, seq_len), dtype=torch.long, device=device)
        )
        pos_eff = positions

    if timer is None:
        with _autocast_ctx(device, use_amp_bf16):
            all_logits = eckpt.sparse_slot_logits(model, inp, attn, pos_eff, unpadded=True)
        logits_cond = all_logits[:batch_size] if x_uncond is not None else all_logits
        logits_uncond = all_logits[batch_size:] if x_uncond is not None else None
        return _finalize_branch_scores(
            logits_cond, logits_uncond, guidance=guidance, mask_id=mask_id, need_branches=need_branches,
        )

    base = eckpt.unwrap_compiled_model(model)
    has_split_head = hasattr(base, 'model') and hasattr(base, 'head') and hasattr(base, 'decoder')
    with timer.span('decode_backbone_fwd'):
        with _autocast_ctx(device, use_amp_bf16):
            if has_split_head:
                hidden_or_logits = eckpt.backbone_hidden(base, inp, attn, unpadded=True)
            else:
                hidden_or_logits = base(input_ids=inp, attention_mask=attn).logits

    with timer.span('decode_lm_head_and_cfg'):
        with _autocast_ctx(device, use_amp_bf16):
            selected = _select_hidden_positions(hidden_or_logits, pos_eff)
            all_logits = base.decoder(base.head(selected)) if has_split_head else selected
        logits_cond = all_logits[:batch_size] if x_uncond is not None else all_logits
        logits_uncond = all_logits[batch_size:] if x_uncond is not None else None
        return _finalize_branch_scores(
            logits_cond, logits_uncond, guidance=guidance, mask_id=mask_id, need_branches=need_branches,
        )


def _step_guided_logits(
    model: torch.nn.Module,
    x_cond: torch.Tensor,
    x_uncond: torch.Tensor | None,
    positions: torch.Tensor,
    *,
    guidance: float,
    mask_id: int,
    use_amp_bf16: bool,
) -> torch.Tensor:
    guided, _, _ = _step_branch_log_probs(
        model, x_cond, x_uncond, positions,
        guidance=guidance, mask_id=mask_id, use_amp_bf16=use_amp_bf16, need_branches=False,
    )
    return guided


_MAX_UNIFORM_U = float((1 << 23) - 1) / float(1 << 23)


def _stateless_uniform_for_slots(
    row_seeds_t: torch.Tensor,
    step_idx: int,
    slot_ids: torch.Tensor,
) -> torch.Tensor:
    """Vectorized batch-size-invariant uniform floats in `[0, 1 - 2^-23]` keyed by `(row_seed, step, slot)` (`#624`).

    Uses 31-bit odd multipliers so signed int64 products stay strictly below `2^63 - 1` (zero overflow across
    CPU, CUDA, and Apple MPS) and produces identical draws regardless of batch chunking or dense/sparse indexing.
    """
    m32 = 0xFFFFFFFF
    s_lo = row_seeds_t & m32
    s_hi = (row_seeds_t >> 32) & m32
    x = (
        ((s_lo + 1) * 0x27D4EB2D)
        ^ ((s_hi + 0x165667B1) * 0x1B873593)
        ^ ((int(step_idx) + 1) * 0x517CC1B7)
        ^ ((slot_ids + 1) * 0x45D9F3B)
    ) & m32
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & m32
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & m32
    x = ((x ^ (x >> 16)) * 0x27D4EB2D) & m32
    x = (x ^ (x >> 15)) & m32
    return (x >> 9).to(torch.float32) * (1.0 / float(1 << 23))


def _sample_from_probs(probs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Vectorized inverse-CDF categorical draw from `probs` (`[B, S, V]`) using `u` (`[B, S]` in `[0, 1 - 2^-23]`)."""
    cdf = probs.cumsum(dim=-1)
    thresh = (u * cdf[..., -1]).unsqueeze(-1)
    return torch.searchsorted(cdf, thresh, right=True).squeeze(-1).clamp_(max=probs.shape[-1] - 1)


def _draw_tokens_and_conf(
    scores: torch.Tensor,
    *,
    temperature: float,
    row_seeds_t: torch.Tensor | None,
    slot_ids: torch.Tensor,
    generator: torch.Generator | None,
    step_idx: int,
    need_guided_conf: bool,
    need_drawn_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Sample categorical tokens without a per-row loop and reuse a single `softmax` for confidence (`#624`)."""
    temp = float(temperature)
    if temp == 0.0:
        x0 = scores.argmax(dim=-1)
        conf = None
        if need_guided_conf:
            log_z = torch.logsumexp(scores, dim=-1)
            conf = torch.exp(scores.gather(-1, x0.unsqueeze(-1)).squeeze(-1) - log_z)
        return x0, conf, None

    if row_seeds_t is not None:
        u = _stateless_uniform_for_slots(row_seeds_t, step_idx, slot_ids)
    else:
        u = torch.rand(scores.shape[:-1], generator=generator, device=scores.device, dtype=torch.float32) * _MAX_UNIFORM_U

    if temp == 1.0:
        probs = torch.softmax(scores, dim=-1)
        x0 = _sample_from_probs(probs, u)
        conf = probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1) if need_guided_conf else None
        return x0, conf, (probs if need_drawn_probs else None)

    sample_probs = torch.softmax(scores / temp, dim=-1)
    x0 = _sample_from_probs(sample_probs, u)
    conf = None
    if need_guided_conf:
        log_z = torch.logsumexp(scores, dim=-1)
        conf = torch.exp(scores.gather(-1, x0.unsqueeze(-1)).squeeze(-1) - log_z)
    return x0, conf, None


def _sample_categorical_per_row(
    logits: torch.Tensor,
    temperature: float,
    row_seeds: Sequence[int],
    step_idx: int,
    slot_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized batch-size-invariant categorical sampler keyed by `(row_seed, step_idx, slot_id)` (`#624`)."""
    if len(row_seeds) != logits.shape[0]:
        raise ValueError(f'row_seeds length ({len(row_seeds)}) != batch size ({logits.shape[0]})')
    row_seeds_t = torch.tensor([int(s) for s in row_seeds], dtype=torch.int64, device=logits.device).unsqueeze(1)
    eff_slots = (
        torch.arange(logits.shape[1], dtype=torch.int64, device=logits.device).unsqueeze(0)
        if slot_ids is None
        else slot_ids.to(device=logits.device, dtype=torch.int64)
    )
    x0, _, _ = _draw_tokens_and_conf(
        logits,
        temperature=float(temperature),
        row_seeds_t=row_seeds_t,
        slot_ids=eff_slots,
        generator=None,
        step_idx=step_idx,
        need_guided_conf=False,
    )
    return x0


def _compute_step_telemetry(
    step_idx: int,
    rem_mean: float,
    drawn_conf_picked: torch.Tensor,
    valid_pick: torch.Tensor,
    chosen_local: torch.Tensor,
    picked_tok: torch.Tensor,
    lp_cond: torch.Tensor | None,
    lp_uncond: torch.Tensor | None,
    still_masked_local: torch.Tensor,
) -> dict[str, float | int | None]:
    """Compute lightweight per-pass confidence and cond-vs-uncond branch divergence statistics."""
    valid_f = valid_pick.float()
    denom = float(valid_f.sum().item())
    mean_drawn = float((drawn_conf_picked * valid_f).sum().item() / denom) if denom > 0 else None
    mean_cond: float | None = None
    mean_uncond: float | None = None
    mean_agree: float | None = None
    mean_kl: float | None = None
    if lp_cond is not None and denom > 0:
        row_arange = torch.arange(lp_cond.shape[0], device=lp_cond.device).unsqueeze(1)
        cond_at_chosen = lp_cond[row_arange, chosen_local]
        p_c_picked = torch.exp(cond_at_chosen.gather(-1, picked_tok.unsqueeze(-1)).squeeze(-1))
        mean_cond = float((p_c_picked * valid_f).sum().item() / denom)
        if lp_uncond is not None:
            uncond_at_chosen = lp_uncond[row_arange, chosen_local]
            p_u_picked = torch.exp(uncond_at_chosen.gather(-1, picked_tok.unsqueeze(-1)).squeeze(-1))
            mean_uncond = float((p_u_picked * valid_f).sum().item() / denom)
            mask_f = still_masked_local.float()
            mask_cnt = float(mask_f.sum().item())
            if mask_cnt > 0:
                agree = (lp_cond.argmax(-1) == lp_uncond.argmax(-1)).float()
                mean_agree = float((agree * mask_f).sum().item() / mask_cnt)
                p_c_all = torch.exp(lp_cond)
                diff_lp = torch.where(p_c_all > 0, lp_cond - lp_uncond, torch.zeros_like(lp_cond))
                kl_pos = (p_c_all * diff_lp).sum(dim=-1).clamp_min(0.0)
                mean_kl = float((kl_pos * mask_f).sum().item() / mask_cnt)
    return {
        'step': int(step_idx),
        'rem_mean': round(float(rem_mean), 3),
        'mean_drawn_conf': None if mean_drawn is None else round(mean_drawn, 6),
        'mean_cond_conf': None if mean_cond is None else round(mean_cond, 6),
        'mean_uncond_conf': None if mean_uncond is None else round(mean_uncond, 6),
        'mean_top1_agree': None if mean_agree is None else round(mean_agree, 6),
        'mean_kl_cond_uncond': None if mean_kl is None else round(mean_kl, 6),
    }


def _resolve_uncond_canvas(
    canvas_cond: torch.Tensor,
    canvas_uncond: torch.Tensor | None,
    *,
    guidance: float,
    confidence_source: str,
) -> torch.Tensor | None:
    need_uncond = (canvas_uncond is not None and float(guidance) != 1.0) or confidence_source == 'uncond'
    if not need_uncond:
        return None
    if canvas_uncond is None:
        raise ValueError('confidence_source="uncond" requires canvas_uncond')
    if canvas_uncond.shape != canvas_cond.shape:
        raise ValueError(
            f'fixed-width CFG requires identical shapes, got {tuple(canvas_cond.shape)} vs '
            f'{tuple(canvas_uncond.shape)}'
        )
    return canvas_uncond.clone().to(device=canvas_cond.device, dtype=torch.long)


def _remove_chosen_from_masked_local(
    masked_local: torch.Tensor,
    chosen_eval: torch.Tensor,
) -> torch.Tensor | None:
    """Drop `chosen_eval` (`[B, k_top]`) from ascending `masked_local` (`[B, rem]`) with zero syncs or `nonzero`."""
    batch_size, rem_val = int(masked_local.shape[0]), int(masked_local.shape[1])
    k_top = int(chosen_eval.shape[1])
    next_rem = rem_val - k_top
    if next_rem <= 0:
        return None
    device = masked_local.device
    if k_top == 1:
        idx = torch.arange(next_rem, dtype=torch.long, device=device).unsqueeze(0)
        keep_idx = idx + (idx >= chosen_eval).to(dtype=torch.long)
        return masked_local.gather(1, keep_idx)
    keep_mask = torch.ones((batch_size, rem_val), dtype=torch.bool, device=device)
    keep_mask.scatter_(1, chosen_eval, False)
    keep_idx = (~keep_mask).to(dtype=torch.uint8).argsort(dim=1, stable=True)[:, :next_rem]
    return masked_local.gather(1, keep_idx)


def _sample_random_step(
    model: torch.nn.Module,
    x_cond: torch.Tensor,
    x_uncond: torch.Tensor | None,
    slot_idx: torch.Tensor,
    still_masked: torch.Tensor,
    rem_per_row: torch.Tensor,
    rand_order: torch.Tensor,
    *,
    k_eff: int,
    step_idx: int,
    guidance: float,
    mask_id: int,
    temperature: float,
    row_seeds_t: torch.Tensor | None,
    generator: torch.Generator | None,
    use_amp_bf16: bool,
    collect_step_stats: bool,
    attn_mask: torch.Tensor | None,
    rand_cursor: int | None,
    timer: PhaseTimer | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float | int | None] | None]:
    device = x_cond.device
    batch_size, num_slots = still_masked.shape
    if rand_cursor is not None:
        chosen = rand_order[:, rand_cursor:rand_cursor + k_eff]
    else:
        order_is_masked = still_masked.gather(1, rand_order)
        priority = torch.arange(num_slots, 0, -1, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        rank_score = torch.where(order_is_masked, priority, torch.zeros_like(priority))
        chosen = rand_order.gather(1, rank_score.topk(k_eff, dim=1).indices)
    guided_sub, lp_c_sub, lp_u_sub = _step_branch_log_probs(
        model, x_cond, x_uncond, slot_idx[chosen],
        guidance=guidance, mask_id=mask_id, use_amp_bf16=use_amp_bf16,
        need_branches=collect_step_stats, attn_mask=attn_mask, timer=timer,
    )
    if timer is None:
        picked, _, probs_sub = _draw_tokens_and_conf(
            guided_sub,
            temperature=temperature,
            row_seeds_t=row_seeds_t,
            slot_ids=chosen,
            generator=generator,
            step_idx=step_idx,
            need_guided_conf=False,
            need_drawn_probs=collect_step_stats,
        )
    else:
        with timer.span('decode_vectorized_sampling'):
            picked, _, probs_sub = _draw_tokens_and_conf(
                guided_sub,
                temperature=temperature,
                row_seeds_t=row_seeds_t,
                slot_ids=chosen,
                generator=generator,
                step_idx=step_idx,
                need_guided_conf=False,
                need_drawn_probs=collect_step_stats,
            )
    pos_in_step = torch.arange(k_eff, dtype=torch.long, device=device).unsqueeze(0)
    valid_pick = (pos_in_step < rem_per_row.unsqueeze(1)) & still_masked.gather(1, chosen)
    telemetry = None
    if collect_step_stats:
        drawn_probs = probs_sub if probs_sub is not None else torch.softmax(guided_sub, dim=-1)
        drawn_conf = drawn_probs.gather(-1, picked.unsqueeze(-1)).squeeze(-1)
        local_idx = torch.arange(k_eff, device=device).unsqueeze(0).expand(batch_size, -1)
        telemetry = _compute_step_telemetry(
            step_idx, float(rem_per_row.float().mean().item()), drawn_conf, valid_pick,
            local_idx, picked, lp_c_sub, lp_u_sub, valid_pick,
        )
    return chosen, picked, valid_pick, telemetry


def _select_confidence_topk(
    x0: torch.Tensor,
    conf: torch.Tensor,
    still_masked_eval: torch.Tensor | None,
    still_masked: torch.Tensor,
    rem_per_row: torch.Tensor,
    eval_local: torch.Tensor | None,
    masked_local: torch.Tensor | None,
    *,
    k_eff: int,
    decoding_order: str = 'confidence',
    is_stage1: torch.Tensor | None = None,
    row_seeds_t: torch.Tensor | None = None,
    slot_ids_eval: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    step_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    device = x0.device
    batch_size = int(x0.shape[0])
    eff_conf = (
        torch.where(still_masked_eval, conf, torch.full_like(conf, -math.inf))
        if still_masked_eval is not None
        else conf
    )
    if is_stage1 is not None:
        eval_is_s1 = is_stage1[eval_local] if eval_local is not None else is_stage1.unsqueeze(0).expand(batch_size, -1)
        s1_masked = eval_is_s1 & still_masked_eval if still_masked_eval is not None else eval_is_s1
        has_s1 = s1_masked.any(dim=1, keepdim=True)
        eff_conf = torch.where(has_s1 & s1_masked, eff_conf + _STAGE1_SCORE_OFFSET, eff_conf)

    k_top = min(k_eff, int(eff_conf.shape[1]))
    if decoding_order == 'tempered_confidence_t1':
        weights = (
            torch.where(still_masked_eval, conf.clamp_min(1e-30), torch.zeros_like(conf))
            if still_masked_eval is not None
            else conf.clamp_min(1e-30)
        )
        if k_top == 1:
            pos_probs = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            if row_seeds_t is not None:
                pos_tag = torch.full((1, 1), _POS_SAMPLE_TAG, dtype=torch.int64, device=device)
                u_pos = _stateless_uniform_for_slots(row_seeds_t, step_idx, pos_tag).squeeze(1)
            else:
                u_pos = torch.rand((batch_size,), generator=generator, device=device, dtype=torch.float32) * _MAX_UNIFORM_U
            chosen_eval = _sample_from_probs(pos_probs, u_pos).unsqueeze(1)
        else:
            if row_seeds_t is not None and slot_ids_eval is not None:
                u_pos = _stateless_uniform_for_slots(row_seeds_t, step_idx, slot_ids_eval + _POS_SAMPLE_TAG)
            else:
                u_pos = torch.rand(eff_conf.shape, generator=generator, device=device, dtype=torch.float32) * _MAX_UNIFORM_U
            tiny = torch.finfo(torch.float32).tiny
            gumbel = -torch.log(-torch.log(u_pos.clamp_min(tiny)).clamp_min(tiny))
            log_w = torch.log(weights.clamp_min(1e-30))
            noisy = torch.where(still_masked_eval, log_w + gumbel, torch.full_like(log_w, -math.inf)) if still_masked_eval is not None else (log_w + gumbel)
            chosen_eval = noisy.topk(k_top, dim=1).indices
    else:
        chosen_eval = eff_conf.topk(k_top, dim=1).indices
    picked = x0.gather(1, chosen_eval)
    chosen = eval_local.gather(1, chosen_eval) if eval_local is not None else chosen_eval
    pos_in_step = torch.arange(k_top, dtype=torch.long, device=device).unsqueeze(0)
    valid_pick = (pos_in_step < rem_per_row.unsqueeze(1)) & still_masked.gather(1, chosen)
    next_masked_local = (
        _remove_chosen_from_masked_local(masked_local, chosen_eval) if masked_local is not None else None
    )
    return chosen_eval, chosen, picked, valid_pick, next_masked_local, eff_conf


def _compute_step_scores(
    guided: torch.Tensor,
    x0: torch.Tensor,
    guided_conf: torch.Tensor | None,
    probs_t1: torch.Tensor | None,
    lp_c: torch.Tensor | None,
    lp_u: torch.Tensor | None,
    *,
    decoding_order: str,
    confidence_source: str,
) -> torch.Tensor:
    if decoding_order in _COND_BRANCH_ORDERS:
        assert lp_c is not None
        return score_positions_from_probs(torch.exp(lp_c), rule=decoding_order)
    if decoding_order in ('margin', 'entropy', 'tempered_confidence_t1', 'species_then_margin'):
        score_probs = probs_t1 if probs_t1 is not None else torch.softmax(guided, dim=-1)
        return score_positions_from_probs(score_probs, rule=decoding_order)
    if confidence_source == 'guided':
        assert guided_conf is not None
        return guided_conf
    if confidence_source == 'cond':
        assert lp_c is not None
        return torch.exp(lp_c.gather(-1, x0.unsqueeze(-1)).squeeze(-1))
    assert lp_u is not None
    return torch.exp(lp_u.gather(-1, x0.unsqueeze(-1)).squeeze(-1))


def _build_fixed_schedule_order(
    effective_order: str,
    *,
    use_fixed_schedule: bool,
    all_local_ids: torch.Tensor,
    num_slots: int,
    batch_size: int,
    fixed_order_t: torch.Tensor | None,
    row_seeds: Sequence[int] | None,
    generator: torch.Generator | None,
    device: torch.device,
) -> torch.Tensor | None:
    if not use_fixed_schedule:
        return None
    if effective_order in ('random', 'random_perm'):
        return _deterministic_order_permutations(
            num_slots, batch_size, row_seeds=row_seeds, generator=generator, device=device,
        )
    if effective_order == 'left_to_right':
        return all_local_ids.expand(batch_size, -1)
    assert fixed_order_t is not None
    return fixed_order_t.unsqueeze(0).expand(batch_size, -1)


def _sample_confidence_step(
    model: torch.nn.Module,
    x_cond: torch.Tensor,
    x_uncond: torch.Tensor | None,
    slot_idx: torch.Tensor,
    all_local_ids: torch.Tensor,
    current: torch.Tensor,
    still_masked: torch.Tensor,
    rem_per_row: torch.Tensor,
    commit_rank: torch.Tensor,
    commit_step: torch.Tensor,
    committed_per_row: torch.Tensor,
    *,
    max_rem: int,
    masked_local: torch.Tensor | None,
    k_eff: int,
    step_idx: int,
    guidance: float,
    mask_id: int,
    temperature: float,
    row_seeds_t: torch.Tensor | None,
    generator: torch.Generator | None,
    use_amp_bf16: bool,
    decoding_order: str,
    confidence_source: str,
    is_stage1: torch.Tensor | None,
    sparse_masked_only: bool,
    collect_step_stats: bool,
    attn_mask: torch.Tensor | None,
    timer: PhaseTimer | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, float | int | None] | None]:
    device = x_cond.device
    batch_size = int(x_cond.shape[0])
    uses_cond_branch = decoding_order in _COND_BRANCH_ORDERS
    need_branches = collect_step_stats or confidence_source in ('cond', 'uncond') or uses_cond_branch

    if masked_local is not None:
        eval_local: torch.Tensor | None = masked_local
        eval_positions = slot_idx[masked_local]
        slot_ids_eval = masked_local
        still_masked_eval: torch.Tensor | None = None
    elif sparse_masked_only:
        eval_local = (~still_masked).to(dtype=torch.uint8).argsort(dim=1, stable=True)[:, :max_rem]
        eval_positions = slot_idx[eval_local]
        slot_ids_eval = eval_local
        still_masked_eval = torch.arange(max_rem, dtype=torch.long, device=device).unsqueeze(0) < rem_per_row.unsqueeze(1)
    else:
        eval_local = None
        eval_positions = slot_idx
        slot_ids_eval = all_local_ids
        still_masked_eval = still_masked

    guided, lp_c, lp_u = _step_branch_log_probs(
        model, x_cond, x_uncond, eval_positions,
        guidance=guidance, mask_id=mask_id, use_amp_bf16=use_amp_bf16,
        need_branches=need_branches, attn_mask=attn_mask, timer=timer,
    )
    need_guided_conf = (decoding_order in ('confidence', 'species_then_confidence')) and (confidence_source == 'guided')
    need_probs_for_score = decoding_order in ('margin', 'entropy', 'tempered_confidence_t1', 'species_then_margin')
    if timer is None:
        x0, guided_conf, probs_t1 = _draw_tokens_and_conf(
            guided,
            temperature=temperature,
            row_seeds_t=row_seeds_t,
            slot_ids=slot_ids_eval,
            generator=generator,
            step_idx=step_idx,
            need_guided_conf=need_guided_conf,
            need_drawn_probs=(need_probs_for_score or (collect_step_stats and not need_guided_conf)),
        )
    else:
        with timer.span('decode_vectorized_sampling'):
            x0, guided_conf, probs_t1 = _draw_tokens_and_conf(
                guided,
                temperature=temperature,
                row_seeds_t=row_seeds_t,
                slot_ids=slot_ids_eval,
                generator=generator,
                step_idx=step_idx,
                need_guided_conf=need_guided_conf,
                need_drawn_probs=(need_probs_for_score or (collect_step_stats and not need_guided_conf)),
            )
    conf = _compute_step_scores(
        guided, x0, guided_conf, probs_t1, lp_c, lp_u,
        decoding_order=decoding_order, confidence_source=confidence_source,
    )

    if timer is None:
        chosen_eval, chosen, picked, valid_pick, next_masked_local, eff_conf = _select_confidence_topk(
            x0, conf, still_masked_eval, still_masked, rem_per_row, eval_local, masked_local,
            k_eff=k_eff, decoding_order=decoding_order, is_stage1=is_stage1,
            row_seeds_t=row_seeds_t, slot_ids_eval=slot_ids_eval, generator=generator, step_idx=step_idx,
        )
        next_cur, next_sm, next_rem, next_comm = _commit_step_tokens(
            x_cond, x_uncond, slot_idx, current, still_masked, rem_per_row,
            commit_rank, commit_step, committed_per_row, chosen, picked, valid_pick,
            step_idx=step_idx,
        )
    else:
        with timer.span('decode_topk_scatter'):
            chosen_eval, chosen, picked, valid_pick, next_masked_local, eff_conf = _select_confidence_topk(
                x0, conf, still_masked_eval, still_masked, rem_per_row, eval_local, masked_local,
                k_eff=k_eff, decoding_order=decoding_order, is_stage1=is_stage1,
                row_seeds_t=row_seeds_t, slot_ids_eval=slot_ids_eval, generator=generator, step_idx=step_idx,
            )
            next_cur, next_sm, next_rem, next_comm = _commit_step_tokens(
                x_cond, x_uncond, slot_idx, current, still_masked, rem_per_row,
                commit_rank, commit_step, committed_per_row, chosen, picked, valid_pick,
                step_idx=step_idx,
            )

    telemetry = None
    if collect_step_stats:
        if need_guided_conf and guided_conf is not None:
            drawn_conf = guided_conf.gather(1, chosen_eval)
        elif probs_t1 is not None:
            row_arange = torch.arange(batch_size, device=device).unsqueeze(1)
            drawn_conf = probs_t1[row_arange, chosen_eval].gather(-1, picked.unsqueeze(-1)).squeeze(-1)
        else:
            row_arange = torch.arange(batch_size, device=device).unsqueeze(1)
            drawn_conf = torch.softmax(guided[row_arange, chosen_eval], dim=-1).gather(-1, picked.unsqueeze(-1)).squeeze(-1)
        eff_mask_eval = (
            still_masked_eval
            if still_masked_eval is not None
            else torch.ones((batch_size, int(eff_conf.shape[1])), dtype=torch.bool, device=device)
        )
        telemetry = _compute_step_telemetry(
            step_idx, float(rem_per_row.float().mean().item()), drawn_conf, valid_pick,
            chosen_eval, picked, lp_c, lp_u, eff_mask_eval,
        )
    return next_cur, next_sm, next_rem, next_comm, next_masked_local, telemetry


def _commit_step_tokens(
    x_cond: torch.Tensor,
    x_uncond: torch.Tensor | None,
    slot_idx: torch.Tensor,
    current: torch.Tensor,
    still_masked: torch.Tensor,
    rem_per_row: torch.Tensor,
    commit_rank: torch.Tensor,
    commit_step: torch.Tensor,
    committed_per_row: torch.Tensor,
    chosen: torch.Tensor,
    picked: torch.Tensor,
    valid_pick: torch.Tensor,
    *,
    step_idx: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = x_cond.device
    batch_size = int(x_cond.shape[0])
    updated = current.scatter(1, chosen, torch.where(valid_pick, picked, current.gather(1, chosen)))
    x_cond[:, slot_idx] = updated
    if x_uncond is not None:
        x_uncond[:, slot_idx] = updated

    n_picked_step = int(chosen.shape[1])
    pos_in_step = torch.arange(n_picked_step, dtype=torch.long, device=device).unsqueeze(0)
    cand_ranks = committed_per_row.unsqueeze(1) + pos_in_step
    commit_rank.scatter_(1, chosen, torch.where(valid_pick, cand_ranks, commit_rank.gather(1, chosen)))
    step_fill = torch.full((batch_size, n_picked_step), step_idx, dtype=torch.long, device=device)
    commit_step.scatter_(1, chosen, torch.where(valid_pick, step_fill, commit_step.gather(1, chosen)))
    committed_step = valid_pick.sum(dim=1)
    next_committed = committed_per_row + committed_step
    next_still_masked = still_masked.scatter(1, chosen, still_masked.gather(1, chosen) & (~valid_pick))
    next_rem = rem_per_row - committed_step
    return updated, next_still_masked, next_rem, next_committed


def _build_step_plan(max_masked: int, steps: int, max_steps: int | None) -> list[int]:
    if max_steps is not None and int(max_steps) < 0:
        raise ValueError(f'max_steps must be >= 0, got {max_steps}')
    if max_masked == 0:
        return []
    n_steps = max(1, min(int(steps), max_masked))
    plan = memory_bench.schedule(max_masked, n_steps)
    return plan if max_steps is None else plan[:int(max_steps)]


def _init_masked_local(
    still_masked: torch.Tensor,
    all_local_ids: torch.Tensor,
    *,
    use_random: bool,
    sparse_masked_only: bool,
    is_uniform: bool,
    all_initially_masked: bool,
    max_masked: int,
) -> torch.Tensor | None:
    if use_random or not sparse_masked_only or not is_uniform:
        return None
    batch_size = int(still_masked.shape[0])
    if all_initially_masked:
        return all_local_ids.expand(batch_size, -1)
    return still_masked.nonzero(as_tuple=False)[:, 1].view(batch_size, max_masked)


@torch.no_grad()
def sample_ettin_mdlm(
    model: torch.nn.Module,
    canvas_cond: torch.Tensor,
    slot_indices: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    mask_id: int,
    canvas_uncond: torch.Tensor | None = None,
    guidance: float = DEFAULT_GUIDANCE,
    temperature: float = DEFAULT_TEMPERATURE,
    steps: int = DEFAULT_STEPS,
    max_steps: int | None = None,
    generator: torch.Generator | None = None,
    row_seeds: Sequence[int] | None = None,
    use_amp_bf16: bool = False,
    decoding_order: str = 'confidence',
    confidence_source: str = 'guided',
    fixed_order: Sequence[int] | torch.Tensor | None = None,
    stage1_local_indices: Sequence[int] | torch.Tensor | None = None,
    sparse_masked_only: bool = True,
    collect_step_stats: bool = False,
    timer: PhaseTimer | None = None,
) -> SampleResult:
    """Table-free MDLM sampler with fixed-width ask-only CFG, selectable decoding order, and commit tracking.

    Supports all layout-agnostic token orders (`confidence`, `margin`, `entropy`, `cond_margin`,
    `cond_entropy`, `tempered_confidence_t1`, `random_perm` / `random`, `left_to_right`) and
    field-structured orders (`species_first` via `fixed_order`, `species_then_confidence` and
    `species_then_margin` via `stage1_local_indices`). Uncertainty-based orders follow Kim et al.
    (ICML 2025, `arXiv:2502.06768`), Dream 7B (`DreamLM/Dream`), and Pynadath & Zhang (2026,
    `patrickpynadath1/sddc`). When `row_seeds` is supplied, every order is strictly batch-size-invariant.
    """
    use_fixed_schedule, effective_order = _resolve_decoding_mode(decoding_order, confidence_source)
    device = canvas_cond.device
    x_cond = canvas_cond.clone().to(dtype=torch.long)
    x_uncond = _resolve_uncond_canvas(
        canvas_cond, canvas_uncond, guidance=guidance, confidence_source=confidence_source
    )
    slot_idx = torch.as_tensor(slot_indices, dtype=torch.long, device=device)
    num_slots = int(slot_idx.numel())
    batch_size, seq_len = int(x_cond.shape[0]), int(x_cond.shape[1])
    if row_seeds is not None and len(row_seeds) != batch_size:
        raise ValueError(f'row_seeds length ({len(row_seeds)}) != batch size ({batch_size})')
    fixed_order_t = _validate_fixed_order(fixed_order, num_slots, device) if effective_order == 'species_first' else None
    is_stage1 = _build_stage1_mask(stage1_local_indices, num_slots, effective_order, device)
    commit_rank = torch.full((batch_size, num_slots), -1, dtype=torch.long, device=device)
    commit_step = torch.full((batch_size, num_slots), -1, dtype=torch.long, device=device)

    current = x_cond.index_select(1, slot_idx)
    still_masked = current == mask_id
    rem_per_row = still_masked.sum(dim=1)
    rem_cpu = rem_per_row.tolist() if batch_size > 0 and num_slots > 0 else []
    max_masked = max(rem_cpu, default=0)
    plan = _build_step_plan(max_masked, steps, max_steps)
    if not plan:
        return SampleResult(
            ids=x_cond, slot_indices=slot_idx, commit_rank=commit_rank, commit_step=commit_step, steps_run=0,
        )

    committed_per_row = torch.zeros(batch_size, dtype=torch.long, device=device)
    row_seeds_t = (
        torch.tensor([int(s) for s in row_seeds], dtype=torch.int64, device=device).unsqueeze(1)
        if row_seeds is not None
        else None
    )
    all_local_ids = torch.arange(num_slots, dtype=torch.long, device=device).unsqueeze(0)
    attn_mask = torch.ones(((2 * batch_size) if x_uncond is not None else batch_size, seq_len), dtype=torch.long, device=device)

    is_uniform = min(rem_cpu) == max_masked
    all_initially_masked = is_uniform and max_masked == num_slots
    masked_local = _init_masked_local(
        still_masked,
        all_local_ids,
        use_random=use_fixed_schedule,
        sparse_masked_only=sparse_masked_only,
        is_uniform=is_uniform,
        all_initially_masked=all_initially_masked,
        max_masked=max_masked,
    )

    steps_run = 0
    step_stats: list[dict[str, float | int | None]] = []
    rand_order = _build_fixed_schedule_order(
        effective_order,
        use_fixed_schedule=use_fixed_schedule,
        all_local_ids=all_local_ids,
        num_slots=num_slots,
        batch_size=batch_size,
        fixed_order_t=fixed_order_t,
        row_seeds=row_seeds,
        generator=generator,
        device=device,
    )
    rand_cursor: int | None = 0 if (use_fixed_schedule and all_initially_masked) else None

    for step_idx, k in enumerate(plan):
        max_rem = max(rem_cpu)
        if max_rem == 0:
            break
        steps_run += 1
        k_eff = min(int(k), max_rem)
        if rand_order is not None:
            chosen, picked, valid_pick, telemetry = _sample_random_step(
                model, x_cond, x_uncond, slot_idx, still_masked, rem_per_row, rand_order,
                k_eff=k_eff, step_idx=step_idx, guidance=guidance, mask_id=mask_id,
                temperature=temperature, row_seeds_t=row_seeds_t, generator=generator,
                use_amp_bf16=use_amp_bf16, collect_step_stats=collect_step_stats,
                attn_mask=attn_mask, rand_cursor=rand_cursor, timer=timer,
            )
            if rand_cursor is not None:
                rand_cursor += k_eff
            if timer is None:
                current, still_masked, rem_per_row, committed_per_row = _commit_step_tokens(
                    x_cond, x_uncond, slot_idx, current, still_masked, rem_per_row,
                    commit_rank, commit_step, committed_per_row, chosen, picked, valid_pick,
                    step_idx=step_idx,
                )
            else:
                with timer.span('decode_topk_scatter'):
                    current, still_masked, rem_per_row, committed_per_row = _commit_step_tokens(
                        x_cond, x_uncond, slot_idx, current, still_masked, rem_per_row,
                        commit_rank, commit_step, committed_per_row, chosen, picked, valid_pick,
                        step_idx=step_idx,
                    )
        else:
            current, still_masked, rem_per_row, committed_per_row, masked_local, telemetry = _sample_confidence_step(
                model, x_cond, x_uncond, slot_idx, all_local_ids, current, still_masked, rem_per_row,
                commit_rank, commit_step, committed_per_row,
                max_rem=max_rem, masked_local=masked_local,
                k_eff=k_eff, step_idx=step_idx, guidance=guidance, mask_id=mask_id,
                temperature=temperature, row_seeds_t=row_seeds_t, generator=generator,
                use_amp_bf16=use_amp_bf16, decoding_order=effective_order,
                confidence_source=confidence_source, is_stage1=is_stage1,
                sparse_masked_only=sparse_masked_only, collect_step_stats=collect_step_stats,
                attn_mask=attn_mask, timer=timer,
            )
        if telemetry is not None:
            step_stats.append(telemetry)
        rem_cpu = [max(0, r - k_eff) for r in rem_cpu]
        if device.type == 'mps' and (step_idx & 3) == 3:
            torch.mps.synchronize()

    return SampleResult(
        ids=x_cond, slot_indices=slot_idx, commit_rank=commit_rank,
        commit_step=commit_step, steps_run=steps_run, step_stats=tuple(step_stats),
    )


def has_mid_slot_pad(slot_tokens: Sequence[int], pad_id: int) -> bool:
    """True strictly when `[PAD]` sits between two non-`[PAD]` content tokens (`[content][PAD][content]`)."""
    seen_content = False
    seen_pad_after_content = False
    for tok in slot_tokens:
        if int(tok) == pad_id:
            if seen_content:
                seen_pad_after_content = True
        else:
            if seen_pad_after_content:
                return True
            seen_content = True
    return False


def has_leading_slot_pad(slot_tokens: Sequence[int], pad_id: int) -> bool:
    """True when a slot places `[PAD]` before its first non-`[PAD]` content token."""
    seen_pad = False
    for tok in slot_tokens:
        if int(tok) == pad_id:
            seen_pad = True
        else:
            return seen_pad
    return False


def _content_token_count(slot_tokens: Sequence[int], pad_id: int) -> int:
    return sum(1 for tok in slot_tokens if int(tok) != pad_id)


def inspect_sequence_special_tokens(
    row_ids: Sequence[int],
    slot_indices: Sequence[int],
    tokenizer: Any,
) -> dict[str, Any]:
    """Summarize special/end token emissions across the full sequence and filled slot positions."""
    ids = [int(t) for t in row_ids]
    slot_vals = [ids[int(p)] for p in slot_indices]
    special_ids = {
        'cls': getattr(tokenizer, 'cls_token_id', None),
        'sep': getattr(tokenizer, 'sep_token_id', None),
        'eos': getattr(tokenizer, 'eos_token_id', None),
        'pad': getattr(tokenizer, 'pad_token_id', None),
        'mask': getattr(tokenizer, 'mask_token_id', None),
    }
    full_counts = {
        name: sum(1 for t in ids if tid is not None and t == int(tid))
        for name, tid in special_ids.items()
        if tid is not None
    }
    slot_counts = {
        name: sum(1 for t in slot_vals if tid is not None and t == int(tid))
        for name, tid in special_ids.items()
        if tid is not None
    }
    return {
        'seq_len': len(ids),
        'first_token_id': ids[0] if ids else None,
        'last_token_id': ids[-1] if ids else None,
        'full_special_counts': full_counts,
        'slot_special_counts': slot_counts,
        'slot_first_18_token_ids': slot_vals[:18],
    }


def _scan_slot_pad_and_lengths(
    slot_toks: np.ndarray,
    rank_np: np.ndarray,
    slots: Sequence[diffusion_text.SlotSpan],
    *,
    pad_id: int,
    denom: float,
) -> dict[str, Any]:
    by_field_offset: dict[str, list[list[float]]] = {}
    pad_by_field_offset: dict[str, list[list[float]]] = {}
    content_by_field_offset: dict[str, list[list[float]]] = {}
    mid_pad_slots = 0
    leading_pad_slots = 0
    total_field_slots = 0
    multitoken_field_slots = 0
    species_lens: list[int] = []
    move_lens: list[int] = []
    flat_cursor = 0
    for slot in slots:
        by_field_offset.setdefault(slot.field, [[] for _ in range(slot.length)])
        pad_by_field_offset.setdefault(slot.field, [[] for _ in range(slot.length)])
        content_by_field_offset.setdefault(slot.field, [[] for _ in range(slot.length)])
        block_toks = slot_toks[:, flat_cursor:flat_cursor + slot.length]
        block_ranks = rank_np[:, flat_cursor:flat_cursor + slot.length] / denom
        for off in range(slot.length):
            col_ranks = block_ranks[:, off]
            col_is_pad = block_toks[:, off] == int(pad_id)
            by_field_offset[slot.field][off].extend(col_ranks.tolist())
            if bool(col_is_pad.any()):
                pad_by_field_offset[slot.field][off].extend(col_ranks[col_is_pad].tolist())
            if bool((~col_is_pad).any()):
                content_by_field_offset[slot.field][off].extend(col_ranks[~col_is_pad].tolist())
        for row_toks in block_toks:
            total_field_slots += 1
            if slot.length > 1:
                multitoken_field_slots += 1
            mid_pad_slots += int(has_mid_slot_pad(row_toks, pad_id))
            leading_pad_slots += int(has_leading_slot_pad(row_toks, pad_id))
            if slot.field == 'species':
                species_lens.append(_content_token_count(row_toks, pad_id))
            elif slot.field == 'moves':
                move_lens.append(_content_token_count(row_toks, pad_id))
        flat_cursor += slot.length

    def _mean_or_none(vals: list[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    return {
        'rank_by_offset': {
            field: [float(np.mean(vals)) if vals else 0.0 for vals in offsets]
            for field, offsets in by_field_offset.items()
        },
        'pad_rank_by_offset': {
            field: [_mean_or_none(vals) for vals in offsets]
            for field, offsets in pad_by_field_offset.items()
        },
        'content_rank_by_offset': {
            field: [_mean_or_none(vals) for vals in offsets]
            for field, offsets in content_by_field_offset.items()
        },
        'mid_pad_slots': mid_pad_slots,
        'leading_pad_slots': leading_pad_slots,
        'total_field_slots': total_field_slots,
        'multitoken_field_slots': multitoken_field_slots,
        'species_lens': species_lens,
        'move_lens': move_lens,
    }


def summarize_pad_diagnostics(
    filled_ids: torch.Tensor | np.ndarray,
    commit_rank: torch.Tensor | np.ndarray,
    slots: Sequence[diffusion_text.SlotSpan],
    *,
    pad_id: int,
    train_name_lengths: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Summarize `[PAD]` commit rank vs. slot offset, mid-slot `[PAD]` rate, and name lengths."""
    ids_np = filled_ids.detach().cpu().numpy() if isinstance(filled_ids, torch.Tensor) else np.asarray(filled_ids)
    rank_np = commit_rank.detach().cpu().numpy() if isinstance(commit_rank, torch.Tensor) else np.asarray(commit_rank)
    num_slots = int(rank_np.shape[1])
    denom = float(max(num_slots - 1, 1))

    slot_pos = np.array([p for s in slots for p in range(s.first_token, s.first_token + s.length)], dtype=np.int64)
    slot_toks = ids_np[:, slot_pos]
    is_pad = slot_toks == int(pad_id)
    pad_ranks = rank_np[is_pad]
    content_ranks = rank_np[~is_pad]

    scan = _scan_slot_pad_and_lengths(slot_toks, rank_np, slots, pad_id=pad_id, denom=denom)
    gen_lengths: dict[str, dict[str, float]] = {
        'species': edata.length_summary(scan['species_lens']),
        'moves': edata.length_summary(scan['move_lens']),
    }
    if train_name_lengths:
        for field in ('species', 'moves'):
            if field in train_name_lengths:
                gen_lengths[field]['train_mean'] = float(train_name_lengths[field]['mean'])
                gen_lengths[field]['mean_delta_vs_train'] = (
                    gen_lengths[field]['mean'] - float(train_name_lengths[field]['mean'])
                )

    total_slots = int(scan['total_field_slots'])
    multi_slots = int(scan['multitoken_field_slots'])
    mid_pad = int(scan['mid_pad_slots'])
    lead_pad = int(scan['leading_pad_slots'])
    return {
        'pad_token_share': float(is_pad.mean()) if is_pad.size else 0.0,
        'mean_pad_commit_rank_norm': float(pad_ranks.mean() / denom) if pad_ranks.size else None,
        'mean_content_commit_rank_norm': float(content_ranks.mean() / denom) if content_ranks.size else None,
        'mean_pad_commit_rank_raw': float(pad_ranks.mean()) if pad_ranks.size else None,
        'mean_content_commit_rank_raw': float(content_ranks.mean()) if content_ranks.size else None,
        'mid_slot_pad_rate': (mid_pad / total_slots) if total_slots else 0.0,
        'mid_slot_pad_rate_multitoken': (mid_pad / multi_slots) if multi_slots else 0.0,
        'mid_slot_pad_count': mid_pad,
        'leading_slot_pad_rate': (lead_pad / total_slots) if total_slots else 0.0,
        'leading_slot_pad_rate_multitoken': (lead_pad / multi_slots) if multi_slots else 0.0,
        'leading_slot_pad_count': lead_pad,
        'total_field_slots': total_slots,
        'multitoken_field_slots': multi_slots,
        'mean_commit_rank_by_field_offset': scan['rank_by_offset'],
        'mean_pad_commit_rank_by_field_offset': scan['pad_rank_by_offset'],
        'mean_content_commit_rank_by_field_offset': scan['content_rank_by_offset'],
        'generated_name_lengths': gen_lengths,
    }


def _effective_count(counts: Counter[Any]) -> float:
    """exp(Shannon entropy) of positive counts; 0.0 when empty."""
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    entropy = -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)
    return float(math.exp(entropy))


def _lineups_from_team_keys(
    known_train_keys: set[tuple[tuple[Any, ...], ...]] | None,
) -> set[tuple[str, ...]] | None:
    """Derive canonical six-species line-up keys from canonical 84-field team keys when not passed separately."""
    if known_train_keys is None:
        return None
    out: set[tuple[str, ...]] = set()
    for key in known_train_keys:
        if key and isinstance(key[0], tuple) and len(key[0]) >= 1:
            out.add(tuple(sorted(str(mon[0]) for mon in key)))
    return out


def _verdict_lineup(verdict: team_codec.TeamVerdict | Mapping[str, Any]) -> tuple[str, ...] | None:
    if isinstance(verdict, team_codec.TeamVerdict):
        return verdict.canonical_lineup()
    existing = verdict.get('lineup')
    if isinstance(existing, tuple) and existing:
        return existing
    team = verdict.get('team')
    if team is None or len(team) != 6 or any(mon is None for mon in team):
        return None
    return team_codec.canonical_lineup_from_team(team)


def _verdict_field(verdict: team_codec.TeamVerdict | Mapping[str, Any], field_name: str, default: Any = None) -> Any:
    if isinstance(verdict, team_codec.TeamVerdict):
        return getattr(verdict, field_name)
    return verdict.get(field_name, default)


def summarize_diversity_and_novelty(
    verdicts: Sequence[team_codec.TeamVerdict | Mapping[str, Any]],
    *,
    known_train_lineups: set[tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Summarize species/line-up diversity and novel line-ups against training line-ups on judged draws.

    Diversity counts/entropies and `top_*_share` are computed over readable 6-Pokémon draws (`readable_teams`),
    while `novel_legal_team_share` is unconditional over all `len(verdicts)` draws (`novel_legal / n`).
    """
    n = len(verdicts)
    all_lineups: list[tuple[str, ...]] = []
    legal_lineups: list[tuple[str, ...]] = []
    valid_six_lineups: list[tuple[str, ...]] = []
    species_all: Counter[str] = Counter()
    species_legal: Counter[str] = Counter()
    lineup_counts_all: Counter[tuple[str, ...]] = Counter()
    lineup_counts_legal: Counter[tuple[str, ...]] = Counter()

    for team_verdict in verdicts:
        lu = _verdict_lineup(team_verdict)
        if lu is None:
            continue
        all_lineups.append(lu)
        lineup_counts_all[lu] += 1
        species_all.update(lu)
        is_legal = bool(_verdict_field(team_verdict, 'legal', False))
        if is_legal:
            legal_lineups.append(lu)
            lineup_counts_legal[lu] += 1
            species_legal.update(lu)
        rules = _verdict_field(team_verdict, 'rules') or {}
        valid_six = (
            len(lu) == 6
            and len(set(lu)) == 6
            and not rules.get('species used more than once')
            and not rules.get('not a Reg M-B species')
        )
        if valid_six:
            valid_six_lineups.append(lu)

    n_read = len(all_lineups)
    if n_read > 0 and species_all:
        top_sp = species_all.most_common(1)[0][0]
        top_species_share = sum(1 for lu in all_lineups if top_sp in lu) / n_read
        top_lineup_share = lineup_counts_all.most_common(1)[0][1] / n_read
    else:
        top_species_share = 0.0
        top_lineup_share = 0.0

    out: dict[str, Any] = {
        'readable_teams': n_read,
        'distinct_lineups': len(lineup_counts_all),
        'distinct_species': len(species_all),
        'effective_species': _effective_count(species_all),
        'effective_lineups': _effective_count(lineup_counts_all),
        'top_species_share': float(top_species_share),
        'top_lineup_share': float(top_lineup_share),
        'distinct_lineups_legal': len(lineup_counts_legal),
        'distinct_species_legal': len(species_legal),
        'effective_species_legal': _effective_count(species_legal),
        'effective_lineups_legal': _effective_count(lineup_counts_legal),
    }
    if known_train_lineups is not None:
        novel_valid = [lu for lu in valid_six_lineups if lu not in known_train_lineups]
        novel_legal = [lu for lu in legal_lineups if lu not in known_train_lineups]
        n_valid = len(valid_six_lineups)
        n_legal = len(legal_lineups)
        out.update({
            'valid_six_species_count': n_valid,
            'novel_lineup_count': len(novel_valid),
            'novel_lineup_share': (len(novel_valid) / n_valid) if n_valid > 0 else None,
            'distinct_novel_lineups': len(set(novel_valid)),
            'novel_legal_lineup_count': len(novel_legal),
            'novel_legal_lineup_share': (len(novel_legal) / n_legal) if n_legal > 0 else None,
            'novel_legal_team_share': (len(novel_legal) / n) if n > 0 else 0.0,
            'distinct_novel_lineups_legal': len(set(novel_legal)),
        })
    return out


def decode_and_judge_samples(
    filled_ids: Sequence[Sequence[int]] | np.ndarray,
    built: diffusion_text.InPlaceText,
    blank_task: dict[str, Any],
    tokenizer: Any,
    validate: Callable[[str], str | None],
    *,
    regmb_names: dict[str, frozenset[str]] | None = None,
    known_train_keys: set[tuple[tuple[Any, ...], ...]] | None = None,
    known_train_lineups: set[tuple[str, ...]] | None = None,
) -> list[dict[str, Any]]:
    """Decode filled blank-team sequences and judge every draw with `inplace_prompt_grid.judge`."""
    names = ipg.vocabulary() if regmb_names is None else regmb_names
    spans = [list(range(s.first_token, s.first_token + s.length)) for s in built.slots]
    eff_lineups = _lineups_from_team_keys(known_train_keys) if known_train_lineups is None else known_train_lineups
    verdicts: list[dict[str, Any]] = []
    for row_ids in filled_ids:
        values, dropped = ipg.slot_values(tokenizer, row_ids, spans)
        verdict = ipg.judge(blank_task, built, values, validate, names)
        verdict['values'] = values
        verdict['special_dropped'] = dropped
        verdict['text'] = ipg.splice(built, values)
        team = verdict.get('team')
        complete_team = team is not None and len(team) == 6 and all(mon is not None for mon in team)
        if complete_team:
            lineup = team_codec.canonical_lineup_from_team(team)
            verdict['lineup'] = lineup
            if known_train_keys is not None:
                verdict['copied_train'] = team_codec.canonical_team_key_from_team(team) in known_train_keys
            else:
                verdict['copied_train'] = False
            if eff_lineups is not None:
                verdict['novel_lineup'] = lineup not in eff_lineups
        else:
            verdict['copied_train'] = False
        verdicts.append(verdict)
    return verdicts


def aggregate_legality_verdicts(
    verdicts: Sequence[team_codec.TeamVerdict | Mapping[str, Any]],
    *,
    known_train_lineups: set[tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Aggregate judged draws into `illegal_share`, `rule_shares`, diversity, novel line-ups, and reasons."""
    n = len(verdicts)
    legal_n = sum(1 for team_verdict in verdicts if _verdict_field(team_verdict, 'legal', False))
    unreadable_n = sum(1 for team_verdict in verdicts if not _verdict_field(team_verdict, 'reads_as_team', False))
    copied_n = sum(1 for team_verdict in verdicts if _verdict_field(team_verdict, 'copied_train', False))
    rule_rows = [
        {'rules': team_verdict.rules} if isinstance(team_verdict, team_codec.TeamVerdict) else dict(team_verdict)
        for team_verdict in verdicts
    ]
    counts = ipg.rule_counts(rule_rows)
    shares: dict[str, float | None] = {
        rule: (counts[rule]['broken'] / counts[rule]['of']) if counts[rule]['of'] > 0 else None
        for rule in ipg.RULES
    }
    reason_counter: Counter[str] = Counter()
    total_errors = 0
    for team_verdict in verdicts:
        if _verdict_field(team_verdict, 'legal', False):
            continue
        showdown_errors = _verdict_field(team_verdict, 'showdown_errors')
        if showdown_errors is not None:
            total_errors += max(1, len(showdown_errors))
        else:
            total_errors += 1
        for reason in _verdict_field(team_verdict, 'reasons') or ():
            reason_counter[reason] += 1
    div_nov = summarize_diversity_and_novelty(verdicts, known_train_lineups=known_train_lineups)
    return {
        'legality_teams': n,
        'legal_count': legal_n,
        'illegal_share': (1.0 - legal_n / n) if n else 1.0,
        'unreadable_share': (unreadable_n / n) if n else 1.0,
        'errors_per_team': (total_errors / n) if n else 0.0,
        'copied_share': (copied_n / n) if n else 0.0,
        'rule_shares': shares,
        'rule_counts': counts,
        'rejection_reasons': [[r, c] for r, c in reason_counter.most_common(8)],
        **div_nov,
    }


def _fork_devices(device: torch.device) -> list[int]:
    return [] if device.type == 'cpu' else [0]


def _extract_prompt_header(text: str) -> str:
    idx = text.find('Team:')
    if idx != -1:
        return text[:idx].strip()
    return '\n'.join(text.splitlines()[:3]).strip()


def _merge_chunk_step_stats(
    chunks: Sequence[tuple[int, Sequence[dict[str, float | int | None]]]],
) -> list[dict[str, float | int | None]]:
    """Weighted average of per-step telemetry across sampling mini-batches."""
    if not chunks:
        return []
    max_steps = max(len(rows) for _, rows in chunks)
    keys = ('rem_mean', 'mean_drawn_conf', 'mean_cond_conf', 'mean_uncond_conf', 'mean_top1_agree', 'mean_kl_cond_uncond')
    merged: list[dict[str, float | int | None]] = []
    for step_idx in range(max_steps):
        entry: dict[str, float | int | None] = {'step': step_idx}
        for key in keys:
            num = 0.0
            den = 0.0
            for weight, rows in chunks:
                if step_idx < len(rows):
                    val = rows[step_idx].get(key)
                    if val is not None:
                        num += float(weight) * float(val)
                        den += float(weight)
            entry[key] = round(num / den, 6) if den > 0 else None
        merged.append(entry)
    return merged


@torch.no_grad()
def evaluate_epoch_legality(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    validate: Callable[[str], str | None],
    *,
    device: torch.device,
    n_teams: int = DEFAULT_LEGALITY_TEAMS,
    ask: float | None = DEFAULT_LEGALITY_ASK,
    guidance: float = DEFAULT_GUIDANCE,
    temperature: float = DEFAULT_TEMPERATURE,
    steps: int = DEFAULT_STEPS,
    seed: int = DEFAULT_LEGALITY_SEED,
    batch_size: int = 16,
    use_amp_bf16: bool = False,
    known_train_keys: set[tuple[tuple[Any, ...], ...]] | None = None,
    known_train_lineups: set[tuple[str, ...]] | None = None,
    train_name_lengths: dict[str, dict[str, float]] | None = None,
    keep_samples: int = 0,
    decoding_order: str = 'confidence',
    confidence_source: str = 'guided',
    sparse_masked_only: bool = True,
    collect_step_stats: bool = False,
) -> dict[str, Any]:
    """Run per-epoch unconstrained legality, diversity, and novel line-up check in a forked RNG state (`AGENTS.md`)."""
    if n_teams < 1:
        raise ValueError(f'n_teams must be >= 1 for per-epoch rule-breaking log, got {n_teams}')
    if steps < 1:
        raise ValueError(f'steps must be >= 1, got {steps}')
    _, effective_order = _resolve_decoding_mode(decoding_order, confidence_source)
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    blank_task = edata.make_blank_all6_task()
    built = diffusion_text.in_place_text(blank_task, ask, batcher.tokenizer, edata.TEXT_LIMIT, null_ask=batcher.null_ask)
    cond_row = torch.from_numpy(batcher.blank_canvas_ids(ask)).to(device=device)
    need_uncond = (ask is not None and float(guidance) != 1.0) or confidence_source == 'uncond'
    uncond_row = (
        torch.from_numpy(batcher.blank_canvas_ids(None)).to(device=device)
        if need_uncond
        else None
    )

    fixed_order = species_first_local_order(batcher) if effective_order == 'species_first' else None
    stage1_local = species_local_indices(batcher) if effective_order in _SPECIES_STAGE_ORDERS else None

    all_ids: list[torch.Tensor] = []
    all_ranks: list[torch.Tensor] = []
    chunk_step_stats: list[tuple[int, tuple[dict[str, float | int | None], ...]]] = []
    with torch.random.fork_rng(devices=_fork_devices(device), device_type=device.type):
        offset = 0
        while offset < int(n_teams):
            bsz = min(int(batch_size), int(n_teams) - offset)
            row_seeds = [int(seed) + offset + i for i in range(bsz)]
            res = sample_ettin_mdlm(
                model,
                cond_row.unsqueeze(0).expand(bsz, -1),
                batcher.slot_indices,
                mask_id=batcher.mask_id,
                canvas_uncond=None if uncond_row is None else uncond_row.unsqueeze(0).expand(bsz, -1),
                guidance=guidance,
                temperature=temperature,
                steps=steps,
                row_seeds=row_seeds,
                use_amp_bf16=use_amp_bf16,
                decoding_order=decoding_order,
                confidence_source=confidence_source,
                fixed_order=fixed_order,
                stage1_local_indices=stage1_local,
                sparse_masked_only=sparse_masked_only,
                collect_step_stats=collect_step_stats,
            )
            all_ids.append(res.ids.cpu())
            all_ranks.append(res.commit_rank.cpu())
            if collect_step_stats and res.step_stats:
                chunk_step_stats.append((bsz, res.step_stats))
            offset += bsz
    if was_training:
        model.train()

    eff_lineups = _lineups_from_team_keys(known_train_keys) if known_train_lineups is None else known_train_lineups
    filled_ids = torch.cat(all_ids, dim=0)
    commit_ranks = torch.cat(all_ranks, dim=0)
    verdicts = decode_and_judge_samples(
        filled_ids.numpy(),
        built,
        blank_task,
        batcher.tokenizer,
        validate,
        known_train_keys=known_train_keys,
        known_train_lineups=eff_lineups,
    )
    summary = aggregate_legality_verdicts(verdicts, known_train_lineups=eff_lineups)
    summary['decoding_order'] = effective_order
    pad_diag = summarize_pad_diagnostics(
        filled_ids,
        commit_ranks,
        built.slots,
        pad_id=batcher.pad_id,
        train_name_lengths=train_name_lengths,
    )
    summary['pad_diagnostics'] = pad_diag
    summary['pad_token_share'] = pad_diag['pad_token_share']
    summary['mid_slot_pad_rate'] = pad_diag['mid_slot_pad_rate']
    summary['leading_slot_pad_rate'] = pad_diag['leading_slot_pad_rate']
    summary['mean_pad_commit_rank_norm'] = pad_diag['mean_pad_commit_rank_norm']
    summary['mean_content_commit_rank_norm'] = pad_diag['mean_content_commit_rank_norm']
    summary['legality_seconds'] = round(time.perf_counter() - t0, 3)
    if collect_step_stats and chunk_step_stats:
        summary['step_stats'] = _merge_chunk_step_stats(chunk_step_stats)
    if keep_samples > 0:
        slot_pos = batcher.slot_indices.tolist()
        filled_np = filled_ids.numpy()
        prompt_header = _extract_prompt_header(built.text)
        summary['sample_previews'] = [
            {
                'ask': ask,
                'guidance': float(guidance),
                'temperature': float(temperature),
                'steps': int(steps),
                'decoding_order': effective_order,
                'prompt_header': prompt_header,
                'legal': v['legal'],
                'failed': v['failed'],
                'reasons': v['reasons'],
                'special_dropped': v.get('special_dropped', 0),
                'emitted_special_tokens': inspect_sequence_special_tokens(filled_np[idx].tolist(), slot_pos, batcher.tokenizer),
                'raw_text': batcher.tokenizer.decode(filled_np[idx].tolist(), skip_special_tokens=False),
                'text': v['text'],
            }
            for idx, v in enumerate(verdicts[:keep_samples])
        ]
    return summary


@torch.no_grad()
def decode_eye_read_previews(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    validate: Callable[[str], str | None],
    *,
    device: torch.device,
    asks: Sequence[float] = (0.33, 0.53, 0.67),
    guidance: float = DEFAULT_GUIDANCE,
    temperature: float = DEFAULT_TEMPERATURE,
    steps: int = DEFAULT_STEPS,
    seed: int = DEFAULT_LEGALITY_SEED,
    use_amp_bf16: bool = False,
) -> list[dict[str, Any]]:
    """Decode 2-3 representative prompts at exact launch settings for eye-read audit (`AGENTS.md` #3)."""
    was_training = model.training
    model.eval()
    blank_task = edata.make_blank_all6_task()
    slot_pos = batcher.slot_indices.tolist()
    uncond_row = torch.from_numpy(batcher.blank_canvas_ids(None)).unsqueeze(0).to(device=device)
    previews: list[dict[str, Any]] = []
    with torch.random.fork_rng(devices=_fork_devices(device), device_type=device.type):
        for idx, ask in enumerate(asks):
            gen = torch.Generator(device=device).manual_seed(int(seed) + idx)
            built = diffusion_text.in_place_text(
                blank_task, float(ask), batcher.tokenizer, edata.TEXT_LIMIT, null_ask=batcher.null_ask
            )
            cond_row = torch.from_numpy(batcher.blank_canvas_ids(float(ask))).unsqueeze(0).to(device=device)
            res = sample_ettin_mdlm(
                model,
                cond_row,
                batcher.slot_indices,
                mask_id=batcher.mask_id,
                canvas_uncond=uncond_row if float(guidance) != 1.0 else None,
                guidance=guidance,
                temperature=temperature,
                steps=steps,
                generator=gen,
                use_amp_bf16=use_amp_bf16,
            )
            row_ids = res.ids[0].cpu().tolist()
            verdict = decode_and_judge_samples([row_ids], built, blank_task, batcher.tokenizer, validate)[0]
            previews.append({
                'ask': round(float(ask), 4),
                'guidance': float(guidance),
                'temperature': float(temperature),
                'steps': int(steps),
                'null_ask': batcher.null_ask,
                'prompt_header': _extract_prompt_header(built.text),
                'legal': verdict['legal'],
                'failed': verdict['failed'],
                'reasons': verdict['reasons'],
                'special_dropped': verdict.get('special_dropped', 0),
                'emitted_special_tokens': inspect_sequence_special_tokens(row_ids, slot_pos, batcher.tokenizer),
                'raw_text': batcher.tokenizer.decode(row_ids, skip_special_tokens=False),
                'text': verdict['text'],
            })
    if was_training:
        model.train()
    return previews
