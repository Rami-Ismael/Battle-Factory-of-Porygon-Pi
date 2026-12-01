"""Fixed-width `n/a` ask-only CFG confidence-order sampler, `[PAD]` commit-rank diagnostics,
and per-epoch unconstrained `rule_shares` logger for Ettin MDLM (#502, #503).

Sampling invariants (`code/docs/ettin-encoder-diffusion.md`):
  - `right_shift = False`, `start_token = False`, `block_length = None`, `temperature = 1.0`,
    `steps = 128`, confidence-order fill, monotonic carry-over.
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
import math
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import ettin_mdlm_data as edata
import inplace_prompt_grid as ipg
import masked_diffusion_memory_bench as memory_bench
import masked_diffusion_text as diffusion_text

DEFAULT_LEGALITY_TEAMS = 64
DEFAULT_LEGALITY_ASK = 0.53
DEFAULT_GUIDANCE = 2.0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_STEPS = 128
DEFAULT_LEGALITY_SEED = 12345


@dataclass(frozen=True)
class SampleResult:
    """Output of confidence-order sampling with per-slot commit-order diagnostics."""

    ids: torch.Tensor             # [B, L] int64 filled token IDs
    slot_indices: torch.Tensor    # [S] int64 slot token positions
    commit_rank: torch.Tensor     # [B, S] int64 commit order rank 0..S-1
    commit_step: torch.Tensor     # [B, S] int64 pass index 0..steps-1
    steps_run: int


def slot_logits(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    slot_indices: torch.Tensor,
) -> torch.Tensor:
    """Project logits strictly at `slot_indices` using ModernBERT's sparse head when available."""
    if attention_mask.ndim != 2:
        raise ValueError(f'ModernBERT requires a 2D (B, L) attention_mask, got shape {tuple(attention_mask.shape)}')
    if hasattr(model, 'model') and hasattr(model, 'head') and hasattr(model, 'decoder'):
        hidden = model.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        slot_hidden = hidden.index_select(1, slot_indices)
        return model.decoder(model.head(slot_hidden))
    full_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    return full_logits.index_select(1, slot_indices)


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
        guided = log_p_uncond + float(guidance) * (log_p_cond - log_p_uncond)
    else:
        guided = log_p_cond
    guided = guided.clone()
    guided[..., mask_id] = -math.inf
    return guided


def _autocast_ctx(device: torch.device, use_amp_bf16: bool):
    if use_amp_bf16 and device.type == 'cuda':
        return torch.amp.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _step_guided_logits(
    model: torch.nn.Module,
    x_cond: torch.Tensor,
    x_uncond: torch.Tensor | None,
    slot_idx: torch.Tensor,
    *,
    guidance: float,
    mask_id: int,
    use_amp_bf16: bool,
) -> torch.Tensor:
    device = x_cond.device
    batch_size, seq_len = x_cond.shape
    with _autocast_ctx(device, use_amp_bf16):
        if x_uncond is not None:
            both = torch.cat([x_cond, x_uncond], dim=0)
            attn = torch.ones((2 * batch_size, seq_len), dtype=torch.long, device=device)
            both_logits = slot_logits(model, both, attn, slot_idx)
            logits_cond, logits_uncond = both_logits[:batch_size], both_logits[batch_size:]
        else:
            attn = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)
            logits_cond = slot_logits(model, x_cond, attn, slot_idx)
            logits_uncond = None
    return apply_cfg_and_forbid_mask(logits_cond, logits_uncond, guidance=guidance, mask_id=mask_id)


@torch.no_grad()
def sample_ettin_mdlm(
    model: torch.nn.Module,
    canvas_cond: torch.Tensor,
    slot_indices: Sequence[int] | torch.Tensor,
    *,
    mask_id: int,
    canvas_uncond: torch.Tensor | None = None,
    guidance: float = DEFAULT_GUIDANCE,
    temperature: float = DEFAULT_TEMPERATURE,
    steps: int = DEFAULT_STEPS,
    generator: torch.Generator | None = None,
    use_amp_bf16: bool = False,
) -> SampleResult:
    """Table-free confidence-order MDLM sampler with fixed-width ask-only CFG and commit tracking.

    `canvas_cond` has shape `[B, L]`. When `canvas_uncond` is provided and `guidance != 1.0`,
    both canvases must share identical shape `[B, L]` and identical `slot_indices` (zero shift).
    """
    device = canvas_cond.device
    x_cond = canvas_cond.clone().to(dtype=torch.long)
    use_cfg = canvas_uncond is not None and float(guidance) != 1.0
    if use_cfg:
        if canvas_uncond.shape != canvas_cond.shape:
            raise ValueError(
                f'fixed-width CFG requires identical shapes, got {tuple(canvas_cond.shape)} vs '
                f'{tuple(canvas_uncond.shape)}'
            )
        x_uncond = canvas_uncond.clone().to(device=device, dtype=torch.long)
    else:
        x_uncond = None

    slot_idx = torch.as_tensor(slot_indices, dtype=torch.long, device=device)
    num_slots = int(slot_idx.numel())
    batch_size = int(x_cond.shape[0])
    commit_rank = torch.full((batch_size, num_slots), -1, dtype=torch.long, device=device)
    commit_step = torch.full((batch_size, num_slots), -1, dtype=torch.long, device=device)

    plan = memory_bench.schedule(num_slots, int(steps))
    committed_so_far = 0
    for step_idx, k in enumerate(plan):
        guided = _step_guided_logits(
            model, x_cond, x_uncond, slot_idx,
            guidance=guidance, mask_id=mask_id, use_amp_bf16=use_amp_bf16,
        )
        x0 = memory_bench.gumbel_argmax(guided, float(temperature), generator)
        conf = torch.softmax(guided, dim=-1).gather(-1, x0.unsqueeze(-1)).squeeze(-1)
        current = x_cond.index_select(1, slot_idx)
        conf = torch.where(current == mask_id, conf, torch.full_like(conf, -math.inf))
        chosen = conf.topk(k, dim=1).indices
        picked = x0.gather(1, chosen)

        updated = current.scatter(1, chosen, picked)
        x_cond[:, slot_idx] = updated
        if x_uncond is not None:
            x_uncond[:, slot_idx] = updated

        ranks = torch.arange(committed_so_far, committed_so_far + k, dtype=torch.long, device=device)
        commit_rank.scatter_(1, chosen, ranks.unsqueeze(0).expand(batch_size, k))
        commit_step.scatter_(1, chosen, torch.full((batch_size, k), step_idx, dtype=torch.long, device=device))
        committed_so_far += k

    return SampleResult(
        ids=x_cond,
        slot_indices=slot_idx,
        commit_rank=commit_rank,
        commit_step=commit_step,
        steps_run=len(plan),
    )


def has_mid_slot_pad(slot_tokens: Sequence[int], pad_id: int) -> bool:
    """True when a slot places `[PAD]` strictly before a non-`[PAD]` content token."""
    seen_pad = False
    for tok in slot_tokens:
        if int(tok) == pad_id:
            seen_pad = True
        elif seen_pad:
            return True
    return False


def _content_token_count(slot_tokens: Sequence[int], pad_id: int) -> int:
    return sum(1 for tok in slot_tokens if int(tok) != pad_id)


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
    by_field_offset: dict[str, list[list[float]]] = {}
    mid_pad_slots = 0
    total_field_slots = 0
    species_lens: list[int] = []
    move_lens: list[int] = []

    flat_cursor = 0
    for slot in slots:
        by_field_offset.setdefault(slot.field, [[] for _ in range(slot.length)])
        block_toks = slot_toks[:, flat_cursor:flat_cursor + slot.length]
        block_ranks = rank_np[:, flat_cursor:flat_cursor + slot.length] / denom
        for off in range(slot.length):
            by_field_offset[slot.field][off].extend(block_ranks[:, off].tolist())
        for row_toks in block_toks:
            total_field_slots += 1
            if has_mid_slot_pad(row_toks, pad_id):
                mid_pad_slots += 1
            if slot.field == 'species':
                species_lens.append(_content_token_count(row_toks, pad_id))
            elif slot.field == 'moves':
                move_lens.append(_content_token_count(row_toks, pad_id))
        flat_cursor += slot.length

    rank_by_offset = {
        field: [float(np.mean(vals)) if vals else 0.0 for vals in offsets]
        for field, offsets in by_field_offset.items()
    }
    gen_lengths: dict[str, dict[str, float]] = {
        'species': edata.length_summary(species_lens),
        'moves': edata.length_summary(move_lens),
    }
    if train_name_lengths:
        for field in ('species', 'moves'):
            if field in train_name_lengths:
                gen_lengths[field]['train_mean'] = float(train_name_lengths[field]['mean'])
                gen_lengths[field]['mean_delta_vs_train'] = (
                    gen_lengths[field]['mean'] - float(train_name_lengths[field]['mean'])
                )

    return {
        'pad_token_share': float(is_pad.mean()) if is_pad.size else 0.0,
        'mean_pad_commit_rank_norm': float(pad_ranks.mean() / denom) if pad_ranks.size else None,
        'mean_content_commit_rank_norm': float(content_ranks.mean() / denom) if content_ranks.size else None,
        'mean_pad_commit_rank_raw': float(pad_ranks.mean()) if pad_ranks.size else None,
        'mean_content_commit_rank_raw': float(content_ranks.mean()) if content_ranks.size else None,
        'mid_slot_pad_rate': (mid_pad_slots / total_field_slots) if total_field_slots else 0.0,
        'mid_slot_pad_count': int(mid_pad_slots),
        'total_field_slots': int(total_field_slots),
        'mean_commit_rank_by_field_offset': rank_by_offset,
        'generated_name_lengths': gen_lengths,
    }


def decode_and_judge_samples(
    filled_ids: Sequence[Sequence[int]] | np.ndarray,
    built: diffusion_text.InPlaceText,
    blank_task: dict[str, Any],
    tokenizer: Any,
    validate: Callable[[str], str | None],
    *,
    regmb_names: dict[str, frozenset[str]] | None = None,
    known_train_keys: set[tuple[tuple[Any, ...], ...]] | None = None,
) -> list[dict[str, Any]]:
    """Decode filled blank-team sequences and judge every draw with `inplace_prompt_grid.judge`."""
    names = ipg.vocabulary() if regmb_names is None else regmb_names
    spans = [list(range(s.first_token, s.first_token + s.length)) for s in built.slots]
    verdicts: list[dict[str, Any]] = []
    for row_ids in filled_ids:
        values, dropped = ipg.slot_values(tokenizer, row_ids, spans)
        verdict = ipg.judge(blank_task, built, values, validate, names)
        verdict['values'] = values
        verdict['special_dropped'] = dropped
        verdict['text'] = ipg.splice(built, values)
        if known_train_keys is not None and verdict.get('team') is not None:
            verdict['copied_train'] = edata.canonical_team_key_from_team(verdict['team']) in known_train_keys
        else:
            verdict['copied_train'] = False
        verdicts.append(verdict)
    return verdicts


def aggregate_legality_verdicts(verdicts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate judged draws into `illegal_share`, `rule_shares`, `rule_counts`, and reasons."""
    n = len(verdicts)
    legal_n = sum(1 for v in verdicts if v['legal'])
    unreadable_n = sum(1 for v in verdicts if not v['reads_as_team'])
    copied_n = sum(1 for v in verdicts if v.get('copied_train'))
    counts = ipg.rule_counts(verdicts)
    shares: dict[str, float | None] = {
        rule: (counts[rule]['broken'] / counts[rule]['of']) if counts[rule]['of'] > 0 else None
        for rule in ipg.RULES
    }
    reason_counter: Counter[str] = Counter()
    total_errors = 0
    for v in verdicts:
        if v['legal']:
            continue
        if v['showdown_errors'] is not None:
            total_errors += len(v['showdown_errors'])
        else:
            total_errors += 1
        for reason in v.get('reasons') or ():
            reason_counter[reason] += 1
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
    }


def _fork_devices(device: torch.device) -> list[int]:
    return [] if device.type == 'cpu' else [0]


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
    train_name_lengths: dict[str, dict[str, float]] | None = None,
    keep_samples: int = 0,
) -> dict[str, Any]:
    """Run per-epoch unconstrained legality check in a forked RNG state (`AGENTS.md`)."""
    if n_teams <= 0:
        return {}
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    blank_task = edata.make_blank_all6_task()
    built = diffusion_text.in_place_text(blank_task, ask, batcher.tokenizer, edata.TEXT_LIMIT, null_ask=batcher.null_ask)
    cond_row = torch.from_numpy(batcher.blank_canvas_ids(ask)).to(device=device)
    uncond_row = (
        torch.from_numpy(batcher.blank_canvas_ids(None)).to(device=device)
        if ask is not None and float(guidance) != 1.0
        else None
    )

    all_ids: list[torch.Tensor] = []
    all_ranks: list[torch.Tensor] = []
    with torch.random.fork_rng(devices=_fork_devices(device), device_type=device.type):
        gen = torch.Generator(device=device).manual_seed(int(seed))
        remaining = int(n_teams)
        while remaining > 0:
            bsz = min(int(batch_size), remaining)
            res = sample_ettin_mdlm(
                model,
                cond_row.unsqueeze(0).expand(bsz, -1),
                batcher.slot_indices,
                mask_id=batcher.mask_id,
                canvas_uncond=None if uncond_row is None else uncond_row.unsqueeze(0).expand(bsz, -1),
                guidance=guidance,
                temperature=temperature,
                steps=steps,
                generator=gen,
                use_amp_bf16=use_amp_bf16,
            )
            all_ids.append(res.ids.cpu())
            all_ranks.append(res.commit_rank.cpu())
            remaining -= bsz
    if was_training:
        model.train()

    filled_ids = torch.cat(all_ids, dim=0)
    commit_ranks = torch.cat(all_ranks, dim=0)
    verdicts = decode_and_judge_samples(
        filled_ids.numpy(),
        built,
        blank_task,
        batcher.tokenizer,
        validate,
        known_train_keys=known_train_keys,
    )
    summary = aggregate_legality_verdicts(verdicts)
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
    summary['mean_pad_commit_rank_norm'] = pad_diag['mean_pad_commit_rank_norm']
    summary['mean_content_commit_rank_norm'] = pad_diag['mean_content_commit_rank_norm']
    summary['legality_seconds'] = round(time.perf_counter() - t0, 3)
    if keep_samples > 0:
        summary['sample_previews'] = [
            {
                'legal': v['legal'],
                'failed': v['failed'],
                'reasons': v['reasons'],
                'text': v['text'],
            }
            for v in verdicts[:keep_samples]
        ]
    return summary
