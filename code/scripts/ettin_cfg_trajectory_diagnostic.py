"""Local diagnostic decomposing true unconditional, conditional without CFG, and guided CFG
failure trajectories on synced 17M BPE checkpoints (#613).

Runs strictly table-free (`tables = False`, `repair = False`, Showdown validator only) and logs:
  1. Three-stream decomposition + sensitivity probes on Pretrained Ettin 17M fixed-width 644-token
     JSON checkpoints (`324` passes, `1` token/pass, `n = 64` fixed seed):
       - True unconditional (`ask = None, g = 1.0`, confidence order)
       - Conditional without CFG (`ask = 12/24 = 0.50` and `0.531`, `g = 1.0`, confidence order)
       - Guided CFG (`ask = 12/24 = 0.50` and `0.531`, `g = 2.0`, confidence order)
       - Decoupled confidence from `p_cond` / `p_uncond` while drawing tokens from `guided` (`g = 2.0`)
       - Uniform random unmasking order at `g = 1.0` (`ask = 0.531` and `ask = None`)
  2. Trajectory & failure-mode forensics: all 17 `rule_shares`, `distinct_lineups`, `effective_species`,
     5-team `eff5`, `copied_share`, per-field commit ranks (content vs `[PAD]`), before-species commit
     rates, duplicate-species commit forensics, illegal-move commit forensics, per-pass confidence/KL
     trajectories, and raw decoded team previews for eye-reading.
  3. Light comparative 3-stream check on synced `[CLS]`-anchored free-text BPE checkpoints (`271` passes)
     separating syntax/parse failures from Pokémon rule violations.

Re-runnable verbatim on final cooled Warmup-Stable-Decay checkpoints after Colab training finishes.
"""
from __future__ import annotations

import argparse
import collections
from pydantic import BaseModel, ConfigDict
import math
import re
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _p in (_SCRIPTS_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import checkpoints as ckpt_io
import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_data as edata
import ettin_mdlm_sample as esample
import inplace_prompt_grid as ipg
import masked_diffusion_text as diffusion_text
import net84_bpe_data as bdata
import net84_bpe_models as bmodels
import team_codec

DEFAULT_N_TEAMS = 64
DEFAULT_STEPS = 324
DEFAULT_SEED = 12345
DEFAULT_TEMPERATURE = 1.0
DEFAULT_KEEP_SAMPLES = 5
ETTIN_CLS_ID = 50281
_NAN = float('nan')

_CANT_LEARN_RE = re.compile(r"^(.+?)\s+can't learn\s+(.+?)\.?$")
_SLOT_PATH_RE = re.compile(r'^team\[(\d+)\]\.([a-zA-Z]+)(?:\[(\d+)\]|\.([a-zA-Z]+))?$')

FIELD_ORDER: tuple[str, ...] = ('species', 'item', 'ability', 'nature', 'moves', 'statPoints')


class EttinArmSpec(BaseModel):
    """One sampling arm in the Pretrained Ettin 17M three-stream + sensitivity matrix."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    arm_id: str
    reader_name: str
    ask: float | None
    guidance: float
    confidence_source: str = 'guided'
    group: str = 'core'


class ClsBpeArmSpec(BaseModel):
    """One sampling arm in the `[CLS]`-anchored free-text BPE comparative check."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    arm_id: str
    reader_name: str
    ask: float | None
    guidance: float


DEFAULT_ETTIN_ARMS: tuple[EttinArmSpec, ...] = (
    EttinArmSpec(arm_id='uncond_g1_conf', reader_name='True unconditional (n/a, g=1.0), confidence order', ask=None, guidance=1.0, confidence_source='guided', group='stream1_uncond'),
    EttinArmSpec(arm_id='cond_a50_g1_conf', reader_name='Conditional unguided (12/24, g=1.0), confidence order', ask=0.50, guidance=1.0, confidence_source='guided', group='stream2_cond_g1'),
    EttinArmSpec(arm_id='cond_a53_g1_conf', reader_name='Conditional unguided (0.531, g=1.0), confidence order', ask=0.531, guidance=1.0, confidence_source='guided', group='stream2_cond_g1'),
    EttinArmSpec(arm_id='guided_a50_g2_conf', reader_name='Guided CFG (12/24, g=2.0), confidence order', ask=0.50, guidance=2.0, confidence_source='guided', group='stream3_guided_g2'),
    EttinArmSpec(arm_id='guided_a53_g2_conf', reader_name='Guided CFG (0.531, g=2.0), confidence order', ask=0.531, guidance=2.0, confidence_source='guided', group='stream3_guided_g2'),
    EttinArmSpec(arm_id='decoupled_cond_conf_a53_g2', reader_name='Cond-confidence decoupled (0.531, g=2.0 draw)', ask=0.531, guidance=2.0, confidence_source='cond', group='probe_decoupled'),
    EttinArmSpec(arm_id='decoupled_uncond_conf_a53_g2', reader_name='Uncond-confidence decoupled (0.531, g=2.0 draw)', ask=0.531, guidance=2.0, confidence_source='uncond', group='probe_decoupled'),
    EttinArmSpec(arm_id='cond_a53_g1_rand', reader_name='Random-order conditional (0.531, g=1.0)', ask=0.531, guidance=1.0, confidence_source='random', group='probe_random'),
    EttinArmSpec(arm_id='uncond_g1_rand', reader_name='Random-order unconditional (n/a, g=1.0)', ask=None, guidance=1.0, confidence_source='random', group='probe_random'),
)

DEFAULT_BPE_ARMS: tuple[ClsBpeArmSpec, ...] = (
    ClsBpeArmSpec(arm_id='uncond_g1_conf', reader_name='True unconditional (n/a, g=1.0), confidence order', ask=None, guidance=1.0),
    ClsBpeArmSpec(arm_id='cond_a50_g1_conf', reader_name='Conditional unguided (12/24, g=1.0), confidence order', ask=0.50, guidance=1.0),
    ClsBpeArmSpec(arm_id='cond_a53_g1_conf', reader_name='Conditional unguided (0.531, g=1.0), confidence order', ask=0.531, guidance=1.0),
    ClsBpeArmSpec(arm_id='guided_a50_g2_conf', reader_name='Guided CFG (12/24, g=2.0), confidence order', ask=0.50, guidance=2.0),
    ClsBpeArmSpec(arm_id='guided_a53_g2_conf', reader_name='Guided CFG (0.531, g=2.0), confidence order', ask=0.531, guidance=2.0),
)

_ETTIN_ARM_MAP = {a.arm_id: a for a in DEFAULT_ETTIN_ARMS}
_BPE_ARM_MAP = {a.arm_id: a for a in DEFAULT_BPE_ARMS}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def parse_labeled_paths(items: Sequence[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for item in items:
        if '=' in item:
            label, raw = item.split('=', 1)
            out.append((label.strip(), Path(raw.strip())))
        else:
            p = Path(item.strip())
            out.append((p.stem, p))
    return out


def species_diversity_metrics(
    species_lists: Sequence[Sequence[str]],
    seed: int,
    *,
    subsets: int = 200,
    size: int = 5,
) -> dict[str, Any]:
    """Exact 5-team effective species (`eff5`) matching `causal_ablation_551.species_diversity_metrics`."""
    n = len(species_lists)
    if n == 0:
        return {'teams': 0, 'eff5': None, 'pooled_eff': None, 'distinct_lineups': 0, 'top6_share': None, 'top_species_share': None}
    all_sp = [sp for team in species_lists for sp in team]
    counts = collections.Counter(all_sp)
    total = float(sum(counts.values()))
    shares = np.array(list(counts.values()), dtype=np.float64) / total
    pooled_eff = float(np.exp(-(shares * np.log(shares)).sum()))
    top6_share = float(sum(v for _, v in counts.most_common(6)) / total)
    distinct_lineups = len({tuple(team) for team in species_lists})

    rng = np.random.default_rng(seed)
    k = min(size, n)
    effs: list[float] = []
    tops: list[float] = []
    for _ in range(subsets):
        pick = rng.choice(n, k, replace=False)
        c = collections.Counter(sp for i in pick for sp in species_lists[int(i)])
        arr = np.array(list(c.values()), dtype=np.float64)
        sh = arr / arr.sum()
        effs.append(float(np.exp(-(sh * np.log(sh)).sum())))
        tops.append(float(sh.max()))
    return {
        'teams': n,
        'eff5': float(np.mean(effs)),
        'pooled_eff': pooled_eff,
        'distinct_lineups': distinct_lineups,
        'top6_share': top6_share,
        'top_species_share': float(np.mean(tops)),
    }


def compute_eff5_summary(verdicts: Sequence[dict[str, Any]], *, seed: int) -> dict[str, Any]:
    """Compute exact 5-team effective species (`eff5`) on all readable teams and on legal teams."""
    all_lists: list[list[str]] = []
    legal_lists: list[list[str]] = []
    for v in verdicts:
        team = v.get('team')
        if team is None or len(team) != 6 or any(mon is None for mon in team):
            continue
        sp = sorted(str(mon['species']) for mon in team)
        all_lists.append(sp)
        if v.get('legal'):
            legal_lists.append(sp)
    m_all = species_diversity_metrics(all_lists, seed=seed, subsets=200, size=5)
    m_leg = species_diversity_metrics(legal_lists, seed=seed + 1, subsets=200, size=5)
    return {
        'eff5_all': None if m_all['eff5'] is None else round(float(m_all['eff5']), 4),
        'eff5_all_teams': int(m_all['teams']),
        'top6_share_all': None if m_all['top6_share'] is None else round(float(m_all['top6_share']), 4),
        'eff5_legal': None if m_leg['eff5'] is None else round(float(m_leg['eff5']), 4),
        'eff5_legal_teams': int(m_leg['teams']),
        'top6_share_legal': None if m_leg['top6_share'] is None else round(float(m_leg['top6_share']), 4),
    }


def _slot_metadata(slots: Sequence[diffusion_text.SlotSpan]) -> list[dict[str, Any]]:
    meta: list[dict[str, Any]] = []
    cursor = 0
    for idx, slot in enumerate(slots):
        m = _SLOT_PATH_RE.match(slot.path)
        mon_idx = int(m.group(1)) if m else -1
        sub_idx = int(m.group(3)) if (m and m.group(3) is not None) else None
        sub_name = m.group(4) if (m and m.group(4) is not None) else None
        meta.append({
            'slot_idx': idx,
            'mon_idx': mon_idx,
            'field': slot.field,
            'path': slot.path,
            'sub_idx': sub_idx,
            'sub_name': sub_name,
            'flat_start': cursor,
            'flat_end': cursor + slot.length,
            'length': slot.length,
            'seq_start': slot.first_token,
            'seq_end': slot.first_token + slot.length,
        })
        cursor += slot.length
    return meta


def _safe_mean(vals: Sequence[float]) -> float | None:
    return round(float(np.mean(vals)), 3) if vals else None


def _safe_median(vals: Sequence[float]) -> float | None:
    return round(float(np.median(vals)), 3) if vals else None


def _norm_key(s: str) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(s).lower())


def _compute_field_commit_ranks(
    slot_toks: np.ndarray,
    commit_ranks: np.ndarray,
    meta: Sequence[dict[str, Any]],
    *,
    pad_id: int,
) -> tuple[dict[str, dict[str, float | None]], list[int], dict[str, list[float]]]:
    n_teams, n_toks = commit_ranks.shape
    denom = float(max(n_toks - 1, 1))
    by_all: dict[str, list[float]] = {f: [] for f in FIELD_ORDER}
    by_content: dict[str, list[float]] = {f: [] for f in FIELD_ORDER}
    by_pad: dict[str, list[float]] = {f: [] for f in FIELD_ORDER}
    by_first: dict[str, list[float]] = {f: [] for f in FIELD_ORDER}
    by_last: dict[str, list[float]] = {f: [] for f in FIELD_ORDER}

    for sm in meta:
        f = sm['field']
        if f not in by_all:
            continue
        toks = slot_toks[:, sm['flat_start']:sm['flat_end']]
        ranks = commit_ranks[:, sm['flat_start']:sm['flat_end']]
        is_pad = toks == int(pad_id)
        by_all[f].extend(ranks.ravel().tolist())
        by_content[f].extend(ranks[~is_pad].tolist())
        by_pad[f].extend(ranks[is_pad].tolist())
        by_first[f].extend(ranks[:, 0].tolist())
        for r_idx in range(n_teams):
            non_pad_r = ranks[r_idx][~is_pad[r_idx]]
            if non_pad_r.size > 0:
                by_last[f].append(float(non_pad_r.max()))

    field_ranks: dict[str, dict[str, float | None]] = {}
    for f in FIELD_ORDER:
        mc, mp = _safe_mean(by_content[f]), _safe_mean(by_pad[f])
        field_ranks[f] = {
            'mean_pass_all': _safe_mean(by_all[f]),
            'median_pass_all': _safe_median(by_all[f]),
            'mean_pass_content': mc,
            'median_pass_content': _safe_median(by_content[f]),
            'mean_rank_norm_content': None if mc is None else round(mc / denom, 4),
            'mean_pass_pad': mp,
            'mean_rank_norm_pad': None if mp is None else round(mp / denom, 4),
            'mean_pass_first_tok': _safe_mean(by_first[f]),
            'median_pass_first_tok': _safe_median(by_first[f]),
            'mean_pass_last_content': _safe_mean(by_last[f]),
        }

    pass_grid = list(range(0, n_toks, 20))
    if pass_grid[-1] != n_toks - 1:
        pass_grid.append(n_toks - 1)
    cum_by_field: dict[str, list[float]] = {}
    for f in FIELD_ORDER:
        arr = np.asarray(by_content[f], dtype=np.float64)
        cum_by_field[f] = (
            [round(float((arr <= p).mean()), 4) for p in pass_grid]
            if arr.size > 0 else [0.0 for _ in pass_grid]
        )
    return field_ranks, pass_grid, cum_by_field


def _scan_mon_ordering(
    row_toks: np.ndarray,
    row_ranks: np.ndarray,
    mon_slot_map: dict[str, list[dict[str, Any]]],
    *,
    sp_start: float,
    sp_done: float,
    pad_id: int,
    before_sp_first_num: dict[str, int],
    before_sp_done_num: dict[str, int],
    before_sp_den: dict[str, int],
) -> tuple[int, float | None, list[float], list[float]]:
    non_sp_before = 0
    item_start: float | None = None
    move_starts: list[float] = []
    stat_passes: list[float] = []
    for f in FIELD_ORDER:
        if f == 'species':
            continue
        for sm in mon_slot_map[f]:
            toks = row_toks[sm['flat_start']:sm['flat_end']]
            ranks = row_ranks[sm['flat_start']:sm['flat_end']]
            nonpad_r = ranks[toks != int(pad_id)]
            if f == 'item':
                item_start = float(ranks[0])
            elif f == 'moves':
                move_starts.append(float(ranks[0]))
            elif f == 'statPoints':
                stat_passes.append(float(ranks[0]))
            if nonpad_r.size > 0:
                n_bf = int((nonpad_r < sp_start).sum())
                before_sp_first_num[f] += n_bf
                before_sp_done_num[f] += int((nonpad_r < sp_done).sum())
                before_sp_den[f] += int(nonpad_r.size)
                non_sp_before += n_bf
    return non_sp_before, item_start, move_starts, stat_passes


def _record_mon_moves(
    mon: dict[str, Any],
    row_toks: np.ndarray,
    row_ranks: np.ndarray,
    move_slots: Sequence[dict[str, Any]],
    *,
    sp_start: float,
    sp_done: float,
    pad_id: int,
    regmb_moves: frozenset[str],
    unlearnable_pairs: set[tuple[str, str]],
    move_stats: dict[str, dict[str, Any]],
    unlearnable_examples: collections.Counter[str],
    unknown_move_examples: collections.Counter[str],
) -> None:
    sp_key = _norm_key(mon['species'])
    seen_moves: set[str] = set()
    for mv_i, mv_sm in enumerate(move_slots):
        mv_name = str(mon['moves'][mv_i]).strip() if mv_i < len(mon['moves']) else ''
        if not mv_name:
            continue
        mv_toks = row_toks[mv_sm['flat_start']:mv_sm['flat_end']]
        mv_first = float(row_ranks[mv_sm['flat_start']])
        mv_key = _norm_key(mv_name)
        if mv_key not in regmb_moves:
            bucket = 'unknown_regmb'
            unknown_move_examples[mv_name] += 1
        elif mv_key in seen_moves:
            bucket = 'duplicate_on_mon'
        elif (sp_key, mv_key) in unlearnable_pairs:
            bucket = 'unlearnable_valid'
            unlearnable_examples[f"{mon['species']} -> {mv_name}"] += 1
        else:
            bucket = 'legal'
        seen_moves.add(mv_key)
        st = move_stats[bucket]
        st['count'] += 1
        st['first_pass'].append(mv_first)
        st['before_sp_first'] += int(mv_first < sp_start)
        st['before_sp_done'] += int(mv_first < sp_done)
        st['mid_pad'] += int(esample.has_mid_slot_pad(mv_toks.tolist(), pad_id))


def _record_team_dups(
    team: Sequence[dict[str, Any]],
    row_sp_starts: Sequence[float],
    row_nonsp_before: Sequence[int],
    dup_acc: dict[str, Any],
) -> None:
    by_sp: dict[str, list[int]] = collections.defaultdict(list)
    for m_idx in range(6):
        by_sp[str(team[m_idx]['species'])].append(m_idx)
    has_dup = False
    for sp_name, idxs in by_sp.items():
        if len(idxs) > 1:
            has_dup = True
            ordered = sorted(idxs, key=lambda idx: row_sp_starts[idx])
            first_i = ordered[0]
            for later_i in ordered[1:]:
                dup_acc['counter'][sp_name] += 1
                dup_acc['first'].append(row_sp_starts[first_i])
                dup_acc['second'].append(row_sp_starts[later_i])
                dup_acc['delta'].append(row_sp_starts[later_i] - row_sp_starts[first_i])
                dup_acc['second_nonsp'].append(row_nonsp_before[later_i])
        else:
            dup_acc['nondup_nonsp'].append(row_nonsp_before[idxs[0]])
    if has_dup:
        dup_acc['teams'] += 1


def _parse_unlearnable_pairs(verdict: dict[str, Any]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for err in (verdict.get('showdown_errors') or ()):
        m_cl = _CANT_LEARN_RE.match(str(err).strip())
        if m_cl:
            pairs.add((_norm_key(m_cl.group(1)), _norm_key(m_cl.group(2))))
    return pairs


def compute_trajectory_forensics(
    filled_ids: np.ndarray,
    commit_ranks: np.ndarray,
    slots: Sequence[diffusion_text.SlotSpan],
    verdicts: Sequence[dict[str, Any]],
    *,
    pad_id: int,
    regmb_names: dict[str, frozenset[str]],
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """Compute per-field commit ranks, before-species order rates, duplicate-species and illegal-move forensics."""
    n_teams = commit_ranks.shape[0]
    slot_pos = np.array([p for s in slots for p in range(s.first_token, s.first_token + s.length)], dtype=np.int64)
    slot_toks = filled_ids[:, slot_pos]
    meta = _slot_metadata(slots)
    field_commit_ranks, pass_grid, cum_commit_by_field = _compute_field_commit_ranks(
        slot_toks, commit_ranks, meta, pad_id=pad_id
    )

    mon_slots: list[dict[str, list[dict[str, Any]]]] = [{f: [] for f in FIELD_ORDER} for _ in range(6)]
    for sm in meta:
        if 0 <= sm['mon_idx'] < 6 and sm['field'] in mon_slots[sm['mon_idx']]:
            mon_slots[sm['mon_idx']][sm['field']].append(sm)

    before_sp_first_num = {f: 0 for f in FIELD_ORDER if f != 'species'}
    before_sp_done_num = {f: 0 for f in FIELD_ORDER if f != 'species'}
    before_sp_den = {f: 0 for f in FIELD_ORDER if f != 'species'}
    non_sp_before_counts: list[int] = []
    sorted_sp_starts: list[list[float]] = []
    dup_acc: dict[str, Any] = {
        'teams': 0, 'first': [], 'second': [], 'delta': [],
        'second_nonsp': [], 'nondup_nonsp': [], 'counter': collections.Counter(),
    }
    regmb_moves = regmb_names.get('moves', frozenset())
    move_stats: dict[str, dict[str, Any]] = {
        k: {'count': 0, 'first_pass': [], 'before_sp_first': 0, 'before_sp_done': 0, 'mid_pad': 0}
        for k in ('legal', 'unlearnable_valid', 'unknown_regmb', 'duplicate_on_mon')
    }
    unlearnable_examples: collections.Counter[str] = collections.Counter()
    unknown_move_examples: collections.Counter[str] = collections.Counter()
    per_team_slot_summaries: list[list[dict[str, Any]]] = []

    for row_idx in range(n_teams):
        v = verdicts[row_idx]
        team = v.get('team')
        has_team = team is not None and len(team) == 6 and all(mon is not None for mon in team)
        unlearnable_pairs = _parse_unlearnable_pairs(v)
        row_sp_starts: list[float] = []
        row_nonsp_before: list[int] = []
        row_summaries: list[dict[str, Any]] = []

        for m_idx in range(6):
            sp_sm = mon_slots[m_idx]['species'][0]
            sp_toks = slot_toks[row_idx, sp_sm['flat_start']:sp_sm['flat_end']]
            sp_ranks = commit_ranks[row_idx, sp_sm['flat_start']:sp_sm['flat_end']]
            sp_nonpad = sp_ranks[sp_toks != int(pad_id)]
            sp_start = float(sp_ranks[0])
            sp_done = float(sp_nonpad.max()) if sp_nonpad.size > 0 else sp_start
            row_sp_starts.append(sp_start)

            non_sp_before, item_start, move_starts, stat_passes = _scan_mon_ordering(
                slot_toks[row_idx], commit_ranks[row_idx], mon_slots[m_idx],
                sp_start=sp_start, sp_done=sp_done, pad_id=pad_id,
                before_sp_first_num=before_sp_first_num,
                before_sp_done_num=before_sp_done_num,
                before_sp_den=before_sp_den,
            )
            non_sp_before_counts.append(non_sp_before)
            row_nonsp_before.append(non_sp_before)
            row_summaries.append({
                'slot': m_idx + 1,
                'species': str(team[m_idx]['species']) if has_team else None,
                'species_start_pass': int(sp_start),
                'species_done_pass': int(sp_done),
                'item_start_pass': None if item_start is None else int(item_start),
                'moves_start_passes': [int(x) for x in move_starts],
                'stat_mean_pass': round(float(np.mean(stat_passes)), 1) if stat_passes else None,
                'non_species_content_before_species_start': int(non_sp_before),
            })
            if has_team:
                _record_mon_moves(
                    team[m_idx], slot_toks[row_idx], commit_ranks[row_idx], mon_slots[m_idx]['moves'],
                    sp_start=sp_start, sp_done=sp_done, pad_id=pad_id, regmb_moves=regmb_moves,
                    unlearnable_pairs=unlearnable_pairs, move_stats=move_stats,
                    unlearnable_examples=unlearnable_examples, unknown_move_examples=unknown_move_examples,
                )

        sorted_sp_starts.append(sorted(row_sp_starts))
        per_team_slot_summaries.append(row_summaries)
        if has_team:
            _record_team_dups(team, row_sp_starts, row_nonsp_before, dup_acc)

    before_species_rates = {
        f: {
            'pct_content_before_own_species_first': round(before_sp_first_num[f] / before_sp_den[f], 4)
            if before_sp_den[f] > 0 else None,
            'pct_content_before_own_species_done': round(before_sp_done_num[f] / before_sp_den[f], 4)
            if before_sp_den[f] > 0 else None,
            'content_tokens': int(before_sp_den[f]),
        }
        for f in FIELD_ORDER if f != 'species'
    }
    sorted_sp_arr = np.asarray(sorted_sp_starts, dtype=np.float64)
    mean_species_order_passes = [round(float(sorted_sp_arr[:, j].mean()), 2) for j in range(6)] if sorted_sp_arr.size else []
    move_forensics: dict[str, Any] = {
        bucket: {
            'count': int(st['count']),
            'mean_first_pass': _safe_mean(st['first_pass']),
            'median_first_pass': _safe_median(st['first_pass']),
            'pct_before_species_first': round(st['before_sp_first'] / st['count'], 4) if st['count'] > 0 else None,
            'pct_before_species_done': round(st['before_sp_done'] / st['count'], 4) if st['count'] > 0 else None,
            'mid_slot_pad_rate': round(st['mid_pad'] / st['count'], 4) if st['count'] > 0 else None,
        }
        for bucket, st in move_stats.items()
    }
    move_forensics['top_unlearnable_pairs'] = [[k, c] for k, c in unlearnable_examples.most_common(12)]
    move_forensics['top_unknown_moves'] = [[k, c] for k, c in unknown_move_examples.most_common(12)]
    dup_forensics = {
        'teams_with_dup_species': int(dup_acc['teams']),
        'dup_species_instances': len(dup_acc['second']),
        'first_copy_mean_pass': _safe_mean(dup_acc['first']),
        'second_copy_mean_pass': _safe_mean(dup_acc['second']),
        'delta_pass_mean': _safe_mean(dup_acc['delta']),
        'second_copy_nonsp_before_mean': _safe_mean(dup_acc['second_nonsp']),
        'nondup_slot_nonsp_before_mean': _safe_mean(dup_acc['nondup_nonsp']),
        'top_duplicated_species': [[k, c] for k, c in dup_acc['counter'].most_common(10)],
    }

    forensics = {
        'field_commit_ranks': field_commit_ranks,
        'pass_grid': pass_grid,
        'cum_content_commit_by_field': cum_commit_by_field,
        'before_own_species_rates': before_species_rates,
        'mean_non_species_content_before_own_species_first': _safe_mean(non_sp_before_counts),
        'mean_species_commit_passes_sorted_6': mean_species_order_passes,
        'duplicate_species_forensics': dup_forensics,
        'illegal_move_forensics': move_forensics,
    }
    return forensics, per_team_slot_summaries


def summarize_step_stats(step_stats: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Keep exact early passes (0..15) plus 32 binned averages across the full trajectory."""
    if not step_stats:
        return {'early_passes': [], 'binned_32': []}
    early = list(step_stats[:16])
    n = len(step_stats)
    n_bins = min(32, n)
    edges = np.linspace(0, n, n_bins + 1, dtype=int)
    keys = ('mean_drawn_conf', 'mean_cond_conf', 'mean_uncond_conf', 'mean_top1_agree', 'mean_kl_cond_uncond')
    binned: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            continue
        chunk = step_stats[lo:hi]
        row: dict[str, Any] = {'pass_start': int(chunk[0]['step']), 'pass_end': int(chunk[-1]['step'])}
        for k in keys:
            vals = [float(r[k]) for r in chunk if r.get(k) is not None]
            row[k] = round(float(np.mean(vals)), 5) if vals else None
        binned.append(row)
    return {'early_passes': early, 'binned_32': binned}


@torch.no_grad()
def run_ettin_arm(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    validate: Callable[[str], str | None],
    spec: EttinArmSpec,
    *,
    device: torch.device,
    n_teams: int,
    steps: int,
    seed: int,
    batch_size: int,
    rand_batch_size: int,
    temperature: float,
    use_amp_bf16: bool,
    sparse_masked_only: bool,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]] | None,
    known_train_lineups: set[tuple[str, ...]] | None,
    keep_samples: int,
) -> dict[str, Any]:
    """Run one Pretrained Ettin 17M arm and return full legality, diversity, and trajectory forensics."""
    t0 = time.perf_counter()
    model.eval()
    blank_task = edata.make_blank_all6_task()
    built = diffusion_text.in_place_text(
        blank_task, spec.ask, batcher.tokenizer, edata.TEXT_LIMIT, null_ask=batcher.null_ask
    )
    cond_row = torch.from_numpy(batcher.blank_canvas_ids(spec.ask)).to(device=device)
    need_uncond = (spec.ask is not None and float(spec.guidance) != 1.0) or spec.confidence_source == 'uncond'
    uncond_row = torch.from_numpy(batcher.blank_canvas_ids(None)).to(device=device) if need_uncond else None

    eff_bsz = int(rand_batch_size) if spec.confidence_source == 'random' else int(batch_size)
    all_ids: list[torch.Tensor] = []
    all_ranks: list[torch.Tensor] = []
    chunk_step_stats: list[tuple[int, tuple[dict[str, float | int | None], ...]]] = []

    fork_devs = [] if device.type == 'cpu' else [0]
    with torch.random.fork_rng(devices=fork_devs, device_type=device.type):
        offset = 0
        while offset < int(n_teams):
            bsz = min(eff_bsz, int(n_teams) - offset)
            row_seeds = [int(seed) + offset + i for i in range(bsz)]
            res = esample.sample_ettin_mdlm(
                model,
                cond_row.unsqueeze(0).expand(bsz, -1),
                batcher.slot_indices,
                mask_id=batcher.mask_id,
                canvas_uncond=None if uncond_row is None else uncond_row.unsqueeze(0).expand(bsz, -1),
                guidance=spec.guidance,
                temperature=temperature,
                steps=steps,
                row_seeds=row_seeds,
                use_amp_bf16=use_amp_bf16,
                confidence_source=spec.confidence_source,
                sparse_masked_only=sparse_masked_only,
                collect_step_stats=True,
            )
            all_ids.append(res.ids.cpu())
            all_ranks.append(res.commit_rank.cpu())
            if res.step_stats:
                chunk_step_stats.append((bsz, res.step_stats))
            offset += bsz

    filled_ids = torch.cat(all_ids, dim=0)
    commit_ranks = torch.cat(all_ranks, dim=0)
    filled_np = filled_ids.numpy()
    ranks_np = commit_ranks.numpy()

    verdicts = esample.decode_and_judge_samples(
        filled_np,
        built,
        blank_task,
        batcher.tokenizer,
        validate,
        regmb_names=regmb_names,
        known_train_keys=known_train_keys,
        known_train_lineups=known_train_lineups,
    )
    summary = esample.aggregate_legality_verdicts(verdicts, known_train_lineups=known_train_lineups)
    pad_diag = esample.summarize_pad_diagnostics(filled_ids, commit_ranks, built.slots, pad_id=batcher.pad_id)
    eff5 = compute_eff5_summary(verdicts, seed=seed)
    forensics, slot_summaries = compute_trajectory_forensics(
        filled_np, ranks_np, built.slots, verdicts, pad_id=batcher.pad_id, regmb_names=regmb_names
    )
    merged_steps = esample._merge_chunk_step_stats(chunk_step_stats)

    lc, lt = int(summary['legal_count']), int(summary['legality_teams'])
    ask_bucket_str = 'n/a' if spec.ask is None else f'{batcher._ask_bucket_index(spec.ask) / 100.0:.2f}'
    previews = [
        {
            'idx': idx,
            'seed': int(seed) + idx,
            'legal': bool(v['legal']),
            'reads_as_team': bool(v['reads_as_team']),
            'failed': v['failed'],
            'reasons': list(v.get('reasons') or ()),
            'species': [s['species'] for s in slot_summaries[idx]],
            'slot_commit_summary': slot_summaries[idx],
            'text': v['text'],
        }
        for idx, v in enumerate(verdicts[:keep_samples])
    ]

    dt = round(time.perf_counter() - t0, 1)
    return {
        'arm_id': spec.arm_id,
        'reader_name': spec.reader_name,
        'group': spec.group,
        'ask': spec.ask,
        'ask_header_value': ask_bucket_str,
        'guidance': float(spec.guidance),
        'confidence_source': spec.confidence_source,
        'steps': int(steps),
        'temperature': float(temperature),
        'seed': int(seed),
        'sparse_masked_only': bool(sparse_masked_only),
        'seconds': dt,
        'legal_count': lc,
        'n': lt,
        'legal_rate': round(lc / max(lt, 1), 4),
        'ci95': wilson_ci(lc, lt),
        **summary,
        **eff5,
        'pad_diagnostics': pad_diag,
        'trajectory_forensics': forensics,
        'step_telemetry': summarize_step_stats(merged_steps),
        'sample_previews': previews,
    }


def _gumbel_argmax_bpe_rows(
    logits: torch.Tensor,
    temperature: float,
    row_seeds: Sequence[int],
    step_idx: int,
) -> torch.Tensor:
    if temperature == 0:
        return logits.argmax(-1)
    tiny = torch.finfo(torch.float32).tiny
    out = torch.empty(logits.shape[:-1], dtype=torch.long, device=logits.device)
    for idx, rseed in enumerate(row_seeds):
        seed_val = (int(rseed) * 1_000_003 + int(step_idx) * 9_973) & 0x7FFF_FFFF_FFFF_FFFF
        row_gen = torch.Generator(device=logits.device).manual_seed(seed_val)
        u = torch.rand(logits[idx].shape, generator=row_gen, device=logits.device, dtype=torch.float32)
        u.clamp_(min=tiny).log_().neg_().log_().mul_(-temperature).add_(logits[idx])
        out[idx] = u.argmax(-1)
    return out


@torch.no_grad()
def sample_cls_bpe_confidence(
    model: bmodels.Net84Bpe50k,
    n_teams: int,
    *,
    seq_len: int,
    mask_id: int,
    prefix_ids: Sequence[int],
    device: torch.device,
    ask: float | None,
    guidance: float,
    temperature: float,
    row_seeds: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 1-token/pass confidence-order sampler for `[CLS]`-anchored free-text BPE checkpoints."""
    prefix = tuple(int(p) for p in prefix_ids)
    prefix_len = len(prefix)
    n_steps = seq_len - prefix_len
    x = torch.full((n_teams, seq_len), int(mask_id), dtype=torch.long, device=device)
    if prefix_len > 0:
        x[:, :prefix_len] = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
    commit_rank = torch.full((n_teams, seq_len), -1, dtype=torch.long, device=device)
    use_cfg = ask is not None and float(guidance) != 1.0
    ask_w = torch.full((n_teams,), _NAN if ask is None else float(ask), device=device, dtype=torch.float32)
    null_w = torch.full((n_teams,), _NAN, device=device, dtype=torch.float32)
    row_arange = torch.arange(n_teams, device=device)
    weight = model.lm_head.weight
    bias = model.lm_head.bias

    for step in range(n_steps):
        rem = n_steps - step
        t = torch.full((n_teams,), 1.0 - step / float(n_steps), device=device, dtype=torch.float32)
        still_masked = x == int(mask_id)
        masked_pos = still_masked.nonzero(as_tuple=False)[:, 1].view(n_teams, rem)

        if use_cfg:
            both_x = torch.cat([x, x], dim=0)
            both_t = torch.cat([t, t], dim=0)
            both_w = torch.cat([ask_w, null_w], dim=0)
            h_both = model.forward_hidden(both_x, both_t, both_w)
            idx_exp = masked_pos.unsqueeze(-1).expand(-1, -1, h_both.shape[-1])
            lg_cond = F.linear(h_both[:n_teams].gather(1, idx_exp), weight, bias)
            lg_uncond = F.linear(h_both[n_teams:].gather(1, idx_exp), weight, bias)
        else:
            h_full = model.forward_hidden(x, t, ask_w)
            idx_exp = masked_pos.unsqueeze(-1).expand(-1, -1, h_full.shape[-1])
            lg_cond = F.linear(h_full.gather(1, idx_exp), weight, bias)
            lg_uncond = None

        lp_c = F.log_softmax(lg_cond.float(), dim=-1)
        if lg_uncond is not None:
            lp_u = F.log_softmax(lg_uncond.float(), dim=-1)
            guided = lp_u + float(guidance) * (lp_c - lp_u)
        else:
            guided = lp_c
        guided = guided.clone()
        guided[..., int(mask_id)] = -math.inf

        drawn = _gumbel_argmax_bpe_rows(guided, float(temperature), row_seeds, step)
        drawn_conf = torch.softmax(guided, dim=-1).gather(-1, drawn.unsqueeze(-1)).squeeze(-1)
        best_local = drawn_conf.argmax(dim=1)
        chosen_pos = masked_pos[row_arange, best_local]
        picked_tok = drawn[row_arange, best_local]
        x[row_arange, chosen_pos] = picked_tok
        commit_rank[row_arange, chosen_pos] = step

    return x, commit_rank


def _parse_compact_cls_team(raw_text: str, *, eos_token: str = '[SEP]', cls_token: str | None = '[CLS]') -> list[dict[str, Any]]:
    text = raw_text
    if eos_token:
        cut = text.find(eos_token)
        if cut != -1:
            text = text[:cut]
    text = text.strip()
    if cls_token and text.startswith(cls_token):
        text = text[len(cls_token):]
    return bdata.parse_compact_team(text, eos_token='')


def _categorize_parse_error(err: str | None) -> str:
    if not err:
        return 'ok'
    if 'expected 6 Pokémon lines' in err:
        return err
    if 'expected 9 pipe-delimited fields' in err:
        return 'wrong pipe-delimited field count'
    if 'expected 6 stat points' in err or 'non-integer stat point' in err:
        return 'malformed stat points'
    return err[:80]


@torch.no_grad()
def run_cls_bpe_arm(
    model: bmodels.Net84Bpe50k,
    tokenizer: Any,
    validate: Callable[[str], str | None],
    spec: ClsBpeArmSpec,
    *,
    seq_len: int,
    mask_id: int,
    eos_id: int,
    eos_token: str,
    prefix_ids: Sequence[int],
    cls_token: str | None,
    device: torch.device,
    n_teams: int,
    seed: int,
    batch_size: int,
    temperature: float,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]] | None,
    known_train_lineups: set[tuple[str, ...]] | None,
    keep_samples: int,
) -> dict[str, Any]:
    """Run one comparative arm on a `[CLS]`-anchored free-text BPE checkpoint."""
    t0 = time.perf_counter()
    model.eval()
    all_ids: list[torch.Tensor] = []
    all_ranks: list[torch.Tensor] = []
    fork_devs = [] if device.type == 'cpu' else [0]
    with torch.random.fork_rng(devices=fork_devs, device_type=device.type):
        for offset in range(0, int(n_teams), int(batch_size)):
            bsz = min(int(batch_size), int(n_teams) - offset)
            row_seeds = [int(seed) + offset + i for i in range(bsz)]
            ids, ranks = sample_cls_bpe_confidence(
                model,
                bsz,
                seq_len=seq_len,
                mask_id=mask_id,
                prefix_ids=prefix_ids,
                device=device,
                ask=spec.ask,
                guidance=spec.guidance,
                temperature=temperature,
                row_seeds=row_seeds,
            )
            all_ids.append(ids.cpu())
            all_ranks.append(ranks.cpu())

    filled_ids = torch.cat(all_ids, dim=0)
    commit_ranks = torch.cat(all_ranks, dim=0)
    ids_np = filled_ids.numpy()

    verdicts: list[dict[str, Any]] = []
    parse_err_counter: collections.Counter[str] = collections.Counter()
    previews: list[dict[str, Any]] = []

    for idx, row in enumerate(ids_np):
        raw_text = tokenizer.decode(row.tolist(), skip_special_tokens=False)
        parse_err: str | None = None
        try:
            team = _parse_compact_cls_team(raw_text, eos_token=eos_token, cls_token=cls_token)
        except ValueError as exc:
            team = None
            parse_err = str(exc)
        v = bdata.judge_parsed_team(
            team, parse_error=parse_err, validate=validate,
            regmb_names=regmb_names, known_train_keys=known_train_keys,
        )
        verdicts.append(v)
        if parse_err is not None:
            parse_err_counter[_categorize_parse_error(parse_err)] += 1
        if idx < keep_samples:
            previews.append({
                'idx': idx,
                'seed': int(seed) + idx,
                'legal': bool(v['legal']),
                'reads_as_team': bool(v['reads_as_team']),
                'parse_error': parse_err,
                'failed': v['failed'],
                'reasons': list(v.get('reasons') or ()),
                'eos_count': int((row == eos_id).sum()),
                'raw_text': raw_text,
            })

    summary = esample.aggregate_legality_verdicts(verdicts, known_train_lineups=known_train_lineups)
    parsed_verdicts = [v for v in verdicts if v['reads_as_team']]
    parsed_counts = ipg.rule_counts(parsed_verdicts) if parsed_verdicts else {}
    rule_shares_given_parsed: dict[str, float | None] = {
        rule: (
            round(parsed_counts[rule]['broken'] / parsed_counts[rule]['of'], 4)
            if rule in parsed_counts and parsed_counts[rule]['of'] > 0
            else None
        )
        for rule in ipg.RULES
    }
    eos_diag = bdata.summarize_eos_diagnostics(
        filled_ids[:, len(prefix_ids):], commit_ranks[:, len(prefix_ids):], eos_id=eos_id
    )
    eff5 = compute_eff5_summary(verdicts, seed=seed)
    lc, lt = int(summary['legal_count']), int(summary['legality_teams'])
    n_parsed = len(parsed_verdicts)
    dt = round(time.perf_counter() - t0, 1)

    return {
        'arm_id': spec.arm_id,
        'reader_name': spec.reader_name,
        'ask': spec.ask,
        'guidance': float(spec.guidance),
        'steps': int(seq_len - len(prefix_ids)),
        'temperature': float(temperature),
        'seed': int(seed),
        'seconds': dt,
        'legal_count': lc,
        'n': lt,
        'legal_rate': round(lc / max(lt, 1), 4),
        'ci95': wilson_ci(lc, lt),
        'parsed_count': n_parsed,
        'parsed_rate': round(n_parsed / max(lt, 1), 4),
        'legal_given_parsed': round(lc / n_parsed, 4) if n_parsed > 0 else None,
        'parse_error_counts': [[k, c] for k, c in parse_err_counter.most_common(10)],
        'rule_shares_given_parsed': rule_shares_given_parsed,
        'eos_diagnostics': eos_diag,
        **summary,
        **eff5,
        'sample_previews': previews,
    }


def load_cls_bpe_checkpoint(
    ckpt_path: Path,
    *,
    device: torch.device,
) -> tuple[bmodels.Net84Bpe50k, dict[str, Any]]:
    payload = ckpt_io.load_checkpoint(ckpt_path, trusted_objects=True, map_location='cpu')
    meta = dict(payload.get('meta') or {})
    meta['epoch'] = payload.get('epoch', meta.get('best_epoch'))
    meta['checkpoint_path'] = str(ckpt_path)
    seq_len = int(meta.get('max_seq_len', bdata.MAX_SEQ_LEN))
    sd = payload.get('state_dict') or payload.get('ema') or payload.get('model')
    if sd is None:
        raise KeyError(f'No state_dict found in {ckpt_path}')
    vocab_rows = int(sd['tok_emb.weight'].shape[0])
    model = bmodels.Net84Bpe50k(vocab_size=vocab_rows, max_seq_len=seq_len)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, meta


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Local three-stream & trajectory diagnostic for synced 17M BPE checkpoints (#613).'
    )
    p.add_argument('--ettin-ckpt', action='append', default=[], help='label=/path/to/ettin.pt (repeatable)')
    p.add_argument('--cls-bpe-ckpt', action='append', default=[], help='label=/path/to/cls_bpe.pt (repeatable)')
    p.add_argument('--table', default=None, help='214k .npz table for exact train-copy and novel-lineup checks')
    p.add_argument('--out', required=True, help='Output JSON path (written incrementally after every arm)')
    p.add_argument('--ettin-arms', default=','.join(a.arm_id for a in DEFAULT_ETTIN_ARMS),
                   help='Comma-separated Ettin arm IDs to run')
    p.add_argument('--bpe-arms', default=','.join(a.arm_id for a in DEFAULT_BPE_ARMS),
                   help='Comma-separated CLS-BPE arm IDs to run')
    p.add_argument('--n-teams', type=int, default=DEFAULT_N_TEAMS)
    p.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    p.add_argument('--seed', type=int, default=DEFAULT_SEED)
    p.add_argument('--temperature', type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument('--batch-size', type=int, default=8, help='Batch size for Ettin confidence-order arms')
    p.add_argument('--rand-batch-size', type=int, default=16, help='Batch size for Ettin random-order arms')
    p.add_argument('--bpe-batch-size', type=int, default=16, help='Batch size for CLS-BPE arms')
    p.add_argument('--keep-samples', type=int, default=DEFAULT_KEEP_SAMPLES)
    p.add_argument('--sparse-masked-only', action=argparse.BooleanOptionalAction, default=True,
                   help='Project only remaining masked slots during blank-canvas Ettin sampling (~2x faster)')
    p.add_argument('--resume', action='store_true', help='Skip arms already saved in --out')
    p.add_argument('--device', default='auto')
    p.add_argument('--amp-bf16', action='store_true')
    p.add_argument('--showdown-dir', default=None)
    return p


def _load_or_init_results(out_path: Path, args: argparse.Namespace, device: torch.device, use_amp: bool, table_sha: str | None) -> dict[str, Any]:
    if args.resume and out_path.exists():
        import json
        existing = json.loads(out_path.read_text())
        if isinstance(existing, dict) and 'ettin_checkpoints' in existing and 'cls_bpe_checkpoints' in existing:
            return existing
    return {
        'issue': 613,
        'git_commit': eckpt.collect_provenance()['git_commit'],
        'device': device.type,
        'amp_dtype': 'bfloat16' if use_amp else 'float32',
        'table_path': str(args.table) if args.table else None,
        'table_sha256': table_sha,
        'n_teams': int(args.n_teams),
        'steps': int(args.steps),
        'seed': int(args.seed),
        'temperature': float(args.temperature),
        'sparse_masked_only': bool(args.sparse_masked_only),
        'ettin_checkpoints': {},
        'cls_bpe_checkpoints': {},
    }


def _print_ettin_row(label: str, arm_res: dict[str, Any]) -> None:
    rs = arm_res.get('rule_shares') or {}
    tf = arm_res.get('trajectory_forensics') or {}
    fc = tf.get('field_commit_ranks') or {}
    sp_c = (fc.get('species') or {}).get('mean_pass_content')
    mv_c = (fc.get('moves') or {}).get('mean_pass_content')
    st_c = (fc.get('statPoints') or {}).get('mean_pass_content')
    dup_s = rs.get('species used more than once')
    ill_m = rs.get("move the species can't learn")
    unk_m = rs.get('not a Reg M-B move')
    print(
        f"[{label} | {arm_res['arm_id']}] "
        f"legal={arm_res['legal_count']}/{arm_res['n']} ({arm_res['legal_rate']:.1%}) "
        f"dlu={arm_res['distinct_lineups']}/{arm_res['n']} eff={arm_res['effective_species']:.2f} "
        f"eff5={arm_res['eff5_all']} dupSp={dup_s if dup_s is not None else -1:.1%} "
        f"cantLearn={ill_m if ill_m is not None else -1:.1%} unkMv={unk_m if unk_m is not None else -1:.1%} "
        f"pass(sp/mv/st)={sp_c}/{mv_c}/{st_c} ({arm_res['seconds']:.1f}s)",
        flush=True,
    )


def _print_bpe_row(label: str, arm_res: dict[str, Any]) -> None:
    rs_p = arm_res.get('rule_shares_given_parsed') or {}
    dup_s = rs_p.get('species used more than once')
    print(
        f"[{label} | {arm_res['arm_id']}] "
        f"legal={arm_res['legal_count']}/{arm_res['n']} ({arm_res['legal_rate']:.1%}) "
        f"parsed={arm_res['parsed_count']}/{arm_res['n']} ({arm_res['parsed_rate']:.1%}) "
        f"unrd={arm_res['unreadable_share']:.1%} dlu={arm_res['distinct_lineups']} "
        f"eff={arm_res['effective_species']:.2f} eff5={arm_res['eff5_all']} "
        f"dupSp|parsed={dup_s if dup_s is not None else -1:.1%} ({arm_res['seconds']:.1f}s)",
        flush=True,
    )


def _run_ettin_checkpoints(
    args: argparse.Namespace,
    ettin_specs: Sequence[EttinArmSpec],
    results: dict[str, Any],
    out_path: Path,
    *,
    val: Any,
    vocab: edata.RegMBVocab,
    regmb_names: dict[str, frozenset[str]],
    known_keys: set[tuple[tuple[Any, ...], ...]] | None,
    known_lineups: set[tuple[str, ...]] | None,
    device: torch.device,
    use_amp: bool,
) -> Any:
    tok: Any = None
    batcher: edata.EttinFastBatcher | None = None
    for label, ck_path in parse_labeled_paths(args.ettin_ckpt):
        model, meta = eckpt.load_ema_checkpoint(ck_path, device=device)
        if tok is None:
            tok = eckpt.load_tokenizer(meta['scale'])
        if batcher is None:
            batcher = edata.EttinFastBatcher(tok, vocab)
        ck_entry = results['ettin_checkpoints'].setdefault(label, {'checkpoint': meta, 'arms': {}})
        ck_entry['checkpoint'] = meta
        for spec in ettin_specs:
            if args.resume and spec.arm_id in ck_entry['arms']:
                print(f'[{label} | {spec.arm_id}] skipped (already in {out_path.name})', flush=True)
                continue
            arm_res = run_ettin_arm(
                model, batcher, val, spec,
                device=device, n_teams=int(args.n_teams), steps=int(args.steps), seed=int(args.seed),
                batch_size=int(args.batch_size), rand_batch_size=int(args.rand_batch_size),
                temperature=float(args.temperature), use_amp_bf16=use_amp,
                sparse_masked_only=bool(args.sparse_masked_only), regmb_names=regmb_names,
                known_train_keys=known_keys, known_train_lineups=known_lineups, keep_samples=int(args.keep_samples),
            )
            ck_entry['arms'][spec.arm_id] = arm_res
            eckpt.atomic_write_json(out_path, results)
            _print_ettin_row(label, arm_res)
        del model
        if device.type == 'mps':
            torch.mps.empty_cache()
    return tok


def _run_bpe_checkpoints(
    args: argparse.Namespace,
    bpe_specs: Sequence[ClsBpeArmSpec],
    results: dict[str, Any],
    out_path: Path,
    *,
    tok: Any,
    val: Any,
    regmb_names: dict[str, frozenset[str]],
    known_keys: set[tuple[tuple[Any, ...], ...]] | None,
    known_lineups: set[tuple[str, ...]] | None,
    device: torch.device,
) -> None:
    for label, ck_path in parse_labeled_paths(args.cls_bpe_ckpt):
        model, meta = load_cls_bpe_checkpoint(ck_path, device=device)
        if tok is None:
            tok = eckpt.load_tokenizer('17m')
        eos_token, eos_id = bdata.resolve_eos_token(tok)
        prepend_cls = bool(meta.get('prepend_cls', False))
        cls_token = getattr(tok, 'cls_token', '[CLS]') if prepend_cls else None
        cls_id = int(getattr(tok, 'cls_token_id', ETTIN_CLS_ID)) if prepend_cls else None
        prefix_ids = (cls_id,) if cls_id is not None else ()
        seq_len = int(meta.get('max_seq_len', bdata.MAX_SEQ_LEN))
        mask_id = int((meta.get('model_meta') or {}).get('mask_id', bdata.ETTIN_MASK_ID))

        ck_entry = results['cls_bpe_checkpoints'].setdefault(label, {'checkpoint': meta, 'arms': {}})
        ck_entry['checkpoint'] = meta
        for spec in bpe_specs:
            if args.resume and spec.arm_id in ck_entry['arms']:
                print(f'[{label} | {spec.arm_id}] skipped (already in {out_path.name})', flush=True)
                continue
            arm_res = run_cls_bpe_arm(
                model, tok, val, spec,
                seq_len=seq_len, mask_id=mask_id, eos_id=eos_id, eos_token=eos_token,
                prefix_ids=prefix_ids, cls_token=cls_token, device=device,
                n_teams=int(args.n_teams), seed=int(args.seed), batch_size=int(args.bpe_batch_size),
                temperature=float(args.temperature), regmb_names=regmb_names,
                known_train_keys=known_keys, known_train_lineups=known_lineups, keep_samples=int(args.keep_samples),
            )
            ck_entry['arms'][spec.arm_id] = arm_res
            eckpt.atomic_write_json(out_path, results)
            _print_bpe_row(label, arm_res)
        del model
        if device.type == 'mps':
            torch.mps.empty_cache()


def main(argv: Sequence[str] | None = None) -> None:
    from showdown_validator import Validator

    args = build_arg_parser().parse_args(argv)
    if not args.ettin_ckpt and not args.cls_bpe_ckpt:
        raise SystemExit('Provide at least one --ettin-ckpt or --cls-bpe-ckpt')

    ettin_specs = [_ETTIN_ARM_MAP[s.strip()] for s in args.ettin_arms.split(',') if s.strip()]
    bpe_specs = [_BPE_ARM_MAP[s.strip()] for s in args.bpe_arms.split(',') if s.strip()]
    device = eckpt.resolve_device(args.device)
    use_amp = eckpt.resolve_amp_bf16(bool(args.amp_bf16), device)
    out_path = Path(args.out)

    train_x, table_sha = (None, None)
    if args.table:
        data = edata.load_214k_npz(Path(args.table))
        train_x, table_sha = data['train_x'], str(data['sha256'])

    results = _load_or_init_results(out_path, args, device, use_amp, table_sha)
    regmb_names = ipg.vocabulary()
    vocab = edata.load_regmb_vocab()
    known_keys = team_codec.canonical_team_keys_from_npz(train_x, vocab) if train_x is not None else None
    known_lineups = team_codec.canonical_lineups_from_npz(train_x, vocab) if train_x is not None else None

    val = Validator(showdown=Path(args.showdown_dir) if args.showdown_dir else None)
    try:
        tok = _run_ettin_checkpoints(
            args, ettin_specs, results, out_path,
            val=val, vocab=vocab, regmb_names=regmb_names,
            known_keys=known_keys, known_lineups=known_lineups, device=device, use_amp=use_amp,
        )
        _run_bpe_checkpoints(
            args, bpe_specs, results, out_path,
            tok=tok, val=val, regmb_names=regmb_names,
            known_keys=known_keys, known_lineups=known_lineups, device=device,
        )
    finally:
        val.close()

    eckpt.atomic_write_json(out_path, results)
    print(f'Wrote {out_path}', flush=True)


if __name__ == '__main__':
    main()
