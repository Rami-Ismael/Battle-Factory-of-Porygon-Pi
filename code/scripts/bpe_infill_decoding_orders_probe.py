"""Bidirectional infilling decoding-order probe on Pretrained Ettin 17M (#580).

Tests whether non-left-to-right decoding orders (Confidence, Top-2 probability margin, Lowest
entropy, Position-tempered confidence T=1, Random permutation, Top-2 margin set after species)
beat Left-to-right order on held-out infilling tasks where right-to-left and cross-slot
constraints actually matter:

  Suite A — Reverse-Constraint & Cross-Slot "Pokémon Sudoku" Infilling (heldout51_100 teams):
    1. reverse_species_ability : visible item+moves+stats -> mask species+ability on all 6 slots
    2. late_forced_trap        : Mega Stone holders permuted to late slots [4, 5] (species+ability
                                 masked, Mega Stone+moves visible); early slots [0..3] have
                                 species+ability+item masked (ambiguous). Logs commit-pass delta!
    3. scattered_3mon          : anchors locked at [1, 3, 5] -> mask whole Pokémon at [0, 2, 4]
    4. item_clause_sudoku      : Mega Stone holders at [4, 5], mask all 6 items given species+moves
    5. cross_slot_mixed        : even slots [0,2,4] reverse-infill species+ability; odd slots [1,3,5]
                                 forward-infill item+moves[0..3]

  Suite B — Held-Out Mask Lab 270-Mask Infill Grid (Stage 3a, sort_moves=True):
    All 270 tasks across Items, Abilities, Stat Alignments, Stat Points, Moves, Whole Pokémon,
    batched with per-task `row_seeds` (bit-for-bit identical to batch_size=1).
"""
from __future__ import annotations

import argparse
import copy
import functools
import json
import sqlite3
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPT_DIR.parent / 'src'
for _p in (str(_SCRIPT_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_data as edata
import ettin_mdlm_eval as eeval
import ettin_mdlm_sample as esample
import inplace_prompt_grid as ipg
import masked_diffusion_text as diffusion_text
from showdown_validator import Validator

DEFAULT_CHECKPOINT = Path(
    '/Users/ramiismael/vgc-data/ettin_17m_644_wsd/'
    'enc_mdlm_full_17m_allglobal_wsd/enc_mdlm_full_17m_allglobal_wsd_cooldown.pt'
)
DEFAULT_HELDOUT_DB = Path('/Users/ramiismael/vgc-data/mask_lab_heldout.sqlite')
DEFAULT_OUT_DIR = Path('/Users/ramiismael/vgc-data/bpe_infill_decoding_orders_probe')
DEFAULT_REGMB_DEX = _SCRIPT_DIR.parent / 'data' / 'regmb-dex.json'

SuiteName = Literal['sudoku', 'masklab']
SudokuFamily = Literal[
    'reverse_species_ability',
    'late_forced_trap',
    'scattered_3mon',
    'item_clause_sudoku',
    'cross_slot_mixed',
]
PokemonSlot = dict[str, Any]
TeamSlots = list[PokemonSlot]
ValidateFn = Callable[[str], str | None]


@dataclass(frozen=True)
class HeldoutTeamEntry:
    """One parsed, move-sorted held-out 6-Pokémon team from `heldout51_100`."""

    source_id: str
    team: TeamSlots


@dataclass(frozen=True)
class PreparedInfillTask:
    """Pre-tokenized fixed-width infill canvas paired with its Mask Lab task metadata."""

    orig_idx: int
    task: dict[str, Any]
    built: diffusion_text.InPlaceText
    canvas_ids: list[int]
    spans: list[list[int]]
    n_mask_tokens: int


class InfillRow(TypedDict):
    """Per-task evaluated infilling outcome written to `{suite}_{order}_rows.jsonl`."""

    id: str
    source: str
    task: str
    k: int
    n_mask_tokens: int
    legal: bool
    showdown_accepts: bool
    reads_as_team: bool
    recovered: bool
    slot_exact_rate: float
    rules: dict[str, bool]
    early_mean_pass: float | None
    late_mean_pass: float | None
    filled_species: list[str]
    special_dropped: int


class InfillBucketSummary(TypedDict):
    """Aggregated legality, exact recovery, commit-order, and diversity summary for a task bucket."""

    n: int
    legal_count: int
    legal_share: float
    legal_ci: dict[str, float | int | None]
    showdown_accepts_share: float
    unreadable_share: float
    recovered_share: float
    mean_slot_exact_rate: float
    early_mean_pass: float | None
    late_mean_pass: float | None
    late_before_early_delta: float | None
    eff5_filled: float | None
    distinct_filled_sets: int | None
    rule_shares: dict[str, float | None]


class InfillSuiteSummary(TypedDict):
    """Suite-wide summary plus per-task-family breakdown."""

    overall: InfillBucketSummary
    by_family: dict[str, InfillBucketSummary]


class InfillOrderResult(TypedDict):
    """Stored result block for one `(suite, decoding_order)` arm."""

    order: str
    reader: str
    seconds: float
    n_tasks: int
    summary: InfillSuiteSummary


class InfillProbeConfig(TypedDict):
    """Top-level run provenance stored in `probe_results.json`."""

    checkpoint: str
    checkpoint_sha256: str
    device: str
    batch_size: int
    n_sudoku_teams: int
    seed: int
    orders: list[str]
    suites: list[str]


class InfillProbePayload(TypedDict):
    """Top-level schema for `probe_results.json`."""

    config: InfillProbeConfig
    suites: dict[str, dict[str, InfillOrderResult]]


_CacheGuardKey = Literal['checkpoint_sha256', 'n_sudoku_teams', 'seed']
_CACHE_GUARD_KEYS: tuple[_CacheGuardKey, ...] = ('checkpoint_sha256', 'n_sudoku_teams', 'seed')

DEFAULT_ORDERS: tuple[str, ...] = (
    'left_to_right',
    'confidence',
    'margin',
    'entropy',
    'tempered_confidence_t1',
    'random_perm',
    'species_then_margin',
)

ORDER_LABELS: dict[str, str] = {
    'left_to_right': 'Left-to-right order',
    'confidence': 'Confidence order',
    'margin': 'Top-2 probability margin',
    'entropy': 'Lowest entropy',
    'tempered_confidence_t1': 'Position-tempered confidence, temperature 1',
    'random_perm': 'Random permutation',
    'species_then_margin': 'Top-2 margin set after species',
}

SUDOKU_FAMILY_LABELS: dict[SudokuFamily, str] = {
    'reverse_species_ability': 'Reverse: Moves+Item → Species+Ability (all 6)',
    'late_forced_trap': 'Late-Forced Mega Trap (slots 4–5 forced, 0–3 open)',
    'scattered_3mon': 'Scattered 3 Whole Pokémon (slots 0, 2, 4 masked)',
    'item_clause_sudoku': 'Item Clause Sudoku (all 6 items masked)',
    'cross_slot_mixed': 'Cross-Slot Mixed (even reverse, odd forward)',
}


@functools.lru_cache(maxsize=2)
def _mega_stone_ids(dex_path: Path = DEFAULT_REGMB_DEX) -> frozenset[str]:
    """Load the authoritative Regulation M-B Mega Stone item IDs from `regmb-dex.json`."""
    dex = json.loads(dex_path.read_text(encoding='utf-8'))
    items = dex.get('items', {})
    return frozenset(
        ipg.to_id(meta.get('name') or key)
        for key, meta in items.items()
        if isinstance(meta, Mapping) and meta.get('megaStone') is not None
    )


def _is_mega_stone(item: str | None, *, dex_path: Path = DEFAULT_REGMB_DEX) -> bool:
    """True iff `item` is a Regulation M-B Mega Stone according to `regmb-dex.json`."""
    item_id = ipg.to_id(item or '')
    return bool(item_id) and item_id in _mega_stone_ids(dex_path)


def _permute_mega_late(team: TeamSlots, *, dex_path: Path = DEFAULT_REGMB_DEX) -> TeamSlots:
    """Permute team so up to two Mega Stone holders sit in late slots `[4, 5]` and others in `[0..3]`."""
    mega_idx = [i for i, m in enumerate(team) if _is_mega_stone(m.get('item'), dex_path=dex_path)]
    late_megas = mega_idx[:2]
    early_rest = [i for i in range(len(team)) if i not in late_megas]
    ordered = early_rest + late_megas
    out: TeamSlots = []
    for new_slot, orig_i in enumerate(ordered):
        mon = copy.deepcopy(team[orig_i])
        mon['slot'] = new_slot + 1
        out.append(mon)
    return out


def load_heldout_teams(db_path: Path, n_teams: int) -> list[HeldoutTeamEntry]:
    """Load `n_teams` held-out Regulation M-B teams from `heldout51_100`, moves sorted alphabetically."""
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute(
            """
            SELECT t.team_id, t.paste
            FROM team_set ts JOIN team t ON ts.team_id = t.team_id
            WHERE ts.set_name = 'heldout51_100'
            ORDER BY t.team_id
            """
        ).fetchall()
    finally:
        con.close()

    teams: list[HeldoutTeamEntry] = []
    for tid, paste in rows:
        parsed = ipg.team_from_paste_row({'team': paste})
        if parsed is None or len(parsed) != 6 or any(m is None for m in parsed):
            continue
        clean_team: TeamSlots = [m for m in parsed if m is not None]
        for mon in clean_team:
            mon['moves'] = sorted(mon['moves'], key=lambda s: (s == '', s.lower()))
        teams.append(HeldoutTeamEntry(source_id=f'H{tid}', team=clean_team))
        if len(teams) >= n_teams:
            break
    if len(teams) < n_teams:
        raise ValueError(f'Requested {n_teams} held-out teams, only found {len(teams)} in {db_path}')
    return teams


def _build_masked_task(
    task_id: str,
    source_id: str,
    family: SudokuFamily,
    team: TeamSlots,
    masked_paths: Sequence[str],
    *,
    k: int,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    masked_team: list[Any] = copy.deepcopy(team)
    for p in masked_paths:
        if '.' not in p:
            idx = int(p.split('[')[1].split(']')[0])
            masked_team[idx] = None
        else:
            head, tail = p.split('.', 1)
            idx = int(head.split('[')[1].split(']')[0])
            if '[' in tail:
                fld, sub = tail.split('[', 1)
                sub_i = int(sub.rstrip(']'))
                masked_team[idx][fld][sub_i] = None
            else:
                masked_team[idx][tail] = None
    out: dict[str, Any] = {
        'id': task_id,
        'source': source_id,
        'task': family,
        'k': k,
        'masked_paths': list(masked_paths),
        'masked_team': masked_team,
        'original': copy.deepcopy(team),
    }
    if extra:
        out.update(extra)
    return out


def build_sudoku_tasks(teams: Sequence[HeldoutTeamEntry]) -> list[dict[str, Any]]:
    """Build the 5 bidirectional / reverse-constraint infilling task families across held-out teams."""
    tasks: list[dict[str, Any]] = []
    for entry in teams:
        source_id, team = entry.source_id, entry.team
        mega_late = _permute_mega_late(team)
        n_megas = sum(1 for m in mega_late if _is_mega_stone(m.get('item')))

        # 1. Reverse: Moves + Item + Stats visible -> mask Species + Ability on all 6
        tasks.append(
            _build_masked_task(
                f'sdk_rev_{source_id}', source_id, 'reverse_species_ability', team,
                [f'team[{i}].{f}' for i in range(6) for f in ('species', 'ability')],
                k=6,
            )
        )

        # 2. Late-Forced Mega Trap: slots 4-5 have Mega Stone + moves visible (species+ability masked);
        #    slots 0-3 have moves+stats only (species+ability+item masked).
        trap_paths = (
            [f'team[{i}].{f}' for i in range(4) for f in ('species', 'ability', 'item')]
            + [f'team[{i}].{f}' for i in (4, 5) for f in ('species', 'ability')]
        )
        tasks.append(
            _build_masked_task(
                f'sdk_trap_{source_id}', source_id, 'late_forced_trap', mega_late,
                trap_paths, k=6, extra={'n_megas': n_megas},
            )
        )

        # 3. Scattered 3 Whole Pokémon: lock [1, 3, 5], mask whole Pokémon [0, 2, 4]
        tasks.append(
            _build_masked_task(
                f'sdk_scat_{source_id}', source_id, 'scattered_3mon', team,
                ['team[0]', 'team[2]', 'team[4]'], k=3,
            )
        )

        # 4. Item Clause Sudoku: Mega-eligible holders placed at late slots [4, 5], mask all 6 items
        tasks.append(
            _build_masked_task(
                f'sdk_item_{source_id}', source_id, 'item_clause_sudoku', mega_late,
                [f'team[{i}].item' for i in range(6)], k=6, extra={'n_megas': n_megas},
            )
        )

        # 5. Cross-Slot Mixed: even slots [0,2,4] reverse-infill species+ability;
        #    odd slots [1,3,5] forward-infill item+moves[0..3]
        cross_paths = (
            [f'team[{i}].{f}' for i in (0, 2, 4) for f in ('species', 'ability')]
            + [f'team[{i}].item' for i in (1, 3, 5)]
            + [f'team[{i}].moves[{j}]' for i in (1, 3, 5) for j in range(4)]
        )
        tasks.append(
            _build_masked_task(
                f'sdk_cross_{source_id}', source_id, 'cross_slot_mixed', team,
                cross_paths, k=6,
            )
        )
    return tasks


def _check_or_init_probe_payload(
    results_path: Path,
    expected_config: InfillProbeConfig,
    *,
    force: bool,
) -> InfillProbePayload:
    """Load and validate an existing `probe_results.json` before reusing cached arms, or initialize fresh."""
    if not results_path.exists() or force:
        return {'config': expected_config.copy(), 'suites': {}}

    existing = json.loads(results_path.read_text(encoding='utf-8'))
    prev_cfg = existing.get('config') or {}
    mismatches = {
        k: (prev_cfg.get(k), expected_config[k])
        for k in _CACHE_GUARD_KEYS
        if prev_cfg.get(k) != expected_config[k]
    }
    if mismatches:
        raise ValueError(
            f'Cached probe results at {results_path} do not match active run config '
            f'(pass --force to overwrite): {mismatches}'
        )
    merged_cfg: InfillProbeConfig = {
        **expected_config,
        'orders': list(dict.fromkeys([*prev_cfg.get('orders', []), *expected_config['orders']])),
        'suites': list(dict.fromkeys([*prev_cfg.get('suites', []), *expected_config['suites']])),
    }
    return {
        'config': merged_cfg,
        'suites': dict(existing.get('suites') or {}),
    }


def _eff5_from_species_lists(species_lists: Sequence[Sequence[str]], *, rng_seed: int = 2026) -> float | None:
    """Mean effective species across 5-team draws (mirrors `team_diversity.eff5` on filled Pokémon)."""
    if len(species_lists) < 5:
        return None
    rng = np.random.default_rng(rng_seed)
    n = len(species_lists)
    vals: list[float] = []
    for _ in range(200):
        idx = rng.choice(n, size=5, replace=False)
        counts: Counter[str] = Counter()
        for i in idx:
            counts.update(species_lists[int(i)])
        total = sum(counts.values())
        if total <= 0:
            continue
        probs = np.array(list(counts.values()), dtype=np.float64) / total
        vals.append(float(np.exp(-np.sum(probs * np.log(probs)))))
    return float(np.mean(vals)) if vals else None


def _exact_slot_rate(task: Mapping[str, Any], built: diffusion_text.InPlaceText, values: Sequence[str]) -> float:
    gt_exact = 0
    for slot_val, slot_obj in zip(values, built.slots):
        mi = int(slot_obj.path.split('[')[1].split(']')[0])
        mon_orig = task['original'][mi]
        if '.moves[' in slot_obj.path:
            mj = int(slot_obj.path.split('[')[2].split(']')[0])
            gt = mon_orig['moves'][mj]
        elif '.statPoints.' in slot_obj.path:
            sk = slot_obj.path.split('.')[-1]
            gt = str(mon_orig['statPoints'][sk])
        else:
            fld = slot_obj.path.split('.')[1]
            gt = str(mon_orig[fld])
        if ipg.to_id(slot_val) == ipg.to_id(gt):
            gt_exact += 1
    return gt_exact / max(1, len(built.slots))


def _extract_filled_species(task: Mapping[str, Any], verdict: Mapping[str, Any]) -> list[str]:
    team = verdict.get('team')
    if team is None:
        return []
    out: list[str] = []
    for p in task['masked_paths']:
        if '.' not in p or p.endswith('.species'):
            mi = int(p.split('[')[1].split(']')[0])
            sp_name = team[mi].get('species') or ''
            if sp_name:
                out.append(str(sp_name))
    return out


def _split_commit_ranks(
    spans: Sequence[Sequence[int]],
    row_ranks: Sequence[int],
    pos_to_local: Mapping[int, int],
    early_pos: frozenset[int] | set[int],
    late_pos: frozenset[int] | set[int],
) -> tuple[float | None, float | None]:
    early_ranks: list[int] = []
    late_ranks: list[int] = []
    for sp in spans:
        for p in sp:
            r = row_ranks[pos_to_local[p]]
            if r < 0:
                continue
            if p in early_pos:
                early_ranks.append(r + 1)
            elif p in late_pos:
                late_ranks.append(r + 1)
    return (
        float(np.mean(early_ranks)) if early_ranks else None,
        float(np.mean(late_ranks)) if late_ranks else None,
    )


def _run_batched_infill(
    model: torch.nn.Module,
    tokenizer: Any,
    batcher: edata.EttinFastBatcher,
    tasks: Sequence[dict[str, Any]],
    *,
    decoding_order: str,
    device: torch.device,
    use_amp_bf16: bool,
    batch_size: int,
    seed: int,
    validate: ValidateFn,
    names: Mapping[str, frozenset[str]],
) -> tuple[list[InfillRow], float]:
    """Run arbitrary held-out infill tasks batched by mask count with strict per-task `row_seeds`."""
    mask_id = int(tokenizer.mask_token_id)
    eff_order = esample.validate_decoding_order(decoding_order)
    fixed_order = esample.species_first_local_order(batcher) if eff_order == 'species_first' else None
    stage1_local = (
        esample.species_local_indices(batcher)
        if eff_order in ('species_then_confidence', 'species_then_margin')
        else None
    )

    prepared: list[PreparedInfillTask] = []
    for orig_idx, task in enumerate(tasks):
        built = diffusion_text.in_place_text(
            task, None, tokenizer, edata.TEXT_LIMIT, null_ask=edata.NULL_ASK
        )
        ids, spans, mslots = batcher.infill_canvas(task)
        if [s.path for s in mslots] != [s.path for s in built.slots]:
            raise ValueError(f"{task['id']}: fixed-slot paths do not match in_place_text slots")
        prepared.append(
            PreparedInfillTask(
                orig_idx=orig_idx,
                task=task,
                built=built,
                canvas_ids=ids,
                spans=spans,
                n_mask_tokens=sum(len(sp) for sp in spans),
            )
        )

    pos_to_local = {int(p): i for i, p in enumerate(batcher.slot_indices.tolist())}
    early_pos = frozenset(batcher.slot_positions(mon_indices=(0, 1, 2, 3)))
    late_pos = frozenset(batcher.slot_positions(mon_indices=(4, 5)))

    prepared.sort(key=lambda item: (item.n_mask_tokens, item.orig_idx))
    out_by_idx: dict[int, InfillRow] = {}
    names_dict = dict(names)

    t0 = time.perf_counter()
    for start in range(0, len(prepared), batch_size):
        chunk = prepared[start:start + batch_size]
        max_mask = max(item.n_mask_tokens for item in chunk)
        canvas = torch.tensor([item.canvas_ids for item in chunk], dtype=torch.long, device=device)
        row_seeds = [ipg.mask_seed(seed, str(item.task['id'])) for item in chunk]

        res = esample.sample_ettin_mdlm(
            model,
            canvas,
            batcher.slot_indices,
            mask_id=mask_id,
            canvas_uncond=None,
            guidance=1.0,
            temperature=1.0,
            steps=max_mask,
            row_seeds=row_seeds,
            use_amp_bf16=use_amp_bf16,
            decoding_order=eff_order,
            fixed_order=fixed_order,
            stage1_local_indices=stage1_local,
        )
        ids_cpu = res.ids.cpu().tolist()
        rank_cpu = res.commit_rank.cpu().tolist()
        del res, canvas
        if device.type == 'mps':
            torch.mps.empty_cache()

        for row_i, item in enumerate(chunk):
            values, dropped = ipg.slot_values(tokenizer, ids_cpu[row_i], item.spans)
            verdict = ipg.judge(item.task, item.built, values, validate, names_dict)
            copy_info = ipg.copies(item.task, item.built, values)
            early_mean, late_mean = _split_commit_ranks(
                item.spans, rank_cpu[row_i], pos_to_local, early_pos, late_pos
            )
            out_by_idx[item.orig_idx] = {
                'id': str(item.task['id']),
                'source': str(item.task['source']),
                'task': str(item.task['task']),
                'k': int(item.task['k']),
                'n_mask_tokens': int(item.n_mask_tokens),
                'legal': bool(verdict['legal']),
                'showdown_accepts': bool(verdict['showdown_accepts']),
                'reads_as_team': bool(verdict['reads_as_team']),
                'recovered': bool(copy_info['recovered']),
                'slot_exact_rate': _exact_slot_rate(item.task, item.built, values),
                'rules': dict(verdict['rules']),
                'early_mean_pass': early_mean,
                'late_mean_pass': late_mean,
                'filled_species': _extract_filled_species(item.task, verdict),
                'special_dropped': int(dropped),
            }

    elapsed = time.perf_counter() - t0
    return [out_by_idx[i] for i in range(len(tasks))], elapsed


def _summarize_bucket(rows: Sequence[InfillRow]) -> InfillBucketSummary:
    n = len(rows)
    legal_n = sum(1 for r in rows if r['legal'])
    sd_n = sum(1 for r in rows if r['showdown_accepts'])
    read_n = sum(1 for r in rows if r['reads_as_team'])
    rec_n = sum(1 for r in rows if r['recovered'])
    counts = ipg.rule_counts(cast(Sequence[dict[str, Any]], rows))
    rule_shares: dict[str, float | None] = {
        rule: (counts[rule]['broken'] / counts[rule]['of']) if counts[rule]['of'] > 0 else None
        for rule in ipg.RULES
    }
    early_vals = [r['early_mean_pass'] for r in rows if r['early_mean_pass'] is not None]
    late_vals = [r['late_mean_pass'] for r in rows if r['late_mean_pass'] is not None]
    early_mean = float(np.mean(early_vals)) if early_vals else None
    late_mean = float(np.mean(late_vals)) if late_vals else None
    delta = (early_mean - late_mean) if (early_mean is not None and late_mean is not None) else None

    filled_lists = [r['filled_species'] for r in rows if r['filled_species']]
    eff5_filled = _eff5_from_species_lists(filled_lists) if len(filled_lists) >= 5 else None
    distinct_filled_sets = len({tuple(sorted(x)) for x in filled_lists}) if filled_lists else None

    return {
        'n': n,
        'legal_count': legal_n,
        'legal_share': legal_n / n if n else 0.0,
        'legal_ci': eeval.wilson_ci(legal_n, n),
        'showdown_accepts_share': sd_n / n if n else 0.0,
        'unreadable_share': 1.0 - (read_n / n) if n else 0.0,
        'recovered_share': rec_n / n if n else 0.0,
        'mean_slot_exact_rate': float(np.mean([r['slot_exact_rate'] for r in rows])) if n else 0.0,
        'early_mean_pass': early_mean,
        'late_mean_pass': late_mean,
        'late_before_early_delta': delta,
        'eff5_filled': eff5_filled,
        'distinct_filled_sets': distinct_filled_sets,
        'rule_shares': rule_shares,
    }


def summarize_suite_rows(rows: Sequence[InfillRow]) -> InfillSuiteSummary:
    by_family: dict[str, list[InfillRow]] = {}
    for r in rows:
        by_family.setdefault(str(r['task']), []).append(r)
    return {
        'overall': _summarize_bucket(rows),
        'by_family': {fam: _summarize_bucket(items) for fam, items in sorted(by_family.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Bidirectional infilling decoding-order probe on Ettin 17M (#580).')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--heldout-db', type=Path, default=DEFAULT_HELDOUT_DB)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--n-sudoku-teams', type=int, default=32)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--suites', default='sudoku,masklab', help='Comma-separated: sudoku,masklab')
    parser.add_argument('--orders', default=','.join(DEFAULT_ORDERS))
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    suites = [s.strip() for s in args.suites.split(',') if s.strip()]
    orders = [o.strip() for o in args.orders.split(',') if o.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / 'probe_results.json'

    device = eckpt.resolve_device(args.device)
    model, ckpt_meta = eckpt.load_ema_checkpoint(args.checkpoint, device=device)
    tok = eckpt.load_tokenizer(ckpt_meta['scale'])
    model.eval()
    use_amp = eckpt.resolve_amp_bf16(False, device)
    batcher = edata.EttinFastBatcher(tok)
    names = ipg.vocabulary()

    expected_config: InfillProbeConfig = {
        'checkpoint': str(args.checkpoint),
        'checkpoint_sha256': str(ckpt_meta['checkpoint_sha256']),
        'device': device.type,
        'batch_size': int(args.batch_size),
        'n_sudoku_teams': int(args.n_sudoku_teams),
        'seed': int(args.seed),
        'orders': orders,
        'suites': suites,
    }
    payload = _check_or_init_probe_payload(results_path, expected_config, force=bool(args.force))

    suite_tasks: dict[str, list[dict[str, Any]]] = {}
    if 'sudoku' in suites:
        heldout_teams = load_heldout_teams(args.heldout_db, args.n_sudoku_teams)
        suite_tasks['sudoku'] = build_sudoku_tasks(heldout_teams)
        print(f'Prepared Suite A (sudoku): {len(suite_tasks["sudoku"])} masks across {len(heldout_teams)} held-out teams', flush=True)
    if 'masklab' in suites:
        raw_ml = ipg.grid_tasks()
        suite_tasks['masklab'] = [eeval.sort_task_moves_alphabetically(t) for t in raw_ml]
        print(f'Prepared Suite B (masklab): {len(suite_tasks["masklab"])} held-out Mask Lab masks (sort_moves=True)', flush=True)

    validate = Validator()
    try:
        for suite_name in suites:
            tasks = suite_tasks[suite_name]
            suite_store = payload['suites'].setdefault(suite_name, {})
            for order in orders:
                if order in suite_store and not args.force:
                    ov = suite_store[order]['summary']['overall']
                    print(
                        f'  [cached] {suite_name:8s} | {order:24s} | '
                        f'legal={ov["legal_share"]:.1%} rec={ov["recovered_share"]:.1%} '
                        f'slot_acc={ov["mean_slot_exact_rate"]:.1%}',
                        flush=True,
                    )
                    continue
                print(f'Running {suite_name} | {order} ({len(tasks)} masks, bsz={args.batch_size})...', flush=True)
                rows, elapsed = _run_batched_infill(
                    model, tok, batcher, tasks,
                    decoding_order=order, device=device, use_amp_bf16=use_amp,
                    batch_size=args.batch_size, seed=args.seed, validate=validate, names=names,
                )
                summary = summarize_suite_rows(rows)
                suite_store[order] = {
                    'order': order,
                    'reader': ORDER_LABELS.get(order, order),
                    'seconds': round(elapsed, 2),
                    'n_tasks': len(rows),
                    'summary': summary,
                }
                rows_path = args.out_dir / f'{suite_name}_{order}_rows.jsonl'
                rows_path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
                eckpt.atomic_write_json(results_path, payload)

                ov = summary['overall']
                extra_msg = ''
                if suite_name == 'sudoku' and 'late_forced_trap' in summary['by_family']:
                    tr = summary['by_family']['late_forced_trap']
                    delta = tr['late_before_early_delta']
                    if delta is not None:
                        extra_msg = f' | trap_legal={tr["legal_share"]:.1%} late_before_early={delta:+.1f} passes'
                print(
                    f'  DONE {suite_name:8s} | {order:24s} | '
                    f'legal={ov["legal_share"]:.1%} rec={ov["recovered_share"]:.1%} '
                    f'slot_acc={ov["mean_slot_exact_rate"]:.1%} ({elapsed:.1f}s){extra_msg}',
                    flush=True,
                )
    finally:
        validate.close()

    print('\n=== SUMMARY ===', flush=True)
    for suite_name in suites:
        print(f'\nSuite: {suite_name}', flush=True)
        for order in orders:
            entry = payload['suites'][suite_name][order]
            ov = entry['summary']['overall']
            print(
                f"  {order:24s} | legal={ov['legal_share']*100:5.1f}% | "
                f"slot_exact={ov['mean_slot_exact_rate']*100:5.1f}% | "
                f"rec={ov['recovered_share']*100:5.1f}% | {entry['seconds']:5.1f}s",
                flush=True,
            )


if __name__ == '__main__':
    main()
