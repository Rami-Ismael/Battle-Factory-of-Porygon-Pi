"""Battle-free 3-seed BPE decoding-order legality and diversity probe on both ready frozen BPE checkpoints (#588).

Evaluates all 11 decoding orders on Pretrained Ettin 17M (cooled ep50 Warmup-Stable-Decay, 644-token
fixed-width JSON canvas, 324 passes) and all 8 layout-agnostic decoding orders on Small from-scratch
[EOS]-padded BPE (cooled Warmup-Stable-Decay, 272-token compact text, 272 passes in float32) at both
unguided (g = 1.0) and guided (g = 2.0), strictly without legal Pokémon construction tables
(tables = False, lookahead = False) and without Stat Alignment repair (repair = False), 1 token per
pass, plain carry-over, temperature = 1.0, top_p = 1.0.

Uncertainty-based decoding references cited in code and reports:
  - Kim et al. (ICML 2025, arXiv:2502.06768) & Dream 7B (DreamLM/Dream): top-2 probability margin
    (`margin`, `cond_margin`, `species_then_margin`) and negative entropy (`entropy`, `cond_entropy`).
  - Pynadath & Zhang (2026, Some DLM Design Choices; patrickpynadath1/sddc
    `core/samplers/entropy_bounded.py` & `core/samplers/policies.py`): lowest-entropy unmasking.
  - Olausson et al. (COLM 2026): position-tempered confidence (`tempered_confidence_t1`).

Run with venv-dlm:
    ~/.local/share/vgc-pilot-runtime/venv-dlm/bin/python code/scripts/bpe_decoding_orders_probe588.py preflight
    ~/.local/share/vgc-pilot-runtime/venv-dlm/bin/python code/scripts/bpe_decoding_orders_probe588.py run
    ~/.local/share/vgc-pilot-runtime/venv-dlm/bin/python code/scripts/bpe_decoding_orders_probe588.py report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _SCRIPTS_DIR.parent
_SRC_DIR = _CODE_DIR / 'src'
_REPO_ROOT = _CODE_DIR.parent
for _d in (str(_SCRIPTS_DIR), str(_SRC_DIR), '/tmp/vgc-pilot/src'):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import checkpoints as ckpt_io
import echarts_chart as EC
import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_data as edata
import ettin_mdlm_sample as esamp
import inplace_prompt_grid as ipg
import mask_paste
import masked_diffusion_text as diffusion_text
import net84_bpe_data as bdata
import net84_bpe_models as bmodels
import net84_bpe_train as btrain
import showdown_validator as sv
import team_codec

DEFAULT_ETTIN_CKPT = Path.home() / 'vgc-data/ettin_17m_644_wsd/enc_mdlm_full_17m_allglobal_wsd/enc_mdlm_full_17m_allglobal_wsd_cooldown.pt'
DEFAULT_NET84_BPE_CKPT = Path.home() / 'vgc-data/net84_bpe_594/net84_bpe50k_cls_endpad_wsd/net84_bpe50k_cls_endpad_wsd_cooldown_best.pt'
DEFAULT_TABLE_214K = Path.home() / 'Documents/code/vgc-team-generator-pilot/results/lossdata84_foul_play_ridge_214k.npz'
DEFAULT_OUT_DIR = Path.home() / 'vgc-data/bpe_decoding_orders_probe_588'
DEFAULT_ARTIFACTS_DIR = _REPO_ROOT / 'artifacts/bpe-decoding-orders-probe-588'

ASKS: tuple[tuple[str, float], ...] = (
    ('4/24', 4.0 / 24.0),
    ('10/24', 10.0 / 24.0),
    ('12/24', 12.0 / 24.0),
    ('0.531', 0.531),
    ('16/24', 16.0 / 24.0),
)
SMOKE_ASKS: tuple[tuple[str, float], ...] = (
    ('12/24', 12.0 / 24.0),
    ('0.531', 0.531),
)
SEEDS: tuple[int, ...] = (1, 2, 3)
SMOKE_SEEDS: tuple[int, ...] = (1,)
BASE_ROW_SEED = 20261213

CHECKPOINT_READER_NAMES: dict[str, str] = {
    'ettin17m': 'Pretrained Ettin 17M, all-global WSD cooldown (#580)',
    'net84_bpe': 'Small from-scratch [CLS] + [EOS]-padded BPE, WSD cooldown (#594)',
}

ORDER_SPECS: tuple[dict[str, str], ...] = (
    dict(code='confidence', reader='Confidence order', family='Adaptive (primary control)', scope='both', role='control'),
    dict(code='margin', reader='Top-2 probability margin', family='Uncertainty-based', scope='both', role='contender'),
    dict(code='entropy', reader='Lowest entropy', family='Uncertainty-based', scope='both', role='contender'),
    dict(code='cond_margin', reader='Conditional-decoupled Top-2 probability margin', family='Uncertainty-based (CFG-decoupled)', scope='both', role='contender'),
    dict(code='cond_entropy', reader='Conditional-decoupled Lowest entropy', family='Uncertainty-based (CFG-decoupled)', scope='both', role='contender'),
    dict(code='tempered_confidence_t1', reader='Position-tempered confidence, temperature 1', family='Stochastic adaptive', scope='both', role='contender'),
    dict(code='random_perm', reader='Random permutation', family='Order-free', scope='both', role='baseline'),
    dict(code='left_to_right', reader='Left-to-right order', family='Fixed layout', scope='both', role='baseline'),
    dict(code='species_first', reader='Species-first order', family='Field-structured fixed', scope='ettin17m', role='domain'),
    dict(code='species_then_confidence', reader='Confidence set after species', family='Field-structured + adaptive', scope='ettin17m', role='hybrid'),
    dict(code='species_then_margin', reader='Top-2 margin set after species', family='Field-structured + uncertainty', scope='ettin17m', role='hybrid'),
)
ORDER_BY_CODE: dict[str, dict[str, str]] = {s['code']: s for s in ORDER_SPECS}

# Stat Alignment (nature) definitions matching code/src/alignment.py without importing heavyweight training deps.
NATURE_EFFECT: dict[str, tuple[str | None, str | None]] = {
    'adamant': ('Atk', 'SpA'), 'bold': ('Def', 'Atk'), 'brave': ('Atk', 'Spe'),
    'calm': ('SpD', 'Atk'), 'careful': ('SpD', 'SpA'), 'gentle': ('SpD', 'Def'),
    'hasty': ('Spe', 'Def'), 'impish': ('Def', 'SpA'), 'jolly': ('Spe', 'SpA'),
    'lax': ('Def', 'SpD'), 'lonely': ('Atk', 'Def'), 'mild': ('SpA', 'Def'),
    'modest': ('SpA', 'Atk'), 'naive': ('Spe', 'SpD'), 'naughty': ('Atk', 'SpD'),
    'quiet': ('SpA', 'Spe'), 'rash': ('SpA', 'SpD'), 'relaxed': ('Def', 'Spe'),
    'sassy': ('SpD', 'Spe'), 'timid': ('Spe', 'Atk'),
    'hardy': (None, None), 'docile': (None, None), 'serious': (None, None),
    'bashful': (None, None), 'quirky': (None, None),
}

KEY_RULES_FOR_CHART: tuple[tuple[str, str, str], ...] = (
    ('unreadable_share', 'Unreadable / parse fail', '#111827'),
    ('not a Reg M-B move', 'Unknown move (spliced)', '#dc2626'),
    ('not a Reg M-B species', 'Unknown species', '#ea580c'),
    ('not a Reg M-B item', 'Unknown item', '#f59e0b'),
    ('not a Reg M-B ability', 'Unknown ability', '#eab308'),
    ("move the species can't learn", "Move can't learn", '#7c3aed'),
    ('same move twice on one Pokémon', 'Same move twice', '#2563eb'),
    ('species used more than once', 'Duplicate species', '#0891b2'),
    ('item used more than once', 'Duplicate item', '#0d9488'),
    ('Stat Points over 66', 'Stat Points > 66', '#64748b'),
    ('ability the species can\'t have', "Ability can't have", '#db2777'),
    ('wrong Mega Stone', 'Wrong Mega Stone', '#9333ea'),
)


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _load_move_categories() -> dict[str, str]:
    moves_path = Path('/tmp/vgc-pilot/data/moves.json')
    if not moves_path.exists():
        return {}
    raw = json.loads(moves_path.read_text(encoding='utf-8'))
    cat: dict[str, str] = {}
    for k, v in raw.items():
        c = v.get('category')
        if c:
            cat[ipg.to_id(v.get('name', k))] = str(c)
            cat[ipg.to_id(k)] = str(c)
    return cat


def _build_nature_reference(
    table_path: Path,
    vocab: edata.RegMBVocab,
) -> tuple[dict[str, Counter[str]], set[str], set[tuple[tuple[Any, ...], ...]], set[tuple[str, ...]], np.ndarray]:
    """Load 214k training teams for species-nature modes, exact copy keys, known line-ups, and round-trip rows."""
    raw = np.load(table_path)
    keep = (~raw['all_val']) & np.isfinite(raw['all_W'])
    train_x = np.asarray(raw['all_X'][keep], dtype=np.int64)
    modes: dict[str, Counter[str]] = defaultdict(Counter)
    allowed: set[str] = set()
    sp_itos = vocab.itos['species']
    nat_itos = vocab.itos['nature']
    for s in range(6):
        sp_col = train_x[:, s * 8 + 0]
        nt_col = train_x[:, s * 8 + 7]
        for sp_id, nt_id in zip(sp_col.tolist(), nt_col.tolist(), strict=True):
            if 0 < sp_id < len(sp_itos) and 0 < nt_id < len(nat_itos):
                sp_norm = ipg.to_id(sp_itos[sp_id])
                nt_norm = ipg.to_id(nat_itos[nt_id])
                if sp_norm and nt_norm:
                    modes[sp_norm][nt_norm] += 1
                    allowed.add(nt_norm)
    known_keys = team_codec.canonical_team_keys_from_npz(train_x, vocab)
    known_lineups = team_codec.canonical_lineups_from_npz(train_x, vocab)
    return dict(modes), allowed, known_keys, known_lineups, train_x[:40]


def _alignment_diagnostics_for_mon(
    mon: dict[str, Any],
    move_cats: dict[str, str],
    species_modes: dict[str, Counter[str]],
    allowed_natures: set[str],
) -> tuple[int, int]:
    """Return `(would_repair, fights_moves)` in `{0, 1}` for one Pokémon slot."""
    ph = sp = 0
    for mv in mon.get('moves') or ():
        c = move_cats.get(ipg.to_id(str(mv)))
        if c == 'Physical':
            ph += 1
        elif c == 'Special':
            sp += 1
    nat_norm = ipg.to_id(str(mon.get('nature') or ''))
    up, dn = NATURE_EFFECT.get(nat_norm, (None, None))
    drop_used = (dn == 'Atk' and ph > 0 and ph >= sp) or (dn == 'SpA' and sp > 0 and sp >= ph)
    boost_unused = (up == 'Atk' and ph == 0) or (up == 'SpA' and sp == 0)
    fights = int(drop_used or boost_unused)

    if ph > 0 and sp == 0:
        cands = ['Adamant', 'Jolly', 'Brave']
    elif sp > 0 and ph == 0:
        cands = ['Modest', 'Timid', 'Quiet']
    elif ph > 0 and sp > 0:
        cands = ['Hasty', 'Naive', 'Serious']
    else:
        cands = ['Careful', 'Impish', 'Bold', 'Calm']
    cands = [c for c in cands if ipg.to_id(c) in allowed_natures]
    if not cands:
        return 0, fights
    sp_counts = species_modes.get(ipg.to_id(str(mon.get('species') or '')), Counter())
    repaired = max(cands, key=lambda c: sp_counts.get(ipg.to_id(c), 0))
    return int(ipg.to_id(repaired) != nat_norm), fights


def _alignment_diagnostics_for_team(
    team: mask_paste.Team | None,
    move_cats: dict[str, str],
    species_modes: dict[str, Counter[str]],
    allowed_natures: set[str],
) -> tuple[int, int, int]:
    """Return `(n_mons, would_repair_count, fights_moves_count)` for one parsed 6-Pokémon team."""
    if team is None:
        return 0, 0, 0
    n_mons = would_rep = fights = 0
    for mon in team:
        if mon is None:
            continue
        n_mons += 1
        r, f = _alignment_diagnostics_for_mon(mon, move_cats, species_modes, allowed_natures)
        would_rep += r
        fights += f
    return n_mons, would_rep, fights


def _eff5_from_lineups(lineups: Sequence[tuple[str, ...]], seed: int, subsets: int = 200, size: int = 5) -> float:
    """Mean 5-team effective species (`exp(H)`) over random 5-team subsets without replacement."""
    if not lineups:
        return 0.0
    rng = np.random.default_rng(seed)
    k = min(size, len(lineups))
    vals: list[float] = []
    for _ in range(subsets):
        pick = rng.choice(len(lineups), k, replace=False)
        counts = Counter(sp for idx in pick for sp in lineups[int(idx)])
        total = sum(counts.values())
        if total <= 0:
            continue
        ent = -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)
        vals.append(math.exp(ent))
    return float(np.mean(vals)) if vals else 0.0


def _spearman_rank_corr(a: Sequence[float], b: Sequence[float]) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if len(x) < 2 or len(x) != len(y):
        return 0.0

    def _ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind='mergesort')
        ranks = np.empty_like(v, dtype=np.float64)
        i = 0
        n = len(v)
        while i < n:
            j = i + 1
            while j < n and v[order[j]] == v[order[i]]:
                j += 1
            avg_rank = 0.5 * (i + j - 1)
            ranks[order[i:j]] = avg_rank
            i = j
        return ranks

    rx = _ranks(x)
    ry = _ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if denom <= 0.0:
        return 0.0
    return float((rx * ry).sum() / denom)


def _sync_device(device: torch.device) -> None:
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()


def _arm_key(checkpoint: str, guidance: float, order: str) -> str:
    g_tag = 'g1' if abs(float(guidance) - 1.0) < 1e-6 else f'g{round(guidance)}'
    return f'{checkpoint}:{g_tag}:{order}'


def _orders_for_arm(checkpoint: str, guidance: float, selected_orders: Sequence[str] | None) -> list[str]:
    base = (
        [*esamp.LAYOUT_AGNOSTIC_DECODING_ORDERS, *esamp.FIELD_STRUCTURED_DECODING_ORDERS]
        if checkpoint == 'ettin17m'
        else list(esamp.LAYOUT_AGNOSTIC_DECODING_ORDERS)
    )
    if abs(float(guidance) - 1.0) < 1e-6:
        # At g = 1.0, margin and entropy already score pure unguided p_cond.
        base = [o for o in base if o not in ('cond_margin', 'cond_entropy')]
    if selected_orders is not None:
        sel = set(selected_orders)
        base = [o for o in base if o in sel]
    return base


def _round_trip_preflight(
    sample_rows: np.ndarray,
    vocab: edata.RegMBVocab,
    ettin_batcher: edata.EttinFastBatcher,
    compact_batcher: bdata.CompactBpeBatcher,
    validate: sv.Validator,
) -> dict[str, Any]:
    """Verify 20/20 legal teams round-trip cleanly with repair = False for both BPE layouts."""
    regmb_names = ipg.vocabulary()
    blank_task = edata.make_blank_all6_task()
    built = diffusion_text.in_place_text(
        blank_task, 0.50, ettin_batcher.tokenizer, edata.TEXT_LIMIT, null_ask=ettin_batcher.null_ask,
    )
    ettin_ok = 0
    net84_ok = 0
    checked = 0
    for row in sample_rows:
        if checked >= 20:
            break
        team_orig = edata.decode_team_84(row, vocab)
        paste_orig = mask_paste.team_paste(team_orig)
        if validate(paste_orig) is not None:
            continue
        checked += 1
        key_orig = team_codec.canonical_team_key_from_team(team_orig)

        # 1) Ettin fixed-width JSON canvas round-trip (repair = False)
        batch_e, _, _ = ettin_batcher.assemble(row[None, :], np.array([0.50], dtype=np.float32))
        v_e = esamp.decode_and_judge_samples(
            batch_e.input_ids.numpy(), built, blank_task, ettin_batcher.tokenizer, validate, regmb_names=regmb_names,
        )[0]
        if v_e['legal'] and v_e.get('team') is not None and team_codec.canonical_team_key_from_team(v_e['team']) == key_orig:
            ettin_ok += 1

        # 2) Net84 compact [EOS]-padded BPE round-trip (repair = False)
        ids_b, _ = compact_batcher.encode_batch(row[None, :])
        raw_text = compact_batcher.decode_ids(ids_b[0].tolist())
        v_b = bdata.judge_compact_team(
            raw_text, validate, regmb_names=regmb_names,
            eos_token=compact_batcher.eos_token, cls_token=compact_batcher.cls_token,
        )
        if v_b['legal'] and v_b.get('team') is not None and team_codec.canonical_team_key_from_team(v_b['team']) == key_orig:
            net84_ok += 1

    return {
        'teams_checked': checked,
        'repair': False,
        'ettin17m_matched': ettin_ok,
        'ettin17m_passed': checked == 20 and ettin_ok == 20,
        'net84_bpe_matched': net84_ok,
        'net84_bpe_passed': checked == 20 and net84_ok == 20,
        'passed': checked == 20 and ettin_ok == 20 and net84_ok == 20,
    }


def _build_cell_grid(
    asks: Sequence[tuple[str, float]],
    seeds: Sequence[int],
    teams_per_cell: int,
) -> list[dict[str, Any]]:
    grid: list[dict[str, Any]] = []
    for ask_idx, (ask_label, ask_val) in enumerate(asks):
        for seed in seeds:
            for t_idx in range(teams_per_cell):
                row_seed = BASE_ROW_SEED + ask_idx * 100_000 + seed * 1_000 + t_idx
                grid.append({
                    'ask_label': ask_label,
                    'ask_val': float(ask_val),
                    'seed': int(seed),
                    'team_idx': int(t_idx),
                    'row_seed': int(row_seed),
                })
    return grid


def _ettin_field_timing(
    commit_ranks: np.ndarray,
    batcher: edata.EttinFastBatcher,
) -> dict[str, Any]:
    """Summarize 1-indexed mean commit pass by field type, species completion passes, and 324-slot profile."""
    passes = commit_ranks.astype(np.float64) + 1.0  # [N, 324] in 1..324
    by_field: dict[str, float] = {}
    for field in esamp.SPECIES_FIRST_FIELD_ORDER:
        local = esamp.local_indices_for_positions(batcher.slot_indices, batcher.slot_positions(field=field))
        by_field[field] = float(passes[:, local].mean())
    sp_local = esamp.species_local_indices(batcher)
    sp_passes = np.sort(passes[:, sp_local], axis=1)
    # Also compute when each Pokémon's species span finishes (max pass per mon's species span)
    mon_sp_done = []
    for mon_idx in range(6):
        m_local = esamp.local_indices_for_positions(
            batcher.slot_indices, batcher.slot_positions(mon_indices=(mon_idx,), field='species'),
        )
        mon_sp_done.append(passes[:, m_local].max(axis=1))
    mon_sp_done_arr = np.sort(np.stack(mon_sp_done, axis=1), axis=1)
    return {
        'field_type_mean_pass': by_field,
        'first_species_token_pass': float(sp_passes[:, 0].mean()),
        'last_species_token_pass': float(sp_passes[:, -1].mean()),
        'first_species_complete_pass': float(mon_sp_done_arr[:, 0].mean()),
        'sixth_species_complete_pass': float(mon_sp_done_arr[:, -1].mean()),
        'slot_mean_pass': [round(float(v), 3) for v in passes.mean(axis=0)],
    }


def _net84_position_timing(commit_ranks: np.ndarray, eos_diag: dict[str, Any]) -> dict[str, Any]:
    """Summarize 1-indexed mean commit pass across token quartiles and 272-position profile."""
    passes = commit_ranks.astype(np.float64) + 1.0  # [N, L]
    seq_len = passes.shape[1]
    q = max(1, seq_len // 4)
    return {
        'quartile_mean_pass': {
            'Q1 (0-25%)': float(passes[:, :q].mean()),
            'Q2 (25-50%)': float(passes[:, q:2 * q].mean()),
            'Q3 (50-75%)': float(passes[:, 2 * q:3 * q].mean()),
            'Q4 (75-100%)': float(passes[:, 3 * q:].mean()),
        },
        'mean_content_commit_rank_norm': eos_diag.get('mean_content_commit_rank_norm'),
        'mean_eos_commit_rank_norm': eos_diag.get('mean_eos_commit_rank_norm'),
        'slot_mean_pass': [round(float(v), 3) for v in passes.mean(axis=0)],
    }


def _aggregate_probe_arm(
    checkpoint: str,
    guidance: float,
    order: str,
    grid: Sequence[dict[str, Any]],
    verdicts: Sequence[dict[str, Any]],
    raw_texts: Sequence[str],
    elapsed_sec: float,
    *,
    known_train_lineups: set[tuple[str, ...]],
    move_cats: dict[str, str],
    species_modes: dict[str, Counter[str]],
    allowed_natures: set[str],
    extra_diag: dict[str, Any],
    timing: dict[str, Any],
) -> dict[str, Any]:
    n = len(verdicts)
    summary = esamp.aggregate_legality_verdicts(verdicts, known_train_lineups=known_train_lineups)
    legal_share = summary['legal_count'] / n if n else 0.0

    # Overall lineups & eff5
    readable_lineups = [
        lu for v in verdicts if (lu := esamp._verdict_lineup(v)) is not None
    ]
    legal_lineups = [
        lu for v in verdicts if v['legal'] and (lu := esamp._verdict_lineup(v)) is not None
    ]
    eff5_readable = _eff5_from_lineups(readable_lineups, seed=BASE_ROW_SEED + 1)
    eff5_legal = _eff5_from_lineups(legal_lineups, seed=BASE_ROW_SEED + 2) if legal_lineups else 0.0

    # Stat Alignment diagnostics overall + per-ask
    tot_mons = tot_rep = tot_fight = 0
    by_ask_idx: dict[str, list[int]] = defaultdict(list)
    by_seed_idx: dict[int, list[int]] = defaultdict(list)
    for idx, meta in enumerate(grid):
        by_ask_idx[meta['ask_label']].append(idx)
        by_seed_idx[meta['seed']].append(idx)
        nm, nr, nf = _alignment_diagnostics_for_team(
            verdicts[idx].get('team'), move_cats, species_modes, allowed_natures,
        )
        tot_mons += nm
        tot_rep += nr
        tot_fight += nf

    per_ask: dict[str, dict[str, Any]] = {}
    for ask_label, idxs in by_ask_idx.items():
        sub_v = [verdicts[i] for i in idxs]
        sub_lu = [lu for v in sub_v if (lu := esamp._verdict_lineup(v)) is not None]
        sub_legal_lu = [lu for v in sub_v if v['legal'] and (lu := esamp._verdict_lineup(v)) is not None]
        am = ar = af = 0
        for v in sub_v:
            nm, nr, nf = _alignment_diagnostics_for_team(v.get('team'), move_cats, species_modes, allowed_natures)
            am += nm
            ar += nr
            af += nf
        per_ask[ask_label] = {
            'n': len(sub_v),
            'legal_count': sum(1 for v in sub_v if v['legal']),
            'legal_share': sum(1 for v in sub_v if v['legal']) / max(len(sub_v), 1),
            'unreadable_share': sum(1 for v in sub_v if not v['reads_as_team']) / max(len(sub_v), 1),
            'distinct_lineups': len(set(sub_lu)),
            'distinct_lineups_legal': len(set(sub_legal_lu)),
            'eff5_readable': _eff5_from_lineups(sub_lu, seed=BASE_ROW_SEED + 17),
            'eff5_legal': _eff5_from_lineups(sub_legal_lu, seed=BASE_ROW_SEED + 19) if sub_legal_lu else 0.0,
            'mons_checked': am,
            'would_repair_rate': (ar / am) if am else None,
            'fights_moves_rate': (af / am) if am else None,
        }

    per_seed: dict[str, dict[str, Any]] = {}
    for s_id, idxs in sorted(by_seed_idx.items()):
        sub_v = [verdicts[i] for i in idxs]
        sub_lu = [lu for v in sub_v if (lu := esamp._verdict_lineup(v)) is not None]
        per_seed[str(s_id)] = {
            'n': len(sub_v),
            'legal_count': sum(1 for v in sub_v if v['legal']),
            'legal_share': sum(1 for v in sub_v if v['legal']) / max(len(sub_v), 1),
            'distinct_lineups': len(set(sub_lu)),
            'eff5_readable': _eff5_from_lineups(sub_lu, seed=BASE_ROW_SEED + 31 + s_id),
        }

    # Save 3 eye-read previews (1 at 12/24, 1 at 0.531, 1 at 16/24 when available, else first 3)
    preview_indices: list[int] = []
    for target_ask in ('12/24', '0.531', '16/24'):
        if target_ask in by_ask_idx:
            preview_indices.append(by_ask_idx[target_ask][0])
    if len(preview_indices) < 3:
        for i in range(min(3, n)):
            if i not in preview_indices:
                preview_indices.append(i)
    previews = [
        {
            'ask': grid[i]['ask_label'],
            'seed': grid[i]['seed'],
            'legal': bool(verdicts[i]['legal']),
            'reads_as_team': bool(verdicts[i]['reads_as_team']),
            'failed': verdicts[i].get('failed'),
            'reasons': verdicts[i].get('reasons') or [],
            'raw_text': raw_texts[i],
        }
        for i in preview_indices[:3]
    ]

    spec = ORDER_BY_CODE[order]
    return {
        'arm_key': _arm_key(checkpoint, guidance, order),
        'checkpoint': checkpoint,
        'checkpoint_reader': CHECKPOINT_READER_NAMES[checkpoint],
        'guidance': float(guidance),
        'order': order,
        'reader': spec['reader'],
        'family': spec['family'],
        'role': spec['role'],
        'n_teams': n,
        'legal_count': summary['legal_count'],
        'legal_share': float(legal_share),
        'illegal_share': float(summary['illegal_share']),
        'unreadable_share': float(summary['unreadable_share']),
        'errors_per_team': float(summary['errors_per_team']),
        'copied_share': float(summary['copied_share']),
        'rule_shares': summary['rule_shares'],
        'rejection_reasons': summary['rejection_reasons'],
        'readable_teams': summary['readable_teams'],
        'distinct_lineups': summary['distinct_lineups'],
        'distinct_lineups_legal': summary['distinct_lineups_legal'],
        'distinct_species': summary['distinct_species'],
        'effective_species_pooled': summary['effective_species'],
        'eff5_readable': eff5_readable,
        'eff5_legal': eff5_legal,
        'top_species_share': summary['top_species_share'],
        'top_lineup_share': summary['top_lineup_share'],
        'novel_lineup_share': summary.get('novel_lineup_share'),
        'novel_legal_team_share': summary.get('novel_legal_team_share'),
        'alignment_mons_checked': tot_mons,
        'would_repair_rate': (tot_rep / tot_mons) if tot_mons else None,
        'fights_moves_rate': (tot_fight / tot_mons) if tot_mons else None,
        'per_ask': per_ask,
        'per_seed': per_seed,
        'timing': timing,
        'sample_seconds': round(elapsed_sec, 2),
        'seconds_per_team': round(elapsed_sec / max(n, 1), 3),
        'sample_previews': previews,
        **extra_diag,
    }


def _sample_ettin_arm(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    validate: sv.Validator,
    *,
    device: torch.device,
    guidance: float,
    order: str,
    grid: Sequence[dict[str, Any]],
    batch_size: int,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]],
    known_train_lineups: set[tuple[str, ...]],
    move_cats: dict[str, str],
    species_modes: dict[str, Counter[str]],
    allowed_natures: set[str],
) -> dict[str, Any]:
    blank_task = edata.make_blank_all6_task()
    built_by_ask = {
        label: diffusion_text.in_place_text(
            blank_task, val, batcher.tokenizer, edata.TEXT_LIMIT, null_ask=batcher.null_ask,
        )
        for label, val in {g['ask_label']: g['ask_val'] for g in grid}.items()
    }
    cond_by_ask = {
        label: torch.from_numpy(batcher.blank_canvas_ids(val))
        for label, val in {g['ask_label']: g['ask_val'] for g in grid}.items()
    }
    uncond_row = (
        torch.from_numpy(batcher.blank_canvas_ids(None)).to(device=device)
        if abs(float(guidance) - 1.0) > 1e-6
        else None
    )
    fixed_order = esamp.species_first_local_order(batcher) if order == 'species_first' else None
    stage1_local = esamp.species_local_indices(batcher) if order in ('species_then_confidence', 'species_then_margin') else None

    all_ids: list[torch.Tensor] = []
    all_ranks: list[torch.Tensor] = []
    _sync_device(device)
    t0 = time.perf_counter()
    for offset in range(0, len(grid), batch_size):
        chunk = grid[offset:offset + batch_size]
        bsz = len(chunk)
        cond_batch = torch.stack([cond_by_ask[c['ask_label']] for c in chunk], dim=0).to(device=device)
        uncond_batch = None if uncond_row is None else uncond_row.unsqueeze(0).expand(bsz, -1)
        row_seeds = [c['row_seed'] for c in chunk]
        res = esamp.sample_ettin_mdlm(
            model,
            cond_batch,
            batcher.slot_indices,
            mask_id=batcher.mask_id,
            canvas_uncond=uncond_batch,
            guidance=guidance,
            temperature=1.0,
            steps=len(batcher.slot_indices),
            row_seeds=row_seeds,
            use_amp_bf16=False,
            decoding_order=order,
            fixed_order=fixed_order,
            stage1_local_indices=stage1_local,
            sparse_masked_only=True,
        )
        all_ids.append(res.ids.cpu())
        all_ranks.append(res.commit_rank.cpu())
    _sync_device(device)
    elapsed = time.perf_counter() - t0

    filled_ids = torch.cat(all_ids, dim=0)
    commit_ranks = torch.cat(all_ranks, dim=0)
    filled_np = filled_ids.numpy()

    verdicts: list[dict[str, Any]] = []
    raw_texts: list[str] = []
    for idx, meta in enumerate(grid):
        built = built_by_ask[meta['ask_label']]
        v = esamp.decode_and_judge_samples(
            filled_np[idx:idx + 1], built, blank_task, batcher.tokenizer, validate,
            regmb_names=regmb_names, known_train_keys=known_train_keys, known_train_lineups=known_train_lineups,
        )[0]
        verdicts.append(v)
        raw_texts.append(v['text'])

    pad_diag = esamp.summarize_pad_diagnostics(filled_ids, commit_ranks, batcher.slots, pad_id=batcher.pad_id)
    timing = _ettin_field_timing(commit_ranks.numpy(), batcher)
    extra = {
        'mid_slot_pad_rate': float(pad_diag['mid_slot_pad_rate']),
        'mid_slot_pad_rate_multitoken': float(pad_diag['mid_slot_pad_rate_multitoken']),
        'leading_slot_pad_rate': float(pad_diag['leading_slot_pad_rate']),
        'pad_token_share': float(pad_diag['pad_token_share']),
        'mean_pad_commit_rank_norm': pad_diag['mean_pad_commit_rank_norm'],
        'mean_content_commit_rank_norm': pad_diag['mean_content_commit_rank_norm'],
    }
    return _aggregate_probe_arm(
        'ettin17m', guidance, order, grid, verdicts, raw_texts, elapsed,
        known_train_lineups=known_train_lineups, move_cats=move_cats,
        species_modes=species_modes, allowed_natures=allowed_natures,
        extra_diag=extra, timing=timing,
    )


def _sample_net84_bpe_arm(
    model: bmodels.Net84Bpe50k,
    compact_batcher: bdata.CompactBpeBatcher,
    validate: sv.Validator,
    *,
    device: torch.device,
    guidance: float,
    order: str,
    grid: Sequence[dict[str, Any]],
    batch_size: int,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]],
    known_train_lineups: set[tuple[str, ...]],
    move_cats: dict[str, str],
    species_modes: dict[str, Counter[str]],
    allowed_natures: set[str],
) -> dict[str, Any]:
    all_ids: list[torch.Tensor] = []
    all_ranks: list[torch.Tensor] = []
    _sync_device(device)
    t0 = time.perf_counter()
    for offset in range(0, len(grid), batch_size):
        chunk = grid[offset:offset + batch_size]
        bsz = len(chunk)
        asks_chunk = [c['ask_val'] for c in chunk]
        row_seeds = [c['row_seed'] for c in chunk]
        ids, ranks = btrain.sample_single_head(
            model, bsz,
            seq_len=compact_batcher.max_seq_len,
            mask_id=compact_batcher.mask_id,
            device=device,
            ask=asks_chunk,
            guidance=guidance,
            decoding_order=order,
            temperature=1.0,
            row_seeds=row_seeds,
            prefix_ids=compact_batcher.prefix_ids,
            use_amp_bf16=False,  # float32 per #588 spec
        )
        all_ids.append(ids.cpu())
        all_ranks.append(ranks.cpu())
    _sync_device(device)
    elapsed = time.perf_counter() - t0

    filled_ids = torch.cat(all_ids, dim=0)
    commit_ranks = torch.cat(all_ranks, dim=0)
    ids_np = filled_ids.numpy()

    verdicts: list[dict[str, Any]] = []
    raw_texts: list[str] = []
    for row in ids_np:
        raw_text = compact_batcher.decode_ids(row.tolist())
        v = bdata.judge_compact_team(
            raw_text, validate, regmb_names=regmb_names, known_train_keys=known_train_keys,
            eos_token=compact_batcher.eos_token, cls_token=compact_batcher.cls_token,
        )
        team = v.get('team')
        if team is not None and len(team) == 6 and all(mon is not None for mon in team):
            lu = team_codec.canonical_lineup_from_team(team)
            v['lineup'] = lu
            v['novel_lineup'] = lu not in known_train_lineups
        verdicts.append(v)
        raw_texts.append(raw_text)

    eos_diag = bdata.summarize_eos_diagnostics(
        filled_ids, commit_ranks, eos_id=compact_batcher.eos_id, prefix_len=len(compact_batcher.prefix_ids),
    )
    timing = _net84_position_timing(commit_ranks.numpy(), eos_diag)
    extra = {
        'eos_token_share': float(eos_diag['eos_token_share']),
        'has_eos_share': float(eos_diag['has_eos_share']),
        'mean_first_eos_pos': float(eos_diag['mean_first_eos_pos']),
        'content_after_eos_share': float(eos_diag['content_after_eos_share']),
        'mean_eos_commit_rank_norm': eos_diag['mean_eos_commit_rank_norm'],
        'mean_content_commit_rank_norm': eos_diag['mean_content_commit_rank_norm'],
    }
    return _aggregate_probe_arm(
        'net84_bpe', guidance, order, grid, verdicts, raw_texts, elapsed,
        known_train_lineups=known_train_lineups, move_cats=move_cats,
        species_modes=species_modes, allowed_natures=allowed_natures,
        extra_diag=extra, timing=timing,
    )


def compute_pairwise_spearman(arms: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute pairwise commit-order Spearman rho per `(checkpoint, guidance)` across all probed orders."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order_rank = {s['code']: idx for idx, s in enumerate(ORDER_SPECS)}
    for arm in arms.values():
        g_tag = 'g1' if abs(float(arm['guidance']) - 1.0) < 1e-6 else f"g{round(arm['guidance'])}"
        groups[f"{arm['checkpoint']}:{g_tag}"].append(arm)

    out: dict[str, dict[str, Any]] = {}
    for gkey, items in sorted(groups.items()):
        items_sorted = sorted(items, key=lambda a: order_rank.get(a['order'], 999))
        codes = [a['order'] for a in items_sorted]
        n = len(codes)
        mat = [[1.0] * n for _ in range(n)]
        for i in range(n):
            vi = items_sorted[i]['timing']['slot_mean_pass']
            for j in range(i + 1, n):
                vj = items_sorted[j]['timing']['slot_mean_pass']
                rho = round(_spearman_rank_corr(vi, vj), 4)
                mat[i][j] = mat[j][i] = rho
        out[gkey] = {'codes': codes, 'readers': [ORDER_BY_CODE[c]['reader'] for c in codes], 'spearman': mat}
    return out


def _net84_ckpt_layout(ckpt_path: Path) -> tuple[int, bool]:
    ck = ckpt_io.load_checkpoint(ckpt_path, trusted_objects=True, map_location='cpu')
    meta = ck.get('meta') or {}
    return int(meta.get('max_seq_len', bdata.MAX_SEQ_LEN)), bool(meta.get('prepend_cls', False))


def _run_preflight_only(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    res_path = out_dir / ('probe_results_smoke.json' if args.smoke else 'probe_results.json')
    state: dict[str, Any] = json.loads(res_path.read_text(encoding='utf-8')) if (res_path.exists() and not args.fresh) else {'arms': {}}

    tok = eckpt.load_tokenizer('17m')
    vocab = edata.load_regmb_vocab()
    ettin_batcher = edata.EttinFastBatcher(tok, vocab)
    max_len_b, prepend_cls_b = _net84_ckpt_layout(Path(args.net84_bpe_ckpt))
    compact_batcher = bdata.CompactBpeBatcher(tok, vocab, max_seq_len=max_len_b, prepend_cls=prepend_cls_b)
    _, _, _, _, sample_rows = _build_nature_reference(Path(args.table_214k), vocab)
    val = sv.Validator()
    try:
        rt = _round_trip_preflight(sample_rows, vocab, ettin_batcher, compact_batcher, val)
    finally:
        val.close()

    ettin_p = Path(args.ettin_ckpt)
    net84_p = Path(args.net84_bpe_ckpt)
    table_p = Path(args.table_214k)
    state['preflight'] = {
        'ettin17m_ckpt': str(ettin_p),
        'ettin17m_sha256': _sha256_file(ettin_p) if ettin_p.exists() else None,
        'net84_bpe_ckpt': str(net84_p),
        'net84_bpe_sha256': _sha256_file(net84_p) if net84_p.exists() else None,
        'net84_bpe_max_seq_len': max_len_b,
        'net84_bpe_prepend_cls': prepend_cls_b,
        'table_214k': str(table_p),
        'table_214k_sha256': _sha256_file(table_p) if table_p.exists() else None,
        'round_trip': rt,
        'tables': False,
        'lookahead': False,
        'repair': False,
        'temperature': 1.0,
        'top_p': 1.0,
        'tokens_per_pass': 1,
    }
    _save_json(res_path, state)
    print(f"PREFLIGHT_DONE round_trip={rt} -> {res_path}", flush=True)
    return res_path


def _clear_device_cache(device: torch.device) -> None:
    if device.type == 'mps':
        torch.mps.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()


def _run_ettin_checkpoint_arms(
    args: argparse.Namespace,
    state: dict[str, Any],
    res_path: Path,
    grid: Sequence[dict[str, Any]],
    ettin_batcher: edata.EttinFastBatcher,
    val: sv.Validator,
    *,
    device: torch.device,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]],
    known_train_lineups: set[tuple[str, ...]],
    move_cats: dict[str, str],
    species_modes: dict[str, Counter[str]],
    allowed_natures: set[str],
) -> None:
    todo_e = [
        (g, o)
        for g in args.guidances
        for o in _orders_for_arm('ettin17m', g, args.orders)
        if args.fresh or _arm_key('ettin17m', g, o) not in state['arms']
    ]
    if not todo_e:
        return
    print(f'[ettin17m] Loading checkpoint onto {device} ({len(todo_e)} arms to run)...', flush=True)
    model_e, _ = eckpt.load_ema_checkpoint(args.ettin_ckpt, device=device)
    model_e.eval()
    for g, o in todo_e:
        key = _arm_key('ettin17m', g, o)
        eff_bsz = int(args.batch_size_ettin) if abs(float(g) - 1.0) < 1e-6 else min(int(args.batch_size_ettin), 8)
        arm = _sample_ettin_arm(
            model_e, ettin_batcher, val, device=device, guidance=float(g), order=o,
            grid=grid, batch_size=eff_bsz,
            regmb_names=regmb_names, known_train_keys=known_train_keys,
            known_train_lineups=known_train_lineups, move_cats=move_cats,
            species_modes=species_modes, allowed_natures=allowed_natures,
        )
        state['arms'][key] = arm
        _save_json(res_path, state)
        print(
            f"  {key:38s} legal={arm['legal_share']:5.1%} unrd={arm['unreadable_share']:5.1%} "
            f"eff5={arm['eff5_readable']:5.2f} LU={arm['distinct_lineups']:3d}/{arm['readable_teams']} "
            f"padMid={arm['mid_slot_pad_rate']:4.2%} {arm['sample_seconds']:5.1f}s",
            flush=True,
        )
    del model_e
    _clear_device_cache(device)


def _run_net84_checkpoint_arms(
    args: argparse.Namespace,
    state: dict[str, Any],
    res_path: Path,
    grid: Sequence[dict[str, Any]],
    tok: Any,
    vocab: edata.RegMBVocab,
    val: sv.Validator,
    *,
    device: torch.device,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]],
    known_train_lineups: set[tuple[str, ...]],
    move_cats: dict[str, str],
    species_modes: dict[str, Counter[str]],
    allowed_natures: set[str],
) -> None:
    todo_b = [
        (g, o)
        for g in args.guidances
        for o in _orders_for_arm('net84_bpe', g, args.orders)
        if args.fresh or _arm_key('net84_bpe', g, o) not in state['arms']
    ]
    if not todo_b:
        return
    print(f'[net84_bpe] Loading checkpoint onto {device} ({len(todo_b)} arms to run)...', flush=True)
    ck_b = ckpt_io.load_checkpoint(args.net84_bpe_ckpt, trusted_objects=True, map_location='cpu')
    meta_b = ck_b.get('meta') or {}
    max_len = int(meta_b.get('max_seq_len', bdata.MAX_SEQ_LEN))
    prepend_cls = bool(meta_b.get('prepend_cls', False))
    compact_batcher_b = bdata.CompactBpeBatcher(tok, vocab, max_seq_len=max_len, prepend_cls=prepend_cls)
    model_b = bmodels.Net84Bpe50k(max_seq_len=max_len).to(device)
    model_b.load_state_dict(ck_b['state_dict'], strict=True)
    model_b.eval()
    for g, o in todo_b:
        key = _arm_key('net84_bpe', g, o)
        arm = _sample_net84_bpe_arm(
            model_b, compact_batcher_b, val, device=device, guidance=float(g), order=o,
            grid=grid, batch_size=int(args.batch_size_net84),
            regmb_names=regmb_names, known_train_keys=known_train_keys,
            known_train_lineups=known_train_lineups, move_cats=move_cats,
            species_modes=species_modes, allowed_natures=allowed_natures,
        )
        state['arms'][key] = arm
        _save_json(res_path, state)
        print(
            f"  {key:38s} legal={arm['legal_share']:5.1%} unrd={arm['unreadable_share']:5.1%} "
            f"eff5={arm['eff5_readable']:5.2f} LU={arm['distinct_lineups']:3d}/{arm['readable_teams']} "
            f"eosPos={arm['mean_first_eos_pos']:5.1f} {arm['sample_seconds']:5.1f}s",
            flush=True,
        )
    del model_b
    _clear_device_cache(device)


def run_probe(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    res_path = out_dir / ('probe_results_smoke.json' if args.smoke else 'probe_results.json')
    state: dict[str, Any] = json.loads(res_path.read_text(encoding='utf-8')) if (res_path.exists() and not args.fresh) else {'arms': {}}
    device = btrain.resolve_device(args.device)
    asks = SMOKE_ASKS if args.smoke else ASKS
    seeds = SMOKE_SEEDS if args.smoke else SEEDS
    teams_per_cell = 4 if args.smoke else int(args.teams_per_cell)
    grid = _build_cell_grid(asks, seeds, teams_per_cell)

    tok = eckpt.load_tokenizer('17m')
    vocab = edata.load_regmb_vocab()
    regmb_names = ipg.vocabulary()
    move_cats = _load_move_categories()
    species_modes, allowed_natures, known_train_keys, known_train_lineups, sample_rows = _build_nature_reference(
        Path(args.table_214k), vocab,
    )
    ettin_batcher = edata.EttinFastBatcher(tok, vocab)
    max_len_b, prepend_cls_b = _net84_ckpt_layout(Path(args.net84_bpe_ckpt))
    compact_batcher = bdata.CompactBpeBatcher(tok, vocab, max_seq_len=max_len_b, prepend_cls=prepend_cls_b)

    val = sv.Validator()
    t_all = time.perf_counter()
    try:
        if 'preflight' not in state or args.fresh:
            rt = _round_trip_preflight(sample_rows, vocab, ettin_batcher, compact_batcher, val)
            state['preflight'] = {
                'ettin17m_ckpt': str(args.ettin_ckpt),
                'ettin17m_sha256': _sha256_file(Path(args.ettin_ckpt)),
                'net84_bpe_ckpt': str(args.net84_bpe_ckpt),
                'net84_bpe_sha256': _sha256_file(Path(args.net84_bpe_ckpt)),
                'net84_bpe_max_seq_len': max_len_b,
                'net84_bpe_prepend_cls': prepend_cls_b,
                'table_214k': str(args.table_214k),
                'table_214k_sha256': _sha256_file(Path(args.table_214k)),
                'device': str(device),
                'round_trip': rt,
                'tables': False,
                'lookahead': False,
                'repair': False,
                'temperature': 1.0,
                'top_p': 1.0,
                'tokens_per_pass': 1,
            }
            print(
                f"[preflight] round_trip passed={rt['passed']} "
                f"(ettin={rt['ettin17m_matched']}/20, net84_bpe={rt['net84_bpe_matched']}/20)",
                flush=True,
            )
            if not rt['passed']:
                raise RuntimeError(f'Round-trip preflight failed: {rt}')
            _save_json(res_path, state)

        state['config'] = {
            'asks': [[lbl, val_f] for lbl, val_f in asks],
            'seeds': list(seeds),
            'teams_per_cell': teams_per_cell,
            'teams_per_arm': len(grid),
            'guidances': [float(g) for g in args.guidances],
            'checkpoints': list(args.checkpoints),
            'device': str(device),
            'smoke': bool(args.smoke),
        }

        if 'ettin17m' in args.checkpoints:
            _run_ettin_checkpoint_arms(
                args, state, res_path, grid, ettin_batcher, val,
                device=device, regmb_names=regmb_names, known_train_keys=known_train_keys,
                known_train_lineups=known_train_lineups, move_cats=move_cats,
                species_modes=species_modes, allowed_natures=allowed_natures,
            )
        if 'net84_bpe' in args.checkpoints:
            _run_net84_checkpoint_arms(
                args, state, res_path, grid, tok, vocab, val,
                device=device, regmb_names=regmb_names, known_train_keys=known_train_keys,
                known_train_lineups=known_train_lineups, move_cats=move_cats,
                species_modes=species_modes, allowed_natures=allowed_natures,
            )

        state['pairwise_spearman'] = compute_pairwise_spearman(state['arms'])
        state['total_wall_seconds'] = round(time.perf_counter() - t_all, 1)
        _save_json(res_path, state)
    finally:
        val.close()
    print(f'PROBE_RUN_DONE ({time.perf_counter() - t_all:.1f}s) -> {res_path}', flush=True)
    return res_path


# ---------------------------------------------------------------------------
# ECharts Figures & Markdown Report
# ---------------------------------------------------------------------------

def _fmt_pct(val: float | None) -> str:
    return '—' if val is None else f'{val * 100:.1f}%'


def _insupport_and_highwin(a: dict[str, Any]) -> tuple[float, float, float, int, int]:
    pa = a.get('per_ask') or {}
    in_asks = [k for k in ('4/24', '10/24', '12/24', '0.531') if k in pa]
    n_in = sum(pa[k]['n'] for k in in_asks)
    leg_in = sum(pa[k]['legal_count'] for k in in_asks) / max(n_in, 1)
    hw_asks = [k for k in ('12/24', '0.531') if k in pa]
    n_hw = sum(pa[k]['n'] for k in hw_asks)
    leg_hw = sum(pa[k]['legal_count'] for k in hw_asks) / max(n_hw, 1)
    eff_hw = float(np.mean([pa[k]['eff5_readable'] for k in hw_asks])) if hw_asks else 0.0
    lu12 = int(pa['12/24']['distinct_lineups']) if '12/24' in pa else 0
    lu53 = int(pa['0.531']['distinct_lineups']) if '0.531' in pa else 0
    return leg_in, leg_hw, eff_hw, lu12, lu53


def _chart_legality_vs_diversity_ckpt(data: dict[str, Any], ckpt: str, fig_dirs: Sequence[Path]) -> None:
    arms = [a for a in data['arms'].values() if a['checkpoint'] == ckpt]
    if not arms:
        return
    by_g1 = {a['order']: a for a in arms if abs(a['guidance'] - 1.0) < 1e-6}
    by_g2 = {a['order']: a for a in arms if abs(a['guidance'] - 2.0) < 1e-6}
    n_teams = arms[0]['n_teams']
    use_hw = ckpt == 'ettin17m'

    def _pt(a: dict[str, Any]) -> dict[str, Any]:
        leg_in, leg_hw, eff_hw, lu12, lu53 = _insupport_and_highwin(a)
        x_val = round(leg_hw * 100.0, 1) if use_hw else round(a['legal_share'] * 100.0, 1)
        y_val = round(eff_hw, 2) if use_hw else round(a['eff5_readable'], 2)
        return {
            'value': [x_val, y_val],
            'name': a['reader'],
            'code': a['order'],
            'guidance': a['guidance'],
            'leg5': round(a['legal_share'] * 100.0, 1),
            'leg4': round(leg_in * 100.0, 1),
            'leg_hw': round(leg_hw * 100.0, 1),
            'eff5_all': round(a['eff5_readable'], 2),
            'eff5_hw': round(eff_hw, 2),
            'unreadable': round(a['unreadable_share'] * 100.0, 1),
            'lu': a['distinct_lineups'],
            'lu_hw': f'{lu12}/{lu53}',
            'readable': a['readable_teams'],
            'copy': round(a['copied_share'] * 100.0, 1),
            'fights': None if a['fights_moves_rate'] is None else round(a['fights_moves_rate'] * 100.0, 1),
        }

    series: list[dict[str, Any]] = []
    for order in by_g1:
        if order in by_g2:
            p1, p2 = _pt(by_g1[order]), _pt(by_g2[order])
            series.append({
                'type': 'line',
                'name': 'CFG shift (g=1 → g=2)',
                'color': '#94a3b8',
                'symbol': 'none',
                'silent': True,
                'tooltip': {'show': False},
                'lineStyle': {'width': 1.2, 'type': 'dashed', 'opacity': 0.55},
                'data': [p1['value'], p2['value']],
            })

    series.append({
        'type': 'scatter',
        'name': 'Unguided (g = 1.0)',
        'color': '#2563eb',
        'symbol': 'circle',
        'symbolSize': 13,
        'itemStyle': {'borderColor': '#ffffff', 'borderWidth': 1.5},
        'emphasis': {'focus': 'series'},
        'label': {'show': True, 'position': 'top', 'distance': 6, 'fontSize': 10, 'formatter': 'js:p => p.data.name'},
        'data': [_pt(a) for a in by_g1.values()],
        'markLine': {
            'silent': True,
            'symbol': 'none',
            'lineStyle': {'type': 'dashed', 'color': '#059669', 'width': 1.5},
            'data': [{'xAxis': 50, 'label': {'formatter': '50% first-try legality bar', 'position': 'insideEndTop'}}],
        },
    })
    series.append({
        'type': 'scatter',
        'name': 'Guided (g = 2.0)',
        'color': '#dc2626',
        'symbol': 'diamond',
        'symbolSize': 14,
        'itemStyle': {'borderColor': '#ffffff', 'borderWidth': 1.5},
        'emphasis': {'focus': 'series'},
        'label': {'show': True, 'position': 'bottom', 'distance': 6, 'fontSize': 10, 'formatter': 'js:p => p.data.name'},
        'data': [_pt(a) for a in by_g2.values()],
    })

    all_pts = [_pt(a) for a in arms]
    x_max = max(60.0, min(105.0, max(p['value'][0] for p in all_pts) + 8.0))
    y_max = max(14.0, max(p['value'][1] for p in all_pts) + 2.5)
    x_label = (
        'High-win competitive band (12/24 & 0.531) first-try Showdown legality (%)'
        if use_hw
        else f'First-try Showdown legality ({n_teams} draws across 5 asks, %)'
    )
    y_label = (
        'High-win 5-team effective species (mean eff5 on 12/24 & 0.531)'
        if use_hw
        else '5-team effective species (eff5, readable teams)'
    )
    opt = {
        'grid': {'left': 64, 'right': 32, 'top': 72, 'bottom': 56},
        'legend': {'top': 0, 'data': ['Unguided (g = 1.0)', 'Guided (g = 2.0)']},
        'dataZoom': [{'type': 'inside', 'xAxisIndex': 0}, {'type': 'inside', 'yAxisIndex': 0}],
        'tooltip': {
            'trigger': 'item',
            'formatter': (
                "js:p => p.data.name + ' (' + p.data.code + ', g=' + p.data.guidance.toFixed(1) + ')'"
                "+ '<br>High-win (12/24 & 0.531) legal: ' + p.data.leg_hw + '% · eff5: ' + p.data.eff5_hw + ' · LU (12/24 / 0.531): ' + p.data.lu_hw"
                "+ '<br>In-support 4-ask legal: ' + p.data.leg4 + '% · 5-ask pooled legal: ' + p.data.leg5 + '% · Unreadable (5-ask): ' + p.data.unreadable + '%'"
                "+ '<br>Overall distinct line-ups: ' + p.data.lu + '/' + p.data.readable + ' · Pooled eff5: ' + p.data.eff5_all"
                "+ '<br>Exact 214k copies: ' + p.data.copy + '% · Stat Alignment fights moves: ' + (p.data.fights === null ? '—' : p.data.fights + '%')"
            ),
        },
        'xAxis': {'type': 'value', 'min': 0, 'max': round(x_max, 0), 'name': x_label, 'nameLocation': 'middle', 'nameGap': 34},
        'yAxis': {'type': 'value', 'min': 0, 'max': round(y_max, 1), 'name': y_label, 'nameLocation': 'middle', 'nameGap': 44},
        'series': series,
        'animation': False,
    }
    title = f'{CHECKPOINT_READER_NAMES[ckpt]}: legality versus 5-team effective species across decoding orders'
    sub = (
        f'Upper-right is higher legality and higher diversity ({n_teams} draws/arm across 5 asks × 3 seeds). '
        + ('Plotted on the competitive high-win band (12/24 & 0.531) because 16/24 (0.67) exceeds Ettin\'s 214k text-header ceiling (0.654).' if use_hw else 'Dashed lines link g = 1.0 (blue) to g = 2.0 (red).')
    )
    note = 'Tables off (tables = False, lookahead = False), Stat Alignment repair off (repair = False), 1 token per pass, temperature = 1.0, top_p = 1.0. Hover any point for full 5-ask, 4-ask, and high-win stats; scroll to zoom.'
    for d in fig_dirs:
        EC.write_chart(opt, Path(d) / f'{ckpt}_legality_vs_diversity.html', title=title, subtitle=sub, note=note, height=500)


def _chart_rule_violations(data: dict[str, Any], fig_dirs: Sequence[Path]) -> None:
    arms = sorted(
        data['arms'].values(),
        key=lambda a: (a['checkpoint'], -a['guidance'], -a['legal_share']),
    )
    if not arms:
        return
    labels = [
        f"{'Ettin 17M' if a['checkpoint'] == 'ettin17m' else 'Net84 BPE'} · g={a['guidance']:.0f} · {a['reader']}"
        for a in reversed(arms)
    ]
    series = []
    for key, short_name, color in KEY_RULES_FOR_CHART:
        vals = []
        for a in reversed(arms):
            if key == 'unreadable_share':
                vals.append(round(a['unreadable_share'] * 100.0, 2))
            else:
                v = (a.get('rule_shares') or {}).get(key)
                vals.append(0.0 if v is None else round(float(v) * 100.0, 2))
        series.append({
            'type': 'bar',
            'name': short_name,
            'stack': 'rules',
            'color': color,
            'emphasis': {'focus': 'series'},
            'data': vals,
        })

    opt = {
        'grid': {'left': 370, 'right': 28, 'top': 96, 'bottom': 52},
        'legend': {'top': 0, 'type': 'scroll'},
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'shadow'}, 'valueFormatter': "js:v => v.toFixed(1) + '%'"},
        'xAxis': {'type': 'value', 'name': 'Sum of rule-violation shares across first-try draws (%)', 'nameLocation': 'middle', 'nameGap': 32},
        'yAxis': {'type': 'category', 'data': labels, 'axisLabel': {'fontSize': 10}},
        'series': series,
        'animation': False,
    }
    for d in fig_dirs:
        EC.write_chart(
            opt,
            Path(d) / 'rule_violations_comparison.html',
            title='Rule-by-rule violation breakdown across both BPE checkpoints and decoding orders',
            subtitle='Each segment is the share of draws breaking that rule (teams can break multiple rules). Sorted by checkpoint, guidance, and first-try legality.',
            note='Unreadable/parse failures are measured over all draws; individual Reg M-B and Showdown rules follow inplace_prompt_grid.RULES.',
            height=max(560, 22 * len(arms) + 150),
        )


def _chart_ettin_field_timing(data: dict[str, Any], fig_dirs: Sequence[Path]) -> None:
    arms = [a for a in data['arms'].values() if a['checkpoint'] == 'ettin17m' and abs(a['guidance'] - 2.0) < 1e-6]
    if not arms:
        arms = [a for a in data['arms'].values() if a['checkpoint'] == 'ettin17m']
    if not arms:
        return
    arms = sorted(arms, key=lambda a: -a['legal_share'])
    names = [a['reader'] for a in reversed(arms)]
    ft_colors = {
        'species': '#2563eb',
        'ability': '#7c3aed',
        'item': '#db2777',
        'moves': '#059669',
        'nature': '#d97706',
        'statPoints': '#64748b',
    }
    ft_labels = {
        'species': 'Species',
        'ability': 'Ability',
        'item': 'Item',
        'moves': 'Moves',
        'nature': 'Stat Alignment',
        'statPoints': 'Stat Points',
    }
    series = [
        {
            'type': 'scatter',
            'name': ft_labels[f],
            'color': ft_colors[f],
            'symbolSize': 11,
            'emphasis': {'focus': 'series'},
            'data': [[round(a['timing']['field_type_mean_pass'][f], 1), idx] for idx, a in enumerate(reversed(arms))],
        }
        for f in esamp.SPECIES_FIRST_FIELD_ORDER
    ]
    series.append({
        'type': 'scatter',
        'name': '6th species complete',
        'color': '#0b0b0b',
        'symbol': 'diamond',
        'symbolSize': 10,
        'emphasis': {'focus': 'series'},
        'data': [[round(a['timing']['sixth_species_complete_pass'], 1), idx] for idx, a in enumerate(reversed(arms))],
    })
    opt = {
        'grid': {'left': 310, 'right': 28, 'top': 64, 'bottom': 52},
        'legend': {'top': 0},
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'shadow'}, 'valueFormatter': "js:v => 'Pass ' + (Array.isArray(v) ? v[0] : v)"},
        'xAxis': {'type': 'value', 'min': 1, 'max': 324, 'name': 'Mean commit pass (1 = first token committed, 324 = last token committed)', 'nameLocation': 'middle', 'nameGap': 32},
        'yAxis': {'type': 'category', 'data': names, 'axisLabel': {'fontSize': 11}},
        'series': series,
        'animation': False,
    }
    for d in fig_dirs:
        EC.write_chart(
            opt,
            Path(d) / 'ettin17m_field_timing.html',
            title='Pretrained Ettin 17M (g = 2.0): mean commit pass by field type across all 11 decoding orders',
            subtitle='Each dot is the mean commit pass across all BPE tokens in that field type; black diamond marks when all 6 species spans finish.',
            note='Fixed-width 644-token JSON canvas with 324 maskable value tokens (1 token per pass, 324 passes).',
            height=480,
        )


def _chart_pairwise_spearman(data: dict[str, Any], fig_dirs: Sequence[Path]) -> None:
    sim_all = data.get('pairwise_spearman') or {}
    for gkey, title_part in (
        ('ettin17m:g2', 'Pretrained Ettin 17M (g = 2.0, 324 value tokens)'),
        ('net84_bpe:g2', 'Small from-scratch [EOS]-padded BPE (g = 2.0, 272 tokens)'),
    ):
        sim = sim_all.get(gkey)
        if not sim:
            continue
        labels = sim['readers']
        rho = sim['spearman']
        cells = [[j, i, round(rho[i][j], 2)] for i in range(len(labels)) for j in range(len(labels))]
        opt = {
            'grid': {'left': 300, 'right': 72, 'top': 28, 'bottom': 200},
            'tooltip': {'position': 'top', 'formatter': "js:p => p.name + '<br>Spearman rho: ' + p.data.value[2].toFixed(2)"},
            'xAxis': {'type': 'category', 'data': labels, 'axisLabel': {'rotate': 38, 'fontSize': 10}},
            'yAxis': {'type': 'category', 'data': labels, 'axisLabel': {'fontSize': 10}},
            'visualMap': {
                'dimension': 2, 'min': -1, 'max': 1, 'calculable': True, 'orient': 'vertical', 'right': 8, 'top': 'middle',
                'inRange': {'color': ['#2563eb', '#f8fafc', '#dc2626']},
            },
            'series': [{
                'type': 'heatmap',
                'name': 'Commit-order Spearman rho',
                'data': [{'value': c, 'name': f'{labels[c[1]]} vs. {labels[c[0]]}'} for c in cells],
                'label': {'show': True, 'fontSize': 9, 'color': '#111827', 'formatter': 'js:p => p.data.value[2].toFixed(2)'},
                'emphasis': {'itemStyle': {'shadowBlur': 8, 'shadowColor': 'rgba(0,0,0,0.35)'}},
            }],
            'animation': False,
        }
        fname = f"pairwise_commit_spearman_{gkey.replace(':', '_')}.html"
        for d in fig_dirs:
            EC.write_chart(
                opt,
                Path(d) / fname,
                title=f'Pairwise commit-order Spearman correlation: {title_part}',
                subtitle='Cell value is Spearman rho between two orders\' mean per-position commit passes (+1 = identical order, -1 = reversed).',
                note='Random permutation mean commit passes are nearly flat across positions so its pairwise rho reflects small-sample tie noise.',
                height=620,
            )


def format_summary_markdown(data: dict[str, Any]) -> str:
    cfg = data.get('config') or {}
    n_teams = cfg.get('teams_per_arm', 0)
    lines = [
        '# BPE Decoding-Order Legality and Diversity Probe (#588)',
        '',
        f'*Shared by every arm: 1 token per pass, plain carry-over, `temperature = 1.0`, `top_p = 1.0`, `tables = False`, `lookahead = False`, `repair = False`, {n_teams} draws per `(checkpoint, order, guidance)` across {len(cfg.get("asks") or [])} asks × {len(cfg.get("seeds") or [])} seeds.*',
        '',
    ]
    for ckpt in ('ettin17m', 'net84_bpe'):
        for g in (1.0, 2.0):
            subset = [
                a for a in data['arms'].values()
                if a['checkpoint'] == ckpt and abs(a['guidance'] - g) < 1e-6
            ]
            if not subset:
                continue
            subset.sort(key=lambda a: (-a['legal_share'], -a['eff5_readable']))
            g_label = 'unguided (`g = 1.0`)' if g == 1.0 else 'guided (`g = 2.0`)'
            extra_col = 'Mid-slot `[PAD]`' if ckpt == 'ettin17m' else 'First `[EOS]` pos'
            lines += [
                f'## {CHECKPOINT_READER_NAMES[ckpt]} — {g_label}',
                '',
                f'| Decoding order | Code ID | 5-ask legal | 4-ask in-support legal | High-win (12/24 & 0.531) legal | Unreadable | Err / team | Distinct LU (12/24 / 0.531) | 5-team eff. species (high-win) | 214k copies | Stat Align fights moves (would repair) | {extra_col} | Sec / arm |',
                '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            ]
            for a in subset:
                leg_in, leg_hw, eff_hw, lu12, lu53 = _insupport_and_highwin(a)
                extra_val = (
                    f"{a['mid_slot_pad_rate'] * 100:.2f}%"
                    if ckpt == 'ettin17m'
                    else f"{a['mean_first_eos_pos']:.1f}"
                )
                align_str = f"{_fmt_pct(a['fights_moves_rate'])} ({_fmt_pct(a['would_repair_rate'])})"
                lines.append(
                    f"| {a['reader']} | `{a['order']}` | {a['legal_share'] * 100:.1f}% ({a['legal_count']}/{a['n_teams']}) | "
                    f"{leg_in * 100:.1f}% | {leg_hw * 100:.1f}% | "
                    f"{a['unreadable_share'] * 100:.1f}% | {a['errors_per_team']:.2f} | "
                    f"{a['distinct_lineups']}/{a['readable_teams']} ({lu12}/{lu53}) | "
                    f"{a['eff5_readable']:.2f} ({eff_hw:.2f}) | {a['copied_share'] * 100:.1f}% | {align_str} | {extra_val} | {a['sample_seconds']:.1f}s |"
                )
            lines.append('')
    return '\n'.join(lines) + '\n'


def write_report(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    res_path = out_dir / ('probe_results_smoke.json' if args.smoke else 'probe_results.json')
    data = json.loads(res_path.read_text(encoding='utf-8'))
    data['pairwise_spearman'] = compute_pairwise_spearman(data['arms'])
    _save_json(res_path, data)

    md = format_summary_markdown(data)
    md_name = 'probe_summary_smoke.md' if args.smoke else 'probe_summary.md'
    (out_dir / md_name).write_text(md, encoding='utf-8')
    fig_dirs = [out_dir / ('figures_smoke' if args.smoke else 'figures')]
    if not args.smoke:
        art_dir = Path(args.artifacts_dir)
        art_dir.mkdir(parents=True, exist_ok=True)
        (art_dir / 'summary.md').write_text(md, encoding='utf-8')
        fig_dirs.append(art_dir)

    _chart_legality_vs_diversity_ckpt(data, 'ettin17m', fig_dirs)
    _chart_legality_vs_diversity_ckpt(data, 'net84_bpe', fig_dirs)
    _chart_rule_violations(data, fig_dirs)
    _chart_ettin_field_timing(data, fig_dirs)
    _chart_pairwise_spearman(data, fig_dirs)
    print(f"PROBE_REPORT_DONE -> {out_dir / md_name} and {[str(d) for d in fig_dirs]}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Battle-free BPE decoding-order legality and diversity probe (#588)')
    p.add_argument('cmd', choices=('preflight', 'run', 'report', 'all'))
    p.add_argument('--checkpoints', nargs='+', default=['ettin17m', 'net84_bpe'], choices=('ettin17m', 'net84_bpe'))
    p.add_argument('--orders', nargs='+', default=None, help='Optional subset of decoding-order code IDs')
    p.add_argument('--guidances', nargs='+', type=float, default=[1.0, 2.0])
    p.add_argument('--teams-per-cell', type=int, default=8, help='Teams per (ask, seed) cell (default 8 -> 120/arm)')
    p.add_argument('--batch-size-ettin', type=int, default=12)
    p.add_argument('--batch-size-net84', type=int, default=24)
    p.add_argument('--device', default='auto')
    p.add_argument('--ettin-ckpt', default=str(DEFAULT_ETTIN_CKPT))
    p.add_argument('--net84-bpe-ckpt', default=str(DEFAULT_NET84_BPE_CKPT))
    p.add_argument('--table-214k', default=str(DEFAULT_TABLE_214K))
    p.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR))
    p.add_argument('--artifacts-dir', default=str(DEFAULT_ARTIFACTS_DIR))
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--fresh', action='store_true')
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == 'preflight':
        _run_preflight_only(args)
        return
    if args.cmd in ('run', 'all'):
        run_probe(args)
    if args.cmd in ('report', 'all'):
        write_report(args)


if __name__ == '__main__':
    main()
