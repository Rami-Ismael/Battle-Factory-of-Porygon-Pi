"""Data representation, pinned Ettin specs, fast vectorized token-ID batching, and deterministic
fixed-t validation grids for Ettin ModernBERT Masked Diffusion Language Modeling (#502, #503).

Key contract invariants (`code/docs/ettin-encoder-diffusion.md`):
  - Fixed-width null ask `'n/a'` (3-token span `[' n', '/', 'a']` matching all 101 numeric asks
    `0.00`..`1.00`, giving identical 644-token sequences and identical slot indices `0..643`
    across conditional and unconditional CFG branches with zero `-2` shift).
  - Fast vectorized token-ID batch assembly (`EttinFastBatcher`) pre-tokenizes every Regulation
    M-B vocabulary entry in its exact JSON context, all 33 Stat Point numbers, all 101 numeric
    ask headers (`0.00`..`1.00`), and the `n/a` header once at startup, assembling shuffled,
    label-noised (`±1/48`), ask-dropped (`15%` -> `n/a`) batches in <1 ms on CPU.
  - Deterministic 8-stratum fixed-t validation grid (`VAL_STRATA_T`) uses a per-(row_idx, stratum)
    seed independent of batch size so `patience=3` early stopping tracks genuine plateau without
    `1/t` Monte Carlo spikes.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import mask_paste
import masked_diffusion_text as diffusion_text

NULL_ASK = 'n/a'
TEXT_LIMIT = 1024
TIME_EPSILON = 1e-3
WEIGHT_EPS = 1e-6
LABEL_NOISE_DEFAULT = 1.0 / 48.0
ASK_DROPOUT_DEFAULT = 0.15
VOCAB_FILE = Path(__file__).resolve().parents[1] / 'data/regmb-vocabulary.json'
EXCLUDED_TEAMS_FILE = Path(__file__).resolve().parents[1] / 'data/masked-lora-excluded-teams.json'
NATS_CHECK_1024_FILE = Path(__file__).resolve().parents[1] / 'data/nats_check_1024.npz'
NATS_CHECK_1024_SHA256 = '5a0878ed971b0604bc50856c40296d54f3c0dfa780f89913a87d90e2816f0231'
EXPECTED_TABLE_SHA256 = '91908441ab0d4f524a15369a62a9649b880f7e9434a1fea382d3382dbe8a7e4c'
VAL_STRATA_T: tuple[float, ...] = (0.0625, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.9375)
FOUL_PLAY_ASK_NUMERATORS: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 14, 16)
BC_ASK_NUMERATORS: tuple[int, ...] = tuple(range(1, 24))
MATCHED_EPOCHS: tuple[int, ...] = (1, 5, 10, 20, 33, 40, 60, 80)
FIELD_TYPES: tuple[str, ...] = ('species', 'item', 'ability', 'nature', 'moves', 'statPoints')
FIELD_TYPE_TO_ID: dict[str, int] = {field: idx for idx, field in enumerate(FIELD_TYPES)}
NUM_SEMANTIC_GROUPS = 54  # 6 Pokemon x 9 semantic groups (all 6 statPoints share 1 group per Pokemon)
NUM_MON_GROUPS = 6
_SEMANTIC_SUBGROUP_MAP: dict[str, int] = {
    'species': 0,
    'item': 1,
    'ability': 2,
    'nature': 3,
    'moves[0]': 4,
    'moves[1]': 5,
    'moves[2]': 6,
    'moves[3]': 7,
}

# Mapping from 84-field .npz column layout to JSON field names
_NPZ_COL_MAP: tuple[tuple[str, int, str], ...] = (
    ('species', 0, 'species'),
    ('item', 2, 'item'),
    ('ability', 1, 'ability'),
    ('nature', 7, 'nature'),
)


@dataclass(frozen=True)
class EttinScaleSpec:
    """Pinned Hugging Face Hub revision and default training recipe for one Ettin encoder scale."""

    scale: str
    repo: str
    revision: str
    peak_lr: float
    min_lr: float
    default_micro_batch: int
    total_params: int
    non_vocab_params: int

    def arm_code(self, init_mode: str) -> str:
        if init_mode == 'pretrained':
            return f'enc_mdlm_full_{self.scale}'
        if init_mode == 'random':
            return f'enc_mdlm_rand_{self.scale}'
        raise ValueError(f'init_mode must be "pretrained" or "random", got {init_mode!r}')


ETTIN_SCALES: dict[str, EttinScaleSpec] = {
    '17m': EttinScaleSpec(
        scale='17m',
        repo='jhu-clsp/ettin-encoder-17m',
        revision='987607455c61e7a5bbc85f7758e0512ea6d0ae4c',
        peak_lr=3e-4,
        min_lr=3e-5,
        default_micro_batch=32,
        total_params=16_913_600,
        non_vocab_params=3_969_024,
    ),
    '68m': EttinScaleSpec(
        scale='68m',
        repo='jhu-clsp/ettin-encoder-68m',
        revision='ac19ae4bc51093b31c475665ac872a936d056cc2',
        peak_lr=2e-4,
        min_lr=2e-5,
        default_micro_batch=16,
        total_params=68_457_664,
        non_vocab_params=42_618_880,
    ),
    '150m': EttinScaleSpec(
        scale='150m',
        repo='jhu-clsp/ettin-encoder-150m',
        revision='45d08642849e5c5701b162671ac811b7654bfd9f',
        peak_lr=1e-4,
        min_lr=1e-5,
        default_micro_batch=8,
        total_params=149_655_232,
        non_vocab_params=110_922_240,
    ),
}


@dataclass(frozen=True)
class RegMBVocab:
    """Regulation M-B token-ID to display-name tables from code/data/regmb-vocabulary.json."""

    itos: dict[str, list[str]]
    names: dict[str, str]


@dataclass(frozen=True)
class EttinBatch:
    """Fixed-width minibatch ready for Ettin MDLM loss."""

    input_ids: torch.Tensor       # [B, L] int64 clean target token IDs
    labels: torch.Tensor          # [B, L] int64 (-100 outside the 324 slot tokens)
    attention_mask: torch.Tensor  # [B, L] int64 (1 on real tokens, 0 on batch padding)
    slot_pad_mask: torch.Tensor   # [B, L] bool (True on in-slot [PAD] target tokens)

    def to(self, device: str | torch.device) -> EttinBatch:
        return EttinBatch(
            self.input_ids.to(device),
            self.labels.to(device),
            self.attention_mask.to(device),
            self.slot_pad_mask.to(device),
        )

    def slice(self, start: int, end: int, *, device: str | torch.device | None = None) -> EttinBatch:
        """Return rows `[start:end]` of this batch, optionally moved to `device`."""
        sliced = EttinBatch(
            self.input_ids[start:end],
            self.labels[start:end],
            self.attention_mask[start:end],
            self.slot_pad_mask[start:end],
        )
        return sliced.to(device) if device is not None else sliced


def load_regmb_vocab(path: Path = VOCAB_FILE) -> RegMBVocab:
    raw = json.loads(path.read_text())
    itos = {k: ['[MASK]', *sorted(set(v))] for k, v in raw['values'].items()}
    return RegMBVocab(itos=itos, names=raw['names'])


def display_name(vocab: RegMBVocab, field: str, token_id: int) -> str:
    raw = vocab.itos[field][token_id]
    if not raw:
        return ''
    return vocab.names.get(raw, raw)


def empty_move_token_id(vocab: RegMBVocab) -> int:
    """Return the `.npz` token ID for an empty `""` move slot (`1` in Regulation M-B, `0` if absent)."""
    moves = vocab.itos.get('move', ())
    try:
        return int(moves.index(''))
    except ValueError:
        return 0


def decode_team_84(row: Sequence[int] | np.ndarray, vocab: RegMBVocab) -> mask_paste.Team:
    """Decode one 84-field row from an `.npz` table into a Mask Lab Team."""
    vals = [int(v) for v in row]
    team: mask_paste.Team = []
    for s in range(6):
        base = s * 8
        stat_points = {stat: vals[48 + s * 6 + j] - 1 for j, stat in enumerate(mask_paste.STATS)}
        team.append({
            'slot': s + 1,
            'species': display_name(vocab, 'species', vals[base + 0]),
            'ability': display_name(vocab, 'ability', vals[base + 1]),
            'item': display_name(vocab, 'item', vals[base + 2]),
            'moves': [display_name(vocab, 'move', vals[base + 3 + j]) for j in range(4)],
            'nature': display_name(vocab, 'nature', vals[base + 7]),
            'statPoints': stat_points,
            'ivs': dict.fromkeys(mask_paste.STATS, 31),
            'level': 50,
        })
    return team


def make_blank_all6_task(team: mask_paste.Team | None = None) -> dict[str, Any]:
    """Mask Lab task hiding all 6 Pokémon (full-team generation canvas)."""
    return {
        'id': 'all6',
        'source': 'all6',
        'task': 'pokemon',
        'k': 6,
        'masked_paths': [f'team[{i}]' for i in range(6)],
        'masked_team': [None] * 6,
        'original': team if team is not None else [mask_paste.blank_slot(i + 1) for i in range(6)],
    }


def resolve_pad_token(tokenizer: Any) -> tuple[str, int]:
    """Return `(pad_token_str, pad_token_id)` for slot padding."""
    if getattr(tokenizer, 'pad_token', None) is not None and getattr(tokenizer, 'pad_token_id', None) is not None:
        return str(tokenizer.pad_token), int(tokenizer.pad_token_id)
    if getattr(tokenizer, 'eos_token', None) is not None and getattr(tokenizer, 'eos_token_id', None) is not None:
        return str(tokenizer.eos_token), int(tokenizer.eos_token_id)
    raise ValueError('tokenizer defines neither pad_token nor eos_token')


def _tokenize_value_in_context(
    tokenizer: Any,
    field: str,
    value: Any,
    position: Any,
    slot_len: int,
    pad_id: int,
) -> list[int]:
    """Tokenize one field value inside its exact JSON context and right-pad with `pad_id`."""
    pieces = diffusion_text._probe(field, value, position)
    text, where = diffusion_text.render(pieces, lambda _, val: mask_paste.value_text(val))
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded['input_ids']
    spans = [tuple(o) for o in encoded['offset_mapping']]
    place = (0, field) if position is None else (0, field, position)
    start, end = where[place]
    inside = diffusion_text.tokens_within(spans, start, end, f'{field}={value!r}')
    val_ids = [int(ids[i]) for i in inside]
    if len(val_ids) > slot_len:
        raise ValueError(f'{field}={value!r} took {len(val_ids)} tokens, exceeding slot length {slot_len}')
    return val_ids + [pad_id] * (slot_len - len(val_ids))


def _build_field_table(
    tokenizer: Any,
    vocab: RegMBVocab,
    json_field: str,
    vocab_key: str,
    slot_len: int,
    pad_id: int,
    position: Any = None,
) -> np.ndarray:
    """Build `[vocab_size, slot_len]` int64 lookup table for one Regulation M-B named field."""
    size = len(vocab.itos[vocab_key])
    table = np.full((size, slot_len), pad_id, dtype=np.int64)
    for idx in range(1, size):
        name = display_name(vocab, vocab_key, idx)
        table[idx] = _tokenize_value_in_context(tokenizer, json_field, name, position, slot_len, pad_id)
    return table


def _build_stat_table(tokenizer: Any, stat_name: str, slot_len: int, pad_id: int) -> np.ndarray:
    """Build `[34, slot_len]` int64 lookup table indexed by `.npz` Stat Point code (`sp + 1`, 1..33)."""
    table = np.full((34, slot_len), pad_id, dtype=np.int64)
    for sp in range(33):
        table[sp + 1] = _tokenize_value_in_context(tokenizer, 'statPoints', sp, stat_name, slot_len, pad_id)
    return table


def _verify_fixed_width_headers(
    tokenizer: Any,
    blank_task: dict[str, Any],
    null_ask: str,
) -> tuple[diffusion_text.InPlaceText, np.ndarray, np.ndarray, np.ndarray, int]:
    """Build and verify identical token length and slot offsets across all 101 asks `0.00..1.00` + `null_ask`."""
    ref_built = diffusion_text.in_place_text(blank_task, None, tokenizer, TEXT_LIMIT, null_ask=null_ask)
    ref_ids = np.array(tokenizer(ref_built.text, add_special_tokens=False)['input_ids'], dtype=np.int64)
    ref_slots = [(s.path, s.first_token, s.length) for s in ref_built.slots]
    prefix_end = ref_built.slots[0].first_token

    ask_prefixes = np.empty((101, prefix_end), dtype=np.int64)
    for k in range(101):
        ask_val = k / 100.0
        built = diffusion_text.in_place_text(blank_task, ask_val, tokenizer, TEXT_LIMIT, null_ask=null_ask)
        ids = np.array(tokenizer(built.text, add_special_tokens=False)['input_ids'], dtype=np.int64)
        slots = [(s.path, s.first_token, s.length) for s in built.slots]
        if len(ids) != len(ref_ids) or slots != ref_slots:
            raise ValueError(
                f'header width mismatch at ask={ask_val:.2f}: len={len(ids)} vs {len(ref_ids)} '
                f'(null_ask={null_ask!r})'
            )
        if not np.array_equal(ids[prefix_end:], ref_ids[prefix_end:]):
            raise ValueError(f'body tokens after header drifted at ask={ask_val:.2f}')
        ask_prefixes[k] = ids[:prefix_end]

    return ref_built, ref_ids, ref_ids[:prefix_end].copy(), ask_prefixes, prefix_end


@dataclass(frozen=True)
class _SlotRecord:
    """Parsed slot metadata built once per `EttinFastBatcher` so callers never parse slot-path strings."""

    slot: diffusion_text.SlotSpan
    mon_idx: int
    field: str
    subfield: str | int | None
    table_key: str
    semantic_group_id: int
    positions: tuple[int, ...]


def _parse_slot_record(slot: diffusion_text.SlotSpan) -> _SlotRecord:
    mon_idx = int(slot.path.split('[', 1)[1].split(']', 1)[0])
    rest = slot.path.split('.', 1)[1]
    if rest.startswith('moves['):
        subfield: str | int | None = int(rest.split('[', 1)[1].split(']', 1)[0])
        table_key = f'moves[{subfield}]'
        sub_idx = _SEMANTIC_SUBGROUP_MAP[table_key]
    elif rest.startswith('statPoints.'):
        subfield = rest.split('.', 1)[1]
        table_key = f'statPoints.{subfield}'
        sub_idx = 8
    else:
        subfield = None
        table_key = rest
        sub_idx = _SEMANTIC_SUBGROUP_MAP[rest]
    positions = tuple(range(slot.first_token, slot.first_token + slot.length))
    return _SlotRecord(
        slot=slot,
        mon_idx=mon_idx,
        field=slot.field,
        subfield=subfield,
        table_key=table_key,
        semantic_group_id=mon_idx * 9 + sub_idx,
        positions=positions,
    )


def _resolve_table_key(field: str, subfield: str | int | None) -> str:
    if field in ('species', 'item', 'ability', 'nature'):
        if subfield is not None:
            raise ValueError(f'field={field!r} does not accept subfield={subfield!r}')
        return field
    if field == 'moves':
        idx = 0 if subfield is None else int(subfield)
        if not (0 <= idx <= 3):
            raise ValueError(f'moves subfield must be in 0..3, got {subfield!r}')
        return f'moves[{idx}]'
    if field == 'statPoints':
        if subfield not in mask_paste.STATS:
            raise ValueError(f'statPoints subfield must be one of {mask_paste.STATS}, got {subfield!r}')
        return f'statPoints.{subfield}'
    raise ValueError(f'Unknown field {field!r}; choose from {FIELD_TYPES}')


class EttinFastBatcher:
    """Pre-tokenized vectorized batch assembler matching `masked_diffusion_text.training_target` bit-for-bit."""

    def __init__(
        self,
        tokenizer: Any,
        vocab: RegMBVocab | None = None,
        *,
        null_ask: str = NULL_ASK,
    ) -> None:
        self.tokenizer = tokenizer
        self.vocab = load_regmb_vocab(VOCAB_FILE) if vocab is None else vocab
        self.empty_move_id = empty_move_token_id(self.vocab)
        self.null_ask = null_ask
        self.pad_token, self.pad_id = resolve_pad_token(tokenizer)
        self.mask_id = int(tokenizer.mask_token_id)
        self.slot_lens = dict(diffusion_text.slot_lengths(tokenizer))

        blank_task = make_blank_all6_task()
        built, blank_ids, null_prefix, ask_prefixes, prefix_end = _verify_fixed_width_headers(
            tokenizer, blank_task, null_ask
        )
        self.blank_built = built
        self.blank_ids = blank_ids
        self.null_prefix = null_prefix
        self.ask_prefixes = ask_prefixes
        self.prefix_end = prefix_end
        self.seq_len = len(blank_ids)

        self.slots = built.slots
        self._slot_records: tuple[_SlotRecord, ...] = tuple(_parse_slot_record(s) for s in self.slots)
        self._slot_by_key: dict[tuple[int, str, str | int | None], _SlotRecord] = {
            (r.mon_idx, r.field, r.subfield): r for r in self._slot_records
        }
        self.slot_indices = np.array(
            [pos for r in self._slot_records for pos in r.positions],
            dtype=np.int64,
        )
        self.num_slot_tokens = len(self.slot_indices)
        self.slot_mask = np.zeros(self.seq_len, dtype=bool)
        self.slot_mask[self.slot_indices] = True

        self._tables = self._build_all_tables()
        self.semantic_group_ids, self.mon_group_ids, self.slot_field_type_ids = self._build_group_maps()
        self.num_semantic_groups = NUM_SEMANTIC_GROUPS
        self.num_mon_groups = NUM_MON_GROUPS
        self._group_tensors_cpu: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = (
            torch.from_numpy(self.semantic_group_ids).to(dtype=torch.long),
            torch.from_numpy(self.mon_group_ids).to(dtype=torch.long),
            torch.from_numpy(self.slot_field_type_ids).to(dtype=torch.long),
        )

    def _build_group_maps(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute 54-group semantic-field IDs, 6-group whole-Pokémon IDs, and 6-type field IDs (#559)."""
        sem_ids = np.full(self.seq_len, -1, dtype=np.int64)
        mon_ids = np.full(self.seq_len, -1, dtype=np.int64)
        ft_ids = np.full(self.seq_len, -1, dtype=np.int64)
        for rec in self._slot_records:
            sl = slice(rec.slot.first_token, rec.slot.first_token + rec.slot.length)
            sem_ids[sl] = rec.semantic_group_id
            mon_ids[sl] = rec.mon_idx
            ft_ids[sl] = FIELD_TYPE_TO_ID[rec.field]
        if len(set(sem_ids[self.slot_indices].tolist())) != NUM_SEMANTIC_GROUPS:
            raise ValueError(f'Expected {NUM_SEMANTIC_GROUPS} semantic groups across slots')
        if len(set(mon_ids[self.slot_indices].tolist())) != NUM_MON_GROUPS:
            raise ValueError(f'Expected {NUM_MON_GROUPS} whole-Pokémon groups across slots')
        return sem_ids, mon_ids, ft_ids

    def _build_all_tables(self) -> dict[str, np.ndarray]:
        tables: dict[str, np.ndarray] = {}
        for json_field, _, vocab_key in _NPZ_COL_MAP:
            tables[json_field] = _build_field_table(
                self.tokenizer, self.vocab, json_field, vocab_key, self.slot_lens[json_field], self.pad_id
            )
        for j in range(4):
            tables[f'moves[{j}]'] = _build_field_table(
                self.tokenizer, self.vocab, 'moves', 'move', self.slot_lens['moves'], self.pad_id, position=j
            )
        for stat in mask_paste.STATS:
            tables[f'statPoints.{stat}'] = _build_stat_table(
                self.tokenizer, stat, self.slot_lens['statPoints'], self.pad_id
            )
        for arr in tables.values():
            arr.setflags(write=False)
        return tables

    def slot_positions(
        self,
        *,
        mon_indices: Sequence[int] | None = None,
        field: str | None = None,
        subfields: Sequence[str | int] | None = None,
    ) -> list[int]:
        """Return ordered token positions matching optional `(mon_indices, field, subfields)` filters."""
        if field is not None and field not in FIELD_TYPES:
            raise ValueError(f'Unknown field {field!r}; choose from {FIELD_TYPES}')
        mon_filter: set[int] | None = None
        if mon_indices is not None:
            mon_filter = {int(m) for m in mon_indices}
            if any(not (0 <= m < NUM_MON_GROUPS) for m in mon_filter):
                raise ValueError(f'mon_indices must be in 0..{NUM_MON_GROUPS - 1}, got {mon_indices!r}')
        sub_filter = None if subfields is None else set(subfields)
        out: list[int] = []
        for rec in self._slot_records:
            if mon_filter is not None and rec.mon_idx not in mon_filter:
                continue
            if field is not None and rec.field != field:
                continue
            if sub_filter is not None and rec.subfield not in sub_filter:
                continue
            out.extend(rec.positions)
        return out

    def field_token_table(
        self,
        field: str,
        *,
        subfield: str | int | None = None,
        include_empty: bool = False,
    ) -> np.ndarray:
        """Return a read-only `[N, slot_len]` token-ID table for `(field, subfield)`."""
        key = _resolve_table_key(field, subfield)
        arr = self._tables[key]
        view = (arr if include_empty else arr[1:]).view()
        view.setflags(write=False)
        return view

    def slot_group_tensors(self, device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(semantic_group_ids, mon_group_ids, slot_field_type_ids)` as `int64` tensors on `device`."""
        dev = torch.device(device)
        sem, mon, ft = self._group_tensors_cpu
        return sem.to(device=dev), mon.to(device=dev), ft.to(device=dev)

    def infill_canvas(
        self,
        task: dict[str, Any],
        *,
        ask: float | None = None,
    ) -> tuple[list[int], list[list[int]], list[diffusion_text.SlotSpan]]:
        """Assemble the fixed-width 644-token `[PAD]`-padded infill canvas for a Mask Lab task.

        Visible fields are right-padded with `[PAD]` to match training layout, while every slot
        covered by `task['masked_paths']` remains `[MASK]`. Returns `(ids, masked_spans, masked_slots)`.
        """
        ids = self.blank_canvas_ids(ask).tolist()
        masked_paths = set(task['masked_paths'])
        masked_slots: list[diffusion_text.SlotSpan] = []
        for rec in self._slot_records:
            if any(rec.slot.path == p or rec.slot.path.startswith(p + '.') for p in masked_paths):
                masked_slots.append(rec.slot)
                continue
            mon = task['original'][rec.mon_idx]
            if rec.field == 'moves':
                pos: Any = int(rec.subfield)
                val: Any = mon['moves'][pos]
            elif rec.field == 'statPoints':
                pos = str(rec.subfield)
                val = int(mon['statPoints'][pos])
            else:
                pos = None
                val = mon[rec.field]
            toks = _tokenize_value_in_context(
                self.tokenizer, rec.field, val, pos, rec.slot.length, self.pad_id
            )
            ids[rec.slot.first_token:rec.slot.first_token + rec.slot.length] = toks
        spans = [list(range(s.first_token, s.first_token + s.length)) for s in masked_slots]
        return ids, spans, masked_slots

    @staticmethod
    def _ask_bucket_index(ask: float) -> int:
        """Map continuous ask in [0, 1] to 0..100 using exact Python `f'{ask:.2f}'` tie rounding."""
        clipped = float(np.clip(float(ask), 0.0, 1.0))
        return round(float(f'{clipped:.2f}') * 100.0)

    def blank_canvas_ids(self, ask: float | None) -> np.ndarray:
        """One 644-token blank-team canvas with all 324 slot tokens set to `[MASK]`."""
        out = self.blank_ids.copy()
        if ask is None or not np.isfinite(ask):
            out[:self.prefix_end] = self.null_prefix
        else:
            out[:self.prefix_end] = self.ask_prefixes[self._ask_bucket_index(ask)]
        return out

    def _fill_headers(
        self,
        out: np.ndarray,
        win_rates: np.ndarray,
        rng: np.random.Generator | None,
        label_noise: float,
        ask_dropout: float,
    ) -> np.ndarray:
        """Write ask header prefixes and return effective float asks (`np.nan` for `n/a`)."""
        batch_size = len(win_rates)
        asks = np.asarray(win_rates, dtype=np.float64).copy()
        finite = np.isfinite(asks)
        if label_noise > 0.0 and rng is not None:
            noise = rng.uniform(-label_noise, label_noise, size=batch_size)
            asks = np.where(finite, np.clip(asks + noise, 0.0, 1.0), np.nan)
        drop = ~finite
        if ask_dropout > 0.0 and rng is not None:
            drop = drop | (rng.random(batch_size) < ask_dropout)
        asks = np.where(drop, np.nan, asks)

        out[:, :self.prefix_end] = self.null_prefix[None, :]
        keep_idx = np.flatnonzero(~drop)
        if len(keep_idx) > 0:
            ask_keys = np.array([self._ask_bucket_index(v) for v in asks[keep_idx]], dtype=np.int64)
            out[keep_idx, :self.prefix_end] = self.ask_prefixes[ask_keys]
        return asks

    def _fill_team_slots(self, out: np.ndarray, rows_x: np.ndarray) -> None:
        """Fill all 84 fields (324 slot tokens) for a batch of `[B, 84]` rows."""
        for s in range(6):
            base = s * 8
            for json_field, col_off, _ in _NPZ_COL_MAP:
                span = self._slot_by_key[(s, json_field, None)].slot
                out[:, span.first_token:span.first_token + span.length] = self._tables[json_field][rows_x[:, base + col_off]]
            for j in range(4):
                span = self._slot_by_key[(s, 'moves', j)].slot
                out[:, span.first_token:span.first_token + span.length] = self._tables[f'moves[{j}]'][rows_x[:, base + 3 + j]]
            for k, stat in enumerate(mask_paste.STATS):
                span = self._slot_by_key[(s, 'statPoints', stat)].slot
                out[:, span.first_token:span.first_token + span.length] = self._tables[f'statPoints.{stat}'][rows_x[:, 48 + s * 6 + k]]

    def training_name_length_reference(self, rows_x: np.ndarray) -> dict[str, dict[str, float]]:
        """Empirical token-length distribution (excluding `[PAD]`) for species and moves on `rows_x`."""
        sp_lens = (self._tables['species'] != self.pad_id).sum(axis=1)
        mv_lens = (self._tables['moves[0]'] != self.pad_id).sum(axis=1)
        rows_np = np.asarray(rows_x, dtype=np.int64)
        sp_vals = sp_lens[rows_np[:, 0:48:8]].ravel()
        mv_cols = [s * 8 + 3 + j for s in range(6) for j in range(4)]
        mv_vals = mv_lens[rows_np[:, mv_cols]].ravel()
        return {
            'species': length_summary(sp_vals),
            'moves': length_summary(mv_vals),
        }

    def assemble(
        self,
        rows_x: np.ndarray,
        win_rates: np.ndarray,
        *,
        shuffle_slots: bool = False,
        shuffle_moves: bool | None = None,
        label_noise: float = 0.0,
        ask_dropout: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[EttinBatch, np.ndarray, np.ndarray]:
        """Assemble a minibatch into `(EttinBatch, shuffled_rows_x, effective_asks)`."""
        rows_np = np.asarray(rows_x, dtype=np.int64)
        eff_shuffle_moves = shuffle_slots if shuffle_moves is None else bool(shuffle_moves)
        if shuffle_slots or eff_shuffle_moves:
            if rng is None:
                raise ValueError('shuffle_slots=True or shuffle_moves=True requires an explicit rng')
            rows_np = shuffle_rows_84(
                rows_np,
                rng,
                empty_move_id=self.empty_move_id,
                shuffle_slots=shuffle_slots,
                shuffle_moves=eff_shuffle_moves,
            )
        batch_size = len(rows_np)
        ids = np.broadcast_to(self.blank_ids[None, :], (batch_size, self.seq_len)).copy()
        asks = self._fill_headers(ids, np.asarray(win_rates, dtype=np.float64), rng, label_noise, ask_dropout)
        self._fill_team_slots(ids, rows_np)

        input_ids = torch.from_numpy(ids)
        labels = torch.full((batch_size, self.seq_len), -100, dtype=torch.long)
        slot_idx_t = torch.from_numpy(self.slot_indices)
        labels[:, slot_idx_t] = input_ids[:, slot_idx_t]
        attention_mask = torch.ones((batch_size, self.seq_len), dtype=torch.long)
        slot_pad_mask = (labels != -100) & (input_ids == self.pad_id)
        return EttinBatch(input_ids, labels, attention_mask, slot_pad_mask), rows_np, asks


def _empty_move_mask(moves: np.ndarray, empty_move_id: int) -> np.ndarray:
    """Boolean mask identifying empty move slots (`0` or `""` `empty_move_id`)."""
    return (moves == 0) | (moves == int(empty_move_id))


def resolve_val_shuffle_flags(val_shuffle_slots: bool, shuffle_moves: bool) -> tuple[bool, bool]:
    """Resolve effective `(val_slots, val_moves)` shuffling flags for validation and Stage 2."""
    slots = bool(val_shuffle_slots)
    return slots, bool(slots and shuffle_moves)


def _apply_row_permutations_84(
    rows_x: np.ndarray,
    slot_keys: np.ndarray | None,
    move_rand: np.ndarray | None,
    *,
    empty_move_id: int,
) -> np.ndarray:
    """Apply Pokémon-slot and/or non-empty move-slot permutations to `[B, 84]` rows."""
    rows_np = np.asarray(rows_x)
    b = len(rows_np)
    if b == 0:
        return rows_np.copy()
    if slot_keys is not None:
        perms = np.argsort(slot_keys, axis=1)
        row_idx = np.arange(b)[:, None]
        fields = rows_np[:, :48].reshape(b, 6, 8)[row_idx, perms]
        stats = rows_np[:, 48:].reshape(b, 6, 6)[row_idx, perms].reshape(b, 36)
    else:
        fields = rows_np[:, :48].reshape(b, 6, 8).copy()
        stats = rows_np[:, 48:].copy()
    if move_rand is not None:
        moves = fields[:, :, 3:7]
        # Keep empty move slots at the tail while uniformly permuting populated moves.
        move_keys = move_rand + _empty_move_mask(moves, empty_move_id).astype(np.float64) * 2.0
        move_perms = np.argsort(move_keys, axis=2)
        b_idx = np.arange(b)[:, None, None]
        s_idx = np.arange(6)[None, :, None]
        fields[:, :, 3:7] = moves[b_idx, s_idx, move_perms]
    return np.concatenate([fields.reshape(b, 48), stats], axis=1)


def shuffle_rows_84(
    rows_x: np.ndarray,
    rng: np.random.Generator,
    *,
    empty_move_id: int,
    shuffle_slots: bool = True,
    shuffle_moves: bool = True,
) -> np.ndarray:
    """Uniformly permute the 6 Pokémon slots and/or each Pokémon's non-empty move slots independently."""
    b = len(rows_x)
    return _apply_row_permutations_84(
        rows_x,
        rng.random((b, 6)) if shuffle_slots else None,
        rng.random((b, 6, 4)) if shuffle_moves else None,
        empty_move_id=empty_move_id,
    )


def deterministic_shuffle_rows_84(
    rows_x: np.ndarray,
    row_indices: Sequence[int] | np.ndarray | None = None,
    *,
    empty_move_id: int,
    base_seed: int = 20261130,
    shuffle_slots: bool = True,
    shuffle_moves: bool = True,
) -> np.ndarray:
    """Deterministic per-row permutation of Pokémon slots and/or non-empty moves keyed by `(base_seed, row_idx)`.

    Independent of minibatch size or slicing so deterministic validation loss is invariant to batching.
    """
    rows_np = np.asarray(rows_x)
    b = len(rows_np)
    if b == 0 or (not shuffle_slots and not shuffle_moves):
        return rows_np.copy()
    indices = list(range(b)) if row_indices is None else [int(i) for i in row_indices]
    if len(indices) != b:
        raise ValueError(f'row_indices length {len(indices)} != len(rows_x) {b}')
    slot_keys = np.empty((b, 6), dtype=np.float64)
    move_rand = np.empty((b, 6, 4), dtype=np.float64)
    for pos, row_idx in enumerate(indices):
        seed = int.from_bytes(
            hashlib.sha256(f'{base_seed}:perm:{row_idx}'.encode()).digest()[:8], 'big'
        )
        row_rng = np.random.default_rng(seed)
        slot_keys[pos] = row_rng.random(6)
        move_rand[pos] = row_rng.random((6, 4))
    return _apply_row_permutations_84(
        rows_np,
        slot_keys if shuffle_slots else None,
        move_rand if shuffle_moves else None,
        empty_move_id=empty_move_id,
    )


def deterministic_stratum_u_mask(
    row_indices: Sequence[int] | np.ndarray,
    stratum_idx: int,
    seq_len: int,
    *,
    base_seed: int = 20261130,
) -> torch.Tensor:
    """Deterministic uniform `[B, seq_len]` draws keyed strictly by `(base_seed, stratum_idx, row_idx)`.

    Independent of minibatch size or ordering so deterministic validation loss is invariant to batching.
    """
    rows = [int(i) for i in row_indices]
    out = np.empty((len(rows), seq_len), dtype=np.float32)
    for b, row_idx in enumerate(rows):
        seed = int.from_bytes(
            hashlib.sha256(f'{base_seed}:{stratum_idx}:{row_idx}'.encode()).digest()[:8], 'big'
        )
        out[b] = np.random.default_rng(seed).random(seq_len, dtype=np.float32)
    return torch.from_numpy(out)


def load_nats_check_1024(nats_path: Path = NATS_CHECK_1024_FILE) -> tuple[np.ndarray, str]:
    """Load the pinned 1,024 `nats_check` held-out teams (exact int16 rows + SHA-256)."""
    if not nats_path.exists():
        raise FileNotFoundError(
            f'Pinned nats_check 1,024 held-out file missing: {nats_path}. '
            'Cannot build leak-free validation split without it.'
        )
    with np.load(nats_path) as data:
        rows = np.ascontiguousarray(data['rows'])
    sha = hashlib.sha256(rows.tobytes()).hexdigest()
    return rows, sha


def load_214k_npz(
    npz_path: Path,
    *,
    exclude_nats_heldout: bool = True,
    nats_path: Path = NATS_CHECK_1024_FILE,
) -> dict[str, Any]:
    """Load `lossdata84_foul_play_ridge_214k.npz`, excluding the 1,024 `nats_check` teams from validation by default."""
    raw_bytes = npz_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    with np.load(npz_path) as data:
        all_x = np.ascontiguousarray(data['all_X'])
        all_w = np.ascontiguousarray(data['all_W'], dtype=np.float32)
        all_val = np.ascontiguousarray(data['all_val'], dtype=bool)

    train_x = np.ascontiguousarray(all_x[~all_val])
    train_w = np.ascontiguousarray(all_w[~all_val])
    val_x = np.ascontiguousarray(all_x[all_val])
    val_w = np.ascontiguousarray(all_w[all_val])
    n_val_raw = len(val_x)
    n_val_excluded = 0
    nats_sha: str | None = None

    if exclude_nats_heldout:
        nats_rows, nats_sha = load_nats_check_1024(nats_path)
        nats_keys = {canonical_team_key_84(r) for r in nats_rows}
        keep_mask = np.array([canonical_team_key_84(r) not in nats_keys for r in val_x], dtype=bool)
        n_val_excluded = int((~keep_mask).sum())
        val_x = np.ascontiguousarray(val_x[keep_mask])
        val_w = np.ascontiguousarray(val_w[keep_mask])

    return {
        'path': str(npz_path),
        'sha256': sha256,
        'train_x': train_x,
        'train_w': train_w,
        'val_x': val_x,
        'val_w': val_w,
        'n_val_raw': int(n_val_raw),
        'n_val_nats_excluded': int(n_val_excluded),
        'nats_check_1024_sha256': nats_sha,
    }


def canonical_team_key_84(row: Sequence[int] | np.ndarray) -> tuple[tuple[int, ...], ...]:
    """Canonical 84-field team key ignoring Pokémon slot order and move order (matches epoch_legality.team_key)."""
    vals = [int(v) for v in row]
    mons = []
    for s in range(6):
        f = vals[s * 8:(s + 1) * 8]
        mons.append((*f[:3], *sorted(f[3:7]), f[7], *vals[48 + s * 6:48 + (s + 1) * 6]))
    return tuple(sorted(mons))


def canonical_team_key_from_team(team: mask_paste.Team) -> tuple[tuple[Any, ...], ...]:
    """Canonical 84-field team key from a parsed Mask Lab Team dict (species/ability/item/moves/nature/statPoints)."""
    mons = []
    for mon in team:
        if mon is None:
            raise ValueError('cannot compute canonical key on an incomplete team')
        sp = tuple(int(mon['statPoints'][stat]) for stat in mask_paste.STATS)
        moves = tuple(sorted(_norm_id(m) for m in mon['moves']))
        mons.append((
            _norm_id(mon['species']),
            _norm_id(mon['ability']),
            _norm_id(mon['item']),
            moves,
            _norm_nature(mon['nature']),
            sp,
        ))
    return tuple(sorted(mons))


_NEUTRAL_NATURES = frozenset({'bashful', 'docile', 'hardy', 'quirky', 'serious'})


def _norm_id(text: str) -> str:
    return ''.join(ch for ch in (text or '').lower() if ch.isalnum())


def _norm_nature(text: str) -> str:
    n = _norm_id(text)
    return 'serious' if n in _NEUTRAL_NATURES else n


def canonical_lineup_from_team(team: mask_paste.Team) -> tuple[str, ...]:
    """Canonical six-species line-up key ignoring slot order (sorted normalized species IDs)."""
    species = []
    for mon in team:
        if mon is None:
            raise ValueError('cannot compute canonical line-up on an incomplete team')
        species.append(_norm_id(mon['species']))
    return tuple(sorted(species))


def canonical_team_keys_from_npz(rows_x: np.ndarray, vocab: RegMBVocab) -> set[tuple[tuple[Any, ...], ...]]:
    """Build exact canonical team-key set matching `canonical_team_key_from_team` for fast copy detection."""
    itos_sp = [_norm_id(v) for v in vocab.itos['species']]
    itos_ab = [_norm_id(v) for v in vocab.itos['ability']]
    itos_it = [_norm_id(v) for v in vocab.itos['item']]
    itos_mv = [_norm_id(v) for v in vocab.itos['move']]
    itos_nt = [_norm_nature(v) for v in vocab.itos['nature']]
    keys: set[tuple[tuple[Any, ...], ...]] = set()
    for row in rows_x:
        mons = []
        for s in range(6):
            b = s * 8
            moves = tuple(sorted((itos_mv[int(row[b + 3])], itos_mv[int(row[b + 4])],
                                  itos_mv[int(row[b + 5])], itos_mv[int(row[b + 6])])))
            sp = tuple(int(row[48 + s * 6 + j]) - 1 for j in range(6))
            mons.append((
                itos_sp[int(row[b + 0])],
                itos_ab[int(row[b + 1])],
                itos_it[int(row[b + 2])],
                moves,
                itos_nt[int(row[b + 7])],
                sp,
            ))
        keys.add(tuple(sorted(mons)))
    return keys


def canonical_lineups_from_npz(rows_x: np.ndarray, vocab: RegMBVocab) -> set[tuple[str, ...]]:
    """Build exact canonical six-species line-up set matching `canonical_lineup_from_team` for novelty checks."""
    arr = np.asarray(rows_x, dtype=np.int64)
    if len(arr) == 0:
        return set()
    itos_sp = [_norm_id(v) for v in vocab.itos['species']]
    unique_sp = np.unique(np.sort(arr[:, 0:48:8], axis=1), axis=0)
    return {tuple(sorted(itos_sp[int(i)] for i in row)) for row in unique_sp}


def training_name_length_reference(batcher: EttinFastBatcher, rows_x: np.ndarray) -> dict[str, dict[str, float]]:
    """Empirical token-length distribution (excluding `[PAD]`) for species and moves on the training table."""
    return batcher.training_name_length_reference(rows_x)


def length_summary(values: Sequence[int] | np.ndarray) -> dict[str, float]:
    if len(values) == 0:
        return {'count': 0.0, 'mean': 0.0, 'std': 0.0, 'p50': 0.0, 'p90': 0.0, 'min': 0.0, 'max': 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        'count': float(len(arr)),
        'mean': float(arr.mean()),
        'std': float(arr.std()),
        'p50': float(np.percentile(arr, 50)),
        'p90': float(np.percentile(arr, 90)),
        'min': float(arr.min()),
        'max': float(arr.max()),
    }


def _min_slot_share_bounds(indices: np.ndarray, n_slots: int) -> tuple[float, float]:
    """Return `(min_share, max_share)` across `0..n_slots-1` for where the minimum item lands."""
    if len(indices) == 0:
        uniform = 1.0 / float(n_slots)
        return uniform, uniform
    counts = np.bincount(indices.ravel(), minlength=n_slots).astype(np.float64)
    shares = counts / float(counts.sum())
    return float(shares.min()), float(shares.max())


def audit_ordering_bias(rows_x: np.ndarray, vocab: RegMBVocab) -> dict[str, float]:
    """Measure alphabetical, token-ID, and per-position ordering bias across 6 Pokémon slots and 4 move slots."""
    rows_np = np.asarray(rows_x, dtype=np.int64)
    fields = rows_np[:, :48].reshape(-1, 6, 8)
    sp_ids = fields[:, :, 0]
    mv_ids = fields[:, :, 3:7]

    sp_names = np.array([[display_name(vocab, 'species', int(i)).lower() for i in row] for row in sp_ids])
    mv_names = np.array(
        [[[display_name(vocab, 'move', int(i)).lower() for i in mon] for mon in team] for team in mv_ids]
    )
    sp_sorted = float(np.all(sp_names[:, :-1] <= sp_names[:, 1:], axis=1).mean())
    sp_pair_asc = float((sp_names[:, :-1] < sp_names[:, 1:]).mean())
    sp_id_asc = float((sp_ids[:, :-1] < sp_ids[:, 1:]).mean())
    sp_min_lo, sp_min_hi = _min_slot_share_bounds(np.argmin(sp_ids, axis=1), 6)

    # Ignore empty (`0` or `""` empty_move_id) move slots when measuring move-order bias, and verify tail placement.
    is_empty = _empty_move_mask(mv_ids, empty_move_token_id(vocab))
    empty_not_at_tail = int((is_empty[:, :, :-1] & (~is_empty[:, :, 1:])).sum())
    non_empty_pair = (~is_empty[:, :, :-1]) & (~is_empty[:, :, 1:])
    mv_non_empty_sorted = np.where(non_empty_pair, mv_names[:, :, :-1] <= mv_names[:, :, 1:], True)
    mv_sorted = float(np.all(mv_non_empty_sorted, axis=2).mean())
    full4_mask = ~is_empty.any(axis=2)
    full4_mv = mv_ids[full4_mask]
    mv_min_lo, mv_min_hi = _min_slot_share_bounds(np.argmin(full4_mv, axis=1), 4) if len(full4_mv) > 0 else (0.25, 0.25)
    if bool(non_empty_pair.any()):
        mv_pair_asc = float((mv_names[:, :, :-1] < mv_names[:, :, 1:])[non_empty_pair].mean())
        mv_id_asc = float((mv_ids[:, :, :-1] < mv_ids[:, :, 1:])[non_empty_pair].mean())
    else:
        mv_pair_asc = 0.5
        mv_id_asc = 0.5
    return {
        'n_teams': float(len(rows_np)),
        'species_all_sorted_share': sp_sorted,
        'species_pair_asc_share': sp_pair_asc,
        'species_id_asc_share': sp_id_asc,
        'species_min_slot_min_share': sp_min_lo,
        'species_min_slot_max_share': sp_min_hi,
        'moves_all_sorted_share': mv_sorted,
        'moves_pair_asc_share': mv_pair_asc,
        'moves_id_asc_share': mv_id_asc,
        'moves_min_slot_min_share': mv_min_lo,
        'moves_min_slot_max_share': mv_min_hi,
        'empty_move_not_at_tail_count': float(empty_not_at_tail),
    }


def _check_ordering_bounds(
    stats: dict[str, float],
    *,
    max_species_sorted: float,
    max_moves_sorted: float,
    pair_band: tuple[float, float],
    species_min_slot_band: tuple[float, float],
    moves_min_slot_band: tuple[float, float],
) -> list[str]:
    lo, hi = pair_band
    sp_lo, sp_hi = species_min_slot_band
    mv_lo, mv_hi = moves_min_slot_band
    failures: list[str] = []
    if stats['empty_move_not_at_tail_count'] > 0:
        failures.append(f"empty_move_not_at_tail_count={int(stats['empty_move_not_at_tail_count'])} > 0")
    if stats['species_all_sorted_share'] > max_species_sorted:
        failures.append(f"species_all_sorted_share={stats['species_all_sorted_share']:.3f} > {max_species_sorted}")
    if stats['moves_all_sorted_share'] > max_moves_sorted:
        failures.append(f"moves_all_sorted_share={stats['moves_all_sorted_share']:.3f} > {max_moves_sorted}")
    checks = (
        ('species_pair_asc_share', lo, hi),
        ('species_id_asc_share', lo, hi),
        ('moves_pair_asc_share', lo, hi),
        ('moves_id_asc_share', lo, hi),
        ('species_min_slot_min_share', sp_lo, sp_hi),
        ('species_min_slot_max_share', sp_lo, sp_hi),
        ('moves_min_slot_min_share', mv_lo, mv_hi),
        ('moves_min_slot_max_share', mv_lo, mv_hi),
    )
    for key, bound_lo, bound_hi in checks:
        val = stats[key]
        if not (bound_lo <= val <= bound_hi):
            failures.append(f'{key}={val:.3f} outside [{bound_lo}, {bound_hi}]')
    return failures


def assert_no_ordering_bias(
    rows_x: np.ndarray,
    vocab: RegMBVocab,
    *,
    max_species_sorted: float = 0.03,
    max_moves_sorted: float = 0.12,
    pair_band: tuple[float, float] = (0.40, 0.60),
    species_min_slot_band: tuple[float, float] = (0.04, 0.30),
    moves_min_slot_band: tuple[float, float] = (0.15, 0.35),
) -> dict[str, float]:
    """Fail if batches exhibit alphabetical, token-ID, or per-position ordering bias across species or moves."""
    stats = audit_ordering_bias(rows_x, vocab)
    failures = _check_ordering_bounds(
        stats,
        max_species_sorted=max_species_sorted,
        max_moves_sorted=max_moves_sorted,
        pair_band=pair_band,
        species_min_slot_band=species_min_slot_band,
        moves_min_slot_band=moves_min_slot_band,
    )
    if failures:
        raise AssertionError('Dataset batch shows ordering bias: ' + '; '.join(failures))
    return stats


def ask_rounding_audit() -> dict[str, Any]:
    """Quantify the 2-decimal ask rounding floor vs Net84's continuous ask (#502, #503)."""
    def _audit_list(asks: Sequence[float]) -> dict[str, Any]:
        rows = []
        abs_errs = []
        sq_errs = []
        for raw in asks:
            rounded = float(f'{raw:.2f}')
            err = rounded - raw
            abs_errs.append(abs(err))
            sq_errs.append(err * err)
            rows.append({'continuous': raw, 'formatted': f'{raw:.2f}', 'rounded': rounded, 'diff': err})
        return {
            'count': len(rows),
            'max_abs_diff': float(max(abs_errs)) if abs_errs else 0.0,
            'mean_abs_diff': float(np.mean(abs_errs)) if abs_errs else 0.0,
            'mse_floor': float(np.mean(sq_errs)) if sq_errs else 0.0,
            'rmse_floor': float(np.sqrt(np.mean(sq_errs))) if sq_errs else 0.0,
            'entries': rows,
        }

    return {
        'elite_cut_0531': _audit_list([0.531]),
        'foul_play_8_asks': _audit_list([k / 24.0 for k in FOUL_PLAY_ASK_NUMERATORS]),
        'foul_play_support_7_asks': _audit_list([k / 24.0 for k in FOUL_PLAY_ASK_NUMERATORS[:-1]]),
        'bc_23_asks': _audit_list([k / 24.0 for k in BC_ASK_NUMERATORS]),
        'uniform_rounding_theoretical_mse': (0.01 ** 2) / 12.0,
    }
