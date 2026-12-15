"""Data representation, compact end-padded BPE serialization, atomic union codec, and unified
legality judging for the Net84 vs. BPE 50,280-token phase-change experiment (#566).

Key design invariants (issue #566 locked decisions, 2026-12-04):
  - Compact delimited serialization (Option A, standard MDLM/LLaDA end-only [EOS] padding):
      6 newline-separated Pokémon lines, each with 9 pipe-delimited fields:
          Species|Ability|Item|Move1|Move2|Move3|Move4|Nature|hp atk def spa spd spe
      Empty item/move/nature slots serialize as `None` (1 BPE token, zero boundary merges with `|`).
      Every team is padded strictly at the end with Ettin's native sequence terminator `[SEP]`
      (token ID `50282`, alias `[EOS]`) up to `MAX_SEQ_LEN = 272` (multiple of 8; covers 100%
      of all 218,423 rows in `lossdata84_foul_play_ridge_214k.npz`, whose max length is 258).
      Zero mid-team `[PAD]` tokens; trailing `[SEP]`/`[EOS]` tokens are masked and predicted under
      the same `t ~ U(1e-3, 1)` linear i.i.d. schedule.
  - Exact bit-for-bit parity between fast pre-tokenized batch assembly (`CompactBpeBatcher`) and
    full-string `tokenizer(text, add_special_tokens=False)`.
  - Unified judging (`judge_compact_team` and `judge_atomic_row`) applying the exact same Showdown
    validator, 17-rule `inplace_prompt_grid.RULES` breakdown, training-copy detection, and
    effective species count across atomic and BPE arms.
"""
from __future__ import annotations

import math
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pydantic import BaseModel, ConfigDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import ettin_mdlm_data as edata
import inplace_prompt_grid as ipg
import mask_paste

EMPTY_FIELD_TEXT = 'None'
MAX_SEQ_LEN = 272
ATOMIC_SEQ_LEN = 84
ETTIN_VOCAB_ROWS = 50368
ETTIN_REAL_VOCAB = 50280
ETTIN_CLS_ID = 50281  # ModernBERT/Ettin `[CLS]` origin anchor token
ETTIN_EOS_ID = 50282  # ModernBERT/Ettin `[SEP]` sequence terminator (eos_token is None in config)
ETTIN_MASK_ID = 50284
STAT_COUNT = 6
STAT_VALUES = 33  # Stat Points 0..32

# Field sequence for 17-rule `inplace_prompt_grid.rule_breaks` over one 6-Pokémon blank canvas.
_TEAM_NAME_FIELDS: tuple[str, ...] = tuple(
    field
    for _ in range(6)
    for field in ('species', 'ability', 'item', 'moves', 'moves', 'moves', 'moves', 'nature')
)


def _fmt_field(name: str) -> str:
    return EMPTY_FIELD_TEXT if not name else name


def _parse_optional_field(raw: str) -> str:
    text = raw.strip()
    if text == '' or text.lower() == EMPTY_FIELD_TEXT.lower():
        return ''
    return text


def format_compact_team(row: Sequence[int] | np.ndarray, vocab: edata.RegMBVocab) -> str:
    """Serialize one 84-field `.npz` row into 6 compact `|`-delimited lines (empty -> `None`)."""
    vals = [int(v) for v in row]
    lines: list[str] = []
    for s in range(6):
        b = s * 8
        species = _fmt_field(edata.display_name(vocab, 'species', vals[b + 0]))
        ability = _fmt_field(edata.display_name(vocab, 'ability', vals[b + 1]))
        item = _fmt_field(edata.display_name(vocab, 'item', vals[b + 2]))
        moves = [_fmt_field(edata.display_name(vocab, 'move', vals[b + 3 + j])) for j in range(4)]
        nature = _fmt_field(edata.display_name(vocab, 'nature', vals[b + 7]))
        sps = ' '.join(str(vals[48 + s * 6 + j] - 1) for j in range(6))
        lines.append('|'.join([species, ability, item, *moves, nature, sps]))
    return '\n'.join(lines)


def _parse_stat_points(slot_num: int, raw: str) -> dict[str, int]:
    sp_tokens = raw.strip().split()
    if len(sp_tokens) != 6:
        raise ValueError(f'slot {slot_num}: expected 6 Stat Point integers, got {len(sp_tokens)}')
    sp_vals: list[int] = []
    for tok in sp_tokens:
        if not tok.isdigit():
            raise ValueError(f'slot {slot_num}: non-integer Stat Point {tok!r}')
        sp_vals.append(int(tok))
    return {stat: sp_vals[j] for j, stat in enumerate(mask_paste.STATS)}


def _parse_compact_slot(slot_num: int, line: str) -> dict[str, Any]:
    parts = line.split('|')
    if len(parts) != 9:
        raise ValueError(f'slot {slot_num}: expected 9 pipe-delimited fields, got {len(parts)}')
    species = parts[0].strip()
    ability = parts[1].strip()
    if not species or species.lower() == EMPTY_FIELD_TEXT.lower():
        raise ValueError(f'slot {slot_num}: missing species')
    if not ability or ability.lower() == EMPTY_FIELD_TEXT.lower():
        raise ValueError(f'slot {slot_num}: missing ability')
    return {
        'slot': slot_num,
        'species': species,
        'ability': ability,
        'item': _parse_optional_field(parts[2]),
        'moves': [_parse_optional_field(parts[3 + j]) for j in range(4)],
        'nature': _parse_optional_field(parts[7]),
        'statPoints': _parse_stat_points(slot_num, parts[8]),
        'ivs': dict.fromkeys(mask_paste.STATS, 31),
        'level': 50,
    }


def parse_compact_team(
    raw_text: str,
    *,
    eos_token: str = '[SEP]',
    cls_token: str | None = '[CLS]',
) -> mask_paste.Team:
    """Parse compact delimited text (stripping leading `cls_token`, truncated at first `eos_token`).

    Raises `ValueError` with a descriptive message if the text does not parse into 6 valid Pokémon records.
    """
    text = raw_text
    if eos_token:
        cut = text.find(eos_token)
        if cut != -1:
            text = text[:cut]
    text = text.strip()
    if cls_token and text.startswith(cls_token):
        text = text[len(cls_token):]
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) != 6:
        raise ValueError(f'expected 6 Pokémon lines, got {len(lines)}')
    return [_parse_compact_slot(idx + 1, line) for idx, line in enumerate(lines)]


def resolve_eos_token(tokenizer: Any) -> tuple[str, int]:
    """Return `(eos_str, eos_id)` for end-only padding (`eos_token` if defined, else `[SEP]`)."""
    if getattr(tokenizer, 'eos_token', None) is not None and getattr(tokenizer, 'eos_token_id', None) is not None:
        return str(tokenizer.eos_token), int(tokenizer.eos_token_id)
    if getattr(tokenizer, 'sep_token', None) is not None and getattr(tokenizer, 'sep_token_id', None) is not None:
        return str(tokenizer.sep_token), int(tokenizer.sep_token_id)
    raise ValueError('tokenizer defines neither eos_token nor sep_token')


def resolve_cls_token(tokenizer: Any) -> tuple[str, int]:
    """Return `(cls_str, cls_id)` for unmasked origin anchoring (`cls_token` if defined, else `bos_token`)."""
    if getattr(tokenizer, 'cls_token', None) is not None and getattr(tokenizer, 'cls_token_id', None) is not None:
        return str(tokenizer.cls_token), int(tokenizer.cls_token_id)
    if getattr(tokenizer, 'bos_token', None) is not None and getattr(tokenizer, 'bos_token_id', None) is not None:
        return str(tokenizer.bos_token), int(tokenizer.bos_token_id)
    raise ValueError('tokenizer defines neither cls_token nor bos_token')


class CompactBpeLengthStats(BaseModel):
    """Exact token-length statistics over an 84-field dataset table."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    n_rows: int
    min_len: int
    mean_len: float
    std_len: float
    p50_len: float
    p90_len: float
    p99_len: float
    p999_len: float
    max_len: int
    max_seq_len: int
    exceeding_max_seq_len: int
    mean_eos_share: float


class CompactBpeBatcher:
    """Fast pre-tokenized end-padded BPE batcher matching `tokenizer(format_compact_team)` bit-for-bit."""

    def __init__(
        self,
        tokenizer: Any,
        vocab: edata.RegMBVocab | None = None,
        *,
        max_seq_len: int = MAX_SEQ_LEN,
        prepend_cls: bool = False,
        verify_boundaries: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.vocab = edata.load_regmb_vocab() if vocab is None else vocab
        self.empty_move_id = edata.empty_move_token_id(self.vocab)
        self.eos_token, self.eos_id = resolve_eos_token(tokenizer)
        self.prepend_cls = bool(prepend_cls)
        if self.prepend_cls:
            self.cls_token: str | None
            self.cls_id: int | None
            self.cls_token, self.cls_id = resolve_cls_token(tokenizer)
            self.prefix_ids: tuple[int, ...] = (int(self.cls_id),)
        else:
            self.cls_token = None
            self.cls_id = None
            self.prefix_ids = ()
        self.mask_id = int(tokenizer.mask_token_id)
        self.max_seq_len = int(max_seq_len)
        self.vocab_rows = max(ETTIN_VOCAB_ROWS, len(tokenizer))

        pipe_ids = tokenizer('|', add_special_tokens=False)['input_ids']
        nl_ids = tokenizer('\n', add_special_tokens=False)['input_ids']
        if len(pipe_ids) != 1 or len(nl_ids) != 1:
            raise ValueError(f'Expected single-token delimiters, got pipe={pipe_ids}, nl={nl_ids}')
        self.pipe_id = int(pipe_ids[0])
        self.nl_id = int(nl_ids[0])

        self._pt: dict[str, list[list[int]]] = {
            field: self._pretokenize_field(field, verify_boundaries=verify_boundaries)
            for field in ('species', 'ability', 'item', 'move', 'nature')
        }
        self._pt_sp0: list[list[int]] = [[]] + [
            [int(t) for t in tokenizer(str(v), add_special_tokens=False)['input_ids']]
            for v in range(STAT_VALUES)
        ]
        self._pt_sp1: list[list[int]] = [[]] + [
            [int(t) for t in tokenizer(f' {v}', add_special_tokens=False)['input_ids']]
            for v in range(STAT_VALUES)
        ]
        if verify_boundaries:
            self._verify_stat_boundaries()

        # Length tables for fast vectorized token-length computation across 214k+ rows.
        self._lens = {f: np.array([len(x) for x in lst], dtype=np.int32) for f, lst in self._pt.items()}
        self._len_sp0 = np.array([len(x) for x in self._pt_sp0], dtype=np.int32)
        self._len_sp1 = np.array([len(x) for x in self._pt_sp1], dtype=np.int32)

    def _pretokenize_field(self, field: str, *, verify_boundaries: bool) -> list[list[int]]:
        entries: list[list[int]] = [[]]
        for idx in range(1, len(self.vocab.itos[field])):
            text = _fmt_field(edata.display_name(self.vocab, field, idx))
            ids = [int(t) for t in self.tokenizer(text, add_special_tokens=False)['input_ids']]
            if verify_boundaries:
                if field == 'species':
                    cand_start = self.tokenizer(f'{text}|', add_special_tokens=False)['input_ids']
                    cand_nl = self.tokenizer(f'\n{text}|', add_special_tokens=False)['input_ids']
                    if cand_start != [*ids, self.pipe_id] or cand_nl != [self.nl_id, *ids, self.pipe_id]:
                        raise ValueError(f'BPE boundary merge detected for species={text!r}')
                else:
                    cand_mid = self.tokenizer(f'|{text}|', add_special_tokens=False)['input_ids']
                    if cand_mid != [self.pipe_id, *ids, self.pipe_id]:
                        raise ValueError(f'BPE boundary merge detected for {field}={text!r}')
            entries.append(ids)
        return entries

    def _verify_stat_boundaries(self) -> None:
        for v in range(STAT_VALUES):
            cand = self.tokenizer(f'|{v} {v}\n', add_special_tokens=False)['input_ids']
            expected = [self.pipe_id, *self._pt_sp0[v + 1], *self._pt_sp1[v + 1], self.nl_id]
            if cand != expected:
                raise ValueError(f'BPE boundary merge detected for statPoint={v}')

    def sequence_lengths(self, rows_x: np.ndarray) -> np.ndarray:
        """Exact non-EOS token length per 84-field row."""
        rows_np = np.asarray(rows_x, dtype=np.int64)
        f48 = rows_np[:, :48].reshape(-1, 6, 8)
        st = rows_np[:, 48:].reshape(-1, 6, 6)
        mon_lens = (
            self._lens['species'][f48[:, :, 0]]
            + self._lens['ability'][f48[:, :, 1]]
            + self._lens['item'][f48[:, :, 2]]
            + self._lens['move'][f48[:, :, 3]]
            + self._lens['move'][f48[:, :, 4]]
            + self._lens['move'][f48[:, :, 5]]
            + self._lens['move'][f48[:, :, 6]]
            + self._lens['nature'][f48[:, :, 7]]
            + self._len_sp0[st[:, :, 0]]
            + self._len_sp1[st[:, :, 1]]
            + self._len_sp1[st[:, :, 2]]
            + self._len_sp1[st[:, :, 3]]
            + self._len_sp1[st[:, :, 4]]
            + self._len_sp1[st[:, :, 5]]
            + 8  # 8 '|' delimiters per Pokémon
        )
        return mon_lens.sum(axis=1) + 5 + len(self.prefix_ids)  # 5 '\n' delimiters + optional [CLS] prefix

    def length_audit(self, rows_x: np.ndarray) -> CompactBpeLengthStats:
        """Exact token-length audit over `rows_x`."""
        lens = self.sequence_lengths(rows_x)
        exceed = int((lens > self.max_seq_len).sum())
        return CompactBpeLengthStats(
            n_rows=len(lens),
            min_len=int(lens.min()),
            mean_len=float(lens.mean()),
            std_len=float(lens.std()),
            p50_len=float(np.percentile(lens, 50)),
            p90_len=float(np.percentile(lens, 90)),
            p99_len=float(np.percentile(lens, 99)),
            p999_len=float(np.percentile(lens, 99.9)),
            max_len=int(lens.max()),
            max_seq_len=self.max_seq_len,
            exceeding_max_seq_len=exceed,
            mean_eos_share=float(np.maximum(0, self.max_seq_len - lens).mean() / self.max_seq_len),
        )

    def encode_row(self, row: Sequence[int] | np.ndarray) -> list[int]:
        """Encode one 84-field row to exact unpadded BPE token IDs."""
        pt_sp = self._pt['species']
        pt_ab = self._pt['ability']
        pt_it = self._pt['item']
        pt_mv = self._pt['move']
        pt_nt = self._pt['nature']
        pt_s0 = self._pt_sp0
        pt_s1 = self._pt_sp1
        pipe_id = self.pipe_id
        nl_id = self.nl_id
        out: list[int] = list(self.prefix_ids)
        for s in range(6):
            if s > 0:
                out.append(nl_id)
            b = s * 8
            out.extend(pt_sp[int(row[b + 0])])
            out.append(pipe_id)
            out.extend(pt_ab[int(row[b + 1])])
            out.append(pipe_id)
            out.extend(pt_it[int(row[b + 2])])
            out.append(pipe_id)
            out.extend(pt_mv[int(row[b + 3])])
            out.append(pipe_id)
            out.extend(pt_mv[int(row[b + 4])])
            out.append(pipe_id)
            out.extend(pt_mv[int(row[b + 5])])
            out.append(pipe_id)
            out.extend(pt_mv[int(row[b + 6])])
            out.append(pipe_id)
            out.extend(pt_nt[int(row[b + 7])])
            out.append(pipe_id)
            sb = 48 + s * 6
            out.extend(pt_s0[int(row[sb + 0])])
            out.extend(pt_s1[int(row[sb + 1])])
            out.extend(pt_s1[int(row[sb + 2])])
            out.extend(pt_s1[int(row[sb + 3])])
            out.extend(pt_s1[int(row[sb + 4])])
            out.extend(pt_s1[int(row[sb + 5])])
        return out

    def encode_batch(self, rows_x: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `[B, 84]` rows to `(input_ids [B, max_seq_len], content_lens [B])` padded with `eos_id`."""
        rows_np = np.asarray(rows_x, dtype=np.int64)
        bsz = len(rows_np)
        out = np.full((bsz, self.max_seq_len), self.eos_id, dtype=np.int64)
        lens = np.empty(bsz, dtype=np.int64)
        for i in range(bsz):
            seq = self.encode_row(rows_np[i])
            n = len(seq)
            if n > self.max_seq_len:
                raise ValueError(f'row {i} tokenized length {n} exceeds max_seq_len={self.max_seq_len}')
            out[i, :n] = seq
            lens[i] = n
        return torch.from_numpy(out), torch.from_numpy(lens)

    def decode_ids(self, row_ids: Sequence[int]) -> str:
        """Decode one sequence of token IDs preserving special tokens so `[SEP]` truncation is exact."""
        return str(self.tokenizer.decode([int(t) for t in row_ids], skip_special_tokens=False))


class AtomicUnionCodec:
    """Bijective codec mapping the 84-field typed token IDs into one shared union vocabulary (Stage 3).

    Token `0` is `[MASK]`; non-zero values for `(species, ability, item, move, nature, stat)` occupy
    disjoint contiguous offset ranges so one tied embedding + one tied linear head can represent all 84
    columns without type-specific heads.
    """

    FIELD_ORDER: tuple[str, ...] = ('species', 'ability', 'item', 'move', 'nature', 'stat')

    def __init__(self, vocab: edata.RegMBVocab | None = None) -> None:
        self.vocab = edata.load_regmb_vocab() if vocab is None else vocab
        self.offsets: dict[str, int] = {}
        self.counts: dict[str, int] = {}
        cursor = 1  # 0 is [MASK]
        for field in ('species', 'ability', 'item', 'move', 'nature'):
            n_vals = len(self.vocab.itos[field]) - 1  # exclude 0 ([MASK])
            self.offsets[field] = cursor
            self.counts[field] = n_vals
            cursor += n_vals
        self.offsets['stat'] = cursor
        self.counts['stat'] = STAT_VALUES  # 0..32 (stored as 1..33 in .npz)
        cursor += STAT_VALUES
        self.vocab_size = cursor
        self.mask_id = 0

        col_offsets = np.zeros(ATOMIC_SEQ_LEN, dtype=np.int64)
        col_sizes = np.zeros(ATOMIC_SEQ_LEN, dtype=np.int64)
        col_fields: list[str] = []
        for s in range(6):
            base = s * 8
            for off, field in (
                (0, 'species'), (1, 'ability'), (2, 'item'),
                (3, 'move'), (4, 'move'), (5, 'move'), (6, 'move'), (7, 'nature'),
            ):
                col_offsets[base + off] = self.offsets[field]
                col_sizes[base + off] = self.counts[field]
                col_fields.append(field)
        for c in range(48, ATOMIC_SEQ_LEN):
            col_offsets[c] = self.offsets['stat']
            col_sizes[c] = self.counts['stat']
            col_fields.append('stat')
        self.col_offsets = col_offsets
        self.col_sizes = col_sizes
        self.col_fields = tuple(col_fields)

    def encode_rows(self, rows_x: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Convert `.npz` `[B, 84]` typed tokens (`0 = [MASK]`, `1..K` values) to union IDs (`0 = [MASK]`)."""
        x = torch.as_tensor(rows_x, dtype=torch.long)
        offs = torch.as_tensor(self.col_offsets, dtype=torch.long, device=x.device).unsqueeze(0)
        return torch.where(x == 0, torch.zeros_like(x), x - 1 + offs)

    def decode_row_to_team_or_error(self, union_row: Sequence[int]) -> tuple[mask_paste.Team | None, str | None]:
        """Decode one 84-token union row to a Mask Lab Team; returns `(None, error)` if any token crosses field types."""
        vals = [int(v) for v in union_row]
        if len(vals) != ATOMIC_SEQ_LEN:
            return None, f'expected 84 tokens, got {len(vals)}'
        local = np.zeros(ATOMIC_SEQ_LEN, dtype=np.int64)
        for c, uval in enumerate(vals):
            off = int(self.col_offsets[c])
            sz = int(self.col_sizes[c])
            if not (off <= uval < off + sz):
                return None, f'column {c} ({self.col_fields[c]}) predicted wrong-type union token {uval}'
            local[c] = (uval - off) + 1
        return edata.decode_team_84(local, self.vocab), None


def _extract_team_name_values(team: mask_paste.Team) -> list[str]:
    vals: list[str] = []
    for mon in team:
        assert mon is not None
        vals.append(str(mon['species']))
        vals.append(str(mon['ability']))
        vals.append(str(mon['item']))
        vals.extend(str(m) for m in mon['moves'])
        vals.append(str(mon['nature']))
    return vals


def judge_parsed_team(
    team: mask_paste.Team | None,
    *,
    parse_error: str | None,
    validate: Callable[[str], str | None],
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]] | None = None,
) -> dict[str, Any]:
    """Judge one decoded team through Showdown + all 17 `inplace_prompt_grid.RULES`."""
    out: dict[str, Any] = {
        'reads_as_team': team is not None,
        'visible_kept': True if team is not None else None,
        'regmb_names': None,
        'showdown_errors': None,
        'showdown_accepts': False,
        'legal': False,
        'failed': None,
        'reasons': [],
        'team': team,
        'copied_train': False,
    }
    if team is None:
        out['failed'] = 'parses'
        out['reasons'] = [ipg.reason_group(parse_error or 'parse error')]
        none_vals: list[str | None] = [None] * len(_TEAM_NAME_FIELDS)
        out['rules'] = ipg.rule_breaks(_TEAM_NAME_FIELDS, none_vals, regmb_names, out, None)
        return out

    values = _extract_team_name_values(team)
    bad = [
        (f, v)
        for f, v in zip(_TEAM_NAME_FIELDS, values, strict=True)
        if ipg.to_id(v) not in regmb_names[f]
    ]
    out['regmb_names'] = not bad
    paste = mask_paste.team_paste(team)
    errors = validate(paste)
    out['showdown_errors'] = [] if errors is None else [e for e in errors.split('; ') if not e.startswith('(')]
    out['showdown_accepts'] = errors is None
    if bad:
        out['failed'] = 'regmb'
        out['reasons'] = sorted({f'not a Reg M-B {ipg.FIELD_NAMES[f]}' for f, _ in bad})
    elif errors is not None:
        out['failed'] = 'showdown'
        out['reasons'] = sorted({ipg.reason_group(e) for e in out['showdown_errors']})
    out['legal'] = out['failed'] is None
    out['rules'] = ipg.rule_breaks(_TEAM_NAME_FIELDS, values, regmb_names, out, team)
    if known_train_keys is not None:
        out['copied_train'] = edata.canonical_team_key_from_team(team) in known_train_keys
    return out


def judge_compact_team(
    raw_text: str,
    validate: Callable[[str], str | None],
    *,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]] | None = None,
    eos_token: str = '[SEP]',
    cls_token: str | None = '[CLS]',
) -> dict[str, Any]:
    """Parse and judge one compact delimited BPE team output."""
    try:
        team = parse_compact_team(raw_text, eos_token=eos_token, cls_token=cls_token)
        parse_error = None
    except ValueError as exc:
        team = None
        parse_error = str(exc)
    verdict = judge_parsed_team(
        team,
        parse_error=parse_error,
        validate=validate,
        regmb_names=regmb_names,
        known_train_keys=known_train_keys,
    )
    verdict['raw_text'] = raw_text
    return verdict


def judge_atomic_row(
    row84: Sequence[int] | np.ndarray,
    vocab: edata.RegMBVocab,
    validate: Callable[[str], str | None],
    *,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]] | None = None,
) -> dict[str, Any]:
    """Decode and judge one atomic 84-field row through the exact same unified Showdown/RULES path."""
    team = edata.decode_team_84(row84, vocab)
    return judge_parsed_team(
        team,
        parse_error=None,
        validate=validate,
        regmb_names=regmb_names,
        known_train_keys=known_train_keys,
    )


def effective_species_from_verdicts(verdicts: Sequence[dict[str, Any]]) -> dict[str, float | int]:
    """Compute `effective_species = exp(H)`, `distinct_species`, and `distinct_lineups` over parsed teams."""
    teams = [v['team'] for v in verdicts if v.get('team') is not None]
    if not teams:
        return {'parsed_teams': 0, 'distinct_lineups': 0, 'distinct_species': 0, 'effective_species': 0.0}
    sp_counts: Counter[str] = Counter()
    lineups: set[tuple[str, ...]] = set()
    for team in teams:
        sp_ids = [ipg.to_id(str(mon['species'])) for mon in team if mon is not None]
        for s in sp_ids:
            if s:
                sp_counts[s] += 1
        lineups.add(tuple(sorted(sp_ids)))
    total = sum(sp_counts.values())
    if total == 0:
        eff = 0.0
    else:
        entropy = -sum((c / total) * math.log(c / total) for c in sp_counts.values())
        eff = math.exp(entropy)
    return {
        'parsed_teams': len(teams),
        'distinct_lineups': len(lineups),
        'distinct_species': len(sp_counts),
        'effective_species': float(eff),
    }


def summarize_eos_diagnostics(
    filled_ids: torch.Tensor | np.ndarray,
    commit_rank: torch.Tensor | np.ndarray,
    *,
    eos_id: int,
    prefix_len: int = 0,
) -> dict[str, Any]:
    """Summarize end-only `[SEP]`/`[EOS]` termination & commit-rank behavior on Stage 2 BPE samples."""
    ids_np = filled_ids.detach().cpu().numpy() if isinstance(filled_ids, torch.Tensor) else np.asarray(filled_ids)
    rank_np = commit_rank.detach().cpu().numpy() if isinstance(commit_rank, torch.Tensor) else np.asarray(commit_rank)
    if prefix_len > 0:
        ids_np = ids_np[:, int(prefix_len):]
        rank_np = rank_np[:, int(prefix_len):]
    bsz, seq_len = ids_np.shape
    denom = float(max(seq_len - 1, 1))
    is_eos = ids_np == int(eos_id)
    eos_ranks = rank_np[is_eos]
    content_ranks = rank_np[~is_eos]

    first_eos_positions: list[int] = []
    mid_content_after_eos = 0
    has_eos_count = 0
    for i in range(bsz):
        row = is_eos[i]
        eos_pos = np.flatnonzero(row)
        if len(eos_pos) == 0:
            first_eos_positions.append(seq_len)
            continue
        has_eos_count += 1
        first = int(eos_pos[0])
        first_eos_positions.append(first)
        if bool((~row[first:]).any()):
            mid_content_after_eos += 1

    return {
        'eos_token_share': float(is_eos.mean()) if is_eos.size else 0.0,
        'has_eos_share': (has_eos_count / bsz) if bsz else 0.0,
        'mean_first_eos_pos': float(np.mean(first_eos_positions)) if first_eos_positions else 0.0,
        'min_first_eos_pos': int(min(first_eos_positions)) if first_eos_positions else 0,
        'max_first_eos_pos': int(max(first_eos_positions)) if first_eos_positions else 0,
        'content_after_eos_share': (mid_content_after_eos / bsz) if bsz else 0.0,
        'mean_eos_commit_rank_norm': float(eos_ranks.mean() / denom) if eos_ranks.size else None,
        'mean_content_commit_rank_norm': float(content_ranks.mean() / denom) if content_ranks.size else None,
    }


def aggregate_legality(verdicts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate verdicts into `illegal_share`, `rule_shares`, `copied_share`, and `effective_species`."""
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
            total_errors += max(1, len(v['showdown_errors']))
        else:
            total_errors += 1
        for reason in v.get('reasons') or ():
            reason_counter[reason] += 1
    div = effective_species_from_verdicts(verdicts)
    return {
        'legality_teams': n,
        'legal_count': legal_n,
        'illegal_share': (1.0 - legal_n / n) if n else 1.0,
        'legal_share': (legal_n / n) if n else 0.0,
        'unreadable_share': (unreadable_n / n) if n else 1.0,
        'errors_per_team': (total_errors / n) if n else 0.0,
        'copied_share': (copied_n / n) if n else 0.0,
        'effective_species': div['effective_species'],
        'distinct_species': div['distinct_species'],
        'distinct_lineups': div['distinct_lineups'],
        'rule_shares': shares,
        'rule_counts': counts,
        'rejection_reasons': [[r, c] for r, c in reason_counter.most_common(8)],
    }
