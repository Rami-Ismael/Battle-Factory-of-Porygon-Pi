"""Canonical Pokémon team representation, text/JSON/84-field codecs, and team identity keys.

Pure-Python module with zero torch, transformers, Modal, or `/tmp/vgc-pilot` dependencies so every
active Byte-Pair Encoding (BPE) diffusion, evaluation, matchup-database, and Continuous Integration
(CI) caller shares one canonical definition of:

- Showdown ASCII identifier normalization (`to_id`) and neutral Stat Alignment folding.
- `PokemonSlot`: frozen, hashable, defensively copied representation of one Pokémon set on a team
  (with normalized non-31 IVs and `slot` excluded from value equality).
- Showdown paste parsing and formatting (handling Pokédex-verified nicknames, gender markers,
  itemless slots, missing blank lines between ` @ ` slots, `Type: Null`, Tera Type, EVs/Stat
  Points, and non-31 IVs without import-time reads outside the repository).
- Compact JSON encoding/decoding (`json_pieces`, `team_json`, `team_from_json`, `slots_from_json`).
- Regulation M-B vocabulary and 84-field `.npz` decoding (`RegMBVocab`, `decode_slots_84`).
- Canonical 48-field SHA-1, 84-field tuple, 6-species line-up, and canonical paste SHA-256 keys,
  plus held-out exclusion loading and repository-backed Pokédex species-key lookups.

Note on 48-field move ordering: empty move strings are omitted before sorting and padded with `""`
at the end (matching `masked_lora_trainer` and parsed Showdown pastes, so a padded Mask Lab slot
with fewer than 4 moves hashes identically to its Showdown paste).
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator
from pathlib import Path
from types import MappingProxyType
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = CODE_DIR / 'data'
VOCAB_FILE = DATA_DIR / 'regmb-vocabulary.json'
EXCLUDED_TEAMS_FILE = DATA_DIR / 'masked-lora-excluded-teams.json'
POKEDEX_FILE = DATA_DIR / 'pokedex.json'

STATS: tuple[str, ...] = ('HP', 'Atk', 'Def', 'SpA', 'SpD', 'Spe')
JSON_FIELDS: tuple[str, ...] = ('species', 'item', 'ability', 'nature', 'moves', 'statPoints')
NEUTRAL_NATURES: frozenset[str] = frozenset({'bashful', 'docile', 'hardy', 'quirky', 'serious'})

_STAT_LOOKUP: Mapping[str, str] = MappingProxyType({s.lower(): s for s in STATS})
_METADATA_PREFIXES: tuple[str, ...] = (
    'ability:',
    'evs:',
    'ivs:',
    'tera type:',
    'level:',
    'shiny:',
    'happiness:',
    'hidden power:',
)

Slot = dict[str, Any]
Team = list[Slot | None]
ValuePath = tuple[Any, ...]
Piece = str | tuple[ValuePath, Any]


# ---------------------------------------------------------------------------
# Hashable immutable int mapping
# ---------------------------------------------------------------------------

class FrozenIntMap(Mapping[str, int]):
    """Immutable, hashable, defensively copied `Mapping[str, int]` backed by a tuple of pairs."""

    __slots__ = ('_data', '_items')

    def __init__(self, pairs: Sequence[tuple[str, int]]) -> None:
        frozen = tuple((str(k), int(v)) for k, v in pairs)
        self._items = frozen
        self._data = dict(frozen)

    def __getitem__(self, key: str) -> int:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FrozenIntMap):
            return self._items == other._items
        if isinstance(other, Mapping):
            return self._data == dict(other)
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._items)

    def __repr__(self) -> str:
        return f'FrozenIntMap({self._data!r})'


_EMPTY_STATS = FrozenIntMap([(k, 0) for k in STATS])
_EMPTY_IVS = FrozenIntMap(())
_DEFAULT_IVS_31: Mapping[str, int] = MappingProxyType(dict.fromkeys(STATS, 31))


# ---------------------------------------------------------------------------
# Identifier and Stat Alignment normalization
# ---------------------------------------------------------------------------

def to_id(text: str | None) -> str:
    """Normalize a Pokémon Showdown identifier to lowercase ASCII alphanumerics (`toID`)."""
    return re.sub(r'[^a-z0-9]', '', (text or '').lower())


def normalize_nature(text: str | None, *, display: bool = False) -> str:
    """Normalize a Stat Alignment, folding all five neutral alignments to Serious / serious."""
    raw = (text or '').strip()
    nid = to_id(raw)
    if nid in NEUTRAL_NATURES:
        return 'Serious' if display else 'serious'
    return raw if display else nid


# ---------------------------------------------------------------------------
# Canonical frozen PokemonSlot representation
# ---------------------------------------------------------------------------

def _freeze_stats(raw: Mapping[str, Any] | None) -> FrozenIntMap:
    if raw is None:
        return _EMPTY_STATS
    pairs: list[tuple[str, int]] = []
    for k in STATS:
        val = raw.get(k, 0)
        if val is None:
            raise ValueError(f'stat {k!r} cannot be None')
        pairs.append((k, int(val)))
    return FrozenIntMap(pairs)


def _freeze_ivs(raw: Mapping[str, Any] | None) -> FrozenIntMap:
    """Store only non-31 IV entries in canonical `STATS` order so empty and all-31 IVs compare equal."""
    if not raw:
        return _EMPTY_IVS
    pairs: list[tuple[str, int]] = []
    for k in STATS:
        if k in raw and raw[k] is not None:
            val = int(raw[k])
            if val != 31:
                pairs.append((k, val))
    return FrozenIntMap(pairs) if pairs else _EMPTY_IVS


def _require_str_field(data: Mapping[str, Any], key: str, *, allow_missing: bool = False) -> str:
    if key not in data:
        if allow_missing:
            return ''
        raise ValueError(f'missing required field {key!r}')
    val = data[key]
    if val is None:
        raise ValueError(f'field {key!r} cannot be None')
    return str(val)


def _extract_stats_from_mapping(data: Mapping[str, Any]) -> Mapping[str, int] | None:
    for key in ('stats', 'statPoints', 'evs'):
        if key in data:
            val = data[key]
            if val is None:
                raise ValueError(f'field {key!r} cannot be None')
            if not isinstance(val, Mapping):
                raise ValueError(f'field {key!r} must be a mapping, got {type(val).__name__}')
            return val
    return None


class PokemonSlot(BaseModel):
    """Canonical immutable, hashable representation of one Pokémon set on a team."""

    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

    species: str
    item: str = ''
    ability: str = ''
    nature: str = ''
    moves: tuple[str, ...] = ()
    stats: Mapping[str, int] = Field(default_factory=lambda: _EMPTY_STATS)
    tera: str = ''
    ivs: Mapping[str, int] = Field(default_factory=lambda: _EMPTY_IVS)
    level: int = 50
    slot: int | None = None

    @field_validator('species', 'item', 'ability', 'nature', 'tera', mode='after')
    @classmethod
    def _strip_text(cls, value: str) -> str:
        return value.strip()

    @field_validator('moves', mode='after')
    @classmethod
    def _strip_moves(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(m.strip() for m in value)

    @field_validator('stats', mode='after')
    @classmethod
    def _freeze_stats_field(cls, value: Mapping[str, int]) -> FrozenIntMap:
        # Always defensively copy into FrozenIntMap so external dict/MappingProxy mutations never leak.
        return _freeze_stats(value)

    @field_validator('ivs', mode='after')
    @classmethod
    def _freeze_ivs_field(cls, value: Mapping[str, int]) -> FrozenIntMap:
        return _freeze_ivs(value)

    @field_serializer('stats', 'ivs')
    def _serialize_frozen_map(self, value: Mapping[str, int]) -> dict[str, int]:
        return dict(value)

    def _identity_tuple(self) -> tuple[Any, ...]:
        return (
            self.species,
            self.item,
            self.ability,
            self.nature,
            self.moves,
            self.stats,
            self.tera,
            self.ivs,
            self.level,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PokemonSlot):
            return NotImplemented
        return self._identity_tuple() == other._identity_tuple()

    def __hash__(self) -> int:
        return hash(self._identity_tuple())

    @classmethod
    def from_mapping(cls, data: PokemonSlot | Mapping[str, Any]) -> PokemonSlot:
        """Convert a `PokemonSlot` or legacy slot dictionary (`statPoints`/`evs`, `tera`/`tera_type`).

        Raises `ValueError` if required fields (`species`, `ability`, `nature`, `moves`, or any
        explicitly supplied `item`/`stats`/`statPoints`/`evs`) are `None`.
        """
        if isinstance(data, cls):
            return data
        species = _require_str_field(data, 'species')
        item = _require_str_field(data, 'item', allow_missing=True)
        ability = _require_str_field(data, 'ability', allow_missing=True)
        nature = _require_str_field(data, 'nature', allow_missing=True)
        raw_moves = data.get('moves', ())
        if raw_moves is None or any(m is None for m in raw_moves):
            raise ValueError("field 'moves' cannot be None or contain None")
        raw_stats = _extract_stats_from_mapping(data)
        raw_tera = data.get('tera') if 'tera' in data else data.get('tera_type')
        raw_level = data.get('level', 50)
        return cls(
            species=species,
            item=item,
            ability=ability,
            nature=nature,
            moves=tuple(str(m) for m in raw_moves),
            stats=_freeze_stats(raw_stats),
            tera='' if raw_tera is None else str(raw_tera),
            ivs=_freeze_ivs(data.get('ivs')),
            level=50 if raw_level is None else int(raw_level),
            slot=data.get('slot'),
        )

    def non_default_ivs(self) -> dict[str, int]:
        """Return only IV entries explicitly differing from 31, in canonical `STATS` order."""
        return {k: self.ivs[k] for k in STATS if k in self.ivs and self.ivs[k] != 31}

    def to_mask_lab_dict(self, slot_number: int | None = None) -> Slot:
        """Project to a Mask Lab / Ettin slot dictionary (`statPoints`, 4-move list, 31-default IVs)."""
        moves = [m for m in self.moves[:4]]
        if len(moves) < 4:
            moves.extend([''] * (4 - len(moves)))
        ivs = {k: self.ivs.get(k, 31) for k in STATS}
        return {
            'slot': slot_number if slot_number is not None else (self.slot or 1),
            'species': self.species,
            'item': self.item,
            'ability': self.ability,
            'moves': moves,
            'nature': self.nature,
            'statPoints': {k: self.stats[k] for k in STATS},
            'ivs': ivs,
            'level': self.level,
        }

    def to_matchup_dict(self) -> dict[str, Any]:
        """Project to a `matchup_db` canonical slot dictionary (`evs`, optional `tera` and non-31 `ivs`)."""
        out: dict[str, Any] = {
            'species': self.species,
            'item': self.item,
            'ability': self.ability,
            'nature': self.nature,
            'evs': {k: self.stats[k] for k in STATS},
            'moves': list(self.moves),
        }
        if self.tera:
            out['tera'] = self.tera
        non_31 = self.non_default_ivs()
        if non_31:
            out['ivs'] = non_31
        return out

    def to_olmo_dict(self) -> dict[str, Any]:
        """Project to an OLMo benchmark slot dictionary (`evs`, `tera_type`, 6-stat `ivs` when non-31 present, `level`)."""
        return {
            'species': self.species,
            'item': self.item,
            'ability': self.ability,
            'level': self.level,
            'tera_type': self.tera,
            'evs': {k: self.stats[k] for k in STATS},
            'ivs': {k: self.ivs.get(k, 31) for k in STATS} if self.ivs else {},
            'nature': self.nature,
            'moves': list(self.moves),
        }


SlotInput = PokemonSlot | Mapping[str, Any]
TeamSlots = tuple[PokemonSlot, ...]


def coerce_slot(slot: SlotInput) -> PokemonSlot:
    """Return `slot` as a canonical `PokemonSlot`."""
    return slot if isinstance(slot, PokemonSlot) else PokemonSlot.from_mapping(slot)


# ---------------------------------------------------------------------------
# Repository-backed Pokédex lookup (CI-safe, zero /tmp/vgc-pilot reads)
# ---------------------------------------------------------------------------

def _dex_id(text: str) -> str:
    """Normalize a species name to a Pokédex lookup ID, stripping diacritics via NFKD."""
    return to_id(unicodedata.normalize("NFKD", text))


@functools.lru_cache(maxsize=4)
def _load_pokedex_cached(path_str: str) -> tuple[Mapping[str, dict[str, Any]], frozenset[str]]:
    raw = json.loads(Path(path_str).read_text())
    by_id: dict[str, dict[str, Any]] = {}
    names: set[str] = set()
    for key, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        k_id = _dex_id(key)
        by_id[k_id] = entry
        names.add(k_id)
        name = entry.get('name')
        if isinstance(name, str) and name:
            n_id = _dex_id(name)
            by_id.setdefault(n_id, entry)
            names.add(n_id)
    return MappingProxyType(by_id), frozenset(names)


def dex_entry(species: str, *, pokedex_path: Path = POKEDEX_FILE) -> dict[str, Any] | None:
    """Look up a species entry in repo-tracked `code/data/pokedex.json` by normalized ID."""
    by_id, _ = _load_pokedex_cached(str(pokedex_path))
    return by_id.get(_dex_id(species))


def dex_species_ids(*, pokedex_path: Path = POKEDEX_FILE) -> frozenset[str]:
    """Return all normalized species IDs known in `code/data/pokedex.json`."""
    _, names = _load_pokedex_cached(str(pokedex_path))
    return names


_SPECIES_TEXT_TRANS = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u02bc": "'",
    "`": "'",
})


def _clean_display_name(text: str) -> str:
    return unicodedata.normalize("NFC", str(text)).translate(_SPECIES_TEXT_TRANS).strip()


def canonical_species_name(
    name: str,
    *,
    collapse_mega_primal: bool = True,
    collapse_totem: bool = True,
    pokedex_path: Path = POKEDEX_FILE,
) -> str:
    """Return the canonical Pokédex display name for a Pokémon species string.

    Normalizes Unicode NFC (`Flabébé`), curly/typographic apostrophes (`Farfetch'd`,
    `Sirfetch'd`), Unicode gender symbols (`Nidoran♀`/`Nidoran♂`), and resolves
    normalized IDs (`charizardmegax`), Mega/Mega-Z/Primal, and Totem forms
    (preserving regional forms like `Raticate-Alola-Totem` -> `Raticate-Alola`)
    via `code/data/pokedex.json` without stripping suffixes from unknown names.
    """
    cleaned = _clean_display_name(name).replace("\u2640", "-F").replace("\u2642", "-M")
    if not cleaned:
        return ""
    entry = dex_entry(cleaned, pokedex_path=pokedex_path)
    if entry is None:
        return cleaned
    forme = str(entry.get("forme") or "")
    if collapse_totem and "Totem" in forme:
        entry_name = str(entry.get("name") or "")
        stripped = re.sub(r"-Totem$", "", entry_name, flags=re.IGNORECASE)
        target = dex_entry(stripped, pokedex_path=pokedex_path)
        if target is not None:
            entry = target
            forme = str(entry.get("forme") or "")
    if collapse_mega_primal and (forme.startswith("Mega") or forme == "Primal"):
        base_species = entry.get("baseSpecies")
        if isinstance(base_species, str) and base_species:
            target = dex_entry(base_species, pokedex_path=pokedex_path)
            if target is not None:
                entry = target
    canon = entry.get("name")
    return _clean_display_name(canon) if isinstance(canon, str) and canon else cleaned


# ---------------------------------------------------------------------------
# Showdown paste parser & formatter
# ---------------------------------------------------------------------------

def _is_metadata_line(line: str) -> bool:
    low = line.lower()
    return low.startswith(_METADATA_PREFIXES) or low.endswith(' nature')


def _parse_header_line(line: str) -> tuple[str, str]:
    """Parse `Species @ Item`, stripping gender `(M)`/`(F)` and Pokédex-verified nicknames `Nick (Species)`."""
    parts = line.split(' @ ', 1)
    left = re.sub(r'\s*\([MF]\)\s*$', '', parts[0].strip())
    item = parts[1].strip() if len(parts) > 1 else ''
    m = re.match(r'^(.*?)\s*\(([^()]+)\)\s*$', left)
    if m and to_id(m.group(2)) in dex_species_ids():
        return m.group(2).strip(), item
    return left.strip(), item


def _parse_stat_line(line: str, *, default_val: int = 0) -> dict[str, int]:
    """Parse an `EVs:` or `IVs:` line into a 6-stat integer dictionary."""
    out = dict.fromkeys(STATS, default_val)
    body = line.split(':', 1)[1] if ':' in line else line
    for part in body.split('/'):
        m = re.match(r'^\s*(\d+)\s+([A-Za-z]+)\s*$', part.strip())
        if m:
            stat = _STAT_LOOKUP.get(m.group(2).lower())
            if stat is not None:
                out[stat] = int(m.group(1))
    return out


def _apply_paste_line(fields: dict[str, Any], line: str) -> None:
    low = line.lower()
    if low.startswith('ability:'):
        fields['ability'] = line.split(':', 1)[1].strip()
    elif low.startswith('tera type:'):
        fields['tera'] = line.split(':', 1)[1].strip()
    elif low.startswith('level:'):
        m = re.search(r'\d+', line)
        if m:
            fields['level'] = int(m.group(0))
    elif low.startswith('evs:'):
        fields['stats'] = _parse_stat_line(line, default_val=0)
    elif low.startswith('ivs:'):
        fields['ivs'] = _parse_stat_line(line, default_val=31)
    elif low.endswith(' nature'):
        fields['nature'] = line[:-7].strip()
    elif line.startswith('- '):
        fields['moves'].append(line[2:].strip())


def _split_subblocks(lines: list[str]) -> list[list[str]]:
    """Split a non-blank line run into per-Pokémon chunks whenever a later line starts a new ` @ ` slot."""
    chunks: list[list[str]] = []
    cur: list[str] = []
    for ln in lines:
        starts_new = bool(cur) and ' @ ' in ln and not ln.startswith('- ') and not _is_metadata_line(ln)
        if starts_new:
            chunks.append(cur)
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        chunks.append(cur)
    return chunks


def _parse_slot_lines(lines: list[str], slot_number: int) -> PokemonSlot | None:
    if not lines:
        return None
    header = lines[0]
    has_item_sep = ' @ ' in header
    if not has_item_sep and (header.startswith('-') or _is_metadata_line(header)):
        return None
    species, item = _parse_header_line(header)
    if not species or species.startswith('-'):
        return None
    if not has_item_sep and ':' in species and to_id(species) not in dex_species_ids():
        return None
    fields: dict[str, Any] = {
        'species': species,
        'item': item,
        'ability': '',
        'nature': '',
        'moves': [],
        'stats': dict.fromkeys(STATS, 0),
        'tera': '',
        'ivs': {},
        'level': 50,
    }
    for ln in lines[1:]:
        _apply_paste_line(fields, ln)
    return PokemonSlot(
        species=fields['species'],
        item=fields['item'],
        ability=fields['ability'],
        nature=fields['nature'],
        moves=tuple(fields['moves']),
        stats=fields['stats'],
        tera=fields['tera'],
        ivs=fields['ivs'],
        level=fields['level'],
        slot=slot_number,
    )


def parse_showdown_paste(text: str, *, stop_at_heading: bool = False) -> TeamSlots:
    """Parse a multi-Pokémon Showdown paste into canonical `PokemonSlot` tuples."""
    clean = text.replace('\r\n', '\n').replace('\r', '\n').strip()
    if not clean:
        return ()
    out: list[PokemonSlot] = []
    for blk in re.split(r'\n\s*\n', clean):
        if stop_at_heading and blk.strip().startswith('###'):
            if out:
                break
            continue
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if lines and (lines[0].startswith('###') or lines[0].startswith('===')):
            lines = lines[1:]
        for sub in _split_subblocks(lines):
            parsed = _parse_slot_lines(sub, len(out) + 1)
            if parsed is not None:
                out.append(parsed)
    return tuple(out)


def format_slot_paste(
    slot: SlotInput,
    *,
    include_tera: bool = True,
    include_ivs: bool = True,
    include_empty_ability: bool = True,
    include_empty_nature: bool = True,
    skip_empty_moves: bool = True,
    level_override: int | None = None,
) -> str:
    """Format one Pokémon slot into Showdown paste text."""
    s = coerce_slot(slot)
    header = f'{s.species} @ {s.item}' if s.item else s.species
    lines = [header]
    if s.ability or include_empty_ability:
        lines.append(f'Ability: {s.ability}')
    lines.append(f'Level: {s.level if level_override is None else int(level_override)}')
    if include_tera and s.tera:
        lines.append(f'Tera Type: {s.tera}')
    ev_parts = [f'{s.stats[k]} {k}' for k in STATS if s.stats[k]]
    if ev_parts:
        lines.append('EVs: ' + ' / '.join(ev_parts))
    if s.nature or include_empty_nature:
        lines.append(f'{s.nature} Nature')
    if include_ivs:
        non_31 = s.non_default_ivs()
        if non_31:
            lines.append('IVs: ' + ' / '.join(f'{non_31[k]} {k}' for k in STATS if k in non_31))
    for mv in s.moves:
        if mv or not skip_empty_moves:
            lines.append(f'- {mv}')
    return '\n'.join(lines)


def format_team_paste(
    slots: Sequence[SlotInput | None],
    *,
    include_tera: bool = True,
    include_ivs: bool = True,
    include_empty_ability: bool = True,
    include_empty_nature: bool = True,
    skip_empty_moves: bool = True,
    level_override: int | None = None,
) -> str:
    """Format a sequence of Pokémon slots into a blank-line-separated Showdown paste."""
    rendered = [
        format_slot_paste(
            mon,
            include_tera=include_tera,
            include_ivs=include_ivs,
            include_empty_ability=include_empty_ability,
            include_empty_nature=include_empty_nature,
            skip_empty_moves=skip_empty_moves,
            level_override=level_override,
        )
        for mon in slots
        if mon is not None
    ]
    return '\n\n'.join(rendered) + '\n'


def paste(mon: SlotInput) -> str:
    """One Pokémon as Regulation M-B Showdown paste text pinned to Level 50 (matching `mask_paste.paste`)."""
    return format_slot_paste(mon, include_tera=False, include_ivs=False, level_override=50)


def team_paste(team: Sequence[SlotInput | None]) -> str:
    """A whole team as Regulation M-B Showdown paste text pinned to Level 50 (matching `mask_paste.team_paste`)."""
    return format_team_paste(team, include_tera=False, include_ivs=False, level_override=50)


# ---------------------------------------------------------------------------
# Compact JSON team codec (absorbed from mask_paste.py)
# ---------------------------------------------------------------------------

def blank_slot(number: int) -> Slot:
    """Return a blank Mask Lab slot dict representing one fully hidden Pokémon."""
    return {
        'slot': number,
        'species': None,
        'item': None,
        'ability': None,
        'moves': [None] * 4,
        'nature': None,
        'statPoints': None,
        'ivs': dict(_DEFAULT_IVS_31),
        'level': 50,
    }


def _slot_field_for_json(mon: SlotInput, name: str) -> Any:
    if isinstance(mon, PokemonSlot):
        if name == 'statPoints':
            return mon.stats
        if name == 'moves':
            return mon.moves
        return getattr(mon, name)
    return mon[name]


def _mon_pieces(i: int, mon: SlotInput) -> list[Piece]:
    pieces: list[Piece] = []
    for n, name in enumerate(JSON_FIELDS):
        pieces.append(f'{"," if n else ""}"{name}":')
        val = _slot_field_for_json(mon, name)
        if name == 'moves':
            for j, move in enumerate(val):
                pieces += ['[' if j == 0 else ',', '"', ((i, 'moves', j), move), '"']
            pieces.append(']')
        elif name == 'statPoints':
            for k, stat in enumerate(STATS):
                pieces += [f'{"," if k else "{"}"{stat}":', ((i, 'statPoints', stat), None if val is None else val.get(stat, 0))]
            pieces.append('}')
        else:
            pieces += ['"', ((i, name), val), '"']
    return pieces


def json_pieces(team: Sequence[SlotInput | None]) -> list[Piece]:
    """Split compact JSON team text into fixed literals and `(path, value)` pieces."""
    pieces: list[Piece] = ['[']
    for i, mon in enumerate(team):
        pieces += ['{' if i == 0 else ',{', *_mon_pieces(i, blank_slot(i + 1) if mon is None else mon), '}']
    pieces.append(']')
    return pieces


def value_text(value: Any) -> str:
    """Format one compact JSON value: string without outer quotes, or integer digits."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)[1:-1]
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    raise ValueError(f'not a team value: {value!r}')


def team_json(team: Sequence[SlotInput | None]) -> str:
    """Serialize a complete team to compact JSON (no spaces after `,` or `:`)."""
    return ''.join(piece if isinstance(piece, str) else value_text(piece[1]) for piece in json_pieces(team))


def _validate_compact_json_rows(text: str) -> list[dict[str, Any]]:
    rows = json.loads(text)
    if not isinstance(rows, list) or len(rows) != 6:
        raise ValueError('a team is a JSON list of six Pokémon')
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or tuple(row) != JSON_FIELDS:
            raise ValueError(f'Pokémon {number}: keys must be {", ".join(JSON_FIELDS)} in that order')
        if len(row['moves']) != 4 or tuple(row['statPoints']) != STATS:
            raise ValueError(f'Pokémon {number}: needs four moves and all six Stat Points')
    return rows


def team_from_json(text: str) -> Team:
    """Read compact JSON back into Mask Lab slot dicts with default IVs=31 and level=50."""
    rows = _validate_compact_json_rows(text)
    return [{'slot': number, **row, 'ivs': dict(_DEFAULT_IVS_31), 'level': 50} for number, row in enumerate(rows, 1)]


def slots_from_json(text: str) -> TeamSlots:
    """Read compact JSON back into canonical frozen `PokemonSlot` objects."""
    rows = _validate_compact_json_rows(text)
    return tuple(
        PokemonSlot(
            species=row['species'],
            item=row['item'],
            ability=row['ability'],
            nature=row['nature'],
            moves=tuple(row['moves']),
            stats=row['statPoints'],
            ivs=_EMPTY_IVS,
            level=50,
            slot=number,
        )
        for number, row in enumerate(rows, 1)
    )


# ---------------------------------------------------------------------------
# Regulation M-B vocabulary and 84-field .npz row decoding
# ---------------------------------------------------------------------------

class RegMBVocab(BaseModel):
    """Regulation M-B token-ID to display-name tables from `code/data/regmb-vocabulary.json`."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    itos: dict[str, list[str]]
    names: dict[str, str]


def load_regmb_vocab(path: Path = VOCAB_FILE) -> RegMBVocab:
    """Load `code/data/regmb-vocabulary.json` into a frozen `RegMBVocab`."""
    raw = json.loads(path.read_text())
    itos = {k: ['[MASK]', *sorted(set(v))] for k, v in raw['values'].items()}
    return RegMBVocab(itos=itos, names=raw['names'])


def display_name(vocab: RegMBVocab, field_name: str, token_id: int) -> str:
    """Map one Regulation M-B vocabulary token ID to its Showdown display name."""
    raw = vocab.itos[field_name][token_id]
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


def decode_slots_84(row: Sequence[int] | Any, vocab: RegMBVocab) -> TeamSlots:
    """Decode one 84-field `.npz` row into six canonical `PokemonSlot` objects."""
    vals = [int(v) for v in row]
    slots: list[PokemonSlot] = []
    for s in range(6):
        base = s * 8
        stat_points = {stat: vals[48 + s * 6 + j] - 1 for j, stat in enumerate(STATS)}
        slots.append(
            PokemonSlot(
                species=display_name(vocab, 'species', vals[base + 0]),
                ability=display_name(vocab, 'ability', vals[base + 1]),
                item=display_name(vocab, 'item', vals[base + 2]),
                moves=tuple(display_name(vocab, 'move', vals[base + 3 + j]) for j in range(4)),
                nature=display_name(vocab, 'nature', vals[base + 7]),
                stats=stat_points,
                ivs=_EMPTY_IVS,
                level=50,
                slot=s + 1,
            )
        )
    return tuple(slots)


def decode_team_84(row: Sequence[int] | Any, vocab: RegMBVocab) -> Team:
    """Decode one 84-field `.npz` row into Mask Lab slot dicts (built on `decode_slots_84`)."""
    return [slot.to_mask_lab_dict(i) for i, slot in enumerate(decode_slots_84(row, vocab), 1)]


# ---------------------------------------------------------------------------
# Canonical team identities & held-out exclusion
# ---------------------------------------------------------------------------

def _slot_set_copy_tuple(species: str, ability: str, item: str, moves: Sequence[str], nature: str) -> tuple[str, ...]:
    # Sort all non-empty moves before truncating to 4 (matches heldout.grid_fields on >4 moves),
    # and pad empty move slots at the end (matches masked_lora_trainer & Showdown pastes on <4 moves).
    ms = sorted(m for m in (to_id(x) for x in moves) if m)[:4]
    ms.extend([''] * (4 - len(ms)))
    return (to_id(species), to_id(ability), to_id(item), *ms, normalize_nature(nature, display=False))


def _hash_set_copy_tuples(tuples: list[tuple[str, ...]]) -> str:
    tuples.sort(key=lambda s: (s[0], s[2], s[1]))
    return hashlib.sha1('|'.join(x for s in tuples for x in s).encode()).hexdigest()


def canonical_set_copy_fields(team: Sequence[SlotInput]) -> list[str]:
    """Return the 48 canonical set-copy fields (ignoring slot/move order, Stat Points, and neutral nature spelling)."""
    tuples = []
    for raw in team:
        s = coerce_slot(raw)
        tuples.append(_slot_set_copy_tuple(s.species, s.ability, s.item, s.moves, s.nature))
    tuples.sort(key=lambda s: (s[0], s[2], s[1]))
    return [x for s in tuples for x in s]


def canonical_set_copy_hash(team: Sequence[SlotInput]) -> str:
    """Canonical set-copy SHA-1 identity (48 build fields, matching `heldout.grid_key_team`)."""
    return hashlib.sha1('|'.join(canonical_set_copy_fields(team)).encode()).hexdigest()


def canonical_set_copy_hash_from_paste(text: str) -> str:
    """Compute the canonical set-copy SHA-1 identity directly from Showdown paste text."""
    return canonical_set_copy_hash(parse_showdown_paste(text))


def row_set_copy_key(row: Sequence[int] | Any, vocab: RegMBVocab) -> str:
    """Canonical set-copy SHA-1 identity of an encoded 84-field row (matches `canonical_set_copy_hash`)."""
    itos = vocab.itos
    tuples = [
        _slot_set_copy_tuple(
            itos['species'][int(row[s * 8 + 0])],
            itos['ability'][int(row[s * 8 + 1])],
            itos['item'][int(row[s * 8 + 2])],
            [itos['move'][int(row[s * 8 + 3 + m])] for m in range(4)],
            itos['nature'][int(row[s * 8 + 7])],
        )
        for s in range(6)
    ]
    return _hash_set_copy_tuples(tuples)


def load_excluded_groups(path: Path = EXCLUDED_TEAMS_FILE) -> dict[str, frozenset[str]]:
    """Load the pinned set-copy SHA-1 exclusion groups: `top50`, `ranks51_100`, and `heldout_grid`."""
    raw = json.loads(path.read_text())
    return {
        'top50': frozenset(raw.get('top50', ())),
        'ranks51_100': frozenset(raw.get('ranks51_100', ())),
        'heldout_grid': frozenset(raw.get('heldout_grid', ())),
    }


def load_heldout_set_copy_keys(path: Path = EXCLUDED_TEAMS_FILE) -> frozenset[str]:
    """Load ranks 51-100 (`ranks51_100`) set-copy SHA-1 keys."""
    return load_excluded_groups(path).get('ranks51_100', frozenset())


# Legacy 48-field aliases retained for existing callers outside Stage 0.
canonical_48_fields = canonical_set_copy_fields
canonical_48_hash = canonical_set_copy_hash
team_48_key = canonical_set_copy_hash
canonical_48_hash_from_paste = canonical_set_copy_hash_from_paste
row_48_key = row_set_copy_key
load_heldout_48_keys = load_heldout_set_copy_keys


def canonical_team_key_84(row: Sequence[int] | Any) -> tuple[tuple[int, ...], ...]:
    """Canonical 84-field integer tuple key ignoring Pokémon slot order and move order."""
    vals = [int(v) for v in row]
    mons = []
    for s in range(6):
        f = vals[s * 8:(s + 1) * 8]
        mons.append((*f[:3], *sorted(f[3:7]), f[7], *vals[48 + s * 6:48 + (s + 1) * 6]))
    return tuple(sorted(mons))


def canonical_team_key_from_team(team: Sequence[SlotInput | None]) -> tuple[tuple[Any, ...], ...]:
    """Canonical 84-field tuple key from `PokemonSlot` objects or slot dicts."""
    mons = []
    for raw in team:
        if raw is None:
            raise ValueError('cannot compute canonical key on an incomplete team')
        s = coerce_slot(raw)
        sp = tuple(s.stats[stat] for stat in STATS)
        moves = tuple(sorted(to_id(m) for m in s.moves))
        mons.append((to_id(s.species), to_id(s.ability), to_id(s.item), moves, normalize_nature(s.nature), sp))
    return tuple(sorted(mons))


def canonical_lineup_from_team(team: Sequence[SlotInput | None]) -> tuple[str, ...]:
    """Canonical six-species line-up key ignoring slot order (sorted ASCII species IDs)."""
    species = []
    for raw in team:
        if raw is None:
            raise ValueError('cannot compute canonical line-up on an incomplete team')
        species.append(to_id(coerce_slot(raw).species))
    return tuple(sorted(species))


def canonical_team_keys_from_npz(rows_x: Any, vocab: RegMBVocab) -> set[tuple[tuple[Any, ...], ...]]:
    """Build canonical 84-field team-key set matching `canonical_team_key_from_team` for fast copy detection."""
    itos_sp = [to_id(v) for v in vocab.itos['species']]
    itos_ab = [to_id(v) for v in vocab.itos['ability']]
    itos_it = [to_id(v) for v in vocab.itos['item']]
    itos_mv = [to_id(v) for v in vocab.itos['move']]
    itos_nt = [normalize_nature(v) for v in vocab.itos['nature']]
    keys: set[tuple[tuple[Any, ...], ...]] = set()
    for row in rows_x:
        mons = []
        for s in range(6):
            b = s * 8
            moves = tuple(sorted((
                itos_mv[int(row[b + 3])],
                itos_mv[int(row[b + 4])],
                itos_mv[int(row[b + 5])],
                itos_mv[int(row[b + 6])],
            )))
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


def canonical_set_copy_keys_from_npz(rows_x: Any, vocab: RegMBVocab) -> set[str]:
    """Build canonical set-copy SHA-1 keys matching `canonical_set_copy_hash_from_paste`."""
    return {row_set_copy_key(row, vocab) for row in rows_x}


canonical_set_keys_from_npz = canonical_set_copy_keys_from_npz


def canonical_lineups_from_npz(rows_x: Any, vocab: RegMBVocab) -> set[tuple[str, ...]]:
    """Build canonical six-species line-up set matching `canonical_lineup_from_team` for novelty checks."""
    import numpy as np

    arr = np.asarray(rows_x, dtype=np.int64)
    if len(arr) == 0:
        return set()
    itos_sp = [to_id(v) for v in vocab.itos['species']]
    unique_sp = np.unique(np.sort(arr[:, 0:48:8], axis=1), axis=0)
    return {tuple(sorted(itos_sp[int(i)] for i in row)) for row in unique_sp}


# ---------------------------------------------------------------------------
# Canonical Showdown paste & SHA-256 identity (matchup_db / cache parity)
# ---------------------------------------------------------------------------

def canonicalize_slot(slot: SlotInput) -> PokemonSlot:
    """Normalize one slot for canonical Showdown paste hashing (Serious neutral nature, sorted moves, level 50)."""
    s = coerce_slot(slot)
    nat = normalize_nature(s.nature or 'Serious', display=True)
    moves = tuple(sorted(m for m in s.moves if m))
    return PokemonSlot(
        species=s.species,
        item=s.item,
        ability=s.ability,
        nature=nat,
        moves=moves,
        stats=s.stats,
        tera=s.tera,
        ivs=s.non_default_ivs(),
        level=50,
    )


def canonical_slots(slots_or_paste: str | Sequence[SlotInput]) -> TeamSlots:
    """Return sorted canonical `PokemonSlot` tuples from a Showdown paste or sequence of slots."""
    raw = parse_showdown_paste(slots_or_paste) if isinstance(slots_or_paste, str) else slots_or_paste
    normed = [canonicalize_slot(s) for s in raw]
    normed.sort(key=lambda x: (to_id(x.species), to_id(x.item), to_id(x.ability)))
    return tuple(normed)


def canonical_paste(slots_or_paste: str | Sequence[SlotInput]) -> str:
    """Format a Showdown paste or slot sequence into its canonical text (exact `matchup_db` parity)."""
    return format_team_paste(canonical_slots(slots_or_paste), include_tera=True, include_ivs=True)


def canonical_paste_sha256(slots_or_paste: str | Sequence[SlotInput]) -> str:
    """Compute SHA-256 of canonical Showdown paste text (matches `matchup_db.canon_hash(canonical_paste(...))`)."""
    return hashlib.sha256(canonical_paste(slots_or_paste).encode()).hexdigest()


def species_keys(
    slots_or_paste: str | Sequence[SlotInput],
    *,
    pokedex_path: Path = POKEDEX_FILE,
) -> tuple[str, str]:
    """Return `(sorted_full_species_csv, sorted_base_species_csv)` using repo-tracked `pokedex.json`."""
    full: list[str] = []
    base: list[str] = []
    for s in canonical_slots(slots_or_paste):
        full.append(to_id(s.species))
        entry = dex_entry(s.species, pokedex_path=pokedex_path)
        base.append(to_id((entry.get('baseSpecies') or s.species) if entry else s.species))
    return ','.join(sorted(full)), ','.join(sorted(base))


class TeamVerdict(BaseModel):
    """Typed verdict for one judged six-Pokémon team from either BPE team judge."""

    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

    legal: bool
    reads_as_team: bool = False
    json_parses: bool | None = None
    visible_kept: bool | None = None
    regmb_names: bool | None = None
    showdown_errors: list[str] | None = None
    showdown_accepts: bool = False
    failed: str | None = None
    reasons: list[str] = Field(default_factory=list)
    rules: dict[str, bool | None] = Field(default_factory=dict)
    team: list[SlotInput | None] | None = None
    copied_train: bool = False
    lineup: tuple[str, ...] | None = None
    novel_lineup: bool | None = None
    values: list[str] | None = None
    special_dropped: int | None = None
    text: str | None = None
    not_regmb: list[str] | None = None
    raw_text: str | None = None

    def canonical_lineup(self) -> tuple[str, ...] | None:
        """Return the sorted six-species ID tuple, or `None` when the team is incomplete."""
        if self.lineup:
            return self.lineup
        if self.team is None or len(self.team) != 6 or any(slot is None for slot in self.team):
            return None
        return canonical_lineup_from_team(self.team)

    def showdown_paste(self) -> str | None:
        """Format the parsed team as Level-50 Regulation M-B Showdown paste text."""
        if self.team is None:
            return None
        return format_team_paste(self.team, include_tera=False, include_ivs=False, level_override=50)
