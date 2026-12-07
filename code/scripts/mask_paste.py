"""Mask Lab prompt metadata, field-path helpers, and thin re-exports of `team_codec` encodings.

Pure team text and compact JSON encodings (`STATS`, `JSON_FIELDS`, `blank_slot`, `paste`,
`team_paste`, `json_pieces`, `value_text`, `team_json`, `team_from_json`) live in
`code/src/team_codec.py` and are re-exported here so existing Mask Lab, Jev, and Modal callers
continue working without duplicate codec implementations.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from team_codec import (  # noqa: F401
    JSON_FIELDS,
    STATS,
    Piece,
    Slot,
    Team,
    ValuePath,
    blank_slot,
    json_pieces,
    paste,
    team_from_json,
    team_json,
    team_paste,
    value_text,
)

FORMAT_NAME = 'Champions VGC 2026 Reg Set M-B'
RULES = 'doubles, bring 6 pick 4, level 50, Species Clause, Item Clause'
SLOT_ORDER = ('species', 'ability', 'item', 'moves', 'nature', 'statPoints')    # nature is Stat Alignment
FieldPath = list[Any]           # [i], [i, 'item'] or [i, 'moves', j]


def parse_path(text: str) -> FieldPath:
    """'team[1].moves[2]' -> [1, 'moves', 2]; 'team[1]' -> [1]; 'team[1].item' -> [1, 'item']."""
    m = re.fullmatch(r'team\[(\d+)\](?:\.(\w+)(?:\[(\d+)\])?)?', text)
    if not m:
        raise ValueError(f'not a mask path: {text}')
    i, name, j = m.groups()
    return [int(i)] + ([name] if name else []) + ([int(j)] if j is not None else [])


def path_text(path: FieldPath) -> str:
    text = f'team[{path[0]}]'
    if len(path) > 1:
        text += f'.{path[1]}'
    if len(path) > 2:
        text += f'[{path[2]}]'
    return text
