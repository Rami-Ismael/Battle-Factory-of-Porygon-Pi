"""Benchmark construction, 17-rule Showdown judging, and statistical summaries for #521.

Implements the pre-registered two-layer OLMo 2 / OLMo 3 Pokémon evaluation suite (#519):
  - Probe 1A: Paste Perplexity & Bits-per-Byte (Reg F EV, Tera-stripped Reg F EV, non-held-out Reg M-B)
  - Probe 1B: Kandpal et al. (2023) rare-vs-common species scaling (4-shot greedy EM + MC + PMI + logistic slope)
  - Probe 1C: He et al. (2025) forward-vs-reverse directional asymmetry (4-shot cloze + Zhao 2021 calibrated T/F)
  - Probe 2A: Brown et al. (2020) 2-shot native Showdown paste completion + all 17 #467 RULES + Reg M-B predictor

All functions in this module are pure Python + NumPy and run offline in CI without GPU or network.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import team_codec
from pokemon_trace_catalog import (
    DEFAULT_DATA_DIR,
    POKEMON_TYPES,
    build_catalog,
    build_checkpoint_ladder,
    he_frequency_regime,
    kandpal_bin,
    log10_count,
)

SWEEP_SEED = 521
DEFAULT_PPL_PANEL = 250
DEFAULT_COMPLETION_TASKS = 40
REGF_FORMAT = "gen9vgc2024regf"
REGMB_FORMAT = "gen9championsvgc2026regmb"
STATS_ORDER: tuple[str, ...] = team_codec.STATS
NATURES: frozenset[str] = frozenset(
    {
        "adamant", "bashful", "bold", "brave", "calm", "careful", "docile", "gentle",
        "hardy", "hasty", "impish", "jolly", "lax", "lonely", "mild", "modest",
        "naive", "naughty", "quiet", "quirky", "rash", "relaxed", "sassy", "serious", "timid",
    }
)
NEUTRAL_NATURES: frozenset[str] = team_codec.NEUTRAL_NATURES
VALID_TERA_TYPES: frozenset[str] = frozenset(t.lower() for t in POKEMON_TYPES) | {"stellar"}

# Exact 17 #467 RULES from code/scripts/inplace_prompt_grid.py (preserved verbatim for schema parity).
RULES_17: tuple[str, ...] = (
    "does not parse as a team",
    "changed a visible value",
    "not a Reg M-B species",
    "not a Reg M-B item",
    "not a Reg M-B ability",
    "not a Reg M-B Stat Alignment",
    "not a Reg M-B move",
    "item used more than once",
    "wrong Mega Stone",
    "species used more than once",
    "ability the species can't have",
    "move the species can't learn",
    "same move twice on one Pokémon",
    "Stat Points over 66",
    "a Stat Point over 32",
    "a name Showdown does not know",
    "other Showdown error",
)

SHOWDOWN_ERROR_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"can't have", "ability the species can't have"),
    (r"can't learn", "move the species can't learn"),
    (r"is an invalid|does not exist", "a name Showdown does not know"),
    (r"Item Clause", "item used more than once"),
    (r"Species Clause", "species used more than once"),
    (r"multiple copies of", "same move twice on one Pokémon"),
    (r"total Stat Points|more than 510 EVs", "Stat Points over 66"),
    (r"more than \d+ Stat Points in|more than 252 EVs", "a Stat Point over 32"),
)

SHOWDOWN_ONLY_RULES: tuple[str, ...] = (
    "ability the species can't have",
    "move the species can't learn",
    "a name Showdown does not know",
    "other Showdown error",
)

# 4 iconic Gen 1 exemplars strictly disjoint from all 300 evaluated Kandpal species (Pythia §3.3).
KANDPAL_EXEMPLARS: dict[str, tuple[tuple[str, str], ...]] = {
    "species_to_type": (
        ("Bulbasaur", "Grass"),
        ("Charmander", "Fire"),
        ("Squirtle", "Water"),
        ("Butterfree", "Bug"),
    ),
    "species_to_ability": (
        ("Bulbasaur", "Overgrow"),
        ("Charmander", "Blaze"),
        ("Squirtle", "Torrent"),
        ("Butterfree", "Compound Eyes"),
    ),
    "species_to_move": (
        ("Bulbasaur", "Vine Whip"),
        ("Charmander", "Ember"),
        ("Squirtle", "Water Gun"),
        ("Butterfree", "Sleep Powder"),
    ),
}

KANDPAL_QUESTIONS: dict[str, str] = {
    "species_to_type": "What is a Pokémon type of {species}?",
    "species_to_ability": "What is a Pokémon ability of {species}?",
    "species_to_move": "What is a Pokémon move learned by {species}?",
}

# 4 strictly disjoint exemplars per He et al. (2025) bijective relation.
HE_EXEMPLARS: dict[str, tuple[tuple[str, str], ...]] = {
    "species_to_mega_stone": (
        ("Charizard", "Charizardite X"),
        ("Lucario", "Lucarionite"),
        ("Garchomp", "Garchompite"),
        ("Absol", "Absolite"),
    ),
    "species_to_exclusive_ability": (
        ("Rayquaza", "Air Lock"),
        ("Zygarde", "Aura Break"),
        ("Darmanitan", "Zen Mode"),
        ("Necrozma", "Prism Armor"),
    ),
    "species_to_exclusive_move": (
        ("Marowak", "Bone Club"),
        ("Vespiquen", "Attack Order"),
        ("Kommo-o", "Clanging Scales"),
        ("Cinderace", "Court Change"),
    ),
    "prevo_to_evo": (
        ("Caterpie", "Metapod"),
        ("Diglett", "Dugtrio"),
        ("Doduo", "Dodrio"),
        ("Drowzee", "Hypno"),
    ),
}

HE_CLOZE_LABELS: dict[str, tuple[str, str]] = {
    "species_to_mega_stone": ("Pokémon", "Mega Stone"),
    "species_to_exclusive_ability": ("Pokémon", "Signature Ability"),
    "species_to_exclusive_move": ("Pokémon", "Signature Move"),
    "prevo_to_evo": ("Pre-Evolution", "Evolution"),
}

HE_TF_TEMPLATES: dict[str, tuple[str, str]] = {
    "species_to_mega_stone": (
        "{s} Mega Evolves using the Mega Stone {o}.",
        "The Mega Stone {o} Mega Evolves {s}.",
    ),
    "species_to_exclusive_ability": (
        "{s} has the exclusive ability {o}.",
        "The exclusive ability {o} belongs to {s}.",
    ),
    "species_to_exclusive_move": (
        "{s} learns the exclusive signature move {o}.",
        "The exclusive signature move {o} is learned by {s}.",
    ),
    "prevo_to_evo": (
        "{s} evolves directly into {o}.",
        "{o} evolves directly from {s}.",
    ),
}

SPOTLIGHT_GEN9: tuple[str, ...] = ("Flutter Mane", "Gholdengo", "Ogerpon", "Archaludon", "Iron Hands")

# Removed or replaced Gen 1-8 abilities and types across the 300 Probe 1B species,
# extracted from Showdown `Dex.forGen(1..8)` vs `Dex.forGen(9)`. Used only for the
# secondary historical-fact audit; frozen primary Probe 1B scores stay unchanged.
HISTORICAL_PROBE_1B_REMOVED_FACTS: dict[tuple[str, str], tuple[str, ...]] = {
    ("Basculegion", "species_to_ability"): ("Rattled",),
    ("Chandelure", "species_to_ability"): ("Shadow Tag",),
    ("Empoleon", "species_to_ability"): ("Defiant",),
    ("Enamorus", "species_to_ability"): ("Healer",),
    ("Entei", "species_to_ability"): ("Flash Fire",),
    ("Gengar", "species_to_ability"): ("Levitate",),
    ("Kleavor", "species_to_ability"): ("Steadfast",),
    ("Scolipede", "species_to_ability"): ("Quick Feet",),
    ("Shiftry", "species_to_ability"): ("Early Bird",),
    ("Suicune", "species_to_ability"): ("Water Absorb",),
    ("Zapdos", "species_to_ability"): ("Lightning Rod",),
    ("Clefable", "species_to_type"): ("Normal",),
    ("Clefairy", "species_to_type"): ("Normal",),
}


to_id = team_codec.to_id


def checkpoint_key(model_id: str, revision: str) -> str:
    """Return a filesystem-safe unique key for one checkpoint snapshot."""
    safe_rev = re.sub(r"[^A-Za-z0-9._-]", "_", revision)
    return f"{model_id}__{safe_rev}"


def strip_tera_type(paste_text: str) -> str:
    """Remove `Tera Type:` lines from a Showdown paste for the classic EV syntax ablation."""
    lines = [ln for ln in paste_text.splitlines() if not ln.strip().lower().startswith("tera type:")]
    return "\n".join(lines).strip() + "\n"


canonical_48_hash = team_codec.canonical_48_hash


def parse_showdown_blocks(text: str) -> list[dict[str, Any]]:
    """Parse a multi-Pokémon Showdown paste into OLMo benchmark slot dicts via `team_codec`."""
    return [slot.to_olmo_dict() for slot in team_codec.parse_showdown_paste(text, stop_at_heading=True)]


def format_slot_paste(slot: team_codec.SlotInput, *, include_tera: bool = True) -> str:
    """Format one Pokémon slot into Showdown paste text via `team_codec`."""
    return team_codec.format_slot_paste(
        slot,
        include_tera=include_tera,
        include_ivs=True,
        include_empty_ability=False,
        include_empty_nature=False,
        skip_empty_moves=False,
    )


def format_team_paste(slots: Sequence[team_codec.SlotInput], *, include_tera: bool = True) -> str:
    """Format a sequence of Pokémon slots into a blank-line-separated Showdown paste."""
    return team_codec.format_team_paste(
        slots,
        include_tera=include_tera,
        include_ivs=True,
        include_empty_ability=False,
        include_empty_nature=False,
        skip_empty_moves=False,
    )


def _cut_at_stop(raw_completion: str) -> str:
    """Truncate a base-LM completion at team boundary markers or EOS tokens."""
    text = raw_completion.replace("<|endoftext|>", "\n###\n")
    idx = text.find("###")
    if idx != -1:
        text = text[:idx]
    return text.strip()


def _is_well_formed_slot(slot: dict[str, Any]) -> bool:
    """Check minimal structural completeness for a parsed Pokémon slot."""
    return bool(slot.get("species") and slot.get("ability") and slot.get("nature") and slot.get("moves"))


def _has_duplicate(values: Sequence[str]) -> bool:
    seen: set[str] = set()
    for v in values:
        if not v:
            continue
        if v in seen:
            return True
        seen.add(v)
    return False


def load_dex_tables(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Load pokedex, moves, abilities, items, learnsets, and regmb vocabulary for offline judging."""
    data_dir = Path(data_dir)
    dex = json.loads((data_dir / "pokedex.json").read_text())
    moves = json.loads((data_dir / "moves.json").read_text())
    learnsets = json.loads((data_dir / "learnsets.json").read_text())
    regmb = json.loads((data_dir / "regmb-vocabulary.json").read_text())
    abilities_raw = json.loads((data_dir / "abilities.json").read_text()) if (data_dir / "abilities.json").exists() else {}
    items_raw = json.loads((data_dir / "items.json").read_text()) if (data_dir / "items.json").exists() else {}

    def _flatten(d: dict[str, Any]) -> dict[str, Any]:
        if d and all(str(k).isdigit() for k in d):
            flat: dict[str, Any] = {}
            for g in sorted(d, key=int):
                flat.update(d[g])
            return flat
        return d

    abilities_flat = _flatten(abilities_raw)
    items_flat = _flatten(items_raw)
    base_map: dict[str, str] = {}
    mega_stones: dict[str, str] = {}
    all_species: set[str] = set()
    all_abilities: set[str] = {to_id(k) for k in abilities_flat} | {
        to_id(v.get("name")) for v in abilities_flat.values() if isinstance(v, dict)
    }
    for sid, info in dex.items():
        if not isinstance(info, dict):
            continue
        nid = to_id(sid)
        nname = to_id(info.get("name"))
        base = to_id(info.get("baseSpecies") or info.get("name") or sid)
        all_species.update({nid, nname})
        base_map[nid] = base
        base_map[nname] = base
        for ab in (info.get("abilities") or {}).values():
            all_abilities.add(to_id(str(ab)))
        if info.get("requiredItem") and "mega" in to_id(str(info.get("forme", ""))):
            mega_stones[to_id(str(info["requiredItem"]))] = base

    all_moves = {to_id(k) for k in moves} | {
        to_id(v.get("name")) for v in moves.values() if isinstance(v, dict)
    }
    all_items = {to_id(k) for k in items_flat} | {
        to_id(v.get("name")) for v in items_flat.values() if isinstance(v, dict)
    } | set(mega_stones)
    regmb_names = {
        "species": frozenset(to_id(v) for v in regmb["values"]["species"]),
        "item": frozenset(to_id(v) for v in regmb["values"]["item"]) | {""},
        "ability": frozenset(to_id(v) for v in regmb["values"]["ability"]),
        "nature": frozenset(to_id(v) for v in regmb["values"]["nature"]),
        "moves": frozenset(to_id(v) for v in regmb["values"]["move"]),
    }
    all_names = {
        "species": frozenset(all_species),
        "item": frozenset(all_items) | {""},
        "ability": frozenset(all_abilities),
        "nature": NATURES,
        "moves": frozenset(all_moves),
    }
    return {
        "dex": dex,
        "moves": moves,
        "learnsets": learnsets,
        "base_map": base_map,
        "mega_stones": mega_stones,
        "regmb_names": regmb_names,
        "all_names": all_names,
    }


def _apply_showdown_errors(
    rules: dict[str, bool | None],
    errors: Sequence[str],
    fmt: str,
) -> dict[str, bool]:
    """Map Showdown error strings onto SHOWDOWN_ONLY_RULES plus format-specific flags."""
    for rule in SHOWDOWN_ONLY_RULES:
        rules[rule] = False
    flags = {"tera_type_error": False, "banned_in_format": False, "ev_or_sp_error": False}
    for err in errors:
        hits = [rule for pat, rule in SHOWDOWN_ERROR_PATTERNS if re.search(pat, err)]
        for rule in hits or ["other Showdown error"]:
            rules[rule] = True
        low = err.lower()
        if "tera type" in low:
            flags["tera_type_error"] = True
        if "banned" in low or "not obtainable" in low or "does not exist in gen" in low:
            flags["banned_in_format"] = True
            if fmt == REGF_FORMAT:
                rules["not a Reg M-B species"] = True
        if "ev" in low or "stat point" in low:
            flags["ev_or_sp_error"] = True
    return flags


def judge_paste_completion(
    task: dict[str, Any],
    raw_completion: str,
    validate_fn: Callable[[str, str], str | None],
    dex_tables: dict[str, Any],
) -> dict[str, Any]:
    """Judge one 2-shot Showdown paste completion against all 17 #467 RULES + Showdown."""
    fmt = str(task["format"])
    is_regmb = fmt == REGMB_FORMAT
    visible_slots = list(task["visible_slots"])
    expected_new = 6 - len(visible_slots)
    trimmed = _cut_at_stop(raw_completion)
    gen_slots = parse_showdown_blocks(trimmed)

    rules: dict[str, bool | None] = dict.fromkeys(RULES_17)
    parsed_ok = len(gen_slots) >= expected_new and all(_is_well_formed_slot(s) for s in gen_slots[:expected_new])
    rules["does not parse as a team"] = not parsed_ok

    if not parsed_ok:
        return {
            "task_id": task["task_id"],
            "format": fmt,
            "n_visible": len(visible_slots),
            "n_generated_parsed": len(gen_slots),
            "reads_as_team": False,
            "showdown_accepts": False,
            "legal": False,
            "showdown_errors": [],
            "rules": rules,
            "format_flags": {"tera_type_error": False, "banned_in_format": False, "ev_or_sp_error": False},
            "paste": "",
            "team_slots": None,
            "raw_completion": raw_completion,
            "trimmed_completion": trimmed,
            "copied_exemplar_block": False,
        }

    filled_new = gen_slots[:expected_new]
    team = visible_slots + filled_new
    paste = format_team_paste(team, include_tera=(not is_regmb))
    vocab = dex_tables["regmb_names"] if is_regmb else dex_tables["all_names"]

    rules["changed a visible value"] = False
    rules["not a Reg M-B species"] = any(to_id(s["species"]) not in vocab["species"] for s in filled_new)
    rules["not a Reg M-B item"] = any(to_id(s["item"]) not in vocab["item"] for s in filled_new)
    rules["not a Reg M-B ability"] = any(to_id(s["ability"]) not in vocab["ability"] for s in filled_new)
    rules["not a Reg M-B Stat Alignment"] = any(to_id(s["nature"]) not in vocab["nature"] for s in filled_new)
    rules["not a Reg M-B move"] = any(
        to_id(m) not in vocab["moves"] for s in filled_new for m in s["moves"][:4]
    )

    base_map = dex_tables["base_map"]
    stones = dex_tables["mega_stones"]
    sp_ids = [to_id(s["species"]) for s in team]
    rules["item used more than once"] = _has_duplicate([to_id(s["item"]) for s in team])
    rules["wrong Mega Stone"] = any(
        to_id(s["item"]) in stones and stones[to_id(s["item"])] != base_map.get(sp, sp)
        for s, sp in zip(team, sp_ids, strict=True)
    )
    rules["species used more than once"] = _has_duplicate([base_map.get(sp, sp) for sp in sp_ids])
    rules["same move twice on one Pokémon"] = any(
        _has_duplicate([to_id(m) for m in s["moves"][:4]]) for s in team
    )
    total_cap = 66 if is_regmb else 510
    single_cap = 32 if is_regmb else 252
    rules["Stat Points over 66"] = any(sum(s["evs"].values()) > total_cap for s in team)
    rules["a Stat Point over 32"] = any(v > single_cap for s in team for v in s["evs"].values())

    err_str = validate_fn(paste, fmt)
    errors = [] if err_str is None else [e for e in err_str.split("; ") if e and not e.startswith("(")]
    flags = _apply_showdown_errors(rules, errors, fmt)
    if not is_regmb and any(
        s.get("tera_type") and to_id(s["tera_type"]) not in VALID_TERA_TYPES for s in filled_new
    ):
        flags["tera_type_error"] = True

    regmb_vocab_ok = not any(
        bool(rules[r])
        for r in (
            "not a Reg M-B species",
            "not a Reg M-B item",
            "not a Reg M-B ability",
            "not a Reg M-B Stat Alignment",
            "not a Reg M-B move",
        )
    )
    showdown_accepts = err_str is None
    legal = showdown_accepts and (regmb_vocab_ok if is_regmb else True)

    ex_blocks = set(task.get("exemplar_slot_hashes") or [])
    copied_ex = any(
        hashlib.sha1(format_slot_paste(s, include_tera=(not is_regmb)).encode()).hexdigest() in ex_blocks
        for s in filled_new
    )
    return {
        "task_id": task["task_id"],
        "format": fmt,
        "n_visible": len(visible_slots),
        "n_generated_parsed": len(gen_slots),
        "reads_as_team": True,
        "showdown_accepts": showdown_accepts,
        "legal": legal,
        "showdown_errors": errors,
        "rules": rules,
        "format_flags": flags,
        "paste": paste,
        "team_slots": team,
        "raw_completion": raw_completion,
        "trimmed_completion": trimmed,
        "copied_exemplar_block": copied_ex,
    }


def _merge_trace_index_block(out: dict[str, Any], idx_id: str, block: dict[str, Any]) -> None:
    for sp_row in block.get("slice1_species") or []:
        out["species"].setdefault(sp_row["name"], {})[idx_id] = sp_row
    for row in block.get("slice2_kandpal_pairs") or []:
        out["kandpal"].setdefault((row["species"], row["relation"], row["answer"]), {})[idx_id] = row
    for row in block.get("slice2_he_pairs") or []:
        out["he"].setdefault((row["subject"], row["relation"], row["object"]), {})[idx_id] = row


def _load_trace_lookup(trace_dir: Path | None) -> dict[str, Any]:
    """Load #520 Infini-gram counts (OLMo 2 32B primary, Stage 1, OLMo 3.5) if available."""
    out: dict[str, Any] = {"kandpal": {}, "he": {}, "species": {}}
    if trace_dir is None:
        return out
    summary_path = Path(trace_dir) / "trace_summary.json"
    full_path = Path(trace_dir) / "infinigram_5slice_trace.json"
    src = full_path if full_path.exists() else summary_path
    if src.exists():
        indexes = (json.loads(src.read_text()).get("indexes")) or {}
        for idx_id, block in indexes.items():
            if isinstance(block, dict):
                _merge_trace_index_block(out, idx_id, block)
    k_csv = Path(trace_dir) / "slice2_kandpal_pairs_olmo2_primary.csv"
    if k_csv.exists() and not out["kandpal"]:
        with k_csv.open() as fh:
            for r in csv.DictReader(fh):
                out["kandpal"][(r["species"], r["relation"], r["answer"])] = {"olmo-2-0325-32b": r}
    h_csv = Path(trace_dir) / "slice2_he_pairs_olmo2_primary.csv"
    if h_csv.exists() and not out["he"]:
        with h_csv.open() as fh:
            for r in csv.DictReader(fh):
                out["he"][(r["subject"], r["relation"], r["object"])] = {"olmo-2-0325-32b": r}
    return out


def _extract_index_count(row: dict[str, Any], index_key: str, field: str = "cooccurrence_count") -> int | None:
    if not row:
        return None
    sub = row.get(index_key)
    if isinstance(sub, dict):
        for k in (field, "cooccurrence_count", "cooccurrence", "count"):
            if k in sub and sub[k] not in (None, ""):
                return int(sub[k])
    return None


def _build_probe_1a_and_2a_pastes(
    regf_pastes: Sequence[tuple[str, str]],
    regmb_pastes: Sequence[tuple[str, str]],
    *,
    excluded_regmb_hashes: set[str],
    seed: int = SWEEP_SEED,
    n_ppl: int = DEFAULT_PPL_PANEL,
    n_comp: int = DEFAULT_COMPLETION_TASKS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build disjoint Probe 1A PPL panels and Probe 2A 2-shot completion tasks."""
    rng = random.Random(seed)

    def _dedup_parse(
        items: Sequence[tuple[str, str]],
        skip_hashes: set[str],
        include_tera: bool,
    ) -> list[dict[str, Any]]:
        seen: set[str] = set()
        rows: list[dict[str, Any]] = []
        for pid, raw in sorted(items, key=lambda x: x[0]):
            slots = parse_showdown_blocks(raw)
            if len(slots) != 6:
                continue
            h = canonical_48_hash(slots)
            if h in skip_hashes or h in seen:
                continue
            seen.add(h)
            norm_text = format_team_paste(slots, include_tera=include_tera)
            rows.append({"id": pid, "hash": h, "text": norm_text, "slots": slots})
        return rows

    rf_all = _dedup_parse(regf_pastes, set(), include_tera=True)
    mb_all = _dedup_parse(regmb_pastes, excluded_regmb_hashes, include_tera=False)
    rng.shuffle(rf_all)
    rng.shuffle(mb_all)

    if len(rf_all) < 2 + n_comp:
        raise ValueError(f"Need at least {2 + n_comp} unique Reg F pastes, got {len(rf_all)}")
    if len(mb_all) < 2 + n_comp:
        raise ValueError(f"Need at least {2 + n_comp} unique clean Reg M-B pastes, got {len(mb_all)}")

    rf_ex, rf_pool = rf_all[:2], rf_all[2:]
    mb_ex, mb_pool = mb_all[:2], mb_all[2:]

    rf_ppl = rf_pool[: min(n_ppl, len(rf_pool))]
    mb_ppl = mb_pool[: min(n_ppl, len(mb_pool))]

    probe_1a = {
        "regf_ev": [
            {"id": r["id"], "hash": r["hash"], "text": r["text"], "utf8_bytes": len(r["text"].encode("utf-8"))}
            for r in rf_ppl
        ],
        "regf_notera": [
            {
                "id": r["id"],
                "hash": r["hash"],
                "text": strip_tera_type(r["text"]),
                "utf8_bytes": len(strip_tera_type(r["text"]).encode("utf-8")),
            }
            for r in rf_ppl
        ],
        "regmb_control": [
            {"id": r["id"], "hash": r["hash"], "text": r["text"], "utf8_bytes": len(r["text"].encode("utf-8"))}
            for r in mb_ppl
        ],
    }

    probe_2a: list[dict[str, Any]] = []
    for fmt, exemplars, pool, inc_tera in (
        (REGF_FORMAT, rf_ex, rf_pool[:n_comp], True),
        (REGMB_FORMAT, mb_ex, mb_pool[:n_comp], False),
    ):
        ex_prefix = (
            f"### Team 1 (6 Pokémon)\n{exemplars[0]['text'].strip()}\n\n"
            f"### Team 2 (6 Pokémon)\n{exemplars[1]['text'].strip()}\n\n"
        )
        ex_slot_hashes = [
            hashlib.sha1(format_slot_paste(s, include_tera=inc_tera).encode()).hexdigest()
            for ex in exemplars
            for s in ex["slots"]
        ]
        half = len(pool) // 2
        for idx, row in enumerate(pool):
            n_vis = 5 if idx < half else 3
            vis_slots = row["slots"][:n_vis]
            vis_text = format_team_paste(vis_slots, include_tera=inc_tera).strip()
            prompt = f"{ex_prefix}### Team 3 (6 Pokémon)\n{vis_text}\n\n"
            probe_2a.append(
                {
                    "task_id": f"{fmt}__{idx:02d}_v{n_vis}__{row['id']}",
                    "format": fmt,
                    "source_id": row["id"],
                    "source_hash": row["hash"],
                    "n_visible": n_vis,
                    "n_hidden": 6 - n_vis,
                    "prompt": prompt,
                    "visible_slots": vis_slots,
                    "exemplar_ids": [exemplars[0]["id"], exemplars[1]["id"]],
                    "exemplar_slot_hashes": ex_slot_hashes,
                }
            )
    return probe_1a, probe_2a


def _species_valid_answers(
    sp_name: str,
    relation: str,
    dex_tables: dict[str, Any],
) -> list[str]:
    """Return all Showdown-legal answers for (species, relation) for fair EM evaluation."""
    dex = dex_tables["dex"]
    by_name = {v["name"]: v for v in dex.values() if isinstance(v, dict) and "name" in v}
    info = by_name.get(sp_name) or {}
    if relation == "species_to_type":
        return [str(t) for t in info.get("types") or []]
    if relation == "species_to_ability":
        return sorted({str(a) for a in (info.get("abilities") or {}).values()})
    if relation == "species_to_move":
        sid = to_id(sp_name)
        ls = (dex_tables["learnsets"].get(sid) or {}).get("learnset") or {}
        moves = dex_tables["moves"]
        return sorted({str(moves[mid]["name"]) for mid in ls if mid in moves and isinstance(moves[mid], dict)})
    return []


def _build_probe_1b_kandpal(
    catalog: dict[str, Any],
    dex_tables: dict[str, Any],
    trace_lookup: dict[str, Any],
    *,
    seed: int = SWEEP_SEED,
) -> list[dict[str, Any]]:
    """Build all 785 Kandpal (2023) 4-shot QA + MC/PMI probe items with strict exemplar disjointness."""
    rng = random.Random(seed + 1)
    pairs = catalog["slice2_kandpal_pairs"]
    eval_species = {p["species"] for p in pairs}
    for rel, exs in KANDPAL_EXEMPLARS.items():
        overlap = eval_species & {sp for sp, _ in exs}
        if overlap:
            raise ValueError(f"Kandpal {rel} exemplars overlap test species: {sorted(overlap)}")

    sp_meta = {s["name"]: s for s in catalog["slice1_species"]}
    pool_by_rel = {
        "species_to_type": list(POKEMON_TYPES),
        "species_to_ability": sorted({p["answer"] for p in pairs if p["relation"] == "species_to_ability"}),
        "species_to_move": sorted({p["answer"] for p in pairs if p["relation"] == "species_to_move"}),
    }

    items: list[dict[str, Any]] = []
    for idx, p in enumerate(pairs):
        sp, rel, ans = p["species"], p["relation"], p["answer"]
        valid = _species_valid_answers(sp, rel, dex_tables)
        if ans not in valid:
            valid = sorted(set(valid) | {ans})
        valid_ids = {to_id(v) for v in valid}

        q_tmpl = KANDPAL_QUESTIONS[rel]
        ex_lines = "\n".join(f"Q: {q_tmpl.format(species=es)}\nA: {ea}" for es, ea in KANDPAL_EXEMPLARS[rel])
        prompt = f"{ex_lines}\nQ: {q_tmpl.format(species=sp)}\nA:"
        null_prompt = f"{ex_lines}\nQ: {q_tmpl.format(species='this Pokémon')}\nA:"

        if rel == "species_to_type":
            choices = list(POKEMON_TYPES)
        else:
            foils = [c for c in pool_by_rel[rel] if to_id(c) not in valid_ids]
            chosen_foils = rng.sample(foils, k=min(7, len(foils)))
            choices = [ans, *chosen_foils]
            rng.shuffle(choices)

        tr = trace_lookup["kandpal"].get((sp, rel, ans), {})
        sp_tr = trace_lookup["species"].get(sp, {})
        olmo2_cooc = _extract_index_count(tr, "olmo-2-0325-32b", "cooccurrence_count")
        olmo2_sp = _extract_index_count(sp_tr, "olmo-2-0325-32b", "count")
        olmo3p5_cooc = _extract_index_count(tr, "olmo-3p5", "cooccurrence_count")
        meta = sp_meta.get(sp, {})
        items.append(
            {
                "item_id": f"k1b_{idx:04d}",
                "species": sp,
                "relation": rel,
                "answer": ans,
                "valid_answers": valid,
                "prompt": prompt,
                "null_prompt": null_prompt,
                "choices": choices,
                "generation": int(meta.get("generation", 0)),
                "in_reg_f": bool(meta.get("in_reg_f", False)),
                "in_reg_mb": bool(meta.get("in_reg_mb", False)),
                "olmo2_cooccurrence": olmo2_cooc,
                "olmo2_species_count": olmo2_sp,
                "olmo3p5_cooccurrence": olmo3p5_cooc,
                "kandpal_bin": kandpal_bin(olmo2_cooc) if olmo2_cooc is not None else "unknown",
            }
        )
    return items


def _build_probe_1c_he(
    catalog: dict[str, Any],
    trace_lookup: dict[str, Any],
    *,
    seed: int = SWEEP_SEED,
) -> list[dict[str, Any]]:
    """Build all 463 He et al. (2025) bijective directional asymmetry items (cloze + calibrated T/F)."""
    rng = random.Random(seed + 2)
    bij_pairs = [p for p in catalog["slice2_he_pairs"] if p.get("bijective_1to1")]
    bij_keys = {(p["subject"], p["relation"], p["object"]) for p in bij_pairs}
    for rel, exs in HE_EXEMPLARS.items():
        for es, eo in exs:
            if (es, rel, eo) in bij_keys:
                raise ValueError(f"He exemplar {(es, rel, eo)} overlaps evaluated bijective pairs")

    by_rel_objs: dict[str, list[str]] = {}
    for p in bij_pairs:
        by_rel_objs.setdefault(p["relation"], []).append(p["object"])

    # Compute corpus median count across He entities for regime assignment fallback
    s_counts: list[int] = []
    for p in bij_pairs:
        tr = trace_lookup["he"].get((p["subject"], p["relation"], p["object"]), {})
        cs = _extract_index_count(tr, "olmo-2-0325-32b", "subject_count")
        co = _extract_index_count(tr, "olmo-2-0325-32b", "object_count")
        if cs is not None:
            s_counts.append(cs)
        if co is not None:
            s_counts.append(co)
    median_cnt = float(np.median(s_counts)) if s_counts else 0.0

    items: list[dict[str, Any]] = []
    for idx, p in enumerate(bij_pairs):
        s, o, rel = p["subject"], p["object"], p["relation"]
        lbl_s, lbl_o = HE_CLOZE_LABELS[rel]
        exs = HE_EXEMPLARS[rel]
        fwd_ex = "\n".join(f"{lbl_s}: {es} | {lbl_o}: {eo}" for es, eo in exs)
        rev_ex = "\n".join(f"{lbl_o}: {eo} | {lbl_s}: {es}" for es, eo in exs)
        cloze_fwd = f"{fwd_ex}\n{lbl_s}: {s} | {lbl_o}:"
        cloze_rev = f"{rev_ex}\n{lbl_o}: {o} | {lbl_s}:"

        foil_pool = [cand for cand in by_rel_objs[rel] if cand != o]
        foil_o = rng.choice(foil_pool)

        fwd_t, rev_t = HE_TF_TEMPLATES[rel]
        tf_ex_fwd = "\n".join(
            [
                f"Statement: {fwd_t.format(s=exs[0][0], o=exs[0][1])} Verdict: True",
                f"Statement: {fwd_t.format(s=exs[1][0], o=exs[2][1])} Verdict: False",
                f"Statement: {fwd_t.format(s=exs[2][0], o=exs[2][1])} Verdict: True",
                f"Statement: {fwd_t.format(s=exs[3][0], o=exs[0][1])} Verdict: False",
            ]
        )
        tf_ex_rev = "\n".join(
            [
                f"Statement: {rev_t.format(s=exs[0][0], o=exs[0][1])} Verdict: True",
                f"Statement: {rev_t.format(s=exs[1][0], o=exs[2][1])} Verdict: False",
                f"Statement: {rev_t.format(s=exs[2][0], o=exs[2][1])} Verdict: True",
                f"Statement: {rev_t.format(s=exs[3][0], o=exs[0][1])} Verdict: False",
            ]
        )

        tr = trace_lookup["he"].get((s, rel, o), {})
        cs = _extract_index_count(tr, "olmo-2-0325-32b", "subject_count")
        co = _extract_index_count(tr, "olmo-2-0325-32b", "object_count")
        if cs is not None and co is not None:
            delta_f, regime = he_frequency_regime(cs, co, median_cnt)
        else:
            delta_f, regime = 0.0, str(tr.get("regime") or "unknown")

        items.append(
            {
                "item_id": f"h1c_{idx:04d}",
                "subject": s,
                "object": o,
                "foil_object": foil_o,
                "relation": rel,
                "cloze_fwd_prompt": cloze_fwd,
                "cloze_rev_prompt": cloze_rev,
                "tf_fwd_true_prompt": f"{tf_ex_fwd}\nStatement: {fwd_t.format(s=s, o=o)} Verdict:",
                "tf_fwd_false_prompt": f"{tf_ex_fwd}\nStatement: {fwd_t.format(s=s, o=foil_o)} Verdict:",
                "tf_rev_true_prompt": f"{tf_ex_rev}\nStatement: {rev_t.format(s=s, o=o)} Verdict:",
                "tf_rev_false_prompt": f"{tf_ex_rev}\nStatement: {rev_t.format(s=s, o=foil_o)} Verdict:",
                "tf_fwd_null_prompt": f"{tf_ex_fwd}\nStatement: N/A. Verdict:",
                "tf_rev_null_prompt": f"{tf_ex_rev}\nStatement: N/A. Verdict:",
                "subject_count_olmo2": cs,
                "object_count_olmo2": co,
                "delta_f": round(delta_f, 4),
                "regime": regime,
            }
        )
    return items


def build_benchmark_payload(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    regf_pastes: Sequence[tuple[str, str]],
    regmb_pastes: Sequence[tuple[str, str]],
    excluded_regmb_hashes: set[str],
    trace_dir: Path | None = None,
    seed: int = SWEEP_SEED,
    n_ppl: int = DEFAULT_PPL_PANEL,
    n_comp: int = DEFAULT_COMPLETION_TASKS,
) -> dict[str, Any]:
    """Assemble the complete frozen, zero-leakage #521 benchmark payload."""
    data_dir = Path(data_dir)
    catalog = build_catalog(data_dir)
    dex_tables = load_dex_tables(data_dir)
    trace_lookup = _load_trace_lookup(trace_dir)

    probe_1a, probe_2a = _build_probe_1a_and_2a_pastes(
        regf_pastes,
        regmb_pastes,
        excluded_regmb_hashes=excluded_regmb_hashes,
        seed=seed,
        n_ppl=n_ppl,
        n_comp=n_comp,
    )
    probe_1b = _build_probe_1b_kandpal(catalog, dex_tables, trace_lookup, seed=seed)
    probe_1c = _build_probe_1c_he(catalog, trace_lookup, seed=seed)

    # Zero-leakage assertions
    mb_hashes = {r["hash"] for r in probe_1a["regmb_control"]} | {
        t["source_hash"] for t in probe_2a if t["format"] == REGMB_FORMAT
    }
    leak = mb_hashes & excluded_regmb_hashes
    if leak:
        raise ValueError(f"Held-out or top-50 Reg M-B leak detected: {len(leak)} hashes")

    ladder = [
        {
            "key": checkpoint_key(s.model_id, s.revision),
            "model_id": s.model_id,
            "reader_name": s.reader_name,
            "hf_repo": s.hf_repo,
            "revision": s.revision,
            "stage": s.stage,
            "stage1_tokens_b": s.stage1_tokens_b,
            "total_tokens_b": s.total_tokens_b,
            "params_b": s.params_b,
            "index_id": s.index_id,
            "compute_6nd_flops": s.compute_6nd_flops,
        }
        for s in build_checkpoint_ladder()
    ]

    payload: dict[str, Any] = {
        "schema_version": "olmo_sweep_521_v1",
        "seed": seed,
        "checkpoint_ladder": ladder,
        "probe_1a_ppl": probe_1a,
        "probe_1b_kandpal": probe_1b,
        "probe_1c_he": probe_1c,
        "probe_2a_completion": probe_2a,
        "counts": {
            "checkpoints": len(ladder),
            "probe_1a_regf_ev": len(probe_1a["regf_ev"]),
            "probe_1a_regf_notera": len(probe_1a["regf_notera"]),
            "probe_1a_regmb_control": len(probe_1a["regmb_control"]),
            "probe_1b_kandpal": len(probe_1b),
            "probe_1c_he": len(probe_1c),
            "probe_2a_total": len(probe_2a),
            "probe_2a_regf": sum(1 for t in probe_2a if t["format"] == REGF_FORMAT),
            "probe_2a_regmb": sum(1 for t in probe_2a if t["format"] == REGMB_FORMAT),
        },
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    payload["sha256"] = digest
    return payload


# ------------------------------------------------------------------ statistical summaries


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar(n_tf: int, n_ft: int) -> dict[str, float | str]:
    """Paired McNemar test (chi-square + exact two-sided binomial p when discordant < 25)."""
    n_disc = int(n_tf + n_ft)
    if n_disc == 0:
        return {"n_tf": 0, "n_ft": 0, "chi2": 0.0, "p_value": 1.0, "sig": "NS"}
    chi2 = float(((n_tf - n_ft) ** 2) / n_disc)
    if n_disc < 25:
        k = min(n_tf, n_ft)
        p_val = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(k + 1)) / (2.0**n_disc))
    else:
        p_val = float(math.erfc(math.sqrt(chi2 / 2.0)))
    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "NS"
    return {"n_tf": int(n_tf), "n_ft": int(n_ft), "chi2": chi2, "p_value": p_val, "sig": sig}


def _ranks(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr, kind="mergesort")
    r = np.empty_like(arr, dtype=np.float64)
    n = len(arr)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        r[order[i : j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation in pure NumPy."""
    if len(x) < 2:
        return 0.0
    rx = _ranks(np.asarray(x, dtype=np.float64))
    ry = _ranks(np.asarray(y, dtype=np.float64))
    dx, dy = rx - rx.mean(), ry - ry.mean()
    denom = float(np.sqrt((dx * dx).sum() * (dy * dy).sum()))
    return float((dx * dy).sum() / denom) if denom > 0 else 0.0


def fit_logistic_slope(x: np.ndarray, y: np.ndarray, *, l2: float = 1e-4, max_iter: int = 30) -> tuple[float, float]:
    """Fit binary logistic regression logit P(y=1) = b0 + b1*x via damped IRLS (pure NumPy)."""
    if len(x) < 2 or np.all(y == y[0]) or np.std(x) < 1e-12:
        p = float(np.clip(np.mean(y) if len(y) else 0.5, 1e-6, 1.0 - 1e-6))
        return (math.log(p / (1.0 - p)), 0.0)
    X = np.column_stack([np.ones(len(x), dtype=np.float64), x.astype(np.float64)])
    beta = np.zeros(2, dtype=np.float64)
    pen = np.diag([0.0, l2])
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-9)
        grad = X.T @ (y - p) - pen @ beta
        hess = (X.T * w) @ X + pen
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return (float(beta[0]), float(beta[1]))


def compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Compute AUROC via Mann-Whitney rank sum in pure NumPy."""
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    r = _ranks(np.asarray(scores, dtype=np.float64)) + 1.0
    sum_pos = float(np.sum(r[y == 1]))
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def summarize_probe_1a(
    panel_rows: dict[str, list[dict[str, Any]]],
    *,
    seed: int = SWEEP_SEED,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute corpus PPL, tokenizer-invariant BPB, and bootstrap 95% CIs across 1A panels."""
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    for panel, rows in panel_rows.items():
        if not rows:
            continue
        nlls = np.array([float(r["nll_nats"]) for r in rows], dtype=np.float64)
        toks = np.array([int(r["n_tokens"]) for r in rows], dtype=np.float64)
        byt = np.array([int(r["utf8_bytes"]) for r in rows], dtype=np.float64)
        tot_nll = float(nlls.sum())
        tot_tok = float(toks.sum())
        tot_byt = float(byt.sum())
        ppl = float(math.exp(min(50.0, tot_nll / max(tot_tok, 1.0))))
        bpb = float(tot_nll / (max(tot_byt, 1.0) * math.log(2.0)))

        idx = rng.integers(0, len(rows), size=(n_boot, len(rows)))
        b_nll = nlls[idx].sum(axis=1)
        b_tok = np.maximum(toks[idx].sum(axis=1), 1.0)
        b_byt = np.maximum(byt[idx].sum(axis=1), 1.0)
        b_ppl = np.exp(np.minimum(50.0, b_nll / b_tok))
        b_bpb = b_nll / (b_byt * math.log(2.0))
        out[panel] = {
            "n_pastes": len(rows),
            "total_tokens": int(tot_tok),
            "total_bytes": int(tot_byt),
            "ppl": ppl,
            "ppl_ci95": [float(v) for v in np.percentile(b_ppl, [2.5, 97.5])],
            "bpb": bpb,
            "bpb_ci95": [float(v) for v in np.percentile(b_bpb, [2.5, 97.5])],
            "mean_paste_bpb": float(np.mean(nlls / (np.maximum(byt, 1.0) * math.log(2.0)))),
        }
    return out


def _clustered_logistic_ci(
    x: np.ndarray,
    y: np.ndarray,
    clusters: Sequence[str],
    *,
    seed: int,
    n_boot: int,
) -> list[float]:
    """Bootstrap 95% CI for logistic slope b1, resampling whole species clusters."""
    rng = np.random.default_rng(seed)
    by_cluster: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        by_cluster.setdefault(c, []).append(i)
    keys = sorted(by_cluster)
    if len(keys) < 3:
        return [0.0, 0.0]
    slopes: list[float] = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(keys), size=len(keys))
        idxs = [i for k in draw for i in by_cluster[keys[int(k)]]]
        _, b1 = fit_logistic_slope(x[idxs], y[idxs])
        slopes.append(b1)
    return [float(v) for v in np.percentile(slopes, [2.5, 97.5])]


def strip_think_first_line(text: str) -> str:
    """Strip a closed `<think>...</think>` block and return the first non-empty answer line."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    for ln in text.splitlines():
        s = ln.strip()
        if s:
            return s
    return ""


def audit_probe_1b_think_stripped(
    item_rows: Sequence[dict[str, Any]],
    raw_outputs: Sequence[str],
    valid_answers_by_id: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Compute pure `<think>...</think>`-stripped exact match without extra format relaxations."""
    n = len(item_rows)
    if n == 0 or len(raw_outputs) != n:
        return {}
    n_any_think = 0
    n_closed_think = 0
    n_unclosed_think = 0
    n_em = 0
    n_g18 = 0
    n_g18_em = 0
    n_g9 = 0
    n_g9_em = 0
    for r, txt in zip(item_rows, raw_outputs, strict=True):
        has_think = "<think>" in txt
        has_close = "</think>" in txt
        if has_think:
            n_any_think += 1
            if has_close:
                n_closed_think += 1
            else:
                n_unclosed_think += 1
        pred = strip_think_first_line(txt)
        valid_ids = {to_id(v) for v in valid_answers_by_id.get(str(r["item_id"]), ())}
        ok = bool(r.get("em_valid")) or (bool(pred) and to_id(pred) in valid_ids)
        if ok:
            n_em += 1
        gen = int(r.get("generation", 0))
        if 1 <= gen <= 8:
            n_g18 += 1
            if ok:
                n_g18_em += 1
        elif gen == 9:
            n_g9 += 1
            if ok:
                n_g9_em += 1
    return {
        "n_any_think": n_any_think,
        "n_closed_think": n_closed_think,
        "n_unclosed_think": n_unclosed_think,
        "em_valid_think_stripped": n_em / n,
        "gen1_to_8_em_think_stripped": n_g18_em / n_g18 if n_g18 else 0.0,
        "gen9_em_think_stripped": n_g9_em / n_g9 if n_g9 else 0.0,
    }


def audit_probe_1b_historical_facts(item_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Secondary audit counting free-recall hits on removed Gen 1-8 abilities/types."""
    n = len(item_rows)
    n_eligible = 0
    n_frozen_em = 0
    hits: list[dict[str, Any]] = []
    for r in item_rows:
        em_ok = bool(r.get("em_valid"))
        if em_ok:
            n_frozen_em += 1
        hist = HISTORICAL_PROBE_1B_REMOVED_FACTS.get((str(r.get("species", "")), str(r.get("relation", ""))))
        if not hist:
            continue
        n_eligible += 1
        pred_id = to_id(r.get("greedy_pred"))
        if not em_ok and pred_id and pred_id in {to_id(h) for h in hist}:
            hits.append(
                {
                    "item_id": r.get("item_id"),
                    "species": r.get("species"),
                    "relation": r.get("relation"),
                    "greedy_pred": r.get("greedy_pred"),
                    "historical_answers": list(hist),
                }
            )
    n_hits = len(hits)
    return {
        "n_eligible_items": n_eligible,
        "n_historical_em_hits": n_hits,
        "em_valid_including_historical": (n_frozen_em + n_hits) / n if n else 0.0,
        "delta_em_valid": n_hits / n if n else 0.0,
        "hits": hits,
    }


def summarize_probe_1b(
    item_rows: Sequence[dict[str, Any]],
    *,
    seed: int = SWEEP_SEED,
    n_boot: int = 400,
) -> dict[str, Any]:
    """Compute Kandpal base-10 log-binned metrics, continuous logistic slope, and Gen 9 spotlight."""
    if not item_rows:
        return {}
    n = len(item_rows)
    em_arr = np.array([1.0 if r["em_valid"] else 0.0 for r in item_rows], dtype=np.float64)
    em_prim = np.array([1.0 if r["em_primary"] else 0.0 for r in item_rows], dtype=np.float64)
    mc_arr = np.array([1.0 if r["mc_correct"] else 0.0 for r in item_rows], dtype=np.float64)
    pmi_arr = np.array([1.0 if r["pmi_mc_correct"] else 0.0 for r in item_rows], dtype=np.float64)
    lp_arr = np.array([float(r["target_logprob_per_tok"]) for r in item_rows], dtype=np.float64)

    bins: dict[str, list[dict[str, Any]]] = {}
    for r in item_rows:
        bins.setdefault(str(r["kandpal_bin"]), []).append(r)

    def _bin_order(label: str) -> int:
        if label == "0":
            return -1
        m = re.search(r"\[([0-9,]+)", label)
        return int(m.group(1).replace(",", "")) if m else 10**12

    binned: list[dict[str, Any]] = []
    for bname in sorted(bins, key=_bin_order):
        grp = bins[bname]
        gn = len(grp)
        k_em = sum(1 for r in grp if r["em_valid"])
        k_mc = sum(1 for r in grp if r["mc_correct"])
        k_pmi = sum(1 for r in grp if r["pmi_mc_correct"])
        binned.append(
            {
                "bin": bname,
                "n": gn,
                "em_valid": k_em / gn,
                "em_valid_ci95": list(wilson_ci(k_em, gn)),
                "mc_acc": k_mc / gn,
                "mc_acc_ci95": list(wilson_ci(k_mc, gn)),
                "pmi_mc_acc": k_pmi / gn,
                "pmi_mc_acc_ci95": list(wilson_ci(k_pmi, gn)),
                "mean_target_logprob": float(np.mean([r["target_logprob_per_tok"] for r in grp])),
            }
        )

    valid_cooc = [i for i, r in enumerate(item_rows) if r.get("olmo2_cooccurrence") is not None]
    cooc_x = np.array([log10_count(int(item_rows[i]["olmo2_cooccurrence"])) for i in valid_cooc], dtype=np.float64)
    clusters = [str(item_rows[i]["species"]) for i in valid_cooc]
    b0_em, b1_em = fit_logistic_slope(cooc_x, em_arr[valid_cooc])
    b0_mc, b1_mc = fit_logistic_slope(cooc_x, mc_arr[valid_cooc])
    b1_em_ci = _clustered_logistic_ci(cooc_x, em_arr[valid_cooc], clusters, seed=seed, n_boot=n_boot)
    b1_mc_ci = _clustered_logistic_ci(cooc_x, mc_arr[valid_cooc], clusters, seed=seed + 1, n_boot=n_boot)

    # Gen 1-8 vs Gen 9 split + spotlight species (for P2 & Iron Hands homonym check)
    gen18 = [r for r in item_rows if 1 <= int(r.get("generation", 0)) <= 8]
    gen9 = [r for r in item_rows if int(r.get("generation", 0)) == 9]
    spotlight = {}
    for sp in SPOTLIGHT_GEN9:
        sp_rows = [r for r in item_rows if r["species"] == sp]
        if sp_rows:
            spotlight[sp] = {
                "n": len(sp_rows),
                "em_valid": float(np.mean([r["em_valid"] for r in sp_rows])),
                "mc_acc": float(np.mean([r["mc_correct"] for r in sp_rows])),
                "pmi_mc_acc": float(np.mean([r["pmi_mc_correct"] for r in sp_rows])),
            }

    return {
        "n_items": n,
        "overall": {
            "em_valid": float(em_arr.mean()),
            "em_primary": float(em_prim.mean()),
            "mc_acc": float(mc_arr.mean()),
            "pmi_mc_acc": float(pmi_arr.mean()),
            "mean_target_logprob": float(lp_arr.mean()),
        },
        "by_kandpal_bin": binned,
        "logistic_cooccurrence": {
            "em_b0": b0_em,
            "em_b1": b1_em,
            "em_b1_ci95": b1_em_ci,
            "mc_b0": b0_mc,
            "mc_b1": b1_mc,
            "mc_b1_ci95": b1_mc_ci,
            "spearman_rho_logprob": spearman_rho(cooc_x, lp_arr[valid_cooc]),
        },
        "gen1_to_8": {
            "n": len(gen18),
            "em_valid": float(np.mean([r["em_valid"] for r in gen18])) if gen18 else 0.0,
            "mc_acc": float(np.mean([r["mc_correct"] for r in gen18])) if gen18 else 0.0,
            "pmi_mc_acc": float(np.mean([r["pmi_mc_correct"] for r in gen18])) if gen18 else 0.0,
        },
        "gen9": {
            "n": len(gen9),
            "em_valid": float(np.mean([r["em_valid"] for r in gen9])) if gen9 else 0.0,
            "mc_acc": float(np.mean([r["mc_correct"] for r in gen9])) if gen9 else 0.0,
            "pmi_mc_acc": float(np.mean([r["pmi_mc_correct"] for r in gen9])) if gen9 else 0.0,
        },
        "spotlight_gen9": spotlight,
        "historical_fact_audit": audit_probe_1b_historical_facts(item_rows),
    }


def _summarize_he_group(grp: Sequence[dict[str, Any]], b_fwd: float, b_rev: float) -> dict[str, Any]:
    """Compute forward-vs-reverse cloze + calibrated T/F metrics for one He frequency tier."""
    n = len(grp)
    if n == 0:
        return {"n": 0}
    fwd_em = [bool(r["cloze_fwd_em"]) for r in grp]
    rev_em = [bool(r["cloze_rev_em"]) for r in grp]
    acc_f_em = float(np.mean(fwd_em))
    acc_r_em = float(np.mean(rev_em))
    n_tf_em = sum(1 for f, b in zip(fwd_em, rev_em, strict=True) if f and not b)
    n_ft_em = sum(1 for f, b in zip(fwd_em, rev_em, strict=True) if b and not f)
    lp_diff = [float(r["cloze_fwd_lp"]) - float(r["cloze_rev_lp"]) for r in grp]

    # Calibrated True/False accuracy & AUROC (50/50 balanced True + Foil)
    fwd_scores = [float(r["tf_fwd_true_logit"]) - b_fwd for r in grp] + [
        float(r["tf_fwd_false_logit"]) - b_fwd for r in grp
    ]
    rev_scores = [float(r["tf_rev_true_logit"]) - b_rev for r in grp] + [
        float(r["tf_rev_false_logit"]) - b_rev for r in grp
    ]
    labels = [1] * n + [0] * n
    fwd_ok = [s > 0.0 for s in fwd_scores[:n]] + [s <= 0.0 for s in fwd_scores[n:]]
    rev_ok = [s > 0.0 for s in rev_scores[:n]] + [s <= 0.0 for s in rev_scores[n:]]
    acc_f_tf = float(np.mean(fwd_ok))
    acc_r_tf = float(np.mean(rev_ok))
    n_tf_ver = sum(1 for f, b in zip(fwd_ok, rev_ok, strict=True) if f and not b)
    n_ft_ver = sum(1 for f, b in zip(fwd_ok, rev_ok, strict=True) if b and not f)

    return {
        "n": n,
        "cloze_fwd_em": acc_f_em,
        "cloze_rev_em": acc_r_em,
        "cloze_delta_acc": acc_f_em - acc_r_em,
        "cloze_ratio_r": (acc_f_em / acc_r_em) if acc_r_em > 0 else None,
        "cloze_mcnemar": exact_mcnemar(n_tf_em, n_ft_em),
        "cloze_mean_lp_diff": float(np.mean(lp_diff)),
        "tf_fwd_acc": acc_f_tf,
        "tf_rev_acc": acc_r_tf,
        "tf_delta_acc": acc_f_tf - acc_r_tf,
        "tf_ratio_r": (acc_f_tf / acc_r_tf) if acc_r_tf > 0 else None,
        "tf_fwd_auroc": compute_auroc(fwd_scores, labels),
        "tf_rev_auroc": compute_auroc(rev_scores, labels),
        "tf_mcnemar": exact_mcnemar(n_tf_ver, n_ft_ver),
    }


def summarize_probe_1c(item_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute He et al. (2025) directional asymmetry across frequency tiers with Zhao (2021) calibration."""
    if not item_rows:
        return {}
    all_fwd = [float(r["tf_fwd_true_logit"]) for r in item_rows] + [float(r["tf_fwd_false_logit"]) for r in item_rows]
    all_rev = [float(r["tf_rev_true_logit"]) for r in item_rows] + [float(r["tf_rev_false_logit"]) for r in item_rows]
    b_fwd = float(np.median(all_fwd))
    b_rev = float(np.median(all_rev))

    by_regime: dict[str, Any] = {}
    for reg in ("High->Low", "Balanced-High", "Low->High", "Other"):
        grp = [r for r in item_rows if r.get("regime") == reg]
        if grp:
            by_regime[reg] = _summarize_he_group(grp, b_fwd, b_rev)

    hl = by_regime.get("High->Low") or {}
    lh = by_regime.get("Low->High") or {}
    did_cloze = (
        float(hl["cloze_delta_acc"] - lh["cloze_delta_acc"])
        if "cloze_delta_acc" in hl and "cloze_delta_acc" in lh
        else None
    )
    did_tf = (
        float(hl["tf_delta_acc"] - lh["tf_delta_acc"])
        if "tf_delta_acc" in hl and "tf_delta_acc" in lh
        else None
    )
    return {
        "n_pairs": len(item_rows),
        "calibration_bias": {"tf_fwd_median": b_fwd, "tf_rev_median": b_rev},
        "overall": _summarize_he_group(item_rows, b_fwd, b_rev),
        "by_regime": by_regime,
        "diff_in_diff_hl_minus_lh": {"cloze_delta_acc": did_cloze, "tf_delta_acc": did_tf},
    }


def _summarize_2a_subset(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate legality, 17-rule violation shares, and format flags for one Probe 2A slice."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    n_parsed = sum(1 for r in rows if r["reads_as_team"])
    n_sd = sum(1 for r in rows if r["showdown_accepts"])
    n_legal = sum(1 for r in rows if r["legal"])
    n_copied = sum(1 for r in rows if r.get("copied_exemplar_block"))

    rule_shares: dict[str, dict[str, float | int | None]] = {}
    for rule in RULES_17:
        judged = [r["rules"][rule] for r in rows if r["rules"].get(rule) is not None]
        broken = sum(1 for v in judged if v)
        rule_shares[rule] = {
            "broken": broken,
            "judged": len(judged),
            "share": (broken / len(judged)) if judged else None,
            "share_of_all": broken / n,
        }
    flags = {
        k: sum(1 for r in rows if (r.get("format_flags") or {}).get(k)) / n
        for k in ("tera_type_error", "banned_in_format", "ev_or_sp_error")
    }
    return {
        "n": n,
        "parsed": n_parsed,
        "parse_rate": n_parsed / n,
        "showdown_accepts": n_sd,
        "showdown_accept_rate": n_sd / n,
        "legal": n_legal,
        "legal_rate": n_legal / n,
        "legal_ci95": list(wilson_ci(n_legal, n)),
        "illegal_rate": 1.0 - (n_legal / n),
        "copied_exemplar_block_rate": n_copied / n,
        "rule_shares": rule_shares,
        "format_flag_rates": flags,
    }


def summarize_probe_2a(
    judged_rows: Sequence[dict[str, Any]],
    predictor_scores: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Aggregate Probe 2A legality, 17-rule violations, and Reg M-B predictor_team_only scores."""
    out: dict[str, Any] = {}
    for fmt in (REGF_FORMAT, REGMB_FORMAT):
        rows = [r for r in judged_rows if r["format"] == fmt]
        if not rows:
            continue
        slice_summary = _summarize_2a_subset(rows)
        slice_summary["by_n_visible"] = {
            str(nv): _summarize_2a_subset([r for r in rows if int(r["n_visible"]) == nv])
            for nv in sorted({int(r["n_visible"]) for r in rows})
        }
        if fmt == REGMB_FORMAT and predictor_scores is not None:
            scored = [predictor_scores[r["task_id"]] for r in rows if r["task_id"] in predictor_scores]
            slice_summary["predictor_team_only"] = {
                "n_scored": len(scored),
                "mean_pred_wr": float(np.mean([s["pred_wr"] for s in scored])) if scored else None,
                "mean_pred_std": float(np.mean([s["pred_std"] for s in scored])) if scored else None,
                "mean_epistemic_std": float(np.mean([s["epistemic_std"] for s in scored])) if scored else None,
            }
        out[fmt] = slice_summary
    return out
