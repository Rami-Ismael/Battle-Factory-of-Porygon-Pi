"""Shared matchup_regmb.sqlite repetition, yield, and cache-hit instrumentation (#502, #503).

Measures and summarizes the four Stage 4 & Stage 5 repetition/yield metrics required by
`code/docs/ettin-encoder-diffusion.md`:
  1. drafts_per_legal_team (validator rejection multiplier and redraw-cap hits)
  2. within_model_duplicate_rate (exact canonical team redrawn inside a cell or across asks)
  3. db_cache_hit_rate & cross_model_team_overlap_rate (battles recalled from shared
     `~/vgc-data/matchup_regmb.sqlite` with 0 new simulations vs. newly simulated, distinguishing
     earlier cells of the same arm from teams introduced by other models/corpora)
  4. exact_training_copy_rate (exact canonical match against the 214k training table)

Pure Python + stdlib sqlite3 at import time so unit tests run on CPU in CI without Showdown or
`/tmp/vgc-pilot`.
"""
from __future__ import annotations

import hashlib
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any

DEFAULT_FORMAT_ID = "gen9championsvgc2026regmb"
_SQL_CHUNK = 400
_STATS = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")
_NEUTRAL_NATURES = frozenset({"hardy", "docile", "serious", "bashful", "quirky"})
_TRAINING_HASH_CACHE: dict[tuple[str, int], frozenset[str]] = {}


def hash_canonical_paste(canon_paste: str) -> str:
    """SHA-256 hex digest of a canonical Showdown paste (matches matchup_db.canon_hash)."""
    return hashlib.sha256(canon_paste.encode()).hexdigest()


def within_model_duplicate_stats(hashes: Sequence[str]) -> dict[str, Any]:
    """Exact duplicate rate across a sequence of canonical team hashes."""
    total = len(hashes)
    unique = len(set(hashes))
    duplicates = total - unique
    return {
        "total_teams": total,
        "unique_teams": unique,
        "duplicate_teams": duplicates,
        "within_model_duplicate_rate": (duplicates / total) if total else 0.0,
    }


def training_copy_stats(hashes: Sequence[str], training_hashes: AbstractSet[str]) -> dict[str, Any]:
    """Share of candidate hashes that exactly match a canonical training-table team."""
    total = len(hashes)
    copies = sum(1 for h in hashes if h in training_hashes)
    return {
        "total_teams": total,
        "exact_training_copies": copies,
        "exact_training_copy_rate": (copies / total) if total else 0.0,
    }


def _existing_team_info(
    con: sqlite3.Connection,
    unique_hashes: Sequence[str],
    format_id: str,
) -> dict[str, tuple[int, str]]:
    """Return `{canon_hash: (team_id, origin)}` for teams already stored in `team`."""
    if not unique_hashes:
        return {}
    cols = {row[1] for row in con.execute("PRAGMA table_info(team)").fetchall()}
    has_origin = "origin" in cols
    select_sql = "SELECT canon_hash, team_id, origin" if has_origin else "SELECT canon_hash, team_id, ''"
    found: dict[str, tuple[int, str]] = {}
    for start in range(0, len(unique_hashes), _SQL_CHUNK):
        chunk = list(unique_hashes[start:start + _SQL_CHUNK])
        placeholders = ",".join("?" * len(chunk))
        rows = con.execute(
            f"{select_sql} FROM team WHERE format_id=? AND canon_hash IN ({placeholders})",
            [format_id, *chunk],
        ).fetchall()
        for canon_hash, team_id, origin in rows:
            found[str(canon_hash)] = (int(team_id), str(origin or ""))
    return found


def _existing_cell_battles(
    con: sqlite3.Connection,
    policy_id: int,
    team_ids: Sequence[int],
    col_ids: Sequence[int],
) -> dict[tuple[int, int], int]:
    """Chunked lookup of existing `(lo, hi) -> battles` for pairs between `team_ids` and `col_ids`."""
    if not team_ids or not col_ids:
        return {}
    t_sorted = sorted(set(team_ids))
    c_sorted = sorted(set(col_ids))
    found: dict[tuple[int, int], int] = {}
    for t_start in range(0, len(t_sorted), _SQL_CHUNK):
        t_chunk = t_sorted[t_start:t_start + _SQL_CHUNK]
        t_ph = ",".join("?" * len(t_chunk))
        for c_start in range(0, len(c_sorted), _SQL_CHUNK):
            c_chunk = c_sorted[c_start:c_start + _SQL_CHUNK]
            c_ph = ",".join("?" * len(c_chunk))
            for lo_vals, hi_vals, lo_ph, hi_ph in (
                (t_chunk, c_chunk, t_ph, c_ph),
                (c_chunk, t_chunk, c_ph, t_ph),
            ):
                rows = con.execute(
                    f"SELECT lo, hi, battles FROM cell WHERE policy_id=? AND lo IN ({lo_ph}) AND hi IN ({hi_ph})",
                    [int(policy_id), *lo_vals, *hi_vals],
                ).fetchall()
                for lo, hi, battles in rows:
                    found[(int(lo), int(hi))] = int(battles)
    return found


def _count_team_battles(
    team_id: int | None,
    col_ids: Sequence[int],
    existing_cells: dict[tuple[int, int], int],
    per_cell: int,
) -> tuple[int, int]:
    """Return `(recalled_battles, new_battles)` for one candidate against `col_ids`."""
    recalled, needed = 0, 0
    for col_id in col_ids:
        if team_id is not None and team_id == col_id:
            continue
        if team_id is None:
            needed += per_cell
            continue
        pair = (team_id, col_id) if team_id < col_id else (col_id, team_id)
        done = min(per_cell, existing_cells.get(pair, 0))
        recalled += done
        needed += per_cell - done
    return recalled, needed


_CELL_TAG_SUFFIX_RE = None


def _is_cell_tag_suffix(suffix: str) -> bool:
    """True when the remainder after `<grid>:<arm>_` starts a cell tag (e.g. `ask12_s1`, `a12of24_s1`, `unguided_s1`)."""
    import re

    global _CELL_TAG_SUFFIX_RE
    if _CELL_TAG_SUFFIX_RE is None:
        _CELL_TAG_SUFFIX_RE = re.compile(r"^(?:ask\d+|a\d+(?:of\d+)?|unguided|s\d+|\d+)(?:$|[_:\-])")
    return bool(_CELL_TAG_SUFFIX_RE.match(suffix))


def _origin_matches_prefix(origin: str, prefix: str) -> bool:
    if not prefix or not origin.startswith(prefix):
        return False
    if prefix.endswith("_"):
        rest = origin[len(prefix):]
        # Avoid nested-name collisions such as `model_` matching `model_no_table_loss_ask12`
        if not _is_cell_tag_suffix(rest):
            return False
    return True


def _origin_matches_prefixes(origin: str, arm_origin_prefix: str | Sequence[str] | None) -> bool:
    if not arm_origin_prefix:
        return False
    if isinstance(arm_origin_prefix, str):
        return _origin_matches_prefix(origin, arm_origin_prefix)
    return any(_origin_matches_prefix(origin, p) for p in arm_origin_prefix)


_EVAL_ORIGIN_PREFIXES = ("statpoints84:", "fp_ridge_eval:", "ettin:", "ettin_fp:", "ettin_bc:", "eval:", "eval")


def _is_eval_origin(origin: str) -> bool:
    return any(origin.startswith(p) for p in _EVAL_ORIGIN_PREFIXES)


def _classify_preexisting(
    existing_teams: dict[str, tuple[int, str]],
    arm_origin_prefix: str | Sequence[str] | None,
    cell_origin: str | None = None,
) -> tuple[int, int, int, int]:
    """Split preexisting teams into `(cross_model, same_arm_prior, resumed_self, corpus_pool)`."""
    resumed_self = 0
    same_arm = 0
    cross_model = 0
    corpus_pool = 0
    for _, origin in existing_teams.values():
        if cell_origin and origin == cell_origin:
            resumed_self += 1
        elif _origin_matches_prefixes(origin, arm_origin_prefix):
            same_arm += 1
        elif _is_eval_origin(origin):
            cross_model += 1
        else:
            corpus_pool += 1
    return cross_model, same_arm, resumed_self, corpus_pool


def sqlite_cache_plan_stats(
    con: sqlite3.Connection,
    policy_id: int,
    team_hashes: Sequence[str],
    col_team_ids: Sequence[int],
    *,
    per_cell: int = 1,
    format_id: str = DEFAULT_FORMAT_ID,
    arm_origin_prefix: str | Sequence[str] | None = None,
    cell_origin: str | None = None,
) -> dict[str, Any]:
    """Read-only pre-battle audit of battles recalled from `matchup_regmb.sqlite`.

    Pass `arm_origin_prefix` (str or sequence of prefixes across Stage 4 / Stage 5 grids) so teams
    previously inserted by earlier cells of the same arm are tracked as `same_arm_prior_teams`
    instead of inflating `cross_model_team_overlap_rate`. Pass `cell_origin` so resuming an
    incomplete cell does not count its own earlier battles as recalled cache hits.
    """
    unique_hashes = list(dict.fromkeys(team_hashes))
    existing_teams = _existing_team_info(con, unique_hashes, format_id)
    existing_ids = [tid for tid, _ in existing_teams.values()]
    existing_cells = _existing_cell_battles(con, policy_id, existing_ids, col_team_ids)

    recalled_unique, new_unique, resumed_self_battles = 0, 0, 0
    per_hash_counts: dict[str, tuple[int, int]] = {}
    for h in unique_hashes:
        info = existing_teams.get(h)
        tid = info[0] if info is not None else None
        is_resumed_self = bool(cell_origin and info is not None and info[1] == cell_origin)
        rec, need = _count_team_battles(tid, col_team_ids, existing_cells, per_cell)
        if is_resumed_self:
            resumed_self_battles += rec
            rec, need = 0, rec + need
        per_hash_counts[h] = (rec, need)
        recalled_unique += rec
        new_unique += need

    total_candidate_battles = 0
    recalled_candidate_battles = 0
    saved_by_dup_battles = 0
    seen: set[str] = set()
    for h in team_hashes:
        rec, need = per_hash_counts[h]
        total_candidate_battles += rec + need
        recalled_candidate_battles += rec
        if h in seen:
            saved_by_dup_battles += need
        else:
            seen.add(h)

    unique_total_battles = recalled_unique + new_unique
    cross_model_count, same_arm_prior, resumed_self_teams, corpus_pool_teams = _classify_preexisting(
        existing_teams, arm_origin_prefix, cell_origin=cell_origin
    )
    dup_stats = within_model_duplicate_stats(team_hashes)
    return {
        **dup_stats,
        "preexisting_unique_teams": len(existing_teams) - resumed_self_teams,
        "cross_model_preexisting_teams": cross_model_count,
        "corpus_preexisting_teams": corpus_pool_teams,
        "same_arm_prior_teams": same_arm_prior,
        "resumed_self_teams": resumed_self_teams,
        "resumed_self_battles": resumed_self_battles,
        "cross_model_team_overlap_rate": (cross_model_count / len(unique_hashes)) if unique_hashes else 0.0,
        "corpus_team_overlap_rate": (corpus_pool_teams / len(unique_hashes)) if unique_hashes else 0.0,
        "unique_required_battles": unique_total_battles,
        "recalled_unique_battles": recalled_unique,
        "new_battles_simulated": new_unique,
        "total_candidate_battles": total_candidate_battles,
        "recalled_from_db_battles": recalled_candidate_battles,
        "saved_by_within_model_dup_battles": saved_by_dup_battles,
        "db_cache_hit_rate": (recalled_unique / unique_total_battles) if unique_total_battles else 0.0,
        "effective_zero_sim_rate": (
            (recalled_candidate_battles + saved_by_dup_battles) / total_candidate_battles
            if total_candidate_battles
            else 0.0
        ),
        "canon_hashes": list(team_hashes),
    }


def _slot_canon_text(slot: Mapping[str, Any]) -> str:
    head = slot["species"] + (f" @ {slot['item']}" if slot["item"] else "")
    lines = [head, f"Ability: {slot['ability']}", "Level: 50"]
    ev = " / ".join(f"{slot['evs'][k]} {k}" for k in _STATS if slot["evs"].get(k))
    if ev:
        lines.append(f"EVs: {ev}")
    lines.append(f"{slot['nature']} Nature")
    lines.extend(f"- {m}" for m in slot["moves"])
    return "\n".join(lines)


def _norm_key(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def canonical_hash_from_slots(slots: Sequence[Mapping[str, Any]]) -> str:
    """Compute exact `matchup_db.canon_hash(canonical_paste(...))` from decoded display-name slot dicts."""
    normalized = []
    for s in slots:
        nat = (s.get("nature") or "Serious").strip()
        if _norm_key(nat) in _NEUTRAL_NATURES:
            nat = "Serious"
        evs = {k: int(s["evs"].get(k, 0)) for k in _STATS}
        normalized.append({
            "species": s["species"].strip(),
            "item": (s.get("item") or "").strip(),
            "ability": s["ability"].strip(),
            "nature": nat,
            "evs": evs,
            "moves": sorted(m.strip() for m in s["moves"]),
        })
    normalized.sort(key=lambda x: (_norm_key(x["species"]), _norm_key(x["item"]), _norm_key(x["ability"])))
    canon = "\n\n".join(_slot_canon_text(s) for s in normalized) + "\n"
    return hash_canonical_paste(canon)


def _row_to_display_slots(row: Sequence[int], vocab: Any, look: Mapping[str, str]) -> list[dict[str, Any]]:
    import team84 as T

    decoded = T.decode(vocab, row)
    return [
        {
            "species": look.get(s["species"], s["species"]),
            "ability": look.get(s["ability"], s["ability"]),
            "item": look.get(s["item"], s["item"]),
            "nature": look.get(s["nature"], s["nature"]),
            "moves": [look.get(m, m) for m in s["moves"]],
            "evs": s["evs"],
        }
        for s in decoded
    ]


def load_training_team_hashes(
    table_path: str | Path,
    *,
    vocab: Any = None,
    look: Mapping[str, str] | None = None,
) -> frozenset[str]:
    """Load exact canonical Showdown hashes for all training rows of an 84-field `.npz` table."""
    path = Path(table_path).resolve()
    cache_key = (str(path), path.stat().st_mtime_ns)
    cached = _TRAINING_HASH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    import numpy as np
    import team84 as T

    if vocab is None:
        vocab = T.regulation_vocab()
    if look is None:
        import asked_vs_got as avg

        _, _, _, base_look, _ = avg.setup()
        look = dict(base_look)
        look.update(vocab.regulation["names"])

    d = np.load(path)
    if "all_X" in d:
        mask = ~d["all_val"].astype(bool)
        if "all_W" in d:
            mask = mask & ~np.isnan(d["all_W"])
        rows = d["all_X"][mask].astype(np.int64)
    else:
        rows = d["X"].astype(np.int64)

    hashes = frozenset(canonical_hash_from_slots(_row_to_display_slots(r, vocab, look)) for r in rows)
    _TRAINING_HASH_CACHE[cache_key] = hashes
    return hashes


def plan_pastes_cache_metrics(
    con: sqlite3.Connection,
    pastes: Sequence[str],
    *,
    per_cell: int = 1,
    origin: str = "eval",
    arm_origin_prefix: str | Sequence[str] | None = None,
    set_name: str = "top50",
    policy_id: int | None = None,
    training_hashes: AbstractSet[str] | None = None,
    canonicalize: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Compute a read-only pre-battle snapshot of cache/repetition metrics to persist before battling."""
    import matchup_db as mdb

    pid = mdb.get_policy(con) if policy_id is None else int(policy_id)
    canon_fn = mdb.canonical_paste if canonicalize is None else canonicalize
    hashes = [hash_canonical_paste(canon_fn(p)) for p in pastes]
    col_ids = mdb.set_members(con, set_name)
    metrics = sqlite_cache_plan_stats(
        con,
        pid,
        hashes,
        col_ids,
        per_cell=per_cell,
        arm_origin_prefix=arm_origin_prefix,
        cell_origin=origin,
    )
    if training_hashes is not None:
        metrics.update(training_copy_stats(hashes, training_hashes))
    return metrics


def score_pastes_instrumented(
    con: sqlite3.Connection,
    pastes: Sequence[str],
    *,
    per_cell: int = 1,
    seed: int | None = None,
    origin: str = "eval",
    arm_origin_prefix: str | Sequence[str] | None = None,
    set_name: str = "top50",
    policy_id: int | None = None,
    runner: Any = None,
    training_hashes: AbstractSet[str] | None = None,
    canonicalize: Callable[[str], str] | None = None,
    pre_battle_plan: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Measure (or reuse persisted) pre-battle SQLite cache-hit & repetition stats, then score via `matchup_db`."""
    import matchup_db as mdb

    pid = mdb.get_policy(con) if policy_id is None else int(policy_id)
    if pre_battle_plan is not None:
        metrics = dict(pre_battle_plan)
    else:
        metrics = plan_pastes_cache_metrics(
            con,
            pastes,
            per_cell=per_cell,
            origin=origin,
            arm_origin_prefix=arm_origin_prefix,
            set_name=set_name,
            policy_id=pid,
            training_hashes=training_hashes,
            canonicalize=canonicalize,
        )
    scores = mdb.score_pastes(
        con,
        list(pastes),
        per_cell=per_cell,
        seed=seed,
        origin=origin,
        set_name=set_name,
        policy_id=pid,
        runner=runner,
    )
    return scores, metrics


def _aggregate_records(
    records: Sequence[dict[str, Any]],
    training_hashes: AbstractSet[str] | None,
) -> dict[str, Any]:
    tried = sum(int(r.get("tried", 0)) for r in records)
    kept = sum(int(r.get("kept", len(r.get("canon_hashes", ())))) for r in records)
    cap_hits = sum(1 for r in records if r.get("cap_hit"))
    all_hashes = [h for r in records for h in r.get("canon_hashes", ())]
    recalled = sum(int(r.get("recalled_unique_battles", 0)) for r in records)
    new_sim = sum(int(r.get("new_battles_simulated", 0)) for r in records)
    total_unique_battles = recalled + new_sim
    cross_sum = sum(
        int(r.get("cross_model_preexisting_teams", r.get("preexisting_unique_teams", 0))) for r in records
    )
    unique_sum = sum(int(r.get("unique_teams", 0)) for r in records)
    summary: dict[str, Any] = {
        "cells": len(records),
        "tried": tried,
        "kept": kept,
        "drafts_per_legal_team": (tried / kept) if kept else None,
        "cap_hits": cap_hits,
        **within_model_duplicate_stats(all_hashes),
        "recalled_unique_battles": recalled,
        "new_battles_simulated": new_sim,
        "db_cache_hit_rate": (recalled / total_unique_battles) if total_unique_battles else 0.0,
        "cross_model_team_overlap_rate": (cross_sum / unique_sum) if unique_sum else 0.0,
    }
    if training_hashes is not None:
        summary.update(training_copy_stats(all_hashes, training_hashes))
    elif records and all("exact_training_copies" in r for r in records):
        copies = sum(int(r["exact_training_copies"]) for r in records)
        total = sum(int(r.get("total_teams", len(r.get("canon_hashes", ())))) for r in records)
        summary["exact_training_copies"] = copies
        summary["exact_training_copy_rate"] = (copies / total) if total else 0.0
    return summary


def cell_scored_for_db(
    cell: Mapping[str, Any],
    target_db: str | Path,
    use_shared: bool,
    *,
    force_rebattle: bool = False,
) -> bool:
    """Return whether a saved Foul Play cell already has valid scores for `target_db`."""
    if force_rebattle:
        return False
    if "y" not in cell or len(cell["y"]) != len(cell["pastes"]):
        return False
    # Preserve legacy cells already scored before `battle_db` tracking existed (never overwrite stored reference arms)
    recorded_db = cell.get("battle_db")
    if recorded_db is None or not use_shared:
        return True
    return recorded_db == str(target_db)


def summarize_stage_repetition(
    cell_records: Sequence[dict[str, Any]],
    *,
    training_hashes: AbstractSet[str] | None = None,
) -> dict[str, Any]:
    """Summarize repetition, yield, cache-hit, and training-copy metrics overall and per ask."""
    by_ask: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in cell_records:
        ask_key = str(rec.get("ask_key", rec.get("numerator", "all")))
        by_ask[ask_key].append(rec)
    return {
        "overall": _aggregate_records(cell_records, training_hashes),
        "by_ask": {k: _aggregate_records(v, training_hashes) for k, v in sorted(by_ask.items())},
    }
