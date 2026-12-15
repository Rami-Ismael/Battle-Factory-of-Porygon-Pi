"""Corpus-free uniform legal mutation operators and schedules for Regulation M-B teams (issue #645, map #497).

Zero corpus copying: every legal pool comes strictly from the reconciled Regulation M-B game tables
(`code/data/regmb-vocabulary.json` and `code/data/regmb-dex.json`, audited in #602), and every
Stat Point spread is drawn strictly uniformly over the 10,008,272 legal spreads
(`0 <= s_i <= 32`, `sum == 66`) via the Exact Bounded-Simplex Inverse Cumulative Distribution Function
(`dp[7][67]` Discrete Rosenblatt Transform, #601) driven by 6x5D independent scrambled Sobol
streams (default, position-fixed cyclic stat shift `p`) or selectable Latin Hypercube Sampling (`lhs`).
The Sobol scrambling is torch `SobolEngine(scramble=True)`: linear matrix scrambling plus a random
digital shift, not Owen's nested uniform scrambling. Every point is still marginally uniform.
"""
from __future__ import annotations

import copy
import json
import math
import pickle
import re
from pydantic import BaseModel, ConfigDict, Field
from pathlib import Path
from typing import Any

import numpy as np
import torch

STATS = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")
N_STATS = len(STATS)
N_SLOTS = 6
MAX_STAT = 32
MAX_TOTAL = 66
EXACT_LEGAL_SPREADS = 10_008_272

# 20 stat-modifying alignments plus Serious as the canonical neutral alignment.
NON_NEUTRAL_ALIGNMENTS = (
    "Adamant", "Bold", "Brave", "Calm", "Careful",
    "Gentle", "Hasty", "Impish", "Jolly", "Lax",
    "Lonely", "Mild", "Modest", "Naive", "Naughty",
    "Quiet", "Rash", "Relaxed", "Sassy", "Timid",
)
NEUTRAL_NATURES = frozenset({"bashful", "docile", "hardy", "quirky", "serious", ""})
CANONICAL_ALIGNMENTS = (*NON_NEUTRAL_ALIGNMENTS, "Serious")

# Battle-only non-Mega formes in Regulation M-B (all 76 Mega formes have "mega" in forme).
BATTLE_ONLY_NON_MEGA = frozenset(
    {
        "aegislashblade", "castformrainy", "castformsnowy", "castformsunny",
        "mimikyubusted", "morpekohangry", "palafinhero",
    }
)

ATOMIC_OPERATORS = (
    "move_swap",
    "ability_swap",
    "item_swap",
    "alignment_swap",
    "spread_edit",
    "whole_pokemon_swap",
)

CODE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_VOCAB_PATH = CODE_DIR / "data" / "regmb-vocabulary.json"
DEFAULT_DEX_PATH = CODE_DIR / "data" / "regmb-dex.json"

_NORM_RE = re.compile(r"[^a-z0-9]+")


def norm(text: str | None) -> str:
    """Lowercase alphanumeric identifier matching Pokémon Showdown `toID`."""
    return _NORM_RE.sub("", (text or "").lower())


# ---------------------------------------------------------------- Exact Bounded-Simplex Stat Points (#601)
def _build_bounded_simplex_dp(
    n_stats: int = N_STATS,
    total: int = MAX_TOTAL,
    cap: int = MAX_STAT,
) -> tuple[tuple[int, ...], ...]:
    """Build exact DP table where dp[m][r] counts m-tuples in {0..cap}^m summing to r."""
    dp = [[0] * (total + 1) for _ in range(n_stats + 1)]
    dp[0][0] = 1
    for m in range(1, n_stats + 1):
        for r in range(total + 1):
            lo = max(0, r - cap * (m - 1))
            hi = min(cap, r)
            dp[m][r] = sum(dp[m - 1][r - x] for x in range(lo, hi + 1))
    return tuple(tuple(row) for row in dp)


BOUNDED_SIMPLEX_DP = _build_bounded_simplex_dp()
assert BOUNDED_SIMPLEX_DP[N_STATS][MAX_TOTAL] == EXACT_LEGAL_SPREADS


def inverse_rosenblatt_spread(
    u5: np.ndarray | list[float] | tuple[float, ...],
    stat_order: tuple[str, ...] = STATS,
) -> dict[str, int]:
    """Map u in [0, 1)^5 bijectively and exactly uniformly onto P_{6,66,32}.

    Every coordinate is guaranteed to satisfy 0 <= s_i <= 32 and sum(s) == 66 with
    zero capping, zero rejection, and exact probability 1 / 10,008,272 per spread.
    """
    if len(u5) != N_STATS - 1:
        raise ValueError(f"Expected 5 uniform coordinates, got {len(u5)}")
    rem = MAX_TOTAL
    values: list[int] = []
    for i in range(N_STATS - 1):
        m = N_STATS - 1 - i
        lo = max(0, rem - MAX_STAT * m)
        hi = min(MAX_STAT, rem)
        total_ways = BOUNDED_SIMPLEX_DP[m + 1][rem]
        u = float(u5[i])
        u = 0.0 if u < 0.0 else (1.0 - 1e-16 if u >= 1.0 else u)
        target = min(math.floor(u * total_ways), total_ways - 1)
        chosen = _select_dp_rank(m, rem, lo, hi, target)
        values.append(chosen)
        rem -= chosen
    values.append(rem)
    spread = {stat: val for stat, val in zip(stat_order, values)}
    return {stat: spread[stat] for stat in STATS}


def _select_dp_rank(m: int, rem: int, lo: int, hi: int, target: int) -> int:
    acc = 0
    for x in range(lo, hi + 1):
        acc += BOUNDED_SIMPLEX_DP[m][rem - x]
        if acc > target:
            return x
    return hi


def cyclic_stat_order(shift: int) -> tuple[str, ...]:
    """Position-fixed cyclic shift of STATS so each team slot puts a different stat first."""
    k = shift % N_STATS
    return STATS[k:] + STATS[:k]


def _latin_hypercube_block(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Draw one randomized (n, d) Latin Hypercube Sampling block in [0, 1)^d (float64)."""
    if n < 1:
        raise ValueError(f"LHS block size must be >= 1, got {n}")
    out = np.empty((n, d), dtype=np.float64)
    base = np.arange(n, dtype=np.float64)
    for j in range(d):
        perm = rng.permutation(base)
        jitter = rng.random(n, dtype=np.float64)
        out[:, j] = (perm + jitter) / float(n)
    return out


class BoundedSimplexStatPointSampler:
    """6x5D Quasi-Monte Carlo / exact uniform Stat Point sampler over P_{6,66,32} (#601).

    Each Pokémon slot p in 0..5 owns an independent 5D stream with position-fixed cyclic
    stat shift `p` held constant across all draws of slot `p` (never per-draw stat shuffling,
    never striding a single 5D stream across 6 slots, never dropping the first Sobol point).
    """

    METHODS = ("sobol", "lhs", "iid")

    def __init__(
        self,
        method: str = "sobol",
        seed: int = 0,
        *,
        n_slots: int = N_SLOTS,
        lhs_block_size: int = 32,
    ) -> None:
        if method not in self.METHODS:
            raise ValueError(f"method must be one of {self.METHODS}, got {method!r}")
        self.method = method
        self.seed = int(seed)
        self.n_slots = int(n_slots)
        self.lhs_block_size = int(lhs_block_size)
        self.stat_orders = tuple(cyclic_stat_order(p) for p in range(self.n_slots))
        self.draws_per_slot = [0] * self.n_slots

        ss = np.random.SeedSequence(self.seed)
        slot_seeds = ss.spawn(self.n_slots)
        self._sobol_engines: list[torch.quasirandom.SobolEngine] = []
        self._rngs: list[np.random.Generator] = []
        self._lhs_buffers: list[np.ndarray] = []
        self._lhs_pos: list[int] = [0] * self.n_slots

        for p in range(self.n_slots):
            slot_rng = np.random.default_rng(slot_seeds[p])
            self._rngs.append(slot_rng)
            if method == "sobol":
                eng_seed = int(slot_rng.integers(0, 2**31 - 1))
                self._sobol_engines.append(
                    torch.quasirandom.SobolEngine(dimension=N_STATS - 1, scramble=True, seed=eng_seed)
                )
            elif method == "lhs":
                self._lhs_buffers.append(_latin_hypercube_block(self.lhs_block_size, N_STATS - 1, slot_rng))

    def _next_u5(self, slot: int) -> np.ndarray:
        p = slot % self.n_slots
        self.draws_per_slot[p] += 1
        if self.method == "sobol":
            return self._sobol_engines[p].draw(1, dtype=torch.float64)[0].numpy()
        if self.method == "lhs":
            if self._lhs_pos[p] >= len(self._lhs_buffers[p]):
                self._lhs_buffers[p] = _latin_hypercube_block(
                    self.lhs_block_size, N_STATS - 1, self._rngs[p]
                )
                self._lhs_pos[p] = 0
            u = self._lhs_buffers[p][self._lhs_pos[p]]
            self._lhs_pos[p] += 1
            return u
        return self._rngs[p].random(N_STATS - 1, dtype=np.float64)

    def sample(self, slot: int = 0, exclude: dict[str, int] | None = None) -> dict[str, int]:
        """Sample one exact uniform legal Stat Point spread for the given Pokémon slot."""
        p = slot % self.n_slots
        order = self.stat_orders[p]
        for _ in range(16):
            spread = inverse_rosenblatt_spread(self._next_u5(p), stat_order=order)
            if exclude is None or spread != exclude:
                return spread
        return spread

    def sample_batch(self, n: int, slot: int = 0) -> list[dict[str, int]]:
        """Sample `n` spreads from slot `slot`'s stream."""
        return [self.sample(slot=slot) for _ in range(n)]


# ---------------------------------------------------------------- Reconciled Reg M-B Legal Tables (#602)
def _build_mega_stone_owners(dex_items: dict[str, Any]) -> dict[str, frozenset[str]]:
    """Map Mega Stone ID -> exact legal owner species IDs from item.megaStone (never megaMap)."""
    owners: dict[str, frozenset[str]] = {}
    for item_id, info in dex_items.items():
        ms = info.get("megaStone")
        if isinstance(ms, dict) and ms:
            allowed = frozenset({norm(k) for k in ms.keys()} | {norm(v) for v in ms.values()})
            owners[norm(item_id)] = allowed
    return owners


def _is_battle_only(species_id: str, dex_entry: dict[str, Any]) -> bool:
    if species_id in BATTLE_ONLY_NON_MEGA:
        return True
    return "mega" in (dex_entry.get("forme") or "").lower()


def _species_signature(species_id: str, dex_species: dict[str, Any], vocab_slots: dict[str, Any]) -> tuple[Any, ...]:
    info = dex_species[species_id]
    slot = vocab_slots[species_id]
    return (
        tuple(info["types"]),
        tuple(sorted(info["baseStats"].items())),
        float(info.get("weightkg") or 0.0),  # weight is mechanical (Low Kick, Grass Knot, Heavy Slam)
        tuple(sorted(slot["abilities"])),
        tuple(sorted(slot["moves"])),
    )


def _select_distinct_species(vocab_slots: dict[str, Any], dex_species: dict[str, Any]) -> tuple[str, ...]:
    """236 mechanically distinct out-of-battle species (drops 83 battle-only and 28 cosmetic duplicates;
    a form that differs only in weight, such as Maushold-Four, is kept)."""
    distinct: list[str] = []
    for sp in sorted(vocab_slots):
        if _is_battle_only(sp, dex_species[sp]):
            continue
        base = vocab_slots[sp]["base"]
        if sp != base and base in vocab_slots:
            if _species_signature(sp, dex_species, vocab_slots) == _species_signature(base, dex_species, vocab_slots):
                continue
        distinct.append(sp)
    return tuple(distinct)


class RegMBLegalTables:
    """Strictly corpus-free Regulation M-B legal tables reconciled from #602.

    Reads only `code/data/regmb-vocabulary.json` and `code/data/regmb-dex.json`.
    """

    def __init__(
        self,
        vocab_path: Path = DEFAULT_VOCAB_PATH,
        dex_path: Path = DEFAULT_DEX_PATH,
        *,
        species_pool: str = "distinct",
    ) -> None:
        if species_pool not in ("distinct", "all347"):
            raise ValueError(f"species_pool must be 'distinct' or 'all347', got {species_pool!r}")
        vocab = json.loads(Path(vocab_path).read_text())
        dex = json.loads(Path(dex_path).read_text())
        self.vocab_path = Path(vocab_path)
        self.dex_path = Path(dex_path)
        self.species_pool_mode = species_pool

        self.names: dict[str, str] = vocab["names"]
        self.dex_species: dict[str, dict[str, Any]] = dex["species"]
        self.mega_stone_owners: dict[str, frozenset[str]] = _build_mega_stone_owners(dex["items"])

        self.all_species: tuple[str, ...] = tuple(sorted(vocab["slots"]))
        self.distinct_species: tuple[str, ...] = _select_distinct_species(vocab["slots"], self.dex_species)
        self.swap_species: tuple[str, ...] = (
            self.distinct_species if species_pool == "distinct" else self.all_species
        )

        self.base_of: dict[str, str] = {}
        self.moves_of: dict[str, tuple[str, ...]] = {}
        self.items_of: dict[str, tuple[str, ...]] = {}
        self.ability_items_of: dict[str, dict[str, frozenset[str]]] = {}
        self.pre_mega_abilities_of: dict[str, tuple[str, ...]] = {}
        self.is_battle_only_map: dict[str, bool] = {}

        for sp, slot in vocab["slots"].items():
            self.base_of[sp] = slot["base"]
            self.moves_of[sp] = tuple(sorted(slot["moves"]))
            legal_items = tuple(
                sorted(
                    it for it in slot["items"]
                    if it and (it not in self.mega_stone_owners or sp in self.mega_stone_owners[it])
                )
            )
            self.items_of[sp] = legal_items
            self.ability_items_of[sp] = {
                ab: frozenset(it for it in its if it and (it not in self.mega_stone_owners or sp in self.mega_stone_owners[it]))
                for ab, its in slot["abilityItems"].items()
            }
            dex_abs = [norm(a) for a in self.dex_species[sp]["abilities"]]
            self.pre_mega_abilities_of[sp] = tuple(ab for ab in dex_abs if ab in self.ability_items_of[sp])
            self.is_battle_only_map[sp] = _is_battle_only(sp, self.dex_species[sp])

    def display_species(self, species_id: str) -> str:
        return self.names.get(species_id, self.dex_species.get(species_id, {}).get("name", species_id))

    def display_item(self, item_id: str) -> str:
        return self.names.get(item_id, item_id) if item_id else ""

    def display_ability(self, ability_id: str) -> str:
        return self.names.get(ability_id, ability_id)

    def display_move(self, move_id: str) -> str:
        return self.names.get(move_id, move_id)

    def legal_items_for(self, species_id: str, held_by_others: set[str]) -> list[str]:
        """Conditional non-empty legal items for `species_id` obeying Item Clause and exact Mega Stone rules."""
        return [it for it in self.items_of[species_id] if it not in held_by_others]

    def legal_abilities_for(self, species_id: str, item_id: str, *, prefer_pre_mega: bool = True) -> list[str]:
        """Conditional legal abilities for `(species_id, item_id)`.

        For canonical out-of-battle builds (`prefer_pre_mega=True`), returns true pre-Mega abilities
        compatible with `item_id` so Showdown never silently rewrites Mega abilities on base formes.
        """
        ab_items = self.ability_items_of[species_id]
        if prefer_pre_mega and not self.is_battle_only_map[species_id]:
            pool = [ab for ab in self.pre_mega_abilities_of[species_id] if (not item_id or item_id in ab_items[ab])]
            if pool:
                return pool
        return sorted(ab for ab, its in ab_items.items() if (not item_id or item_id in its))

    def is_ability_legal(self, species_id: str, ability_id: str, item_id: str) -> bool:
        its = self.ability_items_of.get(species_id, {}).get(ability_id)
        if its is None:
            return False
        return (not item_id) or (item_id in its)

    def has_wrong_mega_stone(self, team: list[dict[str, Any]]) -> bool:
        """True if any Pokémon holds a Mega Stone that does not belong to its exact species."""
        for slot in team:
            it = norm(slot.get("item"))
            if it in self.mega_stone_owners:
                sp = norm(slot.get("species"))
                if sp not in self.mega_stone_owners[it]:
                    return True
        return False


# ---------------------------------------------------------------- Paste / Team helpers & edit distance
def canonical_alignment(nature: str | None) -> str:
    n = norm(nature)
    if n in NEUTRAL_NATURES:
        return "Serious"
    for al in NON_NEUTRAL_ALIGNMENTS:
        if norm(al) == n:
            return al
    return "Serious"


def slot_to_paste(slot: dict[str, Any]) -> str:
    """Format one Champions Regulation M-B slot as canonical Showdown paste text (Level 50, 31 IVs)."""
    item = (slot.get("item") or "").strip()
    head = f"{slot['species']} @ {item}" if item else slot["species"]
    lines = [head, f"Ability: {slot['ability']}", "Level: 50"]
    evs = slot.get("evs") or {}
    ev_parts = [f"{int(evs.get(s, 0))} {s}" for s in STATS if int(evs.get(s, 0)) > 0]
    if ev_parts:
        lines.append("EVs: " + " / ".join(ev_parts))
    lines.append(f"{canonical_alignment(slot.get('nature'))} Nature")
    for mv in slot.get("moves") or []:
        if mv:
            lines.append(f"- {mv}")
    return "\n".join(lines)


def team_to_paste(team: list[dict[str, Any]]) -> str:
    """Format a 6-Pokémon team as canonical Showdown paste text."""
    return "\n\n".join(slot_to_paste(s) for s in team) + "\n"


def parse_paste(text: str) -> list[dict[str, Any]]:
    """Parse Showdown paste text into the repo's 6-slot team dict list."""
    slots: list[dict[str, Any]] = []
    for block in text.strip().split("\n\n"):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        slots.append(_parse_slot_lines(lines))
    return slots


def _parse_slot_lines(lines: list[str]) -> dict[str, Any]:
    head = lines[0]
    sp_part, item = (p.strip() for p in head.split("@", 1)) if "@" in head else (head.strip(), "")
    sp_part = re.sub(r"\s*\([MF]\)\s*$", "", sp_part)
    m_nick = re.search(r"\(([^()]+)\)\s*$", sp_part)
    species = m_nick.group(1).strip() if m_nick else sp_part
    ability, nature, moves = "", "Serious", []
    evs = {s: 0 for s in STATS}
    for ln in lines[1:]:
        if ln.startswith("Ability:"):
            ability = ln.split(":", 1)[1].strip()
        elif ln.startswith("EVs:"):
            _parse_ev_line(ln.split(":", 1)[1], evs)
        elif ln.endswith(" Nature"):
            nature = ln[:-7].strip()
        elif ln.startswith("- "):
            moves.append(ln[2:].strip())
    return {
        "species": species,
        "item": item,
        "ability": ability,
        "nature": nature,
        "moves": moves,
        "evs": evs,
    }


def _parse_ev_line(ev_text: str, evs: dict[str, int]) -> None:
    stat_lookup: dict[str, str] = {s.lower(): s for s in STATS}
    for part in ev_text.split("/"):
        toks = part.strip().split()
        if len(toks) == 2 and toks[1].lower() in stat_lookup:
            evs[stat_lookup[toks[1].lower()]] = int(toks[0])


def team_edit_distance(parent: list[dict[str, Any]], child: list[dict[str, Any]]) -> dict[str, int]:
    """Compute realized field-level edit distance between parent and child by field type."""
    counts = {"species": 0, "ability": 0, "item": 0, "nature": 0, "moves": 0, "stat_points": 0}
    for ps, cs in zip(parent, child):
        counts["species"] += int(norm(ps["species"]) != norm(cs["species"]))
        counts["ability"] += int(norm(ps["ability"]) != norm(cs["ability"]))
        counts["item"] += int(norm(ps.get("item")) != norm(cs.get("item")))
        counts["nature"] += int(norm(canonical_alignment(ps.get("nature"))) != norm(canonical_alignment(cs.get("nature"))))
        p_moves = {norm(m) for m in ps.get("moves") or [] if m}
        c_moves = {norm(m) for m in cs.get("moves") or [] if m}
        counts["moves"] += max(len(p_moves - c_moves), len(c_moves - p_moves))
        p_evs = tuple(int((ps.get("evs") or {}).get(st, 0)) for st in STATS)
        c_evs = tuple(int((cs.get("evs") or {}).get(st, 0)) for st in STATS)
        counts["stat_points"] += int(p_evs != c_evs)
    counts["total"] = sum(counts.values())
    return counts


# ---------------------------------------------------------------- Corpus-Free Uniform Legal Mutator
class CorpusFreeUniformMutator:
    """Strictly corpus-free uniform legal mutation engine for Champions Regulation M-B teams."""

    def __init__(
        self,
        tables: RegMBLegalTables | None = None,
        *,
        seed: int = 0,
        stat_sampler: str = "sobol",
        lhs_block_size: int = 32,
        species_pool: str = "distinct",
    ) -> None:
        self.tables = tables if tables is not None else RegMBLegalTables(species_pool=species_pool)
        self.seed = int(seed)
        self.stat_sampler_mode = stat_sampler
        ss = np.random.SeedSequence(self.seed)
        rng_ss, sp_ss = ss.spawn(2)
        self.rng = np.random.default_rng(rng_ss)
        sp_seed = int(np.random.default_rng(sp_ss).integers(0, 2**31 - 1))
        self.sp_sampler = BoundedSimplexStatPointSampler(
            method=stat_sampler,
            seed=sp_seed,
            n_slots=N_SLOTS,
            lhs_block_size=lhs_block_size,
        )

    def get_rng_state(self) -> bytes:
        """Pickled state of every random stream, so a resumed run continues the same sequences."""
        sp = self.sp_sampler
        return pickle.dumps({
            "rng": self.rng.bit_generator.state,
            "sp_rngs": [g.bit_generator.state for g in sp._rngs],
            "sobol": [copy.deepcopy(vars(e)) for e in sp._sobol_engines],
            "lhs_buffers": [b.copy() for b in sp._lhs_buffers],
            "lhs_pos": list(sp._lhs_pos),
            "draws_per_slot": list(sp.draws_per_slot),
        })

    def set_rng_state(self, blob: bytes) -> None:
        st = pickle.loads(blob)
        sp = self.sp_sampler
        self.rng.bit_generator.state = st["rng"]
        for g, s in zip(sp._rngs, st["sp_rngs"]):
            g.bit_generator.state = s
        for e, attrs in zip(sp._sobol_engines, st["sobol"]):
            vars(e).update(attrs)  # scrambled direction numbers, shift, current point and draw count
        sp._lhs_buffers = st["lhs_buffers"]
        sp._lhs_pos = st["lhs_pos"]
        sp.draws_per_slot = st["draws_per_slot"]

    def _choice(self, seq: list[Any] | tuple[Any, ...]) -> Any:
        return seq[int(self.rng.integers(0, len(seq)))]

    def _other_items(self, team: list[dict[str, Any]], slot_idx: int) -> set[str]:
        return {norm(team[j].get("item")) for j in range(len(team)) if j != slot_idx and team[j].get("item")}

    def _other_bases(self, team: list[dict[str, Any]], slot_idx: int) -> set[str]:
        return {self.tables.base_of[norm(team[j]["species"])] for j in range(len(team)) if j != slot_idx}

    def op_move_swap(self, team: list[dict[str, Any]], slot_idx: int | None = None) -> str | None:
        """Pick 1 Pokémon and 1 move slot; sample uniformly from other legal moves in its learnset."""
        i = int(self.rng.integers(0, len(team))) if slot_idx is None else slot_idx
        slot = team[i]
        sp = norm(slot["species"])
        moves = slot.get("moves") or []
        if not moves:
            return "noop:no-moves"
        have = {norm(m) for m in moves}
        dom = [m for m in self.tables.moves_of[sp] if m not in have]
        if not dom:
            return "noop:empty-move-domain"
        j = int(self.rng.integers(0, len(moves)))
        slot["moves"][j] = self.tables.display_move(self._choice(dom))
        return None

    def op_ability_swap(self, team: list[dict[str, Any]], slot_idx: int | None = None) -> str | None:
        """Pick 1 Pokémon; sample uniformly from other legal abilities compatible with its species & item."""
        i = int(self.rng.integers(0, len(team))) if slot_idx is None else slot_idx
        slot = team[i]
        sp = norm(slot["species"])
        cur_ab = norm(slot["ability"])
        cur_it = norm(slot.get("item"))
        dom = [ab for ab in self.tables.legal_abilities_for(sp, cur_it) if ab != cur_ab]
        if not dom:
            return "noop:single-ability"
        slot["ability"] = self.tables.display_ability(self._choice(dom))
        return None

    def op_item_swap(self, team: list[dict[str, Any]], slot_idx: int | None = None) -> str | None:
        """Pick 1 Pokémon; sample uniformly from other legal items obeying Item Clause & Mega Stone rules."""
        i = int(self.rng.integers(0, len(team))) if slot_idx is None else slot_idx
        slot = team[i]
        sp = norm(slot["species"])
        cur_it = norm(slot.get("item"))
        dom = [it for it in self.tables.legal_items_for(sp, self._other_items(team, i)) if it != cur_it]
        if not dom:
            return "noop:empty-item-domain"
        new_it = self._choice(dom)
        slot["item"] = self.tables.display_item(new_it)
        if not self.tables.is_ability_legal(sp, norm(slot["ability"]), new_it):
            compat = self.tables.legal_abilities_for(sp, new_it)
            slot["ability"] = self.tables.display_ability(self._choice(compat))
        return None

    def op_alignment_swap(self, team: list[dict[str, Any]], slot_idx: int | None = None) -> str | None:
        """Pick 1 Pokémon; sample uniformly from the other 20 distinct Stat Alignments."""
        i = int(self.rng.integers(0, len(team))) if slot_idx is None else slot_idx
        slot = team[i]
        cur = canonical_alignment(slot.get("nature"))
        dom = [al for al in CANONICAL_ALIGNMENTS if al != cur]
        slot["nature"] = self._choice(dom)
        return None

    def op_spread_edit(self, team: list[dict[str, Any]], slot_idx: int | None = None) -> str | None:
        """Pick 1 Pokémon; draw an exact uniform legal Champions Stat Point spread via Sobol/LHS."""
        i = int(self.rng.integers(0, len(team))) if slot_idx is None else slot_idx
        slot = team[i]
        cur = {st: int((slot.get("evs") or {}).get(st, 0)) for st in STATS}
        slot["evs"] = self.sp_sampler.sample(slot=i, exclude=cur)
        return None

    def op_whole_pokemon_swap(self, team: list[dict[str, Any]], slot_idx: int | None = None) -> str | None:
        """Replace 1 slot with a fresh corpus-free uniform legal Pokémon obeying Species & Item Clause."""
        i = int(self.rng.integers(0, len(team))) if slot_idx is None else slot_idx
        used_bases = self._other_bases(team, i)
        cur_sp = norm(team[i]["species"])
        dom_sp = [sp for sp in self.tables.swap_species if self.tables.base_of[sp] not in used_bases and sp != cur_sp]
        if not dom_sp:
            return "noop:empty-species-domain"
        sp = self._choice(dom_sp)
        legal_items = self.tables.legal_items_for(sp, self._other_items(team, i))
        if not legal_items:
            return "noop:empty-item-domain"
        it = self._choice(legal_items)
        ab = self._choice(self.tables.legal_abilities_for(sp, it))
        learnset = self.tables.moves_of[sp]
        n_moves = min(4, len(learnset))
        chosen_idx = self.rng.choice(len(learnset), size=n_moves, replace=False)
        moves = [self.tables.display_move(learnset[int(idx)]) for idx in chosen_idx]
        team[i] = {
            "species": self.tables.display_species(sp),
            "item": self.tables.display_item(it),
            "ability": self.tables.display_ability(ab),
            "nature": self._choice(CANONICAL_ALIGNMENTS),
            "moves": moves,
            "evs": self.sp_sampler.sample(slot=i),
        }
        return None

    def random_team(self) -> list[dict[str, Any]]:
        """A fresh corpus-free random team: each of the 6 slots is drawn exactly like the whole-Pokémon
        swap (uniform legal species under Species Clause, item under Item Clause and Mega Stone rules,
        ability, min(4, learnset) moves, alignment and uniform Stat Points)."""
        team: list[dict[str, Any]] = []
        for i in range(N_SLOTS):
            team.append({"species": "", "item": None, "ability": None, "nature": None, "moves": [], "evs": {}})
            status = self.op_whole_pokemon_swap(team, slot_idx=i)
            if status is not None:
                raise RuntimeError(f"random team slot {i}: {status}")
        return team

    def apply_atomic(self, team: list[dict[str, Any]], operator_name: str, slot_idx: int | None = None) -> str | None:
        dispatch = {
            "move_swap": self.op_move_swap,
            "ability_swap": self.op_ability_swap,
            "item_swap": self.op_item_swap,
            "alignment_swap": self.op_alignment_swap,
            "spread_edit": self.op_spread_edit,
            "whole_pokemon_swap": self.op_whole_pokemon_swap,
        }
        return dispatch[operator_name](team, slot_idx=slot_idx)

    def mutate_atomic_k(
        self,
        parent: list[dict[str, Any]],
        k: int,
        *,
        operator_weights: tuple[float, ...] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Apply `k` atomic uniform legal edits to a deep copy of `parent`."""
        child = copy.deepcopy(parent)
        probs = None
        if operator_weights is not None:
            arr = np.asarray(operator_weights, dtype=np.float64)
            probs = arr / arr.sum()
        ops_applied: list[str] = []
        noop_steps = 0
        target = max(1, int(k))
        tries = 0
        while len(ops_applied) < target and tries < 8 * target:
            tries += 1
            op_idx = int(self.rng.choice(len(ATOMIC_OPERATORS), p=probs))
            op_name = ATOMIC_OPERATORS[op_idx]
            if self.apply_atomic(child, op_name) is not None:
                noop_steps += 1  # empty legal domain (e.g. Ditto's one move): redraw the operator
                continue
            ops_applied.append(op_name)
        d_edit = team_edit_distance(parent, child)
        return child, {
            "requested_k": int(k),
            "ops_applied": ops_applied,
            "noop_steps": noop_steps,
            "d_edit": d_edit,
        }

    def mutate_per_field_mask(
        self,
        parent: list[dict[str, Any]],
        mask_prob: float,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Independently mask each editable field with probability `mask_prob` and refill uniformly."""
        child = copy.deepcopy(parent)
        masked_count = 0
        for i in range(len(child)):
            if self.rng.random() < mask_prob:
                masked_count += 1
                self.op_whole_pokemon_swap(child, slot_idx=i)
                continue
            masked_count += self._mask_slot_non_species(child, i, mask_prob)
        d_edit = team_edit_distance(parent, child)
        return child, {
            "requested_mask_prob": float(mask_prob),
            "masked_fields": masked_count,
            "d_edit": d_edit,
        }

    def _mask_slot_non_species(self, team: list[dict[str, Any]], slot_idx: int, mask_prob: float) -> int:
        count = 0
        for op in (self.op_item_swap, self.op_ability_swap, self.op_alignment_swap, self.op_spread_edit):
            if self.rng.random() < mask_prob:
                count += 1
                op(team, slot_idx=slot_idx)
        n_moves = len(team[slot_idx].get("moves") or [])
        for mv_idx in range(n_moves):
            if self.rng.random() < mask_prob:
                count += 1
                self._swap_specific_move(team, slot_idx, mv_idx)
        return count

    def _swap_specific_move(self, team: list[dict[str, Any]], slot_idx: int, mv_idx: int) -> None:
        slot = team[slot_idx]
        sp = norm(slot["species"])
        have = {norm(m) for m in slot["moves"]}
        dom = [m for m in self.tables.moves_of[sp] if m not in have]
        if dom:
            slot["moves"][mv_idx] = self.tables.display_move(self._choice(dom))


# ---------------------------------------------------------------- Mutation Schedules (#645)
class ScheduleSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    code_id: str
    reader_name: str
    description: str


SCHEDULE_SPECS: dict[str, ScheduleSpec] = {
    "nosurr_sched_fixed1": ScheduleSpec(
        code_id="nosurr_sched_fixed1",
        reader_name="Fixed single atomic edit",
        description="Exactly k = 1 atomic uniform legal operator per child (4/6 micro, 1/6 Stat Points, 1/6 whole Pokémon).",
    ),
    "nosurr_sched_geom05": ScheduleSpec(
        code_id="nosurr_sched_geom05",
        reader_name="Geometric-k atomic edits (DSA-ME faithful)",
        description="Draw k ~ Geom(p = 0.5) (mean 2.0 atomic edits), matching Zhang et al. (GECCO 2022) / Fontaine et al. (GECCO 2019).",
    ),
    "nosurr_sched_frac": ScheduleSpec(
        code_id="nosurr_sched_frac",
        reader_name="Fixed per-field masking fraction",
        description="Independently mask each editable field with probability p and refill uniformly from its conditional legal domain.",
    ),
    "nosurr_sched_anneal": ScheduleSpec(
        code_id="nosurr_sched_anneal",
        reader_name="Annealed coarse-to-fine schedule",
        description="Decay expected edit size across rounds 1 -> 10 (geometric mean or masking fraction).",
    ),
    "nosurr_sched_adapt": ScheduleSpec(
        code_id="nosurr_sched_adapt",
        reader_name="Global archive-adaptive schedule",
        description="Adjust global expected step size dynamically from recent round archive improvement rate.",
    ),
    "nosurr_sched_cell_age": ScheduleSpec(
        code_id="nosurr_sched_cell_age",
        reader_name="Per-cell stagnation / elite-age schedule",
        description="Track per-cell failed offspring since last cell update; escalate step size only for stagnant cells.",
    ),
    "nosurr_sched_macro_micro": ScheduleSpec(
        code_id="nosurr_sched_macro_micro",
        reader_name="Macro-to-micro operator-weighting schedule",
        description="Shift operator probabilities across rounds 1 -> 10 from macro (50% whole Pokémon) to micro (5% whole Pokémon).",
    ),
}


class ScheduleState(BaseModel):
    """Mutable feedback state maintained across MAP-Elites rounds for adaptive/cell-age schedules."""

    model_config = ConfigDict(extra='forbid')

    total_rounds: int = 10
    round_idx: int = 0
    adapt_mean_k: float = 2.0
    cell_failures: dict[tuple[int, int], int] = Field(default_factory=dict)

    def start_round(self, round_idx: int) -> None:
        self.round_idx = int(round_idx)

    def record_round_outcome(
        self,
        improved_count: int,
        evaluated_count: int,
        *,
        target_rate: float = 0.15,
        step_factor: float = 1.35,
        min_k: float = 1.0,
        max_k: float = 4.0,
    ) -> None:
        """Update global archive-adaptive step size after a round completes."""
        rate = float(improved_count) / float(max(1, evaluated_count))
        if rate >= target_rate:
            self.adapt_mean_k = max(min_k, self.adapt_mean_k / step_factor)
        else:
            self.adapt_mean_k = min(max_k, self.adapt_mean_k * step_factor)

    def record_parent_result(self, parent_cell: tuple[int, int], child_improved: bool) -> None:
        """Count a failed offspring against its parent cell. Only `reset_cell` (the cell's own
        incumbent improving) clears the count; a child that improves another cell is not a failure."""
        if not child_improved:
            self.cell_failures[parent_cell] = self.cell_failures.get(parent_cell, 0) + 1

    def reset_cell(self, cell: tuple[int, int]) -> None:
        self.cell_failures[cell] = 0


def _draw_geometric_k(rng: np.random.Generator, mean_k: float, max_k: int = 12) -> int:
    """Draw k >= 1 from Geometric(p = 1 / mean_k) capped at `max_k`."""
    if mean_k <= 1.0:
        return 1
    p = min(1.0, max(1e-6, 1.0 / float(mean_k)))
    return int(min(max_k, rng.geometric(p)))


def _round_progress(round_idx: int, total_rounds: int) -> float:
    if total_rounds <= 1:
        return 1.0
    return float(max(0, min(round_idx, total_rounds - 1))) / float(total_rounds - 1)


def _macro_micro_weights(
    progress: float,
    start_whole: float = 0.50,
    end_whole: float = 0.05,
    spread_weight: float = 0.20,
) -> tuple[float, ...]:
    whole = start_whole + progress * (end_whole - start_whole)
    micro_total = max(0.0, 1.0 - whole - spread_weight)
    micro_each = micro_total / 4.0
    return (micro_each, micro_each, micro_each, micro_each, spread_weight, whole)


def _cell_age_k(failures: int, step_threshold: int = 2, max_k: int = 4) -> int:
    return int(min(max_k, 1 + (max(0, failures) // max(1, step_threshold))))


def apply_schedule_mutation(
    mutator: CorpusFreeUniformMutator,
    parent: list[dict[str, Any]],
    schedule_id: str,
    state: ScheduleState,
    *,
    parent_cell: tuple[int, int] | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply one candidate mutation schedule to `parent` and return `(child, diagnostics)`."""
    cfg = params or {}
    if schedule_id == "nosurr_sched_fixed1":
        return mutator.mutate_atomic_k(parent, 1)
    if schedule_id == "nosurr_sched_geom05":
        k = _draw_geometric_k(mutator.rng, float(cfg.get("mean_k", 2.0)))
        return mutator.mutate_atomic_k(parent, k)
    if schedule_id == "nosurr_sched_frac":
        return mutator.mutate_per_field_mask(parent, float(cfg.get("mask_prob", 0.15)))
    if schedule_id == "nosurr_sched_anneal":
        return _apply_anneal(mutator, parent, state, cfg)
    if schedule_id == "nosurr_sched_adapt":
        k = _draw_geometric_k(mutator.rng, state.adapt_mean_k)
        return mutator.mutate_atomic_k(parent, k)
    if schedule_id == "nosurr_sched_cell_age":
        return _apply_cell_age(mutator, parent, state, parent_cell, cfg)
    if schedule_id == "nosurr_sched_macro_micro":
        return _apply_macro_micro(mutator, parent, state, cfg)
    raise ValueError(f"Unknown schedule_id: {schedule_id!r}")


def _apply_anneal(
    mutator: CorpusFreeUniformMutator,
    parent: list[dict[str, Any]],
    state: ScheduleState,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prog = _round_progress(state.round_idx, state.total_rounds)
    mode = str(cfg.get("mode", "geom"))
    if mode == "frac":
        p_start = float(cfg.get("start_prob", 0.30))
        p_end = float(cfg.get("end_prob", 0.05))
        p = p_start + prog * (p_end - p_start)
        return mutator.mutate_per_field_mask(parent, p)
    k_start = float(cfg.get("start_mean_k", 4.0))
    k_end = float(cfg.get("end_mean_k", 1.0))
    mean_k = k_start + prog * (k_end - k_start)
    k = _draw_geometric_k(mutator.rng, mean_k)
    return mutator.mutate_atomic_k(parent, k)


def _apply_cell_age(
    mutator: CorpusFreeUniformMutator,
    parent: list[dict[str, Any]],
    state: ScheduleState,
    parent_cell: tuple[int, int] | None,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fails = state.cell_failures.get(parent_cell, 0) if parent_cell is not None else 0
    step_threshold = int(cfg.get("step_threshold", 2))
    max_k = int(cfg.get("max_k", 4))
    mode = str(cfg.get("mode", "deterministic"))
    level = _cell_age_k(fails, step_threshold=step_threshold, max_k=max_k)
    k = _draw_geometric_k(mutator.rng, float(level)) if mode == "geom" else level
    child, diag = mutator.mutate_atomic_k(parent, k)
    diag["parent_cell_failures"] = fails
    return child, diag


def _apply_macro_micro(
    mutator: CorpusFreeUniformMutator,
    parent: list[dict[str, Any]],
    state: ScheduleState,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prog = _round_progress(state.round_idx, state.total_rounds)
    weights = _macro_micro_weights(
        prog,
        start_whole=float(cfg.get("start_whole", 0.50)),
        end_whole=float(cfg.get("end_whole", 0.05)),
        spread_weight=float(cfg.get("spread_weight", 0.20)),
    )
    step_mode = str(cfg.get("step_mode", "fixed1"))
    k = _draw_geometric_k(mutator.rng, float(cfg.get("mean_k", 2.0))) if step_mode == "geom" else 1
    return mutator.mutate_atomic_k(parent, k, operator_weights=weights)
