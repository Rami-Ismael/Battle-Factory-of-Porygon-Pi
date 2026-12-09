"""Functional held-item mismatch audit for Pokémon Champions VGC 2026 Regulation M-B (issue #489).

Classifies functionally dead/mismatched held items on individual Pokémon slots and aggregates
mismatch rates across team collections (Showdown pastes, slot dicts, or 84-field token arrays):

  - Primary category 1 (`type_boost_dead`): one of the 18 type-boosting items (1.2x power on
    matching-type damaging moves, e.g. Black Glasses, Mystic Water) held by a Pokémon with zero
    damaging moves of that type (accounting for `-ate` abilities like Pixilate).
  - Primary category 2 (`resist_berry_dead`): one of the 17 supereffective type-resist berries
    (e.g. Chople Berry, Shuca Berry) held by a Pokémon not weak to that type (or immune via
    ability such as Levitate), plus Chilan Berry on a Ghost-type Pokémon.
  - Extended category (`extended_dead_reason`): Muscle Band with 0 Physical moves, Wise Glasses
    with 0 Special moves, Light Ball on a non-Pikachu, Light Clay without a screen move, weather
    rocks without the corresponding weather move/ability, or Big Root without a draining move.
"""
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

TYPECHART = {
    "Normal": {"Rock": 0.5, "Ghost": 0.0, "Steel": 0.5},
    "Fire": {"Fire": 0.5, "Water": 0.5, "Grass": 2.0, "Ice": 2.0, "Bug": 2.0, "Rock": 0.5, "Dragon": 0.5, "Steel": 2.0},
    "Water": {"Fire": 2.0, "Water": 0.5, "Grass": 0.5, "Ground": 2.0, "Rock": 2.0, "Dragon": 0.5},
    "Electric": {"Water": 2.0, "Electric": 0.5, "Grass": 0.5, "Ground": 0.0, "Flying": 2.0, "Dragon": 0.5},
    "Grass": {
        "Fire": 0.5, "Water": 2.0, "Grass": 0.5, "Poison": 0.5, "Ground": 2.0,
        "Flying": 0.5, "Bug": 0.5, "Rock": 2.0, "Dragon": 0.5, "Steel": 0.5,
    },
    "Ice": {"Fire": 0.5, "Water": 0.5, "Grass": 2.0, "Ice": 0.5, "Ground": 2.0, "Flying": 2.0, "Dragon": 2.0, "Steel": 0.5},
    "Fighting": {
        "Normal": 2.0, "Ice": 2.0, "Poison": 0.5, "Flying": 0.5, "Psychic": 0.5,
        "Bug": 0.5, "Rock": 2.0, "Ghost": 0.0, "Dark": 2.0, "Steel": 2.0, "Fairy": 0.5,
    },
    "Poison": {"Grass": 2.0, "Poison": 0.5, "Ground": 0.5, "Rock": 0.5, "Ghost": 0.5, "Steel": 0.0, "Fairy": 2.0},
    "Ground": {"Fire": 2.0, "Electric": 2.0, "Grass": 0.5, "Poison": 2.0, "Flying": 0.0, "Bug": 0.5, "Rock": 2.0, "Steel": 2.0},
    "Flying": {"Electric": 0.5, "Grass": 2.0, "Fighting": 2.0, "Bug": 2.0, "Rock": 0.5, "Steel": 0.5},
    "Psychic": {"Fighting": 2.0, "Poison": 2.0, "Psychic": 0.5, "Dark": 0.0, "Steel": 0.5},
    "Bug": {
        "Fire": 0.5, "Grass": 2.0, "Fighting": 0.5, "Poison": 0.5, "Flying": 0.5,
        "Psychic": 2.0, "Ghost": 0.5, "Dark": 2.0, "Steel": 0.5, "Fairy": 0.5,
    },
    "Rock": {"Fire": 2.0, "Ice": 2.0, "Fighting": 0.5, "Ground": 0.5, "Flying": 2.0, "Bug": 2.0, "Steel": 0.5},
    "Ghost": {"Normal": 0.0, "Psychic": 2.0, "Ghost": 2.0, "Dark": 0.5},
    "Dragon": {"Dragon": 2.0, "Steel": 0.5, "Fairy": 0.0},
    "Dark": {"Fighting": 0.5, "Psychic": 2.0, "Ghost": 2.0, "Dark": 0.5, "Fairy": 0.5},
    "Steel": {"Fire": 0.5, "Water": 0.5, "Electric": 0.5, "Ice": 2.0, "Rock": 2.0, "Steel": 0.5, "Fairy": 2.0},
    "Fairy": {"Fire": 0.5, "Fighting": 2.0, "Poison": 0.5, "Dragon": 2.0, "Dark": 2.0, "Steel": 0.5},
}
TYPES = tuple(TYPECHART)
TYPE_BIT = {t: 1 << i for i, t in enumerate(TYPES)}

TYPE_BOOST_ITEMS = {
    "blackbelt": "Fighting",
    "blackglasses": "Dark",
    "charcoal": "Fire",
    "dragonfang": "Dragon",
    "fairyfeather": "Fairy",
    "hardstone": "Rock",
    "magnet": "Electric",
    "metalcoat": "Steel",
    "miracleseed": "Grass",
    "mysticwater": "Water",
    "nevermeltice": "Ice",
    "poisonbarb": "Poison",
    "sharpbeak": "Flying",
    "silkscarf": "Normal",
    "silverpowder": "Bug",
    "softsand": "Ground",
    "spelltag": "Ghost",
    "twistedspoon": "Psychic",
}

SE_RESIST_BERRIES = {
    "babiriberry": "Steel",
    "chartiberry": "Rock",
    "chopleberry": "Fighting",
    "cobaberry": "Flying",
    "colburberry": "Dark",
    "habanberry": "Dragon",
    "kasibberry": "Ghost",
    "kebiaberry": "Poison",
    "occaberry": "Fire",
    "passhoberry": "Water",
    "payapaberry": "Psychic",
    "rindoberry": "Grass",
    "roseliberry": "Fairy",
    "shucaberry": "Ground",
    "tangaberry": "Bug",
    "wacanberry": "Electric",
    "yacheberry": "Ice",
}

ABILITY_IMMUNITIES = {
    "levitate": "Ground",
    "eartheater": "Ground",
    "flashfire": "Fire",
    "wellbakedbody": "Fire",
    "waterabsorb": "Water",
    "stormdrain": "Water",
    "dryskin": "Water",
    "voltabsorb": "Electric",
    "lightningrod": "Electric",
    "motordrive": "Electric",
    "sapsipper": "Grass",
}

ATE_ABILITIES = {
    "pixilate": "Fairy",
    "aerilate": "Flying",
    "refrigerate": "Ice",
    "galvanize": "Electric",
    "normalize": "Normal",
}

SCREEN_MOVES = frozenset({"reflect", "lightscreen", "auroraveil"})
WEATHER_ROCKS = {
    "damprock": ("raindance", "drizzle"),
    "heatrock": ("sunnyday", "drought"),
    "icyrock": ("snowscape", "hail", "snowwarning"),
    "smoothrock": ("sandstorm", "sandstream"),
}
DRAIN_MOVES = frozenset(
    {
        "absorb", "megadrain", "gigadrain", "drainpunch", "drainingkiss", "hornleech",
        "leechlife", "paraboliccharge", "oblivionwing", "matchagotcha", "bitterblade",
        "leechseed", "ingrain", "aquaring", "strengthsap", "dreameater",
    }
)
FOCUS_ITEMS = ("blackglasses", "mysticwater", "chopleberry", "lifeorb", "focussash", "sitrusberry")


def norm(text):
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def _load_dex():
    dex = json.loads((DATA_DIR / "pokedex.json").read_text())
    by_id = {norm(k): v for k, v in dex.items()}
    by_id.update({norm(v["name"]): v for v in dex.values() if "name" in v})
    return by_id


def _load_moves():
    raw = json.loads((DATA_DIR / "moves.json").read_text())
    by_id = {norm(k): v for k, v in raw.items()}
    by_id.update({norm(v["name"]): v for v in raw.values() if "name" in v})
    return by_id


def _load_mega_stones():
    raw = json.loads((DATA_DIR / "items.json").read_text())
    items = {}
    if all(k.isdigit() for k in raw):
        for g in sorted(raw, key=int):
            items.update(raw[g])
    else:
        items = raw
    stones = set()
    for k, v in items.items():
        if v.get("megaStone") or "mega evolve" in (v.get("shortDesc") or v.get("desc") or "").lower():
            stones.add(norm(k))
            if v.get("name"):
                stones.add(norm(v["name"]))
    return frozenset(stones)


_DEX = _load_dex()
_MOVES = _load_moves()
MEGA_STONES = _load_mega_stones()


def is_mega_stone(item):
    return norm(item) in MEGA_STONES


def species_types(species):
    entry = _DEX.get(norm(species))
    return tuple(entry["types"]) if entry and entry.get("types") else ()


def type_multiplier(atk_type, def_types, ability=""):
    immune = ABILITY_IMMUNITIES.get(norm(ability))
    if immune == atk_type:
        return 0.0
    mult = 1.0
    row = TYPECHART.get(atk_type, {})
    for dt in def_types:
        mult *= row.get(dt, 1.0)
    return mult


def effective_weaknesses(species, ability=""):
    ts = species_types(species)
    if not ts:
        return set()
    return {t for t in TYPES if type_multiplier(t, ts, ability) > 1.0}


def effective_attack_types(moves, ability=""):
    ate = ATE_ABILITIES.get(norm(ability))
    out = set()
    for mv_name in moves:
        mv = _MOVES.get(norm(mv_name))
        if not mv or mv.get("category") not in ("Physical", "Special"):
            continue
        mtype = mv.get("type")
        if ate and (ate == "Normal" or mtype == "Normal"):
            mtype = ate
        if mtype:
            out.add(mtype)
    return out


def _attack_categories(moves):
    cats = set()
    for mv_name in moves:
        mv = _MOVES.get(norm(mv_name))
        if mv and mv.get("category") in ("Physical", "Special"):
            cats.add(mv["category"])
    return cats


def _extended_dead_reason(item_id, species_id, ability_id, move_ids, cats):
    if item_id == "muscleband" and "Physical" not in cats:
        return "muscle_band_no_physical"
    if item_id == "wiseglasses" and "Special" not in cats:
        return "wise_glasses_no_special"
    if item_id == "lightball" and not species_id.startswith("pikachu"):
        return "light_ball_non_pikachu"
    if item_id == "lightclay" and not (move_ids & SCREEN_MOVES):
        return "light_clay_no_screen"
    if item_id in WEATHER_ROCKS and not ((move_ids | {ability_id}) & set(WEATHER_ROCKS[item_id])):
        return "weather_rock_no_weather"
    if item_id == "bigroot" and not (move_ids & DRAIN_MOVES):
        return "big_root_no_drain"
    return None


def classify_slot_item(slot):
    """Classify whether a single Pokémon slot holds a functionally dead/mismatched item."""
    sp = slot.get("species", "")
    ab = slot.get("ability", "")
    it = slot.get("item", "")
    mvs = slot.get("moves", ())
    item_id = norm(it)
    species_id = norm(sp)
    ability_id = norm(ab)
    move_ids = {norm(m) for m in mvs if m}

    mega = item_id in MEGA_STONES
    empty = item_id == ""
    tb_dead = False
    rb_dead = False

    boost_type = TYPE_BOOST_ITEMS.get(item_id)
    if boost_type is not None:
        tb_dead = boost_type not in effective_attack_types(mvs, ab)

    se_type = SE_RESIST_BERRIES.get(item_id)
    if se_type is not None:
        ts = species_types(sp)
        rb_dead = bool(ts) and type_multiplier(se_type, ts, ab) <= 1.0
    elif item_id == "chilanberry":
        ts = species_types(sp)
        rb_dead = bool(ts) and type_multiplier("Normal", ts, ab) == 0.0

    primary = tb_dead or rb_dead
    ext = _extended_dead_reason(item_id, species_id, ability_id, move_ids, _attack_categories(mvs))
    reason = "type_boost_no_move" if tb_dead else ("resist_berry_no_weakness" if rb_dead else None)
    return dict(
        species_id=species_id,
        item_id=item_id,
        is_mega_stone=mega,
        is_empty_item=empty,
        type_boost_dead=tb_dead,
        resist_berry_dead=rb_dead,
        primary_dead=primary,
        extended_dead_reason=ext,
        reason=reason,
    )


def parse_paste_slots(paste):
    """Parse a Showdown team paste into a list of slot dicts (no /tmp dependency)."""
    slots = []
    for block in paste.strip().split("\n\n"):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        header = lines[0]
        sp_part, item = header.split(" @ ", 1) if " @ " in header else (header, "")
        sp = sp_part.strip()
        if sp.endswith((" (M)", " (F)")):
            sp = sp[:-4].strip()
        if "(" in sp and sp.endswith(")"):
            sp = sp[sp.rfind("(") + 1 : -1].strip()
        ability, nature, moves = "", "Serious", []
        for ln in lines[1:]:
            if ln.startswith("Ability:"):
                ability = ln[8:].strip()
            elif ln.endswith(" Nature"):
                nature = ln[:-7].strip()
            elif ln.startswith("- "):
                moves.append(ln[2:].strip())
        slots.append(dict(species=sp, item=item.strip(), ability=ability, nature=nature, moves=moves))
    return slots


def _finalize_summary(n_teams, n_slots, n_non_mega, primary_dead, tb_dead, rb_dead, ext_dead, teams_dead,
                      item_counts, dead_by_item, dead_by_pair, slot_stats, top_pairs=25):
    def rate(num, den):
        return float(num / den) if den else 0.0

    return dict(
        n_teams=int(n_teams),
        n_slots=int(n_slots),
        n_non_mega_slots=int(n_non_mega),
        primary_dead_slots=int(primary_dead),
        primary_dead_slot_rate=rate(primary_dead, n_slots),
        primary_dead_non_mega_rate=rate(primary_dead, n_non_mega),
        teams_with_primary_dead=int(teams_dead),
        teams_with_primary_dead_rate=rate(teams_dead, n_teams),
        type_boost_dead_slots=int(tb_dead),
        type_boost_dead_rate=rate(tb_dead, n_slots),
        resist_berry_dead_slots=int(rb_dead),
        resist_berry_dead_rate=rate(rb_dead, n_slots),
        extended_dead_slots=int(ext_dead),
        extended_dead_rate=rate(ext_dead, n_slots),
        focus_item_counts={it: int(item_counts.get(it, 0)) for it in FOCUS_ITEMS},
        focus_item_dead_counts={it: int(dead_by_item.get(it, 0)) for it in FOCUS_ITEMS},
        dead_by_item=dict(dead_by_item.most_common(20)),
        dead_by_pair=[[pair, int(cnt)] for pair, cnt in dead_by_pair.most_common(top_pairs)],
        by_slot_pos=[
            dict(
                slot=i + 1,
                n_slots=int(s["n"]),
                n_non_mega=int(s["non_mega"]),
                primary_dead_slots=int(s["dead"]),
                primary_dead_slot_rate=rate(s["dead"], s["n"]),
                primary_dead_non_mega_rate=rate(s["dead"], s["non_mega"]),
                type_boost_dead_slots=int(s["tb"]),
                resist_berry_dead_slots=int(s["rb"]),
            )
            for i, s in enumerate(slot_stats)
        ],
    )


def audit_teams(teams, *, top_pairs=25):
    """Aggregate dead/mismatched item metrics across a sequence of 6-slot teams."""
    n_teams = len(teams)
    n_slots = n_non_mega = primary_dead = tb_dead = rb_dead = ext_dead = teams_dead = 0
    item_counts, dead_by_item, dead_by_pair = Counter(), Counter(), Counter()
    slot_stats = [dict(n=0, non_mega=0, dead=0, tb=0, rb=0) for _ in range(6)]

    for team in teams:
        team_has_dead = False
        for pos, slot in enumerate(team):
            res = classify_slot_item(slot)
            n_slots += 1
            if not res["is_mega_stone"]:
                n_non_mega += 1
            item_counts[res["item_id"]] += 1
            if pos < 6:
                slot_stats[pos]["n"] += 1
                slot_stats[pos]["non_mega"] += int(not res["is_mega_stone"])
            if res["primary_dead"]:
                team_has_dead = True
                primary_dead += 1
                tb_dead += int(res["type_boost_dead"])
                rb_dead += int(res["resist_berry_dead"])
                dead_by_item[res["item_id"]] += 1
                dead_by_pair[f"{res['species_id']} @ {res['item_id']}"] += 1
                if pos < 6:
                    slot_stats[pos]["dead"] += 1
                    slot_stats[pos]["tb"] += int(res["type_boost_dead"])
                    slot_stats[pos]["rb"] += int(res["resist_berry_dead"])
            if res["extended_dead_reason"] is not None:
                ext_dead += 1
        if team_has_dead:
            teams_dead += 1

    return _finalize_summary(
        n_teams, n_slots, n_non_mega, primary_dead, tb_dead, rb_dead, ext_dead, teams_dead,
        item_counts, dead_by_item, dead_by_pair, slot_stats, top_pairs=top_pairs,
    )


def audit_pastes(pastes, *, top_pairs=25):
    return audit_teams([parse_paste_slots(p) for p in pastes], top_pairs=top_pairs)


_WEATHER_BIT = {"damprock": 1, "heatrock": 2, "icyrock": 4, "smoothrock": 8}
_EXT_ITEM_KIND = {
    "muscleband": 1, "wiseglasses": 2, "lightball": 3, "lightclay": 4,
    "damprock": 5, "heatrock": 6, "icyrock": 7, "smoothrock": 8, "bigroot": 9,
}


def _species_luts(sp_vals):
    sp_weak = np.zeros(len(sp_vals), dtype=np.int32)
    sp_has_types = np.zeros(len(sp_vals), dtype=bool)
    sp_normal_immune = np.zeros(len(sp_vals), dtype=bool)
    sp_is_pikachu = np.zeros(len(sp_vals), dtype=bool)
    for i, sp in enumerate(sp_vals):
        ts = species_types(sp)
        if ts:
            sp_has_types[i] = True
            sp_normal_immune[i] = type_multiplier("Normal", ts) == 0.0
            sp_weak[i] = sum(TYPE_BIT[t] for t in TYPES if type_multiplier(t, ts) > 1.0)
        sp_is_pikachu[i] = norm(sp).startswith("pikachu")
    return dict(
        sp_vals=[norm(s) for s in sp_vals],
        sp_weak=sp_weak,
        sp_has_types=sp_has_types,
        sp_normal_immune=sp_normal_immune,
        sp_is_pikachu=sp_is_pikachu,
    )


def _ability_luts(ab_vals):
    ab_immune = np.zeros(len(ab_vals), dtype=np.int32)
    ab_ate_bit = np.zeros(len(ab_vals), dtype=np.int32)
    ab_is_normalize = np.zeros(len(ab_vals), dtype=bool)
    ab_weather = np.zeros(len(ab_vals), dtype=np.int32)
    for i, ab in enumerate(ab_vals):
        aid = norm(ab)
        if aid in ABILITY_IMMUNITIES:
            ab_immune[i] = TYPE_BIT[ABILITY_IMMUNITIES[aid]]
        if aid in ATE_ABILITIES:
            ab_ate_bit[i] = TYPE_BIT[ATE_ABILITIES[aid]]
            ab_is_normalize[i] = aid == "normalize"
        ab_weather[i] = sum(bit for rock, bit in _WEATHER_BIT.items() if aid in WEATHER_ROCKS[rock])
    return dict(ab_immune=ab_immune, ab_ate_bit=ab_ate_bit, ab_is_normalize=ab_is_normalize, ab_weather=ab_weather)


def _move_luts(mv_vals):
    mv_type_bit = np.zeros(len(mv_vals), dtype=np.int32)
    mv_is_normal_atk = np.zeros(len(mv_vals), dtype=bool)
    mv_is_any_atk = np.zeros(len(mv_vals), dtype=bool)
    mv_cat_bits = np.zeros(len(mv_vals), dtype=np.int32)
    mv_flags = np.zeros(len(mv_vals), dtype=np.int32)
    mv_weather = np.zeros(len(mv_vals), dtype=np.int32)
    for i, mv_name in enumerate(mv_vals):
        mid = norm(mv_name)
        mv = _MOVES.get(mid)
        if mv and mv.get("category") in ("Physical", "Special"):
            mtype = mv.get("type")
            mv_type_bit[i] = TYPE_BIT.get(mtype, 0)
            mv_is_normal_atk[i] = mtype == "Normal"
            mv_is_any_atk[i] = True
            mv_cat_bits[i] = 1 if mv["category"] == "Physical" else 2
        mv_flags[i] = int(mid in SCREEN_MOVES) | (2 * int(mid in DRAIN_MOVES))
        mv_weather[i] = sum(bit for rock, bit in _WEATHER_BIT.items() if mid in WEATHER_ROCKS[rock])
    return dict(
        mv_type_bit=mv_type_bit,
        mv_is_normal_atk=mv_is_normal_atk,
        mv_is_any_atk=mv_is_any_atk,
        mv_cat_bits=mv_cat_bits,
        mv_flags=mv_flags,
        mv_weather=mv_weather,
    )


def _item_luts(it_vals):
    it_boost_bit = np.zeros(len(it_vals), dtype=np.int32)
    it_berry_bit = np.zeros(len(it_vals), dtype=np.int32)
    it_is_chilan = np.zeros(len(it_vals), dtype=bool)
    it_is_mega = np.zeros(len(it_vals), dtype=bool)
    it_ext_kind = np.zeros(len(it_vals), dtype=np.int32)
    for i, it in enumerate(it_vals):
        iid = norm(it)
        if iid in TYPE_BOOST_ITEMS:
            it_boost_bit[i] = TYPE_BIT[TYPE_BOOST_ITEMS[iid]]
        if iid in SE_RESIST_BERRIES:
            it_berry_bit[i] = TYPE_BIT[SE_RESIST_BERRIES[iid]]
        it_is_chilan[i] = iid == "chilanberry"
        it_is_mega[i] = iid in MEGA_STONES
        it_ext_kind[i] = _EXT_ITEM_KIND.get(iid, 0)
    return dict(
        it_vals=[norm(it) for it in it_vals],
        it_boost_bit=it_boost_bit,
        it_berry_bit=it_berry_bit,
        it_is_chilan=it_is_chilan,
        it_is_mega=it_is_mega,
        it_ext_kind=it_ext_kind,
    )


def _build_vocab_luts(vocab_values):
    """Precompute dense integer lookup tables over 1-based token IDs for fast vectorized 84-field audits."""
    out = {}
    out.update(_species_luts(["", *vocab_values["species"]]))
    out.update(_ability_luts(["", *vocab_values["ability"]]))
    out.update(_move_luts(["", *vocab_values["move"]]))
    out.update(_item_luts(["", *vocab_values["item"]]))
    return out


def classify_rows_84(rows84, vocab_values, *, luts=None):
    """Vectorized per-slot boolean masks [N, 6] for 84-field encoded team rows."""
    if luts is None:
        luts = _build_vocab_luts(vocab_values)
    X = np.asarray(rows84, dtype=np.int64)
    n = len(X)
    slots = X[:, :48].reshape(n, 6, 8)
    sp = slots[:, :, 0]
    ab = slots[:, :, 1]
    it = slots[:, :, 2]
    mvs = slots[:, :, 3:7]

    # Effective attack type bitmask per slot
    atk_bits = np.zeros((n, 6), dtype=np.int32)
    any_normal = np.zeros((n, 6), dtype=bool)
    any_atk = np.zeros((n, 6), dtype=bool)
    cat_bits = np.zeros((n, 6), dtype=np.int32)
    mv_flag_bits = np.zeros((n, 6), dtype=np.int32)
    weather_bits = luts["ab_weather"][ab].copy()

    for j in range(4):
        mj = mvs[:, :, j]
        atk_bits |= luts["mv_type_bit"][mj]
        any_normal |= luts["mv_is_normal_atk"][mj]
        any_atk |= luts["mv_is_any_atk"][mj]
        cat_bits |= luts["mv_cat_bits"][mj]
        mv_flag_bits |= luts["mv_flags"][mj]
        weather_bits |= luts["mv_weather"][mj]

    ate_bit = luts["ab_ate_bit"][ab]
    is_norm_ab = luts["ab_is_normalize"][ab]
    non_norm_ate = (ate_bit != 0) & (~is_norm_ab)
    # Remove Normal bit when a non-Normal -ate ability converts all Normal attacks
    atk_bits = np.where(non_norm_ate & any_normal, (atk_bits & ~TYPE_BIT["Normal"]) | ate_bit, atk_bits)
    atk_bits = np.where(is_norm_ab & any_atk, TYPE_BIT["Normal"], atk_bits)

    boost_bit = luts["it_boost_bit"][it]
    tb_dead = (boost_bit != 0) & ((atk_bits & boost_bit) == 0)

    eff_weak = luts["sp_weak"][sp] & ~luts["ab_immune"][ab]
    berry_bit = luts["it_berry_bit"][it]
    has_types = luts["sp_has_types"][sp]
    rb_dead = ((berry_bit != 0) & has_types & ((eff_weak & berry_bit) == 0)) | (
        luts["it_is_chilan"][it] & has_types & luts["sp_normal_immune"][sp]
    )

    ext_k = luts["it_ext_kind"][it]
    ext_dead = (
        ((ext_k == 1) & ((cat_bits & 1) == 0))
        | ((ext_k == 2) & ((cat_bits & 2) == 0))
        | ((ext_k == 3) & (~luts["sp_is_pikachu"][sp]))
        | ((ext_k == 4) & ((mv_flag_bits & 1) == 0))
        | ((ext_k == 5) & ((weather_bits & 1) == 0))
        | ((ext_k == 6) & ((weather_bits & 2) == 0))
        | ((ext_k == 7) & ((weather_bits & 4) == 0))
        | ((ext_k == 8) & ((weather_bits & 8) == 0))
        | ((ext_k == 9) & ((mv_flag_bits & 2) == 0))
    )

    return dict(
        sp=sp,
        it=it,
        is_mega=luts["it_is_mega"][it],
        tb_dead=tb_dead,
        rb_dead=rb_dead,
        primary_dead=tb_dead | rb_dead,
        ext_dead=ext_dead,
        luts=luts,
    )


def audit_rows_84(rows84, vocab_values, *, top_pairs=25, luts=None):
    """Fast vectorized dead-item audit over [N, 84] encoded team rows."""
    res = classify_rows_84(rows84, vocab_values, luts=luts)
    sp, it = res["sp"], res["it"]
    is_mega, tb_dead, rb_dead = res["is_mega"], res["tb_dead"], res["rb_dead"]
    primary_dead, ext_dead = res["primary_dead"], res["ext_dead"]
    sp_vals, it_vals = res["luts"]["sp_vals"], res["luts"]["it_vals"]

    n_teams = len(sp)
    n_slots = n_teams * 6
    n_non_mega = int((~is_mega).sum())
    teams_dead = int(primary_dead.any(axis=1).sum())

    item_counts = Counter()
    u_it, c_it = np.unique(it, return_counts=True)
    for uid, cnt in zip(u_it.tolist(), c_it.tolist()):
        item_counts[it_vals[uid]] += cnt

    dead_by_item, dead_by_pair = Counter(), Counter()
    dead_rows, dead_cols = np.nonzero(primary_dead)
    for r, c in zip(dead_rows.tolist(), dead_cols.tolist()):
        iid = it_vals[it[r, c]]
        sid = sp_vals[sp[r, c]]
        dead_by_item[iid] += 1
        dead_by_pair[f"{sid} @ {iid}"] += 1

    slot_stats = [
        dict(
            n=n_teams,
            non_mega=int((~is_mega[:, c]).sum()),
            dead=int(primary_dead[:, c].sum()),
            tb=int(tb_dead[:, c].sum()),
            rb=int(rb_dead[:, c].sum()),
        )
        for c in range(6)
    ]
    return _finalize_summary(
        n_teams, n_slots, n_non_mega, int(primary_dead.sum()), int(tb_dead.sum()), int(rb_dead.sum()),
        int(ext_dead.sum()), teams_dead, item_counts, dead_by_item, dead_by_pair, slot_stats, top_pairs=top_pairs,
    )


def mirror_spreads_for_swaps(spreads_path, swaps, out_path):
    """Copy a Foul Play spreads JSON and duplicate each `(species, live_item)` row under `dead_item`.

    Prevents `Spreads.candidates()` from sampling different opponent Stat Points between clean
    teams and item-swapped twins when the swapped item has no rows for that species.
    """
    raw = json.loads(Path(spreads_path).read_text())
    for species, live_item, dead_item in swaps:
        sp_id = norm(species)
        rows = raw.get(sp_id, [])
        dead_norm = norm(dead_item)
        live_norm = norm(live_item)
        if any(norm(r.get("item", "")) == dead_norm for r in rows):
            continue
        for row in [r for r in rows if norm(r.get("item", "")) == live_norm]:
            rows.append({**row, "item": dead_item})
        raw[sp_id] = rows
    Path(out_path).write_text(json.dumps(raw))
    return Path(out_path)
