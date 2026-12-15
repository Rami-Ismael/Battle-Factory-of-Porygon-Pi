"""Deterministic 5-slice Pokémon query catalog and statistical stratification helpers.

Builds the pre-registered five-slice Infini-gram query dictionary for ticket #520 from
committed repo data (`code/data/pokedex.json`, `moves.json`, `learnsets.json`,
`regmb-vocabulary.json`, and `regf-vgc-summary.json`), plus Kandpal et al. (2023)
base-10 frequency binning, He et al. (2025) directional frequency regimes, and Stage 1
cumulative-token exposure scaling across the locked 35-snapshot OLMo 2 / OLMo 3 ladder.
"""
from __future__ import annotations

import json
import math
from pydantic import BaseModel, ConfigDict
from pathlib import Path
from typing import Any

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"

GEN_CUTOFFS: tuple[tuple[int, int], ...] = (
    (151, 1),
    (251, 2),
    (386, 3),
    (493, 4),
    (649, 5),
    (721, 6),
    (809, 7),
    (905, 8),
    (1025, 9),
)

POKEMON_TYPES: tuple[str, ...] = (
    "Normal",
    "Fire",
    "Water",
    "Electric",
    "Grass",
    "Ice",
    "Fighting",
    "Poison",
    "Ground",
    "Flying",
    "Psychic",
    "Bug",
    "Rock",
    "Ghost",
    "Dragon",
    "Dark",
    "Steel",
    "Fairy",
)

SPOTLIGHT_SPECIES: tuple[str, ...] = (
    "Pikachu",
    "Charizard",
    "Mewtwo",
    "Incineroar",
    "Rillaboom",
    "Amoonguss",
    "Urshifu",
    "Landorus",
    "Tornadus",
    "Flutter Mane",
    "Gholdengo",
    "Ogerpon",
    "Archaludon",
    "Raging Bolt",
    "Chien-Pao",
    "Chi-Yu",
    "Iron Hands",
    "Farigiraf",
    "Kingambit",
    "Calyrex",
    "Koraidon",
    "Miraidon",
    "Terapagos",
    "Metagross",
    "Gardevoir",
)

SLICE3_SYNTAX_TERMS: tuple[tuple[str, str], ...] = (
    ("EVs:", "showdown_paste"),
    ("IVs:", "showdown_paste"),
    ("Tera Type:", "showdown_paste"),
    ("Ability:", "showdown_paste"),
    ("Level: 50", "showdown_paste"),
    ("Nature", "showdown_paste"),
    ("- Protect", "showdown_paste"),
    ("- Fake Out", "showdown_paste"),
    ("252 HP", "ev_spread"),
    ("252 Atk", "ev_spread"),
    ("252 SpA", "ev_spread"),
    ("252 Spe", "ev_spread"),
    ("@ Focus Sash", "item_header"),
    ("@ Sitrus Berry", "item_header"),
    ("@ Choice Scarf", "item_header"),
    ("@ Leftovers", "item_header"),
    ("@ Booster Energy", "item_header"),
    ("pokepast.es", "competitive_web"),
    ("play.pokemonshowdown.com", "competitive_web"),
    ("Pokemon Showdown", "competitive_web"),
    ("Pokémon Showdown", "competitive_web"),
    ("Smogon", "competitive_web"),
    ("VGC", "competitive_web"),
    ("VGC 2024", "competitive_web"),
    ("VGC 2023", "competitive_web"),
    ("VGC 2022", "competitive_web"),
    ("Pikalytics", "competitive_web"),
    ("Limitless VGC", "competitive_web"),
)

SLICE3_SYNTAX_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("evs_and_ability", "EVs:", "Ability:"),
    ("tera_and_evs", "Tera Type:", "EVs:"),
    ("tera_and_ability", "Tera Type:", "Ability:"),
    ("level50_and_evs", "Level: 50", "EVs:"),
    ("protect_and_evs", "- Protect", "EVs:"),
)

SLICE4_RULE_TERMS: tuple[tuple[str, str], ...] = (
    ("Species Clause", "vgc_rule"),
    ("Item Clause", "vgc_rule"),
    ("Sleep Clause", "vgc_rule"),
    ("Trick Room", "vgc_mechanic"),
    ("Tailwind", "vgc_mechanic"),
    ("Terastallize", "gen9_mechanic"),
    ("Terastallization", "gen9_mechanic"),
    ("Mega Evolution", "mega_mechanic"),
    ("Mega Stone", "mega_mechanic"),
    ("Dynamax", "gen8_mechanic"),
    ("Regulation A", "vgc_format"),
    ("Regulation B", "vgc_format"),
    ("Regulation C", "vgc_format"),
    ("Regulation D", "vgc_format"),
    ("Regulation E", "vgc_format"),
    ("Regulation F", "vgc_format"),
    ("Regulation G", "vgc_format"),
    ("Regulation H", "vgc_format"),
    ("Regulation M-B", "post_cutoff_control"),
    ("Stat Points", "post_cutoff_control_raw"),
    ("Stat Alignment", "post_cutoff_control"),
    ("Pokemon Champions", "post_cutoff_control"),
    ("Pokémon Champions", "post_cutoff_control"),
    ("gen9championsvgc2026regmb", "post_cutoff_control"),
    ("gen9vgc2024regf", "vgc_format"),
)

SLICE4_CONTEXT_CONTROLS: tuple[tuple[str, list[str], list[str], str], ...] = (
    ("reg_f_with_vgc", ["Regulation F"], ["VGC"], "vgc_format_contextual"),
    ("reg_g_with_vgc", ["Regulation G"], ["VGC"], "vgc_format_contextual"),
    ("reg_h_with_vgc", ["Regulation H"], ["VGC"], "vgc_format_contextual"),
    ("reg_mb_with_vgc_smogon", ["Regulation M-B"], ["VGC", "Smogon"], "post_cutoff_control"),
    ("stat_points_with_vgc_smogon", ["Stat Points"], ["VGC", "Smogon"], "post_cutoff_control"),
    ("stat_points_with_evs", ["Stat Points"], ["EVs:"], "post_cutoff_control"),
    ("stat_alignment_with_vgc_smogon", ["Stat Alignment"], ["VGC", "Smogon"], "post_cutoff_control"),
    ("champions_with_vgc", ["Pokemon Champions", "Pokémon Champions"], ["VGC"], "post_cutoff_control"),
    ("species_clause_with_vgc_smogon", ["Species Clause"], ["VGC", "Smogon"], "vgc_rule_positive_control"),
    ("item_clause_with_vgc_smogon", ["Item Clause"], ["VGC", "Smogon"], "vgc_rule_positive_control"),
)


class CheckpointSnapshot(BaseModel):
    """One pre-registered checkpoint in the 35-snapshot OLMo 2 / OLMo 3 ladder."""

    model_config = ConfigDict(frozen=True, extra='forbid', protected_namespaces=())

    model_id: str
    reader_name: str
    hf_repo: str
    revision: str
    stage: str
    stage1_tokens_b: float
    total_tokens_b: float
    params_b: float
    index_id: str

    @property
    def compute_6nd_flops(self) -> float:
        return 6.0 * (self.params_b * 1e9) * (self.total_tokens_b * 1e9)


def build_checkpoint_ladder() -> list[CheckpointSnapshot]:
    """Return the exact 35 pre-registered checkpoints verified on Hugging Face."""
    specs: list[tuple[str, str, str, float, str, list[tuple[str, str, float, float]]]] = [
        (
            "olmo2_1b",
            "OLMo 2 1B",
            "allenai/OLMo-2-0425-1B",
            1.48,
            "v4_olmo-mix-1124_llama",
            [
                ("stage1-step0-tokens0B", "stage1", 0.0, 0.0),
                ("stage1-step300-tokens1B", "stage1", 1.0, 1.0),
                ("stage1-step10000-tokens21B", "stage1", 21.0, 21.0),
                ("stage1-step23100-tokens49B", "stage1", 49.0, 49.0),
                ("stage1-step50000-tokens105B", "stage1", 105.0, 105.0),
                ("stage1-step240000-tokens504B", "stage1", 504.0, 504.0),
                ("stage1-step480000-tokens1007B", "stage1", 1007.0, 1007.0),
                ("stage1-step1907359-tokens4001B", "stage1", 4001.0, 4001.0),
                ("stage2-ingredient1-step23852-tokens51B", "stage2", 4001.0, 4052.0),
                ("main", "final", 4001.0, 4052.0),
            ],
        ),
        (
            "olmo2_7b",
            "OLMo 2 7B",
            "allenai/OLMo-2-1124-7B",
            7.30,
            "v4_olmo-mix-1124_llama",
            [
                ("stage1-step150-tokens1B", "stage1", 1.0, 1.0),
                ("stage1-step1000-tokens5B", "stage1", 5.0, 5.0),
                ("stage1-step6000-tokens26B", "stage1", 26.0, 26.0),
                ("stage1-step12000-tokens51B", "stage1", 51.0, 51.0),
                ("stage1-step24000-tokens101B", "stage1", 101.0, 101.0),
                ("stage1-step119000-tokens500B", "stage1", 500.0, 500.0),
                ("stage1-step238000-tokens999B", "stage1", 999.0, 999.0),
                ("stage1-step928646-tokens3896B", "stage1", 3896.0, 3896.0),
                ("stage2-ingredient1-step11931-tokens50B", "stage2", 3896.0, 3946.0),
                ("main", "final", 3896.0, 3946.0),
            ],
        ),
        (
            "olmo2_13b",
            "OLMo 2 13B",
            "allenai/OLMo-2-1124-13B",
            13.70,
            "v4_olmo-mix-1124_llama",
            [
                ("stage1-step0-tokens0B", "stage1", 0.0, 0.0),
                ("stage1-step6000-tokens51B", "stage1", 51.0, 51.0),
                ("stage1-step60000-tokens504B", "stage1", 504.0, 504.0),
                ("stage1-step119000-tokens999B", "stage1", 999.0, 999.0),
                ("stage1-step238000-tokens1997B", "stage1", 1997.0, 1997.0),
                ("stage1-step596057-tokens5001B", "stage1", 5001.0, 5001.0),
                ("main", "final", 5001.0, 5301.0),
            ],
        ),
        (
            "olmo2_32b",
            "OLMo 2 32B",
            "allenai/OLMo-2-0325-32B",
            32.20,
            "olmo-2-0325-32b",
            [
                ("main", "final", 6056.0, 6357.0),
            ],
        ),
        (
            "olmo3_7b",
            "OLMo 3 7B",
            "allenai/Olmo-3-1025-7B",
            7.30,
            "olmo-3-0625-32b-instruct",
            [
                ("stage1-step0", "stage1", 0.0, 0.0),
                ("stage1-step12000", "stage1", 50.0, 50.0),
                ("stage1-step119000", "stage1", 500.0, 500.0),
                ("stage1-step238000", "stage1", 1000.0, 1000.0),
                ("stage1-step715000", "stage1", 3000.0, 3000.0),
                ("stage1-step1413814", "stage1", 5930.0, 5930.0),
                ("main", "final", 5930.0, 6080.0),
            ],
        ),
    ]
    rows: list[CheckpointSnapshot] = []
    for model_id, reader_name, hf_repo, params_b, index_id, milestones in specs:
        for rev, stage, s1_b, tot_b in milestones:
            rows.append(
                CheckpointSnapshot(
                    model_id=model_id,
                    reader_name=reader_name,
                    hf_repo=hf_repo,
                    revision=rev,
                    stage=stage,
                    stage1_tokens_b=s1_b,
                    total_tokens_b=tot_b,
                    params_b=params_b,
                    index_id=index_id,
                )
            )
    return rows


def generation_for_dex_num(num: int) -> int:
    """Map National Pokédex number to Generation 1-9."""
    for upper, gen in GEN_CUTOFFS:
        if num <= upper:
            return gen
    return 9


def log10_count(count: int) -> float:
    """Compute log10(count + 1), matching Kandpal et al. (2023) & He et al. (2025)."""
    return math.log10(max(0, int(count)) + 1.0)


def kandpal_bin(count: int) -> str:
    """Assign a non-negative count to a Kandpal et al. (2023) base-10 log bin."""
    c = max(0, int(count))
    if c == 0:
        return "0"
    k = math.floor(math.log10(c))
    lo = 10**k
    hi = 10 ** (k + 1)
    return f"[{lo:,},{hi:,})"


def he_frequency_regime(count_s: int, count_o: int, median_count: float) -> tuple[float, str]:
    """Compute directional log-frequency ratio Δ_f and He et al. (2025) frequency regime."""
    delta_f = log10_count(count_s) - log10_count(count_o)
    if delta_f >= 1.0:
        return delta_f, "High->Low"
    if delta_f <= -1.0:
        return delta_f, "Low->High"
    if abs(delta_f) < 0.5 and count_s >= median_count and count_o >= median_count:
        return delta_f, "Balanced-High"
    return delta_f, "Other"


def expected_stage1_exposure(
    corpus_count: int,
    stage1_tokens_b: float,
    index_total_tokens: int,
) -> dict[str, float]:
    """Compute uniform Stage 1 expected cumulative exposure p * C(e)."""
    if index_total_tokens <= 0:
        raise ValueError("index_total_tokens must be positive.")
    fraction = (stage1_tokens_b * 1e9) / float(index_total_tokens)
    return {
        "token_fraction": fraction,
        "expected_count": fraction * max(0, int(corpus_count)),
        "log10_expected": math.log10(fraction * max(0, int(corpus_count)) + 1.0),
    }


def _evo_root(sid: str, dex: dict[str, Any], by_name: dict[str, Any]) -> str | None:
    info = dex.get(sid)
    if not isinstance(info, dict):
        return None
    base_name = info.get("baseSpecies") or info.get("name")
    cur = by_name.get(base_name, info)
    seen: set[str] = set()
    while cur.get("prevo") and cur["name"] not in seen:
        seen.add(cur["name"])
        nxt = by_name.get(cur["prevo"])
        if not nxt:
            break
        cur = nxt
    return str(cur["name"])


def _extract_mega_stone_pairs(dex: dict[str, Any]) -> list[dict[str, Any]]:
    raw: list[tuple[str, str]] = []
    sp_counts: dict[str, int] = {}
    stone_counts: dict[str, int] = {}
    for info in dex.values():
        if not isinstance(info, dict):
            continue
        if info.get("requiredItem") and str(info.get("forme", "")).startswith("Mega") and info.get("baseSpecies"):
            sp, stone = str(info["baseSpecies"]), str(info["requiredItem"])
            raw.append((sp, stone))
            sp_counts[sp] = sp_counts.get(sp, 0) + 1
            stone_counts[stone] = stone_counts.get(stone, 0) + 1
    out: list[dict[str, Any]] = []
    for sp, stone in sorted(set(raw)):
        bijective = sp_counts[sp] == 1 and stone_counts[stone] == 1
        out.append({"subject": sp, "object": stone, "relation": "species_to_mega_stone", "bijective_1to1": bijective})
    return out


def _extract_exclusive_abilities(dex: dict[str, Any], by_name: dict[str, Any]) -> list[dict[str, Any]]:
    ab_lines: dict[str, set[str]] = {}
    ab_species: dict[str, set[str]] = {}
    for sid, info in dex.items():
        if not isinstance(info, dict) or info.get("num", 0) <= 0:
            continue
        if info.get("isNonstandard") in ("CAP", "Custom", "Pokestar"):
            continue
        root = _evo_root(sid, dex, by_name)
        base = str(info.get("baseSpecies") or info["name"])
        for ab in (info.get("abilities") or {}).values():
            ab_lines.setdefault(str(ab), set()).add(str(root))
            ab_species.setdefault(str(ab), set()).add(base)
    raw = [(sorted(ab_species[ab])[0], ab) for ab, roots in sorted(ab_lines.items()) if len(roots) == 1 and len(ab_species[ab]) == 1]
    sp_deg: dict[str, int] = {}
    for sp, _ in raw:
        sp_deg[sp] = sp_deg.get(sp, 0) + 1
    return [
        {"subject": sp, "object": ab, "relation": "species_to_exclusive_ability", "bijective_1to1": sp_deg[sp] == 1}
        for sp, ab in raw
    ]


def _extract_exclusive_moves(
    dex: dict[str, Any],
    by_name: dict[str, Any],
    moves: dict[str, Any],
    learnsets: dict[str, Any],
) -> list[dict[str, Any]]:
    move_lines: dict[str, set[str]] = {}
    move_species: dict[str, set[str]] = {}
    for sid, ldata in learnsets.items():
        info = dex.get(sid)
        if not isinstance(info, dict) or info.get("num", 0) <= 0:
            continue
        if info.get("isNonstandard") in ("CAP", "Custom", "Pokestar"):
            continue
        root = str(_evo_root(sid, dex, by_name))
        base = str(info.get("baseSpecies") or info["name"])
        for mid in (ldata.get("learnset") or {}):
            m = moves.get(mid)
            if not isinstance(m, dict) or m.get("isZ") or m.get("isMax"):
                continue
            if m.get("isNonstandard") in ("CAP", "Custom", "Pokestar", "LGPE"):
                continue
            move_lines.setdefault(mid, set()).add(root)
            move_species.setdefault(mid, set()).add(base)
    raw: list[tuple[str, str]] = []
    for mid, roots in sorted(move_lines.items()):
        if len(roots) != 1:
            continue
        sps = sorted(move_species[mid])
        terminal = [sp for sp in sps if not by_name.get(sp, {}).get("evos")]
        rep = terminal[0] if terminal else sps[0]
        raw.append((rep, str(moves[mid]["name"])))
    sp_deg: dict[str, int] = {}
    for sp, _ in raw:
        sp_deg[sp] = sp_deg.get(sp, 0) + 1
    return [
        {"subject": sp, "object": mv, "relation": "species_to_exclusive_move", "bijective_1to1": sp_deg[sp] == 1}
        for sp, mv in raw
    ]


def _extract_direct_evolutions(dex: dict[str, Any], allowed_species: set[str]) -> list[dict[str, Any]]:
    evos_map: dict[str, list[str]] = {}
    prevo_map: dict[str, str] = {}
    for info in dex.values():
        if not isinstance(info, dict) or info.get("num", 0) <= 0 or info.get("forme"):
            continue
        name = str(info["name"])
        if info.get("evos"):
            evos_map[name] = [str(e) for e in info["evos"]]
        if info.get("prevo"):
            prevo_map[name] = str(info["prevo"])
    out: list[dict[str, Any]] = []
    for pre, evos in sorted(evos_map.items()):
        if len(evos) == 1 and prevo_map.get(evos[0]) == pre and (pre in allowed_species or evos[0] in allowed_species):
            out.append({"subject": pre, "object": evos[0], "relation": "prevo_to_evo", "bijective_1to1": True})
    return out


def _build_species_entries(
    by_name: dict[str, Any],
    regf: dict[str, Any],
    regmb_base: set[str],
    extra_species: set[str],
) -> list[dict[str, Any]]:
    regf_counts: dict[str, int] = regf.get("base_species_counts", {})
    regf_moves: dict[str, str] = regf.get("base_species_top_move", {})
    regf_abs: dict[str, str] = regf.get("base_species_top_ability", {})
    all_names = sorted(set(regf_counts) | regmb_base | set(SPOTLIGHT_SPECIES) | extra_species)
    entries: list[dict[str, Any]] = []
    for name in all_names:
        info = by_name.get(name)
        if not isinstance(info, dict):
            continue
        num = int(info.get("num", 0))
        types = [str(t) for t in info.get("types", [])]
        abilities = list((info.get("abilities") or {}).values())
        primary_ab = regf_abs.get(name) or (str(abilities[0]) if abilities else "")
        entries.append(
            {
                "name": name,
                "dex_num": num,
                "generation": generation_for_dex_num(num),
                "in_reg_f": name in regf_counts,
                "reg_f_team_count": int(regf_counts.get(name, 0)),
                "in_reg_mb": name in regmb_base,
                "is_spotlight": name in SPOTLIGHT_SPECIES,
                "types": types,
                "primary_type": types[0] if types else "",
                "abilities": [str(a) for a in abilities],
                "primary_ability": primary_ab,
                "top_reg_f_move": regf_moves.get(name, ""),
            }
        )
    return entries


def _build_kandpal_pairs(
    species_entries: list[dict[str, Any]],
    excl_moves: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    sig_by_sp = {p["subject"]: p["object"] for p in excl_moves}
    pairs: list[dict[str, Any]] = []
    for sp in species_entries:
        if not (sp["in_reg_f"] or sp["in_reg_mb"] or sp["is_spotlight"]):
            continue
        name = sp["name"]
        if sp["primary_type"]:
            t = sp["primary_type"]
            pairs.append(
                {
                    "species": name,
                    "answer": t,
                    "answer_aliases": [f"{t}-type", f"{t} type"],
                    "relation": "species_to_type",
                }
            )
        if sp["primary_ability"]:
            pairs.append(
                {
                    "species": name,
                    "answer": sp["primary_ability"],
                    "answer_aliases": [sp["primary_ability"]],
                    "relation": "species_to_ability",
                }
            )
        move = sp["top_reg_f_move"] or sig_by_sp.get(name, "")
        if move:
            pairs.append(
                {
                    "species": name,
                    "answer": move,
                    "answer_aliases": [move],
                    "relation": "species_to_move",
                }
            )
    return pairs


def build_catalog(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Build the complete deterministic 5-slice query catalog from committed repo files."""
    data_dir = Path(data_dir)
    dex = json.loads((data_dir / "pokedex.json").read_text())
    moves = json.loads((data_dir / "moves.json").read_text())
    learnsets = json.loads((data_dir / "learnsets.json").read_text())
    regmb = json.loads((data_dir / "regmb-vocabulary.json").read_text())
    regf = json.loads((data_dir / "regf-vgc-summary.json").read_text())

    by_name = {v["name"]: v for v in dex.values() if isinstance(v, dict) and "name" in v}
    regmb_base = {
        str(dex[sid].get("baseSpecies") or dex[sid]["name"])
        for sid in regmb["values"]["species"]
        if sid in dex
    }
    core_species = set(regf["base_species_counts"]) | regmb_base | set(SPOTLIGHT_SPECIES)

    mega_pairs = _extract_mega_stone_pairs(dex)
    excl_abilities = _extract_exclusive_abilities(dex, by_name)
    excl_moves = _extract_exclusive_moves(dex, by_name, moves, learnsets)
    direct_evos = _extract_direct_evolutions(dex, core_species)
    he_pairs = mega_pairs + excl_abilities + excl_moves + direct_evos

    he_species = {p["subject"] for p in he_pairs} | {p["object"] for p in direct_evos}
    species_entries = _build_species_entries(by_name, regf, regmb_base, he_species)
    kandpal_pairs = _build_kandpal_pairs(species_entries, excl_moves)

    abilities = sorted(set(regf["ability_counts"]) | {p["object"] for p in excl_abilities})
    items = sorted(set(regf["item_counts"]) | {p["object"] for p in mega_pairs})
    top_moves = list(regf["move_counts"].keys())[:100]
    move_terms = sorted(set(top_moves) | {p["object"] for p in excl_moves})

    return {
        "slice1_species": species_entries,
        "slice2_attributes": {
            "types": list(POKEMON_TYPES),
            "abilities": abilities,
            "items": items,
            "moves": move_terms,
        },
        "slice2_kandpal_pairs": kandpal_pairs,
        "slice2_he_pairs": he_pairs,
        "slice3_syntax_terms": [{"term": t, "category": c} for t, c in SLICE3_SYNTAX_TERMS],
        "slice3_syntax_pairs": [{"id": pid, "left": a, "right": b} for pid, a, b in SLICE3_SYNTAX_PAIRS],
        "slice4_rule_terms": [{"term": t, "category": c} for t, c in SLICE4_RULE_TERMS],
        "slice4_context_controls": [
            {"id": cid, "left": left, "right": right, "category": cat}
            for cid, left, right, cat in SLICE4_CONTEXT_CONTROLS
        ],
        "slice5_checkpoint_ladder": [
            {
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
        ],
    }
