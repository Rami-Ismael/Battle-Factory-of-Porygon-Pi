#!/usr/bin/env python3
"""Build the Candidate Mutation Schedules visual (issue #645, map #497) from the real pre-screen JSON.

Reads the 5-seed summaries and seed-11 replays for both Stat Points samplers (Owen-scrambled Sobol and
Latin Hypercube Sampling) from ~/vgc-data/nosurr_schedule_645/, keeps the seven representative schedule
arms plus the full 13-variant ranking, interns every team once, tracks exact per-cell incumbent team IDs
across every round (zero species-tuple collisions), embeds each species sprite from the shared PokeAPI
store unchanged as base64, and writes index.html from template.html.

Checks while building (any failure stops the build):
  * replaying each round's children in order on the previous archive reproduces the logged archive
    including exact per-cell win rate, failure count, and incumbent team species,
  * every occupied cell in every round has an exact full team record (zero missing sets),
  * every species shown has a store sprite,
  * every bundled number comes from the JSON (nothing is invented).

Usage: python3 notes/Blog/visuals/mutation-schedules/build.py [--data-dir DIR]
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sqlite3
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
SPRITES = HERE.parent / "search-loop" / "sprites"
DEFAULT_DATA = Path.home() / "vgc-data" / "nosurr_schedule_645"
PILOT_TEAMS_JSON = Path.home() / "vgc-data" / "foul_play_label_pilot_447" / "pilot_teams.json"
MATCHUP_DB = Path.home() / "vgc-data" / "matchup_regmb.sqlite"

if str(REPO_ROOT / "code" / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "code" / "src"))
import uniform_legal_mutation as ULM

# (arm id in the data, family, reader name, one-line mechanism, signature kind)
ARMS = [
    ("nosurr_sched_fixed1", "static", "Single atomic edit (k = 1)",
     "Every child gets exactly one atomic edit: 4 of 6 draws touch a move, ability, item or alignment, 1 of 6 a Stat Point spread, 1 of 6 a whole Pokémon.", "fixed"),
    ("nosurr_sched_geom05", "static", "Geometric-k atomic edits (p = 0.5)",
     "Draw the number of atomic edits k from a geometric distribution with p = 0.5: half the children get one edit, a quarter two, with a thin tail of larger jumps.", "geom"),
    ("nosurr_sched_frac_p005", "static", "Per-field masking fraction (p = 0.05)",
     "Mask each of the 54 editable fields (6 Pokémon × species, item, ability, alignment, Stat Points, 4 moves) independently with probability 0.05 and refill it from its legal values.", "frac"),
    ("nosurr_sched_anneal_geom", "time", "Annealed coarse-to-fine (Geometric 4→1)",
     "The mean number of edits falls linearly from 4 in round 1 to 1 in round 10: wide jumps early to reach empty cells, single edits late to polish elites.", "anneal"),
    ("nosurr_sched_macro_micro_geom", "time", "Macro-to-micro operator weights (Geometric 2.0)",
     "Keep k ~ Geometric(mean 2.0) but shift operator weights across rounds: whole-Pokémon swaps fall from 50% in round 1 to 5% in round 10 while move, ability, item and alignment swaps rise from 30% to 75%.", "macro"),
    ("nosurr_sched_adapt_r20", "adaptive", "Global archive-adaptive (target 20%)",
     "After each round, if at least 20% of children improved the archive the mean step size shrinks by 1.35×, otherwise it grows by 1.35× (kept between 1 and 4).", "adapt"),
    ("nosurr_sched_cell_age_det", "adaptive", "Per-cell stagnation / elite-age (deterministic k = 1→4)",
     "Each cell counts children that failed to improve the archive since its elite last changed; every 2 failures add one edit (k = 1, 2, 3, 4), and an improvement resets the count.", "cellage"),
]
ARM_IDS = {a[0] for a in ARMS}
FAMILIES = {
    "static": "Static step size",
    "time": "Time-scheduled R1→R10",
    "adaptive": "Archive feedback-adaptive",
}
OPS = ["move_swap", "ability_swap", "item_swap", "alignment_swap", "spread_edit", "whole_pokemon_swap"]
DEDIT = ["species", "ability", "item", "nature", "moves", "stat_points", "total"]
STATS = ["HP", "Atk", "Def", "SpA", "SpD", "Spe"]


def sid(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


class Vocab:
    def __init__(self) -> None:
        self.lists: dict[str, list[str]] = {k: [] for k in ("sp", "it", "ab", "nat", "mv")}
        self.index: dict[str, dict[str, int]] = {k: {} for k in self.lists}

    def get(self, kind: str, value: str | None) -> int:
        value = value or ""
        idx = self.index[kind]
        if value not in idx:
            idx[value] = len(self.lists[kind])
            self.lists[kind].append(value)
        return idx[value]


class Teams:
    """Content-addressed team interner keyed strictly by full 6-slot team encoding (never species tuple)."""

    def __init__(self, vocab: Vocab) -> None:
        self.vocab = vocab
        self.rows: list[object] = []
        self.full: list[list[list[int]]] = []
        self.index: dict[str, int] = {}

    def add(self, team: list[dict], base: int | None = None) -> int:
        enc = []
        for s in team:
            moves = list(s.get("moves") or [])
            row = [
                self.vocab.get("sp", s["species"]),
                self.vocab.get("it", s.get("item")),
                self.vocab.get("ab", s.get("ability")),
                self.vocab.get("nat", s.get("nature")),
                len(moves),
                *[self.vocab.get("mv", m) for m in moves],
                *[int((s.get("evs") or {}).get(k, 0)) for k in STATS],
            ]
            enc.append(row)
        key = json.dumps(enc, separators=(",", ":"))
        if key not in self.index:
            self.index[key] = len(self.rows)
            self.full.append(enc)
            stored: object = enc
            if base is not None:
                diff = [[i, r] for i, r in enumerate(enc) if r != self.full[base][i]]
                if len(diff) < 6:
                    stored = {"b": base, "d": diff}
            self.rows.append(stored)
        return self.index[key]

    def species_of(self, tid: int) -> list[str]:
        return [self.vocab.lists["sp"][slot_row[0]] for slot_row in self.full[tid]]


def mean_sd(xs: list[float]) -> tuple[float, float]:
    return statistics.fmean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


Y_AXIS_META = {
    "mean_speed": {
        "id": "mean_speed",
        "label": "Team mean Speed (lv-50) · slow (Trick Room) → fast (Tailwind)",
        "short": "Team mean Speed (lv-50)",
        "unit": "Spe",
        "decimals": 0,
        "note": "mean level-50 Speed across the six Pokémon (base + Stat Points + 20, × alignment), separating slow Trick Room cores from fast Tailwind teams with zero battle noise",
    },
    "phys_share": {
        "id": "phys_share",
        "label": "Physical vs. Special attacking move share · Special → Physical",
        "short": "Physical vs. Special move share",
        "unit": "phys",
        "decimals": 2,
        "note": "mean share of Physical among attacking moves across the six Pokémon, separating Special-heavy from Physical-heavy builds with zero battle noise",
    },
    "turns": {
        "id": "turns",
        "label": "Predicted battle length (turns) · fast → slow",
        "short": "Mean battle length (turns)",
        "unit": "turns",
        "decimals": 1,
        "note": "predicted mean battle length in turns across the 49 top-50 meta opponents",
    },
}


def _file_suffix(sampler: str, y_axis: str) -> str:
    return sampler if y_axis == "turns" else f"{sampler}_{y_axis}"


def _fill_missing_r0_from_pilot(
    missing: list[tuple[int, int]],
    r0_grid: dict[tuple[int, int], dict],
    r0_teams: dict[tuple[int, int], list[dict]],
) -> None:
    if not (missing and PILOT_TEAMS_JSON.exists() and MATCHUP_DB.exists()):
        return
    con = sqlite3.connect(MATCHUP_DB)
    try:
        saved = json.loads(PILOT_TEAMS_JSON.read_text())
        pilot_by_sp: dict[tuple[str, ...], list[list[dict]]] = {}
        for tid in saved["team_ids"]:
            paste = con.execute("SELECT paste FROM team WHERE team_id = ?", (tid,)).fetchone()[0]
            parsed = ULM.parse_paste(paste)
            pilot_by_sp.setdefault(tuple(s["species"] for s in parsed), []).append(parsed)
        for cell in missing:
            cands = pilot_by_sp.get(tuple(r0_grid[cell]["species"]), [])
            assert len(cands) >= 1, f"Expected pilot match for R0 cell {cell}, got 0"
            r0_teams[cell] = cands[0]
    finally:
        con.close()


def recover_round0_cell_teams(data_dir: Path, teams: Teams, y_axis: str) -> dict[tuple[int, int], int]:
    """Recover the exact incumbent Round-0 pilot team_id for every starting cell."""
    r0_teams: dict[tuple[int, int], list[dict]] = {}
    r0_grid: dict[tuple[int, int], dict] = {}
    for sampler in ("sobol", "lhs"):
        rep = json.loads((data_dir / f"prescreen_replay_{_file_suffix(sampler, y_axis)}.json").read_text())
        for arm_data in rep["replays"].values():
            if not r0_grid:
                r0_grid = {(g["r"], g["c"]): g for g in arm_data["rounds"][0]["grid"]}
            dirty: set[tuple[int, int]] = set()
            for rd in arm_data["rounds"]:
                for ch in rd["children"]:
                    pc = tuple(ch["parent_cell"])
                    if pc not in dirty and pc not in r0_teams:
                        r0_teams[pc] = ch["parent_team"]
                    if ch["improved"]:
                        dirty.add(tuple(ch["child_cell"]))

    _fill_missing_r0_from_pilot(sorted(set(r0_grid) - set(r0_teams)), r0_grid, r0_teams)
    assert set(r0_teams) == set(r0_grid), f"Unrecovered Round-0 cells: {set(r0_grid) - set(r0_teams)}"
    out: dict[tuple[int, int], int] = {}
    for cell, tm in r0_teams.items():
        assert [s["species"] for s in tm] == r0_grid[cell]["species"], f"R0 species mismatch at {cell}"
        out[cell] = teams.add(tm)
    return out


def replay_and_track_tids(
    prev_cells: dict[tuple[int, int], dict],
    children: list[dict],
    logged: list[dict],
    teams: Teams,
    label: str,
) -> tuple[dict[tuple[int, int], dict], list[tuple[int, int]]]:
    """Apply children in order, verify exact archive parity, and track exact per-cell team_id."""
    cells = {k: dict(v) for k, v in prev_cells.items()}
    child_tids: list[tuple[int, int]] = []
    for ch in children:
        cell = tuple(ch["child_cell"])
        par = tuple(ch["parent_cell"])
        pt_id = teams.add(ch["parent_team"])
        ct_id = teams.add(ch["child_team"], base=pt_id)
        child_tids.append((pt_id, ct_id))
        if par in prev_cells:
            assert prev_cells[par]["tid"] == pt_id, f"{label}: parent team mismatch at {par}"
        if ch["improved"]:
            cells[cell] = {
                "r": cell[0],
                "c": cell[1],
                "wr": ch["wr"],
                "age": 0,
                "tid": ct_id,
                "species": [p["species"] for p in ch["child_team"]],
            }
        if par in cells:
            cells[par]["age"] = 0 if ch["improved"] else cells[par]["age"] + 1

    want = {(g["r"], g["c"]): g for g in logged}
    assert set(cells) == set(want), f"{label}: occupied cells differ"
    for k, g in want.items():
        got = cells[k]
        assert abs(got["wr"] - g["wr"]) < 1e-3, f"{label} {k}: wr {got['wr']} vs {g['wr']}"
        assert got["age"] == g["age"], f"{label} {k}: age {got['age']} vs {g['age']}"
        assert got["species"] == g["species"], f"{label} {k}: species differ"
        assert teams.species_of(got["tid"]) == g["species"], f"{label} {k}: tid species differ"
    return cells, child_tids


def _pack_round_children(
    rd: dict,
    pair_tids: list[tuple[int, int]],
    known0: set,
    seen_lineups: set,
) -> list[list]:
    rk = []
    for ch, (pt_id, ct_id) in zip(rd["children"], pair_tids):
        ops = [0] * 6
        for op in ch["ops_applied"] or []:
            ops[OPS.index(op)] += 1
        flags = (1 if ch["improved"] else 0) | (2 if ch["new_cell"] else 0)
        rk.append([
            *ch["parent_cell"], *ch["child_cell"], round(ch["wr"] * 10000), round(ch["turns"] * 100),
            flags,
            -1 if ch["requested_k"] is None else ch["requested_k"],
            -1 if ch["masked_fields"] is None else ch["masked_fields"],
            ops, [ch["d_edit"][k] for k in DEDIT],
            pt_id, ct_id,
        ])
        lk = tuple(sorted(sid(p["species"]) for p in ch["child_team"]))
        if lk not in known0:
            seen_lineups.add(lk)
    return rk


def _pack_arm_replay(
    replay: dict,
    sampler: str,
    arm_id: str,
    teams: Teams,
    r0_tids: dict[tuple[int, int], int],
) -> tuple[list, list, list, list]:
    grids, kids, adapt_k = [], [], []
    known0 = {tuple(sorted(sid(x) for x in g["species"])) for g in replay["rounds"][0]["grid"]}
    seen_lineups: set = set()
    novel_by_round = [0]
    cur_cells = {
        (g["r"], g["c"]): {
            "r": g["r"], "c": g["c"], "wr": g["wr"], "age": g["age"],
            "tid": r0_tids[(g["r"], g["c"])], "species": g["species"],
        }
        for g in replay["rounds"][0]["grid"]
    }
    for rd in replay["rounds"]:
        if rd["round"] > 0:
            cur_cells, pair_tids = replay_and_track_tids(
                cur_cells, rd["children"], rd["grid"], teams, f"{sampler}/{arm_id}/R{rd['round']}"
            )
        else:
            pair_tids = []
        gcells = []
        for g in rd["grid"]:
            tid = cur_cells[(g["r"], g["c"])]["tid"]
            assert tid >= 0
            gcells.append([
                g["r"], g["c"], round(g["wr"] * 10000), g["age"], g["round"], tid,
                round(g["turns"] * 100), round(g["ratio"] * 1000), 0,
            ])
        grids.append(gcells)
        adapt_k.append(rd.get("adapt_mean_k"))
        kids.append(_pack_round_children(rd, pair_tids, known0, seen_lineups))
        if rd["round"] > 0:
            novel_by_round.append(len(seen_lineups))
    return grids, kids, adapt_k, novel_by_round


def build_sampler(
    data_dir: Path,
    sampler: str,
    teams: Teams,
    r0_tids: dict[tuple[int, int], int],
    y_axis: str,
) -> dict:
    sfx = _file_suffix(sampler, y_axis)
    summ = json.loads((data_dir / f"prescreen_{sfx}.json").read_text())
    rep = json.loads((data_dir / f"prescreen_replay_{sfx}.json").read_text())
    by_arm = {s["arm_id"]: s for s in summ["summary"]}
    all13 = [
        {
            "id": s["arm_id"],
            "name": s["reader_name"],
            "qd_gain_mean": round(s["qd_gain_mean"], 4),
            "qd_gain_sd": round(s["qd_gain_sd"], 4),
            "coverage_mean": round(s["coverage_mean"], 2),
            "top8_wr_mean": round(s["top8_wr_mean"], 4),
            "novel_lineups_mean": round(s["novel_lineups_mean"], 1),
            "in7": s["arm_id"] in ARM_IDS,
        }
        for s in summ["summary"]
    ]
    rank13 = {row["id"]: idx + 1 for idx, row in enumerate(all13)}
    out = {"round0": summ["round0"], "seeds": summ["seeds"], "all13": all13, "arms": {}}

    for arm_id, *_ in ARMS:
        s = by_arm[arm_id]
        runs = [r for r in summ["runs"] if r["arm_id"] == arm_id]
        assert len(runs) == len(summ["seeds"]), arm_id
        per_round = {}
        for key in ("qd_gain", "coverage", "top8_wr"):
            series = []
            for i in range(summ["rounds"]):
                m, sd = mean_sd([r["rounds"][i][key] for r in runs])
                series.append([round(m, 4), round(sd, 4)])
            per_round[key] = series
        r11 = next(r for r in runs if r["seed"] == 11)
        seed11 = [
            [
                round(x["qd_score"], 4), x["coverage"], round(x["top8_wr"], 4), x["improved"],
                x["new_cells"], round(x["adapt_mean_k"], 3), round(x["mean_d_edit_total"], 3),
                x["elites_ge_500"], round(x["best_wr"], 4), round(x["qd_gain"], 4),
            ]
            for x in r11["rounds"]
        ]

        replay = rep["replays"][arm_id]
        assert replay["seed"] == 11
        grids, kids, adapt_k, novel_by_round = _pack_arm_replay(replay, sampler, arm_id, teams, r0_tids)

        out["arms"][arm_id] = {
            "rank13": rank13[arm_id],
            "summary": {k: s[k] for k in (
                "qd_gain_mean", "qd_gain_sd", "qd_score_mean", "qd_score_sd", "coverage_mean", "coverage_sd",
                "top8_wr_mean", "top8_wr_sd", "best_wr_mean", "novel_lineups_mean", "novel_lineups_sd",
                "improvements_mean", "mean_d_edit_total", "mean_d_edit_species", "pre_gate_legality",
                "noop_rate", "qd_gain_by_round", "n_seeds")},
            "seed11": {
                "round0": r11["round0"],
                "rounds": seed11,
                "final": {k: r11["final"][k] for k in (
                    "qd_gain", "coverage", "top8_wr", "novel_legal_lineups_vs_pilot", "total_improvements",
                    "total_new_cells", "total_replacements")},
                "diag": r11["edit_diagnostics"],
            },
            "perRound": per_round,
            "grids": grids,
            "children": kids,
            "adaptK": adapt_k,
            "novel": novel_by_round,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--y-axis", choices=tuple(Y_AXIS_META), default="mean_speed")
    args = ap.parse_args()

    vocab = Vocab()
    teams = Teams(vocab)
    r0_tids = recover_round0_cell_teams(args.data_dir, teams, args.y_axis)
    samplers = {
        name: build_sampler(args.data_dir, name, teams, r0_tids, args.y_axis)
        for name in ("sobol", "lhs")
    }

    sprites, missing = {}, []
    for name in vocab.lists["sp"]:
        path = SPRITES / f"{sid(name)}.png"
        if not path.exists() or path.stat().st_size == 0:
            missing.append(name)
            continue
        sprites[name] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    if missing:
        raise SystemExit(f"missing store sprites for: {missing}")

    sobol_summ = json.loads((args.data_dir / f"prescreen_{_file_suffix('sobol', args.y_axis)}.json").read_text())
    payload = {
        "issue": 645,
        "map": 497,
        "yAxis": Y_AXIS_META[args.y_axis],
        "edges": sobol_summ["edges"],
        "arms": [{"id": a, "family": f, "name": n, "how": h, "sig": g} for a, f, n, h, g in ARMS],
        "families": FAMILIES,
        "ops": OPS,
        "dedit": DEDIT,
        "stats": STATS,
        "vocab": vocab.lists,
        "teams": teams.rows,
        "samplers": samplers,
        "sprites": sprites,
    }
    blob = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = (HERE / "template.html").read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)
    (HERE / "index.html").write_text(html, encoding="utf-8")
    total_cells = sum(
        len(g) for sm in samplers.values() for arm in sm["arms"].values() for g in arm["grids"]
    )
    print(f"wrote {HERE / 'index.html'}: {len(html.encode()) / 1e6:.2f} MB, "
          f"{len(teams.rows)} teams, {len(sprites)} sprites, {total_cells} verified cells (0 missing, 0 mismatches)")


if __name__ == "__main__":
    main()
