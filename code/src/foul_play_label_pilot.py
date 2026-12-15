"""Foul Play deterministic argmax labels for 500 training teams, and the meta x meta baseline (issue #447, map #416).

Two battle sets under the Rust labeler's own policy_id (src/rust_matchup_runner.py, `rust_foulplay_det`, default
10,000 turn iterations, leads-first Team Preview 2,500 + 500, lazy node expansion, early stop, 1 sample, both sides,
Pokémon order shuffled every battle):

  meta    all 1,176 pairs of the 49 distinct meta teams, 8 battles each: the Matchup ICC beside behaviour
          cloning's on the same pairs (policy_id 8, 0.063 when #416 was charted).
  pilot   500 training teams, 2 battles against each meta team: the split-half reliability of the label, first
          battle per cell against second, beside the same measure under behaviour cloning.

The pilot teams are a fixed-seed draw from the generated training teams that already have a behaviour-cloning
label (policy_id 8 cells against all 49 meta teams). Held-out teams (ranks 51-100) and VGCPastes pool teams are
left out: the pool teams' own Stat Points are in the Foul Play spreads file, so their opponent would guess their
spreads better than a generated team's. A team's label is its Foul Play deterministic argmax win rate over the 39
training opponents (docs/opponent-split.json), as lossdata65.py computes behaviour-cloning labels; the 10
validation opponents are battled too and reported apart.

Behaviour cloning's split-half needs 2 battles per cell, and most training cells hold 1, so `bc-topup` battles the
500 teams' behaviour-cloning cells up to 2. Behaviour-cloning cells store only totals, so its two halves are 2
battles drawn per cell without replacement (fixed seed); the Rust halves are game 0 and game 1 of each cell,
read from the runner's evidence files.

    PY=/tmp/vgc-pilot/.venv/bin/python
    $PY src/foul_play_label_pilot.py sample          # writes pilot_teams.json once; later calls check it
    $PY src/foul_play_label_pilot.py battle-meta
    $PY src/foul_play_label_pilot.py bc-topup
    $PY src/foul_play_label_pilot.py battle-pilot
    $PY src/foul_play_label_pilot.py report meta     # report.json + post_meta.md (+ figure page)
    $PY src/foul_play_label_pilot.py report pilot
    $PY src/foul_play_label_pilot.py compare --reference DB:11 --floor DB:P [--arm NAME=DB:P ...] [--floor-only] \
        [--comparison-only NAME ...] \
        --teams pilot_teams.json --boot 2000 --boot-seed 20261209 --out compare.json   # issue #653, read-only
"""
import argparse
import json
import math
import os
import random
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

OUT = Path(os.environ.get("FP_PILOT_OUT", Path.home() / "vgc-data" / "foul_play_label_pilot_447"))
BC_POLICY = 8                   # behaviour cloning, both sides, slots shuffled: the training labels
BC_ICC_AT_CHARTING = 0.063      # map #416: policy 8 over the same 1,176 meta x meta cells
N_TEAMS, SEED = 500, 447
PER_CELL_META, PER_CELL_PILOT = 8, 2
BOOTSTRAP = 1000
LABELER = "Foul Play deterministic argmax"


# ---------------------------------------------------------------- the pilot teams
def eligible(con, meta, held, policy=BC_POLICY):
    """Generated training teams with behaviour-cloning cells against every meta team, sorted. Left out: the meta
    teams, held-out teams (ranks 51-100) and VGCPastes pool teams (their spreads are in the Foul Play spreads file)."""
    meta = sorted(meta)
    ph = ",".join("?" * len(meta))
    q = (f"SELECT t FROM (SELECT hi AS t, lo AS m FROM cell WHERE policy_id=? AND lo IN ({ph}) "
         f"UNION ALL SELECT lo, hi FROM cell WHERE policy_id=? AND hi IN ({ph})) "
         f"GROUP BY t HAVING COUNT(DISTINCT m) = ?")
    covered = {t for (t,) in con.execute(q, [policy, *meta, policy, *meta, len(meta)])}
    pool = {t for (t,) in con.execute("SELECT team_id FROM team WHERE origin = 'vgcpastes'")}
    return sorted(covered - set(meta) - set(held) - pool)


def draw(pool, n=N_TEAMS, seed=SEED):
    """n team ids drawn without replacement from the sorted pool with random.Random(seed), returned sorted."""
    return sorted(random.Random(seed).sample(sorted(pool), n))


def meta_split(con):
    """(training team ids [39], validation team ids [10]) in the frozen opponent split's order."""
    import lossdata65 as L65
    import opponent_split as OS
    split = OS.load()
    tids = L65.meta_team_ids(con, split)
    return [tids[i] for i in split["training"]], [tids[i] for i in split["validation"]]


def sample(con, out=OUT, n=N_TEAMS, seed=SEED, extends=None):
    """Draw the pilot teams once and save them; a saved draw is checked and reused, never redrawn.

    extends: the pilot_teams.json of a smaller draw with the same seed. random.Random(seed).sample(pool, n) begins
    with the smaller draw, so the larger draw contains it; its teams are left out here (they already have labels)
    and team_ids holds only the new ones. Raises when the smaller draw is not contained, e.g. the pool changed."""
    import heldout as H
    path = out / "pilot_teams.json"
    train, val = meta_split(con)
    if path.exists():
        saved = json.loads(path.read_text())
        if (saved["seed"], saved["n"]) != (seed, n): raise ValueError(f"{path} holds seed {saved['seed']}, n {saved['n']}")
        return saved
    held = H.team_ids(con)
    pool = eligible(con, train + val, held)
    teams = draw(pool, n, seed)
    prior = None
    if extends:
        prior = json.loads(Path(extends).read_text())
        if prior["seed"] != seed or prior["n"] >= n or not set(prior["team_ids"]) <= set(teams):
            raise ValueError(f"{extends} (seed {prior['seed']}, n {prior['n']}, population {prior['population']:,}) "
                             f"is not contained in the seed {seed}, n {n} draw over {len(pool):,} teams")
        teams = sorted(set(teams) - set(prior["team_ids"]))
    saved = {"issue": 447, "seed": seed, "n": n, "population": len(pool), "behaviour_cloning_policy_id": BC_POLICY,
             "rule": "generated teams with policy 8 cells against all 49 meta teams; not a meta, held-out or VGCPastes "
                     "pool team; random.Random(seed).sample over the sorted ids",
             "drawn_at": time.strftime("%Y-%m-%d %H:%M:%S"), "training_opponents": train,
             "validation_opponents": val, "team_ids": teams}
    if prior:
        saved["extends"] = {"path": str(extends), "n": prior["n"], "teams_left_out": len(prior["team_ids"])}
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=1) + "\n")
    return saved


# ---------------------------------------------------------------- battles
RUST_POLICY, ITERATIONS = "rust_foulplay_det", 10000


def rust_runner(workers=8, iterations=ITERATIONS, **search):
    """search: RustMatchupRunner's Team Preview and lazy-expansion keywords (issues #653, #712); unset uses the verified defaults."""
    import rust_matchup_runner as R
    return R.RustMatchupRunner(RUST_POLICY, samples=1, iterations=iterations, workers=workers, **search)


def check_bc_policy(con):
    import matchup_db
    return matchup_db.verify_policy(con, BC_POLICY, kind="bc_shuffled")


def battle_meta(con, runner, meta, policy_id, battle_seed=SEED):
    import matchup_db as M
    return M.ensure(con, policy_id, meta, meta, PER_CELL_META, seed=battle_seed, runner=runner,
                    note="issue 447 meta x meta")


def battle_pilot(con, runner, teams, meta, policy_id, chunk=50, log=print, battle_seed=SEED):
    import matchup_db as M
    ran = 0
    for i in range(0, len(teams), chunk):
        part = teams[i:i + chunk]
        t0 = time.perf_counter()
        n = M.ensure(con, policy_id, part, meta, PER_CELL_PILOT, seed=battle_seed, runner=runner,
                     note="issue 447 pilot teams")
        ran += n
        log(f"pilot teams {i + len(part)}/{len(teams)}: {n} battles in {time.perf_counter() - t0:.0f} s")
    return ran


def smoke(con, meta, folder, workers=2, iterations=ITERATIONS, battle_seed=SEED, **search):
    """A few real battles in a private database before the run: 3 meta teams, 2 battles per pair. Raises on any
    failed battle or fallback, so the queue stops before it writes to the shared database. search: as rust_runner."""
    import matchup_db as M
    import rust_matchup_runner as R
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    priv = M.connect(folder / "smoke.sqlite")
    ids = [M.add_team(priv, con.execute("SELECT paste FROM team WHERE team_id=?", (t,)).fetchone()[0], "smoke")[0]
           for t in meta[:3]]
    runner = R.RustMatchupRunner(RUST_POLICY, samples=1, iterations=iterations, workers=workers,
                                 evidence=folder / "evidence", **search)
    pid = runner.register(priv)
    n = M.ensure(priv, pid, ids, ids, 2, seed=battle_seed, runner=runner, note="issue 447 smoke")
    if n != 6 or runner.last["errors"] or runner.last["fallbacks"]:
        raise RuntimeError(f"smoke: {n} battles, {runner.last}")
    return runner.last


def bc_topup(con, teams, meta):
    import matchup_db as M
    check_bc_policy(con)
    return M.ensure(con, BC_POLICY, teams, meta, PER_CELL_PILOT, seed=SEED, note="issue 447 split-half top-up")


# ---------------------------------------------------------------- reading cells and games
def games_of(w, l, t):
    return [1.0] * w + [0.0] * l + [0.5] * t


def evidence_folders(con, policy_id):
    folders = []
    for (note,) in con.execute("SELECT note FROM batch WHERE policy_id=? ORDER BY batch_id", (policy_id,)):
        for word in (note or "").split():
            if word.startswith("evidence=") and word[9:] not in folders: folders.append(word[9:])
    return folders


def rust_game_rows(folders):
    """{(lo, hi): {game index: {"score": lo's score, "turns": ..., "seconds": ...}}} from the runner's battles.jsonl
    files; failed games are skipped."""
    out = {}
    for f in folders:
        path = Path(f) / "battles.jsonl"
        if not path.exists(): continue
        for line in path.read_text().splitlines():
            g = json.loads(line)
            if "winner" not in g: continue
            winner = g["winner"]
            score = 0.5 if winner is None else float((g["p1_team"] if winner == "p1" else g["p2_team"]) == g["lo"])
            out.setdefault((g["lo"], g["hi"]), {})[g["game"]] = {"score": score, "turns": g.get("turns"),
                                                                 "seconds": g.get("seconds")}
    return out


def game_scores(rows):
    """{(lo, hi): {game index: lo's score}} from `rust_game_rows` output."""
    return {cell: {game: row["score"] for game, row in played.items()} for cell, played in rows.items()}


def rust_games(folders):
    """{(lo, hi): {game index: lo's score}} from the runner's battles.jsonl files; failed games are skipped."""
    return game_scores(rust_game_rows(folders))


def first_two(games, row, col):
    """(first, second) score of `row` against `col`: the two lowest game indices with a result."""
    lo, hi = min(row, col), max(row, col)
    played = games.get((lo, hi), {})
    if len(played) < 2: return None
    a, b = (played[g] for g in sorted(played)[:2])
    return (a, b) if row == lo else (1 - a, 1 - b)


def drawn_two(cell, rng):
    """Two of a cell's battles drawn without replacement: the halves when only totals are stored."""
    pool = games_of(*cell)
    return tuple(rng.sample(pool, 2)) if len(pool) >= 2 else None


# ---------------------------------------------------------------- measures
def matchup_icc(cells):
    """Battle noise against true matchup spread over pairs: within-pair variance, true matchup SD, ICC, with a
    bootstrap 95% interval over pairs (foul_play_doubles_battles.noise_metrics, as #416 used)."""
    import foul_play_doubles_battles as F
    pairs = {k: games_of(*v) for k, v in cells.items()}
    return {"pairs": len(pairs), "battles": sum(len(v) for v in pairs.values()),
            "ties": sum(v[2] for v in cells.values()), **F.noise_metrics(pairs), "ci95": F._bootstrap_noise_ci(pairs)}


def pearson(xs, ys):
    n = len(xs)
    if n < 3: return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx, syy = sum((x - mx) ** 2 for x in xs), sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None


def split_half(halves, seed=SEED, boot=BOOTSTRAP):
    """halves: {team: (first-half label, second-half label)}. Pearson r across teams with a bootstrap 95% interval
    over teams, and the Spearman-Brown reliability of the full two-battle label, 2r / (1 + r)."""
    teams = sorted(halves)
    xs, ys = [halves[t][0] for t in teams], [halves[t][1] for t in teams]
    r = pearson(xs, ys)
    rng, rs = random.Random(seed), []
    for _ in range(boot):
        pick = [rng.randrange(len(teams)) for _ in teams]
        b = pearson([xs[i] for i in pick], [ys[i] for i in pick])
        if b is not None: rs.append(b)
    rs.sort()
    ci = [rs[int(0.025 * len(rs))], rs[int(0.975 * len(rs)) - 1]] if rs else None
    return {"teams": len(teams), "r": r, "ci95": ci, "spearman_brown": None if r is None or r <= -1 else 2 * r / (1 + r)}


def team_halves(pairs_of_team, opponents):
    """{team: (mean first score, mean second score)} over `opponents`; a team missing a cell is left out."""
    out = {}
    for team, by_opp in pairs_of_team.items():
        got = [by_opp.get(o) for o in opponents if o != team]
        if not got or any(g is None for g in got): continue
        out[team] = (sum(g[0] for g in got) / len(got), sum(g[1] for g in got) / len(got))
    return out


def labels(cells, teams, opponents):
    """{team: win rate over `opponents`} pooled over battles, ties as half a win; teams missing a cell are left out."""
    out = {}
    for t in teams:
        got = [cells.get((t, o)) for o in opponents]
        if any(g is None for g in got): continue
        w = sum(g[0] + 0.5 * g[2] for g in got); n = sum(sum(g) for g in got)
        out[t] = w / n
    return out


def summary(values):
    v = list(values)
    m = sum(v) / len(v)
    return {"n": len(v), "mean": m, "sd": math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else None}


# ---------------------------------------------------------------- reports
def report_meta(con, policy_id, meta):
    import matchup_db
    pairs = [(a, b) for i, a in enumerate(meta) for b in meta[i + 1:]]
    foul_play_all = matchup_db.battle_records(con, policy_id, meta, meta)
    behaviour_cloning_all = matchup_db.battle_records(con, BC_POLICY, meta, meta)
    foul_play_pairs = {pair: foul_play_all[pair] for pair in pairs if pair in foul_play_all}
    behaviour_cloning_pairs = {pair: behaviour_cloning_all[pair] for pair in pairs if pair in behaviour_cloning_all}
    short = sum(1 for a, b in pairs if sum(foul_play_pairs.get((a, b), (0, 0, 0))) < PER_CELL_META)
    return {"part": "meta", "policy_id": policy_id, "pairs_expected": len(pairs), "pairs_short_of_8": short,
            "held_out_cells": matchup_db.held_out_cell_count(con, policy_id),
            "foul_play": matchup_icc(foul_play_pairs), "behaviour_cloning": matchup_icc(behaviour_cloning_pairs),
            "behaviour_cloning_icc_at_charting": BC_ICC_AT_CHARTING,
            "pair_win_rates": {
                "foul_play": [round(sum(games_of(*record)) / sum(record), 4) for record in foul_play_pairs.values()],
                "behaviour_cloning": [
                    round(sum(games_of(*record)) / sum(record), 4) for record in behaviour_cloning_pairs.values()
                ],
            }}


def report_pilot(con, policy_id, saved):
    import matchup_db
    teams, train, val = saved["team_ids"], saved["training_opponents"], saved["validation_opponents"]
    meta = train + val
    foul_play_records = matchup_db.battle_records(con, policy_id, teams, meta)
    behaviour_cloning_records = matchup_db.battle_records(con, BC_POLICY, teams, meta)
    games = rust_games(evidence_folders(con, policy_id))
    rng = random.Random(SEED)
    foul_play_pairs = {team: {opp: first_two(games, team, opp) for opp in meta} for team in teams}
    behaviour_cloning_pairs = {
        team: {
            opp: drawn_two(behaviour_cloning_records[(team, opp)], rng) if (team, opp) in behaviour_cloning_records else None
            for opp in meta
        }
        for team in teams
    }
    complete = [
        team for team in teams if all(sum(foul_play_records.get((team, opp), (0, 0, 0))) >= PER_CELL_PILOT for opp in meta)
    ]
    foul_play_labels = labels(foul_play_records, teams, train)
    behaviour_cloning_labels = labels(behaviour_cloning_records, teams, train)
    both = sorted(set(foul_play_labels) & set(behaviour_cloning_labels))
    evidence_vs_db = sum(
        1 for team in teams for opp in meta
        if (team, opp) in foul_play_records
        and len(games.get((min(team, opp), max(team, opp)), {})) != sum(foul_play_records[(team, opp)])
    )
    return {"part": "pilot", "policy_id": policy_id, "teams": len(teams), "teams_with_2_in_all_49": len(complete),
            "held_out_cells": matchup_db.held_out_cell_count(con, policy_id),
            "cells_where_evidence_differs_from_db": evidence_vs_db,
            "split_half": {"foul_play": split_half(team_halves(foul_play_pairs, train)),
                           "behaviour_cloning": split_half(team_halves(behaviour_cloning_pairs, train)),
                           "foul_play_all_49": split_half(team_halves(foul_play_pairs, meta)),
                           "behaviour_cloning_all_49": split_half(team_halves(behaviour_cloning_pairs, meta))},
            "label": {"foul_play": summary(foul_play_labels.values()),
                      "behaviour_cloning": summary(behaviour_cloning_labels.values()),
                      "r_between_labelers": pearson(
                          [foul_play_labels[team] for team in both],
                          [behaviour_cloning_labels[team] for team in both],
                      ),
                      "foul_play_validation_opponents": summary(labels(foul_play_records, teams, val).values())},
            "halves": {"foul_play": team_halves(foul_play_pairs, train),
                       "behaviour_cloning": team_halves(behaviour_cloning_pairs, train)}}


def fmt(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def ci(c, d=3):
    return "" if not c else f" [{c[0]:.{d}f}, {c[1]:.{d}f}]"


def meta_markdown(r, figure=None):
    fp, bc = r["foul_play"], r["behaviour_cloning"]
    lines = [f"### Meta × meta baseline: Matchup ICC under {LABELER}", ""]
    if figure: lines += [f"![Pair win rates on the 1,176 meta × meta pairs]({figure})", ""]
    lines += ["Matchup ICC is the share of a single battle's outcome variance that belongs to the pair of teams "
              "rather than to battle noise (GLOSSARY.md). Same 1,176 pairs of the 49 meta teams, 8 battles per pair.", "",
              f"| | Behaviour cloning (policy {BC_POLICY}) | {LABELER} (policy {r['policy_id']}) |",
              "|---|---|---|",
              f"| Pairs / battles | {bc['pairs']:,} / {bc['battles']:,} | {fp['pairs']:,} / {fp['battles']:,} |",
              f"| Matchup ICC [95% CI] | {fmt(bc.get('icc'))}{ci(bc['ci95'].get('icc'))} | "
              f"**{fmt(fp.get('icc'))}**{ci(fp['ci95'].get('icc'))} |",
              f"| 1-game SD | {fmt(bc.get('single_game_sd'))} | {fmt(fp.get('single_game_sd'))} |",
              f"| True matchup SD | {fmt(bc.get('true_matchup_sd'))} | {fmt(fp.get('true_matchup_sd'))} |",
              f"| 49-game label SE | {fmt(bc.get('label_se_49'), 4)} | {fmt(fp.get('label_se_49'), 4)} |",
              f"| Ties | {bc['ties']:,} | {fp['ties']:,} |", "",
              f"Behaviour cloning's ICC was {BC_ICC_AT_CHARTING} when map #416 was charted; the column above recomputes "
              f"it from the same cells today. Pairs short of 8 battles: {r['pairs_short_of_8']}. "
              f"Cells with a held-out team (ranks 51–100) under policy {r['policy_id']}: {r['held_out_cells']}."]
    return "\n".join(lines) + "\n"


def pilot_markdown(r, figure=None):
    s, lab = r["split_half"], r["label"]
    lines = [f"### {r['teams']} training teams: split-half reliability of the {LABELER} win rate", ""]
    if figure: lines += [f"![First-battle label against second-battle label, {r['teams']} teams]({figure})", ""]
    lines += ["Each team's label is its win rate over the 39 training opponents. Split-half: the label from the "
              "first battle per cell against the label from the second, correlated across teams; Spearman–Brown "
              "gives the reliability of the full two-battle label.", "",
              f"| | Behaviour cloning (policy {BC_POLICY}) | {LABELER} (policy {r['policy_id']}) |",
              "|---|---|---|",
              f"| Teams | {s['behaviour_cloning']['teams']} | {s['foul_play']['teams']} |",
              f"| Split-half r [95% CI] | {fmt(s['behaviour_cloning']['r'])}{ci(s['behaviour_cloning']['ci95'])} | "
              f"**{fmt(s['foul_play']['r'])}**{ci(s['foul_play']['ci95'])} |",
              f"| Two-battle label reliability (Spearman–Brown) | {fmt(s['behaviour_cloning']['spearman_brown'])} | "
              f"{fmt(s['foul_play']['spearman_brown'])} |",
              f"| Split-half r over all 49 opponents | {fmt(s['behaviour_cloning_all_49']['r'])} | "
              f"{fmt(s['foul_play_all_49']['r'])} |",
              f"| Label mean (SD) | {fmt(lab['behaviour_cloning']['mean'])} ({fmt(lab['behaviour_cloning']['sd'])}) | "
              f"{fmt(lab['foul_play']['mean'])} ({fmt(lab['foul_play']['sd'])}) |", "",
              f"Correlation between the two labelers' win rates on the same teams: {fmt(lab['r_between_labelers'])}. "
              f"{LABELER} win rate against the 10 validation opponents (kept out of training labels): mean "
              f"{fmt(lab['foul_play_validation_opponents']['mean'])}.", "",
              f"Behaviour-cloning cells store totals only, so its halves are 2 battles drawn per cell without "
              f"replacement (seed {SEED}); {LABELER}'s halves are game 0 and game 1 of each cell. Teams with 2 battles "
              f"in all 49 cells: {r['teams_with_2_in_all_49']}/{r['teams']}. Cells with a held-out team: "
              f"{r['held_out_cells']}. Cells whose evidence count differs from the database: "
              f"{r['cells_where_evidence_differs_from_db']}."]
    return "\n".join(lines) + "\n"


def meta_figure(r, path):
    from echarts_chart import write_chart
    bins = [i / 8 for i in range(9)]

    def hist(vals):                     # a tie makes a half step; it rounds to the nearest eighth
        return [sum(1 for v in vals if math.floor(v * 8 + 0.5) == k) for k in range(9)]
    fp, bc = r["pair_win_rates"]["foul_play"], r["pair_win_rates"]["behaviour_cloning"]
    option = {"tooltip": {"trigger": "axis"}, "legend": {"top": 0},
              "xAxis": {"type": "category", "name": "win rate of the lower-id team over 8 battles",
                        "nameLocation": "middle", "nameGap": 30, "data": [f"{b:.3f}" for b in bins]},
              "yAxis": {"type": "value", "name": "pairs"},
              "series": [{"name": f"Behaviour cloning (ICC {fmt(r['behaviour_cloning'].get('icc'))})", "type": "bar",
                          "data": hist(bc), "emphasis": {"focus": "series"}, "itemStyle": {"color": "#8a8984"}},
                         {"name": f"{LABELER} (ICC {fmt(r['foul_play'].get('icc'))})", "type": "bar",
                          "data": hist(fp), "emphasis": {"focus": "series"}, "itemStyle": {"color": "#2a6fdb"}}]}
    return write_chart(option, path, title="How far pair win rates spread from 0.5",
                       subtitle="1,176 meta × meta pairs, 8 battles each. A wider spread at the ends means more of "
                                "the outcome belongs to the pair, less to battle noise.")


def pilot_figure(r, path):
    from echarts_chart import write_chart
    h = r["halves"]
    s = r["split_half"]
    option = {"tooltip": {"trigger": "item", "formatter": "js:p => p.seriesName + ': ' + p.value[0].toFixed(3) + ' vs ' + p.value[1].toFixed(3)"},
              "legend": {"top": 0},
              "xAxis": {"type": "value", "name": "label from the first battle per cell", "nameLocation": "middle",
                        "nameGap": 30, "min": 0, "max": 1},
              "yAxis": {"type": "value", "name": "label from the second battle", "min": 0, "max": 1},
              "series": [{"name": f"Behaviour cloning (r {fmt(s['behaviour_cloning']['r'])})", "type": "scatter",
                          "symbolSize": 5, "data": [list(v) for v in h["behaviour_cloning"].values()],
                          "emphasis": {"focus": "series"}, "itemStyle": {"color": "#8a8984", "opacity": 0.6}},
                         {"name": f"{LABELER} (r {fmt(s['foul_play']['r'])})", "type": "scatter", "symbolSize": 5,
                          "data": [list(v) for v in h["foul_play"].values()], "emphasis": {"focus": "series"},
                          "itemStyle": {"color": "#2a6fdb", "opacity": 0.6}},
                         {"name": "same label twice", "type": "line", "data": [[0, 0], [1, 1]], "symbol": "none",
                          "lineStyle": {"type": "dashed", "color": "#6f6e69"}, "silent": True}]}
    return write_chart(option, path, title="Does a team get the same label twice?",
                       subtitle=f"{r['teams']} training teams, win rate over the 39 training opponents from one battle per cell. "
                                "Points near the diagonal mean a repeatable label.", height=560)


# ---------------------------------------------------------------- comparing label sets (issue #653, ticket T5)
# Rules fixed by the #653 pre-registration before any battle. Arm = a re-label with a cheaper search, floor = a
# fresh re-label with today's search on the arms' build and seed, reference = policy 11's stored labels. A label is a
# team's win rate over an opponent set, ties as half a win (`labels`); the gates read the 39 training opponents.
PEARSON_GAP_MARGIN = -0.03            # matches: Pearson gap lower bound >= -0.03; labels differ: upper bound < -0.03
MEAN_SHIFT_MARGIN = 0.010             # matches: mean(arm - floor) interval inside +-0.010; differ: wholly outside
FLOOR_NOISE_CORRECTED_MINIMUM = 0.97  # the floor is void when the noise-corrected correlation's upper bound is below
ELITE_CUT = 0.500                     # a label at or above it is elite
TOP_TEAMS = 50
MOVERS = 3
VERDICT_RULE = ("matches: Pearson gap lower bound >= -0.03 and mean-shift interval inside [-0.010, +0.010]; "
                "labels differ: Pearson gap upper bound < -0.03, or mean-shift interval wholly outside +-0.010; "
                "inconclusive: anything else. 39 training opponents, 95% paired bootstrap intervals over teams")
FLOOR_RULE = ("void when the noise-corrected correlation of the fresh re-label with the reference has its upper bound "
              "below 0.97, or the interval of mean(fresh re-label - reference) lies wholly outside +-0.010; "
              "39 training opponents")


def average_ranks(values):
    """Ranks 1..n along the last axis; tied values share their average rank (Spearman's rho needs these)."""
    array = np.asarray(values, dtype=float)
    count = array.shape[-1]
    order = np.argsort(array, axis=-1, kind="stable")
    ordered = np.take_along_axis(array, order, axis=-1)
    position = np.broadcast_to(np.arange(count), array.shape)
    starts = np.ones(array.shape, dtype=bool); starts[..., 1:] = ordered[..., 1:] != ordered[..., :-1]
    ends = np.ones(array.shape, dtype=bool); ends[..., :-1] = starts[..., 1:]
    first = np.maximum.accumulate(np.where(starts, position, 0), axis=-1)
    last = np.flip(np.minimum.accumulate(np.flip(np.where(ends, position, count - 1), axis=-1), axis=-1), axis=-1)
    ranks = np.empty(array.shape)
    np.put_along_axis(ranks, order, (first + last) / 2 + 1, axis=-1)
    return ranks


def correlation_rows(xs, ys):
    """Pearson r along the last axis (one r per bootstrap draw for 2-D input); NaN where either side has no spread."""
    first, second = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    first_deviation = first - first.mean(axis=-1, keepdims=True)
    second_deviation = second - second.mean(axis=-1, keepdims=True)
    first_squares = (first_deviation * first_deviation).sum(axis=-1)
    second_squares = (second_deviation * second_deviation).sum(axis=-1)
    cross_products = (first_deviation * second_deviation).sum(axis=-1)
    defined = (first_squares > 1e-12) & (second_squares > 1e-12)
    return np.where(defined, cross_products / np.sqrt(np.where(defined, first_squares * second_squares, 1.0)), np.nan)


def spearman_rows(xs, ys):
    return correlation_rows(average_ranks(xs), average_ranks(ys))


def mean_absolute_difference_rows(xs, ys):
    return np.abs(np.asarray(xs, dtype=float) - np.asarray(ys, dtype=float)).mean(axis=-1)


def elite_cut_crossings_rows(xs, ys, cut=ELITE_CUT):
    """Teams on opposite sides of the elite cut in the two label sets; a label equal to the cut is elite."""
    return ((np.asarray(xs) >= cut) != (np.asarray(ys) >= cut)).sum(axis=-1)


def top_overlap_rows(xs, ys, tie_break, top=TOP_TEAMS):
    """Teams in the top `top` of both label sets. Equal labels rank the lower `tie_break` (team id) first."""
    first, second = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    tie = np.broadcast_to(np.asarray(tie_break), first.shape)
    top = min(top, first.shape[-1])

    def in_top(labels):
        mask = np.zeros(labels.shape, dtype=bool)
        np.put_along_axis(mask, np.lexsort((tie, -labels), axis=-1)[..., :top], True, axis=-1)
        return mask
    return (in_top(first) & in_top(second)).sum(axis=-1)


def spearman_brown(correlation):
    """Reliability of the two-battle label from the game-0 against game-1 correlation r: 2r / (1 + r)."""
    correlation = np.asarray(correlation, dtype=float)
    defined = correlation > -1
    return np.where(defined, 2 * correlation / np.where(defined, 1 + correlation, 1.0), np.nan)


def noise_corrected(correlation, reliability_a, reliability_b):
    """correlation / sqrt(reliability_a * reliability_b); NaN unless both reliabilities make a positive product."""
    product = np.asarray(reliability_a, dtype=float) * np.asarray(reliability_b, dtype=float)
    defined = product > 0
    return np.where(defined, np.asarray(correlation, dtype=float) / np.sqrt(np.where(defined, product, 1.0)), np.nan)


def reliability_rows(halves):
    """halves [..., teams, 2]: game-0 label and game-1 label per team. Spearman-Brown reliability, as `split_half`."""
    halves = np.asarray(halves, dtype=float)
    return spearman_brown(correlation_rows(halves[..., 0], halves[..., 1]))


def floor_statistics(floor, reference, floor_halves, reference_halves):
    """The floor check's statistics: fresh re-label against the reference, along the last (team) axis."""
    floor, reference = np.asarray(floor, dtype=float), np.asarray(reference, dtype=float)
    pearson_floor_reference = correlation_rows(floor, reference)
    reliability_floor, reliability_reference = reliability_rows(floor_halves), reliability_rows(reference_halves)
    return {"pearson_floor_reference": pearson_floor_reference, "reliability_floor": reliability_floor,
            "reliability_reference": reliability_reference,
            "noise_corrected_correlation": noise_corrected(pearson_floor_reference, reliability_floor,
                                                           reliability_reference),
            "mean_floor_minus_reference": (floor - reference).mean(axis=-1)}


def agreement_statistics(arm, floor, reference, arm_halves, floor_halves, reference_halves, tie_break, top=TOP_TEAMS):
    """Every #653 measure of one arm, along the last (team) axis: 1-D labels give numbers, [draws, teams] gives one
    value per bootstrap draw. Gaps are arm against reference minus floor against reference."""
    arm, floor, reference = (np.asarray(labels, dtype=float) for labels in (arm, floor, reference))
    base = floor_statistics(floor, reference, floor_halves, reference_halves)
    pearson_arm_reference, reliability_arm = correlation_rows(arm, reference), reliability_rows(arm_halves)
    return {"pearson_gap": pearson_arm_reference - base["pearson_floor_reference"],
            "mean_shift": (arm - floor).mean(axis=-1),
            "spearman_gap": spearman_rows(arm, reference) - spearman_rows(floor, reference),
            "mean_absolute_difference_gap": (mean_absolute_difference_rows(arm, reference)
                                             - mean_absolute_difference_rows(floor, reference)),
            "elite_cut_crossings_gap": (elite_cut_crossings_rows(arm, reference)
                                        - elite_cut_crossings_rows(floor, reference)),
            "top_overlap_gap": (top_overlap_rows(arm, reference, tie_break, top)
                                - top_overlap_rows(floor, reference, tie_break, top)),
            "noise_corrected_correlation": noise_corrected(pearson_arm_reference, reliability_arm,
                                                           base["reliability_reference"]),
            "noise_corrected_correlation_floor": base["noise_corrected_correlation"],
            "correlation_with_floor": correlation_rows(arm, floor),
            "mean_absolute_difference_from_floor": mean_absolute_difference_rows(arm, floor),
            "pearson_arm_reference": pearson_arm_reference,
            "pearson_floor_reference": base["pearson_floor_reference"],
            "spearman_arm_reference": spearman_rows(arm, reference),
            "elite_cut_crossings_arm_reference": elite_cut_crossings_rows(arm, reference),
            "elite_cut_crossings_floor_reference": elite_cut_crossings_rows(floor, reference),
            "reliability_arm": reliability_arm, "reliability_floor": base["reliability_floor"],
            "reliability_reference": base["reliability_reference"],
            "label_mean_arm": arm.mean(axis=-1), "label_mean_floor": floor.mean(axis=-1),
            "label_mean_reference": reference.mean(axis=-1)}


def bootstrap_indices(teams, resamples, seed):
    """[resamples, teams] team positions drawn with replacement. Every arm uses the same draws: the paired bootstrap."""
    return np.random.default_rng(seed).integers(0, teams, size=(resamples, teams))


def interval(values):
    """[2.5th, 97.5th] percentile of the defined draws, indexed as `split_half` does; None when none is defined."""
    values = np.asarray(values, dtype=float)
    defined = np.sort(values[np.isfinite(values)])
    if not len(defined): return None
    return [float(defined[int(0.025 * len(defined))]), float(defined[int(0.975 * len(defined)) - 1])]


def plain_number(value):
    number = np.asarray(value).item()
    return None if isinstance(number, float) and not math.isfinite(number) else number


def summarize_draws(point, draws):
    return {name: {"estimate": plain_number(point[name]), "ci95": interval(draws[name]),
                   "undefined_resamples": int(np.isnan(np.asarray(draws[name], dtype=float)).sum())}
            for name in point}


def bootstrap_statistics(arm, floor, reference, arm_halves, floor_halves, reference_halves, team_ids, draws,
                         top=TOP_TEAMS):
    """{measure: {estimate, ci95, undefined_resamples}} for one arm; `draws` from `bootstrap_indices`."""
    columns = [np.asarray(v, dtype=float) for v in (arm, floor, reference, arm_halves, floor_halves, reference_halves)]
    team_ids = np.asarray(team_ids)
    point = agreement_statistics(*columns, tie_break=team_ids, top=top)
    resampled = agreement_statistics(*(column[draws] for column in columns), tie_break=team_ids[draws], top=top)
    return summarize_draws(point, resampled)


def floor_bootstrap(floor, reference, floor_halves, reference_halves, draws):
    columns = [np.asarray(v, dtype=float) for v in (floor, reference, floor_halves, reference_halves)]
    return summarize_draws(floor_statistics(*columns), floor_statistics(*(column[draws] for column in columns)))


def verdict(pearson_gap_ci, mean_shift_ci):
    """The #653 rule per arm, from the two 95% intervals on the 39-opponent labels."""
    if pearson_gap_ci is None or mean_shift_ci is None: return "inconclusive"
    shift_inside = -MEAN_SHIFT_MARGIN <= mean_shift_ci[0] and mean_shift_ci[1] <= MEAN_SHIFT_MARGIN
    shift_outside = mean_shift_ci[0] > MEAN_SHIFT_MARGIN or mean_shift_ci[1] < -MEAN_SHIFT_MARGIN
    if pearson_gap_ci[0] >= PEARSON_GAP_MARGIN and shift_inside: return "matches"
    if pearson_gap_ci[1] < PEARSON_GAP_MARGIN or shift_outside: return "labels differ"
    return "inconclusive"


def floor_is_void(noise_corrected_ci, mean_difference_ci):
    """The #653 floor check. An undefined interval cannot show agreement, so it voids the re-label too."""
    if noise_corrected_ci is None or mean_difference_ci is None: return True
    return (noise_corrected_ci[1] < FLOOR_NOISE_CORRECTED_MINIMUM or mean_difference_ci[0] > MEAN_SHIFT_MARGIN
            or mean_difference_ci[1] < -MEAN_SHIFT_MARGIN)


def elite_cut_flag(crossings_gap_ci):
    """#653: flag an arm whose elite-cut crossings interval (arm minus floor) lies wholly above 0."""
    return crossings_gap_ci is not None and crossings_gap_ci[0] > 0


def movers(arm, other, team_ids, count=MOVERS):
    """(biggest gainers, biggest losers): the `count` teams whose arm label most exceeds, and most falls short of,
    `other`; ties go to the lower team id."""
    rows = [{"team_id": int(team), "arm": float(arm_label), "against": float(other_label),
             "difference": float(arm_label - other_label)}
            for team, arm_label, other_label in zip(team_ids, arm, other)]
    gainers = sorted(rows, key=lambda row: (-row["difference"], row["team_id"]))[:count]
    losers = sorted(rows, key=lambda row: (row["difference"], row["team_id"]))[:count]
    return gainers, losers


def crossing_teams(xs, ys, team_ids, cut=ELITE_CUT):
    return [int(team) for team, first, second in zip(team_ids, xs, ys) if (first >= cut) != (second >= cut)]


# ---------------------------------------------------------------- reading label sets without writing to them
def open_read_only(path):
    """A connection that cannot write (SQLite `mode=ro`, then `query_only`); never creates a missing file."""
    path = Path(path).resolve()
    if not path.is_file(): raise FileNotFoundError(f"no database at {path}")
    con = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=60)
    con.execute("PRAGMA query_only = ON")
    return con


def parse_label_source(text):
    """'DB:POLICY' -> (database path, policy id); the path may itself hold a colon."""
    database, sep, policy = str(text).rpartition(":")
    if not sep or not database or not policy.strip().isdigit():
        raise ValueError(f"expected DB:POLICY, got {text!r}")
    return Path(database), int(policy)


def parse_arm(text):
    """'NAME=DB:POLICY' -> (name, database path, policy id)."""
    name, sep, source = str(text).partition("=")
    if not sep or not name: raise ValueError(f"expected NAME=DB:POLICY, got {text!r}")
    return (name, *parse_label_source(source))


def require_complete_cells(records, teams, opponents, source):
    battles = {(team, opponent): sum(records.get((team, opponent), (0, 0, 0))) for team in teams for opponent in opponents}
    short = [(cell, found) for cell, found in battles.items() if found != PER_CELL_PILOT]
    if short:
        (team, opponent), found = short[0]
        raise ValueError(f"{source}: each cell needs exactly {PER_CELL_PILOT} battles; {len(short)} of {len(battles)} "
                         f"cells do not (first: team {team} against opponent {opponent} has {found} battles)")


def label_games(rows, teams, opponents, source):
    """({team: {opponent: (game-0 score, game-1 score)}}, the evidence rows of those games). The two games are the
    cell's two lowest game indices with a result (`first_two`). Raises when any cell lacks two."""
    scores = game_scores(rows)
    pairs, used, missing = {}, [], 0
    for team in teams:
        pairs[team] = {}
        for opponent in opponents:
            pairs[team][opponent] = first_two(scores, team, opponent)
            played = rows.get((min(team, opponent), max(team, opponent)), {})
            if pairs[team][opponent] is None: missing += 1
            else: used += [played[game] for game in sorted(played)[:2]]
    if missing:
        raise ValueError(f"{source}: {missing} cells lack two finished games in the evidence files")
    return pairs, used


def read_label_set(database, policy_id, teams, opponents):
    """One label set, read-only: its cells (exactly 2 battles each for every team against every opponent) and the
    game-0 and game-1 scores from the evidence folders its batch notes name."""
    import matchup_db as M
    source = f"{database}:{policy_id}"
    con = open_read_only(database)
    try:
        policy = con.execute("SELECT row_policy FROM policy WHERE policy_id=?", (policy_id,)).fetchone()
        if policy is None: raise ValueError(f"{source}: no such policy")
        records = M.battle_records(con, policy_id, teams, opponents)
        folders = evidence_folders(con, policy_id)
    finally:
        con.close()
    require_complete_cells(records, teams, opponents, source)
    pairs, used = label_games(rust_game_rows(folders), teams, opponents, source)
    differs = sum(1 for team in teams for opponent in opponents
                  if sum(pairs[team][opponent]) != records[(team, opponent)][0] + 0.5 * records[(team, opponent)][2])
    return {"database": str(database), "policy_id": policy_id, "row_policy": policy[0], "evidence_folders": folders,
            "records": records, "pairs": pairs, "games": used, "cells_where_evidence_differs_from_database": differs}


def describe_label_set(label_set, teams, opponents):
    def middle(key):
        values = [game[key] for game in label_set["games"] if game.get(key) is not None]
        return {"battles": len(values), "mean": float(np.mean(values)) if values else None,
                "median": float(np.median(values)) if values else None}
    keep = ("database", "policy_id", "row_policy", "evidence_folders", "cells_where_evidence_differs_from_database")
    return {**{key: label_set[key] for key in keep}, "teams": len(teams), "cells": len(teams) * len(opponents),
            "turns_per_battle": middle("turns"), "seconds_per_battle": middle("seconds")}


def label_arrays(label_set, teams, opponents):
    """(labels [teams], halves [teams, 2]) over `opponents`, in `teams` order."""
    pooled = labels(label_set["records"], teams, opponents)
    halves = team_halves(label_set["pairs"], opponents)
    return np.array([pooled[team] for team in teams]), np.array([halves[team] for team in teams])


def opponent_sets(saved):
    training, validation = saved["training_opponents"], saved["validation_opponents"]
    return {"training_opponents": training, "all_opponents": training + validation, "validation_opponents": validation}


def floor_check(reference, floor, saved, teams, draws):
    sets, measures = opponent_sets(saved), {}
    for key, opponents in sets.items():
        floor_labels, floor_halves = label_arrays(floor, teams, opponents)
        reference_labels, reference_halves = label_arrays(reference, teams, opponents)
        measures[key] = floor_bootstrap(floor_labels, reference_labels, floor_halves, reference_halves, draws)
    per_set = {key: {"opponents": len(sets[key]), **measures[key]} for key in sets}
    gate = measures["training_opponents"]
    void = floor_is_void(gate["noise_corrected_correlation"]["ci95"], gate["mean_floor_minus_reference"]["ci95"])
    return {"void": void, "rule": FLOOR_RULE, "noise_corrected_correlation": gate["noise_corrected_correlation"],
            "mean_floor_minus_reference": gate["mean_floor_minus_reference"], "opponent_sets": per_set}


def arm_comparison(arm, floor, reference, saved, teams, draws, comparison_only=False):
    """One arm's measures on every opponent set. The #653 rule's outcome is the arm's adoption `verdict`, unless
    the arm is comparison-only: then it sits under `rule_outcome_for_comparison_only` and no verdict is given."""
    per_set, gate = {}, {}
    for key, opponents in opponent_sets(saved).items():
        (arm_labels, arm_halves), (floor_labels, floor_halves), (reference_labels, reference_halves) = (
            label_arrays(label_set, teams, opponents) for label_set in (arm, floor, reference))
        gainers, losers = movers(arm_labels, reference_labels, teams)
        floor_gainers, floor_losers = movers(arm_labels, floor_labels, teams)
        measures = bootstrap_statistics(arm_labels, floor_labels, reference_labels, arm_halves, floor_halves,
                                        reference_halves, teams, draws)
        if key == "training_opponents": gate = measures
        per_set[key] = {"opponents": len(opponents), **measures,
                        "elite_cut_crossing_teams": {
                            "arm_against_reference": crossing_teams(arm_labels, reference_labels, teams),
                            "floor_against_reference": crossing_teams(floor_labels, reference_labels, teams)},
                        "biggest_gainers_against_reference": gainers, "biggest_losers_against_reference": losers,
                        "biggest_gainers_against_floor": floor_gainers, "biggest_losers_against_floor": floor_losers}
    rule_outcome = verdict(gate["pearson_gap"]["ci95"], gate["mean_shift"]["ci95"])
    return {("rule_outcome_for_comparison_only" if comparison_only else "verdict"): rule_outcome,
            "eligible_for_adoption_verdict": not comparison_only,
            "elite_cut_flag": elite_cut_flag(gate["elite_cut_crossings_gap"]["ci95"]), "opponent_sets": per_set}


def compare_summary_lines(report):
    check = report["floor_check"]
    lines = [f"Floor check, fresh re-label against the reference: noise-corrected correlation "
             f"{fmt(check['noise_corrected_correlation']['estimate'])}{ci(check['noise_corrected_correlation']['ci95'])}, "
             f"mean label difference {fmt(check['mean_floor_minus_reference']['estimate'], 4)}"
             f"{ci(check['mean_floor_minus_reference']['ci95'], 4)}: {'VOID' if check['void'] else 'passes'}"]
    for name, arm in report.get("arms", {}).items():
        gate = arm["opponent_sets"]["training_opponents"]
        lines.append(f"{name}: Pearson gap {fmt(gate['pearson_gap']['estimate'])}{ci(gate['pearson_gap']['ci95'])}, "
                     f"mean shift against the floor {fmt(gate['mean_shift']['estimate'], 4)}"
                     f"{ci(gate['mean_shift']['ci95'], 4)}: "
                     + (arm["verdict"] if arm["eligible_for_adoption_verdict"] else
                        f"{arm['rule_outcome_for_comparison_only']} (comparison only, no adoption verdict)")
                     + (", elite-cut crossings flagged" if arm["elite_cut_flag"] else ""))
    return lines


def run_compare(a):
    """`compare`: floor check, then each arm's verdict, written to --out. Opens every database read-only and never
    calls matchup_db.connect. Exits 1 when the floor check is void, before any arm is read."""
    arms = [parse_arm(text) for text in a.arm]
    if a.floor_only and arms: raise ValueError("--floor-only compares the floor with the reference; drop --arm")
    arm_names = {name for name, _, _ in arms}
    for name in a.comparison_only:
        if name not in arm_names: raise ValueError(f"--comparison-only {name} is not an --arm name")
    saved = json.loads(Path(a.teams).read_text())
    teams = sorted(saved["team_ids"])
    opponents = opponent_sets(saved)["all_opponents"]
    reference = read_label_set(*parse_label_source(a.reference), teams, opponents)
    floor = read_label_set(*parse_label_source(a.floor), teams, opponents)
    draws = bootstrap_indices(len(teams), a.boot, a.boot_seed)
    report = {"issue": 653, "mode": "floor check only" if a.floor_only else "floor check and arms",
              "teams_file": str(a.teams), "teams": len(teams),
              "training_opponents": len(saved["training_opponents"]),
              "validation_opponents": len(saved["validation_opponents"]),
              "bootstrap": {"resamples": a.boot, "seed": a.boot_seed, "unit": "team", "paired": True,
                            "interval": "2.5th to 97.5th percentile of the defined resamples"},
              "elite_cut": ELITE_CUT, "top_teams": TOP_TEAMS, "verdict_rule": VERDICT_RULE,
              "label_sets": {"reference": describe_label_set(reference, teams, opponents),
                             "floor": describe_label_set(floor, teams, opponents)},
              "floor_check": floor_check(reference, floor, saved, teams, draws)}
    if not a.floor_only and not report["floor_check"]["void"]:
        arm_sets = {name: read_label_set(database, policy_id, teams, opponents) for name, database, policy_id in arms}
        report["label_sets"]["arms"] = {name: describe_label_set(label_set, teams, opponents)
                                        for name, label_set in arm_sets.items()}
        report["arms"] = {name: arm_comparison(label_set, floor, reference, saved, teams, draws,
                                               comparison_only=name in a.comparison_only)
                          for name, label_set in arm_sets.items()}
    out = Path(a.compare_out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print("\n".join(compare_summary_lines(report)), flush=True)
    if report["floor_check"]["void"]: raise SystemExit(1)
    return report


def add_compare_parser(sub):
    compare_parser = sub.add_parser("compare", help="issue #653: compare re-labels with the reference labels "
                                                    "(read-only)")
    compare_parser.add_argument("--reference", required=True, metavar="DB:POLICY", help="the stored labels (policy 11)")
    compare_parser.add_argument("--floor", required=True, metavar="DB:POLICY", help="fresh re-label with today's search")
    compare_parser.add_argument("--arm", action="append", default=[], metavar="NAME=DB:POLICY",
                                help="a re-label to judge")
    compare_parser.add_argument("--comparison-only", action="append", default=[], metavar="NAME",
                                help="an --arm to measure without an adoption verdict; the rule's outcome is "
                                     "reported as rule_outcome_for_comparison_only (repeatable)")
    compare_parser.add_argument("--floor-only", action="store_true", help="write the floor check only; exit 1 when void")
    compare_parser.add_argument("--teams", required=True, help="pilot_teams.json: team ids and the opponent split")
    compare_parser.add_argument("--boot", type=int, default=2000, help="paired bootstrap resamples of the teams")
    compare_parser.add_argument("--boot-seed", type=int, default=20261209)
    compare_parser.add_argument("--out", dest="compare_out", required=True, help="JSON file to write")


# ---------------------------------------------------------------- command line
def main(argv=None):
    import matchup_db as M
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default=str(M.DEFAULT_DB))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n", type=int, default=N_TEAMS, help="teams in the draw (default %(default)s)")
    ap.add_argument("--extends", help="pilot_teams.json of a smaller same-seed draw; battle only the teams it lacks")
    search = ap.add_argument_group("Foul Play search (issues #653, #712); defaults use 10,000 turns, leads-first preview, lazy expansion, early stop")
    search.add_argument("--iterations", type=int, default=ITERATIONS, help="search iterations per turn (%(default)s)")
    search.add_argument("--preview-iterations", type=int, help="Team Preview iterations (disables leads-first unless --preview-leads-first is also set)")
    search.add_argument("--preview-leads-first", action=argparse.BooleanOptionalAction, default=None,
                        help="choose the two leads, then the back two (default: enabled unless --preview-iterations is set)")
    search.add_argument("--preview-lead-iters", type=int, help="leads-first lead stage (engine default 2,500)")
    search.add_argument("--preview-back-iters", type=int, help="leads-first back stage (engine default 500)")
    search.add_argument("--lazy-expand", action=argparse.BooleanOptionalAction, default=None,
                        help="expand search nodes lazily (default: enabled; pass --no-lazy-expand for legacy eager runs)")
    ap.add_argument("--battle-seed", type=int, default=SEED,
                    help="sets only the battle seed (default %(default)s); the team draw and the split-half "
                         "bootstrap stay on 447 (compare has its own --boot-seed)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sample", "smoke", "battle-meta", "bc-topup", "battle-pilot", "policy"): sub.add_parser(name)
    rp = sub.add_parser("report"); rp.add_argument("part", choices=("meta", "pilot"))
    add_compare_parser(sub)
    a = ap.parse_args(argv)
    if a.cmd == "compare":                  # before connect: compare only reads, and never touches --db
        run_compare(a)
    else:
        run_pilot_command(a)


def run_pilot_command(a):
    """Every subcommand but `compare`: they open --db with matchup_db.connect."""
    import matchup_db as M
    import rust_matchup_runner as R
    search = R.resolve_search_options(
        RUST_POLICY,
        preview_iterations=a.preview_iterations,
        preview_leads_first=a.preview_leads_first,
        preview_lead_iters=a.preview_lead_iters,
        preview_back_iters=a.preview_back_iters,
        lazy_expand=a.lazy_expand,
    )
    R.search_options(RUST_POLICY, a.iterations, **search)     # a bad combination fails before --db is opened
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    con = M.connect(a.db)
    saved = sample(con, out, a.n, extends=a.extends)
    meta = saved["training_opponents"] + saved["validation_opponents"]
    say = lambda m: print(f"{time.strftime('%m-%d %H:%M')} {m}", flush=True)
    if a.cmd == "sample":
        say(f"{saved['n']} pilot teams from {saved['population']:,}, seed {saved['seed']}: {out / 'pilot_teams.json'}")
        return
    if a.cmd == "smoke":
        last = smoke(con, sorted(meta), out / "smoke", iterations=a.iterations, battle_seed=a.battle_seed, **search)
        say(f"smoke passed: {json.dumps(last)}")
        return
    runner = rust_runner(a.workers, a.iterations, **search)
    pid = runner.register(con)
    pinned = out / "policy_id"
    if pinned.exists() and int(pinned.read_text()) != pid:
        raise SystemExit(f"the Rust inputs changed: policy {pid} now, {pinned.read_text().strip()} when this run began")
    pinned.write_text(f"{pid}\n")
    if a.cmd == "policy":
        say(f"{LABELER} policy_id {pid}")
    elif a.cmd == "battle-meta":
        say(f"meta x meta: {battle_meta(con, runner, sorted(meta), pid, battle_seed=a.battle_seed)} battles run")
    elif a.cmd == "bc-topup":
        say(f"behaviour-cloning top-up: {bc_topup(con, saved['team_ids'], meta)} battles run")
    elif a.cmd == "battle-pilot":
        pilot = battle_pilot(con, runner, saved["team_ids"], meta, pid, log=say, battle_seed=a.battle_seed)
        say(f"pilot teams: {pilot} battles run")
    elif a.cmd == "report":
        r = report_meta(con, pid, sorted(meta)) if a.part == "meta" else report_pilot(con, pid, saved)
        (out / f"report_{a.part}.json").write_text(json.dumps(r, indent=1) + "\n")
        page = out / "figure" / f"{a.part}.html"
        (meta_figure if a.part == "meta" else pilot_figure)(r, page)
        url = os.environ.get("FP_FIGURE_URL")
        md = (meta_markdown if a.part == "meta" else pilot_markdown)(r, url)
        (out / f"post_{a.part}.md").write_text(md)
        print(md)


if __name__ == "__main__":
    main()
