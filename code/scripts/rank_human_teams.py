r"""Rank every human-made Regulation M-B team by a full round robin under Foul Play.

    python scripts/rank_human_teams.py build  --db DB          # private database: the VGCPastes teams, no battles
    python scripts/rank_human_teams.py battle --db DB --passes 4 [--teams N]
    python scripts/rank_human_teams.py report --db DB --out ranking.json
    python scripts/rank_human_teams.py counter --db NEW_DB --target TEAM_ID --out counters.json   # in a fresh `build` database
    python scripts/rank_human_teams.py swap --db NEW_DB --target TEAM_ID --team-a ID --team-b ID --out swap.json
    python scripts/rank_human_teams.py versus --db NEW_DB --target TEAM_ID --pastes teams.json --games 4000 --out versus.json

Each pass plays --per-pass (default 1) shuffled-slot battles per pair of teams, so passes 1-2 and 3-4 are two independent
halves. The battles stay in their own database because the 50 held-out teams (ranks 51-100) are battled
here: this ranking describes human teams and must never pick a search candidate or label training data.

`report` ranks the same battles four ways: Alpha-Rank (OpenSpiel, infinite-alpha, one population;
Omidshafiei et al. 2019), mean win rate over all other teams, Bradley-Terry strength (choix;
Maystre & Grossglauser 2015), and Glicko-2 rating with per-team rating deviation across the round-robin passes
(pyglicko2; Glickman 2012). It needs packages the other commands do not (OpenSpiel's Alpha-Rank module imports
matplotlib and networkx):

    uv run --no-project --python 3.12 --with open_spiel==2.0.2 --with choix==0.5.0 --with pyglicko2==0.0.1a2 \
        --with matplotlib --with networkx --with scipy python scripts/rank_human_teams.py report --db DB --out ranking.json
"""
import argparse
import json
import os
import random
import re
import sqlite3
import sys
from collections import Counter
from copy import copy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
SOURCE_DB = Path(os.environ.get("MATCHUP_DB", Path.home() / "vgc-data" / "matchup_regmb.sqlite"))
ROWS_PER_CHUNK = 25          # rows handed to one runner call; keeps the game list small in memory
INF_ALPHA_EPS = 0.01         # OpenSpiel's inf_alpha_eps default
PRIVATE_DB_META = "private_human_ranking"
SEED_META = "experiment_seed"


def human_team_ids(con):
    return [t for (t,) in con.execute(
        "SELECT DISTINCT s.team_id FROM team_source s JOIN team t USING (team_id) "
        "WHERE s.source='vgcpastes' AND t.legal=1 ORDER BY s.team_id")]


def build(db, only=None, seed=None):
    import matchup_db as M
    if Path(db).resolve() == SOURCE_DB.resolve():
        raise SystemExit(f"build: refusing to overwrite source database {SOURCE_DB}")
    src = sqlite3.connect(f"{SOURCE_DB.resolve().as_uri()}?mode=ro", uri=True)
    ids = human_team_ids(src)
    src.close()
    if only:
        if unknown := sorted(set(only) - set(ids)):
            raise SystemExit(f"build: not human-made teams: {unknown}")
        ids = only
    summary = M.subset(SOURCE_DB, ids, [] if only else ["top50"], db)
    exp_seed = int(seed) if seed is not None else (int.from_bytes(os.urandom(4), "big") % (2**31 - 1) or 1)
    con = M.connect(db)
    with con:
        con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (PRIVATE_DB_META, "1"))
        con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (SEED_META, str(exp_seed)))
    con.close()
    summary["experiment_seed"] = exp_seed
    print(json.dumps(summary))


def require_private_db(db, seed):
    """Connect to a private ranking DB built by `build`, refusing the main cache or unstamped DBs."""
    import matchup_db as M
    resolved = Path(db).resolve()
    if resolved == SOURCE_DB.resolve():
        raise SystemExit(f"refusing to write to the main matchup database {SOURCE_DB}; create a private DB with `build`")
    if not resolved.exists():
        raise SystemExit(f"private database {db} does not exist; create it first with `build`")
    con = M.connect(db)
    meta = dict(con.execute("SELECT key, value FROM meta"))
    if meta.get(PRIVATE_DB_META) != "1":
        con.close()
        raise SystemExit(f"refusing to write to unstamped database {db}; create a private DB with `build`")
    if seed is not None:
        return con, int(seed)
    if SEED_META in meta:
        return con, int(meta[SEED_META])
    con.close()
    raise SystemExit(f"database {db} has no stored {SEED_META}; pass --seed explicitly")


def battle(db, passes, per_pass, n_teams, workers, seed):
    import matchup_db as M
    from rust_matchup_runner import RustMatchupRunner
    con, use_seed = require_private_db(db, seed)
    ids = human_team_ids(con)[:n_teams]
    runner = RustMatchupRunner(workers=workers, evidence_root=Path(db).parent / "evidence")
    pid = runner.register(con)
    pairs = len(ids) * (len(ids) - 1) // 2
    for k in range(1, passes + 1):
        for start in range(0, len(ids), ROWS_PER_CHUNK):
            rows = ids[start:start + ROWS_PER_CHUNK]
            # evaluation=True only lifts the held-out guard for the descriptive all-681 ranking in this private DB
            ran = M.ensure(con, pid, rows, ids[start:], per_cell=k * per_pass, seed=use_seed, runner=runner,
                           note=f"pass {k}", evaluation=True)
            print(f"pass {k}/{passes} rows {start + len(rows)}/{len(ids)} ran {ran}", flush=True)
        done = con.execute("SELECT COUNT(*) FROM cell WHERE policy_id=? AND battles>=?", (pid, k * per_pass)).fetchone()[0]
        if done < pairs:
            raise SystemExit(f"pass {k}: {done} of {pairs} pairs reached {k * per_pass} battles")
        print(f"PASS_DONE {k}", flush=True)


def counter(db, target, stages, workers, seed, out):
    """Find the open (non-held-out) human-made teams that beat `target`. Each stage (teams, battles) keeps the best
    teams of the stage before and plays them that many new battles; a stage is scored on its own battles only, so luck
    that got a team through one stage does not raise its next win rate."""
    import matchup_db as M
    from rust_matchup_runner import RustMatchupRunner
    con, use_seed = require_private_db(db, seed)
    heldout = M.heldout_ids(con)
    if target in heldout:
        raise SystemExit(f"counter: target team {target} is in the held-out evaluation set")
    ids = [t for t in human_team_ids(con) if t not in heldout]
    if target not in ids:
        raise SystemExit(f"counter: target team {target} is not a legal human-made team in {db}")
    runner = RustMatchupRunner(workers=workers, evidence_root=Path(db).parent / "evidence")
    pid = runner.register(con)
    left, total, result = [t for t in ids if t != target], 0, []
    info = dict(con.execute("SELECT team_id, species_key FROM team"))
    source = dict(con.execute("SELECT team_id, MIN(source_id) FROM team_source GROUP BY team_id"))
    for k, (keep, games) in enumerate(stages, 1):
        left = left[:keep]
        total += games
        M.ensure(con, pid, [target], left, per_cell=total, seed=use_seed, runner=runner, note=f"pass {k}", evaluation=False)
        points, battles = win_matrix(con, ids, [k], policy_id=pid)
        at, t = {x: i for i, x in enumerate(ids)}, ids.index(target)
        short = [x for x in left if battles[at[x], t] != games]
        if short:
            raise SystemExit(f"counter: stage {k}: {len(short)} teams did not play {games} battles: {short[:5]}")
        rate = {x: points[at[x], t] / games for x in left}
        tie_rng = random.Random(use_seed + k)
        tie_break = {x: tie_rng.random() for x in left}
        left = sorted(left, key=lambda x: (-rate[x], tie_break[x]))
        result.append({"battles_each": games, "teams": [{"team_id": x, "id": source[x], "species": info[x], "win_rate": rate[x]} for x in left]})
        print(f"STAGE_DONE {k}: {len(left)} teams, {games} battles each, best {source[left[0]]} {rate[left[0]]:.3f}", flush=True)
    Path(out).write_text(json.dumps({"target": {"team_id": target, "id": source[target], "species": info[target]},
                                     "seed": use_seed, "stages": result}, indent=1) + "\n")


def set_parts(slot_paste):
    """A pasted Pokémon split into the parts a player chooses: item, ability, spread (EVs/IVs/nature/Tera) and moves."""
    head, *lines = slot_paste.strip().split("\n")
    name, sep, item = head.partition(" @ ")
    moves = [x for x in lines if x.startswith("- ")]
    ability = [x for x in lines if x.startswith("Ability: ")]
    spread = [x for x in lines if x not in moves and x not in ability]
    return name, {"item": [item] if sep else [], "ability": ability, "spread": spread, "moves": moves}


def swap(db, target, team_a, team_b, games, workers, seed, out):
    """Why does team A beat `target` more often than team B, when both use the same six Pokémon? Every part in which
    they differ (one Pokémon's item, ability, spread or moves) is a two-level factor, and every legal non-held-out
    mixture of the two teams plays `games` battles, so each battle informs the effect of every part. Bit i of a
    mixture's number is set when part i comes from team B; a mixture that breaks a rule, such as the Item Clause,
    gets null."""
    import matchup_db as M
    from rust_matchup_runner import RustMatchupRunner
    con, use_seed = require_private_db(db, seed)
    heldout = M.heldout_ids(con)
    if bad := [t for t in (target, team_a, team_b) if t in heldout]:
        raise SystemExit(f"swap: held-out team(s) cannot be used in swap experiments: {bad}")
    paste = dict(con.execute("SELECT team_id, paste FROM team WHERE team_id IN (?,?)", (team_a, team_b)))
    a, b = (dict(set_parts(x) for x in paste[t].strip().split("\n\n")) for t in (team_a, team_b))
    if a.keys() != b.keys():
        raise SystemExit("swap: the two teams do not use the same six Pokémon")
    factors = [(name, part) for name in a for part in a[name] if a[name][part] != b[name][part]]
    print("factors", factors, flush=True)
    validator, ids = M.Validator(), {}
    for code in range(2 ** len(factors)):
        from_b = {f for i, f in enumerate(factors) if code >> i & 1}
        mix = {n: {p: (b if (n, p) in from_b else a)[n][p] for p in a[n]} for n in a}
        text = "\n\n".join(
            "\n".join([f"{n} @ {m['item'][0]}" if m["item"] else n, *m["ability"], *m["spread"], *m["moves"]])
            for n, m in mix.items()
        )
        ids[code], _ = M.add_team(con, text, "part_swap", validator)
    validator.close()
    if ids[0] != team_a or ids[2 ** len(factors) - 1] != team_b or len(set(ids.values())) != len(ids):
        raise SystemExit("swap: mixtures repeat or miss an original team")
    heldout = M.heldout_ids(con)
    legal = {t for (t,) in con.execute("SELECT team_id FROM team WHERE legal=1")} - heldout
    errors = Counter(e for t, e in con.execute("SELECT team_id, legal_error FROM team WHERE legal=0") if t in ids.values())
    ids = {code: t for code, t in ids.items() if t in legal}
    print(f"legal mixtures {len(ids)}; rules broken by the rest {dict(errors)}", flush=True)
    runner = RustMatchupRunner(workers=workers, evidence_root=Path(db).parent / "evidence")
    pid = runner.register(con)
    M.ensure(con, pid, [target], list(ids.values()), per_cell=games, seed=use_seed, runner=runner, note="pass 1", evaluation=False)
    points, battles = win_matrix(con, [target, *ids.values()], [1], policy_id=pid)
    if (battles[1:, 0] != games).any():
        raise SystemExit("swap: some mixtures did not play all their battles")
    rate = dict(zip(ids, (points[1:, 0] / games).tolist(), strict=True))
    Path(out).write_text(json.dumps({"target": target, "team_a": team_a, "team_b": team_b, "games_each": games, "seed": use_seed,
                                     "factors": [{"pokemon": n, "part": p, "a": a[n][p], "b": b[n][p]} for n, p in factors],
                                     "win_rate_by_mixture": [rate.get(code) for code in range(2 ** len(factors))]}, indent=1) + "\n")
    print(f"SWAP_DONE {len(ids)} mixtures, {games} battles each", flush=True)


def versus(db, target, pastes, games, workers, seed, out):
    """Play each named team in the JSON file `pastes` ({name: paste}) against `target`, `games` battles each."""
    import matchup_db as M
    from rust_matchup_runner import RustMatchupRunner
    con, use_seed = require_private_db(db, seed)
    validator = M.Validator()
    ids = {name: M.add_team(con, text, "versus", validator)[0] for name, text in json.loads(Path(pastes).read_text()).items()}
    validator.close()
    illegal = {n: e for n, t in ids.items() for e in con.execute("SELECT legal_error FROM team WHERE legal=0 AND team_id=?", (t,)).fetchone() or ()}
    if illegal or len(set(ids.values())) != len(ids):
        raise SystemExit(f"versus: teams are illegal or repeated: {illegal}")
    heldout = M.heldout_ids(con)
    if target in heldout or any(t in heldout for t in ids.values()):
        raise SystemExit("versus: held-out teams cannot be used in versus experiments")
    runner = RustMatchupRunner(workers=workers, evidence_root=Path(db).parent / "evidence")
    pid = runner.register(con)
    M.ensure(con, pid, [target], list(ids.values()), per_cell=games, seed=use_seed, runner=runner, note="pass 1", evaluation=False)
    points, battles = win_matrix(con, [target, *ids.values()], [1], policy_id=pid)
    if (battles[1:, 0] != games).any():
        raise SystemExit("versus: some teams did not play all their battles")
    result = {name: {"team_id": t, "win_rate": points[i, 0] / games} for i, (name, t) in enumerate(ids.items(), 1)}
    Path(out).write_text(json.dumps({"target": target, "games_each": games, "seed": use_seed, "teams": result}, indent=1) + "\n")
    print(json.dumps({n: round(v["win_rate"], 4) for n, v in result.items()}), flush=True)


def resolve_policy_id(con, policy_id=None):
    """Return the single policy_id present in contributions, or verify an explicit policy_id."""
    pids = [p for (p,) in con.execute(
        "SELECT DISTINCT b.policy_id FROM batch b JOIN contribution c USING (batch_id) ORDER BY b.policy_id")]
    if policy_id is not None:
        if policy_id not in pids:
            raise SystemExit(f"policy_id {policy_id} has no contributions (found {pids})")
        return int(policy_id)
    if len(pids) != 1:
        raise SystemExit(f"expected exactly 1 policy in contributions, found {pids}; pass --policy-id")
    return int(pids[0])


def win_matrix(con, ids, pass_numbers, policy_id=None):
    """(points, battles): points[i, j] = wins of team i over team j, a tie counting half."""
    pid = resolve_policy_id(con, policy_id)
    at = {t: i for i, t in enumerate(ids)}
    points, battles = np.zeros((len(ids), len(ids))), np.zeros((len(ids), len(ids)))
    for k in pass_numbers:
        for lo, hi, lw, hw, t, n in con.execute(
                "SELECT c.lo, c.hi, c.lo_wins, c.hi_wins, c.ties, c.battles FROM contribution c "
                "JOIN batch b USING (batch_id) WHERE b.policy_id=? AND b.note LIKE ?", (pid, f"pass {k};%")):
            if lo not in at or hi not in at:
                continue
            i, j = at[lo], at[hi]
            points[i, j] += lw + t / 2
            points[j, i] += hw + t / 2
            battles[i, j] += n
            battles[j, i] += n
    return points, battles


def alpha_rank(payoff):
    """Each team's Alpha-Rank score from OpenSpiel: one population, infinite-alpha."""
    from open_spiel.python.egt import alpharank  # ty: ignore[import-not-found]
    return alpharank.compute([payoff], use_inf_alpha=True, inf_alpha_eps=INF_ALPHA_EPS)[2]


def glicko_2(periods, tau=0.5):
    """Glicko-2 rating and rating deviation when each round-robin pass is one simultaneous rating period."""
    import pyglicko2 as G  # ty: ignore[import-not-found]
    players = [G.Player() for _ in range(len(periods[0][0]))]
    with G.system(tau):
        for points, battles in periods:
            before = [copy(p) for p in players]
            for i, player in enumerate(players):
                opps, outcomes = [], []
                for j, opp in enumerate(before):
                    n = round(float(battles[i, j]))
                    if i != j and n > 0:
                        twice = round(2 * float(points[i, j]))
                        wins, draws = twice // 2, twice % 2
                        opps.extend([opp] * n)
                        outcomes.extend([G.Outcome.WIN] * wins + [G.Outcome.DRAW] * draws + [G.Outcome.LOSS] * (n - wins - draws))
                player.update(opps, outcomes)
                if not opps:
                    player.RD = G.SCALE * player.φ
    return np.array([p.r for p in players]), np.array([p.RD for p in players])


def measures(periods):
    import choix  # ty: ignore[import-not-found]
    points, battles = sum(p for p, _ in periods), sum(b for _, b in periods)
    off = ~np.eye(len(points), dtype=bool)
    payoff = np.full(points.shape, 0.5)
    payoff[off] = points[off] / battles[off]
    glicko2, glicko2_rd = glicko_2(periods)
    return ({"alpha_rank": alpha_rank(payoff),
             "win_rate": (payoff.sum(1) - 0.5) / (len(points) - 1),
             "bradley_terry": choix.ilsr_pairwise_dense(points, alpha=1e-3),
             "glicko2": glicko2},
            glicko2_rd)


def ranks(x):
    """Competition ranks (1 = best; ties share the lowest rank number)."""
    from scipy.stats import rankdata
    return rankdata(-np.asarray(x, dtype=float), method="min").astype(int)


def correlation(a, b):
    """Tie-aware Spearman rank correlation using average ranks."""
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def top_k_set(x, k=10):
    """Deterministic top-k indices using stable descending sort."""
    return set(np.argsort(-np.asarray(x, dtype=float), kind="stable")[:k].tolist())


def report(db, out, policy_id=None):
    con = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True)
    ids = human_team_ids(con)
    pid = resolve_policy_id(con, policy_id)
    notes = [n for (n,) in con.execute(
        "SELECT DISTINCT b.note FROM batch b JOIN contribution c USING (batch_id) WHERE b.policy_id=?", (pid,))]
    passes = sorted({int(m.group(1)) for n in notes if (m := re.match(r"^pass (\d+);", n or ""))})
    if not passes:
        raise SystemExit(f"report: no 'pass K;' batches found for policy_id {pid}")
    periods = [win_matrix(con, ids, [p], policy_id=pid) for p in passes]
    off = ~np.eye(len(ids), dtype=bool)
    incomplete = [p for p, (_, b) in zip(passes, periods, strict=True) if b[off].min() < 1]
    if incomplete:
        raise SystemExit(f"report: incomplete round-robin pass(es) missing pair battles: {incomplete}")
    points, battles = sum(p for p, _ in periods), sum(b for _, b in periods)
    full, glicko2_rd = measures(periods)
    result = {"teams": len(ids), "policy_id": pid, "battles": int(battles.sum() / 2),
              "battles_per_pair": [int(battles[off].min()), int(battles[off].max())],
              "correlation_with_alpha_rank": {k: correlation(full["alpha_rank"], v) for k, v in full.items()},
              "correlation_with_win_rate": {k: correlation(full["win_rate"], v) for k, v in full.items()}}
    if len(passes) >= 2:
        half = len(passes) // 2
        (a, _), (b, _) = measures(periods[:half]), measures(periods[half:2 * half])
        result["half_vs_half"] = {k: {"rank_correlation": correlation(a[k], b[k]),
                                      "same_top_10": len(top_k_set(a[k], 10) & top_k_set(b[k], 10))}
                                  for k in full}
    info = {t: (sp, paste) for t, sp, paste in con.execute("SELECT team_id, species_key, paste FROM team")}
    sources = {}
    for t, sid, event, placement in con.execute("SELECT team_id, source_id, event, placement FROM team_source"):
        sources.setdefault(t, []).append({"id": sid, "event": event, "placement": placement})
    top50 = {t for (t,) in con.execute("SELECT team_id FROM team_set WHERE set_name='top50'")}
    order = {k: ranks(v) for k, v in full.items()}
    rows = [{"team_id": t, "species": info[t][0], "sources": sources.get(t, []), "top50": t in top50,
             **{k: float(v[i]) for k, v in full.items()}, "glicko2_rd": float(glicko2_rd[i]),
             **{f"{k}_rank": int(order[k][i]) for k in full},
             "matchups_won": int((points[i] > points[:, i]).sum()), "paste": info[t][1]} for i, t in enumerate(ids)]
    result["ranking"] = sorted(rows, key=lambda r: (r["alpha_rank_rank"], -r["alpha_rank"], r["team_id"]))
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "ranking"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("build", "battle", "report", "counter", "swap", "versus"))
    ap.add_argument("--db", required=True)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--target", type=int, help="counter: the team_id to beat")
    ap.add_argument("--team-a", type=int, help="swap: the team_id that does better against --target")
    ap.add_argument("--team-b", type=int, help="swap: a team with the same six Pokémon that does worse")
    ap.add_argument("--games", type=int, default=50, help="swap and versus: battles per team")
    ap.add_argument("--pastes", help="versus: JSON file of {name: paste}")
    ap.add_argument("--stages", default="680x20,20x200,5x1000", help="counter: teams kept x new battles each, per stage")
    ap.add_argument("--per-pass", type=int, default=1, help="battles per pair of teams in each pass")
    ap.add_argument("--team-ids", help="build: only these team_ids, comma-separated, for a deep round robin of a few teams")
    ap.add_argument("--teams", type=int, default=None, help="only the first N teams (smoke runs)")
    ap.add_argument("--policy-id", type=int, default=None, help="report: explicit policy_id if multiple policies exist")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=None, help="experiment seed (build generates a fresh seed if omitted; mutating commands reuse the DB's stored seed)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.db, [int(t) for t in a.team_ids.split(",")] if a.team_ids else None, seed=a.seed)
    elif a.cmd == "battle":
        battle(a.db, a.passes, a.per_pass, a.teams, a.workers, a.seed)
    elif a.cmd == "counter":
        if not a.target or not a.out:
            ap.error("counter needs --target and --out")
        counter(a.db, a.target, [tuple(map(int, s.split("x"))) for s in a.stages.split(",")], a.workers, a.seed, a.out)
    elif a.cmd == "swap":
        if not (a.target and a.team_a and a.team_b and a.out):
            ap.error("swap needs --target, --team-a, --team-b and --out")
        swap(a.db, a.target, a.team_a, a.team_b, a.games, a.workers, a.seed, a.out)
    elif a.cmd == "versus":
        if not (a.target and a.pastes and a.out):
            ap.error("versus needs --target, --pastes and --out")
        versus(a.db, a.target, a.pastes, a.games, a.workers, a.seed, a.out)
    else:
        report(a.db, a.out or ap.error("report needs --out"), policy_id=a.policy_id)


if __name__ == "__main__":
    main()
