"""Build the Gen 9 VGC 2024 Regulation F 50-team meta opponent sample (`meta50_sample`),
EV/IV spreads dataset, and separate SQLite matchup database (`~/vgc-data/matchup_regf.sqlite`).

Reads the 466 verified EV pastes from cameronangliss/vgc-bench@72057ce1 (`teams/reg_f`),
validates every canonical paste via local Pokémon Showdown (`gen9vgc2024regf`), selects a
deterministic 50-team opponent sample (`meta50_sample`) uniformly without replacement over unique
6-species compositions and strictly disjoint from OLMo 2 / OLMo 3 Probe 2A (the 2-shot Showdown
paste completion benchmark from #521) prompts and exemplars, exports the leak-free EV/IV/nature/
Tera spreads dataset (excluding all 50 opponent compositions), and populates
`~/vgc-data/matchup_regf.sqlite` without touching `matchup_regmb.sqlite`.

Usage:
  /tmp/vgc-pilot/.venv/bin/python code/scripts/build_regf_matchup_db.py
"""
import argparse
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
SRC = CODE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matchup_db as M
from showdown_validator import Validator

REGF_FORMAT = "gen9vgc2024regf"
META_SET_NAME = "meta50_sample"
SOURCE_REPO = "cameronangliss/vgc-bench"
SOURCE_COMMIT = "72057ce14bf28e88dd7250bd26a8bc520a4098d3"
DEFAULT_POOL = Path.home() / "vgc-data" / "olmo_trace_520" / "reg_f_teams"
DEFAULT_BENCHMARK = Path.home() / "vgc-data" / "olmo_sweep_521" / "benchmark_521.json"
DEFAULT_DB = Path.home() / "vgc-data" / "matchup_regf.sqlite"
DEFAULT_META_JSON = CODE / "data" / "regf-meta50-sample.json"
DEFAULT_SPREADS_JSON = CODE / "data" / "foul-play-doubles-regf-spreads.json"
RUNTIME = Path(os.environ.get("SHOWDOWN_RUNTIME", Path.home() / "vgc-data/battle-evaluations/runtime"))
SEED = 523
META_SIZE = 50
STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")


def _norm(s):
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


def _team_sort_key(path: Path):
    stem = path.stem
    num = "".join(ch for ch in stem if ch.isdigit())
    return (int(num) if num else 0, stem)


def import_pastes_showdown(pastes, runtime=RUNTIME):
    script = (
        "const {Teams}=require(require('path').join(process.argv[1],'dist/sim'));"
        "let d='';process.stdin.on('data',c=>d+=c).on('end',()=>{"
        "process.stdout.write(JSON.stringify(JSON.parse(d).map(p=>Teams.import(p)||[])))})"
    )
    out = subprocess.run(
        ["node", "-e", script, str(runtime)],
        input=json.dumps(pastes),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def load_probe_2a_excluded_ids(benchmark_path=DEFAULT_BENCHMARK):
    path = Path(benchmark_path)
    if not path.exists():
        return set()
    data = json.loads(path.read_text())
    excluded = set()
    for task in data.get("probe_2a_completion", []):
        if task.get("format") != REGF_FORMAT:
            continue
        if task.get("source_id"):
            excluded.add(task["source_id"])
        for eid in task.get("exemplar_ids") or []:
            excluded.add(eid)
    return excluded


def select_regf_meta_opponents(records, excluded_ids, n=META_SIZE, seed=SEED):
    """Deterministically sample n distinct 6-species compositions disjoint from OLMo 2 / OLMo 3
    Probe 2A (the 2-shot Showdown paste completion benchmark from #521) prompts and exemplars.

    Groups eligible teams by their 6-species composition so every chosen opponent has a unique
    lineup, then draws n compositions uniformly without replacement under a fixed seed (unranked
    and unweighted over unique compositions).
    """
    by_comp = {}
    for rec in records:
        if rec["id"] in excluded_ids:
            continue
        by_comp.setdefault(rec["species_key"], []).append(rec)
    eligible_comps = sorted(by_comp.keys())
    if len(eligible_comps) < n:
        raise ValueError(f"only {len(eligible_comps)} eligible distinct Reg F compositions, need {n}")
    rng = random.Random(seed)
    chosen_comps = rng.sample(eligible_comps, n)
    selected = []
    for comp in sorted(chosen_comps):
        candidates = sorted(by_comp[comp], key=lambda r: _team_sort_key(Path(r["id"])))
        selected.append(candidates[0])
    selected.sort(key=lambda r: _team_sort_key(Path(r["id"])))
    return selected


def _spread_row(s):
    evs = {k: int((s.get("evs") or {}).get(k, 0)) for k in STAT_KEYS}
    raw_ivs = s.get("ivs") or {}
    ivs = {k: int(raw_ivs[k]) for k in STAT_KEYS if k in raw_ivs and int(raw_ivs[k]) != 31}
    row = {
        "nature": s.get("nature") or "Serious",
        "item": s.get("item") or "",
        "teraType": s.get("teraType") or "",
        "evs": evs,
    }
    if ivs:
        row["ivs"] = ivs
    return row


def build_regf_spreads_table(records, excluded_meta_records, runtime=RUNTIME):
    """EV + non-31 IV + nature + Tera Type spread table for Foul Play Reg F, excluding every
    opponent composition in `meta50_sample` so a foe's exact spread is never looked up."""
    excluded_keys = {r["species_key"] for r in excluded_meta_records}
    excluded_ids = sorted(r["id"] for r in excluded_meta_records)
    kept_records = [r for r in records if r["species_key"] not in excluded_keys]
    imported = import_pastes_showdown([r["paste"] for r in kept_records], runtime=runtime)
    table = {}
    kept = 0
    for team in imported:
        if len(team) != 6:
            continue
        kept += 1
        for s in team:
            key = _norm(s["species"])
            row = _spread_row(s)
            rows = table.setdefault(key, [])
            match = next(
                (
                    r
                    for r in rows
                    if r["nature"] == row["nature"]
                    and r["item"] == row["item"]
                    and r["teraType"] == row["teraType"]
                    and r["evs"] == row["evs"]
                    and r.get("ivs") == row.get("ivs")
                ),
                None,
            )
            if match:
                match["count"] += 1
            else:
                rows.append({**row, "count": 1})
    return {
        "_source": (
            f"{kept} verified Gen 9 VGC 2024 Regulation F EV teams from {SOURCE_REPO}@{SOURCE_COMMIT[:8]}, "
            f"{len(excluded_ids)} {META_SET_NAME} opponent compositions left out"
        ),
        "_format": REGF_FORMAT,
        "_excluded": {
            META_SET_NAME: excluded_ids,
            "rule": f"pool teams whose six species match any Regulation F {META_SET_NAME} opponent team",
        },
        **dict(sorted(table.items())),
    }


def check_regf_spreads(spreads_path=DEFAULT_SPREADS_JSON, meta_path=DEFAULT_META_JSON):
    """Verify the Regulation F spreads JSON matches `gen9vgc2024regf` and excludes every
    opponent in the 50-team Regulation F meta opponent sample (`meta50_sample`)."""
    spreads = json.loads(Path(spreads_path).read_text())
    if spreads.get("_format") != REGF_FORMAT:
        raise ValueError(f"spreads {spreads_path} has _format={spreads.get('_format')!r}, expected {REGF_FORMAT!r}")
    meta_path = Path(meta_path)
    if not meta_path.exists():
        raise FileNotFoundError(f"Regulation F opponent sample JSON not found: {meta_path}")
    meta = json.loads(meta_path.read_text())
    want_ids = {t["id"] for t in meta.get("teams", [])}
    excluded = set((spreads.get("_excluded") or {}).get(META_SET_NAME) or [])
    missing = sorted(want_ids - excluded)
    if missing:
        raise ValueError(
            f"spreads {spreads_path} did not exclude {len(missing)} {META_SET_NAME} opponent(s): {missing[:5]}"
        )
    return True


def _load_pool_records(pool_dir):
    files = sorted(Path(pool_dir).glob("*.txt"), key=_team_sort_key)
    if not files:
        raise FileNotFoundError(f"no Reg F team pastes found in {pool_dir}")
    records = []
    for f in files:
        raw = f.read_text()
        canon = M.canonical_paste(raw)
        full_key, base_key = M.species_keys(canon)
        slots = M.canonical_slots(canon)
        records.append({
            "id": f.stem,
            "path": str(f),
            "paste": raw,
            "canon": canon,
            "canon_hash": M.canon_hash(canon),
            "species_key": full_key,
            "base_key": base_key,
            "species": [s["species"] for s in slots],
        })
    return records


def _seed_regf_db(db_path, records, meta_selected, validate=True):
    db_path = Path(db_path)
    if db_path.name == "matchup_regmb.sqlite":
        raise ValueError("Refusing to write Regulation F data into matchup_regmb.sqlite")
    con = M.connect(db_path, format_id=REGF_FORMAT)
    val = Validator() if validate else None
    new_teams = dup_files = 0
    try:
        with con:
            con.execute("DELETE FROM team_set WHERE set_name IN ('top50', ?)", (META_SET_NAME,))
            id_to_tid = {}
            for r in records:
                tid, created = M.add_team(
                    con, r["paste"], f"{SOURCE_REPO}@{SOURCE_COMMIT[:8]}", val, format_id=REGF_FORMAT
                )
                new_teams += int(created)
                dup_files += int(not created)
                id_to_tid[r["id"]] = tid
                con.execute(
                    "INSERT OR REPLACE INTO team_source VALUES (?,?,?,?,?,?,?)",
                    ("vgc-bench", r["id"], tid, r["path"], "VGC 2024 Reg F", None, "2024"),
                )
            for r in meta_selected:
                con.execute(
                    "INSERT INTO team_set VALUES (?, ?, 1) "
                    "ON CONFLICT (set_name, team_id) DO UPDATE SET weight = weight + 1",
                    (META_SET_NAME, id_to_tid[r["id"]]),
                )
        invalid = con.execute("SELECT COUNT(*) FROM team WHERE legal=0").fetchone()[0]
        db_stats = M.stats(con)
    finally:
        if val is not None:
            val.close()
        con.close()
    return new_teams, dup_files, invalid, db_stats


def build_all(
    pool_dir=DEFAULT_POOL,
    db_path=DEFAULT_DB,
    meta_out=DEFAULT_META_JSON,
    spreads_out=DEFAULT_SPREADS_JSON,
    benchmark_path=DEFAULT_BENCHMARK,
    validate=True,
    meta_size=META_SIZE,
    seed=SEED,
):
    records = _load_pool_records(pool_dir)
    excluded_probe2a = load_probe_2a_excluded_ids(benchmark_path)
    meta_selected = select_regf_meta_opponents(records, excluded_probe2a, n=meta_size, seed=seed)

    sp_counts = Counter(sp for r in meta_selected for sp in r["species"])
    meta_payload = {
        "format": REGF_FORMAT,
        "set_name": META_SET_NAME,
        "source_repo": SOURCE_REPO,
        "source_commit": SOURCE_COMMIT,
        "pool_team_count": len(records),
        "meta_team_count": len(meta_selected),
        "seed": seed,
        "selection_rule": (
            "Uniform deterministic sample without replacement over unique 6-species compositions "
            "in vgc-bench@72057ce1 teams/reg_f (unranked and unweighted across compositions), "
            "strictly excluding OLMo 2 / OLMo 3 Probe 2A (the 2-shot Showdown paste completion "
            "benchmark from #521) source teams and exemplars."
        ),
        "excluded_probe_2a_ids": sorted(excluded_probe2a),
        "top_species_in_sample": dict(sp_counts.most_common(20)),
        "teams": [
            {
                "id": r["id"],
                "canon_hash": r["canon_hash"],
                "species_key": r["species_key"],
                "species": r["species"],
            }
            for r in meta_selected
        ],
    }
    meta_out = Path(meta_out)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(meta_payload, indent=2) + "\n")

    spreads_table = build_regf_spreads_table(records, meta_selected)
    spreads_out = Path(spreads_out)
    spreads_out.parent.mkdir(parents=True, exist_ok=True)
    spreads_out.write_text(json.dumps(spreads_table, indent=0) + "\n")

    new_teams, dup_files, invalid, db_stats = _seed_regf_db(db_path, records, meta_selected, validate=validate)
    return {
        "format": REGF_FORMAT,
        "set_name": META_SET_NAME,
        "db": str(db_path),
        "meta_json": str(meta_out),
        "spreads_json": str(spreads_out),
        "pool_files": len(records),
        "new_teams": new_teams,
        "duplicate_files": dup_files,
        "invalid_teams": invalid,
        "meta_opponents": len(meta_selected),
        "spreads_species": len(spreads_table) - 3,
        "excluded_probe_2a": len(excluded_probe2a),
        "db_stats": db_stats,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--meta-out", type=Path, default=DEFAULT_META_JSON)
    ap.add_argument("--spreads-out", type=Path, default=DEFAULT_SPREADS_JSON)
    ap.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    ap.add_argument("--meta-size", type=int, default=META_SIZE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args(argv)
    summary = build_all(
        pool_dir=args.pool,
        db_path=args.db,
        meta_out=args.meta_out,
        spreads_out=args.spreads_out,
        benchmark_path=args.benchmark,
        validate=not args.no_validate,
        meta_size=args.meta_size,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
