"""Build the Gen 9 VGC 2024 Regulation F 50-team meta opponent sample (`meta50_sample`),
EV/IV spreads dataset, and separate SQLite matchup database (`~/vgc-data/matchup_regf.sqlite`).

Reads the 466 verified EV pastes from cameronangliss/vgc-bench@72057ce1 (`teams/reg_f`),
validates every canonical paste via local Pokémon Showdown (`gen9vgc2024regf`), selects a
deterministic 50-team opponent sample (`meta50_sample`) uniformly without replacement over unique
6-species compositions and strictly disjoint from OLMo 2 / OLMo 3 Probe 2A (the 2-shot Showdown
paste completion benchmark from #521) prompts and exemplars, exports the leak-free EV/IV/nature/
Tera spreads dataset (excluding all 50 opponent compositions), and populates
`~/vgc-data/matchup_regf.sqlite` without touching `matchup_regmb.sqlite`.

`--regulation TAG` (repeatable, or `all`) does the same for any regulation in
`code/data/regulations.json` from its folder of the same pinned commit: it also exports the regulation's
dex, and writes everything under `~/vgc-data/regulations/TAG/` plus `~/vgc-data/matchup_TAG.sqlite`.

Usage:
  python3 code/scripts/build_regf_matchup_db.py                     # Regulation F
  python3 code/scripts/build_regf_matchup_db.py --regulation regg   # Regulation G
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
import regulations
from showdown_validator import Validator

REGF_FORMAT = "gen9vgc2024regf"
META_SET_NAME = "meta50_sample"
SOURCE_REPO = "cameronangliss/vgc-bench"
SOURCE_COMMIT = "72057ce14bf28e88dd7250bd26a8bc520a4098d3"
DEFAULT_POOL = Path.home() / "vgc-data" / "olmo_trace_520" / "reg_f_teams"
DEFAULT_POOL_ROOT = Path.home() / "vgc-data" / "vgc_bench_teams_72057ce1" / "teams"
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


def build_regf_spreads_table(records, excluded_meta_records, runtime=RUNTIME, format_id=REGF_FORMAT,
                             label="Gen 9 VGC 2024 Regulation F", set_name=META_SET_NAME):
    """EV + non-31 IV + nature + Tera Type spread table for Foul Play, excluding every opponent
    composition in the meta sample so a foe's exact spread is never looked up. In Champions formats
    `evs` holds Stat Points."""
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
            f"{kept} verified {label} {'Stat Points' if 'champions' in format_id else 'EV'} teams from {SOURCE_REPO}@{SOURCE_COMMIT[:8]}, "
            f"{len(excluded_ids)} {set_name} opponent compositions left out"
        ),
        "_format": format_id,
        "_excluded": {
            set_name: excluded_ids,
            "rule": f"pool teams whose six species match any {label.replace('Gen 9 VGC 2024 ', '')} {set_name} opponent team",
        },
        **dict(sorted(table.items())),
    }


def check_regf_spreads(spreads_path=DEFAULT_SPREADS_JSON, meta_path=DEFAULT_META_JSON, format_id=REGF_FORMAT,
                       set_name=META_SET_NAME):
    """Verify a regulation's spreads JSON (default: Regulation F) matches its format and excludes
    every opponent in its meta opponent sample."""
    spreads = json.loads(Path(spreads_path).read_text())
    if spreads.get("_format") != format_id:
        raise ValueError(f"spreads {spreads_path} has _format={spreads.get('_format')!r}, expected {format_id!r}")
    meta_path = Path(meta_path)
    if not meta_path.exists():
        raise FileNotFoundError(f"{format_id} opponent sample JSON not found: {meta_path}")
    meta = json.loads(meta_path.read_text())
    want_ids = {t["id"] for t in meta.get("teams", [])}
    excluded = set((spreads.get("_excluded") or {}).get(set_name) or [])
    missing = sorted(want_ids - excluded)
    if missing:
        raise ValueError(
            f"spreads {spreads_path} did not exclude {len(missing)} {set_name} opponent(s): {missing[:5]}"
        )
    return True


def _load_pool_records(pool_dir):
    files = sorted(Path(pool_dir).rglob("*.txt"), key=_team_sort_key)
    if not files:
        raise FileNotFoundError(f"no team pastes found in {pool_dir}")
    records = []
    seen = {}
    for f in files:
        raw = f.read_text()
        if f.stem in seen:  # a pool folder repeats some of its teams under featured/
            if seen[f.stem] != raw:
                raise ValueError(f"two different teams in {pool_dir} are both named {f.stem}; team ids must be unique")
            continue
        seen[f.stem] = raw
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


def _seed_regf_db(db_path, records, meta_selected, validate=True, format_id=REGF_FORMAT, set_name=META_SET_NAME,
                  source_label="VGC 2024 Reg F", year="2024"):
    db_path = Path(db_path)
    if db_path.name == "matchup_regmb.sqlite":
        raise ValueError(f"Refusing to write {format_id} data into matchup_regmb.sqlite")
    con = M.connect(db_path, format_id=format_id)
    val = Validator() if validate else None
    new_teams = dup_files = 0
    try:
        with con:
            con.execute("DELETE FROM team_set WHERE set_name IN ('top50', ?)", (set_name,))
            id_to_tid = {}
            for r in records:
                tid, created = M.add_team(
                    con, r["paste"], f"{SOURCE_REPO}@{SOURCE_COMMIT[:8]}", val, format_id=format_id
                )
                new_teams += int(created)
                dup_files += int(not created)
                id_to_tid[r["id"]] = tid
                con.execute(
                    "INSERT OR REPLACE INTO team_source VALUES (?,?,?,?,?,?,?)",
                    ("vgc-bench", r["id"], tid, r["path"], source_label, None, year),
                )
            for r in meta_selected:
                con.execute(
                    "INSERT INTO team_set VALUES (?, ?, 1) "
                    "ON CONFLICT (set_name, team_id) DO UPDATE SET weight = weight + 1",
                    (set_name, id_to_tid[r["id"]]),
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


def build_regulation(tag, pool_root=DEFAULT_POOL_ROOT, seed=SEED, validate=True):
    """Dex, opponent sample, spreads and matchup database for one regulation of `code/data/regulations.json`."""
    entry = regulations.load()[tag]
    reg = regulations.by_format(entry["format"])
    fmt, set_name = reg["format"], reg["set_name"]
    reg["dex"].parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["node", str(HERE / "export_regulation_dex.cjs"), "--format", fmt, "--out", str(reg["dex"])],
                   env={**os.environ, "SHOWDOWN_RUNTIME": str(RUNTIME)}, check=True, capture_output=True, text=True)
    records = _load_pool_records(Path(pool_root) / reg["pool"])
    selected = select_regf_meta_opponents(records, set(), n=reg["meta_size"], seed=seed)
    reg["meta"].write_text(json.dumps({
        "format": fmt, "set_name": set_name, "source_repo": SOURCE_REPO, "source_commit": SOURCE_COMMIT,
        "pool_team_count": len(records), "meta_team_count": len(selected), "seed": seed,
        "selection_rule": f"Uniform deterministic sample without replacement over unique 6-species compositions in "
                          f"vgc-bench@{SOURCE_COMMIT[:8]} teams/{reg['pool']} (unranked and unweighted)",
        "teams": [{k: r[k] for k in ("id", "canon_hash", "species_key", "species")} for r in selected],
    }, indent=2) + "\n")
    table = build_regf_spreads_table(records, selected, format_id=fmt, label=reg["name"], set_name=set_name)
    reg["spreads"].write_text(json.dumps(table, indent=0) + "\n")
    new, dup, invalid, _ = _seed_regf_db(reg["db"], records, selected, validate=validate, format_id=fmt,
                                         set_name=set_name, source_label=reg["name"], year=reg["year"])
    con = M.connect(reg["db"], format_id=fmt)
    sampled_illegal = con.execute("SELECT COUNT(*) FROM team JOIN team_set USING (team_id) WHERE set_name = ? "
                                  "AND legal = 0", (set_name,)).fetchone()[0]
    con.close()
    if sampled_illegal:
        raise ValueError(f"{reg['name']}: {sampled_illegal} sampled opponent(s) are illegal in {fmt}")
    foe_species = {_norm(s) for r in selected for s in r["species"]}
    return {"regulation": reg["name"], "format": fmt, "db": str(reg["db"]), "pool_files": len(records),
            "new_teams": new, "duplicate_files": dup, "illegal_teams": invalid, "set_name": set_name, "meta_opponents": len(selected),
            "spread_species": len(table) - 3, "opponent_species": len(foe_species),
            "opponent_species_without_spreads": len(foe_species - set(table))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--regulation", action="append", choices=[*regulations.load(), "all"],
                    help="build this regulation of code/data/regulations.json instead of Regulation F (repeatable)")
    ap.add_argument("--pool-root", type=Path, default=DEFAULT_POOL_ROOT, help="vgc-bench teams/ folder, for --regulation")
    ap.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--meta-out", type=Path, default=DEFAULT_META_JSON)
    ap.add_argument("--spreads-out", type=Path, default=DEFAULT_SPREADS_JSON)
    ap.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    ap.add_argument("--meta-size", type=int, default=META_SIZE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args(argv)
    if args.regulation:
        tags = list(regulations.load()) if "all" in args.regulation else args.regulation
        for tag in tags:
            print(json.dumps(build_regulation(tag, args.pool_root, seed=args.seed, validate=not args.no_validate)), flush=True)
        return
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
