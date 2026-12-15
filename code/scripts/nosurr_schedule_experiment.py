"""Compare corpus-free uniform legal mutation schedules for No surrogate, random mutation (issue #645, map #497).

Stages:
  preflight  Verify 500 pilot teams (Foul Play policy 15 labels), 49 top-50 opponents, 8x8 bin edges, and that
             the live engine, dex, spreads, agent and runtime hash to the battle policy (--policy-id, default 15;
             looked up, never inserted).
  prescreen  Battle-free 5-seed x 10-round x 32-child screen across the 13 schedule variants, scored by the
             species-bound ridge surrogate fitted on the pilot labels.
  battle     Resumable real Foul Play (default policy_id=15) 10x32 runs for shortlisted schedules (1 battle/opponent).
  verify     4-battle fresh deep evaluation of each shortlisted run's top-8 distinct discovered line-ups.
  figures    Render interactive ECharts HTML figures (pre-screen and/or real Foul Play results).

Example:
  /tmp/vgc-pilot/.venv/bin/python code/scripts/nosurr_schedule_experiment.py preflight
  /tmp/vgc-pilot/.venv/bin/python code/scripts/nosurr_schedule_experiment.py prescreen --seeds 11,22,33,44,55
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import importlib.util
import gzip
import json
import math
import os
import sys
import time
from collections import defaultdict
from pydantic import BaseModel, ConfigDict
from pathlib import Path
from typing import Any

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = CODE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import echarts_chart as EC
import heldout as HO
import matchup_db as MDB
import showdown_validator as SV
import uniform_legal_mutation as ULM

# Same 500 pilot teams as foul_play_label_pilot_447, re-battled under policy 15 (#712).
PILOT_DIR = Path(os.environ.get("FP_PILOT_OUT", Path.home() / "vgc-data" / "foul_play_label_pilot_p15"))
OUT_DIR = Path(os.environ.get("NOSURR_645_OUT", Path.home() / "vgc-data" / "nosurr_schedule_645"))
GRID_SIZE = 8
N_ROUNDS = 10
CHILDREN_PER_ROUND = 32
ELITE_CUT = 0.500
VERIFY_TOPK = 8
VERIFY_PER_CELL = 4
DEFAULT_BATTLE_POLICY_ID = 15  # #712: 10,000 turns, leads-first 2,500+500, lazy node expansion, early stop
# Policy groups whose battles are identical within a group (never mixed across groups):
# - {11, 13}: historical 30,000-iteration eager search (matched on 980 same-seed battles, 2026-12-10)
# - {15}: #712 fastest verified default stack (10k turns, leads-first preview, lazy expand, early stop)
INTERCHANGEABLE_POLICY_GROUPS = (frozenset({11, 13}), frozenset({15}))

NATURE_MODS = {
    "adamant": ("Atk", "SpA"), "bold": ("Def", "Atk"), "brave": ("Atk", "Spe"),
    "calm": ("SpD", "Atk"), "careful": ("SpD", "SpA"), "gentle": ("SpD", "Def"),
    "hasty": ("Spe", "Def"), "impish": ("Def", "SpA"), "jolly": ("Spe", "SpA"),
    "lax": ("Def", "SpD"), "lonely": ("Atk", "Def"), "mild": ("SpA", "Def"),
    "modest": ("SpA", "Atk"), "naive": ("Spe", "SpD"), "naughty": ("Atk", "SpD"),
    "quiet": ("SpA", "Spe"), "rash": ("SpA", "SpD"), "relaxed": ("Def", "Spe"),
    "sassy": ("SpD", "Spe"), "timid": ("Spe", "Atk"),
}


class PrescreenArm(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    arm_id: str
    schedule_id: str
    reader_name: str
    params: dict[str, Any]
    color: str


PRESCREEN_ARMS: tuple[PrescreenArm, ...] = (
    PrescreenArm(arm_id="nosurr_sched_fixed1", schedule_id="nosurr_sched_fixed1", reader_name="Fixed single atomic edit (k=1)", params={}, color="#2563eb"),
    PrescreenArm(arm_id="nosurr_sched_geom05", schedule_id="nosurr_sched_geom05", reader_name="Geometric-k atomic edits (mean 2.0)", params={"mean_k": 2.0}, color="#0f766e"),
    PrescreenArm(arm_id="nosurr_sched_frac_p005", schedule_id="nosurr_sched_frac", reader_name="Per-field masking fraction (p=0.05)", params={"mask_prob": 0.05}, color="#7c3aed"),
    PrescreenArm(arm_id="nosurr_sched_frac_p015", schedule_id="nosurr_sched_frac", reader_name="Per-field masking fraction (p=0.15)", params={"mask_prob": 0.15}, color="#9333ea"),
    PrescreenArm(arm_id="nosurr_sched_frac_p030", schedule_id="nosurr_sched_frac", reader_name="Per-field masking fraction (p=0.30)", params={"mask_prob": 0.30}, color="#c026d3"),
    PrescreenArm(arm_id="nosurr_sched_anneal_geom", schedule_id="nosurr_sched_anneal", reader_name="Annealed coarse-to-fine (Geom 4.0->1.0)", params={"mode": "geom", "start_mean_k": 4.0, "end_mean_k": 1.0}, color="#ea580c"),
    PrescreenArm(arm_id="nosurr_sched_anneal_frac", schedule_id="nosurr_sched_anneal", reader_name="Annealed coarse-to-fine (Mask 0.30->0.05)", params={"mode": "frac", "start_prob": 0.30, "end_prob": 0.05}, color="#f97316"),
    PrescreenArm(arm_id="nosurr_sched_adapt_r10", schedule_id="nosurr_sched_adapt", reader_name="Global archive-adaptive (target 10%)", params={"target_rate": 0.10}, color="#dc2626"),
    PrescreenArm(arm_id="nosurr_sched_adapt_r20", schedule_id="nosurr_sched_adapt", reader_name="Global archive-adaptive (target 20%)", params={"target_rate": 0.20}, color="#ef4444"),
    PrescreenArm(arm_id="nosurr_sched_cell_age_det", schedule_id="nosurr_sched_cell_age", reader_name="Per-cell stagnation (det k=1->4)", params={"mode": "deterministic", "step_threshold": 2, "max_k": 4}, color="#ca8a04"),
    PrescreenArm(arm_id="nosurr_sched_cell_age_geom", schedule_id="nosurr_sched_cell_age", reader_name="Per-cell stagnation (Geom 1->4)", params={"mode": "geom", "step_threshold": 2, "max_k": 4}, color="#eab308"),
    PrescreenArm(arm_id="nosurr_sched_macro_micro_k1", schedule_id="nosurr_sched_macro_micro", reader_name="Macro-to-micro operator weights (k=1)", params={"step_mode": "fixed1"}, color="#16a34a"),
    PrescreenArm(arm_id="nosurr_sched_macro_micro_geom", schedule_id="nosurr_sched_macro_micro", reader_name="Macro-to-micro operator weights (Geom 2.0)", params={"step_mode": "geom", "mean_k": 2.0}, color="#15803d"),
)
ARM_BY_ID = {a.arm_id: a for a in PRESCREEN_ARMS}


# ---------------------------------------------------------------- Measures & Archive
def slot_ob_ratio(slot: dict[str, Any], dex_species: dict[str, Any]) -> float:
    """Level-50 Champions static offense/bulk ratio for one Pokémon (base form)."""
    sp_id = ULM.norm(slot["species"])
    info = dex_species[sp_id]
    base = info["baseStats"]
    up, dn = NATURE_MODS.get(ULM.norm(slot.get("nature")), (None, None))
    evs = slot.get("evs") or {}
    stats: dict[str, float] = {}
    for k, label in zip(("hp", "atk", "def", "spa", "spd", "spe"), ULM.STATS):
        sp = int(evs.get(label, 0))
        if k == "hp":
            stats[k] = float(base[k] + sp + 75)
        else:
            mult = 1.1 if label == up else (0.9 if label == dn else 1.0)
            stats[k] = float(math.floor((base[k] + sp + 20) * mult))
    return math.log(max(stats["atk"], stats["spa"])) - 0.5 * math.log(stats["hp"] * 0.5 * (stats["def"] + stats["spd"]))


def team_ob_ratio(team: list[dict[str, Any]], dex_species: dict[str, Any]) -> float:
    return float(np.mean([slot_ob_ratio(slot, dex_species) for slot in team]))


def _slot_level50_speed(slot: dict[str, Any], dex_species: dict[str, Any]) -> float:
    info = dex_species[ULM.norm(slot["species"])]
    up, dn = NATURE_MODS.get(ULM.norm(slot.get("nature")), (None, None))
    sp = int((slot.get("evs") or {}).get("Spe", 0))
    mult = 1.1 if up == "Spe" else (0.9 if dn == "Spe" else 1.0)
    return float(math.floor((info["baseStats"]["spe"] + sp + 20) * mult))


def team_y_measure(
    team: list[dict[str, Any]],
    turns: float,
    y_axis: str,
    dex_species: dict[str, Any],
    dex_moves: dict[str, Any],
) -> float:
    """Compute the second archive descriptor (`mean_speed`, `phys_share`, `turns`, or `speed_sd`)."""
    if y_axis == "mean_speed":
        return float(np.mean([_slot_level50_speed(s, dex_species) for s in team]))
    if y_axis == "turns":
        return float(turns)
    if y_axis == "speed_sd":
        return float(np.std([_slot_level50_speed(s, dex_species) for s in team]))
    if y_axis == "phys_share":
        shares = []
        for s in team:
            cats = [dex_moves.get(ULM.norm(m), {}).get("category", "Status") for m in s.get("moves") or []]
            n_atk = sum(c in ("Physical", "Special") for c in cats)
            shares.append(sum(c == "Physical" for c in cats) / max(1, n_atk))
        return float(np.mean(shares))
    raise ValueError(f"Unknown y_axis: {y_axis!r}")


def lineup_key(team: list[dict[str, Any]]) -> tuple[str, ...]:
    """Canonical sorted 6-species lineup identifier (slot-order invariant)."""
    return tuple(sorted(ULM.norm(s["species"]) for s in team))


def team_cell(ratio: float, turns: float, edges: dict[str, list[float]]) -> tuple[int, int]:
    if not (math.isfinite(ratio) and math.isfinite(turns)):
        raise ValueError(f"non-finite archive measure (ratio={ratio}, y={turns}); refusing to bin it into a corner cell")
    r_bin = int(np.clip(np.digitize(ratio, edges["ratio"]), 0, GRID_SIZE - 1))
    t_bin = int(np.clip(np.digitize(turns, edges["turns"]), 0, GRID_SIZE - 1))
    return (r_bin, t_bin)


def calibrate_bin_edges(ratios: list[float], turns: list[float]) -> dict[str, list[float]]:
    r_arr = np.asarray(ratios, dtype=np.float64)
    t_arr = np.asarray(turns, dtype=np.float64)
    r_lo, r_hi = float(np.percentile(r_arr, 1)), float(np.percentile(r_arr, 99))
    t_lo, t_hi = float(np.percentile(t_arr, 1)), float(np.percentile(t_arr, 99))
    return {
        "ratio": [float(x) for x in np.linspace(r_lo, r_hi, GRID_SIZE + 1)[1:-1]],
        "turns": [float(x) for x in np.linspace(t_lo, t_hi, GRID_SIZE + 1)[1:-1]],
        "ratio_p01_p99": [r_lo, r_hi],
        "turns_p01_p99": [t_lo, t_hi],
    }


def seed_archive(
    teams: list[list[dict[str, Any]]],
    pastes: list[str],
    wrs: list[float],
    y_vals: list[float],
    edges: dict[str, list[float]],
    dex_species: dict[str, Any],
    *,
    tables: ULM.RegMBLegalTables | None = None,
) -> dict[tuple[int, int], dict[str, Any]]:
    archive: dict[tuple[int, int], dict[str, Any]] = {}
    for idx, (team, paste, wr, yv) in enumerate(zip(teams, pastes, wrs, y_vals)):
        if tables is not None and tables.has_wrong_mega_stone(team):
            continue
        ratio = team_ob_ratio(team, dex_species)
        cell = team_cell(ratio, yv, edges)
        if cell not in archive or wr > archive[cell]["wr"]:
            archive[cell] = {
                "wr": float(wr),
                "turns": float(yv),
                "ratio": float(ratio),
                "team": copy.deepcopy(team),
                "paste": paste,
                "source": f"pilot:{idx}",
                "round": 0,
            }
    return archive


def archive_summary(
    archive: dict[tuple[int, int], dict[str, Any]],
    known_lineups: set[tuple[str, ...]],
) -> dict[str, Any]:
    elites = sorted(archive.values(), key=lambda e: -e["wr"])
    wrs = [e["wr"] for e in elites]
    discovered = [e for e in elites if e["round"] > 0]
    novel_elites = {lineup_key(e["team"]) for e in discovered} - known_lineups
    return {
        "qd_score": float(sum(wrs)),
        "coverage": len(archive),
        "coverage_frac": float(len(archive)) / float(GRID_SIZE * GRID_SIZE),
        "best_wr": float(wrs[0]) if wrs else 0.0,
        "top8_wr": float(np.mean(wrs[:8])) if wrs else 0.0,
        "mean_elite_wr": float(np.mean(wrs)) if wrs else 0.0,
        "elites_ge_500": int(sum(1 for w in wrs if w >= ELITE_CUT)),
        "discovered_elites_in_archive": len(discovered),
        "novel_elite_lineups": len(novel_elites),
    }


def arm_seed(arm_id: str, seed: int, *salt: object) -> int:
    """31-bit seed unique to (schedule arm, run seed, salt), so two arms never share a random stream."""
    key = ":".join(str(x) for x in (arm_id, seed, *salt))
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def run_suffix(stat_sampler: str, y_axis: str, parent_selector: str = "uniform", start: str = "pilot") -> str:
    """File-name suffix shared by prescreen, battle, verify and figures outputs."""
    suffix = stat_sampler
    if parent_selector != "uniform":
        suffix += f"_{parent_selector}"
    if y_axis != "turns":
        suffix += f"_{y_axis}"
    if start != "pilot":
        suffix += f"_{start}start"
    return suffix


def args_suffix(args: argparse.Namespace) -> str:
    return run_suffix(args.stat_sampler, args.y_axis, getattr(args, "parent_selector", "uniform"), getattr(args, "start", "pilot"))


def random_start_teams(
    tables: ULM.RegMBLegalTables, validator: SV.Validator | None, n: int, seed: int
) -> tuple[list[list[dict[str, Any]]], list[str]]:
    """`n` distinct corpus-free random legal teams (Showdown-valid, not held out), deterministic in `seed`."""
    mut = ULM.CorpusFreeUniformMutator(tables, seed=arm_seed("random_start", seed))
    teams: list[list[dict[str, Any]]] = []
    pastes: list[str] = []
    seen: set[str] = set()
    for _ in range(20 * n):
        if len(teams) == n:
            break
        team = mut.random_team()
        paste = ULM.team_to_paste(team)
        if tables.has_wrong_mega_stone(team) or HO.is_heldout_text(paste):
            continue
        if validator is not None and validator(paste) is not None:
            continue
        h = MDB.canon_hash(MDB.canonical_paste(paste))
        if h in seen:
            continue
        seen.add(h)
        teams.append(team)
        pastes.append(paste)
    if len(teams) < n:
        raise RuntimeError(f"only {len(teams)}/{n} random starting teams passed the legality gates")
    return teams, pastes


def with_start(
    pilot: dict[str, Any], tables: ULM.RegMBLegalTables, teams: list[list[dict[str, Any]]], pastes: list[str],
    wrs: list[float], turns: list[float],
) -> dict[str, Any]:
    """The pilot dataset with its starting teams replaced by `teams`; bin edges recalibrated on them.
    The pilot teams stay in the duplicate and known-line-up sets."""
    ratios = [team_ob_ratio(t, tables.dex_species) for t in teams]
    hashes = {MDB.canon_hash(MDB.canonical_paste(p)) for p in pastes}
    return {
        **pilot,
        "start": "random",
        "teams": teams,
        "pastes": pastes,
        "wr49": [float(x) for x in wrs],
        "turns49": [float(x) for x in turns],
        "ratios": ratios,
        "edges": calibrate_bin_edges(ratios, [float(x) for x in turns]),
        "pilot_hashes": pilot["pilot_hashes"] | hashes,
        "known_lineups": pilot["known_lineups"] | {lineup_key(t) for t in teams},
    }


def write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def round0_setup(
    pilot: dict[str, Any], tables: ULM.RegMBLegalTables, y_axis: str, dex_moves: dict[str, Any],
    wrs: list[float] | None = None, turns: list[float] | None = None,
) -> tuple[list[float], dict[str, list[float]], dict[tuple[int, int], dict[str, Any]]]:
    """(pilot y values, 8x8 edges, round-0 archive) exactly as the battle stage builds them."""
    wrs = pilot["wr49"] if wrs is None else wrs
    turns = pilot["turns49"] if turns is None else turns
    pilot_y = [team_y_measure(t, tu, y_axis, tables.dex_species, dex_moves) for t, tu in zip(pilot["teams"], turns)]
    edges = pilot["edges"] if y_axis == "turns" else calibrate_bin_edges(pilot["ratios"], pilot_y)
    archive = seed_archive(pilot["teams"], pilot["pastes"], wrs, pilot_y, edges, tables.dex_species, tables=tables)
    return pilot_y, edges, archive


def shared_policy_id(con, runner) -> int | None:
    """policy_id whose hashes and search options match the runner's live inputs, looked up
    in the shared database without inserting a row; None when no row matches."""
    row, sim = runner.policy_strings()
    hit = con.execute(
        "SELECT policy_id FROM policy WHERE row_policy = ? AND col_policy = ? AND simulator = ?", (row, row, sim)
    ).fetchone()
    return int(hit[0]) if hit else None


def require_policy(con, runner, expected: int, stage: str) -> None:
    import rust_matchup_runner as R
    pid = shared_policy_id(con, runner)
    if pid != expected:
        raise SystemExit(f"{stage}: the live Foul Play inputs hash to policy {pid}, not {expected} "
                         f"(engine {R.BIN}); set RUST_ENGINE_BIN to that policy's build")


# ---------------------------------------------------------------- Pilot & Evidence Loading
def _battle_win_for(rec: dict[str, Any], team_id: int) -> float:
    winner = rec["winner"]
    if winner is None or winner == "tie":  # rust_matchup_runner records a tie as winner=None
        return 0.5
    if (winner == "p1" and int(rec["p1_team"]) == team_id) or (winner == "p2" and int(rec["p2_team"]) == team_id):
        return 1.0
    return 0.0


def _read_evidence_games(
    evidence_dir: Path,
    policy_id: int,
    row_set: set[int],
    col_set: set[int],
) -> dict[tuple[int, int], dict[int, tuple[float, int]]]:
    games: dict[tuple[int, int], dict[int, tuple[float, int]]] = defaultdict(dict)
    for sub in sorted(evidence_dir.iterdir()):
        if not sub.is_dir():
            continue
        cfg_p = sub / "config.json"
        if not cfg_p.exists():
            continue
        cfg = json.loads(cfg_p.read_text())
        if int(cfg.get("policy_id", -1)) != policy_id:
            continue
        _ingest_battles_jsonl(sub / "battles.jsonl", row_set, col_set, games)
    return games


def _ingest_battles_jsonl(
    path: Path,
    row_set: set[int],
    col_set: set[int],
    games: dict[tuple[int, int], dict[int, tuple[float, int]]],
) -> None:
    if not path.exists():
        return
    with path.open() as fh:
        for line in fh:
            rec = json.loads(line)
            if "error" in rec or "winner" not in rec:
                continue  # failed battle: the runner records no result, and a retry replays the cell
            lo, hi = int(rec["lo"]), int(rec["hi"])
            if lo in row_set and hi in col_set:
                t, o = lo, hi
            elif hi in row_set and lo in col_set:
                t, o = hi, lo
            else:
                continue
            games[(t, o)][int(rec["game"])] = (_battle_win_for(rec, t), int(rec["turns"]))


def load_pilot_dataset(con, pilot_dir: Path = PILOT_DIR) -> dict[str, Any]:
    """Load the Foul Play pilot teams (500, or 1,000 in foul_play_surrogate_1000_data), 49 top-50 opponents,
    wr49, turns49, and calibrated 8x8 edges."""
    saved = json.loads((pilot_dir / "pilot_teams.json").read_text())
    # One policy id, or several that play identical battles ("11,13" for the 1,000-team set).
    policy_ids = sorted({int(x) for x in (pilot_dir / "policy_id").read_text().strip().split(",") if x.strip()})
    if not any(set(policy_ids) <= group for group in INTERCHANGEABLE_POLICY_GROUPS):
        raise SystemExit(f"pilot labels in {pilot_dir} are policies {policy_ids}; the archive incumbents must come "
                         f"from one consistent policy group ({[sorted(g) for g in INTERCHANGEABLE_POLICY_GROUPS]})")
    policy_id = policy_ids[0] if len(policy_ids) == 1 else ",".join(map(str, policy_ids))
    team_ids = [int(t) for t in saved["team_ids"]]
    top50 = {
        int(r[0]): float(r[1])
        for r in con.execute("SELECT team_id, weight FROM team_set WHERE set_name = 'top50' ORDER BY team_id")
    }
    wsum = float(sum(top50.values()))
    games: dict[tuple[int, int], dict[tuple[int, int], tuple[float, int]]] = defaultdict(dict)
    for pid in policy_ids:  # game indices are per policy, so keep the policies' games apart
        for cell, g in _read_evidence_games(pilot_dir / "evidence", pid, set(team_ids), set(top50)).items():
            games[cell].update({(pid, k): v for k, v in g.items()})

    pastes_by_id = dict(
        con.execute(f"SELECT team_id, paste FROM team WHERE team_id IN ({','.join('?' * len(team_ids))})", team_ids)
    )
    pastes = [pastes_by_id[t] for t in team_ids]
    teams = [ULM.parse_paste(p) for p in pastes]
    wr49: list[float] = []
    turns49: list[float] = []
    for t in team_ids:
        w = sum(top50[o] * np.mean([v[0] for v in games[(t, o)].values()]) for o in top50) / wsum
        tu = sum(top50[o] * np.mean([v[1] for v in games[(t, o)].values()]) for o in top50) / wsum
        wr49.append(float(w))
        turns49.append(float(tu))

    tables = ULM.RegMBLegalTables()
    ratios = [team_ob_ratio(t, tables.dex_species) for t in teams]
    edges = calibrate_bin_edges(ratios, turns49)
    pilot_hashes = {MDB.canon_hash(MDB.canonical_paste(p)) for p in pastes}
    pilot_lineups = {lineup_key(t) for t in teams}
    vgcpastes_rows = con.execute("SELECT paste FROM team WHERE origin = 'vgcpastes'").fetchall()
    vgcpastes_lineups = {lineup_key(ULM.parse_paste(r[0])) for r in vgcpastes_rows}

    return {
        "pilot_dir": str(pilot_dir),
        "pilot_policy_id": policy_id,
        "team_ids": team_ids,
        "top50": top50,
        "pastes": pastes,
        "teams": teams,
        "wr49": wr49,
        "turns49": turns49,
        "ratios": ratios,
        "edges": edges,
        "pilot_hashes": pilot_hashes,
        "pilot_lineups": pilot_lineups,
        "known_lineups": pilot_lineups | vgcpastes_lineups,
    }


def _load_surrogate_module(surrogate_path: str | None = None):
    if surrogate_path:
        spec = importlib.util.spec_from_file_location("foul_play_surrogates", surrogate_path)
        if spec is None or spec.loader is None:
            raise FileNotFoundError(f"Cannot load surrogate module at {surrogate_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["foul_play_surrogates"] = mod
        spec.loader.exec_module(mod)
        return mod
    import foul_play_surrogates as mod
    return mod


# ---------------------------------------------------------------- Proposal & Archive Loop
def _select_parent_cell(
    cells: list[tuple[int, int]],
    archive: dict[tuple[int, int], dict[str, Any]],
    rng: np.random.Generator,
    selector: str,
    stats: dict[str, dict[tuple[int, int], float]],
) -> tuple[int, int]:
    """Select one occupied archive cell to mutate using the configured MAP-Elites parent-selection rule."""
    if selector == "uniform" or len(cells) <= 1:
        return cells[int(rng.integers(0, len(cells)))]
    if selector in ("softmax05", "softmax10"):
        temp = 0.05 if selector == "softmax05" else 0.10
        vals = np.array([archive[c]["wr"] for c in cells], dtype=np.float64)
        logits = (vals - vals.max()) / temp
        probs = np.exp(logits)
        return cells[int(rng.choice(len(cells), p=probs / probs.sum()))]
    if selector == "curiosity":
        scores = np.array([stats["curiosity"].get(c, 0.0) for c in cells], dtype=np.float64)
        shifted = scores - scores.min() + 0.5
        return cells[int(rng.choice(len(cells), p=shifted / shifted.sum()))]
    if selector == "ucb":
        total = max(1.0, sum(stats["pulls"].values()))
        best_i, best_v = 0, -1e9
        for i, c in enumerate(cells):
            n_c = stats["pulls"].get(c, 0.0)
            mean_r = stats["rewards"].get(c, 0.0) / max(1.0, n_c)
            bonus = 0.15 * math.sqrt(math.log(total + 1.0) / (n_c + 1.0))
            v = mean_r + bonus + float(rng.uniform(0.0, 1e-6))
            if v > best_v:
                best_i, best_v = i, v
        return cells[best_i]
    if selector == "frontier":
        occ = set(cells)
        weights = np.array([1.0 + _empty_neighbor_count(c, occ) for c in cells], dtype=np.float64)
        return cells[int(rng.choice(len(cells), p=weights / weights.sum()))]
    raise ValueError(f"Unknown parent_selector: {selector!r}")


def _empty_neighbor_count(cell: tuple[int, int], occupied: set[tuple[int, int]]) -> int:
    r, c = cell
    empty = 0
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and (nr, nc) not in occupied:
            empty += 1
    return empty


def propose_round_children(
    archive: dict[tuple[int, int], dict[str, Any]],
    mutator: ULM.CorpusFreeUniformMutator,
    arm: PrescreenArm,
    state: ULM.ScheduleState,
    seen_hashes: set[str],
    validator: SV.Validator | None,
    *,
    n_children: int = CHILDREN_PER_ROUND,
    parent_selector: str = "uniform",
    selector_stats: dict[str, dict[tuple[int, int], float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Propose `n_children` distinct, legal, non-heldout, non-noop children for one round."""
    cells = sorted(archive.keys())
    sel_stats = selector_stats if selector_stats is not None else {"curiosity": {}, "pulls": {}, "rewards": {}}
    children: list[dict[str, Any]] = []
    stats = {
        "attempts": 0,
        "noop_rejects": 0,
        "wrong_stone_rejects": 0,
        "validator_rejects": 0,
        "heldout_rejects": 0,
        "dup_rejects": 0,
    }
    max_attempts = n_children * 40
    while len(children) < n_children and stats["attempts"] < max_attempts:
        stats["attempts"] += 1
        parent_cell = _select_parent_cell(cells, archive, mutator.rng, parent_selector, sel_stats)
        if parent_selector == "ucb":
            sel_stats["pulls"][parent_cell] = sel_stats["pulls"].get(parent_cell, 0.0) + 1.0
        parent = archive[parent_cell]["team"]
        child, diag = ULM.apply_schedule_mutation(
            mutator, parent, arm.schedule_id, state, parent_cell=parent_cell, params=arm.params
        )
        reject = _check_child_gates(child, mutator.tables, seen_hashes, validator, diag)
        if reject is not None:
            stats[reject] += 1
            continue
        paste = ULM.team_to_paste(child)
        chash = MDB.canon_hash(MDB.canonical_paste(paste))
        seen_hashes.add(chash)
        children.append(
            {
                "team": child,
                "paste": paste,
                "hash": chash,
                "parent_cell": parent_cell,
                "diag": diag,
            }
        )
    if len(children) < n_children:
        raise RuntimeError(f"Only proposed {len(children)}/{n_children} children after {stats['attempts']} attempts: {stats}")
    return children, stats


def _check_child_gates(
    child: list[dict[str, Any]],
    tables: ULM.RegMBLegalTables,
    seen_hashes: set[str],
    validator: SV.Validator | None,
    diag: dict[str, Any],
) -> str | None:
    if diag["d_edit"]["total"] == 0:
        return "noop_rejects"
    if tables.has_wrong_mega_stone(child):
        return "wrong_stone_rejects"
    paste = ULM.team_to_paste(child)
    if validator is not None and validator(paste) is not None:
        return "validator_rejects"
    if HO.is_heldout_text(paste):
        return "heldout_rejects"
    if MDB.canon_hash(MDB.canonical_paste(paste)) in seen_hashes:
        return "dup_rejects"
    return None


def update_archive_round(
    archive: dict[tuple[int, int], dict[str, Any]],
    evaluated: list[dict[str, Any]],
    edges: dict[str, list[float]],
    dex_species: dict[str, Any],
    state: ULM.ScheduleState,
    round_num: int,
    arm: PrescreenArm,
    *,
    selector_stats: dict[str, dict[tuple[int, int], float]] | None = None,
) -> dict[str, int]:
    """Insert evaluated children into the 8x8 archive and update adaptive/cell-age/selector state."""
    new_cells = replacements = 0
    for item in evaluated:
        ratio = team_ob_ratio(item["team"], dex_species)
        y_val = float(item.get("y_val", item["turns"]))
        cell = team_cell(ratio, y_val, edges)
        prev_wr = archive[cell]["wr"] if cell in archive else 0.0
        improved = (cell not in archive) or (item["wr"] > prev_wr)
        if cell not in archive:
            new_cells += 1
        elif improved:
            replacements += 1
        if improved:
            archive[cell] = {
                "wr": float(item["wr"]),
                "turns": y_val,
                "ratio": float(ratio),
                "team": item["team"],
                "paste": item["paste"],
                "source": f"r{round_num}",
                "round": round_num,
            }
            state.reset_cell(cell)
        state.record_parent_result(item["parent_cell"], child_improved=improved)
        if selector_stats is not None:
            _update_selector_stats(selector_stats, item["parent_cell"], improved, max(0.0, item["wr"] - prev_wr) if improved else 0.0)
    target_rate = float(arm.params.get("target_rate", 0.15))
    state.record_round_outcome(new_cells + replacements, len(evaluated), target_rate=target_rate)
    return {"new_cells": new_cells, "replacements": replacements, "improved": new_cells + replacements}


def _update_selector_stats(
    selector_stats: dict[str, dict[tuple[int, int], float]],
    parent_cell: tuple[int, int],
    improved: bool,
    gain: float,
) -> None:
    cur = selector_stats["curiosity"].get(parent_cell, 0.0)
    selector_stats["curiosity"][parent_cell] = cur + (1.0 if improved else -0.5)
    selector_stats["pulls"][parent_cell] = selector_stats["pulls"].get(parent_cell, 0.0) + 1.0
    selector_stats["rewards"][parent_cell] = selector_stats["rewards"].get(parent_cell, 0.0) + gain


def summarize_edit_diagnostics(children: list[dict[str, Any]], prop_stats: dict[str, Any]) -> dict[str, Any]:
    fields = ("species", "ability", "item", "nature", "moves", "stat_points", "total")
    means = {f: float(np.mean([c["diag"]["d_edit"][f] for c in children])) for f in fields}
    attempts = max(1, prop_stats["attempts"])
    return {
        "mean_d_edit": means,
        "attempts": prop_stats["attempts"],
        "noop_rate": float(prop_stats["noop_rejects"]) / float(attempts),
        "dup_rate": float(prop_stats["dup_rejects"]) / float(attempts),
        "pre_gate_validator_legality": 1.0 - float(prop_stats["validator_rejects"]) / float(
            max(1, prop_stats["attempts"] - prop_stats["noop_rejects"] - prop_stats["wrong_stone_rejects"])
        ),
        "wrong_stone_rejects": prop_stats["wrong_stone_rejects"],
        "heldout_rejects": prop_stats["heldout_rejects"],
    }


# ---------------------------------------------------------------- Stage 1: Preflight
def cmd_preflight(args: argparse.Namespace) -> None:
    con = MDB.connect()
    pilot = load_pilot_dataset(con, Path(args.pilot_dir))
    tables = ULM.RegMBLegalTables()
    dex_moves = json.loads(ULM.DEFAULT_DEX_PATH.read_text())["moves"]
    _, edges, arch0 = round0_setup(pilot, tables, args.y_axis, dex_moves)
    s0 = archive_summary(arch0, pilot["known_lineups"])
    unknown_sp = {ULM.norm(slot["species"]) for t in pilot["teams"] for slot in t if ULM.norm(slot["species"]) not in tables.moves_of}

    pid = None
    rust_err = None
    try:
        runner = _make_runner(1, None, args=args, allow_errors=False)
        pid = shared_policy_id(con, runner)
    except FileNotFoundError as exc:
        rust_err = str(exc)

    report = {
        "pilot_teams": len(pilot["teams"]),
        "pilot_policy_id": pilot["pilot_policy_id"],
        "top50_distinct": len(pilot["top50"]),
        "top50_weight_sum": float(sum(pilot["top50"].values())),
        "unknown_pilot_species": sorted(unknown_sp),
        "y_axis": args.y_axis,
        "edges": edges,
        "round0_archive": s0,
        "registered_foulplay_policy_id": pid,
        "expected_policy_id": args.policy_id,
        "policy_matches_expected": pid == args.policy_id,
        "rust_binary_note": rust_err,
    }
    if args.start == "random":
        val = SV.Validator()
        try:
            r_teams, _ = random_start_teams(tables, val, args.start_teams, args.start_seed)
        finally:
            val.close()
        report["random_start"] = {"teams": len(r_teams), "seed": args.start_seed,
                                  "novel_lineups": len({lineup_key(t) for t in r_teams} - pilot["known_lineups"])}
    print(json.dumps(report, indent=2))
    if unknown_sp:
        raise SystemExit(f"Unknown pilot species: {unknown_sp}")
    if rust_err is None and pid != args.policy_id:
        raise SystemExit(f"Expected policy_id={args.policy_id}, got {pid} (None = no policy row matches these hashes)")


# ---------------------------------------------------------------- Stage 2: Battle-Free Pre-Screen
def _snapshot_archive_grid(
    archive: dict[tuple[int, int], dict[str, Any]],
    state: ULM.ScheduleState,
) -> list[dict[str, Any]]:
    """Compact cell list for interactive 8x8 archive replay (wr, round, age, species)."""
    cells: list[dict[str, Any]] = []
    for (r, c), entry in sorted(archive.items()):
        cells.append(
            {
                "r": r,
                "c": c,
                "wr": round(float(entry["wr"]), 4),
                "turns": round(float(entry["turns"]), 2),
                "ratio": round(float(entry["ratio"]), 3),
                "round": int(entry["round"]),
                "age": int(state.cell_failures.get((r, c), 0)),
                "species": [s["species"] for s in entry["team"]],
            }
        )
    return cells


def _compact_child_replay(
    child_item: dict[str, Any],
    parent_team: list[dict[str, Any]],
    child_cell: tuple[int, int],
    improved: bool,
    new_cell: bool,
) -> dict[str, Any]:
    diag = child_item["diag"]
    return {
        "parent_cell": list(child_item["parent_cell"]),
        "child_cell": list(child_cell),
        "wr": round(float(child_item["wr"]), 4),
        "turns": round(float(child_item["turns"]), 2),
        "improved": improved,
        "new_cell": new_cell,
        "requested_k": diag.get("requested_k"),
        "masked_fields": diag.get("masked_fields"),
        "ops_applied": diag.get("ops_applied", []),
        "d_edit": diag["d_edit"],
        "parent_team": parent_team,
        "child_team": child_item["team"],
    }


def _run_prescreen_arm_seed(
    arm: PrescreenArm,
    seed: int,
    pilot: dict[str, Any],
    surrogate,
    pilot_pred_wr: list[float],
    pilot_pred_turns: list[float],
    tables: ULM.RegMBLegalTables,
    validator: SV.Validator | None,
    *,
    stat_sampler: str,
    n_rounds: int,
    children_per_round: int,
    capture_replay: bool = False,
    team_log=None,
    parent_selector: str = "uniform",
    y_axis: str = "turns",
    dex_moves: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    mv_dex = dex_moves or {}
    pilot_y = [
        team_y_measure(t, tu, y_axis, tables.dex_species, mv_dex)
        for t, tu in zip(pilot["teams"], pilot_pred_turns)
    ]
    edges = pilot["edges"] if y_axis == "turns" else calibrate_bin_edges(pilot["ratios"], pilot_y)
    archive = seed_archive(
        pilot["teams"], pilot["pastes"], pilot_pred_wr, pilot_y, edges, tables.dex_species, tables=tables
    )
    seen_hashes = set(pilot["pilot_hashes"])
    mutator = ULM.CorpusFreeUniformMutator(tables, seed=arm_seed(arm.arm_id, seed), stat_sampler=stat_sampler)
    state = ULM.ScheduleState(total_rounds=n_rounds)
    selector_stats: dict[str, dict[tuple[int, int], float]] = {"curiosity": {}, "pulls": {}, "rewards": {}}
    round0 = archive_summary(archive, pilot["known_lineups"])
    rounds_log: list[dict[str, Any]] = []
    replay_rounds: list[dict[str, Any]] = []
    if capture_replay:
        replay_rounds.append({"round": 0, "grid": _snapshot_archive_grid(archive, state), "children": []})
    all_children: list[dict[str, Any]] = []
    all_lineups_discovered: set[tuple[str, ...]] = set()
    total_prop = defaultdict(int)

    for r in range(n_rounds):
        state.start_round(r)
        children, prop_stats = propose_round_children(
            archive, mutator, arm, state, seen_hashes, validator,
            n_children=children_per_round, parent_selector=parent_selector, selector_stats=selector_stats,
        )
        parent_snap = {c["parent_cell"]: copy.deepcopy(archive[c["parent_cell"]]["team"]) for c in children}
        for k, v in prop_stats.items():
            total_prop[k] += v
        pred_wr, pred_turns = surrogate.predict([c["team"] for c in children])
        for c, w, tu in zip(children, pred_wr, pred_turns):
            c["wr"] = float(w)
            c["turns"] = float(tu)
            c["y_val"] = team_y_measure(c["team"], float(tu), y_axis, tables.dex_species, mv_dex)
            all_lineups_discovered.add(lineup_key(c["team"]))
            if team_log is not None:
                team_log({"h": c["hash"], "p": c["paste"], "arm": arm.arm_id, "seed": seed, "round": r + 1,
                          "wr": round(float(w), 5)})
        replay_events = _collect_replay_events(archive, children, parent_snap, edges, tables.dex_species) if capture_replay else []
        upd = update_archive_round(
            archive, children, edges, tables.dex_species, state, r + 1, arm, selector_stats=selector_stats
        )
        all_children.extend(children)
        snap = archive_summary(archive, pilot["known_lineups"])
        if capture_replay:
            replay_rounds.append(
                {
                    "round": r + 1,
                    "adapt_mean_k": round(float(state.adapt_mean_k), 3),
                    "grid": _snapshot_archive_grid(archive, state),
                    "children": replay_events,
                }
            )
        rounds_log.append(
            {
                "round": r + 1,
                "qd_score": snap["qd_score"],
                "qd_gain": snap["qd_score"] - round0["qd_score"],
                "coverage": snap["coverage"],
                "best_wr": snap["best_wr"],
                "top8_wr": snap["top8_wr"],
                "elites_ge_500": snap["elites_ge_500"],
                **upd,
                "adapt_mean_k": float(state.adapt_mean_k),
                "mean_d_edit_total": float(np.mean([c["diag"]["d_edit"]["total"] for c in children])),
            }
        )

    final_snap = archive_summary(archive, pilot["known_lineups"])
    final_elite_hashes = sorted(MDB.canon_hash(MDB.canonical_paste(e["paste"])) for e in archive.values())
    edit_diag = summarize_edit_diagnostics(all_children, dict(total_prop))
    novel_discovered = len(all_lineups_discovered - pilot["known_lineups"])
    novel_vs_pilot = len(all_lineups_discovered - pilot["pilot_lineups"])
    run_rec = {
        "arm_id": arm.arm_id,
        "schedule_id": arm.schedule_id,
        "seed": seed,
        "stat_sampler": stat_sampler,
        "round0": round0,
        "final": {
            **final_snap,
            "qd_gain": final_snap["qd_score"] - round0["qd_score"],
            "coverage_gain": final_snap["coverage"] - round0["coverage"],
            "novel_legal_lineups_vs_known": novel_discovered,
            "novel_legal_lineups_vs_pilot": novel_vs_pilot,
            "total_improvements": sum(x["improved"] for x in rounds_log),
            "total_new_cells": sum(x["new_cells"] for x in rounds_log),
            "total_replacements": sum(x["replacements"] for x in rounds_log),
        },
        "edit_diagnostics": edit_diag,
        "final_elite_hashes": final_elite_hashes,
        "rounds": rounds_log,
    }
    replay_rec = (
        {"arm_id": arm.arm_id, "schedule_id": arm.schedule_id, "reader_name": arm.reader_name, "seed": seed, "rounds": replay_rounds}
        if capture_replay
        else None
    )
    return run_rec, replay_rec


def _collect_replay_events(
    archive: dict[tuple[int, int], dict[str, Any]],
    children: list[dict[str, Any]],
    parent_snap: dict[tuple[int, int], list[dict[str, Any]]],
    edges: dict[str, list[float]],
    dex_species: dict[str, Any],
) -> list[dict[str, Any]]:
    sim_wrs = {cell: entry["wr"] for cell, entry in archive.items()}
    events: list[dict[str, Any]] = []
    for c in children:
        ratio = team_ob_ratio(c["team"], dex_species)
        cell = team_cell(ratio, float(c.get("y_val", c["turns"])), edges)
        is_new = cell not in sim_wrs
        is_imp = is_new or (c["wr"] > sim_wrs[cell])
        if is_imp:
            sim_wrs[cell] = c["wr"]
        events.append(_compact_child_replay(c, parent_snap[c["parent_cell"]], cell, is_imp, is_new))
    return events


def _aggregate_prescreen(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        by_arm[r["arm_id"]].append(r)
    rows: list[dict[str, Any]] = []
    for arm in PRESCREEN_ARMS:
        rs = by_arm.get(arm.arm_id)
        if not rs:
            continue
        rows.append(_summarize_arm_runs(arm, rs))
    rows.sort(key=lambda x: (-x["qd_gain_mean"], -x["top8_wr_mean"]))
    return rows


def _summarize_arm_runs(arm: PrescreenArm, rs: list[dict[str, Any]]) -> dict[str, Any]:
    f_vals = lambda k: [r["final"][k] for r in rs]
    mean_sd = lambda xs: (float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)
    qd_m, qd_s = mean_sd(f_vals("qd_score"))
    qdg_m, qdg_s = mean_sd(f_vals("qd_gain"))
    cov_m, cov_s = mean_sd(f_vals("coverage"))
    best_m, best_s = mean_sd(f_vals("best_wr"))
    top8_m, top8_s = mean_sd(f_vals("top8_wr"))
    nov_m, nov_s = mean_sd(f_vals("novel_legal_lineups_vs_known"))
    imp_m, imp_s = mean_sd(f_vals("total_improvements"))
    dedit = float(np.mean([r["edit_diagnostics"]["mean_d_edit"]["total"] for r in rs]))
    dedit_sp = float(np.mean([r["edit_diagnostics"]["mean_d_edit"]["species"] for r in rs]))
    legality = float(np.mean([r["edit_diagnostics"]["pre_gate_validator_legality"] for r in rs]))
    noop = float(np.mean([r["edit_diagnostics"]["noop_rate"] for r in rs]))
    n_rounds = len(rs[0]["rounds"])
    traj_qd = [float(np.mean([r["rounds"][i]["qd_gain"] for r in rs])) for i in range(n_rounds)]
    return {
        "arm_id": arm.arm_id,
        "schedule_id": arm.schedule_id,
        "reader_name": arm.reader_name,
        "color": arm.color,
        "n_seeds": len(rs),
        "qd_score_mean": qd_m, "qd_score_sd": qd_s,
        "qd_gain_mean": qdg_m, "qd_gain_sd": qdg_s,
        "coverage_mean": cov_m, "coverage_sd": cov_s,
        "best_wr_mean": best_m, "best_wr_sd": best_s,
        "top8_wr_mean": top8_m, "top8_wr_sd": top8_s,
        "novel_lineups_mean": nov_m, "novel_lineups_sd": nov_s,
        "improvements_mean": imp_m, "improvements_sd": imp_s,
        "mean_d_edit_total": dedit,
        "mean_d_edit_species": dedit_sp,
        "pre_gate_legality": legality,
        "noop_rate": noop,
        "qd_gain_by_round": traj_qd,
    }


def _open_team_log(args: argparse.Namespace, pilot: dict[str, Any]):
    """(file handle, writer) for the --log-teams record of every team the sweep proposes; the starting
    teams are written first as round 0."""
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    fh = gzip.open(Path(args.out_dir) / f"teams_{args_suffix(args)}_r{args.rounds}.jsonl.gz", "wt")

    def team_log(rec: dict[str, Any]) -> None:
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    for paste in pilot["pastes"]:
        team_log({"h": MDB.canon_hash(MDB.canonical_paste(paste)), "p": paste, "arm": "start", "seed": None,
                  "round": 0, "wr": None})
    return fh, team_log


def cmd_prescreen(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    con = MDB.connect()
    pilot = load_pilot_dataset(con, Path(args.pilot_dir))
    SR = _load_surrogate_module(args.surrogate_module)
    surrogate = SR.fit_surrogate(
        "surr_ridge_species_bound",
        pilot["teams"],
        np.asarray(pilot["wr49"], dtype=np.float64),
        np.asarray(pilot["turns49"], dtype=np.float64),
        seed=419,
    )
    pred_wr, pred_turns = surrogate.predict(pilot["teams"])
    tables = ULM.RegMBLegalTables()
    dex_moves = json.loads(ULM.DEFAULT_DEX_PATH.read_text())["moves"]
    validator = SV.Validator() if not args.skip_validator else None
    if args.start == "random":
        r_teams, r_pastes = random_start_teams(tables, validator, args.start_teams, args.start_seed)
        pred_wr, pred_turns = surrogate.predict(r_teams)
        pilot = with_start(pilot, tables, r_teams, r_pastes, list(pred_wr), list(pred_turns))
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arm_ids = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else [a.arm_id for a in PRESCREEN_ARMS]
    arms = [ARM_BY_ID[a] for a in arm_ids]

    runs: list[dict[str, Any]] = []
    replays: dict[str, Any] = {}
    log_fh, team_log = _open_team_log(args, pilot) if args.log_teams else (None, None)
    try:
        for arm in arms:
            t_arm = time.perf_counter()
            arm_runs = []
            for s_idx, seed in enumerate(seeds):
                res, rep = _run_prescreen_arm_seed(
                    arm, seed, pilot, surrogate,
                    [float(x) for x in pred_wr], [float(x) for x in pred_turns],
                    tables, validator,
                    stat_sampler=args.stat_sampler,
                    n_rounds=args.rounds,
                    children_per_round=args.children_per_round,
                    capture_replay=(s_idx == 0 and not args.no_replay),
                    parent_selector=args.parent_selector,
                    y_axis=args.y_axis,
                    dex_moves=dex_moves,
                    team_log=team_log,
                )
                runs.append(res)
                arm_runs.append(res)
                if rep is not None:
                    replays[arm.arm_id] = rep
            row = _summarize_arm_runs(arm, arm_runs)
            print(
                f"{arm.arm_id:30s} dQD={row['qd_gain_mean']:+.3f}±{row['qd_gain_sd']:.3f}  "
                f"cov={row['coverage_mean']:.1f}/64  top8={row['top8_wr_mean']:.4f}  "
                f"best={row['best_wr_mean']:.4f}  novel={row['novel_lineups_mean']:.1f}  "
                f"d_edit={row['mean_d_edit_total']:.2f}  leg={row['pre_gate_legality']:.1%}  "
                f"({time.perf_counter() - t_arm:.1f}s)",
                flush=True,
            )
    finally:
        if validator is not None:
            validator.close()
        if log_fh is not None:
            log_fh.close()

    summary = _aggregate_prescreen(runs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = args_suffix(args)
    dex_moves = json.loads(ULM.DEFAULT_DEX_PATH.read_text())["moves"]
    y_vals_edge = [
        team_y_measure(t, tu, args.y_axis, tables.dex_species, dex_moves)
        for t, tu in zip(pilot["teams"], pred_turns)
    ]
    used_edges = pilot["edges"] if args.y_axis == "turns" else calibrate_bin_edges(pilot["ratios"], y_vals_edge)
    out_path = out_dir / f"prescreen_{suffix}.json"
    replay_path = out_dir / f"prescreen_replay_{suffix}.json"
    payload = {
        "issue": 645,
        "start": args.start,
        "surrogate": "surr_ridge_species_bound",
        "stat_sampler": args.stat_sampler,
        "parent_selector": args.parent_selector,
        "y_axis": args.y_axis,
        "seeds": seeds,
        "rounds": args.rounds,
        "children_per_round": args.children_per_round,
        "edges": used_edges,
        "round0": runs[0]["round0"] if runs else None,
        "summary": summary,
        "runs": runs,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    write_json_atomic(out_path, payload)
    if replays:
        replay_path.write_text(
            json.dumps(
                {
                    "issue": 645,
                    "stat_sampler": args.stat_sampler,
                    "parent_selector": args.parent_selector,
                    "y_axis": args.y_axis,
                    "edges": used_edges,
                    "replays": replays,
                },
                indent=2,
            )
            + "\n"
        )
    print(f"\nSaved pre-screen results ({len(runs)} runs) -> {out_path} in {payload['elapsed_seconds']:.1f}s")


# ---------------------------------------------------------------- Stage 3: Real Foul Play Battles
def ensure_complete(con, policy_id: int, rows: list[int], cols: list[int], per_cell: int, *,
                    seed: int, runner, note: str, attempts: int = 3) -> None:
    """MDB.ensure, retried: a failed battle records nothing, so the next attempt replays only the
    missing cells (with fresh game indices). Raises when cells are still short after `attempts`."""
    for attempt in range(1, attempts + 1):
        MDB.ensure(con, policy_id, rows, cols, per_cell=per_cell, seed=seed, runner=runner,
                   note=f"{note} (attempt {attempt})")
        if not MDB.plan(con, policy_id, rows, cols, per_cell):
            return
        print(f"[retry] {note}: cells still short after attempt {attempt}; replaying them", flush=True)
    raise RuntimeError(f"{note}: cells still short after {attempts} attempts")


def _score_children_foulplay(
    con,
    runner,
    policy_id: int,
    children: list[dict[str, Any]],
    top50: dict[int, float],
    origin: str,
    note: str,
    round_seed: int,
    evidence_root: Path,
) -> list[dict[str, Any]]:
    child_ids: list[int] = []
    for c in children:
        tid, _ = MDB.add_team(con, c["paste"], origin=origin)
        child_ids.append(int(tid))
    meta_ids = sorted(top50.keys())
    ensure_complete(con, policy_id, child_ids, meta_ids, 1, seed=round_seed, runner=runner, note=note)

    # Win rates from SQLite; turn counts from the evidence files (error rows skipped).
    games = _read_evidence_games(evidence_root, policy_id, set(child_ids), set(meta_ids))
    recs = MDB.battle_records(con, policy_id, child_ids, meta_ids)
    out: list[dict[str, Any]] = []
    for c, tid in zip(children, child_ids):
        sc = MDB.score_records(recs, tid, top50, require_complete=True)
        turns_num = 0.0
        turns_w = 0.0
        for o, wt in top50.items():
            g = games.get((tid, o))
            if g:
                turns_num += wt * float(np.mean([v[1] for v in g.values()]))
                turns_w += wt
        if turns_w <= 0.0:
            raise RuntimeError(f"Missing turn counts in evidence for team_id={tid} under policy_id={policy_id}")
        item = dict(c)
        item["team_id"] = tid
        item["wr"] = float(sc["score"])
        item["turns"] = float(turns_num / turns_w)
        item["battles"] = int(sc["battles"])
        out.append(item)
    return out


def _serialize_archive(archive: dict[tuple[int, int], dict[str, Any]]) -> dict[str, Any]:
    return {
        f"{r},{c}": {k: v for k, v in val.items() if k != "team"}
        for (r, c), val in archive.items()
    }


def _deserialize_archive(raw: dict[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for key, val in raw.items():
        r_s, c_s = key.split(",")
        entry = dict(val)
        entry["team"] = ULM.parse_paste(entry["paste"])
        out[(int(r_s), int(c_s))] = entry
    return out


def battle_ckpt_path(out_dir: Path, arm_id: str, seed: int, args: argparse.Namespace) -> Path:
    suffix = args_suffix(args)
    return out_dir / f"battle_{arm_id}_{suffix}_r{args.rounds}x{args.children_per_round}_s{seed}.json"


def _make_runner(workers: int, evidence_root: Path | None, *, args: argparse.Namespace | None = None,
                 allow_errors: bool = True):
    import rust_matchup_runner as R
    kw: dict[str, Any] = {
        "samples": 1,
        "workers": workers,
        "evidence_root": evidence_root,
        "allow_errors": allow_errors,
    }
    if args is not None:
        if getattr(args, "iterations", None) is not None:
            kw["iterations"] = args.iterations
        if getattr(args, "preview_leads_first", None) is not None:
            kw["preview_leads_first"] = args.preview_leads_first
        if getattr(args, "lazy_expand", None) is not None:
            kw["lazy_expand"] = args.lazy_expand
    return R.RustMatchupRunner("rust_foulplay_det", **kw)


def cmd_battle(args: argparse.Namespace) -> None:
    con = MDB.connect()
    pilot = load_pilot_dataset(con, Path(args.pilot_dir))
    tables = ULM.RegMBLegalTables()
    out_dir = Path(args.out_dir)
    ev_root = out_dir / "evidence"
    ev_root.mkdir(parents=True, exist_ok=True)
    runner = _make_runner(args.workers, ev_root, args=args)
    require_policy(con, runner, args.policy_id, "battle")
    pid = args.policy_id

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [ARM_BY_ID[a.strip()] for a in args.arms.split(",") if a.strip()]
    validator = SV.Validator()
    try:
        if args.start == "random":
            pilot = battle_random_start(con, runner, pid, pilot, tables, validator, args, ev_root)
        for arm in arms:
            for seed in seeds:
                _run_battle_arm_seed(
                    con, runner, pid, pilot, tables, validator, arm, seed, out_dir, ev_root, args
                )
    finally:
        validator.close()


def battle_random_start(
    con, runner, pid: int, pilot: dict[str, Any], tables: ULM.RegMBLegalTables, validator: SV.Validator,
    args: argparse.Namespace, ev_root: Path,
) -> dict[str, Any]:
    """Battle the random starting teams against the 49 meta teams (1 battle each, like a child) and return
    the dataset the archive is seeded from. Cached in the database, so every arm reuses the same battles."""
    teams, pastes = random_start_teams(tables, validator, args.start_teams, args.start_seed)
    scored = _score_children_foulplay(
        con, runner, pid, [{"paste": p} for p in pastes], pilot["top50"],
        origin=f"random_start_645:s{args.start_seed}", note=f"issue 645 random starting teams seed {args.start_seed}",
        round_seed=arm_seed("random_start", args.start_seed), evidence_root=ev_root,
    )
    start = with_start(pilot, tables, teams, pastes, [x["wr"] for x in scored], [x["turns"] for x in scored])
    write_json_atomic(Path(args.out_dir) / f"random_start_s{args.start_seed}_n{args.start_teams}.json", {
        "issue": 645, "seed": args.start_seed, "policy_id": pid,
        "teams": [{"team_id": x["team_id"], "wr": x["wr"], "turns": x["turns"], "paste": x["paste"]} for x in scored],
    })
    print(f"[start] {len(teams)} random starting teams: mean win rate {np.mean(start['wr49']):.3f}, "
          f"best {max(start['wr49']):.3f}", flush=True)
    return start


def _run_battle_arm_seed(
    con, runner, pid: int, pilot: dict[str, Any], tables: ULM.RegMBLegalTables,
    validator: SV.Validator, arm: PrescreenArm, seed: int, out_dir: Path, ev_root: Path,
    args: argparse.Namespace,
) -> None:
    ckpt_path = battle_ckpt_path(out_dir, arm.arm_id, seed, args)
    dex_moves = json.loads(ULM.DEFAULT_DEX_PATH.read_text())["moves"]
    _, edges, archive = round0_setup(pilot, tables, args.y_axis, dex_moves)
    seen_hashes = set(pilot["pilot_hashes"])
    state = ULM.ScheduleState(total_rounds=args.rounds)
    round0 = archive_summary(archive, pilot["known_lineups"])
    rounds_log: list[dict[str, Any]] = []
    discovered_teams: list[dict[str, Any]] = []
    start_round = 0
    # One mutator per (arm, seed) across all rounds, as in the pre-screen; its random streams are
    # checkpointed so a resumed run proposes exactly the children an uninterrupted run would.
    mutator = ULM.CorpusFreeUniformMutator(tables, seed=arm_seed(arm.arm_id, seed), stat_sampler=args.stat_sampler)

    if ckpt_path.exists():
        saved = json.loads(ckpt_path.read_text())
        if saved.get("completed"):
            print(f"[done] {arm.arm_id} seed={seed}: {ckpt_path.name} is complete", flush=True)
            return
        archive = _deserialize_archive(saved["archive"])
        seen_hashes = set(saved["seen_hashes"])
        state.adapt_mean_k = float(saved["state"]["adapt_mean_k"])
        for key, failures in saved["state"]["cell_failures"].items():
            row, col = key.split(",")
            state.cell_failures[(int(row), int(col))] = int(failures)
        mutator.set_rng_state(base64.b64decode(saved["mutator_rng_state"]))
        rounds_log = saved["rounds"]
        discovered_teams = saved["discovered_teams"]
        start_round = len(rounds_log)
        print(f"[resume] {arm.arm_id} seed={seed}: resuming from round {start_round}/{args.rounds}", flush=True)

    for r in range(start_round, args.rounds):
        t_r = time.perf_counter()
        state.start_round(r)
        children, prop_stats = propose_round_children(
            archive, mutator, arm, state, seen_hashes, validator, n_children=args.children_per_round
        )
        scored = _score_children_foulplay(
            con, runner, pid, children, pilot["top50"],
            origin=f"me_nosurr_645:{arm.arm_id}:s{seed}:r{r + 1}",
            note=f"issue 645 {arm.arm_id} seed {seed} round {r + 1}",
            round_seed=arm_seed(arm.arm_id, seed, f"round{r + 1}"),
            evidence_root=ev_root,
        )
        for s_item in scored:
            s_item["y_val"] = team_y_measure(s_item["team"], s_item["turns"], args.y_axis, tables.dex_species, dex_moves)
        upd = update_archive_round(archive, scored, edges, tables.dex_species, state, r + 1, arm)
        snap = archive_summary(archive, pilot["known_lineups"])
        for s_item in scored:
            diag = s_item["diag"]
            discovered_teams.append(
                {
                    "round": r + 1,
                    "team_id": s_item["team_id"],
                    "wr": s_item["wr"],
                    "turns": s_item["turns"],
                    "paste": s_item["paste"],
                    "lineup": list(lineup_key(s_item["team"])),
                    "d_edit": diag["d_edit"],
                    "requested_k": diag.get("requested_k"),
                    "ops_applied": diag.get("ops_applied"),
                    "noop_steps": diag.get("noop_steps"),
                }
            )
        r_entry = {
            "round": r + 1,
            "seconds": time.perf_counter() - t_r,
            "qd_score": snap["qd_score"],
            "qd_gain": snap["qd_score"] - round0["qd_score"],
            "coverage": snap["coverage"],
            "best_wr": snap["best_wr"],
            "top8_wr": snap["top8_wr"],
            "elites_ge_500": snap["elites_ge_500"],
            "mean_child_wr": float(np.mean([x["wr"] for x in scored])),
            "max_child_wr": float(np.max([x["wr"] for x in scored])),
            **upd,
            "adapt_mean_k": float(state.adapt_mean_k),
            "edit_diagnostics": summarize_edit_diagnostics(children, prop_stats),
        }
        rounds_log.append(r_entry)
        ckpt_payload = {
            "issue": 645,
            "arm_id": arm.arm_id,
            "schedule_id": arm.schedule_id,
            "reader_name": arm.reader_name,
            "seed": seed,
            "policy_id": pid,
            "pilot_dir": pilot["pilot_dir"],
            "start": args.start,
            "start_teams": len(pilot["teams"]),
            "stat_sampler": args.stat_sampler,
            "y_axis": args.y_axis,
            "rounds_planned": args.rounds,
            "children_per_round": args.children_per_round,
            "completed": len(rounds_log) == args.rounds,
            "edges": edges,
            "round0": round0,
            "final": {
                **snap,
                "qd_gain": snap["qd_score"] - round0["qd_score"],
                "coverage_gain": snap["coverage"] - round0["coverage"],
                "novel_legal_lineups_vs_known": len(
                    {tuple(d["lineup"]) for d in discovered_teams} - pilot["known_lineups"]
                ),
            },
            "state": {
                "adapt_mean_k": float(state.adapt_mean_k),
                "cell_failures": {f"{k[0]},{k[1]}": v for k, v in state.cell_failures.items()},
            },
            "mutator_rng_state": base64.b64encode(mutator.get_rng_state()).decode(),
            "archive": _serialize_archive(archive),
            "seen_hashes": sorted(seen_hashes),
            "rounds": rounds_log,
            "discovered_teams": discovered_teams,
        }
        write_json_atomic(ckpt_path, ckpt_payload)
        print(
            f"[{arm.arm_id} s{seed}] r{r + 1}/{args.rounds} ({r_entry['seconds']:.0f}s): "
            f"QD={snap['qd_score']:.3f} ({r_entry['qd_gain']:+.3f})  cov={snap['coverage']}/64  "
            f"best={snap['best_wr']:.4f}  top8={snap['top8_wr']:.4f}  "
            f"imp={upd['improved']} (new={upd['new_cells']}, rep={upd['replacements']})",
            flush=True,
        )


def battle_checkpoints(out_dir: Path, args: argparse.Namespace) -> list[Path]:
    suffix = args_suffix(args)
    return sorted(out_dir.glob(f"battle_*_{suffix}_r{args.rounds}x{args.children_per_round}_s*.json"))


# ---------------------------------------------------------------- Stage 4: Top-8 4-Battle Verification
def cmd_verify(args: argparse.Namespace) -> None:
    shared_con = MDB.connect()
    pilot = load_pilot_dataset(shared_con, Path(args.pilot_dir))
    out_dir = Path(args.out_dir)
    ckpts = battle_checkpoints(out_dir, args)
    if not ckpts:
        raise SystemExit(f"verify: no battle checkpoints for {args_suffix(args)} in {out_dir}")
    runs = [json.loads(c.read_text()) for c in ckpts]
    unfinished = [c.name for c, d in zip(ckpts, runs) if not d.get("completed")]
    if unfinished:
        raise SystemExit(f"verify: battle runs not finished: {unfinished}")

    verify_db = out_dir / f"verify_policy{args.policy_id}.sqlite"
    ev_root = out_dir / "verify_evidence"
    ev_root.mkdir(parents=True, exist_ok=True)
    vcon = MDB.connect(verify_db)

    # Copy top-50 meta teams + weights into private verification DB so search battles never mix.
    meta_map: dict[int, float] = {}
    for orig_tid, wt in pilot["top50"].items():
        paste = shared_con.execute("SELECT paste FROM team WHERE team_id = ?", (orig_tid,)).fetchone()[0]
        vtid, _ = MDB.add_team(vcon, paste, origin="top50_meta")
        meta_map[int(vtid)] = float(wt)
    meta_ids = sorted(meta_map.keys())

    runner = _make_runner(args.workers, ev_root, args=args)
    results: dict[str, Any] = {}
    for data in runs:
        if int(data["policy_id"]) != args.policy_id:
            raise SystemExit(f"verify: {data['arm_id']} s{data['seed']} was battled under policy {data['policy_id']}, not {args.policy_id}")
        require_policy(shared_con, runner, args.policy_id, f"verify {data['arm_id']} s{data['seed']}")
        vpid = runner.register(vcon)  # the private database's own row for the same inputs
        top_distinct = _pick_top_distinct_lineups(data["discovered_teams"], VERIFY_TOPK)
        vtids = [int(MDB.add_team(vcon, item["paste"], origin=f"verify:{data['arm_id']}:s{data['seed']}")[0]) for item in top_distinct]
        ensure_complete(
            vcon, vpid, vtids, meta_ids, VERIFY_PER_CELL,
            seed=arm_seed(data["arm_id"], data["seed"], "verify"), runner=runner,
            note=f"issue 645 verify {data['arm_id']} s{data['seed']}",
        )
        recs = MDB.battle_records(vcon, vpid, vtids, meta_ids)
        verified_rows = []
        for item, vtid in zip(top_distinct, vtids):
            sc = MDB.score_records(recs, vtid, meta_map, require_complete=True)
            verified_rows.append(
                {
                    "lineup": item["lineup"],
                    "round": item["round"],
                    "search_wr": float(item["wr"]),
                    "verified_wr": float(sc["score"]),
                    "verified_battles": int(sc["battles"]),
                    "paste": item["paste"],
                }
            )
        key = f"{data['arm_id']}_s{data['seed']}"
        results[key] = {
            "arm_id": data["arm_id"],
            "reader_name": data["reader_name"],
            "seed": data["seed"],
            "verified_best_wr": max(r["verified_wr"] for r in verified_rows),
            "verified_top8_mean_wr": float(np.mean([r["verified_wr"] for r in verified_rows])),
            "verified_ge_500": int(sum(1 for r in verified_rows if r["verified_wr"] >= ELITE_CUT)),
            "finalists": verified_rows,
        }
        print(
            f"[verify] {key:32s} best={results[key]['verified_best_wr']:.4f}  "
            f"top8={results[key]['verified_top8_mean_wr']:.4f}  >=0.500: {results[key]['verified_ge_500']}/8",
            flush=True,
        )
    out_path = out_dir / f"verify_summary_{args_suffix(args)}.json"
    write_json_atomic(out_path, results)
    print(f"Saved verification summary -> {out_path}")


def _pick_top_distinct_lineups(discovered: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    ranked = sorted(discovered, key=lambda d: -d["wr"])
    picked: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    for item in ranked:
        lk = tuple(item["lineup"])
        if lk in seen:
            continue
        seen.add(lk)
        picked.append(item)
        if len(picked) >= k:
            break
    return picked


# ---------------------------------------------------------------- Stage 5: ECharts Figures
def cmd_figures(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    suffix = args_suffix(args)
    ps_path = out_dir / f"prescreen_{suffix}.json"
    if ps_path.exists():
        _write_prescreen_figures(json.loads(ps_path.read_text()), fig_dir, suffix)
    battle_files = battle_checkpoints(out_dir, args)
    if battle_files:
        verify_path = out_dir / f"verify_summary_{suffix}.json"
        verify = json.loads(verify_path.read_text()) if verify_path.exists() else {}
        _write_battle_figures([json.loads(p.read_text()) for p in battle_files], verify, fig_dir, suffix)
    print(f"Wrote ECharts figures -> {fig_dir}")


def _write_prescreen_figures(ps: dict[str, Any], fig_dir: Path, suffix: str) -> None:
    rows = ps["summary"]
    n_seeds = len(ps["seeds"])
    names = [r["reader_name"] for r in rows]
    qd_gains = [{"value": round(r["qd_gain_mean"], 4), "itemStyle": {"color": r["color"]}} for r in rows]
    bar_opt = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 290, "right": 40, "top": 24, "bottom": 45},
        "xAxis": {"type": "value", "name": "Mean QD-score gain over the starting archive"},
        "yAxis": {"type": "category", "data": list(reversed(names))},
        "series": [{"name": "QD-score gain", "type": "bar", "data": list(reversed(qd_gains))}],
    }
    EC.write_chart(
        bar_opt,
        fig_dir / f"prescreen_qd_gain_{suffix}.html",
        title=f"Battle-free pre-screen of {len(rows)} mutation-schedule variants: archive quality-diversity (QD) score gain",
        subtitle=(f"Scored by the species-bound ridge surrogate | {n_seeds} seeds × {ps['rounds']} rounds × "
                  f"{ps['children_per_round']} children | Stat Points sampler: {ps['stat_sampler']} | "
                  f"archive y axis: {ps['y_axis']}"),
        height=500,
    )

    rounds_x = [f"Round {i}" for i in range(1, ps["rounds"] + 1)]
    top = rows[:7]
    series = [
        {
            "name": r["reader_name"],
            "type": "line",
            "data": [round(v, 4) for v in r["qd_gain_by_round"]],
            "itemStyle": {"color": r["color"]},
            "emphasis": {"focus": "series"},
            "smooth": False,
        }
        for r in top
    ]
    line_opt = {
        "tooltip": {"trigger": "axis"},
        "legend": {"type": "scroll", "bottom": 0},
        "grid": {"left": 65, "right": 30, "top": 24, "bottom": 65},
        "xAxis": {"type": "category", "data": rounds_x},
        "yAxis": {"type": "value", "name": "QD-score gain"},
        "series": series,
    }
    EC.write_chart(
        line_opt,
        fig_dir / f"prescreen_trajectories_{suffix}.html",
        title=f"Top {len(top)} of {len(rows)} pre-screen schedule variants: QD-score gain by round",
        subtitle=(f"Mean over {n_seeds} seeds ({ps['children_per_round']} children per round) | "
                  f"Stat Points sampler: {ps['stat_sampler']} | archive y axis: {ps['y_axis']}"),
        height=440,
    )


def _write_battle_figures(runs: list[dict[str, Any]], verify: dict[str, Any], fig_dir: Path, suffix: str) -> None:
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        by_arm[r["arm_id"]].append(r)
    max_r = max(len(r["rounds"]) for r in runs)
    rounds_x = [f"Round {i}" for i in range(1, max_r + 1)]
    series = []
    for arm_id, rs in sorted(by_arm.items()):
        arm = ARM_BY_ID[arm_id]
        traj = [
            round(float(np.mean([r["rounds"][i]["qd_gain"] for r in rs if len(r["rounds"]) > i])), 4)
            for i in range(max_r)
        ]
        series.append(
            {
                "name": arm.reader_name,
                "type": "line",
                "data": traj,
                "itemStyle": {"color": arm.color},
                "emphasis": {"focus": "series"},
            }
        )
    first = runs[0]
    opt = {
        "tooltip": {"trigger": "axis"},
        "legend": {"bottom": 0},
        "grid": {"left": 65, "right": 30, "top": 24, "bottom": 55},
        "xAxis": {"type": "category", "data": rounds_x},
        "yAxis": {"type": "value", "name": "QD-score gain"},
        "series": series,
    }
    EC.write_chart(
        opt,
        fig_dir / f"foulplay_trajectories_{suffix}.html",
        title="Real Foul Play battles: archive QD-score gain of the shortlisted mutation schedules",
        subtitle=(f"Foul Play deterministic argmax (policy {first.get('policy_id', DEFAULT_BATTLE_POLICY_ID)}) | "
                  f"8×8 archive seeded from "
                  f"{first.get('start_teams', 500)} {'random legal' if first.get('start') == 'random' else 'pilot'} teams | "
                  f"{first['rounds_planned']} rounds × {first['children_per_round']} children, "
                  f"1 battle per top-50 meta team"),
        height=440,
    )
    if not verify:
        return
    arm_ids = sorted({v["arm_id"] for v in verify.values()})
    names = [ARM_BY_ID[a].reader_name for a in arm_ids]

    def per_arm(field: str) -> list[float]:
        return [round(float(np.mean([v[field] for v in verify.values() if v["arm_id"] == a])), 4) for a in arm_ids]

    bar_opt = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"bottom": 0},
        "grid": {"left": 290, "right": 40, "top": 24, "bottom": 55},
        "xAxis": {"type": "value", "name": "Win rate against the top-50 meta teams", "min": 0.3, "max": 0.8},
        "yAxis": {"type": "category", "data": names},
        "series": [
            {"name": "Best re-battled team", "type": "bar", "data": per_arm("verified_best_wr"), "emphasis": {"focus": "series"}},
            {"name": "Mean of the top 8 re-battled teams", "type": "bar", "data": per_arm("verified_top8_mean_wr"), "emphasis": {"focus": "series"}},
        ],
    }
    EC.write_chart(
        bar_opt,
        fig_dir / f"foulplay_verified_{suffix}.html",
        title="Re-battled win rate of each schedule's top 8 distinct line-ups",
        subtitle=f"{VERIFY_PER_CELL} fresh battles per top-50 meta team, in a private database apart from the search battles",
        height=360,
    )


# ---------------------------------------------------------------- Census of logged teams
def cmd_census(args: argparse.Namespace) -> None:
    """Count the distinct teams in prescreen --log-teams files and estimate the Foul Play battle time to label them."""
    con = MDB.connect()
    n_meta = len(load_top50(con))
    files = sorted(Path(args.log_dir).rglob("teams_*.jsonl.gz"))
    if not files:
        raise SystemExit(f"census: no teams_*.jsonl.gz under {args.log_dir}")
    all_h: set[str] = set()
    lineups: set[tuple[str, ...]] = set()
    per_file = {}
    for f in files:
        hs: set[str] = set()
        rows = 0
        with gzip.open(f, "rt") as fh:
            for line in fh:
                rec = json.loads(line)
                rows += 1
                hs.add(rec["h"])
                if rec["h"] not in all_h:
                    lineups.add(lineup_key(ULM.parse_paste(rec["p"])))
                    all_h.add(rec["h"])
        per_file[f.name] = {"proposed": rows, "distinct": len(hs)}
    finals: set[str] = set()
    for pj in Path(args.log_dir).rglob("prescreen_*.json"):
        for run in json.loads(pj.read_text()).get("runs", []):
            finals.update(run.get("final_elite_hashes", []))
    known = set()
    q = sorted(all_h)
    for i in range(0, len(q), 500):
        chunk = q[i:i + 500]
        known |= {r[0] for r in con.execute(
            f"SELECT canon_hash FROM team WHERE canon_hash IN ({','.join('?' * len(chunk))})", chunk)}
    rate = float(args.battles_per_second)
    def hours(n_teams: int) -> float:
        return n_teams * n_meta * args.battles_per_team_per_meta / rate / 3600.0
    report = {
        "files": per_file,
        "distinct_teams": len(all_h),
        "distinct_lineups": len(lineups),
        "already_in_database": len(known),
        "final_archive_elites": len(finals),
        "battles_per_second": rate,
        "meta_teams": n_meta,
        "hours_all_distinct": round(hours(len(all_h) - len(known)), 1),
        "hours_final_elites": round(hours(len(finals)), 2),
    }
    print(json.dumps(report, indent=2))
    write_json_atomic(Path(args.log_dir) / "census.json", report)


def load_top50(con) -> dict[int, float]:
    return {int(r[0]): float(r[1]) for r in con.execute("SELECT team_id, weight FROM team_set WHERE set_name = 'top50'")}


# ---------------------------------------------------------------- Label sweep teams with real battles
def _iter_team_log(log_dir: Path):
    for f in sorted(log_dir.rglob("teams_*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                yield json.loads(line)


def _scan_team_scores(log_dir: Path) -> tuple[dict[str, float], set[str]]:
    """({hash: first surrogate score} for proposed children, hashes of the round-0 starting teams)."""
    score: dict[str, float] = {}
    start_h: set[str] = set()
    for rec in _iter_team_log(log_dir):
        if rec["round"] == 0:
            start_h.add(rec["h"])
        elif rec["h"] not in score:
            score[rec["h"]] = float(rec["wr"])
    return score, start_h


def _fetch_logged_teams(log_dir: Path, want: dict[str, str]) -> dict[str, dict[str, Any]]:
    chosen: dict[str, dict[str, Any]] = {}
    for rec in _iter_team_log(log_dir):
        if rec["h"] in want and rec["h"] not in chosen:
            chosen[rec["h"]] = {"hash": rec["h"], "paste": rec["p"], "set": want[rec["h"]], "arm": rec["arm"],
                                "round": rec["round"], "surrogate_wr": rec["wr"]}
    return chosen


def select_label_set(log_dir: Path, elite_rounds: int, n_sample: int, seed: int, n_bands: int = 10) -> list[dict[str, Any]]:
    """The teams to battle: every final-archive team of the `elite_rounds` runs, plus `n_sample` other teams
    drawn evenly across `n_bands` bands of surrogate score (fixed seed). The random starting teams come too."""
    elite_h: set[str] = set()
    for pj in (log_dir / f"r{elite_rounds}").glob("prescreen_*.json"):
        for run in json.loads(pj.read_text())["runs"]:
            elite_h.update(run["final_elite_hashes"])
    score, start_h = _scan_team_scores(log_dir)
    pool = sorted(h for h in score if h not in elite_h and h not in start_h)
    vals = np.array([score[h] for h in pool])
    edges = np.quantile(vals, np.linspace(0, 1, n_bands + 1)[1:-1])
    band = np.digitize(vals, edges)
    rng = np.random.default_rng(seed)
    per_band = [n_sample // n_bands + (1 if b < n_sample % n_bands else 0) for b in range(n_bands)]
    sample_h: set[str] = set()
    for b in range(n_bands):
        idx = np.flatnonzero(band == b)
        sample_h.update(pool[i] for i in rng.choice(idx, size=min(per_band[b], len(idx)), replace=False))
    want = {**{h: "start" for h in start_h}, **{h: "elite" for h in elite_h}, **{h: "sample" for h in sample_h}}
    chosen = _fetch_logged_teams(log_dir, want)
    missing = set(want) - set(chosen)
    if missing:
        raise RuntimeError(f"{len(missing)} selected teams have no paste in the logs")
    order = {"start": 0, "elite": 1, "sample": 2}
    return sorted(chosen.values(), key=lambda r: (order[r["set"]], r["hash"]))


def cmd_label_teams(args: argparse.Namespace) -> None:
    """Pick the label set from a --log-teams sweep, store the teams, battle each once against every meta team
    (in chunks, resumable through the database), and write a dataset folder the surrogate can train on."""
    out = Path(args.dataset_dir)
    (out / "evidence").mkdir(parents=True, exist_ok=True)
    sel_path = out / "selection.json"
    if sel_path.exists():
        sel = json.loads(sel_path.read_text())
    else:
        sel = select_label_set(Path(args.log_dir), args.elite_rounds, args.n_sample, args.sample_seed)
        write_json_atomic(sel_path, sel)
    counts = {k: sum(1 for r in sel if r["set"] == k) for k in ("start", "elite", "sample")}
    print(f"[label] {len(sel)} teams {counts}", flush=True)

    con = MDB.connect()
    runner = _make_runner(args.workers, out / "evidence", args=args)
    require_policy(con, runner, args.policy_id, "label-teams")
    top50 = load_top50(con)
    meta_ids = sorted(top50)
    val = SV.Validator()
    try:
        with con:
            ids = [int(MDB.add_team(con, r["paste"], f"randstart_label_645:{r['set']}", val)[0]) for r in sel]
    finally:
        val.close()
    for r, tid in zip(sel, ids):
        r["team_id"] = tid
    write_json_atomic(sel_path, sel)
    write_json_atomic(out / "pilot_teams.json", {
        "issue": 645, "rule": "random-start sweep teams: start + final-archive elites + score-banded sample",
        "seed": args.sample_seed, "n": len(ids), "team_ids": ids, "sets": counts})
    (out / "policy_id").write_text(f"{args.policy_id}\n")
    t0 = time.perf_counter()
    for i in range(0, len(ids), args.chunk):
        part = ids[i:i + args.chunk]
        if not MDB.plan(con, args.policy_id, part, meta_ids, 1):
            continue
        ensure_complete(con, args.policy_id, part, meta_ids, 1, seed=arm_seed("randstart_label", args.sample_seed),
                        runner=runner, note=f"issue 645 random-start labels {i}-{i + len(part)}")
        done = i + len(part)
        rate = done / max(1e-9, time.perf_counter() - t0)
        print(f"[label] {done}/{len(ids)} teams battled ({(len(ids) - done) / max(rate, 1e-9) / 3600:.1f} h left at this pace)",
              flush=True)
    print("[label] LABELS_DONE", flush=True)


def merge_datasets(dirs: list[Path], out: Path) -> None:
    """One dataset folder over several: union of team ids, union of policy ids, evidence folders symlinked."""
    (out / "evidence").mkdir(parents=True, exist_ok=True)
    ids: list[int] = []
    pids: set[int] = set()
    for d in dirs:
        ids += [int(t) for t in json.loads((d / "pilot_teams.json").read_text())["team_ids"]]
        pids |= {int(x) for x in (d / "policy_id").read_text().strip().split(",") if x.strip()}
        for sub in (d / "evidence").iterdir():
            link = out / "evidence" / f"{d.name}__{sub.name}"
            if not link.exists():
                link.symlink_to(sub.resolve())
    write_json_atomic(out / "pilot_teams.json", {"issue": 645, "merged_from": [str(d) for d in dirs],
                                                 "team_ids": sorted(set(ids))})
    (out / "policy_id").write_text(",".join(map(str, sorted(pids))) + "\n")


def _fit_score(SR, teams, wr, turns, seed: int = 419):
    return SR.fit_surrogate("surr_ridge_species_bound", teams, np.asarray(wr), np.asarray(turns), seed=seed)


def _agreement(pred: np.ndarray, real: np.ndarray) -> dict[str, float]:
    from scipy.stats import spearmanr
    resid = pred - real
    ss = float(np.sum((real - real.mean()) ** 2))
    return {"n": len(real), "real_mean": round(float(real.mean()), 4), "pred_mean": round(float(pred.mean()), 4),
            "bias": round(float(resid.mean()), 4), "rmse": round(float(np.sqrt(np.mean(resid ** 2))), 4),
            "r2": round(1.0 - float(np.sum(resid ** 2)) / ss, 4) if ss > 0 else float("nan"),
            "spearman": round(float(spearmanr(pred, real).statistic), 4)}


def cmd_surrogate_check(args: argparse.Namespace) -> None:
    """How wrong the old surrogate (fitted on --base-dir) was on the newly battled teams, by set, and how well a
    surrogate retrained on base + new teams predicts held-out new teams (5-fold). Writes --merged-dir for reuse."""
    con = MDB.connect()
    SR = _load_surrogate_module(args.surrogate_module)
    base = load_pilot_dataset(con, Path(args.base_dir))
    new = load_pilot_dataset(con, Path(args.labeled_dir))
    sel = {r["team_id"]: r["set"] for r in json.loads((Path(args.labeled_dir) / "selection.json").read_text())}
    sets = np.array([sel[t] for t in new["team_ids"]])
    real = np.asarray(new["wr49"])
    old = _fit_score(SR, base["teams"], base["wr49"], base["turns49"])
    old_pred = np.asarray(old.predict(new["teams"])[0])
    report: dict[str, Any] = {"old_surrogate_on_new_teams": {
        k: _agreement(old_pred[sets == k], real[sets == k]) for k in ("start", "elite", "sample") if (sets == k).any()}}
    report["old_surrogate_on_new_teams"]["all"] = _agreement(old_pred, real)
    folds = np.random.default_rng(args.cv_seed).permutation(len(real)) % 5
    cv_pred = np.zeros_like(real)
    for k in range(5):
        tr, te = folds != k, folds == k
        m = _fit_score(SR, base["teams"] + [t for t, f in zip(new["teams"], tr) if f],
                       list(base["wr49"]) + list(real[tr]), list(base["turns49"]) + list(np.asarray(new["turns49"])[tr]))
        cv_pred[te] = np.asarray(m.predict([t for t, f in zip(new["teams"], te) if f])[0])
    report["retrained_surrogate_5fold_on_new_teams"] = {
        k: _agreement(cv_pred[sets == k], real[sets == k]) for k in ("start", "elite", "sample") if (sets == k).any()}
    report["retrained_surrogate_5fold_on_new_teams"]["all"] = _agreement(cv_pred, real)
    merge_datasets([Path(args.base_dir), Path(args.labeled_dir)], Path(args.merged_dir))
    report["merged_dataset"] = {"dir": args.merged_dir, "teams": len(base["team_ids"]) + len(new["team_ids"])}
    print(json.dumps(report, indent=2))
    write_json_atomic(Path(args.labeled_dir) / "surrogate_check.json", report)


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot-dir", default=str(PILOT_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--stat-sampler", choices=("sobol", "lhs", "iid"), default="sobol")
    ap.add_argument("--y-axis", choices=("mean_speed", "phys_share", "turns", "speed_sd"), default="mean_speed")
    ap.add_argument("--rounds", type=int, default=N_ROUNDS)
    ap.add_argument("--children-per-round", type=int, default=CHILDREN_PER_ROUND)
    ap.add_argument("--start", choices=("pilot", "random"), default="pilot",
                    help="seed the round-0 archive from the 500 generated pilot teams, or from random legal teams")
    ap.add_argument("--start-teams", type=int, default=500, help="number of random starting teams (--start random)")
    ap.add_argument("--start-seed", type=int, default=447, help="seed for the random starting teams (--start random)")
    ap.add_argument("--policy-id", type=int, default=DEFAULT_BATTLE_POLICY_ID,
                    help="Foul Play policy the battles must hash to")
    ap.add_argument("--iterations", type=int, default=None,
                    help="Rust search iterations per turn (default: RustMatchupRunner default 10,000)")
    ap.add_argument("--preview-leads-first", action=argparse.BooleanOptionalAction, default=None,
                    help="leads-first Team Preview (default: RustMatchupRunner default, enabled)")
    ap.add_argument("--lazy-expand", action=argparse.BooleanOptionalAction, default=None,
                    help="lazy node expansion (default: RustMatchupRunner default, enabled)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("preflight")

    p_pre = sub.add_parser("prescreen")
    p_pre.add_argument("--seeds", default="11,22,33,44,55")
    p_pre.add_argument("--arms", default="")
    p_pre.add_argument("--surrogate-module", default="")
    p_pre.add_argument("--skip-validator", action="store_true")
    p_pre.add_argument("--no-replay", action="store_true")
    p_pre.add_argument("--log-teams", action="store_true",
                       help="write every proposed team (canonical hash, paste, arm, seed, round, surrogate score) to "
                            "teams_<suffix>_r<rounds>.jsonl.gz in --out-dir")
    p_pre.add_argument("--parent-selector", choices=("uniform", "curiosity", "softmax05", "softmax10", "ucb", "frontier"), default="uniform")

    p_bat = sub.add_parser("battle")
    p_bat.add_argument("--arms", required=True)
    p_bat.add_argument("--seeds", default="11")
    p_bat.add_argument("--workers", type=int, default=4)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--workers", type=int, default=4)

    sub.add_parser("figures")

    p_cen = sub.add_parser("census")
    p_cen.add_argument("--log-dir", required=True)
    p_cen.add_argument("--battles-per-second", type=float, default=5.0,
                       help="measured Foul Play rate on this laptop (policy 13, 8 workers)")
    p_cen.add_argument("--battles-per-team-per-meta", type=int, default=1)

    p_lab = sub.add_parser("label-teams")
    p_lab.add_argument("--log-dir", required=True, help="folder of a prescreen --log-teams sweep")
    p_lab.add_argument("--dataset-dir", required=True, help="output: selection, pilot_teams.json, policy_id, evidence")
    p_lab.add_argument("--elite-rounds", type=int, default=1000, help="take the final-archive teams of these runs")
    p_lab.add_argument("--n-sample", type=int, default=4160, help="other teams, drawn evenly across score bands")
    p_lab.add_argument("--sample-seed", type=int, default=645)
    p_lab.add_argument("--chunk", type=int, default=100)
    p_lab.add_argument("--workers", type=int, default=8)

    p_chk = sub.add_parser("surrogate-check")
    p_chk.add_argument("--base-dir", required=True, help="the surrogate's current training set")
    p_chk.add_argument("--labeled-dir", required=True, help="a label-teams dataset")
    p_chk.add_argument("--merged-dir", required=True, help="output: base + labeled, for prescreen --pilot-dir")
    p_chk.add_argument("--surrogate-module", default="")
    p_chk.add_argument("--cv-seed", type=int, default=645)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    dispatch = {
        "preflight": cmd_preflight,
        "prescreen": cmd_prescreen,
        "battle": cmd_battle,
        "verify": cmd_verify,
        "figures": cmd_figures,
        "census": cmd_census,
        "label-teams": cmd_label_teams,
        "surrogate-check": cmd_surrogate_check,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
