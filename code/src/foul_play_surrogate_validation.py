"""Validate and register Regulation M-B win-rate surrogates for Rust Foul Play policy_id = 15 (issue #709).

End-to-end reusable validation and registration CLI:
  1. Policy-shift & overlap diagnostics (policy_id = 15 vs. historical 10/11/13/14 and BC policy_id = 8)
     plus held-out ranks 51-100 & #681 benchmark contamination checks.
  2. 5-fold cross-validation across both feature regimes (team-features-only vs. team + BC policy_id = 8,
     2-battle and 1-battle deployment inputs) and all #507 model families, plus pure policy_id = 15 (500)
     vs. multi-policy policy_id = 15 + 13 (1,000, raw and fold-calibrated).
  3. Out-of-distribution evaluation on the 131 #522 OLMo-generated teams (against historical policy_id = 14
     and fresh policy_id = 15) alongside the historical -22.7 pp / r = 0.441 baseline, plus a prompt-grouped
     mixed-CV arm (grouped by task_id so 5-slot skeletons never cross folds).
  4. ECharts comparison visuals, concise Markdown report, pickle-free model artifact with #677 version stamp,
     and versioned SQLite registration in team_score_predictor / team_predicted_score (leaving historical
     policy_id = 10 predictor rows untouched).

Usage:
    PY=/tmp/vgc-pilot/.venv/bin/python
    $PY code/src/foul_play_surrogate_validation.py preflight
    $PY code/src/foul_play_surrogate_validation.py run
    $PY code/src/foul_play_surrogate_validation.py figures
    $PY code/src/foul_play_surrogate_validation.py register --arm surr_ridge_species_bound_bc --predictor-name ...
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import foul_play_matchup_predictor as MP
import foul_play_surrogate_benchmark as SB
import foul_play_surrogates as SR

DEFAULT_PILOT_DIR = Path.home() / "vgc-data" / "foul_play_label_pilot_p15"
DEFAULT_EXTRA_PILOT_DIR = Path.home() / "vgc-data" / "foul_play_label_pilot_1000"
DEFAULT_EVIDENCE_DIR = Path.home() / "vgc-data" / "rust-matchup"
DEFAULT_OLMO_CSV = Path.home() / "vgc-data" / "olmo_522" / "battles_per_team.csv"
DEFAULT_OUT_DIR = Path.home() / "vgc-data" / "foul_play_surrogate_p15_709"
DEFAULT_MASK_LAB_JSON = HERE.parents[1] / "notes" / "Blog" / "visuals" / "mask-lab-ling" / "data.json"
DEFAULT_OLMO_BENCH_JSON = Path.home() / "vgc-data" / "olmo_sweep_521" / "benchmark_521.json"

SEED = 419
K_FOLDS = 5
BOOTSTRAP = 10000
WR_MARGIN = 0.005
FLOOR_COLOR = "#15803d"
REGMB_FORMAT = "gen9championsvgc2026regmb"


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE.parent, text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- SQLite & evidence loaders
def _top50_weights(con) -> dict[int, float]:
    return {
        int(r[0]): float(r[1])
        for r in con.execute("SELECT team_id, weight FROM team_set WHERE set_name = 'top50'").fetchall()
    }


def _fetch_teams(con, team_ids: list[int]) -> tuple[dict[int, str], dict[int, list[dict[str, Any]]], dict[int, str], dict[int, str]]:
    import matchup_db as MDB

    pastes: dict[int, str] = {}
    species_keys: dict[int, str] = {}
    grid_hashes: dict[int, str] = {}
    for start in range(0, len(team_ids), MDB.SQL_CHUNK):
        chunk = [int(t) for t in team_ids[start : start + MDB.SQL_CHUNK]]
        ph = ",".join("?" * len(chunk))
        rows = con.execute(
            f"SELECT team_id, paste, species_key, grid_hash FROM team WHERE team_id IN ({ph})", chunk
        ).fetchall()
        for tid, paste, sk, gh in rows:
            itid = int(tid)
            pastes[itid] = paste
            species_keys[itid] = sk
            grid_hashes[itid] = gh
    parsed = {tid: MP._parse_paste(pastes[tid]) for tid in team_ids}
    return pastes, parsed, species_keys, grid_hashes


def load_policy_cells(con, policy_id: int, team_ids: list[int], opp_ids: set[int]) -> dict[tuple[int, int], tuple[int, int, int, int]]:
    """Fetch (wins, losses, ties, battles) for (team_id, opp_id) under policy_id using chunked indexed lo/hi scans."""
    import matchup_db as MDB

    tset = {int(t) for t in team_ids}
    oset = {int(o) for o in opp_ids}
    out: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    unique_tids = sorted(tset)
    for start in range(0, len(unique_tids), MDB.SQL_CHUNK):
        chunk = unique_tids[start : start + MDB.SQL_CHUNK]
        ph = ",".join("?" * len(chunk))
        sql_lo = f"SELECT lo, hi, lo_wins, hi_wins, ties, battles FROM cell WHERE policy_id=? AND lo IN ({ph})"
        for lo, hi, lw, hw, ti, ba in con.execute(sql_lo, (policy_id, *chunk)):
            lo, hi = int(lo), int(hi)
            if lo in tset and hi in oset:
                out[(lo, hi)] = (int(lw), int(hw), int(ti), int(ba))
        sql_hi = f"SELECT lo, hi, lo_wins, hi_wins, ties, battles FROM cell WHERE policy_id=? AND hi IN ({ph})"
        for lo, hi, lw, hw, ti, ba in con.execute(sql_hi, (policy_id, *chunk)):
            lo, hi = int(lo), int(hi)
            if hi in tset and lo in oset:
                out[(hi, lo)] = (int(hw), int(lw), int(ti), int(ba))
    return out


def load_policy_turns(con, policy_id: int, team_ids: list[int], opp_ids: set[int]) -> dict[tuple[int, int], tuple[float, int]]:
    """Fetch (turns_sum, turns_battles) from SQLite `cell_turns` for (team_id, opp_id) under policy_id."""
    import matchup_db as MDB

    has_tbl = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='cell_turns'").fetchone()
    if not has_tbl:
        return {}
    tset = {int(t) for t in team_ids}
    oset = {int(o) for o in opp_ids}
    out: dict[tuple[int, int], tuple[float, int]] = {}
    unique_tids = sorted(tset)
    for start in range(0, len(unique_tids), MDB.SQL_CHUNK):
        chunk = unique_tids[start : start + MDB.SQL_CHUNK]
        ph = ",".join("?" * len(chunk))
        sql_lo = f"SELECT lo, hi, turns_sum, turns_battles FROM cell_turns WHERE policy_id=? AND lo IN ({ph})"
        for lo, hi, ts, tb in con.execute(sql_lo, (policy_id, *chunk)):
            lo, hi = int(lo), int(hi)
            if lo in tset and hi in oset and int(tb) > 0:
                out[(lo, hi)] = (float(ts), int(tb))
        sql_hi = f"SELECT lo, hi, turns_sum, turns_battles FROM cell_turns WHERE policy_id=? AND hi IN ({ph})"
        for lo, hi, ts, tb in con.execute(sql_hi, (policy_id, *chunk)):
            lo, hi = int(lo), int(hi)
            if hi in tset and lo in oset and int(tb) > 0:
                out[(hi, lo)] = (float(ts), int(tb))
    return out


def aggregate_panel_turns(
    turns_cells: dict[tuple[int, int], tuple[float, int]],
    team_ids: list[int],
    opp_weights: dict[int, float],
    *,
    weighted: bool = True,
) -> tuple[dict[int, float], dict[int, int]]:
    """Compute per-team mean battle turns (weighted or unweighted over opp_weights) and opponent coverage."""
    turns: dict[int, float] = {}
    cov: dict[int, int] = {}
    for tid in team_ids:
        num, den, n_opp = 0.0, 0.0, 0
        for oid, w in opp_weights.items():
            if oid == tid:
                continue
            rec = turns_cells.get((tid, oid))
            if rec is None or rec[1] <= 0:
                continue
            tsum, tbat = rec
            wt = float(w) if weighted else 1.0
            num += wt * (tsum / tbat)
            den += wt
            n_opp += 1
        if den > 0.0:
            turns[tid] = num / den
        cov[tid] = n_opp
    return turns, cov


def aggregate_panel_wr(
    cells: dict[tuple[int, int], tuple[int, int, int, int]],
    team_ids: list[int],
    opp_weights: dict[int, float],
    *,
    weighted: bool = True,
) -> tuple[dict[int, float], dict[int, int], dict[int, int]]:
    """Compute per-team win rate (weighted or unweighted over opp_weights), opponent coverage, and battle count."""
    wr: dict[int, float] = {}
    cov: dict[int, int] = {}
    bats: dict[int, int] = {}
    for tid in team_ids:
        num, den, n_opp, n_bat = 0.0, 0.0, 0, 0
        for oid, w in opp_weights.items():
            if oid == tid:
                continue
            rec = cells.get((tid, oid))
            if rec is None or rec[3] <= 0:
                continue
            wins, _losses, ties, b = rec
            wt = float(w) if weighted else 1.0
            num += wt * ((wins + 0.5 * ties) / b)
            den += wt
            n_opp += 1
            n_bat += b
        if den > 0.0:
            wr[tid] = num / den
        cov[tid] = n_opp
        bats[tid] = n_bat
    return wr, cov, bats


def _ingest_evidence_safe(
    path: Path,
    team_ids: set[int],
    opp_ids: set[int],
    games: dict[tuple[int, int], dict[int, tuple[float, int]]],
) -> int:
    """Ingest one battles.jsonl, skipping error/incomplete rows cleanly."""
    if not path.exists():
        return 0
    n_rel = 0
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if "error" in rec or "winner" not in rec:
                continue
            p1, p2 = int(rec["p1_team"]), int(rec["p2_team"])
            if p1 in team_ids and p2 in opp_ids:
                tid, oid, row_is_p1 = p1, p2, True
            elif p2 in team_ids and p1 in opp_ids:
                tid, oid, row_is_p1 = p2, p1, False
            else:
                continue
            w = rec["winner"]
            if w is None:
                score = 0.5
            elif (w == "p1" and row_is_p1) or (w == "p2" and not row_is_p1):
                score = 1.0
            else:
                score = 0.0
            turns = int(rec["turns"]) if rec.get("turns") is not None else 0
            g_idx = int(rec["game"])
            games[(tid, oid)][g_idx] = (score, turns)
            n_rel += 1
    return n_rel


def load_evidence_games(
    evidence_roots: list[Path],
    policy_id: int,
    team_ids: set[int],
    opp_ids: set[int],
) -> tuple[dict[tuple[int, int], dict[int, tuple[float, int]]], list[dict[str, Any]]]:
    """Scan evidence directories for battles.jsonl belonging to policy_id and (team_ids x opp_ids)."""
    games: dict[tuple[int, int], dict[int, tuple[float, int]]] = defaultdict(dict)
    used_dirs: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for root in evidence_roots:
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            real = d.resolve()
            if real in seen:
                continue
            cfg_p = d / "config.json"
            if not cfg_p.exists():
                continue
            cfg = json.loads(cfg_p.read_text())
            if int(cfg.get("policy_id", -1)) != policy_id:
                continue
            n_rel = _ingest_evidence_safe(d / "battles.jsonl", team_ids, opp_ids, games)
            if n_rel > 0:
                seen.add(real)
                used_dirs.append({"dir": str(d), "battles": n_rel})
    return games, used_dirs


def load_pilot_panel(
    con,
    pilot_dir: Path,
    *,
    evidence_roots: list[Path],
    policy_id: int | None = None,
    bc_policy_id: int = 8,
) -> dict[str, Any]:
    """Load a diverse pilot panel (teams, policy targets, battle turns, BC policy_id=8 labels, noise floor)."""
    saved = json.loads((pilot_dir / "pilot_teams.json").read_text())
    pid = int(policy_id if policy_id is not None else (pilot_dir / "policy_id").read_text().strip())
    team_ids = [int(t) for t in saved["team_ids"]]
    top50 = _top50_weights(con)
    train_opps_39 = [int(t) for t in saved.get("training_opponents", ())]
    pastes, teams, species_keys, grid_hashes = _fetch_teams(con, team_ids)

    ev_roots = [pilot_dir / "evidence", *evidence_roots]
    games, used_dirs = load_evidence_games(ev_roots, pid, set(team_ids), set(top50))
    reconcile = SB._reconcile_with_sqlite(con, (pid,), games, set(team_ids), set(top50))
    targets = SB._weighted_targets(team_ids, top50, games)

    # Also compute unweighted 49-opp and 39-training-opp win rates from SQLite cells
    sql_cells = load_policy_cells(con, pid, team_ids, set(top50))
    wr49_unw, cov49, bats49 = aggregate_panel_wr(sql_cells, team_ids, top50, weighted=False)
    wr39_w = {o: 1.0 for o in train_opps_39}
    wr39, _, _ = aggregate_panel_wr(sql_cells, team_ids, wr39_w, weighted=False) if train_opps_39 else ({}, {}, {})

    # 39-opp two-battle noise floor (matching #419)
    wr39_nf = None
    if train_opps_39 and all(0 in games[(t, o)] and 1 in games[(t, o)] for t in team_ids for o in train_opps_39):
        h0 = np.array([np.mean([games[(t, o)][0][0] for o in train_opps_39]) for t in team_ids])
        h1 = np.array([np.mean([games[(t, o)][1][0] for o in train_opps_39]) for t in team_ids])
        nv = float(np.mean((h0 - h1) ** 2) / 4.0)
        sr = MP._corr(h0, h1)
        sb_rel = float(2.0 * sr / (1.0 + sr)) if np.isfinite(sr) and sr > -0.999 else float("nan")
        wr39_nf = {
            "wr39_noise_var": nv,
            "wr39_rmse_floor": float(np.sqrt(nv)),
            "wr39_split_r": sr,
            "wr39_sb_reliability": sb_rel,
        }

    # Behaviour-cloning (policy_id = 8) labels on all 49 opponents (weighted + unweighted) and 39 training opps
    bc_cells = load_policy_cells(con, bc_policy_id, team_ids, set(top50))
    bc_wr49, bc_cov49, bc_bats49 = aggregate_panel_wr(bc_cells, team_ids, top50, weighted=True)
    bc_wr49_unw, _, _ = aggregate_panel_wr(bc_cells, team_ids, top50, weighted=False)
    bc_wr39, _, _ = aggregate_panel_wr(bc_cells, team_ids, wr39_w, weighted=False) if train_opps_39 else ({}, {}, {})
    # Draw deterministic 1-battle-per-opponent BC labels for deployment realism
    bc_cells_2tuple = {k: (v[0], v[2], v[3]) for k, v in bc_cells.items()}
    bc_wr49_1b = _draw_weighted_one_battle_bc(bc_cells_2tuple, team_ids, top50, seed=SEED)

    return {
        "policy_id": pid,
        "bc_policy_id": bc_policy_id,
        "pilot_dir": str(pilot_dir),
        "team_ids": team_ids,
        "top50_weights": top50,
        "train_opps_39": train_opps_39,
        "pastes": pastes,
        "teams": teams,
        "species_keys": species_keys,
        "grid_hashes": grid_hashes,
        "wr49": targets["wr49"],
        "wr49_unweighted": wr49_unw,
        "wr39": wr39,
        "turns49": targets["turns49"],
        "battle_noise_floor": {**targets["noise_floor"], **(wr39_nf or {})},
        "bc_wr49": bc_wr49,
        "bc_wr49_unweighted": bc_wr49_unw,
        "bc_wr49_1b": bc_wr49_1b,
        "bc_wr39": bc_wr39,
        "bc_cov49": bc_cov49,
        "bc_bats49": bc_bats49,
        "coverage49": cov49,
        "battles49": bats49,
        "evidence_dirs": used_dirs,
        "reconcile": reconcile,
    }


def _draw_weighted_one_battle_bc(
    bc_cells_wtb: dict[tuple[int, int], tuple[int, int, int]],
    team_ids: list[int],
    opp_weights: dict[int, float],
    *,
    seed: int = SEED,
) -> dict[int, float]:
    """Sample 1 battle per opponent without replacement from stored BC totals, weighted by opp_weights."""
    rng = np.random.default_rng(seed)
    opp_sorted = sorted(opp_weights)
    out: dict[int, float] = {}
    for tid in team_ids:
        total, wsum = 0.0, 0.0
        for oid in opp_sorted:
            if oid == tid:
                continue
            rec = bc_cells_wtb.get((tid, oid))
            if rec is None or rec[2] <= 0:
                continue
            wins, ties, battles = rec
            u = int(rng.integers(0, battles))
            score = 1.0 if u < wins else (0.5 if u < wins + ties else 0.0)
            wt = float(opp_weights[oid])
            total += wt * score
            wsum += wt
        if wsum > 0.0:
            out[tid] = total / wsum
    return out


def load_olmo_522_panel(con, csv_path: Path, top50: dict[int, float], *, target_policy_id: int = 15, bc_policy_id: int = 8) -> dict[str, Any]:
    """Load the 131 unique legal Reg M-B #522 OLMo teams with prompt groups and policy 14/15/8 win rates."""
    with csv_path.open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["format"] == REGMB_FORMAT]
    by_tid: dict[int, dict[str, Any]] = {}
    for r in rows:
        tid = int(r["team_id"])
        if tid not in by_tid:
            by_tid[tid] = {
                "team_id": tid,
                "task_id": r["task_id"],
                "n_visible": int(r["n_visible"]),
                "old_p10_pred": float(r["predictor_team_only"]),
                "csv_p14_wr": float(r["win_rate"]),
                "canon_hash": r["canon_hash"],
            }
        elif by_tid[tid]["task_id"] != r["task_id"]:
            raise ValueError(f"Duplicate #522 team_id={tid} spans multiple task_ids: {by_tid[tid]['task_id']!r} vs {r['task_id']!r}")
    team_ids = sorted(by_tid)
    pastes, teams, species_keys, grid_hashes = _fetch_teams(con, team_ids)
    task_of = {tid: by_tid[tid]["task_id"] for tid in team_ids}
    n_vis_of = {tid: by_tid[tid]["n_visible"] for tid in team_ids}
    old_p10_pred = {tid: by_tid[tid]["old_p10_pred"] for tid in team_ids}

    c14 = load_policy_cells(con, 14, team_ids, set(top50))
    wr14_w, cov14, bats14 = aggregate_panel_wr(c14, team_ids, top50, weighted=True)
    wr14_u, _, _ = aggregate_panel_wr(c14, team_ids, top50, weighted=False)

    c15 = load_policy_cells(con, target_policy_id, team_ids, set(top50))
    wr15_w, cov15, bats15 = aggregate_panel_wr(c15, team_ids, top50, weighted=True)
    wr15_u, _, _ = aggregate_panel_wr(c15, team_ids, top50, weighted=False)

    c8 = load_policy_cells(con, bc_policy_id, team_ids, set(top50))
    bc_w, bc_cov, bc_bats = aggregate_panel_wr(c8, team_ids, top50, weighted=True)
    bc_u, _, _ = aggregate_panel_wr(c8, team_ids, top50, weighted=False)

    # Load policy_id=15 turns from olmo_522/evidence_p15 if present
    olmo_ev = csv_path.parent / "evidence_p15"
    turns15 = {}
    if olmo_ev.exists():
        g15, _ = load_evidence_games([olmo_ev], target_policy_id, set(team_ids), set(top50))
        if len(g15) == len(team_ids) * len(top50):
            turns15 = SB._weighted_targets(team_ids, top50, g15)["turns49"]

    return {
        "team_ids": team_ids,
        "pastes": pastes,
        "teams": teams,
        "species_keys": species_keys,
        "grid_hashes": grid_hashes,
        "task_of": task_of,
        "n_visible_of": n_vis_of,
        "old_p10_pred": old_p10_pred,
        "wr14_weighted": wr14_w,
        "wr14_unweighted": wr14_u,
        "cov14": cov14,
        "bats14": bats14,
        "wr15_weighted": wr15_w,
        "wr15_unweighted": wr15_u,
        "cov15": cov15,
        "bats15": bats15,
        "turns15": turns15,
        "bc_wr49": bc_w,
        "bc_wr49_unweighted": bc_u,
        "bc_cov": bc_cov,
        "bc_bats": bc_bats,
        "n_tasks": len(set(task_of.values())),
    }


# ---------------------------------------------------------------- contamination & policy shift
def _check_mask_lab_hits(mask_lab_json: Path, train_canon: set[str], train_hashes: set[str], missing_files: list[str]) -> tuple[int, int]:
    import heldout as HO
    import mask_lab_foul_play_474 as ML474
    import matchup_db as MDB

    if not mask_lab_json.exists():
        missing_files.append(str(mask_lab_json))
        return 0, 0
    hits, checked = 0, 0
    ref = json.loads(mask_lab_json.read_text())
    for st in ref.get("starts") or ():
        canon = MDB.canonical_paste(ML474.team_to_paste(st["team"]))
        checked += 1
        if MDB.canon_hash(canon) in train_canon or HO.grid_key_text(canon) in train_hashes:
            hits += 1
    return checked, hits


def _check_olmo_521_hits(olmo_bench_json: Path, train_canon: set[str], train_hashes: set[str], missing_files: list[str]) -> tuple[int, int]:
    if not olmo_bench_json.exists():
        missing_files.append(str(olmo_bench_json))
        return 0, 0
    hits, checked = 0, 0
    bench = json.loads(olmo_bench_json.read_text())
    hashes_to_check = [
        t["source_hash"] for t in bench.get("probe_2a_completion") or ()
        if t.get("format") == REGMB_FORMAT and t.get("source_hash")
    ] + [
        r["hash"] for r in (bench.get("probe_1a_ppl") or {}).get("regmb_control") or ()
        if r.get("hash")
    ]
    for h in hashes_to_check:
        checked += 1
        if h in train_canon or h in train_hashes:
            hits += 1
    return checked, hits


def _check_olmo_522_hits(con, olmo_csv: Path | None, train_ids: set[int], train_canon: set[str], train_hashes: set[str], missing_files: list[str]) -> tuple[int, int]:
    import matchup_db as MDB

    if olmo_csv is None:
        return 0, 0
    if not olmo_csv.exists():
        missing_files.append(str(olmo_csv))
        return 0, 0
    with olmo_csv.open() as fh:
        fill_rows = [r for r in csv.DictReader(fh) if r.get("format") == REGMB_FORMAT]
    fill_tids = sorted({int(r["team_id"]) for r in fill_rows})
    fill_chashes = {str(r["canon_hash"]) for r in fill_rows if r.get("canon_hash")}
    fill_ghashes: set[str] = set()
    for start in range(0, len(fill_tids), MDB.SQL_CHUNK):
        chunk = fill_tids[start : start + MDB.SQL_CHUNK]
        ph = ",".join("?" * len(chunk))
        for (gh,) in con.execute(f"SELECT grid_hash FROM team WHERE team_id IN ({ph})", chunk):
            if gh:
                fill_ghashes.add(str(gh))
    hits = len(set(fill_tids) & train_ids) + len(fill_chashes & train_canon) + len(fill_ghashes & train_hashes)
    return len(fill_tids), hits


def check_contamination(
    con,
    training_grid_hashes: dict[int, str],
    training_pastes: dict[int, str],
    *,
    mask_lab_json: Path = DEFAULT_MASK_LAB_JSON,
    olmo_bench_json: Path = DEFAULT_OLMO_BENCH_JSON,
    olmo_csv: Path | None = DEFAULT_OLMO_CSV,
    require_benchmark_files: bool = False,
) -> dict[str, Any]:
    """Verify zero held-out ranks 51-100 leakage and zero #681/#521/#522 benchmark contamination."""
    import heldout as HO
    import matchup_db as MDB

    held_id = HO.identities()
    train_ids = {int(t) for t in training_grid_hashes} | {int(t) for t in training_pastes}
    train_hashes = {h for h in training_grid_hashes.values() if h}
    train_canon = {MDB.canon_hash(MDB.canonical_paste(p)) for p in training_pastes.values()}
    held_hits = len(train_hashes & held_id)
    top50_ids = {int(r[0]) for r in con.execute("SELECT team_id FROM team_set WHERE set_name='top50'")}
    top50_hits = len(train_ids & top50_ids)

    missing_files: list[str] = []
    mask_lab_checked, mask_lab_hits = _check_mask_lab_hits(mask_lab_json, train_canon, train_hashes, missing_files)
    olmo_src_checked, olmo_src_hits = _check_olmo_521_hits(olmo_bench_json, train_canon, train_hashes, missing_files)
    olmo_fill_checked, olmo_fill_hits = _check_olmo_522_hits(con, olmo_csv, train_ids, train_canon, train_hashes, missing_files)

    if require_benchmark_files and missing_files:
        raise FileNotFoundError(f"Required benchmark contamination file(s) missing: {missing_files}")

    p15_held_cells = MDB.held_out_cell_count(con, 15)
    return {
        "held_out_ranks_51_100_in_training": held_hits,
        "top50_in_training": top50_hits,
        "policy_15_held_out_cells_in_db": p15_held_cells,
        "mask_lab_unmasked_starts_checked": mask_lab_checked,
        "mask_lab_unmasked_starts_hits": mask_lab_hits,
        "olmo_521_source_teams_checked": olmo_src_checked,
        "olmo_521_source_teams_hits": olmo_src_hits,
        "olmo_522_fills_checked": olmo_fill_checked,
        "olmo_522_fills_hits": olmo_fill_hits,
        "missing_benchmark_files": missing_files,
        "passed": bool(
            held_hits == 0
            and top50_hits == 0
            and p15_held_cells == 0
            and mask_lab_hits == 0
            and olmo_src_hits == 0
            and olmo_fill_hits == 0
            and (not require_benchmark_files or not missing_files)
        ),
    }


def _pair_shift_stats(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Compare target array `a` against reference array `b` (shift = a - b)."""
    diff = a - b
    n = len(a)
    se = (100.0 * float(diff.std(ddof=1) / np.sqrt(n))) if n > 1 else 0.0
    r_val = float(MP._corr(a, b)) if n > 1 else 0.0
    rho_val = float(MP.metrics_of(a, b)["spearman_rho"]) if n > 1 else 0.0
    mae_pp = round(100.0 * float(np.mean(np.abs(diff))), 3) if n > 0 else 0.0
    return {
        "n": n,
        "mean_target": round(float(a.mean()), 5) if n > 0 else 0.0,
        "sd_target": round(float(a.std()), 5) if n > 0 else 0.0,
        "mean_ref": round(float(b.mean()), 5) if n > 0 else 0.0,
        "sd_ref": round(float(b.std()), 5) if n > 0 else 0.0,
        "mean_shift_pp": round(100.0 * float(diff.mean()), 3) if n > 0 else 0.0,
        "se_shift_pp": round(se, 3),
        "mae_pp": mae_pp,
        "mad_pp": mae_pp,
        "rmse": round(float(np.sqrt(np.mean(diff**2))), 5) if n > 0 else 0.0,
        "pearson_r": round(r_val, 5) if np.isfinite(r_val) else None,
        "spearman_rho": round(rho_val, 5) if np.isfinite(rho_val) else None,
    }


def compute_policy_shift(
    con, p15_panel: dict[str, Any], p13_panel: dict[str, Any] | None, olmo_panel: dict[str, Any]
) -> dict[str, Any]:
    """Quantify policy shift between policy_id=15 and historical 10, 11, 13, 14, and BC policy_id=8."""
    top50 = p15_panel["top50_weights"]
    tids = p15_panel["team_ids"]
    y15 = np.array([p15_panel["wr49"][t] for t in tids], dtype=np.float64)
    y8 = np.array([p15_panel["bc_wr49"][t] for t in tids], dtype=np.float64)

    out: dict[str, Any] = {"pilot_500": {}, "meta_49": {}, "olmo_522_131": {}, "p13_expansion_500": {}}
    out["pilot_500"]["p15_vs_bc8"] = _pair_shift_stats(y15, y8)

    for hist_pid in (10, 11):
        c_h = load_policy_cells(con, hist_pid, tids, set(top50))
        wr_h, _, _ = aggregate_panel_wr(c_h, tids, top50, weighted=True)
        if len(wr_h) == len(tids):
            yh = np.array([wr_h[t] for t in tids], dtype=np.float64)
            out["pilot_500"][f"p15_vs_p{hist_pid}"] = _pair_shift_stats(y15, yh)

    # Meta x Meta (49 top50 teams)
    meta_ids = sorted(top50)
    c15_m = load_policy_cells(con, 15, meta_ids, set(top50))
    m15, _, _ = aggregate_panel_wr(c15_m, meta_ids, top50, weighted=False)
    ym15 = np.array([m15[t] for t in meta_ids], dtype=np.float64)
    for hist_pid in (8, 10, 11):
        c_hm = load_policy_cells(con, hist_pid, meta_ids, set(top50))
        mh, _, _ = aggregate_panel_wr(c_hm, meta_ids, top50, weighted=False)
        if len(mh) == len(meta_ids):
            ymh = np.array([mh[t] for t in meta_ids], dtype=np.float64)
            out["meta_49"][f"p15_vs_p{hist_pid}"] = _pair_shift_stats(ym15, ymh)

    # #522 OLMo 131 teams: p15 vs p14 (and vs BC8)
    o_ids = olmo_panel["team_ids"]
    if len(olmo_panel["wr15_unweighted"]) == len(o_ids) and len(olmo_panel["wr14_unweighted"]) == len(o_ids):
        yo15 = np.array([olmo_panel["wr15_unweighted"][t] for t in o_ids], dtype=np.float64)
        yo14 = np.array([olmo_panel["wr14_unweighted"][t] for t in o_ids], dtype=np.float64)
        out["olmo_522_131"]["p15_vs_p14_unweighted"] = _pair_shift_stats(yo15, yo14)
        yo15w = np.array([olmo_panel["wr15_weighted"][t] for t in o_ids], dtype=np.float64)
        yo14w = np.array([olmo_panel["wr14_weighted"][t] for t in o_ids], dtype=np.float64)
        out["olmo_522_131"]["p15_vs_p14_weighted"] = _pair_shift_stats(yo15w, yo14w)
        if len(olmo_panel["bc_wr49_unweighted"]) == len(o_ids):
            yobc = np.array([olmo_panel["bc_wr49_unweighted"][t] for t in o_ids], dtype=np.float64)
            out["olmo_522_131"]["p15_vs_bc8_unweighted"] = _pair_shift_stats(yo15, yobc)
            out["olmo_522_131"]["p14_vs_bc8_unweighted"] = _pair_shift_stats(yo14, yobc)

    if p13_panel is not None:
        y13 = np.array([p13_panel["wr49"][t] for t in p13_panel["team_ids"]], dtype=np.float64)
        bc13 = np.array([p13_panel["bc_wr49"][t] for t in p13_panel["team_ids"]], dtype=np.float64)
        out["p13_expansion_500"] = {
            "n_teams": len(p13_panel["team_ids"]),
            "overlap_with_p15_pilot": len(set(p13_panel["team_ids"]) & set(tids)),
            "p13_wr49_mean": round(float(y13.mean()), 5),
            "p13_wr49_sd": round(float(y13.std()), 5),
            "p15_wr49_mean": round(float(y15.mean()), 5),
            "p15_wr49_sd": round(float(y15.std()), 5),
            "p13_vs_bc8": _pair_shift_stats(y13, bc13),
        }
    return out


# ---------------------------------------------------------------- metrics & calibration
def _calibration_metrics(pred: np.ndarray, sd: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(sd, dtype=np.float64)
    if len(p) == 0:
        return {
            "bias": 0.0,
            "bias_pp": 0.0,
            "cal_slope": None,
            "cal_intercept": None,
            "quintile_ece": 0.0,
            "mean_sd": 0.0,
            "z_mean": None,
            "z_std": None,
            "within_1sd": None,
            "within_2sd": None,
            "n_zero_sd": 0,
        }
    bias = float(np.mean(p - y))
    slope: float | None = None
    intercept: float | None = None
    if len(p) > 1 and float(np.std(p)) > 1e-12:
        coef = np.polyfit(p, y, 1)
        slope, intercept = float(coef[0]), float(coef[1])
    # Quintile calibration error (mean absolute bin bias)
    order = np.argsort(p)
    bins = np.array_split(order, min(5, len(p)))
    ece = float(np.mean([abs(float(np.mean(p[b] - y[b]))) for b in bins if len(b) > 0]))
    valid = s > 1e-12
    n_zero_sd = int(np.sum(~valid))
    if np.any(valid):
        z = (y[valid] - p[valid]) / s[valid]
        z_mean: float | None = float(np.mean(z))
        z_std: float | None = float(np.std(z))
        within_1sd: float | None = float(np.mean(np.abs(z) <= 1.0))
        within_2sd: float | None = float(np.mean(np.abs(z) <= 2.0))
        mean_sd = float(np.mean(s[valid]))
    else:
        z_mean = z_std = within_1sd = within_2sd = None
        mean_sd = 0.0
    return {
        "bias": bias,
        "bias_pp": round(100.0 * bias, 3),
        "cal_slope": slope,
        "cal_intercept": intercept,
        "quintile_ece": ece,
        "mean_sd": mean_sd,
        "z_mean": z_mean,
        "z_std": z_std,
        "within_1sd": within_1sd,
        "within_2sd": within_2sd,
        "n_zero_sd": n_zero_sd,
    }


def _summarize_predictions(
    pred: np.ndarray, sd: np.ndarray, y_true: np.ndarray, boot_idx: np.ndarray
) -> dict[str, Any]:
    m = MP.metrics_of(pred, y_true)
    ci = MP._bootstrap_metric_ci(pred, y_true, boot_idx)
    cal = _calibration_metrics(pred, sd, y_true)
    return {**m, "ci95": ci, "calibration": cal}


# ---------------------------------------------------------------- CV evaluators
def evaluate_regime_cv(
    panel: dict[str, Any],
    folds: list[list[int]],
    arm_ids: tuple[str, ...],
    *,
    use_bc: bool,
    boot: int = BOOTSTRAP,
    seed: int = SEED,
    keep_models: bool = False,
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """Run shared 5-fold CV for either team-only or team + BC arms (2-battle + 1-battle deploy BC)."""
    team_ids = panel["team_ids"]
    idx_of = {tid: i for i, tid in enumerate(team_ids)}
    n = len(team_ids)
    y_wr = np.array([panel["wr49"][t] for t in team_ids], dtype=np.float64)
    y_tu = np.array([panel["turns49"][t] for t in team_ids], dtype=np.float64)
    bc2_all = np.array([panel["bc_wr49"][t] for t in team_ids], dtype=np.float64)
    bc1_all = np.array([panel["bc_wr49_1b"][t] for t in team_ids], dtype=np.float64)
    noise_var = float(panel["battle_noise_floor"].get("wr49_noise_var") or 0.0)
    k_opp = len(panel["top50_weights"])

    oof_wr = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}
    sd_wr = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}
    oof_wr_1b = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}
    sd_wr_1b = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}
    oof_tu = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}
    fit_times: dict[str, list[float]] = {a: [] for a in arm_ids}
    fold_models: dict[str, list[Any]] = {a: [] for a in arm_ids}

    for fi, test_ids in enumerate(folds):
        te_set = set(test_ids)
        tr_ids = [t for t in team_ids if t not in te_set]
        tr_teams = [panel["teams"][t] for t in tr_ids]
        te_teams = [panel["teams"][t] for t in test_ids]
        tr_wr = np.array([panel["wr49"][t] for t in tr_ids], dtype=np.float64)
        tr_tu = np.array([panel["turns49"][t] for t in tr_ids], dtype=np.float64)
        tr_bc = np.array([panel["bc_wr49"][t] for t in tr_ids], dtype=np.float64) if use_bc else None
        te_idx = np.array([idx_of[t] for t in test_ids], dtype=np.int64)
        te_bc2 = bc2_all[te_idx] if use_bc else None
        te_bc1 = bc1_all[te_idx] if use_bc else None
        n_te = len(test_ids)

        for arm_id in arm_ids:
            m = SR.fit_surrogate(
                arm_id, tr_teams, tr_wr, tr_tu, seed=seed + fi * 17, bc_wr=tr_bc, target_noise_var=noise_var
            )
            pw, sw, pt, _ = m.predict_with_std(
                te_teams,
                bc_wr=te_bc2,
                bc_battles=np.full(n_te, 2 * k_opp) if use_bc else None,
                bc_opponents=np.full(n_te, k_opp) if use_bc else None,
            )
            oof_wr[arm_id][te_idx] = pw
            sd_wr[arm_id][te_idx] = sw
            oof_tu[arm_id][te_idx] = pt
            if use_bc:
                pw1, sw1, _, _ = m.predict_with_std(
                    te_teams,
                    bc_wr=te_bc1,
                    bc_battles=np.full(n_te, k_opp),
                    bc_opponents=np.full(n_te, k_opp),
                )
                oof_wr_1b[arm_id][te_idx] = pw1
                sd_wr_1b[arm_id][te_idx] = sw1
            fit_times[arm_id].append(float(m.fit_seconds))
            if keep_models:
                fold_models[arm_id].append(m)

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(boot, n))
    baseline_arm = "surr_ridge_bag49_bc" if use_bc else "surr_ridge_bag49"
    arms_out: dict[str, Any] = {}
    for arm_id in arm_ids:
        entry = {
            "reader_name": SR.ARM_SPECS[arm_id].reader_name,
            "wr49": _summarize_predictions(oof_wr[arm_id], sd_wr[arm_id], y_wr, boot_idx),
            "turns49": MP.metrics_of(oof_tu[arm_id], y_tu),
            "fit_seconds_mean": round(float(np.mean(fit_times[arm_id])), 4),
            "per_fold_rmse": [
                float(MP.metrics_of(oof_wr[arm_id][[idx_of[t] for t in f]], y_wr[[idx_of[t] for t in f]])["rmse"])
                for f in folds
            ],
            "oof_pred": [float(v) for v in oof_wr[arm_id]],
        }
        if use_bc:
            entry["wr49_deploy_1b"] = _summarize_predictions(oof_wr_1b[arm_id], sd_wr_1b[arm_id], y_wr, boot_idx)
        arms_out[arm_id] = entry

    comparisons = {}
    for a in arm_ids:
        if a == baseline_arm or baseline_arm not in oof_wr:
            continue
        comp = MP.paired_bootstrap_ci(oof_wr[a], oof_wr[baseline_arm], y_wr, boot_idx, margin=WR_MARGIN)
        diffs = [arms_out[a]["per_fold_rmse"][i] - arms_out[baseline_arm]["per_fold_rmse"][i] for i in range(len(folds))]
        comp["folds_better"] = sum(1 for d in diffs if d < 0.0)
        comparisons[f"{a}_minus_{baseline_arm}"] = comp

    return {"n_teams": n, "use_bc": use_bc, "arms": arms_out, "comparisons": comparisons}, fold_models


def evaluate_multipolicy_cv(
    con,
    p15_panel: dict[str, Any],
    p13_panel: dict[str, Any],
    folds: list[list[int]],
    arm_ids: tuple[str, ...],
    *,
    use_bc: bool,
    calibrate_p13: bool,
    boot: int = BOOTSTRAP,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train on (400 p15 train fold + 500 p13 expansion) and evaluate strictly on held-out p15 folds.

    When calibrate_p13=True, estimates linear p11 -> p15 shift strictly inside each training fold's 400
    canonical pilot teams (which have both p11 and p15 labels) and applies it to p13 labels (same 30k engine
    family as p11), guaranteeing zero test-fold leakage.
    """
    tids15 = p15_panel["team_ids"]
    idx_of = {tid: i for i, tid in enumerate(tids15)}
    n = len(tids15)
    y_wr = np.array([p15_panel["wr49"][t] for t in tids15], dtype=np.float64)
    bc2_15 = np.array([p15_panel["bc_wr49"][t] for t in tids15], dtype=np.float64)
    bc1_15 = np.array([p15_panel["bc_wr49_1b"][t] for t in tids15], dtype=np.float64)
    k_opp = len(p15_panel["top50_weights"])
    noise_var = float(p15_panel["battle_noise_floor"].get("wr49_noise_var") or 0.0)

    # Load p11 labels for the 500 canonical pilot teams if calibrating p13 -> p15
    p11_wr: dict[int, float] = {}
    if calibrate_p13:
        c11 = load_policy_cells(con, 11, tids15, set(p15_panel["top50_weights"]))
        p11_wr, _, _ = aggregate_panel_wr(c11, tids15, p15_panel["top50_weights"], weighted=True)

    tids13 = p13_panel["team_ids"]
    teams13 = [p13_panel["teams"][t] for t in tids13]
    wr13_raw = np.array([p13_panel["wr49"][t] for t in tids13], dtype=np.float64)
    tu13_raw = np.array([p13_panel["turns49"][t] for t in tids13], dtype=np.float64)
    bc13 = np.array([p13_panel["bc_wr49"][t] for t in tids13], dtype=np.float64)

    oof_wr = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}
    sd_wr = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}
    oof_wr_1b = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}
    sd_wr_1b = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}

    for fi, test_ids in enumerate(folds):
        te_set = set(test_ids)
        tr_ids = [t for t in tids15 if t not in te_set]
        tr_wr15 = np.array([p15_panel["wr49"][t] for t in tr_ids], dtype=np.float64)
        tr_tu15 = np.array([p15_panel["turns49"][t] for t in tr_ids], dtype=np.float64)

        if calibrate_p13 and len(p11_wr) == n:
            tr_wr11 = np.array([p11_wr[t] for t in tr_ids], dtype=np.float64)
            slope, intercept = np.polyfit(tr_wr11, tr_wr15, 1)
            wr13_use = np.clip(intercept + slope * wr13_raw, 0.0, 1.0)
        else:
            wr13_use = wr13_raw

        tr_teams = [p15_panel["teams"][t] for t in tr_ids] + teams13
        tr_wr = np.concatenate([tr_wr15, wr13_use])
        tr_tu = np.concatenate([tr_tu15, tu13_raw])
        tr_bc = (
            np.concatenate([np.array([p15_panel["bc_wr49"][t] for t in tr_ids], dtype=np.float64), bc13])
            if use_bc
            else None
        )
        te_teams = [p15_panel["teams"][t] for t in test_ids]
        te_idx = np.array([idx_of[t] for t in test_ids], dtype=np.int64)
        te_bc2 = bc2_15[te_idx] if use_bc else None
        te_bc1 = bc1_15[te_idx] if use_bc else None
        n_te = len(test_ids)

        for arm_id in arm_ids:
            m = SR.fit_surrogate(
                arm_id, tr_teams, tr_wr, tr_tu, seed=seed + fi * 17, bc_wr=tr_bc, target_noise_var=noise_var
            )
            pw, sw, _, _ = m.predict_with_std(
                te_teams,
                bc_wr=te_bc2,
                bc_battles=np.full(n_te, 2 * k_opp) if use_bc else None,
                bc_opponents=np.full(n_te, k_opp) if use_bc else None,
            )
            oof_wr[arm_id][te_idx] = pw
            sd_wr[arm_id][te_idx] = sw
            if use_bc:
                pw1, sw1, _, _ = m.predict_with_std(
                    te_teams, bc_wr=te_bc1, bc_battles=np.full(n_te, k_opp), bc_opponents=np.full(n_te, k_opp)
                )
                oof_wr_1b[arm_id][te_idx] = pw1
                sd_wr_1b[arm_id][te_idx] = sw1

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(boot, n))
    arms_out = {}
    for arm_id in arm_ids:
        entry = {
            "reader_name": SR.ARM_SPECS[arm_id].reader_name,
            "wr49": _summarize_predictions(oof_wr[arm_id], sd_wr[arm_id], y_wr, boot_idx),
            "oof_pred": [float(v) for v in oof_wr[arm_id]],
        }
        if use_bc:
            entry["wr49_deploy_1b"] = _summarize_predictions(oof_wr_1b[arm_id], sd_wr_1b[arm_id], y_wr, boot_idx)
        arms_out[arm_id] = entry
    return {
        "n_eval": n,
        "n_extra_p13": len(tids13),
        "use_bc": use_bc,
        "calibrate_p13": calibrate_p13,
        "arms": arms_out,
    }


# ---------------------------------------------------------------- OOD #522 & prompt-grouped mixed CV
def evaluate_ood_522(
    full_models_by_tag: dict[str, dict[str, Any]],
    olmo_panel: dict[str, Any],
    *,
    boot: int = BOOTSTRAP,
    seed: int = SEED,
) -> dict[str, Any]:
    """Score the 131 #522 OLMo teams strictly out-of-sample against policy_id=14 and policy_id=15."""
    o_ids = olmo_panel["team_ids"]
    o_teams = [olmo_panel["teams"][t] for t in o_ids]
    n = len(o_ids)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(boot, n))
    k_opp = 49

    y14_u = np.array([olmo_panel["wr14_unweighted"][t] for t in o_ids], dtype=np.float64)
    y15_u = np.array([olmo_panel["wr15_unweighted"][t] for t in o_ids], dtype=np.float64)
    y15_w = np.array([olmo_panel["wr15_weighted"][t] for t in o_ids], dtype=np.float64)
    old_p10 = np.array([olmo_panel["old_p10_pred"][t] for t in o_ids], dtype=np.float64)
    has_bc = len(olmo_panel["bc_wr49"]) == n
    o_bc = np.array([olmo_panel["bc_wr49"][t] for t in o_ids], dtype=np.float64) if has_bc else None
    o_bats = np.array([olmo_panel["bc_bats"][t] for t in o_ids], dtype=np.int64) if has_bc else None

    out: dict[str, Any] = {
        "n_teams": n,
        "n_tasks": olmo_panel["n_tasks"],
        "historical_p10_baseline": {
            "vs_p14_unweighted": _summarize_predictions(old_p10, np.zeros(n), y14_u, boot_idx),
            "vs_p15_unweighted": _summarize_predictions(old_p10, np.zeros(n), y15_u, boot_idx),
        },
        "models": {},
    }
    for tag, arm_dict in full_models_by_tag.items():
        out["models"][tag] = {}
        for arm_id, model in arm_dict.items():
            use_bc = bool(getattr(model, "use_bc", False) or arm_id in SR.BC_CONTROL_ARMS)
            if use_bc and not has_bc:
                continue
            pw, sw, _, _ = model.predict_with_std(
                o_teams,
                bc_wr=o_bc if use_bc else None,
                bc_battles=o_bats if use_bc else None,
                bc_opponents=np.full(n, k_opp) if use_bc else None,
            )
            out["models"][tag][arm_id] = {
                "reader_name": SR.ARM_SPECS[arm_id].reader_name,
                "vs_p14_unweighted": _summarize_predictions(pw, sw, y14_u, boot_idx),
                "vs_p15_unweighted": _summarize_predictions(pw, sw, y15_u, boot_idx),
                "vs_p15_weighted": _summarize_predictions(pw, sw, y15_w, boot_idx),
            }
    return out


def evaluate_prompt_grouped_mixed_cv(
    p15_panel: dict[str, Any],
    olmo_panel: dict[str, Any],
    pilot_folds: list[list[int]],
    arm_ids: tuple[str, ...],
    *,
    use_bc: bool,
    boot: int = BOOTSTRAP,
    seed: int = SEED,
) -> dict[str, Any]:
    """Mix #522 teams (grouped strictly by task_id) into 5-fold training and check pilot & #522 folds separately."""
    p_ids = p15_panel["team_ids"]
    o_ids = olmo_panel["team_ids"]
    o_folds = MP.make_grouped_folds(o_ids, olmo_panel["task_of"], k=len(pilot_folds), seed=seed)
    p_idx = {tid: i for i, tid in enumerate(p_ids)}
    o_idx = {tid: i for i, tid in enumerate(o_ids)}
    n_p, n_o = len(p_ids), len(o_ids)
    k_opp = len(p15_panel["top50_weights"])
    noise_var = float(p15_panel["battle_noise_floor"].get("wr49_noise_var") or 0.0)

    y_p = np.array([p15_panel["wr49"][t] for t in p_ids], dtype=np.float64)
    y_o15 = np.array([olmo_panel["wr15_weighted"][t] for t in o_ids], dtype=np.float64)
    y_o14 = np.array([olmo_panel["wr14_unweighted"][t] for t in o_ids], dtype=np.float64)
    o_turns_default = float(np.mean([p15_panel["turns49"][t] for t in p_ids]))

    oof_p = {a: np.zeros(n_p, dtype=np.float64) for a in arm_ids}
    sd_p = {a: np.zeros(n_p, dtype=np.float64) for a in arm_ids}
    oof_o = {a: np.zeros(n_o, dtype=np.float64) for a in arm_ids}
    sd_o = {a: np.zeros(n_o, dtype=np.float64) for a in arm_ids}

    for fi, (p_te, o_te) in enumerate(zip(pilot_folds, o_folds)):
        p_te_set, o_te_set = set(p_te), set(o_te)
        p_tr = [t for t in p_ids if t not in p_te_set]
        o_tr = [t for t in o_ids if t not in o_te_set]

        # Verify strict task_id separation across train/test on #522
        tr_tasks = {olmo_panel["task_of"][t] for t in o_tr}
        te_tasks = {olmo_panel["task_of"][t] for t in o_te}
        assert not (tr_tasks & te_tasks), f"Prompt template leakage in fold {fi}: {tr_tasks & te_tasks}"

        tr_teams = [p15_panel["teams"][t] for t in p_tr] + [olmo_panel["teams"][t] for t in o_tr]
        tr_wr = np.concatenate(
            [
                np.array([p15_panel["wr49"][t] for t in p_tr], dtype=np.float64),
                np.array([olmo_panel["wr15_weighted"][t] for t in o_tr], dtype=np.float64),
            ]
        )
        tr_tu = np.concatenate(
            [
                np.array([p15_panel["turns49"][t] for t in p_tr], dtype=np.float64),
                np.array([olmo_panel["turns15"].get(t, o_turns_default) for t in o_tr], dtype=np.float64),
            ]
        )
        tr_bc = (
            np.concatenate(
                [
                    np.array([p15_panel["bc_wr49"][t] for t in p_tr], dtype=np.float64),
                    np.array([olmo_panel["bc_wr49"][t] for t in o_tr], dtype=np.float64),
                ]
            )
            if use_bc
            else None
        )
        p_te_teams = [p15_panel["teams"][t] for t in p_te]
        o_te_teams = [olmo_panel["teams"][t] for t in o_te]
        p_te_i = np.array([p_idx[t] for t in p_te], dtype=np.int64)
        o_te_i = np.array([o_idx[t] for t in o_te], dtype=np.int64)
        p_te_bc = np.array([p15_panel["bc_wr49"][t] for t in p_te], dtype=np.float64) if use_bc else None
        o_te_bc = np.array([olmo_panel["bc_wr49"][t] for t in o_te], dtype=np.float64) if use_bc else None

        for arm_id in arm_ids:
            m = SR.fit_surrogate(
                arm_id, tr_teams, tr_wr, tr_tu, seed=seed + fi * 17, bc_wr=tr_bc, target_noise_var=noise_var
            )
            pp, ps, _, _ = m.predict_with_std(
                p_te_teams,
                bc_wr=p_te_bc,
                bc_battles=np.full(len(p_te), 2 * k_opp) if use_bc else None,
                bc_opponents=np.full(len(p_te), k_opp) if use_bc else None,
            )
            op, os_, _, _ = m.predict_with_std(
                o_te_teams,
                bc_wr=o_te_bc,
                bc_battles=np.full(len(o_te), k_opp) if use_bc else None,
                bc_opponents=np.full(len(o_te), k_opp) if use_bc else None,
            )
            oof_p[arm_id][p_te_i] = pp
            sd_p[arm_id][p_te_i] = ps
            oof_o[arm_id][o_te_i] = op
            sd_o[arm_id][o_te_i] = os_

    rng = np.random.default_rng(seed)
    boot_p = rng.integers(0, n_p, size=(boot, n_p))
    boot_o = rng.integers(0, n_o, size=(boot, n_o))
    arms_out = {}
    for arm_id in arm_ids:
        arms_out[arm_id] = {
            "reader_name": SR.ARM_SPECS[arm_id].reader_name,
            "pilot_500_oof": _summarize_predictions(oof_p[arm_id], sd_p[arm_id], y_p, boot_p),
            "olmo_522_oof_vs_p15": _summarize_predictions(oof_o[arm_id], sd_o[arm_id], y_o15, boot_o),
            "olmo_522_oof_vs_p14": _summarize_predictions(oof_o[arm_id], sd_o[arm_id], y_o14, boot_o),
        }
    return {
        "n_pilot": n_p,
        "n_olmo": n_o,
        "n_olmo_tasks": olmo_panel["n_tasks"],
        "use_bc": use_bc,
        "arms": arms_out,
    }


# ---------------------------------------------------------------- full validation pipeline
def _fit_full_models(
    teams: list[list[dict[str, Any]]],
    wr: np.ndarray,
    turns: np.ndarray,
    arm_ids: tuple[str, ...],
    *,
    bc_wr: np.ndarray | None = None,
    target_noise_var: float = 0.0,
    infer_n: int = 8000,
    seed: int = SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    batch_8k = [teams[i % len(teams)] for i in range(infer_n)]
    bc_8k = np.array([bc_wr[i % len(bc_wr)] for i in range(infer_n)], dtype=np.float64) if bc_wr is not None else None
    models, speed = {}, {}
    for arm_id in arm_ids:
        use_bc = bc_wr is not None and (arm_id in SR.BC_PRIMARY_ARMS or arm_id in SR.BC_CONTROL_ARMS)
        m = SR.fit_surrogate(
            arm_id, teams, wr, turns, seed=seed, bc_wr=bc_wr if use_bc else None, target_noise_var=target_noise_var
        )
        t0 = time.perf_counter()
        m.predict(batch_8k, bc_wr=bc_8k if use_bc else None)
        pred_s = time.perf_counter() - t0
        models[arm_id] = m
        speed[arm_id] = {
            "fit_seconds": round(float(m.fit_seconds), 4),
            "predict_8000_seconds": round(float(pred_s), 4),
            "meta": m.meta,
        }
    return models, speed


def run_preflight(con, *, pilot_dir: Path, extra_pilot_dir: Path, evidence_dir: Path, olmo_csv: Path) -> dict[str, Any]:
    """Verify policy_id=15 coverage, SQLite reconciliation, #522 coverage, and zero contamination."""
    p15 = load_pilot_panel(con, pilot_dir, evidence_roots=[evidence_dir])
    p13 = (
        load_pilot_panel(con, extra_pilot_dir, evidence_roots=[evidence_dir])
        if extra_pilot_dir.exists()
        else None
    )
    olmo = load_olmo_522_panel(con, olmo_csv, p15["top50_weights"])

    all_hashes = dict(p15["grid_hashes"])
    all_pastes = dict(p15["pastes"])
    if p13 is not None:
        all_hashes.update(p13["grid_hashes"])
        all_pastes.update(p13["pastes"])
    contam = check_contamination(con, all_hashes, all_pastes)

    rec15 = p15["reconcile"]
    p15_ok = (
        rec15["evidence_cells"] == 500 * 49
        and rec15["total_battles"] == 500 * 49 * 2
        and rec15["sqlite_mismatches"] == 0
        and rec15["bad_turns"] == 0
    )
    olmo_p14_ok = all(v == 49 for v in olmo["cov14"].values())
    olmo_p15_ok = all(v == 49 for v in olmo["cov15"].values())
    olmo_bc_ok = all(v == 49 for v in olmo["bc_cov"].values())
    return {
        "policy_15_pilot": {
            "n_teams": len(p15["team_ids"]),
            "reconcile": rec15,
            "battle_noise_floor": p15["battle_noise_floor"],
            "passed": p15_ok,
        },
        "policy_13_expansion": {
            "available": p13 is not None,
            "n_teams": len(p13["team_ids"]) if p13 else 0,
            "overlap_with_p15": len(set(p13["team_ids"]) & set(p15["team_ids"])) if p13 else 0,
            "passed": p13 is None or (len(p13["team_ids"]) == 500 and p13["reconcile"]["sqlite_mismatches"] == 0),
        },
        "olmo_522": {
            "n_teams": len(olmo["team_ids"]),
            "n_tasks": olmo["n_tasks"],
            "p14_full_49_teams": sum(1 for v in olmo["cov14"].values() if v == 49),
            "p15_full_49_teams": sum(1 for v in olmo["cov15"].values() if v == 49),
            "bc8_full_49_teams": sum(1 for v in olmo["bc_cov"].values() if v == 49),
            "passed": olmo_p14_ok and olmo_p15_ok,
            "bc8_ready": olmo_bc_ok,
        },
        "contamination": contam,
        "all_passed": bool(p15_ok and olmo_p14_ok and olmo_p15_ok and contam["passed"]),
    }


def run_validation(
    con,
    *,
    pilot_dir: Path = DEFAULT_PILOT_DIR,
    extra_pilot_dir: Path = DEFAULT_EXTRA_PILOT_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    olmo_csv: Path = DEFAULT_OLMO_CSV,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Execute the full #709 validation suite and save results.json + report.md."""
    t0 = time.perf_counter()
    p15 = load_pilot_panel(con, pilot_dir, evidence_roots=[evidence_dir])
    p13 = load_pilot_panel(con, extra_pilot_dir, evidence_roots=[evidence_dir]) if extra_pilot_dir.exists() else None
    olmo = load_olmo_522_panel(con, olmo_csv, p15["top50_weights"])

    all_hashes = {**p15["grid_hashes"], **(p13["grid_hashes"] if p13 else {})}
    all_pastes = {**p15["pastes"], **(p13["pastes"] if p13 else {})}
    contam = check_contamination(con, all_hashes, all_pastes)
    if not contam["passed"]:
        raise RuntimeError(f"Contamination check failed: {json.dumps(contam, indent=1)}")

    policy_shift = compute_policy_shift(con, p15, p13, olmo)
    folds = MP.make_folds(p15["team_ids"], k=K_FOLDS, seed=SEED)
    grouped_folds = MP.make_grouped_folds(p15["team_ids"], p15["species_keys"], k=K_FOLDS, seed=SEED)

    team_only_arms = (*SR.PRIMARY_ARMS, "surr_train_mean")
    bc_arms = (*SR.BC_PRIMARY_ARMS, *SR.BC_CONTROL_ARMS)

    print("[1/6] Running 5-fold CV (policy_id=15, 500 teams): team-only standard & lineup-grouped...", flush=True)
    cv_team_only, fold_models_to = evaluate_regime_cv(p15, folds, team_only_arms, use_bc=False, keep_models=True)
    cv_team_only_grouped, _ = evaluate_regime_cv(p15, grouped_folds, SR.PRIMARY_ARMS, use_bc=False)

    print("[2/6] Running 5-fold CV (policy_id=15, 500 teams): team + BC (policy_id=8)...", flush=True)
    cv_team_bc, _ = evaluate_regime_cv(p15, folds, bc_arms, use_bc=True)
    cv_team_bc_grouped, _ = evaluate_regime_cv(p15, grouped_folds, SR.BC_PRIMARY_ARMS, use_bc=True)

    multipolicy: dict[str, Any] = {}
    if p13 is not None:
        print("[3/6] Running multi-policy 1,000-team (p15+p13) CV evaluated strictly on p15 folds...", flush=True)
        multipolicy["team_only_raw"] = evaluate_multipolicy_cv(
            con, p15, p13, folds, SR.PRIMARY_ARMS, use_bc=False, calibrate_p13=False
        )
        multipolicy["team_only_calibrated"] = evaluate_multipolicy_cv(
            con, p15, p13, folds, SR.PRIMARY_ARMS, use_bc=False, calibrate_p13=True
        )
        multipolicy["team_bc_raw"] = evaluate_multipolicy_cv(
            con, p15, p13, folds, SR.BC_PRIMARY_ARMS, use_bc=True, calibrate_p13=False
        )
        multipolicy["team_bc_calibrated"] = evaluate_multipolicy_cv(
            con, p15, p13, folds, SR.BC_PRIMARY_ARMS, use_bc=True, calibrate_p13=True
        )

    print("[4/6] Fitting full pilot models for swap probes, speed, and strictly OOD #522 evaluation...", flush=True)
    p15_teams = [p15["teams"][t] for t in p15["team_ids"]]
    p15_wr = np.array([p15["wr49"][t] for t in p15["team_ids"]], dtype=np.float64)
    p15_tu = np.array([p15["turns49"][t] for t in p15["team_ids"]], dtype=np.float64)
    p15_bc = np.array([p15["bc_wr49"][t] for t in p15["team_ids"]], dtype=np.float64)
    nv = float(p15["battle_noise_floor"].get("wr49_noise_var") or 0.0)

    full_p15_to, speed_p15_to = _fit_full_models(p15_teams, p15_wr, p15_tu, team_only_arms, target_noise_var=nv)
    full_p15_bc, speed_p15_bc = _fit_full_models(
        p15_teams, p15_wr, p15_tu, bc_arms, bc_wr=p15_bc, target_noise_var=nv
    )
    swap_probes = SB.run_swap_probes(p15["team_ids"], p15["teams"], folds, fold_models_to, full_p15_to, n=50, seed=SEED)
    invariance = SB.probe_slot_order_invariance(full_p15_to, p15_teams[:50], seed=SEED)

    full_models_for_ood: dict[str, dict[str, Any]] = {
        "p15_500_team_only": full_p15_to,
        "p15_500_team_bc": full_p15_bc,
    }
    if p13 is not None:
        p13_teams = [p13["teams"][t] for t in p13["team_ids"]]
        p13_wr_raw = np.array([p13["wr49"][t] for t in p13["team_ids"]], dtype=np.float64)
        p13_tu = np.array([p13["turns49"][t] for t in p13["team_ids"]], dtype=np.float64)
        p13_bc = np.array([p13["bc_wr49"][t] for t in p13["team_ids"]], dtype=np.float64)
        full_1000_raw_to, speed_1000_to = _fit_full_models(
            p15_teams + p13_teams, np.concatenate([p15_wr, p13_wr_raw]), np.concatenate([p15_tu, p13_tu]),
            SR.PRIMARY_ARMS, target_noise_var=nv,
        )
        full_1000_raw_bc, speed_1000_bc = _fit_full_models(
            p15_teams + p13_teams, np.concatenate([p15_wr, p13_wr_raw]), np.concatenate([p15_tu, p13_tu]),
            SR.BC_PRIMARY_ARMS, bc_wr=np.concatenate([p15_bc, p13_bc]), target_noise_var=nv,
        )
        full_models_for_ood["p15_p13_1000_raw_team_only"] = full_1000_raw_to
        full_models_for_ood["p15_p13_1000_raw_team_bc"] = full_1000_raw_bc
        # Keep unprefixed alias pointing to raw (the winning pooling method) and store calibrated separately.
        full_models_for_ood["p15_p13_1000_team_only"] = full_1000_raw_to
        full_models_for_ood["p15_p13_1000_team_bc"] = full_1000_raw_bc

        c11 = load_policy_cells(con, 11, p15["team_ids"], set(p15["top50_weights"]))
        p11_wr, _, _ = aggregate_panel_wr(c11, p15["team_ids"], p15["top50_weights"], weighted=True)
        if len(p11_wr) == len(p15["team_ids"]):
            slope, intercept = np.polyfit(
                np.array([p11_wr[t] for t in p15["team_ids"]], dtype=np.float64), p15_wr, 1
            )
            p13_wr_cal = np.clip(intercept + slope * p13_wr_raw, 0.0, 1.0)
            full_1000_cal_to, _ = _fit_full_models(
                p15_teams + p13_teams, np.concatenate([p15_wr, p13_wr_cal]), np.concatenate([p15_tu, p13_tu]),
                SR.PRIMARY_ARMS, target_noise_var=nv,
            )
            full_1000_cal_bc, _ = _fit_full_models(
                p15_teams + p13_teams, np.concatenate([p15_wr, p13_wr_cal]), np.concatenate([p15_tu, p13_tu]),
                SR.BC_PRIMARY_ARMS, bc_wr=np.concatenate([p15_bc, p13_bc]), target_noise_var=nv,
            )
            full_models_for_ood["p15_p13_1000_cal_team_only"] = full_1000_cal_to
            full_models_for_ood["p15_p13_1000_cal_team_bc"] = full_1000_cal_bc
    else:
        speed_1000_to, speed_1000_bc = {}, {}

    print("[5/6] Scoring 131 #522 OLMo teams strictly out-of-sample...", flush=True)
    ood_522 = evaluate_ood_522(full_models_for_ood, olmo)

    print("[6/6] Running prompt-grouped mixed CV (diverse pilot + #522 grouped by task_id)...", flush=True)
    mixed_cv: dict[str, Any] = {
        "team_only": evaluate_prompt_grouped_mixed_cv(p15, olmo, folds, SR.PRIMARY_ARMS, use_bc=False),
    }
    if all(v == 49 for v in olmo["bc_cov"].values()):
        mixed_cv["team_bc"] = evaluate_prompt_grouped_mixed_cv(p15, olmo, folds, SR.BC_PRIMARY_ARMS, use_bc=True)

    payload: dict[str, Any] = {
        "issue": 709,
        "parent_map": 416,
        "target_policy_id": p15["policy_id"],
        "bc_policy_id": p15["bc_policy_id"],
        "commit": _git_head(),
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.perf_counter() - t0, 2),
        "battle_noise_floor": p15["battle_noise_floor"],
        "contamination": contam,
        "policy_shift": policy_shift,
        "cv_p15_500_team_only": cv_team_only,
        "cv_p15_500_team_only_grouped": cv_team_only_grouped,
        "cv_p15_500_team_bc": cv_team_bc,
        "cv_p15_500_team_bc_grouped": cv_team_bc_grouped,
        "multipolicy_p15_p13_cv": multipolicy,
        "swap_probes": swap_probes,
        "invariance_slot_order": invariance,
        "speed": {
            "p15_500_team_only": speed_p15_to,
            "p15_500_team_bc": speed_p15_bc,
            "p15_p13_1000_team_only": speed_1000_to,
            "p15_p13_1000_team_bc": speed_1000_bc,
        },
        "ood_522": ood_522,
        "mixed_prompt_grouped_cv": mixed_cv,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=1) + "\n")
    (out_dir / "report.md").write_text(format_validation_report(payload))
    return payload


# ---------------------------------------------------------------- ECharts figures
def _chart_policy_shift(payload: dict[str, Any], path: Path) -> Path:
    from echarts_chart import write_chart

    ps = payload["policy_shift"]
    rows = [
        ("Pilot 500: p15 vs p11", ps["pilot_500"].get("p15_vs_p11")),
        ("Pilot 500: p15 vs p10", ps["pilot_500"].get("p15_vs_p10")),
        ("Meta 49: p15 vs p11", ps["meta_49"].get("p15_vs_p11")),
        ("Meta 49: p15 vs p10", ps["meta_49"].get("p15_vs_p10")),
        ("#522 OLMo 131: p15 vs p14", ps["olmo_522_131"].get("p15_vs_p14_unweighted")),
        ("Pilot 500: p15 vs BC (p8)", ps["pilot_500"].get("p15_vs_bc8")),
        ("#522 OLMo 131: p15 vs BC (p8)", ps["olmo_522_131"].get("p15_vs_bc8_unweighted")),
    ]
    rows = [(lbl, d) for lbl, d in rows if d is not None]
    labels = [r[0] for r in rows][::-1]
    shifts = [round(r[1]["mean_shift_pp"], 2) for r in rows][::-1]
    corrs = [round(float(r[1]["pearson_r"] or 0.0), 3) for r in rows][::-1]

    option = {
        "title": [
            {"text": "Mean win-rate shift (p15 minus reference, pp)", "left": "5%", "top": 4, "textStyle": {"fontSize": 13}},
            {"text": "Team-level Pearson correlation r", "left": "58%", "top": 4, "textStyle": {"fontSize": 13}},
        ],
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": [
            {"left": 195, "width": "28%", "top": 42, "bottom": 34},
            {"left": "61%", "right": 52, "top": 42, "bottom": 34},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "value", "min": -8.0, "max": 8.0},
            {"gridIndex": 1, "type": "value", "min": 0.0, "max": 1.0},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "category", "data": labels, "axisTick": {"show": False}},
            {"gridIndex": 1, "type": "category", "data": labels, "axisTick": {"show": False}, "axisLabel": {"show": False}},
        ],
        "series": [
            {
                "name": "Mean shift (pp)",
                "type": "bar",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "barWidth": 20,
                "emphasis": {"focus": "series"},
                "data": [{"value": v, "itemStyle": {"color": "#2a6fdb" if abs(v) < 2.0 else "#c2410c"}} for v in shifts],
                "label": {"show": True, "position": "right", "formatter": "js:p => (p.value >= 0 ? '+' : '') + p.value.toFixed(2) + ' pp'", "fontSize": 11},
            },
            {
                "name": "Pearson r",
                "type": "bar",
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "barWidth": 20,
                "emphasis": {"focus": "series"},
                "data": [{"value": v, "itemStyle": {"color": "#0f766e" if v >= 0.9 else "#6b7280"}} for v in corrs],
                "label": {"show": True, "position": "right", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 11},
            },
        ],
    }
    return write_chart(
        option,
        path,
        title="Policy shift check: policy_id = 15 vs. historical Foul Play policies and Behaviour Cloning",
        subtitle="Comparing identical teams across battle policies in matchup_regmb.sqlite before fitting surrogates.",
        note="Positive shift means policy_id = 15 scores higher than the reference policy. High r (>0.92) across Foul Play policies sits near the split-half battle reliability ceiling.",
        height=390,
    )


def _chart_cv_families_regimes(payload: dict[str, Any], path: Path) -> Path:
    from echarts_chart import write_chart

    fams = [
        ("Bag-of-fields ridge", "surr_ridge_bag49", "surr_ridge_bag49_bc"),
        ("Species-bound ridge", "surr_ridge_species_bound", "surr_ridge_species_bound_bc"),
        ("Species-bound XGBoost", "surr_xgb_species_bound", "surr_xgb_species_bound_bc"),
        ("Deep Sets 3-MLP", "surr_deepsets_mlp", "surr_deepsets_mlp_bc"),
    ]
    cats = [f[0] for f in fams]
    to_500 = payload["cv_p15_500_team_only"]["arms"]
    bc_500 = payload["cv_p15_500_team_bc"]["arms"]
    mp = payload.get("multipolicy_p15_p13_cv") or {}
    to_1k = (mp.get("team_only_calibrated") or {}).get("arms") or {}
    bc_1k = (mp.get("team_bc_calibrated") or {}).get("arms") or {}
    floor = float(payload["battle_noise_floor"]["wr49_rmse_floor"])

    def _vals(src, keys, metric):
        return [round(float(src[k]["wr49"][metric]), 4) for k in keys]

    series = [
        {
            "name": "Team-only (p15 500)", "type": "bar", "xAxisIndex": 0, "yAxisIndex": 0,
            "data": _vals(to_500, [f[1] for f in fams], "rmse"), "itemStyle": {"color": "#60a5fa"},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 10},
            "markLine": {
                "silent": True, "symbol": "none",
                "lineStyle": {"color": FLOOR_COLOR, "type": "dashed", "width": 1.6},
                "label": {"formatter": f"2-battle floor {floor:.3f}", "color": FLOOR_COLOR, "position": "insideEndTop", "fontSize": 10.5},
                "data": [{"yAxis": round(floor, 4)}],
            },
        },
        {
            "name": "Team + BC (p15 500)", "type": "bar", "xAxisIndex": 0, "yAxisIndex": 0,
            "data": _vals(bc_500, [f[2] for f in fams], "rmse"), "itemStyle": {"color": "#1d4ed8"},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 10},
        },
    ]
    if to_1k:
        series.append({
            "name": "Team-only (p15+p13 1,000)", "type": "bar", "xAxisIndex": 0, "yAxisIndex": 0,
            "data": _vals(to_1k, [f[1] for f in fams], "rmse"), "itemStyle": {"color": "#5eead4"},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 10},
        })
    if bc_1k:
        series.append({
            "name": "Team + BC (p15+p13 1,000)", "type": "bar", "xAxisIndex": 0, "yAxisIndex": 0,
            "data": _vals(bc_1k, [f[2] for f in fams], "rmse"), "itemStyle": {"color": "#0f766e"},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 10},
        })

    series.extend([
        {
            "name": "Team-only (p15 500)", "type": "bar", "xAxisIndex": 1, "yAxisIndex": 1,
            "data": _vals(to_500, [f[1] for f in fams], "spearman_rho"), "itemStyle": {"color": "#60a5fa"},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 10},
        },
        {
            "name": "Team + BC (p15 500)", "type": "bar", "xAxisIndex": 1, "yAxisIndex": 1,
            "data": _vals(bc_500, [f[2] for f in fams], "spearman_rho"), "itemStyle": {"color": "#1d4ed8"},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 10},
        },
    ])
    if to_1k:
        series.append({
            "name": "Team-only (p15+p13 1,000)", "type": "bar", "xAxisIndex": 1, "yAxisIndex": 1,
            "data": _vals(to_1k, [f[1] for f in fams], "spearman_rho"), "itemStyle": {"color": "#5eead4"},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 10},
        })
    if bc_1k:
        series.append({
            "name": "Team + BC (p15+p13 1,000)", "type": "bar", "xAxisIndex": 1, "yAxisIndex": 1,
            "data": _vals(bc_1k, [f[2] for f in fams], "spearman_rho"), "itemStyle": {"color": "#0f766e"},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 10},
        })

    option = {
        "legend": {"top": 0},
        "title": [
            {"text": "5-fold policy_id = 15 RMSE (lower is better)", "left": "13%", "top": 28, "textStyle": {"fontSize": 13}},
            {"text": "5-fold policy_id = 15 Spearman ρ (higher is better)", "left": "61%", "top": 28, "textStyle": {"fontSize": 13}},
        ],
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": [
            {"left": 56, "width": "41%", "top": 62, "bottom": 58},
            {"left": "55%", "right": 24, "top": 62, "bottom": 58},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "category", "data": cats, "axisLabel": {"rotate": 14, "fontSize": 10.5}},
            {"gridIndex": 1, "type": "category", "data": cats, "axisLabel": {"rotate": 14, "fontSize": 10.5}},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "value", "min": 0.0, "max": 0.11, "name": "RMSE"},
            {"gridIndex": 1, "type": "value", "min": 0.70, "max": 0.95, "name": "Spearman ρ"},
        ],
        "series": series,
    }
    return write_chart(
        option,
        path,
        title="Policy_id = 15 5-fold cross-validation across #507 model families and feature regimes",
        subtitle="All models evaluated strictly on identical 5-fold policy_id = 15 held-out pilot targets (500 teams, 49,000 battles).",
        note="Multi-policy arms add 500 disjoint policy_id = 13 teams with fold-local linear calibration (zero test-fold leakage). Dashed line marks the irreducible two-battle noise floor.",
        height=440,
    )


def _chart_ood_olmo522(payload: dict[str, Any], path: Path) -> Path:
    from echarts_chart import write_chart

    ood = payload["ood_522"]
    mixed = payload.get("mixed_prompt_grouped_cv") or {}
    base14 = ood["historical_p10_baseline"]["vs_p14_unweighted"]

    entries: list[tuple[str, float, float, float]] = [
        ("Historical p10 ridge (team-only, #522 baseline)", base14["calibration"]["bias_pp"], base14["rmse"], base14["pearson_r"]),
    ]
    for tag, prefix in (
        ("p15_500_team_only", "p15 500 team-only"),
        ("p15_p13_1000_team_only", "p15+p13 1k team-only"),
        ("p15_500_team_bc", "p15 500 team+BC"),
        ("p15_p13_1000_team_bc", "p15+p13 1k team+BC"),
    ):
        md = ood["models"].get(tag) or {}
        for arm_id, short in (
            ("surr_ridge_species_bound", "Species-bound ridge"),
            ("surr_deepsets_mlp", "Deep Sets"),
            ("surr_ridge_species_bound_bc", "Species-bound ridge"),
            ("surr_deepsets_mlp_bc", "Deep Sets"),
        ):
            if arm_id in md:
                s = md[arm_id]["vs_p15_unweighted"]
                entries.append((f"{prefix}: {short}", s["calibration"]["bias_pp"], s["rmse"], s["pearson_r"]))

    if "team_only" in mixed and "surr_ridge_species_bound" in mixed["team_only"]["arms"]:
        s = mixed["team_only"]["arms"]["surr_ridge_species_bound"]["olmo_522_oof_vs_p15"]
        entries.append(("Prompt-grouped mixed CV (team-only ridge)", s["calibration"]["bias_pp"], s["rmse"], s["pearson_r"]))
    if "team_bc" in mixed and "surr_ridge_species_bound_bc" in mixed["team_bc"]["arms"]:
        s = mixed["team_bc"]["arms"]["surr_ridge_species_bound_bc"]["olmo_522_oof_vs_p15"]
        entries.append(("Prompt-grouped mixed CV (team+BC ridge)", s["calibration"]["bias_pp"], s["rmse"], s["pearson_r"]))

    labels = [e[0] for e in entries][::-1]
    biases = [round(e[1], 2) for e in entries][::-1]
    rs = [round(e[3], 3) for e in entries][::-1]

    option = {
        "title": [
            {"text": "OOD mean bias on 131 #522 teams (pp, closer to 0 is better)", "left": "3%", "top": 4, "textStyle": {"fontSize": 12.5}},
            {"text": "OOD Pearson r on 131 #522 teams (higher is better)", "left": "60%", "top": 4, "textStyle": {"fontSize": 12.5}},
        ],
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": [
            {"left": 295, "width": "25%", "top": 42, "bottom": 34},
            {"left": "63%", "right": 42, "top": 42, "bottom": 34},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "value", "min": -32.0, "max": 6.0},
            {"gridIndex": 1, "type": "value", "min": 0.0, "max": 1.0},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "category", "data": labels, "axisTick": {"show": False}, "axisLabel": {"fontSize": 10.5}},
            {"gridIndex": 1, "type": "category", "data": labels, "axisTick": {"show": False}, "axisLabel": {"show": False}},
        ],
        "series": [
            {
                "name": "Bias (pp)", "type": "bar", "xAxisIndex": 0, "yAxisIndex": 0, "barWidth": 18,
                "emphasis": {"focus": "series"},
                "data": [{"value": v, "itemStyle": {"color": "#dc2626" if v < -15 else ("#2a6fdb" if abs(v) < 8 else "#d97706")}} for v in biases],
                "label": {"show": True, "position": "left", "formatter": "js:p => (p.value >= 0 ? '+' : '') + p.value.toFixed(1) + ' pp'", "fontSize": 10.5},
            },
            {
                "name": "Pearson r", "type": "bar", "xAxisIndex": 1, "yAxisIndex": 1, "barWidth": 18,
                "emphasis": {"focus": "series"},
                "data": [{"value": v, "itemStyle": {"color": "#0f766e" if v >= 0.6 else "#6b7280"}} for v in rs],
                "label": {"show": True, "position": "right", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 10.5},
            },
        ],
    }
    return write_chart(
        option,
        path,
        title="Out-of-distribution generalization on the 131 #522 OLMo-generated teams",
        subtitle="Comparing strictly out-of-sample pilot surrogates and prompt-grouped mixed CV against the historical -22.7 pp / r = 0.441 baseline.",
        note="Prompt-grouped mixed CV keeps all 37 prompt templates (task_id) strictly disjoint across folds so shared 5-slot skeletons never leak between train and test.",
        height=460,
    )


def _chart_calibration_throughput(payload: dict[str, Any], path: Path) -> Path:
    from echarts_chart import write_chart

    to_arms = payload["cv_p15_500_team_only"]["arms"]
    bc_arms = payload["cv_p15_500_team_bc"]["arms"]
    spd_to = payload["speed"]["p15_500_team_only"]
    spd_bc = payload["speed"]["p15_500_team_bc"]

    points = []
    for arm_id, grp, src, spd, color in (
        ("surr_ridge_bag49", "Team-only", to_arms, spd_to, "#8a8984"),
        ("surr_ridge_species_bound", "Team-only", to_arms, spd_to, "#2a6fdb"),
        ("surr_xgb_species_bound", "Team-only", to_arms, spd_to, "#0f766e"),
        ("surr_deepsets_mlp", "Team-only", to_arms, spd_to, "#c2410c"),
        ("surr_ridge_bag49_bc", "Team + BC", bc_arms, spd_bc, "#6b7280"),
        ("surr_ridge_species_bound_bc", "Team + BC", bc_arms, spd_bc, "#1d4ed8"),
        ("surr_xgb_species_bound_bc", "Team + BC", bc_arms, spd_bc, "#115e59"),
        ("surr_deepsets_mlp_bc", "Team + BC", bc_arms, spd_bc, "#9a3412"),
    ):
        fit_s = max(float(spd[arm_id]["fit_seconds"]), 0.05)
        pred_s = float(spd[arm_id]["predict_8000_seconds"])
        rmse = float(src[arm_id]["wr49"]["rmse"])
        zsd = float(src[arm_id]["wr49"]["calibration"]["z_std"])
        points.append({
            "name": f"{SR.ARM_SPECS[arm_id].short_label} ({grp})",
            "type": "scatter",
            "symbolSize": 16,
            "itemStyle": {"color": color},
            "emphasis": {"focus": "series"},
            "data": [[round(fit_s, 3), round(rmse, 4), round(pred_s, 3), round(zsd, 2)]],
            "label": {
                "show": True,
                "position": "top" if grp == "Team-only" else "bottom",
                "distance": 7,
                "formatter": f"{SR.ARM_SPECS[arm_id].short_label}\nz-SD {zsd:.2f}",
                "fontSize": 10,
            },
        })

    option = {
        "tooltip": {
            "trigger": "item",
            "formatter": "js:p => p.seriesName + '<br>500-team fit: ' + p.value[0].toFixed(2) + 's<br>policy_id=15 RMSE: ' + p.value[1].toFixed(4) + '<br>8k score: ' + p.value[2].toFixed(2) + 's<br>Uncertainty z-SD: ' + p.value[3].toFixed(2)",
        },
        "grid": {"left": 74, "right": 56, "top": 40, "bottom": 56},
        "xAxis": {"type": "log", "name": "500-team fit time (seconds, log scale)", "nameLocation": "middle", "nameGap": 34, "min": 0.05, "max": 100},
        "yAxis": {"type": "value", "name": "5-fold policy_id = 15 RMSE (lower is better)", "min": 0.06, "max": 0.105},
        "series": points,
    }
    return write_chart(
        option,
        path,
        title="Throughput, accuracy, and uncertainty calibration across policy_id = 15 surrogates",
        subtitle="Lower-left is faster and more accurate; ideal Bayesian uncertainty has z-SD close to 1.00.",
        note="Measured on local laptop CPU (500-team full fit + 8,000-team batch inference).",
        height=410,
    )


def write_validation_figures(payload: dict[str, Any], out_dir: Path) -> list[Path]:
    """Write all 4 ECharts comparison visuals for issue #709."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        _chart_policy_shift(payload, out_dir / "0_policy_shift.html"),
        _chart_cv_families_regimes(payload, out_dir / "1_cv_families_regimes.html"),
        _chart_ood_olmo522(payload, out_dir / "2_ood_olmo522.html"),
        _chart_calibration_throughput(payload, out_dir / "3_calibration_throughput.html"),
    ]


# ---------------------------------------------------------------- Markdown report
def _fmt_arm_row(arm_id: str, entry: dict[str, Any], spd: dict[str, Any], *, key: str = "wr49") -> str:
    m = entry[key]
    cal = m["calibration"]
    z_std = cal["z_std"]
    z_txt = "—" if z_std is None or np.isnan(z_std) else f"{z_std:.2f} ({100.0 * cal['within_2sd']:.0f}%)"
    fit_s = spd.get(arm_id, {}).get("fit_seconds", entry.get("fit_seconds_mean", 0.0))
    p8k = spd.get(arm_id, {}).get("predict_8000_seconds", 0.0)
    return (
        f"| {entry['reader_name']} | `{arm_id}` | **{m['rmse']:.4f}** [{m['ci95']['rmse'][0]:.4f}, {m['ci95']['rmse'][1]:.4f}] | "
        f"{m['mae']:.4f} | {m['pearson_r']:.3f} / {m['spearman_rho']:.3f} | {cal['bias_pp']:+.2f} pp | "
        f"{z_txt} | {fit_s:.2f}s / {p8k:.2f}s |"
    )


def _report_multipolicy_section(payload: dict[str, Any], to_arms: dict[str, Any], bc_arms: dict[str, Any]) -> list[str]:
    mp = payload.get("multipolicy_p15_p13_cv") or {}
    if not mp:
        return []
    lines = [
        "",
        "## 3. Pure `policy_id = 15` (500) vs. Multi-policy `policy_id = 15 + 13` (1,000, evaluated strictly on `p15` folds)",
        "",
        "| Family | Regime | Pure `p15` (500) RMSE | Multi-policy raw (1,000) RMSE | Multi-policy calibrated (1,000) RMSE | Calibrated Δ |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for arm_id in SR.PRIMARY_ARMS:
        r500 = to_arms[arm_id]["wr49"]["rmse"]
        r1k_raw = mp["team_only_raw"]["arms"][arm_id]["wr49"]["rmse"]
        r1k_cal = mp["team_only_calibrated"]["arms"][arm_id]["wr49"]["rmse"]
        lines.append(
            f"| {SR.ARM_SPECS[arm_id].short_label} | Team-only | {r500:.4f} | {r1k_raw:.4f} | **{r1k_cal:.4f}** | {r1k_cal - r500:+.4f} |"
        )
    for arm_id in SR.BC_PRIMARY_ARMS:
        r500 = bc_arms[arm_id]["wr49"]["rmse"]
        r1k_raw = mp["team_bc_raw"]["arms"][arm_id]["wr49"]["rmse"]
        r1k_cal = mp["team_bc_calibrated"]["arms"][arm_id]["wr49"]["rmse"]
        lines.append(
            f"| {SR.ARM_SPECS[arm_id].short_label} | Team + BC | {r500:.4f} | {r1k_raw:.4f} | **{r1k_cal:.4f}** | {r1k_cal - r500:+.4f} |"
        )
    return lines


def _report_ood_section(payload: dict[str, Any], to_arms: dict[str, Any], bc_arms: dict[str, Any]) -> list[str]:
    ood = payload["ood_522"]
    b14 = ood["historical_p10_baseline"]["vs_p14_unweighted"]
    b15 = ood["historical_p10_baseline"]["vs_p15_unweighted"]
    lines = [
        "",
        "## 4. Out-of-distribution validation on the 131 `#522` OLMo-generated teams",
        "",
        "| Training panel & model | vs `p14` bias | vs `p14` RMSE | vs `p14` *r* / ρ | vs `p15` bias | vs `p15` RMSE | vs `p15` *r* / ρ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Historical `p10` bag-of-fields ridge (`#522` baseline) | {b14['calibration']['bias_pp']:+.1f} pp | {b14['rmse']:.4f} | "
        f"{b14['pearson_r']:.3f} / {b14['spearman_rho']:.3f} | {b15['calibration']['bias_pp']:+.1f} pp | {b15['rmse']:.4f} | "
        f"{b15['pearson_r']:.3f} / {b15['spearman_rho']:.3f} |",
    ]
    for tag, lbl in (
        ("p15_500_team_only", "`p15` 500 team-only"),
        ("p15_p13_1000_team_only", "`p15+p13` 1k team-only"),
        ("p15_500_team_bc", "`p15` 500 team+BC"),
        ("p15_p13_1000_team_bc", "`p15+p13` 1k team+BC"),
    ):
        for arm_id, d in (ood["models"].get(tag) or {}).items():
            if arm_id == "surr_train_mean":
                continue
            s14, s15 = d["vs_p14_unweighted"], d["vs_p15_unweighted"]
            lines.append(
                f"| {lbl}: {SR.ARM_SPECS[arm_id].short_label} | {s14['calibration']['bias_pp']:+.1f} pp | {s14['rmse']:.4f} | "
                f"{s14['pearson_r']:.3f} / {s14['spearman_rho']:.3f} | {s15['calibration']['bias_pp']:+.1f} pp | {s15['rmse']:.4f} | "
                f"{s15['pearson_r']:.3f} / {s15['spearman_rho']:.3f} |"
            )

    mixed = payload.get("mixed_prompt_grouped_cv") or {}
    if mixed:
        lines.extend([
            "",
            "### Prompt-grouped mixed CV (diverse `p15` 500 + `#522` 131 grouped by `task_id`)",
            "",
            "| Regime & model | Pilot 500 OOF RMSE (Δ vs pilot-only) | `#522` OOF vs `p15` bias | `#522` OOF vs `p15` RMSE | `#522` OOF vs `p15` *r* / ρ |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for rk, rk_label, base_cv in (
            ("team_only", "Team-features-only", to_arms),
            ("team_bc", "Team + Behavior Cloning", bc_arms),
        ):
            if rk not in mixed:
                continue
            for arm_id, d in mixed[rk]["arms"].items():
                p_r = d["pilot_500_oof"]["rmse"]
                b_r = base_cv[arm_id]["wr49"]["rmse"]
                o15 = d["olmo_522_oof_vs_p15"]
                lines.append(
                    f"| {rk_label}: {SR.ARM_SPECS[arm_id].short_label} | {p_r:.4f} ({p_r - b_r:+.4f}) | "
                    f"{o15['calibration']['bias_pp']:+.1f} pp | {o15['rmse']:.4f} | {o15['pearson_r']:.3f} / {o15['spearman_rho']:.3f} |"
                )
    return lines


def format_validation_report(payload: dict[str, Any]) -> str:
    """Write a result-first Markdown report covering all #709 acceptance criteria."""
    nf = payload["battle_noise_floor"]
    ps = payload["policy_shift"]
    contam = payload["contamination"]
    to_arms = payload["cv_p15_500_team_only"]["arms"]
    bc_arms = payload["cv_p15_500_team_bc"]["arms"]
    best_to = min(SR.PRIMARY_ARMS, key=lambda a: to_arms[a]["wr49"]["rmse"])
    best_bc = min(SR.BC_PRIMARY_ARMS, key=lambda a: bc_arms[a]["wr49"]["rmse"])

    lines = [
        f"# Regulation M-B win-rate surrogate validation for Rust Foul Play `policy_id = {payload['target_policy_id']}` (#709)",
        "",
        f"**Headline:** On 5-fold cross-validation over the 500 canonical `policy_id = 15` pilot teams "
        f"(49,000 battles; two-battle noise floor `{nf['wr49_rmse_floor']:.4f}`, split-half `r = {nf['wr49_split_r']:.3f}`), "
        f"the best **team-features-only** model is **{to_arms[best_to]['reader_name']}** (`{best_to}`, RMSE `{to_arms[best_to]['wr49']['rmse']:.4f}`, "
        f"Spearman ρ `{to_arms[best_to]['wr49']['spearman_rho']:.3f}`), and the best **team + behaviour-cloning (`policy_id = 8`)** model is "
        f"**{bc_arms[best_bc]['reader_name']}** (`{best_bc}`, RMSE `{bc_arms[best_bc]['wr49']['rmse']:.4f}`, "
        f"Spearman ρ `{bc_arms[best_bc]['wr49']['spearman_rho']:.3f}`, 1-battle deploy RMSE `{bc_arms[best_bc]['wr49_deploy_1b']['rmse']:.4f}`).",
        "",
        f"Contamination & held-out guardrails: `{contam['held_out_ranks_51_100_in_training']}` held-out ranks 51–100 teams, "
        f"`{contam['policy_15_held_out_cells_in_db']}` `policy_id = 15` held-out DB cells, "
        f"`{contam['mask_lab_unmasked_starts_hits']}/{contam['mask_lab_unmasked_starts_checked']}` Mask Lab unmasked starts, "
        f"`{contam['olmo_521_source_teams_hits']}/{contam['olmo_521_source_teams_checked']}` `#521` source teams.",
        "",
        "## 1. Policy shift (`policy_id = 15` vs. historical policies)",
        "",
        "| Panel & comparison | Teams | `p15` mean (SD) | Ref mean (SD) | Shift (`p15 − ref`) | MAD | RMSE | Pearson *r* / Spearman ρ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl, d in (
        ("Pilot 500: `p15` vs. `p11`", ps["pilot_500"].get("p15_vs_p11")),
        ("Pilot 500: `p15` vs. `p10`", ps["pilot_500"].get("p15_vs_p10")),
        ("Pilot 500: `p15` vs. BC (`p8`)", ps["pilot_500"].get("p15_vs_bc8")),
        ("Meta 49: `p15` vs. `p11`", ps["meta_49"].get("p15_vs_p11")),
        ("Meta 49: `p15` vs. `p10`", ps["meta_49"].get("p15_vs_p10")),
        ("#522 OLMo 131: `p15` vs. `p14`", ps["olmo_522_131"].get("p15_vs_p14_unweighted")),
        ("#522 OLMo 131: `p15` vs. BC (`p8`)", ps["olmo_522_131"].get("p15_vs_bc8_unweighted")),
    ):
        if d:
            r_txt = "—" if d.get("pearson_r") is None else f"{d['pearson_r']:.3f}"
            rho_txt = "—" if d.get("spearman_rho") is None else f"{d['spearman_rho']:.3f}"
            lines.append(
                f"| {lbl} | {d['n']} | {d['mean_target']:.4f} ({d['sd_target']:.4f}) | "
                f"{d['mean_ref']:.4f} ({d['sd_ref']:.4f}) | {d['mean_shift_pp']:+.2f} ± {d['se_shift_pp']:.2f} pp | "
                f"{d['mad_pp']:.2f} pp | {d['rmse']:.4f} | {r_txt} / {rho_txt} |"
            )

    lines.extend([
        "",
        "## 2. 5-fold cross-validation on `policy_id = 15` (500 pilot teams)",
        "",
        "### Team-features-only (zero battle inputs)",
        "",
        "| Reader name | Code ID | RMSE [95% CI] | MAE | Pearson *r* / Spearman ρ | Bias | Uncertainty *z*-SD (2 SD) | Fit / Score 8k |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(_fmt_arm_row(a, to_arms[a], payload["speed"]["p15_500_team_only"]) for a in (*SR.PRIMARY_ARMS, "surr_train_mean")),
        "",
        "### Team + Behaviour Cloning (`policy_id = 8`, 2-battle pilot input)",
        "",
        "| Reader name | Code ID | RMSE [95% CI] | MAE | Pearson *r* / Spearman ρ | Bias | Uncertainty *z*-SD (2 SD) | Fit / Score 8k |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(_fmt_arm_row(a, bc_arms[a], payload["speed"]["p15_500_team_bc"]) for a in (*SR.BC_PRIMARY_ARMS, *SR.BC_CONTROL_ARMS)),
        "",
        "### Team + Behaviour Cloning (`policy_id = 8`, 1-battle deployment input)",
        "",
        "| Reader name | Code ID | Deploy 1-battle RMSE [95% CI] | MAE | Pearson *r* / Spearman ρ | Bias | Uncertainty *z*-SD (2 SD) | Fit / Score 8k |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(_fmt_arm_row(a, bc_arms[a], payload["speed"]["p15_500_team_bc"], key="wr49_deploy_1b") for a in (*SR.BC_PRIMARY_ARMS, *SR.BC_CONTROL_ARMS)),
        *_report_multipolicy_section(payload, to_arms, bc_arms),
        *_report_ood_section(payload, to_arms, bc_arms),
    ])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- DB registration & corpus scoring
def _assemble_training_panel(
    con, p15: dict[str, Any], p13: dict[str, Any] | None, *, use_bc: bool, calibrate_p13: bool = False
) -> tuple[list[int], list[list[dict[str, Any]]], np.ndarray, np.ndarray, np.ndarray | None, list[int], str]:
    train_ids = list(p15["team_ids"])
    train_teams = [p15["teams"][t] for t in p15["team_ids"]]
    train_wr = np.array([p15["wr49"][t] for t in p15["team_ids"]], dtype=np.float64)
    train_tu = np.array([p15["turns49"][t] for t in p15["team_ids"]], dtype=np.float64)
    train_bc = np.array([p15["bc_wr49"][t] for t in p15["team_ids"]], dtype=np.float64) if use_bc else None
    policy_ids_used = [15]
    training_source = "issue_712_pilot_p15_seed447"
    if p13 is not None:
        p13_wr = np.array([p13["wr49"][t] for t in p13["team_ids"]], dtype=np.float64)
        if calibrate_p13:
            c11 = load_policy_cells(con, 11, p15["team_ids"], set(p15["top50_weights"]))
            p11_wr, _, _ = aggregate_panel_wr(c11, p15["team_ids"], p15["top50_weights"], weighted=True)
            slope, intercept = np.polyfit(
                np.array([p11_wr[t] for t in p15["team_ids"]], dtype=np.float64), train_wr, 1
            )
            p13_wr = np.clip(intercept + slope * p13_wr, 0.0, 1.0)
        train_ids = train_ids + list(p13["team_ids"])
        train_teams = train_teams + [p13["teams"][t] for t in p13["team_ids"]]
        train_wr = np.concatenate([train_wr, p13_wr])
        train_tu = np.concatenate([train_tu, np.array([p13["turns49"][t] for t in p13["team_ids"]], dtype=np.float64)])
        if use_bc and train_bc is not None:
            train_bc = np.concatenate([train_bc, np.array([p13["bc_wr49"][t] for t in p13["team_ids"]], dtype=np.float64)])
        policy_ids_used = [15, 13]
        training_source = (
            "issue_712_pilot_p15_plus_p13_cal_1000" if calibrate_p13 else "issue_712_pilot_p15_plus_p13_raw_1000"
        )
    return train_ids, train_teams, train_wr, train_tu, train_bc, policy_ids_used, training_source


def _load_validation_summary(out_dir: Path, training_panel: str, arm_id: str, use_bc: bool, fallback_rmse: float) -> tuple[float, float, dict[str, Any]]:
    results_path = out_dir / "results.json"
    oof_rmse, deploy_1b_rmse, val_summary = fallback_rmse, fallback_rmse, {}
    if not results_path.exists():
        return oof_rmse, deploy_1b_rmse, val_summary
    res = json.loads(results_path.read_text())
    if training_panel in ("p15_p13_1000", "p15_p13_1000_raw", "p15_p13_1000_cal"):
        suffix = "calibrated" if training_panel == "p15_p13_1000_cal" else "raw"
        mp_key = f"{'team_bc' if use_bc else 'team_only'}_{suffix}"
        cv_entry = res.get("multipolicy_p15_p13_cv", {}).get(mp_key, {}).get("arms", {}).get(arm_id)
        ood_candidates = (
            (f"{training_panel}_{'team_bc' if use_bc else 'team_only'}", f"p15_p13_1000_{'team_bc' if use_bc else 'team_only'}")
            if suffix == "raw"
            else (f"p15_p13_1000_cal_{'team_bc' if use_bc else 'team_only'}",)
        )
    else:
        cv_key = "cv_p15_500_team_bc" if use_bc else "cv_p15_500_team_only"
        cv_entry = res.get(cv_key, {}).get("arms", {}).get(arm_id)
        ood_candidates = (f"{training_panel}_{'team_bc' if use_bc else 'team_only'}",)
    if cv_entry:
        oof_rmse = float(cv_entry["wr49"]["rmse"])
        deploy_1b_rmse = float(cv_entry.get("wr49_deploy_1b", cv_entry["wr49"])["rmse"])
        val_summary["cv_p15"] = {k: v for k, v in cv_entry.items() if k != "oof_pred"}
    for ood_tag in ood_candidates:
        ood_entry = res.get("ood_522", {}).get("models", {}).get(ood_tag, {}).get(arm_id)
        if ood_entry:
            val_summary["ood_522"] = ood_entry
            break
    return oof_rmse, deploy_1b_rmse, val_summary


def _score_corpus_rows(
    con,
    model: Any,
    top50_weights: dict[int, float] | list[int],
    train_ids: list[int],
    *,
    use_bc: bool,
    sigma_true: float,
    held_ids: set[int],
    batch_size: int,
) -> list[tuple[Any, ...]]:
    if isinstance(top50_weights, dict):
        opp_weights = {int(k): float(v) for k, v in top50_weights.items()}
        opp_ids = sorted(opp_weights)
    else:
        opp_ids = sorted(int(o) for o in top50_weights)
        opp_weights = {o: 1.0 for o in opp_ids}
    # Use top50-weighted unpooled BC win rate matching training (aggregate_panel_wr(..., weighted=True)).
    entries = MP.load_corpus_bc_stats(
        con, 8, opp_ids, excluded_ids=held_ids, opp_weights=opp_weights, pooled=False
    )
    train_set = set(train_ids)
    scored_rows: list[tuple[Any, ...]] = []
    for start in range(0, len(entries), batch_size):
        chunk = entries[start : start + batch_size]
        parsed = [MP._parse_paste(r[2]) for r in chunk]
        bc_arr = np.array([r[3] for r in chunk], dtype=np.float64)
        opp_arr = np.array([r[4] for r in chunk], dtype=np.int64)
        bat_arr = np.array([r[5] for r in chunk], dtype=np.int64)
        if isinstance(model, (SR.BagOfFieldsRidgeSurrogate, SR.SpeciesBoundRidgeSurrogate)):
            pred, pred_std, ep_std = model.predict_wr_decomp(
                parsed, bc_wr=bc_arr if use_bc else None, bc_battles=bat_arr if use_bc else None, bc_opponents=opp_arr if use_bc else None
            )
        else:
            pred, raw_sd, _, _ = model.predict_with_std(parsed, bc_wr=bc_arr if use_bc else None)
            ep_std = raw_sd
            pred_std = np.sqrt(sigma_true**2 + raw_sd**2)
        for row, p, sd, ep in zip(chunk, pred, pred_std, ep_std):
            tid = int(row[0])
            scored_rows.append((tid, float(p), float(sd), float(ep), float(row[3]), int(row[4]), int(row[5]), int(tid in train_set)))
    return scored_rows


def _check_overwrite_before_save(con, predictor_name: str, *, overwrite: bool) -> None:
    MP.ensure_predictor_schema(con)
    existing = con.execute("SELECT predictor_id FROM team_score_predictor WHERE predictor_name=?", (predictor_name,)).fetchone()
    if existing and not overwrite:
        raise ValueError(
            f"predictor_name {predictor_name!r} already exists (predictor_id={existing[0]}); pass overwrite=True to replace"
        )


def register_surrogate(
    con,
    *,
    arm_id: str,
    predictor_name: str,
    training_panel: str,
    pilot_dir: Path = DEFAULT_PILOT_DIR,
    extra_pilot_dir: Path = DEFAULT_EXTRA_PILOT_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    score_corpus: bool = True,
    batch_size: int = 10000,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Fit the winning policy_id=15 surrogate, save its artifact, and register in SQLite."""
    import heldout as HO

    t0 = time.perf_counter()
    _check_overwrite_before_save(con, predictor_name, overwrite=overwrite)
    p15 = load_pilot_panel(con, pilot_dir, evidence_roots=[evidence_dir])
    wants_p13 = training_panel in ("p15_p13_1000", "p15_p13_1000_raw", "p15_p13_1000_cal")
    p13 = load_pilot_panel(con, extra_pilot_dir, evidence_roots=[evidence_dir]) if wants_p13 and extra_pilot_dir.exists() else None
    if wants_p13 and p13 is None:
        raise FileNotFoundError(f"Requested {training_panel} training panel but {extra_pilot_dir} is missing")

    use_bc = arm_id in SR.BC_PRIMARY_ARMS
    nv = float(p15["battle_noise_floor"].get("wr49_noise_var") or 0.0)
    train_ids, train_teams, train_wr, train_tu, train_bc, policy_ids_used, training_source = _assemble_training_panel(
        con, p15, p13, use_bc=use_bc, calibrate_p13=(training_panel == "p15_p13_1000_cal")
    )
    contam = check_contamination(
        con, {**p15["grid_hashes"], **(p13["grid_hashes"] if p13 else {})}, {**p15["pastes"], **(p13["pastes"] if p13 else {})}
    )
    if not contam["passed"]:
        raise RuntimeError(f"Refusing to register contaminated surrogate: {contam}")

    model = SR.fit_surrogate(arm_id, train_teams, train_wr, train_tu, seed=SEED, bc_wr=train_bc, target_noise_var=nv)
    oof_rmse, deploy_1b_rmse, val_summary = _load_validation_summary(
        out_dir, training_panel, arm_id, use_bc, float(model.meta.get("wr_loocv_rmse", 0.0))
    )

    train_hash = hashlib.sha256(",".join(str(t) for t in sorted(train_ids)).encode()).hexdigest()[:16]
    commit = _git_head()
    model_dir = out_dir / "models" / predictor_name
    version_stamp = {
        "evaluation_function": predictor_name,
        "arm_id": arm_id,
        "reader_name": SR.ARM_SPECS[arm_id].reader_name,
        "model_family": str(model.meta.get("family", arm_id)),
        "target_policy_id": 15,
        "input_policy_id": 8 if use_bc else None,
        "training_policy_ids": policy_ids_used,
        "training_n": len(train_ids),
        "training_source": training_source,
        "training_team_ids_sha256_16": train_hash,
        "opponent_set": "top50_weighted_49",
        "fit_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": commit,
        "issue": 709,
        "parent_map": 416,
        "contamination_check": contam,
        "validation_summary": val_summary,
    }
    SR.save_surrogate(model, model_dir, version_stamp=version_stamp)

    if isinstance(model, (SR.BagOfFieldsRidgeSurrogate, SR.SpeciesBoundRidgeSurrogate)):
        sigma_resid, sigma_true = float(model.wr_head.sigma_resid), float(model.wr_head.sigma_true_resid)
        lam_s, lam_p = float(model.wr_head.lam_s), float(model.wr_head.lam_s * SR.PAIR_MULT)
        intercept = float(model.wr_head.w_unpen[0])
        bc_slope = float(model.wr_head.w_unpen[1]) if use_bc else 0.0
        n_feat = int(model.meta.get("n_features", 0))
    else:
        sigma_resid, sigma_true = oof_rmse, float(np.sqrt(max(oof_rmse**2 - nv, 0.0)))
        lam_s = lam_p = intercept = bc_slope = 0.0
        n_feat = int(model.meta.get("n_features", model.meta.get("params_per_member", 0)))

    held_ids = set(HO.team_ids(con))
    scored_rows = (
        _score_corpus_rows(
            con, model, p15["top50_weights"], train_ids,
            use_bc=use_bc, sigma_true=sigma_true, held_ids=held_ids, batch_size=batch_size,
        )
        if score_corpus
        else []
    )
    predictor_meta = {
        "predictor_name": predictor_name,
        "model_family": str(model.meta.get("family", arm_id)),
        "target_policy_id": 15,
        "input_policy_id": 8 if use_bc else None,
        "opponent_set": "top50_weighted_49",
        "training_n": len(train_ids),
        "training_source": training_source,
        "oof_rmse": oof_rmse,
        "deploy_1b_rmse": deploy_1b_rmse,
        "sigma_resid": sigma_resid,
        "sigma_true_resid": sigma_true,
        "fp_2b_noise_sd": float(np.sqrt(nv)),
        "lam_single": lam_s,
        "lam_pair": lam_p,
        "intercept": intercept,
        "bc_slope": bc_slope,
        "n_features": n_feat,
        "git_commit": commit,
        "metadata": {**version_stamp, "model_artifact_dir": str(model_dir), "model_meta": model.meta},
    }
    predictor_id = MP.write_corpus_predictions(con, predictor_meta, scored_rows, held_ids=held_ids, overwrite=overwrite)
    summary = {
        "predictor_id": predictor_id,
        "predictor_name": predictor_name,
        "arm_id": arm_id,
        "training_panel": training_panel,
        "target_policy_id": 15,
        "input_policy_id": 8 if use_bc else None,
        "teams_scored": len(scored_rows),
        "held_out_teams_scored": 0,
        "model_artifact_dir": str(model_dir),
        "seconds": round(time.perf_counter() - t0, 2),
        "oof_rmse": round(oof_rmse, 5),
        "deploy_1b_rmse": round(deploy_1b_rmse, 5),
    }
    (out_dir / f"registration_{predictor_name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    import matchup_db as M

    ap = argparse.ArgumentParser(description="Validate and register policy_id=15 win-rate surrogates (#709).")
    ap.add_argument("--db", default=str(M.DEFAULT_DB))
    ap.add_argument("--pilot-dir", type=Path, default=DEFAULT_PILOT_DIR)
    ap.add_argument("--extra-pilot-dir", type=Path, default=DEFAULT_EXTRA_PILOT_DIR)
    ap.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    ap.add_argument("--olmo-csv", type=Path, default=DEFAULT_OLMO_CSV)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    sub.add_parser("run")
    sub.add_parser("figures")
    reg = sub.add_parser("register")
    reg.add_argument("--arm", required=True, choices=tuple(SR.ARM_SPECS))
    reg.add_argument("--predictor-name", required=True)
    reg.add_argument("--training-panel", default="p15_p13_1000_raw", choices=("p15_500", "p15_p13_1000_raw", "p15_p13_1000_cal"))
    reg.add_argument("--no-corpus-score", action="store_true")
    reg.add_argument("--batch-size", type=int, default=10000)
    reg.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "figures":
        payload = json.loads((args.out_dir / "results.json").read_text())
        paths = write_validation_figures(payload, args.out_dir / "figures")
        print(json.dumps([str(p) for p in paths], indent=1))
        return 0

    con = M.connect(args.db)
    try:
        if args.cmd == "preflight":
            pf = run_preflight(
                con,
                pilot_dir=args.pilot_dir,
                extra_pilot_dir=args.extra_pilot_dir,
                evidence_dir=args.evidence_dir,
                olmo_csv=args.olmo_csv,
            )
            print(json.dumps(pf, indent=1))
            return 0 if pf["all_passed"] else 1
        if args.cmd == "run":
            payload = run_validation(
                con,
                pilot_dir=args.pilot_dir,
                extra_pilot_dir=args.extra_pilot_dir,
                evidence_dir=args.evidence_dir,
                olmo_csv=args.olmo_csv,
                out_dir=args.out_dir,
            )
            paths = write_validation_figures(payload, args.out_dir / "figures")
            print((args.out_dir / "report.md").read_text())
            print("Wrote figures:", [str(p) for p in paths])
            return 0
        if args.cmd == "register":
            summary = register_surrogate(
                con,
                arm_id=args.arm,
                predictor_name=args.predictor_name,
                training_panel=args.training_panel,
                pilot_dir=args.pilot_dir,
                extra_pilot_dir=args.extra_pilot_dir,
                evidence_dir=args.evidence_dir,
                out_dir=args.out_dir,
                score_corpus=not args.no_corpus_score,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
            )
            print(json.dumps(summary, indent=1))
            return 0
        return 1
    finally:
        con.close()


if __name__ == "__main__":
    raise SystemExit(main())
