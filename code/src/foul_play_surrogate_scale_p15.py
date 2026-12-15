"""Scale policy_id=15 Reg M-B win-rate surrogates with clean human + stratified corpus panels (#709).

Expands training coverage beyond the 500-team synthetic pilot by battling:
  1. All clean `vgcpastes` human tournament teams (strictly excluding `top50`, held-out ranks 51-100,
     Mask Lab unmasked starts, and all #521/#522 prompt sources, PPL controls, and fills).
  2. 5,000 win-rate-stratified synthetic corpus teams (1,250 per BC win-rate quartile band,
     strictly disjoint from all pilots, human teams, held-out teams, and benchmarks).

Subcommands:
    PY=/tmp/vgc-pilot/.venv/bin/python
    $PY code/src/foul_play_surrogate_scale_p15.py select-panel
    $PY code/src/foul_play_surrogate_scale_p15.py battle-panel --slice vgcpastes --workers 10
    $PY code/src/foul_play_surrogate_scale_p15.py battle-panel --slice stratified --workers 10
    $PY code/src/foul_play_surrogate_scale_p15.py evaluate
    $PY code/src/foul_play_surrogate_scale_p15.py figures
    $PY code/src/foul_play_surrogate_scale_p15.py register --arm ... --predictor-name ...
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import foul_play_matchup_predictor as MP
import foul_play_surrogate_validation as FSV
import foul_play_surrogates as SR

DEFAULT_OUT_DIR = Path.home() / "vgc-data" / "foul_play_surrogate_p15_709"
DEFAULT_PANEL_JSON = DEFAULT_OUT_DIR / "expanded_panel.json"
DEFAULT_EVIDENCE_OUT = DEFAULT_OUT_DIR / "evidence_expanded_p15"
DEFAULT_EXCLUDED_JSON = HERE.parent / "data" / "masked-lora-excluded-teams.json"
DEFAULT_P15_BIN = Path(
    os.environ.get(
        "RUST_ENGINE_BIN",
        str(HERE.parent / "rust" / "poke-engine-doubles" / "target" / "release" / "poke-engine-doubles"),
    )
)

SEED = 709
BAND_NAMES = ("lt_025", "025_040", "040_055", "ge_055")


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE.parent, text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- exclusion & panel selection
def _load_olmo_exclusions(con, olmo_bench_json: Path, olmo_csv: Path) -> tuple[set[int], set[str]]:
    import matchup_db as MDB

    hashes: set[str] = set()
    ids: set[int] = set()
    if olmo_bench_json.exists():
        b521 = json.loads(olmo_bench_json.read_text())
        hashes |= {
            str(t["source_hash"])
            for t in b521.get("probe_2a_completion") or ()
            if t.get("format") == FSV.REGMB_FORMAT and t.get("source_hash")
        }
        hashes |= {
            str(r["hash"])
            for r in (b521.get("probe_1a_ppl") or {}).get("regmb_control") or ()
            if r.get("hash")
        }
    if olmo_csv.exists():
        with olmo_csv.open() as fh:
            for r in csv.DictReader(fh):
                if r.get("format") == FSV.REGMB_FORMAT:
                    ids.add(int(r["team_id"]))
                    if r.get("canon_hash"):
                        hashes.add(str(r["canon_hash"]))
        sorted_ids = sorted(ids)
        for start in range(0, len(sorted_ids), MDB.SQL_CHUNK):
            chunk = sorted_ids[start : start + MDB.SQL_CHUNK]
            ph = ",".join("?" * len(chunk))
            for (gh,) in con.execute(f"SELECT grid_hash FROM team WHERE team_id IN ({ph})", chunk):
                if gh:
                    hashes.add(str(gh))
    return ids, hashes


def collect_benchmark_exclusions(
    con,
    *,
    mask_lab_json: Path = FSV.DEFAULT_MASK_LAB_JSON,
    olmo_bench_json: Path = FSV.DEFAULT_OLMO_BENCH_JSON,
    olmo_csv: Path = FSV.DEFAULT_OLMO_CSV,
    excluded_json: Path = DEFAULT_EXCLUDED_JSON,
    require_files: bool = False,
) -> dict[str, set[Any]]:
    """Collect every team_id, grid_hash, and canon_hash that must never enter expanded training."""
    import heldout as HO
    import mask_lab_foul_play_474 as ML474
    import matchup_db as MDB

    if require_files:
        missing = [str(p) for p in (mask_lab_json, olmo_bench_json, olmo_csv, excluded_json) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Required benchmark exclusion file(s) missing: {missing}")

    top50_ids = {int(r[0]) for r in con.execute("SELECT team_id FROM team_set WHERE set_name='top50'")}
    held_ids = set(HO.team_ids(con))
    held_hashes = set(HO.identities())

    ex_hashes: set[str] = set()
    if excluded_json.exists():
        ex = json.loads(excluded_json.read_text())
        ex_hashes |= set(ex.get("top50") or ()) | set(ex.get("ranks51_100") or ())

    ml_hashes: set[str] = set()
    if mask_lab_json.exists():
        ml = json.loads(mask_lab_json.read_text())
        for st in ml.get("starts") or ():
            canon = MDB.canonical_paste(ML474.team_to_paste(st["team"]))
            ml_hashes.add(MDB.canon_hash(canon))
            ml_hashes.add(HO.grid_key_text(canon))

    olmo_522_ids, olmo_hashes = _load_olmo_exclusions(con, olmo_bench_json, olmo_csv)
    return {
        "top50_ids": top50_ids,
        "held_ids": held_ids,
        "olmo_522_ids": olmo_522_ids,
        "blocked_ids": top50_ids | held_ids | olmo_522_ids,
        "blocked_hashes": held_hashes | ex_hashes | ml_hashes | olmo_hashes,
        "held_hashes": held_hashes | ex_hashes,
        "ml_hashes": ml_hashes,
        "olmo_hashes": olmo_hashes,
    }


def _bc_band(bc_wr: float) -> str:
    if bc_wr < 0.25:
        return "lt_025"
    if bc_wr < 0.40:
        return "025_040"
    if bc_wr < 0.55:
        return "040_055"
    return "ge_055"


def _draw_clean_band(
    con,
    pool: list[int],
    per_band: int,
    blocked_hashes: set[str],
    seen_hashes: set[str],
    seen_grid_hashes: set[str],
    rng: random.Random,
) -> list[int]:
    import matchup_db as MDB

    candidates = list(pool)
    rng.shuffle(candidates)
    chosen: list[int] = []
    idx = 0
    while len(chosen) < per_band and idx < len(candidates):
        batch = candidates[idx : idx + max(200, per_band - len(chosen) + 50)]
        idx += len(batch)
        ph = ",".join("?" * len(batch))
        rows = {
            int(r[0]): (r[1], r[2])
            for r in con.execute(f"SELECT team_id, paste, grid_hash FROM team WHERE team_id IN ({ph})", batch)
        }
        for tid in batch:
            paste, ghash = rows[tid]
            chash = MDB.canon_hash(MDB.canonical_paste(paste))
            if chash in blocked_hashes or chash in seen_hashes:
                continue
            if ghash and (ghash in blocked_hashes or ghash in seen_grid_hashes):
                continue
            chosen.append(tid)
            seen_hashes.add(chash)
            if ghash:
                seen_grid_hashes.add(ghash)
            if len(chosen) == per_band:
                break
    if len(chosen) != per_band:
        raise RuntimeError(f"Only found {len(chosen)} clean teams (requested {per_band})")
    return sorted(chosen)


def _fetch_hashes_for_ids(con, team_ids: set[int]) -> tuple[set[str], set[str]]:
    import matchup_db as MDB

    chashes: set[str] = set()
    ghashes: set[str] = set()
    sorted_ids = sorted(int(t) for t in team_ids)
    for start in range(0, len(sorted_ids), MDB.SQL_CHUNK):
        chunk = sorted_ids[start : start + MDB.SQL_CHUNK]
        ph = ",".join("?" * len(chunk))
        for paste, ghash in con.execute(f"SELECT paste, grid_hash FROM team WHERE team_id IN ({ph})", chunk):
            chashes.add(MDB.canon_hash(MDB.canonical_paste(paste)))
            if ghash:
                ghashes.add(str(ghash))
    return chashes, ghashes


def select_expanded_panel(
    con,
    *,
    per_band: int = 1250,
    seed: int = SEED,
    pilot_dir: Path = FSV.DEFAULT_PILOT_DIR,
    extra_pilot_dir: Path = FSV.DEFAULT_EXTRA_PILOT_DIR,
    out_path: Path = DEFAULT_PANEL_JSON,
    bc_policy_id: int = 8,
    require_files: bool = False,
) -> dict[str, Any]:
    """Select and freeze clean `vgcpastes` human teams + stratified corpus teams with zero benchmark overlap."""
    import matchup_db as MDB

    excl = collect_benchmark_exclusions(con, require_files=require_files)
    p15_ids = {int(t) for t in json.loads((pilot_dir / "pilot_teams.json").read_text())["team_ids"]}
    p13_ids = (
        {int(t) for t in json.loads((extra_pilot_dir / "pilot_teams.json").read_text())["team_ids"]}
        if extra_pilot_dir.exists()
        else set()
    )
    blocked_ids = excl["blocked_ids"] | p15_ids | p13_ids
    blocked_hashes = excl["blocked_hashes"]
    seen_hashes, seen_grid_hashes = _fetch_hashes_for_ids(con, p15_ids | p13_ids)

    top50 = FSV._top50_weights(con)
    bc_panel = MDB.score_panel(
        con, bc_policy_id, None, top50, held=excl["held_ids"], require_complete=True, pooled=False
    )

    clean_vgcp: list[int] = []
    by_band: dict[str, list[int]] = {b: [] for b in BAND_NAMES}
    for tid, origin, paste, ghash in con.execute(
        "SELECT team_id, origin, paste, grid_hash FROM team WHERE legal = 1 ORDER BY team_id"
    ):
        tid = int(tid)
        stat = bc_panel.get(tid)
        if stat is None or tid in blocked_ids:
            continue
        if ghash and (ghash in blocked_hashes or ghash in seen_grid_hashes):
            continue
        if origin == "vgcpastes":
            chash = MDB.canon_hash(MDB.canonical_paste(paste))
            if chash in blocked_hashes or chash in seen_hashes:
                continue
            clean_vgcp.append(tid)
            seen_hashes.add(chash)
            if ghash:
                seen_grid_hashes.add(ghash)
        else:
            by_band[_bc_band(float(stat["score"]))].append(tid)

    rng = random.Random(seed)
    stratified_by_band = {
        band: _draw_clean_band(con, by_band[band], per_band, blocked_hashes, seen_hashes, seen_grid_hashes, rng)
        for band in BAND_NAMES
    }
    stratified_all = sorted(t for band_ids in stratified_by_band.values() for t in band_ids)

    sub_2000: list[int] = []
    for band in BAND_NAMES:
        b_copy = list(stratified_by_band[band])
        random.Random(seed + 101).shuffle(b_copy)
        sub_2000.extend(b_copy[: min(500, len(b_copy))])
    sub_2000 = sorted(sub_2000)

    all_sets = [p15_ids, p13_ids, set(clean_vgcp), set(stratified_all), excl["blocked_ids"]]
    assert sum(len(s) for s in all_sets) == len(set().union(*all_sets)), "Overlap detected across panel slices"

    panel = {
        "issue": 709,
        "seed": seed,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": _git_head(),
        "per_band": per_band,
        "counts": {
            "p15_pilot": len(p15_ids),
            "p13_expansion": len(p13_ids),
            "vgcpastes_clean": len(clean_vgcp),
            "stratified_2000": len(sub_2000),
            "stratified_all": len(stratified_all),
            "total_expanded": len(p15_ids) + len(p13_ids) + len(clean_vgcp) + len(stratified_all),
        },
        "band_pool_sizes": {b: len(by_band[b]) for b in BAND_NAMES},
        "vgcpastes_clean": clean_vgcp,
        "stratified_by_band": stratified_by_band,
        "stratified_2000": sub_2000,
        "stratified_all": stratified_all,
        "sha256_vgcpastes": hashlib.sha256(",".join(map(str, clean_vgcp)).encode()).hexdigest()[:16],
        "sha256_stratified": hashlib.sha256(",".join(map(str, stratified_all)).encode()).hexdigest()[:16],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(panel, indent=1) + "\n")
    return panel


# ---------------------------------------------------------------- battle runner (chunked & resumable)
def battle_expanded_panel(
    con,
    *,
    panel_json: Path = DEFAULT_PANEL_JSON,
    slice_name: str = "all",
    workers: int = 10,
    chunk_size: int = 250,
    per_cell: int = 1,
    engine_bin: Path = DEFAULT_P15_BIN,
    evidence_dir: Path = DEFAULT_EVIDENCE_OUT,
) -> dict[str, Any]:
    """Battle clean vgcpastes and/or stratified corpus teams under verified policy_id=15 in resumable chunks."""
    import matchup_db as M
    import rust_matchup_runner as R

    evidence_dir.mkdir(parents=True, exist_ok=True)
    panel = json.loads(panel_json.read_text())
    if slice_name == "vgcpastes":
        target_ids = list(panel["vgcpastes_clean"])
    elif slice_name == "stratified":
        target_ids = list(panel["stratified_all"])
    elif slice_name == "all":
        target_ids = list(panel["vgcpastes_clean"]) + list(panel["stratified_all"])
    else:
        raise ValueError(f"Unknown slice_name: {slice_name!r}")

    top50_ids = sorted(int(r[0]) for r in con.execute("SELECT team_id FROM team_set WHERE set_name='top50'"))
    runner = R.RustMatchupRunner(
        policy="rust_foulplay_det",
        iterations=10000,
        samples=1,
        workers=workers,
        concurrency=1,
        preview_leads_first=True,
        preview_lead_iters=2500,
        preview_back_iters=500,
        lazy_expand=True,
        evidence_root=evidence_dir,
    )
    # Verify expected policy_id=15 read-only BEFORE calling runner.register(con) so wrong binaries never insert stray rows.
    prev_bin = R.BIN
    prev_env_bin = os.environ.get("RUST_ENGINE_BIN")
    R.BIN = Path(engine_bin)
    os.environ["RUST_ENGINE_BIN"] = str(engine_bin)
    try:
        prov = runner.preflight()
        row_p, sim_p = R.policy_strings(
            runner.policy, runner.iterations, runner.samples, prov, **runner.search
        )
        found = con.execute(
            "SELECT policy_id FROM policy WHERE format_id=? AND row_policy=? AND col_policy=? AND simulator=?",
            (runner.format_id, row_p, row_p, sim_p),
        ).fetchone()
        if found is None or int(found[0]) != 15:
            raise RuntimeError(
                f"Refusing to battle: engine binary {engine_bin} resolves to policy {found[0] if found else None}, expected 15"
            )
        pid15 = int(found[0])
        t_all = time.perf_counter()
        total_run = 0
        total_chunks = (len(target_ids) + chunk_size - 1) // chunk_size
        for ci in range(total_chunks):
            chunk = target_ids[ci * chunk_size : (ci + 1) * chunk_size]
            t0 = time.perf_counter()
            n_run = M.ensure(
                con, pid15, chunk, top50_ids, per_cell=per_cell, seed=SEED, runner=runner, note=f"issue_709_{slice_name}_c{ci}"
            )
            dt = time.perf_counter() - t0
            total_run += int(n_run)
            elapsed = time.perf_counter() - t_all
            done_teams = min((ci + 1) * chunk_size, len(target_ids))
            rate = (total_run / (elapsed / 60.0)) if elapsed > 0 and total_run > 0 else 0.0
            rem_battles = max(0, (len(target_ids) - done_teams) * len(top50_ids) * per_cell)
            eta_min = (rem_battles / rate) if rate > 0 else 0.0
            print(
                f"[chunk {ci + 1}/{total_chunks}] teams={done_teams}/{len(target_ids)} "
                f"ran={n_run} in {dt:.1f}s | total_ran={total_run} ({rate:.0f} battles/min, ETA {eta_min:.1f} min)",
                flush=True,
            )
        return {
            "slice": slice_name,
            "policy_id": pid15,
            "target_teams": len(target_ids),
            "battles_run": total_run,
            "seconds": round(time.perf_counter() - t_all, 1),
        }
    finally:
        R.BIN = prev_bin
        if prev_env_bin is None:
            os.environ.pop("RUST_ENGINE_BIN", None)
        else:
            os.environ["RUST_ENGINE_BIN"] = prev_env_bin


# ---------------------------------------------------------------- SQLite panel loader (with real cell_turns) & unified fitting
def _load_sql_only_panel(con, team_ids: list[int], top50: dict[int, float], *, policy_id: int = 15) -> dict[str, Any]:
    """Load teams, policy_id=15 weighted WR, real battle turns from `cell_turns`, and BC WR from SQLite."""
    pastes, teams, species_keys, grid_hashes = FSV._fetch_teams(con, team_ids)
    c_tgt = FSV.load_policy_cells(con, policy_id, team_ids, set(top50))
    wr49, cov49, bats49 = FSV.aggregate_panel_wr(c_tgt, team_ids, top50, weighted=True)
    t_cells = FSV.load_policy_turns(con, policy_id, team_ids, set(top50))
    turns49_raw, tcov49 = FSV.aggregate_panel_turns(t_cells, team_ids, top50, weighted=True)
    turns49 = {t: float(turns49_raw[t]) if tcov49.get(t, 0) == len(top50) else float("nan") for t in team_ids}
    c_bc = FSV.load_policy_cells(con, 8, team_ids, set(top50))
    bc_wr49, bc_cov49, bc_bats49 = FSV.aggregate_panel_wr(c_bc, team_ids, top50, weighted=True)
    missing = [t for t in team_ids if cov49.get(t, 0) < len(top50)]
    if missing:
        raise RuntimeError(f"{len(missing)} teams lack full {len(top50)}-opponent coverage under policy_id={policy_id}: {missing[:5]}")
    missing_bc = [t for t in team_ids if bc_cov49.get(t, 0) < len(top50)]
    if missing_bc:
        raise RuntimeError(f"{len(missing_bc)} teams lack full {len(top50)}-opponent coverage under policy_id=8: {missing_bc[:5]}")
    return {
        "team_ids": team_ids,
        "pastes": pastes,
        "teams": teams,
        "species_keys": species_keys,
        "grid_hashes": grid_hashes,
        "wr49": wr49,
        "turns49": turns49,
        "turns_coverage49": tcov49,
        "bc_wr49": bc_wr49,
        "cov49": cov49,
        "bats49": bats49,
        "bc_cov49": bc_cov49,
        "bc_bats49": bc_bats49,
    }


def _fit_fast_ridge(
    arm_id: str,
    teams: list[list[dict[str, Any]]],
    wr: np.ndarray,
    turns: np.ndarray,
    *,
    bc_wr: np.ndarray | None = None,
    target_noise_var: float = 0.0,
):
    """Fit a ridge surrogate via `SR.fit_surrogate` (uses exact primal Cholesky LOOCV whenever N > P)."""
    return SR.fit_surrogate(
        arm_id, teams, wr, turns, bc_wr=bc_wr, target_noise_var=target_noise_var
    )


SCALING_XGB_GRID = ((3, 5.0, 0.4), (3, 20.0, 0.4), (4, 10.0, 0.4), (4, 20.0, 0.6))


def _fit_any_arm(
    arm_id: str,
    teams: list[list[dict[str, Any]]],
    wr: np.ndarray,
    turns: np.ndarray,
    *,
    seed: int = 419,
    bc_wr: np.ndarray | None = None,
    target_noise_var: float = 0.0,
    xgb_nthread: int = 8,
):
    if arm_id in ("surr_xgb_species_bound", "surr_xgb_species_bound_bc"):
        use_bc = arm_id.endswith("_bc")
        return SR.SpeciesBoundXGBSurrogate.fit(
            teams, wr, turns, seed=seed, grid=SCALING_XGB_GRID, n_bag=3, nthread=xgb_nthread,
            use_functional_indicators=True, use_bc=use_bc, bc_wr=bc_wr, target_noise_var=target_noise_var,
        )
    return SR.fit_surrogate(arm_id, teams, wr, turns, seed=seed, bc_wr=bc_wr, target_noise_var=target_noise_var)


def _effective_noise_var(nv_2b: float, n_2b: int, n_1b: int) -> float:
    """Sample-weighted mean target battle-noise variance across 2-battle and 1-battle slices."""
    total = n_2b + n_1b
    if total <= 0:
        return float(nv_2b)
    return float((n_2b * nv_2b + n_1b * 2.0 * nv_2b) / total)


# ---------------------------------------------------------------- scaling & OOD evaluator
def _collect_stage_extra_rows(
    extras: list[tuple[dict[str, Any], list[int], int]],
) -> list[tuple[list[dict[str, Any]], float, float, float, str, int]]:
    return [
        (
            src["teams"][t],
            float(src["wr49"][t]),
            float(src["turns49"][t]),
            float(src["bc_wr49"][t]),
            str(src["grid_hashes"].get(t) or ""),
            int(depth),
        )
        for src, tids, depth in extras
        for t in tids
    ]


def _run_stage_eval(
    stage_key: str,
    stage_label: str,
    extras: list[tuple[dict[str, Any], list[int], int]],
    *,
    p15: dict[str, Any],
    folds: list[list[int]],
    idx_of: dict[int, int],
    y_eval: np.ndarray,
    bc2_eval: np.ndarray,
    bc1_eval: np.ndarray,
    nv: float,
    k_opp: int,
    o_teams: list[list[dict[str, Any]]],
    o_bc: np.ndarray,
    o_bats: np.ndarray,
    yo14: np.ndarray,
    yo15: np.ndarray,
    boot_p: np.ndarray,
    boot_o: np.ndarray,
    arms_to: tuple[str, ...],
    arms_bc: tuple[str, ...],
) -> dict[str, Any]:
    all_arms = (*arms_to, *arms_bc)
    n_eval = len(p15["team_ids"])
    extra_rows = _collect_stage_extra_rows(extras)
    n_total = n_eval + len(extra_rows)
    n_2b_full = n_eval + sum(1 for r in extra_rows if r[5] >= 2)
    nv_stage_full = _effective_noise_var(nv, n_2b_full, n_total - n_2b_full)
    print(f"=== Stage {stage_key} ({stage_label}, total N={n_total}) ===", flush=True)

    oof_wr = {a: np.zeros(n_eval, dtype=np.float64) for a in all_arms}
    sd_wr = {a: np.zeros(n_eval, dtype=np.float64) for a in all_arms}
    oof_1b = {a: np.zeros(n_eval, dtype=np.float64) for a in arms_bc}
    sd_1b = {a: np.zeros(n_eval, dtype=np.float64) for a in arms_bc}

    for fi, te_ids in enumerate(folds):
        te_set = set(te_ids)
        te_ghashes = {str(p15["grid_hashes"].get(t) or "") for t in te_ids} - {""}
        tr_ids = [t for t in p15["team_ids"] if t not in te_set]
        fold_extras = [r for r in extra_rows if r[4] not in te_ghashes]
        tr_teams = [p15["teams"][t] for t in tr_ids] + [r[0] for r in fold_extras]
        tr_wr = np.array([p15["wr49"][t] for t in tr_ids] + [r[1] for r in fold_extras], dtype=np.float64)
        tr_tu = np.array([p15["turns49"][t] for t in tr_ids] + [r[2] for r in fold_extras], dtype=np.float64)
        tr_bc = np.array([p15["bc_wr49"][t] for t in tr_ids] + [r[3] for r in fold_extras], dtype=np.float64)
        n_2b_f = len(tr_ids) + sum(1 for r in fold_extras if r[5] >= 2)
        nv_fold = _effective_noise_var(nv, n_2b_f, len(tr_teams) - n_2b_f)
        te_teams = [p15["teams"][t] for t in te_ids]
        te_idx = np.array([idx_of[t] for t in te_ids], dtype=np.int64)
        n_te = len(te_ids)
        for arm_id in all_arms:
            use_bc = arm_id in arms_bc
            m = _fit_any_arm(
                arm_id, tr_teams, tr_wr, tr_tu, seed=419 + fi * 17, bc_wr=tr_bc if use_bc else None, target_noise_var=nv_fold
            )
            pw, sw, _, _ = m.predict_with_std(
                te_teams,
                bc_wr=bc2_eval[te_idx] if use_bc else None,
                bc_battles=np.full(n_te, 2 * k_opp) if use_bc else None,
                bc_opponents=np.full(n_te, k_opp) if use_bc else None,
            )
            oof_wr[arm_id][te_idx], sd_wr[arm_id][te_idx] = pw, sw
            if use_bc:
                p1, s1, _, _ = m.predict_with_std(
                    te_teams, bc_wr=bc1_eval[te_idx], bc_battles=np.full(n_te, k_opp), bc_opponents=np.full(n_te, k_opp)
                )
                oof_1b[arm_id][te_idx], sd_1b[arm_id][te_idx] = p1, s1

    full_teams = [p15["teams"][t] for t in p15["team_ids"]] + [r[0] for r in extra_rows]
    full_wr = np.array([p15["wr49"][t] for t in p15["team_ids"]] + [r[1] for r in extra_rows], dtype=np.float64)
    full_tu = np.array([p15["turns49"][t] for t in p15["team_ids"]] + [r[2] for r in extra_rows], dtype=np.float64)
    full_bc = np.array([p15["bc_wr49"][t] for t in p15["team_ids"]] + [r[3] for r in extra_rows], dtype=np.float64)
    batch_8k = [full_teams[i % len(full_teams)] for i in range(8000)]
    bc_8k = np.array([full_bc[i % len(full_bc)] for i in range(8000)], dtype=np.float64)

    arms_out: dict[str, Any] = {}
    for arm_id in all_arms:
        use_bc = arm_id in arms_bc
        mf = _fit_any_arm(
            arm_id, full_teams, full_wr, full_tu, seed=419, bc_wr=full_bc if use_bc else None, target_noise_var=nv_stage_full
        )
        ts = time.perf_counter()
        mf.predict(batch_8k, bc_wr=bc_8k if use_bc else None)
        pred8k = time.perf_counter() - ts
        opw, osw, _, _ = mf.predict_with_std(
            o_teams,
            bc_wr=o_bc if use_bc else None,
            bc_battles=o_bats if use_bc else None,
            bc_opponents=np.full(len(o_teams), k_opp) if use_bc else None,
        )
        entry: dict[str, Any] = {
            "reader_name": SR.ARM_SPECS[arm_id].reader_name,
            "cv_p15": FSV._summarize_predictions(oof_wr[arm_id], sd_wr[arm_id], y_eval, boot_p),
            "ood_522_vs_p14": FSV._summarize_predictions(opw, osw, yo14, boot_o),
            "ood_522_vs_p15": FSV._summarize_predictions(opw, osw, yo15, boot_o),
            "fit_seconds": round(float(mf.fit_seconds), 3),
            "predict_8000_seconds": round(float(pred8k), 3),
        }
        if use_bc:
            entry["cv_p15_deploy_1b"] = FSV._summarize_predictions(oof_1b[arm_id], sd_1b[arm_id], y_eval, boot_p)
        arms_out[arm_id] = entry
        print(
            f"  {arm_id:28s} cv_rmse={entry['cv_p15']['rmse']:.4f} (rho={entry['cv_p15']['spearman_rho']:.3f}) | "
            f"#522 vs p15: bias={entry['ood_522_vs_p15']['calibration']['bias_pp']:+.1f}pp, "
            f"rmse={entry['ood_522_vs_p15']['rmse']:.4f}, r={entry['ood_522_vs_p15']['pearson_r']:.3f} | fit={entry['fit_seconds']:.2f}s",
            flush=True,
        )
    return {"label": stage_label, "n_total": n_total, "arms": arms_out}


def evaluate_scaling(
    con,
    *,
    panel_json: Path = DEFAULT_PANEL_JSON,
    pilot_dir: Path = FSV.DEFAULT_PILOT_DIR,
    extra_pilot_dir: Path = FSV.DEFAULT_EXTRA_PILOT_DIR,
    evidence_dir: Path = FSV.DEFAULT_EVIDENCE_DIR,
    olmo_csv: Path = FSV.DEFAULT_OLMO_CSV,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Evaluate nested scaling stages (500 -> 1,000 -> 1,325 -> 3,325 -> 6,325) on p15 5-fold CV & OOD #522."""
    t0 = time.perf_counter()
    panel_spec = json.loads(panel_json.read_text())
    p15 = FSV.load_pilot_panel(con, pilot_dir, evidence_roots=[evidence_dir])
    p13 = FSV.load_pilot_panel(con, extra_pilot_dir, evidence_roots=[evidence_dir])
    top50 = p15["top50_weights"]
    olmo = FSV.load_olmo_522_panel(con, olmo_csv, top50)

    vgcp_panel = _load_sql_only_panel(con, list(panel_spec["vgcpastes_clean"]), top50, policy_id=15)
    strat_panel = _load_sql_only_panel(con, list(panel_spec["stratified_all"]), top50, policy_id=15)
    strat_2000_ids = list(panel_spec["stratified_2000"])

    all_hashes = {**p15["grid_hashes"], **p13["grid_hashes"], **vgcp_panel["grid_hashes"], **strat_panel["grid_hashes"]}
    all_pastes = {**p15["pastes"], **p13["pastes"], **vgcp_panel["pastes"], **strat_panel["pastes"]}
    contam = FSV.check_contamination(con, all_hashes, all_pastes)
    if not contam["passed"]:
        raise RuntimeError(f"Expanded panel failed contamination check: {contam}")

    stages: list[tuple[str, str, list[tuple[dict[str, Any], list[int], int]]]] = [
        ("n500_p15", "500 pilot", []),
        ("n1000_p15_p13", "1,000 pilot", [(p13, p13["team_ids"], 2)]),
        ("n1325_plus_human", "1,325 (+325 human)", [(p13, p13["team_ids"], 2), (vgcp_panel, vgcp_panel["team_ids"], 1)]),
        ("n3325_plus_2k_strat", "3,325 (+325 human, +2k stratified)", [(p13, p13["team_ids"], 2), (vgcp_panel, vgcp_panel["team_ids"], 1), (strat_panel, strat_2000_ids, 1)]),
        ("n6325_full_expanded", "6,325 (+325 human, +5k stratified)", [(p13, p13["team_ids"], 2), (vgcp_panel, vgcp_panel["team_ids"], 1), (strat_panel, strat_panel["team_ids"], 1)]),
    ]
    arms_to = ("surr_ridge_bag49", "surr_ridge_species_bound", "surr_xgb_species_bound", "surr_deepsets_mlp")
    arms_bc = ("surr_ridge_bag49_bc", "surr_ridge_species_bound_bc", "surr_xgb_species_bound_bc", "surr_deepsets_mlp_bc")

    folds = MP.make_folds(p15["team_ids"], k=5, seed=419)
    idx_of = {tid: i for i, tid in enumerate(p15["team_ids"])}
    n_eval = len(p15["team_ids"])
    y_eval = np.array([p15["wr49"][t] for t in p15["team_ids"]], dtype=np.float64)
    bc2_eval = np.array([p15["bc_wr49"][t] for t in p15["team_ids"]], dtype=np.float64)
    bc1_eval = np.array([p15["bc_wr49_1b"][t] for t in p15["team_ids"]], dtype=np.float64)
    nv = float(p15["battle_noise_floor"]["wr49_noise_var"])
    k_opp = len(top50)

    o_ids = olmo["team_ids"]
    o_teams = [olmo["teams"][t] for t in o_ids]
    o_bc = np.array([olmo["bc_wr49"][t] for t in o_ids], dtype=np.float64)
    o_bats = np.array([olmo["bc_bats"][t] for t in o_ids], dtype=np.int64)
    yo14 = np.array([olmo["wr14_unweighted"][t] for t in o_ids], dtype=np.float64)
    yo15 = np.array([olmo["wr15_unweighted"][t] for t in o_ids], dtype=np.float64)
    old_p10 = np.array([olmo["old_p10_pred"][t] for t in o_ids], dtype=np.float64)

    rng = np.random.default_rng(419)
    boot_p = rng.integers(0, n_eval, size=(FSV.BOOTSTRAP, n_eval))
    boot_o = rng.integers(0, len(o_ids), size=(FSV.BOOTSTRAP, len(o_ids)))

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "scaling_stages_cache.json"
    stage_results: dict[str, Any] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for stage_key, stage_label, extras in stages:
        expected_n = n_eval + sum(len(tids) for _, tids, _ in extras)
        if stage_key in stage_results and stage_results[stage_key].get("n_total") == expected_n:
            print(f"=== Stage {stage_key} (cached, total N={expected_n}) ===", flush=True)
            continue
        stage_results[stage_key] = _run_stage_eval(
            stage_key, stage_label, extras,
            p15=p15, folds=folds, idx_of=idx_of, y_eval=y_eval, bc2_eval=bc2_eval, bc1_eval=bc1_eval,
            nv=nv, k_opp=k_opp, o_teams=o_teams, o_bc=o_bc, o_bats=o_bats, yo14=yo14, yo15=yo15,
            boot_p=boot_p, boot_o=boot_o, arms_to=arms_to, arms_bc=arms_bc,
        )
        cache_path.write_text(json.dumps(stage_results, indent=1) + "\n")

    # Also record human vgcpastes 325 mean/SD stats for context
    vgcp_y = np.array([vgcp_panel["wr49"][t] for t in vgcp_panel["team_ids"]], dtype=np.float64)
    strat_y = np.array([strat_panel["wr49"][t] for t in strat_panel["team_ids"]], dtype=np.float64)

    olmo_p15_vs_p14_rmse = float(np.sqrt(np.mean((yo15 - yo14) ** 2)))
    olmo_oracle_1b_floor = float(olmo_p15_vs_p14_rmse / np.sqrt(2.0))

    payload = {
        "issue": 709,
        "commit": _git_head(),
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.perf_counter() - t0, 2),
        "battle_noise_floor": {
            **p15["battle_noise_floor"],
            "olmo_522_p15_vs_p14_rmse": round(olmo_p15_vs_p14_rmse, 5),
            "olmo_522_oracle_1b_rmse_floor": round(olmo_oracle_1b_floor, 5),
        },
        "contamination": contam,
        "panel_stats": {
            "p15_pilot_500": {"n": n_eval, "mean": round(float(y_eval.mean()), 4), "sd": round(float(y_eval.std()), 4)},
            "vgcpastes_clean_325": {"n": len(vgcp_y), "mean": round(float(vgcp_y.mean()), 4), "sd": round(float(vgcp_y.std()), 4)},
            "stratified_5000": {"n": len(strat_y), "mean": round(float(strat_y.mean()), 4), "sd": round(float(strat_y.std()), 4)},
            "olmo_522_131": {"n": len(yo15), "mean_p15": round(float(yo15.mean()), 4), "sd_p15": round(float(yo15.std()), 4)},
        },
        "historical_p10_baseline_522": {
            "vs_p14": FSV._summarize_predictions(old_p10, np.zeros(len(o_ids)), yo14, boot_o),
            "vs_p15": FSV._summarize_predictions(old_p10, np.zeros(len(o_ids)), yo15, boot_o),
        },
        "stages": stage_results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scaling_results.json").write_text(json.dumps(payload, indent=1) + "\n")
    (out_dir / "scaling_report.md").write_text(format_scaling_report(payload))
    return payload


def format_scaling_report(payload: dict[str, Any]) -> str:
    """Format a concise result-first Markdown report of the 500 -> 6,325 scaling curve & #522 OOD verdict."""
    nf = payload["battle_noise_floor"]["wr49_rmse_floor"]
    ps = payload["panel_stats"]
    b15 = payload["historical_p10_baseline_522"]["vs_p15"]
    stages = payload["stages"]
    final_s = stages["n6325_full_expanded"]["arms"]
    best_to = min(("surr_ridge_bag49", "surr_ridge_species_bound", "surr_xgb_species_bound", "surr_deepsets_mlp"), key=lambda a: final_s[a]["cv_p15"]["rmse"])
    best_bc = min(("surr_ridge_bag49_bc", "surr_ridge_species_bound_bc", "surr_xgb_species_bound_bc", "surr_deepsets_mlp_bc"), key=lambda a: final_s[a]["cv_p15"]["rmse"])

    lines = [
        "# Expanded `policy_id = 15` training-panel scaling & `#522` OOD validation (#709)",
        "",
        f"**Headline:** Scaling from `500` synthetic pilot teams to **`6,325`** leak-free teams (`500` `p15` pilot + `500` `p13` + "
        f"`325` clean `vgcpastes` human teams [mean `{ps['vgcpastes_clean_325']['mean']:.3f}`] + `5,000` win-rate-stratified corpus teams "
        f"[mean `{ps['stratified_5000']['mean']:.3f}`]; two-battle floor `{nf:.4f}`) drives **team-only** `p15` RMSE down to "
        f"**`{final_s[best_to]['cv_p15']['rmse']:.4f}`** ({SR.ARM_SPECS[best_to].short_label}, `#522` strictly OOD bias "
        f"**`{final_s[best_to]['ood_522_vs_p15']['calibration']['bias_pp']:+.1f} pp`**, RMSE `{final_s[best_to]['ood_522_vs_p15']['rmse']:.4f}`, "
        f"`r = {final_s[best_to]['ood_522_vs_p15']['pearson_r']:.3f}`) and **team + BC** RMSE down to "
        f"**`{final_s[best_bc]['cv_p15']['rmse']:.4f}`** ({SR.ARM_SPECS[best_bc].short_label}, 1-battle deploy "
        f"`{final_s[best_bc]['cv_p15_deploy_1b']['rmse']:.4f}`, `#522` strictly OOD bias "
        f"**`{final_s[best_bc]['ood_522_vs_p15']['calibration']['bias_pp']:+.1f} pp`**, RMSE `{final_s[best_bc]['ood_522_vs_p15']['rmse']:.4f}`, "
        f"`r = {final_s[best_bc]['ood_522_vs_p15']['pearson_r']:.3f}`) vs. the historical `p10` baseline (`{b15['calibration']['bias_pp']:+.1f} pp`, "
        f"RMSE `{b15['rmse']:.4f}`, `r = {b15['pearson_r']:.3f}`).",
        "",
        "## 1. Scaling curve across training stages (5-fold `policy_id = 15` CV & strictly OOD `#522`)",
        "",
        "| Stage (N) | Model | `p15` 5-fold RMSE | `p15` ρ | 1-battle deploy RMSE | `#522` vs `p15` bias | `#522` vs `p15` RMSE | `#522` vs `p15` *r* / ρ | `z`-SD (2 SD) | Fit (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _sk, st in stages.items():
        for arm_id, d in st["arms"].items():
            cv = d["cv_p15"]
            o15 = d["ood_522_vs_p15"]
            dep = f"{d['cv_p15_deploy_1b']['rmse']:.4f}" if "cv_p15_deploy_1b" in d else "—"
            cal = cv["calibration"]
            z_txt = f"{cal['z_std']:.2f} ({100.0 * cal['within_2sd']:.0f}%)"
            lines.append(
                f"| {st['label']} | {SR.ARM_SPECS[arm_id].short_label} | **{cv['rmse']:.4f}** | {cv['spearman_rho']:.3f} | {dep} | "
                f"**{o15['calibration']['bias_pp']:+.1f} pp** | {o15['rmse']:.4f} | {o15['pearson_r']:.3f} / {o15['spearman_rho']:.3f} | "
                f"{z_txt} | {d['fit_seconds']:.2f} |"
            )
    return "\n".join(lines) + "\n"


def write_scaling_figures(payload: dict[str, Any], out_dir: Path) -> list[Path]:
    """Write ECharts scaling curve and #522 OOD trajectory figures."""
    from echarts_chart import write_chart

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_keys = list(payload["stages"])
    x_labels = [payload["stages"][k]["label"] for k in stage_keys]
    nf = float(payload["battle_noise_floor"]["wr49_rmse_floor"])

    def _line_series(arm_ids, metric_fn, *, x_idx, y_idx, dash=False, name_override=None):
        out = []
        for idx_a, a in enumerate(arm_ids):
            lbl = name_override[idx_a] if name_override else SR.ARM_SPECS[a].short_label
            out.append({
                "name": lbl,
                "type": "line",
                "xAxisIndex": x_idx,
                "yAxisIndex": y_idx,
                "symbolSize": 8,
                "emphasis": {"focus": "series"},
                "itemStyle": {"color": SR.ARM_SPECS[a].color},
                "lineStyle": {"width": 2.4, "type": "dashed" if dash else "solid"},
                "data": [round(float(metric_fn(payload["stages"][k]["arms"][a])), 4) for k in stage_keys],
            })
        return out

    to_arms = ("surr_ridge_bag49", "surr_ridge_species_bound", "surr_xgb_species_bound", "surr_deepsets_mlp")
    bc_arms = ("surr_ridge_bag49_bc", "surr_ridge_species_bound_bc", "surr_xgb_species_bound_bc", "surr_deepsets_mlp_bc")
    fam_names = [SR.ARM_SPECS[a].short_label for a in to_arms]

    # Figure 1: 5-fold p15 RMSE scaling (team-only left, team+BC right; shared 4-family legend)
    s_cv = [
        *_line_series(to_arms, lambda d: d["cv_p15"]["rmse"], x_idx=0, y_idx=0, name_override=fam_names),
        *_line_series(bc_arms, lambda d: d["cv_p15"]["rmse"], x_idx=1, y_idx=1, name_override=fam_names),
    ]
    floor_mark = {
        "silent": True, "symbol": "none",
        "lineStyle": {"color": "#15803d", "type": "dashed", "width": 1.6},
        "label": {"formatter": f"2-battle floor {nf:.3f}", "color": "#15803d", "position": "insideEndTop"},
        "data": [{"yAxis": round(nf, 4)}],
    }
    s_cv[0]["markLine"] = floor_mark
    s_cv[4]["markLine"] = floor_mark
    opt_cv = {
        "legend": {"top": 0},
        "title": [
            {"text": "Team-features-only: p15 5-fold RMSE", "left": "12%", "top": 30, "textStyle": {"fontSize": 13}},
            {"text": "Team + BC (policy_id = 8): p15 5-fold RMSE", "left": "60%", "top": 30, "textStyle": {"fontSize": 13}},
        ],
        "tooltip": {"trigger": "axis"},
        "grid": [
            {"left": 56, "width": "41%", "top": 64, "bottom": 68},
            {"left": "55%", "right": 24, "top": 64, "bottom": 68},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "category", "data": x_labels, "axisLabel": {"rotate": 16, "fontSize": 10}},
            {"gridIndex": 1, "type": "category", "data": x_labels, "axisLabel": {"rotate": 16, "fontSize": 10}},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "value", "min": 0.035, "max": 0.102, "name": "RMSE"},
            {"gridIndex": 1, "type": "value", "min": 0.035, "max": 0.102, "name": "RMSE"},
        ],
        "series": s_cv,
    }
    p1 = write_chart(
        opt_cv,
        out_dir / "4_scaling_cv_rmse.html",
        title="Training-set scaling (500 → 6,325 teams): policy_id = 15 5-fold RMSE",
        subtitle="Adding 325 clean human vgcpastes teams and 5,000 win-rate-stratified corpus teams evaluated strictly on the canonical 500-team policy_id = 15 pilot folds.",
        note="Dashed green line marks the irreducible two-battle noise RMSE floor (0.0391). Zero held-out or benchmark contamination.",
        height=440,
    )

    # Figure 2: Strictly OOD #522 bias & RMSE scaling
    b15 = payload["historical_p10_baseline_522"]["vs_p15"]
    short_bc = [f"{n} + BC" for n in fam_names]
    s_ood = [
        *_line_series(to_arms, lambda d: d["ood_522_vs_p15"]["calibration"]["bias_pp"], x_idx=0, y_idx=0, name_override=fam_names),
        *_line_series(bc_arms, lambda d: d["ood_522_vs_p15"]["calibration"]["bias_pp"], x_idx=0, y_idx=0, dash=True, name_override=short_bc),
        *_line_series(to_arms, lambda d: d["ood_522_vs_p15"]["rmse"], x_idx=1, y_idx=1, name_override=fam_names),
        *_line_series(bc_arms, lambda d: d["ood_522_vs_p15"]["rmse"], x_idx=1, y_idx=1, dash=True, name_override=short_bc),
    ]
    s_ood[0]["markLine"] = {
        "silent": True,
        "symbol": "none",
        "data": [
            {
                "yAxis": round(b15["calibration"]["bias_pp"], 2),
                "lineStyle": {"color": "#dc2626", "type": "dashed", "width": 1.6},
                "label": {"formatter": f"Old p10 baseline ({b15['calibration']['bias_pp']:.1f} pp)", "color": "#dc2626", "position": "insideEndTop"},
            },
            {
                "yAxis": 0.0,
                "lineStyle": {"color": "#15803d", "type": "dotted", "width": 1.6},
                "label": {"formatter": "Unbiased (0 pp)", "color": "#15803d", "position": "insideStartTop"},
            },
        ],
    }
    p15_p14_ref = float(payload["battle_noise_floor"].get("olmo_522_p15_vs_p14_rmse", 0.0902))
    oracle_1b = float(payload["battle_noise_floor"].get("olmo_522_oracle_1b_rmse_floor", p15_p14_ref / np.sqrt(2.0)))
    s_ood[8]["markLine"] = {
        "silent": True,
        "symbol": "none",
        "data": [
            {
                "yAxis": round(p15_p14_ref, 4),
                "lineStyle": {"color": "#0284c7", "type": "dashed", "width": 1.6},
                "label": {"formatter": f"1-battle p15 vs p14 ref ({p15_p14_ref:.3f})", "color": "#0284c7", "position": "insideEndTop"},
            },
            {
                "yAxis": round(oracle_1b, 4),
                "lineStyle": {"color": "#15803d", "type": "dotted", "width": 1.6},
                "label": {"formatter": f"1-battle oracle floor ({oracle_1b:.3f})", "color": "#15803d", "position": "insideStartTop"},
            },
        ],
    }
    opt_ood = {
        "legend": {"top": 0, "itemWidth": 18, "textStyle": {"fontSize": 10.5}},
        "title": [
            {"text": "Strictly OOD #522 bias (pp, 0 is unbiased)", "left": "11%", "top": 48, "textStyle": {"fontSize": 13}},
            {"text": "Strictly OOD #522 RMSE (lower is better)", "left": "61%", "top": 48, "textStyle": {"fontSize": 13}},
        ],
        "tooltip": {"trigger": "axis"},
        "grid": [
            {"left": 60, "width": "40%", "top": 82, "bottom": 68},
            {"left": "55%", "right": 24, "top": 82, "bottom": 68},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "category", "data": x_labels, "axisLabel": {"rotate": 16, "fontSize": 10}},
            {"gridIndex": 1, "type": "category", "data": x_labels, "axisLabel": {"rotate": 16, "fontSize": 10}},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "value", "min": -25.0, "max": 6.0, "name": "Bias (pp)"},
            {"gridIndex": 1, "type": "value", "min": 0.055, "max": 0.26, "name": "RMSE"},
        ],
        "series": s_ood,
    }
    p2 = write_chart(
        opt_ood,
        out_dir / "5_scaling_ood_522.html",
        title="Solving #522 strictly out-of-sample: bias and RMSE across training-set expansion",
        subtitle="Zero #522 fills or #521 source teams enter training; solid lines are team-only surrogates, dashed lines are team + Behavior Cloning surrogates.",
        note=f"Blue dashed line marks the 1-battle policy_id=15 vs policy_id=14 empirical reference ({p15_p14_ref:.4f}); green dotted line marks the irreducible 1-battle oracle floor ({oracle_1b:.4f} = {p15_p14_ref:.4f}/√2).",
        height=460,
    )
    return [p1, p2]


def register_expanded_surrogate(
    con,
    *,
    arm_id: str,
    predictor_name: str,
    panel_json: Path = DEFAULT_PANEL_JSON,
    pilot_dir: Path = FSV.DEFAULT_PILOT_DIR,
    extra_pilot_dir: Path = FSV.DEFAULT_EXTRA_PILOT_DIR,
    evidence_dir: Path = FSV.DEFAULT_EVIDENCE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    score_corpus: bool = True,
    batch_size: int = 10000,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Fit an expanded 6,325-team policy_id=15 surrogate, save its bundle, and register in SQLite."""
    import heldout as HO

    t0 = time.perf_counter()
    FSV._check_overwrite_before_save(con, predictor_name, overwrite=overwrite)
    panel_spec = json.loads(panel_json.read_text())
    p15 = FSV.load_pilot_panel(con, pilot_dir, evidence_roots=[evidence_dir])
    p13 = FSV.load_pilot_panel(con, extra_pilot_dir, evidence_roots=[evidence_dir])
    top50 = p15["top50_weights"]
    vgcp_panel = _load_sql_only_panel(con, list(panel_spec["vgcpastes_clean"]), top50, policy_id=15)
    strat_panel = _load_sql_only_panel(con, list(panel_spec["stratified_all"]), top50, policy_id=15)

    all_hashes = {**p15["grid_hashes"], **p13["grid_hashes"], **vgcp_panel["grid_hashes"], **strat_panel["grid_hashes"]}
    all_pastes = {**p15["pastes"], **p13["pastes"], **vgcp_panel["pastes"], **strat_panel["pastes"]}
    contam = FSV.check_contamination(con, all_hashes, all_pastes)
    if not contam["passed"]:
        raise RuntimeError(f"Refusing to register contaminated surrogate: {contam}")

    use_bc = arm_id in SR.BC_PRIMARY_ARMS
    nv_2b = float(p15["battle_noise_floor"]["wr49_noise_var"])
    nv_eff = _effective_noise_var(nv_2b, len(p15["team_ids"]) + len(p13["team_ids"]), len(vgcp_panel["team_ids"]) + len(strat_panel["team_ids"]))
    sources = (p15, p13, vgcp_panel, strat_panel)
    train_ids: list[int] = []
    train_teams: list[list[dict[str, Any]]] = []
    train_wr_l: list[float] = []
    train_tu_l: list[float] = []
    train_bc_l: list[float] = []
    for src in sources:
        for t in src["team_ids"]:
            train_ids.append(int(t))
            train_teams.append(src["teams"][t])
            train_wr_l.append(float(src["wr49"][t]))
            train_tu_l.append(float(src["turns49"][t]))
            train_bc_l.append(float(src["bc_wr49"][t]))

    model = _fit_any_arm(
        arm_id,
        train_teams,
        np.array(train_wr_l, dtype=np.float64),
        np.array(train_tu_l, dtype=np.float64),
        seed=419,
        bc_wr=np.array(train_bc_l, dtype=np.float64) if use_bc else None,
        target_noise_var=nv_eff,
    )

    oof_rmse: float | None = float(model.meta["wr_loocv_rmse"]) if "wr_loocv_rmse" in model.meta else None
    deploy_1b_rmse = oof_rmse
    val_summary: dict[str, Any] = {}
    sres_path = out_dir / "scaling_results.json"
    if sres_path.exists():
        sres = json.loads(sres_path.read_text())
        ae = sres.get("stages", {}).get("n6325_full_expanded", {}).get("arms", {}).get(arm_id)
        if ae:
            oof_rmse = float(ae["cv_p15"]["rmse"])
            deploy_1b_rmse = float(ae.get("cv_p15_deploy_1b", ae["cv_p15"])["rmse"])
            val_summary = ae
    if oof_rmse is None or deploy_1b_rmse is None:
        raise RuntimeError(
            f"Missing out-of-fold RMSE for non-ridge arm {arm_id!r}; run `evaluate` first so {sres_path} exists"
        )

    train_hash = hashlib.sha256(",".join(map(str, sorted(train_ids))).encode()).hexdigest()[:16]
    commit = _git_head()
    model_dir = out_dir / "models" / predictor_name
    training_source = (
        f"issue_709_expanded_p15_{len(p15['team_ids'])}_p13_{len(p13['team_ids'])}"
        f"_vgcp{len(vgcp_panel['team_ids'])}_strat{len(strat_panel['team_ids'])}"
    )
    version_stamp = {
        "evaluation_function": predictor_name,
        "arm_id": arm_id,
        "reader_name": SR.ARM_SPECS[arm_id].reader_name,
        "model_family": str(model.meta.get("family", arm_id)),
        "target_policy_id": 15,
        "input_policy_id": 8 if use_bc else None,
        "training_policy_ids": [15, 13],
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
        sigma_resid, sigma_true = oof_rmse, float(np.sqrt(max(oof_rmse**2 - nv_2b, 0.0)))
        lam_s = lam_p = intercept = bc_slope = 0.0
        n_feat = int(model.meta.get("n_features", model.meta.get("params_per_member", 0)))

    held_ids = set(HO.team_ids(con))
    scored_rows = (
        FSV._score_corpus_rows(
            con, model, top50, train_ids, use_bc=use_bc, sigma_true=sigma_true, held_ids=held_ids, batch_size=batch_size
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
        "training_source": version_stamp["training_source"],
        "oof_rmse": oof_rmse,
        "deploy_1b_rmse": deploy_1b_rmse,
        "sigma_resid": sigma_resid,
        "sigma_true_resid": sigma_true,
        "fp_2b_noise_sd": float(np.sqrt(nv_2b)),
        "lam_single": lam_s,
        "lam_pair": lam_p,
        "intercept": intercept,
        "bc_slope": bc_slope,
        "n_features": n_feat,
        "git_commit": commit,
        "metadata": {**version_stamp, "model_artifact_dir": str(model_dir), "model_meta": model.meta},
    }
    pid = MP.write_corpus_predictions(con, predictor_meta, scored_rows, held_ids=held_ids, overwrite=overwrite)
    summary = {
        "predictor_id": pid,
        "predictor_name": predictor_name,
        "arm_id": arm_id,
        "training_n": len(train_ids),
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

    ap = argparse.ArgumentParser(description="Scale policy_id=15 surrogates with human + stratified panels (#709).")
    ap.add_argument("--db", default=str(M.DEFAULT_DB))
    ap.add_argument("--panel-json", type=Path, default=DEFAULT_PANEL_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("select-panel")
    sp.add_argument("--per-band", type=int, default=1250)
    sp.add_argument("--seed", type=int, default=SEED)

    bp = sub.add_parser("battle-panel")
    bp.add_argument("--slice", choices=("vgcpastes", "stratified", "all"), default="all")
    bp.add_argument("--workers", type=int, default=10)
    bp.add_argument("--chunk-size", type=int, default=250)
    bp.add_argument("--per-cell", type=int, default=1)
    bp.add_argument("--engine-bin", type=Path, default=DEFAULT_P15_BIN)

    sub.add_parser("evaluate")
    sub.add_parser("figures")

    rp = sub.add_parser("register")
    rp.add_argument("--arm", required=True, choices=tuple(SR.ARM_SPECS))
    rp.add_argument("--predictor-name", required=True)
    rp.add_argument("--no-corpus-score", action="store_true")
    rp.add_argument("--batch-size", type=int, default=10000)
    rp.add_argument("--overwrite", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "figures":
        payload = json.loads((args.out_dir / "scaling_results.json").read_text())
        paths = write_scaling_figures(payload, args.out_dir / "figures")
        print(json.dumps([str(p) for p in paths], indent=1))
        return 0

    con = M.connect(args.db)
    try:
        if args.cmd == "select-panel":
            panel = select_expanded_panel(con, per_band=args.per_band, seed=args.seed, out_path=args.panel_json)
            print(json.dumps({k: v for k, v in panel.items() if k not in ("vgcpastes_clean", "stratified_by_band", "stratified_2000", "stratified_all")}, indent=1))
            return 0
        if args.cmd == "battle-panel":
            res = battle_expanded_panel(
                con,
                panel_json=args.panel_json,
                slice_name=args.slice,
                workers=args.workers,
                chunk_size=args.chunk_size,
                per_cell=args.per_cell,
                engine_bin=args.engine_bin,
            )
            print(json.dumps(res, indent=1))
            return 0
        if args.cmd == "evaluate":
            payload = evaluate_scaling(con, panel_json=args.panel_json, out_dir=args.out_dir)
            paths = write_scaling_figures(payload, args.out_dir / "figures")
            print((args.out_dir / "scaling_report.md").read_text())
            print("Wrote figures:", [str(p) for p in paths])
            return 0
        if args.cmd == "register":
            res = register_expanded_surrogate(
                con,
                arm_id=args.arm,
                predictor_name=args.predictor_name,
                panel_json=args.panel_json,
                out_dir=args.out_dir,
                score_corpus=not args.no_corpus_score,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
            )
            print(json.dumps(res, indent=1))
            return 0
        return 1
    finally:
        con.close()


if __name__ == "__main__":
    raise SystemExit(main())
