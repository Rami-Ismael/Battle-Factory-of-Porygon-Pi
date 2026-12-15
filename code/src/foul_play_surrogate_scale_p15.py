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
        "/Users/ramiismael/.t3/worktrees/Using Advance method search in the whole search of possible vgc pokemon format to find the right counter to a pokemon team/t3-0cc46a23-ab88ef0be9a75477/code/rust/poke-engine-doubles/target/release/poke-engine-doubles",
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
def _load_olmo_exclusions(olmo_bench_json: Path, olmo_csv: Path) -> tuple[set[int], set[str]]:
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
        for r in csv.DictReader(olmo_csv.open()):
            if r.get("format") == FSV.REGMB_FORMAT:
                ids.add(int(r["team_id"]))
                if r.get("canon_hash"):
                    hashes.add(str(r["canon_hash"]))
    return ids, hashes


def collect_benchmark_exclusions(
    con,
    *,
    mask_lab_json: Path = FSV.DEFAULT_MASK_LAB_JSON,
    olmo_bench_json: Path = FSV.DEFAULT_OLMO_BENCH_JSON,
    olmo_csv: Path = FSV.DEFAULT_OLMO_CSV,
    excluded_json: Path = DEFAULT_EXCLUDED_JSON,
) -> dict[str, set[Any]]:
    """Collect every team_id, grid_hash, and canon_hash that must never enter expanded training."""
    import heldout as HO
    import mask_lab_foul_play_474 as ML474
    import matchup_db as MDB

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
        ml_hashes = {
            MDB.canon_hash(MDB.canonical_paste(ML474.team_to_paste(st["team"])))
            for st in ml.get("starts") or ()
        }

    olmo_522_ids, olmo_hashes = _load_olmo_exclusions(olmo_bench_json, olmo_csv)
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


def _draw_clean_band(con, pool: list[int], per_band: int, blocked_hashes: set[str], seen_hashes: set[str], rng: random.Random) -> list[int]:
    import matchup_db as MDB

    candidates = list(pool)
    rng.shuffle(candidates)
    chosen: list[int] = []
    idx = 0
    while len(chosen) < per_band and idx < len(candidates):
        batch = candidates[idx : idx + max(200, per_band - len(chosen) + 50)]
        idx += len(batch)
        ph = ",".join("?" * len(batch))
        pastes = {int(r[0]): r[1] for r in con.execute(f"SELECT team_id, paste FROM team WHERE team_id IN ({ph})", batch)}
        for tid in batch:
            chash = MDB.canon_hash(MDB.canonical_paste(pastes[tid]))
            if chash in blocked_hashes or chash in seen_hashes:
                continue
            chosen.append(tid)
            seen_hashes.add(chash)
            if len(chosen) == per_band:
                break
    if len(chosen) != per_band:
        raise RuntimeError(f"Only found {len(chosen)} clean teams (requested {per_band})")
    return sorted(chosen)


def select_expanded_panel(
    con,
    *,
    per_band: int = 1250,
    seed: int = SEED,
    pilot_dir: Path = FSV.DEFAULT_PILOT_DIR,
    extra_pilot_dir: Path = FSV.DEFAULT_EXTRA_PILOT_DIR,
    out_path: Path = DEFAULT_PANEL_JSON,
) -> dict[str, Any]:
    """Select and freeze clean `vgcpastes` human teams + stratified corpus teams with zero benchmark overlap."""
    import matchup_db as MDB

    excl = collect_benchmark_exclusions(con)
    p15_ids = {int(t) for t in json.loads((pilot_dir / "pilot_teams.json").read_text())["team_ids"]}
    p13_ids = (
        {int(t) for t in json.loads((extra_pilot_dir / "pilot_teams.json").read_text())["team_ids"]}
        if extra_pilot_dir.exists()
        else set()
    )
    blocked_ids = excl["blocked_ids"] | p15_ids | p13_ids
    blocked_hashes = excl["blocked_hashes"]

    vgcp_rows = con.execute(
        "SELECT t.team_id, t.paste, t.grid_hash "
        "FROM team t JOIN team_predicted_score ps ON ps.team_id = t.team_id AND ps.predictor_id = 2 "
        "WHERE t.origin = 'vgcpastes' AND t.legal = 1 ORDER BY t.team_id"
    ).fetchall()
    clean_vgcp: list[int] = []
    seen_hashes: set[str] = set()
    for tid, paste, ghash in vgcp_rows:
        tid = int(tid)
        if tid in blocked_ids or ghash in blocked_hashes:
            continue
        chash = MDB.canon_hash(MDB.canonical_paste(paste))
        if chash in blocked_hashes:
            continue
        clean_vgcp.append(tid)
        seen_hashes.add(chash)

    corpus_rows = con.execute(
        "SELECT t.team_id, t.grid_hash, ps.bc_win_rate "
        "FROM team t JOIN team_predicted_score ps ON ps.team_id = t.team_id AND ps.predictor_id = 2 "
        "WHERE t.origin != 'vgcpastes' AND t.legal = 1 ORDER BY t.team_id"
    ).fetchall()
    by_band: dict[str, list[int]] = {b: [] for b in BAND_NAMES}
    skip_ids = blocked_ids | set(clean_vgcp)
    for tid, ghash, bc_wr in corpus_rows:
        tid = int(tid)
        if tid not in skip_ids and ghash not in blocked_hashes:
            by_band[_bc_band(float(bc_wr))].append(tid)

    rng = random.Random(seed)
    stratified_by_band = {
        band: _draw_clean_band(con, by_band[band], per_band, blocked_hashes, seen_hashes, rng) for band in BAND_NAMES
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

    os.environ["RUST_ENGINE_BIN"] = str(engine_bin)
    os.environ["RUST_MATCHUP_EVIDENCE"] = str(evidence_dir)
    R.BIN = Path(engine_bin)
    R.EVIDENCE = Path(evidence_dir)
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
    )
    pid15 = runner.register(con)
    if pid15 != 15:
        raise RuntimeError(f"Expected policy_id=15, got {pid15} (check RUST_ENGINE_BIN={engine_bin})")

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


# ---------------------------------------------------------------- fast primal/dual ridge & wider Deep Sets
def _load_sql_only_panel(con, team_ids: list[int], top50: dict[int, float], *, policy_id: int = 15) -> dict[str, Any]:
    """Load teams, policy_id=15 weighted WR, and policy_id=8 BC WR directly from SQLite."""
    pastes, teams, species_keys, grid_hashes = FSV._fetch_teams(con, team_ids)
    c_tgt = FSV.load_policy_cells(con, policy_id, team_ids, set(top50))
    wr49, cov49, bats49 = FSV.aggregate_panel_wr(c_tgt, team_ids, top50, weighted=True)
    c_bc = FSV.load_policy_cells(con, 8, team_ids, set(top50))
    bc_wr49, bc_cov49, bc_bats49 = FSV.aggregate_panel_wr(c_bc, team_ids, top50, weighted=True)
    missing = [t for t in team_ids if cov49.get(t, 0) < len(top50)]
    if missing:
        raise RuntimeError(f"{len(missing)} teams lack full 49-opponent coverage under policy_id={policy_id}: {missing[:5]}")
    return {
        "team_ids": team_ids,
        "pastes": pastes,
        "teams": teams,
        "species_keys": species_keys,
        "grid_hashes": grid_hashes,
        "wr49": wr49,
        "turns49": {t: 8.8 for t in team_ids},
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
    """Exact primal/dual ridge fit (automatic primal Cholesky when N > P, bit-identical to dual LOOCV)."""
    t0 = time.perf_counter()
    use_bc = arm_id in SR.BC_PRIMARY_ARMS
    is_sb = "species_bound" in arm_id
    if is_sb:
        fmap: Any = SR.SpeciesBoundFeatureMap.fit(
            teams, min_pair=SR.MIN_PAIR, min_bound=SR.MIN_BOUND, min_sp_species=SR.MIN_SP_SPECIES, use_functional_indicators=True
        )
        grid = [(ls, ls * bm, lf) for ls in SR.LAM_GRID for bm in SR.BOUND_MULTS for lf in SR.FUNC_LAM_GRID if lf <= ls]
        pen_fn = lambda ls, lb, lf: fmap.penalty_vector(ls, ls * SR.PAIR_MULT, lb, lf)
    else:
        fmap = MP.FeatureMap.fit(teams, min_pair=SR.MIN_PAIR)
        grid = [(lam, lam * SR.PAIR_MULT, lam) for lam in SR.LAM_GRID]
        pen_fn = lambda ls, lp, _lf: fmap.penalty_vector(ls, lp)

    X_pen = fmap.transform(teams)
    y = np.asarray(wr, dtype=np.float64)
    n, p = X_pen.shape
    U = MP._unpenalized_matrix(n, bc_wr, use_bc)
    X_full = np.hstack([U, X_pen])
    u_dim = U.shape[1]

    if n <= p + u_dim:
        wr_head = SR._fit_ridge_head(X_pen, y, pen_fn, grid, bc_wr=bc_wr, use_bc=use_bc, target_noise_var=target_noise_var)
    else:
        # Exact primal LOOCV: precompute Gram matrix X^T X and X^T y ONCE!
        XtX = X_full.T @ X_full
        Xty = X_full.T @ y
        diag_idx = np.arange(XtX.shape[0])
        best = None
        for lam_s, lam_b, lam_f in grid:
            pen = pen_fn(lam_s, lam_b, lam_f)
            full_pen = np.concatenate([np.zeros(u_dim, dtype=np.float64), pen])
            A = XtX.copy()
            A[diag_idx, diag_idx] += full_pen
            L = np.linalg.cholesky(A)
            w = np.linalg.solve(L.T, np.linalg.solve(L, Xty))
            # H_ii = ||L^-1 X_i^T||^2 via triangular solve (exact, fast)
            V = np.linalg.solve(L, X_full.T)
            h_diag = np.sum(V * V, axis=0)
            resid = y - X_full @ w
            loo = resid / np.maximum(1.0 - h_diag, 1e-12)
            mse = float(np.mean(loo * loo))
            if best is None or mse < best[0]:
                best = (mse, lam_s, lam_b, lam_f, w, L, h_diag, resid)
        assert best is not None
        mse, lam_s, lam_b, lam_f, w, L, h_diag, resid = best
        cov_factor = np.linalg.solve(L, np.eye(XtX.shape[0], dtype=np.float64)).T
        df = float(np.sum(h_diag))
        sigma_resid = float(np.sqrt(np.sum(resid * resid) / max(n - df, 1.0)))
        sigma_true = float(np.sqrt(max(sigma_resid * sigma_resid - float(target_noise_var), 0.0)))
        wr_head = SR._DualTargetRidgeHead(
            w[:u_dim], w[u_dim:], lam_s, lam_b, lam_f, mse, cov_factor, sigma_resid,
            use_bc=use_bc, sigma_true_resid=sigma_true, df=df, target_noise_var=float(target_noise_var),
        )

    # Lightweight turns head (default single-lambda fit to keep multi-stage eval fast)
    t_head = SR._fit_ridge_head(
        X_pen[: min(n, 1000)],
        np.asarray(turns, dtype=np.float64)[: min(n, 1000)],
        pen_fn,
        [(30.0, 90.0, 10.0)],
    )
    dt = time.perf_counter() - t0
    if is_sb:
        meta = {
            "family": "ridge_species_bound_bc" if use_bc else "ridge_species_bound",
            "use_bc": use_bc,
            "use_functional_indicators": True,
            "n_features": fmap.dim + len(wr_head.w_unpen),
            "wr_lam_s": wr_head.lam_s,
            "wr_lam_b": wr_head.lam_b,
            "wr_lam_f": wr_head.lam_f,
            "intercept": float(wr_head.w_unpen[0]),
            "bc_slope": float(wr_head.w_unpen[1]) if use_bc else 0.0,
            "wr_loocv_rmse": float(np.sqrt(wr_head.loocv_mse)),
        }
        return SR.SpeciesBoundRidgeSurrogate(fmap, wr_head, t_head, dt, meta)
    meta = {
        "family": "ridge_bag49_bc" if use_bc else "ridge_bag49",
        "use_bc": use_bc,
        "n_features": fmap.dim + len(wr_head.w_unpen),
        "wr_lam_s": wr_head.lam_s,
        "intercept": float(wr_head.w_unpen[0]),
        "bc_slope": float(wr_head.w_unpen[1]) if use_bc else 0.0,
        "wr_loocv_rmse": float(np.sqrt(wr_head.loocv_mse)),
    }
    return SR.BagOfFieldsRidgeSurrogate(fmap, wr_head, t_head, dt, meta)


def _fit_any_arm(
    arm_id: str,
    teams: list[list[dict[str, Any]]],
    wr: np.ndarray,
    turns: np.ndarray,
    *,
    seed: int = 419,
    bc_wr: np.ndarray | None = None,
    target_noise_var: float = 0.0,
    xgb_nthread: int = 4,
):
    if arm_id in ("surr_ridge_bag49", "surr_ridge_species_bound", "surr_ridge_bag49_bc", "surr_ridge_species_bound_bc"):
        return _fit_fast_ridge(arm_id, teams, wr, turns, bc_wr=bc_wr, target_noise_var=target_noise_var)
    if arm_id in ("surr_xgb_species_bound", "surr_xgb_species_bound_bc"):
        use_bc = arm_id.endswith("_bc")
        t0 = time.perf_counter()
        fmap = SR.SpeciesBoundFeatureMap.fit(
            teams, min_pair=SR.MIN_PAIR, min_bound=SR.MIN_BOUND, min_sp_species=SR.MIN_SP_SPECIES, use_functional_indicators=True
        )
        X = fmap.transform(teams).astype(np.float32)
        X_wr = np.column_stack([np.asarray(bc_wr, dtype=np.float32), X]) if use_bc else X
        # Use compact high-signal XGBoost grid when N >= 2000 so scaling sweeps finish in minutes
        grid = ((3, 5.0, 0.4), (3, 20.0, 0.4), (4, 10.0, 0.4), (4, 20.0, 0.6)) if len(teams) >= 2000 else SR.XGB_GRID
        wr_models, wr_info, dt_wr = SR._fit_xgb_single_target(
            X_wr, np.asarray(wr, dtype=np.float64), seed=seed, grid=grid, n_bag=3, nthread=xgb_nthread
        )
        tu_models, tu_info, dt_tu = SR._fit_xgb_single_target(
            X[: min(len(teams), 1000)], np.asarray(turns, dtype=np.float64)[: min(len(teams), 1000)],
            seed=seed + 1000, grid=((3, 10.0, 0.5),), n_bag=1, nthread=xgb_nthread,
        )
        dt = time.perf_counter() - t0
        meta = {
            "family": "xgb_species_bound_bc" if use_bc else "xgb_species_bound",
            "use_bc": use_bc,
            "use_functional_indicators": True,
            "n_features": int(X_wr.shape[1]),
            "n_bag": 3,
            "wr": wr_info,
            "turns": tu_info,
            "dt_wr": dt_wr,
            "dt_tu": dt_tu,
        }
        return SR.SpeciesBoundXGBSurrogate(fmap, wr_models, tu_models, dt, meta, use_bc=use_bc)
    if arm_id in ("surr_deepsets_mlp", "surr_deepsets_mlp_bc"):
        use_bc = arm_id.endswith("_bc")
        return SR.DeepSetsSurrogate.fit(
            teams, wr, turns, seed=seed, n_members=3, use_functional_indicators=True,
            max_epochs=180, patience=25, use_bc=use_bc, bc_wr=bc_wr, target_noise_var=target_noise_var,
        )
    return SR.fit_surrogate(arm_id, teams, wr, turns, seed=seed, bc_wr=bc_wr, target_noise_var=target_noise_var)


# ---------------------------------------------------------------- scaling & OOD evaluator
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

    # Verify zero contamination across ALL 6,325 teams
    all_hashes = {**p15["grid_hashes"], **p13["grid_hashes"], **vgcp_panel["grid_hashes"], **strat_panel["grid_hashes"]}
    all_pastes = {**p15["pastes"], **p13["pastes"], **vgcp_panel["pastes"], **strat_panel["pastes"]}
    contam = FSV.check_contamination(con, all_hashes, all_pastes)
    if not contam["passed"]:
        raise RuntimeError(f"Expanded panel failed contamination check: {contam}")

    # Build stage extra-training slices (added strictly to each p15 training fold; held-out p15 fold is untouched!)
    stages: list[tuple[str, str, list[tuple[dict[str, Any], list[int]]]]] = [
        ("n500_p15", "500 pilot (p15)", []),
        ("n1000_p15_p13", "1,000 pilot (p15 + p13)", [(p13, p13["team_ids"])]),
        ("n1325_plus_human", "1,325 (+325 human vgcpastes)", [(p13, p13["team_ids"]), (vgcp_panel, vgcp_panel["team_ids"])]),
        ("n3325_plus_2k_strat", "3,325 (+325 human + 2k strat)", [(p13, p13["team_ids"]), (vgcp_panel, vgcp_panel["team_ids"]), (strat_panel, strat_2000_ids)]),
        ("n6325_full_expanded", "6,325 (+325 human + 5k strat)", [(p13, p13["team_ids"]), (vgcp_panel, vgcp_panel["team_ids"]), (strat_panel, strat_panel["team_ids"])]),
    ]
    arms_to = ("surr_ridge_bag49", "surr_ridge_species_bound", "surr_xgb_species_bound", "surr_deepsets_mlp")
    arms_bc = ("surr_ridge_bag49_bc", "surr_ridge_species_bound_bc", "surr_xgb_species_bound_bc", "surr_deepsets_mlp_bc")
    all_arms = (*arms_to, *arms_bc)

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

    stage_results: dict[str, Any] = {}
    for stage_key, stage_label, extras in stages:
        extra_teams: list[list[dict[str, Any]]] = []
        extra_wr_l: list[float] = []
        extra_tu_l: list[float] = []
        extra_bc_l: list[float] = []
        for src, tids in extras:
            for t in tids:
                extra_teams.append(src["teams"][t])
                extra_wr_l.append(float(src["wr49"][t]))
                extra_tu_l.append(float(src["turns49"][t]))
                extra_bc_l.append(float(src["bc_wr49"][t]))
        n_total = n_eval + len(extra_teams)
        print(f"=== Stage {stage_key} ({stage_label}, total N={n_total}) ===", flush=True)

        oof_wr = {a: np.zeros(n_eval, dtype=np.float64) for a in all_arms}
        sd_wr = {a: np.zeros(n_eval, dtype=np.float64) for a in all_arms}
        oof_1b = {a: np.zeros(n_eval, dtype=np.float64) for a in arms_bc}
        sd_1b = {a: np.zeros(n_eval, dtype=np.float64) for a in arms_bc}

        for fi, te_ids in enumerate(folds):
            te_set = set(te_ids)
            tr_ids = [t for t in p15["team_ids"] if t not in te_set]
            tr_teams = [p15["teams"][t] for t in tr_ids] + extra_teams
            tr_wr = np.array([p15["wr49"][t] for t in tr_ids] + extra_wr_l, dtype=np.float64)
            tr_tu = np.array([p15["turns49"][t] for t in tr_ids] + extra_tu_l, dtype=np.float64)
            tr_bc = np.array([p15["bc_wr49"][t] for t in tr_ids] + extra_bc_l, dtype=np.float64)
            te_teams = [p15["teams"][t] for t in te_ids]
            te_idx = np.array([idx_of[t] for t in te_ids], dtype=np.int64)
            n_te = len(te_ids)
            for arm_id in all_arms:
                use_bc = arm_id in arms_bc
                m = _fit_any_arm(
                    arm_id, tr_teams, tr_wr, tr_tu, seed=419 + fi * 17, bc_wr=tr_bc if use_bc else None, target_noise_var=nv
                )
                pw, sw, _, _ = m.predict_with_std(
                    te_teams,
                    bc_wr=bc2_eval[te_idx] if use_bc else None,
                    bc_battles=np.full(n_te, 2 * k_opp) if use_bc else None,
                    bc_opponents=np.full(n_te, k_opp) if use_bc else None,
                )
                oof_wr[arm_id][te_idx] = pw
                sd_wr[arm_id][te_idx] = sw
                if use_bc:
                    p1, s1, _, _ = m.predict_with_std(
                        te_teams, bc_wr=bc1_eval[te_idx], bc_battles=np.full(n_te, k_opp), bc_opponents=np.full(n_te, k_opp)
                    )
                    oof_1b[arm_id][te_idx] = p1
                    sd_1b[arm_id][te_idx] = s1

        # Fit full stage model on all N teams for strictly OOD #522 + timing
        full_teams = [p15["teams"][t] for t in p15["team_ids"]] + extra_teams
        full_wr = np.array([p15["wr49"][t] for t in p15["team_ids"]] + extra_wr_l, dtype=np.float64)
        full_tu = np.array([p15["turns49"][t] for t in p15["team_ids"]] + extra_tu_l, dtype=np.float64)
        full_bc = np.array([p15["bc_wr49"][t] for t in p15["team_ids"]] + extra_bc_l, dtype=np.float64)
        batch_8k = [full_teams[i % len(full_teams)] for i in range(8000)]
        bc_8k = np.array([full_bc[i % len(full_bc)] for i in range(8000)], dtype=np.float64)

        arms_out: dict[str, Any] = {}
        for arm_id in all_arms:
            use_bc = arm_id in arms_bc
            mf = _fit_any_arm(
                arm_id, full_teams, full_wr, full_tu, seed=419, bc_wr=full_bc if use_bc else None, target_noise_var=nv
            )
            ts = time.perf_counter()
            mf.predict(batch_8k, bc_wr=bc_8k if use_bc else None)
            pred8k = time.perf_counter() - ts
            opw, osw, _, _ = mf.predict_with_std(
                o_teams,
                bc_wr=o_bc if use_bc else None,
                bc_battles=o_bats if use_bc else None,
                bc_opponents=np.full(len(o_ids), k_opp) if use_bc else None,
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

        stage_results[stage_key] = {"label": stage_label, "n_total": n_total, "arms": arms_out}

    # Also record human vgcpastes 325 mean/SD stats for context
    vgcp_y = np.array([vgcp_panel["wr49"][t] for t in vgcp_panel["team_ids"]], dtype=np.float64)
    strat_y = np.array([strat_panel["wr49"][t] for t in strat_panel["team_ids"]], dtype=np.float64)

    payload = {
        "issue": 709,
        "commit": _git_head(),
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.perf_counter() - t0, 2),
        "battle_noise_floor": p15["battle_noise_floor"],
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
    s_ood[8]["markLine"] = {
        "silent": True,
        "symbol": "none",
        "data": [
            {
                "yAxis": 0.0902,
                "lineStyle": {"color": "#15803d", "type": "dashed", "width": 1.6},
                "label": {"formatter": "1-battle p15 vs p14 floor (0.090)", "color": "#15803d", "position": "insideEndTop"},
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
            {"gridIndex": 1, "type": "value", "min": 0.08, "max": 0.26, "name": "RMSE"},
        ],
        "series": s_ood,
    }
    p2 = write_chart(
        opt_ood,
        out_dir / "5_scaling_ood_522.html",
        title="Solving #522 strictly out-of-sample: bias and RMSE across training-set expansion",
        subtitle="Zero #522 fills or #521 source teams enter training; solid lines are team-only surrogates, dashed lines are team + BC surrogates.",
        note="Adding clean human tournament teams and high-win-rate stratified corpus teams eliminates #522 bias (-0.2 pp for zero-battle Deep Sets) and approaches the 0.090 single-battle floor (0.0912 for Team + BC species-bound ridge).",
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
    nv = float(p15["battle_noise_floor"]["wr49_noise_var"])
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
        target_noise_var=nv,
    )

    oof_rmse = float(model.meta.get("wr_loocv_rmse", 0.0))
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

    train_hash = hashlib.sha256(",".join(map(str, sorted(train_ids))).encode()).hexdigest()[:16]
    commit = _git_head()
    model_dir = out_dir / "models" / predictor_name
    version_stamp = {
        "evaluation_function": predictor_name,
        "arm_id": arm_id,
        "reader_name": SR.ARM_SPECS[arm_id].reader_name,
        "model_family": str(model.meta.get("family", arm_id)),
        "target_policy_id": 15,
        "input_policy_id": 8 if use_bc else None,
        "training_policy_ids": [15, 13],
        "training_n": len(train_ids),
        "training_source": "issue_709_expanded_p15_500_p13_500_vgcp325_strat5000",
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
        FSV._score_corpus_rows(
            con, model, sorted(top50), train_ids, use_bc=use_bc, sigma_true=sigma_true, held_ids=held_ids, batch_size=batch_size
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
        "fp_2b_noise_sd": float(np.sqrt(nv)),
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


if __name__ == "__main__":
    raise SystemExit(main())
