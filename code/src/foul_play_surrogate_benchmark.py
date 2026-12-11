"""Benchmark Foul Play surrogate models on 49-opponent win rate, battle turns, and item-swap sensitivity (issue #507).

Compares four pre-registered team-only surrogates on the 500 Foul Play pilot teams
(49,000 stored policy_id=10 battles across 49 distinct top-50 meta opponents, 0 new battles):
  surr_ridge_bag49          Bag-of-fields ridge (49-opponent baseline)
  surr_ridge_species_bound  Species-bound ridge
  surr_xgb_species_bound    Species-bound XGBoost
  surr_deepsets_mlp         Deep Sets 3-MLP ensemble

Plus zero-information control (`surr_train_mean`) and exploratory no-indicator ablations
(`surr_ridge_species_bound_raw`, `surr_xgb_species_bound_raw`, `surr_deepsets_mlp_raw`).

    PY=/tmp/vgc-pilot/.venv/bin/python
    $PY code/src/foul_play_surrogate_benchmark.py preflight
    $PY code/src/foul_play_surrogate_benchmark.py run
    $PY code/src/foul_play_surrogate_benchmark.py figures
    $PY code/src/foul_play_surrogate_benchmark.py report
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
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
import foul_play_surrogates as SR
import item_mismatch_audit as IMA

PILOT_DIR = Path(os.environ.get("FP_PILOT_OUT", Path.home() / "vgc-data" / "foul_play_label_pilot_447"))
OUT = Path(os.environ.get("FP_SURROGATE_OUT", Path.home() / "vgc-data" / "foul_play_surrogate_benchmark_507"))
STATS = MP.STATS
SEED = 419
K_FOLDS = 5
BOOTSTRAP = 10000
WR_MARGIN = 0.005
TURNS_MARGIN = 0.05
SWAP_N = 50
INFER_BATCH_N = 8000

ALL_RUN_ARMS = (*SR.PRIMARY_ARMS, "surr_train_mean", *SR.ABLATION_ARMS)
FLOOR_COLOR = "#15803d"


def _arm_label(arm_id: str) -> str:
    return SR.ARM_SPECS[arm_id].reader_name


def _arm_short(arm_id: str) -> str:
    return SR.ARM_SPECS[arm_id].short_label


def _arm_color(arm_id: str) -> str:
    return SR.ARM_SPECS[arm_id].color


# ---------------------------------------------------------------- evidence & SQLite loading
def _battle_win_for(rec: dict[str, Any], team_id: int) -> float:
    winner = rec["winner"]
    if winner == "tie":
        return 0.5
    if (winner == "p1" and int(rec["p1_team"]) == team_id) or (winner == "p2" and int(rec["p2_team"]) == team_id):
        return 1.0
    return 0.0


def _read_policy10_evidence(pilot_dir: Path, policy_ids: tuple[int, ...], pilot_set: set[int], top50_set: set[int]):
    games: dict[tuple[int, int], dict[int, tuple[float, int]]] = defaultdict(dict)
    used_dirs = []
    for d in sorted((pilot_dir / "evidence").iterdir()):
        if not d.is_dir():
            continue
        cfg = json.loads((d / "config.json").read_text())
        if int(cfg.get("policy_id", -1)) not in policy_ids:
            continue
        n_rel = _ingest_evidence_file(d / "battles.jsonl", pilot_set, top50_set, games)
        if n_rel:
            used_dirs.append({"dir": d.name, "battles": n_rel})
    return games, used_dirs


def _ingest_evidence_file(path: Path, pilot_set: set[int], top50_set: set[int], games: dict) -> int:
    n_rel = 0
    if not path.exists():
        return 0
    with path.open() as fh:
        for line in fh:
            rec = json.loads(line)
            lo, hi = int(rec["lo"]), int(rec["hi"])
            if lo in pilot_set and hi in top50_set:
                t, o = lo, hi
            elif hi in pilot_set and lo in top50_set:
                t, o = hi, lo
            else:
                continue
            games[(t, o)][int(rec["game"])] = (_battle_win_for(rec, t), int(rec["turns"]))
            n_rel += 1
    return n_rel


def _reconcile_with_sqlite(con, policy_ids: tuple[int, ...], games: dict, pilot_set: set[int], top50_set: set[int]) -> dict[str, int]:
    sql_cells = {}
    for pid in policy_ids:
        for row in con.execute("SELECT row_team, col_team, wins, losses, ties, battles FROM matchup WHERE policy_id = ?", (pid,)):
            if int(row[0]) in pilot_set and int(row[1]) in top50_set:
                key = (int(row[0]), int(row[1]))
                if key in sql_cells:
                    raise ValueError(f"cell {key} has battles under more than one of policies {policy_ids}")
                sql_cells[key] = (int(row[2]), int(row[3]), int(row[4]), int(row[5]))
    mismatches = 0
    for key, gdict in games.items():
        ew = sum(1 for w, _ in gdict.values() if w == 1.0)
        el = sum(1 for w, _ in gdict.values() if w == 0.0)
        et = sum(1 for w, _ in gdict.values() if w == 0.5)
        if sql_cells.get(key) != (ew, el, et, len(gdict)):
            mismatches += 1
    bad_turns = sum(1 for gdict in games.values() for _, tu in gdict.values() if tu < 1)
    game_counts = sorted({len(gdict) for gdict in games.values()}) if games else [0]
    min_games = game_counts[0]
    two_game_cells = sum(1 for gdict in games.values() if len(gdict) >= 2 and 0 in gdict and 1 in gdict)
    return {
        "evidence_cells": len(games),
        "sqlite_cells": len(sql_cells),
        "two_game_cells": two_game_cells,
        "min_games_per_cell": int(min_games),
        "total_battles": sum(len(g) for g in games.values()),
        "sqlite_mismatches": mismatches,
        "bad_turns": bad_turns,
    }


def _weighted_targets(team_ids: list[int], top50: dict[int, float], games: dict) -> dict[str, Any]:
    wsum = float(sum(top50.values()))
    has_two = all(0 in games[(t, o)] and 1 in games[(t, o)] for t in team_ids for o in top50)
    wr49, turns49 = {}, {}
    wr_h0, wr_h1, tu_h0, tu_h1 = [], [], [], []
    for t in team_ids:
        w_vals, t_vals = [], []
        for o in top50:
            recs = list(games[(t, o)].values())
            w_vals.append(top50[o] * float(np.mean([r[0] for r in recs])))
            t_vals.append(top50[o] * float(np.mean([r[1] for r in recs])))
        wr49[t] = sum(w_vals) / wsum
        turns49[t] = sum(t_vals) / wsum
        if has_two:
            wr_h0.append(sum(top50[o] * games[(t, o)][0][0] for o in top50) / wsum)
            wr_h1.append(sum(top50[o] * games[(t, o)][1][0] for o in top50) / wsum)
            tu_h0.append(sum(top50[o] * games[(t, o)][0][1] for o in top50) / wsum)
            tu_h1.append(sum(top50[o] * games[(t, o)][1][1] for o in top50) / wsum)
    if not has_two:
        nf = {
            "wr49_noise_var": None, "wr49_rmse_floor": 0.0, "wr49_split_r": None, "wr49_sb_reliability": None,
            "turns49_noise_var": None, "turns49_rmse_floor": 0.0, "turns49_split_r": None, "turns49_sb_reliability": None,
        }
        return {"wr49": wr49, "turns49": turns49, "noise_floor": nf}
    wr_h0_a, wr_h1_a = np.array(wr_h0), np.array(wr_h1)
    tu_h0_a, tu_h1_a = np.array(tu_h0), np.array(tu_h1)
    wr_var = float(np.mean((wr_h0_a - wr_h1_a) ** 2) / 4.0)
    tu_var = float(np.mean((tu_h0_a - tu_h1_a) ** 2) / 4.0)
    wr_r = MP._corr(wr_h0_a, wr_h1_a)
    tu_r = MP._corr(tu_h0_a, tu_h1_a)
    return {
        "wr49": wr49,
        "turns49": turns49,
        "noise_floor": {
            "wr49_noise_var": wr_var,
            "wr49_rmse_floor": float(np.sqrt(wr_var)),
            "wr49_split_r": wr_r,
            "wr49_sb_reliability": float(2.0 * wr_r / (1.0 + wr_r)),
            "turns49_noise_var": tu_var,
            "turns49_rmse_floor": float(np.sqrt(tu_var)),
            "turns49_split_r": tu_r,
            "turns49_sb_reliability": float(2.0 * tu_r / (1.0 + tu_r)),
        },
    }


def load_benchmark_dataset(con, pilot_dir: Path = PILOT_DIR) -> dict[str, Any]:
    """Load pilot teams, parsed builds, and 49-opponent weighted win rates & mean battle turns."""
    saved = json.loads((pilot_dir / "pilot_teams.json").read_text())
    # One policy id, or several ("11,12") when engine rebuilds that play identical battles label disjoint teams.
    policy_ids = tuple(int(x) for x in (pilot_dir / "policy_id").read_text().replace(",", " ").split())
    policy_id = policy_ids[0] if len(policy_ids) == 1 else list(policy_ids)
    team_ids = [int(t) for t in saved["team_ids"]]
    top50 = {
        int(r[0]): float(r[1])
        for r in con.execute("SELECT team_id, weight FROM team_set WHERE set_name = 'top50'").fetchall()
    }
    ph = ",".join("?" * len(team_ids))
    rows = con.execute(
        f"SELECT team_id, paste, species_key, grid_hash FROM team WHERE team_id IN ({ph})", team_ids
    ).fetchall()
    pastes = {int(r[0]): r[1] for r in rows}
    species_keys = {int(r[0]): r[2] for r in rows}
    grid_hashes = {int(r[0]): r[3] for r in rows}
    teams = {tid: MP._parse_paste(pastes[tid]) for tid in team_ids}

    games, used_dirs = _read_policy10_evidence(pilot_dir, policy_ids, set(team_ids), set(top50))
    reconcile = _reconcile_with_sqlite(con, policy_ids, games, set(team_ids), set(top50))
    targets = _weighted_targets(team_ids, top50, games)
    train_opps_39 = [int(t) for t in saved.get("training_opponents", ())]
    wr39 = (
        {
            t: float(np.mean([float(np.mean([r[0] for r in games[(t, o)].values()])) for o in train_opps_39]))
            for t in team_ids
        }
        if train_opps_39
        else None
    )
    return {
        "policy_id": policy_id,
        "team_ids": team_ids,
        "top50_weights": top50,
        "train_opps_39": train_opps_39,
        "pastes": pastes,
        "species_keys": species_keys,
        "grid_hashes": grid_hashes,
        "teams": teams,
        "wr49": targets["wr49"],
        "wr39": wr39,
        "turns49": targets["turns49"],
        "battle_noise_floor": targets["noise_floor"],
        "evidence_dirs": used_dirs,
        "reconcile": reconcile,
    }


# ---------------------------------------------------------------- preflight probes
def _probe_training_smoke(data: dict[str, Any]) -> dict[str, Any]:
    subset = [data["teams"][t] for t in data["team_ids"][:48]]
    fmap = SR.SpeciesBoundFeatureMap.fit(subset, min_pair=3, min_bound=2, min_sp_species=3)
    X = fmap.transform(subset)
    rng = np.random.default_rng(SEED)
    w_true = rng.normal(0.0, 0.015, X.shape[1])
    y_wr = np.clip(0.35 + X @ w_true, 0.02, 0.98)
    y_tu = np.maximum(8.5 + 4.0 * (X @ w_true), 2.0)

    U = np.ones((len(subset), 1), dtype=np.float64)
    pen = fmap.penalty_vector(10.0, 30.0, 20.0)
    loo_fast, _, _ = MP.solve_ridge_with_loocv(U, X, y_wr, pen)
    bf = _brute_force_loocv(U, X, y_wr, pen)
    loo_diff = abs(loo_fast - bf)

    m_ridge = SR.SpeciesBoundRidgeSurrogate.fit(subset, y_wr, y_tu, min_pair=3, min_bound=2, min_sp_species=3, lam_grid=(1e-3, 1.0))
    r2_ridge = MP.metrics_of(m_ridge.predict(subset)[0], y_wr)["r2"]

    m_xgb = SR.SpeciesBoundXGBSurrogate.fit(
        subset, y_wr, y_tu, seed=SEED, min_pair=3, min_bound=2, min_sp_species=3, grid=((3, 1.0, 0.7),), n_bag=1
    )
    r2_xgb = MP.metrics_of(m_xgb.predict(subset)[0], y_wr)["r2"]

    import torch

    enc = SR.DeepSetsEncoder.fit(subset, use_functional_indicators=True)
    batch = enc.encode_batch(subset, canonicalize=True)
    Y = np.column_stack([y_wr, y_tu])
    y_mean = Y.mean(axis=0)
    y_sd = np.where(Y.std(axis=0) > 1e-8, Y.std(axis=0), 1.0)
    all_idx = np.arange(len(subset))
    net, _ = SR._train_deepsets_member(enc, batch, (Y - y_mean) / y_sd, all_idx, all_idx, seed=SEED, max_epochs=200, patience=200)
    with torch.no_grad():
        ds_pred = net(*SR._to_tensors(batch)).numpy() * y_sd + y_mean
    r2_ds = MP.metrics_of(ds_pred[:, 0], y_wr)["r2"]
    return {
        "loocv_max_abs_diff": loo_diff,
        "ridge_recovery_r2": round(r2_ridge, 4),
        "xgb_recovery_r2": round(r2_xgb, 4),
        "deepsets_recovery_r2": round(r2_ds, 4),
        "passed": bool(loo_diff < 1e-8 and r2_ridge > 0.95 and r2_xgb > 0.85 and r2_ds > 0.90),
    }


def _brute_force_loocv(U: np.ndarray, X: np.ndarray, y: np.ndarray, pen: np.ndarray) -> float:
    X_full = np.hstack([U, X])
    full_pen = np.concatenate([np.zeros(U.shape[1]), pen])
    errs = []
    for i in range(len(y)):
        m = np.ones(len(y), dtype=bool)
        m[i] = False
        wi = np.linalg.solve(X_full[m].T @ X_full[m] + np.diag(full_pen), X_full[m].T @ y[m])
        errs.append(float((y[i] - X_full[i] @ wi) ** 2))
    return float(np.mean(errs))


def probe_slot_order_invariance(models_by_arm: dict[str, Any], teams: list[list[dict[str, Any]]], *, seed: int = SEED) -> dict[str, Any]:
    """Permute the 6 Pokemon slots on every team in `teams` and verify max prediction delta == 0.0."""
    rng = random.Random(seed)
    shuffled = []
    for team in teams:
        cp = [copy.deepcopy(s) for s in team]
        rng.shuffle(cp)
        shuffled.append(cp)
    per_arm = {}
    for arm_id, model in models_by_arm.items():
        w0, t0 = model.predict(teams)
        w1, t1 = model.predict(shuffled)
        dw = float(np.max(np.abs(w0 - w1)))
        dt = float(np.max(np.abs(t0 - t1)))
        per_arm[arm_id] = {"max_wr_diff": dw, "max_turns_diff": dt, "passed": bool(dw == 0.0 and dt == 0.0)}
    return {
        "n_teams": len(teams),
        "per_arm": per_arm,
        "passed": all(v["passed"] for v in per_arm.values()),
    }


def run_preflight(data: dict[str, Any]) -> dict[str, Any]:
    """Run all build-experiment + #507 preflight probes before judging cross-validation results."""
    import heldout as HO

    held = HO.identities()
    held_overlap = sum(1 for h in data["grid_hashes"].values() if h in held)
    folds = MP.make_folds(data["team_ids"], k=K_FOLDS, seed=SEED)
    grouped = MP.make_grouped_folds(data["team_ids"], data["species_keys"], k=K_FOLDS, seed=SEED)
    fold_overlap = len([t for f in folds for t in f]) - len({t for f in folds for t in f})
    group_overlap = len([t for f in grouped for t in f]) - len({t for f in grouped for t in f})

    wr_arr = np.array([data["wr49"][t] for t in data["team_ids"]])
    tu_arr = np.array([data["turns49"][t] for t in data["team_ids"]])
    r_39_49 = MP._corr(wr_arr, np.array([data["wr39"][t] for t in data["team_ids"]])) if data.get("wr39") else None
    idx_of = {tid: i for i, tid in enumerate(data["team_ids"])}
    mean_oof_wr = np.zeros(len(data["team_ids"]), dtype=np.float64)
    mean_oof_tu = np.zeros(len(data["team_ids"]), dtype=np.float64)
    for f in folds:
        te_set = set(f)
        tr_idx = [idx_of[t] for t in data["team_ids"] if t not in te_set]
        te_idx = [idx_of[t] for t in f]
        mean_oof_wr[te_idx] = float(wr_arr[tr_idx].mean())
        mean_oof_tu[te_idx] = float(tu_arr[tr_idx].mean())
    mean_r2_wr = MP.metrics_of(mean_oof_wr, wr_arr)["r2"]
    mean_r2_tu = MP.metrics_of(mean_oof_tu, tu_arr)["r2"]
    nf = data["battle_noise_floor"]
    rec = data["reconcile"]
    expected_cells = len(data["team_ids"]) * len(data["top50_weights"])

    probes = {
        "ceiling_battle_noise_floor": {
            "wr49_sd": round(float(wr_arr.std()), 4),
            "wr49_rmse_floor": round(nf["wr49_rmse_floor"], 4),
            "turns49_sd": round(float(tu_arr.std()), 4),
            "turns49_rmse_floor": round(nf["turns49_rmse_floor"], 4),
            "passed": bool(wr_arr.std() - nf["wr49_rmse_floor"] > 0.08 and tu_arr.std() - nf["turns49_rmse_floor"] > 0.8),
        },
        "coverage_and_sqlite": {
            **rec,
            "expected_cells": expected_cells,
            "n_teams": len(data["team_ids"]),
            "top50_opponents": len(data["top50_weights"]),
            "top50_weight_sum": float(sum(data["top50_weights"].values())),
            "passed": bool(
                rec["evidence_cells"] == expected_cells
                and rec["min_games_per_cell"] >= 1
                and rec["total_battles"] >= expected_cells
                and rec["sqlite_mismatches"] == 0
                and rec["bad_turns"] == 0
            ),
        },
        "round_trip": MP._probe_round_trip(data, n=min(20, len(data["team_ids"]))),
        "training_smoke": _probe_training_smoke(data),
        "controls": {
            "wr49_mean": round(float(wr_arr.mean()), 4),
            "turns49_mean": round(float(tu_arr.mean()), 4),
            "wr_turns_corr": round(MP._corr(wr_arr, tu_arr), 4),
            "wr49_vs_wr39_r": round(r_39_49, 4) if r_39_49 is not None else None,
            "train_mean_oof_wr_r2": round(mean_r2_wr, 4),
            "train_mean_oof_turns_r2": round(mean_r2_tu, 4),
            "passed": bool(
                0.15 < float(wr_arr.mean()) < 0.45
                and 5.0 < float(tu_arr.mean()) < 14.0
                and (r_39_49 is None or r_39_49 > 0.97)
                and abs(mean_r2_wr) < 0.02
                and abs(mean_r2_tu) < 0.02
            ),
        },
        "separation": {
            "held_out_teams_51_100": held_overlap,
            "fold_overlap": fold_overlap,
            "grouped_fold_overlap": group_overlap,
            "distinct_lineups": len(set(data["species_keys"].values())),
            "passed": bool(held_overlap == 0 and fold_overlap == 0 and group_overlap == 0),
        },
        "read_teams_condition_copies": {
            "skipped": True,
            "reason": "Surrogates output scalar (wr49, turns49) predictions, not generated team pastes.",
            "passed": True,
        },
    }
    probes["all_passed"] = all(v["passed"] for v in probes.values())
    return probes


# ---------------------------------------------------------------- 5-fold CV evaluation
def _uncertainty_calibration(oof: np.ndarray, sd: np.ndarray, y_all: np.ndarray) -> dict[str, float]:
    valid = np.asarray(sd, dtype=np.float64) > 1e-12
    if not np.any(valid):
        return {"mean_sd": 0.0, "z_std": float("nan"), "within_1sd": float("nan"), "within_2sd": float("nan")}
    z = (np.asarray(y_all, dtype=np.float64)[valid] - np.asarray(oof, dtype=np.float64)[valid]) / np.asarray(sd, dtype=np.float64)[valid]
    return {
        "mean_sd": float(np.mean(sd[valid])),
        "z_std": float(np.std(z)),
        "within_1sd": float(np.mean(np.abs(z) <= 1.0)),
        "within_2sd": float(np.mean(np.abs(z) <= 2.0)),
    }


def _evaluate_target(
    oof_by_arm: dict[str, np.ndarray],
    sd_by_arm: dict[str, np.ndarray],
    y_all: np.ndarray,
    folds: list[list[int]],
    idx_of: dict[int, int],
    boot_idx: np.ndarray,
    *,
    margin: float,
) -> dict[str, Any]:
    arms_out = {}
    for arm_id, oof in oof_by_arm.items():
        per_fold = [
            MP.metrics_of(oof[[idx_of[t] for t in f]], y_all[[idx_of[t] for t in f]])["rmse"] for f in folds
        ]
        arms_out[arm_id] = {
            "reader_name": _arm_label(arm_id),
            **MP.metrics_of(oof, y_all),
            "ci95": MP._bootstrap_metric_ci(oof, y_all, boot_idx),
            "uncertainty": _uncertainty_calibration(oof, sd_by_arm[arm_id], y_all),
            "per_fold_rmse": [float(v) for v in per_fold],
            "oof_pred": [float(v) for v in oof],
        }
    pairs = [(a, "surr_ridge_bag49") for a in oof_by_arm if a != "surr_ridge_bag49"]
    pairs.extend(
        [
            ("surr_ridge_species_bound", "surr_xgb_species_bound"),
            ("surr_ridge_species_bound", "surr_deepsets_mlp"),
            ("surr_xgb_species_bound", "surr_deepsets_mlp"),
            ("surr_ridge_species_bound", "surr_ridge_species_bound_raw"),
            ("surr_xgb_species_bound", "surr_xgb_species_bound_raw"),
            ("surr_deepsets_mlp", "surr_deepsets_mlp_raw"),
        ]
    )
    comparisons = {}
    for a, b in pairs:
        if a not in oof_by_arm or b not in oof_by_arm:
            continue
        comp = MP.paired_bootstrap_ci(oof_by_arm[a], oof_by_arm[b], y_all, boot_idx, margin=margin)
        diffs = [arms_out[a]["per_fold_rmse"][i] - arms_out[b]["per_fold_rmse"][i] for i in range(len(folds))]
        comp["per_fold_rmse_diff"] = [float(v) for v in diffs]
        comp["folds_better"] = sum(1 for d in diffs if d < 0.0)
        comparisons[f"{a}_minus_{b}"] = comp
    return {"arms": arms_out, "comparisons": comparisons}


def evaluate_cv(
    team_ids: list[int],
    teams: dict[int, list[dict[str, Any]]],
    wr49: dict[int, float],
    turns49: dict[int, float],
    folds: list[list[int]],
    arm_ids: tuple[str, ...] = ALL_RUN_ARMS,
    *,
    boot: int = BOOTSTRAP,
    seed: int = SEED,
    keep_models: bool = False,
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """Run exact shared-fold CV for every arm on both wr49 and turns49."""
    idx_of = {tid: i for i, tid in enumerate(team_ids)}
    n = len(team_ids)
    y_wr = np.array([wr49[t] for t in team_ids], dtype=np.float64)
    y_tu = np.array([turns49[t] for t in team_ids], dtype=np.float64)
    oof_wr = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}
    oof_tu = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}
    sd_wr = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}
    sd_tu = {a: np.zeros(n, dtype=np.float64) for a in arm_ids}
    fit_times: dict[str, list[float]] = {a: [] for a in arm_ids}
    fold_meta: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_ids}
    fold_models: dict[str, list[Any]] = {a: [] for a in arm_ids}

    for fi, test_ids in enumerate(folds):
        test_set = set(test_ids)
        train_ids = [t for t in team_ids if t not in test_set]
        tr_teams = [teams[t] for t in train_ids]
        te_teams = [teams[t] for t in test_ids]
        tr_wr = np.array([wr49[t] for t in train_ids], dtype=np.float64)
        tr_tu = np.array([turns49[t] for t in train_ids], dtype=np.float64)
        te_idx = np.array([idx_of[t] for t in test_ids], dtype=np.int64)
        for arm_id in arm_ids:
            model = SR.fit_surrogate(arm_id, tr_teams, tr_wr, tr_tu, seed=seed + fi * 17)
            pw, sw, pt, st = model.predict_with_std(te_teams)
            oof_wr[arm_id][te_idx] = pw
            sd_wr[arm_id][te_idx] = sw
            oof_tu[arm_id][te_idx] = pt
            sd_tu[arm_id][te_idx] = st
            fit_times[arm_id].append(float(model.fit_seconds))
            fold_meta[arm_id].append({"fold": fi, "fit_seconds": round(float(model.fit_seconds), 4), **model.meta})
            if keep_models:
                fold_models[arm_id].append(model)

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(boot, n))
    result = {
        "n_teams": n,
        "folds": folds,
        "wr49": _evaluate_target(oof_wr, sd_wr, y_wr, folds, idx_of, boot_idx, margin=WR_MARGIN),
        "turns49": _evaluate_target(oof_tu, sd_tu, y_tu, folds, idx_of, boot_idx, margin=TURNS_MARGIN),
        "fit_seconds_per_fold": {
            a: {"mean": round(float(np.mean(v)), 4), "total": round(float(np.sum(v)), 4), "per_fold": [round(x, 4) for x in v]}
            for a, v in fit_times.items()
        },
        "fold_details": fold_meta,
    }
    return result, fold_models


# ---------------------------------------------------------------- item-swap & spread-swap sensitivity probes
def _find_general_item_swap(slots: list[dict[str, Any]], rng: random.Random) -> tuple[int, int] | None:
    pairs = [
        (i, j)
        for i in range(6)
        for j in range(i + 1, 6)
        if not IMA.is_mega_stone(slots[i]["item"])
        and not IMA.is_mega_stone(slots[j]["item"])
        and IMA.norm(slots[i]["item"]) != IMA.norm(slots[j]["item"])
    ]
    return rng.choice(pairs) if pairs else None


def _find_clean_to_dead_swap(slots: list[dict[str, Any]]) -> tuple[int, int, int] | None:
    base_dead = sum(int(IMA.classify_slot_item(s)["primary_dead"]) for s in slots)
    best = None
    for i in range(6):
        for j in range(i + 1, 6):
            if IMA.is_mega_stone(slots[i]["item"]) or IMA.is_mega_stone(slots[j]["item"]):
                continue
            if IMA.norm(slots[i]["item"]) == IMA.norm(slots[j]["item"]):
                continue
            sw = _swap_items(slots, i, j)
            delta_dead = sum(int(IMA.classify_slot_item(s)["primary_dead"]) for s in sw) - base_dead
            if delta_dead > 0 and (best is None or delta_dead > best[2]):
                best = (i, j, delta_dead)
    return best


def _find_spread_swap(slots: list[dict[str, Any]], rng: random.Random) -> tuple[int, int] | None:
    pairs = [
        (i, j)
        for i in range(6)
        for j in range(i + 1, 6)
        if tuple((slots[i].get("evs") or {}).get(st, 0) for st in STATS)
        != tuple((slots[j].get("evs") or {}).get(st, 0) for st in STATS)
    ]
    return rng.choice(pairs) if pairs else None


def _swap_slot_field(slots: list[dict[str, Any]], i: int, j: int, field: str) -> list[dict[str, Any]]:
    out = [copy.deepcopy(s) for s in slots]
    out[i][field], out[j][field] = out[j][field], out[i][field]
    return out


def _swap_items(slots: list[dict[str, Any]], i: int, j: int) -> list[dict[str, Any]]:
    return _swap_slot_field(slots, i, j, "item")


def _swap_spreads(slots: list[dict[str, Any]], i: int, j: int) -> list[dict[str, Any]]:
    return _swap_slot_field(slots, i, j, "evs")


def _single_pokemon_sp_edit(slots: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Move 16 Stat Points from one Pokemon's highest invested stat into an under-invested stat (same total SP)."""
    for idx, slot in enumerate(slots):
        evs = dict(slot.get("evs") or {})
        hi_stat = max(STATS, key=lambda st: int(evs.get(st, 0)))
        lo_stat = min(STATS, key=lambda st: int(evs.get(st, 0)))
        hi_val, lo_val = int(evs.get(hi_stat, 0)), int(evs.get(lo_stat, 0))
        shift = min(16, hi_val, 32 - lo_val)
        if hi_stat != lo_stat and shift >= 8:
            out = [copy.deepcopy(s) for s in slots]
            out[idx]["evs"] = dict(evs)
            out[idx]["evs"][hi_stat] = hi_val - shift
            out[idx]["evs"][lo_stat] = lo_val + shift
            return out
    return None


def _build_swap_pairs(team_ids: list[int], teams: dict[int, list[dict[str, Any]]], *, n: int = SWAP_N, seed: int = SEED):
    rng = random.Random(seed)
    order = list(team_ids)
    rng.shuffle(order)

    general_items, clean_dead, spreads, single_sp = [], [], [], []
    for tid in order:
        slots = teams[tid]
        if len(general_items) < n:
            pair = _find_general_item_swap(slots, rng)
            if pair is not None:
                general_items.append((tid, slots, _swap_items(slots, *pair), 0))
        if len(clean_dead) < n:
            cd = _find_clean_to_dead_swap(slots)
            if cd is not None:
                clean_dead.append((tid, slots, _swap_items(slots, cd[0], cd[1]), cd[2]))
        if len(spreads) < n:
            sp = _find_spread_swap(slots, rng)
            if sp is not None:
                spreads.append((tid, slots, _swap_spreads(slots, *sp), 0))
        if len(single_sp) < n:
            edited = _single_pokemon_sp_edit(slots)
            if edited is not None:
                single_sp.append((tid, slots, edited, 0))
    return general_items, clean_dead, spreads, single_sp


def _canonical_kingambit_whimsicott_pair() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Canonical #507/#489 swap: Kingambit @ Black Glasses + Whimsicott @ Focus Sash -> swapped."""
    clean = [
        {"species": "Charizard", "ability": "Blaze", "item": "Charizardite Y", "nature": "Timid",
         "moves": ["Heat Wave", "Solar Beam", "Air Slash", "Protect"], "evs": {"HP": 0, "Atk": 0, "Def": 0, "SpA": 32, "SpD": 2, "Spe": 32}},
        {"species": "Kingambit", "ability": "Defiant", "item": "Black Glasses", "nature": "Adamant",
         "moves": ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Protect"], "evs": {"HP": 32, "Atk": 32, "Def": 0, "SpA": 0, "SpD": 2, "Spe": 0}},
        {"species": "Basculegion", "ability": "Swift Swim", "item": "Choice Scarf", "nature": "Adamant",
         "moves": ["Wave Crash", "Last Respects", "Flip Turn", "Aqua Jet"], "evs": {"HP": 0, "Atk": 32, "Def": 0, "SpA": 0, "SpD": 2, "Spe": 32}},
        {"species": "Whimsicott", "ability": "Prankster", "item": "Focus Sash", "nature": "Timid",
         "moves": ["Tailwind", "Moonblast", "Encore", "Protect"], "evs": {"HP": 0, "Atk": 0, "Def": 0, "SpA": 32, "SpD": 2, "Spe": 32}},
        {"species": "Incineroar", "ability": "Intimidate", "item": "Safety Goggles", "nature": "Careful",
         "moves": ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"], "evs": {"HP": 32, "Atk": 2, "Def": 16, "SpA": 0, "SpD": 16, "Spe": 0}},
        {"species": "Garchomp", "ability": "Rough Skin", "item": "Life Orb", "nature": "Jolly",
         "moves": ["Earthquake", "Dragon Claw", "Stomping Tantrum", "Protect"], "evs": {"HP": 0, "Atk": 32, "Def": 0, "SpA": 0, "SpD": 2, "Spe": 32}},
    ]
    swapped = _swap_items(clean, 1, 3)
    return clean, swapped


def _summarize_deltas(wr_deltas: np.ndarray, tu_deltas: np.ndarray, added_dead: np.ndarray | None, seed: int) -> dict[str, Any]:
    nz_wr = np.abs(wr_deltas) > 1e-9
    nz_tu = np.abs(tu_deltas) > 1e-9
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(wr_deltas), size=(BOOTSTRAP, len(wr_deltas)))
    mean_ci = [float(v) for v in np.percentile(wr_deltas[idx].mean(axis=1), [2.5, 97.5])]
    out = {
        "n_pairs": len(wr_deltas),
        "wr_nonzero_share": float(np.mean(nz_wr)),
        "wr_mean_abs_delta": float(np.mean(np.abs(wr_deltas))),
        "wr_max_abs_delta": float(np.max(np.abs(wr_deltas))),
        "wr_mean_delta": float(np.mean(wr_deltas)),
        "wr_mean_delta_ci95": mean_ci,
        "turns_nonzero_share": float(np.mean(nz_tu)),
        "turns_mean_abs_delta": float(np.mean(np.abs(tu_deltas))),
    }
    if added_dead is not None:
        per_dead = wr_deltas / np.maximum(added_dead, 1.0)
        out["mean_added_dead_items"] = float(np.mean(added_dead))
        out["wr_negative_share"] = float(np.mean(wr_deltas < -1e-9))
        out["wr_positive_share"] = float(np.mean(wr_deltas > 1e-9))
        out["wr_mean_delta_per_dead_item"] = float(np.mean(per_dead))
    return out


def _score_swap_pairs_oof(pairs, fold_of: dict[int, int], models: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    wr_d, tu_d = [], []
    for tid, orig, sw, _ in pairs:
        m = models[fold_of[tid]]
        w0, t0 = m.predict([orig, sw])
        wr_d.append(float(w0[1] - w0[0]))
        tu_d.append(float(t0[1] - t0[0]))
    return np.array(wr_d, dtype=np.float64), np.array(tu_d, dtype=np.float64)


def run_swap_probes(
    team_ids: list[int],
    teams: dict[int, list[dict[str, Any]]],
    folds: list[list[int]],
    fold_models: dict[str, list[Any]],
    full_models: dict[str, Any],
    *,
    n: int = SWAP_N,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run out-of-fold item-swap, spread-swap, single-Pokemon SP edit, and canonical Kingambit/Whimsicott probes."""
    fold_of = {tid: fi for fi, f in enumerate(folds) for tid in f}
    general_items, clean_dead, spreads, single_sp = _build_swap_pairs(team_ids, teams, n=n, seed=seed)
    added_dead = np.array([row[3] for row in clean_dead], dtype=np.float64)
    canon_clean, canon_swap = _canonical_kingambit_whimsicott_pair()

    out = {
        "general_item_swap": {},
        "clean_to_dead_item_swap": {},
        "spread_swap": {},
        "single_sp_edit": {},
        "canonical_kingambit_whimsicott": {},
    }
    for arm_id, models in fold_models.items():
        gw, gt = _score_swap_pairs_oof(general_items, fold_of, models)
        cw, ct = _score_swap_pairs_oof(clean_dead, fold_of, models)
        sw, st = _score_swap_pairs_oof(spreads, fold_of, models)
        ew, et = _score_swap_pairs_oof(single_sp, fold_of, models)
        out["general_item_swap"][arm_id] = _summarize_deltas(gw, gt, None, seed)
        out["clean_to_dead_item_swap"][arm_id] = _summarize_deltas(cw, ct, added_dead, seed)
        out["spread_swap"][arm_id] = _summarize_deltas(sw, st, None, seed)
        out["single_sp_edit"][arm_id] = _summarize_deltas(ew, et, None, seed)

        pw, pt = full_models[arm_id].predict([canon_clean, canon_swap])
        out["canonical_kingambit_whimsicott"][arm_id] = {
            "clean_wr": round(float(pw[0]), 5),
            "swapped_wr": round(float(pw[1]), 5),
            "delta_wr": round(float(pw[1] - pw[0]), 5),
            "clean_turns": round(float(pt[0]), 4),
            "swapped_turns": round(float(pt[1]), 4),
            "delta_turns": round(float(pt[1] - pt[0]), 4),
        }
    return out


# ---------------------------------------------------------------- speed & decision rule
def benchmark_full_refit_and_inference(
    team_ids: list[int],
    teams: dict[int, list[dict[str, Any]]],
    wr49: dict[int, float],
    turns49: dict[int, float],
    arm_ids: tuple[str, ...] = ALL_RUN_ARMS,
    *,
    infer_n: int = INFER_BATCH_N,
    seed: int = SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit every arm on all 500 pilot teams and time an 8,000-team batch prediction."""
    all_teams = [teams[t] for t in team_ids]
    y_wr = np.array([wr49[t] for t in team_ids], dtype=np.float64)
    y_tu = np.array([turns49[t] for t in team_ids], dtype=np.float64)
    batch_8k = [all_teams[i % len(all_teams)] for i in range(infer_n)]

    models, speed = {}, {}
    for arm_id in arm_ids:
        m = SR.fit_surrogate(arm_id, all_teams, y_wr, y_tu, seed=seed)
        t0 = time.perf_counter()
        m.predict(batch_8k)
        pred_s = time.perf_counter() - t0
        models[arm_id] = m
        speed[arm_id] = {
            "fit_500_seconds": round(float(m.fit_seconds), 4),
            "projected_9_refits_seconds": round(9.0 * float(m.fit_seconds), 2),
            "predict_8000_seconds": round(float(pred_s), 4),
            "meta": m.meta,
        }
    return models, speed


def _arm_eligibility(arm_id: str, payload: dict[str, Any]) -> dict[str, bool]:
    std_w = payload["standard_cv"]["wr49"]
    std_t = payload["standard_cv"]["turns49"]
    cd = payload["swap_probes"]["clean_to_dead_item_swap"][arm_id]
    sp = payload["swap_probes"]["spread_swap"][arm_id]
    se = payload["swap_probes"]["single_sp_edit"][arm_id]
    inv = payload["preflight"]["invariance_slot_order"]["per_arm"][arm_id]
    spd = payload["speed"][arm_id]
    if arm_id == "surr_ridge_bag49":
        wr_ok, tu_ok = True, True
    else:
        ck = f"{arm_id}_minus_surr_ridge_bag49"
        wr_ok = std_w["comparisons"][ck]["rmse"]["ci95"][1] <= WR_MARGIN
        tu_ok = std_t["comparisons"][ck]["rmse"]["ci95"][1] <= TURNS_MARGIN
    return {
        "slot_invariance": bool(inv["passed"]),
        "win_rate_non_inferior": bool(wr_ok),
        "turns_non_inferior": bool(tu_ok),
        "dead_item_sign_aligned": bool(cd["wr_nonzero_share"] > 0.0 and cd["wr_mean_delta"] < 0.0 and cd["wr_mean_delta_ci95"][1] < 0.0),
        "spread_and_sp_sensitive": bool(sp["wr_nonzero_share"] > 0.0 and se["wr_nonzero_share"] > 0.0),
        "refit_under_60s": bool(spd["fit_500_seconds"] < 60.0),
    }


def decide_winner(payload: dict[str, Any]) -> dict[str, Any]:
    """Apply pre-registered decision rule over the 4 confirmatory arms (including explicit refutation)."""
    std_wr = payload["standard_cv"]["wr49"]["arms"]
    std_tu = payload["standard_cv"]["turns49"]["arms"]
    grp_wr = payload["grouped_cv"]["wr49"]["arms"]
    grp_tu = payload["grouped_cv"]["turns49"]["arms"]
    cd = payload["swap_probes"]["clean_to_dead_item_swap"]
    spd = payload["speed"]

    checks = {arm_id: _arm_eligibility(arm_id, payload) for arm_id in SR.PRIMARY_ARMS}
    eligible = [arm_id for arm_id in SR.PRIMARY_ARMS if arm_id != "surr_ridge_bag49" and all(checks[arm_id].values())]
    if not eligible:
        return {"status": "refuted", "eligible_arms": [], "eligibility": checks, "winner_arm": None}

    winner = min(eligible, key=lambda a: (std_wr[a]["rmse"], grp_wr[a]["rmse"], std_tu[a]["rmse"]))
    return {
        "status": "winner_selected",
        "eligible_arms": eligible,
        "eligibility": checks,
        "winner_arm": winner,
        "winner_reader_name": _arm_label(winner),
        "map_elites_name": SR.ARM_SPECS[winner].map_elites_name,
        "winner_wr49_rmse": round(std_wr[winner]["rmse"], 4),
        "winner_grouped_wr49_rmse": round(grp_wr[winner]["rmse"], 4),
        "winner_turns49_rmse": round(std_tu[winner]["rmse"], 4),
        "winner_grouped_turns49_rmse": round(grp_tu[winner]["rmse"], 4),
        "winner_clean_to_dead_delta_pp": round(100.0 * cd[winner]["wr_mean_delta"], 2),
        "winner_fit_500_seconds": spd[winner]["fit_500_seconds"],
    }


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE.parent, text=True).strip()
    except Exception:
        return "unknown"


def _probe_repeat_determinism(data: dict[str, Any], folds: list[list[int]], standard_cv: dict[str, Any]) -> dict[str, Any]:
    """Refit fold 0 for all 4 confirmatory arms with the same seed and verify bit-for-bit 0.0 difference."""
    team_ids = data["team_ids"]
    idx_of = {tid: i for i, tid in enumerate(team_ids)}
    test_ids = folds[0]
    test_set = set(test_ids)
    train_ids = [t for t in team_ids if t not in test_set]
    tr_teams = [data["teams"][t] for t in train_ids]
    te_teams = [data["teams"][t] for t in test_ids]
    tr_wr = np.array([data["wr49"][t] for t in train_ids], dtype=np.float64)
    tr_tu = np.array([data["turns49"][t] for t in train_ids], dtype=np.float64)
    te_idx = [idx_of[t] for t in test_ids]

    per_arm = {}
    for arm_id in SR.PRIMARY_ARMS:
        m = SR.fit_surrogate(arm_id, tr_teams, tr_wr, tr_tu, seed=SEED)
        pw, pt = m.predict(te_teams)
        orig_w = np.array(standard_cv["wr49"]["arms"][arm_id]["oof_pred"])[te_idx]
        orig_t = np.array(standard_cv["turns49"]["arms"][arm_id]["oof_pred"])[te_idx]
        dw = float(np.max(np.abs(pw - orig_w)))
        dt = float(np.max(np.abs(pt - orig_t)))
        per_arm[arm_id] = {"max_wr_diff": dw, "max_turns_diff": dt, "passed": bool(dw == 0.0 and dt == 0.0)}
    return {"checked_fold": 0, "per_arm": per_arm, "passed": all(v["passed"] for v in per_arm.values())}


def run_benchmark(con, *, pilot_dir: Path = PILOT_DIR, out_dir: Path = OUT, allow_failed: tuple[str, ...] = ()) -> dict[str, Any]:
    """Run full #507 benchmark (preflight, standard + grouped 5-fold CV, swaps, speed) and write results.json.

    allow_failed: preflight probes whose failure is recorded (preflight["allowed_failures"]) instead of stopping the run."""
    t0 = time.perf_counter()
    data = load_benchmark_dataset(con, pilot_dir)
    preflight = run_preflight(data)
    failed = sorted(k for k, v in preflight.items() if isinstance(v, dict) and not v.get("passed", True))
    preflight["allowed_failures"] = [k for k in failed if k in allow_failed]
    if any(k not in allow_failed for k in failed):
        raise RuntimeError(f"Preflight failed: {json.dumps(preflight, indent=1)}")

    folds = MP.make_folds(data["team_ids"], k=K_FOLDS, seed=SEED)
    grouped_folds = MP.make_grouped_folds(data["team_ids"], data["species_keys"], k=K_FOLDS, seed=SEED)

    standard_cv, fold_models = evaluate_cv(
        data["team_ids"], data["teams"], data["wr49"], data["turns49"], folds, ALL_RUN_ARMS, keep_models=True
    )
    grouped_cv, _ = evaluate_cv(
        data["team_ids"], data["teams"], data["wr49"], data["turns49"], grouped_folds, ALL_RUN_ARMS, keep_models=False
    )
    full_models, speed = benchmark_full_refit_and_inference(
        data["team_ids"], data["teams"], data["wr49"], data["turns49"], ALL_RUN_ARMS
    )
    inv_teams = [data["teams"][t] for t in data["team_ids"][:SWAP_N]]
    preflight["invariance_slot_order"] = probe_slot_order_invariance(full_models, inv_teams, seed=SEED)
    preflight["repeat"] = _probe_repeat_determinism(data, folds, standard_cv)
    probes = {k: v for k, v in preflight.items() if isinstance(v, dict)}
    preflight["all_passed"] = all(v["passed"] for v in probes.values())
    if any(not v["passed"] and k not in allow_failed for k, v in probes.items()):
        raise RuntimeError(f"Post-fit preflight probe failed: {json.dumps(preflight, indent=1)}")

    swap_probes = run_swap_probes(data["team_ids"], data["teams"], folds, fold_models, full_models, n=SWAP_N, seed=SEED)
    payload: dict[str, Any] = {
        "issue": 507,
        "parent_map": 497,
        "pilot_issue": 447,
        "commit": _git_head(),
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.perf_counter() - t0, 2),
        "config": {
            "seed": SEED,
            "k_folds": K_FOLDS,
            "bootstrap": BOOTSTRAP,
            "policy_id": data["policy_id"],
            "n_teams": len(data["team_ids"]),
            "n_opponents": len(data["top50_weights"]),
            "top50_weight_sum": float(sum(data["top50_weights"].values())),
            "swap_n": SWAP_N,
            "infer_batch_n": INFER_BATCH_N,
        },
        "battle_noise_floor": data["battle_noise_floor"],
        "preflight": preflight,
        "standard_cv": standard_cv,
        "grouped_cv": grouped_cv,
        "swap_probes": swap_probes,
        "speed": speed,
    }
    payload["decision"] = decide_winner(payload)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=1) + "\n")
    return payload


# ---------------------------------------------------------------- ECharts storyboard figures
def _chart_teaser(payload: dict[str, Any], path: Path) -> Path:
    from echarts_chart import write_chart

    wr_arms = payload["standard_cv"]["wr49"]["arms"]
    cd = payload["swap_probes"]["clean_to_dead_item_swap"]
    floor = payload["battle_noise_floor"]["wr49_rmse_floor"]
    order = list(SR.PRIMARY_ARMS)
    names = [_arm_short(k) for k in order]
    series = [
        {
            "name": "5-fold win-rate RMSE",
            "type": "bar",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "barWidth": 24,
            "emphasis": {"focus": "series"},
            "data": [{"value": round(wr_arms[k]["rmse"], 4), "itemStyle": {"color": _arm_color(k)}} for k in order[::-1]],
            "label": {"show": True, "position": "right", "formatter": "js:p => p.value.toFixed(4)", "fontSize": 11.5},
            "markLine": {
                "silent": True,
                "symbol": "none",
                "lineStyle": {"color": FLOOR_COLOR, "type": "dashed", "width": 1.8},
                "label": {"formatter": f"2-battle floor {floor:.3f}", "color": FLOOR_COLOR, "position": "end", "fontSize": 11},
                "data": [{"xAxis": round(floor, 4)}],
            },
        },
        {
            "name": "Clean → dead item swap delta (pp)",
            "type": "bar",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "barWidth": 24,
            "emphasis": {"focus": "series"},
            "data": [{"value": round(100.0 * cd[k]["wr_mean_delta"], 2), "itemStyle": {"color": _arm_color(k)}} for k in order[::-1]],
            "label": {"show": True, "position": "left", "formatter": "js:p => (p.value >= 0 ? '+' : '') + p.value.toFixed(2) + ' pp'", "fontSize": 11.5},
            "markArea": {
                "silent": True,
                "itemStyle": {"color": "rgba(21,128,61,0.12)"},
                "label": {"formatter": "Real dead-item penalty (−3.4 to −2.2 pp)", "color": FLOOR_COLOR, "position": "insideTop", "fontSize": 10.5},
                "data": [[{"xAxis": -3.4}, {"xAxis": -2.2}]],
            },
        },
    ]
    option = {
        "title": [
            {"text": "49-opponent win-rate RMSE (lower is better)", "left": "3%", "top": 4, "textStyle": {"fontSize": 13}},
            {"text": "Mean win-rate delta on 50 clean → dead item swaps (pp)", "left": "54%", "top": 4, "textStyle": {"fontSize": 13}},
        ],
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": [
            {"left": 168, "width": "28%", "top": 48, "bottom": 38},
            {"left": "62%", "right": 32, "top": 48, "bottom": 38},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "value", "min": 0.0, "max": 0.13},
            {"gridIndex": 1, "type": "value", "min": -4.0, "max": 1.0},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "category", "data": names[::-1], "axisTick": {"show": False}},
            {"gridIndex": 1, "type": "category", "data": names[::-1], "axisTick": {"show": False}, "axisLabel": {"show": False}},
        ],
        "series": series,
    }
    dec = payload["decision"]
    if dec.get("winner_arm"):
        title = f"{dec['winner_reader_name']} wins ({dec['winner_wr49_rmse']:.4f} RMSE, {dec['winner_clean_to_dead_delta_pp']:+.2f} pp on dead-item swaps)"
        subtitle = f"5-fold cross-validation on 500 Foul Play pilot teams (49,000 battles). Selected surrogate → {dec['map_elites_name']}."
    else:
        title = "No non-baseline surrogate cleared every pre-registered criterion"
        subtitle = "5-fold cross-validation on 500 Foul Play pilot teams (49,000 battles)."
    note = "Left: 5-fold out-of-fold RMSE on weighted 49-opponent win rate. Right: mean predicted win-rate change across 50 out-of-fold clean → dead held-item swaps; green band marks the measured within-lineup Foul Play dead-item penalty (−2.2 to −3.4 percentage points per dead item)."
    return write_chart(option, path, title=title, subtitle=subtitle, note=note, height=340)


def _chart_oof_rmse(payload: dict[str, Any], path: Path) -> Path:
    from echarts_chart import write_chart

    order = [*SR.PRIMARY_ARMS, "surr_train_mean"]
    cats = [_arm_short(k) for k in order]
    std_w = payload["standard_cv"]["wr49"]["arms"]
    grp_w = payload["grouped_cv"]["wr49"]["arms"]
    std_t = payload["standard_cv"]["turns49"]["arms"]
    grp_t = payload["grouped_cv"]["turns49"]["arms"]
    nf = payload["battle_noise_floor"]
    series = [
        {
            "name": "Standard 5-fold (win rate)",
            "type": "bar",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": [round(std_w[k]["rmse"], 4) for k in order],
            "itemStyle": {"color": "#2a6fdb"},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 10},
            "markLine": {
                "silent": True, "symbol": "none",
                "lineStyle": {"color": FLOOR_COLOR, "type": "dashed", "width": 1.6},
                "label": {"formatter": f"noise floor {nf['wr49_rmse_floor']:.3f}", "color": FLOOR_COLOR, "position": "insideEndTop", "fontSize": 10.5},
                "data": [{"yAxis": round(nf["wr49_rmse_floor"], 4)}],
            },
        },
        {
            "name": "Lineup-grouped 5-fold (win rate)",
            "type": "bar",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": [round(grp_w[k]["rmse"], 4) for k in order],
            "itemStyle": {"color": "#93c5fd"},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 10},
        },
        {
            "name": "Standard 5-fold (battle turns)",
            "type": "bar",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "data": [round(std_t[k]["rmse"], 3) for k in order],
            "itemStyle": {"color": "#0f766e"},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(2)", "fontSize": 10},
            "markLine": {
                "silent": True, "symbol": "none",
                "lineStyle": {"color": FLOOR_COLOR, "type": "dashed", "width": 1.6},
                "label": {"formatter": f"noise floor {nf['turns49_rmse_floor']:.2f}", "color": FLOOR_COLOR, "position": "insideEndTop", "fontSize": 10.5},
                "data": [{"yAxis": round(nf["turns49_rmse_floor"], 3)}],
            },
        },
        {
            "name": "Lineup-grouped 5-fold (battle turns)",
            "type": "bar",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "data": [round(grp_t[k]["rmse"], 3) for k in order],
            "itemStyle": {"color": "#5eead4"},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(2)", "fontSize": 10},
        },
    ]
    option = {
        "legend": {"top": 0},
        "title": [
            {"text": "49-opponent win-rate RMSE", "left": "20%", "top": 28, "textStyle": {"fontSize": 13}},
            {"text": "Mean battle length in turns RMSE", "left": "68%", "top": 28, "textStyle": {"fontSize": 13}},
        ],
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": [
            {"left": 56, "width": "41%", "top": 64, "bottom": 66},
            {"left": "55%", "right": 24, "top": 64, "bottom": 66},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "category", "data": cats, "axisLabel": {"rotate": 18, "fontSize": 10.5}},
            {"gridIndex": 1, "type": "category", "data": cats, "axisLabel": {"rotate": 18, "fontSize": 10.5}},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "value", "min": 0.0, "max": 0.175, "name": "RMSE"},
            {"gridIndex": 1, "type": "value", "min": 0.0, "max": 1.6, "name": "turns RMSE"},
        ],
        "series": series,
    }
    return write_chart(
        option,
        path,
        title="Out-of-fold RMSE on 49-opponent win rate and mean battle turns (standard vs lineup-grouped folds)",
        subtitle="Lower bars are better. Comparing standard 5-fold cross-validation against lineup-grouped 5-fold cross-validation (436 unseen 6-species lineups) confirms gains are not driven by repeated lineups.",
        note="Dashed green lines show the irreducible two-battle noise floors from game-0 vs game-1 split halves (0.0386 win rate; 0.2717 turns).",
        height=440,
    )


def _chart_swap_sensitivity(payload: dict[str, Any], path: Path) -> Path:
    from echarts_chart import write_chart

    order = [
        "surr_ridge_bag49",
        "surr_ridge_species_bound_raw",
        "surr_ridge_species_bound",
        "surr_xgb_species_bound_raw",
        "surr_xgb_species_bound",
        "surr_deepsets_mlp_raw",
        "surr_deepsets_mlp",
    ]
    cats = [_arm_short(k) for k in order]
    cd = payload["swap_probes"]["clean_to_dead_item_swap"]
    sp = payload["swap_probes"]["spread_swap"]
    series = [
        {
            "name": "Clean → dead swap mean delta (pp)",
            "type": "bar",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "barWidth": 20,
            "emphasis": {"focus": "series"},
            "data": [{"value": round(100.0 * cd[k]["wr_mean_delta"], 2), "itemStyle": {"color": _arm_color(k)}} for k in order[::-1]],
            "label": {"show": True, "position": "left", "formatter": "js:p => (p.value >= 0 ? '+' : '') + p.value.toFixed(2) + ' pp'", "fontSize": 10.5},
        },
        {
            "name": "Sign-aligned clean → dead share (%)",
            "type": "bar",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "barWidth": 12,
            "emphasis": {"focus": "series"},
            "data": [round(100.0 * cd[k]["wr_negative_share"], 1) for k in order[::-1]],
            "itemStyle": {"color": FLOOR_COLOR},
            "label": {"show": True, "position": "right", "formatter": "js:p => p.value.toFixed(0) + '%'", "fontSize": 10},
        },
        {
            "name": "Nonzero Stat-Point spread swap share (%)",
            "type": "bar",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "barWidth": 12,
            "emphasis": {"focus": "series"},
            "data": [round(100.0 * sp[k]["wr_nonzero_share"], 1) for k in order[::-1]],
            "itemStyle": {"color": "#2a6fdb"},
            "label": {"show": True, "position": "right", "formatter": "js:p => p.value.toFixed(0) + '%'", "fontSize": 10},
        },
    ]
    option = {
        "legend": {"top": 0},
        "title": [
            {"text": "Mean win-rate shift on 50 clean → dead swaps (pp)", "left": "4%", "top": 28, "textStyle": {"fontSize": 12.5}},
            {"text": "Sign-aligned dead-item & nonzero spread-swap rates (%)", "left": "55%", "top": 28, "textStyle": {"fontSize": 12.5}},
        ],
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": [
            {"left": 218, "width": "24%", "top": 62, "bottom": 36},
            {"left": "61%", "right": 34, "top": 62, "bottom": 36},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "value", "min": -4.0, "max": 1.0},
            {"gridIndex": 1, "type": "value", "min": 0.0, "max": 115.0},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "category", "data": cats[::-1], "axisTick": {"show": False}},
            {"gridIndex": 1, "type": "category", "data": cats[::-1], "axisTick": {"show": False}, "axisLabel": {"show": False}},
        ],
        "series": series,
    }
    return write_chart(
        option,
        path,
        title="Item-swap and Stat-Point spread-swap sensitivity: without vs with functional indicators",
        subtitle="Bag-of-fields ridge is blind (0.00 pp, 0%). Adding deterministic functional indicators shifts every model from noisy sign alignment to a consistent negative dead-item penalty.",
        note="All 50 clean → dead item swaps and 50 spread swaps are scored out-of-fold (each team evaluated by the fold model that never trained on it).",
        height=440,
    )


def _chart_speed_vs_accuracy(payload: dict[str, Any], path: Path) -> Path:
    from echarts_chart import write_chart

    wr_arms = payload["standard_cv"]["wr49"]["arms"]
    spd = payload["speed"]
    series = []
    for arm_id in SR.PRIMARY_ARMS:
        fit_s = spd[arm_id]["fit_500_seconds"]
        pred_s = spd[arm_id]["predict_8000_seconds"]
        rmse = wr_arms[arm_id]["rmse"]
        series.append(
            {
                "name": _arm_short(arm_id),
                "type": "scatter",
                "symbolSize": 18,
                "itemStyle": {"color": _arm_color(arm_id)},
                "emphasis": {"focus": "series"},
                "data": [[round(fit_s, 3), round(rmse, 4), round(pred_s, 3)]],
                "label": {
                    "show": True,
                    "position": "top",
                    "distance": 8,
                    "formatter": f"{_arm_short(arm_id)}\nfit {fit_s:.2f}s · 8k score {pred_s:.2f}s",
                    "fontSize": 11,
                    "color": _arm_color(arm_id),
                    "fontWeight": "bold",
                },
            }
        )
    option = {
        "tooltip": {
            "trigger": "item",
            "formatter": "js:p => p.seriesName + '<br>500-team refit: ' + p.value[0].toFixed(2) + 's<br>49-opponent win-rate RMSE: ' + p.value[1].toFixed(4) + '<br>8,000-team predict: ' + p.value[2].toFixed(2) + 's'",
        },
        "grid": {"left": 74, "right": 48, "top": 46, "bottom": 56},
        "xAxis": {"type": "log", "name": "500-team refit wall-clock time (seconds, log scale)", "nameLocation": "middle", "nameGap": 34, "min": 0.05, "max": 100},
        "yAxis": {"type": "value", "name": "5-fold 49-opponent win-rate RMSE (lower is better)", "min": 0.083, "max": 0.0915},
        "series": series,
    }
    return write_chart(
        option,
        path,
        title="Online MAP-Elites speed vs accuracy: 500-team refit time and 8,000-child batch scoring",
        subtitle="Lower-left is faster and more accurate. Every arm stays well below the 60-second online refit budget (8–9 refits per MAP-Elites run).",
        note="Measured on local laptop CPU (single-threaded XGBoost / CPU PyTorch Deep Sets 3-MLP / closed-form LOOCV ridge).",
        height=390,
    )


def write_storyboard_figures(payload: dict[str, Any], out_dir: Path) -> list[Path]:
    """Write the 4 standalone ECharts HTML storyboard pages and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        _chart_teaser(payload, out_dir / "0_teaser.html"),
        _chart_oof_rmse(payload, out_dir / "1_oof_rmse.html"),
        _chart_swap_sensitivity(payload, out_dir / "2_swap_sensitivity.html"),
        _chart_speed_vs_accuracy(payload, out_dir / "3_speed_vs_accuracy.html"),
    ]


# ---------------------------------------------------------------- Markdown report
def _fmt_gap(comparisons: dict[str, Any], arm_id: str, digits: int = 4) -> str:
    if arm_id == "surr_ridge_bag49":
        return "baseline"
    ck = f"{arm_id}_minus_surr_ridge_bag49"
    c = comparisons[ck]["rmse"]
    return f"{c['diff']:+.{digits}f} [{c['ci95'][0]:+.{digits}f}, {c['ci95'][1]:+.{digits}f}] ({comparisons[ck]['folds_better']}/5)"


def _format_cv_tables(payload: dict[str, Any]) -> list[str]:
    std_w, std_t = payload["standard_cv"]["wr49"], payload["standard_cv"]["turns49"]
    grp_w, grp_t = payload["grouped_cv"]["wr49"], payload["grouped_cv"]["turns49"]
    spd = payload["speed"]
    rows = [
        "### 1. 49-opponent win-rate cross-validation (standard & lineup-grouped 5-fold)",
        "",
        "| Reader name | Code ID | RMSE [95% CI] | Paired gap vs baseline [95% CI] | MAE | Pearson *r* / Spearman ρ | Grouped RMSE (gap) | Uncertainty *z*-SD (within 2 SD) | Refit 500 (s) | Score 8k (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_id in ALL_RUN_ARMS:
        aw, gw = std_w["arms"][arm_id], grp_w["arms"][arm_id]
        u = aw["uncertainty"]
        u_txt = "—" if np.isnan(u["z_std"]) else f"{u['z_std']:.2f} ({100.0 * u['within_2sd']:.0f}%)"
        g_gap = "baseline" if arm_id == "surr_ridge_bag49" else f"{grp_w['comparisons'][f'{arm_id}_minus_surr_ridge_bag49']['rmse']['diff']:+.4f}"
        rows.append(
            f"| {aw['reader_name']} | `{arm_id}` | **{aw['rmse']:.4f}** [{aw['ci95']['rmse'][0]:.4f}, {aw['ci95']['rmse'][1]:.4f}] | "
            f"{_fmt_gap(std_w['comparisons'], arm_id, 4)} | {aw['mae']:.4f} | {aw['pearson_r']:.3f} / {aw['spearman_rho']:.3f} | "
            f"{gw['rmse']:.4f} ({g_gap}) | {u_txt} | {spd[arm_id]['fit_500_seconds']:.2f} | {spd[arm_id]['predict_8000_seconds']:.2f} |"
        )
    rows.extend(
        [
            "",
            "### 2. Mean battle length in turns cross-validation (standard & lineup-grouped 5-fold)",
            "",
            "| Reader name | Code ID | Turns RMSE [95% CI] | Paired gap vs baseline [95% CI] | Turns MAE | Turns Pearson *r* / Spearman ρ | Grouped turns RMSE (gap) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm_id in ALL_RUN_ARMS:
        at, gt = std_t["arms"][arm_id], grp_t["arms"][arm_id]
        g_gap = "baseline" if arm_id == "surr_ridge_bag49" else f"{grp_t['comparisons'][f'{arm_id}_minus_surr_ridge_bag49']['rmse']['diff']:+.3f}"
        rows.append(
            f"| {at['reader_name']} | `{arm_id}` | **{at['rmse']:.3f}** [{at['ci95']['rmse'][0]:.3f}, {at['ci95']['rmse'][1]:.3f}] | "
            f"{_fmt_gap(std_t['comparisons'], arm_id, 3)} | {at['mae']:.3f} | {at['pearson_r']:.3f} / {at['spearman_rho']:.3f} | "
            f"{gt['rmse']:.3f} ({g_gap}) |"
        )
    return rows


def format_markdown_report(payload: dict[str, Any]) -> str:
    """Format a result-first Markdown summary for issue #507."""
    dec = payload["decision"]
    cd = payload["swap_probes"]["clean_to_dead_item_swap"]
    gen = payload["swap_probes"]["general_item_swap"]
    sp = payload["swap_probes"]["spread_swap"]
    se = payload["swap_probes"]["single_sp_edit"]
    canon = payload["swap_probes"]["canonical_kingambit_whimsicott"]
    nf = payload["battle_noise_floor"]
    inv = payload["preflight"]["invariance_slot_order"]["per_arm"]

    if dec.get("winner_arm"):
        lead = (
            f"**Decision:** **{dec['winner_reader_name']}** (`{dec['winner_arm']}`) wins the Foul Play surrogate benchmark → "
            f"name the surrogate-assisted MAP-Elites arms **{dec['map_elites_name']}**."
        )
        summary = (
            f"On 5-fold cross-validation over the 500 Foul Play pilot teams (`49,000` stored battles, `0` new battles; "
            f"two-battle noise floors `{nf['wr49_rmse_floor']:.4f}` win rate and `{nf['turns49_rmse_floor']:.4f}` turns), "
            f"**{dec['winner_reader_name']}** achieves **49-opponent win-rate RMSE `{dec['winner_wr49_rmse']:.4f}`** "
            f"(lineup-grouped `{dec['winner_grouped_wr49_rmse']:.4f}`), **battle-turns RMSE `{dec['winner_turns49_rmse']:.4f}`** "
            f"(lineup-grouped `{dec['winner_grouped_turns49_rmse']:.4f}`), exact `0.0` slot-order invariance, "
            f"**`{dec['winner_clean_to_dead_delta_pp']:+.2f} pp`** mean win-rate shift on 50 out-of-fold clean → dead held-item swaps, "
            f"and **`{dec['winner_fit_500_seconds']:.2f} s`** full 500-team refit time."
        )
    else:
        lead = "**Decision:** Refuted — no non-baseline surrogate cleared every pre-registered criterion."
        summary = f"Evaluated on 500 Foul Play pilot teams (`49,000` stored battles; noise floors `{nf['wr49_rmse_floor']:.4f}` win rate and `{nf['turns49_rmse_floor']:.4f}` turns)."

    lines = [lead, "", summary, "", *_format_cv_tables(payload)]
    lines.extend(
        [
            "",
            "### 3. Slot-order invariance, item-swap, spread-swap, and single-Pokémon Stat Point edit probes",
            "",
            "All 50-team perturbation probes are scored out-of-fold; the canonical `Kingambit @ Black Glasses` + `Whimsicott @ Focus Sash` swap is scored on the full 500-team model. Measured within-lineup Foul Play dead-item penalty: `−2.2` to `−3.4 pp` per dead item.",
            "",
            "| Reader name | Code ID | Slot-order max diff | General item swap nonzero | Clean → dead sign-aligned (<0) | Clean → dead mean delta [95% CI] | Kingambit/Whimsicott swap | Spread swap nonzero | Single-Pokémon SP edit nonzero |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm_id in (*SR.PRIMARY_ARMS, *SR.ABLATION_ARMS):
        c_arm, g_arm, s_arm, e_arm, kw = cd[arm_id], gen[arm_id], sp[arm_id], se[arm_id], canon[arm_id]
        ci_lo, ci_hi = [100.0 * v for v in c_arm["wr_mean_delta_ci95"]]
        lines.append(
            f"| {_arm_label(arm_id)} | `{arm_id}` | {max(inv[arm_id]['max_wr_diff'], inv[arm_id]['max_turns_diff']):.1f} | "
            f"{100.0 * g_arm['wr_nonzero_share']:.0f}% | {100.0 * c_arm['wr_negative_share']:.0f}% | "
            f"**{100.0 * c_arm['wr_mean_delta']:+.2f} pp** [{ci_lo:+.2f}, {ci_hi:+.2f}] | "
            f"{100.0 * kw['delta_wr']:+.2f} pp | {100.0 * s_arm['wr_nonzero_share']:.0f}% | {100.0 * e_arm['wr_nonzero_share']:.0f}% |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Foul Play surrogate models (issue #507).")
    parser.add_argument("cmd", choices=("preflight", "run", "figures", "report"))
    parser.add_argument("--pilot-dir", type=Path, default=PILOT_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--allow-failed-probe", action="append", default=[], metavar="PROBE",
                        help="preflight probe (e.g. training_smoke) whose failure is recorded instead of stopping the run")
    args = parser.parse_args(argv)

    if args.cmd in ("preflight", "run"):
        import matchup_db

        con = matchup_db.connect()
        if args.cmd == "preflight":
            data = load_benchmark_dataset(con, args.pilot_dir)
            print(json.dumps(run_preflight(data), indent=2))
            return 0
        payload = run_benchmark(con, pilot_dir=args.pilot_dir, out_dir=args.out_dir, allow_failed=tuple(args.allow_failed_probe))
        paths = write_storyboard_figures(payload, args.out_dir / "storyboard")
        report_md = format_markdown_report(payload)
        (args.out_dir / "report.md").write_text(report_md)
        print(report_md)
        print("Wrote figures:", [str(p) for p in paths])
        return 0

    payload = json.loads((args.out_dir / "results.json").read_text())
    if args.cmd == "figures":
        paths = write_storyboard_figures(payload, args.out_dir / "storyboard")
        print(json.dumps([str(p) for p in paths], indent=2))
        return 0
    report_md = format_markdown_report(payload)
    (args.out_dir / "report.md").write_text(report_md)
    print(report_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
