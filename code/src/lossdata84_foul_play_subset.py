"""Build the 84-field per-opponent Foul Play subset-label table (map #115, issue #118 rerun).

Combines:
  1. The 276,166-team per-opponent behaviour-cloning battle counts against the 39 training opponents
     (`~/vgc-data/opponent_prompt_labels/lossdata65.npz`, frozen split `code/docs/opponent-split.json`).
  2. Each team's aggregate Foul Play deterministic argmax ridge prediction (`predictor_id = 1`,
     `foul_play_det_ridge_team_bc_v1` in `~/vgc-data/matchup_regmb.sqlite`, `team_predicted_score`).
  3. Opponent-difficulty offsets and a shrunk per-cell behaviour-cloning residual slope fit strictly on
     the 500 Foul Play pilot teams' real `policy_id = 10` battles against the 39 training opponents
     (zero validation-opponent cells ever read).

For a random subset S of size k in [k_min, k_max] (capped at each row's battled training opponents):
    y_fp(i, S) = clip(pred_fp[i] + mean_{j in S}(opp_diff[j] + beta * bc_dev[i, j]), 0, 1)

Because opp_diff is centered to exact zero mean and bc_dev is centered per row across its battled
opponents, S = all 39 training opponents reproduces pred_fp[i] within 5e-6 on every full-coverage row
(due to float16 storage of bc_dev; the fp_subset_39 control reads all_W directly). The 39 training meta
rows with 38 battled opponents differ by up to 0.01 when averaged over their 38 opponents.

Hygiene filters applied before saving `results/lossdata84_foul_play_subset.npz`:
  - Drops teams within 1 species swap of any of the 10 validation opponents (`val_dist <= 1`, matching #118).
  - Drops held-out meta teams ranked 51-100 (`heldout.identities()`) and `test_500` (`lossdata.test_split`).
  - Drops wrong-Mega-Stone teams (`lossdown.Tables.rejects`, every field visible).
  - Verifies Regulation M-B Stat Point bounds (`lossdata84.legal_stat_points`).
  - Pins every row in `lossdata84_shuffled_only.npz`'s validation split to `all_val = True` so 0 of the
    1,024 `nats_check.py` held-out teams leak into training.

    /tmp/vgc-pilot/.venv/bin/python code/src/lossdata84_foul_play_subset.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

PREDICTOR_NAME = "foul_play_det_ridge_team_bc_v1"
DEFAULT_NAME = "lossdata84_foul_play_subset"
FP_POLICY_ID = 10
BC_POLICY_ID = 8
EXCLUDE_WITHIN = 1
VAL_SHARE = 0.02
VAL_SEED = 0
PILOT_JSON = Path(os.environ.get("FP_PILOT_OUT", Path.home() / "vgc-data" / "foul_play_label_pilot_447")) / "pilot_teams.json"
SOURCE_65 = Path(os.environ.get("LOSSDATA65_PATH", Path.home() / "vgc-data" / "opponent_prompt_labels" / "lossdata65.npz"))


def _builder_deps():
    """Import project builder dependencies lazily so training containers only need NumPy for subset_foul_play_labels."""
    if "/tmp/vgc-pilot/src" not in sys.path:
        sys.path.insert(0, "/tmp/vgc-pilot/src")
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import asked_vs_got as X
    if str(HERE) != sys.path[0]:
        sys.path.insert(0, str(HERE))
    import foul_play_matchup_predictor as FPM
    import heldout as HO
    import lossdata as LD
    import lossdata65 as LD65
    import lossdata84 as LD84
    import opponent_split as OS
    import team84 as T
    return X, FPM, HO, LD, LD65, LD84, OS, T


def compute_bc_deviation(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell behaviour-cloning deviation from each row's mean over battled training opponents.

    Returns (bc_dev float32 [N, 39], battled bool [N, 39]). Unbattled cells are 0.0.
    """
    wins = C[:, :, 0].astype(np.float64)
    games = C[:, :, 1].astype(np.float64)
    battled = games > 0
    cell_wr = np.where(battled, wins / np.maximum(games, 1.0), 0.0)
    have = np.maximum(battled.sum(axis=1, keepdims=True), 1)
    row_mean = (cell_wr * battled).sum(axis=1, keepdims=True) / have
    bc_dev = np.where(battled, cell_wr - row_mean, 0.0)
    return bc_dev.astype(np.float32), battled


def subset_foul_play_labels(
    pred_fp: np.ndarray,
    bc_dev: np.ndarray,
    opp_diff: np.ndarray,
    battled: np.ndarray,
    beta: float,
    rng: np.random.Generator,
    k_min: int,
    k_max: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a fresh random subset of size k ~ Uniform[k_min, k_max] per row and return (mask, labels).

    mask: bool [N, 39] of selected training opponents (always subset of battled).
    labels: float32 [N] clipped to [0, 1], computed as:
        clip(pred_fp[i] + mean_{j in S_i}(opp_diff[j] + beta * bc_dev[i, j]), 0, 1).
    """
    n_rows, n_opp = battled.shape
    have = battled.sum(axis=1)
    k = np.minimum(rng.integers(k_min, k_max + 1, size=n_rows), have)
    score = np.where(battled, rng.random((n_rows, n_opp)), np.inf)
    rank = score.argsort(axis=1).argsort(axis=1)
    mask = rank < k[:, None]
    per_cell_shift = opp_diff[None, :].astype(np.float64) + float(beta) * bc_dev.astype(np.float64)
    denom = np.maximum(mask.sum(axis=1), 1).astype(np.float64)
    sub_shift = (per_cell_shift * mask).sum(axis=1) / denom
    labels = np.clip(pred_fp.astype(np.float64) + sub_shift, 0.0, 1.0).astype(np.float32)
    return mask, labels


def _load_pilot_matrices(con: sqlite3.Connection, pilot_tids: list[int], train39_tids: list[int], policy_id: int):
    tidx = {t: i for i, t in enumerate(pilot_tids)}
    col = {t: j for j, t in enumerate(train39_tids)}
    W = np.zeros((len(pilot_tids), len(train39_tids)), dtype=np.float64)
    N = np.zeros((len(pilot_tids), len(train39_tids)), dtype=np.float64)
    ph_t = ",".join("?" * len(pilot_tids))
    ph_m = ",".join("?" * len(train39_tids))
    sql = (
        f"SELECT lo, hi, lo_wins, hi_wins, battles FROM cell WHERE policy_id = ? "
        f"AND ((lo IN ({ph_t}) AND hi IN ({ph_m})) OR (hi IN ({ph_t}) AND lo IN ({ph_m})))"
    )
    for lo, hi, lw, hw, n in con.execute(sql, [policy_id, *pilot_tids, *train39_tids, *pilot_tids, *train39_tids]):
        if lo in tidx and hi in col:
            W[tidx[lo], col[hi]] += lw
            N[tidx[lo], col[hi]] += n
        if hi in tidx and lo in col:
            W[tidx[hi], col[lo]] += hw
            N[tidx[hi], col[lo]] += n
    if not (N > 0).all():
        missing = int((N == 0).sum())
        raise RuntimeError(f"Policy {policy_id} missing {missing} pilot x train39 cells")
    return W / N


def fit_opponent_difficulty_and_beta(
    Y_fp: np.ndarray,
    Y_bc: np.ndarray,
    pred_fp: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Fit zero-mean Foul Play opponent difficulty offsets d_j and shrunk per-cell BC deviation slope beta."""
    d_j = (Y_fp - pred_fp[:, None]).mean(axis=0)
    d_j = d_j - d_j.mean()
    bc_dev = Y_bc - Y_bc.mean(axis=1, keepdims=True)
    fp_resid = Y_fp - pred_fp[:, None] - d_j[None, :]
    beta = float((bc_dev * fp_resid).sum() / max(float((bc_dev**2).sum()), 1e-12))
    return d_j.astype(np.float32), beta


def cross_validate_subset_labeler(
    pilot_tids: list[int],
    Y_fp: np.ndarray,
    Y_bc: np.ndarray,
    pred_fp: np.ndarray,
    *,
    sizes: tuple[int, ...] = (1, 5, 10, 20, 39),
    draws_per_team: int = 20,
    seed: int = 0,
) -> dict:
    """5-fold out-of-fold validation (same folds as issue #419, seed 419) comparing opponent-difficulty +
    shrunk BC deviation against the constant all-39 ridge prediction across subset sizes.

    Note: `pred_fp` comes from the full-pilot ridge fit, so absolute RMSE levels are mildly optimistic;
    fold-local `opp_diff` and `beta` are unaffected because `pred_fp` cancels in row centering."""
    _, FPM, *_ = _builder_deps()
    tidx = {t: i for i, t in enumerate(pilot_tids)}
    folds = FPM.make_folds(pilot_tids)
    oof_shift = np.zeros_like(Y_fp, dtype=np.float64)
    fold_betas = []
    for fold in folds:
        te = np.array([tidx[t] for t in fold], dtype=np.int64)
        te_set = set(te.tolist())
        tr = np.array([i for i in range(len(pilot_tids)) if i not in te_set], dtype=np.int64)
        d_j, beta = fit_opponent_difficulty_and_beta(Y_fp[tr], Y_bc[tr], pred_fp[tr])
        fold_betas.append(beta)
        bc_dev_te = Y_bc[te] - Y_bc[te].mean(axis=1, keepdims=True)
        oof_shift[te] = d_j[None, :] + beta * bc_dev_te

    rng = np.random.default_rng(seed)
    by_k = {}
    for k in sizes:
        trues, consts, subs = [], [], []
        for _ in range(draws_per_team):
            idx = np.argsort(rng.random((len(pilot_tids), Y_fp.shape[1])), axis=1)[:, :k]
            trues.append(np.take_along_axis(Y_fp, idx, axis=1).mean(axis=1))
            consts.append(pred_fp)
            delta = np.take_along_axis(oof_shift, idx, axis=1).mean(axis=1)
            subs.append(np.clip(pred_fp + delta, 0.0, 1.0))
        yt, yc, ys = map(np.concatenate, (trues, consts, subs))
        rmse_const = float(np.sqrt(np.mean((yc - yt) ** 2)))
        rmse_sub = float(np.sqrt(np.mean((ys - yt) ** 2)))
        by_k[str(k)] = dict(
            rmse_all39_const=round(rmse_const, 5),
            rmse_subset_model=round(rmse_sub, 5),
            rmse_gain=round(rmse_sub - rmse_const, 5),
            sd_vs_all39=round(float(np.std(ys - yc)), 5),
        )
    strict_pass = all(by_k[str(k)]["rmse_subset_model"] < by_k[str(k)]["rmse_all39_const"] for k in sizes if k < 39)
    exact_39 = by_k["39"]["sd_vs_all39"] == 0.0
    return dict(
        fold_betas=[round(b, 5) for b in fold_betas],
        by_subset_size=by_k,
        beats_const_for_all_k_lt_39=strict_pass,
        exact_all39_match=exact_39,
        passed=bool(strict_pass and exact_39),
    )


def _dist_summary(arr: np.ndarray) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    q = np.quantile(a, [0.05, 0.25, 0.5, 0.75, 0.95])
    return dict(
        mean=round(float(a.mean()), 5),
        sd=round(float(a.std()), 5),
        min=round(float(a.min()), 5),
        p05=round(float(q[0]), 5),
        p25=round(float(q[1]), 5),
        median=round(float(q[2]), 5),
        p75=round(float(q[3]), 5),
        p95=round(float(q[4]), 5),
        max=round(float(a.max()), 5),
    )


def _pin_validation_split(X_all: np.ndarray, ref_val_bytes: set[bytes], ref_train_bytes: set[bytes]):
    val = np.zeros(len(X_all), dtype=bool)
    new_indices = []
    pinned_val = pinned_train = 0
    for i, row in enumerate(X_all):
        b = row.tobytes()
        if b in ref_val_bytes:
            val[i] = True
            pinned_val += 1
        elif b in ref_train_bytes:
            pinned_train += 1
        else:
            new_indices.append(i)
    new_arr = np.array(new_indices, dtype=np.int64)
    n_new_val = round(VAL_SHARE * len(new_arr))
    if n_new_val > 0:
        pick = np.random.default_rng(VAL_SEED).permutation(len(new_arr))[:n_new_val]
        val[new_arr[pick]] = True
    return val, dict(
        pinned_from_shuffled_only_train=pinned_train,
        pinned_from_shuffled_only_val=pinned_val,
        new_corpus_train=len(new_arr) - n_new_val,
        new_corpus_val=n_new_val,
    )


def _load_pilot_fit(con: sqlite3.Connection, split: dict, pred_map: dict[int, float]):
    _, _, _, _, LD65, *_ = _builder_deps()
    pilot = json.loads(PILOT_JSON.read_text())
    pilot_tids = [int(t) for t in pilot["team_ids"]]
    meta_ids = LD65.meta_team_ids(con, split)
    train39_tids = [meta_ids[m] for m in split["training"]]
    Y_fp = _load_pilot_matrices(con, pilot_tids, train39_tids, FP_POLICY_ID)
    Y_bc = _load_pilot_matrices(con, pilot_tids, train39_tids, BC_POLICY_ID)
    pilot_pred = np.array([pred_map[t] for t in pilot_tids], dtype=np.float64)
    opp_diff, beta = fit_opponent_difficulty_and_beta(Y_fp, Y_bc, pilot_pred)
    cv_report = cross_validate_subset_labeler(pilot_tids, Y_fp, Y_bc, pilot_pred)
    return opp_diff, beta, cv_report, len(pilot_tids)


def _subset_noise_summary(pred_fp, bc_dev, opp_diff, battled, beta, seed=6500):
    out = {}
    for label, lo, hi in (("all_39", 39, 39), ("subset_10_39", 10, 39), ("subset_1_39", 1, 39)):
        _, y = subset_foul_play_labels(pred_fp, bc_dev, opp_diff, battled, beta, np.random.default_rng(seed), lo, hi)
        diff = y - pred_fp
        out[label] = dict(
            mean=round(float(y.mean()), 5),
            sd=round(float(y.std()), 5),
            sd_minus_all39=round(float(diff.std()), 5),
            max_abs_minus_all39=round(float(np.abs(diff).max()), 5),
        )
    return out


def build_table(
    *,
    db_path: Path | None = None,
    source_path: Path | None = None,
    ref_table_path: Path | None = None,
    out_name: str = DEFAULT_NAME,
    out_dir: Path | None = None,
) -> dict:
    t0 = time.perf_counter()
    X, _, HO, LD, LD65, LD84, OS, T = _builder_deps()
    db_path = Path(db_path or LD65.DB)
    source_path = Path(source_path or SOURCE_65)
    out_dir = Path(out_dir or X.RES)
    out_path = out_dir / f"{out_name}.npz"
    counts_path = out_dir / f"{out_name}_counts.json"
    ref_table_path = Path(ref_table_path or (X.RES / "lossdata84_shuffled_only.npz"))

    _, V48, *_ = X.setup()
    Vreg = T.regulation_vocab()
    rejects = LD84.table_rejects(Vreg)
    held = HO.identities()
    test_keys = {HO.row_key(r, V48) for r in LD.test_split(V48, nature_as_serious=False)[0]} | {
        HO.row_key(r, V48) for r in LD.test_split(V48, nature_as_serious=True)[0]
    }

    split = OS.load()
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    pred_row = con.execute(
        "SELECT predictor_id, predictor_name, kind, target_policy_id, input_policy_id, training_n, git_commit, created_at "
        "FROM team_score_predictor WHERE predictor_name = ?",
        (PREDICTOR_NAME,),
    ).fetchone()
    if pred_row is None:
        raise RuntimeError(f"Predictor {PREDICTOR_NAME!r} not found in team_score_predictor")
    predictor_id = int(pred_row[0])
    pred_map = dict(
        con.execute("SELECT team_id, pred_win_rate FROM team_predicted_score WHERE predictor_id = ?", (predictor_id,)).fetchall()
    )

    opp_diff, beta, cv_report, n_pilot = _load_pilot_fit(con, split, pred_map)
    if not cv_report["passed"]:
        raise RuntimeError(f"5-fold CV preflight failed: {cv_report}")

    src = np.load(source_path)
    src_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    X_raw = src["X"].astype(np.int16)
    C_raw = src["C"]
    tids_raw = src["team_id"].astype(np.int32)
    val_dist_raw = src["val_dist"].astype(np.int8)

    missing_pred = np.array([int(t) not in pred_map for t in tids_raw], dtype=bool)
    near_val = val_dist_raw <= EXCLUDE_WITHIN
    row_keys_48 = [HO.row_key(r, Vreg) for r in X_raw]
    in_held = np.array([k in held for k in row_keys_48], dtype=bool)
    in_test = np.array([k in test_keys for k in row_keys_48], dtype=bool)
    wrong_stone = rejects(X_raw)
    keep = ~(missing_pred | near_val | in_held | in_test | wrong_stone)

    X_all = X_raw[keep]
    C_all = C_raw[keep]
    tids_all = tids_raw[keep]
    val_dist_all = val_dist_raw[keep]
    pred_fp_all = np.array([pred_map[int(t)] for t in tids_all], dtype=np.float32)
    bc_dev_all, battled_all = compute_bc_deviation(C_all)

    ref = np.load(ref_table_path)
    ref_sha = hashlib.sha256(ref_table_path.read_bytes()).hexdigest()
    ref_val_mask = ref["all_val"].astype(bool)
    ref_val_bytes = {r.tobytes() for r in ref["all_X"][ref_val_mask].astype(np.int16)}
    ref_train_bytes = {r.tobytes() for r in ref["all_X"][~ref_val_mask].astype(np.int16)}
    all_val, split_breakdown = _pin_validation_split(X_all, ref_val_bytes, ref_train_bytes)

    assert LD84.legal_stat_points(X_all), "Stat Points outside Regulation M-B limits"
    train_bytes = {r.tobytes() for r in X_all[~all_val]}
    assert not (train_bytes & ref_val_bytes), "Validation row of lossdata84_shuffled_only.npz leaked into training"
    side_rejects = LD84.tables_check_by_side(Vreg, X_all, all_val)
    assert not any(side_rejects.values()), f"Saved rows fail legal Pokémon construction tables: {side_rejects}"

    import nats_check as NC
    import train84 as TR

    picked, _ = NC.held_out_teams(TR)
    nats_overlap = sum(r.astype(np.int16).tobytes() in train_bytes for r in picked)
    assert nats_overlap == 0, f"{nats_overlap} nats_check held-out teams leaked into training"

    arrays = dict(
        all_X=X_all.astype(np.int16),
        all_W=pred_fp_all.astype(np.float32),
        all_val=all_val.astype(bool),
        all_bc_dev=bc_dev_all.astype(np.float16),
        all_battled=battled_all.astype(bool),
        opp_diff=opp_diff.astype(np.float32),
        beta=np.array(beta, dtype=np.float32),
        all_team_id=tids_all.astype(np.int32),
        all_val_dist=val_dist_all.astype(np.int8),
    )
    LD84.save_npz(out_path, arrays)
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()

    subset_stats = _subset_noise_summary(pred_fp_all[~all_val], bc_dev_all[~all_val], opp_diff, battled_all[~all_val], beta)
    counts = dict(
        table=out_path.name,
        sha256=sha256,
        source_table=dict(name=source_path.name, sha256=src_sha, rows=len(X_raw)),
        reference_table=dict(name=ref_table_path.name, sha256=ref_sha),
        split_sha256=hashlib.sha256(OS.MANIFEST.read_bytes()).hexdigest(),
        predictor=dict(
            predictor_id=predictor_id,
            predictor_name=pred_row[1],
            kind=pred_row[2],
            target_policy_id=pred_row[3],
            input_policy_id=pred_row[4],
            training_n=pred_row[5],
            git_commit=pred_row[6],
            created_at=pred_row[7],
        ),
        pilot_fit=dict(
            pilot_teams=n_pilot,
            training_opponents=len(split["training"]),
            opp_diff_min=round(float(opp_diff.min()), 5),
            opp_diff_max=round(float(opp_diff.max()), 5),
            opp_diff_sd=round(float(opp_diff.std()), 5),
            opp_diff_mean=round(float(opp_diff.mean()), 8),
            beta=round(float(beta), 5),
            opp_diff_by_opponent={m: round(float(d), 5) for m, d in zip(split["training"], opp_diff)},
        ),
        dropped=dict(
            missing_prediction=int(missing_pred.sum()),
            near_validation_within_1_swap=int(near_val.sum()),
            heldout_51_100=int(in_held.sum()),
            test_500=int(in_test.sum()),
            wrong_mega_stone=int(wrong_stone.sum()),
            total_dropped=int((~keep).sum()),
        ),
        rows=len(X_all),
        train_rows=int((~all_val).sum()),
        val_rows=int(all_val.sum()),
        val_share=round(float(all_val.mean()), 5),
        split_breakdown=split_breakdown,
        nats_check_heldout_overlap_with_train=int(nats_overlap),
        tables_check_rejects=side_rejects,
        all_W_foul_play_ridge=_dist_summary(pred_fp_all),
        subset_label_stats_train=subset_stats,
        preflight=dict(
            pilot_5fold_cv=cv_report,
            wrong_stone_rejected=0,
            heldout_51_100_rows=0,
            nats_check_overlap=int(nats_overlap),
        ),
        seconds=round(time.perf_counter() - t0, 2),
    )
    counts_path.write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts, indent=1), flush=True)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default=None)
    ap.add_argument("--source", default=None)
    ap.add_argument("--name", default=DEFAULT_NAME)
    a = ap.parse_args(argv)
    build_table(db_path=a.db, source_path=a.source, out_name=a.name)


if __name__ == "__main__":
    main()
