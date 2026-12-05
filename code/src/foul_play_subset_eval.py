"""Evaluation and ECharts storyboard for the Foul Play subset-size experiment (map #115, issue #118 rerun).

Compares the three 84-field absorbing mask diffusion arms trained on `lossdata84_foul_play_subset.npz`
with the confirmed early-phase-change recipe (linear masking, table-free loss, GIDD 5e-4 -> 5e-5 cosine LR,
fixed 0.999 EMA, wrong-stone filtered, per-epoch unconstrained rule-breaking logs):

  - All 39 opponents per label (`fp_subset_39`, control)
  - 10 to 39 opponents per label (`fp_subset_10_39`)
  - 1 to 39 opponents per label (`fp_subset_1_39`)

Pipeline:
  1. `nats`: held-out nats check (1,024 shared held-out teams, 0 leakage, tables on/off, 16-order gap,
     256-team unconstrained first-try legality) via `nats_check.score`.
  2. `sample`: draw 8 asks (2/24..16/24) x 3 seeds x 32 Showdown-legal non-held-out teams (768 teams/arm).
  3. `battle`: battle every team under Foul Play deterministic argmax (`rust_foulplay_det`, 30,000 iterations,
     1 sample, 1 battle per 49 distinct top-50 meta teams, slots shuffled) in the shared SQLite DB.
  4. `report`: split every team's Foul Play score into the 39 training opponents (primary), 10 validation
     opponents (secondary), and all 49 meta teams; compute phase-change epochs, bootstrap 95% CIs,
     rule-breaking logs, diversity/novelty, JSON summary, and standalone interactive ECharts HTML pages.

    /tmp/vgc-pilot/.venv/bin/python code/src/foul_play_subset_eval.py nats
    /tmp/vgc-pilot/.venv/bin/python code/src/foul_play_subset_eval.py sample
    /tmp/vgc-pilot/.venv/bin/python code/src/foul_play_subset_eval.py battle
    /tmp/vgc-pilot/.venv/bin/python code/src/foul_play_subset_eval.py report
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
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, "/tmp/vgc-pilot/src")
sys.path.insert(0, str(HERE))
import lossdown as L

sys.path.insert(0, str(HERE))
import asked_vs_got as X
import diffusion84 as M
import echarts_chart as EC
import foul_play_ridge_eval as FPE
import grid_seeds
import line_up_yield as LY
import lossdata65 as LD65
import matchup_cache_metrics as MCM
import matchup_db as MDB
import nats_check as NC
import opponent_split as OS
import rust_matchup_runner as RMR

OUT_DIR = Path(os.environ.get("FP_SUBSET_EVAL_OUT", Path.home() / "vgc-data" / "foul_play_subset_eval"))
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "foul-play-subset-size-labels"
TABLE_NAME = "lossdata84_foul_play_subset.npz"
ASKS = (2, 4, 6, 8, 10, 12, 14, 16)
SUPPORT_ASKS = (2, 4, 6, 8, 10, 12, 14)
HIGH_ASKS = (12, 14, 16)
SEEDS = (1, 2, 3)
KEEP = 32
BATCH = 64
MAX_TRIES = 1280
GUIDANCE = 2.0
PER_CELL = 1
BOOTSTRAP = 10_000
BOOT_SEED = 20261203

ARMS = {
    "fp_subset_39": dict(
        reader="All 39 opponents per label",
        short="All 39 opponents (control)",
        checkpoint="stat84_fp_subset_39_linear_lr5e4_min5e5_no_table_loss_es3_cap80",
        color="#2563eb",
    ),
    "fp_subset_10_39": dict(
        reader="10 to 39 opponents per label",
        short="10 to 39 opponents",
        checkpoint="stat84_fp_subset_10_39_linear_lr5e4_min5e5_no_table_loss_es3_cap80",
        color="#10b981",
    ),
    "fp_subset_1_39": dict(
        reader="1 to 39 opponents per label",
        short="1 to 39 opponents",
        checkpoint="stat84_fp_subset_1_39_linear_lr5e4_min5e5_no_table_loss_es3_cap80",
        color="#f59e0b",
    ),
}
ARM_ORDER = ("fp_subset_39", "fp_subset_10_39", "fp_subset_1_39")


def checkpoint_path(arm: str) -> Path:
    return L.CK / f"{ARMS[arm]['checkpoint']}.pt"


def run_json_path(arm: str) -> Path:
    return X.RES / f"{ARMS[arm]['checkpoint']}.json"


def state_path(out_dir: Path, smoke: bool = False) -> Path:
    return Path(out_dir) / f"fp_subset_h2h{'_smoke' if smoke else ''}.json"


def nats_dir(out_dir: Path) -> Path:
    return Path(out_dir) / "nats_check"


def phase_change_midpoint(curves: list[dict], window: int = 10) -> float | None:
    """Epoch where validation loss crosses halfway down its steepest `window`-epoch drop (matching #542)."""
    pts = [(int(c["epoch"]), float(c["val_loss"])) for c in curves if "val_loss" in c]
    if len(pts) <= window:
        return None
    best = max(range(len(pts) - window), key=lambda i: pts[i][1] - pts[i + window][1])
    y_hi, y_lo = pts[best][1], pts[best + window][1]
    if y_hi - y_lo < 0.05:
        return None
    mid = 0.5 * (y_hi + y_lo)
    for j in range(best, best + window):
        e0, v0 = pts[j]
        e1, v1 = pts[j + 1]
        if v0 >= mid >= v1 and v0 > v1:
            return round(e0 + (v0 - mid) / (v0 - v1) * (e1 - e0), 2)
    return float(pts[best][0])


def first_legality_epoch(curves: list[dict], illegal_below: float = 0.95) -> int | None:
    """First epoch where unconstrained 64-team illegal share falls below `illegal_below`."""
    for c in curves:
        if "illegal_share" in c and float(c["illegal_share"]) < illegal_below:
            return int(c["epoch"])
    return None


def summarize_training_curve(arm: str) -> dict | None:
    path = run_json_path(arm)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    curves = data.get("curves", [])
    last10 = curves[-10:] if len(curves) >= 10 else curves
    rule_keys = sorted({k for c in curves for k in c.get("rule_shares", {})})
    last10_rules = {
        k: round(float(np.mean([c.get("rule_shares", {}).get(k, 0.0) for c in last10])), 4) for k in rule_keys
    }
    final = curves[-1] if curves else {}
    total_minutes = round(float(final["minutes"]), 1) if "minutes" in final else data.get("minutes")
    return dict(
        arm=arm,
        reader=ARMS[arm]["reader"],
        checkpoint=ARMS[arm]["checkpoint"],
        n_train=data.get("n_train"),
        best_epoch=data.get("best_epoch"),
        stopped_epoch=data.get("stopped_epoch"),
        best_val_loss=round(float(data["best_val_loss"]), 5) if "best_val_loss" in data else None,
        minutes=total_minutes,
        resumed_segment_minutes=data.get("minutes"),
        phase_midpoint_epoch=phase_change_midpoint(curves),
        transition_illegal_lt_95_epoch=first_legality_epoch(curves, 0.95),
        final_illegal_share=round(float(final["illegal_share"]), 4) if "illegal_share" in final else None,
        last10_mean_illegal_share=round(float(np.mean([c["illegal_share"] for c in last10 if "illegal_share" in c])), 4)
        if any("illegal_share" in c for c in last10)
        else None,
        last10_rule_shares=last10_rules,
        epochs=[int(c["epoch"]) for c in curves],
        train_loss=[round(float(c["train_loss"]), 5) for c in curves if "train_loss" in c],
        val_loss=[round(float(c["val_loss"]), 5) for c in curves if "val_loss" in c],
        illegal_share=[round(float(c["illegal_share"]), 4) for c in curves if "illegal_share" in c],
        rule_shares_by_epoch={
            k: [round(float(c.get("rule_shares", {}).get(k, 0.0)), 4) for c in curves] for k in rule_keys
        },
    )


def run_nats(out_dir: Path = OUT_DIR, arms: list[str] | None = None):
    nd = nats_dir(out_dir)
    nd.mkdir(parents=True, exist_ok=True)
    summary_path = Path(out_dir) / "nats_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for arm in arms or list(ARM_ORDER):
        ck_name = ARMS[arm]["checkpoint"]
        ck_file = checkpoint_path(arm)
        ck_sha = hashlib.sha256(ck_file.read_bytes()).hexdigest() if ck_file.exists() else None
        out_json = nd / f"{ck_name}.json"
        cached_sha = summary.get(arm, {}).get("checkpoint_sha256")
        if not out_json.exists() or (ck_sha and cached_sha and cached_sha != ck_sha):
            NC.score(ck_name, out=nd)
        res = json.loads(out_json.read_text())
        summary[arm] = dict(
            reader=ARMS[arm]["reader"],
            checkpoint=ck_name,
            checkpoint_sha256=ck_sha,
            held_out_status=res["held_out"]["status"],
            nats_tables_on=round(float(res["modes"]["tables on"]["nats"]), 3),
            nats_tables_off=round(float(res["modes"]["tables off"]["nats"]), 3),
            order_gap_on=round(float(res["modes"]["tables on"]["order_gap"]["mean"]), 3),
            order_gap_off=round(float(res["modes"]["tables off"]["order_gap"]["mean"]), 3),
            first_try_legal_256=round(float(res["first_try_legality"]["share"]), 4) if res.get("first_try_legality") else None,
            rule_shares_256=res["first_try_legality"].get("rule_shares") if res.get("first_try_legality") else None,
        )
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


def run_sample(out_dir: Path = OUT_DIR, smoke: bool = False, arms: list[str] | None = None):
    out_dir = Path(out_dir)
    path = state_path(out_dir, smoke)
    state = FPE.load_state(path)
    asks = (4, 12) if smoke else ASKS
    seeds = (1,) if smoke else SEEDS
    keep = 2 if smoke else KEEP
    batch = 8 if smoke else BATCH
    max_tries = 64 if smoke else MAX_TRIES

    for arm in arms or list(ARM_ORDER):
        ck = checkpoint_path(arm)
        if not ck.exists():
            raise FileNotFoundError(f"Checkpoint missing for {arm}: {ck}")
        sha = hashlib.sha256(ck.read_bytes()).hexdigest()
        prev = state["arms"].get(arm)
        if prev and prev.get("checkpoint_sha256") not in (None, sha):
            raise SystemExit(f"{arm}: {path} already holds teams from another checkpoint SHA")
        seed0 = prev["seed0"] if prev and prev.get("seed0") else grid_seeds.seed0(f"fp_subset_h2h_{arm}", path)
        state["arms"][arm] = dict(
            **ARMS[arm],
            table=TABLE_NAME,
            checkpoint_file=ck.name,
            checkpoint_sha256=sha,
            seed0=seed0,
            guidance=GUIDANCE,
            keep=keep,
            asks=list(asks),
            seeds=list(seeds),
        )
        FPE.save_state(path, state)

        if all(FPE.cell_tag(arm, k, s) in state["cells"] for s in seeds for k in asks):
            print(f"[{arm}] all {len(asks) * len(seeds)} cells already sampled", flush=True)
            continue
        model = M.Model84.load(ck)
        for s in seeds:
            for k in asks:
                tag = FPE.cell_tag(arm, k, s)
                if tag in state["cells"]:
                    continue
                t0 = time.perf_counter()
                kept, stats, counts = FPE.draw_cell(model, k / 24, seed0, s, keep, batch, max_tries, repair=True)
                state["cells"][tag] = dict(
                    arm=arm,
                    numerator=k,
                    ask=k / 24,
                    seed=s,
                    **counts,
                    pastes=kept,
                    stat_points=stats,
                    div=FPE.subset_diversity(kept, seed0 + s),
                )
                FPE.save_state(path, state)
                print(
                    f"  {tag:32s} kept {len(kept):2d} · legal {counts['legal']:6.1%} · "
                    f"eff_sp {(state['cells'][tag]['div'] or {}).get('effective_species', 0):.1f} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    print("FP_SUBSET_SAMPLE_DONE", flush=True)


def run_battle(out_dir: Path = OUT_DIR, smoke: bool = False, workers: int = 8, arms: list[str] | None = None):
    if MDB.SLOT_ORDER != "shuffled":
        raise SystemExit(f"VGC_SLOT_ORDER={MDB.SLOT_ORDER}: Foul Play evaluation must shuffle slots")
    out_dir = Path(out_dir)
    path = state_path(out_dir, smoke)
    state = FPE.load_state(path)
    use_shared = not smoke
    target_db = MDB.DEFAULT_DB if use_shared else (out_dir / "fp_subset_h2h_smoke.sqlite")
    con = MDB.connect(target_db) if use_shared else FPE.init_private_db(target_db)
    ev_root = out_dir / f"evidence{'_smoke' if smoke else ''}"
    runner = RMR.RustMatchupRunner(
        policy="rust_foulplay_det",
        samples=1,
        iterations=30_000,
        workers=workers,
        flush_every=100,
        evidence=None,
    )
    RMR.EVIDENCE = ev_root
    pid = runner.register(con)
    state["battle_policy"] = dict(
        policy_id=pid,
        policy=runner.policy,
        iterations=runner.iterations,
        samples=runner.samples,
        per_cell=PER_CELL,
        db=str(target_db),
        shared_db=use_shared,
    )
    FPE.save_state(path, state)

    selected = set(arms or ARM_ORDER)
    ordered_tags = sorted(t for t, c in state["cells"].items() if c["arm"] in selected)
    train_hashes = MCM.load_training_team_hashes(X.RES / TABLE_NAME) if (X.RES / TABLE_NAME).exists() else None
    for tag in ordered_tags:
        cell = state["cells"][tag]
        if MCM.cell_scored_for_db(cell, target_db, use_shared):
            continue
        arm_key = cell["arm"]
        seed0 = state["arms"][arm_key]["seed0"]
        t0 = time.perf_counter()
        if "cache_plan" not in cell:
            cell["cache_plan"] = MCM.plan_pastes_cache_metrics(
                con,
                cell["pastes"],
                per_cell=PER_CELL,
                origin=f"fp_subset_eval:{tag}",
                arm_origin_prefix=(f"fp_subset_eval:{arm_key}_",),
                policy_id=pid,
                training_hashes=train_hashes,
            )
            FPE.save_state(path, state)
        scores, cmetrics = MCM.score_pastes_instrumented(
            con,
            cell["pastes"],
            per_cell=PER_CELL,
            seed=seed0 + cell["seed"],
            origin=f"fp_subset_eval:{tag}",
            arm_origin_prefix=(f"fp_subset_eval:{arm_key}_",),
            policy_id=pid,
            runner=runner,
            training_hashes=train_hashes,
            pre_battle_plan=cell["cache_plan"],
        )
        ok = all(s["score"] is not None and s["coverage"] == s["columns"] and s["battles"] >= PER_CELL * s["columns"] for s in scores)
        if not ok:
            print(f"  {tag} INCOMPLETE; left for resume", flush=True)
            continue
        cell["y"] = [float(s["score"]) for s in scores]
        cell["battles"] = int(sum(s["battles"] for s in scores))
        cell["team_ids"] = [int(s["team_id"]) for s in scores]
        cell["cache_metrics"] = cmetrics
        cell.pop("cache_plan", None)
        cell["battle_db"] = str(target_db)
        FPE.save_state(path, state)
        print(
            f"  {tag:32s} FP win {np.mean(cell['y']):.3f} ({cell['battles']} battles, "
            f"cache {cmetrics['db_cache_hit_rate']:.1%}, {(time.perf_counter() - t0)/60:.1f} min)",
            flush=True,
        )
    print("FP_SUBSET_BATTLE_DONE", flush=True)


def _load_split_scores(db_file: str, policy_id: int, team_ids: list[int]) -> dict[int, dict[str, float]]:
    """For each team_id, compute Foul Play win rate against training (39), validation (10), and all49 opponents."""
    con = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    split = OS.load()
    meta_ids = LD65.meta_team_ids(con, split)
    train_set = {meta_ids[m] for m in split["training"]}
    val_set = {meta_ids[m] for m in split["validation"]}
    all_meta = train_set | val_set
    uniq = sorted(set(int(t) for t in team_ids))
    acc = {t: {"training": [0, 0], "validation": [0, 0], "all49": [0, 0]} for t in uniq}
    ph_m = ",".join("?" * len(all_meta))
    meta_list = sorted(all_meta)
    for start in range(0, len(uniq), 400):
        chunk = uniq[start : start + 400]
        ph_t = ",".join("?" * len(chunk))
        sql = (
            f"SELECT lo, hi, lo_wins, hi_wins, battles FROM cell WHERE policy_id = ? "
            f"AND ((lo IN ({ph_t}) AND hi IN ({ph_m})) OR (hi IN ({ph_t}) AND lo IN ({ph_m})))"
        )
        for lo, hi, lw, hw, n in con.execute(sql, [policy_id, *chunk, *meta_list, *chunk, *meta_list]):
            for me, op, w in ((lo, hi, lw), (hi, lo, hw)):
                if me in acc and op in all_meta:
                    side = "training" if op in train_set else "validation"
                    acc[me][side][0] += w
                    acc[me][side][1] += n
                    acc[me]["all49"][0] += w
                    acc[me]["all49"][1] += n
    out = {}
    for t, sides in acc.items():
        out[t] = {s: (w / n if n else float("nan")) for s, (w, n) in sides.items()}
    return out


def diff_ci_cluster_bootstrap(
    vals_a: list[float],
    groups_a: list,
    vals_b: list[float],
    groups_b: list,
    *,
    boot: int = BOOTSTRAP,
    seed: int = BOOT_SEED,
) -> dict:
    """Cluster-bootstrap 95% CI for mean(vals_a) - mean(vals_b), resampling whole 6-species line-up clusters."""
    def _cluster_means(vals, groups, rng):
        sums, counts = {}, {}
        for v, g in zip(vals, groups):
            sums[g] = sums.get(g, 0.0) + float(v)
            counts[g] = counts.get(g, 0) + 1
        keys = sorted(sums)
        s_arr = np.array([sums[k] for k in keys], dtype=np.float64)
        c_arr = np.array([counts[k] for k in keys], dtype=np.float64)
        idx = rng.integers(0, len(keys), size=(boot, len(keys)))
        return s_arr[idx].sum(axis=1) / c_arr[idx].sum(axis=1), len(keys)

    rng = np.random.default_rng(seed)
    ma, na = _cluster_means(vals_a, groups_a, rng)
    mb, nb = _cluster_means(vals_b, groups_b, rng)
    d = ma - mb
    lo, hi = np.quantile(d, [0.025, 0.975])
    return dict(
        diff=float(np.mean(vals_a) - np.mean(vals_b)),
        lo=float(lo),
        hi=float(hi),
        clusters_a=int(na),
        clusters_b=int(nb),
    )


def _summarize_arm_side(cells: list[dict], score_map: dict[int, dict[str, float]], side: str, train_lus: set) -> dict:
    by_ask = {}
    by_ask_lu = {}
    for c in cells:
        pairs = [
            (score_map[int(tid)][side], LY.line_up(paste))
            for tid, paste in zip(c.get("team_ids", []), c.get("pastes", []))
            if int(tid) in score_map and np.isfinite(score_map[int(tid)][side])
        ]
        by_ask.setdefault(c["numerator"], []).extend([v for v, _ in pairs])
        by_ask_lu.setdefault(c["numerator"], []).extend([lu for _, lu in pairs])
    asks_present = sorted(k for k, v in by_ask.items() if v)
    per_ask = []
    for k in asks_present:
        at = [c for c in cells if c["numerator"] == k]
        y = np.array(by_ask[k], dtype=np.float64)
        ci = FPE.mean_ci_bootstrap(y, boot=BOOTSTRAP, seed=BOOT_SEED + k)
        pastes = [p for c in at for p in c["pastes"]]
        lus = [LY.line_up(p) for p in pastes]
        eff_sp = float(np.mean([c["div"]["effective_species"] for c in at if c.get("div")]))
        sp_totals = [sum(evs.values()) for c in at for team in c.get("stat_points", []) for _, evs in team]
        per_ask.append(
            dict(
                numerator=k,
                ask=k / 24.0,
                win=round(ci["mean"], 5),
                lo=round(ci["lo"], 5),
                hi=round(ci["hi"], 5),
                n=ci["n"],
                share_ge_050=round(float((y >= 0.50).mean()), 4),
                distinct_lineups=len(set(lus)),
                effective_species=round(eff_sp, 3),
                novel_share=round(float(np.mean([lu not in train_lus for lu in lus])), 4) if lus else None,
                mean_stat_points=round(float(np.mean(sp_totals)), 3) if sp_totals else None,
            )
        )
    all_y = np.concatenate([np.asarray(by_ask[k], dtype=np.float64) for k in asks_present])
    high_y = np.concatenate([np.asarray(by_ask[k], dtype=np.float64) for k in HIGH_ASKS if k in by_ask])
    peak_row = max(per_ask, key=lambda r: r["win"])
    sup_asks = [k for k in SUPPORT_ASKS if k in by_ask]
    mse_sup = FPE.ask_mse_bootstrap(by_ask, sup_asks, boot=BOOTSTRAP, seed=BOOT_SEED + 101)
    mse_all = FPE.ask_mse_bootstrap(by_ask, asks_present, boot=BOOTSTRAP, seed=BOOT_SEED + 202)
    xs = np.array([r["ask"] for r in per_ask], dtype=np.float64)
    ys = np.array([r["win"] for r in per_ask], dtype=np.float64)
    slope = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 else None
    corr = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) >= 2 else None
    all_pastes = [p for c in cells for p in c["pastes"]]
    all_lus = [LY.line_up(p) for p in all_pastes]
    return dict(
        pooled=FPE.mean_ci_bootstrap(all_y, boot=BOOTSTRAP, seed=BOOT_SEED + 1),
        high_band=FPE.mean_ci_bootstrap(high_y, boot=BOOTSTRAP, seed=BOOT_SEED + 2),
        high_share_ge_050=round(float((high_y >= 0.50).mean()), 4),
        peak_ask=peak_row["numerator"],
        peak=dict(win=peak_row["win"], lo=peak_row["lo"], hi=peak_row["hi"]),
        mse_support=dict(mse=round(mse_sup["mse"], 6), lo=round(mse_sup["lo"], 6), hi=round(mse_sup["hi"], 6)),
        mse_all=dict(mse=round(mse_all["mse"], 6), lo=round(mse_all["lo"], 6), hi=round(mse_all["hi"], 6)),
        slope=round(slope, 4) if slope is not None else None,
        pearson_r=round(corr, 4) if corr is not None else None,
        distinct_lineups_total=len(set(all_lus)),
        novel_share_total=round(float(np.mean([lu not in train_lus for lu in all_lus])), 4) if all_lus else None,
        overall_effective_species=round(float(np.mean([r["effective_species"] for r in per_ask])), 3),
        per_ask=per_ask,
        _by_ask=by_ask,
        _by_ask_lu=by_ask_lu,
        _mse_sup_boot=mse_sup["boot_samples"],
    )


def _pairwise_comparisons(arm_summaries: dict, side: str) -> dict:
    pairs = (("fp_subset_10_39", "fp_subset_39"), ("fp_subset_1_39", "fp_subset_39"), ("fp_subset_1_39", "fp_subset_10_39"))
    out = {}
    for a, b in pairs:
        if a not in arm_summaries or b not in arm_summaries:
            continue
        sa, sb = arm_summaries[a][side], arm_summaries[b][side]
        pa, pb = sa["peak_ask"], sb["peak_ask"]
        peak_d = FPE.diff_ci_bootstrap(sa["_by_ask"][pa], sb["_by_ask"][pb], boot=BOOTSTRAP, seed=BOOT_SEED + 301)
        peak_cl = diff_ci_cluster_bootstrap(
            sa["_by_ask"][pa], sa["_by_ask_lu"][pa], sb["_by_ask"][pb], sb["_by_ask_lu"][pb], boot=BOOTSTRAP, seed=BOOT_SEED + 401
        )
        high_a = [v for k in HIGH_ASKS if k in sa["_by_ask"] for v in sa["_by_ask"][k]]
        high_b = [v for k in HIGH_ASKS if k in sb["_by_ask"] for v in sb["_by_ask"][k]]
        high_lu_a = [lu for k in HIGH_ASKS if k in sa["_by_ask_lu"] for lu in sa["_by_ask_lu"][k]]
        high_lu_b = [lu for k in HIGH_ASKS if k in sb["_by_ask_lu"] for lu in sb["_by_ask_lu"][k]]
        high_d = FPE.diff_ci_bootstrap(high_a, high_b, boot=BOOTSTRAP, seed=BOOT_SEED + 302)
        high_cl = diff_ci_cluster_bootstrap(high_a, high_lu_a, high_b, high_lu_b, boot=BOOTSTRAP, seed=BOOT_SEED + 402)
        all_a = np.concatenate(list(sa["_by_ask"].values()))
        all_b = np.concatenate(list(sb["_by_ask"].values()))
        pool_d = FPE.diff_ci_bootstrap(all_a, all_b, boot=BOOTSTRAP, seed=BOOT_SEED + 303)
        dm = sa["_mse_sup_boot"] - sb["_mse_sup_boot"]
        lo, hi = np.quantile(dm, [0.025, 0.975])
        out[f"{a}_minus_{b}"] = dict(
            peak=peak_d,
            peak_lineup_cluster=peak_cl,
            high_band=high_d,
            high_band_lineup_cluster=high_cl,
            pooled=pool_d,
            mse_support=dict(diff=round(sa["mse_support"]["mse"] - sb["mse_support"]["mse"], 6), lo=round(float(lo), 6), hi=round(float(hi), 6)),
        )
    return out


def _write_training_chart(summary: dict, art_dir: Path):
    tr_arms = [summary["training"][a] for a in ARM_ORDER if summary["training"].get(a)]
    if not tr_arms:
        return
    epochs = tr_arms[0]["epochs"]
    n_train = tr_arms[0].get("n_train")
    n_train_str = f"{int(n_train):,}" if n_train is not None else "training"
    series = []
    for t in tr_arms:
        c = ARMS[t["arm"]]["color"]
        mp = t["phase_midpoint_epoch"]
        lbl = f"{ARMS[t['arm']]['short']} (ep {mp:.1f})"
        series.append(dict(
            name=lbl, type="line", xAxisIndex=0, yAxisIndex=0, data=t["val_loss"],
            showSymbol=False, lineStyle=dict(width=2.5, color=c), itemStyle=dict(color=c),
            emphasis=dict(focus="series"),
        ))
        if t.get("train_loss"):
            series.append(dict(
                name=lbl, type="line", xAxisIndex=0, yAxisIndex=0, data=t["train_loss"],
                showSymbol=False, lineStyle=dict(width=1.4, type="dashed", opacity=0.6, color=c),
                itemStyle=dict(color=c), tooltip=dict(show=False),
            ))
        series.append(dict(
            name=lbl, type="line", xAxisIndex=1, yAxisIndex=1,
            data=[round(100.0 * v, 1) for v in t["illegal_share"]],
            showSymbol=False, lineStyle=dict(width=2.5, color=c), itemStyle=dict(color=c),
            emphasis=dict(focus="series"),
        ))
        sp_rule = t.get("rule_shares_by_epoch", {}).get("Stat Points over 66", [])
        mv_rule = t.get("rule_shares_by_epoch", {}).get("move the species can't learn", [])
        series.append(dict(
            name=lbl, type="line", xAxisIndex=2, yAxisIndex=2,
            data=[round(100.0 * v, 1) for v in sp_rule],
            showSymbol=False, lineStyle=dict(width=2.2, color=c), itemStyle=dict(color=c),
            emphasis=dict(focus="series"),
        ))
        series.append(dict(
            name=lbl, type="line", xAxisIndex=3, yAxisIndex=3,
            data=[round(100.0 * v, 1) for v in mv_rule],
            showSymbol=False, lineStyle=dict(width=2.2, color=c), itemStyle=dict(color=c),
            emphasis=dict(focus="series"),
        ))
    opt = dict(
        tooltip=dict(trigger="axis", axisPointer=dict(type="cross")),
        legend=dict(top=4),
        grid=[
            dict(left=64, right=24, top=60, height="22%"),
            dict(left=64, right=24, top="36%", height="21%"),
            dict(left=64, right="53%", top="66%", height="21%"),
            dict(left="54%", right=24, top="66%", height="21%"),
        ],
        xAxis=[
            dict(type="category", gridIndex=0, data=epochs, name="Epoch", nameLocation="middle", nameGap=22),
            dict(type="category", gridIndex=1, data=epochs, name="Epoch", nameLocation="middle", nameGap=22),
            dict(type="category", gridIndex=2, data=epochs, name="Epoch", nameLocation="middle", nameGap=22),
            dict(type="category", gridIndex=3, data=epochs, name="Epoch", nameLocation="middle", nameGap=22),
        ],
        yAxis=[
            dict(type="value", gridIndex=0, name="Val (solid) / train (dashed) loss", scale=True),
            dict(type="value", gridIndex=1, name="Unconstrained illegal % (64 teams)", min=0, max=100),
            dict(type="value", gridIndex=2, name="Stat Points over 66 (%)", min=0, max=100),
            dict(type="value", gridIndex=3, name="Move species can't learn (%)", min=0, max=100),
        ],
        dataZoom=[dict(type="inside", xAxisIndex=[0, 1, 2, 3]), dict(type="slider", xAxisIndex=[0, 1, 2, 3], bottom=6, height=18)],
        series=series,
    )
    EC.write_chart(
        opt,
        art_dir / "01_training_and_phase_change.html",
        "Early phase change and rule-breaking over 80 epochs: variable Foul Play opponent subsets",
        subtitle=f"All three arms use linear masking, table-free loss, GIDD 5e-4 -> 5e-5 cosine learning rate, fixed 0.999 exponential moving average, and {n_train_str} training teams.",
        note="Row 1: validation loss (solid, exact all-39 Foul Play ridge label) and training loss (dashed). Row 2: overall unconstrained 64-team illegal share (tables off, ask 0.531, guidance 2). Row 3: top two rule violations (Stat Points over 66 and move the species can't learn); all 8 rule_shares are logged in summary.json.",
        height=860,
    )


def _write_got_vs_ask_chart(summary: dict, art_dir: Path):
    if not summary.get("foul_play_h2h"):
        return
    asks_lbl = [f"{k}/24" for k in ASKS]
    diag = [round(k / 24.0, 4) for k in ASKS]
    series = []
    for idx_panel in (0, 1):
        series.append(dict(
            name="Target (got = ask)", type="line", xAxisIndex=idx_panel, yAxisIndex=idx_panel, data=diag,
            showSymbol=False, lineStyle=dict(width=1.5, type="dashed", color="#94a3b8"), itemStyle=dict(color="#94a3b8"),
        ))
    mse_bits = []
    for arm in ARM_ORDER:
        if arm not in summary["foul_play_h2h"]:
            continue
        c = ARMS[arm]["color"]
        mse_tr = summary["foul_play_h2h"][arm]["training"]["mse_support"]["mse"]
        mse_bits.append(f"{ARMS[arm]['short']}: {mse_tr:.5f}")
        for idx_panel, side in ((0, "training"), (1, "validation")):
            rows = summary["foul_play_h2h"][arm][side]["per_ask"]
            xs = list(range(len(rows)))
            lo = [round(r["lo"], 4) for r in rows]
            hi = [round(r["hi"], 4) for r in rows]
            series.extend(EC.band(
                ARMS[arm]["short"], c, xs, lo, hi, f"ci_{arm}_{side}",
                opacity=0.14, xAxisIndex=idx_panel, yAxisIndex=idx_panel,
            ))
            series.append(dict(
                name=ARMS[arm]["short"],
                type="line", xAxisIndex=idx_panel, yAxisIndex=idx_panel,
                data=[round(r["win"], 4) for r in rows],
                symbolSize=7, lineStyle=dict(width=2.5, color=c), itemStyle=dict(color=c),
                emphasis=dict(focus="series"),
            ))
    opt = dict(
        tooltip=dict(trigger="axis"),
        legend=dict(top=4),
        grid=[dict(left=62, right="53%", top=66, bottom=56), dict(left="54%", right=28, top=66, bottom=56)],
        xAxis=[
            dict(type="category", gridIndex=0, data=asks_lbl, name="Ask (39 training opponents)", nameLocation="middle", nameGap=32),
            dict(type="category", gridIndex=1, data=asks_lbl, name="Ask (10 validation opponents)", nameLocation="middle", nameGap=32),
        ],
        yAxis=[
            dict(type="value", gridIndex=0, name="Foul Play win rate", min=0, max=0.70),
            dict(type="value", gridIndex=1, name="Foul Play win rate", min=0, max=0.70),
        ],
        series=series,
    )
    EC.write_chart(
        opt,
        art_dir / "02_foul_play_got_vs_ask.html",
        "Foul Play deterministic argmax win rate vs. ask: 39 training opponents and 10 held-out validation opponents",
        subtitle="768 Showdown-legal teams per arm (8 asks x 3 seeds x 32 teams), 1 battle per 49 distinct top-50 meta teams, slots shuffled. Shaded bands show 95% team-level bootstrap intervals.",
        note=f"Support-range MSE (2/24 to 14/24, 39 training opponents) — {'; '.join(mse_bits)}. Right panel: 10 held-out validation opponents never seen in training labels.",
        height=460,
    )


def _write_diversity_chart(summary: dict, art_dir: Path):
    if not summary.get("foul_play_h2h"):
        return
    asks_lbl = [f"{k}/24" for k in ASKS]
    s_lu, s_es = [], []
    for arm in ARM_ORDER:
        if arm not in summary["foul_play_h2h"]:
            continue
        c = ARMS[arm]["color"]
        rows = summary["foul_play_h2h"][arm]["training"]["per_ask"]
        s_lu.append(dict(
            name=ARMS[arm]["short"], type="line", xAxisIndex=0, yAxisIndex=0,
            data=[r["distinct_lineups"] for r in rows],
            symbolSize=7, lineStyle=dict(width=2.5, color=c), itemStyle=dict(color=c),
            emphasis=dict(focus="series"),
        ))
        s_es.append(dict(
            name=ARMS[arm]["short"], type="line", xAxisIndex=1, yAxisIndex=1,
            data=[r["effective_species"] for r in rows],
            symbolSize=7, lineStyle=dict(width=2.5, color=c), itemStyle=dict(color=c),
            emphasis=dict(focus="series"),
        ))
    opt = dict(
        tooltip=dict(trigger="axis"),
        legend=dict(top=4),
        grid=[dict(left=62, right="53%", top=58, bottom=56), dict(left="54%", right=28, top=58, bottom=56)],
        xAxis=[
            dict(type="category", gridIndex=0, data=asks_lbl, name="Asked Foul Play win rate", nameLocation="middle", nameGap=32),
            dict(type="category", gridIndex=1, data=asks_lbl, name="Asked Foul Play win rate", nameLocation="middle", nameGap=32),
        ],
        yAxis=[
            dict(type="value", gridIndex=0, name="Distinct line-ups (of 96 teams)", min=0, max=96),
            dict(type="value", gridIndex=1, name="5-team effective species", min=0, max=24),
        ],
        series=s_lu + s_es,
    )
    EC.write_chart(
        opt,
        art_dir / "03_diversity_across_asks.html",
        "Team variety across asks: distinct six-species line-ups and 5-team effective species",
        subtitle="96 Showdown-legal teams per ask (3 seeds x 32 teams), species-first decoding, guidance 2.0, legal Pokémon construction filter on.",
        note="Shows distinct six-species line-ups and 5-team effective species across asks; highest training label in the corpus is 0.616 (between 14/24 and 15/24).",
        height=460,
    )


def _write_charts(summary: dict, art_dir: Path):
    art_dir.mkdir(parents=True, exist_ok=True)
    _write_training_chart(summary, art_dir)
    _write_got_vs_ask_chart(summary, art_dir)
    _write_diversity_chart(summary, art_dir)


def run_report(out_dir: Path = OUT_DIR, smoke: bool = False):
    out_dir = Path(out_dir)
    path = state_path(out_dir, smoke)
    training = {arm: summarize_training_curve(arm) for arm in ARM_ORDER}
    nats_path = out_dir / "nats_summary.json"
    nats = json.loads(nats_path.read_text()) if nats_path.exists() else {}

    h2h_raw, comparisons = {}, {}
    if path.exists():
        state = FPE.load_state(path)
        bp = state.get("battle_policy", {})
        all_tids = [int(t) for c in state["cells"].values() for t in c.get("team_ids", [])]
        if all_tids and bp.get("db"):
            score_map = _load_split_scores(bp["db"], int(bp["policy_id"]), all_tids)
            import grid_novelty
            train_lus = grid_novelty.training_line_ups(TABLE_NAME) if (X.RES / TABLE_NAME).exists() else set()
            for arm in ARM_ORDER:
                cells = [c for c in state["cells"].values() if c["arm"] == arm and "team_ids" in c]
                if not cells:
                    continue
                h2h_raw[arm] = {
                    side: _summarize_arm_side(cells, score_map, side, train_lus)
                    for side in ("training", "validation", "all49")
                }
            for side in ("training", "validation", "all49"):
                comparisons[side] = _pairwise_comparisons(h2h_raw, side)

    # Strip private bootstrap arrays before saving JSON
    h2h_clean = {
        arm: {
            side: {k: v for k, v in sd.items() if not k.startswith("_")}
            for side, sd in sides.items()
        }
        for arm, sides in h2h_raw.items()
    }
    summary = dict(training=training, nats=nats, foul_play_h2h=h2h_clean, comparisons=comparisons)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = out_dir / ("summary_smoke.json" if smoke else "summary.json")
    art_dir = (ARTIFACTS_DIR / "smoke") if smoke else ARTIFACTS_DIR
    summary_file.write_text(json.dumps(summary, indent=1) + "\n")
    _write_charts(summary, art_dir)
    print(f"Wrote {summary_file} and charts in {art_dir}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("nats", "sample", "battle", "report"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arms", type=str, default=None)
    a = ap.parse_args(argv)
    arms = [x for x in a.arms.split(",") if x] if a.arms else None
    if a.step == "nats":
        run_nats(arms=arms)
    elif a.step == "sample":
        run_sample(smoke=a.smoke, arms=arms)
    elif a.step == "battle":
        run_battle(smoke=a.smoke, workers=a.workers, arms=arms)
    elif a.step == "report":
        run_report(smoke=a.smoke)


if __name__ == "__main__":
    main()
