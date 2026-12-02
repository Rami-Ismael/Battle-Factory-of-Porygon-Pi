"""Focused Foul Play deterministic argmax head-to-head and full comparison report for the ridge-labelled 84-field model.

Compares the absorbing mask diffusion model trained on the ~459k ridge-predicted Foul Play labels
(`foul_play_ridge_gidd_lr_no_table_loss`) against the behaviour-cloning-labelled table-free 5e-4 control
(`shuffled_linear_filtered_gidd_lr_no_table_loss`, plus the stored table-masked 5e-4 BC battle grids
`shuffled_linear_filtered_gidd_lr`):

  1. Focused Foul Play deterministic argmax head-to-head (`sample` + `battle`):
     8 asks spanning both label distributions (2/24, 4/24, 6/24, 8/24, 10/24, 12/24, 14/24, 16/24)
     x 3 seeds (1, 2, 3) x 32 Showdown-legal non-held-out teams = 768 teams per model (37,632 Foul Play
     battles per model, 1 battle per 49 distinct top-50 meta teams, slots shuffled, private SQLite DB).
  2. Full comparison report & ECharts figures (`report`):
     Combines the Foul Play head-to-head, behaviour-cloning 23-ask grid (`ask_grid84.py`), held-out nats
     (`nats_check.py`), and 80-epoch training/rule-breaking curves into a JSON summary, Markdown report,
     and standalone interactive ECharts HTML pages (`echarts_chart.write_chart`).

    /tmp/vgc-pilot/.venv/bin/python code/src/foul_play_ridge_eval.py sample [--smoke]
    /tmp/vgc-pilot/.venv/bin/python code/src/foul_play_ridge_eval.py battle [--smoke]
    /tmp/vgc-pilot/.venv/bin/python code/src/foul_play_ridge_eval.py report [--smoke]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/tmp/vgc-pilot/src")
sys.path.insert(0, str(HERE))
import lossdown as L  # before diffusion84: its imports put /tmp/vgc-pilot/src first
sys.path.insert(0, str(HERE))
import asked_vs_got as X
import diffusion84 as M
import echarts_chart as EC
import grid_novelty
import grid_seeds
import heldout as HO
import line_up_yield as LY
import matchup_cache_metrics as MCM
import matchup_db as MDB
import rust_matchup_runner as RMR
import top50 as T50
from epoch_legality import reason as rejection_reason
from hps_generate import Validator
from team_diversity import slots_from_paste
from team_diversity import summary as diversity_summary

OUT_DIR = Path(os.environ.get("FP_RIDGE_EVAL_OUT", Path.home() / "vgc-data" / "foul_play_ridge_eval"))
ASKS = (2, 4, 6, 8, 10, 12, 14, 16)
RIDGE_SUPPORT_ASKS = (2, 4, 6, 8, 10, 12, 14)   # inside [0.000, 0.633] ridge-predicted Foul Play label range
HIGH_ASKS = (12, 14, 16)
SEEDS = (1, 2, 3)
KEEP = 32
BATCH = 64
MAX_TRIES = 1280
GUIDANCE = 2.0
PER_CELL = 1
BOOTSTRAP = 10_000
BOOT_SEED = 20261128

ARMS = {
    "bc_table_free": dict(
        reader="Behaviour-cloning labels, table-free 5e-4 recipe",
        short="Behaviour-cloning labels (214k)",
        checkpoint="stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80",
        table="lossdata84_shuffled_only.npz",
        nats_key="no_table_loss_gidd_lr",
        color="#2563eb",
    ),
    "fp_ridge_table_free": dict(
        reader="Ridge-predicted Foul Play labels, full 450k corpus (ep 42), table-free 5e-4 recipe",
        short="Ridge Foul Play (450k, ep 42)",
        checkpoint="stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80_ep42_backup",
        table="lossdata84_foul_play_ridge.npz",
        nats_key="foul_play_ridge_no_table_loss",
        color="#f59e0b",
    ),
    "fp_ridge_214k_table_free": dict(
        reader="Ridge-predicted Foul Play labels, matched 214k rows (ep 80), table-free 5e-4 recipe",
        short="Ridge Foul Play (matched 214k, ep 80)",
        checkpoint="stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_es3_cap80",
        table="lossdata84_foul_play_ridge_214k.npz",
        nats_key="foul_play_ridge_214k_no_table_loss",
        color="#10b981",
    ),
    "fp_ridge_450k_ep80": dict(
        reader="Ridge-predicted Foul Play labels, full 450k corpus (ep 80), table-free 5e-4 recipe",
        short="Ridge Foul Play (450k, ep 80)",
        checkpoint="stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80",
        table="lossdata84_foul_play_ridge.npz",
        nats_key="foul_play_ridge_no_table_loss",
        color="#ea580c",
    ),
    "net84_foul_play_ridge_214k_conf_notables": dict(
        reader="Confidence-order, sampling tables off, no repair (matched 214k)",
        short="Confidence-order, sampling tables off, no repair",
        checkpoint="stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_es3_cap80",
        table="lossdata84_foul_play_ridge_214k.npz",
        nats_key="foul_play_ridge_214k_no_table_loss",
        decoder="confidence_no_tables",
        repair=False,
        max_tries=256,  # 8x redraw cap for KEEP=32 per cell (768 per 96-team ask)
        color="#0ea5e9",
    ),
}
BC_MASKED_REFERENCE = dict(
    reader="Behaviour-cloning labels, table-masked 5e-4 recipe (stored BC grid)",
    checkpoint="stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_es3_cap80",
    grid_name="shuffled_linear_filtered_gidd_lr",
    nats_key="linear_filtered_gidd_lr",
)


def checkpoint_path(arm):
    return L.CK / f"{ARMS[arm]['checkpoint']}.pt"


def state_path(out_dir, smoke=False):
    return Path(out_dir) / f"fp_head_to_head{'_smoke' if smoke else ''}.json"


def db_path(out_dir, smoke=False):
    return Path(out_dir) / f"fp_head_to_head{'_smoke' if smoke else ''}.sqlite"


def load_state(path):
    return json.loads(path.read_text()) if path.exists() else {"arms": {}, "cells": {}}


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, path)


def cell_tag(arm, numerator, seed):
    return f"{arm}_a{numerator:02d}of24_s{seed}"


def subset_diversity(pastes, seed, subsets=200, size=5):
    teams = [slots_from_paste(p) for p in pastes]
    species = [sorted(s["species"] for s in t) for t in teams]
    if not species:
        return None
    rng = np.random.default_rng(seed)
    k = min(size, len(species))
    eff, lineups, top = [], [], []
    for _ in range(subsets):
        pick = rng.choice(len(species), k, replace=False)
        counts = np.array(list(Counter(x for i in pick for x in species[i]).values()), float)
        share = counts / counts.sum()
        eff.append(float(np.exp(-(share * np.log(share)).sum())))
        top.append(float(share.max()))
        lineups.append(len({tuple(species[i]) for i in pick}))
    return dict(
        effective_species=float(np.mean(eff)),
        distinct_lineups=float(np.mean(lineups)),
        top_species_share=float(np.mean(top)),
    )


def load_arm_sampler(arm, ck_path):
    """Load the model for `arm`, wrapping it in Sampler84 when the arm selects a non-default decoder."""
    model = M.Model84.load(ck_path)
    decoder = ARMS[arm].get("decoder", "species_first")
    if decoder == "species_first":
        return model
    import sampler84 as S
    if decoder == "confidence_no_tables":
        return S.Sampler84(model, "confidence", tables=False, lookahead=False)
    raise ValueError(f"unknown decoder {decoder!r} for arm {arm!r}")


def draw_cell(model, ask, seed0, seed, keep, batch, max_tries, *, repair=True):
    torch.manual_seed(seed0 + seed)
    val = Validator()
    kept, stats, tried, rejected, heldout, reasons = [], [], 0, 0, 0, Counter()
    try:
        while len(kept) < keep and tried < max_tries:
            rows = model.sample(batch, ask=ask, guidance=GUIDANCE).cpu().numpy()
            for r in rows:
                tried += 1
                p, slots = model.to_paste(r, repair=repair)
                err = val(p)
                if err is not None:
                    rejected += 1
                    reasons[rejection_reason(err)] += 1
                elif HO.is_heldout_text(p):
                    heldout += 1
                else:
                    kept.append(p)
                    stats.append([(s["species"], s["evs"]) for s in slots])
                if len(kept) >= keep or tried >= max_tries:
                    break
    finally:
        val.close()
    return kept, stats, dict(
        tried=tried,
        rejected=rejected,
        heldout_dropped=heldout,
        legal=(tried - rejected) / max(tried, 1),
        drafts_per_legal_team=tried / len(kept) if kept else None,
        cap_hit=len(kept) < keep and tried >= max_tries,
        reasons=reasons.most_common(10),
    )


def run_sample(out_dir=OUT_DIR, smoke=False, arms=None):
    out_dir = Path(out_dir)
    path = state_path(out_dir, smoke)
    state = load_state(path)
    asks = (4, 12) if smoke else ASKS
    seeds = (1,) if smoke else SEEDS
    keep = 2 if smoke else KEEP
    batch = 8 if smoke else BATCH
    max_tries = 64 if smoke else MAX_TRIES
    selected_arms = list(arms or ARMS)

    for arm in selected_arms:
        ck = checkpoint_path(arm)
        if not ck.exists():
            raise FileNotFoundError(f"Checkpoint missing for {arm}: {ck}")
        sha = hashlib.sha256(ck.read_bytes()).hexdigest()
        prev = state["arms"].get(arm)
        if prev and prev.get("checkpoint_sha256") not in (None, sha):
            raise SystemExit(f"{arm}: {path} already holds teams from another checkpoint SHA")
        seed0 = prev["seed0"] if prev and prev.get("seed0") else grid_seeds.seed0(f"fp_h2h_{arm}", path)
        state["arms"][arm] = dict(
            **ARMS[arm],
            checkpoint_file=ck.name,
            checkpoint_sha256=sha,
            seed0=seed0,
            guidance=GUIDANCE,
            keep=keep,
            asks=list(asks),
            seeds=list(seeds),
        )
        save_state(path, state)

        need_any = any(cell_tag(arm, k, s) not in state["cells"] for s in seeds for k in asks)
        if not need_any:
            print(f"[{arm}] all {len(asks) * len(seeds)} cells already sampled", flush=True)
            continue
        model = load_arm_sampler(arm, ck)
        arm_repair = bool(ARMS[arm].get("repair", True))
        arm_max_tries = max_tries if smoke else int(ARMS[arm].get("max_tries", max_tries))
        for s in seeds:
            for k in asks:
                tag = cell_tag(arm, k, s)
                if tag in state["cells"]:
                    continue
                t0 = time.perf_counter()
                kept, stats, counts = draw_cell(model, k / 24, seed0, s, keep, batch, arm_max_tries, repair=arm_repair)
                state["cells"][tag] = dict(
                    arm=arm,
                    numerator=k,
                    ask=k / 24,
                    seed=s,
                    **counts,
                    pastes=kept,
                    stat_points=stats,
                    div=subset_diversity(kept, seed0 + s),
                )
                save_state(path, state)
                print(
                    f"  {tag:32s} kept {len(kept):2d} · legal {counts['legal']:6.1%} · "
                    f"eff_sp {(state['cells'][tag]['div'] or {}).get('effective_species', 0):.1f} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    print("FP_RIDGE_SAMPLE_DONE", flush=True)


def init_private_db(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = MDB.connect(path)
    val = Validator()
    try:
        with con:
            con.execute("DELETE FROM team_set WHERE set_name='top50'")
            for t in json.load(open(T50.TOP50)):
                tid = MDB.add_team(con, Path(T50.resolve(t["id"])).read_text(), "vgcpastes", val)[0]
                con.execute(
                    "INSERT INTO team_set VALUES ('top50', ?, 1) "
                    "ON CONFLICT (set_name, team_id) DO UPDATE SET weight = weight + 1",
                    (tid,),
                )
    finally:
        val.close()
    return con


def _optional_training_hashes(table_name):
    table_path = X.RES / table_name
    return MCM.load_training_team_hashes(table_path) if table_path.exists() else None


def _cell_scored_for_db(cell, target_db, use_shared, *, force_rebattle=False):
    if force_rebattle:
        return False
    if "y" not in cell or len(cell["y"]) != len(cell["pastes"]):
        return False
    # Preserve legacy cells already scored before `battle_db` tracking existed (never overwrite stored reference arms)
    recorded_db = cell.get("battle_db")
    if recorded_db is None or not use_shared:
        return True
    return recorded_db == str(target_db)


def run_battle(out_dir=OUT_DIR, smoke=False, workers=8, arms=None, shared_db=True, force_rebattle=False):
    if MDB.SLOT_ORDER != "shuffled":
        raise SystemExit(f"VGC_SLOT_ORDER={MDB.SLOT_ORDER}: Foul Play evaluation must shuffle slots")
    out_dir = Path(out_dir)
    path = state_path(out_dir, smoke)
    state = load_state(path)
    use_shared = bool(shared_db and not smoke)
    target_db = MDB.DEFAULT_DB if use_shared else db_path(out_dir, smoke)
    con = MDB.connect(target_db) if use_shared else init_private_db(target_db)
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
    save_state(path, state)

    selected = set(arms or ARMS)
    ordered_tags = sorted(t for t, c in state["cells"].items() if c["arm"] in selected)
    hash_cache = {}
    for tag in ordered_tags:
        cell = state["cells"][tag]
        if _cell_scored_for_db(cell, target_db, use_shared, force_rebattle=force_rebattle):
            continue
        arm_key = cell["arm"]
        table_name = ARMS[arm_key]["table"]
        if table_name not in hash_cache:
            hash_cache[table_name] = _optional_training_hashes(table_name)
        seed0 = state["arms"][arm_key]["seed0"]
        t0 = time.perf_counter()
        if "cache_plan" not in cell:
            cell["cache_plan"] = MCM.plan_pastes_cache_metrics(
                con,
                cell["pastes"],
                per_cell=PER_CELL,
                origin=f"fp_ridge_eval:{tag}",
                arm_origin_prefix=(f"fp_ridge_eval:{arm_key}_", f"statpoints84:{arm_key}_"),
                policy_id=pid,
                training_hashes=hash_cache[table_name],
            )
            save_state(path, state)
        scores, cmetrics = MCM.score_pastes_instrumented(
            con,
            cell["pastes"],
            per_cell=PER_CELL,
            seed=seed0 + cell["seed"],
            origin=f"fp_ridge_eval:{tag}",
            arm_origin_prefix=(f"fp_ridge_eval:{arm_key}_", f"statpoints84:{arm_key}_"),
            policy_id=pid,
            runner=runner,
            training_hashes=hash_cache[table_name],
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
        save_state(path, state)
        print(
            f"  {tag:32s} FP win {np.mean(cell['y']):.3f} ({cell['battles']} battles, "
            f"cache {cmetrics['db_cache_hit_rate']:.1%}, {(time.perf_counter() - t0)/60:.1f} min)",
            flush=True,
        )
    print("FP_RIDGE_BATTLE_DONE", flush=True)


# ---------------------------------------------------------------- analysis & bootstrap
def mean_ci_bootstrap(values, boot=BOOTSTRAP, seed=BOOT_SEED):
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return dict(mean=float(arr.mean()), lo=float(lo), hi=float(hi), n=len(arr))


def diff_ci_bootstrap(a, b, boot=BOOTSTRAP, seed=BOOT_SEED):
    """Independent-group bootstrap CI for mean(a) - mean(b)."""
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    ma = aa[rng.integers(0, len(aa), size=(boot, len(aa)))].mean(axis=1)
    mb = bb[rng.integers(0, len(bb), size=(boot, len(bb)))].mean(axis=1)
    d = ma - mb
    lo, hi = np.quantile(d, [0.025, 0.975])
    return dict(diff=float(aa.mean() - bb.mean()), lo=float(lo), hi=float(hi))


def ask_mse_bootstrap(cells_by_ask, asks, boot=BOOTSTRAP, seed=BOOT_SEED):
    """Ask-vs-got MSE with bootstrap 95% CI resampling teams within each ask."""
    rng = np.random.default_rng(seed)
    arrs = [np.asarray(cells_by_ask[k], dtype=np.float64) for k in asks]
    targets = np.array([k / 24.0 for k in asks], dtype=np.float64)
    point = float(np.mean([(a.mean() - t) ** 2 for a, t in zip(arrs, targets)]))
    boot_means = np.stack([a[rng.integers(0, len(a), size=(boot, len(a)))].mean(axis=1) for a in arrs], axis=1)
    boot_mse = np.mean((boot_means - targets[None, :]) ** 2, axis=1)
    lo, hi = np.quantile(boot_mse, [0.025, 0.975])
    return dict(mse=point, lo=float(lo), hi=float(hi), boot_samples=boot_mse)


def summarize_fp_arm(cells, train_lu_shared, train_lu_own):
    by_ask = {}
    for c in cells:
        by_ask.setdefault(c["numerator"], []).extend(c.get("y", []))
    asks_present = sorted(k for k, v in by_ask.items() if v)
    per_ask = []
    for k in asks_present:
        at = [c for c in cells if c["numerator"] == k]
        y = np.array(by_ask[k], dtype=np.float64)
        ci = mean_ci_bootstrap(y, seed=BOOT_SEED + k)
        pastes = [p for c in at for p in c["pastes"]]
        lus = [LY.line_up(p) for p in pastes]
        eff_sp = float(np.mean([c["div"]["effective_species"] for c in at if c.get("div")]))
        per_ask.append(
            dict(
                numerator=k,
                ask=k / 24.0,
                win=ci["mean"],
                lo=ci["lo"],
                hi=ci["hi"],
                n=ci["n"],
                share_ge_050=float((y >= 0.50).mean()),
                share_ge_045=float((y >= 0.45).mean()),
                legal=sum(c["tried"] - c["rejected"] for c in at) / max(sum(c["tried"] for c in at), 1),
                effective_species=eff_sp,
                distinct_lineups=len(set(lus)),
                novel_share_shared=float(np.mean([lu not in train_lu_shared for lu in lus])) if lus else None,
                novel_share_own=float(np.mean([lu not in train_lu_own for lu in lus])) if lus else None,
            )
        )
    all_y = np.array([v for k in asks_present for v in by_ask[k]], dtype=np.float64)
    high_y = np.array([v for k in asks_present if k in HIGH_ASKS for v in by_ask[k]], dtype=np.float64)
    peak_row = max(per_ask, key=lambda r: r["win"]) if per_ask else None
    support_asks = [k for k in asks_present if k in RIDGE_SUPPORT_ASKS]
    mse_support = ask_mse_bootstrap(by_ask, support_asks, seed=BOOT_SEED + 100) if support_asks else None
    mse_all = ask_mse_bootstrap(by_ask, asks_present, seed=BOOT_SEED + 200) if asks_present else None

    all_pastes = [p for c in cells for p in c["pastes"]]
    all_lus = [LY.line_up(p) for p in all_pastes]
    sp_totals = [sum(ev.values()) for c in cells for team in c.get("stat_points", []) for _, ev in team]
    ask_vec = np.array([r["ask"] for r in per_ask], dtype=np.float64)
    got_vec = np.array([r["win"] for r in per_ask], dtype=np.float64)
    slope = float(np.polyfit(ask_vec, got_vec, 1)[0]) if len(per_ask) > 1 else None
    pearson_r = float(np.corrcoef(ask_vec, got_vec)[0, 1]) if len(per_ask) > 1 and got_vec.std() > 0 else None

    return dict(
        teams=len(all_y),
        battles=int(sum(c.get("battles", 0) for c in cells)),
        per_ask=per_ask,
        pooled=mean_ci_bootstrap(all_y, seed=BOOT_SEED + 300),
        high_asks=mean_ci_bootstrap(high_y, seed=BOOT_SEED + 400) if len(high_y) else None,
        peak_ask=peak_row,
        share_ge_050=float((all_y >= 0.50).mean()) if len(all_y) else None,
        share_ge_045=float((all_y >= 0.45).mean()) if len(all_y) else None,
        mse_support_asks={k: v for k, v in mse_support.items() if k != "boot_samples"} if mse_support else None,
        mse_all_asks={k: v for k, v in mse_all.items() if k != "boot_samples"} if mse_all else None,
        slope=slope,
        pearson_r=pearson_r,
        legal=sum(c["tried"] - c["rejected"] for c in cells) / max(sum(c["tried"] for c in cells), 1),
        effective_species=float(np.mean([c["div"]["effective_species"] for c in cells if c.get("div")])),
        distinct_lineups=len(set(all_lus)),
        within_ask_lineups=float(np.mean([r["distinct_lineups"] for r in per_ask])) if per_ask else None,
        novel_share_shared=float(np.mean([lu not in train_lu_shared for lu in all_lus])) if all_lus else None,
        novel_share_own=float(np.mean([lu not in train_lu_own for lu in all_lus])) if all_lus else None,
        mean_distance=float(diversity_summary([slots_from_paste(p) for p in all_pastes])["mean_distance"]) if all_pastes else None,
        mean_stat_points_spent=float(np.mean(sp_totals)) if sp_totals else None,
        share_spending_66=float(np.mean([t == 66 for t in sp_totals])) if sp_totals else None,
        _raw_all_y=all_y,
        _raw_high_y=high_y,
        _raw_by_ask=by_ask,
        _boot_mse_support=mse_support["boot_samples"] if mse_support else None,
        _boot_mse_all=mse_all["boot_samples"] if mse_all else None,
    )


def _strip_private(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _load_optional_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def write_figures(summary, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    written = []

    # 1. Foul Play ask-vs-got curve (both models + diagonal + 95% CIs)
    fp = summary["foul_play_head_to_head"]
    series = [
        {
            "name": "Perfect calibration (got = ask)",
            "type": "line",
            "data": [[0.05, 0.05], [0.70, 0.70]],
            "symbol": "none",
            "lineStyle": {"type": "dashed", "color": "#6f6e69", "width": 1.3},
            "tooltip": {"show": False},
        }
    ]
    for idx, arm_key in enumerate(("bc_table_free", "fp_ridge_table_free")):
        arm = fp["arms"].get(arm_key)
        if not arm or not arm["per_ask"]:
            continue
        color = ARMS[arm_key]["color"]
        xs = [r["ask"] for r in arm["per_ask"]]
        ys = [r["win"] for r in arm["per_ask"]]
        lo = [r["lo"] for r in arm["per_ask"]]
        hi = [r["hi"] for r in arm["per_ask"]]
        series.extend(EC.band(f"{ARMS[arm_key]['short']} 95% CI", color, xs, lo, hi, f"band_{idx}"))
        series.append(
            {
                "name": ARMS[arm_key]["short"],
                "type": "line",
                "data": [[round(x, 4), round(y, 4)] for x, y in zip(xs, ys)],
                "color": color,
                "symbolSize": 7,
                "lineStyle": {"width": 2.6},
                "emphasis": {"focus": "series"},
            }
        )
    fp_opt = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 4, "data": [ARMS["bc_table_free"]["short"], ARMS["fp_ridge_table_free"]["short"], "Perfect calibration (got = ask)"]},
        "grid": {"left": 56, "right": 24, "top": 48, "bottom": 48},
        "xAxis": {"type": "value", "name": "Asked win rate", "nameLocation": "middle", "nameGap": 30, "min": 0.05, "max": 0.70},
        "yAxis": {"type": "value", "name": "Measured Foul Play win rate", "min": 0.0, "max": 0.65},
        "series": series,
    }
    comp = fp.get("comparison", {})
    gap_peak = comp.get("peak_ask_win_diff", {})
    gap_pool = comp.get("pooled_win_diff", {})
    fp_sub = (
        f"Pooled gap (ridge Foul Play − BC): {gap_pool.get('diff', 0):+.3f} "
        f"[{gap_pool.get('lo', 0):+.3f}, {gap_pool.get('hi', 0):+.3f}] · "
        f"Peak-ask gap: {gap_peak.get('diff', 0):+.3f} "
        f"[{gap_peak.get('lo', 0):+.3f}, {gap_peak.get('hi', 0):+.3f}]"
    )
    written.append(
        EC.write_chart(
            fp_opt,
            fig_dir / "fp_ask_vs_got.html",
            title="Foul Play deterministic argmax win rate: ridge-labelled vs behaviour-cloning-labelled diffusion",
            subtitle=fp_sub,
            note="8 asks (2/24 to 16/24) × 3 seeds × 32 legal teams per model; 1 Foul Play deterministic argmax battle per 49 top-50 meta teams, slots shuffled. Shaded bands: 95% bootstrap CI.",
            height=420,
        )
    )

    # 2. Training rule-breaking & validation loss curves across 80 epochs
    tr = summary.get("training_curves", {})
    bc_c = tr.get("bc_table_free", [])
    fp_c = tr.get("fp_ridge_table_free", [])
    if bc_c and fp_c:
        max_ep = max(len(bc_c), len(fp_c))
        epochs = list(range(1, max_ep + 1))
        tr_opt = {
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 4},
            "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 6}],
            "grid": [
                {"left": 56, "right": 24, "top": 48, "height": "34%"},
                {"left": 56, "right": 24, "top": "54%", "height": "34%"},
            ],
            "xAxis": [
                {"type": "category", "data": epochs, "gridIndex": 0, "axisLabel": {"show": False}},
                {"type": "category", "data": epochs, "gridIndex": 1, "name": "Epoch", "nameLocation": "middle", "nameGap": 26},
            ],
            "yAxis": [
                {"type": "value", "name": "Validation loss", "gridIndex": 0, "scale": True},
                {"type": "value", "name": "Illegal share (no tables)", "gridIndex": 1, "min": 0, "max": 1},
            ],
            "series": [
                {
                    "name": f"{ARMS['bc_table_free']['short']} — val loss",
                    "type": "line",
                    "xAxisIndex": 0,
                    "yAxisIndex": 0,
                    "data": [round(e["val_loss"], 4) for e in bc_c],
                    "color": ARMS["bc_table_free"]["color"],
                    "symbol": "none",
                    "lineStyle": {"width": 2.2},
                    "emphasis": {"focus": "series"},
                },
                {
                    "name": f"{ARMS['fp_ridge_table_free']['short']} — val loss",
                    "type": "line",
                    "xAxisIndex": 0,
                    "yAxisIndex": 0,
                    "data": [round(e["val_loss"], 4) for e in fp_c],
                    "color": ARMS["fp_ridge_table_free"]["color"],
                    "symbol": "none",
                    "lineStyle": {"width": 2.2},
                    "emphasis": {"focus": "series"},
                },
                {
                    "name": f"{ARMS['bc_table_free']['short']} — illegal share",
                    "type": "line",
                    "xAxisIndex": 1,
                    "yAxisIndex": 1,
                    "data": [round(e["illegal_share"], 4) for e in bc_c],
                    "color": ARMS["bc_table_free"]["color"],
                    "symbol": "none",
                    "lineStyle": {"width": 2.2, "type": "dashed"},
                    "emphasis": {"focus": "series"},
                },
                {
                    "name": f"{ARMS['fp_ridge_table_free']['short']} — illegal share",
                    "type": "line",
                    "xAxisIndex": 1,
                    "yAxisIndex": 1,
                    "data": [round(e["illegal_share"], 4) for e in fp_c],
                    "color": ARMS["fp_ridge_table_free"]["color"],
                    "symbol": "none",
                    "lineStyle": {"width": 2.2, "type": "dashed"},
                    "emphasis": {"focus": "series"},
                },
            ],
        }
        written.append(
            EC.write_chart(
                tr_opt,
                fig_dir / "training_curves_rules.html",
                title="Validation loss and unconstrained rule-breaking share over 80 epochs",
                subtitle="Both models use the table-free 5e-4 cosine recipe; per-epoch illegal share draws 64 teams with tables off",
                note="Validation loss is measured on each model's own validation split (tables off). Lower illegal share means the network learned Regulation M-B rules directly.",
                height=520,
            )
        )

    # 3. Behaviour-cloning 23-ask grid comparison (new ridge model vs stored table-masked 5e-4 BC grid)
    bc_grid = summary.get("bc_ask_grid", {})
    if bc_grid.get("fp_ridge_table_free") and bc_grid.get("bc_masked_reference"):
        bc_series = [
            {
                "name": "Perfect calibration (got = ask)",
                "type": "line",
                "data": [[0.04, 0.04], [0.96, 0.96]],
                "symbol": "none",
                "lineStyle": {"type": "dashed", "color": "#6f6e69", "width": 1.3},
                "tooltip": {"show": False},
            }
        ]
        for label, key, color in (
            ("Behaviour-cloning labels, table-masked 5e-4 (stored BC grid)", "bc_masked_reference", "#2563eb"),
            (ARMS["fp_ridge_table_free"]["short"], "fp_ridge_table_free", ARMS["fp_ridge_table_free"]["color"]),
        ):
            asks_rows = bc_grid[key]["asks"]
            bc_series.append(
                {
                    "name": label,
                    "type": "line",
                    "data": [[round(r["ask"], 4), round(r["win"], 4)] for r in asks_rows],
                    "color": color,
                    "symbolSize": 5,
                    "lineStyle": {"width": 2.4},
                    "emphasis": {"focus": "series"},
                }
            )
        bc_opt = {
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 4},
            "grid": {"left": 56, "right": 24, "top": 48, "bottom": 48},
            "xAxis": {"type": "value", "name": "Asked win rate", "nameLocation": "middle", "nameGap": 30, "min": 0.0, "max": 1.0},
            "yAxis": {"type": "value", "name": "Measured behaviour-cloning win rate", "min": 0.0, "max": 0.70},
            "series": bc_series,
        }
        written.append(
            EC.write_chart(
                bc_opt,
                fig_dir / "bc_ask_vs_got.html",
                title="Behaviour-cloning 23-ask grid: ridge Foul Play model vs stored behaviour-cloning model",
                subtitle="How the Foul Play-labelled model scores when judged by the old behaviour-cloning battle policy (guidance 2)",
                note="23 asks (1/24 to 23/24) × 3 seeds × 64 teams; 1 behaviour-cloning battle per 49 top-50 meta teams, slots shuffled.",
                height=420,
            )
        )
    return written


def _compare_fp_arms(arm_summaries):
    if "bc_table_free" not in arm_summaries or "fp_ridge_table_free" not in arm_summaries:
        return {}
    bc_a, fp_a = arm_summaries["bc_table_free"], arm_summaries["fp_ridge_table_free"]
    comparison = dict(pooled_win_diff=diff_ci_bootstrap(fp_a["_raw_all_y"], bc_a["_raw_all_y"], seed=BOOT_SEED + 500))
    if len(fp_a["_raw_high_y"]) and len(bc_a["_raw_high_y"]):
        comparison["high_asks_win_diff"] = diff_ci_bootstrap(fp_a["_raw_high_y"], bc_a["_raw_high_y"], seed=BOOT_SEED + 501)
    if fp_a["peak_ask"] and bc_a["peak_ask"]:
        fp_pk = fp_a["_raw_by_ask"][fp_a["peak_ask"]["numerator"]]
        bc_pk = bc_a["_raw_by_ask"][bc_a["peak_ask"]["numerator"]]
        comparison["peak_ask_win_diff"] = dict(
            fp_peak_ask=f"{fp_a['peak_ask']['numerator']}/24",
            bc_peak_ask=f"{bc_a['peak_ask']['numerator']}/24",
            **diff_ci_bootstrap(fp_pk, bc_pk, seed=BOOT_SEED + 502),
        )
    if fp_a["_boot_mse_support"] is not None and bc_a["_boot_mse_support"] is not None:
        d_mse = fp_a["_boot_mse_support"] - bc_a["_boot_mse_support"]
        lo, hi = np.quantile(d_mse, [0.025, 0.975])
        comparison["mse_support_diff"] = dict(
            diff=float(fp_a["mse_support_asks"]["mse"] - bc_a["mse_support_asks"]["mse"]),
            lo=float(lo),
            hi=float(hi),
        )
    shared_asks = sorted(set(fp_a["_raw_by_ask"]) & set(bc_a["_raw_by_ask"]))
    comparison["per_ask_win_diff"] = {
        f"{k}/24": diff_ci_bootstrap(fp_a["_raw_by_ask"][k], bc_a["_raw_by_ask"][k], seed=BOOT_SEED + 600 + k)
        for k in shared_asks
    }
    return comparison


def _collect_training_summaries():
    training_curves, training_summary = {}, {}
    for arm_key, meta in ARMS.items():
        run_json = _load_optional_json(X.RES / f"{meta['checkpoint']}.json")
        if not run_json:
            continue
        curves = run_json.get("curves", [])
        training_curves[arm_key] = [
            dict(
                epoch=e["epoch"],
                train_loss=e.get("train_loss"),
                val_loss=e.get("val_loss"),
                illegal_share=e.get("illegal_share"),
                errors_per_team=e.get("errors_per_team"),
                copied_share=e.get("copied_share"),
                rule_shares=e.get("rule_shares", {}),
            )
            for e in curves
        ]
        last10 = curves[-10:] if len(curves) >= 10 else curves
        rules = list(last10[0].get("rule_shares", {})) if last10 else []
        training_summary[arm_key] = dict(
            n_train=run_json.get("n_train"),
            val_rows=run_json.get("val_rows"),
            stopped_epoch=run_json.get("stopped_epoch"),
            best_epoch=run_json.get("best_epoch"),
            best_val_loss=run_json.get("best_val_loss"),
            minutes=run_json.get("minutes"),
            last10_illegal_share=round(float(np.mean([e["illegal_share"] for e in last10])), 4) if last10 else None,
            last10_rule_shares={
                rule: round(float(np.mean([e["rule_shares"][rule] for e in last10 if rule in e.get("rule_shares", {})])), 4)
                for rule in rules
            },
        )
    return training_curves, training_summary


def _collect_nats_and_bc_grids():
    nats_dir = Path.home() / "vgc-data" / "results" / "nats_check"
    nats_summary = {}
    for label, key in (
        ("bc_table_free", ARMS["bc_table_free"]["nats_key"]),
        ("fp_ridge_table_free", ARMS["fp_ridge_table_free"]["nats_key"]),
        ("bc_masked_reference", BC_MASKED_REFERENCE["nats_key"]),
    ):
        nd = _load_optional_json(nats_dir / f"{key}.json")
        if nd:
            nats_summary[label] = dict(
                held_out_status=(nd.get("held_out") or {}).get("status"),
                nats_tables_on=nd["modes"]["tables on"]["nats"],
                nats_tables_off=nd["modes"]["tables off"]["nats"],
                order_gap_tables_on=(nd["modes"]["tables on"].get("order_gap") or {}).get("mean"),
                first_try_legality_tables_off=(nd.get("first_try_legality") or {}).get("share"),
            )

    res_dir = Path.home() / "vgc-data" / "results"
    bc_ask_grid = {}
    for label, fname in (
        ("fp_ridge_table_free", "stat_points_84_foul_play_ridge_gidd_lr_no_table_loss.json"),
        ("bc_masked_reference", "stat_points_84_shuffled_linear_filtered_gidd_lr.json"),
        ("bc_table_free", "stat_points_84_shuffled_linear_filtered_gidd_lr_no_table_loss.json"),
    ):
        gd = _load_optional_json(res_dir / fname)
        if gd and gd.get("summary"):
            s = gd["summary"]
            bc_ask_grid[label] = dict(
                teams=s["teams"],
                battles=s["battles"],
                legal=s["legal"],
                line=s["line"],
                novelty=s["novelty"],
                stat_points=s["stat_points"],
                asks=s["asks"],
                pooled_win=float(np.mean([r["win"] for r in s["asks"]])) if s["asks"] else None,
                top_asks_15_17_win=float(np.mean([r["win"] for r in s["asks"] if 15 <= r["numerator"] <= 17])) if s["asks"] else None,
            )
    return nats_summary, bc_ask_grid


def _table_line_ups(table_name, cache, fallback):
    if table_name not in cache:
        cache[table_name] = (
            grid_novelty.training_line_ups(table_name) if (X.RES / table_name).exists() else fallback
        )
    return cache[table_name]


def run_report(out_dir=OUT_DIR, smoke=False):
    out_dir = Path(out_dir)
    state = load_state(state_path(out_dir, smoke))
    train_lu_shared = grid_novelty.training_line_ups("lossdata84_shuffled_only.npz")
    lu_cache = {"lossdata84_shuffled_only.npz": train_lu_shared}
    hash_cache = {}

    arm_summaries = {}
    for arm_key, meta in ARMS.items():
        cells = [c for c in state["cells"].values() if c["arm"] == arm_key and "y" in c]
        if cells:
            table_name = meta["table"]
            own_lu = _table_line_ups(table_name, lu_cache, train_lu_shared)
            arm_sum = summarize_fp_arm(cells, train_lu_shared, own_lu)
            cache_recs = [
                dict(
                    ask_key=f"{c['numerator']}/24",
                    tried=c.get("tried", 0),
                    kept=len(c.get("pastes", ())),
                    cap_hit=bool(c.get("cap_hit")),
                    **(c.get("cache_metrics") or {}),
                )
                for c in cells
                if c.get("cache_metrics")
            ]
            if cache_recs:
                if table_name not in hash_cache:
                    hash_cache[table_name] = _optional_training_hashes(table_name)
                arm_sum["repetition_and_cache"] = MCM.summarize_stage_repetition(
                    cache_recs, training_hashes=hash_cache[table_name]
                )
            arm_summaries[arm_key] = arm_sum

    training_curves, training_summary = _collect_training_summaries()
    nats_summary, bc_ask_grid = _collect_nats_and_bc_grids()
    summary = dict(
        foul_play_head_to_head=dict(
            battle_policy=state.get("battle_policy"),
            arms={k: _strip_private(v) for k, v in arm_summaries.items()},
            comparison=_compare_fp_arms(arm_summaries),
        ),
        training_summary=training_summary,
        training_curves=training_curves,
        nats_check=nats_summary,
        bc_ask_grid=bc_ask_grid,
    )
    out_json = out_dir / f"summary{'_smoke' if smoke else ''}.json"
    out_json.write_text(json.dumps(summary, indent=1) + "\n")
    written = write_figures(summary, out_dir / "figures")
    print(f"Wrote {out_json} and {len(written)} figures: {[str(p) for p in written]}", flush=True)
    print("FP_RIDGE_REPORT_DONE", flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("sample", "battle", "report"))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arms", default=None, help="comma-separated arm keys")
    ap.add_argument("--shared-db", action=argparse.BooleanOptionalAction, default=True, help="store battles in shared ~/vgc-data/matchup_regmb.sqlite (default: True)")
    ap.add_argument("--private-db", action="store_true", help="alias for --no-shared-db")
    ap.add_argument("--force-rebattle", action="store_true", help="re-score cells even if y is already stored")
    a = ap.parse_args(argv)
    arms = [x for x in a.arms.split(",") if x] if a.arms else None
    if a.cmd == "sample":
        run_sample(out_dir=a.out, smoke=a.smoke, arms=arms)
    elif a.cmd == "battle":
        run_battle(
            out_dir=a.out,
            smoke=a.smoke,
            workers=a.workers,
            arms=arms,
            shared_db=bool(a.shared_db and not a.private_db),
            force_rebattle=bool(a.force_rebattle),
        )
    elif a.cmd == "report":
        run_report(out_dir=a.out, smoke=a.smoke)


if __name__ == "__main__":
    main()
