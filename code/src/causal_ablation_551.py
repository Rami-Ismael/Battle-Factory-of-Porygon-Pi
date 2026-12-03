"""Battle-free 3-seed causal ablation matrix on the competitive high-win band (12/24-16/24, tables=False) — issue #551.

Separates classifier-free guidance sharpening, field-decoupled (gamma_species, T_species) vs. (gamma_sets, T_sets),
decoding order, and validator-redraw selection bias on both the matched 214k and full-corpus 450k Foul Play ridge
checkpoints (tables=False, lookahead=False, repair=False) across asks 12/24, 0.531, 14/24, and 16/24 x 3 seeds (1, 2, 3).

    /tmp/vgc-pilot/.venv/bin/python code/src/causal_ablation_551.py run [--smoke] [--device cpu] [--workers 4] [--threads 2]
    /tmp/vgc-pilot/.venv/bin/python code/src/causal_ablation_551.py report [--smoke]
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, "/tmp/vgc-pilot/src")
sys.path.insert(0, str(HERE))
import lossdown as L  # noqa: E402  (before diffusion84: its imports put /tmp/vgc-pilot/src first)
sys.path.insert(0, str(HERE))
import asked_vs_got as X  # noqa: E402
import diffusion84 as M  # noqa: E402
import echarts_chart as EC  # noqa: E402
import epoch_legality as EL  # noqa: E402
import heldout as HO  # noqa: E402
import sampler84 as S  # noqa: E402
import team84 as T  # noqa: E402
from hps_generate import Validator  # noqa: E402
from team_diversity import slots_from_paste  # noqa: E402

OUT_DIR = Path(os.environ.get("CAUSAL_ABLATION_551_OUT", Path.home() / "vgc-data" / "causal_ablation_551"))
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "causal-ablation-high-win-band-551"

CHECKPOINTS = {
    "fp_ridge_214k": dict(
        reader="Matched 214k ridge Foul Play checkpoint",
        short="214k ridge FP",
        checkpoint="stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_es3_cap80",
        table="lossdata84_foul_play_ridge_214k.npz",
    ),
    "fp_ridge_450k": dict(
        reader="Full-corpus 450k ridge Foul Play checkpoint",
        short="450k ridge FP",
        checkpoint="stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80",
        table="lossdata84_foul_play_ridge.npz",
    ),
}
CHECKPOINT_ORDER = ("fp_ridge_214k", "fp_ridge_450k")

ASKS = (
    dict(key="12/24", ask=12.0 / 24.0, seed_offset=12, regime="supported"),
    dict(key="0.531", ask=0.531, seed_offset=531, regime="supported"),
    dict(key="14/24", ask=14.0 / 24.0, seed_offset=14, regime="extrapolated"),
    dict(key="16/24", ask=16.0 / 24.0, seed_offset=16, regime="extrapolated"),
)
ASK_BY_KEY = {a["key"]: a for a in ASKS}
SUPPORTED_ASKS = ("12/24", "0.531")
EXTRAPOLATED_ASKS = ("14/24", "16/24")

SEEDS = (1, 2, 3)
KEEP = 64
BATCH = 96
MAX_TRIES = 512
CELL_SEED0 = 20261203
FLOOR_SEED0 = 202612030
BIN_HALF_WIDTH = 1.0 / 48.0

RULE_SHORT = {
    "Stat Points over 66": "Stat Points > 66",
    "move the species can't learn": "Move can't learn",
    "same move twice on one Pokémon": "Same move twice",
    "species used more than once": "Species > 1",
    "item used more than once": "Item > 1",
    "wrong Mega Stone": "Wrong Mega Stone",
    "ability the species can't have": "Ability can't have",
    "other item the species can't hold": "Other illegal item",
}
RULE_ORDER = tuple(RULE_SHORT.keys())

CONTROL_CODE = "conf_g2_t1"

ARMS = (
    dict(code="conf_g2_t1", reader="Confidence order, γ 2.0, T 1.0 (control)", group="Control", role="control",
         mode="confidence", guidance=(2.0, 2.0), temperature=(1.0, 1.0)),
    dict(code="conf_g1_t1", reader="γ 1.0 (no CFG), confidence", group="Guidance sweep", role="candidate",
         mode="confidence", guidance=(1.0, 1.0), temperature=(1.0, 1.0)),
    dict(code="conf_g0_t1", reader="γ 0.0 (unconditional reference), confidence", group="Guidance sweep", role="diagnostic",
         mode="confidence", guidance=(0.0, 0.0), temperature=(1.0, 1.0)),
    dict(code="dec_gsp100_tsp100_tset100", reader="γ_sp 1.0, T_sp 1.0, sets T 1.0 (confidence)", group="Decoupled (γ, T)", role="candidate",
         mode="confidence", guidance=(1.0, 2.0), temperature=(1.0, 1.0)),
    dict(code="dec_gsp100_tsp100_tset075", reader="γ_sp 1.0, T_sp 1.0, sets T 0.75 (confidence)", group="Decoupled (γ, T)", role="candidate",
         mode="confidence", guidance=(1.0, 2.0), temperature=(1.0, 0.75)),
    dict(code="dec_gsp100_tsp125_tset100", reader="γ_sp 1.0, T_sp 1.25, sets T 1.0 (confidence)", group="Decoupled (γ, T)", role="candidate",
         mode="confidence", guidance=(1.0, 2.0), temperature=(1.25, 1.0)),
    dict(code="dec_gsp100_tsp125_tset075", reader="γ_sp 1.0, T_sp 1.25, sets T 0.75 (confidence)", group="Decoupled (γ, T)", role="candidate",
         mode="confidence", guidance=(1.0, 2.0), temperature=(1.25, 0.75)),
    dict(code="dec_gsp125_tsp100_tset100", reader="γ_sp 1.25, T_sp 1.0, sets T 1.0 (confidence)", group="Decoupled (γ, T)", role="candidate",
         mode="confidence", guidance=(1.25, 2.0), temperature=(1.0, 1.0)),
    dict(code="dec_gsp125_tsp100_tset075", reader="γ_sp 1.25, T_sp 1.0, sets T 0.75 (confidence)", group="Decoupled (γ, T)", role="candidate",
         mode="confidence", guidance=(1.25, 2.0), temperature=(1.0, 0.75)),
    dict(code="dec_gsp125_tsp125_tset100", reader="γ_sp 1.25, T_sp 1.25, sets T 1.0 (confidence)", group="Decoupled (γ, T)", role="candidate",
         mode="confidence", guidance=(1.25, 2.0), temperature=(1.25, 1.0)),
    dict(code="dec_gsp125_tsp125_tset075", reader="γ_sp 1.25, T_sp 1.25, sets T 0.75 (confidence)", group="Decoupled (γ, T)", role="candidate",
         mode="confidence", guidance=(1.25, 2.0), temperature=(1.25, 0.75)),
    dict(code="ord_species_then_conf", reader="Species-then-confidence order, γ 2.0", group="Decoding order", role="candidate",
         mode="species_then_confidence", guidance=(2.0, 2.0), temperature=(1.0, 1.0)),
    dict(code="ord_tempered_conf_t1", reader="Tempered confidence (position T 1.0), γ 2.0", group="Decoding order", role="candidate",
         mode="tempered_confidence_t1", guidance=(2.0, 2.0), temperature=(1.0, 1.0)),
    dict(code="ord_species_first", reader="Species-first order, γ 2.0", group="Decoding order", role="candidate",
         mode="species_first", guidance=(2.0, 2.0), temperature=(1.0, 1.0)),
    dict(code="combo_stc_gsp100_tsp100_tset100", reader="γ_sp 1.0, T_sp 1.0, sets T 1.0 (species-then-conf)",
         group="Order × decoupled", role="candidate", mode="species_then_confidence", guidance=(1.0, 2.0), temperature=(1.0, 1.0)),
    dict(code="combo_stc_gsp100_tsp100_tset075", reader="γ_sp 1.0, T_sp 1.0, sets T 0.75 (species-then-conf)",
         group="Order × decoupled", role="candidate", mode="species_then_confidence", guidance=(1.0, 2.0), temperature=(1.0, 0.75)),
    dict(code="combo_stc_gsp100_tsp125_tset075", reader="γ_sp 1.0, T_sp 1.25, sets T 0.75 (species-then-conf)",
         group="Order × decoupled", role="candidate", mode="species_then_confidence", guidance=(1.0, 2.0), temperature=(1.25, 0.75)),
    dict(code="combo_stc_gsp125_tsp100_tset075", reader="γ_sp 1.25, T_sp 1.0, sets T 0.75 (species-then-conf)",
         group="Order × decoupled", role="candidate", mode="species_then_confidence", guidance=(1.25, 2.0), temperature=(1.0, 0.75)),
)
ARM_BY_CODE = {a["code"]: a for a in ARMS}
_MODEL_CACHE = {}
_REFS_CACHE = {}


def _save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, path)


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _species_lists_from_pastes(pastes):
    out = []
    for p in pastes:
        slots = slots_from_paste(p)
        if slots is not None:
            out.append(sorted(s["species"] for s in slots))
    return out


def species_diversity_metrics(species_lists, seed, subsets=200, size=5):
    """Exact 5-team effective species (eff5), pooled effective species, distinct line-ups, and top-6 share."""
    n = len(species_lists)
    if n == 0:
        return dict(teams=0, eff5=None, pooled_eff=None, distinct_lineups=0, top6_share=None, top_species_share=None)
    all_sp = [sp for team in species_lists for sp in team]
    counts = Counter(all_sp)
    total = float(sum(counts.values()))
    shares = np.array(list(counts.values()), dtype=np.float64) / total
    pooled_eff = float(np.exp(-(shares * np.log(shares)).sum()))
    top6_share = float(sum(v for _, v in counts.most_common(6)) / total)
    distinct_lineups = len({tuple(team) for team in species_lists})

    rng = np.random.default_rng(seed)
    k = min(size, n)
    effs, tops = [], []
    for _ in range(subsets):
        pick = rng.choice(n, k, replace=False)
        c = Counter(sp for i in pick for sp in species_lists[i])
        arr = np.array(list(c.values()), dtype=np.float64)
        sh = arr / arr.sum()
        effs.append(float(np.exp(-(sh * np.log(sh)).sum())))
        tops.append(float(sh.max()))
    return dict(
        teams=n,
        eff5=float(np.mean(effs)),
        pooled_eff=pooled_eff,
        distinct_lineups=distinct_lineups,
        top6_share=top6_share,
        top_species_share=float(np.mean(tops)),
    )


def compute_training_floors(table_name, asks=ASKS, slice_size=KEEP, n_slices=3):
    """Read-only 3-slice 64-team training-data floor from each ask-matched Foul Play ridge bin (|W - ask| <= 1/48)."""
    raw = np.load(X.RES / table_name)
    valid = ~np.isnan(raw["all_W"])
    W = raw["all_W"][valid]
    X_arr = raw["all_X"][valid]
    out = {}
    for ask_spec in asks:
        ask_val = ask_spec["ask"]
        mask = np.abs(W - ask_val) <= BIN_HALF_WIDTH
        rows = X_arr[mask]
        n_bin = int(len(rows))
        if n_bin == 0:
            out[ask_spec["key"]] = dict(
                bin_count=0, eff5_mean=None, eff5_slices=[], pooled_eff=None,
                distinct_lineups_3slices=0, distinct_lineups_full_bin=0, top6_share=None,
            )
            continue
        sp_all = [sorted(int(v) for v in row[::8][:6]) for row in rows]
        full_counts = Counter(sp for team in sp_all for sp in team)
        tot = float(sum(full_counts.values()))
        sh = np.array(list(full_counts.values()), dtype=np.float64) / tot
        full_pooled = float(np.exp(-(sh * np.log(sh)).sum()))
        full_top6 = float(sum(v for _, v in full_counts.most_common(6)) / tot)
        eff5_slices = []
        slice_lus = []
        for s_idx in range(1, n_slices + 1):
            rng = np.random.default_rng(FLOOR_SEED0 + 100 * ask_spec["seed_offset"] + s_idx)
            k = min(slice_size, n_bin)
            pick = rng.choice(n_bin, k, replace=False)
            picked = [sp_all[i] for i in pick]
            m = species_diversity_metrics(picked, FLOOR_SEED0 + 1000 * ask_spec["seed_offset"] + s_idx)
            eff5_slices.append(round(m["eff5"], 4))
            slice_lus.extend(tuple(t) for t in picked)
        out[ask_spec["key"]] = dict(
            bin_count=n_bin,
            eff5_mean=float(np.mean(eff5_slices)),
            eff5_slices=eff5_slices,
            pooled_eff=full_pooled,
            distinct_lineups_3slices=len(set(slice_lus)),
            distinct_lineups_full_bin=len({tuple(t) for t in sp_all}),
            top6_share=full_top6,
        )
    return out


def compute_gap_closure(arm_eff5_by_seed, ctrl_eff5_by_seed, floor_eff5, first_try_legal,
                        threshold=0.50, legal_gate=0.50, diagnostic=False):
    """Paired per-seed gap-closure check against the #548/#551 confirmation bar."""
    if floor_eff5 is None or len(arm_eff5_by_seed) != len(ctrl_eff5_by_seed) or not arm_eff5_by_seed:
        return dict(
            floor_eff5=floor_eff5,
            excess_gap_mean=None,
            bar_eff5_mean=None,
            deltas=[],
            closures=[],
            closure_mean=None,
            seeds_passing_50pct=0,
            closes_50pct_all_3_seeds=False,
            is_diagnostic=bool(diagnostic),
            passes_full_bar=False,
        )
    deltas, closures = [], []
    passing = 0
    for a_e, c_e in zip(arm_eff5_by_seed, ctrl_eff5_by_seed):
        excess = floor_eff5 - c_e
        delta = a_e - c_e
        deltas.append(round(delta, 4))
        if excess <= 1e-9:
            closure = 1.0 if (a_e >= c_e and a_e >= floor_eff5 - 1e-9) else 0.0
        else:
            closure = delta / excess
        closures.append(round(closure, 4))
        if closure >= threshold:
            passing += 1
    ctrl_mean = float(np.mean(ctrl_eff5_by_seed))
    arm_mean = float(np.mean(arm_eff5_by_seed))
    excess_mean = floor_eff5 - ctrl_mean
    bar_mean = ctrl_mean + threshold * excess_mean
    closure_mean = (arm_mean - ctrl_mean) / excess_mean if excess_mean > 1e-9 else (1.0 if (arm_mean >= ctrl_mean and arm_mean >= floor_eff5 - 1e-9) else 0.0)
    all_pass = passing == len(arm_eff5_by_seed)
    return dict(
        floor_eff5=round(floor_eff5, 4),
        excess_gap_mean=round(excess_mean, 4),
        bar_eff5_mean=round(bar_mean, 4),
        deltas=deltas,
        closures=closures,
        closure_mean=round(closure_mean, 4),
        seeds_passing_50pct=passing,
        closes_50pct_all_3_seeds=all_pass,
        is_diagnostic=bool(diagnostic),
        passes_full_bar=bool((not diagnostic) and all_pass and first_try_legal > legal_gate),
    )


def _cell_seed(ask_spec, seed):
    return CELL_SEED0 + 100 * ask_spec["seed_offset"] + seed


def _sync_device():
    dev_type = torch.device(M.DEV).type
    if dev_type == "mps":
        torch.mps.synchronize()
    elif dev_type == "cuda":
        torch.cuda.synchronize()


def _load_training_refs(table_name):
    """Fast cached training line-up species-ID sets and exact 84-field team keys (0.2s + 1.4s vs 130s string parse)."""
    if table_name not in _REFS_CACHE:
        raw = np.load(X.RES / table_name)
        keep = ~raw["all_val"] & ~np.isnan(raw["all_W"])
        arr = raw["all_X"][keep]
        sp_sorted = np.sort(arr[:, ::8][:, :6], axis=1)
        lu_ids = {tuple(r) for r in sp_sorted.tolist()}
        keys = EL.team_keys(arr)
        _REFS_CACHE[table_name] = (lu_ids, keys)
    return _REFS_CACHE[table_name]


def _load_cached_model(ck_path):
    key = (str(ck_path), str(M.DEV))
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = M.Model84.load(ck_path)
    return _MODEL_CACHE[key]


def _species_pass_stats(refusals):
    """Mean 1-indexed pass of the 1st and 6th species filled across batch 1."""
    if not refusals:
        return None, None
    orders = np.array([r["fill_order"] for r in refusals], dtype=np.int16)
    pass_of_col = np.empty_like(orders)
    pass_of_col[np.arange(len(orders))[:, None], orders] = np.arange(1, M.COLS + 1, dtype=np.int16)[None, :]
    sp_passes = np.sort(pass_of_col[:, S.SPECIES], axis=1)
    return float(sp_passes[:, 0].mean()), float(sp_passes[:, -1].mean())


def _run_cell(model, sampler, val, ask_spec, seed, keep, batch, max_tries, drafts_fp):
    """Run one (ask, seed) cell with tables=False, repair=False, logging every draft in AG84_DRAFTS_LOG format."""
    c_seed = _cell_seed(ask_spec, seed)
    ask = ask_spec["ask"]

    kept_pastes, kept_rows, kept_sp = [], [], []
    all_checked_drafts = []
    first_batch_drafts = []
    first_legal_count = 0
    first_err_sum = 0
    first_rule_counts = None
    first_sp_pass, sixth_sp_pass = None, None
    tried, rejected, heldout, batch_idx = 0, 0, 0, 0
    total_sample_sec, total_sampled = 0.0, 0

    while (batch_idx == 0 or (len(kept_pastes) < keep and tried < max_tries)):
        if batch_idx == 0:
            next_n = min(batch, max_tries)
        else:
            rem = keep - len(kept_pastes)
            est_leg = max(0.25, len(kept_pastes) / max(tried, 1))
            smart_n = max(32, int(math.ceil(rem / est_leg * 1.25)))
            next_n = min(batch, max_tries - tried, smart_n)
            if next_n <= 0:
                break

        _sync_device()
        t0 = time.perf_counter()
        rows = sampler.sample(next_n, ask=ask, seed=c_seed + 10_000 * batch_idx).cpu().numpy()
        _sync_device()
        total_sample_sec += time.perf_counter() - t0
        total_sampled += len(rows)

        if batch_idx == 0:
            breaks0 = EL.rule_breaks(model, rows)
            first_rule_counts = {r: int(breaks0[r].sum()) for r in RULE_ORDER}
            first_sp_pass, sixth_sp_pass = _species_pass_stats(sampler.last_refusals)

        for row in rows:
            paste, slots = model.to_paste(row, repair=False)
            err = val(paste)
            is_legal = err is None
            is_ho = is_legal and HO.is_heldout_text(paste)
            status = "rejected" if not is_legal else "heldout" if is_ho else "kept"
            reason = None if is_legal else EL.reason(err)
            sp_list = sorted(s["species"] for s in slots)
            sp_ids = tuple(sorted(int(v) for v in row[::8][:6]))

            if batch_idx == 0:
                first_legal_count += int(is_legal)
                first_err_sum += 0 if is_legal else len(EL.errors(err))
                first_batch_drafts.append(dict(status=status, reason=reason, sp=sp_list, sp_ids=sp_ids))

            in_redraw_budget = len(kept_pastes) < keep and tried < max_tries
            if batch_idx == 0 or in_redraw_budget:
                rec = dict(ask=ask, ask_key=ask_spec["key"], seed=seed, batch=batch_idx, status=status, reason=reason, paste=paste)
                if drafts_fp is not None:
                    drafts_fp.write(json.dumps(rec) + "\n")
                all_checked_drafts.append(dict(status=status, reason=reason, sp=sp_list, sp_ids=sp_ids))

            if in_redraw_budget:
                tried += 1
                if not is_legal:
                    rejected += 1
                elif is_ho:
                    heldout += 1
                else:
                    kept_pastes.append(paste)
                    kept_rows.append(row.tolist())
                    kept_sp.append([sum(s["evs"].values()) for s in slots])
            elif batch_idx > 0:
                break

        batch_idx += 1
        if len(kept_pastes) >= keep or tried >= max_tries:
            break

    kept_sp_lists = _species_lists_from_pastes(kept_pastes)
    kept_div = species_diversity_metrics(kept_sp_lists, c_seed)

    # Pre-validator diversity on all 6-distinct-species drafts from the unbiased first batch
    fb_six = [d["sp"] for d in first_batch_drafts if len(set(d["sp"])) == 6]
    fb_six_div = species_diversity_metrics(fb_six, c_seed + 1)
    # Also on all checked drafts (AG84_DRAFTS_LOG) for direct comparison with #550
    all_six = [d["sp"] for d in all_checked_drafts if len(set(d["sp"])) == 6]
    all_six_div = species_diversity_metrics(all_six, c_seed + 2)

    return dict(
        ask_key=ask_spec["key"],
        ask=ask,
        seed=seed,
        first_batch_n=len(first_batch_drafts),
        first_legal_count=first_legal_count,
        first_try_legal=first_legal_count / max(len(first_batch_drafts), 1),
        first_errors_per_team=first_err_sum / max(len(first_batch_drafts), 1),
        first_rule_counts=first_rule_counts or {r: 0 for r in RULE_ORDER},
        first_species_pass=first_sp_pass,
        sixth_species_pass=sixth_sp_pass,
        redraw_tries=tried,
        redraw_rejected=rejected,
        heldout_dropped=heldout,
        cap_hit=len(kept_pastes) < keep,
        kept_n=len(kept_pastes),
        kept_div=kept_div,
        pre_val_first_batch_six_div=fb_six_div,
        pre_val_checked_six_div=all_six_div,
        first_batch_drafts=first_batch_drafts,
        kept_sp_lists=kept_sp_lists,
        kept_rows=kept_rows,
        kept_sp_totals=kept_sp,
        sample_pastes=kept_pastes[:2],
        sample_seconds=round(total_sample_sec, 3),
        sampled_teams=total_sampled,
    )


def _summarize_arm_for_ask(cells, train_lu_ids, train_keys, ask_seed):
    first_n = sum(c["first_batch_n"] for c in cells)
    first_leg = sum(c["first_legal_count"] for c in cells)
    first_try_legal = first_leg / max(first_n, 1)
    first_try_legal_by_seed = [round(c["first_try_legal"], 4) for c in cells]
    rule_shares = {r: round(sum(c["first_rule_counts"][r] for c in cells) / max(first_n, 1), 4) for r in RULE_ORDER}

    kept_sp_all = [sp for c in cells for sp in c["kept_sp_lists"]]
    kept_rows_all = [r for c in cells for r in c["kept_rows"]]
    kept_sp_totals = [v for c in cells for team_sp in c["kept_sp_totals"] for v in team_sp]
    eff5_by_seed = [round(c["kept_div"]["eff5"], 4) for c in cells if c["kept_div"]["eff5"] is not None]
    pooled_by_seed = [round(c["kept_div"]["pooled_eff"], 4) for c in cells if c["kept_div"]["pooled_eff"] is not None]
    top6_by_seed = [round(c["kept_div"]["top6_share"], 4) for c in cells if c["kept_div"]["top6_share"] is not None]
    lus_by_seed = [int(c["kept_div"]["distinct_lineups"]) for c in cells]

    pooled_all = species_diversity_metrics(kept_sp_all, ask_seed)
    exact_copy = float(np.mean([EL.team_key(r) in train_keys for r in kept_rows_all])) if kept_rows_all else 0.0
    lineup_copy = float(np.mean([tuple(sorted(int(v) for v in r[::8][:6])) in train_lu_ids for r in kept_rows_all])) if kept_rows_all else 0.0

    # Pre-validator vs post-validator diagnostics from the same unbiased first_batch_drafts pool
    pre_eff5_by_seed = [c["pre_val_first_batch_six_div"]["eff5"] for c in cells if c["pre_val_first_batch_six_div"]["eff5"] is not None]
    fb_drafts = [d for c in cells for d in c["first_batch_drafts"]]
    fb_six = [d for d in fb_drafts if len(set(d["sp_ids"])) == 6]
    fb_novel = [d for d in fb_six if d["sp_ids"] not in train_lu_ids]
    fb_copied = [d for d in fb_six if d["sp_ids"] in train_lu_ids]
    fb_six_pooled = species_diversity_metrics([d["sp"] for d in fb_six], ask_seed + 7)

    delta_eff5 = (float(np.mean(eff5_by_seed)) - float(np.mean(pre_eff5_by_seed))) if (eff5_by_seed and pre_eff5_by_seed) else None
    delta_pooled = (pooled_all["pooled_eff"] - fb_six_pooled["pooled_eff"]) if (pooled_all["pooled_eff"] and fb_six_pooled["pooled_eff"]) else None
    sp1_vals = [c["first_species_pass"] for c in cells if c.get("first_species_pass") is not None]
    sp6_vals = [c["sixth_species_pass"] for c in cells if c.get("sixth_species_pass") is not None]

    return dict(
        first_batch_tries=first_n,
        first_try_legal=round(first_try_legal, 4),
        first_try_legal_by_seed=first_try_legal_by_seed,
        errors_per_team=round(float(np.mean([c["first_errors_per_team"] for c in cells])), 4),
        rule_shares=rule_shares,
        first_species_pass=round(float(np.mean(sp1_vals)), 1) if sp1_vals else None,
        sixth_species_pass=round(float(np.mean(sp6_vals)), 1) if sp6_vals else None,
        redraw_tries_mean=round(float(np.mean([c["redraw_tries"] for c in cells])), 2),
        cap_hits=int(sum(int(c["cap_hit"]) for c in cells)),
        heldout_dropped=int(sum(c["heldout_dropped"] for c in cells)),
        kept_total=len(kept_sp_all),
        eff5_mean=round(float(np.mean(eff5_by_seed)), 4) if eff5_by_seed else None,
        eff5_by_seed=eff5_by_seed,
        pooled_eff=round(pooled_all["pooled_eff"], 4) if pooled_all["pooled_eff"] is not None else None,
        pooled_eff_by_seed=pooled_by_seed,
        distinct_lineups=int(pooled_all["distinct_lineups"]),
        distinct_lineups_by_seed=lus_by_seed,
        top6_share=round(pooled_all["top6_share"], 4) if pooled_all["top6_share"] is not None else None,
        top6_share_by_seed=top6_by_seed,
        exact_copy_rate=round(exact_copy, 4),
        lineup_copy_rate=round(lineup_copy, 4),
        novel_lineup_share=round(1.0 - lineup_copy, 4),
        mean_stat_points=round(float(np.mean(kept_sp_totals)), 2) if kept_sp_totals else None,
        pre_val_six_eff5_mean=round(float(np.mean(pre_eff5_by_seed)), 4) if pre_eff5_by_seed else None,
        pre_val_six_pooled_eff=round(fb_six_pooled["pooled_eff"], 4) if fb_six_pooled["pooled_eff"] is not None else None,
        validator_delta_eff5=round(delta_eff5, 4) if delta_eff5 is not None else None,
        validator_delta_pooled_eff=round(delta_pooled, 4) if delta_pooled is not None else None,
        pre_val_repeated_species_share=round(1.0 - len(fb_six) / max(len(fb_drafts), 1), 4),
        pre_val_novel_legal_share=round(float(np.mean([d["status"] != "rejected" for d in fb_novel])), 4) if fb_novel else None,
        pre_val_copied_legal_share=round(float(np.mean([d["status"] != "rejected" for d in fb_copied])), 4) if fb_copied else None,
        sample_seconds=round(sum(c["sample_seconds"] for c in cells), 2),
        sampled_teams=int(sum(c["sampled_teams"] for c in cells)),
    )


def _round_trip_check(model, val, rows):
    checked, matched = 0, 0
    for row in rows[:20]:
        arr = np.asarray(row, dtype=np.int64)
        paste, slots = model.to_paste(arr, repair=False)
        reencoded = T.encode(model.V, slots)
        if EL.team_key(arr) == EL.team_key(reencoded) and val(paste) is None:
            matched += 1
        checked += 1
    return dict(teams_checked=checked, matched=matched, passed=checked > 0 and matched == checked)


def _cfg_signature(cfg):
    return dict(
        asks=list(cfg["asks"]),
        seeds=list(cfg["seeds"]),
        keep=int(cfg["keep"]),
        batch=int(cfg["batch"]),
        max_tries=int(cfg["max_tries"]),
    )


def _cached_arm_matches(cached, cfg):
    sig = _cfg_signature(cfg)
    if "cfg_sig" in cached:
        return cached["cfg_sig"] == sig
    # Backwards compatibility for arms saved before cfg_sig existed (default full-run config)
    default_sig = dict(asks=[a["key"] for a in ASKS], seeds=list(SEEDS), keep=KEEP, batch=BATCH, max_tries=MAX_TRIES)
    return sig == default_sig and set(cached.get("by_ask", {}).keys()) == set(sig["asks"])


def _worker_run_arm(job):
    """Run all (ask, seed) cells for one (ckpt_key, arm_code) in a worker process."""
    ckpt_key, arm_code, cfg = job
    torch.set_num_threads(cfg["threads"])
    M.DEV = torch.device(cfg["device"])

    ckpt_spec = CHECKPOINTS[ckpt_key]
    arm_spec = ARM_BY_CODE[arm_code]
    ck_path = L.CK / f"{ckpt_spec['checkpoint']}.pt"
    out_dir = Path(cfg["out_dir"])
    arm_path = out_dir / "arms" / f"{ckpt_key}__{arm_code}.json"
    drafts_path = out_dir / "drafts" / f"{ckpt_key}__{arm_code}.jsonl"

    if arm_path.exists() and not cfg["fresh"] and not cfg["smoke"]:
        cached = json.loads(arm_path.read_text())
        if _cached_arm_matches(cached, cfg):
            return cached

    drafts_path.parent.mkdir(parents=True, exist_ok=True)
    if drafts_path.exists():
        drafts_path.unlink()

    t0 = time.perf_counter()
    model = _load_cached_model(ck_path)
    train_lu, train_keys = _load_training_refs(ckpt_spec["table"])
    sampler = S.Sampler84(
        model,
        arm_spec["mode"],
        tables=False,
        lookahead=False,
        guidance=arm_spec["guidance"],
        temperature=arm_spec["temperature"],
        top_p=1.0,
    )
    val = Validator()
    by_ask = {}
    rt_rows = []
    sample_pastes = {}
    try:
        with drafts_path.open("w", buffering=1) as dfp:
            for ask_key in cfg["asks"]:
                ask_spec = ASK_BY_KEY[ask_key]
                cells = [
                    _run_cell(model, sampler, val, ask_spec, seed, cfg["keep"], cfg["batch"], cfg["max_tries"], dfp)
                    for seed in cfg["seeds"]
                ]
                if not rt_rows:
                    rt_rows = [r for c in cells for r in c["kept_rows"]][:20]
                sample_pastes[ask_key] = [p for c in cells for p in c["sample_pastes"]][:2]
                by_ask[ask_key] = _summarize_arm_for_ask(cells, train_lu, train_keys, CELL_SEED0 + 1000 * ask_spec["seed_offset"])
        round_trip = _round_trip_check(model, val, rt_rows) if arm_code == CONTROL_CODE else None
    finally:
        val.close()

    result = dict(
        ckpt_key=ckpt_key,
        arm_code=arm_code,
        reader=arm_spec["reader"],
        group=arm_spec["group"],
        role=arm_spec["role"],
        mode=arm_spec["mode"],
        guidance=list(arm_spec["guidance"]),
        temperature=list(arm_spec["temperature"]),
        cfg_sig=_cfg_signature(cfg),
        by_ask=by_ask,
        drafts_log=str(drafts_path),
        sample_pastes=sample_pastes,
        round_trip=round_trip,
        wall_seconds=round(time.perf_counter() - t0, 2),
    )
    if not cfg["smoke"]:
        _save_json(arm_path, result)
    print(
        f"[{ckpt_key:13s} | {arm_code:32s}] "
        + "  ".join(
            f"{ak}: leg {by_ask[ak]['first_try_legal']:5.1%} eff5 {by_ask[ak]['eff5_mean'] or 0:5.2f} "
            f"pool {by_ask[ak]['pooled_eff'] or 0:5.2f} lu {by_ask[ak]['distinct_lineups']:3d}"
            for ak in cfg["asks"]
        )
        + f"  ({result['wall_seconds']:.1f}s)",
        flush=True,
    )
    return result


def _attach_gap_closures(data):
    """Attach paired per-seed gap-closure verdicts against each checkpoint's control and training floor."""
    for ckpt_key, ck_data in data["checkpoints"].items():
        floors = ck_data["training_floor"]
        arms = ck_data["arms"]
        ctrl = arms.get(CONTROL_CODE)
        if ctrl is None:
            continue
        for arm_code, arm in arms.items():
            is_diag = ARM_BY_CODE.get(arm_code, arm).get("role") == "diagnostic"
            for ask_key, m in arm["by_ask"].items():
                floor_eff = floors.get(ask_key, {}).get("eff5_mean")
                ctrl_m = ctrl["by_ask"].get(ask_key)
                if ctrl_m is None:
                    continue
                m["gap_closure"] = compute_gap_closure(
                    m["eff5_by_seed"],
                    ctrl_m["eff5_by_seed"],
                    floor_eff,
                    m["first_try_legal"],
                    diagnostic=is_diag,
                )


def _stored_214k_control_reference():
    path = Path.home() / "vgc-data" / "results" / "stat_points_84_net84_foul_play_ridge_214k_conf_notables.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    out = {}
    for k in (12, 14, 16):
        cells = [c for c in d["cells"].values() if c.get("numerator") == k]
        if not cells:
            continue
        out[f"{k}/24"] = dict(
            legal=round(float(np.mean([c["legal"] for c in cells])), 4),
            eff5=round(float(np.mean([c["div"]["effective_species"] for c in cells])), 4),
        )
    return out


def run_ablation(out_dir=OUT_DIR, smoke=False, device="cpu", workers=4, threads=2,
                 selected_ckpts=None, selected_arms=None, fresh=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / ("results_smoke.json" if smoke else "results.json")

    ckpts = [k for k in CHECKPOINT_ORDER if selected_ckpts is None or k in selected_ckpts]
    arm_codes = [a["code"] for a in ARMS if selected_arms is None or a["code"] in selected_arms]
    asks = ("12/24", "16/24") if smoke else tuple(a["key"] for a in ASKS)
    seeds = (1,) if smoke else SEEDS
    keep = 8 if smoke else KEEP
    batch = 16 if smoke else BATCH
    max_tries = 64 if smoke else MAX_TRIES

    cfg = dict(
        out_dir=str(out_dir),
        smoke=smoke,
        device=device,
        threads=threads,
        asks=asks,
        seeds=seeds,
        keep=keep,
        batch=batch,
        max_tries=max_tries,
        fresh=fresh,
    )

    t_all = time.perf_counter()
    jobs = [(ck, arm, cfg) for ck in ckpts for arm in arm_codes]
    print(f"Launching {len(jobs)} checkpoint-arm jobs ({len(ckpts)} ckpts x {len(arm_codes)} arms x {len(asks)} asks x {len(seeds)} seeds) "
          f"on {device} with workers={workers}, threads={threads}...", flush=True)

    if workers <= 1 or len(jobs) == 1:
        results = [_worker_run_arm(j) for j in jobs]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(workers, len(jobs))) as pool:
            results = pool.map(_worker_run_arm, jobs)

    # Assemble authoritative JSON
    data = dict(
        commit=_git_commit(),
        config=dict(
            asks=list(asks),
            seeds=list(seeds),
            keep=keep,
            batch=batch,
            max_tries=max_tries,
            tables=False,
            lookahead=False,
            repair=False,
            top_p=1.0,
            device=device,
            workers=workers,
            threads=threads,
            smoke=smoke,
        ),
        checkpoints={},
        preflight={},
        total_wall_seconds=round(time.perf_counter() - t_all, 2),
    )

    for ck in ckpts:
        spec = CHECKPOINTS[ck]
        ck_path = L.CK / f"{spec['checkpoint']}.pt"
        ck_arms = {r["arm_code"]: r for r in results if r["ckpt_key"] == ck}
        floors = compute_training_floors(spec["table"], asks=[ASK_BY_KEY[k] for k in asks], slice_size=keep, n_slices=3)
        data["checkpoints"][ck] = dict(
            **spec,
            checkpoint_sha256=hashlib.sha256(ck_path.read_bytes()).hexdigest(),
            training_floor=floors,
            arms=ck_arms,
        )

    _attach_gap_closures(data)

    # Preflight probes summary
    ref_214k = _stored_214k_control_reference()
    ctrl_214k = data["checkpoints"].get("fp_ridge_214k", {}).get("arms", {}).get(CONTROL_CODE)
    parity = None
    if ref_214k and ctrl_214k:
        parity = {
            k: dict(
                stored_eff5=ref_214k[k]["eff5"],
                got_eff5=ctrl_214k["by_ask"][k]["eff5_mean"],
                stored_legal=ref_214k[k]["legal"],
                got_legal=ctrl_214k["by_ask"][k]["first_try_legal"],
            )
            for k in ("12/24", "14/24", "16/24")
            if k in ref_214k and k in ctrl_214k["by_ask"]
        }
    cond_probe = {}
    for ck in ckpts:
        arms = data["checkpoints"][ck]["arms"]
        if all(c in arms for c in ("conf_g0_t1", "conf_g1_t1", "conf_g2_t1")) and "12/24" in asks:
            cond_probe[ck] = dict(
                g0_eff5=arms["conf_g0_t1"]["by_ask"]["12/24"]["eff5_mean"],
                g1_eff5=arms["conf_g1_t1"]["by_ask"]["12/24"]["eff5_mean"],
                g2_eff5=arms["conf_g2_t1"]["by_ask"]["12/24"]["eff5_mean"],
                monotone_drop=arms["conf_g0_t1"]["by_ask"]["12/24"]["eff5_mean"] > arms["conf_g2_t1"]["by_ask"]["12/24"]["eff5_mean"],
            )
    data["preflight"] = dict(
        round_trip={ck: data["checkpoints"][ck]["arms"].get(CONTROL_CODE, {}).get("round_trip") for ck in ckpts},
        control_214k_parity_vs_stored=parity,
        condition_guidance_sensitivity_12of24=cond_probe,
        skipped_probes="Training smoke, battle Controls, battle Invariance, and battle Repeat skipped (battle-free read-only evaluation on stored checkpoints).",
    )
    _save_json(res_path, data)
    print(f"CAUSAL_ABLATION_551_DONE ({data['total_wall_seconds']:.1f}s) -> {res_path}", flush=True)
    return res_path


def _sync_metadata(data):
    for ck_data in data["checkpoints"].values():
        for code, arm in ck_data["arms"].items():
            if code in ARM_BY_CODE:
                arm["reader"] = ARM_BY_CODE[code]["reader"]
                arm["group"] = ARM_BY_CODE[code]["group"]
                arm["role"] = ARM_BY_CODE[code]["role"]


def format_markdown_report(data):
    _sync_metadata(data)
    _attach_gap_closures(data)
    asks = data["config"]["asks"]
    lines = ["# Battle-free 3-seed causal ablation matrix on the competitive high-win band (Issue #551)", ""]

    for ck_key in CHECKPOINT_ORDER:
        if ck_key not in data["checkpoints"]:
            continue
        ck = data["checkpoints"][ck_key]
        lines.append(f"## {ck['reader']} (`{ck_key}`)")
        lines.append("")
        # Training floor summary
        lines.append("### Ask-matched training-data floor (3 read-only 64-team slices, `|W − ask| ≤ 1/48`)")
        lines.append("")
        lines.append("| Ask | Regime | Bin count `n` | Floor `eff5` (3 slices) | Full-bin pooled eff. species | Full-bin top-6 share |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for ak in asks:
            fl = ck["training_floor"][ak]
            reg = ASK_BY_KEY[ak]["regime"]
            eff_s = f"{fl['eff5_mean']:.2f} {fl['eff5_slices']}" if fl["eff5_mean"] is not None else "—"
            pool_s = f"{fl['pooled_eff']:.2f}" if fl["pooled_eff"] is not None else "—"
            t6_s = f"{fl['top6_share']:.1%}" if fl["top6_share"] is not None else "—"
            lines.append(f"| `{ak}` | {reg} | {fl['bin_count']:,} | {eff_s} | {pool_s} | {t6_s} |")
        lines.append("")

        for ak in asks:
            fl = ck["training_floor"][ak]
            ctrl = ck["arms"].get(CONTROL_CODE, {}).get("by_ask", {}).get(ak)
            bar_str = ""
            if ctrl and fl["eff5_mean"] is not None:
                bar = ctrl["eff5_mean"] + 0.5 * (fl["eff5_mean"] - ctrl["eff5_mean"])
                bar_str = f" · floor `{fl['eff5_mean']:.2f}`, control `{ctrl['eff5_mean']:.2f}`, ≥50% bar `≥ {bar:.2f}`"
            lines.append(f"### Ask `{ak}` ({ASK_BY_KEY[ak]['regime']}{bar_str})")
            lines.append("")
            lines.append("| Arm | Group | First-try legal | `eff5` (s1, s2, s3) | Gap closure (3/3?) | Pooled eff. | Distinct LU | Top-6 share | Exact copy / LU copy | Val Δ `eff5` | Sp pass 1st/6th | Mean SP |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for spec in ARMS:
                code = spec["code"]
                if code not in ck["arms"] or ak not in ck["arms"][code]["by_ask"]:
                    continue
                arm = ck["arms"][code]
                m = arm["by_ask"][ak]
                gc = m.get("gap_closure", {})
                if gc.get("closure_mean") is not None:
                    if gc.get("is_diagnostic"):
                        tag = "DIAG"
                    elif gc["passes_full_bar"]:
                        tag = "PASS"
                    elif gc["closes_50pct_all_3_seeds"]:
                        tag = "3/3<50%leg"
                    else:
                        tag = f"{gc['seeds_passing_50pct']}/3"
                    gc_s = f"{gc['closure_mean']*100:+.0f}% ({tag})"
                else:
                    gc_s = "—"
                seeds_s = ", ".join(f"{v:.2f}" for v in m["eff5_by_seed"])
                dv = f"{m['validator_delta_eff5']:+.2f}" if m.get("validator_delta_eff5") is not None else "—"
                sp_pass = f"{m['first_species_pass']:.1f}/{m['sixth_species_pass']:.1f}" if m.get("first_species_pass") is not None else "—"
                sp_s = f"{m['mean_stat_points']:.1f}" if m.get("mean_stat_points") is not None else "—"
                lines.append(
                    f"| {arm['reader']} | {arm['group']} | {m['first_try_legal']:.1%} | "
                    f"**{m['eff5_mean']:.2f}** ({seeds_s}) | {gc_s} | "
                    f"{m['pooled_eff']:.2f} | {m['distinct_lineups']}/{m['kept_total']} | "
                    f"{m['top6_share']:.1%} | {m['exact_copy_rate']:.1%} / {m['lineup_copy_rate']:.1%} | {dv} | {sp_pass} | {sp_s} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def _group_color(group):
    return {
        "Control": "#0b0b0b",
        "Guidance sweep": "#dc2626",
        "Decoupled (γ, T)": "#2563eb",
        "Decoding order": "#d97706",
        "Order × decoupled": "#059669",
    }.get(group, "#64748b")


def _format_floor_note(data):
    asks = data["config"]["asks"]
    parts = []
    for ck_key in CHECKPOINT_ORDER:
        if ck_key not in data["checkpoints"]:
            continue
        ck = data["checkpoints"][ck_key]
        vals = [
            f"{ck['training_floor'][ak]['eff5_mean']:.2f}" if ck["training_floor"].get(ak, {}).get("eff5_mean") is not None else "empty"
            for ak in asks
        ]
        parts.append(f"{ck['short']} = {' / '.join(vals)}")
    return "Ask-matched corpus floors (" + ", ".join(asks) + "): " + "; ".join(parts) + "."


def _chart_supported_band_pareto(data, fig_dirs):
    """Frame 1: First-try legality vs. 5-team effective species on supported band (12/24 & 0.531) across both checkpoints."""
    panels = [(ck, ak) for ck in CHECKPOINT_ORDER if ck in data["checkpoints"] for ak in SUPPORTED_ASKS if ak in data["config"]["asks"]]
    if not panels:
        return
    n = len(panels)
    cols = 2 if n > 1 else 1
    rows = math.ceil(n / cols)
    grids, xaxes, yaxes, series, titles = [], [], [], [], []
    groups_in_legend = ["Control", "Guidance sweep", "Decoupled (γ, T)", "Decoding order", "Order × decoupled"]
    labeled_codes = {
        "conf_g2_t1": ("Control", "bottom"),
        "conf_g1_t1": ("γ=1.0", "left"),
        "conf_g0_t1": ("γ=0.0 (ref)", "right"),
        "combo_stc_gsp100_tsp100_tset075": ("Sp-then-conf + T.75", "top"),
        "combo_stc_gsp100_tsp125_tset075": ("Sp-then-conf + Tsp1.25", "left"),
    }

    all_legs = [
        arm["by_ask"][ak]["first_try_legal"] * 100
        for ck_key, ak in panels
        for arm in data["checkpoints"][ck_key]["arms"].values()
        if ak in arm["by_ask"]
    ]
    all_effs = [
        arm["by_ask"][ak]["eff5_mean"]
        for ck_key, ak in panels
        for arm in data["checkpoints"][ck_key]["arms"].values()
        if ak in arm["by_ask"] and arm["by_ask"][ak]["eff5_mean"] is not None
    ]
    x_min = min(45, max(0, int(min(all_legs, default=45)) - 5))
    y_min = min(6, max(0, math.floor(min(all_effs, default=6) - 0.5)))
    y_max = max(16.5, math.ceil((max(all_effs, default=16) + 0.8) * 2) / 2)

    for idx, (ck_key, ak) in enumerate(panels):
        r, c = divmod(idx, cols)
        left = 8 + c * 49
        top = 13 + r * 47
        grids.append(dict(left=f"{left}%", top=f"{top}%", width="39%", height="33%"))
        ck = data["checkpoints"][ck_key]
        fl = ck["training_floor"][ak]["eff5_mean"]
        ctrl_arm = ck["arms"].get(CONTROL_CODE)
        ctrl_e = ctrl_arm["by_ask"][ak]["eff5_mean"] if (ctrl_arm and ak in ctrl_arm["by_ask"]) else None
        bar_e = ctrl_e + 0.5 * (fl - ctrl_e) if (fl is not None and ctrl_e is not None) else None
        titles.append(dict(
            text=f"{ck['short']} · ask {ak} (floor {fl:.2f}, bar ≥{bar_e:.2f})" if bar_e is not None else f"{ck['short']} · ask {ak}",
            left=f"{left}%", top=f"{top - 5}%", textStyle=dict(fontSize=12, fontWeight="bold"),
        ))
        xaxes.append(dict(gridIndex=idx, type="value", min=x_min, max=100, name="First-try legal (%)" if r == rows - 1 else "",
                          nameLocation="middle", nameGap=24))
        yaxes.append(dict(gridIndex=idx, type="value", min=y_min, max=y_max, name="eff5" if c == 0 else "",
                          nameLocation="middle", nameGap=32))
        for g_idx, grp in enumerate(groups_in_legend):
            pts = []
            for spec in ARMS:
                if spec["group"] != grp or spec["code"] not in ck["arms"]:
                    continue
                arm = ck["arms"][spec["code"]]
                m = arm["by_ask"][ak]
                gc = m.get("gap_closure", {})
                lbl_info = labeled_codes.get(spec["code"])
                closure_val = round(gc["closure_mean"] * 100, 0) if gc.get("closure_mean") is not None else None
                verdict = "DIAG (uncond.)" if gc.get("is_diagnostic") else ("PASS 3/3" if gc.get("passes_full_bar") else f"{gc.get('seeds_passing_50pct', 0)}/3")
                pt = dict(
                    value=[round(m["first_try_legal"] * 100, 1), round(m["eff5_mean"], 2)],
                    name=arm["reader"],
                    code=spec["code"],
                    pooled=m["pooled_eff"],
                    lus=m["distinct_lineups"],
                    top6=round(m["top6_share"] * 100, 1),
                    lu_copy=round(m["lineup_copy_rate"] * 100, 1),
                    closure=closure_val,
                    verdict=verdict,
                    seeds=m["eff5_by_seed"],
                )
                if lbl_info:
                    pt["label"] = dict(show=True, formatter=lbl_info[0], position=lbl_info[1], fontSize=9.5, distance=5)
                pts.append(pt)
            s = dict(
                type="scatter",
                name=grp,
                xAxisIndex=idx,
                yAxisIndex=idx,
                color=_group_color(grp),
                symbol="diamond" if grp == "Control" else "circle",
                symbolSize=12 if grp in ("Control", "Order × decoupled") else 8.5,
                emphasis=dict(focus="series"),
                data=pts,
            )
            if g_idx == 0:
                mark_data = [dict(xAxis=50, lineStyle=dict(type="dashed", color="#6f6e69"), label=dict(formatter="50%", position="insideEndBottom", fontSize=9))]
                if fl is not None:
                    mark_data.append(dict(yAxis=round(fl, 2), lineStyle=dict(type="solid", color="#059669", width=1.3),
                                          label=dict(formatter=f"Floor {fl:.2f}", position="insideStartTop", fontSize=9)))
                if bar_e is not None:
                    mark_data.append(dict(yAxis=round(bar_e, 2), lineStyle=dict(type="dashed", color="#2563eb", width=1.3),
                                          label=dict(formatter=f"50% bar {bar_e:.2f}", position="insideEndBottom", fontSize=9)))
                s["markLine"] = dict(silent=True, symbol="none", data=mark_data)
            series.append(s)

    opt = dict(
        title=titles,
        legend=dict(top=0, data=groups_in_legend),
        grid=grids,
        xAxis=xaxes,
        yAxis=yaxes,
        tooltip=dict(
            trigger="item",
            formatter=(
                "js:p => p.data.name + ' (' + p.data.code + ')<br>"
                "First-try legal: ' + p.data.value[0] + '% · eff5: ' + p.data.value[1] + ' (seeds: ' + p.data.seeds.join(', ') + ')<br>"
                "Gap closure: ' + (p.data.closure === null ? '—' : p.data.closure + '%') + ' (' + p.data.verdict + ')<br>"
                "Pooled eff: ' + p.data.pooled + ' · Distinct LU: ' + p.data.lus + ' · Top-6: ' + p.data.top6 + '% · LU copy: ' + p.data.lu_copy + '%'"
            ),
        ),
        series=series,
        animation=False,
    )
    cfg = data["config"]
    for d in fig_dirs:
        EC.write_chart(
            opt,
            Path(d) / "supported_band_pareto.html",
            title="Supported competitive high-win band (12/24 & 0.531): legality vs. 5-team effective species",
            subtitle="Upper-right is higher first-try legality and higher eff5; dashed blue line marks 50% gap closure toward the solid green ask-matched corpus floor (214k ⊂ 450k nested corpora; ~43% shared rows across 12/24 and 0.531 bins).",
            note=f"Tables off (tables=False), lookahead off, Stat Alignment repair off, {len(cfg['seeds'])} seeds × {cfg['keep']} legal teams per cell ({len(cfg['seeds']) * cfg['batch']} first-try draws per point). γ=0.0 is an unconditional diagnostic reference. Hover any point for per-seed eff5, pooled effective species, distinct line-ups, and training line-up copy rate.",
            height=640,
        )


def _chart_supported_vs_tail_bars(data, fig_dirs):
    """Frame 2: Supported band vs. extrapolated ridge tail (12/24, 0.531, 14/24, 16/24) side-by-side on 214k & 450k."""
    asks = data["config"]["asks"]
    focus_codes = [
        "conf_g2_t1",
        "conf_g1_t1",
        "conf_g0_t1",
        "dec_gsp100_tsp100_tset075",
        "dec_gsp100_tsp125_tset075",
        "ord_species_then_conf",
        "ord_tempered_conf_t1",
        "ord_species_first",
        "combo_stc_gsp100_tsp100_tset100",
        "combo_stc_gsp100_tsp100_tset075",
        "combo_stc_gsp100_tsp125_tset075",
        "combo_stc_gsp125_tsp100_tset075",
    ]
    ck_keys = [k for k in CHECKPOINT_ORDER if k in data["checkpoints"]]
    if not ck_keys:
        return
    present = [c for c in focus_codes if all(c in data["checkpoints"][ck]["arms"] for ck in ck_keys)]
    names = [ARM_BY_CODE[c]["reader"] for c in reversed(present)]
    ask_colors = {"12/24": "#2563eb", "0.531": "#0891b2", "14/24": "#d97706", "16/24": "#dc2626"}

    all_vals = [
        data["checkpoints"][ck]["arms"][c]["by_ask"][ak]["eff5_mean"]
        for ck in ck_keys for c in present for ak in asks
        if data["checkpoints"][ck]["arms"][c]["by_ask"][ak]["eff5_mean"] is not None
    ]
    x_min = min(6, max(0, math.floor(min(all_vals, default=6) - 0.5)))
    x_max = max(16.5, math.ceil((max(all_vals, default=16) + 0.8) * 2) / 2)

    grids, xaxes, yaxes, series, titles = [], [], [], [], []
    for idx, ck_key in enumerate(ck_keys):
        ck = data["checkpoints"][ck_key]
        if len(ck_keys) == 1:
            grids.append(dict(left="42%", right="4%", top="13%", bottom="10%"))
            titles.append(dict(text=ck["reader"], left="42%", top="7%", textStyle=dict(fontSize=12, fontWeight="bold")))
        else:
            left = 40 if idx == 0 else 71
            grids.append(dict(left=f"{left}%", width="26%", top="13%", bottom="11%"))
            titles.append(dict(text=ck["short"], left=f"{left}%", top="7%", textStyle=dict(fontSize=12, fontWeight="bold")))
        xaxes.append(dict(gridIndex=idx, type="value", min=x_min, max=x_max, name="eff5 (3-seed mean)", nameLocation="middle", nameGap=26))
        yaxes.append(dict(gridIndex=idx, type="category", data=names, axisLabel=dict(show=(idx == 0), fontSize=10.5)))
        for ak in asks:
            series.append(dict(
                type="bar",
                name=f"Ask {ak} ({ASK_BY_KEY[ak]['regime']})",
                xAxisIndex=idx,
                yAxisIndex=idx,
                color=ask_colors.get(ak, "#64748b"),
                emphasis=dict(focus="series"),
                data=[
                    round(ck["arms"][c]["by_ask"][ak]["eff5_mean"], 2)
                    if ck["arms"][c]["by_ask"][ak]["eff5_mean"] is not None else None
                    for c in reversed(present)
                ],
            ))
    opt = dict(
        title=titles,
        grid=grids,
        legend=dict(top=0),
        tooltip=dict(trigger="axis", axisPointer=dict(type="shadow")),
        xAxis=xaxes,
        yAxis=yaxes,
        series=series,
        animation=False,
    )
    cfg = data["config"]
    for d in fig_dirs:
        EC.write_chart(
            opt,
            Path(d) / "supported_vs_tail_eff5.html",
            title="Supported high-win band vs. extrapolated ridge tail across nested checkpoints (tables=False)",
            subtitle="Comparison of 5-team effective species (eff5) across supported asks (12/24, 0.531) and sparse/empty extrapolated asks (14/24, 16/24) on nested 214k ⊂ 450k ridge checkpoints.",
            note=f"Tables off, repair off, {len(cfg['seeds'])} seeds × {cfg['keep']} legal teams per ask. {_format_floor_note(data)}",
            height=580,
        )


def _chart_validator_delta_and_seeds(data, fig_dirs):
    """Frame 3: Validator-redraw Δ eff5 across decoding orders & decoupled arms on 12/24 (both checkpoints)."""
    ak = "12/24" if "12/24" in data["config"]["asks"] else data["config"]["asks"][0]
    arm_codes = [a["code"] for a in ARMS if any(a["code"] in ck["arms"] for ck in data["checkpoints"].values())]
    names = [ARM_BY_CODE[c]["reader"] for c in reversed(arm_codes)]
    colors = {"fp_ridge_214k": "#2563eb", "fp_ridge_450k": "#ea580c"}
    series = []
    for ck_key in CHECKPOINT_ORDER:
        if ck_key not in data["checkpoints"]:
            continue
        ck = data["checkpoints"][ck_key]
        series.append(dict(
            type="bar",
            name=ck["short"],
            color=colors.get(ck_key, "#64748b"),
            emphasis=dict(focus="series"),
            data=[
                round(ck["arms"][c]["by_ask"][ak]["validator_delta_eff5"], 3)
                if c in ck["arms"] and ck["arms"][c]["by_ask"][ak].get("validator_delta_eff5") is not None else None
                for c in reversed(arm_codes)
            ],
        ))
    opt = dict(
        grid=dict(left=320, right=28, top=56, bottom=48),
        legend=dict(top=0),
        tooltip=dict(trigger="axis", axisPointer=dict(type="shadow"), valueFormatter="js:v => v === null ? '—' : (v >= 0 ? '+' : '') + v.toFixed(2) + ' eff5'"),
        xAxis=dict(type="value", name=f"Validator-redraw Δ eff5 (kept legal − 6-distinct-species drafts) at ask {ak}", nameLocation="middle", nameGap=30),
        yAxis=dict(type="category", data=names, axisLabel=dict(fontSize=10.5)),
        series=series,
        animation=False,
    )
    for d in fig_dirs:
        EC.write_chart(
            opt,
            Path(d) / "validator_redraw_delta.html",
            title=f"Pre-validator vs. post-validator selection bias (Δ eff5 at ask {ak}, tables=False)",
            subtitle="Difference in 5-team effective species between Showdown-accepted non-held-out teams and pre-validator 6-distinct-species drafts across all 18 arms (214k ⊂ 450k nested checkpoints).",
            note="Measured from per-draft records comparing 6-distinct-species drafts against Showdown-accepted non-held-out teams (repair=False). Negative values indicate validator redraw narrows species diversity.",
            height=540,
        )


def write_report(out_dir=OUT_DIR, smoke=False):
    out_dir = Path(out_dir)
    res_path = out_dir / ("results_smoke.json" if smoke else "results.json")
    data = json.loads(res_path.read_text())
    md = format_markdown_report(data)
    md_path = out_dir / ("summary_smoke.md" if smoke else "summary.md")
    md_path.write_text(md)
    fig_dirs = [out_dir / ("figures_smoke" if smoke else "figures")]
    if not smoke:
        fig_dirs.append(ARTIFACTS_DIR)
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        (ARTIFACTS_DIR / "summary.md").write_text(md)
    _chart_supported_band_pareto(data, fig_dirs)
    _chart_supported_vs_tail_bars(data, fig_dirs)
    _chart_validator_delta_and_seeds(data, fig_dirs)
    print(f"REPORT_WRITTEN -> {md_path} (+ {len(fig_dirs)} figure dir(s))", flush=True)
    return md_path


def main():
    ap = argparse.ArgumentParser(description="Issue #551 battle-free 3-seed causal ablation matrix (tables=False, repair=False).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--out-dir", default=str(OUT_DIR))
    p_run.add_argument("--smoke", action="store_true")
    p_run.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--threads", type=int, default=2)
    p_run.add_argument("--checkpoints", nargs="+", choices=CHECKPOINT_ORDER)
    p_run.add_argument("--arms", nargs="+", choices=[a["code"] for a in ARMS])
    p_run.add_argument("--fresh", action="store_true")
    p_rep = sub.add_parser("report")
    p_rep.add_argument("--out-dir", default=str(OUT_DIR))
    p_rep.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.cmd == "run":
        run_ablation(
            out_dir=args.out_dir,
            smoke=args.smoke,
            device=args.device,
            workers=args.workers,
            threads=args.threads,
            selected_ckpts=args.checkpoints,
            selected_arms=args.arms,
            fresh=args.fresh,
        )
        write_report(out_dir=args.out_dir, smoke=args.smoke)
    else:
        write_report(out_dir=args.out_dir, smoke=args.smoke)


if __name__ == "__main__":
    main()
