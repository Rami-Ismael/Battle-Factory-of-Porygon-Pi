"""Unguided (guidance 0) and conditional (guidance 1) comparison for Masked vs Uniform (#278, map #270).

Measures and compares the shared 5e-4 -> 5e-5 recipe (1,000-step warmup, cosine to 10% floor 5e-5,
bfloat16, 80 epochs, no rule tables in training or inference):
  - Masked (`masked_tablefree_gidd_lr_tables_off`, checkpoint
    `stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80.pt`, 84 species-first passes)
  - Uniform (`udlm_loglinear_gidd_lr_k84`, checkpoint
    `stat84_udlm_loglinear_lr5e4_min5e5_es3_cap80.pt`, 84 reverse passes)

Measurements:
  - Clipped-time validation diffusion loss estimate (4 fixed common-random-number draws, seed=12345)
    recomputed on the identical 4,368 filtered validation rows of `lossdata84_shuffled_only.npz`;
  - Unguided baseline (guidance 0, no ask, 3 seeds x 64 teams = 192 teams, 9,408 battles):
    first-try legality, win rate against the 49 distinct top-50 meta teams, diversity, and revisions;
  - Conditional baseline (guidance 1, 23 asks x 3 seeds, 84 passes, reused directly by #279):
    first-try legality, ask-versus-got error on scored asks 1/24..17/24 (18/24..23/24 apart),
    independent-arm error difference with 95% team-cluster bootstrap CI and 0.0019 training-luck bar,
    within-ask and pooled diversity/novelty, and Uniform revision counts.

Pure analysis, bootstrap, Markdown formatting, and ECharts figure helpers load no /tmp/vgc-pilot
or ~/vgc-data modules so CI tests run cleanly on CPU.

Usage (from code/):
    /tmp/vgc-pilot/.venv/bin/python src/udlm_unguided_compare84.py
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ask_line import NEAR_LINE_MSE
from echarts_chart import write_chart
import udlm_pass_count84 as UPC

ISSUE = 278
MASKED_ID = "masked_tablefree_gidd_lr_tables_off"
UNIFORM_ID = "udlm_loglinear_gidd_lr_k84"
MASKED_CKPT = "stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80.pt"
UNIFORM_CKPT = "stat84_udlm_loglinear_lr5e4_min5e5_es3_cap80.pt"
MASKED_DECODER = "species_first_no_tables"
UNIFORM_DECODER = "uniform_nofilter"
MASKED_READER = "Masked"
UNIFORM_READER = "Uniform"
RECIPE_LABEL = "shared 5e-4 → 5e-5 learning-rate recipe"
DEFAULT_PASSES = 84
LEGACY_SEED0 = 7300
UNIFORM_G1_FRESH_SEED0 = 367759800
EXPECTED_VAL_ROWS = 4368
SCORED_ASKS = tuple(range(1, 18))
HIGH_ASKS = tuple(range(18, 24))
ALL_ASKS = tuple(range(1, 24))
SEEDS = (1, 2, 3)
KEEP_PER_CELL = 64
MAX_TRIES = 1280
LEGALITY_FLOOR = 0.05
TRAINING_LUCK_ERROR_BAR = 0.0019
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 27801
VAL_LOSS_REPS = 4
VAL_LOSS_SEED = 12345
TABLE_NAME = "lossdata84_shuffled_only.npz"

RES_DIR = Path.home() / "vgc-data/results"
SUMMARY_PATH = RES_DIR / "udlm_unguided_compare_278.json"
FIG_DIR = HERE.parent / "docs/figures/udlm_unguided_compare"

COLORS = {
    "masked": "#365d93",
    "uniform": "#c2410c",
    "diagonal": "#6f6e69",
    "floor": "#b45309",
}
DARK = {
    "#365d93": "#93c5fd",
    "#c2410c": "#fdba74",
    "#6f6e69": "#a9a8a2",
    "#b45309": "#fbbf24",
}


def _bootstrap_mean_ci(values, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return dict(mean=None, ci_low=None, ci_high=None, n=0)
    mean = float(arr.mean())
    if len(arr) == 1:
        return dict(mean=mean, ci_low=mean, ci_high=mean, n=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(int(draws), len(arr)))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return dict(mean=mean, ci_low=float(lo), ci_high=float(hi), n=len(arr))


def _mse_from_cell_lists(ask_to_ys):
    """Mean squared error between ask k/24 and mean got at ask k across asks with >= 1 scored team."""
    terms = []
    for k, ys in sorted(ask_to_ys.items()):
        if len(ys):
            terms.append((float(np.mean(ys)) - k / 24.0) ** 2)
    return float(np.mean(terms)) if terms else None


def _bootstrap_mse_draws(ask_arrays, draws, rng):
    """Resample teams within each ask independently and return the bootstrap MSE distribution."""
    boot = np.zeros(int(draws), dtype=np.float64)
    for k, arr in ask_arrays:
        idx = rng.integers(0, len(arr), size=(int(draws), len(arr)))
        boot += (arr[idx].mean(axis=1) - k / 24.0) ** 2
    return boot / len(ask_arrays)


def _bootstrap_ask_mse(ask_to_ys, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Team-cluster bootstrap across asks: resample teams within each ask independently."""
    valid = [(k, np.asarray(ys, dtype=np.float64)) for k, ys in sorted(ask_to_ys.items()) if len(ys)]
    if not valid:
        return dict(pooled=None, ci_low=None, ci_high=None)
    pooled = float(np.mean([(arr.mean() - k / 24.0) ** 2 for k, arr in valid]))
    boot = _bootstrap_mse_draws(valid, draws, np.random.default_rng(seed))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(pooled=pooled, ci_low=float(lo), ci_high=float(hi))


def _require_field(grid, key, expected):
    if expected is not None and grid.get(key) != expected:
        raise ValueError(f"{grid.get('model')}: expected {key}={expected!r}, got {grid.get(key)!r}")


def _validate_grid_metadata(
    grid,
    *,
    expect_unguided,
    expected_guidance=None,
    expected_passes=None,
    expected_checkpoint=None,
    expected_decoder=None,
    reject_legacy_seed=True,
):
    """Guard against loading a mismatched guidance, unguided, pass-count, checkpoint, decoder, or legacy-seed file."""
    if bool(grid.get("unguided", False)) != bool(expect_unguided):
        raise ValueError(f"{grid.get('model')}: expected unguided={expect_unguided}, got {grid.get('unguided')!r}")
    if expected_guidance is not None and not math.isclose(
        float(grid.get("guidance", 2.0)), float(expected_guidance), rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError(f"{grid.get('model')}: expected guidance={expected_guidance}, got {grid.get('guidance')!r}")
    if expected_passes is not None and (grid.get("passes") is None or int(grid["passes"]) != int(expected_passes)):
        raise ValueError(f"{grid.get('model')}: expected passes={expected_passes}, got {grid.get('passes')!r}")
    _require_field(grid, "checkpoint", expected_checkpoint)
    _require_field(grid, "decoder", expected_decoder)
    if reject_legacy_seed and grid.get("seed0") is not None and int(grid["seed0"]) == LEGACY_SEED0:
        raise ValueError(
            f"{grid.get('model')}: refuses legacy seed base {LEGACY_SEED0} (prohibited by pre-registration; see #353)"
        )


def _default_parser():
    """Parse Showdown pastes with blank_ends_slot=True while preserving EVs (Stat Points), matching #277."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from corpus import parse_team_text

    return lambda paste: parse_team_text(paste, blank_ends_slot=True)


def summarize_unguided_grid(
    grid,
    *,
    parse_paste=None,
    reference=None,
    train_lineups=None,
    bootstrap_draws=BOOTSTRAP_DRAWS,
    expected_passes=None,
    expected_checkpoint=None,
    expected_decoder=None,
    reject_legacy_seed=True,
):
    """Summarize an AG84_UNGUIDED=1 grid (guidance 0, no ask, 3 seeds x 64 teams)."""
    _validate_grid_metadata(
        grid,
        expect_unguided=True,
        expected_passes=expected_passes,
        expected_checkpoint=expected_checkpoint,
        expected_decoder=expected_decoder,
        reject_legacy_seed=reject_legacy_seed,
    )
    parse_paste = parse_paste or _default_parser()
    by_seed = UPC._scored_cells_by_seed(grid, (0,), SEEDS)
    seed_legality, seed_wins, seed_div_list, seed_revs = [], [], [], []
    all_ys, reasons = [], Counter()
    total_tried = total_rejected = total_teams = total_battles = complete = 0

    for seed in SEEDS:
        cell = by_seed[seed].get(0)
        if cell is None:
            continue
        tried = int(cell.get("tried", 0))
        rejected = int(cell.get("rejected", 0))
        pastes = cell.get("pastes", [])
        ys = [float(v) for v in cell.get("y", []) if v is not None]
        total_tried += tried
        total_rejected += rejected
        total_teams += len(pastes)
        total_battles += int(cell.get("battles", 49 * len(ys)))
        if len(pastes) >= int(grid.get("keep", KEEP_PER_CELL)):
            complete += 1
        reasons.update(dict(cell.get("reasons", [])))
        seed_legality.append((tried - rejected) / max(tried, 1))
        if ys:
            seed_wins.append(float(np.mean(ys)))
            all_ys.extend(ys)
        seed_div_list.append(UPC._seed_diversity_metrics([cell], parse_paste, reference, train_lineups))
        seed_revs.append(UPC._aggregate_revisions_for_cells([cell], "all_tries"))

    win_boot = _bootstrap_mean_ci(all_ys, draws=bootstrap_draws, seed=BOOTSTRAP_SEED + 1)
    win_boot["by_seed"] = seed_wins
    revs = (
        UPC._summarize_revisions_by_seed(seed_revs)
        if seed_revs and all(r is not None for r in seed_revs)
        else None
    )
    div_summary = dict(
        pooled_diversity=UPC._summarize_nested_diversity([d["pooled_diversity"] for d in seed_div_list]),
        species_replacement_distance=UPC._seed_stats([d["pooled_srd"] for d in seed_div_list if math.isfinite(d["pooled_srd"])]),
        subset_effective_species=UPC._seed_stats(
            [d["subset_effective_species"] for d in seed_div_list if math.isfinite(d["subset_effective_species"])]
        ),
    )
    return dict(
        model=grid.get("model"),
        checkpoint=grid.get("checkpoint"),
        decoder=grid.get("decoder"),
        seed0=int(grid["seed0"]) if grid.get("seed0") is not None else None,
        passes=int(grid["passes"]) if grid.get("passes") is not None else DEFAULT_PASSES,
        cells_complete=complete,
        cells_expected=len(SEEDS),
        teams=total_teams,
        tries=total_tried,
        rejected=total_rejected,
        battles=total_battles,
        legality_pooled=(total_tried - total_rejected) / max(total_tried, 1),
        legality=UPC._seed_stats(seed_legality),
        win=win_boot,
        top_rejections=reasons.most_common(8),
        diversity=div_summary,
        revisions_all_tries=revs,
    )


def _per_ask_rows(by_seed_all, bootstrap_draws):
    rows = []
    for k in ALL_ASKS:
        cells_k = [by_seed_all[s][k] for s in SEEDS if k in by_seed_all[s]]
        ys_k = [float(v) for c in cells_k for v in c.get("y", []) if v is not None]
        tried_k = sum(int(c.get("tried", 0)) for c in cells_k)
        rej_k = sum(int(c.get("rejected", 0)) for c in cells_k)
        teams_k = sum(len(c.get("pastes", [])) for c in cells_k)
        win_ci = _bootstrap_mean_ci(ys_k, draws=min(bootstrap_draws, 1000), seed=BOOTSTRAP_SEED + 100 + k)
        rows.append(
            dict(
                numerator=k,
                ask=k / 24.0,
                scored=k in SCORED_ASKS,
                teams=teams_k,
                tried=tried_k,
                legal=(tried_k - rej_k) / max(tried_k, 1),
                win=win_ci["mean"],
                ci_low=win_ci["ci_low"],
                ci_high=win_ci["ci_high"],
            )
        )
    return rows


def summarize_conditional_grid(
    grid,
    *,
    parse_paste=None,
    reference=None,
    train_lineups=None,
    bootstrap_draws=BOOTSTRAP_DRAWS,
    expected_guidance=1.0,
    expected_passes=None,
    expected_checkpoint=None,
    expected_decoder=None,
    reject_legacy_seed=True,
):
    """Summarize a conditional guidance-1 grid (asks 1/24..23/24, 3 seeds; scored on 1/24..17/24)."""
    _validate_grid_metadata(
        grid,
        expect_unguided=False,
        expected_guidance=expected_guidance,
        expected_passes=expected_passes,
        expected_checkpoint=expected_checkpoint,
        expected_decoder=expected_decoder,
        reject_legacy_seed=reject_legacy_seed,
    )
    parse_paste = parse_paste or _default_parser()
    by_seed_all = UPC._scored_cells_by_seed(grid, ALL_ASKS, SEEDS)
    keep_target = int(grid.get("keep", KEEP_PER_CELL))

    seed_legality_scored, seed_err_scored, seed_err_high = [], [], []
    seed_div_scored, seed_revs_scored = [], []
    pooled_ys_scored = {k: [] for k in SCORED_ASKS}
    pooled_ys_high = {k: [] for k in HIGH_ASKS}
    reasons_scored, reasons_all = Counter(), Counter()
    complete_scored = complete_all = complete_scored_cap1280 = 0
    max_tried_scored = 0
    tries_scored = rej_scored = teams_scored = battles_scored = 0
    tries_all = rej_all = teams_all = battles_all = 0

    for seed in SEEDS:
        s_tried = s_rej = 0
        s_scored_ys, s_high_ys, s_cells = {}, {}, []
        for k in ALL_ASKS:
            cell = by_seed_all[seed].get(k)
            if cell is None:
                continue
            tried = int(cell.get("tried", 0))
            rej = int(cell.get("rejected", 0))
            pastes = cell.get("pastes", [])
            ys = [float(v) for v in cell.get("y", []) if v is not None]
            battles = int(cell.get("battles", 49 * len(ys)))
            tries_all += tried
            rej_all += rej
            teams_all += len(pastes)
            battles_all += battles
            reasons_all.update(dict(cell.get("reasons", [])))
            if len(pastes) >= keep_target:
                complete_all += 1
            if k in SCORED_ASKS:
                tries_scored += tried
                rej_scored += rej
                teams_scored += len(pastes)
                battles_scored += battles
                max_tried_scored = max(max_tried_scored, tried)
                s_tried += tried
                s_rej += rej
                reasons_scored.update(dict(cell.get("reasons", [])))
                if len(pastes) >= keep_target:
                    complete_scored += 1
                    if tried <= MAX_TRIES:
                        complete_scored_cap1280 += 1
                s_cells.append(cell)
                if ys:
                    s_scored_ys[k] = ys
                    pooled_ys_scored[k].extend(ys)
            else:
                if ys:
                    s_high_ys[k] = ys
                    pooled_ys_high[k].extend(ys)
        seed_legality_scored.append((s_tried - s_rej) / max(s_tried, 1))
        seed_err_scored.append(_mse_from_cell_lists(s_scored_ys))
        seed_err_high.append(_mse_from_cell_lists(s_high_ys))
        seed_div_scored.append(UPC._seed_diversity_metrics(s_cells, parse_paste, reference, train_lineups))
        seed_revs_scored.append(UPC._aggregate_revisions_for_cells(s_cells, "all_tries"))

    per_ask = _per_ask_rows(by_seed_all, bootstrap_draws)

    err_scored = _bootstrap_ask_mse(pooled_ys_scored, draws=bootstrap_draws, seed=BOOTSTRAP_SEED + 2)
    err_scored["by_seed"] = seed_err_scored
    err_scored["seed_mean"] = (
        float(np.mean([v for v in seed_err_scored if v is not None]))
        if any(v is not None for v in seed_err_scored)
        else None
    )
    err_scored["near_line"] = None if err_scored["pooled"] is None else bool(err_scored["pooled"] < NEAR_LINE_MSE)

    err_high = _bootstrap_ask_mse(pooled_ys_high, draws=bootstrap_draws, seed=BOOTSTRAP_SEED + 3)
    err_high["by_seed"] = seed_err_high

    top_ys = [v for k in (15, 16, 17) for v in pooled_ys_scored[k]]
    scored_all_ys = [v for k in SCORED_ASKS for v in pooled_ys_scored[k]]
    high_all_ys = [v for k in HIGH_ASKS for v in pooled_ys_high[k]]

    revs = (
        UPC._summarize_revisions_by_seed(seed_revs_scored)
        if seed_revs_scored and all(r is not None for r in seed_revs_scored)
        else None
    )
    div_summary = dict(
        within_ask=UPC._summarize_nested_diversity([d["within_ask_diversity"] for d in seed_div_scored]),
        pooled=UPC._summarize_nested_diversity([d["pooled_diversity"] for d in seed_div_scored]),
        within_ask_srd=UPC._seed_stats([d["within_ask_srd"] for d in seed_div_scored if math.isfinite(d["within_ask_srd"])]),
        pooled_srd=UPC._seed_stats([d["pooled_srd"] for d in seed_div_scored if math.isfinite(d["pooled_srd"])]),
        subset_effective_species=UPC._seed_stats(
            [d["subset_effective_species"] for d in seed_div_scored if math.isfinite(d["subset_effective_species"])]
        ),
    )
    return dict(
        model=grid.get("model"),
        checkpoint=grid.get("checkpoint"),
        decoder=grid.get("decoder"),
        seed0=int(grid["seed0"]) if grid.get("seed0") is not None else None,
        guidance=float(grid.get("guidance", 1.0)),
        passes=int(grid["passes"]) if grid.get("passes") is not None else DEFAULT_PASSES,
        max_tries=int(grid.get("max_tries", MAX_TRIES)),
        max_tried_scored=max_tried_scored,
        cells_complete_scored=complete_scored,
        cells_complete_scored_cap1280=complete_scored_cap1280,
        cells_expected_scored=len(SCORED_ASKS) * len(SEEDS),
        cells_complete_all=complete_all,
        cells_expected_all=len(ALL_ASKS) * len(SEEDS),
        teams_scored=teams_scored,
        tries_scored=tries_scored,
        battles_scored=battles_scored,
        teams_all=teams_all,
        tries_all=tries_all,
        battles_all=battles_all,
        legality_scored_pooled=(tries_scored - rej_scored) / max(tries_scored, 1),
        legality_all_pooled=(tries_all - rej_all) / max(tries_all, 1),
        legality_scored=UPC._seed_stats(seed_legality_scored),
        error_scored=err_scored,
        error_asks_18_to_23=err_high,
        win_scored=_bootstrap_mean_ci(scored_all_ys, draws=bootstrap_draws, seed=BOOTSTRAP_SEED + 4),
        win_top_asks=_bootstrap_mean_ci(top_ys, draws=bootstrap_draws, seed=BOOTSTRAP_SEED + 5),
        win_high_asks=_bootstrap_mean_ci(high_all_ys, draws=bootstrap_draws, seed=BOOTSTRAP_SEED + 6),
        per_ask=per_ask,
        top_rejections_scored=reasons_scored.most_common(8),
        top_rejections_all=reasons_all.most_common(8),
        diversity_scored=div_summary,
        revisions_all_tries_scored=revs,
    )


def compare_g1_error(uniform_grid, masked_grid, *, bootstrap_draws=BOOTSTRAP_DRAWS):
    """Independent-arm Uniform minus Masked ask-versus-got error on scored asks 1/24..17/24 (95% team bootstrap CI)."""
    u_by_seed = UPC._scored_cells_by_seed(uniform_grid, SCORED_ASKS, SEEDS)
    m_by_seed = UPC._scored_cells_by_seed(masked_grid, SCORED_ASKS, SEEDS)
    u_pooled = {k: [] for k in SCORED_ASKS}
    m_pooled = {k: [] for k in SCORED_ASKS}
    seed_diffs = []
    for seed in SEEDS:
        u_s, m_s = {}, {}
        for k in SCORED_ASKS:
            uc = u_by_seed[seed].get(k)
            mc = m_by_seed[seed].get(k)
            if uc and uc.get("y"):
                u_s[k] = [float(v) for v in uc["y"] if v is not None]
                u_pooled[k].extend(u_s[k])
            if mc and mc.get("y"):
                m_s[k] = [float(v) for v in mc["y"] if v is not None]
                m_pooled[k].extend(m_s[k])
        eu, em = _mse_from_cell_lists(u_s), _mse_from_cell_lists(m_s)
        seed_diffs.append(None if eu is None or em is None else eu - em)

    shared_asks = [k for k in SCORED_ASKS if u_pooled[k] and m_pooled[k]]
    if not shared_asks:
        return dict(
            diff_pooled=None,
            ci_low=None,
            ci_high=None,
            by_seed=seed_diffs,
            all_seeds_agree=False,
            bootstrap_mode="independent_arms",
            within_training_luck=None,
        )

    u_mse = _mse_from_cell_lists({k: u_pooled[k] for k in shared_asks})
    m_mse = _mse_from_cell_lists({k: m_pooled[k] for k in shared_asks})
    diff_pooled = u_mse - m_mse

    rng = np.random.default_rng(BOOTSTRAP_SEED + 10)
    boot_u = _bootstrap_mse_draws([(k, np.asarray(u_pooled[k], dtype=np.float64)) for k in shared_asks], bootstrap_draws, rng)
    boot_m = _bootstrap_mse_draws([(k, np.asarray(m_pooled[k], dtype=np.float64)) for k in shared_asks], bootstrap_draws, rng)
    lo, hi = np.percentile(boot_u - boot_m, [2.5, 97.5])
    finite_sd = [d for d in seed_diffs if d is not None]
    agree = len(finite_sd) == len(SEEDS) and (all(d > 0 for d in finite_sd) or all(d < 0 for d in finite_sd))
    return dict(
        shared_scored_asks=len(shared_asks),
        uniform_mse=u_mse,
        masked_mse=m_mse,
        diff_pooled=float(diff_pooled),
        ci_low=float(lo),
        ci_high=float(hi),
        by_seed=seed_diffs,
        all_seeds_agree=bool(agree),
        bootstrap_mode="independent_arms",
        training_luck_bar=TRAINING_LUCK_ERROR_BAR,
        within_training_luck=bool(abs(diff_pooled) <= TRAINING_LUCK_ERROR_BAR),
    )


def _shared_crn_draws(num_rows, *, reps=VAL_LOSS_REPS, seed=VAL_LOSS_SEED, nslot=6, cols=84):
    """Build stratified common-random-number draws shared identically across Masked and Uniform on all reps."""
    import torch

    generator = torch.Generator().manual_seed(int(seed))
    draws = []
    for rep in range(int(reps)):
        slot_perm = torch.rand(num_rows, nslot, generator=generator).argsort(1)
        raw_t = (rep + torch.rand(num_rows, generator=generator)) / int(reps)
        corrupt_u = torch.rand(num_rows, cols, generator=generator)
        draws.append((slot_perm, raw_t, corrupt_u))
    return draws


def _corrupt_uniform_with_draws(clean_tokens, time_values, corrupt_u, vocab_sizes, *, replace_seed):
    """Corrupt Uniform tokens using pre-drawn shared corruption indicators and an isolated replacement RNG."""
    import torch
    from uniform_math84 import FIELD_COLS

    batch_size = clean_tokens.shape[0]
    time_col = time_values.view(batch_size, 1)
    replace_gen = torch.Generator().manual_seed(int(replace_seed))
    noisy_tokens = clean_tokens.clone()
    for field_key, cols in FIELD_COLS.items():
        width = len(cols)
        vocab_size = vocab_sizes[field_key]
        random_tokens = torch.randint(0, vocab_size, (batch_size, width), generator=replace_gen)
        corrupt_mask = corrupt_u[:, cols] < time_col
        noisy_tokens[:, cols] = torch.where(corrupt_mask, random_tokens.to(clean_tokens.device), clean_tokens[:, cols])
    return noisy_tokens


def recompute_val_losses(*, reps=VAL_LOSS_REPS, seed=VAL_LOSS_SEED, batch=512):
    """Recompute clipped-time validation diffusion loss on the identical 4,368 filtered rows with true 4-draw CRN."""
    sys.path.insert(0, "/tmp/vgc-pilot/src")
    sys.path.insert(0, str(HERE))
    import torch

    import asked_vs_got as X
    import diffusion84 as M
    import lossdown as L
    import uniform_diffusion84 as UM
    from uniform_math84 import TRAINING_EPS, table_to_uniform

    table_path = X.RES / TABLE_NAME
    table_sha = hashlib.sha256(table_path.read_bytes()).hexdigest()
    data = np.load(table_path)
    val_mask = data["all_val"] & (~np.isnan(data["all_W"]))
    val_x = data["all_X"][val_mask].astype(np.int64)
    val_w = data["all_W"][val_mask].astype(np.float32)
    if len(val_x) != EXPECTED_VAL_ROWS:
        raise ValueError(f"{TABLE_NAME}: expected {EXPECTED_VAL_ROWS} filtered validation rows, got {len(val_x)}")

    xs = torch.as_tensor(val_x, dtype=torch.int64)
    ws = torch.as_tensor(val_w, dtype=torch.float32)
    draws = _shared_crn_draws(len(xs), reps=reps, seed=seed, nslot=M.NSLOT, cols=M.COLS)

    m_ckpt = L.CK / MASKED_CKPT
    m_model = M.Model84.load(m_ckpt)
    m_sched = M.sched84(M.trained_sched(m_model.info)).to(M.DEV)
    m_sched_cpu = m_sched.cpu()
    m_tot = 0.0
    with torch.no_grad():
        for slot_perm, raw_t, corrupt_u in draws:
            tt = raw_t.clamp(min=1e-3)
            for start in range(0, len(xs), batch):
                sl = slice(start, start + batch)
                mask = (corrupt_u[sl] < tt[sl].view(-1, 1) ** m_sched_cpu.view(1, -1)).to(M.DEV)
                xb = M.shuffle_slots(xs[sl], slot_perm[sl]).to(M.DEV)
                m_tot += float(
                    M.elbo_terms(
                        m_model.net, m_model.tables, xb, mask, tt[sl].to(M.DEV), ws[sl].to(M.DEV), m_sched, table_loss=False
                    ).sum()
                )
    m_loss = m_tot / (len(xs) * reps)
    m_stored = (m_model.info or {}).get("best_val_loss")

    u_ckpt = L.CK / UNIFORM_CKPT
    u_model = UM.UniformModel84.load(u_ckpt)
    clean_all = table_to_uniform(xs)
    u_tot = 0.0
    with torch.no_grad():
        for rep, (slot_perm, raw_t, corrupt_u) in enumerate(draws):
            tt = raw_t.clamp(min=TRAINING_EPS, max=1.0 - TRAINING_EPS)
            shuffled_all = M.shuffle_slots(clean_all, slot_perm)
            noisy_all = _corrupt_uniform_with_draws(
                shuffled_all, tt, corrupt_u, u_model.vocab_sizes, replace_seed=int(seed) + 1000 + rep
            )
            for start in range(0, len(xs), batch):
                sl = slice(start, start + batch)
                u_tot += float(
                    UM.elbo_terms(
                        u_model.net,
                        shuffled_all[sl].to(UM.DEV),
                        noisy_all[sl].to(UM.DEV),
                        tt[sl].to(UM.DEV),
                        ws[sl].to(UM.DEV),
                        u_model.vocab_sizes,
                    ).sum()
                )
    u_loss = u_tot / (len(xs) * reps)
    u_stored = (u_model.info or {}).get("best_val_loss")

    return dict(
        val_rows=len(val_x),
        reps=int(reps),
        seed=int(seed),
        crn_shared_across_all_draws=True,
        table=TABLE_NAME,
        table_sha256=table_sha,
        masked=dict(
            checkpoint=m_ckpt.name,
            val_loss=m_loss,
            stored_best_val_loss=float(m_stored) if m_stored is not None else None,
            t_range="[1e-3, 1]",
            note="Continuous-time absorbing masked loss estimate (linear schedule) without legality tables in the loss; shares exact slot permutations, raw times, and corruption indicators across all 4 draws; covers the continuous-time model, not the discrete sampler.",
        ),
        uniform=dict(
            checkpoint=u_ckpt.name,
            val_loss=u_loss,
            stored_best_val_loss=float(u_stored) if u_stored is not None else None,
            t_range="[1e-3, 1 - 1e-3]",
            note="Continuous-time uniform discrete diffusion loss estimate (Eq. 19, alpha(t) = 1 - t) without legality tables; shares exact slot permutations, raw times, and corruption indicators across all 4 draws (replacement tokens drawn from an isolated per-draw generator); covers the continuous-time model, not the discrete sampler.",
        ),
    )


def assemble_report(
    *,
    val_loss,
    masked_g0,
    uniform_g0,
    masked_g1,
    uniform_g1,
    error_comparison,
    passes=DEFAULT_PASSES,
    labelled_train_rows=None,
    win_rate_definition=None,
):
    """Assemble the complete #278 comparison report dictionary."""
    return dict(
        issue=ISSUE,
        passes=int(passes),
        labelled_train_rows=int(labelled_train_rows) if labelled_train_rows is not None else None,
        win_rate_definition=win_rate_definition,
        arms=dict(
            masked=dict(id=MASKED_ID, reader=MASKED_READER),
            uniform=dict(id=UNIFORM_ID, reader=UNIFORM_READER),
        ),
        val_loss=val_loss,
        unguided=dict(masked=masked_g0, uniform=uniform_g0),
        guidance_1=dict(masked=masked_g1, uniform=uniform_g1),
        error_comparison_g1=error_comparison,
    )


def _bar_series(name, color, axis_index, data, *, bar_max_width, pct=False, decimals=None):
    if pct:
        fmt = "{c}%"
    elif decimals is not None:
        fmt = f"js:p => p.value == null ? '' : Number(p.value).toFixed({int(decimals)})"
    else:
        fmt = "{c}"
    return dict(
        type="bar",
        name=name,
        xAxisIndex=axis_index,
        yAxisIndex=axis_index,
        barMaxWidth=bar_max_width,
        itemStyle=dict(color=color),
        emphasis=dict(focus="series"),
        label=dict(show=True, position="top", formatter=fmt, fontSize=11),
        data=data,
    )


def _loss_legality_verb(u_val_loss, m_val_loss, u_leg_g1, m_leg_g1):
    if u_val_loss > m_val_loss and u_leg_g1 < m_leg_g1:
        return "trails"
    if u_val_loss < m_val_loss and u_leg_g1 > m_leg_g1:
        return "leads"
    return "splits with"


def build_overview_figure(report):
    """Figure 1: Side-by-side comparison of validation diffusion loss, first-try legality, and guidance-1 error."""
    val_loss = report["val_loss"]
    masked_g0, uniform_g0 = report["unguided"]["masked"], report["unguided"]["uniform"]
    masked_g1, uniform_g1 = report["guidance_1"]["masked"], report["guidance_1"]["uniform"]
    err_cmp = report["error_comparison_g1"]
    passes = report["passes"]

    m_vl, u_vl = round(val_loss["masked"]["val_loss"], 4), round(val_loss["uniform"]["val_loss"], 4)
    m_leg = [round(100.0 * masked_g0["legality_pooled"], 1), round(100.0 * masked_g1["legality_scored_pooled"], 1)]
    u_leg = [round(100.0 * uniform_g0["legality_pooled"], 1), round(100.0 * uniform_g1["legality_scored_pooled"], 1)]
    m_err = round(masked_g1["error_scored"]["pooled"], 4) if masked_g1["error_scored"]["pooled"] is not None else None
    u_err = round(uniform_g1["error_scored"]["pooled"], 4) if uniform_g1["error_scored"]["pooled"] is not None else None
    verb = _loss_legality_verb(u_vl, m_vl, u_leg[1], m_leg[1])

    err_vals = [v for v in (m_err, u_err) if v is not None]
    err_ymax = math.ceil(max(err_vals, default=0.008) * 1300.0) / 1000.0
    option = dict(
        animation=False,
        title=[
            dict(text="Validation diffusion loss\n(nats/field)", left="17%", top=30, textAlign="center", textStyle=dict(fontSize=12, fontWeight="bold", lineHeight=16)),
            dict(text="First-try legality\n(%)", left="50%", top=30, textAlign="center", textStyle=dict(fontSize=12, fontWeight="bold", lineHeight=16)),
            dict(text="Ask-versus-got error\n(guidance 1)", left="83%", top=30, textAlign="center", textStyle=dict(fontSize=12, fontWeight="bold", lineHeight=16)),
        ],
        legend=dict(top=0, itemWidth=16, textStyle=dict(fontSize=11.5)),
        tooltip=dict(trigger="axis", axisPointer=dict(type="shadow")),
        grid=[
            dict(left="6%", width="22%", top=76, bottom=48),
            dict(left="37%", width="26%", top=76, bottom=48),
            dict(left="72%", width="23%", top=76, bottom=48),
        ],
        xAxis=[
            dict(type="category", gridIndex=0, data=[f"Validation loss\n({val_loss['val_rows']:,} rows)"], axisLabel=dict(interval=0, fontSize=11)),
            dict(type="category", gridIndex=1, data=["Unguided\n(guidance 0)", "Conditional\n(guidance 1,\nasks 1/24–17/24)"], axisLabel=dict(interval=0, fontSize=11)),
            dict(type="category", gridIndex=2, data=["Scored asks\n(1/24–17/24)"], axisLabel=dict(interval=0, fontSize=11)),
        ],
        yAxis=[
            dict(type="value", gridIndex=0, min=0, max=1.8, interval=0.3, name="Nats / field", nameLocation="middle", nameGap=34),
            dict(
                type="value",
                gridIndex=1,
                min=0,
                max=120,
                interval=20,
                name="Showdown legal (%)",
                nameLocation="middle",
                nameGap=36,
                axisLabel=dict(formatter="js:v => v <= 100 ? v + '%' : ''"),
            ),
            dict(
                type="value",
                gridIndex=2,
                min=0,
                max=err_ymax,
                name="Mean squared error (lower is better)",
                nameLocation="middle",
                nameGap=44,
                axisLabel=dict(formatter="js:v => Number(v).toFixed(3)"),
            ),
        ],
        series=[
            _bar_series(MASKED_READER, COLORS["masked"], 0, [m_vl], bar_max_width=42),
            _bar_series(UNIFORM_READER, COLORS["uniform"], 0, [u_vl], bar_max_width=42),
            _bar_series(MASKED_READER, COLORS["masked"], 1, m_leg, bar_max_width=36, pct=True),
            _bar_series(UNIFORM_READER, COLORS["uniform"], 1, u_leg, bar_max_width=36, pct=True),
            _bar_series(MASKED_READER, COLORS["masked"], 2, [m_err], bar_max_width=42, decimals=4),
            _bar_series(UNIFORM_READER, COLORS["uniform"], 2, [u_err], bar_max_width=42, decimals=4),
        ],
    )
    diff_txt = f"{err_cmp['diff_pooled']:+.4f}" if err_cmp["diff_pooled"] is not None else "n/a"
    title = (
        f"Shared 5e-4 → 5e-5 recipe at guidance 1: {UNIFORM_READER} {verb} {MASKED_READER} on validation loss "
        f"({u_vl:.4f} vs {m_vl:.4f}) and legality ({u_leg[1]:.1f}% vs {m_leg[1]:.1f}%), error gap {diff_txt}"
    )
    subtitle = (
        f"Both arms trained with peak learning rate 5e-4 (cosine to 5e-5 floor, 1,000-step warmup, 80 epochs) on the filtered shuffled-only table "
        f"without rule tables in training or inference ({val_loss['val_rows']:,} validation rows, {val_loss['reps']} common-random-number draws, seed {val_loss['seed']}). "
        f"{UNIFORM_READER} runs {passes} unconstrained reverse passes; {MASKED_READER} runs 84 unconstrained species-first passes."
    )
    note = (
        f"Each validation diffusion loss is a clipped-time continuous-time estimate for its own model without legality tables (not the discrete {passes}-pass sampler). "
        "Showdown checks complete teams after sampling in both arms. "
        "Ask-versus-got error is mean squared error between requested ask k/24 and mean got win rate over asks 1/24 to 17/24 (3 sampling seeds, 49 top-50 meta opponents, shuffled slots)."
    )
    return option, title, subtitle, note


def build_ask_curve_figure(report):
    """Figure 2: Per-ask got win rate vs requested ask (left) and per-ask first-try legality (right) at guidance 1."""
    masked_g1, uniform_g1 = report["guidance_1"]["masked"], report["guidance_1"]["uniform"]
    masked_g0, uniform_g0 = report["unguided"]["masked"], report["unguided"]["uniform"]

    ask_labels = [f"{k}/24" for k in ALL_ASKS]
    m_wins = [round(r["win"], 4) if r["win"] is not None else None for r in masked_g1["per_ask"]]
    u_wins = [round(r["win"], 4) if r["win"] is not None else None for r in uniform_g1["per_ask"]]
    diag = [round(k / 24.0, 4) for k in ALL_ASKS]
    m_leg = [round(100.0 * r["legal"], 1) for r in masked_g1["per_ask"]]
    u_leg = [round(100.0 * r["legal"], 1) for r in uniform_g1["per_ask"]]

    option = dict(
        animation=False,
        title=[
            dict(text="Mean got win rate vs requested ask (guidance 1)", left="27%", top=36, textAlign="center", textStyle=dict(fontSize=12.5, fontWeight="bold")),
            dict(text="First-try Showdown legality by ask (guidance 1)", left="76%", top=36, textAlign="center", textStyle=dict(fontSize=12.5, fontWeight="bold")),
        ],
        legend=dict(top=0, itemWidth=16, textStyle=dict(fontSize=11)),
        tooltip=dict(trigger="axis"),
        dataZoom=[
            dict(type="inside", xAxisIndex=[0, 1]),
            dict(type="slider", xAxisIndex=[0, 1], left="18%", right="18%", height=18, bottom=8),
        ],
        grid=[
            dict(left="7%", width="41%", top=76, bottom=84),
            dict(left="56%", width="40%", top=76, bottom=84),
        ],
        xAxis=[
            dict(type="category", gridIndex=0, data=ask_labels, name="Requested win rate (ask)", nameLocation="middle", nameGap=34, axisLabel=dict(interval=3, fontSize=10.5)),
            dict(type="category", gridIndex=1, data=ask_labels, name="Requested win rate (ask)", nameLocation="middle", nameGap=34, axisLabel=dict(interval=3, fontSize=10.5)),
        ],
        yAxis=[
            dict(type="value", gridIndex=0, min=0.0, max=1.0, name="Mean got win rate", nameLocation="middle", nameGap=40),
            dict(type="value", gridIndex=1, min=0.0, max=100.0, interval=20, name="First-try legality (%)", nameLocation="middle", nameGap=40, axisLabel=dict(formatter="{value}%")),
        ],
        series=[
            dict(
                type="line",
                name="Ideal line (got = ask)",
                xAxisIndex=0,
                yAxisIndex=0,
                color=COLORS["diagonal"],
                symbol="none",
                lineStyle=dict(width=1.4, type="dashed"),
                emphasis=dict(focus="series"),
                data=diag,
            ),
            dict(
                type="line",
                name=MASKED_READER,
                xAxisIndex=0,
                yAxisIndex=0,
                color=COLORS["masked"],
                symbol="circle",
                symbolSize=6,
                lineStyle=dict(width=2.4),
                emphasis=dict(focus="series"),
                data=m_wins,
                markLine=dict(
                    silent=True,
                    symbol="none",
                    lineStyle=dict(type="dotted", color="#6f6e69"),
                    data=[
                        dict(xAxis="17/24", label=dict(formatter="scored ≤ 17/24", position="insideEndTop", fontSize=10)),
                    ],
                ),
            ),
            dict(
                type="line",
                name=UNIFORM_READER,
                xAxisIndex=0,
                yAxisIndex=0,
                color=COLORS["uniform"],
                symbol="diamond",
                symbolSize=7,
                lineStyle=dict(width=2.4),
                emphasis=dict(focus="series"),
                data=u_wins,
            ),
            dict(
                type="line",
                name=MASKED_READER,
                xAxisIndex=1,
                yAxisIndex=1,
                color=COLORS["masked"],
                symbol="circle",
                symbolSize=5,
                lineStyle=dict(width=2.2),
                emphasis=dict(focus="series"),
                data=m_leg,
            ),
            dict(
                type="line",
                name=UNIFORM_READER,
                xAxisIndex=1,
                yAxisIndex=1,
                color=COLORS["uniform"],
                symbol="diamond",
                symbolSize=6,
                lineStyle=dict(width=2.4),
                emphasis=dict(focus="series"),
                data=u_leg,
                markLine=dict(
                    silent=True,
                    symbol="none",
                    data=[
                        dict(yAxis=5.0, lineStyle=dict(type="dashed", color=COLORS["floor"]), label=dict(formatter="5% floor", position="insideEndTop", fontSize=10)),
                        dict(xAxis="17/24", lineStyle=dict(type="dotted", color="#6f6e69"), label=dict(formatter="scored ≤ 17/24", position="insideEndTop", fontSize=10)),
                    ],
                ),
            ),
        ],
    )
    m_g0_w = masked_g0["win"]["mean"]
    u_g0_w = uniform_g0["win"]["mean"]
    u_low = [r for r in uniform_g1["per_ask"] if r["scored"] and r["legal"] < LEGALITY_FLOOR]
    m_low = [r for r in masked_g1["per_ask"] if r["scored"] and r["legal"] < LEGALITY_FLOOR]
    if not u_low and not m_low:
        floor_sentence = "Both arms stay above the 5% completion floor (1,280-try usability cap per cell) across scored asks"
    else:
        floor_sentence = (
            f"5% completion floor (1,280-try usability cap per cell): {UNIFORM_READER} {_low_legality_asks_text(uniform_g1['per_ask'])}; "
            f"{MASKED_READER} {_low_legality_asks_text(masked_g1['per_ask'])}"
        )
    title = (
        f"Guidance-1 calibration and legality by ask (1/24 to 23/24): ask-versus-got error "
        f"{_fmt_num(uniform_g1['error_scored']['pooled'], 4)} ({UNIFORM_READER}) vs {_fmt_num(masked_g1['error_scored']['pooled'], 4)} ({MASKED_READER})"
    )
    subtitle = (
        f"Left: mean win rate against 49 top-50 meta teams (unguided guidance-0 baselines: {MASKED_READER} {_fmt_num(m_g0_w, 3)}, "
        f"{UNIFORM_READER} {_fmt_num(u_g0_w, 3)}). Right: Showdown first-try legality across asks with the 5% completion floor marked."
    )
    note = (
        "Scored asks 1/24 to 17/24 sit left of the vertical dotted line; asks 18/24 to 23/24 are reported apart because the training table holds almost no teams there. "
        f"{floor_sentence}; {UNIFORM_READER} max tries {uniform_g1.get('max_tried_scored', 0):,}, {MASKED_READER} max tries {masked_g1.get('max_tried_scored', 0):,}."
    )
    return option, title, subtitle, note


def build_figures(report, out_dir=FIG_DIR):
    """Write both #278 ECharts storyboard figures and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt1, title1, sub1, note1 = build_overview_figure(report)
    p1 = write_chart(opt1, out_dir / "01_unguided_and_g1_comparison.html", title=title1, subtitle=sub1, note=note1, height=430, dark=DARK)
    opt2, title2, sub2, note2 = build_ask_curve_figure(report)
    p2 = write_chart(opt2, out_dir / "02_g1_ask_vs_got_and_legality.html", title=title2, subtitle=sub2, note=note2, height=470, dark=DARK)
    return [p1, p2]


def _fmt_num(value, digits=4):
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _fmt_signed(value, digits=4):
    if value is None:
        return "—"
    return f"{float(value):+.{digits}f}"


def _fmt_ci(mean, lo, hi, digits=4):
    if mean is None:
        return "—"
    if lo is None or hi is None:
        return _fmt_num(mean, digits)
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _fmt_signed_ci(lo, hi, digits=4):
    if lo is None or hi is None:
        return "—"
    return f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"


def _low_legality_asks_text(per_ask):
    low = [f"{r['numerator']}/24" for r in per_ask if r["scored"] and r["legal"] < LEGALITY_FLOOR]
    if not low:
        return "no scored asks drop below 5.0% first-try legality"
    if len(low) == 1:
        return f"ask {low[0]} drops below 5.0% first-try legality"
    return f"asks {low[0]} through {low[-1]} ({len(low)} scored asks) drop below 5.0% first-try legality"


def format_markdown_report(report, *, image_urls=None):
    """Format the result-first Markdown resolution comment for GitHub issue #278."""
    val_loss = report["val_loss"]
    masked_g0, uniform_g0 = report["unguided"]["masked"], report["unguided"]["uniform"]
    masked_g1, uniform_g1 = report["guidance_1"]["masked"], report["guidance_1"]["uniform"]
    err_cmp = report["error_comparison_g1"]
    passes = report["passes"]

    u_err = uniform_g1["error_scored"]["pooled"]
    m_err = masked_g1["error_scored"]["pooled"]
    diff = err_cmp["diff_pooled"]
    if err_cmp.get("within_training_luck") is None:
        luck_note = f"single-seed training-luck bar `{TRAINING_LUCK_ERROR_BAR:.4f}` not evaluated"
    elif err_cmp["within_training_luck"]:
        luck_note = f"within the `{TRAINING_LUCK_ERROR_BAR:.4f}` single-seed training-luck bar"
    else:
        luck_note = f"beyond the `{TRAINING_LUCK_ERROR_BAR:.4f}` single-seed training-luck bar"
    direction = "unavailable" if diff is None else ("higher (worse)" if diff > 0 else "lower (better)")
    verb = _loss_legality_verb(
        val_loss["uniform"]["val_loss"],
        val_loss["masked"]["val_loss"],
        uniform_g1["legality_scored_pooled"],
        masked_g1["legality_scored_pooled"],
    )
    agree_text = "all three seeds agree in sign" if err_cmp["all_seeds_agree"] else "seeds disagree in sign"
    low_asks_u = _low_legality_asks_text(uniform_g1["per_ask"])
    low_asks_m = _low_legality_asks_text(masked_g1["per_ask"])

    u_cap1280 = uniform_g1.get("cells_complete_scored_cap1280", uniform_g1["cells_complete_scored"])
    m_cap1280 = masked_g1.get("cells_complete_scored_cap1280", masked_g1["cells_complete_scored"])
    train_rows = report.get("labelled_train_rows")
    train_rows_txt = f"the `{train_rows:,}`" if train_rows is not None else "all"
    battle_def = report.get(
        "win_rate_definition",
        "shuffled-slot battles against the 49 distinct top-50 meta teams (behaviour-cloning policy on both sides)",
    )

    lines = [
        (
            f"**Result ({RECIPE_LABEL}, no rule tables in training or inference, {passes} sampling passes): "
            f"{UNIFORM_READER} (`{UNIFORM_ID}`) {verb} {MASKED_READER} (`{MASKED_ID}`) on clipped-time validation diffusion loss "
            f"(`{val_loss['uniform']['val_loss']:.4f}` vs `{val_loss['masked']['val_loss']:.4f}` nats/field) and first-try legality "
            f"(`{100.0 * uniform_g0['legality_pooled']:.1f}%` unguided / `{100.0 * uniform_g1['legality_scored_pooled']:.1f}%` at guidance 1 "
            f"vs `{100.0 * masked_g0['legality_pooled']:.1f}%` / `{100.0 * masked_g1['legality_scored_pooled']:.1f}%`), "
            f"and posts `{_fmt_signed(diff, 4)}` {direction} ask-versus-got error at guidance 1 "
            f"(`{_fmt_num(u_err, 4)}` vs `{_fmt_num(m_err, 4)}`, 95% confidence interval (CI) `{_fmt_signed_ci(err_cmp['ci_low'], err_cmp['ci_high'], 4)}`, {luck_note}).**"
        ),
        "",
        (
            "> **Note on recipe and arm setup (updated 2026-11-30):** Both arms use the **shared 5e-4 → 5e-5 learning-rate recipe** "
            "(1,000-step warmup, cosine to 10% floor `5e-5`, 80 epochs) and train and sample **without** the legal Pokémon construction rule tables "
            f"(`{val_loss['uniform']['checkpoint']}` vs `{val_loss['masked']['checkpoint']}`; Showdown validates complete teams after sampling). "
            "Earlier 4e-4 recipe numbers stay in #278's comment history."
        ),
        "",
    ]

    if image_urls:
        for stem, intro, alt in (
            (
                "01_unguided_and_g1_comparison",
                "Validation diffusion loss estimate, first-try legality (guidance 0 and guidance 1), and guidance-1 ask-versus-got error side by side:",
                "Validation diffusion loss estimate, first-try legality, and guidance-1 ask-versus-got error for Masked vs Uniform (both without inference rule tables)",
            ),
            (
                "02_g1_ask_vs_got_and_legality",
                "Per-ask win rate calibration and Showdown first-try legality across asks 1/24 to 23/24 at guidance 1:",
                "Guidance-1 got win rate against requested ask and per-ask first-try legality for Masked vs Uniform (both without inference rule tables)",
            ),
        ):
            if stem in image_urls:
                dark_u, light_u = image_urls[stem]
                lines += [
                    intro,
                    "",
                    "<picture>",
                    f'  <source media="(prefers-color-scheme: dark)" srcset="{dark_u}">',
                    f'  <source media="(prefers-color-scheme: light)" srcset="{light_u}">',
                    f'  <img alt="{alt}" src="{light_u}" width="900">',
                    "</picture>",
                    "",
                ]

    lines += [
        f"### Headline comparison: unguided (guidance 0) and conditional (guidance 1, {passes} sampling passes)",
        "",
        (
            f"Shared by both arms: 84-field transformer (`d = 256`, 6 layers, 8 heads), filtered shuffled-only table "
            f"`{val_loss['table']}` (`{val_loss['val_rows']:,}` validation rows, {val_loss['reps']} fixed common-random-number draws sharing slot orders, raw times, and corruption indicators across all draws, "
            f"seed `{val_loss['seed']}`), {RECIPE_LABEL}, 80-epoch cap, no rule tables in training or inference (Showdown validates complete teams afterward), "
            f"3 sampling seeds, {battle_def}."
        ),
        "",
        "| Arm | Validation diffusion loss (nats/field) | Guidance-0 legality | Guidance-0 win rate [95% CI] | Guidance-0 battles | Guidance-1 legality (asks 1/24 to 17/24) | Guidance-1 cells ≤ 1,280 tries (asks 1/24 to 17/24) | Guidance-1 ask-vs-got error (asks 1/24 to 17/24) [95% CI] | Guidance-1 error (asks 18/24 to 23/24, apart) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| **{MASKED_READER}** | {val_loss['masked']['val_loss']:.4f} | "
            f"{100.0 * masked_g0['legality_pooled']:.1f}% | {_fmt_ci(masked_g0['win']['mean'], masked_g0['win']['ci_low'], masked_g0['win']['ci_high'], 3)} | "
            f"{masked_g0['battles']:,} | {100.0 * masked_g1['legality_scored_pooled']:.1f}% | "
            f"{m_cap1280}/{masked_g1['cells_expected_scored']} | "
            f"{_fmt_ci(m_err, masked_g1['error_scored']['ci_low'], masked_g1['error_scored']['ci_high'], 4)} | "
            f"{_fmt_num(masked_g1['error_asks_18_to_23']['pooled'], 4)} |"
        ),
        (
            f"| **{UNIFORM_READER}** | {val_loss['uniform']['val_loss']:.4f} | "
            f"{100.0 * uniform_g0['legality_pooled']:.1f}% | {_fmt_ci(uniform_g0['win']['mean'], uniform_g0['win']['ci_low'], uniform_g0['win']['ci_high'], 3)} | "
            f"{uniform_g0['battles']:,} | {100.0 * uniform_g1['legality_scored_pooled']:.1f}% | "
            f"{u_cap1280}/{uniform_g1['cells_expected_scored']} | "
            f"{_fmt_ci(u_err, uniform_g1['error_scored']['ci_low'], uniform_g1['error_scored']['ci_high'], 4)} | "
            f"{_fmt_num(uniform_g1['error_asks_18_to_23']['pooled'], 4)} |"
        ),
        "",
        "### Per-seed breakdown and diversity at guidance 1 (asks `1/24` to `17/24`)",
        "",
        (
            f"Every diversity and novelty measure is computed against {train_rows_txt} labelled training teams of `{val_loss['table']}`, "
            "shown as within-ask mean / pooled across scored asks. "
            "5-team effective species is the exponential of Shannon entropy of species counts averaged over 200 random 5-team subsets."
        ),
        "",
        "| Arm | Guidance-1 error (seed 1 / seed 2 / seed 3) | Top-ask win (asks 15/24 to 17/24) | Pooled win (asks 1/24 to 17/24) | Line-up uniqueness (within-ask / pooled) | Novel line-up draws (within-ask / pooled) | Species replacement distance (within-ask / pooled) | 5-team effective species |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for reader, cond in ((MASKED_READER, masked_g1), (UNIFORM_READER, uniform_g1)):
        s_errs = " / ".join(_fmt_num(v, 4) for v in cond["error_scored"]["by_seed"])
        within_comp = cond["diversity_scored"]["within_ask"]["composition"]
        pooled_comp = cond["diversity_scored"]["pooled"]["composition"]
        lines.append(
            f"| **{reader}** | `{s_errs}` | {_fmt_num(cond['win_top_asks']['mean'], 3)} | {_fmt_num(cond['win_scored']['mean'], 3)} | "
            f"{_fmt_num(within_comp['unique_fraction']['mean'], 3)} / {_fmt_num(pooled_comp['unique_fraction']['mean'], 3)} | "
            f"{_fmt_num(None if within_comp['novel_draw_fraction']['mean'] is None else 100.0 * within_comp['novel_draw_fraction']['mean'], 1)}% / "
            f"{_fmt_num(None if pooled_comp['novel_draw_fraction']['mean'] is None else 100.0 * pooled_comp['novel_draw_fraction']['mean'], 1)}% | "
            f"{_fmt_num(cond['diversity_scored']['within_ask_srd']['mean'], 3)} / {_fmt_num(cond['diversity_scored']['pooled_srd']['mean'], 3)} | "
            f"{_fmt_num(cond['diversity_scored']['subset_effective_species']['mean'], 2)} |"
        )

    seed_diff_txt = " / ".join(_fmt_signed(d, 4) for d in err_cmp["by_seed"])
    lines += [
        "",
        "### Caveats and notes for #279",
        "",
        (
            f"1. **Clipped-time validation diffusion loss scope:** Both estimates are recomputed without legality tables on the identical `{val_loss['val_rows']:,}` filtered validation rows "
            f"(seed `{val_loss['seed']}`, `{val_loss['reps']}` common-random-number draws sharing slot orders, raw times, and corruption indicators across all draws). Each continuous-time estimate covers its own model rather than the discrete "
            f"{passes}-pass sampler ({MASKED_READER}: `t ∈ {val_loss['masked']['t_range']}`; {UNIFORM_READER}: `t ∈ {val_loss['uniform']['t_range']}`)."
        ),
        (
            f"2. **Independent-arm error difference and training luck:** {UNIFORM_READER} minus {MASKED_READER} at guidance 1 is `{_fmt_signed(diff, 4)}` "
            f"(independent team-cluster bootstrap 95% CI `{_fmt_signed_ci(err_cmp['ci_low'], err_cmp['ci_high'], 4)}`, per-seed differences across independent seed bases `{seed_diff_txt}`, "
            f"{agree_text}). One training seed per checkpoint makes cross-model differences within `{TRAINING_LUCK_ERROR_BAR:.4f}` exploratory."
        ),
        (
            f"3. **Cell completion (1,280-try usability cap per cell):** {UNIFORM_READER} completes `{u_cap1280}/{uniform_g1['cells_expected_scored']}` "
            f"scored cells within 1,280 tries (max `{uniform_g1.get('max_tried_scored', 0):,}` tries; `{uniform_g1['cells_complete_all']}/{uniform_g1['cells_expected_all']}` "
            f"across all 23 asks; {low_asks_u}; seed base `{uniform_g1.get('seed0')}`); {MASKED_READER} completes `{m_cap1280}/{masked_g1['cells_expected_scored']}` scored cells within 1,280 tries "
            f"(max `{masked_g1.get('max_tried_scored', 0):,}` tries; `{masked_g1['cells_complete_all']}/{masked_g1['cells_expected_all']}` across all 23 asks; {low_asks_m}; seed base `{masked_g1.get('seed0')}`). "
            f"Both battled guidance-1 grids are saved with fresh non-`{LEGACY_SEED0}` seed bases and reused directly by #279 with zero duplicate battles."
        ),
    ]
    return "\n".join(lines) + "\n"


def _resolve_uniform_g1_path(results_dir, uniform_g1_path=None):
    if uniform_g1_path is not None:
        return Path(uniform_g1_path)
    fresh = Path(results_dir) / f"stat_points_84_{UNIFORM_ID}_g1_seed{UNIFORM_G1_FRESH_SEED0}.json"
    if fresh.exists():
        return fresh
    return Path(results_dir) / f"stat_points_84_{UNIFORM_ID}_g1.json"


def run_comparison(
    *,
    results_dir=RES_DIR,
    summary_path=SUMMARY_PATH,
    figure_dir=FIG_DIR,
    passes=DEFAULT_PASSES,
    uniform_g1_path=None,
    reject_legacy_seed=True,
):
    """Recompute validation diffusion loss, summarize all four #278 grids, save JSON, and write ECharts figures."""
    results_dir = Path(results_dir)
    val_loss = recompute_val_losses()
    reference, train_lineups, _ = UPC._build_training_reference()
    parse_paste = _default_parser()

    m_g0_raw = json.loads((results_dir / f"stat_points_84_{MASKED_ID}_unguided.json").read_text())
    u_g0_raw = json.loads((results_dir / f"stat_points_84_{UNIFORM_ID}_unguided.json").read_text())
    m_g1_raw = json.loads((results_dir / f"stat_points_84_{MASKED_ID}_g1.json").read_text())
    u_g1_file = _resolve_uniform_g1_path(results_dir, uniform_g1_path)
    u_g1_raw = json.loads(u_g1_file.read_text())

    m_g0 = summarize_unguided_grid(
        m_g0_raw,
        parse_paste=parse_paste,
        reference=reference,
        train_lineups=train_lineups,
        expected_checkpoint=MASKED_CKPT,
        expected_decoder=MASKED_DECODER,
        reject_legacy_seed=reject_legacy_seed,
    )
    u_g0 = summarize_unguided_grid(
        u_g0_raw,
        parse_paste=parse_paste,
        reference=reference,
        train_lineups=train_lineups,
        expected_passes=passes,
        expected_checkpoint=UNIFORM_CKPT,
        expected_decoder=UNIFORM_DECODER,
        reject_legacy_seed=reject_legacy_seed,
    )
    m_g1 = summarize_conditional_grid(
        m_g1_raw,
        parse_paste=parse_paste,
        reference=reference,
        train_lineups=train_lineups,
        expected_guidance=1.0,
        expected_checkpoint=MASKED_CKPT,
        expected_decoder=MASKED_DECODER,
        reject_legacy_seed=reject_legacy_seed,
    )
    u_g1 = summarize_conditional_grid(
        u_g1_raw,
        parse_paste=parse_paste,
        reference=reference,
        train_lineups=train_lineups,
        expected_guidance=1.0,
        expected_passes=passes,
        expected_checkpoint=UNIFORM_CKPT,
        expected_decoder=UNIFORM_DECODER,
        reject_legacy_seed=reject_legacy_seed,
    )
    err_cmp = compare_g1_error(u_g1_raw, m_g1_raw)
    ref_meta = getattr(reference, "metadata", None) or {}
    labelled_train_rows = (ref_meta.get("provenance") or {}).get("labelled_train_rows") or ref_meta.get("n")
    win_rate_def = (m_g1_raw.get("summary") or {}).get("win_rate_definition") or (u_g1_raw.get("summary") or {}).get(
        "win_rate_definition"
    )

    report = assemble_report(
        val_loss=val_loss,
        masked_g0=m_g0,
        uniform_g0=u_g0,
        masked_g1=m_g1,
        uniform_g1=u_g1,
        error_comparison=err_cmp,
        passes=passes,
        labelled_train_rows=labelled_train_rows,
        win_rate_definition=win_rate_def,
    )
    report["uniform_g1_file"] = u_g1_file.name
    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(report, indent=2))
    pages = build_figures(report, figure_dir)
    return report, pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RES_DIR)
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--figure-dir", type=Path, default=FIG_DIR)
    parser.add_argument("--passes", type=int, default=DEFAULT_PASSES)
    parser.add_argument("--uniform-g1", type=Path, default=None)
    args = parser.parse_args()

    report, pages = run_comparison(
        results_dir=args.results_dir,
        summary_path=args.summary,
        figure_dir=args.figure_dir,
        passes=args.passes,
        uniform_g1_path=args.uniform_g1,
    )
    print(format_markdown_report(report))
    for page in pages:
        print(f"Figure: {page}")
    print("UDLM_UNGUIDED_COMPARE_DONE")


if __name__ == "__main__":
    main()
