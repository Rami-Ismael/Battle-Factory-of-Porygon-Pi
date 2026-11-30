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
    paired error difference with 95% team-cluster bootstrap CI and 0.0019 training-luck bar,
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
MASKED_READER = "Masked"
UNIFORM_READER = "Uniform"
RECIPE_LABEL = "shared 5e-4 → 5e-5 learning-rate recipe"
DEFAULT_PASSES = 84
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


def _validate_grid_metadata(grid, *, expect_unguided, expected_guidance=None, expected_passes=None):
    """Guard against loading a mismatched guidance, unguided, or pass-count results file."""
    if bool(grid.get("unguided", False)) != bool(expect_unguided):
        raise ValueError(
            f"{grid.get('model')}: expected unguided={expect_unguided}, got {grid.get('unguided')!r}"
        )
    if expected_guidance is not None:
        actual_g = float(grid.get("guidance", 2.0))
        if not math.isclose(actual_g, float(expected_guidance), rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"{grid.get('model')}: expected guidance={expected_guidance}, got {actual_g}")
    if expected_passes is not None:
        actual_p = grid.get("passes")
        if actual_p is None or int(actual_p) != int(expected_passes):
            raise ValueError(f"{grid.get('model')}: expected passes={expected_passes}, got {actual_p!r}")


def _default_parser():
    sys.path.insert(0, "/tmp/vgc-pilot/src")
    sys.path.insert(0, str(HERE))
    from team_diversity import slots_from_paste

    return slots_from_paste


def summarize_unguided_grid(
    grid,
    *,
    parse_paste=None,
    reference=None,
    train_lineups=None,
    bootstrap_draws=BOOTSTRAP_DRAWS,
    expected_passes=None,
):
    """Summarize an AG84_UNGUIDED=1 grid (guidance 0, no ask, 3 seeds x 64 teams)."""
    _validate_grid_metadata(grid, expect_unguided=True, expected_passes=expected_passes)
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
):
    """Summarize a conditional guidance-1 grid (asks 1/24..23/24, 3 seeds; scored on 1/24..17/24)."""
    _validate_grid_metadata(
        grid,
        expect_unguided=False,
        expected_guidance=expected_guidance,
        expected_passes=expected_passes,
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
    """Paired Uniform minus Masked ask-versus-got error on scored asks 1/24..17/24 with 95% team bootstrap CI."""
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
        return dict(diff_pooled=None, ci_low=None, ci_high=None, by_seed=seed_diffs, all_seeds_agree=False, within_training_luck=None)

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
        training_luck_bar=TRAINING_LUCK_ERROR_BAR,
        within_training_luck=bool(abs(diff_pooled) <= TRAINING_LUCK_ERROR_BAR),
    )


def recompute_val_losses(*, reps=VAL_LOSS_REPS, seed=VAL_LOSS_SEED):
    """Recompute clipped-time validation diffusion loss on the identical 4,368 filtered rows of lossdata84_shuffled_only.npz."""
    sys.path.insert(0, "/tmp/vgc-pilot/src")
    sys.path.insert(0, str(HERE))
    import asked_vs_got as X
    import diffusion84 as M
    import lossdown as L
    import uniform_diffusion84 as UM

    table_path = X.RES / TABLE_NAME
    table_sha = hashlib.sha256(table_path.read_bytes()).hexdigest()
    data = np.load(table_path)
    val_mask = data["all_val"] & (~np.isnan(data["all_W"]))
    val_x = data["all_X"][val_mask].astype(np.int64)
    val_w = data["all_W"][val_mask].astype(np.float32)

    m_ckpt = L.CK / MASKED_CKPT
    m_model = M.Model84.load(m_ckpt)
    m_sched = M.sched84(M.trained_sched(m_model.info)).to(M.DEV)
    m_loss = float(M.val_loss(m_model.net, m_model.tables, val_x, val_w, m_sched, reps=reps, seed=seed, table_loss=False))
    m_stored = (m_model.info or {}).get("best_val_loss")

    u_ckpt = L.CK / UNIFORM_CKPT
    u_model = UM.UniformModel84.load(u_ckpt)
    u_loss = float(UM.val_loss(u_model.net, val_x, val_w, u_model.vocab_sizes, reps=reps, seed=seed))
    u_stored = (u_model.info or {}).get("best_val_loss")

    return dict(
        val_rows=len(val_x),
        reps=int(reps),
        seed=int(seed),
        table=TABLE_NAME,
        table_sha256=table_sha,
        masked=dict(
            checkpoint=m_ckpt.name,
            val_loss=m_loss,
            stored_best_val_loss=float(m_stored) if m_stored is not None else None,
            t_range="[1e-3, 1]",
            note="Continuous-time absorbing masked loss estimate (linear schedule) without legality tables in the loss; covers the continuous-time model, not the discrete sampler.",
        ),
        uniform=dict(
            checkpoint=u_ckpt.name,
            val_loss=u_loss,
            stored_best_val_loss=float(u_stored) if u_stored is not None else None,
            t_range="[1e-3, 1 - 1e-3]",
            note="Continuous-time uniform discrete diffusion loss estimate (Eq. 19, alpha(t) = 1 - t) without legality tables; covers the continuous-time model, not the discrete sampler.",
        ),
    )


def assemble_report(*, val_loss, masked_g0, uniform_g0, masked_g1, uniform_g1, error_comparison, passes=DEFAULT_PASSES):
    """Assemble the complete #278 comparison report dictionary."""
    return dict(
        issue=ISSUE,
        passes=int(passes),
        arms=dict(
            masked=dict(id=MASKED_ID, reader=MASKED_READER),
            uniform=dict(id=UNIFORM_ID, reader=UNIFORM_READER),
        ),
        val_loss=val_loss,
        unguided=dict(masked=masked_g0, uniform=uniform_g0),
        guidance_1=dict(masked=masked_g1, uniform=uniform_g1),
        error_comparison_g1=error_comparison,
    )


def _bar_series(name, color, axis_index, data, *, bar_max_width, pct=False):
    return dict(
        type="bar",
        name=name,
        xAxisIndex=axis_index,
        yAxisIndex=axis_index,
        barMaxWidth=bar_max_width,
        itemStyle=dict(color=color),
        emphasis=dict(focus="series"),
        label=dict(show=True, position="top", formatter="{c}%" if pct else "{c}", fontSize=11),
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
    m_err = round(masked_g1["error_scored"]["pooled"], 4)
    u_err = round(uniform_g1["error_scored"]["pooled"], 4)
    verb = _loss_legality_verb(u_vl, m_vl, u_leg[1], m_leg[1])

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
            dict(type="category", gridIndex=1, data=["Unguided\n(guidance 0)", "Conditional\n(guidance 1, 1–17)"], axisLabel=dict(interval=0, fontSize=11)),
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
            _bar_series(MASKED_READER, COLORS["masked"], 2, [m_err], bar_max_width=42),
            _bar_series(UNIFORM_READER, COLORS["uniform"], 2, [u_err], bar_max_width=42),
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
        grid=[
            dict(left="7%", width="41%", top=76, bottom=56),
            dict(left="56%", width="40%", top=76, bottom=56),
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
    title = (
        f"Guidance-1 calibration and legality by ask (1/24 to 23/24): ask-versus-got error "
        f"{uniform_g1['error_scored']['pooled']:.4f} ({UNIFORM_READER}) vs {masked_g1['error_scored']['pooled']:.4f} ({MASKED_READER})"
    )
    subtitle = (
        f"Left: mean win rate against 49 top-50 meta teams (unguided guidance-0 baselines: {MASKED_READER} {m_g0_w:.3f}, "
        f"{UNIFORM_READER} {u_g0_w:.3f}). Right: Showdown first-try legality across asks with the 5% completion floor marked."
    )
    note = (
        "Scored asks 1/24 to 17/24 sit left of the vertical dotted line; asks 18/24 to 23/24 are reported apart because the training table holds almost no teams there. "
        f"Both arms stay above the 5% completion floor (1,280-try usability cap per cell) across scored asks; Uniform max tries {uniform_g1.get('max_tried_scored', 0):,}, Masked max tries {masked_g1.get('max_tried_scored', 0):,}."
    )
    return option, title, subtitle, note


def build_figures(report, out_dir=FIG_DIR):
    """Write both #278 ECharts storyboard figures and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt1, title1, sub1, note1 = build_overview_figure(report)
    p1 = write_chart(opt1, out_dir / "01_unguided_and_g1_comparison.html", title=title1, subtitle=sub1, note=note1, height=430, dark=DARK)
    opt2, title2, sub2, note2 = build_ask_curve_figure(report)
    p2 = write_chart(opt2, out_dir / "02_g1_ask_vs_got_and_legality.html", title=title2, subtitle=sub2, note=note2, height=440, dark=DARK)
    return [p1, p2]


def _fmt_ci(mean, lo, hi, digits=4):
    if mean is None:
        return "—"
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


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
    luck_note = (
        f"within the `{TRAINING_LUCK_ERROR_BAR:.4f}` single-seed training-luck bar"
        if err_cmp["within_training_luck"]
        else f"beyond the `{TRAINING_LUCK_ERROR_BAR:.4f}` single-seed training-luck bar"
    )
    direction = "higher (worse)" if diff > 0 else "lower (better)"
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

    lines = [
        (
            f"**Result ({RECIPE_LABEL}, no rule tables in training or inference, {passes} sampling passes): "
            f"{UNIFORM_READER} (`{UNIFORM_ID}`) {verb} {MASKED_READER} (`{MASKED_ID}`) on clipped-time validation diffusion loss "
            f"(`{val_loss['uniform']['val_loss']:.4f}` vs `{val_loss['masked']['val_loss']:.4f}` nats/field) and first-try legality "
            f"(`{100.0 * uniform_g0['legality_pooled']:.1f}%` unguided / `{100.0 * uniform_g1['legality_scored_pooled']:.1f}%` at guidance 1 "
            f"vs `{100.0 * masked_g0['legality_pooled']:.1f}%` / `{100.0 * masked_g1['legality_scored_pooled']:.1f}%`), "
            f"and posts `{diff:+.4f}` {direction} ask-versus-got error at guidance 1 "
            f"(`{u_err:.4f}` vs `{m_err:.4f}`, 95% CI `[{err_cmp['ci_low']:+.4f}, {err_cmp['ci_high']:+.4f}]`, {luck_note}).**"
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
            f"`{val_loss['table']}` (`{val_loss['val_rows']:,}` validation rows, {val_loss['reps']} fixed common-random-number draws, "
            f"seed `{val_loss['seed']}`), {RECIPE_LABEL}, 80-epoch cap, no rule tables in training or inference (Showdown validates complete teams afterward), "
            "3 sampling seeds, shuffled-slot battles against the 49 distinct top-50 meta teams (behaviour-cloning policy on both sides)."
        ),
        "",
        "| Arm | Validation diffusion loss (nats/field) | Guidance-0 legality | Guidance-0 win rate [95% CI] | Guidance-0 battles | Guidance-1 legality (1–17) | Guidance-1 cells ≤ 1,280 tries (1–17) | Guidance-1 ask-vs-got error (1–17) [95% CI] | Guidance-1 error (18–23, apart) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| **{MASKED_READER}** | {val_loss['masked']['val_loss']:.4f} | "
            f"{100.0 * masked_g0['legality_pooled']:.1f}% | {_fmt_ci(masked_g0['win']['mean'], masked_g0['win']['ci_low'], masked_g0['win']['ci_high'], 3)} | "
            f"{masked_g0['battles']:,} | {100.0 * masked_g1['legality_scored_pooled']:.1f}% | "
            f"{m_cap1280}/{masked_g1['cells_expected_scored']} | "
            f"{_fmt_ci(m_err, masked_g1['error_scored']['ci_low'], masked_g1['error_scored']['ci_high'], 4)} | "
            f"{masked_g1['error_asks_18_to_23']['pooled']:.4f} |"
        ),
        (
            f"| **{UNIFORM_READER}** | {val_loss['uniform']['val_loss']:.4f} | "
            f"{100.0 * uniform_g0['legality_pooled']:.1f}% | {_fmt_ci(uniform_g0['win']['mean'], uniform_g0['win']['ci_low'], uniform_g0['win']['ci_high'], 3)} | "
            f"{uniform_g0['battles']:,} | {100.0 * uniform_g1['legality_scored_pooled']:.1f}% | "
            f"{u_cap1280}/{uniform_g1['cells_expected_scored']} | "
            f"{_fmt_ci(u_err, uniform_g1['error_scored']['ci_low'], uniform_g1['error_scored']['ci_high'], 4)} | "
            f"{uniform_g1['error_asks_18_to_23']['pooled']:.4f} |"
        ),
        "",
        "### Per-seed breakdown and diversity at guidance 1 (asks `1/24` to `17/24`)",
        "",
        "Every diversity and novelty measure is computed against the `214,055` labelled training teams of `lossdata84_shuffled_only.npz`, shown as within-ask mean / pooled across scored asks:",
        "",
        "| Arm | Guidance-1 error (seed 1 / seed 2 / seed 3) | Top-ask win (`15–17`) | Pooled win (`1–17`) | Line-up uniqueness (within-ask / pooled) | Novel line-up draws (within-ask / pooled) | Species replacement distance (within-ask / pooled) | 5-team effective species |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for reader, cond in ((MASKED_READER, masked_g1), (UNIFORM_READER, uniform_g1)):
        s_errs = " / ".join(f"{v:.4f}" for v in cond["error_scored"]["by_seed"])
        within_comp = cond["diversity_scored"]["within_ask"]["composition"]
        pooled_comp = cond["diversity_scored"]["pooled"]["composition"]
        lines.append(
            f"| **{reader}** | `{s_errs}` | {cond['win_top_asks']['mean']:.3f} | {cond['win_scored']['mean']:.3f} | "
            f"{within_comp['unique_fraction']['mean']:.3f} / {pooled_comp['unique_fraction']['mean']:.3f} | "
            f"{100.0 * within_comp['novel_draw_fraction']['mean']:.1f}% / {100.0 * pooled_comp['novel_draw_fraction']['mean']:.1f}% | "
            f"{cond['diversity_scored']['within_ask_srd']['mean']:.3f} / {cond['diversity_scored']['pooled_srd']['mean']:.3f} | "
            f"{cond['diversity_scored']['subset_effective_species']['mean']:.2f} |"
        )

    lines += [
        "",
        "### Caveats and notes for #279",
        "",
        (
            f"1. **Clipped-time validation diffusion loss scope:** Both estimates are recomputed without legality tables on the identical `{val_loss['val_rows']:,}` filtered validation rows "
            f"(seed `{val_loss['seed']}`, `{val_loss['reps']}` common-random-number draws). Each continuous-time estimate covers its own model rather than the discrete "
            f"{passes}-pass sampler ({MASKED_READER}: `t ∈ {val_loss['masked']['t_range']}`; {UNIFORM_READER}: `t ∈ {val_loss['uniform']['t_range']}`)."
        ),
        (
            f"2. **Paired error difference and training luck:** {UNIFORM_READER} minus {MASKED_READER} at guidance 1 is `{diff:+.4f}` "
            f"(`[{err_cmp['ci_low']:+.4f}, {err_cmp['ci_high']:+.4f}]`, seed differences `{' / '.join(f'{d:+.4f}' for d in err_cmp['by_seed'])}`, "
            f"{agree_text}). One training seed per checkpoint makes cross-model differences within `{TRAINING_LUCK_ERROR_BAR:.4f}` exploratory."
        ),
        (
            f"3. **Cell completion (1,280-try usability cap per cell):** {UNIFORM_READER} completes `{u_cap1280}/{uniform_g1['cells_expected_scored']}` "
            f"scored cells within 1,280 tries (max `{uniform_g1.get('max_tried_scored', 0):,}` tries; `{uniform_g1['cells_complete_all']}/{uniform_g1['cells_expected_all']}` "
            f"across all 23 asks; {low_asks_u}); {MASKED_READER} completes `{m_cap1280}/{masked_g1['cells_expected_scored']}` scored cells within 1,280 tries "
            f"(max `{masked_g1.get('max_tried_scored', 0):,}` tries; `{masked_g1['cells_complete_all']}/{masked_g1['cells_expected_all']}` across all 23 asks; {low_asks_m}). "
            f"Both battled guidance-1 grids (`stat_points_84_{UNIFORM_ID}_g1.json` and `stat_points_84_{MASKED_ID}_g1.json`) "
            "are saved and reused directly by #279 with zero duplicate battles."
        ),
    ]
    return "\n".join(lines) + "\n"


def run_comparison(*, results_dir=RES_DIR, summary_path=SUMMARY_PATH, figure_dir=FIG_DIR, passes=DEFAULT_PASSES):
    """Recompute validation diffusion loss, summarize all four #278 grids, save JSON, and write ECharts figures."""
    results_dir = Path(results_dir)
    val_loss = recompute_val_losses()
    reference, train_lineups, _ = UPC._build_training_reference()
    parse_paste = _default_parser()

    m_g0_raw = json.loads((results_dir / f"stat_points_84_{MASKED_ID}_unguided.json").read_text())
    u_g0_raw = json.loads((results_dir / f"stat_points_84_{UNIFORM_ID}_unguided.json").read_text())
    m_g1_raw = json.loads((results_dir / f"stat_points_84_{MASKED_ID}_g1.json").read_text())
    u_g1_raw = json.loads((results_dir / f"stat_points_84_{UNIFORM_ID}_g1.json").read_text())

    m_g0 = summarize_unguided_grid(m_g0_raw, parse_paste=parse_paste, reference=reference, train_lineups=train_lineups)
    u_g0 = summarize_unguided_grid(
        u_g0_raw, parse_paste=parse_paste, reference=reference, train_lineups=train_lineups, expected_passes=passes
    )
    m_g1 = summarize_conditional_grid(
        m_g1_raw, parse_paste=parse_paste, reference=reference, train_lineups=train_lineups, expected_guidance=1.0
    )
    u_g1 = summarize_conditional_grid(
        u_g1_raw,
        parse_paste=parse_paste,
        reference=reference,
        train_lineups=train_lineups,
        expected_guidance=1.0,
        expected_passes=passes,
    )
    err_cmp = compare_g1_error(u_g1_raw, m_g1_raw)

    report = assemble_report(
        val_loss=val_loss,
        masked_g0=m_g0,
        uniform_g0=u_g0,
        masked_g1=m_g1,
        uniform_g1=u_g1,
        error_comparison=err_cmp,
        passes=passes,
    )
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
    args = parser.parse_args()

    report, pages = run_comparison(
        results_dir=args.results_dir,
        summary_path=args.summary,
        figure_dir=args.figure_dir,
        passes=args.passes,
    )
    print(format_markdown_report(report))
    for page in pages:
        print(f"Figure: {page}")
    print("UDLM_UNGUIDED_COMPARE_DONE")


if __name__ == "__main__":
    main()
