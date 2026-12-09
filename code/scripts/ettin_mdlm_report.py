"""Reconciled five-stage report and interactive ECharts figures for Ettin MDLM vs. Net84 (#504, #505).

Reads Stage 1-5 outputs and produces:
  - `ettin_eval_summary.json` (authoritative reconciled metrics + bootstrap 95% CIs)
  - `ettin_eval_report.md` (reader-facing report following `AGENTS.md` and `name-experiments`)
  - Interactive standalone ECharts HTML pages via `code/src/echarts_chart.write_chart`:
      1. `stage1_training_and_rules.html`
      2. `stage1_rule_breakdown.html`
      3. `stage3_mask_lab_and_probe.html`
      4. `stage4_foul_play_head_to_head.html`
      5. `stage5_bc_and_cache.html`
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import echarts_chart as ec
import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_eval as eeval
import ettin_mdlm_launch as elaunch

BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 20261202
RIDGE_SUPPORT_ASKS = (2, 4, 6, 8, 10, 12, 14)
HIGH_ASKS = (12, 14, 16)
TOP_ASKS_BC = (15, 16, 17)

ARM_STYLES: dict[str, dict[str, str]] = {
    'enc_mdlm_full_17m': {'reader': 'Pretrained Ettin 17M', 'color': '#d97706'},
    'enc_mdlm_rand_17m': {'reader': 'Random-init Ettin 17M', 'color': '#7c3aed'},
    'enc_mdlm_full_68m': {'reader': 'Pretrained Ettin 68M', 'color': '#dc2626'},
    'enc_mdlm_full_150m': {'reader': 'Pretrained Ettin 150M', 'color': '#be123c'},
    'net84_foul_play_ridge_214k': {
        'reader': '84-field from-scratch model',
        'color': '#0ea5e9',
    },
    'net84_foul_play_ridge_214k_conf_notables': {
        'reader': '84-field from-scratch model',
        'color': '#0ea5e9',
    },
    'fp_ridge_214k_table_free': {
        'reader': '84-field from-scratch model (species-first, tables on)',
        'color': '#10b981',
    },
    'foul_play_ridge_214k_gidd_lr_no_table_loss': {
        'reader': '84-field from-scratch model (species-first reference)',
        'color': '#059669',
    },
}


def arm_reader(arm_key: str) -> str:
    return ARM_STYLES.get(arm_key, {}).get('reader', arm_key)


def arm_color(arm_key: str) -> str:
    return ARM_STYLES.get(arm_key, {}).get('color', '#475569')


def _load_optional(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text())


def mean_ci_bootstrap(values: Sequence[float], *, boot: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {'mean': None, 'lo': None, 'hi': None, 'n': 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {'mean': float(arr.mean()), 'lo': float(lo), 'hi': float(hi), 'n': len(arr)}


def diff_ci_bootstrap(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return {'diff': None, 'lo': None, 'hi': None}
    rng = np.random.default_rng(seed)
    ma = a[rng.integers(0, len(a), size=(boot, len(a)))].mean(axis=1)
    mb = b[rng.integers(0, len(b), size=(boot, len(b)))].mean(axis=1)
    d = ma - mb
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {'diff': float(a.mean() - b.mean()), 'lo': float(lo), 'hi': float(hi)}


def _rollup_cache_and_yield(
    cells: Sequence[dict[str, Any]],
    *,
    keep_target: int | None = None,
    max_tries: int | None = None,
) -> dict[str, Any]:
    tried = sum(int(c.get('tried', 0)) for c in cells)
    kept = sum(len(c.get('pastes') or ()) for c in cells)
    cap_hits = 0
    recalled = 0
    new_b = 0
    dup_teams_cell = 0
    tot_teams_cm = 0
    copies = 0
    all_pastes: list[str] = []
    for c in cells:
        pastes = list(c.get('pastes') or ())
        all_pastes.extend(pastes)
        c_tried = int(c.get('tried', 0))
        if c.get('cap_hit') is True:
            cap_hits += 1
        elif keep_target is not None and max_tries is not None and len(pastes) < keep_target and c_tried >= max_tries:
            cap_hits += 1
        cm = c.get('cache_metrics') or {}
        recalled += int(cm.get('recalled_unique_battles', cm.get('recalled_battles', 0)) or 0)
        new_b += int(cm.get('new_battles_simulated', cm.get('new_battles', 0)) or 0)
        dup_teams_cell += int(cm.get('duplicate_teams', 0) or 0)
        tot_teams_cm += int(cm.get('total_teams', 0) or 0)
        copies += int(cm.get('exact_training_copies', 0) or 0)
    tot_b = recalled + new_b
    unique_pastes = len(set(all_pastes))
    cross_cell_dups = max(0, len(all_pastes) - unique_pastes)
    tot_teams = tot_teams_cm or len(all_pastes)
    return {
        'tried': tried,
        'kept': kept,
        'cap_hits': cap_hits,
        'drafts_per_legal_team': (tried / kept) if kept else None,
        'within_cell_duplicate_rate': (dup_teams_cell / tot_teams) if tot_teams else None,
        'within_model_duplicate_rate': (cross_cell_dups / len(all_pastes)) if all_pastes else None,
        'db_cache_hit_rate': (recalled / tot_b) if tot_b else None,
        'recalled_battles': recalled,
        'new_battles': new_b,
        'exact_training_copy_rate': (copies / tot_teams) if tot_teams else None,
    }


def _diversity_from_stat_points(cells: Sequence[dict[str, Any]]) -> tuple[int | None, float | None]:
    """Compute distinct 6-species line-ups and effective species count (`exp(H)`) from `stat_points`."""
    lineups: set[tuple[str, ...]] = set()
    sp_counts: dict[str, int] = {}
    total_slots = 0
    for c in cells:
        for team in c.get('stat_points') or ():
            species = tuple(sorted(str(sp) for sp, _ in team))
            if not species:
                continue
            lineups.add(species)
            for sp in species:
                sp_counts[sp] = sp_counts.get(sp, 0) + 1
                total_slots += 1
    if total_slots == 0:
        return None, None
    probs = np.array([cnt / total_slots for cnt in sp_counts.values()], dtype=np.float64)
    eff_species = float(np.exp(-(probs * np.log(probs)).sum()))
    return len(lineups), eff_species


def summarize_grid_arm(
    cells: Sequence[dict[str, Any]],
    *,
    high_asks: Sequence[int] = HIGH_ASKS,
    keep_target: int | None = None,
    max_tries: int | None = None,
) -> dict[str, Any]:
    """Summarize Stage 4 (8-ask Foul Play) or Stage 5 (23-ask behaviour-cloning) cells for one arm."""
    by_ask: dict[int, list[dict[str, Any]]] = {}
    for c in cells:
        by_ask.setdefault(int(c['numerator']), []).append(c)

    high_set = set(high_asks)
    per_ask = []
    all_y: list[float] = []
    high_y: list[float] = []
    scored_cells = 0
    for k in sorted(by_ask):
        group = by_ask[k]
        scored_cells += sum(1 for c in group if c.get('y') is not None)
        y = [float(v) for c in group for v in (c.get('y') or ()) if v is not None]
        if not y:
            continue
        all_y.extend(y)
        if k in high_set:
            high_y.extend(y)
        ci = mean_ci_bootstrap(y, seed=BOOTSTRAP_SEED + k)
        tried = sum(int(c.get('tried', 0)) for c in group)
        rejected = sum(int(c.get('rejected', 0)) for c in group)
        per_ask.append({
            'numerator': k,
            'ask': k / 24.0,
            'win': ci['mean'],
            'lo': ci['lo'],
            'hi': ci['hi'],
            'n': ci['n'],
            'legal': (tried - rejected) / max(tried, 1),
            **_rollup_cache_and_yield(group, keep_target=keep_target, max_tries=max_tries),
        })

    peak = max(per_ask, key=lambda r: float(r['win'])) if per_ask else None
    support = [r for r in per_ask if r['numerator'] in RIDGE_SUPPORT_ASKS]
    mse_support = float(np.mean([(r['win'] - r['ask']) ** 2 for r in support])) if support else None
    mse_all = float(np.mean([(r['win'] - r['ask']) ** 2 for r in per_ask])) if per_ask else None
    ask_vec = np.array([r['ask'] for r in per_ask], dtype=np.float64)
    got_vec = np.array([r['win'] for r in per_ask], dtype=np.float64)
    slope = float(np.polyfit(ask_vec, got_vec, 1)[0]) if len(per_ask) > 1 else None
    pearson_r = float(np.corrcoef(ask_vec, got_vec)[0, 1]) if len(per_ask) > 1 and got_vec.std() > 0 else None
    sp_totals = [sum(ev.values()) for c in cells for team in (c.get('stat_points') or ()) for _, ev in team]
    distinct_lineups, eff_species = _diversity_from_stat_points(cells)

    return {
        'teams': len(all_y),
        'scored_cells': scored_cells,
        'total_cells': len(cells),
        'battles': sum(int(c.get('battles', 0)) for c in cells),
        'pooled': mean_ci_bootstrap(all_y, seed=BOOTSTRAP_SEED + 300),
        'high_asks': mean_ci_bootstrap(high_y, seed=BOOTSTRAP_SEED + 400) if high_y else None,
        'peak_ask': peak,
        'mse_support_asks': mse_support,
        'mse_all_asks': mse_all,
        'slope': slope,
        'pearson_r': pearson_r,
        'distinct_lineups': distinct_lineups,
        'effective_species': eff_species,
        'mean_stat_points_spent': float(np.mean(sp_totals)) if sp_totals else None,
        'share_spending_66': float(np.mean([t == 66 for t in sp_totals])) if sp_totals else None,
        'yield_and_cache': _rollup_cache_and_yield(cells, keep_target=keep_target, max_tries=max_tries),
        'per_ask': per_ask,
        '_all_y': all_y,
        '_high_y': high_y,
    }


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not k.startswith('_')}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Interactive ECharts figure builders (`code/src/echarts_chart.py`)
# ---------------------------------------------------------------------------

def write_stage1_charts(
    raw_runs: dict[str, dict[str, Any]],
    fig_dir: Path,
) -> list[Path]:
    written: list[Path] = []
    if not raw_runs:
        return written
    fig_dir.mkdir(parents=True, exist_ok=True)

    max_ep = max(
        (int(c['epoch']) for r in raw_runs.values() for c in (r.get('curves') or ())),
        default=0,
    )
    if max_ep == 0:
        return written
    epochs = list(range(1, max_ep + 1))

    arm_streams = {
        arm_key: elaunch.primary_legality_stream(run.get('curves') or ())
        for arm_key, run in raw_runs.items()
    }
    any_unguided = any(stream == 'unguided' for stream in arm_streams.values())
    all_unguided = all(stream == 'unguided' for stream in arm_streams.values())

    # Chart 1: Unconstrained illegal share & Ettin value-vs-[PAD] validation CE over 80 epochs
    series_1: list[dict[str, Any]] = []
    for arm_key, run in raw_runs.items():
        by_ep = {int(c['epoch']): c for c in (run.get('curves') or ())}
        stream = arm_streams[arm_key]
        color = arm_color(arm_key)
        label = arm_reader(arm_key)
        series_name = f'{label} — unguided illegal share' if stream == 'unguided' else f'{label} — illegal share'
        series_1.append({
            'name': series_name,
            'type': 'line',
            'xAxisIndex': 0,
            'yAxisIndex': 0,
            'data': [
                round(float(src['illegal_share']), 4)
                if e in by_ep and (src := elaunch.curve_legality_block(by_ep[e], stream)).get('illegal_share') is not None
                else None
                for e in epochs
            ],
            'color': color,
            'symbol': 'none',
            'lineStyle': {'width': 2.5},
            'emphasis': {'focus': 'series'},
        })
        if any(by_ep.get(e, {}).get('val_value_ce') is not None for e in epochs):
            series_1.append({
                'name': f'{label} — value-token CE',
                'type': 'line',
                'xAxisIndex': 1,
                'yAxisIndex': 1,
                'data': [
                    round(float(by_ep[e]['val_value_ce']), 4) if e in by_ep and by_ep[e].get('val_value_ce') is not None else None
                    for e in epochs
                ],
                'color': color,
                'symbol': 'none',
                'lineStyle': {'width': 2.2},
                'emphasis': {'focus': 'series'},
            })
            series_1.append({
                'name': f'{label} — [PAD]-token CE',
                'type': 'line',
                'xAxisIndex': 1,
                'yAxisIndex': 1,
                'data': [
                    round(float(by_ep[e]['val_pad_ce']), 4) if e in by_ep and by_ep[e].get('val_pad_ce') is not None else None
                    for e in epochs
                ],
                'color': color,
                'symbol': 'none',
                'lineStyle': {'width': 1.6, 'type': 'dashed'},
                'emphasis': {'focus': 'series'},
            })

    opt_1 = {
        'tooltip': {'trigger': 'axis'},
        'legend': {'top': 2, 'itemGap': 12, 'textStyle': {'fontSize': 11}},
        'dataZoom': [{'type': 'inside', 'xAxisIndex': [0, 1]}, {'type': 'slider', 'xAxisIndex': [0, 1], 'height': 18, 'bottom': 6}],
        'grid': [
            {'left': 58, 'right': 24, 'top': 118, 'height': '28%'},
            {'left': 58, 'right': 24, 'top': '60%', 'height': '26%'},
        ],
        'xAxis': [
            {'type': 'category', 'data': epochs, 'gridIndex': 0, 'axisLabel': {'show': False}},
            {'type': 'category', 'data': epochs, 'gridIndex': 1, 'name': 'Epoch', 'nameLocation': 'middle', 'nameGap': 26},
        ],
        'yAxis': [
            {'type': 'value', 'name': 'Unconstrained illegal share', 'nameGap': 12, 'gridIndex': 0, 'min': 0, 'max': 1},
            {'type': 'value', 'name': 'Ettin validation CE (nats/token)', 'nameGap': 12, 'gridIndex': 1, 'scale': True},
        ],
        'series': series_1,
    }
    chart1_subtitle = (
        'Per-epoch fixed-seed 64-team unguided draws (no target win rate, guidance 1.0, sampling tables off) and 8-stratum fixed-t validation cross-entropy'
        if all_unguided
        else (
            'Per-epoch fixed-seed 64-team draws (guided ask 0.53 / guidance 2.0 where logged every epoch, else unguided guidance 1.0; sampling tables off) and 8-stratum fixed-t validation cross-entropy'
            if any_unguided
            else 'Per-epoch fixed-seed 64-team draws (ask 0.53, guidance 2.0, sampling tables off) and 8-stratum fixed-t validation cross-entropy'
        )
    )
    chart1_note = (
        'Unguided curves use random-order unmasking without repair or sampling tables. Ettin cross-entropy is within-model over 50,368 padded Byte-Pair Encoding tokens (no cross-model nats comparison).'
        if all_unguided
        else (
            'Arms whose per-epoch curve omits guided decoding plot the continuous unguided random-order stream (labeled explicitly). Ettin cross-entropy is within-model over 50,368 padded Byte-Pair Encoding tokens (no cross-model nats comparison).'
            if any_unguided
            else 'The 84-field curve uses species-first order with Stat Alignment repair, sampling tables off; Ettin curves use confidence order without repair. Compare when each curve shifts, not exact levels. Ettin cross-entropy is within-model over 50,368 padded BPE tokens (no cross-model nats comparison).'
        )
    )
    written.append(
        ec.write_chart(
            opt_1,
            fig_dir / 'stage1_training_and_rules.html',
            title='Stage 1: Unconstrained rule-breaking share and Ettin value-vs-[PAD] validation cross-entropy',
            subtitle=chart1_subtitle,
            note=chart1_note,
            height=620,
        )
    )

    # Chart 2: Key rule-by-rule curves (Gen 3-9 learnset/ability vs Champions Stat Points & duplicate items)
    focus_rules = (
        ("move the species can't learn", 'solid'),
        ("ability the species can't have", 'dashed'),
        ('Stat Points over 66', 'dotted'),
        ('item used more than once', 'dashDot'),
    )
    series_2: list[dict[str, Any]] = []
    for arm_key, run in raw_runs.items():
        by_ep = {int(c['epoch']): c for c in (run.get('curves') or ())}
        stream = arm_streams[arm_key]
        color = arm_color(arm_key)
        label = f'{arm_reader(arm_key)} (unguided)' if stream == 'unguided' else arm_reader(arm_key)
        for rule_name, lstyle in focus_rules:
            series_2.append({
                'name': f'{label} — {rule_name}',
                'type': 'line',
                'data': [
                    round(float((elaunch.curve_legality_block(by_ep[e], stream).get('rule_shares') or {})[rule_name]), 4)
                    if e in by_ep and (elaunch.curve_legality_block(by_ep[e], stream).get('rule_shares') or {}).get(rule_name) is not None
                    else None
                    for e in epochs
                ],
                'color': color,
                'symbol': 'none',
                'lineStyle': {'width': 2.2, 'type': lstyle},
                'emphasis': {'focus': 'series'},
            })
    opt_2 = {
        'tooltip': {'trigger': 'axis'},
        'legend': {'top': 4, 'type': 'scroll'},
        'dataZoom': [{'type': 'inside'}, {'type': 'slider', 'height': 18, 'bottom': 6}],
        'grid': {'left': 58, 'right': 24, 'top': 52, 'bottom': 56},
        'xAxis': {'type': 'category', 'data': epochs, 'name': 'Epoch', 'nameLocation': 'middle', 'nameGap': 26},
        'yAxis': {'type': 'value', 'name': 'Share of draws breaking rule', 'min': 0, 'max': 1},
        'series': series_2,
    }
    written.append(
        ec.write_chart(
            opt_2,
            fig_dir / 'stage1_rule_breakdown.html',
            title='Stage 1: Gen 3-9 Pokémon knowledge rules vs. Champions Stat Point arithmetic over training',
            subtitle='Solid: illegal move; dashed: illegal ability; dotted: Stat Points over 66 (unconstrained 64-team draws)',
            note='Tests Prediction 1: pretrained Gen 3-9 knowledge should drop learnset/ability violations earlier than random-init.',
            height=440,
        )
    )
    return written


def write_stage3_chart(stage3_by_arm: dict[str, dict[str, Any]], fig_dir: Path) -> Path | None:
    if not stage3_by_arm:
        return None
    fig_dir.mkdir(parents=True, exist_ok=True)
    families = ('items', 'abilities', 'natures', 'stats', 'moves', 'pokemon')
    fam_labels = [eeval.TASK_FAMILY_LABELS[f] for f in families]
    series: list[dict[str, Any]] = []
    for arm_key, payload in stage3_by_arm.items():
        by_fam = ((payload.get('mask_lab_270') or {}).get('summary') or {}).get('by_family') or {}
        vals = [
            round(float(((by_fam.get(f) or {}).get('legal') or {}).get('rate') or 0.0) * 100.0, 1)
            for f in families
        ]
        series.append({
            'name': arm_reader(arm_key),
            'type': 'bar',
            'data': vals,
            'itemStyle': {'color': arm_color(arm_key)},
            'label': {'show': True, 'position': 'top', 'formatter': '{c}%', 'fontSize': 11},
            'emphasis': {'focus': 'series'},
        })
    opt = {
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'shadow'}},
        'legend': {'top': 4},
        'grid': {'left': 56, 'right': 24, 'top': 54, 'bottom': 44},
        'xAxis': {'type': 'category', 'data': fam_labels, 'axisLabel': {'interval': 0}},
        'yAxis': {'type': 'value', 'name': 'First-try legal (%)', 'min': 0, 'max': 112},
        'series': series,
    }
    return ec.write_chart(
        opt,
        fig_dir / 'stage3_mask_lab_and_probe.html',
        title='Stage 3: 270-mask Mask Lab held-out infill legality by task family',
        subtitle='5 ranks 51-100 held-out teams × 54 cells (ask = n/a, guidance = 1.0, 128 passes, first try only)',
        note='All fills judged by JSON parse, visible-value preservation, Regulation M-B vocabulary, and Showdown validator.',
        height=420,
    )


def write_stage4_chart(stage4_arms: dict[str, dict[str, Any]], fig_dir: Path) -> Path | None:
    if not stage4_arms:
        return None
    fig_dir.mkdir(parents=True, exist_ok=True)
    series: list[dict[str, Any]] = [{
        'name': 'Perfect calibration (got = ask)',
        'type': 'line',
        'data': [[0.05, 0.05], [0.70, 0.70]],
        'symbol': 'none',
        'lineStyle': {'type': 'dashed', 'color': '#6f6e69', 'width': 1.3},
        'tooltip': {'show': False},
    }]
    legend_names = []
    for idx, (arm_key, arm_sum) in enumerate(stage4_arms.items()):
        rows = arm_sum.get('per_ask') or []
        if not rows:
            continue
        label = arm_reader(arm_key)
        color = arm_color(arm_key)
        legend_names.append(label)
        xs = [r['ask'] for r in rows]
        ys = [r['win'] for r in rows]
        lo = [r['lo'] for r in rows]
        hi = [r['hi'] for r in rows]
        series.extend(ec.band(f'{label} 95% CI', color, xs, lo, hi, f'fp_band_{idx}'))
        series.append({
            'name': label,
            'type': 'line',
            'data': [[round(x, 4), round(y, 4)] for x, y in zip(xs, ys)],
            'color': color,
            'symbolSize': 7,
            'lineStyle': {'width': 2.6},
            'emphasis': {'focus': 'series'},
        })
    legend_names.append('Perfect calibration (got = ask)')
    opt = {
        'tooltip': {'trigger': 'axis'},
        'legend': {'top': 4, 'data': legend_names, 'type': 'scroll'},
        'grid': {'left': 58, 'right': 24, 'top': 50, 'bottom': 48},
        'xAxis': {'type': 'value', 'name': 'Asked win rate', 'nameLocation': 'middle', 'nameGap': 30, 'min': 0.05, 'max': 0.70},
        'yAxis': {'type': 'value', 'name': 'Measured Foul Play win rate', 'min': 0.0, 'max': 0.65},
        'series': series,
    }
    stage4_title = (
        'Stage 4 (Primary endpoint): 8-ask Foul Play deterministic argmax head-to-head'
        if len(stage4_arms) > 1
        else 'Stage 4 (Primary endpoint): 84-field from-scratch model Foul Play win rate at 8 asks'
    )
    return ec.write_chart(
        opt,
        fig_dir / 'stage4_foul_play_head_to_head.html',
        title=stage4_title,
        subtitle='8 asks (2/24 to 16/24) × 3 seeds × 32 legal teams; 37,632 shuffled-slot battles per arm in shared matchup_regmb.sqlite',
        note='Shaded bands show 10,000-resample bootstrap 95% confidence intervals over candidate teams.',
        height=440,
    )


def write_stage5_chart(stage5_arms: dict[str, dict[str, Any]], fig_dir: Path) -> Path | None:
    if not stage5_arms:
        return None
    fig_dir.mkdir(parents=True, exist_ok=True)
    series: list[dict[str, Any]] = [{
        'name': 'Perfect calibration (got = ask)',
        'type': 'line',
        'xAxisIndex': 0,
        'yAxisIndex': 0,
        'data': [[0.04, 0.04], [0.96, 0.96]],
        'symbol': 'none',
        'lineStyle': {'type': 'dashed', 'color': '#6f6e69', 'width': 1.2},
        'tooltip': {'show': False},
    }]
    for arm_key, arm_sum in stage5_arms.items():
        rows = arm_sum.get('per_ask') or []
        if not rows:
            continue
        label = arm_reader(arm_key)
        color = arm_color(arm_key)
        series.append({
            'name': f'{label} — BC win rate',
            'type': 'line',
            'xAxisIndex': 0,
            'yAxisIndex': 0,
            'data': [[round(r['ask'], 4), round(r['win'], 4)] for r in rows],
            'color': color,
            'symbolSize': 5,
            'lineStyle': {'width': 2.4},
            'emphasis': {'focus': 'series'},
        })
        series.append({
            'name': f'{label} — DB cache-hit rate',
            'type': 'line',
            'xAxisIndex': 1,
            'yAxisIndex': 1,
            'data': [
                [round(r['ask'], 4), round(float(r['db_cache_hit_rate']), 4)]
                for r in rows
                if r.get('db_cache_hit_rate') is not None
            ],
            'color': color,
            'symbolSize': 5,
            'lineStyle': {'width': 2.0, 'type': 'dashed'},
            'emphasis': {'focus': 'series'},
        })
    opt = {
        'tooltip': {'trigger': 'axis'},
        'legend': {'top': 4, 'type': 'scroll'},
        'grid': [
            {'left': 58, 'right': 24, 'top': 48, 'height': '38%'},
            {'left': 58, 'right': 24, 'top': '56%', 'height': '32%'},
        ],
        'xAxis': [
            {'type': 'value', 'min': 0.0, 'max': 1.0, 'gridIndex': 0, 'axisLabel': {'show': False}},
            {'type': 'value', 'min': 0.0, 'max': 1.0, 'gridIndex': 1, 'name': 'Asked win rate', 'nameLocation': 'middle', 'nameGap': 26},
        ],
        'yAxis': [
            {'type': 'value', 'name': 'BC win rate', 'min': 0.0, 'max': 0.70, 'gridIndex': 0},
            {'type': 'value', 'name': 'SQLite cache-hit rate', 'min': 0.0, 'max': 1.0, 'gridIndex': 1},
        ],
        'series': series,
    }
    tot_teams_s5 = sum(int(a.get('teams', 0)) for a in stage5_arms.values())
    tot_battles_s5 = sum(int(a.get('battles', 0)) for a in stage5_arms.values())
    return ec.write_chart(
        opt,
        fig_dir / 'stage5_bc_and_cache.html',
        title='Stage 5: 23-ask behaviour-cloning cross-judge grid and SQLite cache-hit rate',
        subtitle=f'23 asks (1/24 to 23/24) × 3 seeds × up to 64 legal teams ({tot_teams_s5:,} teams, {tot_battles_s5:,} battles) in shared matchup_regmb.sqlite',
        note='Cache-hit rate measures battles recalled from shared SQLite with zero new simulations.',
        height=540,
    )


def _write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines = ['# Ettin MDLM Five-Stage Evaluation Report', '']
    s2 = summary.get('stage2') or {}
    if s2:
        lines.extend(['## Stage 2: Unconstrained first-try legality (n = 256) & Gate A', ''])
        for arm_key, payload in s2.items():
            u = payload.get('unconstrained_256', payload)
            ftl = u.get('first_try_legal') or {}
            rate = ftl.get('rate')
            r_str = f'{float(rate):.1%}' if rate is not None else 'n/a'
            lines.append(f'- **{arm_reader(arm_key)}** (`{arm_key}`): {r_str} ({ftl.get("k")}/{ftl.get("n")}), Gate A passed: `{u.get("gate_a_passed")}`')
        lines.append('')
    s3 = summary.get('stage3') or {}
    if s3:
        lines.extend(['## Stage 3: 270-mask Mask Lab held-out infill', ''])
        for arm_key, payload in s3.items():
            ov = ((payload.get('mask_lab_270') or {}).get('summary') or {}).get('overall') or {}
            leg = ov.get('legal') or {}
            rate = leg.get('rate')
            r_str = f'{float(rate):.1%}' if rate is not None else 'n/a'
            lines.append(f'- **{arm_reader(arm_key)}** (`{arm_key}`): {r_str} ({leg.get("k")}/{leg.get("n")})')
        lines.append('')
    for title, key in (('## Stage 4: 8-ask Foul Play deterministic argmax', 'stage4'), ('## Stage 5: 23-ask behaviour-cloning cross-judge grid', 'stage5')):
        arms = (summary.get(key) or {}).get('arms') or {}
        if not arms:
            continue
        lines.extend([title, ''])
        for arm_key, a in arms.items():
            pk = a.get('peak_ask') or {}
            yc = a.get('yield_and_cache') or {}
            lines.append(
                f'- **{arm_reader(arm_key)}** (`{arm_key}`): {a.get("teams")} teams, {a.get("battles")} battles, '
                f'peak {pk.get("win", 0):.3f} at {pk.get("numerator")}/24, '
                f'pooled {(a.get("pooled") or {}).get("mean", 0):.3f}, '
                f'cap_hits={yc.get("cap_hits")}, cache_hit={yc.get("db_cache_hit_rate")}'
            )
        lines.append('')
    out_path.write_text('\n'.join(lines))


def build_report(
    *,
    raw_runs: dict[str, dict[str, Any]],
    stage2_by_arm: dict[str, dict[str, Any]],
    stage3_by_arm: dict[str, dict[str, Any]],
    stage4_cells_by_arm: dict[str, list[dict[str, Any]]],
    stage5_cells_by_arm: dict[str, list[dict[str, Any]]],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / 'figures'

    stage1 = eeval.summarize_stage1(raw_runs) if raw_runs else {}
    stage4_arms = {
        k: summarize_grid_arm(v, high_asks=HIGH_ASKS, keep_target=eeval.STAGE4_KEEP, max_tries=eeval.STAGE4_MAX_TRIES)
        for k, v in stage4_cells_by_arm.items() if v
    }
    stage5_arms = {
        k: summarize_grid_arm(v, high_asks=TOP_ASKS_BC, keep_target=eeval.STAGE5_KEEP, max_tries=eeval.STAGE5_MAX_TRIES)
        for k, v in stage5_cells_by_arm.items() if v
    }

    stage4_diffs: dict[str, Any] = {}
    base_key = 'net84_foul_play_ridge_214k_conf_notables'
    if base_key in stage4_arms:
        for arm_key, arm_sum in stage4_arms.items():
            if arm_key == base_key:
                continue
            stage4_diffs[f'{arm_key}_minus_{base_key}'] = {
                'pooled': diff_ci_bootstrap(arm_sum['_all_y'], stage4_arms[base_key]['_all_y']),
                'high_asks': diff_ci_bootstrap(arm_sum['_high_y'], stage4_arms[base_key]['_high_y']),
            }

    written_figs: list[Path] = []
    written_figs.extend(write_stage1_charts(raw_runs, fig_dir))
    for maybe in (
        write_stage3_chart(stage3_by_arm, fig_dir),
        write_stage4_chart(stage4_arms, fig_dir),
        write_stage5_chart(stage5_arms, fig_dir),
    ):
        if maybe is not None:
            written_figs.append(maybe)

    summary = _strip_private({
        'stage1': stage1,
        'stage2': stage2_by_arm,
        'stage3': stage3_by_arm,
        'stage4': {'arms': stage4_arms, 'comparisons_vs_conf_notables': stage4_diffs},
        'stage5': {'arms': stage5_arms},
        'figures': [str(p) for p in written_figs],
    })
    eckpt.atomic_write_json(out_dir / 'ettin_eval_summary.json', summary)
    _write_markdown_report(summary, out_dir / 'ettin_eval_report.md')
    return summary


def _parse_kv_list(items: Sequence[str] | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items or ():
        key, path_s = item.split('=', 1)
        out[key] = Path(path_s).expanduser()
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description='Generate reconciled Stage 1-5 report and ECharts figures (#504).')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--run', action='append', help='arm_key=/path/to/train_run.json')
    p.add_argument('--stage2', action='append', help='arm_key=/path/to/stage2.json')
    p.add_argument('--stage3', action='append', help='arm_key=/path/to/stage3_summary.json')
    p.add_argument('--stage4-state', action='append', help='arm_key=/path/to/stage4_state.json')
    p.add_argument('--stage5-state', action='append', help='arm_key=/path/to/stage5_state.json')
    args = p.parse_args(argv)

    raw_runs = {k: d for k, path in _parse_kv_list(args.run).items() if (d := _load_optional(path))}
    stage2 = {k: d for k, path in _parse_kv_list(args.stage2).items() if (d := _load_optional(path))}
    stage3 = {k: d for k, path in _parse_kv_list(args.stage3).items() if (d := _load_optional(path))}

    stage4_cells: dict[str, list[dict[str, Any]]] = {}
    for arm_key, path in _parse_kv_list(args.stage4_state).items():
        st = _load_optional(path)
        if st:
            cells = list((st.get('cells') or {}).values())
            matched = [c for c in cells if c.get('arm') == arm_key]
            if not matched:
                raise ValueError(f'Stage 4 state {path} contains no cells for arm {arm_key!r}')
            stage4_cells[arm_key] = matched

    stage5_cells: dict[str, list[dict[str, Any]]] = {}
    for arm_key, path in _parse_kv_list(args.stage5_state).items():
        st = _load_optional(path)
        if st:
            cells = list((st.get('cells') or {}).values())
            has_arm_field = any('arm' in c for c in cells)
            if has_arm_field:
                matched = [c for c in cells if c.get('arm') == arm_key]
                if not matched:
                    raise ValueError(f'Stage 5 state {path} contains no cells for arm {arm_key!r}')
                stage5_cells[arm_key] = matched
            else:
                stage5_cells[arm_key] = cells

    summary = build_report(
        raw_runs=raw_runs,
        stage2_by_arm=stage2,
        stage3_by_arm=stage3,
        stage4_cells_by_arm=stage4_cells,
        stage5_cells_by_arm=stage5_cells,
        out_dir=Path(args.out_dir),
    )
    print(f"REPORT_DONE | figures={len(summary['figures'])} -> {args.out_dir}", flush=True)


if __name__ == '__main__':
    main()
