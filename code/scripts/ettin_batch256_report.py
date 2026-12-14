"""Compare single-pass batch size 256 arms against batch size 128 control (#625) and emit ECharts figures.

Evaluates the pre-registered convergence, wall-clock, stability, and unguided random-order legality
parity bars in `code/docs/ettin-17m-batch256-scaling.md` and generates:
  - `batch256_summary.json` (authoritative reconciled metrics)
  - `batch256_summary.md` (result-first Markdown report)
  - `figures/batch256_val_loss_epoch_and_time.html`
  - `figures/batch256_unguided_legality_epoch_and_time.html`
  - `figures/batch256_rule_breaks_16_20.html`
  - `figures/batch256_rule_curves_1_20.html`
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pydantic import BaseModel, ConfigDict
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from echarts_chart import write_chart
from ettin_lr_sweep_report import (
    CURVE_RULES,
    mean_rule_shares,
    newcombe_diff_ci,
    pooled_legality,
    rule_shares_by_epoch,
)

VAL_EPOCH_TOL = 0.0020
VAL_WALL_TOL = 0.0015
BEST_ILLEGAL_TOL = 0.05
VAL_TIE_TOL = 0.0005
VRAM_CEILING_PCT = 85.0
PALETTE: tuple[str, ...] = ('#4f46e5', '#059669', '#d97706', '#dc2626', '#0891b2', '#7c3aed')


class ArmStyle(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    label: str
    color: str
    is_control: bool = False


KNOWN_STYLES: dict[str, ArmStyle] = {
    'enc_mdlm_full_17m_b128_lr3e4': ArmStyle(label='Control 3e-4, batch 128', color='#4f46e5', is_control=True),
    'enc_mdlm_full_17m_b256_lr3e4': ArmStyle(label='Matched 3e-4, batch 256', color='#d97706'),
    'enc_mdlm_full_17m_b256_lr424e4': ArmStyle(label='Sqrt-scaled 4.24e-4, batch 256', color='#059669'),
}


def _arm_style(run_name: str, fallback: str, idx: int, *, is_control: bool = False) -> ArmStyle:
    if run_name in KNOWN_STYLES:
        known = KNOWN_STYLES[run_name]
        return ArmStyle(label=known.label, color=known.color, is_control=is_control or known.is_control)
    clean_label = fallback.split(' (')[0].strip() if fallback else run_name
    return ArmStyle(label=clean_label or run_name, color=PALETTE[idx % len(PALETTE)], is_control=is_control)


def _curve_map(run_data: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(row['epoch']): row for row in (run_data.get('curves') or []) if row.get('epoch') is not None}


def _epoch_wall_seconds(row: dict[str, Any], *, exclude_guided: bool = False) -> float:
    if exclude_guided and row.get('train_seconds') is not None:
        return sum(
            float(row.get(k) or 0.0)
            for k in ('train_seconds', 'val_seconds', 'unguided_legality_seconds', 'probe_seconds', 'checkpoint_seconds')
        )
    return float(row.get('epoch_seconds') or 0.0)


def cumulative_wall_minutes(
    curves_by_ep: dict[int, dict[str, Any]],
    *,
    max_epoch: int = 20,
    exclude_guided: bool = False,
) -> dict[int, float]:
    """Cumulative training+eval wall-clock minutes for epochs `1..max_epoch` (excluding epoch-0 init eval)."""
    out: dict[int, float] = {}
    total_s = 0.0
    for ep in range(1, max_epoch + 1):
        row = curves_by_ep.get(ep)
        if row is None:
            continue
        total_s += _epoch_wall_seconds(row, exclude_guided=exclude_guided)
        out[ep] = total_s / 60.0
    return out


def interpolate_at_minutes(points: Sequence[tuple[float, float]], target_min: float) -> float | None:
    """Linearly interpolate a monotonically increasing `(minutes, metric)` curve at `target_min`."""
    if not points:
        return None
    ordered = sorted(points, key=lambda p: p[0])
    if target_min < ordered[0][0] - 1e-9 or target_min > ordered[-1][0] + 1e-9:
        return None
    for idx, (t_i, v_i) in enumerate(ordered):
        if math.isclose(t_i, target_min, abs_tol=1e-9):
            return float(v_i)
        if idx + 1 < len(ordered):
            t_j, v_j = ordered[idx + 1]
            if t_i <= target_min <= t_j and t_j > t_i:
                frac = (target_min - t_i) / (t_j - t_i)
                return float(v_i + frac * (v_j - v_i))
    return None


def _all_rules(loaded: Sequence[tuple[dict[str, Any], dict[int, dict[str, Any]]]]) -> list[str]:
    names: set[str] = set()
    for _, cmap in loaded:
        for row in cmap.values():
            rs = (row.get('unguided_legality') or {}).get('rule_shares')
            if isinstance(rs, dict):
                names.update(rs.keys())
    return sorted(names)


def _best_unguided_illegal(curves: dict[int, dict[str, Any]], max_epoch: int) -> tuple[float | None, int | None]:
    best_val: float | None = None
    best_ep: int | None = None
    for ep in range(1, max_epoch + 1):
        ill = ((curves.get(ep) or {}).get('unguided_legality') or {}).get('illegal_share')
        if ill is None:
            continue
        val = float(ill)
        if best_val is None or val < best_val:
            best_val = val
            best_ep = ep
    return best_val, best_ep


UNREADABLE_TOL = 0.02


def _stability_check(
    arm_data: dict[str, Any],
    curves: dict[int, dict[str, Any]],
    *,
    pool_start: int,
    max_epoch: int,
    control_mean_unreadable: float = 0.0,
) -> dict[str, Any]:
    cfg = arm_data.get('config') or {}
    g_batch = int(cfg.get('global_batch') or 0)
    m_batch = int(cfg.get('micro_batch') or 0)
    ep_rows = [curves[ep] for ep in range(1, max_epoch + 1) if ep in curves]
    pool_rows = [curves[ep] for ep in range(pool_start, max_epoch + 1) if ep in curves]
    all_finite = len(ep_rows) == max_epoch and all(
        math.isfinite(float(r['val_loss'])) and math.isfinite(float(r.get('train_loss', 0.0)))
        for r in ep_rows
    )
    max_copy = max(
        (float((r.get('unguided_legality') or {}).get('copied_share') or 0.0) for r in pool_rows),
        default=1.0,
    )
    unread_vals = [float((r.get('unguided_legality') or {}).get('unreadable_share') or 0.0) for r in pool_rows]
    max_unread = max(unread_vals, default=1.0)
    mean_unread = (sum(unread_vals) / len(unread_vals)) if unread_vals else 1.0
    unreadable_ok = mean_unread <= control_mean_unreadable + UNREADABLE_TOL
    peak_res_pct = max(
        (float(r.get('cuda_max_mem_reserved_pct') or 0.0) for r in ep_rows),
        default=0.0,
    )
    single_pass = g_batch > 0 and m_batch == g_batch
    vram_ok = peak_res_pct <= VRAM_CEILING_PCT
    stop_reason = str(arm_data.get('stop_reason') or '')
    passed = bool(
        all_finite
        and stop_reason != 'non_finite_loss'
        and max_copy == 0.0
        and unreadable_ok
        and single_pass
        and vram_ok
    )
    return {
        'passed': passed,
        'all_finite': all_finite,
        'single_pass': single_pass,
        'max_copied_share_pool': max_copy,
        'mean_unreadable_share_pool': round(mean_unread, 6),
        'max_unreadable_share_pool': max_unread,
        'unreadable_within_parity': unreadable_ok,
        'peak_reserved_vram_pct': round(peak_res_pct, 2),
        'vram_within_ceiling': vram_ok,
    }


def summarize_arm(
    arm_data: dict[str, Any],
    *,
    style: ArmStyle,
    control_curves: dict[int, dict[str, Any]],
    control_pooled: dict[str, Any],
    control_best_ill: float | None,
    control_val_at_match: float | None,
    control_mean_unreadable: float = 0.0,
    matched_wall_minutes: float,
    rules: Sequence[str],
    pool_start: int = 16,
    max_epoch: int = 20,
) -> dict[str, Any]:
    curves = _curve_map(arm_data)
    cfg = arm_data.get('config') or {}
    wall_min = cumulative_wall_minutes(curves, max_epoch=max_epoch)
    val_pts = [
        (wall_min[ep], float(curves[ep]['val_loss']))
        for ep in range(1, max_epoch + 1)
        if ep in wall_min and curves[ep].get('val_loss') is not None
    ]
    val_at_match = interpolate_at_minutes(val_pts, matched_wall_minutes)
    ep_row = curves.get(max_epoch) or {}
    val_end = None if ep_row.get('val_loss') is None else float(ep_row['val_loss'])
    ctrl_val_end = float(control_curves[max_epoch]['val_loss'])

    pooled = pooled_legality(curves, pool_start, max_epoch)
    if pooled['total'] > 0 and control_pooled['total'] > 0:
        diff, lo, hi = newcombe_diff_ci(
            pooled['legal'], pooled['total'], control_pooled['legal'], control_pooled['total']
        )
        leg_cmp = {'diff': diff, 'ci95': [lo, hi], 'no_clear_drop': bool(hi >= 0.0)}
    else:
        leg_cmp = {'diff': None, 'ci95': [None, None], 'no_clear_drop': False}

    best_ill, best_ill_ep = _best_unguided_illegal(curves, max_epoch)
    stability = _stability_check(
        arm_data, curves, pool_start=pool_start, max_epoch=max_epoch, control_mean_unreadable=control_mean_unreadable
    )

    val_ep_ok = val_end is not None and val_end <= ctrl_val_end + VAL_EPOCH_TOL
    val_wall_ok = (
        val_at_match is not None
        and control_val_at_match is not None
        and val_at_match <= control_val_at_match + VAL_WALL_TOL
    )
    best_ill_ok = (
        best_ill is not None
        and control_best_ill is not None
        and best_ill <= control_best_ill + BEST_ILLEGAL_TOL
    )
    val_parity = bool(val_ep_ok and val_wall_ok)
    leg_parity = bool(leg_cmp['no_clear_drop'] and best_ill_ok)
    ep_secs = [_epoch_wall_seconds(curves[ep]) for ep in range(2, max_epoch + 1) if ep in curves]
    steady_ep_s = (sum(ep_secs) / len(ep_secs)) if ep_secs else 0.0
    pool_ung = [
        (curves[ep].get('unguided_legality') or {})
        for ep in range(pool_start, max_epoch + 1)
        if ep in curves
    ]
    err_vals = [float(u['errors_per_team']) for u in pool_ung if u.get('errors_per_team') is not None]
    eff_vals = [float(u['effective_species']) for u in pool_ung if u.get('effective_species') is not None]
    lu_vals = [float(u['distinct_lineups']) for u in pool_ung if u.get('distinct_lineups') is not None]

    return {
        'run_name': str(arm_data.get('run_name') or ''),
        'reader_name': style.label,
        'is_control': style.is_control,
        'global_batch': int(cfg.get('global_batch') or 0),
        'micro_batch': int(cfg.get('micro_batch') or 0),
        'val_batch': int(cfg.get('val_batch') or 0),
        'legality_batch': int(cfg.get('legality_batch') or 0),
        'peak_lr': float(cfg.get('peak_lr') or 0.0),
        'warmup_steps': int(cfg.get('warmup_steps') or 0),
        'ema_decay': float(cfg.get('ema_decay') or 0.0),
        'stop_reason': str(arm_data.get('stop_reason') or ''),
        'stopped_epoch': int(arm_data.get('stopped_epoch') or max(curves, default=0)),
        'total_wall_minutes': round(wall_min.get(max_epoch, 0.0), 2),
        'steady_epoch_seconds': round(steady_ep_s, 1),
        'val_loss_at_end': val_end,
        'val_loss_delta_vs_control_end': None if val_end is None else val_end - ctrl_val_end,
        'val_loss_at_matched_wall': val_at_match,
        'val_loss_delta_vs_control_wall': (
            None if val_at_match is None or control_val_at_match is None else val_at_match - control_val_at_match
        ),
        'best_unguided_illegal_share': best_ill,
        'best_unguided_illegal_epoch': best_ill_ep,
        'mean_errors_per_team_pool': round(sum(err_vals) / len(err_vals), 3) if err_vals else None,
        'mean_effective_species_pool': round(sum(eff_vals) / len(eff_vals), 2) if eff_vals else None,
        'mean_distinct_lineups_pool': round(sum(lu_vals) / len(lu_vals), 2) if lu_vals else None,
        'pooled_legality': pooled,
        'legality_diff_vs_control': leg_cmp,
        'mean_rule_shares_pool': mean_rule_shares(curves, rules, pool_start, max_epoch),
        'rule_shares_by_epoch': rule_shares_by_epoch(curves, rules, 1, max_epoch),
        'stability': stability,
        'val_loss_epoch_parity_passed': bool(val_ep_ok),
        'val_loss_wall_parity_passed': bool(val_wall_ok),
        'val_loss_parity_passed': val_parity,
        'legality_parity_passed': leg_parity,
        'passes_all': bool(stability['passed'] and val_parity and leg_parity),
    }


def select_winner(summaries: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Apply pre-registered winner selection rule across passing non-control arms."""
    candidates = [a for a in summaries if not a['is_control'] and a['passes_all']]
    if not candidates:
        return None
    best_val = min(float(a['val_loss_at_end']) for a in candidates)
    near_best = [a for a in candidates if float(a['val_loss_at_end']) <= best_val + VAL_TIE_TOL]
    near_best.sort(
        key=lambda a: (
            1.0 - float(a['pooled_legality']['rate'] or 0.0),
            float(a['best_unguided_illegal_share'] if a['best_unguided_illegal_share'] is not None else 1.0),
            float(a['val_loss_at_end']),
        )
    )
    return near_best[0]


def _verdict_text(arm: dict[str, Any], winner_name: str | None) -> str:
    if arm['is_control']:
        return 'Control baseline'
    if arm['run_name'] == winner_name:
        return 'Passes parity (recommended default)'
    if arm['passes_all']:
        return 'Passes parity'
    fails: list[str] = []
    if not arm['stability']['passed']:
        fails.append('fails stability/VRAM')
    if not arm['val_loss_parity_passed']:
        if arm.get('val_loss_epoch_parity_passed') and not arm.get('val_loss_wall_parity_passed'):
            fails.append('clears ep-20 loss, narrowly misses raw wall-clock bar')
        else:
            fails.append('misses val-loss bar')
    if not arm['legality_parity_passed']:
        fails.append('loses legality parity')
    return '; '.join(fails).capitalize()


def _dual_panel_val_loss_option(
    loaded: Sequence[tuple[dict[str, Any], dict[int, dict[str, Any]], ArmStyle]],
    *,
    max_epoch: int,
    ctrl_val_end: float,
    matched_wall_min: float,
) -> dict[str, Any]:
    series: list[dict[str, Any]] = []
    all_vals: list[float] = []
    for _, cmap, style in loaded:
        wall = cumulative_wall_minutes(cmap, max_epoch=max_epoch)
        ep_pts = [
            [ep, round(float(cmap[ep]['val_loss']), 6)]
            for ep in range(1, max_epoch + 1)
            if ep in cmap and cmap[ep].get('val_loss') is not None
        ]
        tm_pts = [
            [round(wall[ep], 2), round(float(cmap[ep]['val_loss']), 6)]
            for ep in range(1, max_epoch + 1)
            if ep in wall and cmap[ep].get('val_loss') is not None
        ]
        all_vals.extend(p[1] for p in ep_pts)
        s_ep: dict[str, Any] = {
            'name': style.label,
            'type': 'line',
            'xAxisIndex': 0,
            'yAxisIndex': 0,
            'data': ep_pts,
            'emphasis': {'focus': 'series'},
            'symbolSize': 5,
            'lineStyle': {'width': 2.5},
            'itemStyle': {'color': style.color},
        }
        s_tm: dict[str, Any] = {
            'name': style.label,
            'type': 'line',
            'xAxisIndex': 1,
            'yAxisIndex': 1,
            'data': tm_pts,
            'emphasis': {'focus': 'series'},
            'symbolSize': 5,
            'lineStyle': {'width': 2.5},
            'itemStyle': {'color': style.color},
        }
        if style.is_control:
            bar = round(ctrl_val_end + VAL_EPOCH_TOL, 6)
            s_ep['markLine'] = {
                'silent': True,
                'symbol': 'none',
                'lineStyle': {'type': 'dashed', 'width': 1.4, 'color': '#dc2626'},
                'data': [{
                    'yAxis': bar,
                    'label': {'formatter': f'Parity bar ({bar:.4f})', 'position': 'insideEndTop', 'color': '#dc2626'},
                }],
            }
            s_tm['markLine'] = {
                'silent': True,
                'symbol': 'none',
                'lineStyle': {'type': 'dashed', 'width': 1.4, 'color': '#64748b'},
                'data': [{
                    'xAxis': round(matched_wall_min, 1),
                    'label': {'formatter': f'Matched time ({matched_wall_min:.1f} min)', 'position': 'insideEndTop'},
                }],
            }
        series.extend([s_ep, s_tm])

    y_min = round(max(0.0, min(all_vals, default=0.35) - 0.008), 3)
    y_max = round(max(all_vals, default=0.50) + 0.008, 3)
    return {
        'title': [
            {'text': 'Validation loss vs. epoch', 'left': '14%', 'top': 34, 'textStyle': {'fontSize': 12}},
            {'text': 'Validation loss vs. wall-clock minutes', 'left': '58%', 'top': 34, 'textStyle': {'fontSize': 12}},
        ],
        'tooltip': {'trigger': 'axis'},
        'legend': {'top': 4},
        'grid': [
            {'left': '9%', 'right': '55%', 'top': 72, 'bottom': 52},
            {'left': '56%', 'right': '4%', 'top': 72, 'bottom': 52},
        ],
        'xAxis': [
            {'type': 'value', 'gridIndex': 0, 'name': 'Epoch', 'nameLocation': 'middle', 'nameGap': 28, 'min': 1, 'max': max_epoch},
            {'type': 'value', 'gridIndex': 1, 'name': 'Cumulative wall-clock minutes', 'nameLocation': 'middle', 'nameGap': 28, 'min': 0},
        ],
        'yAxis': [
            {'type': 'value', 'gridIndex': 0, 'name': 'Validation loss', 'nameLocation': 'middle', 'nameGap': 48, 'min': y_min, 'max': y_max},
            {'type': 'value', 'gridIndex': 1, 'min': y_min, 'max': y_max},
        ],
        'series': series,
    }


def _dual_panel_legality_option(
    loaded: Sequence[tuple[dict[str, Any], dict[int, dict[str, Any]], ArmStyle]],
    *,
    pool_start: int,
    max_epoch: int,
) -> dict[str, Any]:
    series: list[dict[str, Any]] = []
    for _, cmap, style in loaded:
        wall = cumulative_wall_minutes(cmap, max_epoch=max_epoch)
        ep_pts = [
            [ep, round(float(src['illegal_share']) * 100.0, 2)]
            for ep in range(1, max_epoch + 1)
            if (row := cmap.get(ep)) is not None
            and (src := (row.get('unguided_legality') or {})).get('illegal_share') is not None
        ]
        tm_pts = [
            [round(wall[ep], 2), round(float(src['illegal_share']) * 100.0, 2)]
            for ep in range(1, max_epoch + 1)
            if ep in wall
            and (src := (cmap[ep].get('unguided_legality') or {})).get('illegal_share') is not None
        ]
        s_ep: dict[str, Any] = {
            'name': style.label,
            'type': 'line',
            'xAxisIndex': 0,
            'yAxisIndex': 0,
            'data': ep_pts,
            'emphasis': {'focus': 'series'},
            'symbolSize': 5,
            'lineStyle': {'width': 2.5},
            'itemStyle': {'color': style.color},
        }
        s_tm: dict[str, Any] = {
            'name': style.label,
            'type': 'line',
            'xAxisIndex': 1,
            'yAxisIndex': 1,
            'data': tm_pts,
            'emphasis': {'focus': 'series'},
            'symbolSize': 5,
            'lineStyle': {'width': 2.5},
            'itemStyle': {'color': style.color},
        }
        if style.is_control:
            s_ep['markArea'] = {
                'silent': True,
                'itemStyle': {'color': 'rgba(148, 163, 184, 0.14)'},
                'data': [[{'xAxis': pool_start, 'name': f'Pooled ep {pool_start}-{max_epoch}'}, {'xAxis': max_epoch}]],
            }
            s_ep['markLine'] = {
                'silent': True,
                'symbol': 'none',
                'lineStyle': {'type': 'dashed', 'width': 1.4, 'color': '#dc2626'},
                'data': [{'yAxis': 50.0, 'label': {'formatter': '50% illegal target', 'position': 'insideEndBottom', 'color': '#dc2626'}}],
            }
        series.extend([s_ep, s_tm])

    return {
        'title': [
            {'text': 'Illegal share vs. epoch (lower is better)', 'left': '10%', 'top': 34, 'textStyle': {'fontSize': 12}},
            {'text': 'Illegal share vs. wall-clock minutes', 'left': '58%', 'top': 34, 'textStyle': {'fontSize': 12}},
        ],
        'tooltip': {'trigger': 'axis'},
        'legend': {'top': 4},
        'grid': [
            {'left': '9%', 'right': '55%', 'top': 78, 'bottom': 52},
            {'left': '56%', 'right': '4%', 'top': 78, 'bottom': 52},
        ],
        'xAxis': [
            {'type': 'value', 'gridIndex': 0, 'name': 'Epoch', 'nameLocation': 'middle', 'nameGap': 28, 'min': 1, 'max': max_epoch},
            {'type': 'value', 'gridIndex': 1, 'name': 'Cumulative wall-clock minutes', 'nameLocation': 'middle', 'nameGap': 28, 'min': 0},
        ],
        'yAxis': [
            {'type': 'value', 'gridIndex': 0, 'name': 'Illegal teams (%)', 'nameLocation': 'middle', 'nameGap': 44, 'min': 40, 'max': 102},
            {'type': 'value', 'gridIndex': 1, 'min': 40, 'max': 102},
        ],
        'series': series,
    }


def _active_rules_sorted(summaries: Sequence[dict[str, Any]], min_share: float = 0.01) -> list[str]:
    max_by_rule: dict[str, float] = {}
    for summ in summaries:
        for rule, share in (summ.get('mean_rule_shares_pool') or {}).items():
            if share is not None:
                max_by_rule[rule] = max(max_by_rule.get(rule, 0.0), float(share))
    chosen = [r for r, v in sorted(max_by_rule.items(), key=lambda kv: (-kv[1], kv[0])) if v >= min_share]
    return chosen or list(CURVE_RULES)


def _rule_breaks_option(
    summaries: Sequence[dict[str, Any]],
    styles: Sequence[ArmStyle],
    active_rules: Sequence[str],
) -> dict[str, Any]:
    series = []
    for summ, style in zip(summaries, styles, strict=True):
        vals = [
            round(float(summ['mean_rule_shares_pool'][r]) * 100.0, 1)
            if summ['mean_rule_shares_pool'].get(r) is not None
            else 0.0
            for r in active_rules
        ]
        series.append({
            'name': style.label,
            'type': 'bar',
            'data': vals,
            'emphasis': {'focus': 'series'},
            'itemStyle': {'color': style.color},
        })
    return {
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'shadow'}},
        'legend': {'top': 6},
        'grid': {'left': 68, 'right': 24, 'top': 52, 'bottom': 110},
        'xAxis': {'type': 'category', 'data': list(active_rules), 'axisLabel': {'rotate': 22, 'interval': 0}},
        'yAxis': {'type': 'value', 'name': 'Mean violation share (%)', 'nameLocation': 'middle', 'nameGap': 44, 'min': 0},
        'series': series,
    }


def _rule_curves_option(
    summaries: Sequence[dict[str, Any]],
    styles: Sequence[ArmStyle],
    panel_rules: Sequence[str],
    *,
    max_epoch: int,
) -> dict[str, Any]:
    grids: list[dict[str, Any]] = []
    x_axes: list[dict[str, Any]] = []
    y_axes: list[dict[str, Any]] = []
    titles: list[dict[str, Any]] = []
    series: list[dict[str, Any]] = []
    n_cols = 3
    for idx, rule in enumerate(panel_rules[:6]):
        row_i, col_i = divmod(idx, n_cols)
        left_pct = 8 + col_i * 31
        top_pct = 13 + row_i * 45
        grids.append({'left': f'{left_pct}%', 'top': f'{top_pct}%', 'width': '24%', 'height': '32%'})
        titles.append({'text': rule, 'left': f'{left_pct}%', 'top': f'{top_pct - 6}%', 'textStyle': {'fontSize': 11}})
        x_axes.append({'type': 'value', 'gridIndex': idx, 'min': 1, 'max': max_epoch, 'interval': 5})
        y_axes.append({'type': 'value', 'gridIndex': idx, 'min': 0, 'max': 100, 'axisLabel': {'formatter': '{value}%'}})
        for summ, style in zip(summaries, styles, strict=True):
            per_ep = (summ.get('rule_shares_by_epoch') or {}).get(rule) or {}
            pts = [
                [ep, round(float(per_ep[ep]) * 100.0, 1)]
                for ep in range(1, max_epoch + 1)
                if per_ep.get(ep) is not None
            ]
            series.append({
                'name': style.label,
                'type': 'line',
                'xAxisIndex': idx,
                'yAxisIndex': idx,
                'data': pts,
                'emphasis': {'focus': 'series'},
                'symbolSize': 4,
                'lineStyle': {'width': 2.0},
                'itemStyle': {'color': style.color},
            })
    return {
        'title': titles,
        'tooltip': {'trigger': 'axis'},
        'legend': {'top': 4},
        'grid': grids,
        'xAxis': x_axes,
        'yAxis': y_axes,
        'series': series,
    }


def _format_markdown(report: dict[str, Any]) -> str:
    winner = report.get('winner_reader_name')
    lead = (
        f'**Winner:** `{winner}` (`{report["winner_run_name"]}`) clears all parity bars.'
        if winner
        else '**No batch-size-256 arm passed all pre-registered parity bars.**'
    )
    lines = [
        f'## Single-pass batch size 256 scaling screen (epochs 1–{report["max_epoch"]}, #625)',
        '',
        lead,
        '',
        f"Parity bars: epoch-{report['max_epoch']} validation loss `<= {report['control_val_loss_end'] + VAL_EPOCH_TOL:.4f}` "
        f"(control `{report['control_val_loss_end']:.4f}` + `{VAL_EPOCH_TOL:.4f}`), "
        f"matched-wall-clock (`{report['matched_wall_minutes']:.1f}` min) validation loss `<= {report['control_val_loss_wall'] + VAL_WALL_TOL:.4f}`, "
        f"Newcombe 95% CI upper bound `>= 0` on pooled epochs `{report['pool_start']}–{report['max_epoch']}` unguided legality, "
        f"and best-epoch unguided illegal share within `+5.0 pp` of control.",
        '',
        '| Arm | Batch (step) | Peak LR / Warmup / EMA | Steady s/ep | Total min | Val loss @ ep 20 (Δ) | Val loss @ matched time (Δ) | Pooled legal ep 16–20 (Δ 95% CI) | Best unguided illegal (ep) | Peak reserved GPU | Outcome |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for arm in report['arms']:
        vl = 'n/a' if arm['val_loss_at_end'] is None else f"{arm['val_loss_at_end']:.4f} ({arm['val_loss_delta_vs_control_end']:+.4f})"
        vw = 'n/a' if arm['val_loss_at_matched_wall'] is None else f"{arm['val_loss_at_matched_wall']:.4f} ({arm['val_loss_delta_vs_control_wall']:+.4f})"
        pl = arm['pooled_legality']
        dc = arm['legality_diff_vs_control']
        pl_s = (
            'n/a'
            if pl['rate'] is None
            else f"{pl['legal']}/{pl['total']} ({pl['rate'] * 100:.1f}%, {dc['diff'] * 100:+.1f} pp [{dc['ci95'][0] * 100:+.1f}, {dc['ci95'][1] * 100:+.1f}])"
        )
        bi = (
            'n/a'
            if arm['best_unguided_illegal_share'] is None
            else f"{arm['best_unguided_illegal_share'] * 100:.1f}% (ep {arm['best_unguided_illegal_epoch']})"
        )
        lines.append(
            f"| {arm['reader_name']} | `{arm['global_batch']}` (`{arm['micro_batch']}`) | "
            f"`{arm['peak_lr']:.2e}` / `{arm['warmup_steps']}` / `{arm['ema_decay']}` | "
            f"{arm['steady_epoch_seconds']:.1f} | {arm['total_wall_minutes']:.1f} | "
            f"{vl} | {vw} | {pl_s} | {bi} | {arm['stability']['peak_reserved_vram_pct']:.1f}% | "
            f"{_verdict_text(arm, report.get('winner_run_name'))} |"
        )
    return '\n'.join(lines) + '\n'


def build_report(
    arm_paths: Sequence[Path],
    *,
    control_path: Path,
    out_dir: Path,
    pool_start: int = 16,
    max_epoch: int = 20,
) -> dict[str, Any]:
    ctrl_data = json.loads(Path(control_path).read_text())
    ctrl_curves = _curve_map(ctrl_data)
    ctrl_style = _arm_style(
        str(ctrl_data.get('run_name') or ''), str(ctrl_data.get('reader_name') or ''), 0, is_control=True
    )
    loaded: list[tuple[dict[str, Any], dict[int, dict[str, Any]], ArmStyle]] = [(ctrl_data, ctrl_curves, ctrl_style)]
    for idx, path in enumerate(arm_paths, start=1):
        d = json.loads(Path(path).read_text())
        style = _arm_style(str(d.get('run_name') or ''), str(d.get('reader_name') or ''), idx)
        loaded.append((d, _curve_map(d), style))

    wall_totals = [
        cumulative_wall_minutes(cmap, max_epoch=max_epoch).get(max_epoch, 0.0)
        for _, cmap, _ in loaded
    ]
    matched_wall_min = min(t for t in wall_totals if t > 0.0)
    ctrl_wall = cumulative_wall_minutes(ctrl_curves, max_epoch=max_epoch)
    ctrl_val_pts = [
        (ctrl_wall[ep], float(ctrl_curves[ep]['val_loss']))
        for ep in range(1, max_epoch + 1)
        if ep in ctrl_wall and ctrl_curves[ep].get('val_loss') is not None
    ]
    ctrl_val_at_match = interpolate_at_minutes(ctrl_val_pts, matched_wall_min)
    ctrl_pooled = pooled_legality(ctrl_curves, pool_start, max_epoch)
    ctrl_best_ill, _ = _best_unguided_illegal(ctrl_curves, max_epoch)
    ctrl_unread_vals = [
        float((ctrl_curves[ep].get('unguided_legality') or {}).get('unreadable_share') or 0.0)
        for ep in range(pool_start, max_epoch + 1)
        if ep in ctrl_curves
    ]
    ctrl_mean_unreadable = (sum(ctrl_unread_vals) / len(ctrl_unread_vals)) if ctrl_unread_vals else 0.0

    rules = _all_rules([(d, c) for d, c, _ in loaded])
    summaries = [
        summarize_arm(
            d,
            style=style,
            control_curves=ctrl_curves,
            control_pooled=ctrl_pooled,
            control_best_ill=ctrl_best_ill,
            control_val_at_match=ctrl_val_at_match,
            control_mean_unreadable=ctrl_mean_unreadable,
            matched_wall_minutes=matched_wall_min,
            rules=rules,
            pool_start=pool_start,
            max_epoch=max_epoch,
        )
        for d, _, style in loaded
    ]
    winner = select_winner(summaries)
    active_rules = _active_rules_sorted(summaries, min_share=0.01)
    panel_rules = [r for r in active_rules[:6]] or [r for r in CURVE_RULES if r in rules]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / 'figures'
    styles = [s for _, _, s in loaded]
    ctrl_val_end = float(ctrl_curves[max_epoch]['val_loss'])

    write_chart(
        _dual_panel_val_loss_option(
            loaded, max_epoch=max_epoch, ctrl_val_end=ctrl_val_end, matched_wall_min=matched_wall_min
        ),
        fig_dir / 'batch256_val_loss_epoch_and_time.html',
        title='Pretrained Ettin 17M deterministic validation loss: batch size 256 vs. 128',
        subtitle='8-stratum fixed-t validation on 3,344 clean rows (all-global WSD constant trunk, Modal NVIDIA L4).',
        note=f'Left: vs. epoch (red dashed line = parity bar {ctrl_val_end + VAL_EPOCH_TOL:.4f}). Right: vs. cumulative wall-clock minutes (vertical dashed line = matched time {matched_wall_min:.1f} min).',
        height=460,
    )
    write_chart(
        _dual_panel_legality_option(loaded, pool_start=pool_start, max_epoch=max_epoch),
        fig_dir / 'batch256_unguided_legality_epoch_and_time.html',
        title='Pretrained Ettin 17M unguided random-order illegal share: batch size 256 vs. 128',
        subtitle='64 unconstrained blank-canvas teams/epoch (no target win rate, guidance 1.0, 324 passes, random order, seed 12345).',
        note=f'Shaded window marks pooled epochs {pool_start}–{max_epoch} (320 teams/arm) used for the Newcombe 95% CI legality parity bar.',
        height=460,
    )
    write_chart(
        _rule_breaks_option(summaries, styles, active_rules),
        fig_dir / 'batch256_rule_breaks_16_20.html',
        title=f'Active unguided rule-breaking shares in epochs {pool_start}–{max_epoch}: batch size 256 vs. 128',
        subtitle='Mean share of unconstrained unguided teams violating each rule with >= 1% violations in any arm.',
    )
    write_chart(
        _rule_curves_option(summaries, styles, panel_rules, max_epoch=max_epoch),
        fig_dir / 'batch256_rule_curves_1_20.html',
        title=f'Unguided rule-breaking log over training (epochs 1–{max_epoch}): batch size 256 vs. 128',
        subtitle='Per-epoch share of unconstrained unguided teams breaking each of the six most frequent rules (64 draws/epoch).',
        height=560,
    )

    report: dict[str, Any] = {
        'pool_start': pool_start,
        'max_epoch': max_epoch,
        'matched_wall_minutes': round(matched_wall_min, 2),
        'control_val_loss_end': ctrl_val_end,
        'control_val_loss_wall': ctrl_val_at_match,
        'control_pooled_legal': ctrl_pooled['legal'],
        'control_pooled_total': ctrl_pooled['total'],
        'control_best_unguided_illegal_share': ctrl_best_ill,
        'active_rules': active_rules,
        'arms': summaries,
        'passing_arms': [a['run_name'] for a in summaries if not a['is_control'] and a['passes_all']],
        'winner_run_name': None if winner is None else winner['run_name'],
        'winner_reader_name': None if winner is None else winner['reader_name'],
    }
    (out_dir / 'batch256_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    (out_dir / 'batch256_summary.md').write_text(_format_markdown(report))
    return report


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description='Compare batch size 256 arms against batch size 128 control (#625).')
    p.add_argument('--control', type=Path, required=True, help='Authoritative JSON for batch-128 control arm')
    p.add_argument('--arms', type=Path, nargs='+', required=True, help='Authoritative JSONs for batch-256 arms')
    p.add_argument('--out-dir', type=Path, required=True, help='Output directory for summary JSON/MD and ECharts HTMLs')
    p.add_argument('--pool-start', type=int, default=16)
    p.add_argument('--max-epoch', type=int, default=20)
    args = p.parse_args(argv)
    report = build_report(
        args.arms,
        control_path=args.control,
        out_dir=args.out_dir,
        pool_start=args.pool_start,
        max_epoch=args.max_epoch,
    )
    print(_format_markdown(report))


if __name__ == '__main__':
    main()
