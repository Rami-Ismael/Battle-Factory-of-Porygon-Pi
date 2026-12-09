"""Compare Ettin 17M learning-rate arms (5e-4, 1e-3) against 3e-4 control (#547) and emit ECharts figures."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import ettin_mdlm_launch as elaunch
from echarts_chart import write_chart
from ettin_mdlm_eval import wilson_ci as _eval_wilson_ci

DEFAULT_CONTROL_JSON = Path(__file__).resolve().parents[1] / 'data/ettin_17m_control_curve.json'
CURVE_RULES: tuple[str, ...] = (
    'Stat Points over 66',
    'a name Showdown does not know',
    'item used more than once',
    'not a Reg M-B item',
    'species used more than once',
    "move the species can't learn",
)


@dataclass(frozen=True)
class ArmMeta:
    label: str
    color: str
    is_control: bool = False


ARM_META: dict[str, ArmMeta] = {
    'enc_mdlm_full_17m': ArmMeta('Peak 3e-4, floor 3e-5 (control)', '#4f46e5', is_control=True),
    'enc_mdlm_full_17m_lr5e4': ArmMeta('Peak 5e-4, floor 5e-5', '#059669'),
    'enc_mdlm_full_17m_lr1e3': ArmMeta('Peak 1e-3, floor 1e-4', '#d97706'),
}


def _arm_meta(run_name: str, fallback_label: str) -> ArmMeta:
    return ARM_META.get(run_name, ArmMeta(fallback_label or run_name, '#64748b'))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval `(lo, hi)` delegating to `ettin_mdlm_eval.wilson_ci`."""
    res = _eval_wilson_ci(k, n, z=z)
    if res['lo'] is None or res['hi'] is None:
        return (0.0, 0.0)
    return (float(res['lo']), float(res['hi']))


def newcombe_diff_ci(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Newcombe hybrid-score 95% CI for difference `p1 - p2` (arm minus control)."""
    l1, u1 = wilson_ci(k1, n1)
    l2, u2 = wilson_ci(k2, n2)
    p1 = (k1 / n1) if n1 > 0 else 0.0
    p2 = (k2 / n2) if n2 > 0 else 0.0
    diff = p1 - p2
    lo = diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (diff, lo, hi)


def _curve_map(run_data: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(row['epoch']): row for row in (run_data.get('curves') or []) if row.get('epoch') is not None}


def _all_rules(loaded: Sequence[tuple[dict[str, Any], dict[int, dict[str, Any]]]]) -> list[str]:
    names: set[str] = set()
    for _, cmap in loaded:
        stream = elaunch.primary_legality_stream(list(cmap.values()))
        for row in cmap.values():
            rs = elaunch.curve_legality_block(row, stream).get('rule_shares')
            if isinstance(rs, dict):
                names.update(rs.keys())
    return sorted(names)


def _legal_count_for_row(row: dict[str, Any], *, stream: str = 'guided') -> tuple[int, int]:
    eff_stream = 'unguided' if stream == 'unguided' else 'guided'
    src = elaunch.curve_legality_block(row, eff_stream)
    n = int(src.get('legality_teams') or 64)
    if src.get('legal_count') is not None:
        return int(src['legal_count']), n
    ill = src.get('illegal_share')
    if ill is None:
        return 0, 0
    return round((1.0 - float(ill)) * n), n


def pooled_legality(curves_by_ep: dict[int, dict[str, Any]], start_ep: int = 16, end_ep: int = 20) -> dict[str, Any]:
    """Pool legal team counts across `[start_ep, end_ep]` inclusive."""
    stream = elaunch.primary_legality_stream(list(curves_by_ep.values()))
    legal = 0
    total = 0
    epochs_present: list[int] = []
    for ep in range(start_ep, end_ep + 1):
        row = curves_by_ep.get(ep)
        if row is None:
            continue
        k, n = _legal_count_for_row(row, stream=stream)
        if n > 0:
            legal += k
            total += n
            epochs_present.append(ep)
    rate = (legal / total) if total > 0 else None
    ci = wilson_ci(legal, total) if total > 0 else (None, None)
    return {'epochs': epochs_present, 'legal': legal, 'total': total, 'rate': rate, 'ci95': list(ci)}


def mean_rule_shares(
    curves_by_ep: dict[int, dict[str, Any]],
    rules: Sequence[str],
    start_ep: int = 16,
    end_ep: int = 20,
) -> dict[str, float | None]:
    """Mean per-rule violation share across `[start_ep, end_ep]` for every rule."""
    stream = elaunch.primary_legality_stream(list(curves_by_ep.values()))
    out: dict[str, float | None] = {}
    for rule in rules:
        vals = [
            float(rs[rule])
            for ep in range(start_ep, end_ep + 1)
            if (row := curves_by_ep.get(ep)) is not None
            and isinstance((rs := elaunch.curve_legality_block(row, stream).get('rule_shares')), dict)
            and rs.get(rule) is not None
        ]
        out[rule] = (sum(vals) / len(vals)) if vals else None
    return out


def rule_shares_by_epoch(
    curves_by_ep: dict[int, dict[str, Any]],
    rules: Sequence[str],
    start_ep: int = 1,
    end_ep: int = 20,
) -> dict[str, dict[int, float | None]]:
    """Per-epoch rule violation shares across `[start_ep, end_ep]` for every rule."""
    stream = elaunch.primary_legality_stream(list(curves_by_ep.values()))
    out: dict[str, dict[int, float | None]] = {}
    for rule in rules:
        per_ep: dict[int, float | None] = {}
        for ep in range(start_ep, end_ep + 1):
            row = curves_by_ep.get(ep)
            rs = elaunch.curve_legality_block(row, stream).get('rule_shares') if isinstance(row, dict) else None
            val = rs.get(rule) if isinstance(rs, dict) else None
            per_ep[ep] = None if val is None else float(val)
        out[rule] = per_ep
    return out


def _legality_comparison(pooled: dict[str, Any], control_pooled: dict[str, Any]) -> dict[str, Any]:
    if pooled['total'] <= 0 or control_pooled['total'] <= 0:
        return {'diff': None, 'ci95': [None, None], 'no_clear_drop': False}
    diff, lo, hi = newcombe_diff_ci(pooled['legal'], pooled['total'], control_pooled['legal'], control_pooled['total'])
    return {
        'diff': diff,
        'ci95': [lo, hi],
        'no_clear_drop': bool(hi >= 0.0 and len(pooled['epochs']) == 5),
    }


def _verdict_text(arm: dict[str, Any]) -> str:
    if _arm_meta(arm['run_name'], arm['reader_name']).is_control:
        return 'Control baseline'
    val_ok = bool(arm['val_loss_passed'])
    leg_ok = bool(arm['legality_diff_vs_control']['no_clear_drop'])
    diff = arm['legality_diff_vs_control']['diff']
    if val_ok and leg_ok:
        return 'Clears loss bar, holds legality'
    if val_ok:
        return 'Clears loss bar, loses legality'
    if not leg_ok:
        return 'Misses loss bar, loses legality'
    if diff is not None and diff < 0:
        return 'Misses loss bar, trails legality'
    return 'Misses loss bar, holds legality'


def summarize_arm(
    arm_data: dict[str, Any],
    *,
    control_curves: dict[int, dict[str, Any]],
    control_pooled: dict[str, Any],
    rules: Sequence[str],
    screen_epoch: int = 20,
    target_control_epoch: int = 30,
) -> dict[str, Any]:
    """Evaluate one arm against `#547`'s epoch-20 validation loss, epochs 16-20 legality, and per-epoch rule log."""
    curves = _curve_map(arm_data)
    ep_row = curves.get(screen_epoch, {})
    last_ep = max(curves, default=0)
    ctrl_ep20 = float(control_curves[screen_epoch]['val_loss'])
    ctrl_ep30 = float(control_curves[target_control_epoch]['val_loss'])

    raw_val = ep_row.get('val_loss')
    val_at_screen = None if raw_val is None else float(raw_val)
    val_pass = bool(val_at_screen is not None and val_at_screen <= ctrl_ep30)
    pooled = pooled_legality(curves, 16, screen_epoch)
    leg_cmp = _legality_comparison(pooled, control_pooled)
    cfg = arm_data.get('config') or {}
    run_name = str(arm_data.get('run_name') or '')

    return {
        'run_name': run_name,
        'reader_name': str(arm_data.get('reader_name') or run_name),
        'peak_lr': float(cfg.get('peak_lr', 0.0)),
        'min_lr': float(cfg.get('min_lr', 0.0)),
        'stop_reason': str(arm_data.get('stop_reason') or ''),
        'stopped_epoch': int(arm_data.get('stopped_epoch', last_ep)),
        'best_epoch': arm_data.get('best_epoch'),
        'best_val_loss': arm_data.get('best_val_loss'),
        'val_loss_at_20': val_at_screen,
        'val_loss_delta_vs_control_20': None if val_at_screen is None else val_at_screen - ctrl_ep20,
        'val_loss_delta_vs_pass_bar': None if val_at_screen is None else val_at_screen - ctrl_ep30,
        'val_loss_passed': val_pass,
        'last_epoch_val_loss': curves.get(last_ep, {}).get('val_loss'),
        'pooled_legality_16_20': pooled,
        'legality_diff_vs_control': leg_cmp,
        'mean_rule_shares_16_20': mean_rule_shares(curves, rules, 16, screen_epoch),
        'rule_shares_by_epoch': rule_shares_by_epoch(curves, rules, 1, screen_epoch),
        'passes_screen': bool(val_pass and leg_cmp['no_clear_drop']),
    }


def _val_loss_option(
    arms: list[tuple[dict[str, Any], dict[int, dict[str, Any]]]],
    ctrl_ep20: float,
    ctrl_ep30: float,
) -> dict[str, Any]:
    series: list[dict[str, Any]] = []
    for arm_data, cmap in arms:
        run_name = str(arm_data.get('run_name', ''))
        meta = _arm_meta(run_name, str(arm_data.get('reader_name') or run_name))
        pts = [
            [ep, round(float(cmap[ep]['val_loss']), 6)]
            for ep in range(1, 21)
            if ep in cmap and cmap[ep].get('val_loss') is not None
        ]
        s: dict[str, Any] = {
            'name': meta.label,
            'type': 'line',
            'data': pts,
            'emphasis': {'focus': 'series'},
            'symbolSize': 6,
            'lineStyle': {'width': 2.5},
            'itemStyle': {'color': meta.color},
        }
        if meta.is_control:
            s['markLine'] = {
                'silent': True,
                'symbol': 'none',
                'lineStyle': {'type': 'dashed', 'width': 1.4},
                'data': [
                    {
                        'yAxis': ctrl_ep20,
                        'name': 'Control ep 20',
                        'label': {'formatter': f'Control ep 20 ({ctrl_ep20:.4f})', 'position': 'insideStartTop'},
                    },
                    {
                        'yAxis': ctrl_ep30,
                        'name': 'Pass bar',
                        'lineStyle': {'color': '#dc2626', 'type': 'dashed', 'width': 1.6},
                        'label': {
                            'formatter': f'Pass bar = control ep 30 ({ctrl_ep30:.4f})',
                            'position': 'insideStartBottom',
                            'color': '#dc2626',
                        },
                    },
                ],
            }
        series.append(s)
    return {
        'tooltip': {'trigger': 'axis'},
        'legend': {'top': 6},
        'grid': {'left': 74, 'right': 28, 'top': 52, 'bottom': 48},
        'xAxis': {
            'type': 'value', 'name': 'Epoch (80-epoch cosine schedule)',
            'nameLocation': 'middle', 'nameGap': 28, 'min': 1, 'max': 20,
        },
        'yAxis': {
            'type': 'value', 'name': 'Validation loss',
            'nameLocation': 'middle', 'nameGap': 52, 'min': 0.292, 'max': 0.435,
        },
        'series': series,
    }


def _legality_option(arms: list[tuple[dict[str, Any], dict[int, dict[str, Any]]]]) -> dict[str, Any]:
    series: list[dict[str, Any]] = []
    for arm_data, cmap in arms:
        run_name = str(arm_data.get('run_name', ''))
        meta = _arm_meta(run_name, str(arm_data.get('reader_name') or run_name))
        stream = elaunch.primary_legality_stream(list(cmap.values()))
        pts = [
            [ep, round((1.0 - float(src['illegal_share'])) * 100.0, 2)]
            for ep in range(1, 21)
            if (row := cmap.get(ep)) is not None
            and (src := elaunch.curve_legality_block(row, stream)).get('illegal_share') is not None
        ]
        s: dict[str, Any] = {
            'name': f'{meta.label} (unguided)' if stream == 'unguided' else meta.label,
            'type': 'line',
            'data': pts,
            'emphasis': {'focus': 'series'},
            'symbolSize': 6,
            'lineStyle': {'width': 2.5},
            'itemStyle': {'color': meta.color},
        }
        if meta.is_control:
            s['markArea'] = {
                'silent': True,
                'itemStyle': {'color': 'rgba(148, 163, 184, 0.14)'},
                'data': [[{'xAxis': 16, 'name': 'Pooled ep 16–20'}, {'xAxis': 20}]],
            }
            s['markLine'] = {
                'silent': True,
                'symbol': 'none',
                'lineStyle': {'type': 'dashed', 'width': 1.4, 'color': '#dc2626'},
                'data': [{
                    'yAxis': 50.0,
                    'label': {'formatter': '50% legal, needed before battles', 'position': 'insideStartBottom', 'color': '#dc2626'},
                }],
            }
        series.append(s)
    return {
        'tooltip': {'trigger': 'axis'},
        'legend': {'top': 6},
        'grid': {'left': 68, 'right': 28, 'top': 52, 'bottom': 48},
        'xAxis': {'type': 'value', 'name': 'Epoch', 'nameLocation': 'middle', 'nameGap': 28, 'min': 1, 'max': 20},
        'yAxis': {'type': 'value', 'name': 'Legal teams (%)', 'nameLocation': 'middle', 'nameGap': 44, 'min': 0, 'max': 55},
        'series': series,
    }


def _active_rules_sorted(summaries: Sequence[dict[str, Any]], min_share: float = 0.01) -> list[str]:
    max_by_rule: dict[str, float] = {}
    for summ in summaries:
        for rule, share in (summ.get('mean_rule_shares_16_20') or {}).items():
            if share is not None:
                max_by_rule[rule] = max(max_by_rule.get(rule, 0.0), float(share))
    chosen = [r for r, v in sorted(max_by_rule.items(), key=lambda kv: (-kv[1], kv[0])) if v >= min_share]
    return chosen or list(CURVE_RULES)


def _rule_breaks_option(summaries: list[dict[str, Any]], active_rules: Sequence[str]) -> dict[str, Any]:
    series: list[dict[str, Any]] = []
    for summ in summaries:
        meta = _arm_meta(summ['run_name'], summ['reader_name'])
        vals = [
            round(float(summ['mean_rule_shares_16_20'][r]) * 100.0, 1)
            if summ['mean_rule_shares_16_20'].get(r) is not None
            else 0.0
            for r in active_rules
        ]
        series.append({
            'name': meta.label,
            'type': 'bar',
            'data': vals,
            'emphasis': {'focus': 'series'},
            'itemStyle': {'color': meta.color},
        })
    return {
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'shadow'}},
        'legend': {'top': 6},
        'grid': {'left': 68, 'right': 24, 'top': 52, 'bottom': 102},
        'xAxis': {'type': 'category', 'data': list(active_rules), 'axisLabel': {'rotate': 20, 'interval': 0}},
        'yAxis': {'type': 'value', 'name': 'Mean violation share (%)', 'nameLocation': 'middle', 'nameGap': 44, 'min': 0},
        'series': series,
    }


def _rule_curves_option(summaries: list[dict[str, Any]], panel_rules: Sequence[str]) -> dict[str, Any]:
    """2x3 multi-grid showing per-epoch rule-breaking percentages over epochs 1 to 20."""
    grids: list[dict[str, Any]] = []
    x_axes: list[dict[str, Any]] = []
    y_axes: list[dict[str, Any]] = []
    titles: list[dict[str, Any]] = []
    series: list[dict[str, Any]] = []
    n_cols = 3
    for idx, rule in enumerate(panel_rules[:6]):
        row_i, col_i = divmod(idx, n_cols)
        left_pct = 6 + col_i * 32
        top_pct = 13 + row_i * 45
        grids.append({'left': f'{left_pct}%', 'top': f'{top_pct}%', 'width': '26%', 'height': '32%'})
        titles.append({'text': rule, 'left': f'{left_pct}%', 'top': f'{top_pct - 6}%', 'textStyle': {'fontSize': 12}})
        x_axes.append({'type': 'value', 'gridIndex': idx, 'min': 1, 'max': 20, 'interval': 5})
        y_axes.append({'type': 'value', 'gridIndex': idx, 'min': 0, 'max': 100, 'axisLabel': {'formatter': '{value}%'}})
        for summ in summaries:
            meta = _arm_meta(summ['run_name'], summ['reader_name'])
            per_ep = (summ.get('rule_shares_by_epoch') or {}).get(rule) or {}
            pts = [
                [ep, round(float(per_ep[ep]) * 100.0, 1)]
                for ep in range(1, 21)
                if per_ep.get(ep) is not None
            ]
            series.append({
                'name': meta.label,
                'type': 'line',
                'xAxisIndex': idx,
                'yAxisIndex': idx,
                'data': pts,
                'emphasis': {'focus': 'series'},
                'symbolSize': 4,
                'lineStyle': {'width': 2.0},
                'itemStyle': {'color': meta.color},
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
    ctrl_pct = 100.0 * report['control_ep16_20_legal'] / max(report['control_ep16_20_total'], 1)
    lines = [
        '## Ettin 17M learning-rate screen (epochs 1-20 of 80-epoch schedule, #547)',
        '',
        f"Pass bar: epoch-20 validation loss <= `{report['pass_bar_val_loss']:.4f}` (control epoch 30) and no clear drop in epochs 16-20 pooled legality vs. control `{report['control_ep16_20_legal']}/{report['control_ep16_20_total']}` (`{ctrl_pct:.1f}%`).",
        '',
        '| Arm | Stop | Val loss @ ep 20 | Delta vs control ep 20 | Pooled legal (ep 16-20) | Legality diff 95% CI | Outcome |',
        '| --- | --- | ---: | ---: | ---: | ---: | --- |',
    ]
    for arm in report['arms']:
        vl = 'n/a' if arm['val_loss_at_20'] is None else f"{arm['val_loss_at_20']:.4f}"
        dv = 'n/a' if arm['val_loss_delta_vs_control_20'] is None else f"{arm['val_loss_delta_vs_control_20']:+.4f}"
        pl = arm['pooled_legality_16_20']
        pl_s = 'n/a' if pl['rate'] is None else f"{pl['legal']}/{pl['total']} ({pl['rate'] * 100:.1f}%)"
        dc = arm['legality_diff_vs_control']
        dc_s = (
            'n/a'
            if dc['diff'] is None
            else f"{dc['diff'] * 100:+.1f} pp [{dc['ci95'][0] * 100:+.1f}, {dc['ci95'][1] * 100:+.1f}]"
        )
        lines.append(
            f"| {arm['reader_name']} | `{arm['stop_reason']}` @ ep {arm['stopped_epoch']} | {vl} | {dv} | {pl_s} | {dc_s} | {_verdict_text(arm)} |"
        )
    return '\n'.join(lines) + '\n'


def build_report(
    arm_paths: Sequence[Path],
    *,
    control_path: Path = DEFAULT_CONTROL_JSON,
    out_dir: Path,
) -> dict[str, Any]:
    """Generate JSON summary, Markdown table, and four ECharts HTML figures (including per-epoch rule curves) for `#547`."""
    ctrl_data = json.loads(Path(control_path).read_text())
    ctrl_curves = _curve_map(ctrl_data)
    ctrl_pooled = pooled_legality(ctrl_curves, 16, 20)
    ctrl_ep20 = float(ctrl_curves[20]['val_loss'])
    ctrl_ep30 = float(ctrl_curves[30]['val_loss'])

    loaded: list[tuple[dict[str, Any], dict[int, dict[str, Any]]]] = [(ctrl_data, ctrl_curves)]
    for path in arm_paths:
        if Path(path).exists():
            d = json.loads(Path(path).read_text())
            loaded.append((d, _curve_map(d)))

    rules = _all_rules(loaded)
    summaries = [
        summarize_arm(d, control_curves=ctrl_curves, control_pooled=ctrl_pooled, rules=rules)
        for d, _ in loaded
    ]
    active_rules = _active_rules_sorted(summaries, min_share=0.01)
    panel_rules = [r for r in CURVE_RULES if r in rules] or active_rules[:6]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / 'figures'
    write_chart(
        _val_loss_option(loaded, ctrl_ep20, ctrl_ep30),
        fig_dir / 'lr_sweep_val_loss.html',
        title='Ettin 17M validation loss over epochs 1 to 20 by peak learning rate',
        subtitle='Deterministic 8-stratum fixed-t validation loss on 3,344 clean rows; 80-epoch cosine schedule.',
        note=f'Dashed lines mark control epoch 20 ({ctrl_ep20:.4f}) and the pass bar from control epoch 30 ({ctrl_ep30:.4f}).',
    )
    leg_streams = [elaunch.primary_legality_stream(list(cmap.values())) for _, cmap in loaded]
    leg_subtitle = (
        '64 blank-canvas unguided draws per epoch (no target win rate, guidance 1.0, fixed seed 12345).'
        if all(s == 'unguided' for s in leg_streams)
        else (
            '64 blank-canvas draws per epoch (guided ask 0.53 / guidance 2.0 where logged every epoch; unguided guidance 1.0 arms labeled).'
            if any(s == 'unguided' for s in leg_streams)
            else '64 blank-canvas draws per epoch at ask 0.53, guidance 2.0, 128 passes, fixed seed 12345.'
        )
    )
    write_chart(
        _legality_option(loaded),
        fig_dir / 'lr_sweep_legality.html',
        title='Ettin 17M unconstrained first-try legality over epochs 1 to 20',
        subtitle=leg_subtitle,
        note='Shaded region highlights epochs 16 to 20 (320 pooled draws per arm) used for the legality guard.',
    )
    write_chart(
        _rule_breaks_option(summaries, active_rules),
        fig_dir / 'lr_sweep_rule_breaks.html',
        title='Active rule-breaking shares in epochs 16 to 20 by peak learning rate',
        subtitle='Mean share of unconstrained teams violating every rule with >= 1% violations across epochs 16 to 20.',
    )
    write_chart(
        _rule_curves_option(summaries, panel_rules),
        fig_dir / 'lr_sweep_rule_curves.html',
        title='Rule-breaking log over training (epochs 1 to 20) by peak learning rate',
        subtitle='Per-epoch share of unconstrained teams breaking each of the six most frequent rules (64 draws/epoch).',
        height=560,
    )

    report: dict[str, Any] = {
        'control_ep20_val_loss': ctrl_ep20,
        'pass_bar_val_loss': ctrl_ep30,
        'control_ep16_20_legal': ctrl_pooled['legal'],
        'control_ep16_20_total': ctrl_pooled['total'],
        'active_rules': active_rules,
        'arms': summaries,
        'passing_arms': [
            a['run_name']
            for a in summaries
            if not _arm_meta(a['run_name'], a['reader_name']).is_control and a['passes_screen']
        ],
    }
    (out_dir / 'lr_sweep_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    (out_dir / 'lr_sweep_summary.md').write_text(_format_markdown(report))
    return report


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description='Compare Ettin 17M LR sweep runs against 3e-4 control (#547).')
    p.add_argument('--control', type=Path, default=DEFAULT_CONTROL_JSON)
    p.add_argument('--arms', type=Path, nargs='+', required=True, help='Run JSON files for new LR arms')
    p.add_argument('--out-dir', type=Path, required=True)
    args = p.parse_args(argv)
    report = build_report(args.arms, control_path=args.control, out_dir=args.out_dir)
    print(_format_markdown(report))


if __name__ == '__main__':
    main()
