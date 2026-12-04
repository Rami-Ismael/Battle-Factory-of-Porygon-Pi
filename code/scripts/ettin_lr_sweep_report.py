"""Compare Ettin 17M learning-rate arms (5e-4, 1e-3) against 3e-4 control (#547) and emit ECharts figures."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from echarts_chart import write_chart

DEFAULT_CONTROL_JSON = Path(__file__).resolve().parents[1] / 'data/ettin_17m_control_curve.json'
KEY_RULES: tuple[str, ...] = (
    'Stat Points over 66',
    'item used more than once',
    'a name Showdown does not know',
    'species used more than once',
    "move the species can't learn",
    "ability the species can't have",
)
ARM_COLORS: dict[str, str] = {
    'enc_mdlm_full_17m': '#4f46e5',
    'enc_mdlm_full_17m_lr5e4': '#059669',
    'enc_mdlm_full_17m_lr1e3': '#d97706',
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for binomial proportion `k / n`."""
    if n <= 0:
        return (0.0, 0.0)
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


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


def _legal_count_for_row(row: dict[str, Any]) -> tuple[int, int]:
    n = int(row.get('legality_teams') or 64)
    if row.get('legal_count') is not None:
        return int(row['legal_count']), n
    ill = row.get('illegal_share')
    if ill is None:
        return 0, 0
    return round((1.0 - float(ill)) * n), n


def pooled_legality(curves_by_ep: dict[int, dict[str, Any]], start_ep: int = 16, end_ep: int = 20) -> dict[str, Any]:
    """Pool legal team counts across `[start_ep, end_ep]` inclusive."""
    legal = 0
    total = 0
    epochs_present: list[int] = []
    for ep in range(start_ep, end_ep + 1):
        row = curves_by_ep.get(ep)
        if row is None:
            continue
        k, n = _legal_count_for_row(row)
        if n > 0:
            legal += k
            total += n
            epochs_present.append(ep)
    rate = (legal / total) if total > 0 else None
    ci = wilson_ci(legal, total) if total > 0 else (None, None)
    return {
        'epochs': epochs_present,
        'legal': legal,
        'total': total,
        'rate': rate,
        'ci95': list(ci),
    }


def mean_rule_shares(
    curves_by_ep: dict[int, dict[str, Any]],
    start_ep: int = 16,
    end_ep: int = 20,
    rules: Sequence[str] = KEY_RULES,
) -> dict[str, float | None]:
    """Mean per-rule violation share across `[start_ep, end_ep]` for each rule."""
    out: dict[str, float | None] = {}
    for rule in rules:
        vals = [
            float(row['rule_shares'][rule])
            for ep in range(start_ep, end_ep + 1)
            if (row := curves_by_ep.get(ep)) is not None
            and isinstance(row.get('rule_shares'), dict)
            and row['rule_shares'].get(rule) is not None
        ]
        out[rule] = (sum(vals) / len(vals)) if vals else None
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


def summarize_arm(
    arm_data: dict[str, Any],
    *,
    control_curves: dict[int, dict[str, Any]],
    control_pooled: dict[str, Any],
    screen_epoch: int = 20,
    target_control_epoch: int = 30,
) -> dict[str, Any]:
    """Evaluate one arm against `#547`'s epoch-20 validation loss and epochs 16-20 legality criteria."""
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
        'mean_rule_shares_16_20': mean_rule_shares(curves, 16, screen_epoch),
        'passes_screen': bool(val_pass and leg_cmp['no_clear_drop']),
    }


def _short_legend(run_name: str, reader_name: str) -> str:
    if run_name == 'enc_mdlm_full_17m':
        return 'Peak 3e-4, floor 3e-5 (control)'
    if run_name == 'enc_mdlm_full_17m_lr5e4':
        return 'Peak 5e-4, floor 5e-5'
    if run_name == 'enc_mdlm_full_17m_lr1e3':
        return 'Peak 1e-3, floor 1e-4'
    return reader_name


def _val_loss_option(arms: list[tuple[dict[str, Any], dict[int, dict[str, Any]]]], ctrl_ep20: float, ctrl_ep30: float) -> dict[str, Any]:
    series: list[dict[str, Any]] = []
    for arm_data, cmap in arms:
        run_name = str(arm_data.get('run_name', ''))
        pts = [
            [ep, round(float(cmap[ep]['val_loss']), 6)]
            for ep in range(1, 21)
            if ep in cmap and cmap[ep].get('val_loss') is not None
        ]
        s: dict[str, Any] = {
            'name': _short_legend(run_name, str(arm_data.get('reader_name') or run_name)),
            'type': 'line',
            'data': pts,
            'emphasis': {'focus': 'series'},
            'symbolSize': 6,
            'lineStyle': {'width': 2.5},
            'itemStyle': {'color': ARM_COLORS.get(run_name, '#64748b')},
        }
        if run_name == 'enc_mdlm_full_17m':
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
                        'label': {'formatter': f'Pass bar = control ep 30 ({ctrl_ep30:.4f})', 'position': 'insideStartBottom', 'color': '#dc2626'},
                    },
                ],
            }
        series.append(s)
    return {
        'tooltip': {'trigger': 'axis'},
        'legend': {'top': 6},
        'grid': {'left': 74, 'right': 28, 'top': 52, 'bottom': 48},
        'xAxis': {'type': 'value', 'name': 'Epoch (80-epoch cosine schedule)', 'nameLocation': 'middle', 'nameGap': 28, 'min': 1, 'max': 20},
        'yAxis': {'type': 'value', 'name': 'Validation loss', 'nameLocation': 'middle', 'nameGap': 52, 'min': 0.292, 'max': 0.435},
        'series': series,
    }


def _legality_option(arms: list[tuple[dict[str, Any], dict[int, dict[str, Any]]]]) -> dict[str, Any]:
    series: list[dict[str, Any]] = []
    for arm_data, cmap in arms:
        run_name = str(arm_data.get('run_name', ''))
        pts = []
        for ep in range(1, 21):
            row = cmap.get(ep)
            if row is not None and row.get('illegal_share') is not None:
                pts.append([ep, round((1.0 - float(row['illegal_share'])) * 100.0, 2)])
        s: dict[str, Any] = {
            'name': _short_legend(run_name, str(arm_data.get('reader_name') or run_name)),
            'type': 'line',
            'data': pts,
            'emphasis': {'focus': 'series'},
            'symbolSize': 6,
            'lineStyle': {'width': 2.5},
            'itemStyle': {'color': ARM_COLORS.get(run_name, '#64748b')},
        }
        if run_name == 'enc_mdlm_full_17m':
            s['markArea'] = {
                'silent': True,
                'itemStyle': {'color': 'rgba(148, 163, 184, 0.14)'},
                'data': [[{'xAxis': 16, 'name': 'Pooled ep 16–20'}, {'xAxis': 20}]],
            }
            s['markLine'] = {
                'silent': True,
                'symbol': 'none',
                'lineStyle': {'type': 'dashed', 'width': 1.4, 'color': '#dc2626'},
                'data': [{'yAxis': 50.0, 'label': {'formatter': 'Gate A battle threshold (50%)', 'position': 'insideStartBottom', 'color': '#dc2626'}}],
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


def _rule_breaks_option(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    series: list[dict[str, Any]] = []
    for summ in summaries:
        run_name = summ['run_name']
        vals = [
            round(float(summ['mean_rule_shares_16_20'][r]) * 100.0, 1)
            if summ['mean_rule_shares_16_20'].get(r) is not None
            else 0.0
            for r in KEY_RULES
        ]
        series.append({
            'name': _short_legend(run_name, summ['reader_name']),
            'type': 'bar',
            'data': vals,
            'emphasis': {'focus': 'series'},
            'itemStyle': {'color': ARM_COLORS.get(run_name, '#64748b')},
        })
    return {
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'shadow'}},
        'legend': {'top': 6},
        'grid': {'left': 68, 'right': 24, 'top': 52, 'bottom': 94},
        'xAxis': {'type': 'category', 'data': list(KEY_RULES), 'axisLabel': {'rotate': 18, 'interval': 0}},
        'yAxis': {'type': 'value', 'name': 'Mean violation share (%)', 'nameLocation': 'middle', 'nameGap': 44, 'min': 0},
        'series': series,
    }


def _format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "## Ettin 17M learning-rate screen (epochs 1-20 of 80-epoch schedule, #547)",
        '',
        f"Pass bar: epoch-20 validation loss <= `{report['pass_bar_val_loss']:.4f}` (control epoch 30) and no clear drop in epochs 16-20 pooled legality vs. control `{report['control_ep16_20_legal']}/{report['control_ep16_20_total']}` (`{100.0 * report['control_ep16_20_legal'] / max(report['control_ep16_20_total'], 1):.1f}%`).",
        '',
        '| Arm | Stop | Val loss @ ep 20 | Delta vs control ep 20 | Pooled legal (ep 16-20) | Legality diff 95% CI | Screen verdict |',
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
        verdict = 'Control' if arm['run_name'] == 'enc_mdlm_full_17m' else ('PASS' if arm['passes_screen'] else 'FAIL')
        lines.append(
            f"| {arm['reader_name']} | `{arm['stop_reason']}` @ ep {arm['stopped_epoch']} | {vl} | {dv} | {pl_s} | {dc_s} | {verdict} |"
        )
    return '\n'.join(lines) + '\n'


def build_report(
    arm_paths: Sequence[Path],
    *,
    control_path: Path = DEFAULT_CONTROL_JSON,
    out_dir: Path,
) -> dict[str, Any]:
    """Generate JSON summary, Markdown table, and three ECharts HTML figures for `#547`."""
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

    summaries = [
        summarize_arm(d, control_curves=ctrl_curves, control_pooled=ctrl_pooled)
        for d, _ in loaded
    ]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / 'figures'
    write_chart(
        _val_loss_option(loaded, ctrl_ep20, ctrl_ep30),
        fig_dir / 'lr_sweep_val_loss.html',
        title='Ettin 17M validation loss over epochs 1 to 20 by peak learning rate',
        subtitle='Deterministic 8-stratum fixed-t validation loss on 3,344 clean rows; 80-epoch cosine schedule.',
        note='Dashed lines mark control epoch 20 (0.3069) and the pass bar from control epoch 30 (0.3006).',
    )
    write_chart(
        _legality_option(loaded),
        fig_dir / 'lr_sweep_legality.html',
        title='Ettin 17M unconstrained first-try legality over epochs 1 to 20',
        subtitle='64 blank-canvas draws per epoch at ask 0.53, guidance 2.0, 128 passes, fixed seed 12345.',
        note='Shaded region highlights epochs 16 to 20 (320 pooled draws per arm) used for the legality guard.',
    )
    write_chart(
        _rule_breaks_option(summaries),
        fig_dir / 'lr_sweep_rule_breaks.html',
        title='Rule-breaking shares in epochs 16 to 20 by peak learning rate',
        subtitle='Mean share of unconstrained teams violating each rule across epochs 16 to 20.',
    )

    report: dict[str, Any] = {
        'control_ep20_val_loss': ctrl_ep20,
        'pass_bar_val_loss': ctrl_ep30,
        'control_ep16_20_legal': ctrl_pooled['legal'],
        'control_ep16_20_total': ctrl_pooled['total'],
        'arms': summaries,
        'passing_arms': [a['run_name'] for a in summaries if a['run_name'] != 'enc_mdlm_full_17m' and a['passes_screen']],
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
