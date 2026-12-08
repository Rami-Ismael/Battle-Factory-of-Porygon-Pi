"""Build interactive ECharts figures and console summary tables for the #613 CFG trajectory diagnostic."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from echarts_chart import write_chart

ARM_SHORT_LABELS: dict[str, str] = {
    'uncond_g1_conf': 'Uncond n/a\ng=1.0 conf',
    'cond_a50_g1_conf': 'Cond 12/24\ng=1.0 conf',
    'cond_a53_g1_conf': 'Cond 0.53\ng=1.0 conf',
    'guided_a50_g2_conf': 'Guided 12/24\ng=2.0 conf',
    'guided_a53_g2_conf': 'Guided 0.53\ng=2.0 conf',
    'decoupled_cond_conf_a53_g2': 'Decoupled p_cond\ng=2.0 draw',
    'decoupled_uncond_conf_a53_g2': 'Decoupled p_uncond\ng=2.0 draw',
    'cond_a53_g1_rand': 'Random order\nCond 0.53 g=1.0',
    'uncond_g1_rand': 'Random order\nUncond g=1.0',
}

FIELD_COLORS: dict[str, str] = {
    'species': '#2563eb',
    'item': '#d97706',
    'ability': '#7c3aed',
    'nature': '#0d9488',
    'moves': '#dc2626',
    'statPoints': '#4b5563',
}


def build_three_stream_figure(data: dict[str, Any], out_dir: Path) -> Path:
    ckpts = data.get('ettin_checkpoints') or {}
    ck_keys = list(ckpts.keys())
    primary_key = ck_keys[0]
    ref_key = ck_keys[1] if len(ck_keys) > 1 else None
    arm_order = [k for k in ARM_SHORT_LABELS if k in (ckpts[primary_key].get('arms') or {})]
    labels = [ARM_SHORT_LABELS[k] for k in arm_order]

    def _vals(ck: str, field: str, scale: float = 1.0) -> list[float | None]:
        arms = ckpts[ck]['arms']
        out = []
        for k in arm_order:
            v = arms.get(k, {}).get(field)
            out.append(None if v is None else round(float(v) * scale, 2))
        return out

    series: list[dict[str, Any]] = [
        {
            'name': 'Active WSD — First-try legal (%)',
            'type': 'bar',
            'xAxisIndex': 0,
            'yAxisIndex': 0,
            'color': '#2563eb',
            'emphasis': {'focus': 'series'},
            'data': _vals(primary_key, 'legal_rate', 100.0),
        },
        {
            'name': 'Active WSD — Distinct line-ups (/64)',
            'type': 'bar',
            'xAxisIndex': 1,
            'yAxisIndex': 1,
            'color': '#0d9488',
            'emphasis': {'focus': 'series'},
            'data': _vals(primary_key, 'distinct_lineups', 1.0),
        },
        {
            'name': 'Active WSD — 5-team eff5',
            'type': 'line',
            'xAxisIndex': 1,
            'yAxisIndex': 2,
            'color': '#d97706',
            'symbolSize': 7,
            'emphasis': {'focus': 'series'},
            'data': _vals(primary_key, 'eff5_all', 1.0),
        },
    ]
    if ref_key:
        series.extend([
            {
                'name': 'Cooled ep50 ref — First-try legal (%)',
                'type': 'bar',
                'xAxisIndex': 0,
                'yAxisIndex': 0,
                'color': '#93c5fd',
                'emphasis': {'focus': 'series'},
                'data': _vals(ref_key, 'legal_rate', 100.0),
            },
            {
                'name': 'Cooled ep50 ref — Distinct line-ups (/64)',
                'type': 'bar',
                'xAxisIndex': 1,
                'yAxisIndex': 1,
                'color': '#99f6e4',
                'emphasis': {'focus': 'series'},
                'data': _vals(ref_key, 'distinct_lineups', 1.0),
            },
            {
                'name': 'Cooled ep50 ref — 5-team eff5',
                'type': 'line',
                'xAxisIndex': 1,
                'yAxisIndex': 2,
                'color': '#f59e0b',
                'lineStyle': {'type': 'dashed'},
                'symbolSize': 6,
                'emphasis': {'focus': 'series'},
                'data': _vals(ref_key, 'eff5_all', 1.0),
            },
        ])

    option = {
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'shadow'}},
        'legend': {'top': 0, 'type': 'scroll'},
        'grid': [
            {'left': 56, 'right': 28, 'top': 44, 'height': '36%'},
            {'left': 56, 'right': 58, 'top': '54%', 'height': '34%'},
        ],
        'xAxis': [
            {'type': 'category', 'gridIndex': 0, 'data': labels, 'axisLabel': {'show': False}},
            {'type': 'category', 'gridIndex': 1, 'data': labels, 'axisLabel': {'interval': 0, 'fontSize': 11}},
        ],
        'yAxis': [
            {'type': 'value', 'gridIndex': 0, 'name': 'First-try legal (%)', 'min': 0, 'max': 100},
            {'type': 'value', 'gridIndex': 1, 'name': 'Distinct line-ups (/64)', 'min': 0, 'max': 64},
            {'type': 'value', 'gridIndex': 1, 'name': '5-team eff5', 'min': 0, 'max': 24},
        ],
        'series': series,
    }
    return write_chart(
        option,
        out_dir / 'fig1_three_stream_comparison.html',
        title='Pretrained Ettin 17M: Three-Stream Legality vs. Diversity Decomposition',
        subtitle='Table-free 324-pass sampling (n = 64, fixed seed 12345, tables = False, repair = False).',
        note='Compares true unconditional (n/a, g=1.0), conditional unguided (12/24 & 0.531, g=1.0), guided CFG (g=2.0), decoupled confidence, and random order.',
        height=560,
    )


def build_commit_trajectory_figure(data: dict[str, Any], out_dir: Path) -> Path:
    ckpts = data.get('ettin_checkpoints') or {}
    primary_key = next(iter(ckpts))
    arms = ckpts[primary_key]['arms']
    panels = [
        ('uncond_g1_conf', 'True unconditional (n/a, g=1.0)'),
        ('cond_a53_g1_conf', 'Conditional unguided (0.53, g=1.0)'),
        ('guided_a53_g2_conf', 'Guided CFG (0.53, g=2.0)'),
        ('cond_a53_g1_rand', 'Random order (0.53, g=1.0)'),
    ]
    panels = [(aid, title) for aid, title in panels if aid in arms]
    fields = ('species', 'item', 'ability', 'nature', 'moves', 'statPoints')

    grids = [
        {'left': '6%', 'width': '41%', 'top': 54, 'height': '36%'},
        {'left': '55%', 'width': '41%', 'top': 54, 'height': '36%'},
        {'left': '6%', 'width': '41%', 'top': '55%', 'height': '34%'},
        {'left': '55%', 'width': '41%', 'top': '55%', 'height': '34%'},
    ][:len(panels)]

    titles = [{'text': title, 'left': g['left'], 'top': (30 if i < 2 else '50%'), 'textStyle': {'fontSize': 12.5}}
              for i, ((_, title), g) in enumerate(zip(panels, grids))]
    x_axes = []
    y_axes = []
    series = []
    for idx, (aid, _) in enumerate(panels):
        tf = arms[aid]['trajectory_forensics']
        pgrid = tf['pass_grid']
        x_axes.append({'type': 'category', 'gridIndex': idx, 'data': pgrid, 'name': 'Pass' if idx >= 2 else ''})
        y_axes.append({'type': 'value', 'gridIndex': idx, 'min': 0, 'max': 100, 'name': '% committed' if idx % 2 == 0 else ''})
        for f in fields:
            vals = [round(v * 100.0, 1) for v in tf['cum_content_commit_by_field'][f]]
            series.append({
                'name': f,
                'type': 'line',
                'xAxisIndex': idx,
                'yAxisIndex': idx,
                'color': FIELD_COLORS[f],
                'showSymbol': False,
                'lineStyle': {'width': 2.5 if f in ('species', 'moves', 'statPoints') else 1.5},
                'emphasis': {'focus': 'series'},
                'data': vals,
            })

    option = {
        'title': titles,
        'tooltip': {'trigger': 'axis'},
        'legend': {'top': 0, 'data': list(fields)},
        'grid': grids,
        'xAxis': x_axes,
        'yAxis': y_axes,
        'series': series,
    }
    return write_chart(
        option,
        out_dir / 'fig2_commit_trajectories.html',
        title='Active Pretrained Ettin 17M: Cumulative Content-Token Commit Trajectories by Field',
        subtitle='Percentage of non-[PAD] content tokens in each field committed by pass 0..323 (n = 64).',
        note='Early Stat Points / moves commits before species force late species choices to reconcile conflicting builds.',
        height=580,
    )


def build_rule_breakdown_figure(data: dict[str, Any], out_dir: Path) -> Path:
    key_rules = [
        ('species used more than once', 'Duplicate species'),
        ("move the species can't learn", 'Unlearnable move'),
        ('not a Reg M-B move', 'Unknown/spliced move'),
        ('same move twice on one Pokémon', 'Duplicate move'),
        ('item used more than once', 'Duplicate item'),
        ('does not parse as a team', 'Parse failure'),
    ]
    ckpts = data.get('ettin_checkpoints') or {}
    bpe_ckpts = data.get('cls_bpe_checkpoints') or {}
    primary_ettin = next(iter(ckpts))
    e_arms = ckpts[primary_ettin]['arms']

    bars: list[tuple[str, dict[str, Any]]] = []
    for aid, lbl in (
        ('uncond_g1_conf', 'Ettin: Uncond g=1'),
        ('cond_a50_g1_conf', 'Ettin: Cond 12/24 g=1'),
        ('cond_a53_g1_conf', 'Ettin: Cond 0.53 g=1'),
        ('guided_a53_g2_conf', 'Ettin: Guided 0.53 g=2'),
        ('decoupled_cond_conf_a53_g2', 'Ettin: Decoupled p_cond g=2'),
        ('cond_a53_g1_rand', 'Ettin: Rand Cond g=1'),
    ):
        if aid in e_arms:
            bars.append((lbl, e_arms[aid]))
    if bpe_ckpts:
        b_key = next(iter(bpe_ckpts))
        b_arms = bpe_ckpts[b_key]['arms']
        for aid, lbl in (
            ('uncond_g1_conf', 'CLS-BPE: Uncond g=1'),
            ('cond_a50_g1_conf', 'CLS-BPE: Cond 12/24 g=1'),
            ('guided_a50_g2_conf', 'CLS-BPE: Guided 12/24 g=2'),
        ):
            if aid in b_arms:
                bars.append((lbl, b_arms[aid]))

    x_labels = [lbl for lbl, _ in bars]
    colors = ['#dc2626', '#ea580c', '#d97706', '#7c3aed', '#0d9488', '#4b5563']
    series = []
    for (rule_key, rule_label), color in zip(key_rules, colors):
        vals = []
        for _, arm in bars:
            v = (arm.get('rule_shares') or {}).get(rule_key)
            vals.append(0.0 if v is None else round(float(v) * 100.0, 1))
        series.append({
            'name': rule_label,
            'type': 'bar',
            'color': color,
            'emphasis': {'focus': 'series'},
            'data': vals,
        })

    option = {
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'shadow'}},
        'legend': {'top': 0, 'type': 'scroll'},
        'grid': {'left': 56, 'right': 24, 'top': 44, 'bottom': 72},
        'xAxis': {'type': 'category', 'data': x_labels, 'axisLabel': {'interval': 0, 'rotate': 20, 'fontSize': 11}},
        'yAxis': {'type': 'value', 'name': 'Teams breaking rule (%)', 'min': 0, 'max': 100},
        'series': series,
    }
    return write_chart(
        option,
        out_dir / 'fig3_rule_breakdown.html',
        title='Rule-by-Rule Failure Breakdown: Pretrained Ettin 17M vs. [CLS]-Anchored Free-Text BPE',
        subtitle='Share of teams violating each Showdown Regulation M-B rule (n = 64, table-free).',
        note='Parse failures separate free-text syntax collapse in [CLS]-BPE from semantic rule violations in fixed-width Ettin.',
        height=440,
    )


def print_summary(data: dict[str, Any]) -> None:
    print('=== PRETRAINED ETTIN 17M CHECKPOINTS ===')
    for ck_label, ck_entry in (data.get('ettin_checkpoints') or {}).items():
        meta = ck_entry.get('checkpoint') or {}
        print(f"\n--- {ck_label} (epoch={meta.get('epoch')}, best_metric={meta.get('best_metric')}) ---")
        print(f"{'Arm':<28} {'Legal':>10} {'DLU':>6} {'EffSp':>6} {'Eff5':>6} {'Copy':>5} {'DupSp':>6} {'CantLn':>6} {'UnkMv':>6} {'DupMv':>6} {'DupIt':>6} {'Sp/Mv/St Pass':>16}")
        for aid, arm in (ck_entry.get('arms') or {}).items():
            rs = arm.get('rule_shares') or {}
            fc = (arm.get('trajectory_forensics') or {}).get('field_commit_ranks') or {}
            sp = (fc.get('species') or {}).get('mean_pass_content') or 0.0
            mv = (fc.get('moves') or {}).get('mean_pass_content') or 0.0
            st = (fc.get('statPoints') or {}).get('mean_pass_content') or 0.0
            fmt_p = lambda k: f"{(rs.get(k) or 0.0)*100:5.1f}%"
            cant_learn_key = "move the species can't learn"
            print(
                f"{aid:<28} {arm['legal_count']:>2}/{arm['n']:<2} {arm['legal_rate']*100:4.1f}% "
                f"{arm['distinct_lineups']:>3}/{arm['n']:<2} {arm['effective_species']:>6.2f} "
                f"{(arm['eff5_all'] or 0.0):>6.2f} {(arm['copied_share'] or 0.0)*100:4.1f}% "
                f"{fmt_p('species used more than once'):>6} {fmt_p(cant_learn_key):>6} "
                f"{fmt_p('not a Reg M-B move'):>6} {fmt_p('same move twice on one Pokémon'):>6} "
                f"{fmt_p('item used more than once'):>6} {sp:5.1f}/{mv:5.1f}/{st:5.1f}"
            )

    if data.get('cls_bpe_checkpoints'):
        print('\n=== [CLS]-ANCHORED FREE-TEXT BPE CHECKPOINTS ===')
        for ck_label, ck_entry in data['cls_bpe_checkpoints'].items():
            meta = ck_entry.get('checkpoint') or {}
            print(f"\n--- {ck_label} (epoch={meta.get('epoch')}) ---")
            print(f"{'Arm':<22} {'Legal':>10} {'Parsed':>10} {'Leg|Prs':>8} {'DLU':>5} {'EffSp':>6} {'Eff5':>6} {'DupSp|P':>8} {'CantLn|P':>8} {'UnkMv|P':>8}")
            for aid, arm in (ck_entry.get('arms') or {}).items():
                rsp = arm.get('rule_shares_given_parsed') or {}
                fp = lambda k: f"{(rsp.get(k) or 0.0)*100:6.1f}%" if rsp.get(k) is not None else '   n/a '
                lgp = f"{arm['legal_given_parsed']*100:6.1f}%" if arm.get('legal_given_parsed') is not None else '   n/a '
                cant_learn_key = "move the species can't learn"
                print(
                    f"{aid:<22} {arm['legal_count']:>2}/{arm['n']:<2} {arm['legal_rate']*100:4.1f}% "
                    f"{arm['parsed_count']:>2}/{arm['n']:<2} {arm['parsed_rate']*100:4.1f}% {lgp:>8} "
                    f"{arm['distinct_lineups']:>5} {arm['effective_species']:>6.2f} {(arm['eff5_all'] or 0.0):>6.2f} "
                    f"{fp('species used more than once'):>8} {fp(cant_learn_key):>8} {fp('not a Reg M-B move'):>8}"
                )


def build_inline_dashboard(data: dict[str, Any], out_path: Path) -> Path:
    """Build a theme-aware inline ECharts dashboard sized for `html_render` (728px fluid width)."""
    ckpts = data['ettin_checkpoints']
    act = ckpts['active_allglobal_wsd']['arms']
    ref = ckpts['cooled_ep50_ref']['arms']
    arm_order = [
        ('uncond_g1_conf', 'Uncond g=1\nconf'),
        ('cond_a50_g1_conf', 'Cond 12/24\ng=1 conf'),
        ('cond_a53_g1_conf', 'Cond 0.53\ng=1 conf'),
        ('guided_a53_g2_conf', 'Guided 0.53\ng=2 conf'),
        ('decoupled_cond_conf_a53_g2', 'Decoupled\np_cond g=2'),
        ('decoupled_uncond_conf_a53_g2', 'Decoupled\np_uncond g=2'),
        ('cond_a53_g1_rand', 'Cond 0.53\ng=1 random'),
        ('uncond_g1_rand', 'Uncond g=1\nrandom'),
    ]
    x_labels = [lbl for _, lbl in arm_order]
    act_legal = [round(act[k]['legal_rate'] * 100, 1) for k, _ in arm_order]
    ref_legal = [round(ref[k]['legal_rate'] * 100, 1) for k, _ in arm_order]
    act_dlu = [int(act[k]['distinct_lineups']) for k, _ in arm_order]
    ref_dlu = [int(ref[k]['distinct_lineups']) for k, _ in arm_order]
    act_eff5 = [round(act[k]['eff5_all'] or 0.0, 2) for k, _ in arm_order]
    ref_eff5 = [round(ref[k]['eff5_all'] or 0.0, 2) for k, _ in arm_order]

    pgrid = act['uncond_g1_conf']['trajectory_forensics']['pass_grid']
    traj_payload = {}
    for aid in ('uncond_g1_conf', 'cond_a53_g1_conf', 'guided_a53_g2_conf', 'cond_a53_g1_rand'):
        cc = act[aid]['trajectory_forensics']['cum_content_commit_by_field']
        traj_payload[aid] = {
            f: [round(v * 100.0, 1) for v in cc[f]]
            for f in ('species', 'moves', 'statPoints', 'item', 'ability')
        }

    payload_json = json.dumps({
        'xLabels': x_labels,
        'actLegal': act_legal,
        'refLegal': ref_legal,
        'actDlu': act_dlu,
        'refDlu': ref_dlu,
        'actEff5': act_eff5,
        'refEff5': ref_eff5,
        'passGrid': pgrid,
        'traj': traj_payload,
    }).replace('</', '<\\/')

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>17M BPE Three-Stream &amp; Trajectory Diagnostic</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, sans-serif); color: var(--foreground); }}
  .wrap {{ display: flex; flex-direction: column; gap: 12px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius, 8px); padding: 14px 16px; }}
  .title {{ font-size: 14px; font-weight: 600; margin: 0 0 2px; }}
  .sub {{ font-size: 12px; color: var(--muted-foreground, var(--muted)); margin: 0 0 10px; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius, 8px); padding: 10px 12px; }}
  .kpi-label {{ font-size: 11px; color: var(--muted-foreground, var(--muted)); }}
  .kpi-val {{ font-size: 18px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .kpi-note {{ font-size: 11px; color: var(--muted-foreground, var(--muted)); margin-top: 2px; }}
  #chart1 {{ width: 100%; height: 370px; }}
  #chart2 {{ width: 100%; height: 285px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpi-row">
    <div class="kpi">
      <div class="kpi-label">Random order, Cond 0.53 (g=1.0)</div>
      <div class="kpi-val" style="color: var(--success, #16a34a)">71.9% / 59.4% legal</div>
      <div class="kpi-note">Cooled ep50 (40/64 lu, eff5 11.44) · Active ep25 (52/64 lu, eff5 12.80)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Confidence order, Cond 0.53 (g=1.0)</div>
      <div class="kpi-val" style="color: var(--destructive, #dc2626)">12.5% / 43.8% legal</div>
      <div class="kpi-note">Already collapses to 4–8/64 line-ups (eff5 6.58–6.61) without CFG</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Guided CFG 0.53 (g=2.0, conf)</div>
      <div class="kpi-val" style="color: var(--warning, #d97706)">96.9% / 100% legal</div>
      <div class="kpi-note">Severe collapse: 2/64 line-ups (eff5 6.38–6.51); 0% novel</div>
    </div>
  </div>

  <div class="card">
    <div class="title">First-try Showdown legality (%) vs. line-up diversity (/64) &amp; 5-team eff5</div>
    <div class="sub">Pretrained Ettin 17M (324 passes, n = 64, tables = False, repair = False, 0% exact copies across all arms).</div>
    <div id="chart1"></div>
  </div>

  <div class="card">
    <div class="title">Why confidence order fails unguided: cumulative content-token commit curves (Active WSD ep25)</div>
    <div class="sub">Confidence order commits [PAD] first (~pass 90) and Stat Points before species (96.4% uncond); random order balances all fields (~pass 161).</div>
    <div id="chart2"></div>
  </div>
</div>
<script src="https://cdn.jsdelivr.net/npm/echarts@6.1.0/dist/echarts.min.js"></script>
<script>
const D = {payload_json};
const cs = getComputedStyle(document.documentElement);
const cv = (name, fb) => (cs.getPropertyValue(name) || '').trim() || fb;
const fg = cv('--foreground', '#111827');
const muted = cv('--muted-foreground', cv('--muted', '#6b7280'));
const border = cv('--border', '#e5e7eb');
const c1 = cv('--chart-1', '#2563eb');
const c2 = cv('--chart-2', '#0d9488');
const c3 = cv('--chart-3', '#d97706');
const c4 = cv('--chart-4', '#7c3aed');
const c5 = cv('--chart-5', '#dc2626');

const ch1 = echarts.init(document.getElementById('chart1'), null, {{renderer: 'svg'}});
ch1.setOption({{
  backgroundColor: 'transparent',
  textStyle: {{ color: fg, fontSize: 11 }},
  tooltip: {{ trigger: 'axis', axisPointer: {{ type: 'shadow' }} }},
  legend: {{ top: 0, textStyle: {{ color: muted, fontSize: 10.5 }}, itemWidth: 12, itemHeight: 8 }},
  grid: [
    {{ left: 46, right: 56, top: 68, height: '29%' }},
    {{ left: 46, right: 56, top: '59%', height: '27%' }}
  ],
  xAxis: [
    {{ type: 'category', gridIndex: 0, data: D.xLabels, axisLabel: {{ show: false }}, axisLine: {{ lineStyle: {{ color: border }} }} }},
    {{ type: 'category', gridIndex: 1, data: D.xLabels, axisLabel: {{ interval: 0, fontSize: 9.5, color: muted }}, axisLine: {{ lineStyle: {{ color: border }} }} }}
  ],
  yAxis: [
    {{ type: 'value', gridIndex: 0, min: 0, max: 100, name: 'Legal %', nameTextStyle: {{ color: muted, fontSize: 10 }}, axisLabel: {{ color: muted }}, splitLine: {{ lineStyle: {{ color: border, opacity: 0.45 }} }} }},
    {{ type: 'value', gridIndex: 1, min: 0, max: 64, name: 'Lineups', nameTextStyle: {{ color: muted, fontSize: 10 }}, axisLabel: {{ color: muted }}, splitLine: {{ lineStyle: {{ color: border, opacity: 0.45 }} }} }},
    {{ type: 'value', gridIndex: 1, min: 0, max: 22, name: 'eff5', nameTextStyle: {{ color: muted, fontSize: 10 }}, axisLabel: {{ color: muted }}, splitLine: {{ show: false }} }}
  ],
  series: [
    {{ name: 'Active ep25 Legal %', type: 'bar', xAxisIndex: 0, yAxisIndex: 0, itemStyle: {{ color: c1 }}, emphasis: {{ focus: 'series' }}, data: D.actLegal, markLine: {{ silent: true, symbol: 'none', lineStyle: {{ type: 'dashed', color: c3 }}, label: {{ formatter: '50% bar', color: c3, fontSize: 10 }}, data: [{{ yAxis: 50 }}] }} }},
    {{ name: 'Cooled ep50 Legal %', type: 'bar', xAxisIndex: 0, yAxisIndex: 0, itemStyle: {{ color: c1, opacity: 0.45 }}, emphasis: {{ focus: 'series' }}, data: D.refLegal }},
    {{ name: 'Active ep25 Lineups', type: 'bar', xAxisIndex: 1, yAxisIndex: 1, itemStyle: {{ color: c2 }}, emphasis: {{ focus: 'series' }}, data: D.actDlu, markLine: {{ silent: true, symbol: 'none', lineStyle: {{ type: 'dashed', color: c2 }}, label: {{ formatter: '20/64', color: c2, fontSize: 10 }}, data: [{{ yAxis: 20 }}] }} }},
    {{ name: 'Cooled ep50 Lineups', type: 'bar', xAxisIndex: 1, yAxisIndex: 1, itemStyle: {{ color: c2, opacity: 0.45 }}, emphasis: {{ focus: 'series' }}, data: D.refDlu }},
    {{ name: 'Active ep25 eff5', type: 'line', xAxisIndex: 1, yAxisIndex: 2, itemStyle: {{ color: c3 }}, lineStyle: {{ width: 2 }}, symbolSize: 5, emphasis: {{ focus: 'series' }}, data: D.actEff5 }},
    {{ name: 'Cooled ep50 eff5', type: 'line', xAxisIndex: 1, yAxisIndex: 2, itemStyle: {{ color: c5 }}, lineStyle: {{ width: 1.8, type: 'dashed' }}, symbolSize: 5, emphasis: {{ focus: 'series' }}, data: D.refEff5 }}
  ]
}});

const ch2 = echarts.init(document.getElementById('chart2'), null, {{renderer: 'svg'}});
const panels = [
  ['uncond_g1_conf', 'True uncond (n/a, g=1 conf)'],
  ['cond_a53_g1_conf', 'Cond 0.53 (g=1 conf)'],
  ['cond_a53_g1_rand', 'Cond 0.53 (g=1 random)']
];
const fCols = {{ species: c1, moves: c5, statPoints: c3, ability: c4, item: c2 }};
const grids2 = [
  {{ left: '7%', width: '26%', top: 56, bottom: 28 }},
  {{ left: '39%', width: '26%', top: 56, bottom: 28 }},
  {{ left: '71%', width: '26%', top: 56, bottom: 28 }}
];
const series2 = [];
panels.forEach(([aid, _], idx) => {{
  ['species', 'statPoints', 'ability', 'item', 'moves'].forEach(f => {{
    series2.push({{
      name: f, type: 'line', xAxisIndex: idx, yAxisIndex: idx, showSymbol: false,
      itemStyle: {{ color: fCols[f] }}, lineStyle: {{ width: (f === 'species' || f === 'statPoints' || f === 'moves') ? 2.2 : 1.3 }},
      emphasis: {{ focus: 'series' }}, data: D.traj[aid][f]
    }});
  }});
}});
ch2.setOption({{
  backgroundColor: 'transparent',
  textStyle: {{ color: fg, fontSize: 11 }},
  tooltip: {{ trigger: 'axis' }},
  legend: {{ top: 0, textStyle: {{ color: muted, fontSize: 10.5 }}, data: ['species', 'statPoints', 'ability', 'item', 'moves'] }},
  title: panels.map(([_, t], idx) => ({{ text: t, left: grids2[idx].left, top: 32, textStyle: {{ fontSize: 11, fontWeight: 600, color: fg }} }})),
  grid: grids2,
  xAxis: panels.map((_, idx) => ({{ type: 'category', gridIndex: idx, data: D.passGrid, axisLabel: {{ color: muted, fontSize: 9.5, interval: 3 }}, axisLine: {{ lineStyle: {{ color: border }} }} }})),
  yAxis: panels.map((_, idx) => ({{ type: 'value', gridIndex: idx, min: 0, max: 100, axisLabel: {{ show: idx === 0, color: muted, fontSize: 9.5, formatter: '{{value}}%' }}, splitLine: {{ lineStyle: {{ color: border, opacity: 0.45 }} }} }})),
  series: series2
}});
addEventListener('resize', () => {{ ch1.resize(); ch2.resize(); }});
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description='Generate ECharts figures and summary tables for #613.')
    p.add_argument('--results', required=True, help='Path to diagnostic_613_results.json')
    p.add_argument('--out-dir', required=True, help='Directory for ECharts HTML figures')
    args = p.parse_args()
    data = json.loads(Path(args.results).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f1 = build_three_stream_figure(data, out_dir)
    f2 = build_commit_trajectory_figure(data, out_dir)
    f3 = build_rule_breakdown_figure(data, out_dir)
    f4 = build_inline_dashboard(data, out_dir / 'dashboard_613_inline.html')
    print_summary(data)
    print(f'\nWrote charts:\n  {f1}\n  {f2}\n  {f3}\n  {f4}')


if __name__ == '__main__':
    main()
