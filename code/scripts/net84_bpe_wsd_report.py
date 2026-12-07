"""Reconciled comparison report and ECharts figures for the WSD cooldown experiment (#572).

Generates standalone interactive ECharts HTML pages via `code/src/echarts_chart.py`:
  1. `wsd-loss-comparison.html`: Validation ELBO (`val_loss`) and content CE over epochs 1-95
     for `#566` Cosine decay (`5e-4 -> 5e-5`) vs. `#572` Early-stopped WSD cooldown (`5e-4 -> 0`),
     with a vertical marker at epoch 80 where the 15-epoch `1 - sqrt(progress)` cooldown starts.
  2. `wsd-legality-and-eos.html`: Guided/unguided first-try legality vs. mean first `[SEP]`
     position across epochs 1-95, showing the ep 45-50 peak (`78.1%`) and the pure-RoPE `pos 0`
     collapse to `0.0%` even as validation loss keeps improving.
  3. `wsd-rules.html`: Per-rule violation curves (`rule_shares`) over training (`AGENTS.md`).
  4. `wsd-decode-audit-bars.html`: Post-cooldown 272-pass decoding-order, temperature ablation,
     and step-0 / `pos < 190` causal-proof bars against the 50% Gate A threshold.
  5. `report.json`: Reconciled numerical summary for docs, PR, and issue `#572`.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from echarts_chart import write_chart

KEY_RULES: tuple[str, ...] = (
    'does not parse as a team',
    'a name Showdown does not know',
    'not a Reg M-B species',
    'not a Reg M-B move',
    "move the species can't learn",
    'same move twice on one Pokémon',
    'Stat Points over 66',
    'item used more than once',
)

CAUSAL_MPS_CHECKS: tuple[dict[str, Any], ...] = (
    {
        'label': 'Guided confidence\n(no [SEP] step 0, n = 16)',
        'legal': 0.625,
        'parseable': 0.625,
        'eff_sp': 6.3,
        'lineups': '2/16',
    },
    {
        'label': 'Unguided random order\n(no [SEP] <190, n = 16)',
        'legal': 0.25,
        'parseable': 0.8125,
        'eff_sp': 27.6,
        'lineups': '13/16',
    },
)


def build_loss_comparison_chart(
    cos_curves: Sequence[dict[str, Any]],
    wsd_curves: Sequence[dict[str, Any]],
    out_path: Path,
    *,
    cooldown_start_epoch: int = 80,
) -> Path:
    """Validation ELBO comparison (`#566` cosine vs `#572` WSD trunk + 15-ep 1-sqrt cooldown)."""
    cos_pts = [[int(r['epoch']), round(float(r['val_loss']), 5)] for r in cos_curves if r.get('val_loss') is not None]
    wsd_pts = [[int(r['epoch']), round(float(r['val_loss']), 5)] for r in wsd_curves if r.get('val_loss') is not None]

    option = {
        'grid': {'left': 72, 'right': 32, 'top': 96, 'bottom': 72},
        'legend': {
            'top': 0, 'type': 'plain', 'itemGap': 18, 'textStyle': {'fontSize': 12},
            'data': [
                'Cosine decay (5e-4 → 5e-5)',
                'Early-stopped WSD cooldown (5e-4 → 0)',
            ],
        },
        'tooltip': {'trigger': 'axis', 'valueFormatter': "js:v => v == null ? '' : Number(v).toFixed(5)"},
        'dataZoom': [{'type': 'inside'}, {'type': 'slider', 'bottom': 8, 'height': 18}],
        'xAxis': {'type': 'value', 'min': 20, 'max': 95, 'name': 'Epoch', 'nameLocation': 'middle', 'nameGap': 30},
        'yAxis': {
            'type': 'value', 'name': 'Validation ELBO (val_loss)', 'nameLocation': 'middle', 'nameGap': 54,
            'min': 0.42, 'max': 0.465,
        },
        'series': [
            {
                'type': 'line', 'name': 'Cosine decay (5e-4 → 5e-5)',
                'color': '#6f6e69', 'symbolSize': 3,
                'lineStyle': {'width': 2.2, 'type': 'dashed'}, 'emphasis': {'focus': 'series'},
                'data': cos_pts,
            },
            {
                'type': 'line', 'name': 'Early-stopped WSD cooldown (5e-4 → 0)',
                'color': '#168a74', 'symbolSize': 3,
                'lineStyle': {'width': 2.8}, 'emphasis': {'focus': 'series'},
                'markLine': {
                    'symbol': 'none', 'silent': True,
                    'lineStyle': {'color': '#4f6ef7', 'type': 'dashed', 'width': 1.5},
                    'label': {'formatter': 'ep 80: 1−√p cooldown starts (β₂ 0.98→0.99)', 'position': 'insideEndTop', 'fontSize': 11},
                    'data': [{'xAxis': cooldown_start_epoch}],
                },
                'data': wsd_pts,
            },
        ],
        'animation': False,
    }
    return write_chart(
        option, out_path,
        title='WSD 1−√p cooldown cuts validation ELBO from 0.4300 to 0.4230',
        subtitle='Deterministic 8-stratum fixed-t validation ELBO on 3,344 clean teams (epochs 20–95 zoomed; ep 1 = 1.6519).',
        note='Constant 5e-4 trunk beats cosine decay at ep 80 (0.42883 vs 0.42996); 15-epoch 1−√p cooldown drops val_loss another −0.00586 to 0.42297 (content CE 0.7806).',
        height=470,
    )


def build_legality_eos_chart(
    wsd_curves: Sequence[dict[str, Any]],
    out_path: Path,
    *,
    cooldown_start_epoch: int = 80,
) -> Path:
    """Guided/unguided legality vs. mean first [SEP] position across epochs 1-95."""
    g_leg, u_leg, g_eos, u_eos = [], [], [], []
    for r in wsd_curves:
        ep = int(r['epoch'])
        g_leg.append([ep, round(1.0 - float(r['illegal_share']), 4)])
        u = r.get('unguided') or {}
        if u.get('illegal_share') is not None:
            u_leg.append([ep, round(1.0 - float(u['illegal_share']), 4)])
        if r.get('mean_first_eos_pos') is not None:
            g_eos.append([ep, round(float(r['mean_first_eos_pos']), 1)])
        if u.get('mean_first_eos_pos') is not None:
            u_eos.append([ep, round(float(u['mean_first_eos_pos']), 1)])

    pct = "js:v => Math.round(v * 100) + '%'"
    option = {
        'grid': {'left': 64, 'right': 66, 'top': 118, 'bottom': 72},
        'legend': {
            'top': 0, 'type': 'plain', 'itemGap': 14, 'textStyle': {'fontSize': 11.5},
            'data': [
                'Guided first-try legal (left)',
                'Unguided first-try legal (left)',
                'Guided mean first [SEP] pos (right)',
                'Unguided mean first [SEP] pos (right)',
            ],
        },
        'tooltip': {'trigger': 'axis'},
        'dataZoom': [{'type': 'inside'}, {'type': 'slider', 'bottom': 8, 'height': 18}],
        'xAxis': {'type': 'value', 'min': 1, 'max': 95, 'name': 'Epoch', 'nameLocation': 'middle', 'nameGap': 30},
        'yAxis': [
            {'type': 'value', 'min': 0, 'max': 1, 'name': 'First-try legality', 'nameLocation': 'middle', 'nameGap': 46, 'axisLabel': {'formatter': pct}},
            {'type': 'value', 'min': 0, 'max': 272, 'name': 'Mean first [SEP] token index', 'nameLocation': 'middle', 'nameGap': 48, 'splitLine': {'show': False}},
        ],
        'series': [
            {
                'type': 'line', 'name': 'Guided first-try legal (left)', 'yAxisIndex': 0,
                'color': '#168a74', 'symbolSize': 3, 'lineStyle': {'width': 2.5}, 'emphasis': {'focus': 'series'},
                'markLine': {
                    'symbol': 'none', 'silent': True,
                    'lineStyle': {'color': '#4f6ef7', 'type': 'dashed', 'width': 1.4},
                    'label': {'formatter': 'ep 80 cooldown', 'position': 'insideEndTop', 'fontSize': 11},
                    'data': [{'xAxis': cooldown_start_epoch}],
                },
                'data': g_leg,
            },
            {
                'type': 'line', 'name': 'Unguided first-try legal (left)', 'yAxisIndex': 0,
                'color': '#e0702a', 'symbolSize': 3, 'lineStyle': {'width': 2.0}, 'emphasis': {'focus': 'series'},
                'data': u_leg,
            },
            {
                'type': 'line', 'name': 'Guided mean first [SEP] pos (right)', 'yAxisIndex': 1,
                'color': '#2a78d6', 'symbolSize': 2, 'lineStyle': {'width': 1.8, 'type': 'dashed'}, 'emphasis': {'focus': 'series'},
                'data': g_eos,
            },
            {
                'type': 'line', 'name': 'Unguided mean first [SEP] pos (right)', 'yAxisIndex': 1,
                'color': '#d9483b', 'symbolSize': 2, 'lineStyle': {'width': 1.8, 'type': 'dotted'}, 'emphasis': {'focus': 'series'},
                'data': u_eos,
            },
        ],
        'animation': False,
    }
    return write_chart(
        option, out_path,
        title='Guided legality hits 78.1% at ep 45–50 before pure-RoPE [SEP] commits at position 0',
        subtitle='Standard confidence-order decoding (272 passes, n = 64/mode/epoch, tables = False, repair = False).',
        note='Training mean team length is 228.2 tokens. When mean first [SEP] drops to pos 0 (ep 38–42, 57–58, 63–95), parsing truncates 100% of teams to empty strings.',
        height=470,
    )


def build_rule_shares_chart(
    wsd_curves: Sequence[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Per-rule violation curves over epochs 1-95 (`AGENTS.md` Text diffusion training logs)."""
    palette = ['#d9483b', '#e0702a', '#edae49', '#2a78d6', '#30638e', '#168a74', '#8a5cd6', '#52514e']
    series: list[dict[str, Any]] = []
    legend: list[str] = []
    for idx, rule in enumerate(KEY_RULES):
        pts = [
            [int(r['epoch']), round(float(r['rule_shares'][rule]), 4)]
            for r in wsd_curves
            if isinstance(r.get('rule_shares'), dict) and r['rule_shares'].get(rule) is not None
        ]
        if not pts:
            continue
        legend.append(rule)
        series.append({
            'type': 'line', 'name': rule, 'color': palette[idx % len(palette)],
            'symbolSize': 3, 'lineStyle': {'width': 2.2 if idx == 0 else 1.8},
            'emphasis': {'focus': 'series'}, 'data': pts,
        })
    pct = "js:v => Math.round(v * 100) + '%'"
    option = {
        'grid': {'left': 64, 'right': 24, 'top': 124, 'bottom': 72},
        'legend': {'top': 0, 'type': 'plain', 'itemGap': 14, 'textStyle': {'fontSize': 11.5}, 'data': legend},
        'tooltip': {'trigger': 'axis', 'valueFormatter': "js:v => v == null ? '' : (v * 100).toFixed(1) + '%'"},
        'dataZoom': [{'type': 'inside'}, {'type': 'slider', 'bottom': 8, 'height': 18}],
        'xAxis': {'type': 'value', 'min': 1, 'max': 95, 'name': 'Epoch', 'nameLocation': 'middle', 'nameGap': 30},
        'yAxis': {'type': 'value', 'min': 0, 'max': 1, 'name': 'Share of teams breaking rule', 'nameLocation': 'middle', 'nameGap': 46, 'axisLabel': {'formatter': pct}},
        'series': series,
        'animation': False,
    }
    return write_chart(
        option, out_path,
        title='Rule-breaking curves over training — Early-stopped WSD cooldown (5e-4 → 0)',
        subtitle='Guided blank-canvas draws (ask 0.53, g 2.0, 64 teams/epoch, tables = False).',
        note='Semantic errors drop near 0% on parseable teams; ep 63–95 collapses exclusively on "does not parse as a team" from pos-0 [SEP] commits.',
        height=460,
    )


def build_decode_audit_chart(
    audit_best: dict[str, Any],
    out_path: Path,
) -> Path:
    """Grouped bar comparison of 272-pass decoding orders, temperature grid, and causal fixes on ep 95."""
    modes = audit_best['modes']
    rows: list[tuple[str, float, float]] = [
        ('Guided confidence\n(raw T = 1.0, n = 64)', modes['standard_conf__T1__guided']['legal_share'], modes['standard_conf__T1__guided']['parseable_share']),
        ('Unguided confidence\n(raw T = 1.0, n = 64)', modes['standard_conf__T1__unguided']['legal_share'], modes['standard_conf__T1__unguided']['parseable_share']),
        ('Guided random order\n(raw T = 0.9, n = 64)', modes['random_order__T0.9__guided']['legal_share'], modes['random_order__T0.9__guided']['parseable_share']),
        ('Unguided random order\n(raw T = 0.8, n = 64)', modes['random_order__T0.8__unguided']['legal_share'], modes['random_order__T0.8__unguided']['parseable_share']),
        ('Unguided random order\n(raw T = 1.0, n = 64)', modes['random_order__T1__unguided']['legal_share'], modes['random_order__T1__unguided']['parseable_share']),
        *(
            (c['label'], float(c['legal']), float(c['parseable']))
            for c in CAUSAL_MPS_CHECKS
        ),
    ]
    labels = [r[0] for r in rows]
    legal_vals = [round(r[1], 4) for r in rows]
    parse_vals = [round(r[2], 4) for r in rows]
    pct = "js:v => Math.round(v * 100) + '%'"
    option = {
        'grid': {'left': 64, 'right': 24, 'top': 96, 'bottom': 94},
        'legend': {'top': 0, 'type': 'plain', 'itemGap': 18, 'data': ['First-try Showdown legal', 'Parseable 6-Pokémon team']},
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'shadow'}, 'valueFormatter': "js:v => v == null ? '' : (v * 100).toFixed(1) + '%'"},
        'xAxis': {'type': 'category', 'data': labels, 'axisLabel': {'interval': 0, 'fontSize': 10.5}},
        'yAxis': {'type': 'value', 'min': 0, 'max': 1, 'name': 'Share of drawn teams', 'nameLocation': 'middle', 'nameGap': 46, 'axisLabel': {'formatter': pct}},
        'series': [
            {
                'type': 'bar', 'name': 'First-try Showdown legal', 'color': '#168a74', 'barMaxWidth': 28,
                'markLine': {
                    'symbol': 'none', 'silent': True,
                    'lineStyle': {'color': '#d9483b', 'type': 'dashed', 'width': 1.5},
                    'label': {'formatter': 'Gate A: 50% legal', 'position': 'insideStartTop', 'fontSize': 11},
                    'data': [{'yAxis': 0.50}],
                },
                'data': legal_vals,
            },
            {
                'type': 'bar', 'name': 'Parseable 6-Pokémon team', 'color': '#4f6ef7', 'barMaxWidth': 28,
                'data': parse_vals,
            },
        ],
        'animation': False,
    }
    return write_chart(
        option, out_path,
        title='Post-cooldown 272-pass audit (ep 95): raw modes fail Gate A, step-0 [SEP] ban restores 62.5%',
        subtitle='All bars use the exact same ep-95 checkpoint (val_loss = 0.42297, tables = False, repair = False, 0% exact copies).',
        note='Forbidding [SEP] on step 0 alone flips guided confidence order from 0.0% to 62.5% (100% of parseable); forbidding [SEP] before pos 190 lifts unguided random order to 25.0% legal / 81.2% parseable (effSp = 27.6).',
        height=470,
    )


def build_wsd_report(
    cosine_json: Path,
    wsd_json: Path,
    audit_trunk_json: Path,
    audit_best_json: Path,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cos_doc = json.loads(cosine_json.read_text())
    wsd_doc = json.loads(wsd_json.read_text())
    aud_trunk = json.loads(audit_trunk_json.read_text())
    aud_best = json.loads(audit_best_json.read_text())

    cos_curves = cos_doc.get('curves') or []
    wsd_curves = wsd_doc.get('curves') or []

    build_loss_comparison_chart(cos_curves, wsd_curves, out_dir / 'wsd-loss-comparison.html')
    build_legality_eos_chart(wsd_curves, out_dir / 'wsd-legality-and-eos.html')
    build_rule_shares_chart(wsd_curves, out_dir / 'wsd-rules.html')
    build_decode_audit_chart(aud_best, out_dir / 'wsd-decode-audit-bars.html')

    peak_g2 = max(wsd_curves, key=lambda x: float(x.get('legal_share', 0.0)))
    peak_g1 = max(wsd_curves, key=lambda x: float((x.get('unguided') or {}).get('legal_share', 0.0)))
    best_raw_mode_key, best_raw_mode = max(
        aud_best['modes'].items(), key=lambda kv: float(kv[1].get('legal_share', 0.0))
    )

    summary = {
        'issue': 572,
        'verdict': 'gate_a_failed_pure_rope_eos_singularity',
        'gate_a_passed': bool(aud_best.get('gate_a_passed_any_mode', False)),
        'baseline_566': {
            'code_id': 'net84_bpe50k_endpad_shuffled',
            'best_epoch': cos_doc.get('best_epoch'),
            'best_val_loss': cos_doc.get('best_val_loss'),
            'final_content_ce': cos_curves[-1].get('val_content_ce') if cos_curves else None,
        },
        'wsd_572': {
            'code_id': 'net84_bpe50k_endpad_wsd',
            'trunk_stop_reason': wsd_doc.get('trunk_stop_reason'),
            'trunk_best_epoch': wsd_doc.get('trunk_best_epoch'),
            'trunk_best_val_loss': wsd_doc.get('trunk_best_val_loss'),
            'cooldown_epochs_completed': wsd_doc.get('cooldown_epochs_completed'),
            'best_epoch': wsd_doc.get('best_epoch'),
            'best_val_loss': wsd_doc.get('best_val_loss'),
            'final_content_ce': wsd_curves[-1].get('val_content_ce') if wsd_curves else None,
            'final_eos_ce': wsd_curves[-1].get('val_eos_ce') if wsd_curves else None,
            'minutes': wsd_doc.get('minutes'),
            'peak_guided_epoch': peak_g2.get('epoch'),
            'peak_guided_legal': peak_g2.get('legal_share'),
            'peak_unguided_epoch': peak_g1.get('epoch'),
            'peak_unguided_legal': (peak_g1.get('unguided') or {}).get('legal_share'),
            'best_raw_audit_mode': best_raw_mode_key,
            'best_raw_audit_legal': best_raw_mode.get('legal_share'),
            'best_raw_audit_ci95': best_raw_mode.get('legal_share_ci95'),
            'best_raw_audit_eff_species': best_raw_mode.get('effective_species'),
            'trunk_audit_gate_a': aud_trunk.get('gate_a_passed_any_mode'),
            'best_audit_gate_a': aud_best.get('gate_a_passed_any_mode'),
            'wandb': wsd_doc.get('wandb'),
        },
        'causal_mps_checks': list(CAUSAL_MPS_CHECKS),
    }
    (out_dir / 'report.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description='Build reconciled ECharts report for #572 WSD cooldown.')
    p.add_argument('--cosine-json', required=True)
    p.add_argument('--wsd-json', required=True)
    p.add_argument('--audit-trunk-json', required=True)
    p.add_argument('--audit-best-json', required=True)
    p.add_argument('--out-dir', required=True)
    args = p.parse_args(argv)
    rep = build_wsd_report(
        Path(args.cosine_json), Path(args.wsd_json),
        Path(args.audit_trunk_json), Path(args.audit_best_json),
        Path(args.out_dir),
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
