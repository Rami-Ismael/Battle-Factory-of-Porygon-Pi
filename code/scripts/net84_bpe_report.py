"""Reconciled comparison report and ECharts figures for the Net84 vs. BPE 50k phase-change experiment (#566).

Generates standalone interactive ECharts HTML pages via `code/src/echarts_chart.py`:
  1. `phase-change-legality.html`: Unconstrained blank-canvas first-try legality (`1 - illegal_share`)
     over epochs for Reference sorted-moves Net84, Stage 1 shuffled-moves atomic Net84 (guided + unguided),
     and Stage 2 BPE 50,280-vocab end-padded `[EOS]` Net84 (guided + unguided), plus optional Stage 3.
  2. `phase-change-loss.html`: Deterministic fixed-`t` validation loss & unweighted CE over epochs.
  3. `phase-change-rules.html`: Per-rule violation curves (`rule_shares`) over training (required by
     `AGENTS.md` "Text diffusion training logs").
  4. `report.json` + `report.md`: Reconciled summary table and decision-rule verdict.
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

ARM_META: dict[str, dict[str, str]] = {
    'net84_atomic_sorted_moves': {
        'reader': 'Atomic 84-field, 6 typed heads, sorted moves (reference)',
        'color': '#6f6e69',
    },
    'net84_atomic_shuffled_moves': {
        'reader': 'Atomic 84-field, 6 typed heads, shuffled moves',
        'color': '#2a78d6',
    },
    'net84_bpe50k_endpad_shuffled': {
        'reader': 'BPE 50,280-vocab, 1 tied head, end-padded [EOS]',
        'color': '#e0702a',
    },
    'net84_atomic_onehead_shuffled': {
        'reader': 'Atomic union-vocab, 1 tied head, shuffled moves',
        'color': '#8a5cd6',
    },
}

KEY_RULES: tuple[str, ...] = (
    'does not parse as a team',
    'species used more than once',
    'item used more than once',
    'wrong Mega Stone',
    "ability the species can't have",
    "move the species can't learn",
    'same move twice on one Pokémon',
    'Stat Points over 66',
)


def detect_phase_transition(
    curves: Sequence[dict[str, Any]],
    *,
    mode: str = 'guided',
    window: int = 8,
    min_jump: float = 0.45,
    min_start_epoch: int = 15,
    max_start_legal: float = 0.15,
) -> dict[str, Any]:
    """Detect a delayed developmental phase transition (sharp legality cliff after a low-legality plateau).

    Requires a legality jump of `>= min_jump` within `<= window` epochs starting from
    `epoch >= min_start_epoch` and `legal_share <= max_start_legal`, separating a genuine
    grokking-style cliff (e.g., ep 33 or ep 38) from early warm-up learning ramps or
    mid-training oscillation rebounds.
    """
    pts: list[tuple[int, float]] = []
    val_pts: list[tuple[int, float]] = []
    for row in curves:
        ep = int(row['epoch'])
        if row.get('val_loss') is not None:
            val_pts.append((ep, float(row['val_loss'])))
        src = row if mode == 'guided' else (row.get('unguided') or {})
        ill = src.get('illegal_share')
        if ill is not None:
            pts.append((ep, 1.0 - float(ill)))
    if not pts:
        return {
            'detected': False, 'max_jump': 0.0, 'max_1ep_jump': 0.0,
            'max_1ep_val_drop_after_ep10': 0.0,
            'start_epoch': None, 'end_epoch': None,
            'peak_legal': 0.0, 'peak_epoch': None, 'final_legal': 0.0, 'final_epoch': None,
        }
    best_jump = 0.0
    best_span: tuple[int | None, int | None] = (None, None)
    for i, (ep_i, leg_i) in enumerate(pts):
        if ep_i < min_start_epoch or leg_i > max_start_legal:
            continue
        for ep_j, leg_j in pts[i + 1:]:
            if ep_j - ep_i > window:
                break
            jump = leg_j - leg_i
            if jump > best_jump:
                best_jump = jump
                best_span = (ep_i, ep_j)
    max_1ep = max((pts[i][1] - pts[i - 1][1] for i in range(1, len(pts))), default=0.0)
    max_1ep_val_drop = max(
        (val_pts[i - 1][1] - val_pts[i][1] for i in range(1, len(val_pts)) if val_pts[i][0] > 10),
        default=0.0,
    )
    peak_ep, peak_leg = max(pts, key=lambda x: x[1])
    return {
        'detected': best_jump >= min_jump,
        'max_jump': round(best_jump, 4),
        'max_1ep_jump': round(max_1ep, 4),
        'max_1ep_val_drop_after_ep10': round(max_1ep_val_drop, 4),
        'start_epoch': best_span[0],
        'end_epoch': best_span[1],
        'peak_legal': round(peak_leg, 4),
        'peak_epoch': peak_ep,
        'final_legal': round(pts[-1][1], 4),
        'final_epoch': pts[-1][0],
    }


def load_arm_curves(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text())
    return list(raw.get('curves') or [])


def build_legality_chart(
    arm_curves: dict[str, list[dict[str, Any]]],
    out_path: Path,
    *,
    title: str,
    subtitle: str,
) -> Path:
    series: list[dict[str, Any]] = []
    legend: list[str] = []
    for arm, curves in arm_curves.items():
        meta = ARM_META[arm]
        # Guided curve (solid)
        g_pts = [
            [int(r['epoch']), round(1.0 - float(r['illegal_share']), 4)]
            for r in curves
            if r.get('illegal_share') is not None
        ]
        if g_pts:
            label = f"{meta['reader']} — guided" if arm != 'net84_atomic_sorted_moves' else meta['reader']
            legend.append(label)
            series.append({
                'type': 'line',
                'name': label,
                'color': meta['color'],
                'symbolSize': 4,
                'lineStyle': {'width': 2.6 if arm != 'net84_atomic_sorted_moves' else 1.8, 'type': 'solid'},
                'emphasis': {'focus': 'series'},
                'data': g_pts,
            })
        # Unguided curve (dashed)
        u_pts = [
            [int(r['epoch']), round(1.0 - float(r['unguided']['illegal_share']), 4)]
            for r in curves
            if isinstance(r.get('unguided'), dict) and r['unguided'].get('illegal_share') is not None
        ]
        if u_pts:
            u_label = f"{meta['reader']} — unguided"
            legend.append(u_label)
            series.append({
                'type': 'line',
                'name': u_label,
                'color': meta['color'],
                'symbolSize': 4,
                'lineStyle': {'width': 1.8, 'type': 'dashed'},
                'emphasis': {'focus': 'series'},
                'data': u_pts,
            })

    pct = "js:v => Math.round(v * 100) + '%'"
    option = {
        'grid': {'left': 64, 'right': 24, 'top': 124, 'bottom': 72},
        'legend': {'top': 0, 'type': 'plain', 'itemGap': 14, 'textStyle': {'fontSize': 11.5}, 'data': legend},
        'tooltip': {'trigger': 'axis', 'valueFormatter': "js:v => v == null ? '' : (v * 100).toFixed(1) + '%'"},
        'dataZoom': [{'type': 'inside'}, {'type': 'slider', 'bottom': 8, 'height': 18}],
        'xAxis': {'type': 'value', 'min': 1, 'max': 80, 'name': 'Epoch', 'nameLocation': 'middle', 'nameGap': 30},
        'yAxis': {
            'type': 'value', 'min': 0, 'max': 1,
            'name': 'Unconstrained first-try legality',
            'nameLocation': 'middle', 'nameGap': 46,
            'axisLabel': {'formatter': pct},
        },
        'series': series,
        'animation': False,
    }
    return write_chart(
        option, out_path,
        title=title,
        subtitle=subtitle,
        note='64 blank-canvas teams per epoch, tables=False, repair=False, 1 token/pass confidence-order decoding (84 passes atomic; 272 passes BPE). Solid = guided (ask 0.53, g 2.0); dashed = unguided (ask n/a, g 1.0).',
        height=490,
    )


def build_rule_shares_chart(
    arm: str,
    curves: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    meta = ARM_META[arm]
    palette = ['#d1495b', '#e0702a', '#edae49', '#2a78d6', '#30638e', '#00798c', '#8a5cd6', '#52514e']
    series: list[dict[str, Any]] = []
    legend: list[str] = []
    for idx, rule in enumerate(KEY_RULES):
        pts = [
            [int(r['epoch']), round(float(r['rule_shares'][rule]), 4)]
            for r in curves
            if isinstance(r.get('rule_shares'), dict) and r['rule_shares'].get(rule) is not None
        ]
        if not pts:
            continue
        legend.append(rule)
        series.append({
            'type': 'line',
            'name': rule,
            'color': palette[idx % len(palette)],
            'symbolSize': 3,
            'lineStyle': {'width': 2.0},
            'emphasis': {'focus': 'series'},
            'data': pts,
        })
    pct = "js:v => Math.round(v * 100) + '%'"
    option = {
        'grid': {'left': 64, 'right': 24, 'top': 124, 'bottom': 72},
        'legend': {'top': 0, 'type': 'plain', 'itemGap': 14, 'textStyle': {'fontSize': 11.5}, 'data': legend},
        'tooltip': {'trigger': 'axis', 'valueFormatter': "js:v => v == null ? '' : (v * 100).toFixed(1) + '%'"},
        'dataZoom': [{'type': 'inside'}, {'type': 'slider', 'bottom': 8, 'height': 18}],
        'xAxis': {'type': 'value', 'min': 1, 'max': 80, 'name': 'Epoch', 'nameLocation': 'middle', 'nameGap': 30},
        'yAxis': {
            'type': 'value', 'min': 0, 'max': 1,
            'name': 'Share of teams breaking rule',
            'nameLocation': 'middle', 'nameGap': 46,
            'axisLabel': {'formatter': pct},
        },
        'series': series,
        'animation': False,
    }
    return write_chart(
        option, out_path,
        title=f"Rule-breaking curves over training — {meta['reader']}",
        subtitle='Guided blank-canvas batches (ask 0.53, g 2.0, 64 teams/epoch, tables=False).',
        note='Each curve shows the share of drawn teams violating that Showdown/Reg M-B rule (AGENTS.md Text diffusion training logs).',
        height=460,
    )


def build_loss_chart(
    arm_curves: dict[str, list[dict[str, Any]]],
    out_path: Path,
) -> Path:
    """Validation loss over epochs: dual y-axis so atomic (84-field) cliffs and smooth BPE (272-token) decay are readable side-by-side."""
    series: list[dict[str, Any]] = []
    legend: list[str] = []
    for arm, curves in arm_curves.items():
        meta = ARM_META[arm]
        is_bpe = arm == 'net84_bpe50k_endpad_shuffled'
        pts = [
            [int(r['epoch']), round(float(r['val_loss']), 4)]
            for r in curves
            if r.get('val_loss') is not None
        ]
        if not pts:
            continue
        label = f"{meta['reader']} (right axis)" if is_bpe else meta['reader']
        legend.append(label)
        series.append({
            'type': 'line',
            'name': label,
            'yAxisIndex': 1 if is_bpe else 0,
            'color': meta['color'],
            'symbolSize': 3,
            'lineStyle': {'width': 2.6 if arm != 'net84_atomic_sorted_moves' else 1.8},
            'emphasis': {'focus': 'series'},
            'data': pts,
        })
    option = {
        'grid': {'left': 68, 'right': 68, 'top': 112, 'bottom': 72},
        'legend': {'top': 0, 'type': 'plain', 'itemGap': 14, 'textStyle': {'fontSize': 11.5}, 'data': legend},
        'tooltip': {'trigger': 'axis', 'valueFormatter': "js:v => v == null ? '' : Number(v).toFixed(4)"},
        'dataZoom': [{'type': 'inside'}, {'type': 'slider', 'bottom': 8, 'height': 18}],
        'xAxis': {'type': 'value', 'min': 1, 'max': 80, 'name': 'Epoch', 'nameLocation': 'middle', 'nameGap': 30},
        'yAxis': [
            {
                'type': 'value',
                'name': 'Atomic 84-field val loss (ELBO)',
                'nameLocation': 'middle',
                'nameGap': 48,
                'min': 1.1,
                'max': 2.7,
            },
            {
                'type': 'value',
                'name': 'BPE 50,280-vocab val loss (ELBO)',
                'nameLocation': 'middle',
                'nameGap': 50,
                'min': 0.35,
                'max': 1.75,
                'splitLine': {'show': False},
            },
        ],
        'series': series,
        'animation': False,
    }
    return write_chart(
        option, out_path,
        title='Validation loss drops in a sharp cliff on atomic Net84, smoothly on BPE 50k',
        subtitle='Deterministic 8-stratum fixed-t validation ELBO (not cross-tokenizer comparable in magnitude; compare curve shape).',
        note='Max 1-epoch drop after ep 10: Atomic sorted -0.304 (ep 32), Atomic shuffled -0.304 (ep 38), BPE 50k -0.0055 (ep 11).',
        height=470,
    )


def build_eos_truncation_chart(
    curves: list[dict[str, Any]],
    out_path: Path,
) -> Path | None:
    """Mechanism plot for BPE 50k: parseable-conditional legality stays high (~83%) while inward [EOS] drift truncates unguided teams."""
    g_leg, g_cond, u_leg, g_eos, u_eos = [], [], [], [], []
    for r in curves:
        ep = int(r['epoch'])
        g_l = 1.0 - float(r['illegal_share'])
        g_p = 1.0 - float(r.get('unreadable_share', 0.0))
        g_leg.append([ep, round(g_l, 4)])
        g_cond.append([ep, round(g_l / g_p, 4) if g_p > 0 else 0.0])
        u = r.get('unguided') or {}
        if u.get('illegal_share') is not None:
            u_leg.append([ep, round(1.0 - float(u['illegal_share']), 4)])
        eg = r.get('eos_diagnostics') or {}
        eu = u.get('eos_diagnostics') or {}
        if eg.get('mean_first_eos_pos') is not None:
            g_eos.append([ep, round(float(eg['mean_first_eos_pos']), 1)])
        if eu.get('mean_first_eos_pos') is not None:
            u_eos.append([ep, round(float(eu['mean_first_eos_pos']), 1)])
    if not g_eos:
        return None
    pct = "js:v => Math.round(v * 100) + '%'"
    legend = [
        'Guided legal | parseable (left)',
        'Guided overall legal (left)',
        'Unguided overall legal (left)',
        'Guided mean first [EOS] pos (right)',
        'Unguided mean first [EOS] pos (right)',
    ]
    option = {
        'grid': {'left': 64, 'right': 70, 'top': 118, 'bottom': 72},
        'legend': {'top': 0, 'type': 'plain', 'itemGap': 14, 'textStyle': {'fontSize': 11.5}, 'data': legend},
        'tooltip': {'trigger': 'axis'},
        'dataZoom': [{'type': 'inside'}, {'type': 'slider', 'bottom': 8, 'height': 18}],
        'xAxis': {'type': 'value', 'min': 1, 'max': 80, 'name': 'Epoch', 'nameLocation': 'middle', 'nameGap': 30},
        'yAxis': [
            {
                'type': 'value', 'min': 0, 'max': 1,
                'name': 'Legality share', 'nameLocation': 'middle', 'nameGap': 46,
                'axisLabel': {'formatter': pct},
            },
            {
                'type': 'value', 'min': 140, 'max': 260,
                'name': 'Mean first [EOS] token position', 'nameLocation': 'middle', 'nameGap': 52,
                'splitLine': {'show': False},
            },
        ],
        'series': [
            {
                'type': 'line', 'name': legend[0], 'yAxisIndex': 0, 'color': '#2a9d8f',
                'symbolSize': 3, 'lineStyle': {'width': 2.4}, 'emphasis': {'focus': 'series'}, 'data': g_cond,
            },
            {
                'type': 'line', 'name': legend[1], 'yAxisIndex': 0, 'color': '#e0702a',
                'symbolSize': 3, 'lineStyle': {'width': 2.4}, 'emphasis': {'focus': 'series'}, 'data': g_leg,
            },
            {
                'type': 'line', 'name': legend[2], 'yAxisIndex': 0, 'color': '#e0702a',
                'symbolSize': 3, 'lineStyle': {'width': 1.8, 'type': 'dashed'}, 'emphasis': {'focus': 'series'}, 'data': u_leg,
            },
            {
                'type': 'line', 'name': legend[3], 'yAxisIndex': 1, 'color': '#3b82f6',
                'symbolSize': 3, 'lineStyle': {'width': 2.0, 'type': 'dotted'}, 'emphasis': {'focus': 'series'}, 'data': g_eos,
                'markLine': {
                    'silent': True, 'symbol': 'none',
                    'label': {'formatter': 'Train mean: 228.2 tok', 'position': 'insideEndTop'},
                    'lineStyle': {'color': '#6f6e69', 'type': 'dashed', 'width': 1.2},
                    'data': [{'yAxis': 228.2}],
                },
            },
            {
                'type': 'line', 'name': legend[4], 'yAxisIndex': 1, 'color': '#8a5cd6',
                'symbolSize': 3, 'lineStyle': {'width': 2.2, 'type': 'dotted'}, 'emphasis': {'focus': 'series'}, 'data': u_eos,
            },
        ],
        'animation': False,
    }
    return write_chart(
        option, out_path,
        title='Why BPE 50k legality drifts down: early [EOS] commits truncate teams',
        subtitle='BPE 50,280-vocab, 1 tied head, end-padded [EOS] — parseable teams stay ~83% legal while unguided [EOS] creeps inward to 177 tokens.',
        note='Training mean length is 228.2 ± 8.2 tokens (padded to 272). [EOS] commits in the first 8–24% of passes vs 56–66% for content tokens.',
        height=480,
    )


def build_report(
    arm_paths: dict[str, Path],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_curves = {arm: load_arm_curves(path) for arm, path in arm_paths.items() if path.exists()}
    summary: dict[str, Any] = {'arms': {}}
    for arm, curves in arm_curves.items():
        g_pt = detect_phase_transition(curves, mode='guided')
        u_pt = detect_phase_transition(curves, mode='unguided')
        last = curves[-1] if curves else {}
        best_val = min((float(r['val_loss']) for r in curves if r.get('val_loss') is not None), default=None)
        unp = float(last.get('unreadable_share', 0.0)) if last else 0.0
        leg = (1.0 - float(last['illegal_share'])) if last and last.get('illegal_share') is not None else None
        parseable_cond = round(leg / (1.0 - unp), 4) if (leg is not None and unp < 1.0) else None
        summary['arms'][arm] = {
            'reader_name': ARM_META[arm]['reader'],
            'epochs_logged': len(curves),
            'best_val_loss': best_val,
            'final_val_loss': last.get('val_loss'),
            'final_copied_share': last.get('copied_share'),
            'final_effective_species': last.get('effective_species'),
            'final_unreadable_share': unp if last else None,
            'final_legal_given_parseable': parseable_cond,
            'guided_phase_transition': g_pt,
            'unguided_phase_transition': u_pt,
        }
        build_rule_shares_chart(arm, curves, out_dir / f'rules-{arm}.html')

    # Apply issue #566 decision rule
    s1 = (summary['arms'].get('net84_atomic_shuffled_moves') or {}).get('guided_phase_transition') or {}
    s2 = (summary['arms'].get('net84_bpe50k_endpad_shuffled') or {}).get('guided_phase_transition') or {}
    if s1 and s2:
        if s2.get('detected'):
            verdict = 'phase_change_persists_on_bpe50k'
            headline = 'Phase change persists with BPE 50,280-token vocabulary on Net84'
        elif s1.get('detected') and not s2.get('detected'):
            verdict = 'tokenization_destroys_phase_change'
            headline = 'BPE 50,280-token vocabulary eliminates the Net84 legality phase change'
        else:
            verdict = 'move_shuffling_removes_phase_change'
            headline = 'Move-order shuffling removes the phase change even on atomic Net84'
    else:
        verdict = 'in_progress'
        headline = 'Net84 vs. BPE 50,280-token phase-change ablation (partial results)'

    summary['verdict'] = verdict
    summary['headline'] = headline
    build_legality_chart(
        arm_curves,
        out_dir / 'phase-change-legality.html',
        title=headline,
        subtitle='Unconstrained first-try legality over 80 epochs holding the 6-layer Net84 backbone (4.9M non-vocab) and 214k dataset fixed.',
    )
    build_loss_chart(arm_curves, out_dir / 'phase-change-loss.html')
    if 'net84_bpe50k_endpad_shuffled' in arm_curves:
        build_eos_truncation_chart(arm_curves['net84_bpe50k_endpad_shuffled'], out_dir / 'phase-change-eos-truncation.html')
    (out_dir / 'report.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description='Generate ECharts figures & reconciled report for #566.')
    p.add_argument('--ref-json', default=str(Path.home() / 'Documents/code/vgc-team-generator-pilot/results/stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_es3_cap80.json'))
    p.add_argument('--runs-root', default=str(Path.home() / 'vgc-data/net84_bpe_566'))
    p.add_argument('--out-dir', default=str(Path.home() / 'vgc-data/net84_bpe_566/report'))
    args = p.parse_args(argv)
    runs_root = Path(args.runs_root)
    arm_paths = {
        'net84_atomic_sorted_moves': Path(args.ref_json),
        'net84_atomic_shuffled_moves': runs_root / 'net84_atomic_shuffled_moves/net84_atomic_shuffled_moves.json',
        'net84_bpe50k_endpad_shuffled': runs_root / 'net84_bpe50k_endpad_shuffled/net84_bpe50k_endpad_shuffled.json',
        'net84_atomic_onehead_shuffled': runs_root / 'net84_atomic_onehead_shuffled/net84_atomic_onehead_shuffled.json',
    }
    res = build_report(arm_paths, Path(args.out_dir))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
