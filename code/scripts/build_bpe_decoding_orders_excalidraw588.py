"""Build a single combined Excalidraw diagram comparing all 11 BPE masked-diffusion decoding orders (#588).

Draws all 11 decoding methods side-by-side inside one editable `.excalidraw` scene (plus light and
dark 2x Retina PNGs via `code/src/excalidraw_table.render_scene`), following the verified Excalidraw
v0.18.0 typography and dual-theme >= 4.5:1 contrast palette from #699:
  - Fonts: Lilita One (7, >= 24 px headings), Nunito (6, body), Cascadia (3, code/formulas/numbers).
  - Palette: dual-theme >= 4.5:1 WCAG contrast verified under Excalidraw's dark-mode invert filter.
  - Each of the 11 cards contains a bespoke visual mini-diagram of the token-selection mechanic,
    its mathematical rule, literature citation where applicable, and measured #588 probe readouts.

Run:
    /tmp/vgc-pilot/.venv/bin/python code/scripts/build_bpe_decoding_orders_excalidraw588.py \
        --results ~/vgc-data/bpe_decoding_orders_probe_588/probe_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _SCRIPTS_DIR.parent
_SRC_DIR = _CODE_DIR / 'src'
_REPO_ROOT = _CODE_DIR.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import excalidraw_table as excal

# Verified Excalidraw v0.18.0 bundled font IDs (#699)
FONT_CODE = 3    # Cascadia (Il1-safe monospace for IDs, formulas, numbers)
FONT_HAND = 5    # Excalifont (annotations)
FONT_BODY = 6    # Nunito (clean readable UI/body text)
FONT_TITLE = 7   # Lilita One (headings >= 24 px)

# Verified >= 4.5:1 light & dark semantic palette (#699)
PAPER = '#ffffff'
SURFACE = '#f1f3f5'
BADGE_BG = '#dee2e6'
HEADER_BG = '#343a40'
INK = '#1e1e1e'
MUTED = '#495057'
CAPTION = '#595959'
BORDER = '#6c757d'

PALETTE: dict[str, dict[str, str]] = {
    'blue': {'tint': '#e7f5ff', 'mid': '#d0ebff', 'accent': '#1864ab', 'deep': '#124c82'},
    'violet': {'tint': '#f3f0ff', 'mid': '#e5dbff', 'accent': '#5f3dc4', 'deep': '#4c2ea6'},
    'teal': {'tint': '#e6fcf5', 'mid': '#c3fae8', 'accent': '#066649', 'deep': '#066649'},
    'amber': {'tint': '#fff9db', 'mid': '#ffec99', 'accent': '#8a4b00', 'deep': '#733d00'},
    'orange': {'tint': '#fff4e6', 'mid': '#ffe8cc', 'accent': '#c44508', 'deep': '#9c3406'},
    'green': {'tint': '#ebfbee', 'mid': '#d3f9d8', 'accent': '#1f6b2e', 'deep': '#1f6b2e'},
    'red': {'tint': '#fff5f5', 'mid': '#ffe3e3', 'accent': '#c92a2a', 'deep': '#a61e1e'},
}

# Canvas geometry (8 px grid)
MARGIN_X = 24
MARGIN_Y = 24
CARD_W = 616
CARD_H = 304
COL_GAP = 32
ROW_GAP = 24
CANVAS_W = 3 * CARD_W + 2 * COL_GAP  # 1912 px


class SceneBuilder:
    """Thin ergonomic builder producing `@excalidraw/excalidraw` skeleton elements."""

    def __init__(self) -> None:
        self.elements: list[dict[str, Any]] = []
        self._seq = 0

    def _id(self, prefix: str) -> str:
        self._seq += 1
        return f'{prefix}-{self._seq}'

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = PAPER,
        stroke: str = BORDER,
        stroke_width: float = 1.5,
        stroke_style: str = 'solid',
        roughness: int = 0,
        roundness: bool = True,
        label: str | None = None,
        font_size: int = 14,
        font_family: int = FONT_BODY,
        text_color: str = INK,
        text_align: str = 'center',
        vertical_align: str = 'middle',
        elem_id: str | None = None,
    ) -> str:
        eid = elem_id or self._id('r')
        el: dict[str, Any] = {
            'type': 'rectangle',
            'id': eid,
            'x': round(x),
            'y': round(y),
            'width': round(w),
            'height': round(h),
            'strokeColor': stroke,
            'backgroundColor': fill,
            'fillStyle': 'solid',
            'strokeWidth': stroke_width,
            'strokeStyle': stroke_style,
            'roughness': roughness,
        }
        if roundness:
            el['roundness'] = {'type': 3}
        if label is not None:
            el['label'] = {
                'text': label,
                'fontSize': font_size,
                'fontFamily': font_family,
                'strokeColor': text_color,
                'textAlign': text_align,
                'verticalAlign': vertical_align,
            }
        self.elements.append(el)
        return eid

    def text_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        font_size: int = 14,
        font_family: int = FONT_BODY,
        color: str = INK,
        align: str = 'left',
        valign: str = 'top',
    ) -> str:
        return self.rect(
            x, y, w, h,
            fill='transparent',
            stroke='transparent',
            stroke_width=0,
            roughness=0,
            roundness=False,
            label=text,
            font_size=font_size,
            font_family=font_family,
            text_color=color,
            text_align=align,
            vertical_align=valign,
        )

    def circle(
        self,
        cx: float,
        cy: float,
        d: float,
        *,
        fill: str,
        stroke: str,
        label: str | None = None,
        font_size: int = 12,
        text_color: str = PAPER,
    ) -> str:
        eid = self._id('c')
        el: dict[str, Any] = {
            'type': 'ellipse',
            'id': eid,
            'x': round(cx - d / 2),
            'y': round(cy - d / 2),
            'width': round(d),
            'height': round(d),
            'strokeColor': stroke,
            'backgroundColor': fill,
            'fillStyle': 'solid',
            'strokeWidth': 1.5,
            'roughness': 0,
        }
        if label is not None:
            el['label'] = {
                'text': label,
                'fontSize': font_size,
                'fontFamily': FONT_CODE,
                'strokeColor': text_color,
                'textAlign': 'center',
                'verticalAlign': 'middle',
            }
        self.elements.append(el)
        return eid

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: str = BORDER,
        stroke_width: float = 2.0,
        stroke_style: str = 'solid',
    ) -> str:
        eid = self._id('a')
        self.elements.append({
            'type': 'arrow',
            'id': eid,
            'x': round(x1),
            'y': round(y1),
            'points': [[0, 0], [round(x2 - x1), round(y2 - y1)]],
            'strokeColor': color,
            'strokeWidth': stroke_width,
            'strokeStyle': stroke_style,
            'roughness': 0,
            'endArrowhead': 'triangle',
        })
        return eid

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: str = BORDER,
        stroke_width: float = 1.5,
        stroke_style: str = 'solid',
    ) -> str:
        eid = self._id('l')
        self.elements.append({
            'type': 'line',
            'id': eid,
            'x': round(x1),
            'y': round(y1),
            'points': [[0, 0], [round(x2 - x1), round(y2 - y1)]],
            'strokeColor': color,
            'strokeWidth': stroke_width,
            'strokeStyle': stroke_style,
            'roughness': 0,
        })
        return eid


def _hw_stats(arm: dict[str, Any]) -> tuple[float, float, int, int]:
    pa = arm.get('per_ask') or {}
    hw = [k for k in ('12/24', '0.531') if k in pa]
    if not hw:
        return float(arm['legal_share']), float(arm['eff5_readable']), int(arm['distinct_lineups']), 0
    leg = sum(pa[k]['legal_count'] for k in hw) / max(sum(pa[k]['n'] for k in hw), 1)
    eff = sum(pa[k]['eff5_readable'] for k in hw) / len(hw)
    lu12 = int(pa['12/24']['distinct_lineups']) if '12/24' in pa else 0
    lu53 = int(pa['0.531']['distinct_lineups']) if '0.531' in pa else 0
    return leg, eff, lu12, lu53


def _fmt_probe_footer(code: str, arms: dict[str, dict[str, Any]] | None) -> str:
    if not arms:
        return 'Probe readout pending full 3-seed #588 run.'
    e1 = arms.get(f'ettin17m:g1:{code}')
    e2 = arms.get(f'ettin17m:g2:{code}')
    b1 = arms.get(f'net84_bpe:g1:{code}')
    b2 = arms.get(f'net84_bpe:g2:{code}')
    parts: list[str] = []
    e_chunks: list[str] = []
    if e1:
        l1, ef1, _, _ = _hw_stats(e1)
        e_chunks.append(f'g1 {l1 * 100:.0f}% (eff5 {ef1:.1f})')
    if e2:
        l2, ef2, lu12, lu53 = _hw_stats(e2)
        e_chunks.append(f'g2 {l2 * 100:.0f}% (eff5 {ef2:.1f}, LU {lu12}/{lu53})')
    if e_chunks:
        parts.append('Ettin #580 (12/24&0.53): ' + ' | '.join(e_chunks))
    b_chunks: list[str] = []
    if b1:
        b_chunks.append(f"g1 {b1['legal_share'] * 100:.0f}% ({b1['unreadable_share'] * 100:.0f}%u)")
    if b2:
        b_chunks.append(f"g2 {b2['legal_share'] * 100:.0f}% ({b2['unreadable_share'] * 100:.0f}%u, LU {b2['distinct_lineups']})")
    if b_chunks:
        parts.append('Net84 #594 (5-ask): ' + ' | '.join(b_chunks))
    elif e2 and e2.get('timing', {}).get('sixth_species_complete_pass') is not None:
        sp_done = e2['timing']['sixth_species_complete_pass']
        parts.append(f'Ettin JSON only · 6th species done pass {sp_done:.0f}/324 (g2)')
    return '\n'.join(parts) if parts else 'Probe readout pending.'


# ---------------------------------------------------------------------------
# Bespoke Visual Mini-Diagrams for All 11 Decoding Methods
# ---------------------------------------------------------------------------

def _draw_bar_slots(
    sb: SceneBuilder,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    pal: dict[str, str],
    slots: list[tuple[str, float, bool]],
    caption: str,
) -> None:
    """Draw 5 masked slots with single probability bars and highlight the picked slot."""
    n = len(slots)
    gap = 12
    slot_w = (w - 24 - gap * (n - 1)) / n
    base_y = y + h - 24
    max_bar_h = h - 52
    sb.text_box(x + 12, y + 4, w - 24, 20, caption, font_size=12, font_family=FONT_BODY, color=MUTED, align='left')
    for i, (lbl, val, picked) in enumerate(slots):
        sx = x + 12 + i * (slot_w + gap)
        bh = max(10, round(max_bar_h * val))
        fill = pal['accent'] if picked else pal['mid']
        stroke = pal['deep'] if picked else pal['accent']
        sb.rect(sx, base_y - bh, slot_w, bh, fill=fill, stroke=stroke, stroke_width=2.0 if picked else 1.2,
                label=f'{val:.2f}' + (' *' if picked else ''), font_size=12, font_family=FONT_CODE,
                text_color=PAPER if picked else pal['deep'], roundness=False)
        sb.text_box(sx, base_y + 2, slot_w, 18, lbl, font_size=11, font_family=FONT_CODE,
                    color=pal['deep'] if picked else MUTED, align='center')


def _draw_margin_slots(sb: SceneBuilder, x: float, y: float, w: float, h: float, pal: dict[str, str]) -> None:
    """Show paired Top-1 vs Top-2 probability bars so margin gap vs raw top-1 is visually unmistakable."""
    slots = [
        ('t0', 0.60, 0.39, False),  # high top-1, tiny margin 0.21
        ('t1', 0.55, 0.12, True),   # lower top-1, LARGEST margin 0.43 -> PICKED!
        ('t2', 0.48, 0.28, False),
        ('t3', 0.52, 0.35, False),
        ('t4', 0.41, 0.30, False),
    ]
    n = len(slots)
    gap = 12
    slot_w = (w - 24 - gap * (n - 1)) / n
    base_y = y + h - 22
    max_bar_h = h - 60
    sb.text_box(x + 12, y + 4, w - 24, 18, 'Paired Top-1 (dark) vs Top-2 (light) probs: picks largest gap Δ = p(1) - p(2)',
                font_size=12, font_family=FONT_BODY, color=MUTED, align='left')
    for i, (lbl, p1, p2, picked) in enumerate(slots):
        sx = x + 12 + i * (slot_w + gap)
        bw = (slot_w - 4) / 2
        h1 = max(12, round(max_bar_h * p1 / 0.7))
        h2 = max(8, round(max_bar_h * p2 / 0.7))
        sb.rect(sx, base_y - h1, bw, h1, fill=pal['accent'] if picked else pal['mid'],
                stroke=pal['deep'], stroke_width=1.8 if picked else 1.0, roundness=False)
        sb.rect(sx + bw + 4, base_y - h2, bw, h2, fill=BADGE_BG, stroke=BORDER, stroke_width=1.0, roundness=False)
        gap_txt = f'Δ={p1 - p2:.2f}' + ('*' if picked else '')
        sb.text_box(sx - 4, base_y - h1 - 19, slot_w + 8, 17, gap_txt, font_size=11, font_family=FONT_CODE,
                    color=pal['deep'] if picked else MUTED, align='center')
        sb.text_box(sx, base_y + 2, slot_w, 16, lbl, font_size=11, font_family=FONT_CODE,
                    color=pal['deep'] if picked else MUTED, align='center')


def _draw_entropy_slots(sb: SceneBuilder, x: float, y: float, w: float, h: float, pal: dict[str, str]) -> None:
    """Show mini probability distributions per slot: razor-sharp (lowest H) vs flat (high H)."""
    dists = [
        ('H=2.4', [0.22, 0.20, 0.19, 0.20, 0.19], False),
        ('H=1.7', [0.42, 0.22, 0.14, 0.12, 0.10], False),
        ('H=0.4*', [0.88, 0.05, 0.03, 0.02, 0.02], True),
        ('H=1.3', [0.55, 0.25, 0.10, 0.06, 0.04], False),
        ('H=2.1', [0.28, 0.24, 0.18, 0.16, 0.14], False),
    ]
    n = len(dists)
    gap = 10
    box_w = (w - 24 - gap * (n - 1)) / n
    sb.text_box(x + 12, y + 4, w - 24, 20, 'Per-slot vocab distribution p_i(v): picks sharpest (lowest Shannon entropy H)',
                font_size=12, font_family=FONT_BODY, color=MUTED, align='left')
    for i, (lbl, vals, picked) in enumerate(dists):
        bx = x + 12 + i * (box_w + gap)
        by = y + 26
        bh = h - 50
        sb.rect(bx, by, box_w, bh, fill=pal['tint'] if picked else SURFACE,
                stroke=pal['accent'] if picked else BORDER, stroke_width=2.0 if picked else 1.0, roundness=True)
        mini_w = (box_w - 14) / len(vals)
        for j, v in enumerate(vals):
            mh = max(4, round((bh - 10) * v))
            sb.rect(bx + 7 + j * mini_w, by + bh - 5 - mh, max(4, mini_w - 2), mh,
                    fill=pal['accent'] if picked else BORDER, stroke='transparent', stroke_width=0, roundness=False)
        sb.text_box(bx, y + h - 22, box_w, 18, lbl, font_size=11, font_family=FONT_CODE,
                    color=pal['deep'] if picked else MUTED, align='center')


def _draw_cond_decoupled(
    sb: SceneBuilder,
    x: float,
    y: float,
    w: float,
    _h: float,
    pal: dict[str, str],
    *,
    metric_label: str,
) -> None:
    """Two-branch diagram: unguided p_cond selects position i*, guided g=2 draws token x_0."""
    red_p = PALETTE['red']
    sb.text_box(x + 12, y + 4, w - 24, 20, 'Decouples WHERE to unmask (unguided p_cond) from WHAT to draw (guided g = 2.0)',
                font_size=12, font_family=FONT_BODY, color=MUTED, align='left')
    bx1, bw = x + 12, 232
    by_top, by_bot, bh = y + 28, y + 72, 34
    sb.rect(bx1, by_top, bw, bh, fill=pal['mid'], stroke=pal['accent'], stroke_width=1.8,
            label=f'Unguided p_cond -> {metric_label}', font_size=12, font_family=FONT_CODE, text_color=pal['deep'])
    sb.rect(bx1, by_bot, bw, bh, fill=red_p['tint'], stroke=red_p['accent'], stroke_width=1.5, stroke_style='dashed',
            label='Guided g=2.0 -> draw token x_0', font_size=12, font_family=FONT_CODE, text_color=red_p['deep'])

    mx, mw = bx1 + bw + 34, 130
    sb.rect(mx, by_top, mw, bh, fill=pal['accent'], stroke=pal['deep'], stroke_width=1.8,
            label='Pick slot i*', font_size=13, font_family=FONT_BODY, text_color=PAPER)
    sb.rect(mx, by_bot, mw, bh, fill=red_p['mid'], stroke=red_p['accent'], stroke_width=1.5,
            label='Sample x_0[i*]', font_size=13, font_family=FONT_BODY, text_color=red_p['deep'])
    sb.arrow(bx1 + bw, by_top + bh / 2, mx, by_top + bh / 2, color=pal['accent'])
    sb.arrow(bx1 + bw, by_bot + bh / 2, mx, by_bot + bh / 2, color=red_p['accent'])

    cx = mx + mw + 28
    cw = x + w - 12 - cx
    sb.rect(cx, by_top + 10, cw, 58, fill=SURFACE, stroke=INK, stroke_width=1.8,
            label='Commit\nx_0 @ i*', font_size=13, font_family=FONT_CODE, text_color=INK)
    sb.arrow(mx + mw, by_top + bh / 2, cx, by_top + 28, color=pal['accent'])
    sb.arrow(mx + mw, by_bot + bh / 2, cx, by_top + 50, color=red_p['accent'])


def _draw_tempered(sb: SceneBuilder, x: float, y: float, w: float, h: float, pal: dict[str, str]) -> None:
    """Proportional position roulette P(i*) ∝ max_v p_i(v) picking a non-argmax slot stochastically."""
    sb.text_box(x + 12, y + 4, w - 24, 18, 'Stochastic position draw: P(pick i) ∝ max_v p_i(v) (T_pos = 1.0, not hard argmax)',
                font_size=12, font_family=FONT_BODY, color=MUTED, align='left')
    weights = [('t0: 0.88', 0.34, False), ('t1: 0.64*', 0.25, True), ('t2: 0.52', 0.20, False), ('t3: 0.35', 0.13, False), ('t4: 0.21', 0.08, False)]
    bar_x = x + 12
    bar_y = y + 28
    bar_w = w - 24
    bar_h = 34
    cur = bar_x
    pick_cx = bar_x
    for lbl, frac, picked in weights:
        seg_w = round(bar_w * frac)
        sb.rect(cur, bar_y, seg_w, bar_h, fill=pal['accent'] if picked else pal['mid'],
                stroke=pal['deep'] if picked else pal['accent'], stroke_width=2.0 if picked else 1.2,
                label=lbl if seg_w >= 68 else '', font_size=11, font_family=FONT_CODE,
                text_color=PAPER if picked else pal['deep'], roundness=False)
        if picked:
            pick_cx = cur + seg_w / 2
        cur += seg_w
    sb.arrow(pick_cx, bar_y + bar_h + 20, pick_cx, bar_y + bar_h + 3, color=pal['deep'], stroke_width=2.2)
    sb.text_box(x + 12, y + h - 24, w - 24, 18,
                'Random draw u ~ U(0,1) picks runner-up t1 (0.64) -> breaks mode collapse',
                font_size=12, font_family=FONT_HAND, color=pal['deep'], align='center')


def _draw_sequence_slots(
    sb: SceneBuilder,
    x: float,
    y: float,
    w: float,
    h: float,
    pal: dict[str, str],
    *,
    caption: str,
    slots: list[tuple[str, str]],
    arrows: bool = False,
) -> None:
    """Draw 6 token/field boxes with numbered commit order badges cleanly above each box."""
    n = len(slots)
    gap = 16 if arrows else 10
    bw = (w - 24 - gap * (n - 1)) / n
    by = y + 50
    bh = 36
    sb.text_box(x + 12, y + 4, w - 24, 18, caption, font_size=12, font_family=FONT_BODY, color=MUTED, align='left')
    for i, (lbl, badge) in enumerate(slots):
        bx = x + 12 + i * (bw + gap)
        sb.circle(bx + bw / 2, by - 13, 20, fill=pal['accent'], stroke=pal['deep'], label=badge, font_size=11, text_color=PAPER)
        sb.rect(bx, by, bw, bh, fill=pal['mid'], stroke=pal['accent'], stroke_width=1.5,
                label=lbl, font_size=12, font_family=FONT_CODE, text_color=pal['deep'])
        if arrows and i < n - 1:
            sb.arrow(bx + bw + 2, by + bh / 2, bx + bw + gap - 2, by + bh / 2, color=pal['accent'], stroke_width=1.8)
    sb.text_box(x + 12, y + h - 22, w - 24, 18,
                'Fixed schedule: projects only k = 1 chosen position per pass (2-3x faster)',
                font_size=11, font_family=FONT_HAND, color=MUTED, align='center')


def _draw_two_stage_species(
    sb: SceneBuilder,
    x: float,
    y: float,
    w: float,
    _h: float,
    pal: dict[str, str],
    *,
    rule_short: str,
) -> None:
    """Two-stage barrier: Stage 1 (60 species tokens) -> Stage 2 (264 set tokens)."""
    sb.text_box(x + 12, y + 4, w - 24, 18,
                f'Hard stage gate via batcher.slot_positions("species"): {rule_short} inside each stage',
                font_size=12, font_family=FONT_BODY, color=MUTED, align='left')
    s1_x, s1_y, s1_w, s1_h = x + 12, y + 28, 224, 74
    s2_x, s2_y, s2_w, s2_h = x + 12 + 224 + 58, y + 28, w - 24 - 224 - 58, 74
    sb.rect(s1_x, s1_y, s1_w, s1_h, fill=pal['mid'], stroke=pal['accent'], stroke_width=2.0,
            label=f'STAGE 1 · Passes 1–60\nAll 6 Species spans\n({rule_short})',
            font_size=12, font_family=FONT_CODE, text_color=pal['deep'])
    sb.rect(s2_x, s2_y, s2_w, s2_h, fill=pal['tint'], stroke=pal['accent'], stroke_width=1.5, stroke_style='dashed',
            label=f'STAGE 2 · Passes 61–324\n264 Set tokens (Ab, It, Mv, Na, SP)\n({rule_short})',
            font_size=12, font_family=FONT_CODE, text_color=pal['deep'])
    arrow_y = s1_y + s1_h / 2 + 8
    sb.arrow(s1_x + s1_w + 6, arrow_y, s2_x - 6, arrow_y, color=pal['deep'], stroke_width=2.4)
    sb.text_box(s1_x + s1_w + 2, arrow_y - 26, 54, 18, '60/60', font_size=11, font_family=FONT_CODE,
                color=pal['deep'], align='center')


# ---------------------------------------------------------------------------
# Card Definitions (All 11 Methods + Legend Card = 4 x 3 Grid)
# ---------------------------------------------------------------------------

METHOD_CARDS: tuple[dict[str, Any], ...] = (
    # Row 1: Primary Control + Uncertainty-Based
    dict(
        code='confidence',
        reader='1. Confidence order',
        scope='Both BPE · Control',
        palette='blue',
        formula='i* = argmax_i p_i(x_0)   over masked positions',
        blurb='Primary BPE control. Fast lock-in on easy tokens; suffers move splicing at g=1 and line-up collapse at g=2.',
        kind='confidence',
    ),
    dict(
        code='margin',
        reader='2. Top-2 probability margin',
        scope='Both BPE · Uncertainty',
        palette='violet',
        formula='i* = argmax_i (p_i^(1) - p_i^(2))   [Kim et al., ICML 2025 / Dream 7B]',
        blurb='Unmasks positions where the top choice cleanly beats the runner-up, delaying ambiguous 50/50 multi-token splits.',
        kind='margin',
    ),
    dict(
        code='entropy',
        reader='3. Lowest entropy',
        scope='Both BPE · Uncertainty',
        palette='violet',
        formula='i* = argmin_i H(p_i) = argmax_i sum_v p log p   [Dream 7B / SDDC 2026]',
        blurb='Uses full 50,280-token distribution sharpness (identical to normalized entropy on a shared BPE vocabulary).',
        kind='entropy',
    ),
    # Row 2: CFG-Decoupled Uncertainty + Stochastic Adaptive
    dict(
        code='cond_margin',
        reader='4. Conditional-decoupled Top-2 margin',
        scope='Both BPE · g = 2.0',
        palette='teal',
        formula='i* = argmax_i (p_cond^(1) - p_cond^(2)) ; draw x_0 ~ guided',
        blurb='Scores Top-2 margin strictly on unguided p_cond so CFG cannot hijack unmask order toward repetitive high-win slots.',
        kind='cond_margin',
    ),
    dict(
        code='cond_entropy',
        reader='5. Conditional-decoupled Lowest entropy',
        scope='Both BPE · g = 2.0',
        palette='teal',
        formula='i* = argmin_i H(p_cond,i) ; draw x_0 ~ guided',
        blurb='Scores full-vocab Shannon entropy on unguided p_cond while still drawing tokens from CFG g = 2.0 logits.',
        kind='cond_entropy',
    ),
    dict(
        code='tempered_confidence_t1',
        reader='6. Position-tempered confidence (T=1)',
        scope='Both BPE · Stochastic',
        palette='amber',
        formula='i* ~ Categorical(max_v p_i(v)), T_pos = 1.0   [Olausson et al., COLM 2026]',
        blurb='Samples the next position proportionally to max probability instead of hard argmax, expanding diversity cleanly.',
        kind='tempered',
    ),
    # Row 3: Non-Adaptive Baselines (+ Legend Card in Col 3)
    dict(
        code='random_perm',
        reader='7. Random permutation',
        scope='Both BPE · Order-free',
        palette='orange',
        formula='pi ~ Uniform(S_M) per team   [LLaDA Algorithm 4]',
        blurb='Order-free baseline keyed strictly by (row_seed, "order"). Breaks high-confidence [PAD]/[EOS] lock-in completely.',
        kind='random_perm',
    ),
    dict(
        code='left_to_right',
        reader='8. Left-to-right order',
        scope='Both BPE · Fixed',
        palette='orange',
        formula='i_t = 0, 1, ..., M - 1   (ascending masked token index)',
        blurb='Autoregressive subword-contiguity test: completes every multi-token name contiguously left-to-right.',
        kind='left_to_right',
    ),
    # Row 4: Field-Structured Orders (Ettin 17M Fixed-Width JSON Canvas Only)
    dict(
        code='species_first',
        reader='9. Species-first order',
        scope='Ettin 17M JSON only',
        palette='green',
        formula='Fixed spans: species -> ability -> item -> moves -> nature -> statPoints',
        blurb='Domain-structured fixed order via batcher.slot_positions, left-to-right within every JSON field span.',
        kind='species_first',
    ),
    dict(
        code='species_then_confidence',
        reader='10. Confidence set after species',
        scope='Ettin 17M JSON only',
        palette='green',
        formula='Passes 1-60: argmax p_i(x_0) on species -> Passes 61-324: on sets',
        blurb='Locks all 6 species spans first under confidence order, then fills coherent abilities, items, moves, and stats.',
        kind='species_then_confidence',
    ),
    dict(
        code='species_then_margin',
        reader='11. Top-2 margin set after species',
        scope='Ettin 17M JSON only',
        palette='green',
        formula='Passes 1-60: Top-2 margin on species -> Passes 61-324: on sets',
        blurb='Combines domain-first species anchoring with uncertainty-based Top-2 probability margin inside both stages.',
        kind='species_then_margin',
    ),
)


def _draw_card_diagram(
    sb: SceneBuilder,
    kind: str,
    x: float,
    y: float,
    w: float,
    h: float,
    pal: dict[str, str],
) -> None:
    dispatch: dict[str, Any] = {
        'confidence': lambda: _draw_bar_slots(
            sb, x, y, w, h, pal=pal,
            slots=[('t0', 0.42, False), ('t1', 0.89, True), ('t2', 0.56, False), ('t3', 0.71, False), ('t4', 0.35, False)],
            caption='Single drawn-token confidence p_i(x_0) per masked slot: picks highest bar (*)',
        ),
        'margin': lambda: _draw_margin_slots(sb, x, y, w, h, pal),
        'entropy': lambda: _draw_entropy_slots(sb, x, y, w, h, pal),
        'cond_margin': lambda: _draw_cond_decoupled(sb, x, y, w, h, pal, metric_label='Top-2 margin'),
        'cond_entropy': lambda: _draw_cond_decoupled(sb, x, y, w, h, pal, metric_label='Lowest H(p)'),
        'tempered': lambda: _draw_tempered(sb, x, y, w, h, pal),
        'random_perm': lambda: _draw_sequence_slots(
            sb, x, y, w, h, pal,
            caption='Independent uniform random permutation pi ~ Uniform(S_M) per team:',
            slots=[('Sp', '4'), ('Ab', '1'), ('It', '6'), ('Mv', '2'), ('Na', '5'), ('SP', '3')],
            arrows=False,
        ),
        'left_to_right': lambda: _draw_sequence_slots(
            sb, x, y, w, h, pal,
            caption='Strict ascending index 0 -> M-1 (contiguous BPE subword decoding):',
            slots=[('tok 0', '1'), ('tok 1', '2'), ('tok 2', '3'), ('tok 3', '4'), ('tok 4', '5'), ('tok 5', '6')],
            arrows=True,
        ),
        'species_first': lambda: _draw_sequence_slots(
            sb, x, y, w, h, pal,
            caption='Fixed JSON field progression (left-to-right within each field span):',
            slots=[('Species', '1'), ('Ability', '2'), ('Item', '3'), ('Moves', '4'), ('Nature', '5'), ('StatPts', '6')],
            arrows=True,
        ),
        'species_then_confidence': lambda: _draw_two_stage_species(sb, x, y, w, h, pal, rule_short='argmax p_i(x_0)'),
        'species_then_margin': lambda: _draw_two_stage_species(sb, x, y, w, h, pal, rule_short='Top-2 margin'),
    }
    dispatch[kind]()


def _draw_method_card(
    sb: SceneBuilder,
    x: float,
    y: float,
    card: dict[str, Any],
    arms: dict[str, dict[str, Any]] | None,
) -> None:
    pal = PALETTE[card['palette']]
    sb.rect(x, y, CARD_W, CARD_H, fill=PAPER, stroke=pal['accent'], stroke_width=2.0, roundness=False)
    hdr_h = 44
    sb.rect(x, y, CARD_W, hdr_h, fill=pal['mid'], stroke=pal['accent'], stroke_width=1.5, roundness=False)
    pill_w = 224
    sb.text_box(x + 14, y + 10, CARD_W - pill_w - 32, 26, card['reader'], font_size=16, font_family=FONT_BODY, color=pal['deep'], align='left', valign='middle')
    badge_txt = card['code'] if len(card['code']) >= 18 else f"{card['code']} · {card['scope'].split(' · ')[-1]}"
    if len(badge_txt) > 26:
        badge_txt = card['code']
    sb.rect(x + CARD_W - pill_w - 10, y + 8, pill_w, 28, fill=pal['accent'], stroke=pal['deep'], stroke_width=1.0,
            label=badge_txt, font_size=11, font_family=FONT_CODE, text_color=PAPER)

    diag_x, diag_y, diag_w, diag_h = x + 12, y + hdr_h + 10, CARD_W - 24, 114
    sb.rect(diag_x, diag_y, diag_w, diag_h, fill=PAPER, stroke=BORDER, stroke_width=1.0, stroke_style='dashed', roundness=True)
    _draw_card_diagram(sb, card['kind'], diag_x, diag_y, diag_w, diag_h, pal)

    sb.text_box(x + 14, diag_y + diag_h + 8, CARD_W - 28, 22, card['formula'],
                font_size=12, font_family=FONT_CODE, color=pal['deep'], align='left')
    sb.text_box(x + 14, diag_y + diag_h + 30, CARD_W - 28, 38, card['blurb'],
                font_size=12, font_family=FONT_BODY, color=MUTED, align='left')

    foot_y = y + CARD_H - 54
    sb.rect(x + 10, foot_y, CARD_W - 20, 46, fill=pal['tint'], stroke=pal['accent'], stroke_width=1.0,
            label=_fmt_probe_footer(card['code'], arms), font_size=11, font_family=FONT_CODE,
            text_color=INK, text_align='left', vertical_align='middle')


def _draw_legend_card(sb: SceneBuilder, x: float, y: float, arms: dict[str, dict[str, Any]] | None) -> None:
    """Companion visual legend & probe summary card in Row 3, Column 3."""
    sb.rect(x, y, CARD_W, CARD_H, fill=SURFACE, stroke=HEADER_BG, stroke_width=2.0, roundness=False)
    sb.rect(x, y, CARD_W, 44, fill=HEADER_BG, stroke=HEADER_BG, stroke_width=1.0, roundness=False,
            label='Family Colour Key & #588 Probe Takeaways', font_size=16, font_family=FONT_BODY, text_color=PAPER)

    families = [
        ('blue', 'Primary control: Confidence order (confidence)'),
        ('violet', 'Uncertainty-based: Top-2 margin & Lowest entropy'),
        ('teal', 'CFG-decoupled: scores unguided p_cond, draws guided g=2'),
        ('amber', 'Stochastic adaptive: Position-tempered confidence (T=1)'),
        ('orange', 'Order-free & fixed layout: Random perm & Left-to-right'),
        ('green', 'Field-structured (Ettin 17M 644-token JSON canvas only)'),
    ]
    cy = y + 56
    for pkey, desc in families:
        pal = PALETTE[pkey]
        sb.rect(x + 16, cy + 2, 18, 18, fill=pal['accent'], stroke=pal['deep'], stroke_width=1.0, roundness=False)
        sb.text_box(x + 42, cy, CARD_W - 58, 22, desc, font_size=13, font_family=FONT_BODY, color=INK, align='left', valign='middle')
        cy += 26

    # Dynamic headline summary from probe_results.json
    if arms:
        e2_arms = [a for a in arms.values() if a['checkpoint'] == 'ettin17m' and abs(a['guidance'] - 2.0) < 1e-6]
        e2_best = max(e2_arms, key=lambda a: (_hw_stats(a)[0] >= 0.85, _hw_stats(a)[1], _hw_stats(a)[0]), default=None)
        e1_arms = [a for a in arms.values() if a['checkpoint'] == 'ettin17m' and abs(a['guidance'] - 1.0) < 1e-6]
        e1_best = max(e1_arms, key=lambda a: (_hw_stats(a)[0] >= 0.90, _hw_stats(a)[1]), default=None)
        b1_arms = [a for a in arms.values() if a['checkpoint'] == 'net84_bpe' and abs(a['guidance'] - 1.0) < 1e-6]
        b1_best = max(b1_arms, key=lambda a: a['legal_share'], default=None)
        lines = []
        if e2_best:
            l2, ef2, _, _ = _hw_stats(e2_best)
            lines.append(f"Best Ettin #580 g2 (>85% hw): {e2_best['reader']} ({l2 * 100:.1f}%, eff5 {ef2:.1f})")
        if e1_best:
            l1, ef1, _, _ = _hw_stats(e1_best)
            lines.append(f"Best Ettin #580 g1 (>90% hw): {e1_best['reader']} ({l1 * 100:.1f}%, eff5 {ef1:.1f})")
        if b1_best:
            lines.append(f"Best Net84 #594 g1: {b1_best['reader']} ({b1_best['legal_share'] * 100:.1f}% vs 10% conf)")
        takeaway = '\n'.join(lines)
    else:
        takeaway = 'Cite: Kim et al. (ICML 2025), Dream 7B, Pynadath & Zhang (2026 sddc), Olausson et al. (COLM 2026).'
    sb.rect(x + 12, y + CARD_H - 80, CARD_W - 24, 68, fill=PAPER, stroke=BORDER, stroke_width=1.2,
            label=takeaway, font_size=12, font_family=FONT_CODE, text_color=INK, text_align='left', vertical_align='middle')


def build_skeleton(arms: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    sb = SceneBuilder()

    # 1. Main Header Banner
    sb.rect(MARGIN_X, MARGIN_Y, CANVAS_W, 96, fill=HEADER_BG, stroke=HEADER_BG, stroke_width=1.5, roundness=True)
    sb.text_box(
        MARGIN_X + 24, MARGIN_Y + 12, CANVAS_W - 48, 42,
        'BPE Masked Diffusion: All 11 Decoding Orders Side-by-Side (#588)',
        font_size=30, font_family=FONT_TITLE, color=PAPER, align='left', valign='middle',
    )
    sb.text_box(
        MARGIN_X + 24, MARGIN_Y + 56, CANVAS_W - 48, 28,
        'Shared across every method: 1 token per pass · plain carry-over (no remasking) · temperature = 1.0 · top_p = 1.0 · legal tables OFF · Stat Alignment repair OFF',
        font_size=15, font_family=FONT_BODY, color='#dee2e6', align='left', valign='middle',
    )

    # 2. Shared 1-Pass Loop Mechanics Strip
    flow_y = MARGIN_Y + 112
    flow_h = 76
    sb.rect(MARGIN_X, flow_y, CANVAS_W, flow_h, fill=SURFACE, stroke=BORDER, stroke_width=1.5, roundness=True)
    steps = [
        ('1. Masked BPE Canvas', '644-tok Ettin JSON or 272-tok [EOS]', PAPER, BORDER, INK),
        ('2. Forward Pass', 'Logits at remaining masked slots', PAPER, BORDER, INK),
        ('3. Decoding Order Picks 1 Slot i*', 'ONLY THIS STEP VARIES ACROSS THE 11 CARDS', PALETTE['violet']['mid'], PALETTE['violet']['accent'], PALETTE['violet']['deep']),
        ('4. Sample Token x_0', 'Categorical draw (T = 1.0, top_p = 1.0)', PAPER, BORDER, INK),
        ('5. Monotonic Carry-Over', 'Lock x_0 at i*, repeat M passes', PAPER, BORDER, INK),
    ]
    step_w = 342
    step_gap = 40
    sx = MARGIN_X + 22
    for idx, (st_title, st_sub, fill, stroke, tc) in enumerate(steps):
        sb.rect(sx, flow_y + 12, step_w, 52, fill=fill, stroke=stroke, stroke_width=2.0 if idx == 2 else 1.2,
                label=f'{st_title}\n{st_sub}', font_size=13, font_family=FONT_BODY, text_color=tc)
        if idx < len(steps) - 1:
            sb.arrow(sx + step_w + 4, flow_y + 38, sx + step_w + step_gap - 4, flow_y + 38, color=INK, stroke_width=2.0)
        sx += step_w + step_gap

    # 3. Four 3-Column Rows (11 Method Cards + 1 Legend Card)
    grid_y = flow_y + flow_h + 24
    # Map the 11 cards into (row, col) with Legend at (2, 2)
    positions: list[tuple[int, int, dict[str, Any] | None]] = [
        (0, 0, METHOD_CARDS[0]), (0, 1, METHOD_CARDS[1]), (0, 2, METHOD_CARDS[2]),
        (1, 0, METHOD_CARDS[3]), (1, 1, METHOD_CARDS[4]), (1, 2, METHOD_CARDS[5]),
        (2, 0, METHOD_CARDS[6]), (2, 1, METHOD_CARDS[7]), (2, 2, None),
        (3, 0, METHOD_CARDS[8]), (3, 1, METHOD_CARDS[9]), (3, 2, METHOD_CARDS[10]),
    ]
    for r, c, card in positions:
        cx = MARGIN_X + c * (CARD_W + COL_GAP)
        cy = grid_y + r * (CARD_H + ROW_GAP)
        if card is None:
            _draw_legend_card(sb, cx, cy, arms)
        else:
            _draw_method_card(sb, cx, cy, card, arms)

    # 4. Citation Footer
    foot_y = grid_y + 4 * (CARD_H + ROW_GAP) - 8
    sb.text_box(
        MARGIN_X, foot_y, CANVAS_W, 24,
        'References: Kim et al. (ICML 2025, arXiv:2502.06768) & Dream 7B (DreamLM/Dream) [margin, entropy] · Pynadath & Zhang (2026, patrickpynadath1/sddc) [entropy] · Olausson et al. (COLM 2026) [tempered confidence] · LLaDA Alg. 4 [random perm].',
        font_size=12, font_family=FONT_BODY, color=CAPTION, align='center',
    )
    return sb.elements


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description='Render the combined 11-method BPE decoding orders Excalidraw scene (#588)')
    p.add_argument('--results', default=None, help='Optional probe_results.json to populate measured readouts')
    p.add_argument('--out-dir', default=str(_REPO_ROOT / 'artifacts/bpe-decoding-orders-probe-588'))
    p.add_argument('--notes-copy', default=str(_REPO_ROOT / 'notes/BPE decoding orders — all 11 methods.excalidraw'))
    p.add_argument('--name', default='bpe-decoding-orders-all-11-methods')
    p.add_argument('--scale', type=int, default=2)
    args = p.parse_args(argv)

    arms: dict[str, dict[str, Any]] | None = None
    if args.results and Path(args.results).exists():
        arms = json.loads(Path(args.results).read_text(encoding='utf-8')).get('arms')

    skeleton = build_skeleton(arms)
    written = excal.render_scene(skeleton, Path(args.out_dir), args.name, scale=args.scale, background=True)
    if args.notes_copy and written:
        notes_path = Path(args.notes_copy)
        notes_path.parent.mkdir(parents=True, exist_ok=True)
        notes_path.write_bytes(Path(written[0]).read_bytes())
        print(f'Copied editable scene -> {notes_path}', flush=True)
    print('EXCALIDRAW_DONE:', [str(p) for p in written], flush=True)


if __name__ == '__main__':
    main()
