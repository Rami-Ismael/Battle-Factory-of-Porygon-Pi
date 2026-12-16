"""Build an Excalidraw diagram summarizing the #682 eight-model smoke test results.

Validates `artifacts/decision-model-smoke-682/results.json` against `SmokeRunArtifact`
and renders an editable `.excalidraw` scene plus light and dark 2x Retina PNGs via
`code/src/excalidraw_table.py`.

Run:
    uv run --with websockets --with pydantic code/scripts/build_decision_smoke_excalidraw682.py
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

_SCRIPTS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _SCRIPTS_DIR.parent
_SRC_DIR = _CODE_DIR / 'src'
_REPO_ROOT = _CODE_DIR.parent
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import decision_model_smoke as smoke
import excalidraw_table as excal

# Verified Excalidraw v0.18.0 bundled font IDs (#699)
FONT_CODE = 3    # Cascadia (monospace for IDs, numbers, HTTP codes)
FONT_BODY = 6    # Nunito (clean readable body text)
FONT_TITLE = 7   # Lilita One (headings >= 24 px)

# Verified >= 4.5:1 light & dark semantic palette (#699)
PAPER = '#ffffff'
SURFACE = '#f1f3f5'
HEADER_BG = '#343a40'
INK = '#1e1e1e'
MUTED = '#495057'
CAPTION = '#595959'
BORDER = '#6c757d'
GRID_LINE = '#ced4da'

PALETTE: dict[str, dict[str, str]] = {
    'blue': {'tint': '#e7f5ff', 'mid': '#d0ebff', 'accent': '#1864ab', 'deep': '#124c82'},
    'violet': {'tint': '#f3f0ff', 'mid': '#e5dbff', 'accent': '#5f3dc4', 'deep': '#4c2ea6'},
    'teal': {'tint': '#e6fcf5', 'mid': '#c3fae8', 'accent': '#066649', 'deep': '#066649'},
    'amber': {'tint': '#fff9db', 'mid': '#ffec99', 'accent': '#8a4b00', 'deep': '#733d00'},
    'green': {'tint': '#ebfbee', 'mid': '#d3f9d8', 'accent': '#1f6b2e', 'deep': '#1f6b2e'},
    'red': {'tint': '#fff5f5', 'mid': '#ffe3e3', 'accent': '#c92a2a', 'deep': '#a61e1e'},
}

MARGIN_X = 24
MARGIN_Y = 24
CANVAS_W = 1712
TOKEN_NUM_RE = re.compile(r'(?:has\s+|requires\s+|processed_input_tokens":\s*|input token count:\s*)(\d{4,7})')


class RowSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    tone: str
    max_tokens: int
    baseline_tokens: int | None
    baseline_fits: bool
    reject_note: str
    baseline_note: str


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
        roundness: bool = True,
        label: str | None = None,
        font_size: int = 14,
        font_family: int = FONT_BODY,
        text_color: str = INK,
        text_align: str = 'center',
        vertical_align: str = 'middle',
    ) -> str:
        eid = self._id('r')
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
            'roughness': 0,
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

    def diamond(self, cx: float, cy: float, size: float, *, fill: str, stroke: str) -> str:
        eid = self._id('d')
        self.elements.append({
            'type': 'diamond',
            'id': eid,
            'x': round(cx - size / 2),
            'y': round(cy - size / 2),
            'width': round(size),
            'height': round(size),
            'strokeColor': stroke,
            'backgroundColor': fill,
            'fillStyle': 'solid',
            'strokeWidth': 1.8,
            'roughness': 0,
        })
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
            roundness=False,
            label=text,
            font_size=font_size,
            font_family=font_family,
            text_color=color,
            text_align=align,
            vertical_align=valign,
        )

    def arrow(self, x1: float, y1: float, x2: float, y2: float, *, color: str = INK) -> str:
        eid = self._id('a')
        self.elements.append({
            'type': 'arrow',
            'id': eid,
            'x': round(x1),
            'y': round(y1),
            'points': [[0, 0], [round(x2 - x1), round(y2 - y1)]],
            'strokeColor': color,
            'strokeWidth': 2.0,
            'strokeStyle': 'solid',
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
        color: str = GRID_LINE,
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


def _extract_tokens_from_error(msg: str | None) -> int | None:
    if not msg:
        return None
    m = TOKEN_NUM_RE.search(msg)
    return int(m.group(1)) if m else None


def _summarize_row(rep: smoke.ModelSmokeReport) -> RowSummary:
    ctx = rep.context_result
    max_tok = ctx.max_accepted_tokens or 0
    first_bad = next((p for p in ctx.probes if not p.ok), None)
    status = first_bad.status_code if first_bad else None
    err_tok = _extract_tokens_from_error(ctx.first_rejected_error)
    tok_text = f'{err_tok:,}' if err_tok else (f'~{ctx.first_rejected_est_tokens:,}' if ctx.first_rejected_est_tokens else '?')
    suffix = ''
    if rep.spec.model_id == 'microsoft/microsoft-decision-1.1':
        suffix = ' (cap 32,767; retention unverified)'
    elif rep.spec.model_id == 'baseten/mammoth-1':
        suffix = ' (16,000-token ceiling)'
    elif rep.spec.model_id == 'cloudflare/clef':
        suffix = ' (65,529-token ceiling)'
    elif rep.spec.model_id == 'openai/gpt-6-luna-decisions':
        suffix = ' (below 1.05M card)'
    elif rep.typesafe_header_mode == 'default_32k_no_long_context_header':
        suffix = ' (default 32k mode)'
    elif rep.typesafe_header_mode == 'openrouter_managed_262k_long_context':
        suffix = ' (262k long-context mode)'
    reject_note = f'HTTP {status} at {tok_text} tokens{suffix}'

    jev = rep.jev_longest_outcome
    san = rep.jev_longest_sanitized_key_outcome
    if san is not None and san.ok:
        base_tok = san.input_tokens
        return RowSummary(
            tone='amber',
            max_tokens=max_tok,
            baseline_tokens=base_tok,
            baseline_fits=True,
            reject_note=reject_note,
            baseline_note=f'raw key HTTP 400 -> team_5_species PASS ({base_tok:,} tokens)',
        )
    if jev is not None and jev.ok:
        base_tok = jev.input_tokens
        return RowSummary(
            tone='teal',
            max_tokens=max_tok,
            baseline_tokens=base_tok,
            baseline_fits=True,
            reject_note=reject_note,
            baseline_note=f'PASS ({base_tok:,} tokens)',
        )
    base_tok = _extract_tokens_from_error(jev.error_message if jev else None)
    st = jev.status_code if jev else None
    tok_label = f'{base_tok:,} tokens' if base_tok else 'over limit'
    return RowSummary(
        tone='red',
        max_tokens=max_tok,
        baseline_tokens=base_tok,
        baseline_fits=False,
        reject_note=reject_note,
        baseline_note=f'FAIL HTTP {st} ({tok_label} > context ceiling)',
    )


def _draw_header(sb: SceneBuilder, artifact: smoke.SmokeRunArtifact) -> float:
    y = MARGIN_Y
    h = 92
    sb.rect(MARGIN_X, y, CANVAS_W, h, fill=HEADER_BG, stroke=HEADER_BG, stroke_width=1.5)
    sb.text_box(
        MARGIN_X + 24, y + 12, 1280, 38,
        'Decision-Model Smoke Test — What Actually Happened',
        font_size=28, font_family=FONT_TITLE, color=PAPER, align='left', valign='middle',
    )
    sb.text_box(
        MARGIN_X + 24, y + 52, 1280, 28,
        'All 8 benchmark roster models on OpenRouter POST /api/v1/decisions + Native TypeSafe Jev · Measured 2026-12-15 UTC',
        font_size=15, font_family=FONT_BODY, color='#dee2e6', align='left', valign='middle',
    )
    sb.rect(
        MARGIN_X + CANVAS_W - 320, y + 18, 296, 56,
        fill=PALETTE['green']['mid'], stroke=PALETTE['green']['accent'], stroke_width=2.0,
        label=f'Spend: ${artifact.total_estimated_usd:.4f} / ${artifact.cap_usd:.2f} cap\nAll 8 models measured end-to-end',
        font_size=14, font_family=FONT_CODE, text_color=PALETTE['green']['deep'],
    )
    return y + h + 20


def _draw_journey_strip(sb: SceneBuilder, y: float) -> float:
    h = 172
    sb.rect(MARGIN_X, y, CANVAS_W, h, fill=SURFACE, stroke=BORDER, stroke_width=1.5)
    sb.text_box(
        MARGIN_X + 20, y + 10, 600, 24,
        'HOW THE RUN UNFOLDED',
        font_size=13, font_family=FONT_CODE, color=MUTED, align='left', valign='middle',
    )
    steps = [
        (
            '1. Starting State ($0 Cap)',
            'Dec 12 cap left 7 of 8 models\nunmeasured; only Clef Hugging Face\ndemo & Mammoth validator ran.\nSaved OpenRouter key rejected (401).',
            'amber',
        ),
        (
            '2. Route Discovery',
            'Owner approved $1.00 cap.\nChat Completions -> HTTP 400!\nOpenRouter /api/v1/decisions\nreaches all 8 WITH probabilities.',
            'teal',
        ),
        (
            '3. Live Boundary Sweep',
            'Built budget-capped smoke CLI &\n13 unit tests. Probed 2..256 options,\n48-team Jev baseline, & 2-point\nlinear context bisection.',
            'blue',
        ),
        (
            '4. Review & Close',
            'Fixed Jev overhead calibration,\nGemini key check, & GPT-6 Luna\nceiling. Reconciled $0.5497\nsettled receipt & closed ticket.',
            'green',
        ),
    ]
    card_w = 392
    gap = 34
    cx = MARGIN_X + 20
    cy = y + 38
    ch = 118
    for idx, (title, body, tone) in enumerate(steps):
        pal = PALETTE[tone]
        sb.rect(cx, cy, card_w, ch, fill=pal['tint'], stroke=pal['accent'], stroke_width=1.8)
        sb.text_box(
            cx + 12, cy + 10, card_w - 24, 22,
            title, font_size=15, font_family=FONT_BODY, color=pal['deep'], align='left', valign='middle',
        )
        sb.text_box(
            cx + 12, cy + 36, card_w - 24, 74,
            body, font_size=12, font_family=FONT_BODY, color=INK, align='left', valign='top',
        )
        if idx < len(steps) - 1:
            sb.arrow(cx + card_w + 4, cy + ch / 2, cx + card_w + gap - 4, cy + ch / 2, color=INK)
        cx += card_w + gap
    return y + h + 20


def _log_x(tokens: int, bar_x: float, bar_w: float) -> float:
    lo = math.log10(8_000)
    hi = math.log10(1_200_000)
    frac = max(0.0, min(1.0, (math.log10(max(tokens, 8_000)) - lo) / (hi - lo)))
    return bar_x + frac * bar_w


def _draw_context_row(
    sb: SceneBuilder,
    rep: smoke.ModelSmokeReport,
    summary: RowSummary,
    ry: float,
    name_x: float,
    bar_x: float,
    bar_w: float,
    meta_x: float,
    meta_w: float,
) -> None:
    pal = PALETTE[summary.tone]
    sb.text_box(name_x, ry + 5, 310, 20, rep.spec.name, font_size=14, font_family=FONT_BODY, color=INK, valign='middle')
    sb.text_box(
        name_x, ry + 25, 310, 18,
        rep.returned_model or rep.spec.model_id,
        font_size=11, font_family=FONT_CODE, color=CAPTION, valign='middle',
    )

    end_x = _log_x(summary.max_tokens, bar_x, bar_w)
    bw = max(24.0, end_x - bar_x)
    bx = _log_x(summary.baseline_tokens, bar_x, bar_w) if summary.baseline_tokens is not None else None
    diamond_near_right = summary.baseline_fits and bx is not None and (end_x - bx) < 135
    if bw >= 150 and not diamond_near_right:
        bar_label: str | None = f'{summary.max_tokens:,} tokens'
    elif not summary.baseline_fits and bw < 150:
        bar_label = f'{summary.max_tokens:,}'
    else:
        bar_label = None
    sb.rect(
        bar_x, ry + 11, bw, 26,
        fill=pal['mid'], stroke=pal['accent'], stroke_width=1.8,
        label=bar_label, font_size=12, font_family=FONT_CODE, text_color=pal['deep'],
        text_align='center' if (not summary.baseline_fits and bw < 150) else 'right',
        vertical_align='middle',
    )
    if bar_label is None:
        sb.rect(
            bar_x + bw + 8, ry + 13, 118, 22,
            fill=PAPER, stroke='transparent', stroke_width=0, roundness=False,
            label=f'{summary.max_tokens:,} tokens',
            font_size=11, font_family=FONT_CODE, text_color=pal['deep'], text_align='left', vertical_align='middle',
        )

    if bx is not None and summary.baseline_tokens is not None:
        if not summary.baseline_fits:
            sb.line(end_x + 2, ry + 24, bx - 7, ry + 24, color=PALETTE['red']['accent'], stroke_width=2.0, stroke_style='dashed')
            sb.diamond(bx, ry + 24, 14, fill=PALETTE['red']['accent'], stroke=PALETTE['red']['deep'])
            sb.rect(
                bx + 10, ry + 14, 110, 20,
                fill=PALETTE['red']['tint'], stroke=PALETTE['red']['accent'], stroke_width=1.0,
                label=f'{summary.baseline_tokens:,} needed',
                font_size=10, font_family=FONT_CODE, text_color=PALETTE['red']['deep'],
            )
        else:
            sb.diamond(bx, ry + 24, 12, fill=PAPER, stroke=PALETTE['red']['accent'])

    opts_ok = rep.option_result.max_accepted_options
    opts_rej = rep.option_result.first_rejected_options
    sb.text_box(
        meta_x, ry + 5, meta_w, 19,
        f'Options {opts_ok}/{opts_rej} · {summary.reject_note}',
        font_size=12, font_family=FONT_CODE, color=INK, valign='middle',
    )
    sb.text_box(
        meta_x, ry + 25, meta_w, 18,
        f'Jev 48-team: {summary.baseline_note} · ${rep.total_cost_usd:.4f}',
        font_size=12, font_family=FONT_BODY, color=pal['deep'], valign='middle',
    )


def _draw_context_panel(sb: SceneBuilder, y: float, reports: list[smoke.ModelSmokeReport]) -> float:
    ordered = sorted(reports, key=lambda r: r.context_result.max_accepted_tokens or 0, reverse=True)
    row_h = 48
    top_pad = 92
    bot_pad = 36
    h = top_pad + len(ordered) * row_h + bot_pad
    sb.rect(MARGIN_X, y, CANVAS_W, h, fill=PAPER, stroke=BORDER, stroke_width=1.5)
    sb.text_box(
        MARGIN_X + 20, y + 12, 1280, 26,
        'MEASURED CONTEXT WINDOWS (LOG SCALE) · ALL 9 ROUTES CAPPED AT 255 / 256 OPTIONS',
        font_size=16, font_family=FONT_BODY, color=INK, align='left', valign='middle',
    )
    sb.text_box(
        MARGIN_X + 20, y + 38, 1380, 22,
        'Every hosted route returned calibrated probabilities and explicit HTTP 400, 413, or 422 errors past its limit (zero silent truncation).',
        font_size=13, font_family=FONT_BODY, color=MUTED, align='left', valign='middle',
    )
    # Legend for per-row baseline diamond marker
    leg_x = MARGIN_X + 340
    leg_y = y + 64
    sb.diamond(leg_x + 8, leg_y + 10, 12, fill=PAPER, stroke=PALETTE['red']['accent'])
    sb.text_box(
        leg_x + 22, leg_y, 330, 20,
        '48-team baseline fits inside this model\'s window',
        font_size=12, font_family=FONT_BODY, color=INK, align='left', valign='middle',
    )
    sb.diamond(leg_x + 368, leg_y + 10, 12, fill=PALETTE['red']['accent'], stroke=PALETTE['red']['deep'])
    sb.text_box(
        leg_x + 382, leg_y, 380, 20,
        '48-team baseline exceeds this model\'s ceiling (rejected)',
        font_size=12, font_family=FONT_BODY, color=PALETTE['red']['deep'], align='left', valign='middle',
    )

    name_x = MARGIN_X + 20
    bar_x = MARGIN_X + 340
    bar_w = 640
    meta_x = bar_x + bar_w + 20
    meta_w = CANVAS_W - (meta_x - MARGIN_X) - 20
    grid_top = y + top_pad
    grid_bot = grid_top + len(ordered) * row_h

    for idx in range(len(ordered)):
        if idx % 2 == 1:
            sb.rect(
                MARGIN_X + 8, grid_top + idx * row_h, CANVAS_W - 16, row_h,
                fill='#f8f9fa', stroke='transparent', stroke_width=0, roundness=False,
            )

    for tick, label in ((16_000, '16k'), (32_768, '32k'), (65_536, '65k'), (262_144, '262k'), (1_050_000, '1.05M')):
        tx = _log_x(tick, bar_x, bar_w)
        sb.line(tx, grid_top - 4, tx, grid_bot + 4, color=GRID_LINE, stroke_width=1.0, stroke_style='dashed')
        sb.text_box(tx - 28, grid_bot + 8, 56, 18, label, font_size=12, font_family=FONT_CODE, color=CAPTION, align='center')

    for idx, rep in enumerate(ordered):
        _draw_context_row(sb, rep, _summarize_row(rep), grid_top + idx * row_h, name_x, bar_x, bar_w, meta_x, meta_w)

    return y + h + 20


def _draw_takeaways(sb: SceneBuilder, y: float) -> float:
    cards = [
        (
            '1. Decisions API Wins',
            'Chat Completions returned HTTP 400\non both models tested. OpenRouter\nPOST /api/v1/decisions reaches all\n8 with probabilities & billed cost.',
            'teal',
        ),
        (
            '2. Universal 255 Cap',
            'Every maker—including Liquid,\nCloudflare Workers AI, & Microsoft—\nrejected 256 options upstream.\nAll 8 must split 347 species.',
            'blue',
        ),
        (
            '3. Two Reject Baseline',
            'Mammoth 1 (16,000-token ceiling,\ntook 32,895) & Microsoft 1.1\n(32,767 cap, JSON bloated to\n49,470 tokens) reject baseline.',
            'red',
        ),
        (
            '4. Gemini Key Regex',
            'Google Decisions rejected\nteam[5].species (HTTP 400).\nSanitizing to team_5_species\npassed cleanly (28,016 tokens).',
            'amber',
        ),
        (
            '5. Card vs Reality Gaps',
            'GPT-6 Luna failed at ~937k\n(910.6k accepted; below 1.05M card);\nClef Workers AI hard-fails at\n65,529 (unlike 16k Hugging Face demo).',
            'violet',
        ),
    ]
    h = 166
    gap = 20
    cw = (CANVAS_W - gap * (len(cards) - 1)) / len(cards)
    cx = float(MARGIN_X)
    for title, body, tone in cards:
        pal = PALETTE[tone]
        sb.rect(cx, y, cw, h, fill=pal['tint'], stroke=pal['accent'], stroke_width=1.8)
        sb.rect(
            cx, y, cw, 36,
            fill=pal['mid'], stroke=pal['accent'], stroke_width=1.5,
            label=title, font_size=15, font_family=FONT_BODY, text_color=pal['deep'],
        )
        sb.text_box(
            cx + 12, y + 46, cw - 24, h - 56,
            body, font_size=13, font_family=FONT_BODY, color=INK, align='left', valign='top',
        )
        cx += cw + gap
    return y + h + 16


def build_skeleton(artifact: smoke.SmokeRunArtifact) -> list[dict[str, Any]]:
    sb = SceneBuilder()
    y = _draw_header(sb, artifact)
    y = _draw_journey_strip(sb, y)
    y = _draw_context_panel(sb, y, artifact.reports)
    y = _draw_takeaways(sb, y)
    sb.text_box(
        MARGIN_X, y, CANVAS_W, 24,
        'Sources: artifacts/decision-model-smoke-682/results.json · research/decision-model-smoke-results.md · Local serving (vLLM / DSPy lm15) unverified (55 GB weights).',
        font_size=12, font_family=FONT_CODE, color=CAPTION, align='center', valign='middle',
    )
    return sb.elements


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Render the #682 decision-model smoke test Excalidraw scene.')
    parser.add_argument(
        '--results',
        type=Path,
        default=_REPO_ROOT / 'artifacts/decision-model-smoke-682/results.json',
    )
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=_REPO_ROOT / 'artifacts/decision-model-smoke-682',
    )
    parser.add_argument(
        '--notes-copy',
        type=Path,
        default=None,
        help='Optional path to also write an editable copy of the .excalidraw scene.',
    )
    parser.add_argument('--name', default='decision-model-smoke-682')
    parser.add_argument('--scale', type=int, default=2)
    args = parser.parse_args(argv)

    artifact = smoke.SmokeRunArtifact.model_validate_json(args.results.read_text(encoding='utf-8'))
    skeleton = build_skeleton(artifact)
    written = excal.render_scene(skeleton, args.out_dir, args.name, scale=args.scale, background=True)
    if args.notes_copy and written:
        args.notes_copy.parent.mkdir(parents=True, exist_ok=True)
        args.notes_copy.write_bytes(Path(written[0]).read_bytes())
        print(f'Copied editable scene -> {args.notes_copy}', flush=True)
    print('EXCALIDRAW_DONE:', [str(p) for p in written], flush=True)


if __name__ == '__main__':
    main()
