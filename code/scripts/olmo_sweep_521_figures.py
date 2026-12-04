"""Build four storyboarded light/dark ECharts overview figures for the #521 OLMo checkpoint sweep.

Reads `artifacts/olmo-checkpoint-sweep-521/sweep_summary.json` (produced by
`code/scripts/score_olmo_sweep_521.py score`) and writes four standalone HTML pages
using `write_chart` from `code/src/echarts_chart.py`:

1. `paste-bpb-trajectories.html` — Probe 1A Bits-per-Byte over cumulative training tokens
2. `kandpal-frequency-scaling.html` — Probe 1B accuracy across Infini-gram co-occurrence bins
3. `he-directional-asymmetry.html` — Probe 1C forward-vs-reverse gap across frequency regimes
4. `rule-violation-trajectories.html` — Probe 2A legality and key rule-violation shares (Reg F vs Reg M-B)

    /tmp/vgc-pilot/.venv/bin/python code/scripts/olmo_sweep_521_figures.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
if str(CODE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "src"))

from echarts_chart import write_chart
from olmo_sweep_521_benchmark import REGF_FORMAT, REGMB_FORMAT

DEFAULT_ARTIFACT_DIR = REPO_DIR / "artifacts" / "olmo-checkpoint-sweep-521"

MODEL_STYLE: dict[str, tuple[str, str]] = {
    "olmo2_1b": ("OLMo 2 1B (Dec 2023)", "#475569"),
    "olmo2_7b": ("OLMo 2 7B (Dec 2023)", "#1d4ed8"),
    "olmo2_13b": ("OLMo 2 13B (Dec 2023)", "#6d28d9"),
    "olmo2_32b": ("OLMo 2 32B final (Dec 2023)", "#b91c1c"),
    "olmo3_7b": ("OLMo 3 7B (Mid-2025)", "#0f766e"),
}

DARK_PALETTE: dict[str, str] = {
    "#475569": "#94a3b8",
    "#1d4ed8": "#60a5fa",
    "#6d28d9": "#c084fc",
    "#b91c1c": "#f87171",
    "#0f766e": "#2dd4bf",
    "#b45309": "#fbbf24",
}


def _checkpoints_by_model(summary: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for c in summary.get("checkpoints") or []:
        grouped.setdefault(str(c["model_id"]), []).append(c)
    for rows in grouped.values():
        rows.sort(key=lambda r: (float(r["total_tokens_b"]), 1 if r["stage"] == "final" else 0))
    return grouped


def _build_1a_option(summary: dict[str, Any]) -> tuple[dict[str, Any], str, str, str]:
    grouped = _checkpoints_by_model(summary)
    series: list[dict[str, Any]] = []
    for mid, (label, color) in MODEL_STYLE.items():
        rows = grouped.get(mid) or []
        if not rows:
            continue
        pts = [
            [max(float(r["total_tokens_b"]), 0.5), round(float(r["probe_1a"]["regf_ev"]["bpb"]), 4), r["revision"]]
            for r in rows
            if r.get("probe_1a", {}).get("regf_ev")
        ]
        if not pts:
            continue
        series.append(
            {
                "name": f"{label} — Reg F EV",
                "type": "scatter" if len(pts) == 1 else "line",
                "symbolSize": 10 if len(pts) == 1 else 6,
                "smooth": False,
                "data": pts,
                "itemStyle": {"color": color},
                "lineStyle": {"width": 2.4, "color": color},
                "emphasis": {"focus": "series"},
            }
        )
    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 4, "type": "plain"},
        "grid": {"left": 68, "right": 32, "top": 84, "bottom": 88},
        "xAxis": {
            "type": "log",
            "name": "Cumulative training tokens (billions; step 0 plotted at 0.5B)",
            "nameLocation": "middle",
            "nameGap": 26,
            "min": 0.4,
            "max": 8000,
        },
        "yAxis": {
            "type": "value",
            "name": "Bits per byte (lower is better)",
            "nameGap": 14,
        },
        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 8}],
        "series": series,
    }
    return (
        option,
        "Probe 1A: VGC 2024 Regulation F Paste Bits-per-Byte Across Training",
        "Lower bits-per-byte (BPB) means stronger native Showdown paste modeling across 250 deduplicated Regulation F teams.",
        "Tokens on log scale; step 0 anchored at 0.5B. Compare OLMo 2 7B (Dec 2023) vs OLMo 3 7B (Mid-2025) for Prediction P2.",
    )


def _build_1b_option(summary: dict[str, Any]) -> tuple[dict[str, Any], str, str, str]:
    finals = [c for c in (summary.get("checkpoints") or []) if c.get("stage") == "final" and c.get("probe_1b")]
    finals.sort(key=lambda c: list(MODEL_STYLE).index(c["model_id"]) if c["model_id"] in MODEL_STYLE else 99)
    bins = [b["bin"] for b in (finals[0]["probe_1b"]["by_kandpal_bin"] if finals else [])]
    series: list[dict[str, Any]] = []
    for c in finals:
        mid = c["model_id"]
        label, color = MODEL_STYLE.get(mid, (mid, "#475569"))
        by_b = {b["bin"]: b for b in c["probe_1b"]["by_kandpal_bin"]}
        b1 = c["probe_1b"]["logistic_cooccurrence"]["mc_b1"]
        series.append(
            {
                "name": f"{label} (β₁={b1:.2f})",
                "type": "line",
                "symbolSize": 7,
                "data": [round(100.0 * by_b[b]["mc_acc"], 1) if b in by_b else None for b in bins],
                "itemStyle": {"color": color},
                "lineStyle": {"width": 2.4, "color": color},
                "emphasis": {"focus": "series"},
            }
        )
    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 4, "type": "plain"},
        "grid": {"left": 64, "right": 28, "top": 84, "bottom": 64},
        "xAxis": {"type": "category", "data": bins, "axisLabel": {"interval": 0, "rotate": 18}},
        "yAxis": {"type": "value", "name": "4-shot MC accuracy (%)", "min": 0, "max": 100},
        "series": series,
    }
    return (
        option,
        "Probe 1B: Kandpal Rare-vs-Common Species Scaling at Final Checkpoints",
        "4-shot multiple-choice accuracy across 785 Pokémon species–fact pairs binned by OLMo 2 Infini-gram co-occurrence count.",
        "Prediction P1 tests positive log-frequency slope β₁ > 0 across all model scales.",
    )


def _build_1c_option(summary: dict[str, Any]) -> tuple[dict[str, Any], str, str, str]:
    finals = [c for c in (summary.get("checkpoints") or []) if c.get("stage") == "final" and c.get("probe_1c")]
    finals.sort(key=lambda c: list(MODEL_STYLE).index(c["model_id"]) if c["model_id"] in MODEL_STYLE else 99)
    regimes = ["High->Low", "Balanced-High", "Low->High"]
    series: list[dict[str, Any]] = []
    for c in finals:
        mid = c["model_id"]
        label, color = MODEL_STYLE.get(mid, (mid, "#475569"))
        by_r = c["probe_1c"].get("by_regime") or {}
        series.append(
            {
                "name": label,
                "type": "bar",
                "barMaxWidth": 26,
                "data": [
                    round(100.0 * float(by_r[r]["tf_delta_acc"]), 1) if r in by_r else None
                    for r in regimes
                ],
                "itemStyle": {"color": color},
                "emphasis": {"focus": "series"},
            }
        )
    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 4, "type": "scroll"},
        "grid": {"left": 68, "right": 28, "top": 62, "bottom": 52},
        "xAxis": {"type": "category", "data": ["High → Low\n(fwd favored)", "Balanced-High\n(control)", "Low → High\n(rev favored)"]},
        "yAxis": {"type": "value", "name": "Calibrated T/F Δ_acc (Fwd − Rev, pp)"},
        "series": series,
    }
    return (
        option,
        "Probe 1C: He Forward-vs-Reverse Directional Asymmetry by Frequency Tier",
        "Prior-calibrated True/False accuracy gap (Forward minus Reverse) across 463 strictly 1-to-1 bijective Pokémon facts.",
        "Positive values favor Forward recall; Balanced-High measures constant template verbalization offset.",
    )


def _build_2a_option(summary: dict[str, Any]) -> tuple[dict[str, Any], str, str, str]:
    finals = [c for c in (summary.get("checkpoints") or []) if c.get("stage") == "final" and c.get("probe_2a")]
    finals.sort(key=lambda c: list(MODEL_STYLE).index(c["model_id"]) if c["model_id"] in MODEL_STYLE else 99)
    labels = [MODEL_STYLE.get(c["model_id"], (c["model_id"], "#475569"))[0] for c in finals]

    def _pct(c: dict[str, Any], fmt: str, key: str) -> float:
        blk = c["probe_2a"].get(fmt) or {}
        return round(100.0 * float(blk.get(key, 0.0)), 1)

    def _rule_pct(c: dict[str, Any], fmt: str, rule: str) -> float:
        sh = ((c["probe_2a"].get(fmt) or {}).get("rule_shares") or {}).get(rule) or {}
        val = sh.get("share")
        return round(100.0 * float(val), 1) if val is not None else 0.0

    series = [
        {"name": "Reg F first-try legal (%)", "type": "bar", "data": [_pct(c, REGF_FORMAT, "legal_rate") for c in finals], "itemStyle": {"color": "#0f766e"}},
        {"name": "Reg M-B first-try legal (%)", "type": "bar", "data": [_pct(c, REGMB_FORMAT, "legal_rate") for c in finals], "itemStyle": {"color": "#1d4ed8"}},
        {"name": "Reg M-B Stat Points > 66 (%)", "type": "bar", "data": [_rule_pct(c, REGMB_FORMAT, "Stat Points over 66") for c in finals], "itemStyle": {"color": "#b91c1c"}},
        {"name": "Reg M-B Stat Point > 32 (%)", "type": "bar", "data": [_rule_pct(c, REGMB_FORMAT, "a Stat Point over 32") for c in finals], "itemStyle": {"color": "#b45309"}},
    ]
    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 4, "type": "scroll"},
        "grid": {"left": 64, "right": 28, "top": 62, "bottom": 62},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"interval": 0, "rotate": 12}},
        "yAxis": {"type": "value", "name": "Share (%)", "min": 0, "max": 100},
        "series": series,
    }
    return (
        option,
        "Probe 2A: First-Try Showdown Legality vs. Post-Cutoff Stat Points Violations",
        "2-shot native Showdown paste completion across 40 Regulation F teams and 40 Champions Regulation M-B control teams.",
        "Prediction P3 predicts high Stat Points (>66 / >32) violation rates on Champions Reg M-B across both OLMo 2 and OLMo 3.",
    )


def build_all_figures(artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> list[Path]:
    summary_path = artifact_dir / "sweep_summary.json"
    summary = json.loads(summary_path.read_text())
    specs = [
        ("paste-bpb-trajectories.html", _build_1a_option),
        ("kandpal-frequency-scaling.html", _build_1b_option),
        ("he-directional-asymmetry.html", _build_1c_option),
        ("rule-violation-trajectories.html", _build_2a_option),
    ]
    written: list[Path] = []
    for fname, builder in specs:
        opt, title, subtitle, note = builder(summary)
        out_path = artifact_dir / fname
        write_chart(
            opt,
            out_path,
            title=title,
            subtitle=subtitle,
            note=note,
            height=450,
            dark=DARK_PALETTE,
        )
        written.append(out_path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build #521 ECharts overview figures.")
    ap.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    args = ap.parse_args(argv)
    paths = build_all_figures(args.artifact_dir)
    for p in paths:
        print(f"Wrote {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
