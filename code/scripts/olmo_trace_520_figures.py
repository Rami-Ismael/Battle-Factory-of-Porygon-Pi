"""Build four storyboarded light/dark ECharts figures for the #520 Infini-gram trace.

Reads `artifacts/olmo-infinigram-trace-520/trace_summary.json` (produced by
`code/scripts/run_infinigram_trace_520.py`) and writes four standalone HTML pages
using `write_chart` from `code/src/echarts_chart.py`:

1. `species-frequency-tiers.html` — Generation 1-9 species counts in OLMo 2 Stage 1
2. `cutoff-shift-olmo2-vs-mid2025.html` — December 2023 vs. mid-2025+ exposure jump
3. `he-directional-frequency-regimes.html` — Forward vs. reverse entity frequency regimes
4. `stage1-cumulative-exposure.html` — Expected cumulative exposure across the 35-snapshot ladder

    /tmp/vgc-pilot/.venv/bin/python code/scripts/olmo_trace_520_figures.py
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
if str(CODE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "src"))

from echarts_chart import write_chart

DEFAULT_ARTIFACT_DIR = REPO_DIR / "artifacts" / "olmo-infinigram-trace-520"

DARK_PALETTE: dict[str, str] = {
    "#1d4ed8": "#60a5fa",
    "#0f766e": "#2dd4bf",
    "#b45309": "#fbbf24",
    "#b91c1c": "#f87171",
    "#6d28d9": "#c084fc",
    "#475569": "#94a3b8",
    "#e2e8f0": "#334155",
}


def _index_or_none(summary: dict[str, Any], index_id: str) -> dict[str, Any] | None:
    block = summary.get("indexes", {}).get(index_id)
    if not block or block.get("health", {}).get("status") != "ok":
        return None
    return block


def _pick_mid2025_index(summary: dict[str, Any]) -> dict[str, Any] | None:
    for idx_id in ("olmo-3-0625-32b-instruct", "olmo-3p5"):
        blk = _index_or_none(summary, idx_id)
        if blk is not None:
            return blk
    return None


def _build_species_gen_option(olmo2: dict[str, Any]) -> tuple[dict[str, Any], str, str, str]:
    rows = olmo2["slice1_species"]
    gens = list(range(1, 10))
    medians: list[float] = []
    q25s: list[float] = []
    q75s: list[float] = []
    gen_counts: list[int] = []
    for g in gens:
        vals = sorted(r["log10_count"] for r in rows if r["generation"] == g)
        gen_counts.append(len(vals))
        if not vals:
            medians.append(0.0)
            q25s.append(0.0)
            q75s.append(0.0)
            continue
        medians.append(round(statistics.median(vals), 3))
        q25s.append(round(vals[len(vals) // 4], 3))
        q75s.append(round(vals[(3 * len(vals)) // 4], 3))

    spotlight_specs = [
        ("Pikachu", "top"),
        ("Charizard", "top"),
        ("Incineroar", "top"),
        ("Urshifu", "top"),
        ("Flutter Mane", "left"),
        ("Gholdengo", "right"),
        ("Ogerpon", "left"),
        ("Archaludon", "right"),
    ]
    by_name = {r["name"]: r for r in rows}
    spot_pts = [
        {
            "name": nm,
            "value": [by_name[nm]["generation"] - 1, round(by_name[nm]["log10_count"], 3), by_name[nm]["count"]],
            "label": {"show": True, "position": pos, "formatter": "{b}", "fontSize": 11, "distance": 6},
        }
        for nm, pos in spotlight_specs
        if nm in by_name
    ]

    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 4, "data": ["Median log10(count + 1)", "75th percentile", "25th percentile", "Spotlight species"]},
        "grid": {"left": 64, "right": 76, "top": 62, "bottom": 56},
        "xAxis": {
            "type": "category",
            "data": [f"Gen {g}\n(n={n})" for g, n in zip(gens, gen_counts)],
            "axisLabel": {"interval": 0},
        },
        "yAxis": {
            "type": "value",
            "name": "log10(occurrences + 1)",
            "nameGap": 14,
            "min": 0,
            "max": 7,
        },
        "series": [
            {
                "name": "Median log10(count + 1)",
                "type": "bar",
                "barMaxWidth": 34,
                "itemStyle": {"color": "#1d4ed8", "borderRadius": [4, 4, 0, 0]},
                "data": medians,
            },
            {
                "name": "75th percentile",
                "type": "line",
                "emphasis": {"focus": "series"},
                "symbol": "circle",
                "symbolSize": 6,
                "lineStyle": {"width": 1.8, "type": "dashed", "color": "#0f766e"},
                "itemStyle": {"color": "#0f766e"},
                "data": q75s,
            },
            {
                "name": "25th percentile",
                "type": "line",
                "emphasis": {"focus": "series"},
                "symbol": "circle",
                "symbolSize": 6,
                "lineStyle": {"width": 1.8, "type": "dotted", "color": "#475569"},
                "itemStyle": {"color": "#475569"},
                "data": q25s,
            },
            {
                "name": "Spotlight species",
                "type": "scatter",
                "symbolSize": 9,
                "itemStyle": {"color": "#b45309"},
                "data": spot_pts,
            },
        ],
    }
    title = "Generation 9 species sit 2 to 4 orders of magnitude below classics in OLMo 2 pretraining"
    tok_t = round((olmo2.get("health", {}).get("total_tokens") or 0) / 1e12, 2)
    subtitle = (
        f"Exact species occurrence distribution across {len(rows)} Pokémon species in {olmo2['reader_name']} "
        f"({olmo2['index_id']}, {tok_t:.2f}T tokens, {olmo2['cutoff']} cutoff)."
    )
    note = (
        "Bars show median log10(count + 1) per generation; dashed/dotted lines mark the 75th and 25th percentiles. "
        "Orange markers highlight key Regulation F and classic anchor species."
    )
    return option, title, subtitle, note


def _lookup_term_count(block: dict[str, Any] | None, term: str) -> int | None:
    if block is None:
        return None
    for bucket in ("slice1_species", "slice3_syntax_terms", "slice4_rule_terms"):
        for r in block.get(bucket, []):
            key = r.get("name") or r.get("term")
            if key == term:
                return int(r["count"])
    for cc in block.get("slice4_context_controls", []):
        if cc["id"] == term:
            return int(cc["count"])
    return None


def _build_cutoff_shift_option(
    olmo2: dict[str, Any],
    olmo2_32b: dict[str, Any] | None,
    mid2025: dict[str, Any] | None,
) -> tuple[dict[str, Any], str, str, str]:
    items: list[tuple[str, str]] = [
        ("Pikachu", "Pikachu (Gen 1)"),
        ("Charizard", "Charizard (Gen 1)"),
        ("Incineroar", "Incineroar (Gen 7)"),
        ("EVs:", "EVs: syntax"),
        ("Flutter Mane", "Flutter Mane (Gen 9)"),
        ("Gholdengo", "Gholdengo (Gen 9)"),
        ("Ogerpon", "Ogerpon (Gen 9)"),
        ("Archaludon", "Archaludon (Gen 9)"),
        ("Tera Type:", "Tera Type: syntax"),
        ("Regulation M-B", "Regulation M-B (control)"),
        ("stat_points_with_vgc_smogon", "Stat Points + VGC/Smogon (control)"),
        ("species_clause_with_vgc_smogon", "Species Clause + VGC/Smogon (+ctrl)"),
    ]
    labels = [lbl for _, lbl in items]
    s_o2 = [round(math.log10((_lookup_term_count(olmo2, k) or 0) + 1), 3) for k, _ in items]

    series: list[dict[str, Any]] = [
        {
            "name": "OLMo 2 Stage 1 (Dec 2023, 4.58T)",
            "type": "bar",
            "itemStyle": {"color": "#1d4ed8", "borderRadius": [0, 3, 3, 0]},
            "data": s_o2,
        }
    ]
    if olmo2_32b is not None:
        s_32b = [round(math.log10((_lookup_term_count(olmo2_32b, k) or 0) + 1), 3) for k, _ in items]
        series.append(
            {
                "name": "OLMo 2 32B corpus (Dec 2023, 4.61T)",
                "type": "bar",
                "itemStyle": {"color": "#475569", "borderRadius": [0, 3, 3, 0]},
                "data": s_32b,
            }
        )
    if mid2025 is not None:
        mid_label = (
            "OLMo 3 32B Instruct (Mid-2025)"
            if mid2025["index_id"] == "olmo-3-0625-32b-instruct"
            else "OLMo 3.5 Dolma 3.5 (Mid-2025+, 2.38T)"
        )
        s_mid = [round(math.log10((_lookup_term_count(mid2025, k) or 0) + 1), 3) for k, _ in items]
        series.append(
            {
                "name": mid_label,
                "type": "bar",
                "itemStyle": {"color": "#0f766e", "borderRadius": [0, 3, 3, 0]},
                "data": s_mid,
            }
        )

    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 4},
        "grid": {"left": 205, "right": 32, "top": 48, "bottom": 52},
        "xAxis": {"type": "value", "name": "log10(occurrences + 1)", "nameLocation": "middle", "nameGap": 30, "min": 0, "max": 7},
        "yAxis": {"type": "category", "inverse": True, "data": labels},
        "series": series,
    }
    title = "Mid-2025 pretraining jumps 100x to 7,000x on Gen 9 and Tera Type while Reg M-B stays zero"
    subtitle = (
        "Direct exposure contrast across December 2023 OLMo 2 corpora and the live mid-2025+ dolma2 corpus "
        "(combining leading-space and bare counts on dolma2)."
    )
    pos_o2 = _lookup_term_count(olmo2, "species_clause_with_vgc_smogon") or 0
    pos_mid = _lookup_term_count(mid2025, "species_clause_with_vgc_smogon")
    pos_str = f"{pos_o2:,} in OLMo 2" + (f", {pos_mid:,} in mid-2025+" if pos_mid is not None else "")
    note = (
        "Zero-exposure controls (Regulation M-B and Stat Points with VGC/Smogon) stay at 0 across all corpora, "
        f"while the positive control (Species Clause with VGC/Smogon) registers cleanly ({pos_str})."
    )
    return option, title, subtitle, note


def _build_he_regimes_option(olmo2: dict[str, Any]) -> tuple[dict[str, Any], str, str, str]:
    pairs = [p for p in olmo2["slice2_he_pairs"] if p["bijective_1to1"]]
    regime_specs = [
        ("High->Low", "High -> Low (fwd bias)", "#1d4ed8"),
        ("Balanced-High", "Balanced-High (control)", "#0f766e"),
        ("Low->High", "Low -> High (rev bias)", "#b91c1c"),
        ("Other", "Other", "#475569"),
    ]
    counts = Counter(p["regime"] for p in pairs)
    series: list[dict[str, Any]] = []
    for code, label, color in regime_specs:
        pts = [
            {
                "name": f"{p['subject']} -> {p['object']} ({p['relation']})",
                "value": [round(p["log10_subject"], 3), round(p["log10_object"], 3), round(p["delta_f"], 2)],
            }
            for p in pairs
            if p["regime"] == code
        ]
        series.append(
            {
                "name": f"{label} (n={counts[code]})",
                "type": "scatter",
                "symbolSize": 7,
                "emphasis": {"focus": "series"},
                "itemStyle": {"color": color, "opacity": 0.78},
                "data": pts,
            }
        )
    series.append(
        {
            "name": "Parity line",
            "type": "line",
            "symbol": "none",
            "silent": True,
            "lineStyle": {"type": "dashed", "width": 1.3, "color": "#475569"},
            "data": [[0, 0], [7, 7]],
        }
    )

    option: dict[str, Any] = {
        "tooltip": {
            "trigger": "item",
            "formatter": "js:p => p.name ? p.name + '<br>log10(subject+1): ' + p.value[0] + '<br>log10(object+1): ' + p.value[1] + '<br>Δf: ' + p.value[2] : ''",
        },
        "legend": {"top": 4, "type": "plain"},
        "grid": {"left": 64, "right": 32, "top": 74, "bottom": 56},
        "xAxis": {"type": "value", "name": "log10(species count + 1)", "nameLocation": "middle", "nameGap": 30, "min": 0, "max": 7},
        "yAxis": {"type": "value", "name": "log10(object count + 1)", "nameGap": 14, "min": 0, "max": 7},
        "series": series,
    }
    title = "Bijective Pokémon pairs split cleanly across He et al. directional frequency regimes"
    subtitle = (
        f"All {len(pairs)} strictly one-to-one Pokémon pairs (Mega Stones, exclusive abilities, exclusive "
        f"signature moves, and direct evolutions) mapped by {olmo2['reader_name']} ({olmo2['index_id']}) frequency."
    )
    note = (
        "Points below the dashed parity line have rarer objects than species (High -> Low, Δf >= +1.0); "
        "points above have rarer species than objects (Low -> High, Δf <= -1.0)."
    )
    return option, title, subtitle, note


def _build_stage1_curves_option(olmo2: dict[str, Any]) -> tuple[dict[str, Any], str, str, str]:
    curves = olmo2.get("slice5_stage1_curves", [])
    # Use unique positive Stage 1 token milestones sorted ascending across OLMo 2 1B-32B
    seen_toks: dict[float, dict[str, Any]] = {}
    for snap in curves:
        tok = float(snap["stage1_tokens_b"])
        if tok > 0 and tok not in seen_toks:
            seen_toks[tok] = snap
    ordered = [seen_toks[k] for k in sorted(seen_toks)]
    x_labels = [f"{round(s['stage1_tokens_b'])}B" for s in ordered]

    tracked = [
        ("Pikachu", "Pikachu (Gen 1)", "#1d4ed8"),
        ("EVs:", "EVs: syntax", "#6d28d9"),
        ("Incineroar", "Incineroar (Gen 7)", "#0f766e"),
        ("Urshifu", "Urshifu (Gen 8)", "#b45309"),
        ("Flutter Mane", "Flutter Mane (Gen 9)", "#b91c1c"),
        ("Tera Type:", "Tera Type: syntax", "#475569"),
    ]
    series: list[dict[str, Any]] = []
    for key, label, color in tracked:
        vals = [
            round(s["landmark_exposure"][key]["log10_expected"], 3)
            for s in ordered
            if key in s.get("landmark_exposure", {})
        ]
        if len(vals) != len(ordered):
            continue
        series.append(
            {
                "name": label,
                "type": "line",
                "emphasis": {"focus": "series"},
                "symbol": "circle",
                "symbolSize": 6,
                "lineStyle": {"width": 2.3, "color": color},
                "itemStyle": {"color": color},
                "data": vals,
            }
        )

    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 4, "type": "plain"},
        "grid": {"left": 64, "right": 32, "top": 74, "bottom": 86},
        "xAxis": {"type": "category", "name": "Stage 1 cumulative tokens", "nameLocation": "middle", "nameGap": 26, "data": x_labels},
        "yAxis": {"type": "value", "name": "log10(expected count + 1)", "nameGap": 14, "min": 0, "max": 7},
        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 20, "bottom": 10}],
        "series": series,
    }
    title = "Expected cumulative exposure climbs uniformly across Stage 1, leaving Tera Type near zero"
    subtitle = (
        "Uniform Stage 1 expected cumulative exposure p * C(e) from 1B to 6,056B tokens across the "
        "pre-registered OLMo 2 1B, 7B, 13B, and 32B checkpoint ladder."
    )
    note = (
        "Token fraction p = Stage 1 tokens / 4.58T corpus size (13B reaches 1.09 epochs at 5T; 32B reaches "
        "1.32 epochs at 6.06T). Even at 6T tokens, Tera Type: stays at ~1 expected hit."
    )
    return option, title, subtitle, note


def generate_figures(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Generate all four ECharts HTML pages from a loaded trace_summary dict."""
    s1 = _index_or_none(summary, "v4_olmo-mix-1124_llama")
    s32 = _index_or_none(summary, "olmo-2-0325-32b")
    # Prefer whichever OLMo 2 index has broader (full) coverage for species/He/Stage 1 plots
    if s32 is not None and (s1 is None or len(s32.get("slice1_species", [])) > len(s1.get("slice1_species", []))):
        olmo2, olmo2_alt = s32, s1
    else:
        olmo2, olmo2_alt = s1, s32
    if olmo2 is None:
        raise ValueError("At least one OLMo 2 index must have status 'ok' to draw figures.")
    mid2025 = _pick_mid2025_index(summary)

    specs = [
        ("species-frequency-tiers.html", _build_species_gen_option(olmo2), 430),
        ("cutoff-shift-olmo2-vs-mid2025.html", _build_cutoff_shift_option(s1 or olmo2, s32 if s1 else olmo2_alt, mid2025), 460),
        ("he-directional-frequency-regimes.html", _build_he_regimes_option(olmo2), 450),
        ("stage1-cumulative-exposure.html", _build_stage1_curves_option(olmo2), 440),
    ]
    written: list[Path] = []
    for filename, (opt, title, subtitle, note), height in specs:
        p = write_chart(opt, out_dir / filename, title=title, subtitle=subtitle, note=note, height=height, dark=DARK_PALETTE)
        written.append(p)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ECharts figures for the #520 Infini-gram trace.")
    parser.add_argument("--summary", type=Path, default=DEFAULT_ARTIFACT_DIR / "trace_summary.json")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    paths = generate_figures(summary, args.out_dir)
    for p in paths:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
