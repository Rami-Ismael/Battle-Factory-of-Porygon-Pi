"""Storyboard figures comparing absorbing mask diffusion on ridge-predicted Foul Play labels vs behaviour-cloning labels.

Builds five standalone interactive ECharts HTML pages in `artifacts/foul-play-ridge-diffusion/` using
`echarts_chart.write_chart` (AGENTS.md, Charts):

  0_teaser.html                     Headline verdict: Foul Play win-rate bars + bootstrap gap forest plot
  1_foul_play_ask_vs_got.html       Foul Play ask-vs-got curves with 95% CIs + per-ask gap panel
  2_cross_judge_transfer.html       Foul Play (8 asks) vs behaviour-cloning (23 asks) side-by-side transfer
  3_training_rules_and_legality.html Validation loss & unconstrained rule-breaking curves over optimizer steps
  4_nats_and_diversity_frontier.html Held-out nats (tables on/off), unconstrained legality & win-vs-diversity frontier

    /tmp/vgc-pilot/.venv/bin/python code/src/foul_play_ridge_storyboard.py
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, "/tmp/vgc-pilot/src")
sys.path.insert(0, str(HERE))
import echarts_chart as EC

DEFAULT_SUMMARY = Path.home() / "vgc-data" / "foul_play_ridge_eval" / "summary.json"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "foul-play-ridge-diffusion"

COLORS = {
    "fp": "#ea580c",        # Ridge-predicted Foul Play labels, table-free 5e-4
    "bc": "#2563eb",        # Behaviour-cloning labels, table-free 5e-4 (matched control)
    "bc_masked": "#64748b", # Behaviour-cloning labels, table-masked 5e-4 (reference)
    "diag": "#6f6e69",
    "good": "#16a34a",
    "rule_sp": "#dc2626",
    "rule_move": "#9333ea",
    "rule_abil": "#0891b2",
}
DARK_COLORS = {
    "#ea580c": "#fb923c",
    "#2563eb": "#60a5fa",
    "#64748b": "#94a3b8",
    "#16a34a": "#4ade80",
    "#dc2626": "#f87171",
    "#9333ea": "#c084fc",
    "#0891b2": "#22d3ee",
}
NAMES = {
    "fp": "Ridge Foul Play labels (450k, ep 42)",
    "bc": "Behaviour-cloning labels (214k, ep 80)",
    "bc_masked": "Behaviour-cloning, table-masked (214k, ep 80)",
}


def _round(val, digits=4):
    return None if val is None else round(float(val), digits)


def _teaser_chart(summary, path):
    fp_h2h = summary["foul_play_head_to_head"]
    arms = fp_h2h["arms"]
    comp = fp_h2h["comparison"]
    bc, fp = arms["bc_table_free"], arms["fp_ridge_table_free"]
    if not (bc.get("high_asks") and fp.get("high_asks") and "high_asks_win_diff" in comp):
        return None

    metrics = [
        ("Peak ask", bc["peak_ask"]["win"], fp["peak_ask"]["win"]),
        ("High asks\n(12/24–16/24)", bc["high_asks"]["mean"], fp["high_asks"]["mean"]),
        ("Pooled\n(all 8 asks)", bc["pooled"]["mean"], fp["pooled"]["mean"]),
    ]
    cats = [m[0] for m in metrics]

    gaps = [
        ("Peak ask win", comp["peak_ask_win_diff"]),
        ("High-ask win", comp["high_asks_win_diff"]),
        ("Pooled win", comp["pooled_win_diff"]),
    ]
    gap_labels = [g[0] for g in gaps]

    series = [
        {
            "name": NAMES["bc"],
            "type": "bar",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": [_round(m[1], 4) for m in metrics],
            "itemStyle": {"color": COLORS["bc"]},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 11},
        },
        {
            "name": NAMES["fp"],
            "type": "bar",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": [_round(m[2], 4) for m in metrics],
            "itemStyle": {"color": COLORS["fp"]},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "js:p => p.value.toFixed(3)", "fontSize": 11},
        },
    ]
    for label, stat in gaps:
        color = COLORS["good"] if stat["lo"] > 0 else COLORS["fp"] if stat["hi"] < 0 else COLORS["bc_masked"]
        series.append(
            {
                "type": "line",
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "data": [[_round(stat["lo"], 4), label], [_round(stat["hi"], 4), label]],
                "symbol": "none",
                "lineStyle": {"color": color, "width": 3},
                "silent": True,
                "tooltip": {"show": False},
            }
        )
        series.append(
            {
                "name": label,
                "type": "scatter",
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "data": [[_round(stat["diff"], 4), label]],
                "symbolSize": 12,
                "itemStyle": {"color": color},
                "emphasis": {"focus": "series"},
                "label": {
                    "show": True,
                    "position": "top",
                    "distance": 6,
                    "formatter": f"{stat['diff']:+.3f}",
                    "fontSize": 11.5,
                    "fontWeight": "bold",
                    "color": color,
                },
            }
        )
    series.append(
        {
            "type": "line",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "data": [[0, gap_labels[-1]], [0, gap_labels[0]]],
            "symbol": "none",
            "lineStyle": {"color": COLORS["diag"], "type": "dashed", "width": 1.4},
            "silent": True,
            "tooltip": {"show": False},
        }
    )

    pk = comp["peak_ask_win_diff"]
    hi = comp["high_asks_win_diff"]
    pl = comp["pooled_win_diff"]
    mse_d = comp.get("mse_support_diff")
    gap_vals = [v for _, s in gaps for v in (s["lo"], s["hi"])]
    gx_min = min(-0.04, math.floor((min(gap_vals) - 0.01) * 50) / 50)
    gx_max = max(0.04, math.ceil((max(gap_vals) + 0.01) * 50) / 50)

    if pk["lo"] > 0:
        verdict = f"Ridge Foul Play labels raise peak Foul Play win rate by {pk['diff']:+.3f} ({bc['peak_ask']['win']:.3f} → {fp['peak_ask']['win']:.3f})"
    elif pk["hi"] < 0:
        verdict = f"Ridge Foul Play labels trail behaviour-cloning labels at peak ask by {pk['diff']:+.3f}"
    else:
        verdict = f"Ridge Foul Play labels match behaviour-cloning labels at peak ask ({pk['diff']:+.3f} [{pk['lo']:+.3f}, {pk['hi']:+.3f}])"

    mse_note = (
        f" · Ask-vs-got MSE (2/24–14/24): {bc['mse_support_asks']['mse']:.4f} → {fp['mse_support_asks']['mse']:.4f} "
        f"(Δ {mse_d['diff']:+.4f})"
        if mse_d
        else ""
    )
    subtitle = (
        f"Foul Play deterministic argmax head-to-head (768 teams, 37,632 battles per model). "
        f"Peak asks: {pk['bc_peak_ask']} (BC) vs {pk['fp_peak_ask']} (ridge FP); high-ask gap {hi['diff']:+.3f} "
        f"[{hi['lo']:+.3f}, {hi['hi']:+.3f}]; pooled gap {pl['diff']:+.3f} [{pl['lo']:+.3f}, {pl['hi']:+.3f}]{mse_note}."
    )
    option = {
        "title": [
            {"text": "Foul Play deterministic argmax win rate (higher is better)", "left": "2%", "top": 0, "textStyle": {"fontSize": 13, "fontWeight": "normal"}},
            {"text": "Difference: Ridge FP − BC (> 0 favors Ridge FP)", "left": "56%", "top": 0, "textStyle": {"fontSize": 13, "fontWeight": "normal"}},
        ],
        "legend": {"top": 24, "left": "2%", "data": [NAMES["bc"], NAMES["fp"]]},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": [
            {"left": 56, "width": "43%", "top": 62, "bottom": 44},
            {"left": "67%", "right": 28, "top": 62, "bottom": 44},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "category", "data": cats},
            {"gridIndex": 1, "type": "value", "min": round(gx_min, 3), "max": round(gx_max, 3)},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "value", "min": 0.0, "max": 0.60, "name": "Win rate"},
            {"gridIndex": 1, "type": "category", "data": gap_labels[::-1], "axisTick": {"show": False}},
        ],
        "series": series,
    }
    return EC.write_chart(
        option,
        path,
        title=verdict,
        subtitle=subtitle,
        note="Both models use the table-free 5e-4 cosine recipe (±1/48 label noise, species-first decoding, guidance 2). Right error bars: 95% bootstrap CIs (10,000 resamples). Note: Ridge FP trained on 449,831 rows (42 epochs, 73.8k steps) vs 214,055 rows (80 epochs, 67.0k steps) for BC.",
        height=340,
        dark=DARK_COLORS,
    )


def _foul_play_ask_vs_got_chart(summary, path):
    fp_h2h = summary["foul_play_head_to_head"]
    arms = fp_h2h["arms"]
    comp = fp_h2h["comparison"]
    bc, fp = arms["bc_table_free"], arms["fp_ridge_table_free"]

    all_asks = [2, 4, 6, 8, 10, 12, 14, 16]
    ask_cats = [f"{k}/24" for k in all_asks]
    bc_map = {r["numerator"]: r for r in bc["per_ask"]}
    fp_map = {r["numerator"]: r for r in fp["per_ask"]}

    series = [
        {
            "name": "Perfect calibration (got = ask)",
            "type": "line",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "color": COLORS["diag"],
            "data": [_round(k / 24.0) for k in all_asks],
            "symbol": "none",
            "lineStyle": {"type": "dashed", "color": COLORS["diag"], "width": 1.4},
            "tooltip": {"show": False},
        }
    ]
    for idx, (amap, color, label) in enumerate(((bc_map, COLORS["bc"], NAMES["bc"]), (fp_map, COLORS["fp"], NAMES["fp"]))):
        present = [k for k in all_asks if k in amap]
        xs = [f"{k}/24" for k in present]
        ys = [amap[k]["win"] for k in present]
        lo = [amap[k]["lo"] for k in present]
        hi = [amap[k]["hi"] for k in present]
        # Top panel values are all >= 0, so positive stacked band is exact
        common = {"type": "line", "name": f"{label} 95% CI", "color": color, "symbol": "none", "silent": True, "tooltip": {"show": False}, "xAxisIndex": 0, "yAxisIndex": 0}
        series.extend([
            {**common, "lineStyle": {"width": 0.6, "opacity": 0.45}, "stack": f"fp_b_{idx}", "data": [[x, _round(lw)] for x, lw in zip(xs, lo)]},
            {**common, "lineStyle": {"width": 0}, "stack": f"fp_b_{idx}", "areaStyle": {"opacity": 0.14}, "data": [[x, _round(h - lw)] for x, lw, h in zip(xs, lo, hi)]},
            {**common, "lineStyle": {"width": 0.6, "opacity": 0.45}, "data": [[x, _round(h)] for x, h in zip(xs, hi)]},
        ])
        series.append(
            {
                "name": label,
                "type": "line",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": [[x, _round(y)] for x, y in zip(xs, ys)],
                "color": color,
                "symbolSize": 7,
                "lineStyle": {"width": 2.6},
                "emphasis": {"focus": "series"},
            }
        )

    # Bottom panel: signed difference (Ridge FP - BC) with exact vertical 95% CI whiskers (no negative-stack bug!)
    per_ask_diffs = comp["per_ask_win_diff"]
    series.append(
        {
            "type": "line",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "color": COLORS["diag"],
            "data": [[c, 0.0] for c in ask_cats],
            "symbol": "none",
            "lineStyle": {"type": "dashed", "color": COLORS["diag"], "width": 1.3},
            "silent": True,
            "tooltip": {"show": False},
        }
    )
    diff_pts = []
    all_ci = [0.0]
    for k in all_asks:
        key = f"{k}/24"
        if key not in per_ask_diffs:
            continue
        st = per_ask_diffs[key]
        all_ci.extend([st["lo"], st["hi"]])
        wcol = COLORS["good"] if st["lo"] > 0 else COLORS["bc"] if st["hi"] < 0 else COLORS["fp"]
        series.append(
            {
                "type": "line",
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "data": [[key, _round(st["lo"])], [key, _round(st["hi"])]],
                "symbol": "none",
                "lineStyle": {"color": wcol, "width": 2.6},
                "silent": True,
                "tooltip": {"show": False},
            }
        )
        diff_pts.append({"value": [key, _round(st["diff"])], "itemStyle": {"color": wcol}})
    series.append(
        {
            "name": "Gap (Ridge FP − BC)",
            "type": "line",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "data": diff_pts,
            "color": COLORS["fp"],
            "symbolSize": 8,
            "lineStyle": {"width": 2.0, "color": COLORS["fp"]},
            "emphasis": {"focus": "series"},
            "label": {
                "show": True,
                "position": "top",
                "distance": 6,
                "formatter": "js:p => (p.value[1] >= 0 ? '+' : '') + p.value[1].toFixed(3)",
                "fontSize": 10.5,
            },
        }
    )

    y_lo = math.floor((min(all_ci) - 0.015) * 50) / 50
    y_hi = math.ceil((max(all_ci) + 0.025) * 50) / 50

    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 4, "data": [NAMES["bc"], NAMES["fp"], "Perfect calibration (got = ask)"]},
        "grid": [
            {"left": 66, "right": 26, "top": 44, "height": "48%"},
            {"left": 66, "right": 26, "top": "62%", "height": "26%"},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "category", "data": ask_cats, "boundaryGap": False, "axisLabel": {"show": False}},
            {"gridIndex": 1, "type": "category", "data": ask_cats, "boundaryGap": False, "name": "Asked win rate (k/24)", "nameLocation": "middle", "nameGap": 28},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "value", "name": "Foul Play win rate", "nameLocation": "middle", "nameGap": 44, "min": 0.0, "max": 0.65},
            {"gridIndex": 1, "type": "value", "name": "Gap (Ridge FP − BC)", "nameLocation": "middle", "nameGap": 44, "min": round(y_lo, 2), "max": round(y_hi, 2)},
        ],
        "series": series,
    }
    subtitle = (
        f"Ask-vs-got MSE (2/24–14/24): {bc['mse_support_asks']['mse']:.4f} (BC) vs {fp['mse_support_asks']['mse']:.4f} (Ridge FP) · "
        f"Slope: {bc['slope']:.2f} vs {fp['slope']:.2f} · Peak: {bc['peak_ask']['win']:.3f} at {bc['peak_ask']['numerator']}/24 vs "
        f"{fp['peak_ask']['win']:.3f} at {fp['peak_ask']['numerator']}/24."
    )
    return EC.write_chart(
        option,
        path,
        title="Foul Play ask-versus-got curve: calibration and per-ask win-rate gap",
        subtitle=subtitle,
        note="96 teams per ask per model (3 seeds × 32 teams), 1 Foul Play deterministic argmax battle per 49 top-50 meta teams, slots shuffled. Bottom whiskers show 95% bootstrap CIs (green = wholly > 0, blue = wholly < 0, orange = crosses 0).",
        height=540,
        dark=DARK_COLORS,
    )


def _cross_judge_transfer_chart(summary, path):
    fp_arms = summary["foul_play_head_to_head"]["arms"]
    bc_grid = summary.get("bc_ask_grid", {})

    series = [
        {
            "name": "Perfect calibration (got = ask)",
            "type": "line",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": [[0.04, 0.04], [0.70, 0.70]],
            "symbol": "none",
            "lineStyle": {"type": "dashed", "color": COLORS["diag"], "width": 1.2},
            "tooltip": {"show": False},
        },
        {
            "name": "Perfect calibration (got = ask)",
            "type": "line",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "data": [[0.04, 0.04], [0.96, 0.96]],
            "symbol": "none",
            "lineStyle": {"type": "dashed", "color": COLORS["diag"], "width": 1.2},
            "tooltip": {"show": False},
        },
    ]
    for arm_key, name, color in (("bc_table_free", NAMES["bc"], COLORS["bc"]), ("fp_ridge_table_free", NAMES["fp"], COLORS["fp"])):
        if arm_key in fp_arms:
            series.append(
                {
                    "name": name,
                    "type": "line",
                    "xAxisIndex": 0,
                    "yAxisIndex": 0,
                    "data": [[_round(r["ask"]), _round(r["win"])] for r in fp_arms[arm_key]["per_ask"]],
                    "color": color,
                    "symbolSize": 6,
                    "lineStyle": {"width": 2.4},
                    "emphasis": {"focus": "series"},
                }
            )
    for grid_key, name, color, ltype in (
        ("bc_table_free", NAMES["bc"], COLORS["bc"], "solid"),
        ("fp_ridge_table_free", NAMES["fp"], COLORS["fp"], "solid"),
        ("bc_masked_reference", NAMES["bc_masked"], COLORS["bc_masked"], "dotted"),
    ):
        if grid_key in bc_grid:
            series.append(
                {
                    "name": name,
                    "type": "line",
                    "xAxisIndex": 1,
                    "yAxisIndex": 1,
                    "data": [[_round(r["ask"]), _round(r["win"])] for r in bc_grid[grid_key]["asks"]],
                    "color": color,
                    "symbolSize": 4,
                    "lineStyle": {"width": 2.2, "type": ltype},
                    "emphasis": {"focus": "series"},
                }
            )

    option = {
        "title": [
            {"text": "Judged by Foul Play deterministic argmax (8 asks)", "left": "5%", "top": 0, "textStyle": {"fontSize": 13, "fontWeight": "normal"}},
            {"text": "Judged by behaviour cloning (full 23-ask grid)", "left": "55%", "top": 0, "textStyle": {"fontSize": 13, "fontWeight": "normal"}},
        ],
        "legend": {"top": 24, "data": [NAMES["bc"], NAMES["fp"], NAMES["bc_masked"]]},
        "tooltip": {"trigger": "axis"},
        "grid": [
            {"left": 56, "width": "40%", "top": 62, "bottom": 48},
            {"left": "56%", "right": 22, "top": 62, "bottom": 48},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "value", "min": 0.04, "max": 0.70, "name": "Asked win rate", "nameLocation": "middle", "nameGap": 28},
            {"gridIndex": 1, "type": "value", "min": 0.0, "max": 1.0, "name": "Asked win rate", "nameLocation": "middle", "nameGap": 28},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "value", "min": 0.0, "max": 0.68, "name": "Measured win rate"},
            {"gridIndex": 1, "type": "value", "min": 0.0, "max": 0.68},
        ],
        "series": series,
    }
    bc_fp = bc_grid.get("fp_ridge_table_free", {})
    bc_ct = bc_grid.get("bc_table_free", {})
    subtitle = (
        f"Each model tracks the battle policy it trained on: under behaviour cloning (right), the ridge Foul Play model sits above the diagonal at mid-asks "
        f"(BC ask-vs-got MSE {bc_fp.get('line', {}).get('mse_scored_asks', 0):.4f} vs {bc_ct.get('line', {}).get('mse_scored_asks', 0):.4f}; "
        f"pooled BC win {bc_fp.get('pooled_win', 0):.3f} vs {bc_ct.get('pooled_win', 0):.3f})."
    )
    return EC.write_chart(
        option,
        path,
        title="Cross-judge transfer: how both models score under Foul Play vs behaviour cloning",
        subtitle=subtitle,
        note="Left: 768 teams/model under Foul Play deterministic argmax. Right: 4,416 teams/model (216,384 battles) under behaviour cloning, guidance 2, slots shuffled.",
        height=420,
        dark=DARK_COLORS,
    )


def _training_rules_chart(summary, path):
    curves = summary.get("training_curves", {})
    tsum = summary.get("training_summary", {})
    bc_c = curves.get("bc_table_free", [])
    fp_c = curves.get("fp_ridge_table_free", [])
    bc_steps_per_ep = math.ceil((tsum.get("bc_table_free", {}).get("n_train") or 214055) / 256)
    fp_steps_per_ep = math.ceil((tsum.get("fp_ridge_table_free", {}).get("n_train") or 449831) / 256)

    bc_val = [[round(e["epoch"] * bc_steps_per_ep / 1000, 2), _round(e["val_loss"])] for e in bc_c]
    fp_val = [[round(e["epoch"] * fp_steps_per_ep / 1000, 2), _round(e["val_loss"])] for e in fp_c]
    bc_ill = [[round(e["epoch"] * bc_steps_per_ep / 1000, 2), _round(e["illegal_share"])] for e in bc_c]
    fp_ill = [[round(e["epoch"] * fp_steps_per_ep / 1000, 2), _round(e["illegal_share"])] for e in fp_c]
    fp_sp = [[round(e["epoch"] * fp_steps_per_ep / 1000, 2), _round(e["rule_shares"].get("Stat Points over 66"))] for e in fp_c]
    fp_mv = [[round(e["epoch"] * fp_steps_per_ep / 1000, 2), _round(e["rule_shares"].get("move the species can't learn"))] for e in fp_c]
    fp_ab = [[round(e["epoch"] * fp_steps_per_ep / 1000, 2), _round(e["rule_shares"].get("ability the species can't have"))] for e in fp_c]

    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 4, "type": "scroll"},
        "dataZoom": [{"type": "inside", "xAxisIndex": [0, 1]}, {"type": "slider", "xAxisIndex": [0, 1], "height": 18, "bottom": 6}],
        "grid": [
            {"left": 60, "right": 26, "top": 46, "height": "34%"},
            {"left": 60, "right": 26, "top": "52%", "height": "34%"},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "value", "min": 0, "max": 76, "axisLabel": {"show": False}},
            {"gridIndex": 1, "type": "value", "min": 0, "max": 76, "name": "Optimizer steps (thousands)", "nameLocation": "middle", "nameGap": 26},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "value", "name": "Validation loss", "min": 1.15, "max": 2.50},
            {"gridIndex": 1, "type": "value", "name": "Rule-breaking share (no tables)", "min": 0.0, "max": 1.05},
        ],
        "series": [
            {"name": f"{NAMES['bc']} — val loss", "type": "line", "xAxisIndex": 0, "yAxisIndex": 0, "data": bc_val, "color": COLORS["bc"], "symbol": "none", "lineStyle": {"width": 2.4}, "emphasis": {"focus": "series"}},
            {"name": f"{NAMES['fp']} — val loss", "type": "line", "xAxisIndex": 0, "yAxisIndex": 0, "data": fp_val, "color": COLORS["fp"], "symbol": "none", "lineStyle": {"width": 2.4}, "emphasis": {"focus": "series"}},
            {"name": f"{NAMES['bc']} — illegal share", "type": "line", "xAxisIndex": 1, "yAxisIndex": 1, "data": bc_ill, "color": COLORS["bc"], "symbol": "none", "lineStyle": {"width": 2.4}, "emphasis": {"focus": "series"}},
            {"name": f"{NAMES['fp']} — illegal share", "type": "line", "xAxisIndex": 1, "yAxisIndex": 1, "data": fp_ill, "color": COLORS["fp"], "symbol": "none", "lineStyle": {"width": 2.4}, "emphasis": {"focus": "series"}},
            {"name": "Ridge FP: Stat Points > 66", "type": "line", "xAxisIndex": 1, "yAxisIndex": 1, "data": fp_sp, "color": COLORS["rule_sp"], "symbol": "none", "lineStyle": {"width": 1.6, "type": "dashed"}, "emphasis": {"focus": "series"}},
            {"name": "Ridge FP: illegal move", "type": "line", "xAxisIndex": 1, "yAxisIndex": 1, "data": fp_mv, "color": COLORS["rule_move"], "symbol": "none", "lineStyle": {"width": 1.6, "type": "dotted"}, "emphasis": {"focus": "series"}},
            {"name": "Ridge FP: illegal ability", "type": "line", "xAxisIndex": 1, "yAxisIndex": 1, "data": fp_ab, "color": COLORS["rule_abil"], "symbol": "none", "lineStyle": {"width": 1.6, "type": "dotted"}, "emphasis": {"focus": "series"}},
        ],
    }
    subtitle = (
        f"Aligned by optimizer steps: Ridge FP (42 epochs = {len(fp_c)*fp_steps_per_ep:,} steps) reaches val loss "
        f"{fp_c[-1]['val_loss']:.4f} and {fp_c[-1]['illegal_share']:.1%} illegal vs BC (80 epochs = {len(bc_c)*bc_steps_per_ep:,} steps) "
        f"at {bc_c[-1]['val_loss']:.4f} and {bc_c[-1]['illegal_share']:.1%} illegal."
    )
    return EC.write_chart(
        option,
        path,
        title="Training loss and unconstrained rule-breaking curves aligned by optimizer steps",
        subtitle=subtitle,
        note="Both models trained with the table-free 5e-4 cosine recipe; per-epoch legality draws 64 teams with tables off at ask 0.531, guidance 2. Slot-binding grokking fires near ~40–50k steps in both runs.",
        height=540,
        dark=DARK_COLORS,
    )


def _nats_and_frontier_chart(summary, path):
    nats = summary.get("nats_check", {})
    fp_arms = summary.get("foul_play_head_to_head", {}).get("arms", {})

    nats_models = [
        ("Ridge FP\ntable-free", "fp_ridge_table_free", COLORS["fp"]),
        ("BC control\ntable-free", "bc_table_free", COLORS["bc"]),
        ("BC ref\ntable-masked", "bc_masked_reference", COLORS["bc_masked"]),
    ]
    cats = [m[0] for m in nats_models if m[1] in nats]
    on_vals = [_round(nats[m[1]]["nats_tables_on"], 2) for m in nats_models if m[1] in nats]
    off_vals = [_round(nats[m[1]]["nats_tables_off"], 2) for m in nats_models if m[1] in nats]
    leg_vals = [_round(nats[m[1]]["first_try_legality_tables_off"] * 100, 1) for m in nats_models if m[1] in nats]

    series = [
        {
            "name": "Held-out nats (tables on)",
            "type": "bar",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": on_vals,
            "itemStyle": {"color": COLORS["bc"]},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "{c}", "fontSize": 10.5},
        },
        {
            "name": "Held-out nats (tables off)",
            "type": "bar",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": off_vals,
            "itemStyle": {"color": COLORS["fp"]},
            "emphasis": {"focus": "series"},
            "label": {"show": True, "position": "top", "formatter": "{c}", "fontSize": 10.5},
        },
    ]

    # Right panel: Foul Play win rate vs Effective Species frontier across asks 2/24..16/24
    for arm_key, label, color in (("bc_table_free", NAMES["bc"], COLORS["bc"]), ("fp_ridge_table_free", NAMES["fp"], COLORS["fp"])):
        if arm_key in fp_arms:
            pts = [
                {
                    "value": [_round(r["effective_species"], 2), _round(r["win"], 4)],
                    "askLabel": f"{r['numerator']}/24",
                }
                for r in fp_arms[arm_key]["per_ask"]
            ]
            series.append(
                {
                    "name": label,
                    "type": "line",
                    "xAxisIndex": 1,
                    "yAxisIndex": 1,
                    "data": pts,
                    "color": color,
                    "symbolSize": 8,
                    "lineStyle": {"width": 2.4},
                    "emphasis": {"focus": "series"},
                    "label": {"show": True, "position": "top", "formatter": "js:p => p.data.askLabel", "fontSize": 9.5},
                }
            )

    fp_n = nats.get("fp_ridge_table_free", {})
    bc_n = nats.get("bc_table_free", {})
    subtitle = (
        f"Shared 1,024 held-out teams (0 leakage): Ridge FP reaches {fp_n.get('nats_tables_on', 0):.2f} tables on / "
        f"{fp_n.get('nats_tables_off', 0):.2f} off ({fp_n.get('first_try_legality_tables_off', 0):.1%} unconstrained legality) "
        f"vs BC table-free {bc_n.get('nats_tables_on', 0):.2f} / {bc_n.get('nats_tables_off', 0):.2f} "
        f"({bc_n.get('first_try_legality_tables_off', 0):.1%})."
    )
    option = {
        "title": [
            {"text": "Exact held-out nats per team (lower is better)", "left": "3%", "top": 0, "textStyle": {"fontSize": 13, "fontWeight": "normal"}},
            {"text": "Foul Play win rate vs species diversity (asks 2/24 → 16/24)", "left": "52%", "top": 0, "textStyle": {"fontSize": 13, "fontWeight": "normal"}},
        ],
        "legend": {"top": 24, "data": ["Held-out nats (tables on)", "Held-out nats (tables off)", NAMES["bc"], NAMES["fp"]]},
        "tooltip": {"trigger": "item"},
        "grid": [
            {"left": 56, "width": "39%", "top": 64, "bottom": 48},
            {"left": "55%", "right": 24, "top": 64, "bottom": 48},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "category", "data": cats},
            {"gridIndex": 1, "type": "value", "name": "Effective species (5-team subsets)", "nameLocation": "middle", "nameGap": 28, "min": 6, "max": 26},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "value", "name": "Nats per team", "min": 90, "max": 170},
            {"gridIndex": 1, "type": "value", "name": "Foul Play win rate", "min": 0.0, "max": 0.62},
        ],
        "series": series,
    }
    leg_note = ", ".join(f"{c.replace(chr(10), ' ')}: {v}%" for c, v in zip(cats, leg_vals))
    return EC.write_chart(
        option,
        path,
        title="Held-out likelihood, unconstrained legality, and Foul Play win-vs-diversity frontier",
        subtitle=subtitle,
        note=f"256-team unconstrained first-try legality (tables off): {leg_note}. Right panel traces each model's trade-off as ask increases from 2/24 (right) to 16/24 (left).",
        height=430,
        dark=DARK_COLORS,
    )


def _where_difference_happens_chart(out_path):
    """Frame 5: Where the difference happens — per-field nats change + high-ask species/item/move shifts."""
    from collections import Counter

    from team_diversity import slots_from_paste

    nats_dir = Path.home() / "vgc-data" / "results" / "nats_check"
    n_bc = json.loads((nats_dir / "no_table_loss_gidd_lr.json").read_text())
    n_fp = json.loads((nats_dir / "foul_play_ridge_no_table_loss.json").read_text())
    fields = ("Stat Points", "item", "move", "Stat Alignment", "ability", "species")
    field_labels = ["Stat Points", "Item", "Moves", "Stat Alignment", "Ability", "Species"]
    field_diffs_on = [
        round(n_fp["modes"]["tables on"]["per_field"][f]["nats_per_team"] - n_bc["modes"]["tables on"]["per_field"][f]["nats_per_team"], 3)
        for f in fields
    ]

    st = json.loads((Path.home() / "vgc-data" / "foul_play_ridge_eval" / "fp_head_to_head.json").read_text())

    def high_shares(arm):
        cells = [c for c in st["cells"].values() if c["arm"] == arm and c["numerator"] in (12, 14, 16)]
        pastes = [p for c in cells for p in c["pastes"]]
        sp, it, mv = Counter(), Counter(), Counter()
        for p in pastes:
            for s in slots_from_paste(p):
                sp[s["species"]] += 1
                it[s["item"]] += 1
                for m in s["moves"]:
                    mv[m] += 1
        n = max(len(pastes), 1)
        return {k: v / n for k, v in sp.items()}, {k: v / n for k, v in it.items()}, {k: v / n for k, v in mv.items()}

    bc_sp, bc_it, _ = high_shares("bc_table_free")
    fp_sp, fp_it, _ = high_shares("fp_ridge_table_free")
    sp_diffs = sorted(((fp_sp.get(k, 0) - bc_sp.get(k, 0)) * 100, k) for k in set(bc_sp) | set(fp_sp))
    top_sp = sp_diffs[:5] + sp_diffs[-6:]
    it_diffs = sorted(((fp_it.get(k, 0) - bc_it.get(k, 0)) * 100, k) for k in set(bc_it) | set(fp_it))
    top_it = it_diffs[:4] + it_diffs[-4:]

    pretty = {
        "basculegion": "Basculegion",
        "floetteeternal": "Floette-Eternal",
        "charizard": "Charizard",
        "whimsicott": "Whimsicott",
        "kingambit": "Kingambit",
        "garchomp": "Garchomp",
        "chandelure": "Chandelure",
        "milotic": "Milotic",
        "floettemega": "Floette-Mega",
        "sinistcha": "Sinistcha",
        "incineroar": "Incineroar",
        "charizarditey": "Charizardite Y",
        "lifeorb": "Life Orb",
        "blackglasses": "Black Glasses",
        "mysticwater": "Mystic Water",
        "leftovers": "Leftovers",
        "colburberry": "Colbur Berry",
        "kasibberry": "Kasib Berry",
        "focussash": "Focus Sash",
    }

    sp_names = [pretty.get(k, k) for _, k in top_sp]
    sp_vals = [
        {"value": round(d, 1), "itemStyle": {"color": COLORS["fp"] if d >= 0 else COLORS["bc"]}}
        for d, _ in top_sp
    ]
    it_names = [pretty.get(k, k) for _, k in top_it]
    it_vals = [
        {"value": round(d, 1), "itemStyle": {"color": COLORS["fp"] if d >= 0 else COLORS["bc"]}}
        for d, _ in top_it
    ]
    fd_vals = [
        {"value": d, "itemStyle": {"color": COLORS["good"] if d < 0 else COLORS["bc_masked"]}}
        for d in field_diffs_on
    ]

    option = {
        "title": [
            {"text": "1. Held-out nats change by field (tables on, < 0 is better)", "left": "2%", "top": 0, "textStyle": {"fontSize": 12.5, "fontWeight": "normal"}},
            {"text": "2. High-ask species shift (percentage-point change, Ridge FP − BC)", "left": "2%", "top": "34%", "textStyle": {"fontSize": 12.5, "fontWeight": "normal"}},
            {"text": "3. High-ask item shift (percentage-point change)", "left": "55%", "top": "34%", "textStyle": {"fontSize": 12.5, "fontWeight": "normal"}},
        ],
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": [
            {"left": 100, "right": 36, "top": 28, "height": "22%"},
            {"left": 112, "width": "37%", "top": "40%", "bottom": 34},
            {"left": "65%", "right": 30, "top": "40%", "bottom": 34},
        ],
        "xAxis": [
            {"gridIndex": 0, "type": "value", "min": -0.9, "max": 0.25, "name": "Δ nats", "nameGap": 4},
            {"gridIndex": 1, "type": "value", "min": -68, "max": 60, "axisLabel": {"formatter": "{value}%"}},
            {"gridIndex": 2, "type": "value", "min": -60, "max": 52, "axisLabel": {"formatter": "{value}%"}},
        ],
        "yAxis": [
            {"gridIndex": 0, "type": "category", "data": field_labels, "inverse": True, "axisTick": {"show": False}},
            {"gridIndex": 1, "type": "category", "data": sp_names, "axisTick": {"show": False}},
            {"gridIndex": 2, "type": "category", "data": it_names, "axisTick": {"show": False}},
        ],
        "series": [
            {
                "name": "Δ nats (tables on)",
                "type": "bar",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": fd_vals,
                "barWidth": 14,
                "label": {"show": True, "position": "right", "formatter": "js:p => (p.value >= 0 ? '+' : '') + p.value.toFixed(2)", "fontSize": 10},
            },
            {
                "name": "Species shift (pp)",
                "type": "bar",
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "data": sp_vals,
                "barWidth": 16,
                "label": {"show": True, "position": "right", "formatter": "js:p => (p.value >= 0 ? '+' : '') + p.value.toFixed(1) + ' pp'", "fontSize": 10},
            },
            {
                "name": "Item shift (pp)",
                "type": "bar",
                "xAxisIndex": 2,
                "yAxisIndex": 2,
                "data": it_vals,
                "barWidth": 18,
                "label": {"show": True, "position": "right", "formatter": "js:p => (p.value >= 0 ? '+' : '') + p.value.toFixed(1) + ' pp'", "fontSize": 10},
            },
        ],
    }
    return EC.write_chart(
        option,
        out_path,
        title="Where the difference happened: Stat Points drive 84% of likelihood gain, and high asks pivot to fast hyper-offense",
        subtitle="At asks 12/24–16/24 (288 teams each), Ridge Foul Play drops bulky status cores (Chandelure −58 pp, Leftovers −52 pp, Milotic −44 pp, HP ≥ 28 −17 pp) for fast offense (Basculegion +49 pp, Floette-Eternal +44 pp, Charizardite Y +41 pp, Speed ≥ 28 +13 pp).",
        note="Panel 1: 1,024 shared held-out teams (total −0.90 nats tables on, −1.05 tables off). Panels 2–3: share of teams containing each species or item across asks 12/24, 14/24, and 16/24 (288 teams per model).",
        height=620,
        dark=DARK_COLORS,
    )


def build_storyboard(summary_path=DEFAULT_SUMMARY, out_dir=DEFAULT_OUT):
    summary = json.loads(Path(summary_path).read_text())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    fp_arms = summary.get("foul_play_head_to_head", {}).get("arms", {})
    if "bc_table_free" in fp_arms and "fp_ridge_table_free" in fp_arms:
        teaser = _teaser_chart(summary, out_dir / "0_teaser.html")
        if teaser is not None:
            written.append(teaser)
        written.append(_foul_play_ask_vs_got_chart(summary, out_dir / "1_foul_play_ask_vs_got.html"))
        if summary.get("bc_ask_grid"):
            written.append(_cross_judge_transfer_chart(summary, out_dir / "2_cross_judge_transfer.html"))
    if summary.get("training_curves"):
        written.append(_training_rules_chart(summary, out_dir / "3_training_rules_and_legality.html"))
    if summary.get("nats_check"):
        written.append(_nats_and_frontier_chart(summary, out_dir / "4_nats_and_diversity_frontier.html"))
        written.append(_where_difference_happens_chart(out_dir / "5_where_the_difference_happens.html"))
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    pages = build_storyboard(a.summary, a.out)
    print("Wrote storyboard pages:", [str(p) for p in pages], flush=True)


if __name__ == "__main__":
    main()
