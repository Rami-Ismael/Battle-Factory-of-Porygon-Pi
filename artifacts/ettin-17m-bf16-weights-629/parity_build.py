"""Build the parity figure for issue #629: both safe bfloat16-weight modes stay within the +5-point legality bound of
float32 weights, nearest rounding crosses it, and nearest rounding's validation loss moves less than the other four runs.

    python3 artifacts/ettin-17m-bf16-weights-629/parity_build.py                  # read the five runs on this laptop
    python3 artifacts/ettin-17m-bf16-weights-629/parity_build.py --from-snapshot  # rebuild the page from parity_data.json

Every number on the figure comes from the five runs' result JSONs under SWEEP (per-pass validation loss and training
seconds from the trainer JSON, the 2,048-team unguided legality from the stage2 JSON) or is arithmetic on them, done
here. The legality interval is the 95% Newcombe hybrid-score interval of the pre-registration (code/docs/
ettin-17m-bf16-weights-629.md, check 3), with the pooled control counted as n = 2,048 because both control runs decode
the same seeds. The numbers go into parity_data.json and the page is written with write_chart
(code/src/echarts_chart.py). check_claims() stops the build when a number no longer supports a sentence on the figure.
`render_storyboard.py parity` then turns the page into parity-light.png and parity-dark.png.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code/src"))
from echarts_chart import write_chart

SWEEP = Path.home() / "vgc-data/ettin_17m_bf16_weights_629"
RUN = "enc_mdlm_full_17m_bf16w_{}"
# Code ID (run-name suffix) -> reader name, in figure order. The control runs share the code ID fp32_autocast.
ARMS = {
    "fp32_r1": "Float32 weights (control), run 1",
    "fp32_r2": "Float32 weights (control), run 2",
    "master": "bfloat16 weights, float32 master weights",
    "sr": "bfloat16 weights, stochastic rounding",
    "nearest": "bfloat16 weights, nearest rounding (positive control)",
}
BF16 = ["master", "sr", "nearest"]
SHORT = {"master": "float32 master weights", "sr": "stochastic rounding", "nearest": "nearest rounding (positive control)"}  # phone row names
BOUND_PTS, LOSS_MARGIN, Z = 5.0, 0.0005, 1.959963984540054
INK2, REF, REF2, MODE, MODE2, FAIL = "#52514e", "#8a8983", "#5f5e5a", "#1495d4", "#0f8f7e", "#d9480f"
PAGE_BG = "#fcfcfb"  # the page background, behind the interval labels so gridlines and marked lines do not cross them
DARK = {REF: "#a9a8a2", MODE: "#22a7e0", MODE2: "#2fbfa9", FAIL: "#f07a3a", PAGE_BG: "#161615"}
MINUS = "−"


def wilson(p, n):
    centre, half = p + Z * Z / (2 * n), Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return (centre - half) / (1 + Z * Z / n), (centre + half) / (1 + Z * Z / n)


def newcombe(p1, n1, p2, n2):
    """95% hybrid-score interval for p1 - p2 (Newcombe 1998, method 10)."""
    (l1, u1), (l2, u2), d = wilson(p1, n1), wilson(p2, n2), p1 - p2
    return d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def collect():
    arms = {}
    for k, reader in ARMS.items():
        run = json.loads((SWEEP / RUN.format(k) / f"{RUN.format(k)}.json").read_text())
        legal = json.loads((SWEEP / f"stage2_{RUN.format(k)}_final.json").read_text())["unguided_256"]["first_try_legal"]
        curves = run["curves"]
        assert [c["epoch"] for c in curves] == list(range(6)), f"{k}: expected the start entry and passes 1 to 5"
        steady = [c["train_seconds"] for c in curves[2:]]  # pass 1 includes compile warm-up
        arms[k] = {
            "reader_name": reader, "weights_mode": run["weights_mode"], "run_name": RUN.format(k),
            "n_teams": legal["n"], "illegal_teams": legal["n"] - legal["k"], "illegal_share": round(1 - legal["rate"], 6),
            "val_loss": [round(c["val_loss"], 6) for c in curves],
            "train_seconds_per_pass": round(sum(steady) / len(steady), 1),
        }
    n = arms["fp32_r1"]["n_teams"]
    assert all(a["n_teams"] == n for a in arms.values()), "arms scored different team counts"
    pooled = (arms["fp32_r1"]["illegal_share"] + arms["fp32_r2"]["illegal_share"]) / 2
    for k in BF16:
        lo, hi = newcombe(arms[k]["illegal_share"], n, pooled, n)
        arms[k]["diff_pts"] = round(100 * (arms[k]["illegal_share"] - pooled), 4)
        arms[k]["interval_pts"] = [round(100 * lo, 4), round(100 * hi, 4)]
        arms[k]["passes_legality"] = 100 * hi < BOUND_PTS
    control_loss = (arms["fp32_r1"]["val_loss"][-1] + arms["fp32_r2"]["val_loss"][-1]) / 2
    for a in arms.values():
        a["val_loss_rise"] = round(a["val_loss"][-1] - a["val_loss"][0], 5)
    return {
        "model": "pretrained Ettin 17M masked text diffusion model", "passes": 5, "batch_size": 256, "n_teams": n,
        "decoding": "unguided, random order", "pooled_control_illegal_share": round(pooled, 6),
        "control_gap_pts": round(100 * (arms["fp32_r2"]["illegal_share"] - arms["fp32_r1"]["illegal_share"]), 3),
        "bound_pts": BOUND_PTS, "control_val_loss": round(control_loss, 6), "val_loss_limit": round(control_loss + LOSS_MARGIN, 6),
        "arms": arms,
        "sources": [f"{RUN.format(k)}/{RUN.format(k)}.json" for k in ARMS] + [f"stage2_{RUN.format(k)}_final.json" for k in ARMS],
    }


def close(arm, quoted):
    """True when the difference and interval match the numbers quoted on issue #629 to their two decimals."""
    return all(abs(v - q) <= 0.005 for v, q in zip([arm["diff_pts"], *arm["interval_pts"]], quoted))


def check_claims(d):
    a = d["arms"]
    claims = {
        "both safe modes pass the legality check": a["master"]["passes_legality"] and a["sr"]["passes_legality"],
        "nearest rounding fails the legality check": not a["nearest"]["passes_legality"],
        "master difference is -1.25 points (-4.30 to +1.81)": close(a["master"], [-1.25, -4.30, 1.81]),
        "stochastic rounding difference is -0.12 points (-3.18 to +2.93)": close(a["sr"], [-0.12, -3.18, 2.93]),
        "nearest rounding difference is +2.66 points (-0.40 to +5.71)": close(a["nearest"], [2.66, -0.40, 5.71]),
        "every run starts from the same validation loss": len({x["val_loss"][0] for x in a.values()}) == 1,
        "every bfloat16 arm is under the validation loss limit": all(a[k]["val_loss"][-1] <= d["val_loss_limit"] for k in BF16),
        "nearest rounding's loss rises least": all(a["nearest"]["val_loss_rise"] < x["val_loss_rise"] for k, x in a.items() if k != "nearest"),
        "the other four final losses lie within 0.0004 of each other": max(a[k]["val_loss"][-1] for k in a if k != "nearest") - min(a[k]["val_loss"][-1] for k in a if k != "nearest") < 0.0004,
        "the loss axis 0.346 to 0.364 holds every point": all(0.346 < v < 0.364 for x in a.values() for v in x["val_loss"]),
    }
    broken = [c for c, ok in claims.items() if not ok]
    if broken:
        raise SystemExit("the numbers no longer support: " + "; ".join(broken))
    return len(claims)


def signed(v):
    return f"+{v:.2f}" if v > 0.005 else f"{MINUS}{abs(v):.2f}" if v < -0.005 else "0.00"


def option(d):
    """Two panels stacked in one chart: the legality interval per bfloat16 arm, then validation loss per pass.
    Below 560 px wide an ECharts media query narrows the titles and moves the arm names above their intervals."""
    a = d["arms"]
    font = "-apple-system, BlinkMacSystemFont, 'Helvetica Neue', Helvetica, Arial, sans-serif"
    rows = {"master": "bfloat16 weights,\nfloat32 master weights", "sr": "bfloat16 weights,\nstochastic rounding",
            "nearest": "bfloat16 weights,\nnearest rounding\n(positive control)"}
    color = {k: MODE if a[k]["passes_legality"] else FAIL for k in BF16}
    value_text = {k: f"{signed(a[k]['diff_pts'])} ({signed(a[k]['interval_pts'][0])} to {signed(a[k]['interval_pts'][1])})" for k in BF16}
    pooled = 100 * d["pooled_control_illegal_share"]
    title = {"left": 0, "textStyle": {"fontSize": 15, "fontWeight": "bold", "width": 720, "overflow": "break", "lineHeight": 20},
             "subtextStyle": {"fontSize": 13, "color": INK2, "lineHeight": 18}, "itemGap": 6}
    whiskers = [{
        "type": "line", "name": f"{ARMS[k]}, 95% interval", "xAxisIndex": 0, "yAxisIndex": 0, "symbol": "path://M0,-1L0,1", "symbolSize": [2, 14],
        "lineStyle": {"color": color[k], "width": 2.5}, "itemStyle": {"color": color[k]}, "silent": True, "tooltip": {"show": False},
        "data": [[a[k]["interval_pts"][0], rows[k]], [a[k]["interval_pts"][1], rows[k]]],
    } for k in BF16]
    dots = {
        "type": "scatter", "name": "difference", "xAxisIndex": 0, "yAxisIndex": 0, "symbolSize": 13, "z": 5,
        "data": [{"value": [a[k]["diff_pts"], rows[k]], "itemStyle": {"color": color[k]},
                  "label": {"color": color[k]}} for k in BF16],
        "label": {"show": True, "position": "top", "distance": 7, "fontSize": 13, "fontWeight": "bold",
                  "backgroundColor": PAGE_BG, "padding": [2, 4], "borderRadius": 3,
                  "formatter": f"js:p => {json.dumps([value_text[k] for k in BF16])}[p.dataIndex]"},
        "tooltip": {"trigger": "item", "formatter": f"js:p => {json.dumps([ARMS[k] + ': ' + value_text[k] + ' points' for k in BF16])}[p.dataIndex]"},
    }
    def guide_lines(control_text, bound_text):
        return [{"xAxis": 0, "lineStyle": {"type": "solid", "color": INK2, "width": 1.2}, "label": {"color": INK2, "formatter": control_text}},
                {"xAxis": d["bound_pts"], "lineStyle": {"type": "dashed", "color": FAIL, "width": 1.8},
                 "label": {"color": FAIL, "fontWeight": "bold", "formatter": bound_text}}]

    # The control and bound lines sit on their own empty series; markLine defaults to z 5, so z 1 keeps them under the dot labels.
    guides = {"type": "line", "name": "guides", "xAxisIndex": 0, "yAxisIndex": 0, "data": [], "silent": True, "z": 1,
              "markLine": {"silent": True, "z": 1, "symbol": "none", "label": {"position": "start", "fontSize": 12, "distance": 6},
                           "data": guide_lines(f"pooled control ({pooled:.2f}% illegal)", "bound: +5 points")}}
    line_color = {"fp32_r1": REF, "fp32_r2": REF2, "master": MODE, "sr": MODE2, "nearest": FAIL}
    passes = ["start"] + [f"pass {i}" for i in range(1, d["passes"] + 1)]
    lines = [{
        "type": "line", "name": ARMS[k], "xAxisIndex": 1, "yAxisIndex": 1, "data": a[k]["val_loss"], "symbolSize": 6,
        "color": line_color[k], "lineStyle": {"width": 3 if k == "nearest" else 2, "type": "dashed" if k == "fp32_r2" else "solid"},
        "emphasis": {"focus": "series"},
        "endLabel": {"show": k in ("nearest", "fp32_r1"), "fontSize": 12, "color": FAIL if k == "nearest" else INK2, "distance": 8,
                     "formatter": "nearest rounding" if k == "nearest" else "other four runs"},
    } for k in ARMS]
    base = {
        "backgroundColor": "transparent", "animation": False, "textStyle": {"fontFamily": font},
        "title": [
            {**title, "top": 0, "text": "Both safe bfloat16 modes stay under the +5-point bound; nearest rounding crosses it",
             "subtext": "Illegal share minus the pooled float32 control, in percentage points, with 95% Newcombe intervals;\nan arm passes if its whole interval lies below +5."},
            {**title, "top": 372, "text": "Nearest rounding's weights move less; the other four runs overlap",
             "subtext": "Validation loss after each training pass; every run overfits this subset, so nearest rounding's lower loss is not a win."},
        ],
        "grid": [{"left": 170, "right": 30, "top": 105, "height": 200},
                 {"left": 70, "right": 130, "top": 505, "height": 230}],
        "legend": {"top": 440, "left": 0, "itemWidth": 22, "itemGap": 14, "textStyle": {"fontSize": 12, "color": INK2},
                   "data": list(ARMS.values()), "width": 720},
        # Axis tooltip for the loss panel; the interval dots carry their own item tooltip.
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "line"},
                    "valueFormatter": "js:v => typeof v === 'number' ? v.toFixed(5) : v"},
        "xAxis": [
            {"type": "value", "gridIndex": 0, "min": -6, "max": 8, "interval": 2, "name": "Difference in illegal share from the pooled control (percentage points)",
             "nameLocation": "middle", "nameGap": 30, "nameTextStyle": {"color": INK2, "fontSize": 13},
             "axisLabel": {"color": INK2, "fontSize": 12, "formatter": f"js:v => v > 0 ? '+' + v : v < 0 ? '{MINUS}' + (-v) : '0'"},
             "splitLine": {"lineStyle": {"opacity": 0.35}}},
            {"type": "category", "gridIndex": 1, "data": passes, "boundaryGap": False,
             "axisLabel": {"color": INK2, "fontSize": 12}, "axisPointer": {"show": True, "type": "line"}},
        ],
        "yAxis": [
            {"type": "category", "gridIndex": 0, "inverse": True, "data": [rows[k] for k in BF16],
             "axisTick": {"show": False}, "axisLine": {"show": False}, "axisLabel": {"color": INK2, "fontSize": 13, "lineHeight": 17}},
            {"type": "value", "gridIndex": 1, "min": 0.346, "max": 0.364, "interval": 0.002,
             "name": "Validation loss", "nameLocation": "middle", "nameGap": 52, "nameTextStyle": {"color": INK2, "fontSize": 13},
             "axisLabel": {"color": INK2, "fontSize": 12, "formatter": "js:v => v.toFixed(3)"}, "splitLine": {"lineStyle": {"opacity": 0.35}}},
        ],
        "series": [guides, *whiskers, dots, *lines],
    }
    phone = {
        "title": [{"textStyle": {"width": 340}, "subtextStyle": {"width": 340, "overflow": "break"}},
                  {"top": 405, "textStyle": {"width": 340}, "subtextStyle": {"width": 340, "overflow": "break"}}],
        "grid": [{"left": 8, "right": 12, "top": 165, "height": 185}, {"left": 52, "right": 16, "top": 640, "height": 110}],
        "legend": {"top": 535, "width": 340, "orient": "vertical", "itemGap": 4},
        "xAxis": [{"name": "Difference from the pooled control (points)"}, {}],
        "yAxis": [{"axisLabel": {"inside": True, "align": "left", "verticalAlign": "bottom", "padding": [0, 0, 12, 0], "fontSize": 12, "lineHeight": 14,
                              "formatter": f"js:v => ({json.dumps({rows[k]: SHORT[k] for k in BF16})})[v]"}}, {"nameGap": 40}],
        "series": [{"markLine": {"data": guide_lines("pooled control", "+5 bound")}}, *[{} for _ in whiskers],
                   {"label": {"position": "bottom", "distance": 6, "fontSize": 12}},
                   *[{"endLabel": {"show": False}} for _ in lines]],
    }
    return {"baseOption": base, "media": [{"query": {"maxWidth": 560}, "option": phone}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-snapshot", action="store_true", help="read parity_data.json instead of the run JSONs")
    args = parser.parse_args()
    snapshot = HERE / "parity_data.json"
    d = json.loads(snapshot.read_text()) if args.from_snapshot else collect()
    n_claims = check_claims(d)
    if not args.from_snapshot:
        snapshot.write_text(json.dumps(d, indent=1) + "\n")
    a = d["arms"]
    title = "bfloat16 weights with float32 master weights or stochastic rounding match float32 weights after 5 passes"
    subtitle = (f"Pretrained Ettin 17M masked text diffusion model, five training runs of {d['passes']} passes at batch size {d['batch_size']} from the same checkpoint. "
                f"Each run is scored on {d['n_teams']:,} unguided teams with random-order decoding; lower is better in both panels.")
    note = (f"The two control runs differ by {d['control_gap_pts']:.1f} points of illegal share (run 2 minus run 1). "
            f"Validation loss limit {d['val_loss_limit']:.5f} (control mean {d['control_val_loss']:.5f} + {LOSS_MARGIN}): "
            f"float32 master weights {a['master']['val_loss'][-1]:.5f}, stochastic rounding {a['sr']['val_loss'][-1]:.5f}, nearest rounding {a['nearest']['val_loss'][-1]:.5f}, all under it. "
            f"Nearest rounding drops small updates, so its loss rose {a['nearest']['val_loss_rise']:.5f} from the start against "
            f"{(a['fp32_r1']['val_loss_rise'] + a['fp32_r2']['val_loss_rise']) / 2:.5f} for the control.")
    out = write_chart(option(d), HERE / "parity.html", title=title, subtitle=subtitle, note=note, height=780, dark=DARK)
    print(f"wrote {out.name}: " + ", ".join(f"{k} {a[k]['diff_pts']:+.2f} pts ({a[k]['interval_pts'][0]:+.2f} to {a[k]['interval_pts'][1]:+.2f})" for k in BF16)
          + f"; {n_claims} claims checked")


if __name__ == "__main__":
    main()
