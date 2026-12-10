"""Build the throughput figure for issue #629: both safe bfloat16-weight modes keep almost all of the speedup that the
unsafe bfloat16 reference gets over float32 weights.

    python3 artifacts/ettin-17m-bf16-weights-629/build.py                  # read the sweep summary on this laptop
    python3 artifacts/ettin-17m-bf16-weights-629/build.py --from-snapshot  # rebuild the page from storyboard_data.json

Every number on the figure comes from the batch-size-256 rows of SOURCE or is arithmetic on them, done here. The numbers
go into storyboard_data.json and the page is written with write_chart (code/src/echarts_chart.py), so the page needs no
local result file. check_claims() stops the build when a number no longer supports a sentence on the figure.
render_storyboard.py then turns the page into storyboard-light.png and storyboard-dark.png.
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code/src"))
from echarts_chart import write_chart  # noqa: E402

SWEEP = Path.home() / "vgc-data/ettin_17m_bf16_weights_629"
SOURCE = SWEEP / "weights_mode_sweep_l4/profile_summary_from_log.md"  # optimizer ms per step
LOG = SWEEP / "weights_mode_sweep_l4.log"  # ms per step to two decimals; the summary rounds to one
LOG_LINE = re.compile(r"\[ettin_mdlm_profile\] sweep (.+) batch=256/256: [\d.]+s/ep \(([\d.]+) ms/step\)")
SETUP = "256, compiled model + chunked LM-head cross-entropy"
# Arm text in the profiler summary -> code ID. Reader names follow code/docs/ettin-17m-bf16-weights-629.md, "Arms".
ARMS = {
    "float32 weights + bf16 autocast (baseline)": "fp32_first",
    "float32 weights + bf16 autocast (baseline, repeated last)": "fp32_last",
    "bf16 weights, bf16 AdamW state, round to nearest (unsafe reference)": "bf16_unsafe_reference",
    "bf16 weights + float32 master weights": "bf16_master",
    "bf16 weights + stochastic rounding": "bf16_sr",
}
READER = {
    "bf16_unsafe_reference": "Unsafe reference:\nnearest rounding, bfloat16\nAdamW state and EMA",
    "bf16_master": "Master copy,\nbfloat16 weights",
    "bf16_sr": "Stochastic rounding,\nbfloat16 weights",
}
INK2, REF, MODE, BAND = "#52514e", "#8a8983", "#1495d4", "#a3a29b"
DARK = {REF: "#77766f", MODE: "#22a7e0", BAND: "#77766f"}


def collect():
    rows = {}
    for line in SOURCE.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) > 6 and cells[1] == SETUP and cells[0] in ARMS:
            rows[ARMS[cells[0]]] = {"optimizer_ms": float(cells[6])}
    for m in LOG_LINE.finditer(LOG.read_text()):
        if m.group(1) in ARMS:
            rows[ARMS[m.group(1)]]["ms_per_step"] = float(m.group(2))
    assert all("ms_per_step" in r for r in rows.values()), "an arm has no batch-size-256 timing in the log"
    assert set(rows) == set(ARMS.values()), f"missing rows: {set(ARMS.values()) - set(rows)}"
    control = (rows["fp32_first"]["ms_per_step"] + rows["fp32_last"]["ms_per_step"]) / 2
    unsafe_gain = control - rows["bf16_unsafe_reference"]["ms_per_step"]
    for row in rows.values():
        row["gain_ms"] = round(control - row["ms_per_step"], 2)
        row["share_of_unsafe_gain"] = round((control - row["ms_per_step"]) / unsafe_gain, 4)
    return {
        "gpu": "NVIDIA L4", "batch_size": 256, "timed_steps": 30, "model": "compiled model with chunked cross-entropy",
        "control_mean_ms": round(control, 2),
        "control_gap_ms": round(abs(rows["fp32_first"]["ms_per_step"] - rows["fp32_last"]["ms_per_step"]), 2),
        "unsafe_gain_ms": round(unsafe_gain, 2),
        "pass_bar_gain_ms": round(unsafe_gain / 2, 3),
        "pass_bar_ms_per_step": round(control - unsafe_gain / 2, 2),
        "arms": rows,
        "sources": [SOURCE.name, LOG.name],
    }


def check_claims(d):
    a = d["arms"]
    claims = {
        "the unsafe gain is more than twice the control-to-control gap (check 5 can resolve a speedup)": d["unsafe_gain_ms"] > 2 * d["control_gap_ms"],
        "both safe modes clear the half-gain bar": all(a[k]["gain_ms"] >= d["pass_bar_gain_ms"] for k in ("bf16_master", "bf16_sr")),
        "master copy keeps 99%": round(100 * a["bf16_master"]["share_of_unsafe_gain"]) == 99,
        "stochastic rounding keeps 89%": round(100 * a["bf16_sr"]["share_of_unsafe_gain"]) == 89,
        "stochastic rounding's slower optimizer covers its shortfall": a["bf16_sr"]["optimizer_ms"] - a["bf16_unsafe_reference"]["optimizer_ms"]
        >= a["bf16_sr"]["ms_per_step"] - a["bf16_unsafe_reference"]["ms_per_step"],
    }
    broken = [c for c, ok in claims.items() if not ok]
    if broken:
        raise SystemExit("the numbers no longer support: " + "; ".join(broken))
    return len(claims)


SHORT = {"bf16_unsafe_reference": "Unsafe reference", "bf16_master": "Master copy", "bf16_sr": "Stochastic rounding"}


def option(d):
    """A horizontal bar per arm. Below 560 px wide (a phone or a narrow chat frame) an ECharts media query drops the
    axis names and writes each arm's short name above its bar, so the bars keep most of the width."""
    a = d["arms"]
    order = ["bf16_unsafe_reference", "bf16_master", "bf16_sr"]

    def value_text(k):
        g, share = a[k]["gain_ms"], a[k]["share_of_unsafe_gain"]
        return f"{g:.1f} ms saved" if k == "bf16_unsafe_reference" else f"{share:.0%} kept ({g:.1f} ms saved)"

    wide = json.dumps([value_text(k) for k in order])
    narrow = json.dumps([f"{SHORT[k]}: {value_text(k)}" for k in order])
    pass_bar = d["pass_bar_gain_ms"]
    base = {
        "backgroundColor": "transparent",
        "animation": False,
        "textStyle": {"fontFamily": "-apple-system, BlinkMacSystemFont, 'Helvetica Neue', Helvetica, Arial, sans-serif"},
        "grid": {"left": 190, "right": 40, "top": 40, "bottom": 52},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "js:v => v.toFixed(1) + ' ms saved per step'"},
        "xAxis": {"type": "value", "min": 0, "max": 100, "interval": 10, "name": "Time saved per training step against float32 weights (ms)",
                  "nameLocation": "middle", "nameGap": 30, "nameTextStyle": {"color": INK2, "fontSize": 13},
                  "axisLabel": {"color": INK2, "fontSize": 12}, "splitLine": {"lineStyle": {"opacity": 0.35}}},
        "yAxis": {"type": "category", "inverse": True, "data": [READER[k] for k in order],
                  "axisTick": {"show": False}, "axisLabel": {"show": True, "color": INK2, "fontSize": 13, "lineHeight": 17}},
        "series": [{
            "type": "bar", "barWidth": 26,
            "data": [{"value": a[k]["gain_ms"], "itemStyle": {"color": REF if k == "bf16_unsafe_reference" else MODE},
                      "label": {"fontWeight": "normal" if k == "bf16_unsafe_reference" else "bold"}} for k in order],
            "label": {"show": True, "position": "right", "fontSize": 13, "color": INK2, "formatter": f"js:p => {wide}[p.dataIndex]"},
            "emphasis": {"focus": "series"},
            "markArea": {"silent": True, "itemStyle": {"color": BAND, "opacity": 0.22}, "label": {"show": False},
                         "data": [[{"xAxis": 0}, {"xAxis": d["control_gap_ms"]}]]},
            "markLine": {"silent": True, "symbol": "none",
                         "lineStyle": {"type": "dashed", "color": INK2, "width": 1.5},
                         "label": {"position": "start", "distance": 6, "color": INK2, "fontSize": 12,
                                   "formatter": f"Pass bar: half the reference's saving ({pass_bar:.1f} ms)"},
                         "data": [{"xAxis": pass_bar}]},
        }],
    }
    phone = {
        "grid": {"left": 6, "right": 14, "top": 40, "bottom": 52},
        "xAxis": {"max": 80, "interval": 20, "name": "Time saved per training step (ms)"},
        "yAxis": {"axisLabel": {"show": False}},
        "series": [{"barWidth": 20, "label": {"position": [0, -20], "align": "left", "backgroundColor": "#fff", "padding": [1, 3, 1, 0], "formatter": f"js:p => {narrow}[p.dataIndex]"},
                    "markLine": {"label": {"formatter": f"Pass bar: half ({pass_bar:.1f} ms)"}}}],
    }
    return {"baseOption": base, "media": [{"query": {"maxWidth": 560}, "option": phone}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-snapshot", action="store_true", help="read storyboard_data.json instead of the sweep summary")
    args = parser.parse_args()
    snapshot = HERE / "storyboard_data.json"
    d = json.loads(snapshot.read_text()) if args.from_snapshot else collect()
    n_claims = check_claims(d)
    if not args.from_snapshot:
        snapshot.write_text(json.dumps(d, indent=1) + "\n")
    a = d["arms"]
    ms = {k: a[k]["ms_per_step"] for k in a}
    title = (f"Both safe bfloat16-weight modes keep most of the unsafe speedup: "
             f"master copy {a['bf16_master']['share_of_unsafe_gain']:.0%}, stochastic rounding {a['bf16_sr']['share_of_unsafe_gain']:.0%}")
    subtitle = (f"Time saved per training step against float32 weights with bfloat16 autocast (mean of two timings, {d['control_mean_ms']:.1f} ms per step). "
                f"{d['gpu']}, {d['model']}, batch size {d['batch_size']}, {d['timed_steps']} timed steps per arm, one process.")
    note = (f"Grey band: the two float32 timings, one before and one after the other arms, differ by {d['control_gap_ms']:.2f} ms. "
            f"A mode passes if it saves at least half of the reference's {d['unsafe_gain_ms']:.1f} ms, that is, at most {d['pass_bar_ms_per_step']:.1f} ms per step. "
            f"Measured ms per step: float32 {ms['fp32_first']:.1f} and {ms['fp32_last']:.1f}, unsafe reference {ms['bf16_unsafe_reference']:.1f}, "
            f"master copy {ms['bf16_master']:.1f}, stochastic rounding {ms['bf16_sr']:.1f}. "
            f"Stochastic rounding's optimizer step takes {a['bf16_sr']['optimizer_ms']:.1f} ms against {a['bf16_unsafe_reference']['optimizer_ms']:.1f} ms for the reference, "
            f"which covers its {ms['bf16_sr'] - ms['bf16_unsafe_reference']:.1f} ms shortfall.")
    out = write_chart(option(d), HERE / "storyboard.html", title=title, subtitle=subtitle, note=note, height=300, dark=DARK)
    print(f"wrote {out.name}: master copy keeps {a['bf16_master']['share_of_unsafe_gain']:.1%}, stochastic rounding {a['bf16_sr']['share_of_unsafe_gain']:.1%} "
          f"of the {d['unsafe_gain_ms']:.1f} ms unsafe gain; {n_claims} claims checked")


if __name__ == "__main__":
    main()
