"""Compare the fast Foul Play setting with 30,000 iterations on every supported regulation.

    python3 src/foul_play_doubles_regulations_report.py <run folder>

The run folder holds `h2h/<tag>/`, `timing/<tag>-{fast,early-stop,original}-<seed>/`, `cols/<tag>` (opponent team ids)
and `engine`, the binary that played; the win-rate grids are read from the matchup runner's evidence folders.
Writes `regulations_summary.json` and `regulations.html` to reports/foul-play-doubles/ and prints the table.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import regulations
from echarts_chart import write_chart
from rust_matchup_runner import EVIDENCE

OUT = Path(__file__).resolve().parents[1] / "reports/foul-play-doubles"
OTHER = {"p1": "p2", "p2": "p1"}
TIMED = {"fast": "fast", "early_stop": "early-stop", "original": "original"}  # setting -> its name in the raw run folders
BLUE, INK, INK2, GREY = "#257de0", "#0b0b0b", "#52514e", "#8a8984"


def read(path):
    """Finished battles of one file; a battle that ended in an error is an exception, not a missing row."""
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    bad = [r for r in rows if "error" in r]
    if bad:
        raise ValueError(f"{path}: {len(bad)} battles failed, first {bad[0]['error'][:200]}")
    return rows


def regulation_list():
    regs = {t: {"name": r["name"], "format": r["format"]} for t, r in regulations.load().items()}
    regs["regf"] = {"name": "Regulation F", "format": "gen9vgc2024regf"}
    ordered = dict(sorted(regs.items(), key=lambda kv: (kv[0] == "regma", kv[0])))
    return {**ordered, "regmb": {"name": "Regulation M-B", "format": "gen9championsvgc2026regmb"}}


def share(values):
    v = np.array(values)
    half = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return {"share": v.mean(), "lo": v.mean() - half, "hi": v.mean() + half, "battles": 2 * len(v)}


def pair_shares(rows):
    """Share won by the fast setting in each team pair, which plays once from each side."""
    pairs = {}
    for r in rows:
        pairs.setdefault(r["pair"], []).append(float(r["winner"] == r["x_side"]) if r["winner"] in OTHER else 0.5)
    return [float(np.mean(v)) for v in pairs.values() if len(v) == 2]


def refused(rows):
    text = [str(m) for r in rows for a in r["agents"].values() for m in a.get("rejected") or []]
    return {"refused": len(text), "invalid": sum("[Invalid choice]" in m for m in text),
            "decisions": sum(a["decisions"] for r in rows for a in r["agents"].values())}


def timing(root, tag, rng):
    """Mean seconds a battle per setting, and the slowdown against the fast setting with a range over team pairs."""
    secs = {}
    for arm, stem in TIMED.items():
        per = {}
        for folder in sorted(root.glob(f"timing/{tag}-{stem}-*")):
            for r in read(folder / "battles.jsonl"):
                per.setdefault((folder.name.rsplit("-", 1)[1], r["pair"]), []).append(r["seconds"])
        secs[arm] = per
    keys = sorted(secs["fast"])
    if any(sorted(v) != keys for v in secs.values()):
        raise ValueError(f"{tag}: the timed settings did not play the same team pairs")
    m = {arm: np.array([np.mean(v[k]) for k in keys]) for arm, v in secs.items()}
    draws = rng.integers(0, len(keys), (2000, len(keys)))
    out = {"timed_battles": sum(len(v) for v in secs["fast"].values()), "seconds": {a: v.mean() for a, v in m.items()}}
    for arm in ("early_stop", "original"):
        lo, hi = np.percentile(m[arm][draws].sum(1) / m["fast"][draws].sum(1), [2.5, 97.5])
        out[f"faster_than_{arm}"] = {"ratio": m[arm].sum() / m["fast"].sum(), "lo": lo, "hi": hi}
    return out


def grid_rates(engine):
    """(format, iterations) -> battles of the win-rate grids this engine played."""
    grids = {}
    for path in EVIDENCE.glob("*/config.json"):
        cfg = json.loads(path.read_text())
        if cfg["sha256"]["engine"] == engine:
            grids.setdefault((cfg["format"], cfg["iterations"]), []).extend(read(path.parent / "battles.jsonl"))
    return grids


def team_halves(rows, opponents):
    """team -> (win rate over first games, win rate over second games) against the opponents."""
    won = {}
    for r in rows:
        for team, foe in ((r["lo"], r["hi"]), (r["hi"], r["lo"])):
            if foe in opponents:
                score = float(r[r["winner"] + "_team"] == team) if r["winner"] in OTHER else 0.5
                won.setdefault(team, ([], []))[r["game"] % 2].append(score)
    return {t: [np.mean(h) for h in halves] for t, halves in won.items() if all(halves)}


def agreement(tables, rng):
    """Correlation of team win rates within one setting and across the two, at the same number of battles.
    Columns of each table: fast first games, fast second games, 30,000 first games, 30,000 second games."""
    def corr(ts):
        c = np.corrcoef(np.concatenate([t - t.mean(0) for t in ts]).T)
        return (c[0, 1] + c[2, 3]) / 2, (c[0, 3] + c[1, 2]) / 2
    within, across = corr(tables)
    gaps = []
    for _ in range(2000):
        w, a = corr([t[rng.integers(0, len(t), len(t))] for t in tables])
        gaps.append(a - w)
    return {"teams": sum(map(len, tables)), "within": within, "across": across, "gap": across - within,
            "gap_range": list(np.percentile(gaps, [2.5, 97.5]))}


def summarize(root):
    rng = np.random.default_rng(0)
    grids = grid_rates(hashlib.sha256((root / "engine").read_bytes()).hexdigest())
    regs, others, tables = {}, [], []
    for tag, reg in regulation_list().items():
        rows = read(root / "h2h" / tag / "battles.jsonl")
        pairs = pair_shares(rows)
        regs[tag] = {"name": reg["name"], **share(pairs), **refused(rows), **timing(root, tag, rng)}
        if tag == "regmb":
            continue
        others += pairs
        opponents = {int(x) for x in (root / "cols" / tag).read_text().split(",")}
        fast, old = (team_halves(grids[reg["format"], n], opponents) for n in (10000, 30000))
        tables.append(np.array([fast[t] + old[t] for t in sorted(fast.keys() & old.keys())]))
    return {"regulations": regs, "without_regmb": share(others), "team_win_rates": agreement(tables, rng)}


def chart(summary):
    regs = list(summary["regulations"].values())
    text = {"color": INK2, "fontSize": 12}
    speed = [r["faster_than_original"] for r in regs]
    tips = [f"<b>{r['name']}</b><br>Fast setting wins {r['share']:.1%} ({r['lo']:.1%} to {r['hi']:.1%}) of {r['battles']:,} battles<br>"
            f"{r['seconds']['fast']:.2f} s a battle; 30,000-iteration setting {r['seconds']['original']:.2f} s: "
            f"{s['ratio']:.1f}× faster ({s['lo']:.1f} to {s['hi']:.1f})" for r, s in zip(regs, speed)]
    line = ("js:(p,a)=>{const s=a.coord([a.value(0),a.value(2)]),e=a.coord([a.value(1),a.value(2)]);return {type:'line',"
            "shape:{x1:s[0],y1:s[1],x2:e[0],y2:e[1]},style:{stroke:'" + BLUE + "',lineWidth:3,opacity:.55,lineCap:'round'}}}")

    def panel(i, name, points, ref):
        axes = {"xAxisIndex": i, "yAxisIndex": i}
        return [{"type": "custom", "name": "95% range", **axes, "encode": {"x": [0, 1], "y": 2}, "renderItem": line,
                 "data": [[lo, hi, k] for k, (_, lo, hi) in enumerate(points)]},
                {"type": "scatter", "name": name, **axes, "symbolSize": 10, "itemStyle": {"color": BLUE},
                 "data": [[v, k] for k, (v, _, _) in enumerate(points)],
                 "markLine": {"silent": True, "symbol": "none", "lineStyle": {"color": INK2, "type": "dashed", "width": 1},
                              "data": [{"xAxis": ref}], "label": {"show": False}}}]
    names = {"type": "category", "data": [r["name"].replace("Regulation ", "") for r in regs], "inverse": True,
             "axisLine": {"show": False}, "axisTick": {"show": False}}
    value = {"type": "value", "splitLine": {"lineStyle": {"color": GREY, "opacity": 0.22}}}
    title = {"top": 0, "textStyle": {"fontSize": 13, "color": INK}}
    top = int(np.ceil(max(s["hi"] for s in speed)))
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "confine": True,
                    "formatter": f"js:p => ({json.dumps(tips, ensure_ascii=False)})[p[0].dataIndex]"},
        "axisPointer": {"link": [{"yAxisIndex": "all"}]},
        "title": [{**title, "text": "Battles won by the fast setting", "left": "9%"}, {**title, "text": "Times slower at 30,000 iterations", "left": "65%"}],
        "grid": [{"left": "9%", "width": "50%", "top": 30, "bottom": 28}, {"left": "65%", "width": "30%", "top": 30, "bottom": 28}],
        "xAxis": [{**value, "gridIndex": 0, "min": 30, "max": 60, "interval": 10, "axisLabel": {**text, "formatter": "{value}%"}},
                  {**value, "gridIndex": 1, "min": 1, "max": top, "interval": 1, "axisLabel": {**text, "formatter": "{value}×"}}],
        "yAxis": [{**names, "gridIndex": 0, "axisLabel": {**text, "fontSize": 13}}, {**names, "gridIndex": 1, "axisLabel": {"show": False}}],
        "series": panel(0, "Share of battles won", [[round(100 * r[k], 1) for k in ("share", "lo", "hi")] for r in regs], 50)
        + panel(1, "Times faster", [[round(s[k], 2) for k in ("ratio", "lo", "hi")] for s in speed], 1)}


def main(root):
    summary = json.loads(json.dumps(summarize(root), default=float))
    (OUT / "regulations_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    regs = summary["regulations"].values()
    write_chart(chart(summary), OUT / "regulations.html", height=440, dark={BLUE: "#338ced"},
                title="Foul Play's fast setting (10,000 iterations) against its 30,000-iteration setting, by regulation",
                subtitle="Left of the dashed 50% line, the fast setting loses more than it wins.",
                note=f"Dots are averages and lines are 95% ranges.\nFast setting: 10,000 search iterations a turn, Team Preview picks the two leads first, "
                     f"new positions store their moves only when revisited, and a search stops once no other move can overtake the leader.\n"
                     f"30,000-iteration setting: all 90 Team Preview choices searched at once, and neither of the other two shortcuts.\n"
                     f"Left: battles between the two, with the 30,000-iteration setting also allowed to stop early. "
                     f"{summary['regulations']['regmb']['battles']:,} battles on M-B, {summary['regulations']['rega']['battles']:,} on each other regulation, "
                     f"each team pair played from both sides.\nRight: average seconds a battle under the 30,000-iteration setting divided by the fast setting's, over {next(iter(regs))['timed_battles']} battles each. Both ran on the same optimized engine.")
    print("| Regulation | Fast setting wins (95% range) | Seconds a battle: fast setting | Seconds a battle: 30,000 iterations with early stop | Seconds a battle: 30,000 iterations "
          "| 30,000 with early stop ÷ fast, in time (95% range) | 30,000 ÷ fast, in time (95% range) |\n|---|---:|---:|---:|---:|---:|---:|")
    for r in regs:
        sec, e, o = r["seconds"], r["faster_than_early_stop"], r["faster_than_original"]
        print(f"| {r['name'].replace('Regulation ', '')} | {r['share']:.3f} ({r['lo']:.3f}–{r['hi']:.3f}) | {sec['fast']:.2f} | {sec['early_stop']:.2f} "
              f"| {sec['original']:.2f} | {e['ratio']:.1f} ({e['lo']:.1f}–{e['hi']:.1f}) | {o['ratio']:.1f} ({o['lo']:.1f}–{o['hi']:.1f}) |")
    print(json.dumps({k: summary[k] for k in ("without_regmb", "team_win_rates")}), {k: sum(r[k] for r in regs) for k in ("refused", "invalid", "decisions")})


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
