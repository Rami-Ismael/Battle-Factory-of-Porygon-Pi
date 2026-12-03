"""Foul Play 4-battle deep re-battle report & figures for Issue #432 (Item 7).

Compares Uniform, shared recipe (`g=2` and `g=8`) against one Masked control (`g=2` and `g=8`) under Foul Play deterministic argmax (30,000 iterations, 1 sample, 4 battles
per meta team, slots shuffled, elite cut 0.500 per #460; weakness pressure skipped per owner
decision 2026-11-29).

Measures:
  - Held elite line-ups and novel held elite line-ups at the Foul Play cut 0.500 (and 0.531 exploratory)
  - Mean Foul Play win rate across elite line-ups and across top-16 BC vs top-16 Foul Play finalists
  - Spearman rank correlation and top-16 finalist overlap between BC 4-battle and Foul Play 4-battle scores
  - Bootstrap 95% intervals and Uniform minus Masked differences at matched guidance (g=2, g=8)

FP432_CONTROL picks the Masked control:
  full_filter (default)  Masked, full filter: the retired control, trained and sampled with the legal Pokémon
                         construction tables. Kept so the 2026-12-02 result reproduces.
  tablefree              Masked without those tables in training or sampling, the control the owner chose on 2026-11-30.
                         docs/uniform-vs-masked-foulplay.md holds its rules and predictions. Adds the count ratio of held
                         line-ups and the per-seed counts the rules read.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from echarts_chart import write_chart

RES_DIR = Path.home() / "vgc-data/results"
FP_CUT = 0.500
BC_CUT = 0.531
BOOT_DRAWS = 2000
BOOT_SEED = 43270
TRAINING_LUCK = 0.026                                     # largest win-rate gap seen between two trainings of one recipe (behaviour cloning)
CONTROL = os.environ.get("FP432_CONTROL", "full_filter")
if CONTROL not in ("full_filter", "tablefree"):
    raise SystemExit(f"FP432_CONTROL={CONTROL}: full_filter or tablefree")

OUT_JSON = RES_DIR / ("uniform_eval_suite_432_foulplay_d4.json" if CONTROL == "full_filter" else "uniform_vs_tablefree_masked_foulplay_d4.json")
MASKED_IDS = dict(
    full_filter=("shuffled_linear_filtered_gidd_lr", "shuffled_linear_filtered_gidd_lr_g8"),
    tablefree=("masked_tablefree_gidd_lr_tables_off", "masked_tablefree_gidd_lr_tables_off_g8"),
)[CONTROL]
MASKED_READER = dict(full_filter="Masked, full filter", tablefree="Masked")[CONTROL]
PAIRS = (("g2", "udlm_loglinear_gidd_lr_k84", MASKED_IDS[0]), ("g8", "udlm_loglinear_gidd_lr_k84_g8", MASKED_IDS[1]))
GRIDS = (
    dict(id="udlm_loglinear_gidd_lr_k84", reader="Uniform, shared recipe (g=2)", family="uniform", g="g2", color="#0f766e", dark="#5eead4"),
    dict(id=MASKED_IDS[0], reader=f"{MASKED_READER}, shared recipe (g=2)", family="masked", g="g2", color="#2563eb", dark="#93c5fd"),
    dict(id="udlm_loglinear_gidd_lr_k84_g8", reader="Uniform, shared recipe (g=8)", family="uniform", g="g8", color="#0d9488", dark="#2dd4bf"),
    dict(id=MASKED_IDS[1], reader=f"{MASKED_READER}, shared recipe (g=8)", family="masked", g="g8", color="#1d4ed8", dark="#60a5fa"),
)
GRID_BY_ID = {g["id"]: g for g in GRIDS}
DARK_MAP = {g["color"]: g["dark"] for g in GRIDS}
DARK_MAP.update({"#1baf7a": "#199e70", "#9ca3af": "#6f6e69", "#c2410c": "#fdba74"})


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def line_up(paste: str) -> tuple[str, ...]:
    return tuple(sorted(norm(b.strip().split("\n")[0].split("@")[0]) for b in re.split(r"\n\s*\n", paste.strip())))


def _ranks(values) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty_like(arr)
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def spearman_corr(x, y) -> float:
    rx, ry = _ranks(x), _ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def bootstrap_mean(values, *, draws=BOOT_DRAWS, seed=BOOT_SEED) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return dict(mean=None, interval=[None, None], n=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(draws, arr.size))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return dict(mean=float(arr.mean()), interval=[float(lo), float(hi)], n=int(arr.size))


def bootstrap_spearman(xs, ys, *, draws=BOOT_DRAWS, seed=BOOT_SEED + 1) -> dict:
    ax, ay = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    if ax.size < 3:
        return dict(mean=None, interval=[None, None], n=int(ax.size))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ax.size, size=(draws, ax.size))
    vals = [spearman_corr(ax[row], ay[row]) for row in idx]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return dict(mean=spearman_corr(ax, ay), interval=[float(lo), float(hi)], n=int(ax.size))


def bootstrap_diff(a_vals, b_vals, *, draws=4000, seed=BOOT_SEED + 5) -> dict:
    a, b = np.asarray(a_vals, dtype=np.float64), np.asarray(b_vals, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return dict(mean=None, interval=[None, None])
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, a.size, size=(draws, a.size))
    ib = rng.integers(0, b.size, size=(draws, b.size))
    diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(mean=float(a.mean() - b.mean()), interval=[float(lo), float(hi)])


def _load_train_lineups(cache_path: Path | None = None) -> set[tuple[str, ...]]:
    path = cache_path or (Path(os.environ["FP432_TRAIN_LINEUPS"]) if os.environ.get("FP432_TRAIN_LINEUPS") else None)
    if path is not None and path.exists():
        return {tuple(sorted(lu)) for lu in json.loads(path.read_text())}
    import retrain_default_report as R

    return {tuple(sorted(lu)) for lu in R._train_lineups()}


def _summarize_one(grid_meta: dict, fp_data: dict, bc_data: dict | None, train_lineups: set[tuple[str, ...]]) -> dict:
    fp_rows = fp_data.get("fresh", [])
    bc_by_paste = {r["paste"]: float(r["fresh"]) for r in (bc_data.get("fresh", []) if bc_data else [])}

    pairs = []
    fp_scores = []
    held_500 = []
    novel_held_500 = []
    held_531 = []
    novel_held_531 = []
    battles = 0
    for r in fp_rows:
        p = r["paste"]
        sc = float(r["fresh"])
        battles += int(r.get("battles", 0))
        lu = line_up(p)
        is_novel = lu not in train_lineups
        fp_scores.append(sc)
        if sc >= FP_CUT:
            held_500.append(lu)
            if is_novel:
                novel_held_500.append(lu)
        if sc >= BC_CUT:
            held_531.append(lu)
            if is_novel:
                novel_held_531.append(lu)
        if p in bc_by_paste:
            pairs.append((bc_by_paste[p], sc, p))

    n = len(fp_scores)
    top_k = min(16, len(pairs))
    top_bc_pastes = {p for _, _, p in sorted(pairs, key=lambda t: -t[0])[:top_k]}
    top_fp_pastes = {p for _, _, p in sorted(pairs, key=lambda t: -t[1])[:top_k]}
    top_bc_fp_scores = [sc for _, sc, p in pairs if p in top_bc_pastes]
    top_fp_fp_scores = [sc for _, sc, p in pairs if p in top_fp_pastes]

    return dict(
        id=grid_meta["id"],
        reader=grid_meta["reader"],
        family=grid_meta["family"],
        g=grid_meta["g"],
        elite_line_ups=n,
        battles=battles,
        held_at_500=len(held_500),
        held_rate_500=bootstrap_mean([1.0 if s >= FP_CUT else 0.0 for s in fp_scores]),
        novel_held_at_500=len(novel_held_500),
        held_at_531=len(held_531),
        novel_held_at_531=len(novel_held_531),
        mean_fp_win=bootstrap_mean(fp_scores),
        top16_bc_fp_win=bootstrap_mean(top_bc_fp_scores),
        top16_fp_win=bootstrap_mean(top_fp_fp_scores),
        top16_overlap=len(top_bc_pastes & top_fp_pastes),
        top16_k=top_k,
        spearman_bc_vs_fp=bootstrap_spearman([a for a, _, _ in pairs], [b for _, b, _ in pairs]),
        bc_vs_fp_points=[[round(a, 4), round(b, 4)] for a, b, _ in pairs],
        held_line_ups=[list(lu) for lu in sorted(set(held_500))],
        fp_scores=fp_scores,
    )


def count_ratio(a: int, b: int) -> dict:
    """Held line-ups of two models drawn from the same number of teams: ratio with a 95% interval on the log scale."""
    if not a or not b:
        return dict(ratio=None, interval=[None, None])
    se = float(np.sqrt(1 / a + 1 / b))
    ratio = a / b
    return dict(ratio=ratio, interval=[ratio * float(np.exp(-1.96 * se)), ratio * float(np.exp(1.96 * se))])


def grid_counts(grid_id: str, held: set[tuple[str, ...]], results_dir: Path) -> dict:
    """Teams in the ask grid, and for each sampling seed how many held line-ups that seed drew with an elite team."""
    cells = json.loads((results_dir / f"stat_points_84_{grid_id}.json").read_text())["cells"].values()
    by_seed: dict[int, set] = {}
    teams = 0
    for c in cells:
        teams += len(c["pastes"])
        for paste, y in zip(c["pastes"], c["y"]):
            lu = line_up(paste)
            if y >= BC_CUT and lu in held:
                by_seed.setdefault(int(c["seed"]), set()).add(lu)
    return dict(teams=teams, held_by_seed={str(s): len(v) for s, v in sorted(by_seed.items())})


def verdict_numbers(u: dict, m: dict, results_dir: Path) -> dict:
    """The numbers docs/uniform-vs-masked-foulplay.md's rules read, and what the rules say."""
    gu, gm = (grid_counts(x["id"], {tuple(lu) for lu in x["held_line_ups"]}, results_dir) for x in (u, m))
    ratio = count_ratio(u["held_at_500"], m["held_at_500"])
    seeds = sorted(set(gu["held_by_seed"]) | set(gm["held_by_seed"]))
    seeds_ahead = sum(gu["held_by_seed"].get(s, 0) > gm["held_by_seed"].get(s, 0) for s in seeds)
    gap = bootstrap_diff(u["fp_scores"], m["fp_scores"])
    lo = gap["interval"][0]
    return dict(
        teams=dict(uniform=gu["teams"], masked=gm["teams"]),
        held_by_seed=dict(uniform=gu["held_by_seed"], masked=gm["held_by_seed"]),
        seeds_uniform_ahead=seeds_ahead,
        held_count_ratio=ratio,
        shared_held_line_ups=len({tuple(x) for x in u["held_line_ups"]} & {tuple(x) for x in m["held_line_ups"]}),
        more=bool(ratio["interval"][0] and ratio["interval"][0] > 1 and seeds_ahead == len(seeds) == 3),
        stronger=("yes" if lo is not None and lo > 0 and gap["mean"] >= TRAINING_LUCK
                  else "ahead, within training luck" if lo is not None and lo > 0 else "not shown"),
    )


def summarize_grids(*, results_dir: Path = RES_DIR, train_lineups: set[tuple[str, ...]] | None = None) -> dict:
    tlu = train_lineups if train_lineups is not None else _load_train_lineups()
    grids_out = {}
    for g in GRIDS:
        fp_path = results_dir / f"line_up_yield_{g['id']}_fp_d4.json"
        if not fp_path.exists():
            continue
        bc_path = results_dir / f"line_up_yield_{g['id']}.json"
        bc_data = json.loads(bc_path.read_text()) if bc_path.exists() else None
        grids_out[g["id"]] = _summarize_one(g, json.loads(fp_path.read_text()), bc_data, tlu)

    comparisons = {}
    for g_tag, u_id, m_id in PAIRS:
        if u_id in grids_out and m_id in grids_out:
            u, m = grids_out[u_id], grids_out[m_id]
            comparisons[g_tag] = dict(
                uniform_id=u_id,
                masked_id=m_id,
                mean_fp_diff=bootstrap_diff(u["fp_scores"], m["fp_scores"]),
                held_rate_500_diff=bootstrap_diff(
                    [1.0 if s >= FP_CUT else 0.0 for s in u["fp_scores"]],
                    [1.0 if s >= FP_CUT else 0.0 for s in m["fp_scores"]],
                ),
            )
            if CONTROL == "tablefree":
                comparisons[g_tag].update(verdict_numbers(u, m, results_dir))

    # Strip raw score arrays before persisting lightweight summary (keep bc_vs_fp_points for plotting)
    slim_grids = {k: {kk: vv for kk, vv in v.items() if kk != "fp_scores"} for k, v in grids_out.items()}
    return dict(issue=432, item=7, policy="foulplay", per_cell=4, verdict_cut=FP_CUT, exploratory_cut=BC_CUT, grids=slim_grids, comparisons=comparisons)


# ---------------------------------------------------------------- ECharts figures
def build_bc_vs_fp_figure(summary: dict, out_dir: Path) -> Path:
    items = list(summary["grids"].values())
    n = max(len(items), 1)
    width = 88.0 / n
    opt = {
        "animation": False,
        "legend": {"top": 4, "type": "plain", "data": ["Held under Foul Play (≥ 0.500)", "Not held (< 0.500)"]},
        "tooltip": {"trigger": "item", "formatter": "js:p => p.seriesName + '<br>BC 4-battle: ' + p.value[0].toFixed(3) + '<br>Foul Play 4-battle: ' + p.value[1].toFixed(3)"},
        "title": [],
        "grid": [],
        "xAxis": [],
        "yAxis": [],
        "series": [],
    }
    for i, rec in enumerate(items):
        left = 6.0 + i * width
        rho = rec["spearman_bc_vs_fp"]["mean"]
        rho_txt = f"{rho:.2f}" if rho is not None else "n/a"
        opt["title"].append({
            "text": rec["reader"].replace(", shared recipe", ""),
            "subtext": f"held {rec['held_at_500']}/{rec['elite_line_ups']} · ρ={rho_txt} · top-16 overlap {rec['top16_overlap']}/{rec['top16_k']}",
            "left": f"{left + width / 2 - 2.5}%",
            "top": 38,
            "textAlign": "center",
            "textStyle": {"fontSize": 12},
            "subtextStyle": {"fontSize": 11},
        })
        opt["grid"].append({"left": f"{left}%", "width": f"{width - 5}%", "top": 94, "bottom": 52})
        opt["xAxis"].append({
            "type": "value",
            "gridIndex": i,
            "min": 0.40,
            "max": 0.78,
            "name": "BC 4-battle win rate" if i == n // 2 else "",
            "nameLocation": "middle",
            "nameGap": 28,
            "axisLabel": {"formatter": "js:v => v.toFixed(2)"},
        })
        opt["yAxis"].append({
            "type": "value",
            "gridIndex": i,
            "min": 0.15,
            "max": 0.70,
            "name": "Foul Play 4-battle win rate" if i == 0 else "",
            "nameLocation": "middle",
            "nameGap": 40,
            "axisLabel": {"formatter": "js:v => v.toFixed(2)"},
        })
        pts = rec["bc_vs_fp_points"]
        held_pts = [p for p in pts if p[1] >= FP_CUT]
        miss_pts = [p for p in pts if p[1] < FP_CUT]
        opt["series"].append({
            "name": "Held under Foul Play (≥ 0.500)",
            "type": "scatter",
            "xAxisIndex": i,
            "yAxisIndex": i,
            "symbolSize": 6,
            "itemStyle": {"color": "#1baf7a", "opacity": 0.85},
            "emphasis": {"focus": "series"},
            "data": held_pts,
            "markLine": {
                "symbol": "none",
                "silent": True,
                "lineStyle": {"type": "dashed", "color": "#9ca3af"},
                "label": {"show": i == n - 1, "formatter": "cut 0.500", "position": "end"},
                "data": [{"yAxis": FP_CUT}],
            },
        })
        opt["series"].append({
            "name": "Not held (< 0.500)",
            "type": "scatter",
            "xAxisIndex": i,
            "yAxisIndex": i,
            "symbolSize": 5,
            "itemStyle": {"color": "#9ca3af", "opacity": 0.45},
            "emphasis": {"focus": "series"},
            "data": miss_pts,
        })
    return write_chart(
        opt,
        out_dir / "432-fp-bc-vs-foulplay.html",
        title="BC 4-battle vs Foul Play 4-battle re-battle scores across elite line-ups (cut 0.500)",
        subtitle="Foul Play deterministic argmax (30,000 iterations, 1 sample, 4 battles/meta team, slots shuffled; policy 10).",
        note="Each point is one BC-elite line-up's best team (196 Foul Play battles against the 49 distinct top-50 meta teams).",
        height=460,
        dark=DARK_MAP,
    )


def build_held_and_top16_figure(summary: dict, out_dir: Path) -> Path:
    items = list(summary["grids"].values())
    labels = [r["reader"].replace(", shared recipe", "") for r in items]
    opt = {
        "animation": False,
        "legend": {"top": 4, "type": "plain"},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "title": [
            {"text": "Foul Play held elite line-ups (cut 0.500)", "left": "25%", "top": 42, "textAlign": "center", "textStyle": {"fontSize": 13}},
            {"text": "Mean Foul Play win rate: top-16 BC vs top-16 Foul Play finalists", "left": "75%", "top": 42, "textAlign": "center", "textStyle": {"fontSize": 13}},
        ],
        "grid": [
            {"left": 60, "width": "39%", "top": 80, "bottom": 60},
            {"left": "56%", "width": "39%", "top": 80, "bottom": 60},
        ],
        "xAxis": [
            {"type": "category", "gridIndex": 0, "data": labels, "axisLabel": {"interval": 0, "rotate": 12, "fontSize": 11}},
            {"type": "category", "gridIndex": 1, "data": labels, "axisLabel": {"interval": 0, "rotate": 12, "fontSize": 11}},
        ],
        "yAxis": [
            {"type": "value", "gridIndex": 0, "name": "Line-ups held", "nameLocation": "middle", "nameGap": 40},
            {"type": "value", "gridIndex": 1, "min": 0.30, "max": 0.65, "axisLabel": {"formatter": "js:v => v.toFixed(2)"}},
        ],
        "series": [
            {
                "name": "Held at 0.500 (total)",
                "type": "bar",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "color": "#0f766e",
                "barMaxWidth": 26,
                "emphasis": {"focus": "series"},
                "label": {"show": True, "position": "top"},
                "data": [r["held_at_500"] for r in items],
            },
            {
                "name": "Novel held at 0.500",
                "type": "bar",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "color": "#c2410c",
                "barMaxWidth": 26,
                "emphasis": {"focus": "series"},
                "label": {"show": True, "position": "top"},
                "data": [r["novel_held_at_500"] for r in items],
            },
            {
                "name": "Top-16 BC finalists (Foul Play score)",
                "type": "bar",
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "color": "#9ca3af",
                "barMaxWidth": 26,
                "emphasis": {"focus": "series"},
                "label": {"show": True, "position": "top", "formatter": "js:p => Number(p.value).toFixed(3)", "fontSize": 10},
                "data": [round(r["top16_bc_fp_win"]["mean"], 4) if r["top16_bc_fp_win"]["mean"] is not None else 0.0 for r in items],
            },
            {
                "name": "Top-16 Foul Play finalists (Foul Play score)",
                "type": "bar",
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "color": "#2563eb",
                "barMaxWidth": 26,
                "emphasis": {"focus": "series"},
                "label": {"show": True, "position": "top", "formatter": "js:p => Number(p.value).toFixed(3)", "fontSize": 10},
                "data": [round(r["top16_fp_win"]["mean"], 4) if r["top16_fp_win"]["mean"] is not None else 0.0 for r in items],
            },
        ],
    }
    return write_chart(
        opt,
        out_dir / "432-fp-held-and-top16.html",
        title=f"Foul Play 4-battle held elite yield and top-16 finalist transfer (Uniform vs {MASKED_READER}, shared recipe)",
        subtitle="Novel: the six species appear in none of the 214,055 labelled training teams of lossdata84_shuffled_only.npz.",
        note="Foul Play deterministic argmax, 4 battles per meta team (196 battles/line-up), slots shuffled.",
        height=460,
        dark=DARK_MAP,
    )


SCOPE = ("Foul Play on both sides, 4 battles against each of the 49 distinct top-50 meta teams, slots shuffled. Both models were "
         "trained and sampled without the legal Pokémon construction tables. One training seed each.")


def _pair_labels(summary: dict) -> list[tuple[str, dict, dict, dict]]:
    out = []
    for tag, u_id, m_id in PAIRS:
        if tag in summary["comparisons"]:
            out.append((f"Guidance {tag[1:]}", summary["grids"][u_id], summary["grids"][m_id], summary["comparisons"][tag]))
    return out


def build_fair_count_figure(summary: dict, out_dir: Path) -> Path:
    """More? Held line-ups per model, with the novel ones as the darker base."""
    pairs = _pair_labels(summary)
    series = []
    for k, (name, base, top) in enumerate((("Uniform", "#0f766e", "#5eb5aa"), ("Masked", "#1d4ed8", "#8fb0f5"))):
        recs = [p[1 + k] for p in pairs]
        series.append({"name": f"{name}, novel line-up", "type": "bar", "stack": name, "color": base, "barMaxWidth": 70,
                       "emphasis": {"focus": "series"}, "data": [x["novel_held_at_500"] for x in recs]})
        series.append({"name": f"{name}, line-up seen in training", "type": "bar", "stack": name, "color": top, "barMaxWidth": 70,
                       "emphasis": {"focus": "series"},
                       "label": {"show": True, "position": "top", "fontSize": 16, "fontWeight": "bold", "formatter": f"js:p => {[x['held_at_500'] for x in recs]}[p.dataIndex]"},
                       "data": [x["held_at_500"] - x["novel_held_at_500"] for x in recs]})
    head = "; ".join(f"{lab}: {u['held_at_500']} against {m['held_at_500']}" for lab, u, m, _ in pairs)
    opt = {"animation": False, "legend": {"top": 4, "type": "plain"}, "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
           "grid": {"left": 60, "right": 24, "top": 64, "bottom": 40},
           "xAxis": {"type": "category", "data": [p[0] for p in pairs], "axisLabel": {"fontSize": 14}},
           "yAxis": {"type": "value", "name": "Line-ups that held", "nameLocation": "middle", "nameGap": 40}, "series": series}
    return write_chart(opt, out_dir / "432-fair-held-count.html", title=f"Line-ups still winning half their Foul Play battles (Uniform against Masked): {head}",
                       subtitle="A line-up is six species. It holds when its best team wins at least 0.500.", note=SCOPE, height=460, dark=DARK_MAP)


def build_fair_strength_figure(summary: dict, out_dir: Path) -> Path:
    """Stronger? Uniform minus Masked in mean Foul Play win rate, with the size one training seed's luck can reach."""
    pairs = _pair_labels(summary)
    rows = [(lab, c["mean_fp_diff"]["mean"], *c["mean_fp_diff"]["interval"]) for lab, _, _, c in pairs]
    span = max(0.05, *(abs(v) for row in rows for v in row[1:])) * 1.1
    opt = {"animation": False, "tooltip": {"trigger": "item"}, "grid": {"left": 110, "right": 40, "top": 40, "bottom": 60},
           "xAxis": {"type": "value", "min": -round(span, 3), "max": round(span, 3), "name": "Uniform minus Masked, mean win rate of re-battled line-ups",
                     "nameLocation": "middle", "nameGap": 32, "axisLabel": {"formatter": "js:v => (v > 0 ? '+' : '') + v.toFixed(2)"}},
           "yAxis": {"type": "category", "data": [r_[0] for r_ in rows], "inverse": True, "axisLabel": {"fontSize": 14}},
           "series": [{"name": "95% interval", "type": "line", "symbol": "none", "lineStyle": {"width": 6, "color": "#0f766e", "opacity": 0.45},
                       "silent": True, "data": [[lo, lab], [hi, lab]]} for lab, _, lo, hi in rows]
           + [{"name": "Gap", "type": "scatter", "symbolSize": 16, "color": "#0f766e", "data": [[m, lab] for lab, m, _, _ in rows],
               "label": {"show": True, "position": "top", "fontSize": 14, "formatter": "js:p => (p.value[0] > 0 ? '+' : '') + p.value[0].toFixed(3)"},
               "markLine": {"symbol": "none", "silent": True, "lineStyle": {"type": "solid", "color": "#9ca3af"}, "label": {"show": False}, "data": [{"xAxis": 0}]},
               "markArea": {"silent": True, "itemStyle": {"color": "#9ca3af", "opacity": 0.16}, "label": {"show": True, "position": "insideBottom", "formatter": "one training seed's luck"},
                            "data": [[{"xAxis": -TRAINING_LUCK}, {"xAxis": TRAINING_LUCK}]]}}]}
    return write_chart(opt, out_dir / "432-fair-strength.html", title="How much stronger are Uniform's re-battled line-ups than Masked's?",
                       subtitle=f"A gap inside ±{TRAINING_LUCK} can come from one lucky training run.", note=SCOPE, height=340, dark=DARK_MAP)


def build_figures(summary: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if CONTROL == "tablefree":
        return [build_fair_count_figure(summary, out_dir), build_fair_strength_figure(summary, out_dir)]
    return [build_bc_vs_fp_figure(summary, out_dir), build_held_and_top16_figure(summary, out_dir)]


# ---------------------------------------------------------------- Issue comment
def _fmt_iv(d: dict, fmt: str = ".3f") -> str:
    if not d or d.get("mean") is None:
        return "—"
    lo, hi = d["interval"]
    return f"{d['mean']:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def _pic(base_url: str, stem: str, alt: str) -> str:
    return (
        f'<picture><source media="(prefers-color-scheme: dark)" srcset="{base_url}/{stem}-dark.png">'
        f'<img src="{base_url}/{stem}-light.png" alt="{alt}" width="900"></picture>'
    )


def format_fair_comment(summary: dict, base_url: str) -> str:
    """The #432 comment for the agreed control: what the pre-registered rules say, then the numbers."""
    pairs = _pair_labels(summary)
    done = len(pairs) == len(PAIRS)
    more = [c["more"] for *_, c in pairs]
    strong = [c["stronger"] for *_, c in pairs]
    lead = ("**Uniform against Masked without tables, re-battled with Foul Play"
            + ("" if done else f" ({pairs[0][0].lower()} only; the other guidance is still running)") + ".** "
            + f"More line-ups that hold: {'yes' if all(more) else 'no' if not any(more) else 'at one guidance only'}. "
            + f"Stronger line-ups: {strong[0] if len(set(strong)) == 1 else '; '.join(f'{p[0].lower()} {s}' for p, s in zip(pairs, strong))}.")
    lines = [lead, "",
             _pic(base_url, "432-fair-held-count", "Line-ups that still won at least half their Foul Play battles, Uniform against Masked, at each guidance"), "",
             _pic(base_url, "432-fair-strength", "Uniform minus Masked in mean Foul Play win rate, against the gap one training seed can cause"), "",
             "| Guidance | Model | Legal teams | Line-ups re-battled | Held at 0.500 (novel) | Share that held | Mean Foul Play win rate |",
             "| --- | --- | ---: | ---: | ---: | --- | --- |"]
    for lab, u, m, c in pairs:
        for name, key, x in (("Uniform", "uniform", u), ("Masked", "masked", m)):
            lines.append(f"| {lab} | {name} | {c['teams'][key]:,} | {x['elite_line_ups']} | {x['held_at_500']} ({x['novel_held_at_500']}) | "
                         f"{_fmt_iv(x['held_rate_500'], '.1%')} | {_fmt_iv(x['mean_fp_win'], '.3f')} |")
    lines.append("")
    for lab, u, m, c in pairs:
        ratio = c["held_count_ratio"]
        shown = "not computable" if ratio["ratio"] is None else f"{ratio['ratio']:.2f} [{ratio['interval'][0]:.2f}, {ratio['interval'][1]:.2f}]"
        lines.append(f"- **{lab}:** Uniform holds {shown} times as many line-ups, ahead in {c['seeds_uniform_ahead']} of 3 sampling seeds. "
                     f"Mean win rate gap {_fmt_iv(c['mean_fp_diff'], '+.3f')}. The two models share {c['shared_held_line_ups']} held line-ups.")
    battles = sum(x["battles"] for p in pairs for x in p[1:3])
    lines += ["", f"The rules were written before the Masked battles ran (`code/docs/uniform-vs-masked-foulplay.md`). \"More\" needs the count ratio's 95% interval above 1 and "
              f"Uniform ahead in all three sampling seeds. \"Stronger\" needs the win-rate gap's interval above 0 and a gap of at least {TRAINING_LUCK}, the largest seen between two trainings of one recipe.", "",
              f"Line-ups enter when their best team won at least 0.531 of 49 behaviour-cloning battles. {SCOPE} {battles:,} Foul Play battles in this table. "
              f"This replaces the earlier comparison in this issue, whose Masked model used the tables. Results: `~/vgc-data/results/{OUT_JSON.name}`."]
    return "\n".join(lines)


def format_comment(summary: dict, base_url: str) -> str:
    if CONTROL == "tablefree":
        return format_fair_comment(summary, base_url)
    grids = list(summary["grids"].values())
    total_battles = sum(r["battles"] for r in grids)
    comp_bits = []
    for tag, c in summary.get("comparisons", {}).items():
        comp_bits.append(f"{tag}: Uniform minus Masked mean FP win {_fmt_iv(c['mean_fp_diff'], '+.3f')}, held-rate diff {_fmt_iv(c['held_rate_500_diff'], '+.1%')}")
    comp_line = "; ".join(comp_bits) if comp_bits else "single-grid checkpoint"

    lines = [
        f"**Part 2 — Item 7 (Foul Play 4-battle deep re-battle, {total_battles:,} shuffled-slot battles, cut 0.500): {comp_line}.**",
        "",
        "Two storyboard figures compare behaviour-cloning vs Foul Play rankings across elite line-ups and Foul Play held yield / top-16 finalist transfer.",
        "",
        _pic(base_url, "432-fp-bc-vs-foulplay", "Behaviour-cloning 4-battle vs Foul Play 4-battle win rates across elite line-ups at cut 0.500"),
        "",
        _pic(base_url, "432-fp-held-and-top16", "Foul Play held elite line-ups (total and novel) and top-16 finalist transfer for Uniform vs Masked"),
        "",
        "### Primary results (Foul Play elite cut `0.500`, 4 battles per top-50 meta team = 196 battles/line-up)",
        "",
        "| Model & guidance | Elite line-ups | Battles | Held at 0.500 (novel) | Held rate [95% CI] | Mean FP win [95% CI] | Top-16 BC FP win | Top-16 FP win | Top-16 overlap | BC vs FP Spearman ρ [95% CI] |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for r in grids:
        tbc = f"{r['top16_bc_fp_win']['mean']:.3f}" if r["top16_bc_fp_win"]["mean"] is not None else "—"
        tfp = f"{r['top16_fp_win']['mean']:.3f}" if r["top16_fp_win"]["mean"] is not None else "—"
        lines.append(
            f"| {r['reader']} | {r['elite_line_ups']} | {r['battles']:,} | {r['held_at_500']} ({r['novel_held_at_500']}) | "
            f"{_fmt_iv(r['held_rate_500'], '.1%')} | {_fmt_iv(r['mean_fp_win'], '.3f')} | {tbc} | {tfp} | "
            f"{r['top16_overlap']}/{r['top16_k']} | {_fmt_iv(r['spearman_bc_vs_fp'], '.3f')} |"
        )

    lines += [
        "",
        "### Exploratory reading at the behaviour-cloning cut (`0.531`, same Foul Play battles)",
        "",
        "| Model & guidance | Held at 0.531 (novel) |",
        "| --- | ---: |",
    ]
    for r in grids:
        lines.append(f"| {r['reader']} | {r['held_at_531']} ({r['novel_held_at_531']}) |")

    lines += [
        "",
        "Scorer: Foul Play deterministic argmax (30,000 iterations, 1 sample, policy 10), slots shuffled, 4 battles against each of the 49 distinct top-50 meta teams (duplicated meta team weighted twice). Candidates are the best team per BC-elite line-up (cut `0.531`). One training seed per checkpoint; `Uniform, 4e-4 recipe` Part 2 remains blocked by #279. Results: `~/vgc-data/results/uniform_eval_suite_432_foulplay_d4.json`.",
        "<!-- uniform-eval-suite-432:foulplay_deep_d4 -->",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sm = sub.add_parser("summarize")
    sm.add_argument("--out", type=Path, default=OUT_JSON)
    sm.add_argument("--train-lineups", type=Path, default=None)
    fg = sub.add_parser("figures")
    fg.add_argument("out_dir", type=Path)
    fg.add_argument("--summary", type=Path, default=OUT_JSON)
    cm = sub.add_parser("comment")
    cm.add_argument("base_url")
    cm.add_argument("--summary", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    if args.cmd == "summarize":
        tlu = _load_train_lineups(args.train_lineups)
        data = summarize_grids(train_lineups=tlu)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2))
        print(f"FP432_SUMMARIZE_DONE {args.out}", flush=True)
    elif args.cmd == "figures":
        build_figures(json.loads(args.summary.read_text()), args.out_dir)
    elif args.cmd == "comment":
        print(format_comment(json.loads(args.summary.read_text()), args.base_url))


if __name__ == "__main__":
    main()
