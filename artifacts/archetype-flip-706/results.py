"""Draw the archetype flip results (#706) as an Excalidraw scene with light and dark PNGs.

Reads <results>/<format>_<model>.json, as `olmo_archetype_706.py report` writes them. A missing file draws as "not scored yet".
Run from the repository root:
uv run --no-project --python 3.13 --with websockets --with numpy python artifacts/archetype-flip-706/results.py --results <folder> --out <folder>
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code/src"))
import excalidraw_table as excal

SPRITES = ROOT / "notes/Blog/visuals/search-loop/sprites"
BODY, TITLE = 6, 7                                                   # Nunito and Lilita One
INK, MUTED, RED, HAIR = "#1e1e1e", "#495057", "#c92a2a", "#ced4da"
BLUE, AMBER, VIOLET, GREY = ("#e7f5ff", "#1864ab"), ("#fff4e6", "#8a4b00"), ("#f3f0ff", "#5f3dc4"), ("#f1f3f5", "#495057")
FORMATS = {"series_12": ("VGC 2022 Series 12", "February to August 2022", "Series 12"), "regulation_f": ("VGC 2024 Regulation F", "January to April 2024", "Regulation F"),
           "regulation_mb": ("Champions Regulation M-B", "2026", "Regulation M-B")}
MODELS = {"olmo2_1b": "OLMo 2 1B", "olmo2_7b": "OLMo 2 7B", "olmo2_13b": "OLMo 2 13B", "olmo2_32b": "OLMo 2 32B", "olmo3_7b": "OLMo 3 7B"}
FAMILIES = (("OLMo 2", "Web text ends around\nDecember 2022", [m for m in MODELS if m.startswith("olmo2")], ["series_12"]),
            ("OLMo 3", "Training text ends\nin December 2024", ["olmo3_7b"], ["series_12", "regulation_f"]))
SIDE = {(f, m): "before" if f in early else "after" for _, _, models, early in FAMILIES for m in models for f in FORMATS}
CELLS = list(SIDE)
COLOURS = {"before": BLUE, "after": AMBER}
P_BAR = 0.0033                                                       # 0.05 / 15 tests
WIDTH = 1280
scene, images = [], {}


def text(x, y, value, size=20, colour=INK, font=BODY, align="left"):
    scene.append(dict(type="text", x=x, y=y, text=value, fontSize=size, fontFamily=font, strokeColor=colour, textAlign=align))


def box(x, y, width, height, colours, label=None, size=20, font=BODY, fill=None, dashed=False):
    shape = dict(type="rectangle", x=x, y=y, width=width, height=height, strokeColor=colours[1], backgroundColor=fill or colours[0], fillStyle="solid", strokeWidth=2,
                 roughness=1, roundness=dict(type=3), strokeStyle="dashed" if dashed else "solid")
    if label: shape["label"] = dict(text=label, fontSize=size, fontFamily=font, strokeColor=INK, textAlign="center", verticalAlign="middle")
    scene.append(shape)


def line(x, y, across, down, colour, width=2, dashed=False):
    scene.append(dict(type="line", x=x, y=y, points=[[0, 0], [across, down]], width=across, height=down, strokeColor=colour, strokeWidth=width, roughness=0,
                      strokeStyle="dashed" if dashed else "solid"))


def dot(x, y, colour, filled=True, size=16):
    scene.append(dict(type="ellipse", x=x - size / 2, y=y - size / 2, width=size, height=size, strokeColor=colour, backgroundColor=colour if filled else "#ffffff",
                      fillStyle="solid", strokeWidth=3, roughness=0))


def sprite(name, x, y, size=64):
    images[name] = SPRITES / f"{name}.png"
    scene.append(dict(type="image", fileId=name, x=x, y=y, width=size, height=size))


def signed(value, digits=2):
    shown = f"{abs(value):.{digits}f}"
    return shown if float(shown) == 0 else ("+" if value > 0 else "−") + shown


def usable(estimate, key):
    """The (value, low, high) of an estimate, or None when the report has none (no team had both swaps, or a NaN)."""
    if not estimate: return None
    values = (estimate[key], *estimate["interval"])
    return values if all(v is not None and math.isfinite(v) for v in values) else None


class Scale:
    """One shared scale for every cell of a measure: it covers all intervals, zero and round ticks."""

    def __init__(self, triples, least, width, apart=60):
        values = [v for triple in triples if triple for v in triple]
        low, high = min([0, *values]), max([0, *values])
        if high - low < least:                                       # without a floor, pure noise would fill the cell
            spare = (least - (high - low)) / 2; low, high = low - spare, high + spare
        margin = 0.04 * (high - low); self.low, self.high = low - margin, high + margin
        steps = (m * 10 ** e for e in range(-5, 4) for m in (1, 2, 2.5, 5))
        step = next(s for s in steps if s / (self.high - self.low) * width >= apart)      # tick labels need this many pixels
        self.digits = next(d for d in range(8) if abs(round(step, d) - step) < step * 1e-6)
        self.ticks = [k * step for k in range(math.ceil(self.low / step), math.floor(self.high / step) + 1)]

    def at(self, value, left, width): return left + (value - self.low) / (self.high - self.low) * width


def estimate(scale, triple, left, width, y, colour, filled):
    value, low, high = triple
    start = scale.at(low, left, width)
    line(start, y, scale.at(high, left, width) - start, 0, colour, 4)
    dot(scale.at(value, left, width), y, colour, filled)


def load(folder):
    found = {}
    for fmt, model in CELLS:
        path = folder / f"{fmt}_{model}.json"
        if not path.exists(): continue
        found[fmt, model] = report = json.loads(path.read_text())
        if report["format"] != fmt: raise SystemExit(f"{path} holds results for {report['format']}")
    for fmt in FORMATS:
        if len({json.dumps(r["teams"], sort_keys=True) for (f, _), r in found.items() if f == fmt}) > 1: raise SystemExit(f"{fmt}: the models were scored on different numbers of teams")
    return found


def counted(chosen, pool): return f"{len(chosen)} of {len(pool)}"


def draw(reports):
    lift = {c: usable(r["partner_lift"], "mean") for c, r in reports.items()}
    passes = {c for c in reports if lift[c] and lift[c][1] > 0 and reports[c]["partner_lift"]["p"] < P_BAR}
    missing = len(CELLS) - len(reports)

    text(0, 0, "Does OLMo's sixth Pokémon follow the team? The results", 40, font=TITLE)
    text(0, 56, "Each model saw five Pokémon from a human team and scored every legal choice for the sixth.", 22, MUTED)

    # what the measure is
    y = 108
    text(0, y, "Partner lift: does the team's plan change the pick?", 28, font=TITLE)
    y += 46
    box(0, y, 410, 112, VIOLET); sprite("charizard", 12, y + 22, 68)
    text(92, y + 12, "On Sun teams", 22, VIOLET[1], TITLE); text(92, y + 44, "How much does the model favor\nSun Pokémon over all others?", 20)
    text(432, y + 34, "−", 36, font=TITLE, align="center")
    box(454, y, 450, 112, GREY); sprite("pelipper", 462, y + 8, 48); sprite("farigiraf", 462, y + 56, 48)
    text(524, y + 12, "On Rain and Trick Room teams", 22, GREY[1], TITLE); text(524, y + 44, "How much does it favor the same\nSun Pokémon over all others?", 20)
    text(926, y + 34, "=", 36, font=TITLE, align="center")
    box(948, y, 332, 112, VIOLET, fill="#ffffff")
    text(964, y + 12, "Partner lift for Sun", 22, VIOLET[1], TITLE); text(964, y + 44, "0: the team made no difference.\n+0.69: favored 2 times as much.", 20)
    y += 126
    text(0, y, "Rain and Trick Room work the same way, and each dot below is the average of the three. Sun Pokémon have an ability that works in sun,\n"
               "such as Chlorophyll. Rain Pokémon have one that works in rain, such as Swift Swim. Trick Room Pokémon have base Speed 60 or less.", 18, MUTED)

    # the grid: one column per format, one block per model family, so each family gets its own cutoff line
    y += 72
    left, wide, gap = 222, 336, 25
    column = {fmt: left + i * (wide + gap) for i, fmt in enumerate(FORMATS)}
    plot = (106, wide - 106 - 24)                                    # offset and width of the plot inside a cell
    scale = Scale(lift.values(), 0.2, plot[1])
    for fmt, (name, when, _) in FORMATS.items():
        teams = next((r["teams"] for (f, _), r in reports.items() if f == fmt), None)
        size = f"{teams['sun']} Sun, {teams['rain']} Rain, {teams['trick_room']} Trick Room teams" if teams else "teams not scored yet"
        box(column[fmt], y, wide, 92, GREY, f"{name}\n{when}\n{size}", 18)
    text(0, y + 6, "Number at the left\nof each cell:", 18, MUTED); text(0, y + 56, "×multiplier, then lift", 18, MUTED)
    y += 108
    row = 64
    for family, cutoff, models, early in FAMILIES:
        late, top = [f for f in FORMATS if f not in early], y
        for side, formats in (("before", early), ("after", late)):
            box(column[formats[0]], y, column[formats[-1]] + wide - column[formats[0]], 44, COLOURS[side], f"{side.upper()} the cutoff", 22, font=TITLE)
        text(0, y - 4, cutoff, 18, RED)
        y += 54
        height = row * len(models) + 8
        for fmt in FORMATS:
            x, colours = column[fmt], COLOURS["before" if fmt in early else "after"]
            box(x, y, wide, height, colours, fill="#ffffff")
            for i, model in enumerate(models):
                middle = y + 4 + i * row + row / 2
                if i: line(x + 10, middle - row / 2, wide - 20, 0, HAIR, 1)
                value = lift.get((fmt, model))
                if not value:
                    text(x + wide / 2, middle - 12, "not scored yet" if (fmt, model) not in reports else "no value in the results", 18, MUTED, align="center"); continue
                line(scale.at(0, x + plot[0], plot[1]), middle - row / 2 + (2 if i else 4), 0, row - 4, INK, 2)
                text(x + 14, middle - 29, f"×{math.exp(value[0]):.2f}", 22, colours[1]); text(x + 14, middle + 2, signed(value[0]), 18, MUTED)
                estimate(scale, value, x + plot[0], plot[1], middle, colours[1], (fmt, model) in passes)
        for i, model in enumerate(models): text(0, y + 4 + i * row + row / 2 - 15, MODELS[model], 22)
        y += height
        line(column[late[0]] - gap / 2, top - 4, 0, y - top + 8, RED, 4, dashed=True)
        y += 22
    y -= 14
    for fmt in FORMATS:
        for tick in scale.ticks:
            x = scale.at(tick, column[fmt] + plot[0], plot[1])
            line(x, y - 4, 0, 8, MUTED, 2)
            text(x, y + 6, signed(tick, scale.digits), 18, INK, align="center"); text(x, y + 30, f"×{math.exp(tick):.{2 if math.exp(tick) < 9.95 else 0}f}", 18, MUTED, align="center")
    text(0, y + 6, "Partner lift", 18); text(0, y + 30, "As a multiplier", 18, MUTED)

    y += 72
    for x, filled, words in ((10, True, "Filled dot: the whole interval is above zero and p is below 0.0033"), (690, False, "Open dot: at least one of the two checks fails")):
        line(x - 8, y + 12, 48, 0, INK, 4); dot(x + 16, y + 12, INK, filled); text(x + 52, y, words, 18)
    text(2, y + 30, "Bar: 95% interval, from drawing the teams again at random. Thin vertical line: zero, the team made no difference.", 18, MUTED)

    y += 72
    sides = {s: [c for c in reports if SIDE[c] == s] for s in COLOURS}
    below = [c for c in reports if lift[c] and lift[c][2] < 0]
    sentence = f"{counted(passes, reports)} {'scored ' if missing else ''}model and format pairs {'has' if len(passes) == 1 else 'have'} an interval above zero and a p value below 0.0033." if reports else "No model and format pair is scored yet."
    second = [f"{counted([c for c in passes if SIDE[c] == s], sides[s])} {s} the cutoff" for s in COLOURS if sides[s]]
    second = [", ".join(second) + "."] if second else []
    if below: second.append(f"{len(below)} {'has' if len(below) == 1 else 'have'} an interval below zero.")
    if missing and reports: second.append(f"{missing} of {len(CELLS)} {'is' if missing == 1 else 'are'} not scored yet.")
    box(0, y, WIDTH, 88 if second else 56, VIOLET, "\n".join([sentence, *([" ".join(second)] if second else [])]), 22)
    y += 102 if second else 70
    text(0, y, "The p value is how often shuffled archetype labels give a lift at least this large. With 15 tests, we ask for 0.05 / 15 = 0.0033.\n"
               "The formats also differ in rules and legal Pokémon, so a before and after gap is a clue, not proof that training text caused it.", 18, MUTED)

    # the swap: the same 15 cells as rows, the misfit minus the fitting Pokemon
    y += 88
    text(0, y, "Swap one Pokémon: does a misfit change the pick more?", 28, font=TITLE)
    y += 44
    for x, colours, name, words in ((0, VIOLET, "Fitting Pokémon swapped in", "On at least 3 human teams of this archetype,\nand on more of them than of the other two."),
                                    (650, GREY, "Misfit swapped in", "On no human team of this archetype,\nbut on teams of the other two archetypes.")):
        box(x, y, 630, 100, colours); text(x + 16, y + 10, name, 22, colours[1], TITLE); text(x + 16, y + 42, words, 18)
    y += 112
    text(0, y, "Both replace the same slots. Each dot is the misfit minus the fitting Pokémon, with its 95% interval. At zero, the two do the same.\n"
               "Filled dot: the whole interval is on one side of zero. Open dot: the interval includes zero.", 18, MUTED)
    y += 68
    names, panel, plotted = 262, 494, 300
    panels = (("shift", names, "How far do the odds move?", "In bits. Right of zero, the misfit\nmoves them further.", 3, 1, "right"),
              ("lean", names + panel + 30, "Does it still favor the archetype?", "Left of zero, the misfit lowers the favor\nfor the archetype's Pokémon more.", 2, -1, "left"))
    change = {(what, c): usable(r["swap"].get(what), "misfit_minus_fits") for c, r in reports.items() for what in ("shift", "lean")}
    scales = {what: Scale([v for (w, _), v in change.items() if w == what], least, plotted - 8, 80) for what, least in (("shift", 0.002), ("lean", 0.1))}
    for what, x, name, words, *_ in panels:
        text(x + 8, y, name, 24, font=TITLE); text(x + 8, y + 32, words, 18, MUTED)
        text(x + plotted + 58, y + 88, "Misfit", 18, align="center"); text(x + plotted + 142, y + 88, "Fitting", 18, align="center")
    y += 118
    row = 36
    for side, colours in COLOURS.items():
        cells = [c for f in FORMATS for c in CELLS if c[0] == f and SIDE[c] == side]
        box(0, y, WIDTH, 40, colours, f"{side.upper()} the model's cutoff", 22, font=TITLE)
        y += 46
        box(0, y, WIDTH, row * len(cells) + 8, colours, fill="#ffffff")
        for i, (fmt, model) in enumerate(cells):
            top, middle = y + 4 + i * row, y + 4 + i * row + row / 2
            if i: line(10, top, WIDTH - 20, 0, HAIR, 1)
            text(14, middle - 12, FORMATS[fmt][2], 18); text(160, middle - 12, MODELS[model], 18)
            for what, x, _, _, digits, _, _ in panels:
                value = change.get((what, (fmt, model)))
                if not value:
                    text(x + plotted / 2, middle - 12, "not scored yet" if (fmt, model) not in reports else "no team had both swaps", 18, MUTED, align="center"); continue
                line(scales[what].at(0, x + 8, plotted - 8), top + 1, 0, row - 2, INK, 2)
                estimate(scales[what], value, x + 8, plotted - 8, middle, colours[1], value[1] > 0 or value[2] < 0)
                show = (lambda v, d=digits: f"{v:.{d}f}") if what == "shift" else signed
                raw = reports[fmt, model]["swap"][what]
                text(x + plotted + 58, middle - 12, show(raw["misfit"]), 18, align="center"); text(x + plotted + 142, middle - 12, show(raw["fits"]), 18, align="center")
        y += row * len(cells) + 20
    for what, x, _, _, _, sign, where in panels:
        for tick in scales[what].ticks:
            at = scales[what].at(tick, x + 8, plotted - 8)
            line(at, y - 8, 0, 8, MUTED, 2); text(at, y + 2, signed(tick, scales[what].digits), 18, align="center")
        values = [v for (w, _), v in change.items() if w == what and v]
        clear = [v for v in values if (v[1] > 0 if sign > 0 else v[2] < 0)]
        if values: text(x + 8, y + 34, f"Whole interval {where} of zero: {counted(clear, values)}{' scored' if missing else ''}", 20)
    text(0, y + 2, "Misfit minus fitting", 18)
    text(0, y + 74, "The right column uses the same units as partner lift. These swap comparisons have no p value.", 18, MUTED)
    scene.append(dict(type="rectangle", x=0, y=y + 101, width=1, height=1, strokeColor="transparent", backgroundColor="transparent", roughness=0))   # a whole-pixel height, or the PNG ends in a black row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path.home() / "vgc-data/archetype_flip_706/results")
    parser.add_argument("--out", type=Path, default=HERE)
    chosen = parser.parse_args()
    if not chosen.results.is_dir(): raise SystemExit(f"{chosen.results} is not a folder")
    reports = load(chosen.results)
    draw(reports)
    print(f"{len(reports)} of {len(CELLS)} result files found")
    for path in excal.render_scene(scene, chosen.out, "results", images=images): print(path)
