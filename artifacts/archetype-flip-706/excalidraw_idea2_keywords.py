"""Draw why base models pick team-sheet Pokémon over web-famous ones (#706, idea 2): Showdown header counts, and how raw mentions and team-sheet words track the sixth-slot odds as models grow.

Reads ~/vgc-data/regulation_preference_706/idea2_keywords.json. Run from the repository root:
uv run --no-project --python 3.13 --with websockets --with numpy python artifacts/archetype-flip-706/excalidraw_idea2_keywords.py
"""
import json
from pathlib import Path

import excalidraw_1_year_match as ym
import findings as f

draw, text, box, line, dot = f.draw, f.text, f.box, f.line, f.dot
DATA = json.loads((Path.home() / "vgc-data/regulation_preference_706/idea2_keywords.json").read_text())
PIKACHU = draw.ROOT / "notes/Blog/visuals/random-search-baseline-prototype/sprites/pikachu.png"
CODE, WIDTH = 3, 1180
RAW, EVS = "#c2410c", "#1864ab"                                             # raw mentions, the team-sheet word
OLMO2, OLMO3 = ("olmo2_1b", "olmo2_7b", "olmo2_13b", "olmo2_32b"), ("olmo3_7b", "olmo3_32b")


def path(points, colour, width=4, dashed=False):
    x0, y0 = points[0]
    draw.scene.append(dict(type="line", x=x0, y=y0, points=[[x - x0, y - y0] for x, y in points], strokeColor=colour, strokeWidth=width, roughness=0,
                           strokeStyle="dashed" if dashed else "solid"))


def per_thousand(at, alone):
    v = at / alone * 1000
    return f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def headers(y):
    y = ym.section(y, 1, "Famous on the web, rare on team sheets", "A Showdown team sheet opens each Pokémon with “Garchomp @ Choice Scarf”. Counts in OLMo 2’s training text.")
    spot = DATA["spot_check"]
    rows = [("Famous on the web", f.ORANGE, [("Pikachu", "olmo2"), ("Charizard", "olmo2")]),
            ("The models’ favorites", f.GREEN, [("Garchomp", "olmo2"), ("Scizor", "olmo2"), ("Dragonite", "olmo2"), ("Gengar", "olmo2"), ("Dragapult", "olmo3")])]
    left, wide = 760, 300
    most = max(spot[n][f"{c}_at"] / spot[n][f"{c}_alone"] * 1000 for _, _, group in rows for n, c in group)
    text(80, y, "Pokémon", 18, draw.MUTED); text(470, y, "Raw mentions", 18, draw.MUTED, align="right"); text(690, y, "“{species} @” headers", 18, draw.MUTED, align="right")
    text(left, y, "Headers per 1,000 mentions", 18, draw.MUTED)
    y += 36
    for label, colours, group in rows:
        box(0, y, WIDTH, 66 * len(group) + 40, colours, fill="#ffffff")
        text(16, y + 10, label, 18, colours[1], draw.TITLE)
        y += 38
        for name, corpus in group:
            s = spot[name]; alone, at = s[f"{corpus}_alone"], s[f"{corpus}_at"]
            draw.sprite(name.lower(), 14, y - 2, 60)
            if name == "Pikachu": draw.images["pikachu"] = PIKACHU          # not in the search-loop sprite folder
            text(84, y + 6, name, 22, font=draw.TITLE)
            if corpus == "olmo3": text(84, y + 36, f"OLMo 3 text: {at / s['olmo2_at']:.0f}× OLMo 2’s {s['olmo2_at']}", 16, draw.MUTED)
            text(470, y + 12, f"{alone:,}", 22, align="right"); text(690, y + 12, f"{at:,}", 22, font=draw.TITLE, align="right")
            bar = max(3, (at / alone * 1000) / most * wide)
            box(left, y + 10, bar, 30, (colours[1], colours[1]), fill=colours[1])
            text(left + bar + 12, y + 12, per_thousand(at, alone), 22, font=draw.TITLE)
            y += 66
        y += 12
    return y + 24


def crossover(y):
    y = ym.section(y, 2, "As models grow, team-sheet words overtake raw mentions",
                   "Spearman rank correlation with each model’s no-year sixth-slot log probability, across all 959 species")
    a, top, tall, low, high = DATA["all_959"], y + 30, 300, 0.0, 0.9
    at_y = lambda v: top + tall - (v - low) / (high - low) * tall
    panels = (("OLMo 2", OLMO2, 70, 560), ("OLMo 3", OLMO3, 760, 300))
    for t in (0, 0.2, 0.4, 0.6, 0.8): text(30, at_y(t) - 11, f"{t:.1f}", 16, draw.MUTED, align="right")
    for family, models, x0, wide in panels:
        text(x0, y - 4, family, 22, font=draw.TITLE)
        for t in (0, 0.2, 0.4, 0.6, 0.8): line(x0, at_y(t), wide, 0, draw.HAIR, 1)
        step = wide / len(models); xs = [x0 + step * (k + 0.5) for k in range(len(models))]
        for x, m in zip(xs, models, strict=True): text(x, top + tall + 10, a[m]["label"].split()[-1], 18, align="center")
        for key, colour in (("alone_rho", RAW), ("evs_rho", EVS)):
            points = [(x, at_y(a[m][key])) for x, m in zip(xs, models, strict=True)]
            path(points, colour)
            for (x, py), m in zip(points, models, strict=True):
                dot(x, py, colour, size=14)
                above = a[m][key] >= a[m]["evs_rho" if key == "alone_rho" else "alone_rho"]
                text(x, py - 34 if above else py + 12, f"{a[m][key]:.3f}".lstrip("0"), 18, colour, draw.TITLE, "center")
        last = models[-1]
        if a[last]["evs_rho"] <= a[last]["alone_rho"]: raise SystemExit(f"{last}: EVs does not overtake raw mentions, so the title is wrong")
    x = 1080
    text(x, at_y(a["olmo3_32b"]["alone_rho"]) - 22, "Raw\nmentions", 18, RAW, draw.TITLE)
    text(x, at_y(a["olmo3_32b"]["evs_rho"]) - 22, "“EVs:”\nnearby", 18, EVS, draw.TITLE)
    p = a["olmo3_32b"]["evs_partial_rho"]
    text(760, top + tall + 44, f"OLMo 3 32B: “EVs:” keeps {draw.signed(p, 3)} after raw mentions are held fixed.", 16, draw.MUTED)
    text(70, top + tall + 44, "Model size", 16, draw.MUTED)
    return top + tall + 96


def subset(y):
    n = DATA["n_subset"]
    y = ym.section(y, 3, f"Among {n} well-known species, raw mentions stop predicting the pick",
                   "Same correlation, restricted to species common enough to count exact “{species} @” headers. Green: higher odds go with more of the signal.")
    s, models = DATA["subset_exact_at"], (*OLMO2, *OLMO3)
    signals = (("alone_rho", "Raw mentions", "exact count", RAW), ("at_rho", "{species} @", "exact count", EVS), ("evs_rho", "EVs:", "co-occurrence", EVS), ("vgc_rho", "VGC", "co-occurrence", EVS))
    left, wide, tall = 300, 146, 56
    for family, group, start in (("OLMo 2", OLMO2, 0), ("OLMo 3", OLMO3, 4)):
        text(left + (start + len(group) / 2) * wide, y, family, 20, font=draw.TITLE, align="center")
        line(left + start * wide + 8, y + 32, len(group) * wide - 16, 0, draw.HAIR, 2)
    for k, m in enumerate(models): text(left + (k + 0.5) * wide, y + 42, s[m]["label"].split()[-1], 18, align="center")
    y += 76
    for i, (key, label, kind, colour) in enumerate(signals):
        row = y + i * tall
        text(0, row + 8, label, 22 if i == 0 else 21, colour, draw.TITLE if i == 0 else CODE)
        text(0, row + 34, kind, 14, draw.MUTED)
        for k, m in enumerate(models): ym.cell(left + k * wide, row, wide, tall, s[m][key], 20, 3)
    for k, m in enumerate(models):
        best = max(range(len(signals)), key=lambda i: s[m][signals[i][0]])
        ym.outline(left + k * wide, y + best * tall, wide, tall, draw.INK, 4)
    y += len(signals) * tall + 14
    text(left, y, "Outlined: the strongest signal for that model.", 16, draw.MUTED)
    return y + 44


def main():
    y = f.heading("Why base models pick Dragonite, Garchomp and Dragapult over Pikachu and Charizard",
                  "Team-sheet context (“{species} @”, “EVs:”, “VGC”) beats raw web mentions, and more so as models grow.")
    y = headers(y); y = crossover(y); y = subset(y)
    text(0, y, "Method: raw mentions and “{species} @” headers are exact string counts. “EVs:” and “VGC” are approximate co-occurrence counts from Infini-gram CNF queries.", 16, draw.MUTED)
    f.finish("idea2-team-sheet-keywords")


if __name__ == "__main__":
    main()
