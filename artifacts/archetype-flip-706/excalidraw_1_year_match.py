"""Draw how the year-match test (#706) works, what five models scored, and where the score comes from.

Run from the repository root:
uv run --no-project --python 3.13 --with websockets --with numpy python artifacts/archetype-flip-706/excalidraw_1_year_match.py
"""
import json
import math
import re
from pathlib import Path
from statistics import mean

import findings as f

draw, text, box, line, dot = f.draw, f.text, f.box, f.line, f.dot
DATA = Path.home() / "vgc-data/regulation_preference_706"
MODELS = {"olmo2_1b": "OLMo 2 1B", "olmo2_7b": "OLMo 2 7B", "olmo2_13b": "OLMo 2 13B", "olmo3_7b": "OLMo 3 7B", "qwen35_9b": "Qwen3.5 9B base"}
YEARS, WIDTH, TEAM = range(2014, 2027), 1180, "MB146"
OLD, NEW, LAST = range(2014, 2019), range(2023, 2026), range(2026, 2027)     # 3DS years, Scarlet and Violet years, the unseen year


def section(y, number, title, under):
    dot(18, y + 20, draw.BLUE[1], size=38); text(18, y + 7, str(number), 22, "#ffffff", draw.TITLE, "center")
    text(50, y + 4, title, 26, font=draw.TITLE); text(50, y + 40, under, 18, draw.MUTED)
    return y + 82


def shade(value, full=0.35):
    """White at zero, green above it, orange below it."""
    strong, part = ((43, 138, 62) if value > 0 else (217, 95, 2)), min(1, abs(value) / full) * 0.62
    return "#" + "".join(f"{round(255 + (c - 255) * part):02x}" for c in strong)


def cell(x, y, width, height, value, size=16, digits=2):
    draw.scene.append(dict(type="rectangle", x=x, y=y, width=width, height=height, strokeColor=draw.HAIR, backgroundColor=shade(value), fillStyle="solid", strokeWidth=1, roughness=0,
                           label=dict(text=draw.signed(value, digits).replace("0.", "."), fontSize=size, fontFamily=draw.BODY, strokeColor=draw.INK, textAlign="center", verticalAlign="middle")))


def outline(x, y, width, height, colour, thick=4):
    draw.scene.append(dict(type="rectangle", x=x, y=y, width=width, height=height, strokeColor=colour, backgroundColor="transparent", strokeWidth=thick, roughness=0))


def arrow(x, y, across): draw.scene.append(dict(type="arrow", x=x, y=y, points=[[0, 0], [across, 0]], width=across, height=0, strokeColor=draw.INK, strokeWidth=3, roughness=0))


def p_text(p): return "p = 0.0001" if p < 0.00015 else f"p = {p:.4f}"


def main():
    report = json.loads((DATA / "report_5models.json").read_text()); rows = json.loads((DATA / "prompts.json").read_text())["rows"]
    if list(report) != list(MODELS): raise SystemExit(f"the report holds {list(report)}")
    if any(r["p"] >= 0.05 / 7 for r in report.values()): raise SystemExit("a model misses the p limit, so the text is wrong")
    y = f.heading("Does naming a year change which Pokémon a model expects?", "The year-match test keeps a human team fixed, changes the year in the title, and reads the odds of the next Pokémon.")

    y = section(y, 1, "Only the title changes", "24 human teams, each shown under 13 titles from VGC 2014 to VGC 2026")
    box(0, y, 300, 178, draw.AMBER, fill="#ffffff"); text(16, y + 12, "Title line: changes", 20, draw.AMBER[1], draw.TITLE)
    for k, (year, x, at) in enumerate(((2014, 16, 48), (2015, 154, 48), (2016, 16, 90), (2025, 154, 90), (2026, 16, 132))): box(x, y + at, 128, 34, draw.AMBER, f"VGC {year}", 18)
    text(154, y + 137, "13 in all", 18, draw.MUTED)
    text(320, y + 66, "+", 36, font=draw.TITLE, align="center")
    box(340, y, 440, 178, draw.BLUE, fill="#ffffff"); text(356, y + 12, "Five Pokémon: always the same", 20, draw.BLUE[1], draw.TITLE)
    team = next(r for r in rows if r["team"] == TEAM)["species"][:5]
    for k, name in enumerate(team): draw.sprite(re.sub("[^a-z0-9]", "", name.lower()), 354 + 83 * k, y + 50, 78)
    text(356, y + 138, "Full sets with items, moves and stats", 18, draw.MUTED)
    arrow(796, y + 88, 48)
    box(860, y, 320, 178, f.GREEN, fill="#ffffff"); text(876, y + 12, "Odds of the next Pokémon", 20, f.GREEN[1], draw.TITLE)
    text(876, y + 50, "Exact probabilities for 965\nPokémon. The model writes\nno text. Did the odds rise for\nthat year's 30 most used?", 18)
    y += 212

    y = section(y, 2, "Score every title against every year's usage", "Qwen3.5 9B base. Green: the title raised that year's top 30 Pokémon. Orange: it lowered them.")
    grid, left, top, wide, tall = report["qwen35_9b"]["matrix"], 60, y + 54, 50, 34
    text(left + 6.5 * wide, y - 4, "Top 30 in Smogon usage, by year", 18, font=draw.TITLE, align="center"); text(0, y + 26, "Title", 18, font=draw.TITLE)
    for k, year in enumerate(YEARS):
        text(left + (k + 0.5) * wide, y + 26, str(year), 16, draw.MUTED, align="center"); text(0, top + k * tall + 5, str(year), 18, draw.MUTED)
        for j, value in enumerate(grid[k]): cell(left + j * wide, top + k * tall, wide, tall, value, 15)
    for k in range(13): outline(left + k * wide, top + k * tall, wide, tall, draw.INK, 3)
    same, other = mean(grid[k][k] for k in range(13)), mean(grid[k][j] for k in range(13) for j in range(13) if k != j)
    if abs(same - other - report["qwen35_9b"]["match"]) > 1e-6: raise SystemExit("the grid does not give the stored match score")
    x = 750
    text(x, y - 4, "How the match score is made", 22, font=draw.TITLE)
    for k, (label, value, colours) in enumerate((("Same year, 13 outlined cells", same, f.GREEN), ("Different years, 156 other cells", other, f.ORANGE), ("Match score", same - other, draw.BLUE))):
        at = y + 36 + 92 * k
        box(x + 30, at, 400, 72, colours, fill="#ffffff" if k < 2 else None); text(x + 46, at + 24, label, 18, font=draw.TITLE if k == 2 else draw.BODY); text(x + 414, at + 21, draw.signed(value, 4), 24, font=draw.TITLE, align="right")
        if k: text(x + 10, at + 16, "−=" [k - 1], 30, font=draw.TITLE, align="center")
    text(x, y + 320, f"The unit is nats, a change in log odds.\n{draw.signed(same - other, 3)} means {math.exp(same - other):.2f} times the odds.\n\n"
                     "Zero would mean the year in the title\ndoes not pick out that year's Pokémon.\n\nEach year uses one month of games from\nplayers rated 1760 or more.", 18, draw.MUTED)
    y = top + 13 * tall + 56

    y = section(y, 3, "All five finished models score above zero", "Dot: match score in nats. Bar: 95% interval over the 24 teams. Limit for seven models: p below 0.007.")
    start, at = y, lambda v: 220 + v / 0.2 * 600
    for k, (m, label) in enumerate(MODELS.items()):
        r, middle = report[m], y + 20 + 42 * k; low, high = r["match_ci"]
        text(0, middle - 13, label, 20); line(at(low), middle, at(high) - at(low), 0, draw.BLUE[1], 5); dot(at(r["match"]), middle, draw.BLUE[1])
        text(850, middle - 13, draw.signed(r["match"], 3), 20, font=draw.TITLE); text(930, middle - 11, f"{low:.3f} to {high:.3f}", 18, draw.MUTED); text(1180, middle - 11, p_text(r["p"]), 18, align="right")
    y += 42 * 5 + 4; line(at(0), start, 0, y - start, draw.INK, 2, dashed=True)
    for t in (0, 0.05, 0.1, 0.15, 0.2): text(at(t), y + 4, "0" if not t else f"+{t:.2f}", 16, draw.MUTED, align="center")
    y += 40; box(0, y, WIDTH, 48, f.PLAIN, "Not finished yet, pending on Google Colab: OLMo 2 32B and OLMo 3 32B", 20, dashed=True); y += 84

    y = section(y, 4, "The models know two eras better than single years", "Average change when the title comes from one era and the top 30 from another, in nats")
    columns = ((OLD, OLD), (OLD, NEW), (NEW, OLD), (NEW, NEW), (LAST, NEW), (LAST, LAST))
    heads = (("Titles 2014 to 2018", "Nintendo 3DS", 190), ("Titles 2023 to 2025", "Scarlet and Violet", 530), ("Title 2026", "Newer than all five models", 870))
    unders = ("2014 to 2018", "2023 to 2025", "2014 to 2018", "2023 to 2025", "2023 to 2025", "2026 itself")
    for a, b, x in heads: box(x, y, 310, 66, f.PLAIN, f"{a}\n{b}", 18)
    text(0, y + 76, "Top 30 from", 18, draw.MUTED)
    for k, name in enumerate(unders): text(190 + 340 * (k // 2) + 155 * (k % 2) + 77, y + 76, name, 18, draw.MUTED, align="center")
    y += 106
    for i, (m, label) in enumerate(MODELS.items()):
        text(0, y + 9, label, 20)
        for k, (titles, usage) in enumerate(columns):
            cell(190 + 340 * (k // 2) + 155 * (k % 2), y, 155, 40, mean(report[m]["matrix"][a - 2014][b - 2014] for a in titles for b in usage), 18, 3)
        y += 40
    last = grid[12]
    y += 20
    box(0, y, 580, 140, f.GREEN); text(16, y + 14, "Each era lifts its own Pokémon", 20, font=draw.TITLE)
    text(16, y + 48, "In all five models, both eras raise their own top\n30 and lower the other era's. Neighboring years\nshare many Pokémon, which blurs single years.", 18)
    box(600, y, 580, 140, f.ORANGE); text(616, y + 14, "A 2026 title brings back Scarlet and Violet", 20, font=draw.TITLE)
    text(616, y + 48, f"Qwen raises the 2023, 2024 and 2025 Pokémon by\n{', '.join(draw.signed(v) for v in last[9:12])}, and those of 2026 by {draw.signed(last[12])}.\nOLMo 2 1B and 13B barely show this.", 18)
    f.finish("year-match-1")


if __name__ == "__main__":
    main()
