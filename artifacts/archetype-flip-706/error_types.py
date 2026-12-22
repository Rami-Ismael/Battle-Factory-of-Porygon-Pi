"""Chart which part of OLMo 2 7B's sixth Pokémon breaks the rules, from ~/vgc-data/archetype_flip_706/error_types/parts.json.

Run from the repository root: python3 artifacts/archetype-flip-706/error_types.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code/src"))
from echarts_chart import write_chart

PARTS = Path.home() / "vgc-data/archetype_flip_706/error_types/parts.json"
FORMATS = ["Series 12", "Regulation F", "Regulation M-B"]
FIRST = [("No complete set written", ("wrong", "No complete set")), ("Pokémon is invented or misspelled", ("types", "invented_pokemon")),
         ("Pokémon is real but not allowed", ("types", "pokemon_not_allowed")), ("Pokémon is already on the team", ("types", "repeats_pokemon"))]
THEN = [("Move it can't learn", "cannot_learn"), ("Move is invented", "invented_move"), ("Move is repeated, or more than four", "repeated_or_too_many_moves"),
        ("Ability it can't have", "wrong_ability"), ("Ability is invented", "invented_ability"),
        ("Item is already on the team", "repeats_item"), ("Item is invented", "invented_item"), ("Item is real but not allowed", "item_not_allowed"),
        ("Too much stat training", "too_many_points"), ("Nature is invented", "invented_nature")]


def main():
    d = json.loads(PARTS.read_text()); row, top, gap = 34, 62, 78
    second = top + row * len(FIRST) + gap
    blocks = [(top, [(label, [d[f][a][b] for f in FORMATS]) for label, (a, b) in FIRST]), (second, [(label, [d[f]["types_on_allowed"][t] for f in FORMATS]) for label, t in THEN])]
    option = {"tooltip": {"formatter": "js:p => p.data.tip"}, "visualMap": {"show": False, "min": 0, "max": 80, "inRange": {"color": ["#eef3f8", "#1864ab"]}},
              "title": [{"text": "All answers", "left": 0, "top": 0, "textStyle": {"fontSize": 15, "color": "#0b0b0b"}}, {"text": "Answers that name an allowed Pokémon", "left": 0, "top": second - 60, "textStyle": {"fontSize": 15, "color": "#0b0b0b"}}],
              "grid": [], "xAxis": [], "yAxis": [], "series": []}
    for k, (y, rows) in enumerate(blocks):
        option["grid"].append({"left": 250, "right": 8, "top": y, "height": row * len(rows)})
        option["xAxis"].append({"type": "category", "gridIndex": k, "position": "top", "data": FORMATS, "axisLine": {"show": False}, "axisTick": {"show": False}, "axisLabel": {"color": "#52514e", "fontSize": 13}})
        option["yAxis"].append({"type": "category", "gridIndex": k, "inverse": True, "data": [r[0] for r in rows], "axisLine": {"show": False}, "axisTick": {"show": False}, "axisLabel": {"color": "#0b0b0b", "fontSize": 13}})
        data = []
        for i, (label, cells) in enumerate(rows):
            for j, (share, low, high, n) in enumerate(cells):
                shown = f"{share:.0f}%" if share >= 1 else f"{share:.1f}%"
                data.append({"value": [j, i, share], "tip": f"{label}, {FORMATS[j]}: {share:.1f}%<br>95% interval {low:.1f} to {high:.1f}, {n:,} answers",
                             "label": {"show": True, "formatter": shown, "fontSize": 14, "color": "#fefefe" if share > 52 else "#1a1a19"}})
        option["series"].append({"type": "heatmap", "xAxisIndex": k, "yAxisIndex": k, "data": data, "itemStyle": {"borderColor": "#ffffff", "borderWidth": 3}})
    n = [d[f] for f in FORMATS]
    print(write_chart(option, HERE / "error-types.html", "When OLMo names an allowed Pokémon, its moves are the most common mistake in two of three formats",
                      "Share of answers with each mistake. OLMo 2 7B, temperature 1.0, 20 human teams per format, no example teams.",
                      "One answer can have several mistakes, so columns don't add to 100%. Top block: " + ", ".join(f"{x['answers']:,}" for x in n) + " answers. Bottom block: " + ", ".join(f"{x['types_on_allowed']['cannot_learn'][3]:,}" for x in n)
                      + ". Moves and abilities can only be checked against an allowed Pokémon. Too much stat training means over the total limit (510 points, or 66 in Regulation M-B) or over the limit for one stat.", height=second + row * len(THEN) + 10))


if __name__ == "__main__":
    main()
