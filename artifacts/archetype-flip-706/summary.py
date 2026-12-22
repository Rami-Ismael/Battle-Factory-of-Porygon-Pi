"""Draw everything #706 has found so far, and what runs next, on one page.

Run from the repository root:
uv run --no-project --python 3.13 --with websockets --with numpy python artifacts/archetype-flip-706/summary.py
"""
import json
import sqlite3
from pathlib import Path

import findings as f

draw, text, box = f.draw, f.text, f.box
WIDTH, YEARS = 1180, (("VGC 2017", "named most"), ("VGC 2020", "Series 6"), ("VGC 2022", "Series 12"), ("VGC 2024", "Regulation F"), ("VGC 2026", "Regulation M-B"))
COUNTS = Path.home() / "vgc-data/regulation_preference_706/counts.sqlite"


def section(y, number, title, under):
    draw.dot(18, y + 20, f.draw.BLUE[1], size=38); text(18, y + 7, str(number), 22, "#ffffff", draw.TITLE, "center")
    text(50, y + 4, title, 26, font=draw.TITLE); text(50, y + 40, under, 18, draw.MUTED)
    return y + 78


def main():
    y = f.heading("What we know about OLMo's sixth Pokémon", "The test: show a base model five Pokémon from a human team, then read which Pokémon it thinks comes next.")

    y = section(y, 1, "One favorite leads on 32% to 92% of teams", "Each model's most common first choice on 133 human teams in Champions Regulation M-B")
    top = json.loads((f.DATA / "title_only/report.json").read_text())
    for k, (m, label) in enumerate(draw.MODELS.items()):
        r, x = top[f"{m}/regulation_mb"], 238 * k; name = r["favorite_with_team"]
        box(x, y, 226, 150, f.PLAIN); text(x + 113, y + 10, label, 20, font=draw.TITLE, align="center"); draw.sprite(name.lower(), x + 12, y + 50, 84)
        text(x + 104, y + 56, name, 20); text(x + 104, y + 84, f"first on\n{r['first_for']} of {r['teams']}", 18, draw.MUTED)
    y += 184

    y = section(y, 2, "The team does move the odds", "But the first choice rarely fits the team's plan")
    for x, colours, big, rows in ((0, f.GREEN, "12 of 15", "model and format pairs\nclearly raise Pokémon\nthat fit the plan"), (400, f.ORANGE, "0 of 15", "pairs raise the Pokémon\nthe human really used"), (800, f.PLAIN, "0 of 15", "pairs keep the favorite\nwhen the model sees\nonly the title")):
        box(x, y, 380, 112, colours); text(x + 16, y + 34, big, 28, font=draw.TITLE); text(x + 150, y + (22 if rows.count("\n") == 2 else 33), rows, 18)
    y += 146

    y = section(y, 3, "A legal Pokémon set is rare", "Legal sets out of every 1,000 that OLMo 2 7B writes")
    for k, (label, n, worst) in enumerate((("Series 12", 31, "a move it can't learn"), ("Regulation F", 3, "a move it can't learn"), ("Regulation M-B", 4, "too much stat training"))):
        x = 400 * k; box(x, y, 380, 128, f.PLAIN, fill="#ffffff"); text(x + 16, y + 12, f"{label}: {n}", 20, font=draw.TITLE)
        for i in range(n): draw.dot(x + 26 + 21.5 * (i % 16), y + 56 + 20 * (i // 16), f.GREEN[1], size=13)
        text(x + 16, y + 92, f"Top mistake: {worst}", 18, draw.MUTED)
    y += 162

    y = section(y, 4, "Older than the cutoff does not mean the model has seen it", "How many times the training text says each year")
    db = sqlite3.connect(COUNTS)
    count = lambda index, term: db.execute("select sum(json_extract(response_json,'$.count')) from query_cache where index_id=? and query_kind='count' and trim(query_text)=?", (index, term)).fetchone()[0]
    for x, index, label, colours in ((250, "olmo-2-0325-32b", "OLMo 2", draw.BLUE), (720, "olmo-3-0625-32b-instruct", "OLMo 3", draw.VIOLET)):
        text(x, y, label, 22, font=draw.TITLE)
        for k, (year, _) in enumerate(YEARS):
            n, at = int(count(index, year)), y + 36 + 46 * k; wide = 320 * n / 2400
            if n: box(x, at, max(4, wide), 32, colours)
            text(x + (max(4, wide) + 12 if n else 0), at + 4, f"{n:,}" if n else "never", 20, draw.INK if n >= 100 else draw.RED)
    for k, (year, note) in enumerate(YEARS): text(0, y + 34 + 46 * k, year, 20, font=draw.TITLE); text(100, y + 38 + 46 * k, note, 16, draw.MUTED)
    y += 300

    y = section(y, 5, "Next: does naming a year change the pick?", "Same five Pokémon, only the title changes. Do the odds move to what players used that year?")
    for k, title in enumerate(("VGC 2014", "VGC 2017", "VGC 2020", "VGC 2026")): box(150 * k, y, 138, 48, draw.AMBER, title, 18)
    text(618, y + 11, "13 years, 24 human teams", 20)
    y += 66
    for k, label in enumerate((*draw.MODELS.values(), "OLMo 3 32B", "Qwen3.5 9B")): box(169 * k, y, 157, 48, f.GREEN if k > 4 else f.PLAIN, label, 18)
    text(845, y + 56, "New in this test", 18, f.GREEN[1]); y += 92
    box(0, y, WIDTH, 60, f.ORANGE, "Paused: waiting for the final vLLM code. No year scores from the full run yet.", 20)
    f.finish("summary")


if __name__ == "__main__":
    main()
