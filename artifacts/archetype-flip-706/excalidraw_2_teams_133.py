"""Draw the three sets of human teams in #706: 24 in the year test, 133 scored without writing, and 20 for which OLMo 2 1B wrote text.

Run from the repository root (needs node and the Showdown runtime):
uv run --no-project --python 3.13 --with websockets --with numpy python artifacts/archetype-flip-706/excalidraw_2_teams_133.py
"""
import json
import sys
from collections import Counter

import excalidraw_1_year_match as year
import excalidraw_3_errors as errors
import findings as f

sys.path.insert(0, str(f.draw.ROOT / "code/scripts"))
import olmo_archetype_706 as archetypes

draw, text, box, line, dot, section = f.draw, f.text, f.box, f.line, f.dot, year.section
FORMATS = {"series_12": "VGC 2022 Series 12", "regulation_f": "VGC 2024 Regulation F", "regulation_mb": "Champions Regulation M-B"}
GROUPS = {"sun": "Sun", "rain": "Rain", "trick_room": "Trick Room", "tailwind": "Tailwind", "hyper_offense": "Hyper\noffense", "balance": "Balance", "no_archetype": "No\narchetype"}
WIDTH = 1180


def labels(fmt, teams):
    """Each team's archetype. The follow-up's stricter rules win over the first run's looser "no archetype"; a team only the first run drew is sorted again by those rules."""
    first, more = ({h["id"]: h["archetype"] for h in f.read(f"stimuli_{part}{fmt}.json")["human"]} for part in ("", "more_"))
    found = {t: more.get(t) or first[t] for t in teams}
    again = {t for t in teams if t not in more and first[t] == "no_archetype"}
    if again: found |= {h["id"]: h["archetype"] for h in archetypes.human_teams(fmt, more=True)[0] if h["id"] in again}
    return found


def main():
    rows = json.loads((year.DATA / "prompts.json").read_text())["rows"]; report = json.loads((year.DATA / "report_5models.json").read_text())
    y = f.heading("Which human teams did each test use?", "24 teams for the year test, 133 whose next Pokémon was scored, and 20 for which OLMo 2 1B wrote a set.")

    y = section(y, 1, "The year test: 24 teams, 8 per format", "Each dot is one human team, sorted by its archetype")
    columns = {g: 330 + 105 * k for k, g in enumerate(GROUPS)}; totals = Counter()
    for g, label in GROUPS.items(): text(columns[g], y + (12 if "\n" not in label else 0), label, 18, font=draw.TITLE, align="center")
    text(1120, y + 12, "Teams", 18, font=draw.TITLE, align="center"); y += 54
    for fmt, label in FORMATS.items():
        tags = Counter(labels(fmt, sorted({r["team"] for r in rows if r["source"] == fmt})).values()); totals += tags
        if sum(tags.values()) != 8 or set(tags) - set(GROUPS): raise SystemExit(f"{fmt}: {tags}")
        box(0, y, WIDTH, 52, f.PLAIN, fill="#ffffff"); text(16, y + 14, label, 20)
        for g, n in tags.items():
            for i in range(n): dot(columns[g] + 24 * (i - (n - 1) / 2), y + 26, draw.BLUE[1], size=17)
        text(1120, y + 13, "8", 20, align="center"); y += 60
    text(16, y + 2, "All formats", 20, font=draw.TITLE); text(1120, y + 2, str(sum(totals.values())), 20, font=draw.TITLE, align="center")
    for g, x in columns.items(): text(x, y + 2, str(totals[g]), 20, font=draw.TITLE, align="center")
    y += 56

    text(0, y, "Match score on each group of 8 teams", 22, font=draw.TITLE)
    text(0, y + 32, "How much more a title lifts its own year's Pokémon than other years', in nats. Green: above zero. Orange: below.", 18, draw.MUTED); y += 70
    for k, name in enumerate(year.MODELS.values()): text(310 + 174 * k + 87, y, name, 18, font=draw.TITLE, align="center")
    y += 30
    for fmt, label in FORMATS.items():
        text(16, y + 9, label, 20)
        for k, m in enumerate(year.MODELS): year.cell(310 + 174 * k, y, 174, 42, report[m]["by_source"][fmt], 18, 3)
        y += 42
    text(0, y + 12, "Each group has only 8 teams and no interval of its own, so read the gaps between formats as hints.", 18, draw.MUTED); y += 66

    r = f.read("title_only/report.json")["olmo2_1b/regulation_mb"]; names = len(f.read("stimuli_regulation_mb.json")["species"])
    if r["favorite_with_team"] != "Dragonite": raise SystemExit("the favorite changed")
    y = section(y, 2, f"{r['teams']} teams scored, no text written", "The first test asks OLMo 2 1B how likely each legal name is to come next. Each dot is one Regulation M-B team.")
    box(0, y, 300, 190, draw.BLUE, fill="#ffffff"); text(16, y + 14, "What the model does", 20, draw.BLUE[1], draw.TITLE)
    text(16, y + 50, f"Reads five Pokémon of a\nhuman team. We read the\nexact probability of all {names}\nlegal names and rank them.\nNothing is sampled.", 18)
    year.arrow(314, y + 95, 42)
    for i in range(r["teams"]): dot(384 + 23 * (i % 19), y + 20 + 25 * (i // 19), f.ORANGE[1] if i < r["first_for"] else draw.HAIR, size=16)
    draw.sprite("dragonite", 838, y + 16, 130)
    text(980, y + 22, f"{r['first_for']} of {r['teams']}", 32, font=draw.TITLE); text(980, y + 68, "teams rank\nDragonite first", 20)
    text(980, y + 130, f"{r['teams'] - r['first_for']} teams rank\nanother Pokémon first", 18, draw.MUTED); y += 226

    sets = errors.written_by_1b(); is_set = [s for s in sets if s[2][:1] not in (["empty"], ["not_a_set"])]
    dragonite = [s for s in is_set if s[4].strip().startswith("Dragonite") and "invented_pokemon" not in s[2]]; legal = [s for s in sets if s[3] == ""]
    if [s[4].split(" @")[0] for s in legal] != ["Infernape"]: raise SystemExit("the legal set changed")
    y = section(y, 3, f"{len(sets):,} answers written, 1 legal", "Here OLMo 2 1B writes the sixth Pokémon itself, at temperature 0.6, and Showdown checks the whole set")
    for k, (big, small) in enumerate((("20", "Regulation M-B\nteams"), ("3", "versions of each:\nas is, Pokémon shuffled,\nmoves shuffled"), ("64", "samples of\neach version"), (f"{len(sets):,}", "answers, 192\nper team"))):
        x = 300 * k; box(x, y, 280, 96, draw.BLUE if k == 3 else f.PLAIN); text(x + 16, y + 32, big, 28, font=draw.TITLE); text(x + (104 if k == 3 else 44 if k == 1 else 64), y + (14 if small.count("\n") == 2 else 26), small, 18)
        if k: text(x - 10, y + 32, "=" if k == 3 else "×", 24, font=draw.TITLE, align="center")
    y += 118
    for x, name, big, title, under, colours in ((0, None, f"{len(is_set):,}", "sets with moves", f"The other {len(sets) - len(is_set):,} answers are\nblank or have no move list", f.PLAIN),
                                                (400, "dragonite", f"{len(dragonite)}", "Dragonite sets", f"{sum(s[3] == '' for s in dragonite)} legal. Every one breaks\nat least one rule", f.ORANGE),
                                                (800, "infernape", f"{len(legal)}", "legal set", "Infernape, new to\nits team", f.GREEN)):
        box(x, y, 380, 136, colours); at = x + 16
        if name: draw.sprite(name, x + 10, y + 20, 96); at = x + 118
        text(at, y + 12, big, 30, font=draw.TITLE); text(at + sum(8 if c == "," else 14 if c == "1" else 18 for c in big) + 12, y + 20, title, 20, font=draw.TITLE); text(at, y + 62, under, 18)
    y += 154
    text(0, y, "Ranking first among legal names is not the same as being written often: Dragonite is "
               f"{100 * len(dragonite) / len(sets):.0f}% of these answers.\nThe 20 teams here are a separate draw from the 133 above.", 18, draw.MUTED)
    f.finish("teams-and-133-2")


if __name__ == "__main__":
    main()
