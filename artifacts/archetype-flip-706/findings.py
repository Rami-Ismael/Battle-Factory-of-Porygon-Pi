"""Draw the four findings of the archetype flip test (#706), one idea per figure, as Excalidraw scenes with light and dark PNGs.

Run from the repository root, after `olmo_archetype_706.py report` and the audits in ~/vgc-data/archetype_flip_706:
uv run --no-project --python 3.13 --with websockets --with numpy python artifacts/archetype-flip-706/findings.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import results as draw

DATA = Path.home() / "vgc-data/archetype_flip_706"
GREEN, ORANGE, PLAIN = ("#d3f9d8", "#2b8a3e"), ("#ffe8cc", "#a33b00"), ("#f1f3f5", "#ced4da")
FORMATS = {"series_12": "VGC 2022 Series 12", "regulation_f": "VGC 2024 Regulation F", "regulation_mb": "Champions Regulation M-B"}
NAMES = {"sun": "Sun", "rain": "Rain", "trick_room": "Trick Room", "tailwind": "Tailwind", "psychic_terrain": "Psychic Terrain", "hyper_offense": "Hyper offense", "balance": "Balance"}
read = lambda name: json.loads((DATA / name).read_text())
text, box, line, dot = draw.text, draw.box, draw.line, draw.dot


def finish(name):
    for path in draw.excal.render_scene(draw.scene, draw.HERE, name, images=draw.images): print(path)
    draw.scene.clear(); draw.images.clear()


def heading(title, *under):
    text(0, 0, title, 34, font=draw.TITLE)
    for i, row in enumerate(under): text(0, 50 + 28 * i, row, 20, draw.MUTED)
    return 50 + 28 * len(under) + 22


def picks():
    y = heading("Most first choices are a favorite, not a fit", "Each model's most common first choice for the sixth Pokémon, on human Regulation M-B teams.",
                "Green: its ability or Speed suits the plan. Grey: it does not.")
    top, fits = read("top_picks_regulation_mb.json"), {("rain", "Blastoise"), ("sun", "Charizard")}
    for k, plan in enumerate(("sun", "rain", "trick_room")): text(330 + 260 * k, y, f"{NAMES[plan]} teams", 22, font=draw.TITLE, align="center")
    y += 42
    for model, label in draw.MODELS.items():
        text(0, y + 34, label, 22)
        for k, plan in enumerate(("sun", "rain", "trick_room")):
            name, count, teams = top[model][plan]; good = (plan, name) in fits
            box(210 + 260 * k, y, 240, 92, GREEN if good else PLAIN)
            draw.sprite(name.lower(), 222 + 260 * k, y + 12, 68); text(300 + 260 * k, y + 18, name, 20); text(300 + 260 * k, y + 48, f"{count} of {teams} teams", 18, draw.MUTED)
        y += 106
    text(0, y + 6, "Two ties: Garchomp matches Blastoise for OLMo 2 13B on Rain, and Weavile matches Rotom for OLMo 3 7B on Trick Room.", 16, draw.MUTED)
    finish("finding-1-picks")


def matrix():
    y = heading("Only Rain lifts its Pokémon for every model in both newer formats", "Do the odds of Pokémon that suit the archetype rise on its teams?",
                "+0.69 means they double, compared with teams of the other archetypes.")
    reports = {(f, m): read(f"results_all/{f}_{m}.json") for f in FORMATS for m in draw.MODELS}
    cell, left, gap = 62, 170, 22
    at = lambda f, m: left + list(FORMATS).index(f) * (5 * cell + gap) + list(draw.MODELS).index(m) * cell
    for f, label in FORMATS.items():
        text(at(f, "olmo2_1b") + 2.5 * cell, y, label, 20, font=draw.TITLE, align="center")
        text(at(f, "olmo2_1b") + 2 * cell, y + 30, "OLMo 2", 18, draw.MUTED, align="center"); text(at(f, "olmo3_7b") + cell / 2, y + 30, "OLMo 3", 18, draw.MUTED, align="center")
        for m, label in draw.MODELS.items(): text(at(f, m) + cell / 2, y + 54, label.split()[-1], 18, align="center")
    y += 86
    for k, (g, label) in enumerate(NAMES.items()):
        if k in (3, 5): y += 14
        text(0, y + 13, label, 20)
        for (f, m), r in reports.items():
            part = r["styles"] if g in ("hyper_offense", "balance") else r
            if g not in part["partner_lift"]: box(at(f, m), y, cell - 4, 48, PLAIN, "none", 16, fill="#ffffff", dashed=True); continue
            v = part["partner_lift"][g]; low, high = v["interval"]
            box(at(f, m), y, cell - 4, 48, GREEN if low > 0 else ORANGE if high < 0 else PLAIN, draw.signed(v["lift"], 1 if abs(v["lift"]) >= 10 else 2).replace("0.", ".") or "0", 18)
        y += 54
    y += 12
    for x, colours, label in ((0, GREEN, "Rises: 95% interval above zero"), (340, PLAIN, "Unclear: the interval includes zero"), (720, ORANGE, "Falls: below zero")): box(x, y, 30, 26, colours); text(x + 42, y + 1, label, 18)
    text(0, y + 42, "Series 12 is the only format inside OLMo 2's training text. Its Trick Room, Tailwind, Psychic Terrain, hyper offense and", 18, draw.MUTED)
    text(0, y + 66, "balance groups have 5 to 8 teams. Sun in Regulation F is mostly about names: see the next figure.", 18, draw.MUTED)
    finish("finding-2-matrix")


def rows(y, groups, left, width, low, high, ticks, show, guide):
    """Dots with intervals, one block of models per group."""
    at = lambda v: left + (v - low) / (high - low) * width
    start = y
    for label, note, colours, values in groups:
        box(0, y, left + width + 30, 34 * len(values) + 20, colours, fill="#ffffff")
        text(16, y + 14, label, 20, colours[1], draw.TITLE)
        for i, row in enumerate(note): text(16, y + 46 + 26 * i, row, 18, draw.MUTED)
        for i, (model, v) in enumerate(values):
            middle = y + 27 + 34 * i
            text(left - 130, middle - 12, model, 18); line(at(v[1]), middle, at(v[2]) - at(v[1]), 0, colours[1], 4); dot(at(v[0]), middle, colours[1])
        y += 34 * len(values) + 32
    line(at(guide), start - 6, 0, y - start, draw.INK, 2, dashed=True)
    for t in ticks: text(at(t), y, show(t), 18, align="center")
    return y + 30, at


def names():
    y = heading("The big Sun result is mostly about names", "On Regulation F Sun teams, Pokémon from the same two new families rise together,",
                "even the family that gets nothing from sun.")
    a = read("audit_names.json"); take = lambda g: [(label, (a[f"regulation_f/{m}"][g]["lift"], *a[f"regulation_f/{m}"][g]["interval"])) for m, label in draw.MODELS.items()]
    y, _ = rows(y, [("Ancient Pokémon", ["Flutter Mane, Sandy Shocks", "Sun helps them, and all 15", "Sun teams show one already"], draw.AMBER, take("Protosynthesis")),
                    ("Iron Pokémon", ["Iron Hands, Iron Valiant", "Sun does nothing for them"], ("#f3f0ff", "#5f3dc4"), take("Quark Drive")),
                    ("Classic Sun Pokémon", ["Venusaur, Charizard", "Sun helps them"], draw.BLUE, take("Chlorophyll or Solar Power"))],
                420, 520, -1, 5.2, range(6), lambda t: "0" if t == 0 else f"+{t}", 0)
    text(420, y, "Change in log odds on Sun teams, against Rain and Trick Room teams", 18, draw.MUTED)
    text(0, y + 34, "Dot: estimate. Bar: 95% interval. Dashed line: no change. Checked after seeing the result, so exploratory.", 18, draw.MUTED)
    finish("finding-3-names")


def cutoff():
    y = heading("The model trained on newer text ranks the human's pick higher", "Where does each 7B model rank the sixth Pokémon the human really used?")
    a = read("audit_human_rank.json"); colours = {"olmo2_7b": draw.AMBER, "olmo3_7b": draw.BLUE}
    left, width = 420, 520; at = lambda v: left + v / 100 * width; start = y
    notes = {"series_12": "Both models trained on text from its time", "regulation_f": "Only OLMo 3 trained on text from its time", "regulation_mb": "Newer than both models"}
    for f, label in FORMATS.items():
        box(0, y, left + width + 30, 92, GREEN if f == "regulation_f" else PLAIN, fill="#ffffff")
        text(16, y + 14, label, 20, font=draw.TITLE); text(16, y + 46, notes[f], 18 if len(notes[f]) < 34 else 16, draw.MUTED)
        for i, m in enumerate(colours):
            v = a[f"{f}/{m}"]; middle = y + 30 + 34 * i
            text(left - 80, middle - 12, draw.MODELS[m].rsplit(" ", 1)[0], 18, colours[m][1]); line(at(v["interval"][0]), middle, at(v["interval"][1]) - at(v["interval"][0]), 0, colours[m][1], 4); dot(at(v["median"]), middle, colours[m][1])
        y += 104
    line(at(50), start - 6, 0, y - start, draw.INK, 2, dashed=True)
    for t, label in ((0, "First choice"), (50, "Middle: chance"), (100, "Last")): text(at(t), y, label, 18, align="center")
    d = {f: a[f"{f}/olmo3_7b minus olmo2_7b"] for f in FORMATS}
    text(0, y + 42, "Dot: median over teams. Bar: 95% interval. On the same teams OLMo 3 ranks the pick higher by", 18, draw.MUTED)
    text(0, y + 66, ", ".join(f"{-v['mean']:.1f} points [{-v['interval'][1]:.1f}, {-v['interval'][0]:.1f}] in {n}" for v, n in zip(d.values(), ("Series 12", "Regulation F", "Regulation M-B"), strict=True)) + " (exploratory).", 18, draw.MUTED)
    finish("finding-4-cutoff")


if __name__ == "__main__":
    picks(); matrix(); names(); cutoff()
