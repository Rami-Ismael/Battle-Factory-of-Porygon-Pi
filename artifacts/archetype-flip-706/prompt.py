"""Draw one real prompt of the archetype flip test (#706): what OLMo reads before naming the sixth Pokémon.

Run from the repository root, after `olmo_archetype_706.py build`:
uv run --no-project --python 3.13 --with websockets --with numpy python artifacts/archetype-flip-706/prompt.py
"""
import findings as f

CODE, TEAM = 3, "F121"                                               # Cascadia; a Sun team of well-known Pokémon
draw, text, box, line = f.draw, f.text, f.box, f.line


def main():
    d = f.read("stimuli_regulation_f.json")
    title, rest = next(r["prompt"] for r in d["rows"] if r["team"] == TEAM and r["edit"] == "original").split("\n", 1)
    sets = [s.split("\n") for s in rest.strip().split("\n\n")]
    real = next(h["blocks"][5] for h in d["human"] if h["id"] == TEAM).split(" @")[0]
    paper, notes = 660, 700
    y = top = f.heading("What OLMo reads before naming the sixth Pokémon", "A real prompt from the test: a human Sun team in VGC 2024 Regulation F.",
                        "It has no instructions and no example teams.")
    backdrop = len(draw.scene)

    def note(at, label, *under):
        text(notes, at, label, 22, font=draw.TITLE)
        for i, row in enumerate(under): text(notes, at + 34 + 26 * i, row, 18, draw.MUTED)

    y += 20; box(20, y, paper - 40, 54, draw.BLUE); text(36, y + 15, title, 18, font=CODE)
    note(y - 8, "Title line", "The format, and that a team has six Pokémon"); y += 70
    height = 24 * len(sets[0]) + 28
    box(20, y, paper - 40, height, draw.AMBER); draw.sprite(sets[0][0].split(" @")[0].lower(), paper - 130, y + 14, 92)
    for i, row in enumerate(sets[0]): text(36, y + 14 + 24 * i, row, 18, font=CODE)
    note(y + 24, "First Pokémon, in full", "Item, ability, level, Tera Type,", "stat training, nature and four moves"); y += height + 16
    note(y, "Four more, in the same layout", "OLMo reads every line of these too.", "They are shortened only in this drawing.")
    for s in sets[1:]:
        box(20, y, paper - 40, 66, draw.AMBER); draw.sprite(s[0].split(" @")[0].lower().replace(" ", ""), 32, y + 5, 56)
        text(102, y + 21, s[0], 18, font=CODE); text(470, y + 21, f"+ {len(s) - 1} more lines", 18, draw.MUTED); y += 78
    y += 4; box(20, y, paper - 40, 84, f.GREEN, fill="#ffffff", dashed=True); text(36, y + 28, "Sixth Pokémon: the text stops here", 20, f.GREEN[1])
    note(y, "What we measure", f"How likely OLMo thinks each of the {len(d['species'])} legal", "names is to come next. The human's real sixth,", f"{real}, is left out of the prompt.")
    y += 112
    box(0, top, paper, y - top, f.PLAIN, fill="#ffffff"); draw.scene.insert(backdrop, draw.scene.pop())
    f.finish("prompt")


if __name__ == "__main__":
    main()
