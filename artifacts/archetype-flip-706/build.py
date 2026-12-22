"""Draw the archetype flip plan (#706) as an Excalidraw scene with light and dark PNGs.

Run from the repository root: uv run --no-project --with websockets python artifacts/archetype-flip-706/build.py
Shifts come from the placebo reports in ~/vgc-data/role_edit_708/*_report.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code/src"))
import excalidraw_table as excal  # noqa: E402

REPORTS = Path.home() / "vgc-data/role_edit_708"
SPRITES = ROOT / "notes/Blog/visuals/search-loop/sprites"
BODY, TITLE = 6, 7                                                   # Nunito and Lilita One
INK, MUTED, BORDER = "#1e1e1e", "#495057", "#6c757d"
BLUE, AMBER, TEAL, VIOLET, GREY = ("#e7f5ff", "#1864ab"), ("#fff4e6", "#8a4b00"), ("#e6fcf5", "#066649"), ("#f3f0ff", "#5f3dc4"), ("#f1f3f5", "#495057")
FORMATS = (("series_12", "VGC 2022 Series 12", "February to August 2022", 390, BLUE), ("regulation_f", "VGC 2024 Regulation F", "January to April 2024", 710, AMBER),
           ("regulation_mb", "Champions Regulation M-B", "2026", 1000, AMBER))
WIDE = 280
scene, images = [], {}


def text(x, y, value, size=20, colour=INK, font=BODY): scene.append(dict(type="text", x=x, y=y, text=value, fontSize=size, fontFamily=font, strokeColor=colour))


def box(x, y, width, height, colours, label=None, size=20, dashed=False, font=BODY, fill=None):
    shape = dict(type="rectangle", x=x, y=y, width=width, height=height, strokeColor=colours[1], backgroundColor=fill or colours[0], fillStyle="solid", strokeWidth=2,
                 roughness=1, roundness=dict(type=3), strokeStyle="dashed" if dashed else "solid")
    if label: shape["label"] = dict(text=label, fontSize=size, fontFamily=font, strokeColor=INK, textAlign="center", verticalAlign="middle")
    scene.append(shape)


def sprite(name, x, y, size=64):
    images[name] = SPRITES / f"{name}.png"
    scene.append(dict(type="image", fileId=name, x=x, y=y, width=size, height=size))


def shift(fmt, model, edit): return json.loads((REPORTS / f"{fmt}_{model}_report.json").read_text())["summary"][f"human/{edit}"]["jsd_mean"]


text(0, 0, "Does OLMo's sixth Pokémon follow the team?", 40, font=TITLE)
text(0, 56, "And does that hold for formats played after its training text ends?", 24, MUTED)

# side headers, with the cutoff between them
box(390, 118, WIDE, 52, BLUE, "BEFORE the cutoff", 24, font=TITLE)
box(710, 118, 570, 52, AMBER, "AFTER the cutoff", 24, font=TITLE)
text(0, 190, "What we change", 24, font=TITLE)
text(0, 222, "Bar: how far the odds move\n(OLMo 2 7B, in bits, 0 = no change)", 18, MUTED)
for _, name, when, x, colours in FORMATS: box(x, 186, WIDE, 78, colours, f"{name}\n{when}", 20)

rows = (("move_order", "Reorder the moves", "Placebo: same battle"), ("pokemon_order", "Reorder the five Pokémon", "Placebo: same battle"), ("another_team", "Show a different human team", "Any archetype"))
y = 284
for edit, name, note in rows:
    box(0, y, 370, 92, GREY)
    text(16, y + 16, name, 22); text(16, y + 50, note, 18, MUTED)
    for fmt, _, _, x, colours in FORMATS:
        value = shift(fmt, "olmo2_7b", edit)
        box(x, y, WIDE, 92, colours, fill="#ffffff")
        text(x + 16, y + 10, f"{value:.3f}", 26, colours[1])
        scene.append(dict(type="rectangle", x=x + 16, y=y + 54, width=max(4, value / 0.15 * (WIDE - 32)), height=22, strokeColor=colours[1], backgroundColor=colours[1], fillStyle="solid", strokeWidth=1, roughness=0))
    y += 104
box(0, y, 370, 148, VIOLET)
text(16, y + 12, "Switch the archetype", 24, VIOLET[1], TITLE)
for i, (name, label) in enumerate((("charizard", "Sun"), ("pelipper", "Rain"), ("farigiraf", "Trick Room"))):
    sprite(name, 16 + i * 112, y + 44, 72); text(34 + i * 112 - (18 if i == 2 else 0), y + 116, label, 18)
for _, _, _, x, _ in FORMATS: box(x, y, WIDE, 148, VIOLET, "?\nThis test measures it", 24, dashed=True)
bottom = y + 148
scene.append(dict(type="line", x=690, y=112, points=[[0, 0], [0, bottom - 112 + 6]], width=0, height=bottom - 106, strokeColor="#c92a2a", strokeWidth=4, strokeStyle="dashed", roughness=0))
text(520, 88, "OLMo 2's web text ends around December 2022", 18, "#c92a2a")

y = bottom + 20
new = {m: [shift(f[0], m, "another_team") for f in FORMATS] for m in ("olmo2_1b", "olmo2_7b")}
assert new["olmo2_7b"][0] > max(new["olmo2_7b"][1:]) and new["olmo2_1b"][0] < min(new["olmo2_1b"][1:])
box(0, y, 1280, 84, TEAL, "So far there is no clear gap. With a different team, OLMo 2 7B moves slightly more before the cutoff,\nand OLMo 2 1B slightly more after it. Both come from 20 human teams per format.", 20)

y += 116
text(0, y, "What the archetype row could tell us", 28, font=TITLE)
text(0, y + 38, "It counts as a switch only if it beats both placebos and the gap between two teams of the same archetype.", 20, MUTED)
y += 80
cards = (("Moves on both sides", "OLMo follows the team,\neven in formats it\ncould not have read about.", TEAL), ("Moves only before", "It probably leans on\nteams and pairings it\nread during training.", BLUE),
         ("Moves only after", "Not expected. Check the\nteams and the rules\nbefore believing it.", AMBER), ("Moves on neither side", "It plays favorites:\nthe same few Pokémon\nfor every team.", GREY))
for i, (name, body, colours) in enumerate(cards):
    x = i * 324
    box(x, y, 308, 156, colours); text(x + 16, y + 14, name, 22, colours[1], TITLE); text(x + 16, y + 52, body, 20)
y += 172
text(0, y, "The formats also differ in rules and legal Pokémon, so a gap is a clue, not proof that training text caused it.\nOLMo 3 7B read newer text. For that model, Regulation F moves to the before side.", 20, MUTED)

y += 84
text(0, y, "How we run it", 28, font=TITLE)
y += 46
steps = (("1. Pick teams", "20 human teams each\nfor Sun, Rain and\nTrick Room, in all\nthree formats"), ("2. Hide the sixth", "OLMo sees five\nPokémon and no\nexample teams"), ("3. Read the odds", "Every legal sixth\nPokémon, for five\nbase models"),
         ("4. Compare", "Archetype switch\nagainst both placebos,\n8 shuffles each"), ("5. Battle", "Foul Play tests the\ntop picks in\nRegulation F and M-B"))
for i, (name, body) in enumerate(steps):
    x = i * 262
    box(x, y, 232, 160, GREY, fill="#ffffff"); text(x + 14, y + 12, name, 22, font=TITLE); text(x + 14, y + 48, body, 19)
    if i: scene.append(dict(type="arrow", x=x - 28, y=y + 80, points=[[0, 0], [24, 0]], width=24, height=0, strokeColor=BORDER, strokeWidth=2, roughness=0))

for path in excal.render_scene(scene, HERE, "archetype-flip-706", images=images): print(path)
