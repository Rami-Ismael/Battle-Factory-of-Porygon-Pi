"""Draw one species question under the two methods #683 compares, with every Reg M-B species as its PokeAPI sprite.
Top band: the group tournament deals the 347 into three random groups (a fixed-seed split). Bottom band: type, then species.
Which species wins a group is illustrative (the best-known species in that group), not a model's answer."""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))
from excalidraw_table import render_scene, texts_of

NAME = "species-question-sprite-board"
STORES = [ROOT / "notes" / "Blog" / "visuals" / "search-loop" / "sprites", HERE / "extra-sprites"]
INK, GREY, RED, ORANGE, BLUE, HALO = "#1e1e1e", "#868e96", "#e03131", "#e8590c", "#1971c2", "#ffd43b"
POSTER, CLEAN, HAND = 7, 6, 5
FAMOUS = ["incineroar", "garchomp", "dragapult", "kingambit", "gyarados", "charizard", "sneasler", "tyranitar", "metagross", "whimsicott",
          "dragonite", "gengar", "lucario", "gardevoir", "volcarona", "hydreigon"]
TYPES = [("Normal", "#a8a77a"), ("Fire", "#ee8130"), ("Flying", "#a98ff3"), ("Grass", "#7ac74c"), ("Electric", "#f7d02c"), ("Ice", "#96d9d6"),
         ("Fighting", "#c22e28"), ("Poison", "#a33ea1"), ("Ground", "#e2bf65"), ("Water", "#6390f0"), ("Psychic", "#f95587"), ("Bug", "#a6b91a"),
         ("Rock", "#b6a136"), ("Ghost", "#735797"), ("Dragon", "#6f35fc"), ("Dark", "#705746"), ("Steel", "#b7b7ce"), ("Fairy", "#d685ad")]
WHITE_TEXT = {"Fighting", "Poison", "Ghost", "Dragon", "Dark", "Water", "Psychic"}


def load():
    data = ROOT / "code" / "data"
    species = json.loads((data / "regmb-vocabulary.json").read_text())["values"]["species"]
    dex = json.loads((data / "regmb-dex.json").read_text())["species"]
    return species, dex


def sprite_path(showdown_id):
    return next((store / f"{showdown_id}.png" for store in STORES if (store / f"{showdown_id}.png").exists()), None)


def text(id, x, y, words, size=20, family=CLEAN, colour=INK, **extra):
    return dict(type="text", id=id, x=x, y=y, text=words, fontSize=size, fontFamily=family, strokeColor=colour, **extra)


def rect(id, x, y, w, h, fill, stroke=INK, width=2, dashed=False, angle=0, label=None, roughness=1):
    shape = dict(type="rectangle", id=id, x=x, y=y, width=w, height=h, backgroundColor=fill, fillStyle="solid", strokeColor=stroke, strokeWidth=width,
                 roughness=roughness, roundness={"type": 3}, angle=angle, strokeStyle="dashed" if dashed else "solid")
    if label: shape["label"] = label
    return shape


def arrow(id, x, y, points, colour=INK, dashed=False, width=2):
    return dict(type="arrow", id=id, x=x, y=y, points=points, strokeColor=colour, strokeWidth=width, roughness=1, strokeStyle="dashed" if dashed else "solid")


class Board:
    def __init__(self):
        self.elements, self.images = [], {}

    def add(self, *elements):
        self.elements += elements

    def sprite(self, id, showdown_id, x, y, size, halo=False):
        if halo:
            self.add(dict(type="ellipse", id=f"{id}-halo", x=x - size * 0.12, y=y - size * 0.12, width=size * 1.24, height=size * 1.24,
                          backgroundColor=HALO, fillStyle="solid", strokeColor=INK, strokeWidth=2, roughness=1))
        path = sprite_path(showdown_id)
        if path is None:
            self.add(dict(type="ellipse", id=id, x=x + size * 0.25, y=y + size * 0.25, width=size * 0.5, height=size * 0.5,
                          backgroundColor="#dee2e6", fillStyle="solid", strokeColor=GREY, strokeWidth=1, roughness=0))
            return
        self.images[showdown_id] = path
        self.add(dict(type="image", id=id, fileId=showdown_id, x=x, y=y, width=size, height=size, status="saved"))


def tournament(board, species, dex, top):
    order = species[:]
    random.Random(683).shuffle(order)
    groups = [order[:116], order[116:232], order[232:]]
    winners = [next(s for s in FAMOUS if s in group) for group in groups]
    board.add(text("t-head", 0, top, "Group tournament", 44, POSTER, ORANGE),
              text("t-sub", 380, top + 14, "today's Jev baseline: 3 random groups, one pick each, then a final", 22, HAND, GREY))
    cell, cols, gx = 28, 11, [0, 336, 672]
    for g, group in enumerate(groups):
        x0, y0 = gx[g], top + 70
        board.add(rect(f"group-{g}", x0 - 8, y0 - 8, cols * cell + 16, 11 * cell + 52, "#fff4e6", ORANGE),
                  text(f"group-{g}-label", x0, y0 + 11 * cell + 8, f"Question {g + 1}: pick 1 of {len(group)}", 20, HAND, ORANGE))
        for i, s in enumerate(group):
            board.sprite(f"t-{s}", s, x0 + (i % cols) * cell, y0 + (i // cols) * cell, cell, halo=s == winners[g])
    fx, fy = 1022, top + 70
    board.add(rect("final-box", fx - 10, fy - 8, 290, 182, "#fff9db", INK),
              text("final-label", fx, fy, "Question 4: the final", 22, HAND, INK))
    for k, s in enumerate(winners):
        board.sprite(f"f-{s}", s, fx + k * 92, fy + 34, 84)
        board.add(text(f"f-{s}-name", fx + k * 92 + 2, fy + 124, dex[s]["name"], 18, CLEAN, INK))
    champion = winners[0]
    board.add(arrow("to-champ", fx + 140, fy + 176, [[0, 0], [0, 30]], INK, width=3))
    board.sprite("champ", champion, fx + 70, fy + 210, 120, halo=True)
    board.add(text("champ-name", fx + 82, fy + 340, dex[champion]["name"], 28, POSTER, ORANGE))
    board.add(text("reshuffle", 0, top + 70 + 11 * cell + 52, "Shuffle again and two of these winners can land in one group: one is out before the final.", 22, HAND, RED))
    return winners


def type_first(board, species, dex, top):
    board.add(text("y-head", 0, top, "Type, then species", 44, POSTER, BLUE),
              text("y-sub", 410, top + 14, "the alternative: no random split", 22, HAND, GREY),
              text("q1", 0, top + 66, "Question 1: pick 1 of 18 types", 22, HAND, INK))
    counts = {name: sum(name in dex[s]["types"] for s in species) for name, _ in TYPES}
    tile_w, tile_h, gap = 140, 44, 6
    where = {}
    for i, (name, colour) in enumerate(TYPES):
        x, y = (i % 9) * (tile_w + gap), top + 100 + (i // 9) * (tile_h + gap)
        where[name] = (x, y)
        chosen = name == "Water"
        board.add(rect(f"type-{name}", x, y, tile_w, tile_h, colour, INK if chosen else colour, width=5 if chosen else 1,
                       label=dict(text=f"{name}  {counts[name]}", fontSize=20, fontFamily=CLEAN, strokeColor="#ffffff" if name in WHITE_TEXT else INK)))
    water = [s for s in species if "Water" in dex[s]["types"]]
    sy, size, per_row = top + 250, 52, 20
    wx, wy = where["Water"]
    board.add(arrow("q2-arrow", wx + tile_w / 2, wy + tile_h + 2, [[0, 0], [0, sy - wy - tile_h - 12]], INK, width=3),
              text("q2", wx + tile_w / 2 + 16, wy + tile_h + 8, f"Question 2: pick 1 of the {len(water)} Water species", 22, HAND, INK),
              rect("water-strip", -8, sy - 8, per_row * size + 16, 2 * size + 16, "#e7f5ff", BLUE))
    for i, s in enumerate(water):
        board.sprite(f"w-{s}", s, (i % per_row) * size, sy + (i // per_row) * size, size, halo=s == "pelipper")
    board.add(text("dual-note", 0, sy + 2 * size + 20, "Pelipper is Water and Flying, so it sits in both lists. So do 233 more of the 347.", 22, HAND, RED),
              text("dual-ask", 0, sy + 2 * size + 52, "Give each a primary type, or ask both lists and add the two probabilities?", 22, HAND, RED))
    board.add(arrow("to-pelipper", per_row * size + 18, sy + size, [[0, 0], [60, 0]], INK, width=3))
    board.sprite("pick", "pelipper", 1130, sy - 30, 120, halo=True)
    board.add(text("pick-name", 1140, sy + 100, "Pelipper", 28, POSTER, BLUE),
              rect("tag-water", 1110, sy + 142, 80, 30, "#6390f0", "#6390f0", label=dict(text="Water", fontSize=18, fontFamily=CLEAN, strokeColor="#ffffff")),
              rect("tag-flying", 1196, sy + 142, 80, 30, "#a98ff3", "#a98ff3", label=dict(text="Flying", fontSize=18, fontFamily=CLEAN, strokeColor=INK)))
    return water


def verdicts(board, top):
    rows = [("4 questions", "Questions per species blank", "2, or 3 for a dual type", GREY, GREY),
            ("Yes", "Can a new random split change the pick?", "No", RED, "#2f9e44"),
            ("No, finalists only", "A probability for each of the 347?", "Yes, with Jev or a local model", RED, "#2f9e44"),
            ("Out of 3 finalists", "Top-pick confidence is measured", "Type x species", RED, GREY)]
    board.add(dict(type="line", id="rule", x=0, y=top - 24, points=[[0, 0], [1300, 0]], strokeColor=INK, strokeWidth=2, roughness=2))
    board.add(text("v-h-l", 0, top - 6, "Group tournament", 20, HAND, ORANGE), text("v-h-r", 900, top - 6, "Type, then species", 20, HAND, BLUE))
    top += 26
    for r, (left, measure, right, lc, rc) in enumerate(rows):
        y = top + r * 58
        board.add(text(f"v-l-{r}", 0, y, left, 26, POSTER, lc), text(f"v-m-{r}", 420, y + 4, measure, 22, CLEAN, INK),
                  text(f"v-r-{r}", 900, y, right, 26, POSTER, rc))


def scene():
    species, dex = load()
    board = Board()
    board.add(text("title", 0, 0, "347 Pokémon, one species blank", 56, POSTER, INK),
              text("subtitle", 0, 70, "Jev answers at most 255 options per question, and about 116 species once each one's facts are attached.", 22, CLEAN, GREY))
    tournament(board, species, dex, 140)
    type_first(board, species, dex, 640)
    verdicts(board, 1140)
    board.add(text("foot", 0, 1400, "Group winners are illustrative, not a model's answers. Sprites: PokeAPI. 13 cosmetic forms without a PokeAPI sprite are grey dots.", 18, HAND, GREY))
    return board


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    board = scene()
    render_scene(board.elements, folder, NAME, images=board.images)
    shown = " ".join(texts_of(folder / f"{NAME}.excalidraw"))
    assert "Pelipper" in shown and "Group tournament" in shown
    print("wrote", folder, "with", len(board.images), "sprites")
