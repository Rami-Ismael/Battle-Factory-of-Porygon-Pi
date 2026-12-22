"""Page listing every Pokémon name OLMo 2 7B wrote as the sixth, per archetype and format, with what became of each answer.

Run from the repository root, after ~/vgc-data/archetype_flip_706/written_names/count_names.py:
python3 artifacts/archetype-flip-706/written_names.py
"""
import base64
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPRITES = HERE.parents[1] / "notes/Blog/visuals/search-loop/sprites"
DATA = Path.home() / "vgc-data/archetype_flip_706/written_names/olmo2_7b_names.json"
PLANS = {"sun": "Sun", "rain": "Rain", "trick_room": "Trick Room", "tailwind": "Tailwind", "psychic_terrain": "Psychic Terrain", "hyper_offense": "Hyper offense", "balance": "Balance", "no_archetype": "No archetype"}
FORMATS = {"series_12": "Series 12", "regulation_f": "Regulation F", "regulation_mb": "Regulation M-B"}
KINDS = ["legal", "broken", "not_allowed", "repeat", "invented"]
TOP = 10


def main(out):
    d = json.loads(DATA.read_text()); data, pictures = {}, {}
    for f in FORMATS:
        for g in PLANS:
            x = d[f].get(g)
            if not x: continue
            rows = sorted(([n, *(c.get(k, 0) for k in KINDS)] for n, c in x["names"].items() if n), key=lambda r: (-sum(r[1:]), r[0]))
            none = x["names"].get("", {})
            data.setdefault(f, {})[g] = {"teams": x["teams"], "some": x["teams_with_legal"], "answers": x["answers"], "blank": none.get("blank", 0), "text": none.get("no_set", 0), "rows": rows}
            for r in rows[:TOP]:
                path = SPRITES / f"{re.sub(r'[^a-z0-9]', '', r[0].lower())}.png"
                if path.exists(): pictures[r[0]] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    page = (HERE / "written_names.template.html").read_text()
    for key, value in {"DATA": data, "PICTURES": pictures, "PLANS": PLANS, "FORMATS": FORMATS}.items(): page = page.replace(f"/*{key}*/", json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    Path(out).write_text(page); print(out, len(page))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "written-names.html")
