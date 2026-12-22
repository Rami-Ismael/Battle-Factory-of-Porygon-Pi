"""Chart how often OLMo 2's training text names each legal Regulation M-B Pokémon against how likely OLMo 2 1B is to pick it (#706).

Run from the repository root: uv run --no-project --python 3.13 --with numpy python artifacts/archetype-flip-706/seen_vs_picked.py
"""
import json
import sqlite3
from pathlib import Path

import numpy as np

DATA, HERE = Path.home() / "vgc-data", Path(__file__).resolve().parent
D, MODEL = DATA / "archetype_flip_706", "olmo2_1b"
COUNTS = sqlite3.connect(DATA / "regulation_preference_706/counts.sqlite")
SHOWN = {"Dragonite": "right", "Pikachu": "bottom", "Charizard": "right", "Garchomp": "bottom", "Absol": "bottom", "Ditto": "bottom", "Incineroar": "right", "Kingambit": "right", "Greninja": "bottom"}


def mentions(name):
    row = COUNTS.execute("select json_extract(response_json,'$.count') from query_cache where index_id='olmo-2-0325-32b' and query_kind='count' and query_text=?", (name,)).fetchone()
    return row[0] if row else None


def main():
    shares = []
    for more, folder in (("", "scores"), ("more_", "scores_more")):
        d = json.loads((D / f"stimuli_{more}regulation_mb.json").read_text()); base = dict(d["species"]); mons = sorted(set(base.values()))
        forms = np.array([[b == m for _, b in d["species"]] for m in mons], float); p = np.exp(np.load(D / folder / MODEL / f"regulation_mb_{MODEL}.npz")["logp"].astype(float)) @ forms.T
        teams = {}
        for i, r in enumerate(d["rows"]):
            if r["edit"] in ("original", "pokemon_order") and (more or r["group"] != "no_archetype"): teams.setdefault((r["group"], r["team"]), []).append(i)
        for rows in teams.values():
            shown = next(d["rows"][i]["species"] for i in rows if d["rows"][i]["edit"] == "original")
            q = p[rows].mean(0); q[[m in {base.get(s, s) for s in shown} for m in mons]] = np.nan; shares.append(q / np.nansum(q))
    share, seen = np.nanmean(shares, 0), [mentions(m) for m in mons]
    points = [{"name": m, "value": [n, round(100 * float(s), 8)], **({"label": {"show": True, "position": SHOWN[m]}} if m in SHOWN else {}), **({"itemStyle": {"color": "@accent", "opacity": 1}, "symbolSize": 16} if m == "Dragonite" else {})}
              for m, n, s in zip(mons, seen, share, strict=True) if n]
    rank = lambda v: np.argsort(np.argsort(v)); ok = [bool(n) for n in seen]
    print(len(shares), "teams;", len(points), "Pokémon drawn, left out:", [m for m, n in zip(mons, seen, strict=True) if not n], "rank correlation", round(float(np.corrcoef(rank(np.array([n for n in seen if n])), rank(share[ok]))[0, 1]), 2))
    (HERE / "seen-vs-picked.html").write_text((HERE / "seen_vs_picked.template.html").read_text().replace("/*POINTS*/[]", json.dumps(points, ensure_ascii=False)))


if __name__ == "__main__":
    main()
