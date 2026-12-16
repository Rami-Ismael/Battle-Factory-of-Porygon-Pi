"""Download the PokeAPI default sprites that the shared store lacks for the 311 species cards.

The shared store `notes/Blog/visuals/search-loop/sprites/` holds 285 sprites, and 48 of the 311
Regulation M-B species cards are not among them. This prototype must not edit the shared store,
so the missing sprites land in `./sprites/` beside this file, with their PokeAPI names and ids
in `./sprites/sources.json`. Run once before build_prototype.py:

    /tmp/vgc-pilot/.venv/bin/python fetch_missing_sprites.py
"""
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_prototype import EXTRA, STORE, species_cards  # noqa: E402

API = "https://pokeapi.co/api/v2/pokemon?limit=3000"
SPRITE = "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/{}.png"
OVERRIDES = {"taurospaldeablaze": "tauros-paldea-blaze-breed", "meowsticmmega": "meowstic-male-mega"}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "sprite-fetch"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def main():
    have = {p.stem for p in STORE.glob("*.png")} | {p.stem for p in EXTRA.glob("*.png")}
    missing = [c["id"] for c in species_cards() if c["id"] not in have]
    if not missing:
        print("no sprites missing")
        return
    listing = json.loads(get(API))["results"]
    by_flat, by_name = {}, {r["name"]: r for r in listing}
    for r in listing:
        by_flat.setdefault(r["name"].replace("-", ""), r)
    EXTRA.mkdir(exist_ok=True)
    src = EXTRA / "sources.json"
    table = json.loads(src.read_text()) if src.exists() else {}
    for sid in missing:
        r = by_name.get(OVERRIDES[sid]) if sid in OVERRIDES else by_flat.get(sid)
        if r is None:
            raise SystemExit(f"no PokeAPI entry for {sid}")
        pid = r["url"].rstrip("/").split("/")[-1]
        (EXTRA / f"{sid}.png").write_bytes(get(SPRITE.format(pid)))
        table[sid] = {"pokeapi_name": r["name"], "pokeapi_id": int(pid), "url": SPRITE.format(pid)}
        print(sid, r["name"], pid)
    src.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
