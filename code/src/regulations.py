"""The VGC regulations Foul Play can battle besides M-B and F, and where each one's files live.

`code/data/regulations.json` lists them (Showdown format id, name, team pool, opponent-sample size).
`code/scripts/build_regf_matchup_db.py --regulation TAG` builds each one's files from the pinned
Showdown runtime and the pinned public team pool:

    ~/vgc-data/regulations/TAG/dex.json       species, moves, items and rules for the Rust engine
    ~/vgc-data/regulations/TAG/spreads.json   EV (or Stat Point) spreads, sampled opponents left out
    ~/vgc-data/regulations/TAG/meta.json      the opponent sample
    ~/vgc-data/matchup_TAG.sqlite             its own matchup database

Regulations M-B and F keep their older committed files; rust_matchup_runner.format_defaults names them.
"""
import json
import os
from pathlib import Path

REGISTRY = Path(__file__).resolve().parent.parent / "data" / "regulations.json"
ROOT = Path(os.environ.get("REGULATIONS_ROOT", Path.home() / "vgc-data" / "regulations"))
DEFAULT_META_SIZE = 50


def load():
    return json.loads(REGISTRY.read_text())


def paths(tag):
    folder = ROOT / tag
    return {"dex": folder / "dex.json", "spreads": folder / "spreads.json", "meta": folder / "meta.json",
            "db": Path.home() / "vgc-data" / f"matchup_{tag}.sqlite"}


def meta_set_name(size):
    return f"meta{size}_sample"


def by_format(format_id):
    """{tag, format, name, pool, year, meta_size, set_name, dex, spreads, meta, db} for a registered format, else None."""
    for tag, entry in load().items():
        if entry["format"] == format_id:
            size = entry.get("meta_size", DEFAULT_META_SIZE)
            return {"tag": tag, **entry, "meta_size": size, "set_name": meta_set_name(size), **paths(tag)}
    return None
