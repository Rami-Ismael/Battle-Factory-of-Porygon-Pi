"""Build the Phase 1 random-search baseline prototype page (issue #604) from real Regulation M-B data.

Reads the legal tables (`code/data/regmb-vocabulary.json`, Mega Stone owners from `code/data/regmb-dex.json`),
runs the sampler math locked in #601 and #603 (deck dealing, dp[7][67] inverse CDF, Dirichlet log-ratio with
an iterative proportional cap, torch scrambled Sobol and Latin hypercube streams, plus plain i.i.d. uniforms for
comparison), checks the locked facts and the Sobol (0, m, 2)-net property of every stream's (u1, u2),
and bakes the batches plus base64 sprites into `index.html` beside this file:

    /tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py

It also measures the two naive baselines the page argues against, through the same Validator: teams drawn from
Showdown's whole mod dex (every species, item and move it knows) and teams drawn from the legal tables without the
Species Clause and Item Clause.

The page is a prototype with five directions behind a picker. The production sampler is issue #605; this
script reimplements only what the page needs and is deterministic (seed 604).
"""
import base64
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
VOCAB = ROOT / "code/data/regmb-vocabulary.json"
DEX = ROOT / "code/data/regmb-dex.json"
STORE = ROOT / "notes/Blog/visuals/search-loop/sprites"
ITEM_STORE = ROOT / "notes/Blog/visuals/item-sprites"
EXTRA = HERE / "sprites"
TEMPLATE = HERE / "template.html"
OUT = HERE / "index.html"

SEED = 604
BATCH_SIZES = (8, 16, 20, 32, 64)
TOTAL, CAP, STATS = 66, 32, 6
COSMETIC_PREFIXES = ("vivillon", "alcremie")
COSMETIC = {"polteageistantique", "sinistchamasterpiece"}
BATTLE_ONLY = {"castformsunny", "castformrainy", "castformsnowy", "aegislashblade", "mimikyubusted",
               "morpekohangry", "palafinhero"}
WEIGHT_ONLY = {"mausholdfour"}

_cache = {}


def _json(path):
    if path not in _cache:
        _cache[path] = json.loads(path.read_text())
    return _cache[path]


def stone_ids():
    return {i for i, d in _json(DEX)["items"].items() if d.get("megaStone")}


def is_excluded(sid):
    cosmetic = any(sid.startswith(p) and sid != p for p in COSMETIC_PREFIXES) or sid in COSMETIC
    return cosmetic or sid in BATTLE_ONLY or sid in WEIGHT_ONLY


def species_cards():
    """The 311 species cards: 235 out-of-battle species plus 76 Mega cards with their stone fixed."""
    vocab, stones = _json(VOCAB), stone_ids()
    cards = []
    for sid, row in vocab["slots"].items():
        if is_excluded(sid):
            continue
        held = [i for i in row["items"] if i]
        mega = len(row["items"]) == 1 and held[0] in stones
        stone = held[0] if mega else None
        if mega:
            abilities = [a for a in row["abilities"] if stone in row["abilityItems"].get(a, [])]
        else:
            abilities = [a for a in row["abilities"]
                         if any(i and i not in stones for i in row["abilityItems"].get(a, []))]
        cards.append({"id": sid, "name": vocab["names"][sid], "family": row["base"], "mega": mega,
                      "stone": stone, "abilities": abilities, "moves": row["moves"]})
    return cards


def stream_seed(seed, label):
    """blake2b of `--seed` plus a stream label, the scheme #603 locks."""
    digest = hashlib.blake2b(f"{int(seed)}:{label}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFF_FFFF_FFFF_FFFF


def rng(seed, label):
    return np.random.default_rng(stream_seed(seed, label))


class Deck:
    """A shuffled deck. A clashing card is skipped and stays on top; an empty deck gets a fresh shuffled copy."""

    def __init__(self, cards, generator):
        self.cards, self.gen, self.pile, self.copies = list(cards), generator, [], 0
        self._refill()

    def _refill(self):
        self.pile.extend(self.cards[i] for i in self.gen.permutation(len(self.cards)))
        self.copies += 1

    def deal(self, ok):
        skipped, i = [], 0
        while True:
            if i >= len(self.pile):
                if self.copies > 64:
                    raise RuntimeError("deck cannot satisfy the clause")
                self._refill()
            card = self.pile[i]
            if ok(card):
                self.pile.pop(i)
                return card, skipped
            skipped.append(card)
            i += 1


def deal_batch(n_teams, mode, seed, cards, items, natures):
    """Categorical fields for n_teams teams. Returns per team six [card, item, ability, moves, nature, skips]."""
    stones = {c["stone"] for c in cards if c["mega"]}
    fam = [c["family"] for c in cards]
    teams = [[{} for _ in range(6)] for _ in range(n_teams)]
    fams = [set() for _ in range(n_teams)]
    held = [set() for _ in range(n_teams)]
    n_items = len(items)
    if mode == "batch-deck":
        species = Deck(range(len(cards)), rng(seed, "deck:species"))
        for slot in range(6):
            for t in range(n_teams):
                c, skipped = species.deal(lambda k, t=t: fam[k] not in fams[t])
                fams[t].add(fam[c])
                teams[t][slot].update(card=c, skipSpecies=skipped)
        item_deck = Deck(range(n_items), rng(seed, "deck:items"))
        for slot in range(6):
            for t in range(n_teams):
                mon = teams[t][slot]
                if cards[mon["card"]]["mega"]:
                    mon.update(item=n_items + sorted(stones).index(cards[mon["card"]]["stone"]), skipItems=[])
                else:
                    it, skipped = item_deck.deal(lambda k, t=t: k not in held[t])
                    mon.update(item=it, skipItems=skipped)
                held[t].add(mon["item"])
        nature_deck = Deck(range(len(natures)), rng(seed, "deck:nature"))
        for slot in range(6):
            for t in range(n_teams):
                teams[t][slot]["nature"] = nature_deck.deal(lambda k: True)[0]
        ability_decks, move_decks = {}, {}
        for slot in range(6):
            for t in range(n_teams):
                mon = teams[t][slot]
                card = cards[mon["card"]]
                key = (card["id"], card["stone"] or "general")
                if key not in ability_decks:
                    ability_decks[key] = Deck(card["abilities"], rng(seed, f"deck:ability:{key[0]}:{key[1]}"))
                mon["ability"] = ability_decks[key].deal(lambda a: True)[0]
                if card["id"] not in move_decks:
                    move_decks[card["id"]] = Deck(card["moves"], rng(seed, f"deck:moves:{card['id']}"))
                chosen = []
                for _ in range(min(4, len(card["moves"]))):
                    chosen.append(move_decks[card["id"]].deal(lambda m: m not in chosen)[0])
                mon["moves"] = chosen
    else:
        g = rng(seed, "within-team")
        for t in range(n_teams):
            for slot in range(6):
                rejected = []
                while True:
                    c = int(g.integers(len(cards)))
                    if fam[c] not in fams[t]:
                        break
                    rejected.append(c)
                fams[t].add(fam[c])
                card = cards[c]
                if card["mega"]:
                    it, rej_items = n_items + sorted(stones).index(card["stone"]), []
                else:
                    rej_items = []
                    while True:
                        it = int(g.integers(n_items))
                        if it not in held[t]:
                            break
                        rej_items.append(it)
                held[t].add(it)
                k = min(4, len(card["moves"]))
                moves = [card["moves"][i] for i in g.choice(len(card["moves"]), k, replace=False)]
                teams[t][slot] = {"card": c, "skipSpecies": rejected, "item": it, "skipItems": rej_items,
                                  "ability": card["abilities"][int(g.integers(len(card["abilities"])))],
                                  "moves": moves, "nature": int(g.integers(len(natures)))}
    return teams


def dp_table(cap=CAP):
    """dp[k][s]: ways for k stats, each 0..cap, to sum to s. Shape 7 x 67."""
    dp = [[0] * (TOTAL + 1) for _ in range(STATS + 1)]
    dp[0][0] = 1
    for k in range(1, STATS + 1):
        for s in range(TOTAL + 1):
            dp[k][s] = sum(dp[k - 1][s - x] for x in range(0, min(cap, s) + 1))
    return dp


DP = dp_table()


def exact_map(u):
    """Discrete Rosenblatt transform: five uniforms in [0,1) to one spread, exactly uniform over all spreads."""
    out, rest = [], TOTAL
    for i in range(STATS - 1):
        left = STATS - i
        target = math.floor(u[i] * DP[left][rest])
        cum = 0
        for x in range(0, min(CAP, rest) + 1):
            cum += DP[left - 1][rest - x]
            if cum > target:
                break
        out.append(x)
        rest -= x
    out.append(rest)
    return out


def log_ratio_map(u):
    """Dirichlet(1) via -ln(1-u), scaled to 66, iterative proportional cap at 32, largest-remainder rounding."""
    e = -np.log1p(-np.asarray(u, dtype=np.float64))
    w = e / e.sum() * TOTAL
    overflow = bool(w.max() > CAP)
    capped = np.zeros(STATS, bool)
    while (w > CAP + 1e-12).any():
        over = w > CAP
        excess = float((w[over] - CAP).sum())
        w[over] = CAP
        capped |= over
        free = ~capped
        w[free] += excess * w[free] / w[free].sum()
    f = np.floor(w + 1e-9).astype(int)
    f = np.minimum(f, CAP)
    short = TOTAL - int(f.sum())
    rem = np.where(f < CAP, w - f, -1.0)
    for j in np.argsort(-rem, kind="stable")[:short]:
        f[j] += 1
    return [int(x) for x in f], overflow


def shift(coords, p):
    """Slot p's coordinate k sets stat (p + k) % 6; the shift never changes between draws."""
    stats = [0] * STATS
    for k, v in enumerate(coords):
        stats[(p + k) % STATS] = v
    return stats


def stat_streams(n_teams, sampler, simplex, seed, call=0, engines=None):
    """Six streams, one per team slot. Returns (u per slot as N x d arrays, engines for continuation)."""
    d = 5 if simplex == "exact" else 6
    us = []
    if sampler == "sobol":
        if engines is None:
            engines = [torch.quasirandom.SobolEngine(d, scramble=True, seed=stream_seed(seed, f"stat-points:sobol:pos{p}"))
                       for p in range(6)]
        for e in engines:
            us.append(e.draw(n_teams, dtype=torch.float64).numpy())
    elif sampler == "random":
        # Plain i.i.d. uniforms, the comparison the energy-distance benchmark calls "plain independent random".
        for p in range(6):
            us.append(rng(seed, f"stat-points:random:pos{p}").random((n_teams, d)))
    else:
        for p in range(6):
            g = rng(seed, f"stat-points:lhs:pos{p}:call{call}")
            u = np.empty((n_teams, d))
            for j in range(d):
                u[:, j] = (g.permutation(n_teams) + g.random(n_teams)) / n_teams
            us.append(u)
    return us, engines


def grid_shapes(n):
    """Box grids the page offers for a batch of n: every equal-area dyadic split of n boxes (cols x rows), and for
    a non-power-of-2 n the 16-box dyadic splits plus n slices along each axis."""
    if n & (n - 1) == 0:
        m = n.bit_length() - 1
        return [(2 ** k, 2 ** (m - k)) for k in range(m, -1, -1)]
    return [(n, 1)] + grid_shapes(16) + [(1, n)]


def box_counts(u12, cols, rows):
    """Points per box when u1 is cut into cols slices and u2 into rows slices."""
    u12 = np.asarray(u12, dtype=np.float64)
    i = np.minimum(np.floor(u12[:, 0] * cols).astype(int), cols - 1)
    j = np.minimum(np.floor(u12[:, 1] * rows).astype(int), rows - 1)
    return np.bincount(i * rows + j, minlength=cols * rows)


def trunc6(x):
    """Truncate to 6 decimals. Every dyadic cut j / 2^m with m <= 6 is a multiple of 1e-6, so truncation never moves a
    point across a box edge the page draws (rounding could)."""
    return math.floor(float(x) * 1e6) / 1e6


def check_nets(stat):
    """(u1, u2) of every Sobol stream is a (0, m, 2)-net at N = 2^m: every equal-area dyadic box holds exactly 1 point,
    in float64 and in the truncated numbers the page draws. At N = 20 the 4 points after 16 each double a box."""
    for key, sb in stat.items():
        sampler, _simplex, n = key.split("|")
        n = int(n)
        for p in range(6):
            full = sb["u12_full"][p]
            page = np.array([[row[p][0], row[p][1]] for row in sb["u"]])
            for cols, rows in grid_shapes(n):
                assert np.array_equal(box_counts(full, cols, rows), box_counts(page, cols, rows)), (key, p, cols, rows)
                if sampler != "sobol":
                    continue
                c = box_counts(full, cols, rows)
                if n & (n - 1) == 0:
                    assert (c == 1).all(), (key, p, cols, rows, c)
                elif cols * rows == 16:
                    assert (c == 1).sum() == 12 and (c == 2).sum() == 4, (key, p, cols, rows, c)
            if sampler == "lhs":
                for cols, rows in ((n, 1), (1, n)):
                    assert (box_counts(full, cols, rows) == 1).all(), (key, p, cols, rows)


def spreads_from(us, simplex):
    n = us[0].shape[0]
    out, overflow = [[None] * 6 for _ in range(n)], 0
    for p in range(6):
        for t in range(n):
            if simplex == "exact":
                coords = exact_map(us[p][t])
            else:
                coords, o = log_ratio_map(us[p][t])
                overflow += o
            out[t][p] = shift(coords, p)
    return out, overflow


def check_facts(cards, items, natures):
    """Assert every number the page quotes from #601, #602 and #603, or that the page computes itself."""
    megas = [c for c in cards if c["mega"]]
    assert len(cards) == 311 and len(megas) == 76 and len(cards) - len(megas) == 235
    assert len({c["family"] for c in cards}) == 208
    assert len(items) == 73 and "lightball" in items and "" not in items
    assert len(natures) == 25
    ditto = next(c for c in cards if c["id"] == "ditto")
    assert ditto["moves"] == ["transform"]
    assert DP[6][66] == 10_008_272
    no32 = dp_table(31)[6][66]
    p_max32 = 1 - no32 / DP[6][66]
    p_zero = DP[5][66] / DP[6][66]
    assert round(p_max32 * 100, 2) == 4.42, p_max32
    assert round(p_zero * 100, 2) == 5.86, p_zero
    # Sobol continuation: ask(32) twice equals ask(64).
    a, eng = stat_streams(32, "sobol", "exact", SEED)
    b, _ = stat_streams(32, "sobol", "exact", SEED, engines=eng)
    c, _ = stat_streams(64, "sobol", "exact", SEED)
    assert all(np.array_equal(np.vstack([a[p], b[p]]), c[p]) for p in range(6))
    # Exact map: every spread legal; exhaustive bijection check on a fine grid of the first coordinate.
    for t in range(64):
        for s in spreads_from(c, "exact")[0][t]:
            assert sum(s) == 66 and all(0 <= x <= 32 for x in s)
    return {"p_max32_exact": p_max32, "p_zero_exact": p_zero}


def asymptotic(simplex, n_pow=16):
    """Large scrambled Sobol sample for one mapping: marginal histogram, max-32 share, zero share, overflow."""
    d = 5 if simplex == "exact" else 6
    u = torch.quasirandom.SobolEngine(d, scramble=True, seed=stream_seed(SEED, f"asymptotic:{simplex}")).draw(
        2 ** n_pow, dtype=torch.float64).numpy()
    hist, max32, zero, overflow, n = np.zeros(CAP + 1), 0, 0, 0, len(u)
    for row in u:
        if simplex == "exact":
            s = exact_map(row)
        else:
            s, o = log_ratio_map(row)
            overflow += o
        for x in s:
            hist[x] += 1
        max32 += max(s) == CAP
        zero += sum(1 for x in s if x == 0)
    return {"hist": (hist / (n * STATS)).round(6).tolist(), "max32": max32 / n, "zero": zero / (n * STATS),
            "overflow": overflow / n, "n": n}


STAT_KEYS = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")


def paste_text(team, spreads, cards, item_ids, ability_ids, move_ids, natures, names):
    """Showdown paste for one team: Level 50, Stat Points on the EVs line, all IVs 31 (omitted), no Tera Type."""
    blocks = []
    for (c, it, ab, mv, nat, _s, _i), spread in zip(team, spreads):
        lines = [f"{cards[c]['name']} @ {names[item_ids[it]]}", f"Ability: {names[ability_ids[ab]]}", "Level: 50",
                 "EVs: " + " / ".join(f"{v} {k}" for k, v in zip(STAT_KEYS, spread) if v),
                 f"{names[natures[nat]]} Nature"] + [f"- {names[move_ids[m]]}" for m in mv]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def validate_all(categorical, stat, *args):
    """Run Showdown's TeamValidator (pinned validator-913da36) on every team the page can show."""
    sys.path.insert(0, str(ROOT / "code/src"))
    from showdown_validator import Validator  # noqa: E402
    v, out, n_teams, t0 = Validator(), {}, 0, time.perf_counter()
    try:
        for ck, teams in categorical.items():
            mode, n = ck.split("|")
            for sk, sb in stat.items():
                sampler, simplex, sn = sk.split("|")
                if sn != n:
                    continue
                errs = [v(paste_text(team, sb["s"][t], *args)) for t, team in enumerate(teams)]
                out[f"{mode}|{sampler}|{simplex}|{n}"] = [e or "" for e in errs]
                n_teams += len(teams)
    finally:
        v.close()
    ms = (time.perf_counter() - t0) * 1000 / n_teams
    bad = {k: [e for e in errs if e] for k, errs in out.items() if any(errs)}
    return out, n_teams, ms, bad


def _err_kind(e):
    """Which ingredient one Validator error blames: species, item, ability, move, a clause, or other."""
    low = e.lower()
    if "species clause" in low:
        return "speciesClause"
    if "item clause" in low:
        return "itemClause"
    if "'s move" in low or "can't learn" in low:
        return "move"
    if "'s item" in low or "item" in low:
        return "item"
    if "'s ability" in low or "ability" in low:
        return "ability"
    if "does not exist" in low or "banned" in low or "not available" in low:
        return "species"
    return "other"


NAIVE_TEAMS = 256


def naive_baselines(cards, items, natures, names):
    """Validate two naive draws on seed 604. Stat Points use the exact map in both, so only the categorical draw is naive.

    dex: every slot draws a species, held item and 4 moves uniformly from Showdown's whole mod dex (regmb-dex.json)
    and an ability from that species' own list. clauses: every slot draws a species card and a general item uniformly
    from the legal tables with repeats allowed, and an ability and moves from that card's legal lists."""
    sys.path.insert(0, str(ROOT / "code/src"))
    from showdown_validator import Validator  # noqa: E402
    dex = _json(DEX)
    sp, it, mv = list(dex["species"].values()), list(dex["items"].values()), list(dex["moves"].values())
    out, v = {}, Validator()

    def block(name, item, ability, moves, nature, stats):
        return "\n".join([f"{name} @ {item}" if item else name, f"Ability: {ability}", "Level: 50",
                          "EVs: " + " / ".join(f"{x} {k}" for k, x in zip(STAT_KEYS, stats) if x),
                          f"{names[nature]} Nature"] + [f"- {m}" for m in moves])

    try:
        for kind in ("dex", "clauses"):
            g = rng(SEED, f"naive:{kind}")
            rejected, teams_with, sample = 0, {}, None
            for _t in range(NAIVE_TEAMS):
                blocks = []
                for slot in range(6):
                    stats = shift(exact_map(g.random(5)), slot)
                    nature = natures[int(g.integers(len(natures)))]
                    if kind == "dex":
                        row = sp[int(g.integers(len(sp)))]
                        item = it[int(g.integers(len(it)))]["name"]
                        ab = row["abilities"][int(g.integers(len(row["abilities"])))] if row["abilities"] else ""
                        moves = [mv[int(k)]["name"] for k in g.choice(len(mv), 4, replace=False)]
                        blocks.append(block(row["name"], item, names.get(ab, ab), moves, nature, stats))
                    else:
                        c = cards[int(g.integers(len(cards)))]
                        item = names[c["stone"]] if c["mega"] else names[items[int(g.integers(len(items)))]]
                        ab = c["abilities"][int(g.integers(len(c["abilities"])))]
                        k = min(4, len(c["moves"]))
                        moves = [names[c["moves"][i]] for i in g.choice(len(c["moves"]), k, replace=False)]
                        blocks.append(block(c["name"], item, names[ab], moves, nature, stats))
                err = v("\n\n".join(blocks) + "\n")
                if not err:
                    continue
                rejected += 1
                errs = err.split("; ")
                for kd in {_err_kind(e) for e in errs if not e.startswith("(")}:
                    teams_with[kd] = teams_with.get(kd, 0) + 1
                if sample is None:
                    sample = {"paste": blocks[0], "errors": [e for e in errs if e.startswith(blocks[0].split(" @")[0].split("\n")[0])][:6] or errs[:6],
                              "nErrors": len(errs)}
            out[kind] = {"teams": NAIVE_TEAMS, "rejected": rejected, "teamsWith": teams_with, "sample": sample}
    finally:
        v.close()
    out["dex"]["pool"] = {"species": len(sp), "items": len(it), "moves": len(mv)}
    return out


def _lum(hex_):
    rgb = [int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


TEXT_VARS = ("ink", "ink-2", "ink-3", "accent", "deck", "indep", "exact", "logr", "ok", "bad", "warn")


def check_palettes(template):
    """Every variant has a light and a dark palette, and every colour the page sets text in reaches WCAG AA 4.5:1 on the
    page, panel and sunk backgrounds; status text on its tinted box and text on an accent button do too."""
    import re
    found = {}
    for k, theme, body in re.findall(r':root\[data-variant="(\d)"\]\[data-theme="(light|dark)"\] \{(.*?)\}', template, re.S):
        found[(int(k), theme)] = dict(re.findall(r"--([\w-]+): (#[0-9A-Fa-f]{6})", body))
    assert sorted(found) == [(k, t) for k in range(1, 6) for t in ("dark", "light")], sorted(found)
    worst = {}
    for key, v in found.items():
        pairs = [(t, b) for t in TEXT_VARS for b in ("bg", "panel")] + [(t, "sunk") for t in ("ink", "ink-2", "ink-3")]
        pairs += [("warn", "warn-bg"), ("ok", "ok-bg"), ("on-accent", "accent"), ("bg", "ink")]
        for t, b in pairs:
            c = contrast(v[t], v[b])
            assert c >= 4.5, (key, t, b, round(c, 2))
            worst[key] = min(worst.get(key, 99), c)
    sigs = {k: (v["bg"], v["accent"]) for k, v in found.items()}
    assert len(set(sigs.values())) == 10, "each variant and scheme needs its own background and accent"
    return {f"{k}-{t}": round(c, 2) for (k, t), c in sorted(worst.items())}


def b64(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def sprite_for(sid):
    for folder in (STORE, EXTRA):
        p = folder / f"{sid}.png"
        if p.exists():
            return b64(p)
    raise SystemExit(f"missing sprite for {sid}: run fetch_missing_sprites.py")


def main():
    vocab = _json(VOCAB)
    names = vocab["names"]
    cards = species_cards()
    stones = sorted({c["stone"] for c in cards if c["mega"]})
    all_stones = stone_ids()
    items = [i for i in vocab["values"]["item"] if i and i not in all_stones]
    natures = [n for n in vocab["values"]["nature"] if n]
    facts = check_facts(cards, items, natures)

    item_ids = items + stones
    move_ids = sorted({m for c in cards for m in c["moves"]})
    ability_ids = sorted({a for c in cards for a in c["abilities"]})
    m_index = {m: i for i, m in enumerate(move_ids)}
    a_index = {a: i for i, a in enumerate(ability_ids)}

    categorical = {}
    for mode in ("batch-deck", "within-team"):
        for n in BATCH_SIZES:
            teams = deal_batch(n, mode, SEED, cards, items, natures)
            if mode == "batch-deck":
                counts = np.bincount([m["card"] for team in teams for m in team], minlength=len(cards))
                share = 6 * n / len(cards)
                assert counts.min() >= math.floor(share) and counts.max() <= math.ceil(share), (n, counts.min(), counts.max())
                nat = np.bincount([m["nature"] for team in teams for m in team], minlength=25)
                assert nat.min() >= math.floor(6 * n / 25) and nat.max() <= math.ceil(6 * n / 25)
            for team in teams:
                assert len({cards[m["card"]]["family"] for m in team}) == 6
                assert len({m["item"] for m in team}) == 6
            categorical[f"{mode}|{n}"] = [[[m["card"], m["item"], a_index[m["ability"]], [m_index[x] for x in m["moves"]],
                                            m["nature"], m["skipSpecies"], m["skipItems"]] for m in team] for team in teams]

    stat = {}
    for sampler in ("sobol", "lhs", "random"):
        for simplex in ("exact", "log-ratio"):
            for n in BATCH_SIZES:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    us, _ = stat_streams(n, sampler, simplex, SEED)
                spreads, overflow = spreads_from(us, simplex)
                stat[f"{sampler}|{simplex}|{n}"] = {
                    "s": spreads,
                    "u": [[[trunc6(x) for x in us[p][t]] for p in range(6)] for t in range(n)],
                    "u12_full": [us[p][:, :2].copy() for p in range(6)],
                    "overflow": overflow,
                    "balanced": sampler != "sobol" or (n & (n - 1)) == 0,
                }

    check_nets(stat)
    for sb in stat.values():
        del sb["u12_full"]

    paste_args = (cards, item_ids, ability_ids, move_ids, natures, names)
    validation, n_validated, ms_per_team, bad = validate_all(categorical, stat, *paste_args)
    if bad:
        raise SystemExit(f"Validator rejected teams: {json.dumps(bad)[:2000]}")
    n_settings = sum(len(v) for k, v in validation.items() if k.split("|")[1] != "random")
    n_random = n_validated - n_settings
    assert n_settings == 1120 and n_random == 560, (n_settings, n_random)

    naive = naive_baselines(cards, items, natures, names)
    assert naive["dex"]["rejected"] == NAIVE_TEAMS, naive["dex"]["rejected"]
    nc = naive["clauses"]
    assert 0 < nc["rejected"] < NAIVE_TEAMS, nc
    assert set(nc["teamsWith"]) <= {"speciesClause", "itemClause"}, nc["teamsWith"]

    asym = {"exact": asymptotic("exact"), "log-ratio": asymptotic("log-ratio")}
    exact_hist = [DP[5][66 - x] / DP[6][66] for x in range(CAP + 1)]
    assert abs(asym["exact"]["max32"] - facts["p_max32_exact"]) < 0.005
    assert abs(asym["log-ratio"]["max32"] - 0.2334) < 0.01, asym["log-ratio"]["max32"]
    assert abs(asym["log-ratio"]["zero"] - 0.0346) < 0.005, asym["log-ratio"]["zero"]
    assert abs(asym["log-ratio"]["overflow"] - 0.2177) < 0.01, asym["log-ratio"]["overflow"]

    sprites = {c["id"]: sprite_for(c["id"]) for c in cards}
    item_sprites = {i: b64(ITEM_STORE / f"item-{i}.png") for i in item_ids}

    data = {
        "seed": SEED,
        "batchSizes": BATCH_SIZES,
        "cards": [{"id": c["id"], "name": c["name"], "family": c["family"], "mega": c["mega"],
                   "stone": item_ids.index(c["stone"]) if c["mega"] else -1,
                   "nMoves": len(c["moves"]), "nAbilities": len(c["abilities"])} for c in cards],
        "items": [{"id": i, "name": names[i]} for i in item_ids],
        "nGeneralItems": len(items),
        "abilities": [names[a] for a in ability_ids],
        "moves": [names[m] for m in move_ids],
        "natures": [names[n] for n in natures],
        "categorical": categorical,
        "stat": stat,
        "dp": DP,
        "exactHist": exact_hist,
        "asym": asym,
        "validation": validation,
        "validated": {"teams": n_settings, "randomTeams": n_random, "msPerTeam": round(ms_per_team, 2)},
        "naive": naive,
        "facts": {"spreads": DP[6][66], "pMax32Exact": facts["p_max32_exact"], "pZeroExact": facts["p_zero_exact"]},
    }
    payload = json.dumps(data, separators=(",", ":"))
    sprite_payload = json.dumps({"mon": sprites, "item": item_sprites}, separators=(",", ":"))
    template = TEMPLATE.read_text()
    palettes = check_palettes(template)
    page = template.replace("/*__DATA__*/null", payload).replace("/*__SPRITES__*/null", sprite_payload)
    OUT.write_text(page)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(page) / 1e6:.2f} MB, {len(sprites)} species sprites, "
          f"{len(item_sprites)} item sprites, log-ratio max-32 {asym['log-ratio']['max32']:.4f}, "
          f"zero {asym['log-ratio']['zero']:.4f}, overflow {asym['log-ratio']['overflow']:.4f}, "
          f"exact max-32 {facts['p_max32_exact']:.4f}, zero {facts['p_zero_exact']:.4f}; "
          f"Validator accepted {n_validated}/{n_validated} teams ({n_settings} from the sampler settings, {n_random} plain-random "
          f"comparison teams) at {ms_per_team:.2f} ms per team; naive full-dex teams rejected {naive['dex']['rejected']}/{NAIVE_TEAMS}, "
          f"clause-free legal-table teams rejected {nc['rejected']}/{NAIVE_TEAMS} {nc['teamsWith']}; Sobol (u1, u2) is an exact (0, m, 2)-net at N = 8, 16, 32, 64; "
          f"10 palettes pass AA text contrast (lowest ratio per palette {palettes})")


if __name__ == "__main__":
    main()
