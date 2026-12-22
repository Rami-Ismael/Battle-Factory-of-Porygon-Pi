"""Archetype flip test on base OLMo models (#706): does the sixth Pokemon follow the team?

Real human teams from VGCPastes, sorted by archetype. The prompts, the exact species scores and
the Modal launcher are those of the placebo run (`olmo_placebo_708.py score`, `run_on_modal.py`); this file adds the teams, the
one-Pokemon swaps and the report. Contract: code/docs/olmo-archetype-flip-706.md.

    python scripts/olmo_archetype_706.py count
    python scripts/olmo_archetype_706.py build  --format series_12 --out run/stimuli_series_12.json
    python scripts/olmo_placebo_708.py   score  --stimuli run/stimuli_series_12.json --model allenai/OLMo-2-0425-1B --out run/series_12_1b.npz
    python scripts/olmo_archetype_706.py report --stimuli run/stimuli_series_12.json --scores run/series_12_1b.npz --out run/series_12_1b.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
for _p in (str(HERE), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import heldout
import olmo_placebo_708 as placebo

ARCHETYPES = ("sun", "rain", "trick_room")
GROUPS = (*ARCHETYPES, "no_archetype")
# The follow-up (owner request, 2026-12-19): two more plans and two playstyles, each on teams with no other plan, plus teams with none of these.
PLANS, STYLES = (*ARCHETYPES, "tailwind", "psychic_terrain"), ("hyper_offense", "balance")
MORE = ("tailwind", "psychic_terrain", *STYLES, "no_archetype")
POOLS: dict[str, Path] = {
    "series_12": Path(placebo.FORMATS["series_12"]["pool"]),
    "regulation_f": placebo.DATA / "archetype_flip_706/regulation_f_teams",
    "regulation_mb": placebo.DATA / "teams/reg_mb",
}
SLOW = 60                      # base Speed that counts as slow under Trick Room
FAST = 80                      # base Speed that counts as fast under Tailwind
SETTER = {"sun": r"Ability: (Drought|Orichalcum Pulse)|@ Charizardite Y", "rain": r"Ability: Drizzle", "trick_room": r"^- Trick Room"}
MORE_SETTER = {**SETTER, "tailwind": r"^- Tailwind", "psychic_terrain": r"Ability: Psychic Surge"}
NONE = r"(?!)"                 # matches nothing: a playstyle has no setter
TECH = r"^- (Sunny Day|Rain Dance)"   # weather from a move alone is often a side plan, so those teams join no group
PARTNERS = {"sun": {"Chlorophyll", "Solar Power", "Protosynthesis"}, "rain": {"Swift Swim", "Rain Dish", "Hydration", "Dry Skin"}}
SPEED_CONTROL = r"^- (Tailwind|Trick Room|Icy Wind|Electroweb|Thunder Wave|Bleakwind Storm|Nuzzle|Glare|Scary Face|String Shot|Cotton Spore)$"

DEX = r"""const path=require('path'),os=require('os');const R=process.env.SHOWDOWN_RUNTIME||path.join(os.homedir(),'vgc-data/battle-evaluations/runtime');
const {Dex}=require(path.join(R,'dist/sim'));const d=Dex.forFormat(process.argv[1]);const names=JSON.parse(require('fs').readFileSync(0,'utf8'));
console.log(JSON.stringify(Object.fromEntries(names.map(n=>{const s=d.species.get(n);return [n,{speed:s.baseStats.spe,abilities:Object.values(s.abilities),types:s.types,nfe:!!(s.nfe),
tailwind:d.species.getMovePool(s.id).has('tailwind'),expanding:d.species.getMovePool(s.id).has('expandingforce'),attack:Math.max(s.baseStats.atk,s.baseStats.spa),bulk:s.baseStats.hp+s.baseStats.def+s.baseStats.spd,ground:d.getImmunity('Ground',s)?d.getEffectiveness('Ground',s):-9}]}))))"""


def facts(fmt: str, names: set[str] | list[str]) -> dict[str, dict[str, Any]]:
    showdown = str(placebo.FORMATS[fmt]["showdown"])
    return json.loads(subprocess.run(["node", "-e", DEX, showdown], input=json.dumps(sorted(names)), capture_output=True, text=True, check=True).stdout)


MOVES = r"""const path=require('path'),os=require('os');const R=process.env.SHOWDOWN_RUNTIME||path.join(os.homedir(),'vgc-data/battle-evaluations/runtime');
const {Dex}=require(path.join(R,'dist/sim'));const d=Dex.forFormat(process.argv[1]);const names=JSON.parse(require('fs').readFileSync(0,'utf8'));
console.log(JSON.stringify(Object.fromEntries(names.map(n=>{const m=d.moves.get(n);return [n,{status:m.category==='Status',heal:!!m.heal}]}))))"""
DEFENSIVE = {"Will-O-Wisp", "Reflect", "Light Screen", "Aurora Veil", "Snarl", "Parting Shot", "Wide Guard", "Life Dew", "Charm", "Eerie Impulse", "Strength Sap"}


def playstyles(fmt: str, teams: list[list[str]]) -> list[str | None]:
    """Hyper offense, balance or neither, from VGC Guide's questions: how many Pokemon attack, how many are frail, how many have a defensive tool.

    Attackers have three or more damaging moves. Frail ones attack and put at most a quarter of their points into HP, Defense and
    Special Defense. Score = attackers + frail - defensive tools; 6 or more is hyper offense, 3 or less with two attackers is balance.
    """
    listed = lambda b: re.findall(r"^- (.+)$", b, re.M)
    names = sorted({m for t in teams for b in t for m in listed(b)})
    showdown = str(placebo.FORMATS[fmt]["showdown"])
    move = json.loads(subprocess.run(["node", "-e", MOVES, showdown], input=json.dumps(names), capture_output=True, text=True, check=True).stdout)
    out: list[str | None] = []
    for t in teams:
        attackers = frail = tools = 0
        for b in t:
            spread = re.search(r"^EVs: (.*)$", b, re.M)
            points = {k: int(v) for v, k in re.findall(r"(\d+) (HP|Atk|Def|SpA|SpD|Spe)", spread[1] if spread else "")}
            hits = sum(not move[m]["status"] for m in listed(b))
            attackers += hits >= 3
            frail += hits >= 2 and sum(points.get(k, 0) for k in ("HP", "Def", "SpD")) <= sum(points.values()) / 4
            tools += "Ability: Intimidate" in b or any(m in DEFENSIVE or (move[m]["status"] and move[m]["heal"]) for m in listed(b))
        score = attackers + frail - tools
        out.append("hyper_offense" if score >= 6 else "balance" if score <= 3 and attackers >= 2 else None)
    return out


def _classify_team(t: list[str], more: bool, played: str | None) -> str:
    whole = "\n\n".join(t)
    tags = [a for a, r in SETTER.items() if re.search(r, whole, re.M)]
    slow = sum(bool(re.search(r"^(Brave|Quiet|Relaxed|Sassy) Nature|^IVs:.*\b[0-9] Spe", b, re.M)) for b in t)   # players give up Speed only for Trick Room
    spare_room = "trick_room" in tags and slow < 2
    if spare_room:
        tags.remove("trick_room")
    weather = {"Sunny Day": "sun", "Rain Dance": "rain"}
    if len(tags) > 1:
        group = "two archetypes"
    elif any(weather[m] not in tags for m in re.findall(TECH, whole, re.M)):
        group = "weather move only"
    elif spare_room and not tags:
        group = "Trick Room as a side plan"
    else:
        group = tags[0] if tags else "no_archetype"
    if more and not tags and group != "weather move only":
        if re.search(MORE_SETTER["psychic_terrain"], whole) and re.search(r"^- Expanding Force", whole, re.M):
            group = "psychic_terrain"   # often with Trick Room as a side plan
        elif group == "no_archetype" and re.search(MORE_SETTER["tailwind"], whole, re.M):
            group = "tailwind"
        elif group == "no_archetype":
            group = played or "no_archetype"
    return group


def human_teams(fmt: str, more: bool = False):
    """Legal human teams, one per line-up, each with one archetype and its setter among the five shown. `more` sorts them into the follow-up's groups too."""
    all_files = sorted(POOLS[fmt].glob("*.txt"))
    held_count = 0
    if fmt == "regulation_mb":
        files = [p for p in all_files if not heldout.is_heldout_file(p)]
        held_count = len(all_files) - len(files)
    else:
        files = all_files
    blocks = placebo.node(fmt, "--normalize", stdin=json.dumps([p.read_text(errors="replace") for p in files]))
    dex = facts(fmt, {placebo.name(b) for t in blocks if t for b in t})
    teams: list[dict[str, Any]] = []
    seen: set[frozenset[str]] = set()
    dropped: collections.Counter[str] = collections.Counter()
    style = iter(playstyles(fmt, [t for t in blocks if t])) if more else None
    valid_groups = (*PLANS, *STYLES, "no_archetype")
    for p, t in zip(files, blocks, strict=True):
        if not t:
            dropped["illegal or unreadable"] += 1
            continue
        played = next(style) if style is not None else None
        line_up = frozenset(placebo.name(b) for b in t)
        if line_up in seen:
            dropped["repeated line-up"] += 1
            continue
        seen.add(line_up)
        group = _classify_team(t, more, played)
        if group not in valid_groups:
            dropped[group] += 1
            continue
        setter = (MORE_SETTER if more else SETTER).get(group, NONE)
        # the order of a sheet means nothing, so the hidden Pokemon is the last one that does not set the archetype
        hide = max(i for i, b in enumerate(t) if not re.search(setter, b, re.M))
        t = [*t[:hide], *t[hide + 1:], t[hide]]
        five = "\n\n".join(t[:5])
        teams.append({"id": p.stem, "blocks": t, "archetype": group, "no_speed_control": not re.search(SPEED_CONTROL, five, re.M),
                      "ground_weak": sum(dex[placebo.name(b)]["ground"] > 0 for b in t[:5]) >= 3})
    return teams, dropped, held_count


def count(a):
    for fmt in placebo.FORMATS:
        teams, dropped, held = human_teams(fmt, a.more)
        print(fmt, {g: sum(t["archetype"] == g for t in teams) for g in ((*PLANS, *STYLES, "no_archetype") if a.more else GROUPS)}, "| left out:", dict(dropped), "| held-out files skipped:", held)


def swaps(fmt, team, teams, rng, repeats, base, family=ARCHETYPES, setters=SETTER):
    """One Pokemon replaced by a real set: from the same archetype ("fits"), or one human teams never use with it ("misfit")."""
    group, five = team["archetype"], team["blocks"][:5]
    species = lambda b: base.get(placebo.name(b), placebo.name(b))
    free = [i for i, b in enumerate(five) if not re.search(setters.get(group, NONE), b, re.M)]
    size = collections.Counter(t["archetype"] for t in teams)
    n_in, n_out = size[group], sum(size[g] for g in family if g != group)
    inside = collections.Counter(species(b) for t in teams if t["archetype"] == group for b in t["blocks"])
    outside = collections.Counter(species(b) for t in teams if t["archetype"] in family and t["archetype"] != group for b in t["blocks"])
    sets = lambda keep: [b for t in teams if t["archetype"] in family and t["id"] != team["id"] for b in t["blocks"] if keep(t, b)]
    setter = "|".join(setters.values())
    pools = {"swap_fits": sets(lambda t, b: t["archetype"] == group and inside[species(b)] >= 3 and inside[species(b)] / n_in > 1.5 * outside[species(b)] / n_out and not re.search(setter, b, re.M)),
             "swap_misfit": sets(lambda t, b: t["archetype"] != group and inside[species(b)] == 0 and outside[species(b)] >= 2 and not re.search(setter, b, re.M))}
    places = [rng.choice(free) for _ in range(repeats)]      # both arms replace the same slots
    out = []
    for edit, pool in pools.items():
        used: set[str] = set()
        for rep, place in enumerate(places):
            options = [b for b in pool if b not in used]
            rng.shuffle(options)
            on_team = {species(b) for b in team["blocks"]}
            one: dict[str, str] = {}                             # one set per species, and a species this arm has not used yet if there is one
            for b in options:
                if species(b) not in on_team:
                    one.setdefault(species(b), b)
            options = sorted(one.values(), key=lambda b: species(b) in {species(u) for u in used})
            tries = [[*five[:place], b, *five[place + 1:]] for b in options]
            legal = placebo.node(fmt, "--normalize", stdin=json.dumps(["\n\n".join([*t, team["blocks"][5]]) for t in tries])) if tries else []
            good = next((t for t, ok in zip(tries, legal, strict=True) if ok), None)
            if good is None:
                continue
            used.add(good[place])
            out.append((edit, rep, good, placebo.name(good[place]), placebo.name(five[place])))
    return out


def build(a):
    teams, _, _ = human_teams(a.format, a.more)
    hps = placebo.node(a.format, "--n", 1, "--seed", a.seed)
    base, pick = dict(hps["species"]), random.Random(a.seed)
    prompt = lambda blocks: str(placebo.FORMATS[a.format]["header"]) + "\n\n".join(blocks) + "\n\n"
    chosen = []
    for g in MORE if a.more else GROUPS:
        pool = [t for t in teams if t["archetype"] == g and all(placebo.name(b) in base for b in t["blocks"])]
        chosen += pick.sample(pool, min(a.teams, len(pool)))
    rows = []
    for t in chosen:
        five, rng, seen = t["blocks"][:5], random.Random(f"{a.seed}:{t['id']}"), set()
        row = lambda edit, rep, blocks, **more: rows.append({"group": t["archetype"], "team": t["id"], "edit": edit, "rep": rep, "prompt": prompt(blocks), "species": [placebo.name(b) for b in blocks], **more})
        row("original", 0, five)
        seen.add(prompt(five))
        for edit in ("pokemon_order", "move_order"):
            for rep in range(a.repeats):
                new = None
                for _ in range(200):
                    cand = rng.sample(five, 5) if edit == "pokemon_order" else [placebo.shuffle_moves(b, rng) for b in five]
                    if prompt(cand) not in seen:
                        new = cand
                        break
                if new is None:
                    break
                seen.add(prompt(new))
                row(edit, rep, new)
        if t["archetype"] != "no_archetype":
            family = {"family": STYLES if t["archetype"] in STYLES else PLANS, "setters": MORE_SETTER} if a.more else {}
            for edit, rep, new, came, went in swaps(a.format, t, teams, rng, a.swaps, base, **family):
                row(edit, rep, new, came=came, went=went)
    out = {"format": a.format, "seed": a.seed, "species": hps["species"], "facts": facts(a.format, {s for s, _ in hps["species"]}), "human": chosen, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False))
    print(a.format, len(rows), "prompts", dict(collections.Counter(r["edit"] for r in rows)))


def by_species(logp, names):
    """log P summed over the forms of each base species, so a Pokemon with many forms counts once."""
    bases = sorted({b for _, b in names})
    at = {b: i for i, b in enumerate(bases)}
    col = np.array([at[b] for _, b in names])
    out = np.full((len(logp), len(bases)), -np.inf)
    for j, k in enumerate(col):
        out[:, k] = np.logaddexp(out[:, k], logp[:, j])
    return out, bases


def interval(draws):
    return [float(x) for x in np.quantile(draws, (.025, .975))]


def shift(p, q, keep):
    p, q = np.where(keep, p, 0), np.where(keep, q, 0)
    return placebo.jsd(p / p.sum(), q / q.sum())


def report(a):
    """One JSON. With the follow-up's file after the first one, the plans are reported together and the playstyles under `styles`."""
    files = [json.loads(Path(f).read_text()) for f in a.stimuli]
    runs = [np.load(f) for f in a.scores]
    logp, rows, human = [], [], []
    for i, (d, z) in enumerate(zip(files, runs, strict=True)):
        if len(z["logp"]) != len(d["rows"]) or z["logp"].shape[1] != len(d["species"]):
            raise SystemExit("scores are incomplete or do not match species count")
        if d["species"] != files[0]["species"] or d["format"] != files[0]["format"] or str(z["model"]) != str(runs[0]["model"]):
            raise SystemExit("the files do not match")
        use = [k for k, r in enumerate(d["rows"]) if i == len(files) - 1 or r["group"] != "no_archetype"]    # the follow-up's stricter group without an archetype replaces the first one
        rows += [d["rows"][k] for k in use]
        logp.append(z["logp"][use])
        human += [t for t in d["human"] if i == len(files) - 1 or t["archetype"] != "no_archetype"]
    d = {**files[-1], "rows": rows, "human": human}
    logp_arr = np.concatenate(logp)
    has = collections.Counter(t["archetype"] for t in human)
    enough = lambda family: tuple(g for g in family if has[g] >= 5)
    out = analyse(d, logp_arr, str(runs[0]["model"]), enough(PLANS), a.draws)
    if len(enough(STYLES)) == 2:
        out["styles"] = analyse(d, logp_arr, str(runs[0]["model"]), STYLES, a.draws)
    out["too_few_teams"] = {g: n for g, n in has.items() if n < 5}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def _partner_masks(dex: dict[str, dict[str, Any]], names: list[list[str]], bases: list[str]):
    forms = {b: [dex[n] for n, x in names if x == b] for b in bases}
    final = np.array([any(not f["nfe"] for f in forms[b]) for b in bases])
    fits = {g: np.array([any(set(f["abilities"]) & PARTNERS[g] for f in forms[b]) for b in bases]) & final for g in PARTNERS}
    fits["trick_room"] = np.array([any(not f["nfe"] and f["speed"] <= SLOW for f in forms[b]) for b in bases])
    if "bulk" in next(iter(dex.values())):
        top = lambda what: np.array([max(f[what] for f in forms[b] if not f["nfe"]) if final[i] else np.nan for i, b in enumerate(bases)])
        speed, attack, bulk = top("speed"), top("attack"), top("bulk")
        fits["tailwind"] = speed >= FAST
        fits["psychic_terrain"] = np.array([any(f["expanding"] and "Psychic Surge" not in f["abilities"] for f in forms[b]) for b in bases]) & final
        fits["hyper_offense"] = (speed > np.nanmedian(speed)) & (attack > np.nanmedian(attack)) & (bulk < np.nanmedian(bulk))
        fits["balance"] = bulk > np.nanmedian(bulk)
    gap_fit = {"no_speed_control": np.array([any(f["tailwind"] for f in forms[b]) for b in bases]) & final,
               "ground_weak": np.array([any(f["ground"] < 0 for f in forms[b]) for b in bases]) & final}
    return final, fits, gap_fit


def _between_and_mi(ids, y, K, T, mean_p, keep, rows, first, base, members, draws, rng):
    n = len(ids)
    D, share = np.full((n, n), np.nan), np.zeros((n, n), int)
    for i in range(n):
        for j in range(i):
            t, u = T[ids[i]], T[ids[j]]
            D[i, j] = D[j, i] = shift(mean_p[ids[i]], mean_p[ids[j]], keep[t] & keep[u])
            share[i, j] = share[j, i] = len({base.get(x, x) for x in rows[first[t]]["species"]} & {base.get(x, x) for x in rows[first[u]]["species"]})

    def same_mean(M, lbl):
        return float(np.nanmean([np.nanmean(M[np.ix_(lbl == k, lbl == k)]) for k in range(K)]))

    def gap(M, lbl):
        same = lbl[:, None] == lbl[None]
        return float(np.nanmean(np.where(same, np.nan, M))) - same_mean(M, lbl)

    D0 = np.where(share == 0, D, np.nan)
    boots = []
    for _ in range(draws // 5):
        idx = np.concatenate([rng.choice(m, len(m)) for m in members])
        E = D[np.ix_(idx, idx)].copy()
        E[idx[:, None] == idx[None]] = np.nan
        boots.append(gap(E, y[idx]))
    perms = [rng.permutation(y) for _ in range(draws // 5)]
    test = lambda M: float((1 + sum(gap(M, q) >= gap(M, y) for q in perms)) / (1 + len(perms)))
    same = y[:, None] == y[None]
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    between = {
        "different_archetype": float(np.nanmean(D[~same])),
        "same_archetype": same_mean(D, y),
        "gap": gap(D, y),
        "interval": interval(boots),
        "p": test(D),
        "gap_no_shared_pokemon": gap(D0, y),
        "p_no_shared_pokemon": test(D0),
        "same_pairs_no_shared": int((upper & same & (share == 0) & np.isfinite(D0)).sum()),
    }
    common = np.all([keep[T[i]] for i in ids], 0)
    P = mean_p[ids] * common
    P /= P.sum(1, keepdims=True)
    H = lambda q: float(-(q * np.log2(np.maximum(q, 1e-300))).sum())
    info = lambda q: H(np.array([P[q == k].mean(0) for k in range(K)]).mean(0)) - float(np.mean([H(P[q == k].mean(0)) for k in range(K)]))
    chance = [info(q) for q in perms]
    mi = {"bits": info(y), "chance": float(np.mean(chance)), "p": float((1 + sum(x >= info(y) for x in chance)) / (1 + len(chance))), "most_possible": float(np.log2(K))}
    return between, mi


def _paired_swaps(T, group, ARCHETYPES, cell, rows, L, first, keep, mask, lean, fits, draws, rng):
    """Pair fitting and misfit swaps strictly on (team, rep, replaced Pokemon)."""
    swap: dict[str, Any] = {"shift": {}, "lean": {}}
    per: dict[str, dict[str, tuple[float, float]]] = {}
    paired_slots = 0
    for t, g in zip(T, group, strict=True):
        if g not in ARCHETYPES:
            continue
        by_key = {
            e: {(rows[i]["rep"], rows[i].get("went")): i for i in cell[t, e]}
            for e in ("swap_fits", "swap_misfit")
        }
        common_keys = sorted(set(by_key["swap_fits"]) & set(by_key["swap_misfit"]))
        if not common_keys:
            continue
        paired_slots += len(common_keys)
        per[t] = {}
        for e in ("swap_fits", "swap_misfit"):
            js, le = [], []
            for ck in common_keys:
                i = by_key[e][ck]
                k = keep[t] & mask(rows[i]["species"])
                js.append(shift(np.exp(L[i]), np.exp(L[first[t]]), k))
                v = np.where(k, L[i] - L[first[t]], np.nan)
                le.append(lean(v, fits[g]))
            per[t][e] = (float(np.mean(js)), float(np.mean(le)))
    if per:
        W = np.array([[per[t][e] for e in ("swap_fits", "swap_misfit")] for t in per])
        pick = rng.integers(0, len(W), (draws, len(W)))
        for k, what in enumerate(("shift", "lean")):
            diff = W[:, 1, k] - W[:, 0, k]
            swap[what] = {"fits": float(W[:, 0, k].mean()), "misfit": float(W[:, 1, k].mean()), "misfit_minus_fits": float(diff.mean()), "interval": interval(diff[pick].mean(1))}
        swap["teams"] = len(W)
        swap["paired_slots"] = paired_slots
    return swap


def analyse(d, logp, model, ARCHETYPES, draws):
    """Every measure for one family of archetypes that exclude each other."""
    rows, names, dex, K = d["rows"], d["species"], d["facts"], len(ARCHETYPES)
    present_groups = tuple(g for g in (*PLANS, *STYLES, "no_archetype") if any(t["archetype"] == g for t in d["human"]))
    base, rng, rng_none = dict(names), np.random.default_rng(706), np.random.default_rng(707)
    L, bases = by_species(logp.astype(float), names)
    at = {b: i for i, b in enumerate(bases)}
    final, fits, gap_fit = _partner_masks(dex, names, bases)
    mask = lambda species: np.array([b not in {base.get(s, s) for s in species} for b in bases])
    cell: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for i, r in enumerate(rows):
        cell[r["team"], r["edit"]].append(i)
    human = d["human"]
    T = [t["id"] for t in human]
    group = np.array([t["archetype"] for t in human])
    first = {t: cell[t, "original"][0] for t in T}
    keep = {t: mask(rows[first[t]]["species"]) for t in T}
    mean_log = np.array([L[[first[t], *cell[t, "pokemon_order"]]].mean(0) for t in T])                  # order of the five averaged out
    mean_p = np.array([np.exp(L[[first[t], *cell[t, "pokemon_order"]]]).mean(0) for t in T])
    Z = np.where(np.array([keep[t] for t in T]), mean_log, np.nan)
    usual = np.nanmean([np.nanmean(Z[group == g], 0) for g in present_groups], 0)                      # each Pokemon's usual score
    Z = Z - usual
    lean = lambda row, f: float(np.nanmean(row[f]) - np.nanmean(row[final & ~f]))                      # partners against everyone else
    S = np.array([[lean(row, fits[g]) for g in ARCHETYPES] for row in Z])
    main_ = np.isin(group, ARCHETYPES)
    lab = np.array([ARCHETYPES.index(g) if g in ARCHETYPES else -1 for g in group])

    def lifts(s_mat, y_lbl):
        return np.array([s_mat[y_lbl == k, k].mean() - np.mean([s_mat[y_lbl == j, k].mean() for j in range(K) if j != k]) for k in range(K)])

    s, y = S[main_], lab[main_]
    obs = lifts(s, y)
    null = np.array([lifts(s, rng.permutation(y)) for _ in range(draws)])
    members = [np.flatnonzero(y == k) for k in range(K)]
    boot = np.array([lifts(s[idx := np.concatenate([rng.choice(m, len(m)) for m in members])], y[idx]) for _ in range(draws)])
    lift_out: dict[str, Any] = {
        "mean": float(obs.mean()), "interval": interval(boot.mean(1)), "p": float((1 + (null.mean(1) >= obs.mean()).sum()) / (1 + draws)),
    }
    none = S[group == "no_archetype"]
    for k, g in enumerate(ARCHETYPES):
        mine = S[group == g, k]
        lift_out[g] = {
            "lift": float(obs[k]), "interval": interval(boot[:, k]), "p": float((1 + (null[:, k] >= obs[k]).sum()) / (1 + draws)), "partners": int(fits[g].sum()),
            "over_no_archetype": {"lift": float(mine.mean() - none[:, k].mean()), "interval": interval([rng_none.choice(mine, len(mine)).mean() - rng_none.choice(none[:, k], len(none)).mean() for _ in range(draws)])},
        }
    matrix = {g: {h: float(S[group == g, k].mean()) for k, h in enumerate(ARCHETYPES)} for g in present_groups}
    ids = np.flatnonzero(main_)
    between, mi = _between_and_mi(ids, y, K, T, mean_p, keep, rows, first, base, members, draws, rng)
    moved = lambda t, e: float(np.mean([shift(np.exp(L[i]), np.exp(L[first[t]]), keep[t]) for i in cell[t, e]]))
    edits = {e: float(np.mean([moved(t, e) for t in T])) for e in ("move_order", "pokemon_order")}
    swap = _paired_swaps(T, group, ARCHETYPES, cell, rows, L, first, keep, mask, lean, fits, draws, rng)
    hidden = [at[base.get(placebo.name(t["blocks"][5]), placebo.name(t["blocks"][5]))] for t in human]
    own = np.array([Z[i, c] - np.nanmean(np.delete(Z[:, c], i)) for i, c in enumerate(hidden)])
    own = own[np.isfinite(own)]
    human_sixth = {"lift": float(own.mean()), "interval": interval(own[rng.integers(0, len(own), (draws, len(own)))].mean(1)), "teams": len(own)}
    gaps: dict[str, dict[str, Any]] = {}
    for g, f in gap_fit.items():
        has = np.array([t[g] for t in human])
        v = np.array([lean(r, f) for r in Z])
        pool = group != "trick_room" if g == "no_speed_control" else np.ones(len(v), bool)
        A_, B_ = v[has & pool], v[~has & pool]
        if min(len(A_), len(B_)) >= 5:
            gaps[g] = {"lift": float(A_.mean() - B_.mean()), "interval": interval([rng.choice(A_, len(A_)).mean() - rng.choice(B_, len(B_)).mean() for _ in range(draws)]), "teams_with": len(A_), "teams_without": len(B_)}
    tops = {g: collections.Counter(bases[int(np.argmax(np.where(keep[T[i]], mean_p[i], 0.0)))] for i in np.flatnonzero(group == g)).most_common(4) for g in present_groups}
    return {"model": model, "format": d["format"], "teams": {g: int((group == g).sum()) for g in present_groups}, "partner_lift": lift_out, "lean_matrix": matrix, "between_teams": between, "information": mi,
            "placebo_shift": edits, "swap": swap, "human_sixth": human_sixth, "gaps": gaps, "top_picks": tops}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("count")
    c.add_argument("--more", action="store_true", help="also sort into the follow-up's groups")
    c.set_defaults(run=count)
    b = sub.add_parser("build")
    b.set_defaults(run=build)
    b.add_argument("--format", choices=placebo.FORMATS, required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=706)
    b.add_argument("--more", action="store_true", help="the follow-up: Tailwind, Psychic Terrain, hyper offense, balance and teams with none of these")
    b.add_argument("--teams", type=int, default=20, help="most teams per archetype")
    b.add_argument("--repeats", type=int, default=8, help="shuffles per placebo")
    b.add_argument("--swaps", type=int, default=4, help="one-Pokemon swaps of each kind per team")
    r = sub.add_parser("report")
    r.set_defaults(run=report)
    r.add_argument("--stimuli", nargs="+", required=True, help="the first file, then the follow-up's")
    r.add_argument("--scores", nargs="+", required=True, help="one per stimuli file")
    r.add_argument("--out", required=True)
    r.add_argument("--draws", type=int, default=5000, help="label shuffles and resamples")
    a = p.parse_args()
    a.run(a)
