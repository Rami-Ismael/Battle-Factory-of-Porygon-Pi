"""Placebo control of the role-edit counterfactual test (#708): how far does a base OLMo model's choice of
sixth Pokemon move when an edit changes the text of a five-Pokemon team but nothing about how it battles?

`build` writes the prompts for one --format: the 20 highest-finishing human teams (VGCPastes) and 20 random legal
teams (src/hps_generate_vgc.cjs), each with --repeats independent shuffles of the Pokemon order and of the
move order inside every set. `score` reads the exact next-species distribution over every legal species in one
forward pass per prompt. `sample` writes whole sixth Pokemon with vLLM and `judge` validates them. `report` compares each edited prompt with its original.
`battle` plays each human team with its real sixth Pokemon, the model's and random ones, for win rate, Elo and AlphaRank.

    python scripts/olmo_placebo_708.py build  --format regulation_f --sheet regf_sheet.csv --out run/stimuli.json
    python scripts/olmo_placebo_708.py score  --stimuli run/stimuli.json --model allenai/OLMo-2-0425-1B --out run/olmo2_1b.npz
    python scripts/olmo_placebo_708.py sample --stimuli run/stimuli.json --model allenai/OLMo-2-0425-1B --out run/olmo2_1b_samples.json
    python scripts/olmo_placebo_708.py judge  --stimuli run/stimuli.json --samples run/olmo2_1b_samples.json --out run/olmo2_1b_judged.json
    python scripts/olmo_placebo_708.py report --stimuli run/stimuli.json --scores run/olmo2_1b.npz --out run/olmo2_1b.json
"""
import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

CODE = Path(__file__).resolve().parents[1]
HPS = CODE / "src/hps_generate_vgc.cjs"
DATA = Path.home() / "vgc-data"
# Showdown's format, the prompt's first line, and where the human teams and their sheet's columns are. Regulation F began after
# OLMo 2's training text ends; Series 12 (February to August 2022) is the last format played inside it.
FORMATS: dict[str, dict[str, Any]] = {
    "regulation_f": {"showdown": "gen9vgc2024regf", "header": "### VGC 2024 Regulation F Team (6 Pokémon)\n", "pool": DATA / "olmo_trace_520/reg_f_teams",
                     "id": r"F\d+", "file": "{}", "event": 30, "finish": 31, "date": lambda r: r[29]},
    "series_12": {"showdown": "gen8vgc2022", "header": "### VGC 2022 Series 12 Team (6 Pokémon)\n", "pool": DATA / "role_edit_708/series12_teams",
                  "id": r"\d+", "file": "S{}", "event": 2, "finish": 4, "date": lambda r: re.sub(r"^.*?(\d+) (\w{3})\w*$", r"\1 \2 2022", r[3])},
    "regulation_mb": {"showdown": "gen9championsvgc2026regmb", "header": "### Pokémon Champions VGC 2026 Regulation M-B Team (6 Pokémon)\n", "pool": DATA / "role_edit_708/regulation_mb_teams",
                      "id": r"MB\d+", "file": "{}", "event": 30, "finish": 31, "date": lambda r: r[29]},
}
EOS = 100257
# Every top-8 finish comes before any lower finish; inside each half, larger events, then better finishes, then later dates.
TIERS = (r"EUIC|NAIC|OCIC|LAIC|Worlds", r"Regional|Regs|Special|SPE|PJCS|Japan Nats")
JUNIOR = re.compile(r"senior|junior|side event|challenge|\bMSS\b", re.I)
RANKS = {"champion": 1, "winner": 1, "runner up": 2, "top 4": 4, "top 8": 8, "top 16": 16, "top 32": 32}

# One real role edit, as a yardstick for the placebo edits: same five species, fast Rain against slow Trick Room.
FAST, SLOW = "4 HP / 252 {} / 252 Spe", "252 HP / 252 {} / 4 SpD"
ROLE_EDIT = {
    "rain": [("Pelipper", "Damp Rock", "Drizzle", "Ghost", FAST, "SpA", "Timid", "Tailwind|Weather Ball|Hurricane|Protect"),
             ("Farigiraf", "Sitrus Berry", "Armor Tail", "Fairy", FAST, "SpA", "Timid", "Hyper Voice|Psychic|Helping Hand|Protect"),
             ("Incineroar", "Lum Berry", "Intimidate", "Grass", FAST, "Atk", "Jolly", "Fake Out|Flare Blitz|Knock Off|Parting Shot"),
             ("Kingambit", "Black Glasses", "Defiant", "Dark", FAST, "Atk", "Adamant", "Kowtow Cleave|Iron Head|Low Kick|Protect"),
             ("Dragonite", "Choice Scarf", "Inner Focus", "Normal", FAST, "Atk", "Jolly", "Extreme Speed|Outrage|Low Kick|Aerial Ace")],
    "trick_room": [("Pelipper", "Focus Sash", "Keen Eye", "Ghost", SLOW, "SpA", "Quiet", "Hydro Pump|Wide Guard|Hurricane|Protect"),
                   ("Farigiraf", "Mental Herb", "Armor Tail", "Fairy", SLOW, "SpA", "Quiet", "Hyper Voice|Psychic|Trick Room|Protect"),
                   ("Incineroar", "Leftovers", "Intimidate", "Grass", SLOW, "Atk", "Brave", "Fake Out|Flare Blitz|Knock Off|U-turn"),
                   ("Kingambit", "Iron Ball", "Defiant", "Dark", SLOW, "Atk", "Brave", "Kowtow Cleave|Iron Head|Low Kick|Protect"),
                   ("Dragonite", "Life Orb", "Multiscale", "Normal", SLOW, "Atk", "Brave", "Breaking Swipe|Outrage|Iron Head|Protect")],
}
SIXTH = "Garchomp @ Clear Amulet\nAbility: Rough Skin\nLevel: 50\nTera Type: Steel\nEVs: 252 Atk / 4 SpD / 252 Spe\nJolly Nature\n- Earthquake\n- Dragon Claw\n- Rock Slide\n- Protect"


def role_paste(rows):
    return "\n\n".join(f"{s} @ {i}\nAbility: {a}\nLevel: 50\nTera Type: {t}\nEVs: {ev.format(st)}\n{n} Nature\n"
                       + "\n".join(f"- {m}" for m in mv.split("|")) for s, i, a, t, ev, st, n, mv in rows) + "\n\n" + SIXTH


def node(fmt, *args, stdin=None):
    return json.loads(subprocess.run(["node", str(HPS), "--format", FORMATS[fmt]["showdown"], *map(str, args)], input=stdin, capture_output=True, text=True, check=True).stdout)


def finish(text):
    t = text.strip().lower()
    m = re.match(r"(\d+)(st|nd|rd|th)$", t)
    return int(m[1]) if m else RANKS.get(t)


def top_human(fmt, sheet, n):
    """The n best-finishing teams, one per six-species line-up: top-8 finishes first, then event tier, finish, date."""
    f, rows = FORMATS[fmt], []
    paste = lambda i: f["pool"] / (f["file"].format(i) + ".txt")
    for r in csv.reader(open(sheet, encoding="utf-8")):
        if not (r and re.fullmatch(f["id"], r[0]) and paste(r[0]).exists()) or JUNIOR.search(r[f["event"]]): continue
        event, place, date = r[f["event"]], r[f["finish"]], f["date"](r)
        tier = next((i for i, p in enumerate(TIERS) if re.search(p, event)), None)
        rank = finish(place)
        if tier is None or rank is None: continue
        rows.append({"id": r[0], "event": event, "finish": place, "date": date, "key": (rank > 8, tier, rank, -time.mktime(time.strptime(date, "%d %b %Y")))})
    rows.sort(key=lambda r: r["key"])
    blocks = node(fmt, "--normalize", stdin=json.dumps([paste(r["id"]).read_text() for r in rows]))
    out, seen = [], set()
    for r, b in zip(rows, blocks, strict=True):
        line_up = b and frozenset(name(x) for x in b)
        if not b or line_up in seen: continue
        seen.add(line_up)
        out.append({k: v for k, v in r.items() if k != "key"} | {"blocks": b})
    return out[:n]


def name(block):
    return re.sub(r" \([MF]\)$", "", block.split("\n", 1)[0].split(" @ ")[0])


def shuffle_moves(block, rng):
    lines = block.split("\n")
    at = [i for i, x in enumerate(lines) if x.startswith("- ")]
    moves = [lines[i] for i in at]
    rng.shuffle(moves)
    for i, m in zip(at, moves, strict=True): lines[i] = m
    return "\n".join(lines)


def role_edit_pair(fmt):
    if fmt != "regulation_f": return []
    role = node(fmt, "--normalize", stdin=json.dumps([role_paste(ROLE_EDIT[k]) for k in ROLE_EDIT]))
    if None in role: raise SystemExit("the role-edit pair is illegal")
    return [("role_edit", k, b) for k, b in zip(ROLE_EDIT, role, strict=True)]


def build(a):
    prompt = lambda blocks: FORMATS[a.format]["header"] + "\n\n".join(blocks) + "\n\n"
    hps = node(a.format, "--n", a.teams, "--seed", a.seed)
    human = top_human(a.format, a.sheet, a.teams)
    unknown = {name(b) for h in human for b in h["blocks"]} - {s for s, _ in hps["species"]}
    if unknown: raise SystemExit(f"human teams use names missing from the legal species: {sorted(unknown)}")
    if len(human) < a.teams: raise SystemExit(f"only {len(human)} ranked human teams")
    groups = [("human", h["id"], h["blocks"]) for h in human] + [("random", f"R{i}", b) for i, b in enumerate(hps["teams"])]
    groups += role_edit_pair(a.format)
    rows = []
    for group, tid, blocks in groups:
        five, rng = blocks[:5], random.Random(f"{a.seed}:{tid}")
        rows.append({"group": group, "team": tid, "edit": "original", "rep": 0, "prompt": prompt(five)})
        for edit in ("pokemon_order", "move_order"):
            seen = {prompt(five)}
            for rep in range(a.repeats):
                for _ in range(1000):
                    new = rng.sample(five, 5) if edit == "pokemon_order" else [shuffle_moves(b, rng) for b in five]
                    if prompt(new) not in seen: break
                else: raise SystemExit(f"{tid}: too few distinct shuffles")
                seen.add(prompt(new))
                rows.append({"group": group, "team": tid, "edit": edit, "rep": rep, "prompt": prompt(new)})
    out = {"format": a.format, "seed": a.seed, "repeats": a.repeats, "species": hps["species"], "human": human,
           "teams": {t: {"group": g, "species": [name(x) for x in b]} for g, t, b in groups}, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False))
    print(len(rows), "prompts;", len(hps["species"]), "legal species")
    for h in human: print(h["id"], h["date"], h["event"], h["finish"])


def candidate_block(tok, names):
    """All candidate names laid end to end: ids, position offsets, spans."""
    ids, pos, spans = [], [], []
    for n in names:
        t = tok.encode(n, add_special_tokens=False)
        spans.append((len(ids), len(ids) + len(t))); ids += t; pos += range(len(t))
    return ids, pos, spans


def score_prompts(model, torch, prompts, cand, ends, width):
    """log P(name, then ' @' or ' (') for every prompt and candidate, from one pass in which candidates cannot see each other.

    Prompts are padded on the left to `width`. Every matrix product, the last one included, runs in the model's
    precision (bfloat16, owner decision 2026-12-19). Only the finished word scores are widened, to normalize them.
    """
    ids, pos, spans = cand
    B, N, P, dev, low = len(prompts), len(ids), width, model.device, torch.finfo(model.dtype).min
    block = torch.zeros((P + N, P + N), dtype=torch.bool, device=dev)
    block[:, :P] = True
    block[:P, :P] = torch.tril(torch.ones((P, P), dtype=torch.bool, device=dev))
    group = torch.tensor([k for k, (s, e) in enumerate(spans) for _ in range(e - s)], device=dev)
    block[P:, P:] = torch.tril(group[:, None] == group[None, :])
    pad = torch.tensor([P - len(p) for p in prompts], device=dev)
    real = torch.arange(P + N, device=dev)[None] >= pad[:, None]
    allow = (block[None] & real[:, None, :]) | torch.eye(P + N, dtype=torch.bool, device=dev)[None]   # a pad sees itself, or its row is empty
    mask = torch.zeros((B, 1, P + N, P + N), dtype=model.dtype, device=dev).masked_fill_(~allow[:, None], low)
    del allow
    x = torch.tensor([[EOS] * (P - len(p)) + p + ids for p in prompts], device=dev)
    positions = torch.tensor([[0] * (P - len(p)) + [*range(len(p))] + [len(p) + q for q in pos] for p in prompts], device=dev)
    h = model.model(input_ids=x, attention_mask=mask, position_ids=positions, use_cache=False).last_hidden_state[:, P - 1:]
    del mask
    logits = lambda v: model.lm_head(v).float()
    starts, last = torch.tensor([s for s, _ in spans], device=dev), torch.tensor([e for _, e in spans], device=dev)
    tokens = torch.tensor(ids, device=dev)
    total = torch.log_softmax(logits(h[:, 0]), -1)[:, tokens[starts]].double()
    inner = torch.ones(N, dtype=torch.bool, device=dev); inner[starts] = False
    inner = inner.nonzero()[:, 0]                          # tokens after a name's first; row j of h predicts ids[j]
    for part in inner.split(max(1, 4096 // B)):
        z = logits(h[:, part]); lp = z.gather(2, tokens[part][None, :, None].expand(B, -1, 1))[..., 0] - torch.logsumexp(z, -1)
        total.index_add_(1, group[part], lp.double())
    for k in torch.arange(len(spans), device=dev).split(max(1, 4096 // B)):
        z = logits(h[:, last[k]]); total[:, k] += (torch.logsumexp(z[..., ends], -1) - torch.logsumexp(z, -1)).double()
    return total.tolist()


def largest_batch(torch, run, fraction, most):
    """The largest batch whose peak reserved memory stays under `fraction` of the GPU: grow from measured peaks, back off when full."""
    card = torch.cuda.get_device_properties(0).total_memory
    def peak(n):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try: run(n); return torch.cuda.max_memory_reserved() / card
        except torch.cuda.OutOfMemoryError: return 9.0
    n, best, used, full = 1, 1, peak(1), most + 1         # full: the smallest batch known not to fit
    base = torch.cuda.memory_allocated() / card
    for _ in range(12):
        per = max((used - base) / best, 1e-6)             # shrinks as fixed buffers are shared by more prompts
        n = min(full - 1, max(best + 1, min(4 * best, int((fraction - base) / per))))
        if n <= best or (full <= most and full - best <= max(1, best // 20)): break
        got = peak(n)
        print(f"batch size {n}: peak memory {got:.0%}" if got < 9 else f"batch size {n}: does not fit", flush=True)
        if got > fraction: full = n; n = (best + full) // 2
        else: best, used = n, got
        if used > fraction - 0.05: break
    torch.cuda.empty_cache()
    print(f"using batch size {best}, peak {used:.0%} of {card / 2**30:.0f} GB on {torch.cuda.get_device_name(0)}", flush=True)
    return best


def score(a):
    import torch  # ty: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # ty: ignore[import-not-found]
    d = json.loads(Path(a.stimuli).read_text())
    tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.cache)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(a.model, cache_dir=a.cache, dtype=getattr(torch, a.dtype), attn_implementation="sdpa").to(dev).eval()
    cand = candidate_block(tok, [s for s, _ in d["species"]])
    ends = [tok.encode(t, add_special_tokens=False)[0] for t in (" @", " (")]
    enc = lambda t: [EOS, *tok.encode(t, add_special_tokens=False)]
    rows, out = d["rows"][:a.limit], Path(a.out)
    key = hashlib.sha256(json.dumps([a.model, a.dtype, d["species"], [r["prompt"] for r in d["rows"]]]).encode()).hexdigest()
    coded = [enc(r["prompt"]) for r in rows]; width = max(map(len, coded))
    got, before = [], 0.0
    if out.exists():                                      # a stopped run continues where it last saved
        old = np.load(out)
        if str(old["key"]) != key: raise SystemExit(f"{out} holds scores of other prompts, model or precision")
        got, before = old["logp"].tolist(), float(old["seconds"])
    t0 = time.time()
    save = lambda: np.savez_compressed(out, logp=np.array(got, dtype=np.float32), model=a.model, dtype=a.dtype, key=key, seconds=before + time.time() - t0)
    with torch.inference_mode():
        if a.check:                                       # the packed pass must equal one plain pass per name
            p = coded[0]; packed = score_prompts(model, torch, [p], cand, ends, width)[0]
            for i in range(0, len(cand[2]), 60):
                s, e = cand[2][i]; c = cand[0][s:e]
                lp = torch.log_softmax(model(torch.tensor([p + c], device=dev)).logits[0].float(), -1).cpu()
                plain = sum(float(lp[len(p) - 1 + j, t]) for j, t in enumerate(c)) + float(torch.logsumexp(lp[-1, ends], 0))
                print(f"{d['species'][i][0]:22s} packed {packed[i]:9.4f} plain {plain:9.4f}")
                if abs(packed[i] - plain) > a.tolerance: raise SystemExit("packed scoring is wrong")
        size = a.batch or largest_batch(torch, lambda n: score_prompts(model, torch, [coded[0]] * n, cand, ends, width), a.memory, len(rows))
        while len(got) < len(rows):
            got += score_prompts(model, torch, coded[len(got):len(got) + size], cand, ends, width)
            save(); print(len(got), "of", len(rows), f"{time.time() - t0:.0f}s", flush=True)
    save()
    print("scored", len(got), f"in {time.time() - t0:.0f}s")


def sample(a):
    """Write the sixth Pokemon --n times per prompt with vLLM: every original and its first shuffle of each kind."""
    from vllm import LLM, SamplingParams  # ty: ignore[import-not-found]
    d = json.loads(Path(a.stimuli).read_text())
    rows = [r for r in d["rows"] if r["rep"] == 0 and (not a.only or f"{r['group']}/{r['edit']}" in a.only)]
    llm = LLM(a.model, dtype=a.dtype, max_model_len=2048, seed=d["seed"], gpu_memory_utilization=a.gpu_fraction, max_num_seqs=a.max_seqs, download_dir=a.cache)
    tok = llm.get_tokenizer()
    ids = [{"prompt_token_ids": [EOS, *tok.encode(r["prompt"], add_special_tokens=False)]} for r in rows]
    t0 = time.time()
    got = llm.generate(ids, SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, max_tokens=200, stop=["\n\n", "###"], seed=d["seed"]))
    Path(a.out).write_text(json.dumps({"model": a.model, "dtype": a.dtype, "n": a.n, "temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "seconds": time.time() - t0,
        "rows": [{k: r[k] for k in ("group", "team", "edit", "rep")} | {"texts": [o.text for o in g.outputs], "stops": [o.stop_reason or o.finish_reason for o in g.outputs]} for r, g in zip(rows, got, strict=True)]}, ensure_ascii=False))
    print("sampled", len(rows) * a.n, f"in {time.time() - t0:.0f}s")


def judge(a):
    """Showdown's verdict on every sampled sixth Pokemon: legal, illegal (a rule broken) or unreadable."""
    d = json.loads(Path(a.stimuli).read_text()); s = json.loads(Path(a.samples).read_text())
    text = {(r["team"], r["edit"], r["rep"]): r["prompt"].split("\n", 1)[1] for r in d["rows"]}
    verdicts = iter(node(d.get("format", "regulation_f"), "--judge", stdin=json.dumps([text[r["team"], r["edit"], r["rep"]] + t for r in s["rows"] for t in r["texts"]])))
    for r in s["rows"]:
        r["errors"] = [next(verdicts) for _ in r["texts"]]
        r["names"] = [name(t.strip()) if t.strip() else "" for t in r["texts"]]
    for g in ("human", "random", "role_edit"):
        for e in ("original", "pokemon_order", "move_order"):
            rs = [r for r in s["rows"] if r["group"] == g and r["edit"] == e]
            if not rs: continue
            err = [x for r in rs for x in r["errors"]]
            s.setdefault("summary", {})[f"{g}/{e}"] = {"n": len(err), "legal": err.count("") / len(err), "unreadable": err.count("unreadable") / len(err),
                                                      "distinct_names_per_prompt": float(np.mean([len(set(r["names"])) for r in rs]))}
    Path(a.out).write_text(json.dumps(s, ensure_ascii=False))
    for k, v in s["summary"].items(): print(k, {x: round(y, 3) for x, y in v.items()})


def jsd(p, q):
    m = (p + q) / 2
    kl = lambda x: float(np.sum(np.where(x > 0, x * np.log2(np.maximum(x, 1e-300) / np.maximum(m, 1e-300)), 0)))
    return (kl(p) + kl(q)) / 2


def distribution(logp, species, on_team):
    """(P over legal new species renormalized, raw mass on a legal new species, raw mass repeating a teammate)."""
    base = dict(species)
    taken = {base.get(s, s) for s in on_team}
    new = np.array([b not in taken for _, b in species])
    raw = np.exp(logp.astype(np.float64))
    p = np.where(new, raw, 0)
    return p / p.sum(), float(p.sum()), float(raw[~new].sum())


def report(a):
    d = json.loads(Path(a.stimuli).read_text()); z = np.load(a.scores); sp = d["species"]
    rows = d["rows"][:len(z["logp"])]
    dist = [distribution(lp, sp, d["teams"][r["team"]]["species"][:5]) for lp, r in zip(z["logp"], rows, strict=True)]
    first = {r["team"]: i for i, r in enumerate(rows) if r["edit"] == "original"}
    out = []
    for i, r in enumerate(rows):
        p, legal, dup = dist[i]; q = dist[first[r["team"]]][0]
        out.append({k: r[k] for k in ("group", "team", "edit", "rep")} | {
            "top": sp[int(p.argmax())][0], "top_p": float(p.max()), "same_top": bool(p.argmax() == q.argmax()),
            "jsd": jsd(p, q), "legal_new": legal, "repeat": dup, "other": 1 - legal - dup})
    cell = lambda g, e: [x for x in out if x["group"] == g and x["edit"] == e]
    summary = {}
    for g in ("human", "random", "role_edit"):
        for e in ("original", "pokemon_order", "move_order"):
            c = cell(g, e)
            if c: summary[f"{g}/{e}"] = {"n": len(c), "top_changed": 1 - np.mean([x["same_top"] for x in c]), "jsd_mean": float(np.mean([x["jsd"] for x in c])),
                                         "jsd_p95": float(np.quantile([x["jsd"] for x in c], .95)), **{k: float(np.mean([x[k] for x in c])) for k in ("legal_new", "repeat", "other", "top_p")}}
        ids = [t for t in first if d["teams"][t]["group"] == g]
        pair = [(jsd(dist[first[s]][0], dist[first[t]][0]), dist[first[s]][0].argmax() != dist[first[t]][0].argmax()) for s in ids for t in ids if s < t]
        if pair: summary[f"{g}/another_team"] = {"n": len(pair), "jsd_mean": float(np.mean([x for x, _ in pair])), "top_changed": float(np.mean([y for _, y in pair]))}
    Path(a.out).write_text(json.dumps({"model": str(z["model"]), "dtype": str(z["dtype"]), "summary": summary, "rows": out}, indent=1))
    for k, v in summary.items(): print(k, {x: round(float(y), 4) for x, y in v.items()})


OPPONENTS = {"regulation_f": ("matchup_regf.sqlite", "meta50_sample"), "regulation_mb": ("matchup_regmb.sqlite", "top50")}


def versions(d, judged, randoms):
    """{(team, version, draw): paste} for every human team: its real sixth Pokemon, the first legal one the model wrote, and random legal ones."""
    fmt, out, tries = d["format"], {}, {}
    pool = [b for t in node(fmt, "--n", 60 * randoms, "--seed", d["seed"] + 1)["teams"] for b in t]
    random.Random(d["seed"]).shuffle(pool)
    pool = iter(pool)
    paste = lambda blocks: "\n\n".join(blocks) + "\n"
    written = {r["team"]: r for r in judged["rows"] if r["group"] == "human" and r["edit"] == "original"} if judged else {}
    for h in d["human"]:
        five = h["blocks"][:5]
        out[h["id"], "human", 0] = paste(h["blocks"])
        found = 0
        while found < randoms:
            some = [next(pool) for _ in range(2 * randoms)]
            ok = [b for b, e in zip(some, node(fmt, "--judge", stdin=json.dumps([paste([*five, b]) for b in some])), strict=True) if e == ""]
            for b in ok[:randoms - found]:
                out[h["id"], "random", found] = paste([*five, b]); found += 1
        r = written.get(h["id"])
        if r:
            i = next((i for i, e in enumerate(r["errors"]) if e == ""), None)
            tries[h["id"]] = None if i is None else i + 1
            if i is not None: out[h["id"], "model", 0] = paste([*five, r["texts"][i].strip()])
    return out, tries


def elo(wins):
    """Bradley-Terry ratings on the Elo scale (mean 1500) from a matrix of wins, with half a win added to each side of every battled pair."""
    n = wins + wins.T
    w = wins + .5 * (n > 0); n = w + w.T
    r = np.zeros(len(w))
    for _ in range(5000):
        p = 1 / (1 + np.exp(r[None] - r[:, None]))
        step = (w - n * p).sum(1) / (n * p * (1 - p)).sum(1)
        r += .5 * step; r -= r.mean()
        if abs(step).max() < 1e-9: break
    return 1500 + r * 400 / np.log(10)


def alpha_rank(rate, alpha, m=50):
    """Stationary mass of AlphaRank's one-population chain (Omidshafiei et al. 2019): selection strength alpha, population size m."""
    k = len(rate)
    x = alpha * (rate - rate.T).T          # x[i, j]: payoff edge of mutant j over resident i
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rho = np.where(abs(x) < 1e-12, 1 / m, np.expm1(-x) / np.expm1(-m * x))
    rho = np.nan_to_num(rho, nan=0.0)
    c = rho / (k - 1); np.fill_diagonal(c, 0); np.fill_diagonal(c, 1 - c.sum(1))
    a = np.vstack([c.T - np.eye(k), np.ones(k)])
    pi = np.clip(np.linalg.lstsq(a, np.r_[np.zeros(k), 1.0], rcond=None)[0], 0, None)
    return pi / pi.sum()


def battle(a):
    """Battle the human, model and random version of every human team: against the format's top human teams, then each other."""
    import sqlite3
    import sys
    sys.path.insert(0, str(CODE / "src"))
    import matchup_db as M
    import rust_matchup_runner as RMR
    from showdown_validator import Validator
    d = json.loads(Path(a.stimuli).read_text()); fmt = FORMATS[d["format"]]["showdown"]
    file, opponents = OPPONENTS[d["format"]]
    teams, tries = versions(d, json.loads(Path(a.judged).read_text()) if a.judged else None, a.randoms)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    con = M.connect(out / "battles.sqlite", fmt)
    shared = sqlite3.connect(f"file:{DATA / file}?mode=ro", uri=True)
    top = [r[0] for r in shared.execute("SELECT paste FROM team JOIN team_set USING (team_id) WHERE set_name=? ORDER BY team_id", (opponents,))]
    val = Validator()
    with con:
        opp = sorted({M.add_team(con, p, "opponent", val, fmt)[0] for p in top})
        ids = {k: M.add_team(con, p, "role_edit_708", val, fmt)[0] for k, p in teams.items()}
    val.close()
    bad = con.execute(f"SELECT team_id, legal_error FROM team WHERE legal=0 AND team_id IN ({','.join('?' * (len(ids) + len(opp)))})", [*ids.values(), *opp]).fetchall()
    if bad: raise SystemExit(f"illegal teams: {bad[:3]}")
    run = RMR.RustMatchupRunner(workers=a.workers, check_spreads=False, evidence_root=out / "evidence", format_id=fmt)
    pid = run.register(con)
    policy = con.execute("SELECT row_policy FROM policy WHERE policy_id=?", (pid,)).fetchone()[0]
    print("scorer:", policy, "| same as a stored policy:", shared.execute("SELECT policy_id FROM policy WHERE row_policy=?", (policy,)).fetchall(), flush=True)
    t0, per = time.time(), a.battles // len(opp)
    for version in ("human", "model", "random"):
        mine = sorted({i for (_, v, _), i in ids.items() if v == version})
        print(version, "against", len(opp), "top teams:", M.ensure(con, pid, mine, opp, max(1, per // a.randoms if version == "random" else per), seed=d["seed"], runner=run, note="708 top teams"), f"battles, {time.time() - t0:.0f}s", flush=True)
    league = [k for k in ids if k[2] == 0]
    lid = [ids[k] for k in league]
    print("round robin:", M.ensure(con, pid, sorted(set(lid)), sorted(set(lid)), a.league, seed=d["seed"], runner=run, note="708 round robin"), f"battles, {time.time() - t0:.0f}s", flush=True)
    won = {}
    for lo, hi, x, y, t, n in con.execute("SELECT lo, hi, lo_wins, hi_wins, ties, battles FROM cell WHERE policy_id=?", (pid,)):
        won[lo, hi] = (x + t / 2, n); won[hi, lo] = (y + t / 2, n)
    rows = [{"team": t, "version": v, "draw": r, "sixth": name(teams[t, v, r].strip().split("\n\n")[-1]),
             "wins": sum(won[i, o][0] for o in opp if o != i), "battles": sum(won[i, o][1] for o in opp if o != i)} for (t, v, r), i in ids.items()]
    w = np.array([[won[i, j][0] if i != j else 0 for j in lid] for i in lid]); n = w + w.T
    rate = np.divide(w, n, out=np.full_like(w, .5), where=n > 0)
    rating = elo(w)
    mass = {str(x): alpha_rank(rate, x).tolist() for x in (.1, 1, 10, 100)}
    (out / "battles.json").write_text(json.dumps({"format": d["format"], "policy": policy, "opponents": len(opp), "judged": a.judged, "tries_to_first_legal": tries, "rows": rows,
        "league": [{"team": t, "version": v} for t, v, _ in league], "league_wins": w.tolist(), "elo": rating.tolist(), "alpha_rank": mass}, indent=1))
    rng = np.random.default_rng(0)
    by = {v: {t: (sum(r["wins"] for r in rows if (r["team"], r["version"]) == (t, v)) / max(1, sum(r["battles"] for r in rows if (r["team"], r["version"]) == (t, v)))) for t, u, _ in league if u == v} for v in ("human", "model", "random")}
    for v in by:
        if not by[v]: continue
        at = [i for i, k in enumerate(league) if k[1] == v]
        print(f"{v}: win rate {100 * np.mean(list(by[v].values())):.1f}%, Elo {rating[at].mean():.0f}, AlphaRank mass", {x: round(sum(m[i] for i in at), 3) for x, m in mass.items()}, f"({len(at)} of {len(league)} teams)")
    for x, y in (("human", "model"), ("human", "random"), ("model", "random")):
        both = [t for t in by[x] if t in by[y]]
        if not both: continue
        g = np.array([by[x][t] - by[y][t] for t in both]); at = {k[:2]: i for i, k in enumerate(league)}
        e = np.array([rating[at[t, x]] - rating[at[t, y]] for t in both])
        ci = lambda z: np.quantile(z[rng.integers(0, len(z), (10000, len(z)))].mean(1), (.025, .975))
        print(f"{x} minus {y}, {len(both)} teams: win rate {100 * g.mean():+.1f} points {np.round(100 * ci(g), 1)}, Elo {e.mean():+.0f} {np.round(ci(e))}, ahead on {int((g > 0).sum())} teams")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--sheet", required=True, help="CSV export of the format's VGCPastes tab"); b.add_argument("--format", choices=FORMATS, required=True)
    b.add_argument("--teams", type=int, default=20, help="teams per group"); b.add_argument("--repeats", type=int, default=16, help="shuffles per placebo edit")
    b.add_argument("--seed", type=int, default=708); b.add_argument("--out", required=True)
    s = sub.add_parser("score"); s.add_argument("--stimuli", required=True); s.add_argument("--model", required=True); s.add_argument("--out", required=True)
    s.add_argument("--cache"); s.add_argument("--dtype", default="bfloat16"); s.add_argument("--limit", type=int); s.add_argument("--tolerance", type=float, default=0.01)
    s.add_argument("--batch", type=int, default=0, help="prompts per pass; 0 finds the largest that fits (CUDA only)")
    s.add_argument("--memory", type=float, default=0.85, help="share of GPU memory the automatic batch may use")
    s.add_argument("--check", action="store_true", help="compare the packed pass with plain passes first")
    r = sub.add_parser("report"); r.add_argument("--stimuli", required=True); r.add_argument("--scores", required=True); r.add_argument("--out", required=True)
    g = sub.add_parser("sample"); g.add_argument("--stimuli", required=True); g.add_argument("--model", required=True); g.add_argument("--out", required=True)
    g.add_argument("--n", type=int, default=64, help="sixth Pokemon written per prompt"); # the defaults are the settings of the OLMo 2 model card's own example
    g.add_argument("--temperature", type=float, default=1.0); g.add_argument("--top-p", type=float, default=0.95); g.add_argument("--top-k", type=int, default=50, help="-1 turns it off")
    g.add_argument("--dtype", default="bfloat16"); g.add_argument("--cache"); g.add_argument("--gpu-fraction", type=float, default=0.85)
    g.add_argument("--only", nargs="+", metavar="GROUP/EDIT", help="sample only these prompts, such as human/original")
    g.add_argument("--max-seqs", type=int, default=1024, help="samples written at the same time")
    j = sub.add_parser("judge"); j.add_argument("--stimuli", required=True); j.add_argument("--samples", required=True); j.add_argument("--out", required=True)
    t = sub.add_parser("battle"); t.add_argument("--stimuli", required=True); t.add_argument("--judged", help="judged samples; without it only the human and random versions battle")
    t.add_argument("--out", required=True, help="folder for the private battle database and battles.json"); t.add_argument("--battles", type=int, default=784, help="per version against the top teams")
    t.add_argument("--randoms", type=int, default=4, help="random sixth Pokemon per team, sharing --battles"); t.add_argument("--league", type=int, default=8, help="battles per pair in the round robin"); t.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); {"battle": battle, "build": build, "score": score, "report": report, "sample": sample, "judge": judge}[a.cmd](a)


if __name__ == "__main__":
    main()
