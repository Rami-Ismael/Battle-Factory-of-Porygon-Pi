"""Build the Probe 1A figure for issue #524: index.html, the animated page, and storyboard.html, its still for the issue.

    python3 artifacts/olmo-probe-1a-524/build.py

Reads artifacts/olmo-checkpoint-sweep-521/sweep_summary.json (35 OLMo 2 and OLMo 3 snapshots scored on three sets of
250 Pokémon Showdown team pastes), artifacts/olmo-infinigram-trace-520/trace_summary.json (exact pretraining-corpus
counts of the paste markers) and worked_example.json beside this file (one real paste per set, its exact dolma2 tokens
and its measured per-paste scores, for the "how the scorer works" section) and team_completion_demo.json beside it (team
F385's five visible Pokémon and OLMo 3 7B's real Probe 2A slot 6 at seven checkpoints, checked against the sweep). The
walkthrough's Pokémon sprites are the unmodified PokeAPI PNGs from notes/Blog/visuals/search-loop/sprites/, embedded as data
URIs and sized in CSS. Every
number on either page comes from those four files or is arithmetic on them, done here; the narrative sentences are formatted from the same values. figure.js holds the chart builders both pages share
and is inlined into each, so the built pages are self-contained. The output is deterministic: running the build twice
writes byte-identical files. render_preview.py then turns the built pages into the issue's PNGs and GIF.
"""
import base64
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
SWEEP = ROOT / "artifacts/olmo-checkpoint-sweep-521/sweep_summary.json"
TRACE = ROOT / "artifacts/olmo-infinigram-trace-520/trace_summary.json"
SWEEP_REL = SWEEP.relative_to(ROOT).as_posix()
TRACE_REL = TRACE.relative_to(ROOT).as_posix()
WORKED = HERE / "worked_example.json"
WORKED_REL = WORKED.relative_to(ROOT).as_posix()
DEMO = HERE / "team_completion_demo.json"
DEMO_REL = DEMO.relative_to(ROOT).as_posix()
# Sprite store: unmodified 96x96 PokeAPI PNGs, embedded byte for byte and sized in CSS (.claude/skills/verify-sprites).
SPRITE_DIR = ROOT / "notes" / "Blog" / "visuals" / "search-loop" / "sprites"
ITEM_DIR = ROOT / "notes" / "Blog" / "visuals" / "item-sprites"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
VISIBLE_SPRITES = {"Metagross": "metagross", "Chien-Pao": "chienpao", "Dragonite": "dragonite", "Flutter Mane": "fluttermane",
                   "Amoonguss": "amoonguss"}
# Slot 6 species OLMo 3 7B generated at each checkpoint; None where step 0 emits no Pokémon at all.
STEP_SPRITES = {"0B": None, "50B": "rhydon", "500B": "glaceon", "1,000B": "gyarados", "3,000B": "rillaboom", "5,930B": "landorus",
                "6,080B": "rillaboom"}

# Reader names and colors (display constants, not measurements). Colors follow code/scripts/olmo_sweep_521_figures.py.
MODELS = [
    {"id": "olmo2_1b", "name": "OLMo 2 1B", "short": "2·1B", "cutoff": "Dec 2023", "dark": "#94a3b8", "light": "#475569"},
    {"id": "olmo2_7b", "name": "OLMo 2 7B", "short": "2·7B", "cutoff": "Dec 2023", "dark": "#60a5fa", "light": "#1d4ed8"},
    {"id": "olmo2_13b", "name": "OLMo 2 13B", "short": "2·13B", "cutoff": "Dec 2023", "dark": "#c084fc", "light": "#6d28d9"},
    {"id": "olmo2_32b", "name": "OLMo 2 32B", "short": "2·32B", "cutoff": "Dec 2023", "dark": "#f87171", "light": "#b91c1c"},
    {"id": "olmo3_7b", "name": "OLMo 3 7B", "short": "3·7B", "cutoff": "Dec 2024", "dark": "#2dd4bf", "light": "#0f766e"},
]
CORPORA = [
    {"id": "regf_ev", "name": "Regulation F EV pastes", "short": "Reg F EV",
         "about": "VGC 2024 Regulation F Showdown pastes with EVs and Tera Types (pre-cutoff format)"},
    {"id": "regf_notera", "name": "Tera-stripped Regulation F pastes", "short": "Tera-stripped",
         "about": "the same 250 Regulation F pastes with every Tera Type: line removed"},
    {"id": "regmb_control", "name": "Regulation M-B control pastes", "short": "Reg M-B",
         "about": "Pokémon Champions Regulation M-B pastes with Stat Points, a format released after both cutoffs"},
]
KIND_ORDER = {"stage1": 0, "anneal": 1, "final": 2}
# Narrative stops of the token scrubber: (label, nominal cumulative tokens in billions).
MILESTONES = [("0B", 0), ("50B", 50), ("500B", 500), ("1,000B", 1000), ("3,000B", 3000), ("5,930B Stage 1 peak", 5930),
              ("6,357B final", 6357)]
# Snapshots the worked example can switch between: (checkpoint key, selector label, phrase for "... for MODEL at PHRASE").
HOW_SNAPSHOTS = [
    ("olmo3_7b__stage1-step0", "0B", "step 0"),
    ("olmo3_7b__stage1-step12000", "50B", "50B tokens"),
    ("olmo3_7b__stage1-step1413814", "5,930B Stage 1", "the Stage 1 end after 5,930B tokens"),
    ("olmo3_7b__main", "Final", "the final checkpoint"),
    ("olmo2_7b__main", "Final", "the final checkpoint"),
    ("olmo2_32b__main", "Final", "the final checkpoint"),
]
HOW_DEFAULT = 3  # OLMo 3 7B final
DETAIL = {"bpb": [0.55, 1.35], "tokens_min": 20.0, "flops_min": 1e20}  # the post-warmup window (display range)


def kind(c):
    return "final" if c["stage"] == "final" else ("anneal" if c["stage"] == "stage2" else "stage1")


def fmt_b(tokens):
    return f"{tokens:,.0f}B"


def corpus_row(entry):
    return {"bpb": entry["bpb"], "lo": entry["bpb_ci95"][0], "hi": entry["bpb_ci95"][1], "ppl": entry["ppl"],
                "plo": entry["ppl_ci95"][0], "phi": entry["ppl_ci95"][1], "n": entry["n_pastes"], "tokens": entry["total_tokens"],
                "bytes": entry["total_bytes"], "mean_paste_bpb": entry["mean_paste_bpb"]}


def term_count(index, term):
    return next(t["count"] for t in index["slice3_syntax_terms"] + index["slice4_rule_terms"] if t["term"] == term)


def control_count(index, cid):
    return next(t["count"] for t in index["slice4_context_controls"] if t.get("id") == cid)


def worked_example(worked, cks):
    """The worked example: three real pastes with their exact tokens, and six snapshots' measured scores on each paste."""
    corpus_ids = [x["id"] for x in CORPORA]
    by_key = {c["key"]: c for c in cks}
    for k in corpus_ids:
        assert len({c["c"][k]["bytes"] for c in cks}) == 1, f"{k}: total bytes differ across snapshots"
        paste = worked["pastes"][k]
        pieces = paste["first_block_pieces"]
        assert len(paste["text"].encode("utf-8")) == paste["utf8_bytes"]
        assert "".join(t["text"] for t in pieces) == paste["first_block_text"] == paste["text"][:len(paste["first_block_text"])]
        assert sum(t["bytes"] for t in pieces) == paste["first_block_bytes"] and len(pieces) == paste["first_block_tokens"]
        assert all(len(t["text"].encode("utf-8")) == t["bytes"] for t in pieces)
        assert all(t["text"].encode("utf-8").hex().upper() == "".join(t["hex"]) for t in pieces)
        hist = paste["token_byte_hist"]  # token count by UTF-8 width, for the vocabulary card's histogram
        assert sum(hist.values()) == paste["n_tokens"], f"{k}: histogram counts differ from the token count"
        assert sum(int(b) * n for b, n in hist.items()) == paste["utf8_bytes"], f"{k}: histogram bytes differ from the paste"
        assert math.isclose(paste["bytes_per_token"], paste["utf8_bytes"] / paste["n_tokens"], rel_tol=1e-12)
    snaps = []
    for key, label, phrase in HOW_SNAPSHOTS:
        ck = by_key[key]
        scores = worked["scores_by_checkpoint"][key]
        for k in corpus_ids:
            r, paste = scores[k], worked["pastes"][k]
            assert math.isclose(r["bits"], r["nll_nats"] / math.log(2), rel_tol=1e-9)
            assert math.isclose(r["bpb"], r["bits"] / paste["utf8_bytes"], rel_tol=1e-9)
            assert math.isclose(r["bpt"], r["bits"] / paste["n_tokens"], rel_tol=1e-9)
            assert math.isclose(r["ppl"], 2 ** r["bpt"], rel_tol=1e-9)
            assert math.isclose(r["geo_mean_prob"], 1 / r["ppl"], rel_tol=1e-9)
        model_name = next(m["name"] for m in MODELS if m["id"] == ck["model"])
        snaps.append({"key": key, "i": ck["i"], "model": ck["model"], "label": label, "pill": f"{model_name} · {label}",
                      "phrase": phrase, "s": {k: scores[k] for k in corpus_ids}})
    fields = ("id", "text", "utf8_bytes", "n_tokens", "bytes_per_token", "token_byte_hist", "first_block_bytes",
              "first_block_tokens", "first_block_pieces")
    pastes = {k: {f: worked["pastes"][k][f] for f in fields} for k in corpus_ids}
    return {"source": WORKED_REL, "tokenizer": worked["tokenizer_repo"], "eos": worked["eos_token"],
            "eos_id": worked["eos_token_id"], "vocab": worked["vocab_size"], "pastes": pastes, "snapshots": snaps,
            "default": HOW_DEFAULT, "corpus_bytes": {k: cks[0]["c"][k]["bytes"] for k in corpus_ids},
            "samples": sample_texts(worked, corpus_ids)}


def sample_texts(worked, corpus_ids):
    """The real-text comparison strip: four measured pastes, their exact first-block tokens and bytes, six snapshots' scores."""
    keys = [key for key, _label, _phrase in HOW_SNAPSHOTS]
    out = []
    for s in worked["sample_texts"]:
        assert s["corpus"] in corpus_ids
        text, pieces = s["text"], s["first_block_pieces"]
        assert len(text.encode("utf-8")) == s["utf8_bytes"]
        assert "".join(t["text"] for t in pieces) == s["first_block_text"] == text.split("\n\n")[0]
        assert sum(t["bytes"] for t in pieces) == s["first_block_bytes"] == len(s["first_block_text"].encode("utf-8"))
        assert len(pieces) == s["first_block_tokens"]
        assert all(len(t["text"].encode("utf-8")) == t["bytes"] == len(t["hex"]) for t in pieces)
        assert all(t["text"].encode("utf-8").hex().upper() == "".join(t["hex"]) for t in pieces)
        for key in keys:
            r = s["scores"][key]
            assert math.isclose(r["bits"], r["nll_nats"] / math.log(2), rel_tol=1e-9)
            assert math.isclose(r["bpb"], r["bits"] / s["utf8_bytes"], rel_tol=1e-9)
            assert math.isclose(r["bpt"], r["bits"] / s["n_tokens"], rel_tol=1e-9)
            assert math.isclose(r["ppl"], 2 ** r["bpt"], rel_tol=1e-9)
            assert math.isclose(r["geo_mean_prob"], 1 / r["ppl"], rel_tol=1e-9)
        featured = worked["pastes"][s["corpus"]]
        if featured["id"] == s["id"]:  # the same paste the inspector shows must carry the same text and the same scores
            assert featured["text"] == text and featured["n_tokens"] == s["n_tokens"]
            for key in keys:
                assert worked["scores_by_checkpoint"][key][s["corpus"]] == s["scores"][key]
        species = [block.split("\n")[0].split(" @ ")[0] for block in text.split("\n\n")]
        out.append({"id": s["id"], "corpus": s["corpus"], "slug": s["slug"], "label": s["label"], "note": s["note"],
                    "text": text, "utf8_bytes": s["utf8_bytes"], "n_tokens": s["n_tokens"],
                    "first_block_bytes": s["first_block_bytes"], "first_block_tokens": s["first_block_tokens"],
                    "first_block_pieces": pieces, "species": species, "scores": [s["scores"][key] for key in keys]})
    assert len(out) == 4 and len({x["id"] for x in out}) == 4
    return out


def generated_species(text):
    """The species of the first Showdown set line (`Species @ Item`) in a generated slot 6, or None when there is none."""
    line = next((ln for ln in text.splitlines() if " @ " in ln and not ln.startswith(("#", "-"))), None)
    return line.split(" @ ")[0].strip() if line else None


def generated_item(text):
    """The held item on the first Showdown set line (`Species @ Item`) in a generated slot 6, or None when there is none."""
    line = next((ln for ln in text.splitlines() if " @ " in ln and not ln.startswith(("#", "-"))), None)
    return line.split(" @ ", 1)[1].strip() if line else None


def sprite_key(name):
    return "".join(ch for ch in name.lower() if ch.isalnum())


def sprite_uris(ids):
    """data: URIs of the store PNGs, bytes unchanged, keyed by store id in sorted order."""
    out = {}
    for sid in sorted(ids):
        path = SPRITE_DIR / f"{sid}.png"
        assert path.is_file(), f"{path}: sprite missing from the store"
        data = path.read_bytes()
        assert data.startswith(PNG_MAGIC), f"{path}: not a PNG"
        out[sid] = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    return out


def item_uris(ids):
    """data: URIs of held item minisprites from notes/Blog/visuals/item-sprites/, keyed by item id."""
    out = {}
    for iid in sorted(ids):
        path = ITEM_DIR / f"item-{iid}.png"
        assert path.is_file(), f"{path}: item sprite missing from the store"
        data = path.read_bytes()
        assert data.startswith(PNG_MAGIC), f"{path}: not a PNG"
        out[iid] = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    return out


def team_demo(demo, sweep):
    """Section 1: team F385's five visible Pokémon and OLMo 3 7B's real slot 6 at seven checkpoints, checked against the sweep."""
    assert len(demo["visible_pokemon"]) == 5, "team F385 shows five visible Pokémon"
    assert len(demo["steps"]) == 7, "the demo walks seven OLMo 3 7B checkpoints"
    by_key = {c["key"]: c for c in sweep["checkpoints"]}
    for step in demo["steps"]:
        ck = by_key[step["key"]]
        p1, p2 = ck["probe_1a"]["regf_ev"], ck["probe_2a"]["gen9vgc2024regf"]
        assert ck["model_id"] == demo["model_id"] and ck["revision"] == step["revision"], step["key"]
        assert math.isclose(step["tokens_b"], ck["total_tokens_b"], abs_tol=1e-9), step["key"]
        for field, want in (("bpb", p1["bpb"]), ("ppl", p1["ppl"]), ("legal_rate", p2["legal_rate"]),
                            ("legal_n", p2["legal"]), ("total_n", p2["n"])):
            assert math.isclose(step[field], want, rel_tol=1e-9, abs_tol=1e-9), f"{step['key']}: {field} differs from the sweep"
        assert math.isclose(step["legal_rate"], step["legal_n"] / step["total_n"], abs_tol=1e-9), step["key"]
        assert step["legal"] == (not step["showdown_errors"] and step["reads_as_team"]), step["key"]
    for mon in demo["visible_pokemon"]:
        assert len(mon["moves"]) == 4 and mon["text"].startswith(f"{mon['species']} @ {mon['item']}"), mon["species"]
    assert [m["species"] for m in demo["visible_pokemon"]] == list(VISIBLE_SPRITES), "visible sprite map is out of order"
    assert [st["short_tok"] for st in demo["steps"]] == list(STEP_SPRITES), "slot 6 sprite map is out of order"
    for mon in demo["visible_pokemon"]:
        assert sprite_key(mon["species"]) == VISIBLE_SPRITES[mon["species"]], mon["species"]
    for step in demo["steps"]:
        species, sid = generated_species(step["display_text"]), STEP_SPRITES[step["short_tok"]]
        if sid is None:
            assert species is None and not step["reads_as_team"], f"{step['short_tok']}: expected no Pokémon in slot 6"
        else:
            assert species is not None and sprite_key(species) == sid, f"{step['short_tok']}: slot 6 is {species}, sprite is {sid}"
    sprites = sprite_uris({*VISIBLE_SPRITES.values(), *(sid for sid in STEP_SPRITES.values() if sid)})
    step_items = {st["short_tok"]: (sprite_key(it) if (it := generated_item(st["display_text"])) else None)
                  for st in demo["steps"]}
    items = item_uris({*(sprite_key(m["item"]) for m in demo["visible_pokemon"]),
                       *(iid for iid in step_items.values() if iid)})
    keep = ("species", "item", "ability", "tera", "moves")
    steps = ("key", "short_tok", "label", "tokens_b", "bpb", "ppl", "legal_rate", "legal_n", "total_n", "legal", "reads_as_team",
             "showdown_errors", "display_text")
    return {"source": DEMO_REL, "team": demo["team_id"], "model": demo["model_name"], "sprites": sprites, "items": items,
            "visible_pokemon": [{**{f: m[f] for f in keep}, "sprite": VISIBLE_SPRITES[m["species"]],
                                 "item_sprite": sprite_key(m["item"])} for m in demo["visible_pokemon"]],
            "steps": [{**{f: st[f] for f in steps}, "sprite": STEP_SPRITES[st["short_tok"]],
                       "item_sprite": step_items[st["short_tok"]]} for st in demo["steps"]]}


def main():
    sweep = json.loads(SWEEP.read_text())
    trace = json.loads(TRACE.read_text())
    model_ids = [m["id"] for m in MODELS]
    raw = sweep["checkpoints"]
    assert len(raw) == sweep["n_scored_checkpoints"] == sweep["benchmark_counts"]["checkpoints"]
    raw = sorted(raw, key=lambda c: (c["total_tokens_b"], KIND_ORDER[kind(c)], model_ids.index(c["model_id"])))

    positive_tokens = min(c["total_tokens_b"] for c in raw if c["total_tokens_b"] > 0)
    positive_flops = min(c["compute_6nd_flops"] for c in raw if c["compute_6nd_flops"] > 0)
    anchors = {"tokens": positive_tokens / 2, "flops": positive_flops / 2}  # where step 0 sits on the log axes, labelled 0

    cks = []
    for i, c in enumerate(raw):
        cks.append({
            "i": i, "key": c["key"], "model": c["model_id"], "revision": c["revision"], "stage": c["stage"], "kind": kind(c),
            "tokens": c["total_tokens_b"], "stage1_tokens": c["stage1_tokens_b"], "flops": c["compute_6nd_flops"],
            "params_b": c["params_b"], "hf_repo": c["hf_repo"],
            "x_tokens": c["total_tokens_b"] or anchors["tokens"], "x_flops": c["compute_6nd_flops"] or anchors["flops"],
            "c": {k: corpus_row(c["probe_1a"][k]) for k in (x["id"] for x in CORPORA)},
        })
    by_model = {m: [c for c in cks if c["model"] == m] for m in model_ids}

    def at(model, k=None, tokens=None):
        rows = by_model[model]
        if k:
            rows = [c for c in rows if c["kind"] == k]
        if tokens is not None:
            rows = [c for c in rows if c["tokens"] == tokens]
        return rows[-1] if rows else None

    # Milestones: a stop reveals every snapshot at or below its nominal token count (2% slack covers 51B, 504B, 1,007B).
    milestones = []
    for label, nominal in MILESTONES:
        cutoff = nominal * 1.02 + 0.5
        milestones.append({"label": label, "nominal": nominal, "reveal": sum(c["tokens"] <= cutoff for c in cks)})
    milestones[-1]["reveal"] = len(cks)
    assert [m["reveal"] for m in milestones] == sorted(m["reveal"] for m in milestones)

    # Stage 2: Stage 1 final -> mid-anneal ingredient -> final main, for each model whose Stage 1 end was scored.
    stage2 = []
    for m in model_ids:
        final = at(m, "final")
        s1 = [c for c in by_model[m] if c["kind"] == "stage1" and c["tokens"] == final["stage1_tokens"]]
        anneal = at(m, "anneal")
        row = {"model": m, "final": final["i"], "stage1": s1[-1]["i"] if s1 else None, "anneal": anneal["i"] if anneal else None}
        row["delta"] = {k: final["c"][k]["bpb"] - s1[-1]["c"][k]["bpb"] for k in final["c"]} if s1 else None
        stage2.append(row)

    # Gaps between corpora at every snapshot (bits per byte).
    for c in cks:
        c["gap_mb"] = c["c"]["regf_ev"]["bpb"] - c["c"]["regmb_control"]["bpb"]
        c["gap_tera"] = c["c"]["regf_ev"]["bpb"] - c["c"]["regf_notera"]["bpb"]
    inverted = [c for c in cks if c["gap_mb"] < 0]

    # Prediction P2 from the sweep's own summary, checked against the snapshots.
    p2s = sweep["predictions"]["p2_7b_cutoff_comparison"]
    o2_7f, o3_7f = at("olmo2_7b", "final"), at("olmo3_7b", "final")
    assert math.isclose(p2s["olmo2_7b_regf_bpb"], o2_7f["c"]["regf_ev"]["bpb"])
    assert math.isclose(p2s["olmo3_7b_regf_bpb"], o3_7f["c"]["regf_ev"]["bpb"])
    o3_peak = cks[next(r["stage1"] for r in stage2 if r["model"] == "olmo3_7b")]
    o2_32f, o2_13f, _o2_1f = at("olmo2_32b", "final"), at("olmo2_13b", "final"), at("olmo2_1b", "final")
    p2 = {"o2": o2_7f["i"], "o3": o3_7f["i"], "delta": p2s["bpb_delta_o3_minus_o2"], "peak": o3_peak["i"], "o2_32": o2_32f["i"],
              "o2_13": o2_13f["i"]}

    # Corpus exposure counts from the Infini-gram trace.
    o2_index = trace["indexes"]["v4_olmo-mix-1124_llama"]
    o3_index = trace["indexes"]["olmo-3p5"]
    o3_primary = trace["indexes"]["olmo-3-0625-32b-instruct"]
    exposure = {
        "o2": {"name": o2_index["reader_name"], "cutoff": o2_index["cutoff"], "total_tokens": o2_index["health"]["total_tokens"],
                "evs": term_count(o2_index, "EVs:"), "tera": term_count(o2_index, "Tera Type:"),
                "terastallize": term_count(o2_index, "Terastallize"),
                "sp_evs": control_count(o2_index, "stat_points_with_evs")},
        "o3": {"name": o3_index["reader_name"], "cutoff": o3_index["cutoff"], "total_tokens": o3_index["health"]["total_tokens"],
                "evs": term_count(o3_index, "EVs:"), "tera": term_count(o3_index, "Tera Type:"),
                "terastallize": term_count(o3_index, "Terastallize"),
                "sp_evs": control_count(o3_index, "stat_points_with_evs")},
        "o3_primary_name": o3_primary["reader_name"], "o3_primary_status": o3_primary["health"]["status"],
    }

    # Narrative for each milestone, formatted from the snapshots (Regulation F EV pastes).
    def v(c, k="regf_ev"):
        return c["c"][k]["bpb"]

    step0 = [c for c in cks if c["tokens"] == 0]
    m50 = [at(m, tokens=t) for m, t in (("olmo2_1b", 49.0), ("olmo2_7b", 51.0), ("olmo3_7b", 50.0))]
    o2_13_51, o2_13_504 = at("olmo2_13b", tokens=51.0), at("olmo2_13b", tokens=504.0)
    o3_500, o2_7_500 = at("olmo3_7b", tokens=500.0), at("olmo2_7b", tokens=500.0)
    o3_1000, o3_3000 = at("olmo3_7b", tokens=1000.0), at("olmo3_7b", tokens=3000.0)
    best_o2_s1 = min((c for c in cks if c["model"] != "olmo3_7b" and c["kind"] == "stage1" and c["tokens"] > 0), key=v)
    name = {m["id"]: m["name"] for m in MODELS}
    assert all(r["delta"]["regf_ev"] > 0 for r in stage2 if r["delta"]), "the Stage 2 sentence says every final is worse"
    s2 = {r["model"]: r for r in stage2}
    m50_summary = ", ".join(f"{name[c['model']]} {v(c):.3f}" for c in m50)
    narr = [
        (f"At step 0 the untrained {', '.join(name[c['model']] for c in step0[:-1])} and {name[step0[-1]['model']]} spend "
        f"{min(map(v, step0)):.2f}–{max(map(v, step0)):.2f} bits per byte on Regulation F pastes: random weights, before any text."),
        (f"By about 50B tokens the paste format is learned: {m50_summary}. "
        f"OLMo 2 13B is the late one, still at {v(o2_13_51):.2f} at {fmt_b(o2_13_51['tokens'])}."),
        (f"At 500B, OLMo 3 7B reads Regulation F pastes at {v(o3_500):.3f} bits per byte, {v(o2_7_500) - v(o3_500):.3f} below "
        f"OLMo 2 7B ({v(o2_7_500):.3f}) at the same token count. OLMo 2 13B has dropped to {v(o2_13_504):.3f}."),
        (f"From {fmt_b(o3_1000['tokens'])}, OLMo 3 7B finds Regulation F EV pastes easier than the post-cutoff Regulation M-B "
        f"control ({v(o3_1000):.3f} vs {v(o3_1000, 'regmb_control'):.3f}). No OLMo 2 snapshot ever does."),
        (f"At {fmt_b(o3_3000['tokens'])}, OLMo 3 7B is at {v(o3_3000):.3f}, already below the best OLMo 2 Stage 1 snapshot "
        f"({name[best_o2_s1['model']]} at {fmt_b(best_o2_s1['tokens'])}, {v(best_o2_s1):.3f})."),
        (f"OLMo 3 7B's Stage 1 final reaches {v(o3_peak):.3f} bits per byte (perplexity {o3_peak['c']['regf_ev']['ppl']:.2f}) "
        f"at {fmt_b(o3_peak['tokens'])}, below even OLMo 2 32B's final {v(o2_32f):.3f}. The OLMo 2 models have finished "
        f"Stage 2, and each final sits above its Stage 1 end."),
        (f"After Stage 2 annealing OLMo 3 7B rises to {v(o3_7f):.3f} (+{s2['olmo3_7b']['delta']['regf_ev']:.3f}). It still "
        f"beats OLMo 2 7B's final {v(o2_7f):.3f} by {-p2['delta']:.3f} bits per byte, as we predicted, and lands within "
        f"{abs(v(o3_7f) - v(o2_13f)):.3f} of OLMo 2 13B's final ({v(o2_13f):.3f})."),
    ]
    for m, text in zip(milestones, narr):
        m["text"] = text

    # Range of perplexity inside the post-warmup window, for the perplexity detail view.
    inside = [c["c"][k] for c in cks for k in c["c"] if DETAIL["bpb"][0] <= c["c"][k]["bpb"] <= DETAIL["bpb"][1]]
    detail_ppl = [math.floor(min(r["plo"] for r in inside) * 0.9 * 2) / 2, math.ceil(max(r["phi"] for r in inside) * 1.1)]

    data = {
        "source": {"sweep": SWEEP_REL, "trace": TRACE_REL, "schema": sweep["schema_version"], "n_pastes": sweep["benchmark_counts"]["probe_1a_regf_ev"]},
        "models": MODELS, "corpora": CORPORA, "checkpoints": cks, "milestones": milestones, "anchors": anchors,
        "detail": {"bpb": DETAIL["bpb"], "ppl": detail_ppl, "tokens_min": DETAIL["tokens_min"], "flops_min": DETAIL["flops_min"]},
        "stage2": stage2, "p2": p2, "exposure": exposure, "inverted": [c["i"] for c in inverted],
        "late13": {"early": o2_13_51["i"], "late": o2_13_504["i"]},
        "how": worked_example(json.loads(WORKED.read_text()), cks),
        "demo": team_demo(json.loads(DEMO.read_text()), sweep),
    }
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    shared = (HERE / "figure.js").read_text()
    for template, out in (("template.html", "index.html"), ("storyboard.template.html", "storyboard.html")):
        page = (HERE / template).read_text().replace("/*FIGURE_JS*/", shared).replace("/*DATA*/null", blob)
        (HERE / out).write_text(page)

    inv = ", ".join(f"{name[c['model']]} {fmt_b(c['tokens'])} ({c['gap_mb']:+.4f})" for c in inverted)
    print(f"wrote index.html and storyboard.html: {len(cks)} snapshots, {len(milestones)} milestones "
          f"(reveal {[m['reveal'] for m in milestones]}); P2 {v(o3_7f):.4f} vs {v(o2_7f):.4f} ({p2['delta']:+.4f}); "
          f"OLMo 3 7B Stage 1 peak {v(o3_peak):.4f}; Reg F EV below Reg M-B only at: {inv}")


if __name__ == "__main__":
    main()
