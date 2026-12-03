"""Build the storyboard for issue #504: what Ettin 17M masked diffusion can and cannot do, against the matched
84-field model with its sampling tables off.

    python3 artifacts/ettin-17m-mdlm-504/build.py                  # read the result files on this laptop
    python3 artifacts/ettin-17m-mdlm-504/build.py --from-snapshot  # rebuild the page from storyboard_data.json

Every number on the page comes from the result files in SOURCES or is arithmetic on them, done here. The numbers go
into storyboard_data.json and into storyboard.html, so the page needs no local result file. check_claims() stops the
build when a number no longer supports a sentence in storyboard.template.html. render_storyboard.py then turns the
page into storyboard-light.png and storyboard-dark.png.
"""
import argparse
import base64
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
SPRITES = ROOT / "notes/Blog/visuals/search-loop/sprites"
ITEMS = ROOT / "notes/Blog/visuals/item-sprites"
EVAL = Path.home() / "vgc-data/ettin_17m_eval"
RUNS = Path.home() / "vgc-data/ettin_17m_runs"
PRE, RAND, FIELD = "enc_mdlm_full_17m", "enc_mdlm_rand_17m", "net84_foul_play_ridge_214k_conf_notables"
SOURCES = {
    "stage1": EVAL / "stage1_summary.json",
    "stage2_pre": EVAL / f"stage2_{PRE}.json",
    "stage2_rand": EVAL / f"stage2_{RAND}.json",
    "stage2_field": EVAL / "stage2_net84_conf_notables.json",
    "stage3_pre": EVAL / f"stage3_sorted_{PRE}/stage3_summary.json",
    "stage3_rand": EVAL / f"stage3_sorted_{RAND}/stage3_summary.json",
    "stage3_unsorted_pre": EVAL / f"stage3_{PRE}/stage3_summary.json",
    "stage3_unsorted_rand": EVAL / f"stage3_{RAND}/stage3_summary.json",
    "foul_play": Path.home() / "vgc-data/foul_play_ridge_eval/summary.json",
    "report": EVAL / "report/ettin_eval_summary.json",
    "run_pre": RUNS / f"{PRE}/{PRE}.json",
    "run_rand": RUNS / f"{RAND}/{RAND}.json",
    "run_field": Path.home() / "Documents/code/vgc-team-generator-pilot/results/stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_es3_cap80.json",
}
FAMILIES = [("items", "Items"), ("abilities", "Abilities"), ("natures", "Stat Alignments"), ("stats", "Stat Points"), ("moves", "Moves"), ("pokemon", "Whole Pokémon")]
OVER_66, ITEM_TWICE, UNKNOWN = "Stat Points over 66", "item used more than once", "a name Showdown does not know"
THREE_REASONS = ("over 66 Stat Points in total", "two of one item (Item Clause)", "not a Reg M-B item")
DISPLAY = {"Floette-Eternal": "Eternal Floette"}
# jhu-clsp/ettin-encoder-17m config.json: num_hidden_layers 7, global_attn_every_n_layers 3, local_attention 128.
LAYERS, GLOBAL_EVERY, WINDOW = 7, 3, 64


def sid(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def uri(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def legal_by_epoch(run):
    """Epoch -> legal teams drawn, out of the run's 64 per epoch."""
    return {c["epoch"]: round((1 - c["illegal_share"]) * c["legality_teams"]) for c in run["curves"]}


def drawn_team(stage2, reason):
    """The first saved blank-start team whose only rejection reason is `reason`."""
    for draw in stage2["unconstrained_256"]["legality"]["sample_previews"]:
        if draw["reasons"] == [reason]:
            return json.loads(draw["text"].split("Team: ", 1)[1])
    raise SystemExit(f"no saved draw was rejected only for: {reason}")


def mon(p):
    return {"species": DISPLAY.get(p["species"], p["species"]), "sprite": sid(p["species"]), "item": p["item"], "item_sprite": sid(p["item"])}


def ettin(stage2, stage3, stage3_unsorted, run):
    blank, bound = stage2["unconstrained_256"], stage2["nats_check_1024"]["metrics"]
    lab = stage3["mask_lab_270"]["summary"]
    unsorted_lab = stage3_unsorted["mask_lab_270"]["summary"]
    probe = stage3["duplicate_probe"]["summary"]
    shares, pads = blank["legality"]["rule_shares"], blank["legality"]["pad_diagnostics"]
    last = run["curves"][-1]
    return {
        "blank": blank["first_try_legal"], "loss": bound["loss"], "curve": legal_by_epoch(run),
        "value_ce": last["val_value_ce"], "pad_ce": last["val_pad_ce"],
        "rules": {k: shares[k] for k in (OVER_66, ITEM_TWICE, UNKNOWN)},
        "illegal": blank["legality"]["legality_teams"] - blank["legality"]["legal_count"],
        "other_reasons": sum(n for reason, n in blank["legality"]["rejection_reasons"] if reason not in THREE_REASONS),
        "fine": {"unreadable": blank["legality"]["rule_counts"]["does not parse as a team"], "ability": blank["legality"]["rule_counts"]["ability the species can't have"],
                  "mid_pad": pads["mid_slot_pad_count"], "slots": pads["total_field_slots"]},
        "lab": lab["overall"]["legal"], "family": {k: lab["by_family"][k]["legal"] for k, _ in FAMILIES},
        "lab_unsorted": unsorted_lab["overall"]["legal"],
        "moves_unsorted": unsorted_lab["by_family"]["moves"]["legal"],
        "same_move_twice_unsorted": unsorted_lab["by_family"]["moves"]["rule_shares"]["same move twice on one Pokémon"],
        "same_move_twice_sorted": lab["by_family"]["moves"]["rule_shares"]["same move twice on one Pokémon"],
        "hidden": [lab["by_family_and_size"][f"pokemon:k={k}"]["legal"] for k in range(1, 7)],
        "all_six_items": lab["by_family_and_size"]["items:k=6"]["legal"],
        "probe": {kind: {side: {"legal": g["legal"], "tokens": g["mean_token_distance"],
                                 "copied": max(g["dup_anchor_species"]["rate"], g["dup_anchor_item"]["rate"])}
                      for side, g in probe[kind]["groups"].items()} for kind in ("single_item", "whole_pokemon")},
    }


def spans(arm, ranges, teams):
    return [sum(arm["curve"][e] for e in range(a, b + 1)) / (teams * (b - a + 1)) for a, b in ranges]


def collect():
    src = {k: json.loads(p.read_text()) for k, p in SOURCES.items()}
    pre = ettin(src["stage2_pre"], src["stage3_pre"], src["stage3_unsorted_pre"], src["run_pre"])
    rand = ettin(src["stage2_rand"], src["stage3_rand"], src["stage3_unsorted_rand"], src["run_rand"])
    field = src["stage2_field"]
    battles = src["foul_play"]["foul_play_head_to_head"]["arms"][FIELD]
    cloning = src["report"]["stage5"]["arms"][FIELD]
    assert src["stage1"]["arms"][PRE]["matched_epochs"]["5"]["legal_share"] * 64 == pre["curve"][5]      # the summary and the run file agree
    teams = {c["legality_teams"] for k in ("run_pre", "run_rand", "run_field") for c in src[k]["curves"]}
    assert teams == {64}
    ranges = [(5, 5), (1, 10), (11, 20), (21, 80)]

    over = next(p for p in drawn_team(src["stage2_pre"], "over 66 Stat Points in total") if sum(p["statPoints"].values()) > 66)
    twice = drawn_team(src["stage2_pre"], "two of one item (Item Clause)")
    item = next(p["item"] for p in twice if [q["item"] for q in twice].count(p["item"]) > 1)
    spliced = next(p for p in drawn_team(src["stage2_rand"], "not a Reg M-B item") if not (ITEMS / f"item-{sid(p['item'])}.png").exists())
    team = [mon(p) for p in json.loads(next(d["text"] for d in src["stage2_pre"]["unconstrained_256"]["legality"]["sample_previews"] if d["legal"]).split("Team: ", 1)[1])]
    data = {
        "epochs": 80, "per_epoch": 64, "gate": field["gate_a_threshold"], "ask": field["ask"],
        "pre": pre, "rand": rand,
        "field": {"blank": field["first_try_legal"], "curve": legal_by_epoch(src["run_field"]), "rules": {k: field["rule_shares"].get(k) for k in (OVER_66, ITEM_TWICE, UNKNOWN)},
                   "foul_play": {"battles": battles["battles"], "teams": battles["teams"], "peak": battles["peak_ask"], "r": battles["pearson_r"],
                                  "per_ask": [{k: a[k] for k in ("numerator", "ask", "win", "lo", "hi", "n")} for a in battles["per_ask"]]},
                   "cloning": {"battles": cloning["battles"], "teams": cloning["teams"], "peak": cloning["peak_ask"]}},
        "spans": [{"label": f"Epoch {a}" if a == b else f"Epochs {a} to {b}", "n": 64 * (b - a + 1), "pre": p, "rand": r}
               for (a, b), p, r in zip(ranges, spans(pre, ranges, 64), spans(rand, ranges, 64))],
        "families": [{"key": k, "label": label} for k, label in FAMILIES],
        "attention": {"window": WINDOW, "local_reach": WINDOW * sum(i % GLOBAL_EVERY != 0 for i in range(LAYERS)), "global_layers": [i for i in range(LAYERS) if i % GLOBAL_EVERY == 0]},
        "examples": {"over": dict(mon(over), points={k: v for k, v in over["statPoints"].items() if v}, total=sum(over["statPoints"].values())),
                      "twice": {"item": item, "item_sprite": sid(item), "mons": [mon(p) for p in twice if p["item"] == item]}, "spliced": mon(spliced)},
        "team": team,
        "sources": [p.name for p in SOURCES.values()],
    }
    # JSON turns the epoch numbers into strings, so a fresh build and a snapshot build read the same.
    return json.loads(json.dumps(data))


def check_claims(d):
    """Each sentence in the template that states a direction or a limit, checked against the numbers."""
    pre, rand, field = d["pre"], d["rand"], d["field"]
    curve = {k: [d[k]["curve"][str(e)] / 64 for e in range(1, 81)] for k in ("pre", "rand", "field")}
    both = (pre, rand)
    claims = {
        "the 84-field model is at 0% through epoch 31": max(curve["field"][:31]) == 0 and curve["field"][31] > 0,
        "it passes 70% by epoch 40 and ends near 81%": curve["field"][39] > 0.70 and round(curve["field"][79], 2) == 0.81,
        "both Ettin models stay under 40% at every epoch": max(curve["pre"] + curve["rand"]) < 0.40,
        "Ettin levels off near 20%": all(0.15 < sum(curve[k][20:]) / 60 < 0.25 for k in ("pre", "rand")),
        "the head start is gone in epochs 11 to 20": abs(d["spans"][2]["pre"] - d["spans"][2]["rand"]) < 0.02,
        "both Ettin models miss the gate and the 84-field model clears it": max(a["blank"]["rate"] for a in both) < d["gate"] < field["blank"]["rate"],
        "the model with the lower loss wrote fewer legal teams": rand["loss"] < pre["loss"] and rand["blank"]["k"] < pre["blank"]["k"],
        "the two losses tie": abs(pre["loss"] - rand["loss"]) < 0.001,
        "the two legality intervals overlap": pre["blank"]["lo"] < rand["blank"]["hi"],
        "four kinds of field are always legal": all(a["family"][k]["rate"] == 1 for a in both for k in ("items", "abilities", "natures", "stats")),
        "items are legal even with all six hidden": all(a["all_six_items"]["k"] == a["all_six_items"]["n"] for a in both),
        "moves reach at least 97% when move order matches training": all(a["family"]["moves"]["rate"] >= 0.97 and a["same_move_twice_sorted"] < 0.02 for a in both),
        "unsorted moves fail about half the time with repeated moves": all(0.4 < a["moves_unsorted"]["rate"] < 0.55 and a["same_move_twice_unsorted"] > 0.45 for a in both),
        "whole Pokémon fills fail more than half the time": all(0.3 < a["family"]["pokemon"]["rate"] < 0.5 for a in both),
        "three mistakes spoil most teams, even if every other reason hit a team of its own": all(a["illegal"] - a["other_reasons"] > a["blank"]["n"] / 2 for a in both),
        "nothing unreadable, no padding inside a name, no impossible ability": all(a["fine"]["unreadable"]["broken"] == a["fine"]["ability"]["broken"] == a["fine"]["mid_pad"] == 0 for a in both),
        "legality falls from 5 of 5 at 1 hidden to 0 of 5 at 6 hidden": all(
            a["hidden"][0]["k"] == 5 and a["hidden"][5]["k"] == 0 and max(h["k"] for h in a["hidden"][2:]) <= 2 for a in both),
        "copies of the teammate stay under two percent": max(s["copied"] for a in both for kind in a["probe"].values() for s in kind.values()) < 0.02,
        "the far teammate is out of reach of the local layers": min(a["probe"][k]["distant"]["tokens"] for a in both for k in a["probe"]) > d["attention"]["local_reach"],
        "the 84-field rules never include an unknown name": field["rules"][UNKNOWN] is None,
    }
    broken = [c for c, ok in claims.items() if not ok]
    if broken:
        raise SystemExit("the numbers no longer support: " + "; ".join(broken))
    return len(claims)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-snapshot", action="store_true", help="read storyboard_data.json instead of the result files")
    args = parser.parse_args()
    snapshot = HERE / "storyboard_data.json"
    data = json.loads(snapshot.read_text()) if args.from_snapshot else collect()
    n_claims = check_claims(data)
    if not args.from_snapshot:
        snapshot.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
    ex = data["examples"]
    mons = [*data["team"], *ex["twice"]["mons"], ex["over"], ex["spliced"]]
    images = {"sprites": {m["sprite"]: uri(SPRITES / f"{m['sprite']}.png") for m in mons},
                  "items": {ex["twice"]["item_sprite"]: uri(ITEMS / f"item-{ex['twice']['item_sprite']}.png")}}
    blob = json.dumps(dict(data, **images), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = (HERE / "storyboard.template.html").read_text().replace("/*DATA*/null", blob)
    (HERE / "storyboard.html").write_text(page)
    print(f"wrote storyboard.html ({len(page) / 1024:.0f} KB): blank-start legal {data['pre']['blank']['rate']:.1%} pretrained, {data['rand']['blank']['rate']:.1%} random-init, "
          f"{data['field']['blank']['rate']:.1%} 84-field; {n_claims} claims checked, {len(images['sprites'])} sprites")


if __name__ == "__main__":
    main()
