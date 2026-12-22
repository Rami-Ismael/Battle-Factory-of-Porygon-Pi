"""Draw the uncertainty of the year-match test and the mistakes in the Pokémon sets that OLMo 2 writes (#706).

The 1B's mistakes are sorted here by the same classifier that made ~/vgc-data/archetype_flip_706/error_types for the 7B.
Run from the repository root (needs node and the Showdown runtime):
uv run --no-project --python 3.13 --with websockets --with numpy python artifacts/archetype-flip-706/excalidraw_3_errors.py
"""
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import excalidraw_1_year_match as year
import findings as f

draw, text, box, line, dot, section = f.draw, f.text, f.box, f.line, f.dot, year.section
HOME, WIDTH = Path.home() / "vgc-data", 1180
PARTS = (("Text", (("No complete set written", ("empty", "not_a_set")),)),
         ("Pokémon", (("Name is invented or misspelled", ("invented_pokemon",)), ("Real, but not allowed", ("pokemon_not_allowed",)), ("Already on the team", ("repeats_pokemon",)))),
         ("Item", (("Already on the team", ("repeats_item",)), ("Invented", ("invented_item",)), ("Real, but not allowed", ("item_not_allowed",)))),
         ("Ability", (("Real, but this Pokémon can't have it", ("wrong_ability",)), ("Invented", ("invented_ability",)))),
         ("Moves", (("Repeated, or more than four", ("repeated_or_too_many_moves",)), ("Move it can't learn", ("cannot_learn",)), ("Invented", ("invented_move",)))),
         ("Stats", (("Too much stat training", ("too_many_points",)), ("Nature is invented", ("invented_nature",)))))
BROKEN = ("empty", "not_a_set")


def written_by_1b():
    """The 3,840 answers of OLMo 2 1B on 20 human Regulation M-B teams, each as [team, number, mistakes, Showdown's first complaint, text]."""
    judged = json.loads((HOME / "role_edit_708/regulation_mb_olmo2_1b_judged.json").read_text())
    rows = [r for r in judged["rows"] if r["group"] == "human"]
    if (judged["temperature"], len({r["team"] for r in rows}), {len(r["texts"]) for r in rows}) != (0.6, 20, {64}): raise SystemExit("these are not the 3,840 answers")
    with tempfile.TemporaryDirectory() as work:
        source, out = Path(work) / "judged.json", Path(work) / "out.json"
        source.write_text(json.dumps({"temperature": 0.6, "rows": rows}))
        subprocess.run(["node", HOME / "archetype_flip_706/error_types/classify_errors_mega.cjs", "gen9championsvgc2026regmb", HOME / "role_edit_708/stimuli_regulation_mb.json", source, out], check=True, capture_output=True)
        return json.loads(out.read_text())


def main():
    report = json.loads((HOME / "regulation_preference_706/report_5models.json").read_text())
    small, large = written_by_1b(), json.loads((HOME / "archetype_flip_706/error_types/regulation_mb_temperature_1.0.json").read_text())
    if (len(small), len(large)) != (3840, 40960): raise SystemExit("unexpected number of answers")
    y = f.heading("How sure are the year scores, and why do written sets fail?", "Two kinds of error: the spread around each measured score, and the rules a written Pokémon set breaks.")

    y = section(y, "A", "Uncertainty in the year-match test", "Match score: how much more a title lifts its own year's Pokémon than other years', in nats")
    start, at = y, lambda v: 190 + v / 0.2 * 480
    for k, (m, label) in enumerate(year.MODELS.items()):
        r, middle = report[m], y + 20 + 42 * k; low, high = r["match_ci"]
        text(0, middle - 13, label, 20); line(at(low), middle, at(high) - at(low), 0, draw.BLUE[1], 5); dot(at(r["match"]), middle, draw.BLUE[1])
        text(715, middle - 13, draw.signed(r["match"], 3), 20, font=draw.TITLE); text(805, middle - 11, f"[{low:.3f}, {high:.3f}]", 18, draw.MUTED)
        text(965, middle - 11, f"width {high - low:.3f}", 18, draw.MUTED); text(1180, middle - 11, year.p_text(r["p"]), 18, align="right")
    y += 214; line(at(0), start, 0, y - start, draw.INK, 2, dashed=True)
    for t in (0, 0.05, 0.1, 0.15, 0.2): text(at(t), y + 4, "0" if not t else f"+{t:.2f}", 16, draw.MUTED, align="center")
    y += 46
    for k, (colours, title, words) in enumerate(((draw.BLUE, "95% interval", "Draw the 24 teams again at random,\n2,000 times. The bar holds the\nmiddle 95% of the scores."),
                                               (draw.VIOLET, "p value", "Shuffle which title goes with which\nyear, 10,000 times. Seven models are\nplanned, so p must be below 0.007."),
                                               (f.PLAIN, "Rounding", "bfloat16 moved the odds by about\n0.0002 bits. Checked on one prompt\nof the first test, not on this score."))):
        x = 400 * k; box(x, y, 380, 136, colours); text(x + 16, y + 12, title, 22, font=draw.TITLE); text(x + 16, y + 48, words, 18)
    y += 160
    spans = sorted((v["ci"][1] - v["ci"][0], year.MODELS[m], name, v["lift"], *v["ci"]) for m, r in report.items() for name, v in r["by_year"].items())
    text(0, y, "One year at a time, the intervals differ far more", 22, font=draw.TITLE); text(0, y + 32, f"Lift of a year's own top 30 under its title, over all {len(spans)} pairs of model and year", 18, draw.MUTED)
    y += 70; left = lambda v: 420 + v / 0.45 * 430
    for k, (label, (wide, model, name, value, low, high)) in enumerate((("Tightest", spans[0]), ("Widest", spans[-1]))):
        middle = y + 14 + 42 * k; text(0, middle - 13, label, 20, font=draw.TITLE); text(110, middle - 12, f"{model}, VGC {name}", 18)
        line(left(low), middle, left(high) - left(low), 0, draw.VIOLET[1], 5); dot(left(value), middle, draw.VIOLET[1], size=7)
        text(875, middle - 12, f"{draw.signed(value, 3)}  [{low:.3f}, {high:.3f}]", 18); text(1180, middle - 12, f"width {wide:.3f}", 18, draw.MUTED, align="right")
    line(left(0), y - 6, 0, 84, draw.INK, 2, dashed=True); text(left(0), y + 80, "0", 16, draw.MUTED, align="center"); y += 128

    y = section(y, "B", "Mistakes in written sets", "Showdown checks each sixth Pokémon OLMo 2 1B wrote for Regulation M-B: 20 teams, temperature 0.6")
    legal, none = sum(r[3] == "" for r in small), sum(r[2][:1] in (["empty"], ["not_a_set"]) for r in small)
    amount = Counter(len(r[2]) for r in small if r[2] and r[2][0] not in BROKEN); one, more = amount[1], sum(n for k, n in amount.items() if k > 1)
    if legal + none + one + more != 3840: raise SystemExit("the groups do not add up")
    x = 0
    for n, colours, label in ((none, f.PLAIN, f"{none:,} with no complete set"), (one, draw.AMBER, ""), (more, f.ORANGE, f"{more:,} sets with two or more mistakes")):
        wide = WIDTH * n / 3840; box(x, y, wide, 60, colours, label or None, 20)
        if not label: text(x + wide / 2, y + 66, f"{one} with one mistake", 18, draw.AMBER[1], align="center")
        x += wide
    text(WIDTH, y + 66, f"{legal} legal set (Infernape)", 18, f.GREEN[1], align="right"); text(0, y + 66, f"All {len(small):,} answers", 18, draw.MUTED); y += 112

    count = {id(rows): Counter(t for r in rows for t in r[2]) for rows in (small, large)}
    first, second, scale = 420, 830, 2.6
    text(first, y, "OLMo 2 1B", 22, draw.BLUE[1], draw.TITLE); text(first, y + 30, f"{len(small):,} answers, temperature 0.6", 18, draw.MUTED)
    text(second, y, "OLMo 2 7B", 22, draw.VIOLET[1], draw.TITLE); text(second, y + 30, f"{len(large):,} answers, temperature 1.0", 18, draw.MUTED); y += 68
    for part, kinds in PARTS:
        line(0, y - 4, WIDTH, 0, draw.HAIR, 1); text(0, y + 4, part, 20, font=draw.TITLE)
        for label, types in kinds:
            text(95, y + 5, label, 18)
            for x, rows, colours in ((first, small, draw.BLUE), (second, large, draw.VIOLET)):
                n = sum(count[id(rows)][t] for t in types); share = 100 * n / len(rows)
                if n: draw.scene.append(dict(type="rectangle", x=x, y=y + 3, width=max(3, share * scale), height=26, strokeColor=colours[1], backgroundColor=colours[1], fillStyle="solid", strokeWidth=1, roughness=0))
                text(x + max(3, share * scale) * bool(n) + 10, y + 5, f"{share:.1f}%  ({n:,})", 18)
            y += 36
        y += 8
    y += 8
    text(0, y, f"One answer can break several rules, so shares don't add to 100%. No complete set: blank, or no move list.\nLegal: {legal} of {len(small):,} for the 1B and {sum(r[3] == '' for r in large)} of {len(large):,} for the 7B. "
               "The two models used different temperatures, so this does not compare their size.\nToo much stat training: over 66 points in total or 32 in one stat.", 16, draw.MUTED)
    draw.scene.append(dict(type="rectangle", x=0, y=y + 69, width=1, height=1, strokeColor="transparent", backgroundColor="transparent", roughness=0))   # a whole-pixel height, or the PNG ends in a black row
    f.finish("errors-and-ci-3")


if __name__ == "__main__":
    main()
