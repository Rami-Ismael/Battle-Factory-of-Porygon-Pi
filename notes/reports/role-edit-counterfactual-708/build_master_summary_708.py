"""Draw the complete Master Summary & Execution Roadmap for #708 as a single Excalidraw scene.

Captures every finalized design choice:
  1. 6-condition Causal Counterfactual Ladder (including Invariance Counterfactual, Polarity Trap,
     Bag-of-Words-Preserving Attribute Permutation, and mechanic-dependent Foul Play pre-screening)
  2. Exact base-model prompt, Dual Readout, 3 Probability-Shift Metrics, and Triple Attribution
  3. The 4 cleanly separated scientific outcomes (A–D)
  4. Ordered 5-step execution roadmap (what #708 does first -> last)

Exports:
  master-plan-708.excalidraw
  master-plan-708-light.png
  master-plan-708-dark.png
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from excalidraw_table import render_scene, texts_of  # noqa: E402

NAME = "master-plan-708"
SPRITE_STORES = [
    ROOT / "notes" / "Blog" / "visuals" / "search-loop" / "sprites",
    ROOT / "notes" / "reports" / "species-option-limit-683" / "extra-sprites",
]

INK = "#1e1e1e"
MUTED = "#495057"
PAPER = "#ffffff"
DARK_HDR = "#343a40"
GREY_FILL, GREY_BADGE, GREY_STRONG = "#f8f9fa", "#dee2e6", "#495057"
TEAL_FILL, TEAL_BADGE, TEAL_STRONG = "#e6fcf5", "#96f2d7", "#099268"
BLUE_FILL, BLUE_BADGE, BLUE_STRONG = "#e7f5ff", "#a5d8ff", "#1971c2"
ORANGE_FILL, ORANGE_BADGE, ORANGE_STRONG = "#fff4e6", "#ffd8a8", "#e8590c"
RED_FILL, RED_BADGE, RED_STRONG = "#fff5f5", "#ffc9c9", "#c92a2a"
VIOLET_FILL, VIOLET_BADGE, VIOLET_STRONG = "#f3f0ff", "#d0bfff", "#6741d9"
YELLOW_FILL, YELLOW_BADGE, YELLOW_STRONG = "#fff9db", "#ffec99", "#b86b00"

HAND, CLEAN, POSTER = 5, 6, 7


def sprite_path(showdown_id: str) -> Path:
    for store in SPRITE_STORES:
        candidate = store / f"{showdown_id}.png"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing sprite for {showdown_id!r}")


def text(el_id: str, x: float, y: float, words: str, size: int = 16, family: int = CLEAN, colour: str = INK, **extra) -> dict:
    return dict(type="text", id=el_id, x=x, y=y, text=words, fontSize=size, fontFamily=family, strokeColor=colour, **extra)


def rect(
    el_id: str,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    stroke: str = INK,
    width: int = 2,
    dashed: bool = False,
    label: dict | None = None,
    roughness: int = 1,
) -> dict:
    shape: dict = dict(
        type="rectangle",
        id=el_id,
        x=x,
        y=y,
        width=w,
        height=h,
        backgroundColor=fill,
        fillStyle="solid",
        strokeColor=stroke,
        strokeWidth=width,
        roughness=roughness,
        roundness={"type": 3},
        strokeStyle="dashed" if dashed else "solid",
    )
    if label is not None:
        shape["label"] = label
    return shape


def box_label(
    words: str,
    size: int = 15,
    family: int = CLEAN,
    colour: str = INK,
    align: str = "center",
    valign: str = "middle",
) -> dict:
    return dict(text=words, fontSize=size, fontFamily=family, strokeColor=colour, textAlign=align, verticalAlign=valign)


def arrow(el_id: str, x: float, y: float, points: list[list[float]], colour: str = INK, width: int = 3) -> dict:
    return dict(type="arrow", id=el_id, x=x, y=y, points=points, strokeColor=colour, strokeWidth=width, roughness=1)


class Board:
    def __init__(self) -> None:
        self.elements: list[dict] = []
        self.images: dict[str, Path] = {}

    def add(self, *elements: dict) -> None:
        self.elements.extend(elements)

    def sprite(self, el_id: str, showdown_id: str, x: float, y: float, size: float) -> None:
        self.images[showdown_id] = sprite_path(showdown_id)
        self.add(dict(type="image", id=el_id, fileId=showdown_id, x=x, y=y, width=size, height=size, status="saved"))


def build_header(b: Board) -> None:
    b.add(
        text("title", 0, 0, "Master Summary & Execution Plan — Causal Counterfactual Evaluation (#708)", 36, POSTER, INK),
        text(
            "subtitle",
            0,
            46,
            "Question: Do base OLMo models (1B–32B, no fine-tuning) reason over compositional battle mechanics, or rely on species names & keyword priming?",
            18,
            CLEAN,
            MUTED,
        ),
    )


def build_section1_ladder(b: Board, top: float) -> float:
    b.add(text("s1-h", 0, top, "1. The 6-Condition Causal Counterfactual Ladder (Each Condition Isolates One Hypothesis)", 24, POSTER, INK))

    hy = top + 34
    cols = [
        (0, 272, "Condition"),
        (280, 424, "Concrete VGC Intervention (T_orig → T_edited)"),
        (712, 324, "What Stays Fixed"),
        (1044, 436, "Expected Signal (Mechanical Reasoner)"),
    ]
    for i, (cx, cw, clbl) in enumerate(cols):
        b.add(rect(f"s1-ch-{i}", cx, hy, cw, 32, DARK_HDR, DARK_HDR, width=1, roughness=0, label=box_label(clbl, 14, CLEAN, PAPER)))

    rows = [
        (
            "0. Placebo Control",
            "Prompt Noise Floor",
            "Flip battle-inert details only: (M) ↔ (F) gender,\ncosmetic slot order swap, or neutral filler line.",
            "Same 5 species & full mechanics\nTrue battle win rate Δ WR = 0",
            "Flat (JSD ≈ 0, Δ log P ≈ 0).\nSets the noise floor all real edits must beat.",
            GREY_FILL, GREY_BADGE, GREY_STRONG, "incineroar",
        ),
        (
            "1. Invariance Counterfactual",
            "Role-Equivalent Swap",
            "Replace setter with same-role species:\nPelipper (Drizzle) ↔ Politoed (Drizzle);\nTorkoal (Drought) ↔ Ninetales (Drought).",
            "Different species name, SAME role\nRain/Sun synergy & WR stay high",
            "6th partner STAYS THE SAME (role-invariant).\nSpecies memorizers shift wrongly here!",
            TEAL_FILL, TEAL_BADGE, TEAL_STRONG, "politoed",
        ),
        (
            "2. 1-Line Atomic Edit",
            "Single-Variable Lever",
            "Edit literally ONE line on ONE Pokémon:\nPelipper: Drizzle → Keen Eye; - Tailwind → - Air Slash;\nFarigiraf: Timid 252 Spe → Quiet 0 Spe.",
            "Exact same 5 species names\nOther 4 teammates byte-for-byte fixed",
            "Targeted drop on dependent partner (e.g., Kingdra /\nVenusaur); anchors dose–response (Cond. 2 → 3).",
            BLUE_FILL, BLUE_BADGE, BLUE_STRONG, "pelipper",
        ),
        (
            "3. Composite Role Flip",
            "Full Archetype (#708)",
            "Flip all 5 sets together across multiple cores:\nFast Rain/Sun/Sand ↔ Slow Trick Room;\nstrip speed control; Physical ↔ Special.",
            "Exact same 5 species & order\nΔ solo freq = 0, Δ pair co-occur = 0",
            "Max mechanical shift (JSD & Δ log P > Cond. 2)\naligned with Rust Foul Play Δ WR > 0.",
            ORANGE_FILL, ORANGE_BADGE, ORANGE_STRONG, "torkoal",
        ),
        (
            "4. Polarity Trap",
            "Anti-Keyword Reversal",
            "Keep exact keyword, flip battle meaning:\nFast Farigiraf Imprison + Trick Room (BLOCKS TR!);\nPelipper Drizzle + Altaria Cloud Nine (cancels Rain).",
            "Same 5 species + exact keyword\n('Trick Room' / 'Drizzle') STILL present!",
            "Flips sign AGAINST keyword priming!\nP(Torkoal) drops (Δ log P < 0), matching Δ WR < 0.",
            RED_FILL, RED_BADGE, RED_STRONG, "farigiraf",
        ),
        (
            "5. Attribute Permutation",
            "Bag-of-Words-Preserving",
            "Swap item/spread owners between teammates:\nPelipper @ Damp Rock + Incineroar @ Sitrus\n↔ Pelipper @ Sitrus + Incineroar @ Damp Rock.",
            "100% IDENTICAL prompt word counts!\nΔ unigram tokens = 0, Δ keywords = 0",
            "Impossible for bag-of-words shortcuts.\nTracks which Pokémon owns which item/spread.",
            VIOLET_FILL, VIOLET_BADGE, VIOLET_STRONG, "dragonite",
        ),
    ]

    ry = hy + 38
    rh, rgap = 74, 8
    for idx, (ctitle, csub, cedit, cinv, cexp, cfill, cbadge, cstrong, sp) in enumerate(rows):
        y = ry + idx * (rh + rgap)
        b.add(rect(f"s1-r{idx}-0", 0, y, 272, rh, cbadge, cstrong, width=2))
        b.sprite(f"s1-sp{idx}", sp, 8, y + 13, 46)
        b.add(
            text(f"s1-t{idx}-0", 60, y + 14, ctitle, 15, CLEAN, INK),
            text(f"s1-s{idx}-0", 60, y + 38, csub, 13, HAND, cstrong),
        )
        b.add(
            rect(f"s1-r{idx}-1", 280, y, 424, rh, cfill, cstrong, width=1),
            text(f"s1-t{idx}-1", 290, y + 8, cedit, 12, CLEAN, INK),
        )
        b.add(
            rect(f"s1-r{idx}-2", 712, y, 324, rh, PAPER, cstrong, width=1, dashed=(idx >= 4)),
            text(f"s1-t{idx}-2", 722, y + 14, cinv, 12, CLEAN, INK),
        )
        b.add(
            rect(f"s1-r{idx}-3", 1044, y, 436, rh, cfill, cstrong, width=1),
            text(f"s1-t{idx}-3", 1054, y + 14, cexp, 12, CLEAN, cstrong if idx == 4 else INK),
        )

    # Guardrail strip (User's 3.2 insight!)
    gy = ry + len(rows) * (rh + rgap) + 4
    gh = 54
    b.add(
        rect(
            "s1-guard",
            0,
            gy,
            1480,
            gh,
            YELLOW_FILL,
            YELLOW_STRONG,
            width=2,
            label=box_label(
                "Partner Quality Guardrail (Multi-Core + Foul Play Pre-Screening): Avoid standalone goodstuffs (like Archaludon/Dragonite) as sole targets.\n"
                "Use mechanic-dependent partners — Venusaur/Lilligant (Sun), Kingdra/Ludicolo/Basculegion (Rain), Excadrill (Sand), Torkoal/Hatterene (TR) — keeping only pairs with |Δ WR| ≥ 10 pp.",
                13,
                CLEAN,
                INK,
            ),
        )
    )
    return gy + gh


def build_section2_measurement(b: Board, top: float) -> float:
    b.add(text("s2-h", 0, top, "2. Exact Base-Model Prompt, Three Probability-Shift Metrics & Triple Ground-Truth Decomposition", 24, POSTER, INK))

    by = top + 34
    bh = 258

    # Col A: Prompt + Dual Readout + Models
    b.add(
        rect("s2-c1", 0, by, 496, bh, BLUE_FILL, BLUE_STRONG, width=2),
        text("s2-c1-h", 14, by + 10, "Prompt, Models & Dual Readout", 17, CLEAN, BLUE_STRONG),
        rect(
            "s2-c1-b1",
            14,
            by + 40,
            468,
            72,
            PAPER,
            BLUE_STRONG,
            width=1,
            label=box_label(
                "Raw Showdown Document (Zero 2-Shot Exemplars)\n"
                "Header + 5 visible Pokémon pastes + blank line. No chat prompt.\n"
                "Formats: VGC 2024 Reg F (pre-cutoff) + Champions Reg M-B (0 hits).",
                12,
                CLEAN,
                INK,
                align="left",
            ),
        ),
        rect(
            "s2-c1-b2",
            14,
            by + 120,
            468,
            124,
            PAPER,
            BLUE_STRONG,
            width=1,
            label=box_label(
                "5 Base Checkpoints: OLMo 2 (1B, 7B, 13B, 32B) + OLMo 3 (7B)\n"
                "• Readout A (Species): Exact teacher-forced log-probs P_θ(s | T)\n"
                "  across all legal 6th species (~347 Reg M-B / ~400+ Reg F).\n"
                "• Readout B (Set Adaptation): Lock all 6 species; test if teammate\n"
                "  edits flip Slot 6's build (Quiet 0 Spe TR vs Fast, Item Clause).",
                12,
                CLEAN,
                INK,
                align="left",
            ),
        ),
    )

    # Col B: Three Probability-Shift Metrics
    b.add(
        rect("s2-c2", 514, by, 456, bh, VIOLET_FILL, VIOLET_STRONG, width=2),
        text("s2-c2-h", 528, by + 10, "Three Probability-Shift Metrics", 17, CLEAN, VIOLET_STRONG),
        rect(
            "s2-m1",
            528,
            by + 40,
            428,
            62,
            PAPER,
            VIOLET_STRONG,
            width=1,
            label=box_label(
                "1. Jensen–Shannon Divergence (JSD)  [0 to 1]\nDid the full 6th-slot probability distribution move at all? (Unsigned)",
                12,
                CLEAN,
                INK,
                align="left",
            ),
        ),
        rect(
            "s2-m2",
            528,
            by + 110,
            428,
            62,
            PAPER,
            VIOLET_STRONG,
            width=1,
            label=box_label(
                "2. Top-k Swap Rate (Top-1 & Top-5)\nHow often did the model's actual top-ranked 6th picks change?",
                12,
                CLEAN,
                INK,
                align="left",
            ),
        ),
        rect(
            "s2-m3",
            528,
            by + 180,
            428,
            64,
            PAPER,
            VIOLET_STRONG,
            width=1,
            label=box_label(
                "3. Directional Log-Odds Shift  Δ log P_θ(s)\nlog P(s | T_edit) − log P(s | T_orig): did favored rise & disfavored fall?",
                12,
                CLEAN,
                INK,
                align="left",
            ),
        ),
    )

    # Col C: Triple Ground-Truth Attribution
    b.add(
        rect("s2-c3", 988, by, 492, bh, TEAL_FILL, TEAL_STRONG, width=2),
        text("s2-c3-h", 1002, by + 10, "Triple Ground-Truth Decomposition", 17, CLEAN, TEAL_STRONG),
        rect(
            "s2-t1",
            1002,
            by + 40,
            464,
            64,
            ORANGE_FILL,
            ORANGE_STRONG,
            width=1,
            label=box_label(
                "Exact Pretraining Keyword Prior ($0 Infini-gram)\nΔ log InfiniGram(edit tokens, s) in OLMo-mix-1124\nMeasures memorized word association (e.g., 'Trick Room' ↔ Torkoal).",
                12,
                CLEAN,
                INK,
                align="left",
            ),
        ),
        rect(
            "s2-t2",
            1002,
            by + 112,
            464,
            64,
            PAPER,
            TEAL_STRONG,
            width=1,
            label=box_label(
                "Executable Battle Oracle (Shuffled-Slot Rust Foul Play)\nΔ WR(s) under Reg M-B policy_id = 15 (10k iters, leads-first 2.5k+500,\nlazy expand, early stop) & Reg F policy_id = 1 (matchup_regf.sqlite).",
                12,
                CLEAN,
                INK,
                align="left",
            ),
        ),
        rect(
            "s2-t3",
            1002,
            by + 184,
            464,
            60,
            TEAL_BADGE,
            TEAL_STRONG,
            width=1,
            label=box_label(
                "Partial Regression: Δ log P_θ(s) ≈ β_corpus · Δ log IG + β_mech · Δ WR\nProves whether β_mech > 0 AFTER controlling for exact corpus counts!",
                12,
                CLEAN,
                INK,
            ),
        ),
    )
    return by + bh


def build_section3_outcomes(b: Board, top: float) -> float:
    b.add(text("s3-h", 0, top, "3. Four Cleanly Separated Scientific Outcomes (Any Result Is Publishable)", 24, POSTER, INK))

    cy = top + 34
    ch = 114
    cw = 355
    gap = 20
    cards = [
        (
            "A. Species-Name Memorization",
            "JSD ≈ 0 on role edits; shifts wrongly on\nPelipper → Politoed invariance test.\nModel only reads the 5 species names.",
            GREY_FILL, GREY_BADGE, GREY_STRONG,
        ),
        (
            "B. Arbitrary Prompt Noise",
            "JSD > 0 & Top-k swaps happen, but\nΔ log P ⊥ Δ WR (Placebo ≈ role edits).\nEdits wiggle logits without battle logic.",
            YELLOW_FILL, YELLOW_BADGE, YELLOW_STRONG,
        ),
        (
            "C. Lexical Keyword Priming",
            "Passes simple edits (Cond. 2–3), FAILS\nPolarity Trap (4) & Attr. Perm. (5).\nβ_corpus > 0, β_mech ≈ 0 (word shortcut).",
            RED_FILL, RED_BADGE, RED_STRONG,
        ),
        (
            "D. Mechanical Role Reasoning",
            "Flat on Placebo & Invariance; tracks Δ WR\non 2–3; PASSES Polarity Trap & Attr. Perm.\nβ_mech > 0 (check Reg M-B transfer!).",
            TEAL_FILL, TEAL_BADGE, TEAL_STRONG,
        ),
    ]
    for i, (otitle, obody, ofill, obadge, ostrong) in enumerate(cards):
        x = i * (cw + gap)
        b.add(
            rect(f"s3-c{i}", x, cy, cw, ch, ofill, ostrong, width=2),
            rect(f"s3-p{i}", x + 10, cy + 8, cw - 20, 28, obadge, ostrong, width=1, label=box_label(otitle, 14, CLEAN, INK)),
            text(f"s3-b{i}", x + 12, cy + 44, obody, 12, CLEAN, INK),
        )
    return cy + ch


def build_section4_roadmap(b: Board, top: float) -> float:
    b.add(text("s4-h", 0, top, "4. What #708 Has to Do First → Last (Ordered 5-Step Execution Plan)", 24, POSTER, BLUE_STRONG))

    sy = top + 36
    sh = 140
    sw = 274
    gap = 27.5
    steps = [
        (
            "Step 1 · Lock & Update #708",
            "Rewrite #708 body with the\n6-condition ladder, standard\nnames, |Δ WR| ≥ 10 pp gate,\nand dated decision comment.",
            BLUE_FILL, BLUE_BADGE, BLUE_STRONG,
        ),
        (
            "Step 2 · Build & Validate",
            "Author Sun, Rain, Sand & TR\nteams across Conditions 0–5\non Reg F & Reg M-B; pass\n100% Showdown validation.",
            ORANGE_FILL, ORANGE_BADGE, ORANGE_STRONG,
        ),
        (
            "Step 3 · Run Both Oracles",
            "Pre-screen pairs via Rust\nFoul Play (policy 15 / 1) to\nconfirm |Δ WR| ≥ 10 pp;\nquery $0 Infini-gram counts.",
            TEAL_FILL, TEAL_BADGE, TEAL_STRONG,
        ),
        (
            "Step 4 · Score Base OLMo",
            "Eye-read 2–3 smoke prompts,\nthen score Readout A & B on\nOLMo 2 (1B–32B) + OLMo 3 7B\n(Colab first; Modal approval).",
            VIOLET_FILL, VIOLET_BADGE, VIOLET_STRONG,
        ),
        (
            "Step 5 · Verdict & Report",
            "Run β_corpus vs. β_mech\nregression, render ECharts\nfigures, post result-first\nverdict on #708 & #515.",
            YELLOW_FILL, YELLOW_BADGE, YELLOW_STRONG,
        ),
    ]

    for i, (stitle, sbody, sfill, sbadge, sstrong) in enumerate(steps):
        x = i * (sw + gap)
        b.add(
            rect(f"s4-c{i}", x, sy, sw, sh, sfill, sstrong, width=2),
            rect(f"s4-p{i}", x + 10, sy + 10, sw - 20, 30, sbadge, sstrong, width=1, label=box_label(stitle, 14, CLEAN, INK)),
            text(f"s4-b{i}", x + 14, sy + 50, sbody, 12, CLEAN, INK),
        )
        if i < len(steps) - 1:
            b.add(arrow(f"s4-a{i}", x + sw + 2, sy + sh / 2, [[0, 0], [gap - 4, 0]], INK, width=3))

    return sy + sh


def build_scene() -> Board:
    b = Board()
    build_header(b)
    y1 = build_section1_ladder(b, top=86)
    y2 = build_section2_measurement(b, top=y1 + 26)
    y3 = build_section3_outcomes(b, top=y2 + 26)
    y4 = build_section4_roadmap(b, top=y3 + 26)
    b.add(
        text(
            "footer",
            0,
            y4 + 14,
            "Parent map #515 · Companion probes: #706 (archetype flip), #707 (frequency vs co-occurrence vs synergy), #711 (random weak exemplars). Held-out Reg M-B ranks 51–100 stay untouched.",
            14,
            HAND,
            MUTED,
        )
    )
    return b


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    board = build_scene()
    written = render_scene(board.elements, out_dir, NAME, scale=2, images=board.images)
    shown = " ".join(texts_of(out_dir / f"{NAME}.excalidraw"))
    for token in ("Invariance Counterfactual", "Attribute Permutation", "Polarity Trap", "Step 1", "policy_id = 15", "β_mech"):
        assert token in shown, f"Missing expected text {token!r}"
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
