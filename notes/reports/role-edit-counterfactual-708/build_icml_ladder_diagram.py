"""Draw the ICML-grade 5-Level Causal Counterfactual Ladder & Triple Attribution design for #708 as an Excalidraw scene.

Exports three files beside this script:
  icml-counterfactual-ladder-708.excalidraw
  icml-counterfactual-ladder-708-light.png
  icml-counterfactual-ladder-708-dark.png
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from excalidraw_table import render_scene, texts_of  # noqa: E402

NAME = "icml-counterfactual-ladder-708"
SPRITE_STORES = [
    ROOT / "notes" / "Blog" / "visuals" / "search-loop" / "sprites",
    ROOT / "notes" / "reports" / "species-option-limit-683" / "extra-sprites",
]

# Excalidraw dual-theme palette (#699 / excalidraw_table.py)
INK = "#1e1e1e"
MUTED = "#495057"
PAPER = "#ffffff"
GREY_FILL, GREY_BADGE, GREY_STRONG = "#f8f9fa", "#dee2e6", "#495057"
BLUE_FILL, BLUE_BADGE, BLUE_STRONG = "#e7f5ff", "#a5d8ff", "#1971c2"
ORANGE_FILL, ORANGE_BADGE, ORANGE_STRONG = "#fff4e6", "#ffd8a8", "#e8590c"
RED_FILL, RED_BADGE, RED_STRONG = "#fff5f5", "#ffc9c9", "#c92a2a"
VIOLET_FILL, VIOLET_BADGE, VIOLET_STRONG = "#f3f0ff", "#d0bfff", "#6741d9"
TEAL_FILL, TEAL_BADGE, TEAL_STRONG = "#e6fcf5", "#96f2d7", "#099268"
YELLOW_FILL, YELLOW_BADGE, YELLOW_STRONG = "#fff9db", "#ffec99", "#b86b00"

HAND, CLEAN, POSTER = 5, 6, 7


def sprite_path(showdown_id: str) -> Path:
    for store in SPRITE_STORES:
        candidate = store / f"{showdown_id}.png"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing sprite for {showdown_id!r}")


def text(el_id: str, x: float, y: float, words: str, size: int = 18, family: int = CLEAN, colour: str = INK, **extra) -> dict:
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
    size: int = 16,
    family: int = CLEAN,
    colour: str = INK,
    align: str = "center",
    valign: str = "middle",
) -> dict:
    return dict(text=words, fontSize=size, fontFamily=family, strokeColor=colour, textAlign=align, verticalAlign=valign)


def arrow(el_id: str, x: float, y: float, points: list[list[float]], colour: str = INK, width: int = 2, dashed: bool = False) -> dict:
    return dict(
        type="arrow",
        id=el_id,
        x=x,
        y=y,
        points=points,
        strokeColor=colour,
        strokeWidth=width,
        roughness=1,
        strokeStyle="dashed" if dashed else "solid",
    )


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
        text("title", 0, 0, "ICML-Grade Causal Counterfactual Ladder on Base OLMo Models (#708)", 38, POSTER, INK),
        text(
            "subtitle",
            0,
            50,
            "Core ML Question: Do base language models reason over compositional game mechanics, or rely on species and keyword co-occurrence?",
            19,
            CLEAN,
            MUTED,
        ),
        rect(
            "why-upgrade",
            0,
            84,
            1480,
            46,
            YELLOW_FILL,
            YELLOW_STRONG,
            width=1,
            label=box_label(
                "Why 1 composite edit is not enough for ICML: even with fixed species names, inserting 'Trick Room' or 'Drizzle' can trigger lexical keyword priming. Each rung below kills one more confound.",
                16,
                HAND,
                YELLOW_STRONG,
            ),
        ),
    )


def build_band1_ladder(b: Board, top: float) -> None:
    b.add(text("b1-head", 0, top, "1. Five-Level Causal Counterfactual Ladder (Eliminating One Confound Per Rung)", 26, POSTER, INK))

    # Column headers
    hy = top + 38
    cols = [
        (0, 268, "Causal Rung"),
        (276, 396, "Controlled Edit (T_orig → T_edited)"),
        (680, 344, "Held Strictly Invariant"),
        (1032, 448, "Confound Eliminated & Predicted Signal"),
    ]
    for i, (cx, cw, clbl) in enumerate(cols):
        b.add(
            rect(
                f"col-h-{i}",
                cx,
                hy,
                cw,
                34,
                "#343a40",
                "#343a40",
                width=1,
                roughness=0,
                label=box_label(clbl, 15, CLEAN, PAPER),
            )
        )

    rungs = [
        (
            "Level 0 · Placebo",
            "Specificity &\nNoise Floor",
            "Flip mechanically inert fields only:\nGender (M) ↔ (F), cosmetic slot reorder,\nor equivalent neutral filler line.",
            "• All 5 species & full team mechanics\n• True battle win rate Δ WR = 0\n• Same token budget & prompt syntax",
            "Measures prompt-brittleness noise floor.\nTrue mechanical reasoner stays flat (JSD ≈ 0);\nsets the baseline every higher rung must beat.",
            GREY_FILL,
            GREY_BADGE,
            GREY_STRONG,
            "incineroar",
        ),
        (
            "Level 1 · 1-Line Atomic",
            "Minimal Single-\nVariable Edit",
            "Edit literally ONE line on ONE Pokémon:\n• Pelipper: Ability Drizzle → Keen Eye\n• Pelipper: - Tailwind → - Air Slash\n• Farigiraf: Timid 252 Spe → Quiet 0 Spe",
            "• All 5 species names & order (Δ = 0)\n• Other 4 teammates byte-for-byte fixed\n• Other 7 fields of edited Pokémon fixed",
            "Isolates exact single-variable causal levers\n(ability vs. move vs. item vs. speed spread)\nand starts the dose–response curve (L1 → L2).",
            BLUE_FILL,
            BLUE_BADGE,
            BLUE_STRONG,
            "pelipper",
        ),
        (
            "Level 2 · Composite",
            "Full Archetype Flip\n(#708 Core)",
            "Coordinated multi-field flip across all 5 sets:\nFast Rain + Tailwind core ↔ Slow 0 Spe Trick\nRoom core (plus Physical ↔ Special & Weather).",
            "• Exact same 5 species names (Δ freq = 0)\n• Exact same species pairs (Δ co-occur = 0)\n• Zero 2-shot exemplars (no Slot-6 copy)",
            "Eliminates species memorization & gives max\nmechanical signal. Tests monotonic scaling\nfrom 1-line (L1) → full-team dose (L2).",
            ORANGE_FILL,
            ORANGE_BADGE,
            ORANGE_STRONG,
            "torkoal",
        ),
        (
            "Level 3 · Polarity Trap",
            "Anti-Keyword Reversal\n(ICML Key Control)",
            "Keep the exact trigger keyword, flip mechanics:\n• Farigiraf: Imprison + Trick Room (BLOCKS TR!)\n• Pelipper Drizzle + Altaria Cloud Nine (NO Rain)\n• Teammate takes partner's mandatory item",
            "• All 5 species names identical\n• Exact trigger keyword ('Trick Room' /\n  'Drizzle') STILL present in the prompt!",
            "KILLER TEST against lexical keyword priming!\nKeyword co-occurrence predicts Δ log P > 0;\ntrue mechanics (Foul Play Δ WR) predicts < 0!",
            RED_FILL,
            RED_BADGE,
            RED_STRONG,
            "farigiraf",
        ),
        (
            "Level 4 · Binding Swap",
            "Zero-Δ Bag-of-Words\nPermutation",
            "Permute items or spreads BETWEEN teammates:\n• Pelipper @ Damp Rock + Incineroar @ Sitrus\n  ↔ Pelipper @ Sitrus + Incineroar @ Damp Rock\n• Swap Choice Scarf ↔ Iron Ball across roles",
            "• 100% IDENTICAL prompt token multiset!\n• Δ unigram word counts = 0\n• Δ species = 0 AND Δ keyword counts = 0",
            "Impossible for ANY bag-of-words or keyword\nco-occurrence heuristic! Requires true entity-\nattribute binding (who holds what).",
            VIOLET_FILL,
            VIOLET_BADGE,
            VIOLET_STRONG,
            "dragonite",
        ),
    ]

    ry0 = hy + 42
    row_h = 98
    row_gap = 10
    for idx, (rtitle, rsub, redit, rinv, rconf, rfill, rbadge, rstrong, sp_id) in enumerate(rungs):
        y = ry0 + idx * (row_h + row_gap)
        # Col 0: Badge + sprite
        b.add(rect(f"r-{idx}-c0", 0, y, 268, row_h, rbadge, rstrong, width=2))
        b.sprite(f"r-{idx}-sp", sp_id, 10, y + 23, 52)
        b.add(
            text(f"r-{idx}-t0", 70, y + 18, rtitle, 16, CLEAN, INK),
            text(f"r-{idx}-s0", 70, y + 44, rsub, 13, HAND, rstrong),
        )
        # Col 1: Edit
        b.add(
            rect(f"r-{idx}-c1", 276, y, 396, row_h, rfill, rstrong, width=1),
            text(f"r-{idx}-t1", 288, y + 10, redit, 13, CLEAN, INK),
        )
        # Col 2: Invariant
        b.add(
            rect(f"r-{idx}-c2", 680, y, 344, row_h, PAPER, rstrong, width=1, dashed=(idx >= 3)),
            text(f"r-{idx}-t2", 692, y + 12, rinv, 13, CLEAN, INK),
        )
        # Col 3: Confound eliminated
        b.add(
            rect(f"r-{idx}-c3", 1032, y, 448, row_h, rfill, rstrong, width=1),
            text(f"r-{idx}-t3", 1044, y + 12, rconf, 13, CLEAN, rstrong if idx == 3 else INK),
        )


def build_band2_readout_and_triangle(b: Board, top: float) -> None:
    b.add(
        arrow("b1-to-b2-l", 220, top - 40, [[0, 0], [0, 32]], VIOLET_STRONG, width=3),
        arrow("b1-to-b2-r", 1260, top - 40, [[0, 0], [0, 32]], TEAL_STRONG, width=3),
        text("b1-to-b2-lbl", 300, top - 34, "Every counterfactual pair across Levels 0–4 is scored on both readouts and decomposed across 3 ground truths", 16, HAND, MUTED),
    )

    b.add(text("b2-head", 0, top, "2. Dual Model Readout  ×  Triple Ground-Truth Causal Attribution", 26, POSTER, INK))

    by = top + 40
    bh = 344

    # Left Panel: Dual Readout + Scaling Matrix
    lx, lw = 0, 690
    b.add(
        rect("readout-box", lx, by, lw, bh, VIOLET_FILL, VIOLET_STRONG, width=2),
        text("readout-h", lx + 16, by + 12, "Dual Base-OLMo Readout (Zero Fine-Tuning, Zero 2-Shot Copying)", 18, CLEAN, VIOLET_STRONG),
        rect(
            "readout-a",
            lx + 16,
            by + 46,
            lw - 32,
            88,
            PAPER,
            VIOLET_STRONG,
            width=1,
            label=box_label(
                "Readout A — 6th-Slot Species Distribution  P_θ(s | T_orig) vs. P_θ(s | T_edited)\n"
                "Exact teacher-forced log-probs over all legal candidate species (~347 Reg M-B / ~400+ Reg F).\n"
                "Metrics: Jensen–Shannon divergence (JSD), top-k swap rate, directional Δ log P_θ(s).",
                13,
                CLEAN,
                INK,
                align="left",
            ),
        ),
        rect(
            "readout-b",
            lx + 16,
            by + 146,
            lw - 32,
            88,
            PAPER,
            VIOLET_STRONG,
            width=1,
            label=box_label(
                "Readout B — Conditional Set Adaptation (ALL 6 Species Locked!)\n"
                "Fix Slot 6's species too (e.g., Farigiraf or Kingambit — Δ 6-species set = 0). Measure whether\n"
                "editing teammates 1–5 flips Slot 6's own build: Quiet 0 Spe Trick Room vs. Fast Timid, or Item Clause.",
                13,
                CLEAN,
                INK,
                align="left",
            ),
        ),
        rect(
            "readout-grid",
            lx + 16,
            by + 246,
            lw - 32,
            84,
            VIOLET_BADGE,
            VIOLET_STRONG,
            width=1,
            label=box_label(
                "Scaling, Cutoff & Generalization Matrix\n"
                "• Scale: OLMo 2 1B → 7B → 13B → 32B  +  Cutoff: OLMo 3 7B (mid-2025 vs Dec 2023)\n"
                "• Formats: VGC 2024 Reg F (pre-cutoff) vs. Champions Reg M-B (0-hit post-cutoff control, #520)",
                13,
                CLEAN,
                INK,
                align="left",
            ),
        ),
    )

    # Right Panel: Triple Ground-Truth Attribution Triangle (unique to OLMo + Foul Play)
    rx, rw = 710, 770
    b.add(
        rect("tri-box", rx, by, rw, bh, TEAL_FILL, TEAL_STRONG, width=2),
        text("tri-h", rx + 16, by + 12, "Triple Ground-Truth Causal Attribution (Unique to Open-Data OLMo + Foul Play)", 18, CLEAN, TEAL_STRONG),
        # Top node: Model shift
        rect(
            "tri-model",
            rx + 215,
            by + 48,
            340,
            66,
            VIOLET_FILL,
            VIOLET_STRONG,
            width=2,
            label=box_label("1. Base Model Counterfactual Shift\nΔ log P_θ(s | T_orig → T_edited)", 14, CLEAN, INK),
        ),
        # Bottom-left node: Exact Infini-gram corpus co-occurrence
        rect(
            "tri-corpus",
            rx + 18,
            by + 150,
            348,
            88,
            ORANGE_FILL,
            ORANGE_STRONG,
            width=2,
            label=box_label(
                "2. Exact Pretraining Keyword Prior ($0)\nΔ log InfiniGram(edit tokens, s) in OLMo-mix-1124\nMeasures surface keyword co-occurrence\n(e.g., 'Trick Room' ↔ Torkoal in training text)",
                13,
                CLEAN,
                INK,
            ),
        ),
        # Bottom-right node: Rust Foul Play oracle
        rect(
            "tri-battle",
            rx + 404,
            by + 150,
            348,
            88,
            PAPER,
            TEAL_STRONG,
            width=2,
            label=box_label(
                "3. Executable Battle Oracle (Rust Foul Play)\nΔ WR_FoulPlay(s | T_orig → T_edited)\nReg M-B policy_id = 15 (10k iters, leads-first)\n& Reg F policy_id = 1 (shuffled-slot battles)",
                13,
                CLEAN,
                INK,
            ),
        ),
        # Arrows connecting triangle
        arrow("tri-a1", rx + 295, by + 116, [[0, 0], [-95, 32]], ORANGE_STRONG, width=2),
        arrow("tri-a2", rx + 475, by + 116, [[0, 0], [95, 32]], TEAL_STRONG, width=2),
        arrow("tri-a3", rx + 368, by + 194, [[0, 0], [34, 0]], MUTED, width=2, dashed=True),
        # Regression bar at bottom of right panel
        rect(
            "tri-reg",
            rx + 18,
            by + 252,
            rw - 36,
            78,
            PAPER,
            TEAL_STRONG,
            width=2,
            label=box_label(
                "Partial-Variance Decomposition (Separating Memorization from Mechanics)\n"
                "Δ log P_θ(s)  ≈  β_corpus · Δ log InfiniGram(T, s)  +  β_mech · Δ WR_FoulPlay(s)  +  ε\n"
                "Tests whether β_mech > 0 AFTER controlling for exact pretraining keyword co-occurrence!",
                13,
                CLEAN,
                INK,
            ),
        ),
    )


def build_band3_icml_claims(b: Board, top: float) -> None:
    b.add(text("b3-head", 0, top, "3. Four Falsifiable ICML Paper Hypotheses Tested by This Single Experiment", 26, POSTER, INK))

    cy = top + 40
    ch = 154
    cw = 355
    gap = 20
    claims = [
        (
            "H1 · Specificity & Dose–Response",
            "L0 (Placebo) < L1 (1-Line) < L2 (Composite)",
            "Model shifts beat the Level 0 inert noise\nfloor and grow monotonically with causal\ndose — tracking Foul Play Δ WR dose.",
            BLUE_FILL,
            BLUE_BADGE,
            BLUE_STRONG,
        ),
        (
            "H2 · Keyword Priming vs. Polarity",
            "Level 3: Imprison + Trick Room Trap",
            "Does scaling 1B → 32B flip polarity to match\nFoul Play (β_mech > 0), or show inverse\nscaling where keyword priming gets worse?",
            RED_FILL,
            RED_BADGE,
            RED_STRONG,
        ),
        (
            "H3 · Entity-Attribute Binding",
            "Level 4: Zero-Δ Bag-of-Words Swap",
            "When prompt word counts are 100% fixed,\ndoes OLMo track which Pokémon holds\nDamp Rock / Scarf / Iron Ball?",
            VIOLET_FILL,
            VIOLET_BADGE,
            VIOLET_STRONG,
        ),
        (
            "H4 · Corpus vs. Post-Cutoff Transfer",
            "Reg F (Seen) vs. Reg M-B (0 Hits)",
            "After partialling out exact Infini-gram\nkeyword counts, does mechanical alignment\nβ_mech survive on unseen Champions Reg M-B?",
            TEAL_FILL,
            TEAL_BADGE,
            TEAL_STRONG,
        ),
    ]
    for i, (htitle, hsub, hbody, hfill, hbadge, hstrong) in enumerate(claims):
        x = i * (cw + gap)
        b.add(
            rect(f"h-card-{i}", x, cy, cw, ch, hfill, hstrong, width=2),
            rect(
                f"h-pill-{i}",
                x + 12,
                cy + 10,
                cw - 24,
                32,
                hbadge,
                hstrong,
                width=1,
                label=box_label(htitle, 15, CLEAN, INK),
            ),
            text(f"h-sub-{i}", x + 14, cy + 50, hsub, 14, CLEAN, hstrong),
            text(f"h-body-{i}", x + 14, cy + 78, hbody, 13, CLEAN, INK),
        )


def build_scene() -> Board:
    b = Board()
    build_header(b)
    build_band1_ladder(b, top=146)
    build_band2_readout_and_triangle(b, top=804)
    build_band3_icml_claims(b, top=1212)
    b.add(
        text(
            "footer",
            0,
            1422,
            "Builds on #515 (OLMo 2/3 scaling map), #520 ($0 Infini-gram trace), #706 (archetype flip), #707 (frequency vs synergy), and #712 (Rust Foul Play policy_id = 15). Sprites: PokeAPI.",
            15,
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
    for token in ("Level 0", "Level 3", "Imprison", "Level 4", "Damp Rock", "InfiniGram", "policy_id = 15", "Readout B"):
        assert token in shown, f"Missing expected text {token!r}"
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
