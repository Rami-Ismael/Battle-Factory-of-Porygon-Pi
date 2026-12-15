"""Draw a clear Excalidraw visual explaining STIM (Li et al., EMNLP 2025) and how it connects to #708.

Exports three files beside this script:
  stim-visual-708.excalidraw
  stim-visual-708-light.png
  stim-visual-708-dark.png
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from excalidraw_table import render_scene, texts_of  # noqa: E402

NAME = "stim-visual-708"
SPRITE_STORES = [
    ROOT / "notes" / "Blog" / "visuals" / "search-loop" / "sprites",
    ROOT / "notes" / "reports" / "species-option-limit-683" / "extra-sprites",
]

INK = "#1e1e1e"
MUTED = "#495057"
PAPER = "#ffffff"
BLUE_FILL, BLUE_BADGE, BLUE_STRONG = "#e7f5ff", "#a5d8ff", "#1971c2"
VIOLET_FILL, VIOLET_BADGE, VIOLET_STRONG = "#f3f0ff", "#d0bfff", "#6741d9"
ORANGE_FILL, ORANGE_BADGE, ORANGE_STRONG = "#fff4e6", "#ffd8a8", "#e8590c"
RED_FILL, RED_BADGE, RED_STRONG = "#fff5f5", "#ffc9c9", "#c92a2a"
TEAL_FILL, TEAL_BADGE, TEAL_STRONG = "#e6fcf5", "#96f2d7", "#099268"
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


def build_scene() -> Board:
    b = Board()

    # Header
    b.add(
        text("title", 0, 0, "How STIM Diagnoses Memorization, One Token at a Time", 38, POSTER, INK),
        text(
            "subtitle",
            0,
            48,
            "STIM (Li et al., EMNLP 2025) checks pretraining co-occurrence at three context distances to see why a model picked a token.",
            18,
            CLEAN,
            MUTED,
        ),
    )

    # --- BAND 1: Token Timeline + 3 Co-Occurrence Distance Arcs ---
    b1_top = 104
    b.add(text("b1-head", 0, b1_top, "1. Tracing One Predicted Token Back to Three Context Distances", 24, POSTER, INK))

    # Three cleanly separated stepped arcs ABOVE the boxes so zero lines cross text!
    box_y = b1_top + 150
    box_h = 132

    # Box positions (total width = 1400)
    x_long, w_long = 0, 396
    x_mid, w_mid = 424, 316
    x_loc, w_loc = 768, 304
    x_tok, w_tok = 1104, 296

    # Long-range stepped arc (top track, Blue)
    y_long_arc = b1_top + 48
    b.add(
        arrow(
            "arc-long",
            x_long + 190,
            box_y - 2,
            [[0, 0], [0, -(box_y - y_long_arc)], [x_tok + 190 - (x_long + 190), -(box_y - y_long_arc)], [x_tok + 190 - (x_long + 190), -2]],
            BLUE_STRONG,
            width=3,
        ),
        rect(
            "arc-long-lbl",
            x_long + 390,
            y_long_arc - 16,
            410,
            30,
            BLUE_BADGE,
            BLUE_STRONG,
            width=1,
            label=box_label("Long-range pull from prompt (= Keyword Priming!)", 14, CLEAN, INK),
        ),
    )

    # Mid-range stepped arc (middle track, Violet)
    y_mid_arc = b1_top + 84
    b.add(
        arrow(
            "arc-mid",
            x_mid + 158,
            box_y - 2,
            [[0, 0], [0, -(box_y - y_mid_arc)], [x_tok + 140 - (x_mid + 158), -(box_y - y_mid_arc)], [x_tok + 140 - (x_mid + 158), -2]],
            VIOLET_STRONG,
            width=3,
        ),
        rect(
            "arc-mid-lbl",
            x_mid + 215,
            y_mid_arc - 15,
            320,
            28,
            VIOLET_BADGE,
            VIOLET_STRONG,
            width=1,
            label=box_label("Mid-range pull from earlier steps / slots", 13, CLEAN, INK),
        ),
    )

    # Local stepped arc (bottom track, Orange)
    y_loc_arc = b1_top + 118
    b.add(
        arrow(
            "arc-loc",
            x_loc + 152,
            box_y - 2,
            [[0, 0], [0, -(box_y - y_loc_arc)], [x_tok + 86 - (x_loc + 152), -(box_y - y_loc_arc)], [x_tok + 86 - (x_loc + 152), -2]],
            ORANGE_STRONG,
            width=3,
        ),
        rect(
            "arc-loc-lbl",
            x_loc + 170,
            y_loc_arc - 14,
            224,
            26,
            ORANGE_BADGE,
            ORANGE_STRONG,
            width=1,
            label=box_label("Local n-gram pull (nearby)", 13, CLEAN, INK),
        ),
    )

    # Four sequence boxes along the timeline
    # Box 1: Initial Prompt (Long-range source)
    b.add(
        rect("seq-long", x_long, box_y, w_long, box_h, BLUE_FILL, BLUE_STRONG, width=2),
        rect("seq-long-hdr", x_long + 12, box_y + 10, w_long - 24, 28, BLUE_BADGE, BLUE_STRONG, width=1, label=box_label("Input Prompt (Long-Range Source)", 14, CLEAN, INK)),
    )
    b.sprite("sp-farigiraf", "farigiraf", x_long + 14, box_y + 48, 66)
    b.add(
        text("seq-long-t", x_long + 90, box_y + 46, "Farigiraf @ Focus Sash\n- Imprison  (blocks TR!)\n- Trick Room   <-- keyword\n+ 4 fast teammates", 13, CLEAN, INK),
    )

    # Box 2: Earlier context (Mid-range source)
    b.add(
        rect("seq-mid", x_mid, box_y, w_mid, box_h, VIOLET_FILL, VIOLET_STRONG, width=2),
        rect("seq-mid-hdr", x_mid + 12, box_y + 10, w_mid - 24, 28, VIOLET_BADGE, VIOLET_STRONG, width=1, label=box_label("Earlier Steps (Mid-Range)", 14, CLEAN, INK)),
        text("seq-mid-t", x_mid + 16, box_y + 48, "Earlier sentences, earlier\nreasoning steps, or slots\n3 to 5 of the Showdown\npaste before the target.", 13, CLEAN, INK),
    )

    # Box 3: Immediate neighbors (Local source)
    b.add(
        rect("seq-loc", x_loc, box_y, w_loc, box_h, ORANGE_FILL, ORANGE_STRONG, width=2),
        rect("seq-loc-hdr", x_loc + 12, box_y + 10, w_loc - 24, 28, ORANGE_BADGE, ORANGE_STRONG, width=1, label=box_label("Immediate Words (Local)", 14, CLEAN, INK)),
        text("seq-loc-t", x_loc + 16, box_y + 48, "Last few adjacent tokens\nright before the blank:\n\"...Protect\\n\\n\" or local\nphrase habits.", 13, CLEAN, INK),
    )

    # Box 4: Target predicted token
    b.add(
        rect("seq-tok", x_tok, box_y, w_tok, box_h, RED_FILL, RED_STRONG, width=2),
        rect("seq-tok-hdr", x_tok + 12, box_y + 10, w_tok - 24, 28, RED_BADGE, RED_STRONG, width=1, label=box_label("Predicted Token Under Audit", 14, CLEAN, INK)),
    )
    b.sprite("sp-torkoal", "torkoal", x_tok + 16, box_y + 48, 66)
    b.add(
        text("seq-tok-t1", x_tok + 92, box_y + 52, "Torkoal", 22, POSTER, RED_STRONG),
        text("seq-tok-t2", x_tok + 92, box_y + 84, "Was this reasoned,\nor pulled from memory?", 13, HAND, INK),
    )

    # --- BAND 2: Three Source Cards ---
    b2_top = box_y + box_h + 32
    b.add(text("b2-head", 0, b2_top, "2. What Each STIM Memorization Score Catches", 24, POSTER, INK))

    cy = b2_top + 36
    ch = 212
    cw = 448
    gap = 28
    cards = [
        (
            "Local Co-Occurrence (Nearby n-grams)",
            "Checks pretraining frequency of the predicted\ntoken right next to its immediate neighbors.\n\n"
            "EMNLP 2025 finding: dominant driver of wrong\ntokens (up to 67% of reasoning errors).\n\n"
            "Pokémon parallel: writing '252' or repeating\n'Focus Sash' purely from local syntax habits.",
            ORANGE_FILL, ORANGE_BADGE, ORANGE_STRONG,
        ),
        (
            "Mid-Range Co-Occurrence (Earlier Steps)",
            "Checks pretraining co-occurrence with words\nfrom earlier sentences or the previous step.\n\n"
            "EMNLP 2025 finding: captures template drift\nwhere an early phrase steers later tokens.\n\n"
            "Pokémon parallel: an earlier slot's moveset\nsteering later slots onto a memorized template.",
            VIOLET_FILL, VIOLET_BADGE, VIOLET_STRONG,
        ),
        (
            "Long-Range Co-Occurrence (Input Prompt)",
            "Checks pretraining co-occurrence directly with\nkeywords way back in the initial prompt.\n\n"
            "EMNLP 2025 finding: catches models copying\nan answer from a prompt cue without thinking.\n\n"
            "Pokémon parallel (#708): 'Trick Room' in Slot 2\npulls 'Torkoal' even when 'Imprison' blocks it!",
            BLUE_FILL, BLUE_BADGE, BLUE_STRONG,
        ),
    ]
    for i, (ctitle, cbody, cfill, cbadge, cstrong) in enumerate(cards):
        cx = i * (cw + gap)
        b.add(
            rect(f"c-{i}", cx, cy, cw, ch, cfill, cstrong, width=2),
            rect(f"c-h-{i}", cx + 12, cy + 12, cw - 24, 34, cbadge, cstrong, width=1, label=box_label(ctitle, 15, CLEAN, INK)),
            text(f"c-b-{i}", cx + 16, cy + 58, cbody, 13, CLEAN, INK),
        )

    # --- BAND 3: Bridge to #708 ---
    b3_top = cy + ch + 30
    b.add(text("b3-head", 0, b3_top, "3. How We Run the Same Diagnosis at $0 in #708", 24, POSTER, TEAL_STRONG))

    ty = b3_top + 36
    th = 122
    b.add(
        rect("bridge-outer", 0, ty, 1400, th, TEAL_FILL, TEAL_STRONG, width=2),
        rect(
            "bridge-l",
            16,
            ty + 16,
            636,
            th - 32,
            PAPER,
            TEAL_STRONG,
            width=1,
            label=box_label(
                "STIM's Question on Every Token\n"
                "Measure exact pretraining corpus co-occurrence between prompt keywords\n"
                "and the predicted token to test if memorization drove the prediction.",
                14,
                CLEAN,
                INK,
                align="left",
            ),
        ),
        arrow("bridge-arr", 660, ty + th / 2, [[0, 0], [72, 0]], TEAL_STRONG, width=3),
        rect(
            "bridge-r",
            740,
            ty + 16,
            644,
            th - 32,
            PAPER,
            TEAL_STRONG,
            width=1,
            label=box_label(
                "Our #708 Implementation (Infini-gram + Rust Foul Play)\n"
                "Query free live Infini-gram on OLMo-mix-1124 for Δ log InfiniGram(keywords, s),\n"
                "then test if Rust Foul Play Δ WR(s) still explains Δ log P_θ(s) beyond corpus counts!",
                14,
                CLEAN,
                INK,
                align="left",
            ),
        ),
    )

    b.add(
        text(
            "footer",
            0,
            ty + th + 14,
            "Reference: Li et al., 'Diagnosing Memorization in Chain-of-Thought Reasoning, One Token at a Time' (EMNLP 2025). Sprites: PokeAPI.",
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
    for token in ("STIM", "67%", "Long-Range", "Torkoal", "Infini-gram"):
        assert token in shown, f"Missing expected text {token!r}"
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
