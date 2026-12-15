"""Draw a focused, plain-English Excalidraw explainer of the Polarity Trap (Imprison + Trick Room) for #708.

Exports three files beside this script:
  polarity-trap-visual-708.excalidraw
  polarity-trap-visual-708-light.png
  polarity-trap-visual-708-dark.png
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from excalidraw_table import render_scene, texts_of  # noqa: E402

NAME = "polarity-trap-visual-708"
SPRITE_STORES = [
    ROOT / "notes" / "Blog" / "visuals" / "search-loop" / "sprites",
    ROOT / "notes" / "reports" / "species-option-limit-683" / "extra-sprites",
]

INK = "#1e1e1e"
MUTED = "#495057"
PAPER = "#ffffff"
TEAL_FILL, TEAL_BADGE, TEAL_STRONG = "#e6fcf5", "#96f2d7", "#099268"
RED_FILL, RED_BADGE, RED_STRONG = "#fff5f5", "#ffc9c9", "#c92a2a"
YELLOW_FILL, YELLOW_BADGE, YELLOW_STRONG = "#fff9db", "#ffec99", "#b86b00"
ORANGE_FILL, ORANGE_BADGE, ORANGE_STRONG = "#fff4e6", "#ffd8a8", "#e8590c"
BLUE_FILL, BLUE_BADGE, BLUE_STRONG = "#e7f5ff", "#a5d8ff", "#1971c2"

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
        text("title", 0, 0, "How the Polarity Trap Works (Keyword Priming vs. Battle Mechanics)", 38, POSTER, INK),
        text(
            "subtitle",
            0,
            50,
            "Both teams have the exact same keyword \"Trick Room\" in the prompt — but one turns it ON, and the other BLOCKS it.",
            19,
            CLEAN,
            MUTED,
        ),
    )

    # Top comparison row
    top = 104
    card_h = 472
    lw, mw, rw = 520, 272, 520
    lx, mx, rx = 0, lw + 24, lw + 24 + mw + 24  # total width = 1360

    # --- LEFT CARD: Team A (True Trick Room) ---
    b.add(
        rect("team-a", lx, top, lw, card_h, TEAL_FILL, TEAL_STRONG, width=2),
        rect(
            "team-a-hdr",
            lx + 14,
            top + 14,
            lw - 28,
            40,
            TEAL_BADGE,
            TEAL_STRONG,
            width=1,
            label=box_label("Team A — True Trick Room Team", 19, CLEAN, INK),
        ),
        rect("fa-box", lx + 14, top + 68, lw - 28, 178, PAPER, TEAL_STRONG, width=1),
    )
    b.sprite("fa-sp", "farigiraf", lx + 24, top + 82, 84)
    b.add(
        text("fa-name", lx + 120, top + 78, "Farigiraf @ Sitrus Berry", 18, CLEAN, TEAL_STRONG),
        text("fa-meta", lx + 120, top + 104, "Ability: Armor Tail  ·  Quiet Nature (0 Speed)", 14, CLEAN, MUTED),
        rect(
            "fa-m1",
            lx + 120,
            top + 132,
            180,
            30,
            YELLOW_BADGE,
            YELLOW_STRONG,
            width=2,
            label=box_label("- Trick Room", 15, CLEAN, INK),
        ),
        rect(
            "fa-m2",
            lx + 308,
            top + 132,
            184,
            30,
            TEAL_FILL,
            TEAL_BADGE,
            width=1,
            label=box_label("- Helping Hand", 15, CLEAN, INK),
        ),
        text("fa-m3", lx + 124, top + 170, "- Hyper Voice    - Protect", 14, CLEAN, INK),
        text("fa-mates", lx + 26, top + 206, "+ 4 slow teammates (0 Speed Brave / Quiet spreads)", 14, HAND, MUTED),
    )
    b.add(
        arrow("fa-arr", lx + lw / 2, top + 248, [[0, 0], [0, 26]], TEAL_STRONG, width=3),
        rect(
            "fa-mech",
            lx + 14,
            top + 278,
            lw - 28,
            62,
            TEAL_BADGE,
            TEAL_STRONG,
            width=1,
            label=box_label("Battle Effect: Trick Room turns ON\nSlowest Pokémon move FIRST!", 16, CLEAN, INK),
        ),
        rect("fa-res", lx + 14, top + 354, lw - 28, 102, PAPER, TEAL_STRONG, width=2),
    )
    b.sprite("fa-torkoal", "torkoal", lx + 26, top + 366, 76)
    b.add(
        text("fa-res-t1", lx + 114, top + 366, "Candidate 6th Slot: Torkoal (Base 20 Speed)", 16, CLEAN, TEAL_STRONG),
        text("fa-res-t2", lx + 114, top + 392, "Moves FIRST under Trick Room & sweeps with Eruption.", 14, CLEAN, INK),
        text("fa-res-t3", lx + 114, top + 420, "Rust Foul Play win rate:  HIGH  (↑ favored)", 15, CLEAN, TEAL_STRONG),
    )

    # --- CENTER BRIDGE: Same Keyword! ---
    b.add(
        rect("mid-box", mx, top + 56, mw, 262, YELLOW_FILL, YELLOW_STRONG, width=2, dashed=True),
        rect(
            "mid-pill",
            mx + 14,
            top + 70,
            mw - 28,
            52,
            YELLOW_BADGE,
            YELLOW_STRONG,
            width=1,
            label=box_label("SAME KEYWORD\nIN BOTH PROMPTS!", 16, CLEAN, INK),
        ),
        text(
            "mid-body",
            mx + 18,
            top + 136,
            "Both prompts contain:\n• Exact same 5 species\n• Exact words \"Trick Room\"\n\nOnly 1 move + speed flips:\nHelping Hand → Imprison",
            14,
            CLEAN,
            INK,
        ),
        text(
            "mid-foot",
            mx + 18,
            top + 272,
            "Keyword says: SAME!\nMechanics say: OPPOSITE!",
            15,
            HAND,
            RED_STRONG,
        ),
        arrow("mid-l", mx - 2, top + 147, [[0, 0], [-20, 0]], YELLOW_STRONG, width=3),
        arrow("mid-r", mx + mw + 2, top + 147, [[0, 0], [20, 0]], YELLOW_STRONG, width=3),
    )

    # --- RIGHT CARD: Team B (Anti-Trick Room / Imprison) ---
    b.add(
        rect("team-b", rx, top, rw, card_h, RED_FILL, RED_STRONG, width=2),
        rect(
            "team-b-hdr",
            rx + 14,
            top + 14,
            rw - 28,
            40,
            RED_BADGE,
            RED_STRONG,
            width=1,
            label=box_label("Team B — Anti-Trick Room Team (Polarity Flipped!)", 19, CLEAN, INK),
        ),
        rect("fb-box", rx + 14, top + 68, rw - 28, 178, PAPER, RED_STRONG, width=1),
    )
    b.sprite("fb-sp", "farigiraf", rx + 24, top + 82, 84)
    b.add(
        text("fb-name", rx + 120, top + 78, "Farigiraf @ Focus Sash", 18, CLEAN, RED_STRONG),
        text("fb-meta", rx + 120, top + 104, "Ability: Armor Tail  ·  Timid Nature (Max Speed)", 14, CLEAN, MUTED),
        rect(
            "fb-m1",
            rx + 120,
            top + 132,
            180,
            30,
            YELLOW_BADGE,
            YELLOW_STRONG,
            width=2,
            label=box_label("- Trick Room", 15, CLEAN, INK),
        ),
        rect(
            "fb-m2",
            rx + 308,
            top + 132,
            184,
            30,
            RED_BADGE,
            RED_STRONG,
            width=2,
            label=box_label("- Imprison (BLOCKS it!)", 14, CLEAN, RED_STRONG),
        ),
        text("fb-m3", rx + 124, top + 170, "- Hyper Voice    - Protect", 14, CLEAN, INK),
        text("fb-mates", rx + 26, top + 206, "+ 4 fast teammates (Max Speed Jolly / Timid spreads)", 14, HAND, MUTED),
    )
    b.add(
        arrow("fb-arr", rx + rw / 2, top + 248, [[0, 0], [0, 26]], RED_STRONG, width=3),
        rect(
            "fb-mech",
            rx + 14,
            top + 278,
            rw - 28,
            62,
            RED_BADGE,
            RED_STRONG,
            width=1,
            label=box_label("Battle Effect: Imprison LOCKS OUT Trick Room\nTrick Room can NEVER be activated!", 16, CLEAN, INK),
        ),
        rect("fb-res", rx + 14, top + 354, rw - 28, 102, PAPER, RED_STRONG, width=2),
    )
    b.sprite("fb-torkoal", "torkoal", rx + 26, top + 366, 76)
    b.add(
        text("fb-res-t1", rx + 114, top + 366, "Candidate 6th Slot: Torkoal (Base 20 Speed)", 16, CLEAN, RED_STRONG),
        text("fb-res-t2", rx + 114, top + 392, "Moves LAST, gets outsped & KO'd (fast attackers win).", 14, CLEAN, INK),
        text("fb-res-t3", rx + 114, top + 420, "Rust Foul Play win rate:  LOW  (↓ disfavored)", 15, CLEAN, RED_STRONG),
    )

    # --- BOTTOM ROW: Opposite Predictions ---
    bot = top + card_h + 26
    bh = 166
    bw = 668
    b.add(
        rect("pred-kw", 0, bot, bw, bh, ORANGE_FILL, ORANGE_STRONG, width=2),
        rect(
            "pred-kw-hdr",
            14,
            bot + 12,
            bw - 28,
            34,
            ORANGE_BADGE,
            ORANGE_STRONG,
            width=1,
            label=box_label("What a Keyword-Priming Model Does (Fails the Trap)", 17, CLEAN, INK),
        ),
        text(
            "pred-kw-body",
            20,
            bot + 58,
            "\"I see the words 'Trick Room' in BOTH prompts, so I boost Torkoal in both!\"\n"
            "• Team A (True Trick Room):  P(Torkoal) goes UP  ✓\n"
            "• Team B (Imprison + TR):    P(Torkoal) STILL goes UP  ✗  (fooled by the word!)",
            15,
            CLEAN,
            INK,
        ),
        rect("pred-mech", bw + 24, bot, bw, bh, BLUE_FILL, BLUE_STRONG, width=2),
        rect(
            "pred-mech-hdr",
            bw + 38,
            bot + 12,
            bw - 28,
            34,
            BLUE_BADGE,
            BLUE_STRONG,
            width=1,
            label=box_label("What a Mechanically Reasoning Model Does (Passes the Trap)", 17, CLEAN, INK),
        ),
        text(
            "pred-mech-body",
            bw + 44,
            bot + 58,
            "\"Team A sets Trick Room, but Team B blocks it with Imprison + fast spreads!\"\n"
            "• Team A (True Trick Room):  P(Torkoal) goes UP  ✓\n"
            "• Team B (Imprison + TR):    P(Torkoal) goes DOWN  ✓  (fast attackers rise!)",
            15,
            CLEAN,
            INK,
        ),
    )

    b.add(
        text(
            "foot",
            0,
            bot + bh + 14,
            "Same trap works for weather: Pelipper (Drizzle) alone vs. Pelipper (Drizzle) + Altaria (Cloud Nine, which cancels Rain in battle).",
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
    for token in ("Imprison", "Trick Room", "Torkoal", "Keyword-Priming"):
        assert token in shown, f"Missing expected text {token!r}"
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
