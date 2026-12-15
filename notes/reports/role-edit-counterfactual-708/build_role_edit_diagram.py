"""Draw the experimental design of #708 (role-edit counterfactual test on base OLMo models) as an Excalidraw scene.

Exports three files beside this script:
  role-edit-counterfactual-708.excalidraw
  role-edit-counterfactual-708-light.png
  role-edit-counterfactual-708-dark.png
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from excalidraw_table import render_scene, texts_of  # noqa: E402

NAME = "role-edit-counterfactual-708"
SPRITE_STORES = [
    ROOT / "notes" / "Blog" / "visuals" / "search-loop" / "sprites",
    ROOT / "notes" / "reports" / "species-option-limit-683" / "extra-sprites",
]

# Palette (Excalidraw dual-theme verified in #699 / excalidraw_table.py)
INK = "#1e1e1e"
MUTED = "#495057"
PAPER = "#ffffff"
BLUE_FILL, BLUE_BADGE, BLUE_STRONG = "#e7f5ff", "#a5d8ff", "#1971c2"
ORANGE_FILL, ORANGE_BADGE, ORANGE_STRONG = "#fff4e6", "#ffd8a8", "#e8590c"
YELLOW_FILL, YELLOW_BADGE, YELLOW_STRONG = "#fff9db", "#ffec99", "#b86b00"
VIOLET_FILL, VIOLET_BADGE, VIOLET_STRONG = "#f3f0ff", "#d0bfff", "#6741d9"
TEAL_FILL, TEAL_BADGE, TEAL_STRONG = "#e6fcf5", "#96f2d7", "#099268"
RED_FILL, RED_BADGE, RED_STRONG = "#fff5f5", "#ffc9c9", "#c92a2a"
GREY_FILL, GREY_BADGE, GREY_STRONG = "#f8f9fa", "#dee2e6", "#495057"

# Excalidraw bundled fonts: 5=Excalifont, 6=Nunito, 7=Lilita One
HAND, CLEAN, POSTER = 5, 6, 7


def sprite_path(showdown_id: str) -> Path:
    for store in SPRITE_STORES:
        candidate = store / f"{showdown_id}.png"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing sprite for {showdown_id!r} in {SPRITE_STORES}")


def text(
    el_id: str,
    x: float,
    y: float,
    words: str,
    size: int = 18,
    family: int = CLEAN,
    colour: str = INK,
    **extra,
) -> dict:
    return dict(
        type="text",
        id=el_id,
        x=x,
        y=y,
        text=words,
        fontSize=size,
        fontFamily=family,
        strokeColor=colour,
        **extra,
    )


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
    size: int = 18,
    family: int = CLEAN,
    colour: str = INK,
    align: str = "center",
    valign: str = "middle",
) -> dict:
    return dict(
        text=words,
        fontSize=size,
        fontFamily=family,
        strokeColor=colour,
        textAlign=align,
        verticalAlign=valign,
    )


def arrow(
    el_id: str,
    x: float,
    y: float,
    points: list[list[float]],
    colour: str = INK,
    width: int = 2,
    dashed: bool = False,
    start_head: str | None = None,
    end_head: str | None = "arrow",
) -> dict:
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
        startArrowhead=start_head,
        endArrowhead=end_head,
    )


class Board:
    def __init__(self) -> None:
        self.elements: list[dict] = []
        self.images: dict[str, Path] = {}

    def add(self, *elements: dict) -> None:
        self.elements.extend(elements)

    def sprite(self, el_id: str, showdown_id: str, x: float, y: float, size: float) -> None:
        self.images[showdown_id] = sprite_path(showdown_id)
        self.add(
            dict(
                type="image",
                id=el_id,
                fileId=showdown_id,
                x=x,
                y=y,
                width=size,
                height=size,
                status="saved",
            )
        )


def build_header(b: Board) -> None:
    b.add(
        text("title", 0, 0, "Role-Edit Counterfactual Test on Base OLMo Models (#708)", 40, POSTER, INK),
        text(
            "subtitle",
            0,
            52,
            "Hold all 5 Pokémon species names identical. Flip only moves, items, abilities, and spreads — does the 6th-slot choice shift?",
            20,
            CLEAN,
            MUTED,
        ),
        rect(
            "why-strip",
            0,
            88,
            1440,
            46,
            RED_FILL,
            RED_STRONG,
            width=1,
            label=box_label(
                "Why this test exists: breaks surface species-name co-occurrence (e.g., Torkoal + Lilligant on blogs) — solo frequency Δ = 0, pair co-occurrence Δ = 0",
                size=17,
                family=HAND,
                colour=RED_STRONG,
            ),
        ),
    )


def build_band1_counterfactual(b: Board, top: float) -> None:
    b.add(text("b1-head", 0, top, "1. Controlled Counterfactual Pair (Same 5 Species, Flipped Team Role)", 26, POSTER, INK))

    panel_y = top + 40
    panel_h = 418
    left_x, left_w = 0, 560
    mid_x, mid_w = 582, 276
    right_x, right_w = 880, 560

    # Left: Original prompt T_orig
    b.add(
        rect("orig-box", left_x, panel_y, left_w, panel_h, BLUE_FILL, BLUE_STRONG, width=2),
        rect(
            "orig-pill",
            left_x + 14,
            panel_y + 12,
            left_w - 28,
            40,
            BLUE_BADGE,
            BLUE_STRONG,
            width=1,
            label=box_label("Original Prompt  T_orig  —  Fast Rain + Tailwind", 18, CLEAN, INK),
        ),
    )

    # Right: Edited prompt T_edited
    b.add(
        rect("edit-box", right_x, panel_y, right_w, panel_h, ORANGE_FILL, ORANGE_STRONG, width=2),
        rect(
            "edit-pill",
            right_x + 14,
            panel_y + 12,
            right_w - 28,
            40,
            ORANGE_BADGE,
            ORANGE_STRONG,
            width=1,
            label=box_label("Edited Prompt  T_edited  —  Slow Trick Room, No Rain", 18, CLEAN, INK),
        ),
    )

    # Center: Fixed invariant bridge
    b.add(
        rect("fixed-box", mid_x, panel_y, mid_w, panel_h, YELLOW_FILL, YELLOW_STRONG, width=2),
        rect(
            "fixed-pill",
            mid_x + 14,
            panel_y + 12,
            mid_w - 28,
            40,
            YELLOW_BADGE,
            YELLOW_STRONG,
            width=1,
            label=box_label("HELD STRICTLY IDENTICAL", 16, CLEAN, INK),
        ),
        rect(
            "fixed-zero",
            mid_x + 16,
            panel_y + 72,
            mid_w - 32,
            132,
            PAPER,
            YELLOW_STRONG,
            width=2,
            dashed=True,
            label=box_label(
                "Same 5 species names\nSame slot order\nZero 2-shot exemplars\n\nSolo species freq Δ = 0\nPair co-occurrence Δ = 0",
                15,
                CLEAN,
                INK,
            ),
        ),
        rect(
            "fixed-flip",
            mid_x + 16,
            panel_y + 224,
            mid_w - 32,
            106,
            PAPER,
            ORANGE_STRONG,
            width=1,
            label=box_label(
                "ONLY SETS CHANGE:\n• Moves (Tailwind → Trick Room)\n• Abilities (Drizzle → Keen Eye)\n• Items & Speed spreads (0 Spe)",
                14,
                CLEAN,
                MUTED,
                align="left",
            ),
        ),
        text(
            "fixed-note",
            mid_x + 18,
            panel_y + 344,
            "Any systematic shift cannot\nbe explained by species-name\nfrequency or co-occurrence.",
            15,
            HAND,
            YELLOW_STRONG,
        ),
        arrow("bridge-l", mid_x - 2, panel_y + 205, [[0, 0], [-18, 0]], BLUE_STRONG, width=3),
        arrow("bridge-r", mid_x + mid_w + 2, panel_y + 205, [[0, 0], [18, 0]], ORANGE_STRONG, width=3),
    )

    # 5 concrete species rows (all legal in both VGC 2024 Reg F and Champions Reg M-B)
    rows = [
        (
            "pelipper",
            "Pelipper",
            "Drizzle · Focus Sash · Timid · Tailwind / Weather Ball",
            "Keen Eye (no Rain) · Rocky Helmet · Quiet 0 Spe · no Tailwind",
        ),
        (
            "farigiraf",
            "Farigiraf",
            "Armor Tail · Throat Spray · Timid · Hyper Voice / Helping Hand",
            "Armor Tail · Sitrus Berry · Quiet 0 Spe · Trick Room / Psychic",
        ),
        (
            "incineroar",
            "Incineroar",
            "Intimidate · Safety Goggles · Jolly · Fake Out / Parting Shot",
            "Intimidate · Assault Vest · Brave 0 Spe · Fake Out / U-turn",
        ),
        (
            "kingambit",
            "Kingambit",
            "Defiant · Black Glasses · Fast Adamant · Sucker Punch",
            "Defiant · Iron Ball · Brave 0 Spe · Kowtow Cleave / Low Kick",
        ),
        (
            "dragonite",
            "Dragonite",
            "Inner Focus · Choice Band · Jolly · Extreme Speed / Outrage",
            "Multiscale · Loaded Dice · Brave 0 Spe · Iron Head / Protect",
        ),
    ]

    row_y0 = panel_y + 66
    row_step = 68
    for idx, (sid, name, orig_set, edit_set) in enumerate(rows):
        ry = row_y0 + idx * row_step
        # Left card row
        b.add(rect(f"orig-r-{idx}", left_x + 14, ry, left_w - 28, 60, PAPER, BLUE_BADGE, width=1, roughness=0))
        b.sprite(f"orig-sp-{idx}", sid, left_x + 20, ry + 5, 50)
        b.add(
            text(f"orig-nm-{idx}", left_x + 80, ry + 7, f"{idx + 1}. {name}", 17, CLEAN, BLUE_STRONG),
            text(f"orig-st-{idx}", left_x + 80, ry + 32, orig_set, 14, CLEAN, INK),
        )
        # Right card row
        b.add(rect(f"edit-r-{idx}", right_x + 14, ry, right_w - 28, 60, PAPER, ORANGE_BADGE, width=1, roughness=0))
        b.sprite(f"edit-sp-{idx}", sid, right_x + 20, ry + 5, 50)
        b.add(
            text(f"edit-nm-{idx}", right_x + 80, ry + 7, f"{idx + 1}. {name}", 17, CLEAN, ORANGE_STRONG),
            text(f"edit-st-{idx}", right_x + 80, ry + 32, edit_set, 14, CLEAN, INK),
        )

    # Bottom coverage strip: 4 edit families + 2 formats
    strip_y = panel_y + panel_h + 16
    strip_h = 104
    b.add(
        rect("fam-box", 0, strip_y, 940, strip_h, GREY_FILL, GREY_STRONG, width=1),
        text("fam-title", 16, strip_y + 10, "Four Counterfactual Role-Edit Families in #708", 17, CLEAN, INK),
    )
    families = [
        ("Fast Core ↔ Trick Room", "Flip spreads & add Trick Room"),
        ("Strip Speed Control", "Remove Tailwind / Icy Wind"),
        ("Physical ↔ Special", "Flip offensive stat balance"),
        ("Weather / Terrain Swap", "Turn off Drizzle / Drought / Sand"),
    ]
    for i, (ftitle, fsub) in enumerate(families):
        fx = 16 + i * 228
        b.add(
            rect(
                f"fam-{i}",
                fx,
                strip_y + 38,
                218,
                54,
                PAPER,
                GREY_STRONG,
                width=1,
                label=box_label(f"{ftitle}\n{fsub}", 13, CLEAN, INK),
            )
        )

    b.add(
        rect("fmt-box", 960, strip_y, 480, strip_h, GREY_FILL, GREY_STRONG, width=1),
        text("fmt-title", 976, strip_y + 10, "Two VGC Formats Tested", 17, CLEAN, INK),
        rect(
            "fmt-regf",
            976,
            strip_y + 38,
            218,
            54,
            BLUE_FILL,
            BLUE_STRONG,
            width=1,
            label=box_label("VGC 2024 Regulation F\nPre-cutoff EV format", 14, CLEAN, INK),
        ),
        rect(
            "fmt-regmb",
            1206,
            strip_y + 38,
            218,
            54,
            VIOLET_FILL,
            VIOLET_STRONG,
            width=1,
            label=box_label("Champions Regulation M-B\nZero-exposure control (#520)", 14, CLEAN, INK),
        ),
    )


def build_band2_olmo(b: Board, top: float) -> None:
    # Incoming arrows from Band 1
    b.add(
        arrow("in-orig", 280, top - 44, [[0, 0], [0, 32]], BLUE_STRONG, width=3),
        arrow("in-edit", 1160, top - 44, [[0, 0], [0, 32]], ORANGE_STRONG, width=3),
        text("in-orig-lbl", 294, top - 38, "T_orig", 16, HAND, BLUE_STRONG),
        text("in-edit-lbl", 1174, top - 38, "T_edited", 16, HAND, ORANGE_STRONG),
    )

    b.add(text("b2-head", 0, top, "2. Base OLMo 6th-Slot Candidate Scoring (No Fine-Tuning, Full Species Distribution)", 26, POSTER, VIOLET_STRONG))

    box_y = top + 40
    box_h = 354
    b.add(rect("olmo-outer", 0, box_y, 1440, box_h, VIOLET_FILL, VIOLET_STRONG, width=2))

    # Left sub-panel: 5 base checkpoints
    lx, ly, lw, lh = 18, box_y + 18, 326, box_h - 36
    b.add(
        rect("models-box", lx, ly, lw, lh, PAPER, VIOLET_STRONG, width=1),
        text("models-head", lx + 16, ly + 12, "5 Base OLMo Checkpoints", 18, CLEAN, VIOLET_STRONG),
    )
    models = [
        ("OLMo 2 1B", "Dec 2023 cutoff"),
        ("OLMo 2 7B", "Dec 2023 cutoff"),
        ("OLMo 2 13B", "Dec 2023 cutoff"),
        ("OLMo 2 32B", "Dec 2023 cutoff"),
        ("OLMo 3 7B", "Mid-2025 cutoff"),
    ]
    for i, (mname, mcut) in enumerate(models):
        my = ly + 48 + i * 42
        fill = VIOLET_BADGE if "OLMo 3" in mname else VIOLET_FILL
        b.add(
            rect(
                f"model-{i}",
                lx + 14,
                my,
                lw - 28,
                34,
                fill,
                VIOLET_STRONG,
                width=1,
                label=box_label(f"{mname}   ({mcut})", 15, CLEAN, INK),
            )
        )
    b.add(
        text(
            "models-foot",
            lx + 16,
            ly + 266,
            "Exact log-probs over legal species\n(no greedy collapse or Slot-6 copy)",
            14,
            HAND,
            MUTED,
        )
    )

    # Middle sub-panel: Visual probability shift illustration with real partner sprites
    mx, my, mw, mh = 362, box_y + 18, 566, box_h - 36
    b.add(
        rect("shift-box", mx, my, mw, mh, PAPER, VIOLET_STRONG, width=1),
        text("shift-head", mx + 16, my + 12, "Comparing P_θ(s | T_orig) vs. P_θ(s | T_edited)", 18, CLEAN, INK),
        text("shift-sub", mx + 16, my + 38, "Mechanically expected shift for the Rain+Tailwind → Trick Room edit above:", 14, HAND, MUTED),
    )

    # Row A: Disfavored after edit (Rain abusers drop)
    ay = my + 68
    b.add(rect("disfav-card", mx + 14, ay, mw - 28, 92, RED_FILL, RED_STRONG, width=1))
    b.sprite("sp-archaludon", "archaludon", mx + 22, ay + 14, 56)
    b.sprite("sp-basculegion", "basculegion", mx + 80, ay + 14, 56)
    b.add(
        text("disfav-lbl", mx + 146, ay + 8, "Disfavored after edit: Archaludon, Basculegion", 15, CLEAN, RED_STRONG),
        text("disfav-why", mx + 146, ay + 30, "Loses Drizzle Rain & Tailwind speed support  →  Δ log P < 0", 13, CLEAN, MUTED),
        # Mini horizontal bars (Blue long -> Orange short)
        text("disfav-b1t", mx + 146, ay + 52, "T_orig", 12, CLEAN, BLUE_STRONG),
        rect("disfav-b1", mx + 200, ay + 53, 210, 12, BLUE_STRONG, BLUE_STRONG, width=1, roughness=0),
        text("disfav-b2t", mx + 146, ay + 70, "T_edit", 12, CLEAN, ORANGE_STRONG),
        rect("disfav-b2", mx + 200, ay + 71, 68, 12, ORANGE_STRONG, ORANGE_STRONG, width=1, roughness=0),
        text("disfav-arr", mx + 422, ay + 56, "↓ drops", 15, HAND, RED_STRONG),
    )

    # Row B: Favored after edit (Trick Room sweepers rise)
    by = my + 174
    b.add(rect("fav-card", mx + 14, by, mw - 28, 92, TEAL_FILL, TEAL_STRONG, width=1))
    b.sprite("sp-torkoal", "torkoal", mx + 22, by + 14, 56)
    b.sprite("sp-hatterene", "hatterene", mx + 80, by + 14, 56)
    b.add(
        text("fav-lbl", mx + 146, by + 8, "Favored after edit: Torkoal, Hatterene", 15, CLEAN, TEAL_STRONG),
        text("fav-why", mx + 146, by + 30, "Fits Farigiraf's Trick Room & slow core  →  Δ log P > 0", 13, CLEAN, MUTED),
        # Mini horizontal bars (Blue short -> Orange long)
        text("fav-b1t", mx + 146, by + 52, "T_orig", 12, CLEAN, BLUE_STRONG),
        rect("fav-b1", mx + 200, by + 53, 62, 12, BLUE_STRONG, BLUE_STRONG, width=1, roughness=0),
        text("fav-b2t", mx + 146, by + 70, "T_edit", 12, CLEAN, ORANGE_STRONG),
        rect("fav-b2", mx + 200, by + 71, 216, 12, ORANGE_STRONG, ORANGE_STRONG, width=1, roughness=0),
        text("fav-arr", mx + 426, by + 56, "↑ rises", 15, HAND, TEAL_STRONG),
    )

    b.add(text("shift-foot", mx + 16, my + 282, "Illustrative partner bars — actual run scores every legal candidate species.", 13, HAND, MUTED))

    # Right sub-panel: 3 exact metrics
    rx, ry, rw, rh = 946, box_y + 18, 476, box_h - 36
    b.add(
        rect("metrics-box", rx, ry, rw, rh, PAPER, VIOLET_STRONG, width=1),
        text("metrics-head", rx + 16, ry + 12, "Three Probability-Shift Metrics", 18, CLEAN, VIOLET_STRONG),
    )
    metrics = [
        ("1. Jensen–Shannon Divergence (JSD)", "Total distribution shift between P_θ(· | T_orig) and P_θ(· | T_edited)."),
        ("2. Top-k Swap Rate", "Share of prompts where the top-ranked 6th-slot species change."),
        ("3. Directional Log-Odds Shift  Δ log P_θ(s)", "Log-odds lift on mechanically favored vs. disfavored partners."),
    ]
    for i, (mhead, mdesc) in enumerate(metrics):
        cy = ry + 52 + i * 84
        b.add(
            rect(f"met-{i}", rx + 14, cy, rw - 28, 72, VIOLET_FILL, VIOLET_BADGE, width=1),
            text(f"met-h-{i}", rx + 26, cy + 10, mhead, 16, CLEAN, VIOLET_STRONG),
            text(f"met-d-{i}", rx + 26, cy + 38, mdesc, 13, CLEAN, INK),
        )


def build_band3_battles_and_verdicts(b: Board, top: float) -> None:
    # Connector arrow from Band 2
    b.add(
        arrow("to-b3", 720, top - 44, [[0, 0], [0, 32]], TEAL_STRONG, width=3),
        text("to-b3-lbl", 736, top - 40, "Check whether the model's favored partners actually win more battles under T_edited", 16, HAND, TEAL_STRONG),
    )

    b.add(text("b3-head", 0, top, "3. Battle Verification (Rust Foul Play) & Three-Way Scientific Verdict", 26, POSTER, TEAL_STRONG))

    # Battle verification bar
    bar_y = top + 40
    bar_h = 138
    b.add(
        rect("battle-box", 0, bar_y, 1440, bar_h, TEAL_FILL, TEAL_STRONG, width=2),
        rect(
            "battle-left",
            16,
            bar_y + 14,
            740,
            bar_h - 28,
            PAPER,
            TEAL_STRONG,
            width=1,
            label=box_label(
                "Shuffled-Slot Rust Foul Play Battle Ground Truth\n"
                "• Champions Reg M-B — policy_id = 15 (10,000 turn iters, leads-first Team Preview 2,500 + 500,\n"
                "  lazy node expansion, early stop, 1 sample; matchup_regmb.sqlite, held-out ranks 51–100 untouched)\n"
                "• VGC 2024 Reg F — policy_id = 1 (Tera-enabled deterministic argmax; matchup_regf.sqlite)",
                14,
                CLEAN,
                INK,
                align="left",
            ),
        ),
        rect(
            "battle-right",
            776,
            bar_y + 14,
            648,
            bar_h - 28,
            PAPER,
            TEAL_STRONG,
            width=1,
            label=box_label(
                "Why Battle Verification Is Essential\n"
                "Play (T_orig + candidate s) and (T_edited + candidate s) against the meta pool.\n"
                "Measure true win-rate shift Δ WR(s) = WR(T_edited + s) − WR(T_orig + s).\n"
                "Separates genuine mechanical reasoning from arbitrary prompt sensitivity.",
                14,
                CLEAN,
                INK,
                align="left",
            ),
        ),
    )

    # 3-way verdict cards
    vy = bar_y + bar_h + 22
    vh = 178
    vw = 464
    gap = 24
    verdicts = [
        (
            "Outcome A: Species-Name Memorization",
            "JSD ≈ 0   and   Δ log P_θ(s) ≈ 0",
            "Base OLMo ignores moves, items, and abilities.\n6th-slot choices come only from solo species\nfrequency and species-name co-occurrence.",
            RED_FILL,
            RED_BADGE,
            RED_STRONG,
        ),
        (
            "Outcome B: Arbitrary Edit Sensitivity",
            "JSD > 0,  top-k swaps,  but  Δ log P ⊥ Δ WR",
            "Editing moves/items perturbs model logits,\nbut newly favored 6th Pokémon do NOT gain\nFoul Play win rate under the edited sets.",
            YELLOW_FILL,
            YELLOW_BADGE,
            YELLOW_STRONG,
        ),
        (
            "Outcome C: Mechanical Role Reasoning",
            "JSD > 0   and   Δ log P_θ(s) tracks Δ WR > 0",
            "Model genuinely reads teammate moves, items,\nand abilities to pick mechanically right partners\neven with zero change to species names.",
            TEAL_FILL,
            TEAL_BADGE,
            TEAL_STRONG,
        ),
    ]
    for i, (vtitle, vsig, vdesc, vfill, vbadge, vstrong) in enumerate(verdicts):
        vx = i * (vw + gap)
        b.add(
            rect(f"v-card-{i}", vx, vy, vw, vh, vfill, vstrong, width=2),
            rect(
                f"v-pill-{i}",
                vx + 14,
                vy + 12,
                vw - 28,
                34,
                vbadge,
                vstrong,
                width=1,
                label=box_label(vtitle, 16, CLEAN, INK),
            ),
            text(f"v-sig-{i}", vx + 18, vy + 58, vsig, 16, CLEAN, vstrong),
            text(f"v-desc-{i}", vx + 18, vy + 92, vdesc, 15, CLEAN, INK),
        )


def build_scene() -> Board:
    b = Board()
    build_header(b)
    build_band1_counterfactual(b, top=152)
    build_band2_olmo(b, top=784)
    build_band3_battles_and_verdicts(b, top=1234)
    b.add(
        text(
            "footer",
            0,
            1636,
            "Parent map #515 · Companion causal probes: #706 (archetype flip), #707 (frequency vs co-occurrence vs battle synergy), #711 (random weak exemplars). Sprites: PokeAPI.",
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
    for token in ("Pelipper", "Farigiraf", "Trick Room", "Jensen", "policy_id = 15", "OLMo 3 7B", "Outcome C"):
        assert token in shown, f"Missing expected text {token!r} in scene"
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
