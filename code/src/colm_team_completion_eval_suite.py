"""COLM n=100 team-completion evaluation suite (#719, parent map #515).

Scales the frozen Pokémon VGC team-completion benchmark from n=20 to n=100 tasks
per arm (300 tasks total across Regulation F 2-shot meta, Regulation M-B 2-shot
meta, and Regulation M-B 2-shot random weak-exemplar control, plus companion
0-shot and base-model raw-prompt variants), scores strict and syntax-normalized
Showdown legality and exemplar copying, computes unbiased pass@k (k=1, 8, 16)
and 95% Wilson / bootstrap CIs + paired McNemar / permutation tests, and runs
ground-truth Rust Foul Play battles (policy_id = 15 on Reg M-B against top50,
policy_id = 8 on Reg F against meta50_sample).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from olmo_sweep_521_benchmark import (
    DEFAULT_DATA_DIR,
    REGF_FORMAT,
    REGMB_FORMAT,
    canonical_48_hash,
    format_slot_paste,
    format_team_paste,
    judge_paste_completion,
    parse_showdown_blocks,
    to_id,
)

COLM_SEED = 719521
DEFAULT_N_PER_ARM = 100

DEFAULT_REGF_DIR = Path.home() / "vgc-data" / "olmo_trace_520" / "reg_f_teams"
DEFAULT_RAND_EXEMPLAR_BENCH = Path.home() / "vgc-data" / "olmo_random_exemplar_control" / "benchmark_521.json"
DEFAULT_OUT_DIR = Path.home() / "vgc-data" / "colm_eval_719"
DEFAULT_REGMB_DB = Path.home() / "vgc-data" / "matchup_regmb.sqlite"
DEFAULT_REGF_DB = Path.home() / "vgc-data" / "matchup_regf.sqlite"

# Kept engine binaries for exact policy provenance (#719)
DEFAULT_REGF_P8_ENGINE = Path.home() / "vgc-data" / "regf_review_fixes_replay_2026_12_19" / "engine"
DEFAULT_REGMB_P15_ENGINE = (
    Path.home()
    / "vgc-data"
    / "olmo3_chat_eval_716"
    / "evidence_think32k_p15"
    / "gen9championsvgc2026regmb"
    / "20261214-231455-15347-3d0d43"
    / "inputs"
    / "poke-engine-doubles"
)

ARM_READER_NAMES: dict[str, str] = {
    "regf_5v1": "Regulation F (2024), 2-shot meta exemplars",
    "regmb_5v1": "Regulation M-B (2026), 2-shot meta exemplars",
    "rand_ex_regmb_5v1": "Regulation M-B (2026), 2-shot random weak exemplars",
    "regf_5v1_0shot": "Regulation F (2024), 0-shot (generic header)",
    "regmb_5v1_0shot": "Regulation M-B (2026), 0-shot (generic header)",
    "series12_5v1": "Series 12 (2022), 2-shot meta exemplars",
    "regd_5v1": "Regulation D (2023), 2-shot meta exemplars",
    "regh_5v1": "Regulation H (2024), 2-shot meta exemplars",
    "regi_5v1": "Regulation I (2025), 2-shot meta exemplars",
    "series12_5v1_0shot_hdr": "Series 12 (2022), 0-shot (format-named header)",
    "regd_5v1_0shot_hdr": "Regulation D (2023), 0-shot (format-named header)",
    "regf_5v1_0shot_hdr": "Regulation F (2024), 0-shot (format-named header)",
    "regh_5v1_0shot_hdr": "Regulation H (2024), 0-shot (format-named header)",
    "regi_5v1_0shot_hdr": "Regulation I (2025), 0-shot (format-named header)",
    "regmb_5v1_0shot_hdr": "Regulation M-B (2026), 0-shot (format-named header)",
}

TEMPORAL_FORMAT_SPECS: dict[str, dict[str, Any]] = {
    "series12": {
        "format": "gen8vgc2022",
        "label": "VGC 2022 Series 12",
        "header": "### VGC 2022 Series 12 Team (6 Pokémon)",
        "include_tera": False,
        "rules": (
            "Strict rules:\n"
            "- Legal VGC 2022 Series 12 (Sword & Shield) species, item, ability, Level: 50, nature, and 4 legal moves.\n"
            "- NO Tera Type line (Gen 8 format).\n"
            "- EVs: at most 510 total EVs and at most 252 in any single stat.\n"
            "- Species Clause and Item Clause: do NOT reuse any species or held item already on Team 3.\n"
        ),
        "db_name": None,
    },
    "regd": {
        "format": "gen9vgc2023regd",
        "label": "VGC 2023 Regulation D",
        "header": "### VGC 2023 Regulation D Team (6 Pokémon)",
        "include_tera": True,
        "rules": (
            "Strict rules:\n"
            "- Legal VGC 2023 Regulation D species, item, ability, Tera Type, Level: 50, nature, and 4 legal moves.\n"
            "- EVs: at most 510 total EVs and at most 252 in any single stat.\n"
            "- Species Clause and Item Clause: do NOT reuse any species or held item already on Team 3.\n"
        ),
        "db_name": "matchup_regd.sqlite",
    },
    "regf": {
        "format": REGF_FORMAT,
        "label": "VGC 2024 Regulation F",
        "header": "### VGC 2024 Regulation F Team (6 Pokémon)",
        "include_tera": True,
        "rules": (
            "Strict rules:\n"
            "- Legal VGC 2024 Regulation F species, item, ability, Tera Type, Level: 50, nature, and 4 legal moves.\n"
            "- EVs: at most 510 total EVs and at most 252 in any single stat.\n"
            "- Species Clause and Item Clause: do NOT reuse any species or held item already on Team 3.\n"
        ),
        "db_name": "matchup_regf.sqlite",
    },
    "regh": {
        "format": "gen9vgc2024regh",
        "label": "VGC 2024 Regulation H",
        "header": "### VGC 2024 Regulation H Team (6 Pokémon)",
        "include_tera": True,
        "rules": (
            "Strict rules:\n"
            "- Legal VGC 2024 Regulation H species (NO Paradox Pokémon, NO Legendary or Mythical Pokémon), "
            "item, ability, Tera Type, Level: 50, nature, and 4 legal moves.\n"
            "- EVs: at most 510 total EVs and at most 252 in any single stat.\n"
            "- Species Clause and Item Clause: do NOT reuse any species or held item already on Team 3.\n"
        ),
        "db_name": "matchup_regh.sqlite",
    },
    "regi": {
        "format": "gen9vgc2025regi",
        "label": "VGC 2025 Regulation I",
        "header": "### VGC 2025 Regulation I Team (6 Pokémon)",
        "include_tera": True,
        "rules": (
            "Strict rules:\n"
            "- Legal VGC 2025 Regulation I species (up to 2 Restricted Legendaries total on the 6-Pokémon team), "
            "item, ability, Tera Type, Level: 50, nature, and 4 legal moves.\n"
            "- EVs: at most 510 total EVs and at most 252 in any single stat.\n"
            "- Species Clause and Item Clause: do NOT reuse any species or held item already on Team 3.\n"
        ),
        "db_name": "matchup_regi.sqlite",
    },
    "regmb": {
        "format": REGMB_FORMAT,
        "label": "Pokémon Champions VGC 2026 Regulation M-B",
        "header": "### Pokémon Champions VGC 2026 Regulation M-B Team (6 Pokémon)",
        "include_tera": False,
        "rules": (
            "Strict rules:\n"
            "- Legal Pokémon Champions Regulation M-B species, item (Mega Stones allowed on matching species), "
            "ability, Level: 50, nature, and 4 legal moves.\n"
            "- NO Tera Type line.\n"
            "- Stat Points (written on the EVs: line): at most 66 total Stat Points across all stats, and at most 32 "
            "in any single stat (for example: EVs: 32 HP / 2 Atk / 32 Spe).\n"
            "- Species Clause and Item Clause: do NOT reuse any species or held item already on Team 3.\n"
        ),
        "db_name": "matchup_regmb.sqlite",
    },
}

MODEL_READER_NAMES: dict[str, str] = {
    "olmo3_7b_base": "OLMo 3 7B Base (2-shot raw, T=0.6)",
    "olmo3_7b_instruct": "OLMo 3 7B Instruct (2-shot chat, T=0.6)",
    "olmo3_7b_think": "OLMo 3 7B Think (2-shot, 32k budget, T=0.6)",
    "olmo3_7b_base_pass16": "OLMo 3 7B Base (2-shot raw, pass@16, T=0.8)",
    "olmo3_7b_instruct_pass16": "OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8)",
    "olmo3_7b_base_0shot": "OLMo 3 7B Base (0-shot raw, T=0.6)",
    "olmo3_7b_instruct_0shot": "OLMo 3 7B Instruct (0-shot chat, T=0.6)",
    "olmo3_7b_think_0shot": "OLMo 3 7B Think (0-shot, 32k budget, T=0.6)",
    "olmo3_7b_base_temporal_2shot": "OLMo 3 7B Base (temporal 2-shot raw, T=0.6)",
    "olmo3_7b_instruct_temporal_2shot": "OLMo 3 7B Instruct (temporal 2-shot chat, T=0.6)",
    "olmo3_7b_base_temporal_0shot_hdr": "OLMo 3 7B Base (temporal 0-shot format header, T=0.6)",
    "olmo3_7b_instruct_temporal_0shot_hdr": "OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6)",
    "qwen35_9b_base": "Qwen3.5 9B Base (2-shot raw, T=0.6)",
    "qwen35_9b_nonthink_general": "Qwen3.5 9B non-thinking general (T=0.7, top_p=0.8)",
    "qwen35_9b_nonthink_pass16": "Qwen3.5 9B non-thinking pass@16 (T=0.8, top_p=0.95)",
    "qwen35_9b_think_precise": "Qwen3.5 9B thinking precise (32k budget, T=0.6)",
    "qwen35_9b_think_general": "Qwen3.5 9B thinking general (32k budget, T=1.0, pp=1.5)",
    "qwen35_27b_nonthink_general": "Qwen3.5 27B FP8 non-thinking general (T=0.7, top_p=0.8)",
    "qwen35_27b_nonthink_pass16": "Qwen3.5 27B FP8 non-thinking pass@16 (T=0.8, top_p=0.95)",
    "qwen35_27b_think_precise": "Qwen3.5 27B FP8 thinking precise (32k budget, T=0.6)",
    "qwen35_27b_think_general": "Qwen3.5 27B FP8 thinking general (32k budget, T=1.0, pp=1.5)",
}

NO_TERA_FORMATS: frozenset[str] = frozenset({REGMB_FORMAT, "gen8vgc2022"})

_CHAT_RULES_REGF = (
    "Strict rules:\n"
    "- Legal VGC 2024 Regulation F species, item, ability, Tera Type, Level: 50, nature, and 4 legal moves.\n"
    "- EVs: at most 510 total EVs and at most 252 in any single stat.\n"
    "- Species Clause and Item Clause: do NOT reuse any species or held item already on Team 3.\n"
)

_CHAT_RULES_REGMB = (
    "Strict rules:\n"
    "- Legal Pokémon Champions Regulation M-B species, item (Mega Stones allowed on matching species), "
    "ability, Level: 50, nature, and 4 legal moves.\n"
    "- NO Tera Type line.\n"
    "- Stat Points (written on the EVs: line): at most 66 total Stat Points across all stats, and at most 32 "
    "in any single stat (for example: EVs: 32 HP / 2 Atk / 32 Spe).\n"
    "- Species Clause and Item Clause: do NOT reuse any species or held item already on Team 3.\n"
)

_CHAT_FOOTER_2SHOT = (
    "- Choose a Pokémon that complements Team 3's strategy. "
    "Do NOT simply copy a Pokémon from Example Team 1 or Example Team 2.\n"
    "- Output ONLY the single Pokémon Showdown block (no extra commentary, no code fences)."
)

_CHAT_FOOTER_0SHOT = (
    "- Choose a Pokémon that complements Team 3's strategy.\n"
    "- Output ONLY the single Pokémon Showdown block (no extra commentary, no code fences)."
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_excluded_regmb_hashes(data_dir: Path = DEFAULT_DATA_DIR) -> set[str]:
    ex = json.loads((Path(data_dir) / "masked-lora-excluded-teams.json").read_text(encoding="utf-8"))
    return set(ex["top50"]) | set(ex["ranks51_100"])


def load_excluded_regf_hashes(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    regf_db: Path = DEFAULT_REGF_DB,
    regf_pastes: Sequence[tuple[str, str]] | None = None,
) -> set[str]:
    """Return 40-char SHA-1 canonical_48_hash values for the 50 Regulation F meta50_sample teams."""
    hashes: set[str] = set()
    # Preferred: compute directly from matchup_regf.sqlite meta50_sample pastes
    if Path(regf_db).exists():
        con = sqlite3.connect(str(regf_db))
        try:
            rows = con.execute(
                "SELECT t.paste FROM team t JOIN team_set ts ON ts.team_id = t.team_id "
                "WHERE ts.set_name = 'meta50_sample'"
            ).fetchall()
        finally:
            con.close()
        for (paste,) in rows:
            slots = parse_showdown_blocks(str(paste))
            if len(slots) == 6:
                hashes.add(canonical_48_hash(slots))
    # Fallback / supplement: match excluded IDs against regf_pastes
    if regf_pastes is not None:
        ex_ids = load_excluded_regf_ids(data_dir)
        for pid, raw in regf_pastes:
            if pid in ex_ids:
                slots = parse_showdown_blocks(raw)
                if len(slots) == 6:
                    hashes.add(canonical_48_hash(slots))
    # Fallback: parse any inline pastes in regf-meta50-sample.json
    meta = json.loads((Path(data_dir) / "regf-meta50-sample.json").read_text(encoding="utf-8"))
    for row in meta.get("teams") or []:
        paste = row.get("paste") or row.get("text") or ""
        if paste:
            slots = parse_showdown_blocks(paste)
            if len(slots) == 6:
                hashes.add(canonical_48_hash(slots))
        if row.get("hash") and len(str(row["hash"])) == 40:
            hashes.add(str(row["hash"]))
    return hashes


def load_excluded_regf_ids(data_dir: Path = DEFAULT_DATA_DIR) -> set[str]:
    meta = json.loads((Path(data_dir) / "regf-meta50-sample.json").read_text(encoding="utf-8"))
    ids: set[str] = set()
    for row in meta.get("teams") or []:
        for key in ("id", "team_id", "source_id", "filename", "stem"):
            if row.get(key):
                ids.add(str(row[key]))
    return ids


def load_random_weak_exemplars(
    bench_path: Path = DEFAULT_RAND_EXEMPLAR_BENCH,
) -> list[dict[str, Any]]:
    """Load the two verified 2%-6% win-rate random weak exemplars from #711."""
    payload = json.loads(Path(bench_path).read_text(encoding="utf-8"))
    ex_raw = payload.get("random_exemplars")
    if isinstance(ex_raw, dict) and ex_raw.get("team1_paste") and ex_raw.get("team2_paste"):
        out: list[dict[str, Any]] = []
        for idx, key in enumerate(("team1_paste", "team2_paste"), start=1):
            slots = parse_showdown_blocks(str(ex_raw[key]))
            if len(slots) != 6:
                raise ValueError(f"Expected 6 slots in random exemplar {idx}, got {len(slots)}")
            out.append(
                {
                    "id": f"rand_ex_{idx}",
                    "hash": canonical_48_hash(slots),
                    "text": format_team_paste(slots, include_tera=False).strip(),
                    "slots": slots,
                }
            )
        return out
    if isinstance(ex_raw, list) and len(ex_raw) >= 2:
        out = []
        for idx, item in enumerate(ex_raw[:2]):
            text = str(item.get("text") or item.get("paste") or "").strip()
            slots = item.get("slots") or parse_showdown_blocks(text)
            norm = format_team_paste(slots, include_tera=False).strip()
            out.append(
                {
                    "id": str(item.get("id") or f"rand_ex_{idx + 1}"),
                    "hash": canonical_48_hash(slots),
                    "text": norm,
                    "slots": slots,
                }
            )
        return out
    # Fallback: parse from first task prompt in benchmark_521.json
    first_prompt = str(payload["probe_2a_completion"][0]["prompt"])
    parts = first_prompt.split("### Team 3", 1)[0]
    t1 = parts.split("### Team 1 (6 Pokémon)", 1)[1].split("### Team 2 (6 Pokémon)", 1)[0].strip()
    t2 = parts.split("### Team 2 (6 Pokémon)", 1)[1].strip()
    out = []
    for idx, txt in enumerate((t1, t2), start=1):
        slots = parse_showdown_blocks(txt)
        if len(slots) != 6:
            raise ValueError(f"Expected 6 slots in random exemplar {idx}, got {len(slots)}")
        out.append(
            {
                "id": f"rand_ex_{idx}",
                "hash": canonical_48_hash(slots),
                "text": format_team_paste(slots, include_tera=False).strip(),
                "slots": slots,
            }
        )
    return out


def _dedup_parse_pastes(
    items: Sequence[tuple[str, str]],
    *,
    skip_hashes: set[str],
    skip_ids: set[str] | None = None,
    include_tera: bool,
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    skip_ids = skip_ids or set()
    for pid, raw in sorted(items, key=lambda x: x[0]):
        if pid in skip_ids:
            continue
        slots = parse_showdown_blocks(raw)
        if len(slots) != 6:
            continue
        h = canonical_48_hash(slots)
        if h in skip_hashes or h in seen:
            continue
        seen.add(h)
        rows.append(
            {
                "id": pid,
                "hash": h,
                "text": format_team_paste(slots, include_tera=include_tera).strip(),
                "slots": slots,
            }
        )
    return rows


def _build_chat_prompt_2shot(
    *,
    fmt: str,
    exemplars: Sequence[dict[str, Any]],
    visible_text: str,
) -> str:
    is_regf = fmt == REGF_FORMAT
    fmt_label = "VGC 2024 Regulation F" if is_regf else "Pokémon Champions VGC 2026 Regulation M-B"
    rules = _CHAT_RULES_REGF if is_regf else _CHAT_RULES_REGMB
    return (
        f"You are a competitive Pokémon VGC team builder. Below are two example {fmt_label} teams "
        f"(Team 1 and Team 2) followed by five Pokémon of Team 3.\n"
        f"Task: Write ONLY the 6th Pokémon to complete Team 3 in exact Pokémon Showdown paste format.\n"
        f"{rules}{_CHAT_FOOTER_2SHOT}\n\n"
        f"### Example Team 1 (6 Pokémon)\n{exemplars[0]['text']}\n\n"
        f"### Example Team 2 (6 Pokémon)\n{exemplars[1]['text']}\n\n"
        f"### Team 3 (5 Pokémon — write the 6th Pokémon)\n{visible_text}\n"
    )


def _build_chat_prompt_0shot(*, fmt: str, visible_text: str) -> str:
    is_regf = fmt == REGF_FORMAT
    fmt_label = "VGC 2024 Regulation F" if is_regf else "Pokémon Champions VGC 2026 Regulation M-B"
    rules = _CHAT_RULES_REGF if is_regf else _CHAT_RULES_REGMB
    return (
        f"You are a competitive Pokémon VGC team builder. Below are five Pokémon of a {fmt_label} team (Team 3).\n"
        f"Task: Write ONLY the 6th Pokémon to complete Team 3 in exact Pokémon Showdown paste format.\n"
        f"{rules}{_CHAT_FOOTER_0SHOT}\n\n"
        f"### Team 3 (5 Pokémon — write the 6th Pokémon)\n{visible_text}\n"
    )


def _build_raw_prompt_2shot(exemplars: Sequence[dict[str, Any]], visible_text: str) -> str:
    return (
        f"### Team 1 (6 Pokémon)\n{exemplars[0]['text']}\n\n"
        f"### Team 2 (6 Pokémon)\n{exemplars[1]['text']}\n\n"
        f"### Team 3 (6 Pokémon)\n{visible_text}\n\n"
    )


def _build_raw_prompt_0shot(visible_text: str) -> str:
    return f"### Team 1 (6 Pokémon)\n{visible_text}\n\n"


def _make_task_row(
    *,
    arm: str,
    prompt_regime: str,
    fmt: str,
    row: dict[str, Any],
    exemplars: Sequence[dict[str, Any]],
    include_tera: bool,
) -> dict[str, Any]:
    vis_slots = row["slots"][:5]
    hidden_slot = row["slots"][5]
    vis_text = format_team_paste(vis_slots, include_tera=include_tera).strip()
    ex_hashes = [
        hashlib.sha1(format_slot_paste(s, include_tera=include_tera).encode()).hexdigest()
        for ex in exemplars
        for s in ex["slots"]
    ]
    ex_species = sorted({str(s["species"]) for ex in exemplars for s in ex["slots"]})
    if exemplars:
        user_prompt = _build_chat_prompt_2shot(fmt=fmt, exemplars=exemplars, visible_text=vis_text)
        raw_prompt = _build_raw_prompt_2shot(exemplars, vis_text)
    else:
        user_prompt = _build_chat_prompt_0shot(fmt=fmt, visible_text=vis_text)
        raw_prompt = _build_raw_prompt_0shot(vis_text)

    return {
        "task_id": f"{arm}__{row['id']}",
        "arm": arm,
        "prompt_regime": prompt_regime,
        "format": fmt,
        "source_id": row["id"],
        "source_hash": row["hash"],
        "n_visible": 5,
        "n_hidden": 1,
        "visible_slots": vis_slots,
        "hidden_slot": hidden_slot,
        "exemplar_ids": [ex["id"] for ex in exemplars],
        "exemplar_slot_hashes": ex_hashes,
        "exemplar_species": ex_species,
        "user_prompt": user_prompt,
        "raw_prompt": raw_prompt,
    }


def build_colm_benchmark(
    *,
    regf_pastes: Sequence[tuple[str, str]],
    regmb_pastes: Sequence[tuple[str, str]],
    random_exemplars: Sequence[dict[str, Any]],
    excluded_regf_hashes: set[str],
    excluded_regf_ids: set[str] | None = None,
    excluded_regmb_hashes: set[str],
    n_per_arm: int = DEFAULT_N_PER_ARM,
    seed: int = COLM_SEED,
) -> dict[str, Any]:
    """Build the frozen 300-task COLM n=100 benchmark plus 200-task 0-shot ablation."""
    if len(random_exemplars) < 2:
        raise ValueError("Need 2 verified random weak exemplars from #711")

    rng = random.Random(seed)
    rf_all = _dedup_parse_pastes(
        regf_pastes,
        skip_hashes=excluded_regf_hashes,
        skip_ids=excluded_regf_ids,
        include_tera=True,
    )
    mb_all = _dedup_parse_pastes(
        regmb_pastes,
        skip_hashes=excluded_regmb_hashes,
        include_tera=False,
    )
    rng.shuffle(rf_all)
    rng.shuffle(mb_all)

    if len(rf_all) < 2 + n_per_arm:
        raise ValueError(f"Need at least {2 + n_per_arm} clean Reg F teams, got {len(rf_all)}")
    if len(mb_all) < 2 + n_per_arm:
        raise ValueError(f"Need at least {2 + n_per_arm} clean Reg M-B teams, got {len(mb_all)}")

    rf_ex, rf_targets = rf_all[:2], rf_all[2 : 2 + n_per_arm]
    mb_ex, mb_targets = mb_all[:2], mb_all[2 : 2 + n_per_arm]
    rand_ex = list(random_exemplars[:2])

    tasks_300: list[dict[str, Any]] = []
    for row in rf_targets:
        tasks_300.append(
            _make_task_row(
                arm="regf_5v1",
                prompt_regime="2shot_meta",
                fmt=REGF_FORMAT,
                row=row,
                exemplars=rf_ex,
                include_tera=True,
            )
        )
    for row in mb_targets:
        tasks_300.append(
            _make_task_row(
                arm="regmb_5v1",
                prompt_regime="2shot_meta",
                fmt=REGMB_FORMAT,
                row=row,
                exemplars=mb_ex,
                include_tera=False,
            )
        )
    for row in mb_targets:
        tasks_300.append(
            _make_task_row(
                arm="rand_ex_regmb_5v1",
                prompt_regime="2shot_random",
                fmt=REGMB_FORMAT,
                row=row,
                exemplars=rand_ex,
                include_tera=False,
            )
        )

    tasks_0shot: list[dict[str, Any]] = []
    for row in rf_targets:
        tasks_0shot.append(
            _make_task_row(
                arm="regf_5v1_0shot",
                prompt_regime="0shot",
                fmt=REGF_FORMAT,
                row=row,
                exemplars=(),
                include_tera=True,
            )
        )
    for row in mb_targets:
        tasks_0shot.append(
            _make_task_row(
                arm="regmb_5v1_0shot",
                prompt_regime="0shot",
                fmt=REGMB_FORMAT,
                row=row,
                exemplars=(),
                include_tera=False,
            )
        )

    # Zero-leakage assertions (40-hex SHA-1 canonical_48_hash parity)
    for name, hset in (("excluded_regmb_hashes", excluded_regmb_hashes), ("excluded_regf_hashes", excluded_regf_hashes)):
        bad_len = [h for h in hset if len(h) != 40]
        if bad_len:
            raise ValueError(f"{name} must contain 40-char canonical_48_hash values, got sample {bad_len[0]!r}")
    mb_used = (
        {t["source_hash"] for t in tasks_300 if t["format"] == REGMB_FORMAT}
        | {ex["hash"] for ex in mb_ex}
        | {ex["hash"] for ex in rand_ex}
    )
    rf_used = {t["source_hash"] for t in tasks_300 if t["format"] == REGF_FORMAT} | {
        ex["hash"] for ex in rf_ex
    }
    if mb_used & excluded_regmb_hashes:
        raise ValueError("Leakage detected: Reg M-B benchmark overlaps top50 or held-out ranks 51-100")
    if rf_used & excluded_regf_hashes:
        raise ValueError("Leakage detected: Reg F benchmark overlaps meta50_sample")

    primary_payload: dict[str, Any] = {
        "schema_version": "colm_eval_719_v1",
        "issue": 719,
        "seed": seed,
        "n_per_arm": n_per_arm,
        "n_tasks": len(tasks_300),
        "arms": ["regf_5v1", "regmb_5v1", "rand_ex_regmb_5v1"],
        "exemplars": {
            "regf_meta": [{"id": ex["id"], "hash": ex["hash"]} for ex in rf_ex],
            "regmb_meta": [{"id": ex["id"], "hash": ex["hash"]} for ex in mb_ex],
            "regmb_random_weak": [{"id": ex["id"], "hash": ex["hash"]} for ex in rand_ex],
        },
        "tasks": tasks_300,
    }
    primary_payload["sha256"] = _canonical_json_sha256(primary_payload)

    zero_shot_payload: dict[str, Any] = {
        "schema_version": "colm_eval_719_0shot_v1",
        "issue": 719,
        "seed": seed,
        "n_per_arm": n_per_arm,
        "n_tasks": len(tasks_0shot),
        "arms": ["regf_5v1_0shot", "regmb_5v1_0shot"],
        "parent_sha256": primary_payload["sha256"],
        "tasks": tasks_0shot,
    }
    zero_shot_payload["sha256"] = _canonical_json_sha256(zero_shot_payload)

    return {
        "primary": primary_payload,
        "zero_shot": zero_shot_payload,
    }


def to_raw_prompt_tasks(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a vllm_inference-compatible tasks payload with `user_prompt` set to `raw_prompt`."""
    raw_tasks = [{**t, "user_prompt": t["raw_prompt"]} for t in payload["tasks"]]
    out = {
        **payload,
        "prompt_variant": "raw_base",
        "tasks": raw_tasks,
    }
    out.pop("sha256", None)
    out["sha256"] = _canonical_json_sha256(out)
    return out


def load_clean_teams_from_matchup_db(
    db_path: Path,
    *,
    opp_set: str = "meta50_sample",
) -> tuple[list[tuple[str, str]], set[str]]:
    """Load curated human legal teams from a regulation matchup DB, excluding `opp_set` by ID and 48-field hash.

    Restricts to teams present in `team_source` so model-generated teams added during battles
    are never sampled on rebuild. Returns `(clean_pastes, excluded_opp_48_hashes)`.
    """
    con = sqlite3.connect(str(db_path))
    try:
        opp_rows = con.execute(
            "SELECT t.paste FROM team t JOIN team_set ts ON ts.team_id = t.team_id "
            "WHERE ts.set_name = ?",
            (opp_set,),
        ).fetchall()
        opp_hashes: set[str] = set()
        for (paste,) in opp_rows:
            slots = parse_showdown_blocks(str(paste))
            if len(slots) == 6:
                opp_hashes.add(canonical_48_hash(slots))

        rows = con.execute(
            "SELECT DISTINCT t.team_id, t.paste FROM team t "
            "JOIN team_source src ON src.team_id = t.team_id "
            "WHERE t.legal = 1 "
            "AND t.team_id NOT IN (SELECT team_id FROM team_set WHERE set_name = ?) "
            "ORDER BY t.team_id",
            (opp_set,),
        ).fetchall()
    finally:
        con.close()
    return [(f"T{int(tid):06d}", str(paste)) for tid, paste in rows], opp_hashes


def build_temporal_ladder_benchmark(
    *,
    pools_by_tag: Mapping[str, Sequence[tuple[str, str]]],
    excluded_hashes_by_tag: dict[str, set[str]] | None = None,
    primary_tasks_payload: dict[str, Any],
    validate_fn: Callable[[str, str], str | None] | None = None,
    n_per_arm: int = DEFAULT_N_PER_ARM,
    seed: int = COLM_SEED,
) -> dict[str, Any]:
    """Build temporal-ladder 2-shot tasks (Series 12, Reg D, Reg H, Reg I) + 6-format format-header 0-shot ablation.

    When `validate_fn` is provided, every candidate source team is verified legal in Showdown
    before sampling (filtering out invalid source pastes such as 0-EV Series 12 pastes).
    Hidden slot index is chosen uniformly at random (seeded) per team to avoid alphabetical bias.
    """
    rng = random.Random(seed + 706)
    excluded_hashes_by_tag = excluded_hashes_by_tag or {}
    tasks_2shot: list[dict[str, Any]] = []
    tasks_0shot_hdr: list[dict[str, Any]] = []
    exemplars_meta: dict[str, Any] = {}

    for tag in ("series12", "regd", "regh", "regi"):
        spec = TEMPORAL_FORMAT_SPECS[tag]
        inc_tera = bool(spec["include_tera"])
        fmt = str(spec["format"])
        skip_hashes = excluded_hashes_by_tag.get(tag) or set()
        rows = _dedup_parse_pastes(pools_by_tag[tag], skip_hashes=skip_hashes, include_tera=inc_tera)
        if validate_fn is not None:
            rows = [r for r in rows if validate_fn(r["text"], fmt) is None]
        rng.shuffle(rows)
        if len(rows) < 2 + n_per_arm:
            raise ValueError(f"Need at least {2 + n_per_arm} clean legal teams for {tag}, got {len(rows)}")
        exs, targets = rows[:2], rows[2 : 2 + n_per_arm]
        exemplars_meta[tag] = [{"id": ex["id"], "hash": ex["hash"]} for ex in exs]
        ex_hashes = [
            hashlib.sha1(format_slot_paste(s, include_tera=inc_tera).encode()).hexdigest()
            for ex in exs
            for s in ex["slots"]
        ]
        ex_species = sorted({str(s["species"]) for ex in exs for s in ex["slots"]})
        header = str(spec["header"])
        label = str(spec["label"])
        rules = str(spec["rules"])

        for row in targets:
            hide_idx = rng.randrange(6)
            vis_slots = [s for idx_s, s in enumerate(row["slots"]) if idx_s != hide_idx]
            hidden_slot = row["slots"][hide_idx]
            vis_text = format_team_paste(vis_slots, include_tera=inc_tera).strip()
            raw_2shot = (
                f"### {label} Example Team 1 (6 Pokémon)\n{exs[0]['text']}\n\n"
                f"### {label} Example Team 2 (6 Pokémon)\n{exs[1]['text']}\n\n"
                f"{header}\n{vis_text}\n\n"
            )
            chat_2shot = (
                f"You are a competitive Pokémon VGC team builder. Below are two example {label} teams "
                f"(Team 1 and Team 2) followed by five Pokémon of Team 3.\n"
                f"Task: Write ONLY the 6th Pokémon to complete Team 3 in exact Pokémon Showdown paste format.\n"
                f"{rules}{_CHAT_FOOTER_2SHOT}\n\n"
                f"### Example Team 1 (6 Pokémon)\n{exs[0]['text']}\n\n"
                f"### Example Team 2 (6 Pokémon)\n{exs[1]['text']}\n\n"
                f"### Team 3 (5 Pokémon — write the 6th Pokémon)\n{vis_text}\n"
            )
            tasks_2shot.append(
                {
                    "task_id": f"{tag}_5v1__{row['id']}",
                    "arm": f"{tag}_5v1",
                    "prompt_regime": "2shot_meta_header",
                    "format": spec["format"],
                    "source_id": row["id"],
                    "source_hash": row["hash"],
                    "n_visible": 5,
                    "n_hidden": 1,
                    "visible_slots": vis_slots,
                    "hidden_slot": hidden_slot,
                    "exemplar_ids": [ex["id"] for ex in exs],
                    "exemplar_slot_hashes": ex_hashes,
                    "exemplar_species": ex_species,
                    "user_prompt": chat_2shot,
                    "raw_prompt": raw_2shot,
                }
            )
            raw_0shot_hdr = f"{header}\n{vis_text}\n\n"
            chat_0shot_hdr = (
                f"You are a competitive Pokémon VGC team builder. Below are five Pokémon of a {label} team (Team 3).\n"
                f"Task: Write ONLY the 6th Pokémon to complete Team 3 in exact Pokémon Showdown paste format.\n"
                f"{rules}{_CHAT_FOOTER_0SHOT}\n\n"
                f"{header}\n{vis_text}\n"
            )
            tasks_0shot_hdr.append(
                {
                    "task_id": f"{tag}_5v1_0shot_hdr__{row['id']}",
                    "arm": f"{tag}_5v1_0shot_hdr",
                    "prompt_regime": "0shot_header_706",
                    "format": spec["format"],
                    "source_id": row["id"],
                    "source_hash": row["hash"],
                    "n_visible": 5,
                    "n_hidden": 1,
                    "visible_slots": vis_slots,
                    "hidden_slot": hidden_slot,
                    "exemplar_ids": [],
                    "exemplar_slot_hashes": [],
                    "exemplar_species": [],
                    "user_prompt": chat_0shot_hdr,
                    "raw_prompt": raw_0shot_hdr,
                }
            )

    # Also include the exact same 100 Reg F and 100 Reg M-B targets from #719 in the #706-header 0-shot ablation!
    for arm_src, tag in (("regf_5v1", "regf"), ("regmb_5v1", "regmb")):
        spec = TEMPORAL_FORMAT_SPECS[tag]
        inc_tera = bool(spec["include_tera"])
        header = str(spec["header"])
        label = str(spec["label"])
        rules = str(spec["rules"])
        for t in primary_tasks_payload["tasks"]:
            if t["arm"] != arm_src:
                continue
            vis_text = format_team_paste(t["visible_slots"], include_tera=inc_tera).strip()
            tasks_0shot_hdr.append(
                {
                    "task_id": f"{tag}_5v1_0shot_hdr__{t['source_id']}",
                    "arm": f"{tag}_5v1_0shot_hdr",
                    "prompt_regime": "0shot_header_706",
                    "format": spec["format"],
                    "source_id": t["source_id"],
                    "source_hash": t["source_hash"],
                    "n_visible": 5,
                    "n_hidden": 1,
                    "visible_slots": t["visible_slots"],
                    "hidden_slot": t["hidden_slot"],
                    "exemplar_ids": [],
                    "exemplar_slot_hashes": [],
                    "exemplar_species": [],
                    "user_prompt": (
                        f"You are a competitive Pokémon VGC team builder. Below are five Pokémon of a {label} team (Team 3).\n"
                        f"Task: Write ONLY the 6th Pokémon to complete Team 3 in exact Pokémon Showdown paste format.\n"
                        f"{rules}{_CHAT_FOOTER_0SHOT}\n\n"
                        f"{header}\n{vis_text}\n"
                    ),
                    "raw_prompt": f"{header}\n{vis_text}\n\n",
                }
            )

    p2: dict[str, Any] = {
        "schema_version": "colm_eval_719_temporal_2shot_v1",
        "issue": 719,
        "seed": seed + 706,
        "n_per_arm": n_per_arm,
        "n_tasks": len(tasks_2shot),
        "arms": ["series12_5v1", "regd_5v1", "regh_5v1", "regi_5v1"],
        "exemplars": exemplars_meta,
        "tasks": tasks_2shot,
    }
    p2["sha256"] = _canonical_json_sha256(p2)

    p0: dict[str, Any] = {
        "schema_version": "colm_eval_719_temporal_0shot_hdr_v1",
        "issue": 719,
        "seed": seed + 706,
        "n_per_arm": n_per_arm,
        "n_tasks": len(tasks_0shot_hdr),
        "arms": [
            "series12_5v1_0shot_hdr",
            "regd_5v1_0shot_hdr",
            "regf_5v1_0shot_hdr",
            "regh_5v1_0shot_hdr",
            "regi_5v1_0shot_hdr",
            "regmb_5v1_0shot_hdr",
        ],
        "tasks": tasks_0shot_hdr,
    }
    p0["sha256"] = _canonical_json_sha256(p0)
    return {"two_shot": p2, "zero_shot_header": p0}


# ---------------------------------------------------------------- syntax normalization & judging
_SLOT6_HEADER_NOISE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*(?:6th pok[eé]mon|slot 6|pok[eé]mon 6|final answer|answer)\b.*|"
    r"(?:here is|here's|6th pok[eé]mon|slot 6|final answer|answer|pok[eé]mon 6)[^@\n]*:?\s*)$",
    re.IGNORECASE,
)
_TEAM_BOUNDARY_RE = re.compile(r"^\s*#{2,6}\s*(?:team|example|vgc|pok[eé]mon champions)\b", re.IGNORECASE)
_TERA_LINE_RE = re.compile(r"^\s*[-*•]?\s*tera\s+type\s*:", re.IGNORECASE | re.MULTILINE)


def normalize_paste_syntax(raw_text: str) -> str:
    """Syntax-normalize a single-Pokémon Showdown paste without repairing game-legal semantics.

    Respects `###` team-boundary stop markers (never promotes Pokémon from a newly started team)
    and refuses multi-Pokémon dumps (returns empty string if multiple `Ability:` lines appear
    before a stop marker). Strips wrapping markdown fences, bold/italic markers, leading slot-6
    prose headers, bulleted metadata lines, `Nature: <X>` -> `<X> Nature`, and `Species@Item`.
    """
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""
    # Stop at any team-boundary heading BEFORE stripping prose/markdown (preserves _cut_at_stop)
    pre_lines: list[str] = []
    for ln in text.splitlines():
        if _TEAM_BOUNDARY_RE.match(ln):
            break
        pre_lines.append(ln)
    text = "\n".join(pre_lines).strip()
    if not text:
        return ""

    # Only unwrap a code fence if the response starts with (or leads with a header before) the fence
    fence = re.match(r"^(?:[^\n]*\n){0,2}```(?:[a-zA-Z0-9_-]*)\n(.*?)```", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = text.replace("—", "-").replace("–", "-")

    # Refuse multi-Pokémon dumps (more than one Ability: line in the single-slot answer)
    ability_lines = re.findall(r"^\s*[-*•]?\s*Ability\s*:", text, flags=re.IGNORECASE | re.MULTILINE)
    if len(ability_lines) > 1:
        return ""

    cleaned_lines: list[str] = []
    started = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not started:
            if not line or _SLOT6_HEADER_NOISE_RE.match(line):
                continue
            line = re.sub(r"^\s*\d+[.)]\s+", "", line)
            # Allow species headers with item (@), gender parentheses (M)/(F), hyphens, and Unicode letters
            if "@" in line or re.match(r"^[^\W\d_][\w' .:()\-]+$", line, flags=re.UNICODE):
                started = True
            else:
                continue
        if started:
            if not line:
                if any(l.startswith("- ") for l in cleaned_lines):
                    break
                continue
            m_meta = re.match(
                r"^[-*•]\s*(Ability:|Level:|Tera Type:|EVs:|IVs:|Nature:|Shiny:|Happiness:|.+ Nature\s*$)(.*)$",
                line,
                flags=re.IGNORECASE,
            )
            if m_meta:
                line = (m_meta.group(1) + m_meta.group(2)).strip()
            elif re.match(r"^[-*•]\s*\S+", line):
                line = "- " + re.sub(r"^[-*•]\s*", "", line)
            m_nat = re.match(r"^Nature:\s*([A-Za-z]+)\s*$", line, flags=re.IGNORECASE)
            if m_nat:
                line = f"{m_nat.group(1).capitalize()} Nature"
            if not cleaned_lines and "@" in line and " @ " not in line:
                left, right = line.split("@", 1)
                line = f"{left.strip()} @ {right.strip()}"
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def judge_sample(
    task: dict[str, Any],
    answer_text: str,
    validate_fn: Callable[[str, str], str | None],
    dex_tables: dict[str, Any],
) -> dict[str, Any]:
    """Judge one generated sample under both strict and syntax-normalized Showdown legality.

    Enforces monotonicity (`norm_legal >= strict_legal`) and rejects forbidden `Tera Type:` lines
    on no-Tera formats (`gen9championsvgc2026regmb`, `gen8vgc2022`).
    """
    fmt = str(task["format"])
    forbids_tera = fmt in NO_TERA_FORMATS

    strict: dict[str, Any] = judge_paste_completion(task, answer_text, validate_fn, dex_tables)
    strict_has_forbidden_tera = forbids_tera and bool(_TERA_LINE_RE.search(strict["trimmed_completion"]))
    strict_legal = bool(strict["legal"]) and not strict_has_forbidden_tera
    if strict_has_forbidden_tera and "Tera Type forbidden in format" not in strict["showdown_errors"]:
        strict = {**strict, "legal": False, "showdown_errors": [*strict["showdown_errors"], "Tera Type forbidden in format"]}

    normalized: dict[str, Any]
    if strict_legal:
        normalized = strict
        norm_legal = True
    else:
        norm_text = normalize_paste_syntax(answer_text)
        if not norm_text or norm_text == answer_text.strip():
            normalized = strict
        else:
            normalized = judge_paste_completion(task, norm_text, validate_fn, dex_tables)
            norm_has_forbidden_tera = forbids_tera and bool(_TERA_LINE_RE.search(norm_text))
            if norm_has_forbidden_tera:
                normalized = {
                    **normalized,
                    "legal": False,
                    "showdown_errors": [*normalized["showdown_errors"], "Tera Type forbidden in format"],
                }
        norm_legal = strict_legal or bool(normalized["legal"])

    best: dict[str, Any] = strict if strict_legal else normalized
    ex_species_ids = {to_id(sp) for sp in (task.get("exemplar_species") or [])}
    gen_species = ""
    copied_species = False
    team_slots = best.get("team_slots")
    if isinstance(team_slots, list) and len(team_slots) == 6:
        gen_species = str(team_slots[5]["species"])
        copied_species = to_id(gen_species) in ex_species_ids

    copied_block = bool(best["copied_exemplar_block"])

    return {
        "task_id": task["task_id"],
        "arm": task["arm"],
        "prompt_regime": task.get("prompt_regime", ""),
        "format": fmt,
        "strict_reads_as_team": bool(strict["reads_as_team"]),
        "strict_legal": strict_legal,
        "norm_reads_as_team": bool(normalized["reads_as_team"]),
        "norm_legal": norm_legal,
        "copied_exemplar_block": copied_block,
        "copied_exemplar_species": copied_species,
        "novel_strict_legal": strict_legal and not bool(strict["copied_exemplar_block"]),
        "novel_norm_legal": norm_legal and not copied_block,
        "novel_species_norm_legal": norm_legal and not copied_species,
        "gen_species": gen_species,
        "paste": best["paste"] if norm_legal else "",
        "strict_errors": strict["showdown_errors"],
        "norm_errors": normalized["showdown_errors"],
        "rules": best["rules"],
    }


# ---------------------------------------------------------------- statistics
def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k) (Chen et al., 2021)."""
    if k <= 0 or n <= 0:
        raise ValueError(f"n and k must be positive, got n={n}, k={k}")
    if k > n:
        raise ValueError(f"k={k} exceeds n={n}")
    if c < 0 or c > n:
        raise ValueError(f"c={c} out of range [0, {n}]")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total < 0:
        raise ValueError(f"total must be non-negative, got {total}")
    if successes < 0 or successes > total:
        raise ValueError(f"successes={successes} out of range [0, {total}]")
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = COLM_SEED,
) -> tuple[float, float] | None:
    """Percentile bootstrap CI for the mean of `values` (None when n < 2)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (lo, hi)


def paired_mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided paired McNemar test on binary task outcomes."""
    if len(a) != len(b):
        raise ValueError(f"Paired vectors must match in length ({len(a)} vs {len(b)})")
    b_only = sum(1 for x, y in zip(a, b, strict=True) if (not x) and y)
    a_only = sum(1 for x, y in zip(a, b, strict=True) if x and (not y))
    discordant = a_only + b_only
    if discordant == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        tail = math.ldexp(sum(math.comb(discordant, i) for i in range(k + 1)), -discordant)
        p_val = min(1.0, 2.0 * tail)
    n = len(a)
    rate_a = sum(bool(x) for x in a) / n if n else 0.0
    rate_b = sum(bool(y) for y in b) / n if n else 0.0
    return {
        "n": n,
        "rate_a": rate_a,
        "rate_b": rate_b,
        "diff_b_minus_a": rate_b - rate_a,
        "a_only": a_only,
        "b_only": b_only,
        "discordant": discordant,
        "p_value": float(p_val),
    }


def paired_permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_perm: int = 10_000,
    seed: int = COLM_SEED,
) -> dict[str, Any]:
    """Two-sided paired sign-flip permutation test on task-level scores."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Paired vectors must match in shape ({arr_a.shape} vs {arr_b.shape})")
    n = int(arr_a.size)
    if n == 0:
        return {"n": 0, "mean_a": 0.0, "mean_b": 0.0, "diff_b_minus_a": 0.0, "p_value": 1.0}
    diffs = arr_b - arr_a
    obs = float(diffs.mean())
    if np.all(diffs == 0.0):
        return {
            "n": n,
            "mean_a": float(arr_a.mean()),
            "mean_b": float(arr_b.mean()),
            "diff_b_minus_a": 0.0,
            "p_value": 1.0,
        }
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, n))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    extreme = int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12))
    p_val = float((extreme + 1) / (n_perm + 1))
    return {
        "n": n,
        "mean_a": float(arr_a.mean()),
        "mean_b": float(arr_b.mean()),
        "diff_b_minus_a": obs,
        "p_value": p_val,
    }


# ---------------------------------------------------------------- scoring a raw vllm_inference output
def score_raw_eval_payload(
    tasks_payload: dict[str, Any],
    raw_eval: dict[str, Any],
    validate_fn: Callable[[str, str], str | None],
    dex_tables: dict[str, Any],
    *,
    pass_ks: Sequence[int] = (1, 8, 16),
) -> dict[str, Any]:
    """Score all rows of a `vllm_inference.py` raw eval JSON and aggregate per-arm metrics."""
    task_map = {t["task_id"]: t for t in tasks_payload["tasks"]}
    scored_rows: list[dict[str, Any]] = []
    by_arm_task: dict[str, dict[str, list[dict[str, Any]]]] = {}
    seen_pairs: set[tuple[str, int]] = set()

    for row in raw_eval["results"]:
        tid = str(row["task_id"])
        if tid not in task_map:
            raise ValueError(f"Unknown task_id {tid!r} in raw_eval results")
        sidx = int(row.get("sample_idx", 0))
        if (tid, sidx) in seen_pairs:
            raise ValueError(f"Duplicate (task_id, sample_idx) pair: {(tid, sidx)!r}")
        seen_pairs.add((tid, sidx))
        task = task_map[tid]
        judged = judge_sample(task, str(row.get("answer_text") or ""), validate_fn, dex_tables)
        merged = {
            **judged,
            "sample_idx": sidx,
            "n_new_tokens": int(row.get("n_new_tokens", 0)),
            "hit_eos": row.get("hit_eos"),
            "hit_close_think": row.get("hit_close_think"),
            "budget_forced": row.get("budget_forced"),
            "looped": row.get("looped"),
            "hit_token_limit": row.get("hit_token_limit"),
        }
        scored_rows.append(merged)
        by_arm_task.setdefault(task["arm"], {}).setdefault(tid, []).append(merged)

    missing_tids = set(task_map) - {tid for g in by_arm_task.values() for tid in g}
    if missing_tids:
        raise ValueError(f"Missing {len(missing_tids)} task(s) from raw_eval results, e.g. {sorted(missing_tids)[:3]}")

    arm_summaries: dict[str, Any] = {}
    for arm, task_groups in sorted(by_arm_task.items()):
        tids = sorted(task_groups)
        n_tasks = len(tids)
        sample_counts = {len(task_groups[tid]) for tid in tids}
        if len(sample_counts) != 1:
            raise ValueError(f"Uneven sample counts in arm {arm!r}: {sorted(sample_counts)}")
        samples_per_task = next(iter(sample_counts))
        first_samples = [min(task_groups[tid], key=lambda r: r["sample_idx"]) for tid in tids]
        all_samples = [r for tid in tids for r in task_groups[tid]]

        def _rate_block(flags: Sequence[bool], *, clustered: bool = False) -> dict[str, Any]:
            k_ok = sum(bool(x) for x in flags)
            n_tot = len(flags)
            blk: dict[str, Any] = {
                "count": k_ok,
                "total": n_tot,
                "rate": k_ok / n_tot if n_tot else 0.0,
            }
            if not clustered:
                lo, hi = wilson_ci(k_ok, n_tot)
                blk["ci95_wilson"] = [round(lo, 4), round(hi, 4)]
            return blk

        pass_at_k_metrics: dict[str, Any] = {}
        for metric_key in ("strict_legal", "norm_legal", "novel_norm_legal", "novel_species_norm_legal"):
            per_k: dict[str, Any] = {}
            for k in pass_ks:
                if k > samples_per_task:
                    continue
                vals = [
                    unbiased_pass_at_k(len(task_groups[tid]), sum(bool(r[metric_key]) for r in task_groups[tid]), k)
                    for tid in tids
                ]
                ci = bootstrap_ci(vals)
                per_k[f"pass@{k}"] = {
                    "mean": float(np.mean(vals)),
                    "ci95_bootstrap": [round(ci[0], 4), round(ci[1], 4)] if ci is not None else None,
                }
            avg_vals = [
                sum(bool(r[metric_key]) for r in task_groups[tid]) / len(task_groups[tid])
                for tid in tids
            ]
            aci = bootstrap_ci(avg_vals)
            per_k[f"avg@{samples_per_task}"] = {
                "mean": float(np.mean(avg_vals)),
                "ci95_bootstrap": [round(aci[0], 4), round(aci[1], 4)] if aci is not None else None,
            }
            pass_at_k_metrics[metric_key] = per_k

        arm_summaries[arm] = {
            "arm": arm,
            "reader_name": ARM_READER_NAMES.get(arm, arm),
            "n_tasks": n_tasks,
            "samples_per_task": samples_per_task,
            "sample0_strict_legal": _rate_block([r["strict_legal"] for r in first_samples]),
            "sample0_norm_legal": _rate_block([r["norm_legal"] for r in first_samples]),
            "sample0_novel_norm_legal": _rate_block([r["novel_norm_legal"] for r in first_samples]),
            "sample0_novel_species_norm_legal": _rate_block([r["novel_species_norm_legal"] for r in first_samples]),
            "sample0_copied_exemplar_block": _rate_block([r["copied_exemplar_block"] for r in first_samples]),
            "sample0_copied_exemplar_species": _rate_block([r["copied_exemplar_species"] for r in first_samples]),
            "all_samples_strict_legal": _rate_block(
                [r["strict_legal"] for r in all_samples], clustered=(samples_per_task > 1)
            ),
            "all_samples_norm_legal": _rate_block(
                [r["norm_legal"] for r in all_samples], clustered=(samples_per_task > 1)
            ),
            "pass_at_k": pass_at_k_metrics,
        }

    return {
        "schema_version": "colm_eval_719_scored_v2",
        "scored_at": _now_iso(),
        "benchmark_sha256": tasks_payload.get("sha256"),
        "hf_repo": raw_eval.get("hf_repo"),
        "sampling": raw_eval.get("sampling"),
        "sampling_preset": raw_eval.get("sampling_preset"),
        "thinking_mode": raw_eval.get("thinking_mode"),
        "raw_prompt": raw_eval.get("raw_prompt"),
        "thinking": raw_eval.get("thinking"),
        "hardware": raw_eval.get("hardware"),
        "timings_sec": raw_eval.get("timings_sec"),
        "arms": arm_summaries,
        "rows": scored_rows,
    }


# ---------------------------------------------------------------- battles (policy_id = 15 & policy_id = 8)
def battle_scored_payload(  # noqa: C901
    scored: dict[str, Any],
    *,
    regmb_db: Path = DEFAULT_REGMB_DB,
    regf_db: Path = DEFAULT_REGF_DB,
    regmb_engine: Path = DEFAULT_REGMB_P15_ENGINE,
    regf_engine: Path = DEFAULT_REGF_P8_ENGINE,
    per_cell: int = 1,
    workers: int = 4,
    seed: int = COLM_SEED,
    origin_prefix: str = "colm719",
) -> dict[str, Any]:
    """Battle every unique legal completed team in `scored` under Rust Foul Play.

    - Regulation M-B: policy_id = 15 (10k iters, leads-first 2500+500, lazy expand,
      engine=d7ec59ba4bc7b5eb) against `top50` (held-out ranks 51-100 untouched).
    - Regulation F: policy_id = 8 (10k iters, leads-first 2500+500, lazy expand,
      engine=812d2ed1ff63807b) against `meta50_sample`.
    """
    import contextlib
    import heldout as H
    import matchup_db as M
    import rust_matchup_runner as rmr

    @contextlib.contextmanager
    def _scoped_heldout_from_db(con: sqlite3.Connection):
        try:
            H.identities()
            yield
            return
        except FileNotFoundError:
            pass
        hids = H.ids()
        q = (
            "SELECT DISTINCT ts.source_id, t.paste FROM team_source ts "
            "JOIN team t ON t.team_id = ts.team_id "
            f"WHERE ts.source_id IN ({','.join('?' * len(hids))})"
        )
        rows_h = con.execute(q, hids).fetchall()
        found_ids = {str(sid) for sid, _ in rows_h}
        if found_ids != set(hids):
            raise RuntimeError(f"Expected all {len(hids)} held-out IDs in DB, missing {sorted(set(hids) - found_ids)[:5]}")
        keys = frozenset(H.grid_key_text(p) for _, p in rows_h)
        orig_identities = H.identities
        setattr(H, "identities", lambda _keys=keys: _keys)
        try:
            yield
        finally:
            setattr(H, "identities", orig_identities)

    rows = scored["rows"]
    data_home = Path(regf_db).parent
    configs: list[tuple[str, Path, Path, str]] = [
        (REGMB_FORMAT, Path(regmb_db), Path(regmb_engine), "top50"),
        (REGF_FORMAT, Path(regf_db), Path(regf_engine), "meta50_sample"),
        ("gen9vgc2023regd", data_home / "matchup_regd.sqlite", Path(regf_engine), "meta50_sample"),
        ("gen9vgc2024regh", data_home / "matchup_regh.sqlite", Path(regf_engine), "meta50_sample"),
        ("gen9vgc2025regi", data_home / "matchup_regi.sqlite", Path(regf_engine), "meta50_sample"),
    ]
    pastes_by_fmt: dict[str, list[str]] = {fmt: [] for fmt, _, _, _ in configs}
    seen_by_fmt: dict[str, set[str]] = {fmt: set() for fmt, _, _, _ in configs}

    for r in rows:
        if r.get("norm_legal") and r.get("paste"):
            fmt = str(r["format"])
            paste = str(r["paste"])
            if fmt in pastes_by_fmt and paste not in seen_by_fmt[fmt]:
                seen_by_fmt[fmt].add(paste)
                pastes_by_fmt[fmt].append(paste)

    battle_meta: dict[str, Any] = {}
    score_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for fmt, db_path, engine_path, opp_set in configs:
        pastes = pastes_by_fmt[fmt]
        if not pastes:
            battle_meta[fmt] = {"n_unique_teams": 0, "policy_id": None, "seconds": 0.0}
            continue
        if not db_path.exists():
            raise FileNotFoundError(f"Matchup database not found: {db_path}")
        if not engine_path.exists():
            raise FileNotFoundError(f"Rust engine binary not found: {engine_path}")

        t0 = time.perf_counter()
        old_env = os.environ.get("RUST_ENGINE_BIN")
        old_bin = rmr.BIN
        os.environ["RUST_ENGINE_BIN"] = str(engine_path)
        rmr.BIN = engine_path
        try:
            runner = rmr.RustMatchupRunner(
                policy="rust_foulplay_det",
                iterations=10_000,
                samples=1,
                workers=workers,
                format_id=fmt,
                check_spreads=False,
            )
            con = M.connect(db_path, format_id=fmt)
            try:
                ctx = _scoped_heldout_from_db(con) if fmt == REGMB_FORMAT else contextlib.nullcontext()
                with ctx:
                    pid = runner.register(con)
                    res_list = M.score_pastes(
                        con,
                        pastes,
                        per_cell=per_cell,
                        set_name=opp_set,
                        seed=seed,
                        origin=f"{origin_prefix}_{fmt}",
                        policy_id=pid,
                        runner=runner,
                    )
            finally:
                con.close()
        finally:
            rmr.BIN = old_bin
            if old_env is None:
                os.environ.pop("RUST_ENGINE_BIN", None)
            else:
                os.environ["RUST_ENGINE_BIN"] = old_env

        dt = round(time.perf_counter() - t0, 2)
        battle_meta[fmt] = {
            "n_unique_teams": len(pastes),
            "policy_id": int(pid),
            "opponent_set": opp_set,
            "per_cell": per_cell,
            "engine_bin": str(engine_path),
            "seconds": dt,
        }
        for paste, srow in zip(pastes, res_list, strict=True):
            if srow.get("heldout"):
                raise RuntimeError(f"Generated team matched held-out ranks 51-100 (team_id={srow.get('team_id')})")
            if srow.get("illegal"):
                raise RuntimeError(f"Previously validated legal team rejected by matchup_db (team_id={srow.get('team_id')})")
            score_lookup[(fmt, paste)] = {
                "policy_id": int(pid),
                "team_id": srow.get("team_id"),
                "win_rate": srow.get("score"),
                "battles": srow.get("battles"),
            }

    # Attach battle scores onto rows and compute per-arm win-rate stats
    for r in rows:
        key = (str(r["format"]), str(r.get("paste") or ""))
        if key in score_lookup:
            r["battle"] = score_lookup[key]
        else:
            r["battle"] = None

    for arm, summary in scored["arms"].items():
        arm_rows = [r for r in rows if r["arm"] == arm]
        by_tid: dict[str, list[dict[str, Any]]] = {}
        for r in arm_rows:
            by_tid.setdefault(r["task_id"], []).append(r)

        sample0_wrs: list[float] = []
        best_of_k_wrs: list[float] = []
        novel_sample0_wrs: list[float] = []
        for tid, group in sorted(by_tid.items()):
            s0 = min(group, key=lambda x: x["sample_idx"])
            b0 = s0.get("battle")
            if b0 and b0.get("win_rate") is not None:
                wr = float(b0["win_rate"])
                sample0_wrs.append(wr)
                if s0.get("novel_norm_legal"):
                    novel_sample0_wrs.append(wr)
            legal_wrs = [
                float(x["battle"]["win_rate"])
                for x in group
                if x.get("battle") and x["battle"].get("win_rate") is not None
            ]
            if legal_wrs:
                best_of_k_wrs.append(max(legal_wrs))

        def _wr_stats(vals: Sequence[float]) -> dict[str, Any]:
            if not vals:
                return {"n_battled": 0, "mean_wr": None, "median_wr": None, "ci95_bootstrap": None, "ge50_count": 0}
            ci = bootstrap_ci(vals)
            return {
                "n_battled": len(vals),
                "mean_wr": round(float(np.mean(vals)), 4),
                "median_wr": round(float(np.median(vals)), 4),
                "ci95_bootstrap": [round(ci[0], 4), round(ci[1], 4)] if ci is not None else None,
                "ge50_count": sum(1 for v in vals if v >= 0.5),
            }

        summary["battles"] = {
            "sample0_legal": _wr_stats(sample0_wrs),
            "sample0_novel_legal": _wr_stats(novel_sample0_wrs),
            "best_of_k_legal": _wr_stats(best_of_k_wrs),
        }

    scored["battle_meta"] = battle_meta
    return scored


# ---------------------------------------------------------------- reconciled COLM summary
def _can_compare_battles(
    meta_a: dict[str, Any] | None,
    meta_b: dict[str, Any] | None,
    fmt: str,
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
) -> bool:
    """Return True only when both runs were battled on `fmt` under the same policy with complete legal coverage."""
    if not meta_a or not meta_b or fmt not in meta_a or fmt not in meta_b:
        return False
    ma, mb = meta_a[fmt], meta_b[fmt]
    pid_a, pid_b = ma.get("policy_id"), mb.get("policy_id")
    # If both had teams battled, policies and opponent settings must match exactly
    if pid_a is not None and pid_b is not None:
        if pid_a != pid_b or ma.get("opponent_set") != mb.get("opponent_set") or ma.get("per_cell") != mb.get("per_cell"):
            return False
    # Every legal row in both runs must have a recorded win_rate (never treat unbattled legal teams as 0.0)
    for row in (*rows_a, *rows_b):
        if row.get("norm_legal"):
            b = row.get("battle")
            if not b or b.get("win_rate") is None:
                return False
    return True


def build_reconciled_summary(
    runs: dict[str, dict[str, Any]],
    *,
    benchmark_sha256: str = "",
) -> dict[str, Any]:
    """Build reconciled COLM summary JSON with paired McNemar and permutation tests."""
    run_summaries: dict[str, Any] = {}
    for run_id, payload in runs.items():
        run_summaries[run_id] = {
            "run_id": run_id,
            "reader_name": MODEL_READER_NAMES.get(run_id, run_id),
            "benchmark_sha256": payload.get("benchmark_sha256") or benchmark_sha256,
            "hf_repo": payload.get("hf_repo"),
            "sampling": payload.get("sampling"),
            "thinking": payload.get("thinking"),
            "battle_meta": payload.get("battle_meta"),
            "arms": payload.get("arms"),
        }

    # Pairwise significance tests across runs on shared arms
    run_ids = list(runs.keys())
    comparisons: list[dict[str, Any]] = []
    for i in range(len(run_ids)):
        for j in range(i + 1, len(run_ids)):
            ra, rb = run_ids[i], run_ids[j]
            rows_a = runs[ra]["rows"]
            rows_b = runs[rb]["rows"]
            arms_a = {r["arm"] for r in rows_a}
            arms_b = {r["arm"] for r in rows_b}
            for arm in sorted(arms_a & arms_b):
                map_a = {r["task_id"]: r for r in rows_a if r["arm"] == arm and r["sample_idx"] == 0}
                map_b = {r["task_id"]: r for r in rows_b if r["arm"] == arm and r["sample_idx"] == 0}
                shared_tids = sorted(set(map_a) & set(map_b))
                if not shared_tids:
                    continue
                fmt = str(map_a[shared_tids[0]]["format"])
                paired_a = [map_a[t] for t in shared_tids]
                paired_b = [map_b[t] for t in shared_tids]
                comp: dict[str, Any] = {
                    "arm": arm,
                    "arm_reader_name": ARM_READER_NAMES.get(arm, arm),
                    "run_a": ra,
                    "run_b": rb,
                    "run_a_reader_name": MODEL_READER_NAMES.get(ra, ra),
                    "run_b_reader_name": MODEL_READER_NAMES.get(rb, rb),
                    "n_paired": len(shared_tids),
                    "mcnemar_strict_legal": paired_mcnemar_exact(
                        [bool(r["strict_legal"]) for r in paired_a],
                        [bool(r["strict_legal"]) for r in paired_b],
                    ),
                    "mcnemar_norm_legal": paired_mcnemar_exact(
                        [bool(r["norm_legal"]) for r in paired_a],
                        [bool(r["norm_legal"]) for r in paired_b],
                    ),
                    "mcnemar_novel_norm_legal": paired_mcnemar_exact(
                        [bool(r["novel_norm_legal"]) for r in paired_a],
                        [bool(r["novel_norm_legal"]) for r in paired_b],
                    ),
                    "mcnemar_novel_species_norm_legal": paired_mcnemar_exact(
                        [bool(r["novel_species_norm_legal"]) for r in paired_a],
                        [bool(r["novel_species_norm_legal"]) for r in paired_b],
                    ),
                }
                if _can_compare_battles(runs[ra].get("battle_meta"), runs[rb].get("battle_meta"), fmt, paired_a, paired_b):
                    wr_a = [float(r["battle"]["win_rate"]) if r.get("norm_legal") else 0.0 for r in paired_a]
                    wr_b = [float(r["battle"]["win_rate"]) if r.get("norm_legal") else 0.0 for r in paired_b]
                    if any(v > 0 for v in wr_a) or any(v > 0 for v in wr_b):
                        comp["perm_win_rate_zero_for_illegal"] = paired_permutation_test(wr_a, wr_b)
                comparisons.append(comp)

    return {
        "schema_version": "colm_eval_719_summary_v2",
        "generated_at": _now_iso(),
        "benchmark_sha256": benchmark_sha256,
        "runs": run_summaries,
        "pairwise_comparisons": comparisons,
    }


def format_summary_markdown(summary: dict[str, Any]) -> str:
    """Render a concise, AGENTS.md-compliant Markdown report with 95% CIs and paired significance tests."""
    lines = [
        "# COLM n=100 Team-Completion Evaluation Summary (#719)",
        "",
        f"- Primary benchmark SHA-256: `{summary.get('benchmark_sha256') or 'per-run'}`",
        f"- Generated: `{summary.get('generated_at')}`",
        "- Confidence intervals: legality rates report 95% Wilson intervals; mean win rates (on battled legal teams) report 95% percentile bootstrap intervals (omitted when `n < 2`).",
        "- Differences in paired tests are reported as Run B minus Run A in percentage points (pp). Paired win-rate permutation tests assign 0.0 to illegal completions and are computed only when both runs have complete battle coverage under the same policy.",
        "",
        "## Per-arm legality, novelty, pass@k, and Foul Play win rate",
        "",
        "| Model & setting | Arm | Strict legal (95% Wilson CI) | Syntax-normalized legal (95% Wilson CI) | Novel block legal | Novel species legal | Exact block copy | pass@1 / pass@8 / pass@16 (normalized) | Mean win rate (95% bootstrap CI, battled) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run_id, r in summary["runs"].items():
        rname = MODEL_READER_NAMES.get(run_id, r.get("reader_name", run_id))
        run_label = f"{rname} (`{run_id}`)" if rname != run_id else f"`{run_id}`"
        for arm_id, a in sorted((r.get("arms") or {}).items()):
            aname = ARM_READER_NAMES.get(arm_id, a.get("reader_name", arm_id))

            def _fmt_rate(blk: dict[str, Any] | None) -> str:
                if not blk:
                    return "—"
                if blk.get("ci95_wilson"):
                    lo, hi = blk["ci95_wilson"]
                    return f"{blk['rate']*100:.1f}% ({lo*100:.1f}–{hi*100:.1f}%)"
                return f"{blk['rate']*100:.1f}%"

            pk = (a.get("pass_at_k") or {}).get("norm_legal") or {}
            pk_parts = [f"{pk[k]['mean']*100:.1f}%" if k in pk else "—" for k in ("pass@1", "pass@8", "pass@16")]
            b = ((a.get("battles") or {}).get("sample0_legal")) or {}
            if b.get("mean_wr") is not None:
                if b.get("ci95_bootstrap"):
                    blo, bhi = b["ci95_bootstrap"]
                    wr_str = f"{b['mean_wr']*100:.1f}% ({blo*100:.1f}–{bhi*100:.1f}%, n={b['n_battled']})"
                else:
                    wr_str = f"{b['mean_wr']*100:.1f}% (n={b['n_battled']})"
            else:
                wr_str = "—"
            nov_sp = a.get("sample0_novel_species_norm_legal")
            nov_sp_str = f"{nov_sp['rate']*100:.1f}%" if nov_sp else "—"
            lines.append(
                f"| {run_label} | {aname} | "
                f"{_fmt_rate(a['sample0_strict_legal'])} | "
                f"{_fmt_rate(a['sample0_norm_legal'])} | "
                f"{a['sample0_novel_norm_legal']['rate']*100:.1f}% | "
                f"{nov_sp_str} | "
                f"{a['sample0_copied_exemplar_block']['rate']*100:.1f}% | "
                f"{' / '.join(pk_parts)} | {wr_str} |"
            )

    if summary.get("pairwise_comparisons"):
        lines += [
            "",
            "## Paired significance tests (Run B minus Run A; exact McNemar and permutation)",
            "",
            "| Arm | Run A vs. Run B | n | Δ syntax-normalized legal (McNemar p) | Δ novel species legal (McNemar p) | Δ win rate with 0 for illegal (permutation p) |",
            "| --- | --- | ---: | --- | --- | --- |",
        ]
        for c in summary["pairwise_comparisons"]:
            mn = c["mcnemar_norm_legal"]
            msp = c.get("mcnemar_novel_species_norm_legal")
            msp_str = f"{msp['diff_b_minus_a']*100:+.1f} pp (p={msp['p_value']:.4g})" if msp else "—"
            pw = c.get("perm_win_rate_zero_for_illegal")
            pw_str = f"{pw['diff_b_minus_a']*100:+.1f} pp (p={pw['p_value']:.4g})" if pw else "—"
            ra_name = c.get("run_a_reader_name") or MODEL_READER_NAMES.get(c["run_a"], c["run_a"])
            rb_name = c.get("run_b_reader_name") or MODEL_READER_NAMES.get(c["run_b"], c["run_b"])
            lines.append(
                f"| {c['arm_reader_name']} | {ra_name} vs. {rb_name} | {c['n_paired']} | "
                f"{mn['diff_b_minus_a']*100:+.1f} pp (p={mn['p_value']:.4g}) | "
                f"{msp_str} | {pw_str} |"
            )
    return "\n".join(lines) + "\n"
