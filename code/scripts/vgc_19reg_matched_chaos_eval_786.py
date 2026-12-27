"""Re-score 369 Showdown-validated matched legal teams across 19 VGC regulations (#786).

Fixes the two methodological confounds from #706:
1. Every prompt uses a 100% Showdown-validated team from the regulation named in its header.
2. Formats are indexed by distinct VGC regulation (19 formats, 2014 to 2026) rather than calendar year.

Sixth-slot probabilities are scored through `code/src/vllm_inference.py` (`VllmEngine.option_logprobs`)
on Modal or Google Colab, then compared against each regulation's exact Smogon Chaos JSON at rating
cutoffs 0 (casual) and 1760 (top ladder) using tie-aware Spearman rho (primary population: all
candidate species; positive-usage and shared-species subsets reported alongside), plus Infini-gram
pretraining alignment, mode-collapse diversity (exp(H), Berger-Parker d), and within-family scaling.

    python code/scripts/vgc_19reg_matched_chaos_eval_786.py chaos   --teams matched_vgc_regulations_legal_teams.json --out run/smogon_chaos_0_vs_1760_19regs.json
    python code/scripts/vgc_19reg_matched_chaos_eval_786.py build   --teams matched_vgc_regulations_legal_teams.json --chaos run/smogon_chaos_0_vs_1760_19regs.json --base-names prompts.json --out run/matched_19reg_369_legal_5slot_prompts.json
    python code/scripts/vgc_19reg_matched_chaos_eval_786.py score   --prompts run/matched_19reg_369_legal_5slot_prompts.json --model allenai/OLMo-2-0425-1B --separator --out run/olmo2_1b_matched_19reg_369_6thslot_logprobs.npz
    python code/scripts/vgc_19reg_matched_chaos_eval_786.py report  --prompts run/matched_19reg_369_legal_5slot_prompts.json --chaos run/smogon_chaos_0_vs_1760_19regs.json --scores run/*.npz --out run/report_7models_19reg_matched_chaos_0_vs_1760_786.json
    python code/scripts/vgc_19reg_matched_chaos_eval_786.py metrics --prompts run/matched_19reg_369_legal_5slot_prompts.json --chaos run/smogon_chaos_0_vs_1760_19regs.json --counts-db counts.sqlite --scores run/*.npz --out run/metrics_7models_19reg_alignment_diversity_scaling_786.json
    python code/scripts/vgc_19reg_matched_chaos_eval_786.py chart   --report run/report_7models_19reg_matched_chaos_0_vs_1760_786.json --out run/chart_7models_19reg_matched_chaos_0_vs_1760_786.html
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
import unicodedata
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ENDS = (" @", " (")
SCORER_VERSION = "v2"
CUTOFFS = ("0", "1760")
HYPHENATED_BASE_SPECIES = frozenset({
    "Chi-Yu",
    "Chien-Pao",
    "Hakamo-o",
    "Ho-Oh",
    "Jangmo-o",
    "Kommo-o",
    "Nidoran-F",
    "Nidoran-M",
    "Porygon-Z",
    "Ting-Lu",
    "Wo-Chien",
})
WITHIN_YEAR_GROUPS: dict[str, list[str]] = {
    "2023": ["vgc2023_regb", "vgc2023_regc", "vgc2023_regd"],
    "2024": ["vgc2024_regf", "vgc2024_regg", "vgc2024_regh"],
    "2025": ["vgc2025_regi", "vgc2025_regj"],
    "2026": ["vgc2026_regma", "vgc2026_regmb"],
}
MEGA_PRIMAL_RE = re.compile(r"-Mega(-[XY])?$|-Primal$")

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "allenai/OLMo-2-0425-1B": "OLMo 2 1B",
    "allenai/OLMo-2-1124-7B": "OLMo 2 7B",
    "allenai/OLMo-2-1124-13B": "OLMo 2 13B",
    "allenai/OLMo-2-0325-32B": "OLMo 2 32B",
    "allenai/Olmo-3-1025-7B": "OLMo 3 7B",
    "allenai/Olmo-3-1125-32B": "OLMo 3 32B",
    "Qwen/Qwen3.5-9B-Base": "Qwen3.5 9B Base",
}

SCALING_FAMILIES: dict[str, list[str]] = {
    "OLMo 2": [
        "allenai/OLMo-2-0425-1B",
        "allenai/OLMo-2-1124-7B",
        "allenai/OLMo-2-1124-13B",
        "allenai/OLMo-2-0325-32B",
    ],
    "OLMo 3": [
        "allenai/Olmo-3-1025-7B",
        "allenai/Olmo-3-1125-32B",
    ],
}

REG_SHORT_LABELS: dict[str, str] = {
    "vgc2014": "2014",
    "vgc2015": "2015",
    "vgc2016": "2016",
    "vgc2017": "2017",
    "vgc2018": "2018",
    "vgc2019": "2019",
    "vgc2020_s5": "2020 S5",
    "vgc2021_s9": "2021 S9",
    "vgc2022_s12": "2022 S12",
    "vgc2023_regb": "2023 B",
    "vgc2023_regc": "2023 C",
    "vgc2023_regd": "2023 D",
    "vgc2024_regf": "2024 F",
    "vgc2024_regg": "2024 G",
    "vgc2024_regh": "2024 H",
    "vgc2025_regi": "2025 I",
    "vgc2025_regj": "2025 J",
    "vgc2026_regma": "2026 M-A",
    "vgc2026_regmb": "2026 M-B",
}


def normalize_species_text(name: str) -> str:
    """Normalize Unicode (NFC) and curly apostrophes so spellings like Farfetch'd never split."""
    return unicodedata.normalize("NFC", name).replace("\u2019", "'").replace("\u2018", "'").strip()


def strip_mega_primal(name: str) -> str:
    """Drop -Mega / -Mega-X / -Mega-Y / -Primal suffixes."""
    return MEGA_PRIMAL_RE.sub("", normalize_species_text(name))


def canonical_base_species(name: str, known_base: dict[str, str] | None = None) -> str:
    """Map a Showdown or Smogon forme name to its canonical base species."""
    norm_known = {normalize_species_text(k): normalize_species_text(v) for k, v in (known_base or {}).items()}
    norm = normalize_species_text(name)
    plain = strip_mega_primal(norm)

    for hb in HYPHENATED_BASE_SPECIES:
        if plain == hb or plain.startswith(f"{hb}-"):
            return hb
    if plain in norm_known:
        mapped = norm_known[plain]
        for hb in HYPHENATED_BASE_SPECIES:
            if mapped == hb or mapped.startswith(f"{hb}-"):
                return hb
        return mapped
    if norm in norm_known:
        return norm_known[norm]
    if "-" in plain:
        prefix = plain.split("-", 1)[0]
        if prefix in norm_known:
            return norm_known[prefix]
        return prefix
    return plain


def _json_clean(obj: Any) -> Any:
    """Recursively replace non-finite floats with None so json.dumps(allow_nan=False) always succeeds."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, tuple):
        return [_json_clean(v) for v in obj]
    return obj


def _write_json(path: Path, data: Any, indent: int | None = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_clean(data), indent=indent, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def _finite_mean(values: list[float]) -> float | None:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.mean(finite)) if finite else None


def extract_chaos_usage(data: dict[str, Any]) -> dict[str, float]:
    """Extract per-species rating-weighted usage from a Smogon Chaos JSON `data` dict.

    Modern Chaos JSONs (2016+) include a direct `usage` field per species. Pre-2016 Chaos JSONs
    (2014-2015) omit `usage` and store rating-weighted counts in `Abilities`; summing each species's
    ability weights and normalizing to sum to 6.0 (6-Pokemon teams) reproduces `usage` (r = 0.99999).
    """
    usage = {
        species: float(entry["usage"])
        for species, entry in data.items()
        if isinstance(entry, dict) and "usage" in entry and float(entry.get("usage", 0.0)) > 0.0
    }
    if usage:
        return usage
    weights: dict[str, float] = {}
    for species, entry in data.items():
        if not isinstance(entry, dict):
            continue
        abilities = entry.get("Abilities")
        if isinstance(abilities, dict):
            w = sum(float(v) for v in abilities.values())
            if w > 0.0:
                weights[species] = w
    total = sum(weights.values())
    if total <= 0.0:
        return {}
    scale = 6.0 / total
    return {species: w * scale for species, w in weights.items()}


def _fetch_one_chaos(slug: str, month: str, smogon_format: str, cutoff: str) -> tuple[str, str, dict[str, Any]]:
    url = f"https://www.smogon.com/stats/{month}/chaos/{smogon_format}-{cutoff}.json"
    req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    info = payload.get("info", {})
    data = payload.get("data", {})
    usage = extract_chaos_usage(data)
    return slug, cutoff, {
        "url": url,
        "battles": int(info.get("number of battles", 0)),
        "cutoff": float(info.get("cutoff", float(cutoff))),
        "metagame": info.get("metagame", smogon_format),
        "usage": usage,
    }


def chaos(args: argparse.Namespace) -> None:
    """Download and cache Smogon Chaos JSON usage tables (0 and 1760) for every regulation."""
    teams_data = json.loads(Path(args.teams).expanduser().read_text(encoding="utf-8"))
    regs: dict[str, Any] = teams_data["regulations"]
    tasks = [
        (slug, reg["smogon_month"], reg["smogon_format"], cutoff)
        for slug, reg in regs.items()
        for cutoff in CUTOFFS
    ]
    fetched: dict[str, dict[str, Any]] = {
        slug: {
            "year": reg["year"],
            "format": reg["format"],
            "title": reg["title"],
            "smogon_month": reg["smogon_month"],
            "smogon_format": reg["smogon_format"],
            "cutoffs": {},
        }
        for slug, reg in regs.items()
    }
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_fetch_one_chaos, *t) for t in tasks]
        for fut in futures:
            slug, cutoff, entry = fut.result()
            fetched[slug]["cutoffs"][cutoff] = entry
            top3 = sorted(entry["usage"].items(), key=lambda kv: kv[1], reverse=True)[:3]
            top_str = ", ".join(f"{k} {v * 100:.1f}%" for k, v in top3)
            print(f"{slug:16} cutoff={cutoff:4} battles={entry['battles']:8d} n_species={len(entry['usage']):3d} | {top_str}", flush=True)
    out_path = Path(args.out).expanduser()
    _write_json(out_path, {"regulations": fetched}, indent=1)
    print(f"Wrote {out_path} ({len(fetched)} regulations x {len(CUTOFFS)} cutoffs)", flush=True)


def split_team_blocks(paste: str) -> list[str]:
    """Split a 6-Pokemon Showdown paste into its 6 trimmed Pokemon blocks."""
    blocks = [b.strip() for b in paste.strip().split("\n\n") if b.strip()]
    if len(blocks) != 6:
        raise ValueError(f"expected 6 Pokemon blocks in paste, got {len(blocks)}")
    return blocks


def format_five_pokemon_prompt(title: str, paste: str) -> str:
    """Build the 5-Pokemon completion prompt holding out slot 6 under the regulation header."""
    blocks = split_team_blocks(paste)
    header = f"### {title} Team (6 Pokémon)\n"
    return header + "\n\n".join(blocks[:5]) + "\n\n"


def build_candidate_names(
    teams_data: dict[str, Any],
    chaos_data: dict[str, Any],
    base_names: list[list[str]] | None = None,
) -> list[list[str]]:
    """Build sorted [showdown_name, base_species] pairs covering #706, all teams, and all Chaos tables."""
    names: dict[str, str] = {}
    if base_names:
        for name, base in base_names:
            norm_name = normalize_species_text(name)
            names[norm_name] = canonical_base_species(norm_name, {norm_name: normalize_species_text(base)})
    known_base = dict(names)

    for reg in teams_data["regulations"].values():
        for team in reg["teams"]:
            for sp in team["species"]:
                plain = strip_mega_primal(sp)
                names.setdefault(plain, canonical_base_species(plain, known_base))
                known_base.setdefault(plain, names[plain])

    for reg in chaos_data["regulations"].values():
        for cutoff_entry in reg["cutoffs"].values():
            for sp in cutoff_entry["usage"]:
                plain = strip_mega_primal(sp)
                if plain:
                    names.setdefault(plain, canonical_base_species(plain, known_base))
                    known_base.setdefault(plain, names[plain])

    return [[n, b] for n, b in sorted(names.items())]


def build(args: argparse.Namespace) -> None:
    """Build the 369 regulation-matched 5-Pokemon completion prompts and candidate name table."""
    teams_data = json.loads(Path(args.teams).expanduser().read_text(encoding="utf-8"))
    chaos_data = json.loads(Path(args.chaos).expanduser().read_text(encoding="utf-8"))
    base_names = None
    if args.base_names:
        base_payload = json.loads(Path(args.base_names).expanduser().read_text(encoding="utf-8"))
        base_names = base_payload["names"]

    names = build_candidate_names(teams_data, chaos_data, base_names=base_names)
    rows: list[dict[str, Any]] = []
    regulations_meta: list[dict[str, Any]] = []
    for slug, reg in teams_data["regulations"].items():
        regulations_meta.append({
            "slug": slug,
            "year": reg["year"],
            "format": reg["format"],
            "title": reg["title"],
            "smogon_month": reg["smogon_month"],
            "smogon_format": reg["smogon_format"],
            "n_teams": len(reg["teams"]),
        })
        for idx, team in enumerate(reg["teams"]):
            if len(team["species"]) != 6:
                raise SystemExit(f"{slug} team {idx} has {len(team['species'])} species, expected 6")
            rows.append({
                "regulation": slug,
                "year": reg["year"],
                "format": reg["format"],
                "title": reg["title"],
                "team_index": idx,
                "source_id": team["source_id"],
                "species": list(team["species"][:5]),
                "held_out": team["species"][5],
                "prompt": format_five_pokemon_prompt(reg["title"], team["paste"]),
            })

    out_payload = {
        "issue": 786,
        "regulations": regulations_meta,
        "names": names,
        "rows": rows,
    }
    out_path = Path(args.out).expanduser()
    _write_json(out_path, out_payload, indent=None)
    unique_bases = len({b for _, b in names})
    print(
        f"Built {len(rows)} prompts across {len(regulations_meta)} regulations; "
        f"{len(names)} candidate names covering {unique_bases} canonical species -> {out_path}",
        flush=True,
    )


def _prompts_key(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps([payload["names"], [r["prompt"] for r in payload["rows"]]]).encode("utf-8")
    ).hexdigest()


def _score_checkpoint_key(
    model: str,
    separator: bool,
    limit: int,
    quantization: str,
    prompts: list[str],
    names: list[str],
) -> str:
    return hashlib.sha256(
        json.dumps([SCORER_VERSION, model, separator, limit, quantization, list(ENDS), prompts, names]).encode("utf-8")
    ).hexdigest()


def _load_checkpoint(out: Path, key: str, n_rows: int, n_names: int) -> list[list[float]]:
    if not out.exists():
        return []
    with np.load(out) as old:
        if "key" not in old or str(old["key"]) != key:
            raise SystemExit(f"{out} holds scores for a different prompt/model configuration")
        if "scores" not in old:
            return []
        arr = np.asarray(old["scores"], dtype=float)
    if arr.ndim != 2 or arr.shape[1] != n_names or arr.shape[0] > n_rows or not np.all(np.isfinite(arr)):
        raise SystemExit(
            f"invalid checkpoint array in {out}: shape={arr.shape}, expected (<= {n_rows}, {n_names}) finite"
        )
    return arr.tolist()


def _save_checkpoint(
    out: Path,
    done: list[list[float]],
    model: str,
    key: str,
    prompts_key: str,
    separator: bool,
    limit: int,
    quantization: str,
) -> None:
    tmp = out.with_name(f"{out.stem}.tmp{out.suffix}")
    np.savez_compressed(
        tmp,
        scores=np.array(done, dtype=np.float32),
        model=model,
        key=key,
        prompts_key=prompts_key,
        separator=separator,
        limit=limit,
        quantization=quantization,
        ends=np.array(ENDS),
        scorer_version=SCORER_VERSION,
    )
    os.replace(tmp, out)


def score(args: argparse.Namespace) -> None:
    """Score all prompts via VllmEngine.option_logprobs with validated atomic checkpointing."""
    if args.batch < 1:
        raise SystemExit(f"--batch must be >= 1, got {args.batch}")
    if args.limit is not None and args.limit < 1:
        raise SystemExit(f"--limit must be >= 1, got {args.limit}")

    payload = json.loads(Path(args.prompts).expanduser().read_text(encoding="utf-8"))
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = payload["rows"][: args.limit] if args.limit else payload["rows"]
    if not rows:
        raise SystemExit("no prompts to score")
    names = [n for n, _ in payload["names"]]
    pkey = _prompts_key(payload)
    key = _score_checkpoint_key(
        args.model,
        bool(args.separator),
        args.limit or 0,
        args.quantization,
        [r["prompt"] for r in rows],
        names,
    )
    done = _load_checkpoint(out, key, len(rows), len(names))
    if len(done) == len(rows) and not args.smoke:
        print(f"Checkpoint already complete ({len(done)}/{len(rows)}) at {out}; skipping GPU load.", flush=True)
        return

    from vllm_inference import EngineSettings, VllmEngine, model_properties

    settings = EngineSettings(
        model=args.model,
        max_model_len=2048,
        gpu_memory_utilization=args.gpu_fraction,
        max_num_batched_tokens=args.batch_tokens,
        max_num_seqs=args.max_running,
        quantization=args.quantization,
        text_only=model_properties(args.model)["is_multimodal"],
    )
    with VllmEngine(settings, save_to=out.with_suffix(".jsonl")) as engine:
        tok = engine.tokenizer
        start = engine.encode("<|endoftext|>") if args.separator else []
        ends_raw = [engine.encode(e) for e in ENDS]
        if any(len(e) != 1 for e in ends_raw):
            raise SystemExit(f"the endings are not single tokens: {ends_raw}")
        ends = [e[0] for e in ends_raw]
        print(
            "start",
            start,
            "ends",
            ends,
            [tok.decode([e]) for e in ends],
            "Dragonite",
            [tok.decode([t]) for t in engine.encode("Dragonite")],
            flush=True,
        )
        if args.smoke:
            from vllm_inference import Sampling

            picks = [rows[0], rows[len(rows) // 2], rows[-1]]
            generations = engine.generate(
                [[*start, *engine.encode(r["prompt"])] for r in picks],
                Sampling(n_samples=1, max_new_tokens=96, temperature=0.8, top_p=0.95),
                thinking=False,
            )
            for r, gen in zip(picks, generations, strict=True):
                print(f"[SMOKE {r['regulation']}] {gen[0]}", flush=True)

        options = [engine.encode(n) for n in names]
        t0 = time.time()
        while len(done) < len(rows):
            part = rows[len(done) : len(done) + args.batch]
            if args.clear_cache and not engine._llm.reset_prefix_cache():
                raise SystemExit("the stored prompts were not cleared")
            batch_scores = engine.option_logprobs(
                [[*start, *engine.encode(r["prompt"])] for r in part],
                options,
                ends,
            )
            done.extend(batch_scores)
            _save_checkpoint(out, done, args.model, key, pkey, bool(args.separator), args.limit or 0, args.quantization)
            print(
                f"{args.model} {len(done)}/{len(rows)} ({time.time() - t0:.1f}s) {engine.prefix_cache()}",
                flush=True,
            )


def avg_rank(values: np.ndarray) -> np.ndarray:
    """Tie-aware average ranks for Spearman rho."""
    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    sorted_arr = arr[order]
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and sorted_arr[j] == sorted_arr[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Compute tie-aware Spearman rank correlation between 1D arrays x and y."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if len(x_arr) < 2 or np.all(x_arr == x_arr[0]) or np.all(y_arr == y_arr[0]):
        return float("nan")
    return float(np.corrcoef(avg_rank(x_arr), avg_rank(y_arr))[0, 1])


def partial_spearman_rho(x: np.ndarray, y: np.ndarray, controls: list[np.ndarray]) -> float:
    """Partial Spearman rank correlation between x and y controlling for rank-transformed covariates."""
    rx = avg_rank(np.asarray(x, dtype=float))
    ry = avg_rank(np.asarray(y, dtype=float))
    cols = [np.ones(len(rx), dtype=float)] + [avg_rank(np.asarray(c, dtype=float)) for c in controls]
    if len(rx) <= len(cols) + 1:
        return float("nan")
    X = np.column_stack(cols)
    bx, _, _, _ = np.linalg.lstsq(X, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(X, ry, rcond=None)
    res_x = rx - X @ bx
    res_y = ry - X @ by
    tol_x = 1e-10 * max(1.0, float(np.std(rx)))
    tol_y = 1e-10 * max(1.0, float(np.std(ry)))
    if float(np.std(res_x)) <= tol_x or float(np.std(res_y)) <= tol_y:
        return float("nan")
    return float(np.corrcoef(res_x, res_y)[0, 1])


def _load_validated_scores(score_path: Path, expected_pkey: str) -> tuple[np.ndarray, str, bool]:
    """Load an .npz score file and verify its prompts_key provenance fingerprint."""
    with np.load(score_path) as z:
        if "prompts_key" not in z:
            raise SystemExit(f"{score_path} is missing required prompts_key provenance fingerprint")
        if str(z["prompts_key"]) != expected_pkey:
            raise SystemExit(f"{score_path} prompts_key does not match the prompts file")
        scores = np.asarray(z["scores"], dtype=float)
        model_id = str(z["model"])
        sep = bool(z["separator"]) if "separator" in z else False
    return scores, model_id, sep


def _canonical_species_table(payload: dict[str, Any]) -> tuple[list[str], dict[str, int], dict[str, str], np.ndarray]:
    """Re-canonicalize candidate names cleanly at aggregation time (fixing Kommo-o-Totem, apostrophes, NFD)."""
    raw_pairs: list[list[str]] = payload["names"]
    raw_base_map = {normalize_species_text(n): normalize_species_text(b) for n, b in raw_pairs}
    canon_bases = [canonical_base_species(n, raw_base_map) for n, _ in raw_pairs]
    mons = sorted(set(canon_bases))
    at = {m: i for i, m in enumerate(mons)}
    base_map = {normalize_species_text(n): b for (n, _), b in zip(raw_pairs, canon_bases, strict=True)}
    G = np.zeros((len(raw_pairs), len(mons)), dtype=float)
    G[np.arange(len(raw_pairs)), [at[b] for b in canon_bases]] = 1.0
    return mons, at, base_map, G


def aggregate_species_distributions(
    payload: dict[str, Any],
    raw_logp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, str]]:
    """Aggregate candidate-name logprobs into per-prompt canonical-species distributions.

    Normalizes in shifted log-space AFTER masking out the 5 shown species so severe underflow
    cannot produce all-NaN rows.
    """
    mons, at, base_map, G = _canonical_species_table(payload)
    n_rows = len(payload["rows"])
    n_names = len(payload["names"])
    arr = np.asarray(raw_logp, dtype=float)
    if arr.shape != (n_rows, n_names) or not np.all(np.isfinite(arr)):
        raise SystemExit(f"invalid score array shape {arr.shape}, expected {(n_rows, n_names)}")

    col_to_mon = np.argmax(G, axis=1)
    log_probs = np.full((n_rows, len(mons)), np.nan, dtype=float)
    probs = np.full((n_rows, len(mons)), np.nan, dtype=float)
    raw_mass = np.zeros(n_rows, dtype=float)

    for i, (row, lp_row) in enumerate(zip(payload["rows"], arr, strict=True)):
        shown_set = {at[canonical_base_species(s, base_map)] for s in row["species"]}
        keep_cols = np.array([int(col_to_mon[c]) not in shown_set for c in range(n_names)], dtype=bool)
        if not np.any(keep_cols):
            continue
        # Raw unshifted probability mass on unshown candidates
        raw_mass[i] = float(np.sum(np.exp(lp_row[keep_cols])))
        # Log-space shift strictly over unshown candidates prevents underflow to 0/0
        max_lp = float(np.max(lp_row[keep_cols]))
        shifted_weights = np.zeros(n_names, dtype=float)
        shifted_weights[keep_cols] = np.exp(lp_row[keep_cols] - max_lp)
        species_w = shifted_weights @ G
        for s_idx in shown_set:
            species_w[s_idx] = np.nan
        total_w = float(np.nansum(species_w))
        p_norm = species_w / total_w
        probs[i] = p_norm
        with np.errstate(divide="ignore"):
            log_probs[i] = np.log(p_norm)
    return log_probs, probs, raw_mass, mons, base_map


def build_chaos_usage_vectors(
    chaos_data: dict[str, Any],
    mons: list[str],
    base_map: dict[str, str],
) -> dict[str, dict[str, np.ndarray]]:
    """Project each regulation's 0 and 1760 Smogon Chaos usage onto the canonical species list."""
    at = {m: i for i, m in enumerate(mons)}
    out: dict[str, dict[str, np.ndarray]] = {}
    for slug, reg in chaos_data["regulations"].items():
        out[slug] = {}
        for cutoff in CUTOFFS:
            vec = np.zeros(len(mons), dtype=float)
            for sp, u in reg["cutoffs"][cutoff]["usage"].items():
                base = canonical_base_species(sp, base_map)
                idx = at.get(base)
                if idx is not None:
                    vec[idx] += float(u)
            out[slug][cutoff] = vec
    return out


def _safe_nanmean_cols(mat: np.ndarray) -> np.ndarray:
    """Column-wise nanmean without emitting RuntimeWarning on all-NaN columns."""
    out = np.full(mat.shape[1], np.nan, dtype=float)
    if mat.shape[0] == 0:
        return out
    finite_counts = np.sum(np.isfinite(mat), axis=0)
    valid = finite_counts > 0
    if np.any(valid):
        out[valid] = np.nansum(mat[:, valid], axis=0) / finite_counts[valid]
    return out


def _compute_held_out_stats(
    rows: list[dict[str, Any]],
    idxs: list[int],
    log_probs: np.ndarray,
    at: dict[str, int],
    base_map: dict[str, str],
) -> tuple[int, int, list[int], list[float]]:
    """Evaluate held-out 6th-slot top-1, top-5, rank, and log-prob, rejecting non-finite targets."""
    top1 = 0
    top5 = 0
    ranks: list[int] = []
    logps: list[float] = []
    for idx in idxs:
        gt_base = canonical_base_species(rows[idx]["held_out"], base_map)
        gt_col = at[gt_base]
        row_lp = log_probs[idx]
        gt_val = float(row_lp[gt_col])
        if not math.isfinite(gt_val):
            continue
        finite_mask = np.isfinite(row_lp)
        rank = 1 + int(np.sum(row_lp[finite_mask] > gt_val))
        ranks.append(rank)
        logps.append(gt_val)
        if rank == 1:
            top1 += 1
        if rank <= 5:
            top5 += 1
    return top1, top5, ranks, logps


def disagreement_pair_accuracy(
    model_logp: np.ndarray,
    u0: np.ndarray,
    u1760: np.ndarray,
    min_usage: float = 0.0,
) -> tuple[float, int]:
    """Fraction of discordant (0 vs. 1760) species pairs where the model agrees with 1760.

    A pair (A, B) is discordant when top ladder ranks A > B while casual ladder ranks B > A.
    Returns (accuracy_in_0_1, n_discordant_pairs); <0.5 sides with casual 0, >0.5 sides with 1760.
    """
    mask = np.isfinite(model_logp) & (u0 > 0.0) & (u1760 > 0.0)
    if min_usage > 0.0:
        mask = mask & ((u0 >= min_usage) | (u1760 >= min_usage))
    if int(mask.sum()) < 2:
        return float("nan"), 0
    mv = model_logp[mask]
    a0 = u0[mask]
    a1 = u1760[mask]
    disc = (a1[:, None] > a1[None, :]) & (a0[:, None] < a0[None, :])
    n_pairs = int(disc.sum())
    if n_pairs == 0:
        return float("nan"), 0
    dm = mv[:, None] - mv[None, :]
    return float(np.mean(dm[disc] > 0.0)), n_pairs


def _compute_regulation_correlations(mean_lp: np.ndarray, u0: np.ndarray, u1760: np.ndarray) -> dict[str, Any]:
    """Compute Spearman rho across all candidates (primary), positive usage (>0), shared species,
    partial Spearman rho(0|1760) vs rho(1760|0), and disagreement-pair accuracy.

    Gap sign is standardized as `0 - 1760` (positive = closer to casual ladder than top ladder).
    """
    fin = np.isfinite(mean_lp)
    m0 = fin & (u0 > 0.0)
    m1760 = fin & (u1760 > 0.0)
    msh = m0 & m1760

    all_0 = spearman_rho(mean_lp[fin], u0[fin])
    all_1760 = spearman_rho(mean_lp[fin], u1760[fin])
    pos_0 = spearman_rho(mean_lp[m0], u0[m0])
    pos_1760 = spearman_rho(mean_lp[m1760], u1760[m1760])
    sh_0 = spearman_rho(mean_lp[msh], u0[msh])
    sh_1760 = spearman_rho(mean_lp[msh], u1760[msh])
    partial_0_given_1760 = partial_spearman_rho(mean_lp[msh], u0[msh], [u1760[msh]])
    partial_1760_given_0 = partial_spearman_rho(mean_lp[msh], u1760[msh], [u0[msh]])
    disc_1pct, n_disc_1pct = disagreement_pair_accuracy(mean_lp, u0, u1760, min_usage=0.01)
    disc_all, n_disc_all = disagreement_pair_accuracy(mean_lp, u0, u1760, min_usage=0.0)

    return {
        "n_candidates": int(fin.sum()),
        "n_species_0": int(m0.sum()),
        "n_species_1760": int(m1760.sum()),
        "n_species_shared": int(msh.sum()),
        "spearman_0": all_0,
        "spearman_1760": all_1760,
        "gap_spearman_0_minus_1760": all_0 - all_1760,
        "positive_spearman_0": pos_0,
        "positive_spearman_1760": pos_1760,
        "positive_gap_0_minus_1760": pos_0 - pos_1760,
        "shared_spearman_0": sh_0,
        "shared_spearman_1760": sh_1760,
        "shared_gap_0_minus_1760": sh_0 - sh_1760,
        "partial_spearman_0_given_1760": partial_0_given_1760,
        "partial_spearman_1760_given_0": partial_1760_given_0,
        "disagreement_pair_acc_1760_ge_1pct": disc_1pct,
        "n_disagreement_pairs_ge_1pct": n_disc_1pct,
        "disagreement_pair_acc_1760_all_shared": disc_all,
        "n_disagreement_pairs_all_shared": n_disc_all,
    }


def _compute_within_year_flips(
    reg_mean_logp: dict[str, np.ndarray],
    chaos_vecs: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    """Compute within-year cross-regulation Spearman 1760 matrices (all candidates)."""
    out: dict[str, Any] = {}
    for yr, slugs in WITHIN_YEAR_GROUPS.items():
        if not all(s in reg_mean_logp for s in slugs):
            continue
        mat = np.zeros((len(slugs), len(slugs)), dtype=float)
        for i_s, prompt_slug in enumerate(slugs):
            mlp = reg_mean_logp[prompt_slug]
            fin = np.isfinite(mlp)
            for j_s, target_slug in enumerate(slugs):
                u_t = chaos_vecs[target_slug]["1760"]
                mat[i_s, j_s] = spearman_rho(mlp[fin], u_t[fin])
        diag_mask = np.eye(len(slugs), dtype=bool)
        out[yr] = {
            "slugs": slugs,
            "spearman_1760_matrix": mat.tolist(),
            "spearman_diagonal_advantage": float(np.nanmean(mat[diag_mask]) - np.nanmean(mat[~diag_mask])),
        }
    return out


def _evaluate_one_model_report(
    payload: dict[str, Any],
    chaos_data: dict[str, Any],
    reg_slugs: list[str],
    reg_indices: dict[str, list[int]],
    scores: np.ndarray,
    model_id: str,
    separator: bool,
) -> dict[str, Any]:
    """Evaluate one model across all regulations for `report`."""
    rows = payload["rows"]
    log_probs, probs, raw_mass, mons, base_map = aggregate_species_distributions(payload, scores)
    at = {m: i for i, m in enumerate(mons)}
    chaos_vecs = build_chaos_usage_vectors(chaos_data, mons, base_map)

    reg_mean_logp: dict[str, np.ndarray] = {}
    by_regulation: dict[str, dict[str, Any]] = {}
    total_top1 = 0
    total_top5 = 0
    all_ranks: list[int] = []
    all_logps: list[float] = []

    for slug in reg_slugs:
        idxs = reg_indices[slug]
        if not idxs:
            continue
        mean_lp = _safe_nanmean_cols(log_probs[idxs])
        reg_mean_logp[slug] = mean_lp
        r_top1, r_top5, r_ranks, r_logps = _compute_held_out_stats(rows, idxs, log_probs, at, base_map)
        total_top1 += r_top1
        total_top5 += r_top5
        all_ranks.extend(r_ranks)
        all_logps.extend(r_logps)

        u0 = chaos_vecs[slug]["0"]
        u1760 = chaos_vecs[slug]["1760"]
        corrs = _compute_regulation_correlations(mean_lp, u0, u1760)
        in_reg_mass = float(np.mean([np.nansum(probs[idx][u0 > 0.0]) for idx in idxs]))
        top5_pred = [
            (mons[int(k)], float(np.exp(mean_lp[int(k)])))
            for k in np.argsort(np.where(np.isfinite(mean_lp), mean_lp, -np.inf))[::-1][:5]
        ]
        by_regulation[slug] = {
            "n_teams": len(idxs),
            **corrs,
            "in_regulation_prob_mass": in_reg_mass,
            "mean_raw_name_mass": float(np.mean(raw_mass[idxs])),
            "held_out_top1": r_top1 / len(r_ranks) if r_ranks else None,
            "held_out_top5": r_top5 / len(r_ranks) if r_ranks else None,
            "held_out_median_rank": float(np.median(r_ranks)) if r_ranks else None,
            "top5_predicted": top5_pred,
        }

    active_slugs = list(by_regulation.keys())
    all_0 = [by_regulation[s]["spearman_0"] for s in active_slugs]
    all_1760 = [by_regulation[s]["spearman_1760"] for s in active_slugs]
    pos_0 = [by_regulation[s]["positive_spearman_0"] for s in active_slugs]
    pos_1760 = [by_regulation[s]["positive_spearman_1760"] for s in active_slugs]
    sh_0 = [by_regulation[s]["shared_spearman_0"] for s in active_slugs]
    sh_1760 = [by_regulation[s]["shared_spearman_1760"] for s in active_slugs]

    n_valid = len(active_slugs)
    summary = {
        "model": model_id,
        "label": MODEL_DISPLAY_NAMES.get(model_id, model_id),
        "separator": separator,
        "n_regulations": n_valid,
        "mean_spearman_0": _finite_mean(all_0),
        "mean_spearman_1760": _finite_mean(all_1760),
        "mean_gap_spearman_0_minus_1760": _finite_mean([a - b for a, b in zip(all_0, all_1760, strict=True)]),
        "n_regs_spearman_0_gt_1760": sum(math.isfinite(a) and math.isfinite(b) and a > b for a, b in zip(all_0, all_1760, strict=True)),
        "positive_mean_spearman_0": _finite_mean(pos_0),
        "positive_mean_spearman_1760": _finite_mean(pos_1760),
        "positive_mean_gap_0_minus_1760": _finite_mean([a - b for a, b in zip(pos_0, pos_1760, strict=True)]),
        "positive_n_regs_0_gt_1760": sum(math.isfinite(a) and math.isfinite(b) and a > b for a, b in zip(pos_0, pos_1760, strict=True)),
        "shared_mean_spearman_0": _finite_mean(sh_0),
        "shared_mean_spearman_1760": _finite_mean(sh_1760),
        "shared_mean_gap_0_minus_1760": _finite_mean([a - b for a, b in zip(sh_0, sh_1760, strict=True)]),
        "shared_n_regs_0_gt_1760": sum(math.isfinite(a) and math.isfinite(b) and a > b for a, b in zip(sh_0, sh_1760, strict=True)),
        "mean_partial_spearman_0_given_1760": _finite_mean([by_regulation[s]["partial_spearman_0_given_1760"] for s in active_slugs]),
        "mean_partial_spearman_1760_given_0": _finite_mean([by_regulation[s]["partial_spearman_1760_given_0"] for s in active_slugs]),
        "mean_disagreement_pair_acc_1760_ge_1pct": _finite_mean([by_regulation[s]["disagreement_pair_acc_1760_ge_1pct"] for s in active_slugs]),
        "mean_disagreement_pair_acc_1760_all_shared": _finite_mean([by_regulation[s]["disagreement_pair_acc_1760_all_shared"] for s in active_slugs]),
        "mean_in_regulation_prob_mass": _finite_mean([by_regulation[s]["in_regulation_prob_mass"] for s in active_slugs]),
        "held_out_top1": total_top1 / len(all_ranks) if all_ranks else None,
        "held_out_top5": total_top5 / len(all_ranks) if all_ranks else None,
        "held_out_median_rank": float(np.median(all_ranks)) if all_ranks else None,
        "held_out_mean_logp": _finite_mean(all_logps),
    }
    return {
        "summary": summary,
        "by_regulation": by_regulation,
        "within_year_flips": _compute_within_year_flips(reg_mean_logp, chaos_vecs),
    }


def _unique_model_key(existing: dict[str, Any], score_path: Path) -> str:
    stem = score_path.stem
    if stem not in existing:
        return stem
    idx = 2
    while f"{stem}_{idx}" in existing:
        idx += 1
    return f"{stem}_{idx}"


def report(args: argparse.Namespace) -> None:
    """Compare all scored models against Smogon Chaos JSON (0 vs 1760) across VGC regulations."""
    payload = json.loads(Path(args.prompts).expanduser().read_text(encoding="utf-8"))
    chaos_data = json.loads(Path(args.chaos).expanduser().read_text(encoding="utf-8"))
    pkey = _prompts_key(payload)
    reg_slugs = [r["slug"] for r in payload["regulations"]]
    reg_indices: dict[str, list[int]] = {slug: [] for slug in reg_slugs}
    for i, row in enumerate(payload["rows"]):
        reg_indices[row["regulation"]].append(i)

    results: dict[str, Any] = {
        "issue": 786,
        "primary_population": "all_candidates",
        "gap_sign": "spearman_0_minus_spearman_1760",
        "n_prompts": len(payload["rows"]),
        "regulations": payload["regulations"],
        "models": {},
    }

    for score_path_str in args.scores:
        score_path = Path(score_path_str).expanduser()
        scores, model_id, separator = _load_validated_scores(score_path, pkey)
        entry = _evaluate_one_model_report(payload, chaos_data, reg_slugs, reg_indices, scores, model_id, separator)
        key = _unique_model_key(results["models"], score_path)
        results["models"][key] = entry
        s = entry["summary"]
        n_reg = s["n_regulations"]
        print(
            f"{s['label']:15} | all-cand rho: 0={s['mean_spearman_0']:.3f} 1760={s['mean_spearman_1760']:.3f} "
            f"(gap 0-1760={s['mean_gap_spearman_0_minus_1760']:+.3f}, {s['n_regs_spearman_0_gt_1760']}/{n_reg}) | "
            f"pos-only: 0={s['positive_mean_spearman_0']:.3f} 1760={s['positive_mean_spearman_1760']:.3f} "
            f"(gap={s['positive_mean_gap_0_minus_1760']:+.3f}) | "
            f"shared gap={s['shared_mean_gap_0_minus_1760']:+.3f} | "
            f"in-reg={s['mean_in_regulation_prob_mass']*100:.1f}% | top5={(s['held_out_top5'] or 0.0)*100:.1f}%",
            flush=True,
        )

    out_path = Path(args.out).expanduser()
    _write_json(out_path, results, indent=1)
    print(f"Wrote {out_path}", flush=True)


def chart(args: argparse.Namespace) -> None:
    """Build an interactive ECharts figure comparing all models across 19 VGC regulations (0 vs 1760)."""
    from echarts_chart import write_chart

    rep = json.loads(Path(args.report).expanduser().read_text(encoding="utf-8"))
    regs = rep["regulations"]
    slugs = [r["slug"] for r in regs]
    x_labels = [REG_SHORT_LABELS.get(s, s) for s in slugs]
    colors = ["#94a3b8", "#64748b", "#475569", "#2563eb", "#f59e0b", "#dc2626", "#10b981"]

    series: list[dict[str, Any]] = []
    n_models_mean_gt = 0
    for idx, (_stem, mdata) in enumerate(rep["models"].items()):
        s = mdata["summary"]
        label = s.get("label") or MODEL_DISPLAY_NAMES.get(s["model"], s["model"])
        color = colors[idx % len(colors)]
        if (s.get("mean_gap_spearman_0_minus_1760") or 0.0) > 0:
            n_models_mean_gt += 1
        vals_0 = [round(float(mdata["by_regulation"][sl]["spearman_0"]), 4) for sl in slugs]
        vals_1760 = [round(float(mdata["by_regulation"][sl]["spearman_1760"]), 4) for sl in slugs]
        series.append({
            "name": f"{label} (0)",
            "type": "line",
            "data": vals_0,
            "smooth": False,
            "symbolSize": 5,
            "lineStyle": {"width": 2.2, "color": color},
            "itemStyle": {"color": color},
            "emphasis": {"focus": "series"},
        })
        series.append({
            "name": f"{label} (1760)",
            "type": "line",
            "data": vals_1760,
            "smooth": False,
            "symbolSize": 4,
            "lineStyle": {"width": 1.6, "type": "dashed", "color": color},
            "itemStyle": {"color": color},
            "emphasis": {"focus": "series"},
        })

    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"type": "scroll", "top": 0},
        "grid": {"left": 56, "right": 24, "top": 52, "bottom": 76},
        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 20, "bottom": 8}],
        "xAxis": {"type": "category", "data": x_labels, "axisLabel": {"rotate": 35}},
        "yAxis": {"type": "value", "name": "Spearman ρ (all candidates)", "min": -0.1, "max": 0.85},
        "series": series,
    }
    n_total = len(rep["models"])
    note = (
        f"Primary population: all candidate species (zeros included). "
        f"On average across the {len(slugs)} regulations, {n_models_mean_gt}/{n_total} models align more closely "
        f"with casual ladder usage (0) than top ladder usage (1760)."
    )
    out_path = write_chart(
        option,
        Path(args.out).expanduser(),
        title="Sixth-slot alignment with Smogon Chaos JSON across 19 VGC regulations (0 vs. 1760)",
        subtitle="369 Showdown-validated regulation-matched legal teams; solid = rating 0 (casual), dashed = rating 1760 (top ladder)",
        note=note,
        height=460,
    )
    print(f"Wrote ECharts page -> {out_path}", flush=True)


def diversity_metrics(probs: np.ndarray, mons: list[str]) -> dict[str, Any]:
    """Compute mode-collapse diversity metrics: exp(H) of #1 picks, mean soft exp(H), and Berger-Parker d."""
    n_teams = probs.shape[0]
    top1_indices = [int(np.nanargmax(probs[i])) for i in range(n_teams)]
    counts = Counter(mons[idx] for idx in top1_indices)
    top1_name, top1_count = counts.most_common(1)[0]
    p_top1 = np.array([c / n_teams for c in counts.values()], dtype=float)
    h_top1 = float(-np.sum(p_top1 * np.log(p_top1)))
    eff_top1 = float(np.exp(h_top1))

    soft_effs: list[float] = []
    for i in range(n_teams):
        row = probs[i]
        ok = np.isfinite(row) & (row > 0.0)
        p = row[ok]
        p = p / float(np.sum(p))
        soft_effs.append(float(np.exp(-np.sum(p * np.log(p)))))

    return {
        "n_teams": n_teams,
        "unique_top1": len(counts),
        "eff_species_top1": eff_top1,
        "mean_soft_eff": float(np.mean(soft_effs)),
        "berger_parker_d": top1_count / n_teams,
        "top1_name": top1_name,
        "top1_count": top1_count,
        "top5_picks": counts.most_common(5),
    }


def _record_infinigram_row(
    buckets: dict[str, dict[str, int]],
    kind: str,
    qt: str,
    resp: dict[str, Any],
) -> None:
    cnt = int(resp.get("count", 0))
    if kind == "count":
        is_lead = qt.startswith(" ")
        if qt.endswith(" @"):
            sp = normalize_species_text(qt[:-2])
            buckets["exact_at_total"][sp] = buckets["exact_at_total"].get(sp, 0) + cnt
            if not is_lead:
                buckets["exact_at_bare"][sp] = cnt
            return
        sp = normalize_species_text(qt)
        buckets["alone"][sp] = buckets["alone"].get(sp, 0) + cnt
        if not is_lead and isinstance(resp.get("tokenIds"), list):
            buckets["tok_len"][sp] = len(resp["tokenIds"])
        return
    if kind != "count_cnf":
        return
    for suffix, key in ((" AND EVs:", "evs"), (" AND VGC", "vgc")):
        if qt.endswith(suffix):
            buckets[key][normalize_species_text(qt[: -len(suffix)])] = cnt
            return
    for marker, key in ((" AND EVs: OR  EVs:", "evs"), (" AND VGC OR  VGC", "vgc")):
        if marker in qt:
            buckets[key][normalize_species_text(qt.split(" OR  ", 1)[0])] = cnt
            return


def load_infinigram_counts(counts_db: Path, index_id: str) -> dict[str, dict[str, Any]]:
    """Load cached Infini-gram counts from counts.sqlite.

    For `dolma2` BPE indices (OLMo 3), bare (`"Dragonite"`) and leading-space (`" Dragonite"`)
    queries are stored under separate keys; this function sums both variants for `alone` and
    `exact_at_total` (matching `code/src/infinigram_client.py`), while also retaining paste-line-
    initial `exact_at_bare` and bare `tok_len` (matching how `score()` encodes options after `\\n\\n`).
    """
    con = sqlite3.connect(str(counts_db))
    try:
        rows = con.execute(
            "SELECT query_kind, query_text, response_json FROM query_cache WHERE index_id = ? AND status_code = 200",
            (index_id,),
        ).fetchall()
    finally:
        con.close()

    buckets: dict[str, dict[str, int]] = {
        "alone": {},
        "tok_len": {},
        "evs": {},
        "vgc": {},
        "exact_at_bare": {},
        "exact_at_total": {},
    }
    for kind, qt, rj in rows:
        _record_infinigram_row(buckets, kind, qt, json.loads(rj))
    return buckets


def _compute_infinigram_alignment(
    global_mean_lp: np.ndarray,
    mons: list[str],
    ig: dict[str, dict[str, Any]],
    corpus: str,
) -> dict[str, Any]:
    idx_evs = [
        i for i, m in enumerate(mons)
        if np.isfinite(global_mean_lp[i]) and m in ig["alone"] and m in ig["evs"] and m in ig["tok_len"]
    ]
    lp_e = np.array([global_mean_lp[i] for i in idx_evs], dtype=float)
    al_e = np.array([ig["alone"][mons[i]] for i in idx_evs], dtype=float)
    ev_e = np.array([ig["evs"][mons[i]] for i in idx_evs], dtype=float)
    vg_e = np.array([ig["vgc"].get(mons[i], 0) for i in idx_evs], dtype=float)
    tl_e = np.array([ig["tok_len"][mons[i]] for i in idx_evs], dtype=float)

    idx_at = [
        i for i, m in enumerate(mons)
        if np.isfinite(global_mean_lp[i])
        and m in ig["exact_at_bare"]
        and m in ig["alone"]
        and m in ig["evs"]
        and m in ig["tok_len"]
    ]
    lp_a = np.array([global_mean_lp[i] for i in idx_at], dtype=float)
    al_a = np.array([ig["alone"][mons[i]] for i in idx_at], dtype=float)
    ev_a = np.array([ig["evs"][mons[i]] for i in idx_at], dtype=float)
    at_bare_a = np.array([ig["exact_at_bare"][mons[i]] for i in idx_at], dtype=float)
    at_tot_a = np.array([ig["exact_at_total"][mons[i]] for i in idx_at], dtype=float)
    tl_a = np.array([ig["tok_len"][mons[i]] for i in idx_at], dtype=float)

    return {
        "corpus": corpus,
        "n_all_species": len(idx_evs),
        "raw_mention_rho": spearman_rho(lp_e, al_e),
        "vgc_cooc_rho": spearman_rho(lp_e, vg_e),
        "evs_cooc_rho": spearman_rho(lp_e, ev_e),
        "evs_partial_rho_ctrl_raw_toklen": partial_spearman_rho(lp_e, ev_e, [al_e, tl_e]),
        "n_exact_at_subset": len(idx_at),
        "subset_raw_mention_rho": spearman_rho(lp_a, al_a),
        "subset_evs_cooc_rho": spearman_rho(lp_a, ev_a),
        "subset_evs_partial_rho_ctrl_raw_toklen": partial_spearman_rho(lp_a, ev_a, [al_a, tl_a]),
        "subset_exact_at_bare_rho": spearman_rho(lp_a, at_bare_a),
        "subset_exact_at_bare_partial_rho_ctrl_raw_toklen": partial_spearman_rho(lp_a, at_bare_a, [al_a, tl_a]),
        "subset_exact_at_total_rho": spearman_rho(lp_a, at_tot_a),
        "subset_exact_at_total_partial_rho_ctrl_raw_toklen": partial_spearman_rho(lp_a, at_tot_a, [al_a, tl_a]),
    }


def _compute_scaling_summary(models_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute within-family scaling progressions and end-to-end deltas."""
    scaling: dict[str, Any] = {}
    for family, ordered_ids in SCALING_FAMILIES.items():
        present = [models_by_id[mid] for mid in ordered_ids if mid in models_by_id]
        if len(present) < 2:
            continue
        first, last = present[0], present[-1]
        entry: dict[str, Any] = {
            "models": [m["label"] for m in present],
            "all_candidates_rho_0": [m["smogon"]["all_candidates_rho_0"] for m in present],
            "all_candidates_rho_1760": [m["smogon"]["all_candidates_rho_1760"] for m in present],
            "all_candidates_gap_0_minus_1760": [m["smogon"]["all_candidates_gap_0_minus_1760"] for m in present],
            "eff_species_top1": [m["diversity"]["eff_species_top1"] for m in present],
            "berger_parker_d": [m["diversity"]["berger_parker_d"] for m in present],
            "end_to_end_delta": {
                "all_candidates_rho_0": last["smogon"]["all_candidates_rho_0"] - first["smogon"]["all_candidates_rho_0"],
                "all_candidates_rho_1760": last["smogon"]["all_candidates_rho_1760"] - first["smogon"]["all_candidates_rho_1760"],
                "eff_species_top1_ratio": last["diversity"]["eff_species_top1"] / first["diversity"]["eff_species_top1"],
                "berger_parker_d": last["diversity"]["berger_parker_d"] - first["diversity"]["berger_parker_d"],
            },
        }
        if first["infinigram"] and last["infinigram"]:
            entry["raw_mention_rho"] = [m["infinigram"]["raw_mention_rho"] for m in present]
            entry["evs_partial_rho"] = [m["infinigram"]["evs_partial_rho_ctrl_raw_toklen"] for m in present]
            entry["end_to_end_delta"]["raw_mention_rho"] = (
                last["infinigram"]["raw_mention_rho"] - first["infinigram"]["raw_mention_rho"]
            )
            entry["end_to_end_delta"]["evs_partial_rho"] = (
                last["infinigram"]["evs_partial_rho_ctrl_raw_toklen"]
                - first["infinigram"]["evs_partial_rho_ctrl_raw_toklen"]
            )
        scaling[family] = entry
    return scaling


def metrics(args: argparse.Namespace) -> None:
    """Compute alignment (Infini-gram + Smogon 0/1760), diversity (exp(H), Berger-Parker d), and scaling."""
    payload = json.loads(Path(args.prompts).expanduser().read_text(encoding="utf-8"))
    chaos_data = json.loads(Path(args.chaos).expanduser().read_text(encoding="utf-8"))
    counts_db = Path(args.counts_db).expanduser()
    pkey = _prompts_key(payload)
    reg_slugs = [r["slug"] for r in payload["regulations"]]
    reg_indices: dict[str, list[int]] = {slug: [] for slug in reg_slugs}
    for i, row in enumerate(payload["rows"]):
        reg_indices[row["regulation"]].append(i)

    ig_cache = {
        "OLMo 2": load_infinigram_counts(counts_db, "olmo-2-0325-32b"),
        "OLMo 3": load_infinigram_counts(counts_db, "olmo-3-0625-32b-instruct"),
    }

    out: dict[str, Any] = {
        "issue": 786,
        "primary_population": "all_candidates",
        "gap_sign": "spearman_0_minus_spearman_1760",
        "n_teams": len(payload["rows"]),
        "n_regulations": len(reg_slugs),
        "models": {},
    }
    models_by_id: dict[str, dict[str, Any]] = {}

    for score_path_str in args.scores:
        score_path = Path(score_path_str).expanduser()
        scores, model_id, _sep = _load_validated_scores(score_path, pkey)
        label = MODEL_DISPLAY_NAMES.get(model_id, model_id)
        log_probs, probs, _raw_mass, mons, base_map = aggregate_species_distributions(payload, scores)
        chaos_vecs = build_chaos_usage_vectors(chaos_data, mons, base_map)
        global_mean_lp = _safe_nanmean_cols(log_probs)

        low_id = model_id.lower()
        corpus = "OLMo 2" if "olmo-2" in low_id else "OLMo 3" if "olmo-3" in low_id else None
        infinigram_res = (
            _compute_infinigram_alignment(global_mean_lp, mons, ig_cache[corpus], corpus)
            if corpus is not None
            else None
        )

        per_reg_corrs = [
            _compute_regulation_correlations(
                _safe_nanmean_cols(log_probs[reg_indices[slug]]),
                chaos_vecs[slug]["0"],
                chaos_vecs[slug]["1760"],
            )
            for slug in reg_slugs
            if reg_indices[slug]
        ]
        div = diversity_metrics(probs, mons)
        entry = {
            "model": model_id,
            "label": label,
            "infinigram": infinigram_res,
            "smogon": {
                "all_candidates_rho_0": _finite_mean([c["spearman_0"] for c in per_reg_corrs]),
                "all_candidates_rho_1760": _finite_mean([c["spearman_1760"] for c in per_reg_corrs]),
                "all_candidates_gap_0_minus_1760": _finite_mean([c["gap_spearman_0_minus_1760"] for c in per_reg_corrs]),
                "positive_usage_rho_0": _finite_mean([c["positive_spearman_0"] for c in per_reg_corrs]),
                "positive_usage_rho_1760": _finite_mean([c["positive_spearman_1760"] for c in per_reg_corrs]),
                "positive_usage_gap_0_minus_1760": _finite_mean([c["positive_gap_0_minus_1760"] for c in per_reg_corrs]),
                "shared_species_rho_0": _finite_mean([c["shared_spearman_0"] for c in per_reg_corrs]),
                "shared_species_rho_1760": _finite_mean([c["shared_spearman_1760"] for c in per_reg_corrs]),
                "shared_species_gap_0_minus_1760": _finite_mean([c["shared_gap_0_minus_1760"] for c in per_reg_corrs]),
                "partial_spearman_0_given_1760": _finite_mean([c["partial_spearman_0_given_1760"] for c in per_reg_corrs]),
                "partial_spearman_1760_given_0": _finite_mean([c["partial_spearman_1760_given_0"] for c in per_reg_corrs]),
                "disagreement_pair_acc_1760_ge_1pct": _finite_mean([c["disagreement_pair_acc_1760_ge_1pct"] for c in per_reg_corrs]),
                "disagreement_pair_acc_1760_all_shared": _finite_mean([c["disagreement_pair_acc_1760_all_shared"] for c in per_reg_corrs]),
            },
            "diversity": div,
        }
        out["models"][_unique_model_key(out["models"], score_path)] = entry
        models_by_id[model_id] = entry

        ig_str = (
            f"raw={infinigram_res['raw_mention_rho']:.3f} EVs={infinigram_res['evs_cooc_rho']:.3f}"
            f"(p={infinigram_res['evs_partial_rho_ctrl_raw_toklen']:+.3f}) "
            f"@bare={infinigram_res['subset_exact_at_bare_rho']:.3f}(p={infinigram_res['subset_exact_at_bare_partial_rho_ctrl_raw_toklen']:+.3f}) "
            f"@tot={infinigram_res['subset_exact_at_total_rho']:.3f}(p={infinigram_res['subset_exact_at_total_partial_rho_ctrl_raw_toklen']:+.3f})"
            if infinigram_res
            else "private corpus"
        )
        sm = entry["smogon"]
        print(
            f"{label:15} | IG: {ig_str} | "
            f"Smogon(all): 0={sm['all_candidates_rho_0']:.3f} 1760={sm['all_candidates_rho_1760']:.3f} gap={sm['all_candidates_gap_0_minus_1760']:+.3f} | "
            f"exp(H)={div['eff_species_top1']:5.2f} BP={div['berger_parker_d']*100:4.1f}% ({div['top1_name']} {div['top1_count']}/{div['n_teams']})",
            flush=True,
        )

    out["scaling"] = _compute_scaling_summary(models_by_id)
    out_path = Path(args.out).expanduser()
    _write_json(out_path, out, indent=1)
    print(f"Wrote {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    c = sub.add_parser("chaos", help="Fetch and cache Smogon Chaos JSON (0 and 1760) for all 19 regulations")
    c.add_argument("--teams", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--workers", type=int, default=8)
    c.set_defaults(run=chaos)

    b = sub.add_parser("build", help="Build 369 5-Pokemon completion prompts and unified candidate list")
    b.add_argument("--teams", required=True)
    b.add_argument("--chaos", required=True)
    b.add_argument("--base-names", help="Optional prompts.json from #706 to ensure candidate name superset")
    b.add_argument("--out", required=True)
    b.set_defaults(run=build)

    s = sub.add_parser("score", help="Score prompts via VllmEngine.option_logprobs")
    s.add_argument("--prompts", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--separator", action="store_true", help="Prepend <|endoftext|> document separator")
    s.add_argument("--smoke", action="store_true", help="Generate 3 smoke completions before scoring")
    s.add_argument("--limit", type=int)
    s.add_argument("--batch", type=int, default=37, help="Prompts between checkpoint saves")
    s.add_argument("--batch-tokens", type=int)
    s.add_argument("--clear-cache", action="store_true")
    s.add_argument("--max-running", type=int)
    s.add_argument("--gpu-fraction", type=float)
    s.add_argument("--quantization", default="none")
    s.set_defaults(run=score)

    r = sub.add_parser("report", help="Compare scored models against Smogon Chaos JSON (0 vs 1760)")
    r.add_argument("--prompts", required=True)
    r.add_argument("--chaos", required=True)
    r.add_argument("--scores", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.set_defaults(run=report)

    ch = sub.add_parser("chart", help="Write an interactive ECharts HTML figure from report JSON")
    ch.add_argument("--report", required=True)
    ch.add_argument("--out", required=True)
    ch.set_defaults(run=chart)

    mt = sub.add_parser("metrics", help="Compute Infini-gram alignment, Smogon 0/1760, diversity exp(H)/BP, and scaling")
    mt.add_argument("--prompts", required=True)
    mt.add_argument("--chaos", required=True)
    mt.add_argument("--counts-db", required=True)
    mt.add_argument("--scores", nargs="+", required=True)
    mt.add_argument("--out", required=True)
    mt.set_defaults(run=metrics)

    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
