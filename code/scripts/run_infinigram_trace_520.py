"""Run the $0 five-slice Pokémon pretraining trace against live Infini-gram APIs (#520).

Queries AI2's free Infini-gram endpoints with a resumable SQLite cache, writes
structured JSON and CSV lookup tables to `~/vgc-data/olmo_trace_520/` (for
downstream tickets #521, #525, and #526), and exports a compact reproducible summary
snapshot to `artifacts/olmo-infinigram-trace-520/trace_summary.json`.

    /tmp/vgc-pilot/.venv/bin/python code/scripts/run_infinigram_trace_520.py
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
if str(CODE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "src"))

from infinigram_client import INDEX_SPECS, InfiniGramClient, InfiniGramError, SQLiteQueryCache
from pokemon_trace_catalog import (
    SPOTLIGHT_SPECIES,
    build_catalog,
    expected_stage1_exposure,
    he_frequency_regime,
    kandpal_bin,
    log10_count,
)

DEFAULT_OUT_DIR = Path.home() / "vgc-data" / "olmo_trace_520"
DEFAULT_ARTIFACT_DIR = REPO_DIR / "artifacts" / "olmo-infinigram-trace-520"

DEFAULT_INDEX_SCOPES: dict[str, str] = {
    "olmo-2-0325-32b": "full",
    "olmo-3-0625-32b-instruct": "core",
    "olmo-3p5": "core",
    "v4_olmo-mix-1124_llama": "core",
}

STAGE1_LANDMARK_TERMS: tuple[str, ...] = (
    "Pikachu",
    "Charizard",
    "Incineroar",
    "Urshifu",
    "Flutter Mane",
    "Gholdengo",
    "Ogerpon",
    "Archaludon",
    "EVs:",
    "Tera Type:",
    "Species Clause",
    "Regulation M-B",
)


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True).strip()
    except Exception:
        return "unknown"


def _select_species(catalog: dict[str, Any], scope: str) -> list[dict[str, Any]]:
    species = catalog["slice1_species"]
    if scope == "full":
        return species
    return [sp for sp in species if sp["in_reg_f"] or sp["in_reg_mb"] or sp["is_spotlight"]]


def _select_kandpal_pairs(catalog: dict[str, Any], scope: str) -> list[dict[str, Any]]:
    pairs = catalog["slice2_kandpal_pairs"]
    if scope == "full":
        return pairs
    top_reg_f = {
        sp["name"]
        for sp in sorted(catalog["slice1_species"], key=lambda r: r["reg_f_team_count"], reverse=True)[:35]
        if sp["in_reg_f"]
    }
    keep = top_reg_f | set(SPOTLIGHT_SPECIES)
    return [p for p in pairs if p["species"] in keep]


def _select_he_pairs(catalog: dict[str, Any], scope: str) -> list[dict[str, Any]]:
    pairs = catalog["slice2_he_pairs"]
    if scope == "full":
        return pairs
    keep = set(SPOTLIGHT_SPECIES)
    picked: list[dict[str, Any]] = []
    per_rel: dict[str, int] = {}
    for p in pairs:
        rel = p["relation"]
        if p["subject"] in keep or (p["bijective_1to1"] and per_rel.get(rel, 0) < 12):
            picked.append(p)
            per_rel[rel] = per_rel.get(rel, 0) + 1
    return picked


def _collect_single_terms(
    catalog: dict[str, Any],
    species_rows: list[dict[str, Any]],
    he_rows: list[dict[str, Any]],
    scope: str,
) -> list[str]:
    terms: set[str] = {sp["name"] for sp in species_rows}
    terms.update(r["term"] for r in catalog["slice3_syntax_terms"])
    terms.update(r["term"] for r in catalog["slice4_rule_terms"])
    for p in he_rows:
        terms.add(p["subject"])
        terms.add(p["object"])
    if scope == "full":
        for group in catalog["slice2_attributes"].values():
            terms.update(group)
    return sorted(terms)


def _run_parallel_singles(
    client: InfiniGramClient,
    index_id: str,
    terms: list[str],
    workers: int,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(client.count_term, index_id, term): term for term in terms}
        for fut in as_completed(futs):
            term = futs[fut]
            results[term] = fut.result()
    return results


def _run_parallel_pairs(
    client: InfiniGramClient,
    index_id: str,
    jobs: list[tuple[str, list[str], list[str]]],
    workers: int,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(client.count_cooccurrence, index_id, left, right): key for key, left, right in jobs}
        for fut in as_completed(futs):
            key = futs[fut]
            results[key] = fut.result()
    return results


def _enrich_species(
    species_rows: list[dict[str, Any]],
    singles: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for sp in species_rows:
        res = singles[sp["name"]]
        cnt = int(res["count"])
        row = {
            **sp,
            "count": cnt,
            "log10_count": round(log10_count(cnt), 6),
            "kandpal_bin": kandpal_bin(cnt),
            "approx": bool(res["approx"]),
            "variants": {k: v["count"] for k, v in res["variants"].items()},
        }
        out.append(row)
    out.sort(key=lambda r: (-r["count"], r["name"]))
    return out


def _enrich_kandpal(
    kandpal_rows: list[dict[str, Any]],
    singles: dict[str, dict[str, Any]],
    pair_res: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in kandpal_rows:
        key = f"kandpal::{p['relation']}::{p['species']}::{p['answer']}"
        co = pair_res[key]
        cnt = int(co["count"])
        sp_cnt = int(singles[p["species"]]["count"])
        out.append(
            {
                **p,
                "species_count": sp_cnt,
                "cooccurrence_count": cnt,
                "log10_cooccurrence": round(log10_count(cnt), 6),
                "kandpal_bin": kandpal_bin(cnt),
                "approx": bool(co["approx"]),
                "query": co["query"],
            }
        )
    return out


def _enrich_he(
    he_rows: list[dict[str, Any]],
    singles: dict[str, dict[str, Any]],
    pair_res: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], float]:
    all_counts = [int(singles[p["subject"]]["count"]) for p in he_rows] + [
        int(singles[p["object"]]["count"]) for p in he_rows
    ]
    median_cnt = float(statistics.median(all_counts)) if all_counts else 0.0
    out: list[dict[str, Any]] = []
    for p in he_rows:
        key = f"he::{p['relation']}::{p['subject']}::{p['object']}"
        co = pair_res[key]
        c_s = int(singles[p["subject"]]["count"])
        c_o = int(singles[p["object"]]["count"])
        delta_f, regime = he_frequency_regime(c_s, c_o, median_cnt)
        out.append(
            {
                **p,
                "subject_count": c_s,
                "object_count": c_o,
                "log10_subject": round(log10_count(c_s), 6),
                "log10_object": round(log10_count(c_o), 6),
                "delta_f": round(delta_f, 6),
                "regime": regime,
                "cooccurrence_count": int(co["count"]),
                "approx": bool(co["approx"]),
                "query": co["query"],
            }
        )
    return out, median_cnt


def _build_stage1_curves(
    ladder: list[dict[str, Any]],
    singles: dict[str, dict[str, Any]],
    index_id: str,
    total_tokens: int,
) -> list[dict[str, Any]]:
    curves: list[dict[str, Any]] = []
    olmo2_indexes = {"v4_olmo-mix-1124_llama", "olmo-2-0325-32b"}
    for snap in ladder:
        if snap["index_id"] != index_id and not (
            index_id in olmo2_indexes and snap["model_id"].startswith("olmo2_")
        ):
            continue
        term_exposures: dict[str, dict[str, float]] = {}
        for term in STAGE1_LANDMARK_TERMS:
            if term in singles:
                term_exposures[term] = expected_stage1_exposure(
                    int(singles[term]["count"]),
                    float(snap["stage1_tokens_b"]),
                    total_tokens,
                )
        curves.append({**snap, "landmark_exposure": term_exposures})
    return curves


def trace_one_index(
    client: InfiniGramClient,
    catalog: dict[str, Any],
    index_id: str,
    scope: str,
    workers: int,
) -> dict[str, Any]:
    """Execute the 5-slice trace on a single Infini-gram index."""
    spec = INDEX_SPECS[index_id]
    health = client.check_health(index_id)
    if health["status"] != "ok":
        return {
            "index_id": index_id,
            "reader_name": spec.reader_name,
            "cutoff": spec.cutoff,
            "role": spec.role,
            "tokenizer_family": spec.tokenizer_family,
            "scope": scope,
            "health": health,
        }

    species_rows = _select_species(catalog, scope)
    kandpal_rows = _select_kandpal_pairs(catalog, scope)
    he_rows = _select_he_pairs(catalog, scope)
    single_terms = _collect_single_terms(catalog, species_rows, he_rows, scope)
    singles = _run_parallel_singles(client, index_id, single_terms, workers)

    pair_jobs: list[tuple[str, list[str], list[str]]] = []
    for p in kandpal_rows:
        right = list(p.get("answer_aliases") or [p["answer"]])
        pair_jobs.append((f"kandpal::{p['relation']}::{p['species']}::{p['answer']}", [p["species"]], right))
    for p in he_rows:
        pair_jobs.append((f"he::{p['relation']}::{p['subject']}::{p['object']}", [p["subject"]], [p["object"]]))
    for sp in catalog["slice3_syntax_pairs"]:
        pair_jobs.append((f"syntax::{sp['id']}", [sp["left"]], [sp["right"]]))
    for cc in catalog["slice4_context_controls"]:
        pair_jobs.append((f"control::{cc['id']}", list(cc["left"]), list(cc["right"])))
    pair_res = _run_parallel_pairs(client, index_id, pair_jobs, workers)

    slice1 = _enrich_species(species_rows, singles)
    slice2_kandpal = _enrich_kandpal(kandpal_rows, singles, pair_res)
    slice2_he, he_median = _enrich_he(he_rows, singles, pair_res)
    slice2_attrs = (
        {
            grp: [
                {"term": t, "count": int(singles[t]["count"]), "log10_count": round(log10_count(singles[t]["count"]), 6)}
                for t in terms
            ]
            for grp, terms in catalog["slice2_attributes"].items()
        }
        if scope == "full"
        else {}
    )
    slice3_terms = [
        {
            **r,
            "count": int(singles[r["term"]]["count"]),
            "log10_count": round(log10_count(singles[r["term"]]["count"]), 6),
            "approx": bool(singles[r["term"]]["approx"]),
            "variants": {k: v["count"] for k, v in singles[r["term"]]["variants"].items()},
        }
        for r in catalog["slice3_syntax_terms"]
    ]
    slice3_pairs = [
        {**sp, "count": int(pair_res[f"syntax::{sp['id']}"]["count"]), "approx": bool(pair_res[f"syntax::{sp['id']}"]["approx"])}
        for sp in catalog["slice3_syntax_pairs"]
    ]
    slice4_terms = [
        {
            **r,
            "count": int(singles[r["term"]]["count"]),
            "log10_count": round(log10_count(singles[r["term"]]["count"]), 6),
            "approx": bool(singles[r["term"]]["approx"]),
            "variants": {k: v["count"] for k, v in singles[r["term"]]["variants"].items()},
        }
        for r in catalog["slice4_rule_terms"]
    ]
    slice4_controls = [
        {
            **cc,
            "count": int(pair_res[f"control::{cc['id']}"]["count"]),
            "approx": bool(pair_res[f"control::{cc['id']}"]["approx"]),
            "query": pair_res[f"control::{cc['id']}"]["query"],
        }
        for cc in catalog["slice4_context_controls"]
    ]
    slice5_curves = _build_stage1_curves(
        catalog["slice5_checkpoint_ladder"],
        singles,
        index_id,
        int(health["total_tokens"]),
    )
    return {
        "index_id": index_id,
        "reader_name": spec.reader_name,
        "cutoff": spec.cutoff,
        "role": spec.role,
        "tokenizer_family": spec.tokenizer_family,
        "scope": scope,
        "health": health,
        "counts_summary": {
            "single_terms_queried": len(single_terms),
            "pair_queries_run": len(pair_jobs),
            "he_median_entity_count": he_median,
        },
        "slice1_species": slice1,
        "slice2_attributes": slice2_attrs,
        "slice2_kandpal_pairs": slice2_kandpal,
        "slice2_he_pairs": slice2_he,
        "slice3_syntax_terms": slice3_terms,
        "slice3_syntax_pairs": slice3_pairs,
        "slice4_rule_terms": slice4_terms,
        "slice4_context_controls": slice4_controls,
        "slice5_stage1_curves": slice5_curves,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export_outputs(full_payload: dict[str, Any], out_dir: Path, artifact_dir: Path) -> Path:
    """Write authoritative full JSON + CSV tables to out_dir and compact summary to artifact_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    full_json = out_dir / "infinigram_5slice_trace.json"
    full_json.write_text(json.dumps(full_payload, indent=2, ensure_ascii=False) + "\n")

    primary = full_payload["indexes"].get("v4_olmo-mix-1124_llama", {})
    if primary.get("health", {}).get("status") != "ok":
        primary = full_payload["indexes"].get("olmo-2-0325-32b", {})
    if primary.get("health", {}).get("status") == "ok":
        _write_csv(
            out_dir / "slice1_species_olmo2_primary.csv",
            primary["slice1_species"],
            ["name", "dex_num", "generation", "in_reg_f", "reg_f_team_count", "in_reg_mb", "count", "log10_count", "kandpal_bin", "approx"],
        )
        _write_csv(
            out_dir / "slice2_kandpal_pairs_olmo2_primary.csv",
            primary["slice2_kandpal_pairs"],
            ["species", "relation", "answer", "species_count", "cooccurrence_count", "log10_cooccurrence", "kandpal_bin", "approx"],
        )
        _write_csv(
            out_dir / "slice2_he_pairs_olmo2_primary.csv",
            primary["slice2_he_pairs"],
            ["relation", "subject", "object", "bijective_1to1", "subject_count", "object_count", "delta_f", "regime", "cooccurrence_count", "approx"],
        )

    compact_indexes: dict[str, Any] = {}
    for idx_id, block in full_payload["indexes"].items():
        if block.get("health", {}).get("status") != "ok":
            compact_indexes[idx_id] = block
            continue
        compact_indexes[idx_id] = {
            "index_id": idx_id,
            "reader_name": block["reader_name"],
            "cutoff": block["cutoff"],
            "role": block["role"],
            "tokenizer_family": block["tokenizer_family"],
            "scope": block["scope"],
            "health": block["health"],
            "counts_summary": block["counts_summary"],
            "slice1_species": [
                {
                    k: r[k]
                    for k in ("name", "generation", "in_reg_f", "reg_f_team_count", "in_reg_mb", "is_spotlight", "count", "log10_count", "kandpal_bin", "variants")
                }
                for r in block["slice1_species"]
            ],
            "slice2_he_pairs": [
                {
                    k: r[k]
                    for k in ("relation", "subject", "object", "bijective_1to1", "subject_count", "object_count", "log10_subject", "log10_object", "delta_f", "regime", "cooccurrence_count")
                }
                for r in block["slice2_he_pairs"]
            ],
            "slice3_syntax_terms": block["slice3_syntax_terms"],
            "slice3_syntax_pairs": block["slice3_syntax_pairs"],
            "slice4_rule_terms": block["slice4_rule_terms"],
            "slice4_context_controls": block["slice4_context_controls"],
            "slice5_stage1_curves": block["slice5_stage1_curves"],
        }
    compact_payload = {
        "metadata": full_payload["metadata"],
        "indexes": compact_indexes,
    }
    summary_path = artifact_dir / "trace_summary.json"
    summary_path.write_text(json.dumps(compact_payload, indent=2, ensure_ascii=False) + "\n")
    return summary_path


def run_trace(
    out_dir: Path = DEFAULT_OUT_DIR,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    index_scopes: dict[str, str] | None = None,
    workers_classic: int = 1,
    workers_skiff: int = 3,
    min_interval_classic: float = 0.45,
    min_interval_skiff: float = 0.15,
    client: InfiniGramClient | None = None,
) -> dict[str, Any]:
    """Execute the complete multi-index 5-slice trace and export outputs."""
    scopes = index_scopes or DEFAULT_INDEX_SCOPES
    catalog = build_catalog()
    own_cache = None
    if client is None:
        own_cache = SQLiteQueryCache(out_dir / "infinigram_cache.sqlite")
    try:
        index_results: dict[str, Any] = {}
        total_cache_hits = 0
        total_live_requests = 0
        for idx_id, scope in scopes.items():
            is_classic = INDEX_SPECS[idx_id].protocol == "classic"
            w = workers_classic if is_classic else workers_skiff
            idx_client = client or InfiniGramClient(
                cache=own_cache,
                min_interval_sec=min_interval_classic if is_classic else min_interval_skiff,
            )
            print(f"[trace-520] Running {idx_id} ({scope}, workers={w})...", flush=True)
            try:
                res = trace_one_index(idx_client, catalog, idx_id, scope, w)
            except InfiniGramError as exc:
                spec = INDEX_SPECS[idx_id]
                res = {
                    "index_id": idx_id,
                    "reader_name": spec.reader_name,
                    "cutoff": spec.cutoff,
                    "role": spec.role,
                    "tokenizer_family": spec.tokenizer_family,
                    "scope": scope,
                    "health": {
                        "index_id": idx_id,
                        "reader_name": spec.reader_name,
                        "status": f"aborted_{exc.status_code}" if exc.status_code else "aborted_error",
                        "error": str(exc),
                        "total_tokens": None,
                    },
                }
            status = res["health"]["status"]
            print(
                f"[trace-520] Finished {idx_id}: status={status} "
                f"(live={idx_client.live_requests}, cache_hits={idx_client.cache_hits})",
                flush=True,
            )
            index_results[idx_id] = res
            if client is None:
                total_cache_hits += idx_client.cache_hits
                total_live_requests += idx_client.live_requests
        if client is not None:
            total_cache_hits = client.cache_hits
            total_live_requests = client.live_requests
        payload = {
            "metadata": {
                "ticket": "Rami-Ismael/Battle-Factory-of-Porygon-Pi#520",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": _git_head(),
                "paid_spend_usd": 0.0,
                "cache_hits": total_cache_hits,
                "live_requests": total_live_requests,
                "index_scopes": scopes,
            },
            "indexes": index_results,
        }
        summary_path = export_outputs(payload, out_dir, artifact_dir)
        print(f"[trace-520] Wrote full results to {out_dir} and summary to {summary_path}", flush=True)
        return payload
    finally:
        if own_cache is not None:
            own_cache.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the $0 5-slice Pokémon Infini-gram trace (#520).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--indexes", nargs="+", default=list(DEFAULT_INDEX_SCOPES.keys()))
    parser.add_argument("--scope", choices=["default", "core", "full"], default="default")
    parser.add_argument("--workers-classic", type=int, default=1)
    parser.add_argument("--workers-skiff", type=int, default=3)
    parser.add_argument("--min-interval-classic", type=float, default=0.45)
    parser.add_argument("--min-interval-skiff", type=float, default=0.15)
    args = parser.parse_args()
    scopes = {
        idx: (DEFAULT_INDEX_SCOPES.get(idx, "core") if args.scope == "default" else args.scope)
        for idx in args.indexes
    }
    run_trace(
        out_dir=args.out_dir,
        artifact_dir=args.artifact_dir,
        index_scopes=scopes,
        workers_classic=args.workers_classic,
        workers_skiff=args.workers_skiff,
        min_interval_classic=args.min_interval_classic,
        min_interval_skiff=args.min_interval_skiff,
    )


if __name__ == "__main__":
    main()
