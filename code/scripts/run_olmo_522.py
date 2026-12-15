"""Run live $0 OLMoTrace verbatim span checks and ground-truth Reg F + Reg M-B Rust Foul Play battles (#522).

Produces clean downstream tables for Probe 2A (#527), Probe 2B (#528), and the final verdict (#529):
  - `olmotrace`: live `/attribution` queries against `olmo-2-0325-32b` (Dec 2023) and
    `olmo-3-0625-32b-instruct` (Mid-2025) in both line-level (`delimiters=["\\n"]`) and
    block-level (`delimiters=[]`) modes, cached in `~/vgc-data/olmo_522/olmotrace_cache.sqlite`.
  - `battle`: shuffled-slot laptop Rust Foul Play deterministic argmax battles (`RustMatchupRunner`
    using the latest `origin/main` policy) on Regulation M-B (`~/vgc-data/matchup_regmb.sqlite`,
    against `top50`, keeping held-out ranks 51-100 strictly untouched) and Regulation F
    (`~/vgc-data/matchup_regf.sqlite`, against `meta50_sample`).
  - `summarize`: exports reconciled JSON/CSV tables to `~/vgc-data/olmo_522/` and compact
    committed tables to `artifacts/olmo-trace-battles-522/`.

    PY=/tmp/vgc-pilot/.venv/bin/python
    $PY code/scripts/run_olmo_522.py olmotrace --workers 6
    $PY code/scripts/run_olmo_522.py battle --smoke
    $PY code/scripts/run_olmo_522.py battle --checkpoints all --per-cell 1 --workers 4
    $PY code/scripts/run_olmo_522.py summarize
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
if str(CODE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "src"))

from infinigram_client import INDEX_SPECS, InfiniGramClient, InfiniGramError, SQLiteQueryCache

DEFAULT_SWEEP_DIR = Path.home() / "vgc-data" / "olmo_sweep_521"
DEFAULT_OUT_DIR = Path.home() / "vgc-data" / "olmo_522"
DEFAULT_ARTIFACT_DIR = REPO_DIR / "artifacts" / "olmo-trace-battles-522"
DEFAULT_REGMB_DB = Path.home() / "vgc-data" / "matchup_regmb.sqlite"
DEFAULT_REGF_DB = Path.home() / "vgc-data" / "matchup_regf.sqlite"

REGMB_FORMAT = "gen9championsvgc2026regmb"
REGF_FORMAT = "gen9vgc2024regf"

OLMOTRACE_INDEXES: tuple[str, ...] = (
    "olmo-2-0325-32b",
    "olmo-3-0625-32b-instruct",
)
OLMOTRACE_MODES: dict[str, tuple[str, ...]] = {
    "line": ("\n",),
    "block": (),
}
COVERAGE_TAUS: tuple[int, ...] = (8, 16, 32)
SUBSTANTIVE_SURPRISE_BITS = 40.0

MODEL_READER_NAMES: dict[str, str] = {
    "olmo2_1b": "OLMo 2 1B (Dec 2023)",
    "olmo2_7b": "OLMo 2 7B (Dec 2023)",
    "olmo2_13b": "OLMo 2 13B (Dec 2023)",
    "olmo2_32b": "OLMo 2 32B final (Dec 2023)",
    "olmo3_7b": "OLMo 3 7B (Mid-2025)",
}

# Finals + sharp legality transition checkpoints from #521
TRANSITION_CHECKPOINT_KEYS: frozenset[str] = frozenset(
    {
        "olmo2_1b__main",
        "olmo2_7b__main",
        "olmo2_13b__main",
        "olmo2_32b__main",
        "olmo3_7b__main",
        # Stage 1 finals / Stage 2 transitions / sharp legality inflection points
        "olmo2_1b__stage1-step480000-tokens1007B",
        "olmo2_1b__stage1-step1907359-tokens4001B",
        "olmo2_1b__stage2-ingredient1-step23852-tokens51B",
        "olmo2_7b__stage1-step238000-tokens999B",
        "olmo2_7b__stage1-step928646-tokens3896B",
        "olmo2_7b__stage2-ingredient1-step11931-tokens50B",
        "olmo2_13b__stage1-step60000-tokens504B",
        "olmo2_13b__stage1-step119000-tokens999B",
        "olmo2_13b__stage1-step238000-tokens1997B",
        "olmo2_13b__stage1-step596057-tokens5001B",
        "olmo3_7b__stage1-step238000",
        "olmo3_7b__stage1-step715000",
        "olmo3_7b__stage1-step1413814",
    }
)

BOILERPLATE_LINES: frozenset[str] = frozenset(
    {
        "level: 50",
        "- protect",
    }
)

GENERIC_SHOWDOWN_MOVES: frozenset[str] = frozenset(
    {
        "protect",
        "detect",
        "substitute",
        "rest",
        "sleep talk",
    }
)


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True).strip()
    except Exception:
        return "unknown"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_judged_completions(sweep_dir: Path = DEFAULT_SWEEP_DIR) -> list[dict[str, Any]]:
    path = sweep_dir / "judged_completions.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_benchmark_prompts(sweep_dir: Path = DEFAULT_SWEEP_DIR) -> dict[str, dict[str, Any]]:
    bm = json.loads((sweep_dir / "benchmark_521.json").read_text(encoding="utf-8"))
    return {row["task_id"]: row for row in bm["probe_2a_completion"]}


def load_sweep_results(sweep_dir: Path = DEFAULT_SWEEP_DIR) -> dict[str, Any]:
    return json.loads((sweep_dir / "sweep_results.json").read_text(encoding="utf-8"))


def extract_exemplar_lines(prompt: str) -> set[str]:
    """Return normalized non-boilerplate lines from the 2-shot exemplars in a Probe 2A prompt."""
    exemplar_part = prompt.split("### Team 3", 1)[0]
    lines: set[str] = set()
    for raw in exemplar_part.splitlines():
        s = raw.strip()
        if not s or s.startswith("### "):
            continue
        low = s.lower()
        if low in BOILERPLATE_LINES:
            continue
        lines.add(low)
    return lines


def compute_exemplar_line_overlap(completion_text: str, exemplar_lines: set[str]) -> float:
    """Fraction of non-boilerplate completion lines appearing verbatim in the 2-shot prompt exemplars."""
    comp_lines = [
        raw.strip().lower()
        for raw in completion_text.splitlines()
        if raw.strip() and not raw.strip().startswith("### ") and raw.strip().lower() not in BOILERPLATE_LINES
    ]
    if not comp_lines:
        return 0.0
    hits = sum(1 for line in comp_lines if line in exemplar_lines)
    return hits / len(comp_lines)


def _interval_union_len(intervals: list[tuple[int, int]], n_tokens: int) -> int:
    if not intervals or n_tokens <= 0:
        return 0
    clipped = sorted((max(0, a), min(n_tokens, b)) for a, b in intervals if b > a)
    if not clipped:
        return 0
    total = 0
    cur_l, cur_r = clipped[0]
    for l, r in clipped[1:]:
        if l <= cur_r:
            cur_r = max(cur_r, r)
        else:
            total += cur_r - cur_l
            cur_l, cur_r = l, r
    total += cur_r - cur_l
    return total


def _extract_doc_provenance(doc: dict[str, Any]) -> dict[str, Any]:
    meta = doc.get("metadata") or {}
    path = str(meta.get("path") or "")
    raw_inner = meta.get("metadata")
    inner: dict[str, Any] = raw_inner if isinstance(raw_inner, dict) else {}
    raw_nested = inner.get("metadata")
    nested: dict[str, Any] = raw_nested if isinstance(raw_nested, dict) else {}
    candidates = (
        inner.get("id"),
        inner.get("url"),
        nested.get("WARC-Target-URI"),
        nested.get("url"),
        meta.get("url"),
    )
    url = ""
    for cand in candidates:
        s = str(cand or "")
        if s.startswith(("http://", "https://")):
            url = s
            break
    warc_date = str(nested.get("WARC-Date") or inner.get("WARC-Date") or "")
    domain = ""
    if url:
        try:
            domain = urlparse(url).netloc.lower()
            if domain.startswith("www."):
                domain = domain[4:]
        except ValueError:
            domain = ""
    source_group = classify_corpus_source(path)
    snippet = str(doc.get("textSnippet") or doc.get("text") or "")[:320]
    return {
        "path": path,
        "source_group": source_group,
        "url": url,
        "domain": domain,
        "warc_date": warc_date,
        "snippet": snippet,
    }


def classify_corpus_source(path: str) -> str:
    low = path.lower()
    if not low:
        return "unknown"
    if "dolmino" in low or "stage2" in low or "anneal" in low:
        return "stage2_dolmino"
    if "dclm" in low or "cc_all_dressed" in low or "commoncrawl" in low or "fineweb" in low:
        return "web_commoncrawl"
    if "wiki" in low:
        return "wikipedia"
    if "stack" in low or "starcoder" in low or "github" in low or "code" in low:
        return "code"
    if "arxiv" in low or "pes2o" in low or "s2orc" in low:
        return "academic"
    if "reddit" in low or "forum" in low or "qa" in low:
        return "forums_qa"
    return "other"


def summarize_attribution_response(
    raw_resp: dict[str, Any],
    *,
    substantive_bits: float = SUBSTANTIVE_SURPRISE_BITS,
    taus: tuple[int, ...] = COVERAGE_TAUS,
    max_top_spans: int = 5,
    max_docs_per_span: int = 2,
) -> dict[str, Any]:
    """Compute OLMoTrace span coverage Cov_tau (unfiltered and substantive >= 40 bits) and top spans."""
    input_tokens = raw_resp.get("inputTokens") or []
    n_tokens = len(input_tokens)
    raw_spans = raw_resp.get("spans") or []

    parsed_spans: list[dict[str, Any]] = []
    for sp in raw_spans:
        left = int(sp["left"])
        right = int(sp["right"])
        length = int(sp.get("length", right - left))
        ulp = float(sp.get("unigramLogprobSum", 0.0))
        surprise_bits = -ulp / math.log(2.0)
        is_sub = surprise_bits >= substantive_bits
        docs = [_extract_doc_provenance(d) for d in (sp.get("documents") or [])[:max_docs_per_span]]
        parsed_spans.append(
            {
                "left": left,
                "right": right,
                "length": length,
                "count": int(sp.get("count", 0)),
                "surprise_bits": round(surprise_bits, 2),
                "substantive": is_sub,
                "text": str(sp.get("text") or ""),
                "documents": docs,
            }
        )

    sub_spans = [s for s in parsed_spans if s["substantive"]]
    out: dict[str, Any] = {
        "n_tokens": n_tokens,
        "n_spans_all": len(parsed_spans),
        "n_spans_sub": len(sub_spans),
        "max_span_len_all": max((s["length"] for s in parsed_spans), default=0),
        "max_span_len_sub": max((s["length"] for s in sub_spans), default=0),
        "median_surprise_bits_sub": round(statistics.median(s["surprise_bits"] for s in sub_spans), 2)
        if sub_spans
        else None,
    }
    for tau in taus:
        all_iv = [(s["left"], s["right"]) for s in parsed_spans if s["length"] >= tau]
        sub_iv = [(s["left"], s["right"]) for s in sub_spans if s["length"] >= tau]
        out[f"cov_{tau}_all"] = round(_interval_union_len(all_iv, n_tokens) / n_tokens, 6) if n_tokens else 0.0
        out[f"cov_{tau}_sub"] = round(_interval_union_len(sub_iv, n_tokens) / n_tokens, 6) if n_tokens else 0.0

    top = sorted(sub_spans or parsed_spans, key=lambda s: (-s["length"], -s["surprise_bits"], s["left"]))[:max_top_spans]
    out["top_spans"] = top
    return out


def select_completions_for_olmotrace(
    rows: list[dict[str, Any]],
    scope: str = "all-parsed",
) -> list[dict[str, Any]]:
    """Filter judged completions for OLMoTrace attribution."""
    out: list[dict[str, Any]] = []
    for r in rows:
        text = (r.get("trimmed_completion") or "").strip()
        if not text:
            continue
        if scope == "legal-only":
            if not r.get("legal"):
                continue
        elif scope == "finals":
            if r.get("revision") != "main" or not r.get("reads_as_team"):
                continue
        elif scope == "all-parsed":
            if not r.get("reads_as_team"):
                continue
        else:
            raise ValueError(f"Unknown olmotrace scope: {scope!r}")
        out.append(r)
    return out


def select_legal_rows_for_battles(
    rows: list[dict[str, Any]],
    checkpoints_scope: str = "all",
    formats: tuple[str, ...] = (REGMB_FORMAT, REGF_FORMAT),
) -> list[dict[str, Any]]:
    """Select legal judged completions for ground-truth Rust Foul Play battles."""
    fmt_set = set(formats)
    out: list[dict[str, Any]] = []
    for r in rows:
        if not r.get("legal") or r.get("format") not in fmt_set:
            continue
        ck = r["checkpoint_key"]
        if checkpoints_scope == "finals" and r.get("revision") != "main":
            continue
        if checkpoints_scope == "finals+transitions" and ck not in TRANSITION_CHECKPOINT_KEYS:
            continue
        if checkpoints_scope not in ("finals", "finals+transitions", "all"):
            raise ValueError(f"Unknown checkpoints scope: {checkpoints_scope!r}")
        out.append(r)
    return out


def run_olmotrace_command(args: argparse.Namespace) -> None:  # noqa: C901
    sweep_dir = Path(args.sweep_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_judged_completions(sweep_dir)
    prompts = load_benchmark_prompts(sweep_dir)
    exemplar_lines_by_task = {tid: extract_exemplar_lines(p["prompt"]) for tid, p in prompts.items()}

    selected = select_completions_for_olmotrace(rows, scope=args.scope)
    if args.limit is not None:
        selected = selected[: args.limit]
    unique_texts = sorted({r["trimmed_completion"].strip() for r in selected})
    indexes = tuple(args.indexes)
    modes = tuple(args.modes)

    print(
        f"[olmotrace] scope={args.scope} rows={len(selected)} unique_texts={len(unique_texts)} "
        f"indexes={indexes} modes={modes} workers={args.workers}",
        flush=True,
    )

    cache = SQLiteQueryCache(out_dir / "olmotrace_cache.sqlite")
    client = InfiniGramClient(
        cache=cache,
        timeout=args.timeout,
        max_retries=args.max_retries,
        backoff_base=1.0,
        min_interval_sec=args.min_interval,
    )

    # Health check each requested index
    live_indexes: list[str] = []
    health_report: dict[str, Any] = {}
    for idx in indexes:
        spec = INDEX_SPECS[idx]
        try:
            probe = client.attribute_spans(idx, "Incineroar @ Sitrus Berry\nAbility: Intimidate", mode_tag="health")
            health_report[idx] = {
                "status": "ok",
                "reader_name": spec.reader_name,
                "cutoff": spec.cutoff,
                "tokenizer_family": spec.tokenizer_family,
                "probe_tokens": len(probe.get("inputTokens") or []),
            }
            live_indexes.append(idx)
            print(f"[olmotrace] health OK: {idx} ({spec.reader_name})", flush=True)
        except Exception as exc:
            health_report[idx] = {"status": "unavailable", "error": str(exc)[:240]}
            print(f"[olmotrace] health FAIL: {idx}: {exc}", flush=True)

    if not live_indexes:
        cache.close()
        raise SystemExit("No live OLMoTrace /attribution endpoints responded.")

    # Query every (index, mode, unique_text) via thread pool
    jobs = [(idx, mode, txt) for idx in live_indexes for mode in modes for txt in unique_texts]
    summaries_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _run_one(job: tuple[str, str, str]) -> tuple[tuple[str, str, str], dict[str, Any]]:
        idx, mode, txt = job
        resp = client.attribute_spans(
            idx,
            txt,
            prompt="",
            delimiters=OLMOTRACE_MODES[mode],
            mode_tag=mode,
            minimum_span_length=8,
            maximum_frequency=1_000_000,
            maximum_span_density=1.0,
            span_ranking_method="length",
            maximum_context_length=250,
            maximum_documents_per_span=3,
        )
        return job, summarize_attribution_response(resp)

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_run_one, j): j for j in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            done += 1
            try:
                k, summ = fut.result()
                summaries_by_key[k] = summ
            except (InfiniGramError, Exception) as exc:
                errors.append({"index": job[0], "mode": job[1], "text_prefix": job[2][:80], "error": str(exc)[:240]})
            if done % 200 == 0 or done == len(jobs):
                elapsed = time.perf_counter() - t0
                print(
                    f"[olmotrace] {done}/{len(jobs)} ({100.0 * done / len(jobs):.1f}%) "
                    f"live={client.live_requests} cache={client.cache_hits} errors={len(errors)} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

    cache.close()

    # Write per-completion joined JSONL
    out_jsonl = out_dir / "olmotrace_completions.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in selected:
            txt = r["trimmed_completion"].strip()
            ex_overlap = compute_exemplar_line_overlap(txt, exemplar_lines_by_task.get(r["task_id"], set()))
            rec: dict[str, Any] = {
                "checkpoint_key": r["checkpoint_key"],
                "model_id": r["model_id"],
                "reader_name": MODEL_READER_NAMES.get(r["model_id"], r["model_id"]),
                "revision": r["revision"],
                "total_tokens_b": r["total_tokens_b"],
                "format": r["format"],
                "task_id": r["task_id"],
                "n_visible": r["n_visible"],
                "legal": bool(r["legal"]),
                "reads_as_team": bool(r["reads_as_team"]),
                "copied_exemplar_block": bool(r.get("copied_exemplar_block")),
                "exemplar_line_overlap_frac": round(ex_overlap, 4),
                "trimmed_completion": txt,
                "attribution": {},
            }
            for idx in live_indexes:
                rec["attribution"][idx] = {}
                for mode in modes:
                    summ = summaries_by_key.get((idx, mode, txt))
                    if summ is not None:
                        rec["attribution"][idx][mode] = summ
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta = {
        "completed_at": _now_iso(),
        "git_commit": _git_head(),
        "scope": args.scope,
        "n_rows": len(selected),
        "n_unique_texts": len(unique_texts),
        "indexes": live_indexes,
        "modes": list(modes),
        "health": health_report,
        "live_requests": client.live_requests,
        "cache_hits": client.cache_hits,
        "n_errors": len(errors),
        "errors_sample": errors[:10],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "olmotrace_run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[olmotrace] wrote {out_jsonl} ({len(selected)} rows, {len(errors)} errors)", flush=True)


def run_battle_command(args: argparse.Namespace) -> None:
    import matchup_db as MDB
    import rust_matchup_runner as RMR
    from showdown_validator import Validator

    sweep_dir = Path(args.sweep_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_judged_completions(sweep_dir)
    if args.formats == "both":
        formats = (REGMB_FORMAT, REGF_FORMAT)
    elif args.formats == "reg_mb":
        formats = (REGMB_FORMAT,)
    else:
        formats = (REGF_FORMAT,)

    selected = select_legal_rows_for_battles(rows, checkpoints_scope=args.checkpoints, formats=formats)

    db_map = {
        REGMB_FORMAT: (Path(args.regmb_db).expanduser(), "top50"),
        REGF_FORMAT: (Path(args.regf_db).expanduser(), "meta50_sample"),
    }

    receipts: dict[str, Any] = {
        "completed_at": _now_iso(),
        "git_commit": _git_head(),
        "checkpoints_scope": args.checkpoints,
        "per_cell": args.per_cell,
        "seed": args.seed,
        "smoke": bool(args.smoke),
        "formats": {},
    }

    for fmt in formats:
        db_path, opp_set = db_map[fmt]
        fmt_rows = [r for r in selected if r["format"] == fmt]
        # Canonicalize and deduplicate legal pastes
        by_hash: dict[str, str] = {}
        for r in fmt_rows:
            canon = MDB.canonical_paste(r["paste"])
            chash = MDB.canon_hash(canon)
            if chash not in by_hash:
                by_hash[chash] = canon
        unique_hashes = sorted(by_hash)

        runner = RMR.RustMatchupRunner(
            format_id=fmt,
            workers=args.workers,
            concurrency=1,
            iterations=30000,
            samples=1,
            evidence_root=out_dir / "evidence" / fmt,
        )
        pf = runner.preflight()
        con = MDB.connect(db_path, format_id=fmt)
        pid = runner.register(con)
        pol_row = con.execute(
            "SELECT policy_id, format_id, row_policy, simulator FROM policy WHERE policy_id=?", (pid,)
        ).fetchone()
        opponents = MDB.set_members(con, opp_set)
        held = MDB.heldout_ids(con)

        # Register teams in DB using local Showdown validator
        val = Validator()
        team_ids: list[int] = []
        skipped_heldout = 0
        skipped_illegal = 0
        try:
            for chash in unique_hashes:
                tid, _ = MDB.add_team(con, by_hash[chash], origin="olmo_522:legal_fill", validator=val, format_id=fmt)
                if tid in held:
                    skipped_heldout += 1
                    continue
                is_leg = con.execute("SELECT legal FROM team WHERE team_id=?", (tid,)).fetchone()[0]
                if not is_leg:
                    skipped_illegal += 1
                    continue
                team_ids.append(int(tid))
        finally:
            val.close()

        team_ids = sorted(set(team_ids))
        if args.smoke:
            target_teams = team_ids[:2]
            target_opps = opponents[:2]
            per_cell = 1
        else:
            target_teams = team_ids
            target_opps = opponents
            per_cell = args.per_cell

        need_before = MDB.plan(con, pid, target_teams, target_opps, per_cell)
        battles_needed = sum(d for _, _, d in need_before)
        print(
            f"[battle] {fmt} db={db_path.name} policy_id={pid} row_policy={pol_row[2]} "
            f"unique_teams={len(target_teams)} opponents={len(target_opps)} ({opp_set}) "
            f"per_cell={per_cell} deficit_battles={battles_needed}",
            flush=True,
        )

        t0 = time.perf_counter()
        ran = MDB.ensure(
            con,
            pid,
            target_teams,
            target_opps,
            per_cell,
            seed=args.seed,
            runner=runner,
            note=f"olmo_522:{args.checkpoints}:smoke={int(bool(args.smoke))}",
        )
        elapsed = time.perf_counter() - t0
        need_after = MDB.plan(con, pid, target_teams, target_opps, per_cell)
        con.close()

        receipts["formats"][fmt] = {
            "db": str(db_path),
            "opponent_set": opp_set,
            "n_opponents": len(target_opps),
            "policy_id": int(pid),
            "row_policy": pol_row[2],
            "simulator": pol_row[3],
            "preflight_sha256": pf,
            "n_legal_rows": len(fmt_rows),
            "n_unique_teams": len(target_teams),
            "skipped_heldout": skipped_heldout,
            "skipped_illegal": skipped_illegal,
            "battles_needed_before": battles_needed,
            "battles_ran": int(ran),
            "battles_remaining_after": sum(d for _, _, d in need_after),
            "elapsed_sec": round(elapsed, 2),
        }
        print(
            f"[battle] DONE {fmt}: ran={ran} remaining={sum(d for _, _, d in need_after)} elapsed={elapsed:.1f}s",
            flush=True,
        )

    receipt_name = "battle_smoke_receipt.json" if args.smoke else "battle_receipt.json"
    (out_dir / receipt_name).write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")


def _bootstrap_mean_ci(values: list[float], n_boot: int = 2000, seed: int = 522) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    arr = np.asarray(values, dtype=float)
    if len(arr) == 1:
        v = float(arr[0])
        return round(v, 4), round(v, 4)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return round(float(lo), 4), round(float(hi), 4)


def _pearson_r(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    a = np.asarray(xs, dtype=float)
    b = np.asarray(ys, dtype=float)
    if np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def _spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    a = np.argsort(np.argsort(np.asarray(xs, dtype=float))).astype(float)
    b = np.argsort(np.argsort(np.asarray(ys, dtype=float))).astype(float)
    return _pearson_r(a.tolist(), b.tolist())


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def summarize_olmotrace_results(out_dir: Path) -> dict[str, Any]:  # noqa: C901
    path = out_dir / "olmotrace_completions.jsonl"
    if not path.exists():
        return {"available": False}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta_path = out_dir / "olmotrace_run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    indexes = list(meta.get("indexes") or OLMOTRACE_INDEXES)
    modes = list(meta.get("modes") or list(OLMOTRACE_MODES.keys()))

    grouped: dict[tuple[str, str, str, float, str], list[dict[str, Any]]] = defaultdict(list)
    domain_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    source_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    for r in rows:
        k = (r["checkpoint_key"], r["model_id"], r["revision"], float(r["total_tokens_b"]), r["format"])
        grouped[k].append(r)
        for idx in indexes:
            blk = (r.get("attribution") or {}).get(idx, {}).get("block")
            if not blk:
                continue
            for sp in blk.get("top_spans") or []:
                if not sp.get("substantive"):
                    continue
                for d in sp.get("documents") or []:
                    if d.get("domain"):
                        domain_counts[(idx, r["format"])][d["domain"]] += 1
                    if d.get("source_group"):
                        source_counts[(idx, r["format"])][d["source_group"]] += 1

    ck_rows: list[dict[str, Any]] = []
    for (ck, mid, rev, toks_b, fmt), items in sorted(grouped.items(), key=lambda x: (x[0][4], x[0][1], x[0][3], x[0][2])):
        base: dict[str, Any] = {
            "checkpoint_key": ck,
            "model_id": mid,
            "reader_name": MODEL_READER_NAMES.get(mid, mid),
            "revision": rev,
            "total_tokens_b": toks_b,
            "format": fmt,
            "n_parsed": len(items),
            "n_legal": sum(1 for r in items if r["legal"]),
            "n_copied_exemplar": sum(1 for r in items if r["copied_exemplar_block"]),
            "mean_exemplar_line_overlap": round(
                float(np.mean([r["exemplar_line_overlap_frac"] for r in items])), 4
            ),
        }
        for idx in indexes:
            idx_short = "olmo2" if idx == "olmo-2-0325-32b" else "olmo3" if idx == "olmo-3-0625-32b-instruct" else idx
            for mode in modes:
                vals = [r["attribution"][idx][mode] for r in items if idx in r["attribution"] and mode in r["attribution"][idx]]
                if not vals:
                    continue
                for tau in COVERAGE_TAUS:
                    base[f"{idx_short}_{mode}_cov{tau}_sub"] = round(
                        float(np.mean([v[f"cov_{tau}_sub"] for v in vals])), 4
                    )
                    base[f"{idx_short}_{mode}_cov{tau}_all"] = round(
                        float(np.mean([v[f"cov_{tau}_all"] for v in vals])), 4
                    )
                base[f"{idx_short}_{mode}_max_span_sub_mean"] = round(
                    float(np.mean([v["max_span_len_sub"] for v in vals])), 2
                )
                base[f"{idx_short}_{mode}_max_span_sub_max"] = max(v["max_span_len_sub"] for v in vals)
                # Separate non-exemplar-copied vs exemplar-copied on block cov16_sub
                if mode == "block":
                    novel = [
                        r["attribution"][idx][mode]["cov_16_sub"]
                        for r in items
                        if not r["copied_exemplar_block"] and idx in r["attribution"] and mode in r["attribution"][idx]
                    ]
                    copied = [
                        r["attribution"][idx][mode]["cov_16_sub"]
                        for r in items
                        if r["copied_exemplar_block"] and idx in r["attribution"] and mode in r["attribution"][idx]
                    ]
                    base[f"{idx_short}_block_cov16_sub_novel"] = round(float(np.mean(novel)), 4) if novel else None
                    base[f"{idx_short}_block_cov16_sub_copied"] = round(float(np.mean(copied)), 4) if copied else None
        ck_rows.append(base)

    # Pick spotlight examples for Probe 2B visualization (#528): highest block cov16_sub on finals for Reg F & Reg M-B
    spotlights: dict[str, list[dict[str, Any]]] = {}
    for fmt in (REGF_FORMAT, REGMB_FORMAT):
        final_items = [r for r in rows if r["revision"] == "main" and r["format"] == fmt and r["legal"]]
        ranked = sorted(
            final_items,
            key=lambda r: max(
                (r["attribution"].get(idx, {}).get("block", {}).get("max_span_len_sub", 0) for idx in indexes),
                default=0,
            ),
            reverse=True,
        )
        spotlights[fmt] = [
            {
                "checkpoint_key": r["checkpoint_key"],
                "model_id": r["model_id"],
                "reader_name": r["reader_name"],
                "task_id": r["task_id"],
                "n_visible": r["n_visible"],
                "copied_exemplar_block": r["copied_exemplar_block"],
                "exemplar_line_overlap_frac": r["exemplar_line_overlap_frac"],
                "trimmed_completion": r["trimmed_completion"],
                "attribution": r["attribution"],
            }
            for r in ranked[:12]
        ]

    return {
        "available": True,
        "meta": meta,
        "by_checkpoint": ck_rows,
        "top_domains": {
            f"{idx}__{fmt}": domain_counts[(idx, fmt)].most_common(15)
            for idx in indexes
            for fmt in (REGF_FORMAT, REGMB_FORMAT)
        },
        "source_groups": {
            f"{idx}__{fmt}": dict(source_counts[(idx, fmt)].most_common())
            for idx in indexes
            for fmt in (REGF_FORMAT, REGMB_FORMAT)
        },
        "spotlights": spotlights,
    }


def summarize_battle_results(  # noqa: C901
    sweep_dir: Path,
    out_dir: Path,
    regmb_db: Path,
    regf_db: Path,
    regmb_policy_id: int | None = None,
    regf_policy_id: int | None = None,
) -> dict[str, Any]:
    import matchup_db as MDB

    rows = load_judged_completions(sweep_dir)
    sweep = load_sweep_results(sweep_dir)
    receipt_path = out_dir / "battle_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}

    # Load predictor_team_only per-team scores from #521 sweep if available (or refit on 500 pilot teams)
    pred_by_hash = _load_or_fit_regmb_predictor_scores(rows, regmb_db)

    fmt_configs = [
        (REGMB_FORMAT, regmb_db, "top50", regmb_policy_id),
        (REGF_FORMAT, regf_db, "meta50_sample", regf_policy_id),
    ]

    formats_summary: dict[str, Any] = {}
    all_ck_rows: list[dict[str, Any]] = []
    all_team_rows: list[dict[str, Any]] = []

    for fmt, db_path, opp_set, explicit_pid in fmt_configs:
        con = MDB.connect(db_path, format_id=fmt)
        pid = explicit_pid
        if pid is None:
            pid = (receipt.get("formats") or {}).get(fmt, {}).get("policy_id")
        if pid is None:
            r_pid = con.execute(
                "SELECT policy_id FROM policy WHERE format_id=? AND row_policy LIKE 'rust_foulplay_det:%' ORDER BY policy_id DESC LIMIT 1",
                (fmt,),
            ).fetchone()
            pid = int(r_pid[0]) if r_pid else None
        if pid is None:
            con.close()
            formats_summary[fmt] = {"available": False}
            continue

        pol_row = con.execute(
            "SELECT policy_id, row_policy, simulator FROM policy WHERE policy_id=?", (pid,)
        ).fetchone()
        opponents = MDB.set_members(con, opp_set)
        fmt_rows = [r for r in rows if r["legal"] and r["format"] == fmt]

        # Map canonical hash -> team_id
        hash_to_tid: dict[str, int] = {}
        for r in fmt_rows:
            chash = MDB.canon_hash(MDB.canonical_paste(r["paste"]))
            if chash not in hash_to_tid:
                tr = con.execute(
                    "SELECT team_id FROM team WHERE format_id=? AND canon_hash=?", (fmt, chash)
                ).fetchone()
                if tr:
                    hash_to_tid[chash] = int(tr[0])

        tids = sorted(set(hash_to_tid.values()))
        records = MDB.battle_records(con, pid, tids, opponents) if tids else {}

        # Compute per-team win rates
        team_scores: dict[int, dict[str, Any]] = {}
        for tid in tids:
            opp_rates: list[float] = []
            tot_w = tot_l = tot_t = 0
            for oid in opponents:
                if oid == tid:
                    continue
                rec = records.get((tid, oid))
                if rec is None:
                    continue
                w, l, t = rec
                n = w + l + t
                if n > 0:
                    opp_rates.append((w + 0.5 * t) / n)
                    tot_w += w
                    tot_l += l
                    tot_t += t
            if opp_rates:
                team_scores[tid] = {
                    "team_id": tid,
                    "win_rate": float(np.mean(opp_rates)),
                    "opponents_battled": len(opp_rates),
                    "total_battles": tot_w + tot_l + tot_t,
                    "wins": tot_w,
                    "losses": tot_l,
                    "ties": tot_t,
                }
        con.close()

        # Join back to completion rows
        by_ck: dict[tuple[str, str, str, float], list[dict[str, Any]]] = defaultdict(list)
        pred_xs: list[float] = []
        gt_ys: list[float] = []
        seen_pair_hashes: set[str] = set()

        for r in fmt_rows:
            chash = MDB.canon_hash(MDB.canonical_paste(r["paste"]))
            tid = hash_to_tid.get(chash)
            ts = team_scores.get(tid) if tid is not None else None
            if ts is None:
                continue
            pred_val = pred_by_hash.get(chash) if fmt == REGMB_FORMAT else None
            entry = {
                "format": fmt,
                "checkpoint_key": r["checkpoint_key"],
                "model_id": r["model_id"],
                "reader_name": MODEL_READER_NAMES.get(r["model_id"], r["model_id"]),
                "revision": r["revision"],
                "total_tokens_b": float(r["total_tokens_b"]),
                "task_id": r["task_id"],
                "n_visible": int(r["n_visible"]),
                "copied_exemplar_block": bool(r.get("copied_exemplar_block")),
                "canon_hash": chash,
                "team_id": tid,
                "win_rate": round(ts["win_rate"], 4),
                "opponents_battled": ts["opponents_battled"],
                "total_battles": ts["total_battles"],
                "predictor_team_only": round(pred_val, 4) if pred_val is not None else None,
            }
            all_team_rows.append(entry)
            by_ck[(r["checkpoint_key"], r["model_id"], r["revision"], float(r["total_tokens_b"]))].append(entry)
            if pred_val is not None and chash not in seen_pair_hashes:
                seen_pair_hashes.add(chash)
                pred_xs.append(pred_val)
                gt_ys.append(ts["win_rate"])

        # Build checkpoint table (also joining Layer 2 legality rate from sweep_results.json)
        sweep_by_ck = {c["checkpoint_key"]: c for c in sweep.get("checkpoints", [])}
        ck_summary_rows: list[dict[str, Any]] = []
        for (ck, mid, rev, toks_b), entries in sorted(by_ck.items(), key=lambda x: (x[0][1], x[0][3], x[0][2])):
            wrs = [e["win_rate"] for e in entries]
            lo_ci, hi_ci = _bootstrap_mean_ci(wrs)
            v5 = [e["win_rate"] for e in entries if e["n_visible"] == 5]
            v3 = [e["win_rate"] for e in entries if e["n_visible"] == 3]
            nov = [e["win_rate"] for e in entries if not e["copied_exemplar_block"]]
            cop = [e["win_rate"] for e in entries if e["copied_exemplar_block"]]
            preds = [e["predictor_team_only"] for e in entries if e["predictor_team_only"] is not None]
            sw_p2a = (sweep_by_ck.get(ck) or {}).get("probe_2a", {}).get(fmt, {})
            row_dict = {
                "format": fmt,
                "checkpoint_key": ck,
                "model_id": mid,
                "reader_name": MODEL_READER_NAMES.get(mid, mid),
                "revision": rev,
                "total_tokens_b": toks_b,
                "policy_id": int(pid),
                "n_legal_battled": len(entries),
                "n_unique_teams": len({e["team_id"] for e in entries}),
                "legal_rate_40": sw_p2a.get("legal_rate"),
                "win_rate_mean": round(float(np.mean(wrs)), 4),
                "win_rate_median": round(float(np.median(wrs)), 4),
                "win_rate_ci_lo": lo_ci,
                "win_rate_ci_hi": hi_ci,
                "win_rate_min": round(float(min(wrs)), 4),
                "win_rate_max": round(float(max(wrs)), 4),
                "n_ge_50pct": sum(1 for w in wrs if w >= 0.5),
                "win_rate_1mon_mean": round(float(np.mean(v5)), 4) if v5 else None,
                "n_1mon": len(v5),
                "win_rate_3mon_mean": round(float(np.mean(v3)), 4) if v3 else None,
                "n_3mon": len(v3),
                "win_rate_novel_mean": round(float(np.mean(nov)), 4) if nov else None,
                "n_novel": len(nov),
                "win_rate_copied_mean": round(float(np.mean(cop)), 4) if cop else None,
                "n_copied": len(cop),
                "predictor_team_only_mean": round(float(np.mean(preds)), 4) if preds else None,
            }
            ck_summary_rows.append(row_dict)
            all_ck_rows.append(row_dict)

        formats_summary[fmt] = {
            "available": True,
            "db": str(db_path),
            "opponent_set": opp_set,
            "n_opponents": len(opponents),
            "policy_id": int(pid),
            "row_policy": pol_row[1],
            "simulator": pol_row[2],
            "n_battled_unique_teams": len(team_scores),
            "n_battled_completion_rows": sum(len(v) for v in by_ck.values()),
            "total_battles_recorded_for_olmo_teams": sum(v["total_battles"] for v in team_scores.values()),
            "overall_unique_team_win_rate_mean": round(
                float(np.mean([v["win_rate"] for v in team_scores.values()])), 4
            )
            if team_scores
            else None,
            "predictor_calibration": {
                "n_unique_teams": len(pred_xs),
                "pearson_r": _pearson_r(pred_xs, gt_ys),
                "spearman_rho": _spearman_rho(pred_xs, gt_ys),
                "mean_pred": round(float(np.mean(pred_xs)), 4) if pred_xs else None,
                "mean_ground_truth": round(float(np.mean(gt_ys)), 4) if gt_ys else None,
                "rmse": round(float(np.sqrt(np.mean((np.asarray(pred_xs) - np.asarray(gt_ys)) ** 2))), 4)
                if pred_xs
                else None,
                "mae": round(float(np.mean(np.abs(np.asarray(pred_xs) - np.asarray(gt_ys)))), 4)
                if pred_xs
                else None,
            }
            if fmt == REGMB_FORMAT
            else None,
            "by_checkpoint": ck_summary_rows,
        }

    return {
        "formats": formats_summary,
        "by_checkpoint": all_ck_rows,
        "team_rows": all_team_rows,
    }


def _load_or_fit_regmb_predictor_scores(rows: list[dict[str, Any]], regmb_db: Path) -> dict[str, float]:
    """Score unique legal Reg M-B pastes with predictor_team_only (exact same fit as #521)."""
    import sqlite3
    import foul_play_matchup_predictor as FPM
    import matchup_db as MDB

    if not regmb_db.exists():
        return {}
    con = sqlite3.connect(str(regmb_db))
    try:
        data = FPM.load_pilot_dataset(con)
    finally:
        con.close()
    tids = data["team_ids"]
    teams = [data["teams"][t] for t in tids]
    y = [data["fp_train"][t] for t in tids]
    model = FPM.fit_ridge_with_uncertainty(
        teams,
        y,
        bc_wr=None,
        use_bc=False,
        target_noise_var=data["battle_noise_floor"]["fp_noise_var"],
    )

    unique_hashes: list[str] = []
    unique_slots: list[list[dict[str, Any]]] = []
    seen: set[str] = set()
    for r in rows:
        if not r.get("legal") or r.get("format") != REGMB_FORMAT:
            continue
        canon = MDB.canonical_paste(r["paste"])
        chash = MDB.canon_hash(canon)
        if chash in seen:
            continue
        seen.add(chash)
        unique_hashes.append(chash)
        unique_slots.append(MDB.canonical_slots(canon))
    if not unique_slots:
        return {}
    preds, _, _ = model.predict_with_std(unique_slots, bc_wr=None)
    return {h: float(p) for h, p in zip(unique_hashes, preds, strict=True)}


def run_summarize_command(args: argparse.Namespace) -> None:
    sweep_dir = Path(args.sweep_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    art_dir = Path(args.artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    olmotrace_summary = summarize_olmotrace_results(out_dir)
    battle_summary = summarize_battle_results(
        sweep_dir,
        out_dir,
        Path(args.regmb_db).expanduser(),
        Path(args.regf_db).expanduser(),
        regmb_policy_id=args.regmb_policy_id,
        regf_policy_id=args.regf_policy_id,
    )

    combined = {
        "schema_version": 1,
        "generated_at": _now_iso(),
        "git_commit": _git_head(),
        "olmotrace": olmotrace_summary,
        "battles": {
            "formats": battle_summary["formats"],
            "by_checkpoint": battle_summary["by_checkpoint"],
        },
    }

    (out_dir / "summary_522.json").write_text(json.dumps(combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "battle_teams_522.json").write_text(
        json.dumps(battle_summary["team_rows"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Export clean CSVs for #527 (Probe 2A) and #528 (Probe 2B) in both out_dir and committed artifacts/
    if olmotrace_summary.get("available") and olmotrace_summary["by_checkpoint"]:
        ot_fields = list(olmotrace_summary["by_checkpoint"][0].keys())
        for r in olmotrace_summary["by_checkpoint"]:
            for k in r:
                if k not in ot_fields:
                    ot_fields.append(k)
        _write_csv(out_dir / "olmotrace_by_checkpoint.csv", ot_fields, olmotrace_summary["by_checkpoint"])
        _write_csv(art_dir / "olmotrace_by_checkpoint.csv", ot_fields, olmotrace_summary["by_checkpoint"])

    if battle_summary["by_checkpoint"]:
        bt_fields = list(battle_summary["by_checkpoint"][0].keys())
        _write_csv(out_dir / "battles_by_checkpoint.csv", bt_fields, battle_summary["by_checkpoint"])
        _write_csv(art_dir / "battles_by_checkpoint.csv", bt_fields, battle_summary["by_checkpoint"])

    if battle_summary["team_rows"]:
        tm_fields = list(battle_summary["team_rows"][0].keys())
        _write_csv(out_dir / "battles_per_team.csv", tm_fields, battle_summary["team_rows"])
        _write_csv(art_dir / "battles_per_team.csv", tm_fields, battle_summary["team_rows"])

    # Committed compact JSON (without huge snippet bodies, preserving top spotlights for #528)
    (art_dir / "summary_522.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[summarize] wrote {out_dir / 'summary_522.json'} and {art_dir / 'summary_522.json'}", flush=True)


def _build_move_ladder_queries(
    *,
    species: str,
    item: str,
    anchor_label: str,
    sig_moves: list[str],
    gen_moves: list[str],
) -> list[dict[str, Any]]:
    queries: list[dict[str, Any]] = [
        {"label": f"{anchor_label} AND - {mv}", "kind": "cnf", "clauses": [[anchor_label], [f"- {mv}"]]}
        for mv in sig_moves
    ]
    for k in range(2, min(len(sig_moves), 3) + 1):
        sub_moves = sig_moves[:k]
        queries.append(
            {
                "label": " AND ".join([anchor_label, *(f"- {m}" for m in sub_moves)]),
                "kind": "cnf",
                "clauses": [[anchor_label], *([f"- {m}"] for m in sub_moves)],
            }
        )
    if item and anchor_label != item and sig_moves:
        pair = sig_moves[:2]
        queries.append(
            {
                "label": " AND ".join([species, item, *(f"- {m}" for m in pair)]),
                "kind": "cnf",
                "clauses": [[species], [item], *([f"- {m}"] for m in pair)],
            }
        )
    if sig_moves and gen_moves:
        # Infini-gram caps count_cnf at 4 clauses (anchor + at most 3 moves)
        selected = [*sig_moves[:2], gen_moves[0]]
        queries.append(
            {
                "label": " AND ".join([anchor_label, *(f"- {m}" for m in selected)]) + " (incl. generic)",
                "kind": "cnf",
                "clauses": [[anchor_label], *([f"- {m}"] for m in selected)],
            }
        )
    return queries


def build_single_set_queries(mon: dict[str, Any]) -> list[dict[str, Any]]:
    """Build an order-invariant Showdown-anchored Infini-gram query ladder for one Pokémon set.

    Moves are prefixed with `"- "` so they match Showdown paste lines instead of generic English
    words, and ultra-common moves like `- Protect` are tested last/separately to avoid Infini-gram
    `max_clause_freq` subsampling on core set combinations.
    """
    species = str(mon.get("species") or "").strip()
    item = str(mon.get("item") or "").strip()
    ability = str(mon.get("ability") or "").strip()
    moves = [
        cleaned
        for m in (mon.get("moves") or [])
        if (cleaned := re.sub(r"\s*\([^)]*\)\s*$", "", str(m)).strip())
    ]
    if not species:
        raise ValueError("Pokémon set must include a non-empty species name.")

    queries: list[dict[str, Any]] = [{"label": f"{species} (solo)", "kind": "single", "term": species}]
    if item:
        queries.append({"label": f"{item} (solo)", "kind": "single", "term": item})
        queries.append({"label": f"{species} @ {item} (exact header)", "kind": "single", "term": f"{species} @ {item}"})
    if ability:
        queries.append({"label": f"{species} AND Ability: {ability}", "kind": "cnf", "clauses": [[species], [f"Ability: {ability}"]]})

    # Prefer species-specific Mega Stone / item as anchor when present; otherwise use species (+ item if set)
    anchor_label = item if (item and item.lower().startswith(species.lower().split("-")[0][:4])) else species
    if item and anchor_label != item:
        queries.append({"label": f"{species} AND {item}", "kind": "cnf", "clauses": [[species], [item]]})

    sig_moves = [m for m in moves if m.lower() not in GENERIC_SHOWDOWN_MOVES]
    gen_moves = [m for m in moves if m.lower() in GENERIC_SHOWDOWN_MOVES]
    queries.extend(
        _build_move_ladder_queries(
            species=species,
            item=item,
            anchor_label=anchor_label,
            sig_moves=sig_moves,
            gen_moves=gen_moves,
        )
    )
    return queries


def _synthesize_showdown_block(mon: dict[str, Any]) -> str:
    species = str(mon.get("species") or "").strip()
    item = str(mon.get("item") or "").strip()
    ability = str(mon.get("ability") or "").strip()
    moves = [
        cleaned
        for m in (mon.get("moves") or [])
        if (cleaned := re.sub(r"\s*\([^)]*\)\s*$", "", str(m)).strip())
    ]
    lines = [f"{species} @ {item}" if item else species]
    if ability:
        lines.append(f"Ability: {ability}")
    lines.extend(f"- {mv}" for mv in moves)
    return "\n".join(lines)


def _load_single_set_from_args(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    from olmo_sweep_521_benchmark import parse_showdown_blocks

    paste_text = ""
    if args.file:
        paste_text = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
    elif args.paste:
        paste_text = args.paste.replace("\\n", "\n")

    if paste_text.strip():
        blocks = parse_showdown_blocks(paste_text)
        if not blocks:
            raise SystemExit("Could not parse a Showdown Pokémon block from the provided paste.")
        first_raw = paste_text.strip().split("\n\n")[0].strip()
        return blocks[0], first_raw

    if not args.species:
        raise SystemExit("Provide either --paste, --file, or --species.")
    mon = {
        "species": args.species,
        "item": args.item or "",
        "ability": args.ability or "",
        "moves": list(args.moves or ()),
    }
    return mon, _synthesize_showdown_block(mon)


def trace_single_block(
    client: InfiniGramClient,
    raw_block_text: str,
    indexes: tuple[str, ...] | list[str],
) -> dict[str, dict[str, Any]]:
    """Run exact full-block `/count` and whole-block OLMoTrace (`delimiters=[]`) per index."""
    out: dict[str, dict[str, Any]] = {}
    for idx in indexes:
        spec = INDEX_SPECS[idx]
        exact = client.count_term(idx, raw_block_text)
        supports_attribution = spec.protocol == "skiff"
        entry: dict[str, Any] = {
            "exact_block_count": int(exact["count"]),
            "exact_block_approx": bool(exact["approx"]),
            "attribution_supported": supports_attribution,
            "span_count": 0,
            "longest_span_tokens": 0,
            "longest_span_chars": 0,
            "spans": [],
        }
        if supports_attribution:
            att = client.attribute_spans(idx, raw_block_text, delimiters=[], mode_tag="block")
            spans = att.get("spans", [])
            parsed_spans: list[dict[str, Any]] = []
            for sp in spans:
                sp_text = str(sp.get("text") or "")
                docs = sp.get("documents") or []
                urls = [u for d in docs if (u := _extract_doc_provenance(d)["url"])]
                parsed_spans.append(
                    {
                        "length_tokens": int(sp.get("length") or 0),
                        "length_chars": len(sp_text),
                        "doc_count": len(docs),
                        "urls": urls[:3],
                        "text": sp_text,
                    }
                )
            parsed_spans.sort(key=lambda s: (s["length_tokens"], s["length_chars"]), reverse=True)
            entry["span_count"] = len(parsed_spans)
            if parsed_spans:
                entry["longest_span_tokens"] = parsed_spans[0]["length_tokens"]
                entry["longest_span_chars"] = parsed_spans[0]["length_chars"]
            entry["spans"] = parsed_spans
        out[idx] = entry
    return out


def _print_trace_block_report(
    raw_block_text: str,
    indexes: tuple[str, ...] | list[str],
    trace: dict[str, dict[str, Any]],
) -> None:
    print(f"\n### Whole-Block Verbatim OLMoTrace (`delimiters=[]`, {len(raw_block_text)} chars)\n")
    print("| Index | Exact Full-Block `/count` | Spans | Longest Span | Top Source URL |")
    print("| --- | ---: | ---: | ---: | --- |")
    for idx in indexes:
        t = trace[idx]
        cnt_tag = "approx" if t["exact_block_approx"] else "exact"
        cnt_str = f"`{t['exact_block_count']:,}` *({cnt_tag})*"
        if not t["attribution_supported"]:
            print(f"| {idx} | {cnt_str} | — | *(no `/attribution` endpoint)* | — |")
            continue
        top_url = t["spans"][0]["urls"][0] if (t["spans"] and t["spans"][0]["urls"]) else "—"
        long_str = f"`{t['longest_span_tokens']}` tok (`{t['longest_span_chars']}` ch)" if t["spans"] else "`0`"
        print(f"| {idx} | {cnt_str} | `{t['span_count']}` | {long_str} | {top_url} |")
    for idx in indexes:
        spans = trace[idx]["spans"]
        if spans:
            print(f"\nTop spans on `{idx}`:")
            for i, sp in enumerate(spans[:5]):
                preview = sp["text"].replace("\n", "\\n")
                if len(preview) > 140:
                    preview = preview[:137] + "..."
                print(f"- `span[{i}]` ({sp['length_tokens']} tok, {sp['doc_count']} docs): `{preview}`")


def run_check_set_command(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    mon, raw_block_text = _load_single_set_from_args(args)
    queries = build_single_set_queries(mon)
    indexes = tuple(args.indexes)

    cache = SQLiteQueryCache(out_dir / "olmotrace_cache.sqlite")
    client = InfiniGramClient(cache=cache, timeout=args.timeout, max_retries=4, min_interval_sec=0.05)

    results: list[dict[str, Any]] = []
    trace_results: dict[str, dict[str, Any]] | None = None
    try:
        for q in queries:
            row: dict[str, Any] = {"label": q["label"], "kind": q["kind"], "counts": {}}
            for idx in indexes:
                res = client.count_term(idx, q["term"]) if q["kind"] == "single" else client.count_cnf_clauses(idx, q["clauses"])
                row["counts"][idx] = {"count": int(res["count"]), "approx": bool(res["approx"])}
            results.append(row)
        if args.trace_block:
            trace_results = trace_single_block(client, raw_block_text, indexes)
    finally:
        cache.close()

    if args.json:
        payload: dict[str, Any] = {"pokemon": mon, "raw_block": raw_block_text, "indexes": list(indexes), "results": results}
        if trace_results is not None:
            payload["trace_block"] = trace_results
        print(json.dumps(payload, indent=2))
        return

    headers = ["Single-Pokémon Showdown Query", *indexes]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] + ["---:" for _ in indexes]) + " |")
    for row in results:
        cells = [row["label"]]
        for idx in indexes:
            c = row["counts"][idx]
            tag = "approx" if c["approx"] else "exact"
            cells.append(f"`{c['count']:,}` *({tag})*")
        print("| " + " | ".join(cells) + " |")
    if trace_results is not None:
        _print_trace_block_report(raw_block_text, indexes, trace_results)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep-dir", default=str(DEFAULT_SWEEP_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--artifact-dir", default=str(DEFAULT_ARTIFACT_DIR))
    ap.add_argument("--regmb-db", default=str(DEFAULT_REGMB_DB))
    ap.add_argument("--regf-db", default=str(DEFAULT_REGF_DB))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ot = sub.add_parser("olmotrace", help="Run live $0 OLMoTrace /attribution span checks")
    p_ot.add_argument("--scope", choices=("all-parsed", "legal-only", "finals"), default="all-parsed")
    p_ot.add_argument("--indexes", nargs="+", default=list(OLMOTRACE_INDEXES))
    p_ot.add_argument("--modes", nargs="+", choices=("line", "block"), default=["line", "block"])
    p_ot.add_argument("--workers", type=int, default=6)
    p_ot.add_argument("--timeout", type=float, default=35.0)
    p_ot.add_argument("--max-retries", type=int, default=5)
    p_ot.add_argument("--min-interval", type=float, default=0.05)
    p_ot.add_argument("--limit", type=int, default=None)

    p_bt = sub.add_parser("battle", help="Run shuffled-slot Rust Foul Play battles using latest policy")
    p_bt.add_argument("--formats", choices=("both", "reg_mb", "reg_f"), default="both")
    p_bt.add_argument("--checkpoints", choices=("finals", "finals+transitions", "all"), default="all")
    p_bt.add_argument("--per-cell", type=int, default=1)
    p_bt.add_argument("--workers", type=int, default=4)
    p_bt.add_argument("--seed", type=int, default=522)
    p_bt.add_argument("--smoke", action="store_true")

    p_sum = sub.add_parser("summarize", help="Export reconciled JSON/CSV tables for #527, #528, #529")
    p_sum.add_argument("--regmb-policy-id", type=int, default=None)
    p_sum.add_argument("--regf-policy-id", type=int, default=None)

    p_cs = sub.add_parser(
        "check-set",
        help="Order-invariant Infini-gram pretraining count ladder for a single Pokémon Showdown paste",
    )
    p_cs.add_argument("--paste", help="Single Pokémon Showdown paste string")
    p_cs.add_argument("--file", help="Path to a single Pokémon paste file (or '-' for stdin)")
    p_cs.add_argument("--species", help="Species name (alternative to --paste)")
    p_cs.add_argument("--item", help="Held item (with --species)")
    p_cs.add_argument("--ability", help="Ability (with --species)")
    p_cs.add_argument("--moves", nargs="*", help="Moves (with --species)")
    p_cs.add_argument("--indexes", nargs="+", default=list(OLMOTRACE_INDEXES))
    p_cs.add_argument(
        "--trace-block",
        action="store_true",
        help="Also run whole-block verbatim OLMoTrace (delimiters=[]) and exact full-block /count",
    )
    p_cs.add_argument("--timeout", type=float, default=30.0)
    p_cs.add_argument("--json", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "olmotrace":
        run_olmotrace_command(args)
    elif args.cmd == "battle":
        run_battle_command(args)
    elif args.cmd == "summarize":
        run_summarize_command(args)
    elif args.cmd == "check-set":
        run_check_set_command(args)


if __name__ == "__main__":
    main()
