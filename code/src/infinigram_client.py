"""Resumable, tokenizer-aware client for AI2's free Infini-gram APIs.

Supports both the classic Infini-gram Flask endpoint (`https://api.infini-gram.io/`)
and AI2's production Skiff endpoint (`https://infinigram-api.allen.ai/{index}/...`),
handling Llama-2 SentencePiece vs. dolma2 byte-level BPE spacing quirks, Conjunctive
Normal Form (CNF) co-occurrence queries, exponential backoff, and SQLite caching.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from pydantic import BaseModel, ConfigDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_SKIFF_DISJUNCTS = 4


class IndexSpec(BaseModel):
    """Metadata and protocol settings for one hosted Infini-gram corpus index.

    `documented_corpus_size` records the index's documented size in tokens.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    index_id: str
    reader_name: str
    protocol: str  # "classic" or "skiff"
    endpoint: str
    tokenizer_family: str  # "llama2" or "dolma2"
    cutoff: str
    role: str
    documented_corpus_size: int


INDEX_SPECS: dict[str, IndexSpec] = {
    "v4_olmo-mix-1124_llama": IndexSpec(
        index_id="v4_olmo-mix-1124_llama",
        reader_name="OLMo 2 Stage 1 pretraining mix",
        protocol="classic",
        endpoint="https://api.infini-gram.io/",
        tokenizer_family="llama2",
        cutoff="Dec 2023",
        role="primary_olmo2_stage1",
        documented_corpus_size=4_575_475_702_047,
    ),
    "olmo-2-0325-32b": IndexSpec(
        index_id="olmo-2-0325-32b",
        reader_name="OLMo 2 32B full corpus",
        protocol="skiff",
        endpoint="https://infinigram-api.allen.ai/olmo-2-0325-32b",
        tokenizer_family="llama2",
        cutoff="Dec 2023",
        role="olmo2_32b_crosscheck",
        documented_corpus_size=4_610_629_088_477,
    ),
    "olmo-3-0625-32b-instruct": IndexSpec(
        index_id="olmo-3-0625-32b-instruct",
        reader_name="OLMo 3 32B Instruct corpus",
        protocol="skiff",
        endpoint="https://infinigram-api.allen.ai/olmo-3-0625-32b-instruct",
        tokenizer_family="dolma2",
        cutoff="Mid-2025",
        role="primary_olmo3_cutoff",
        documented_corpus_size=5_930_000_000_000,
    ),
    "olmo-3p5": IndexSpec(
        index_id="olmo-3p5",
        reader_name="OLMo 3.5 Dolma 3.5 corpus (secondary mid-2025+ reference)",
        protocol="skiff",
        endpoint="https://infinigram-api.allen.ai/olmo-3p5",
        tokenizer_family="dolma2",
        cutoff="Mid-2025+",
        role="secondary_dolma3p5_reference",
        documented_corpus_size=2_378_446_511_733,
    ),
}


class TransportResponse(BaseModel):
    """Minimal HTTP response returned by a pluggable transport callable."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    status: int
    body: str


TransportFn = Callable[[str, dict[str, Any], float], TransportResponse]


def default_transport(url: str, payload: dict[str, Any], timeout: float) -> TransportResponse:
    """Send one JSON POST request using urllib."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "vgc-olmo-infinigram-trace/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return TransportResponse(status=int(resp.status), body=resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return TransportResponse(status=int(exc.code), body=body)


def format_single_variants(term: str, tokenizer_family: str) -> list[tuple[str, str]]:
    """Return `(variant_label, query_string)` pairs for a single literal term.

    Llama-2 SentencePiece automatically prepends `▁` at start-of-string, so one bare
    query matches word-initial tokens. dolma2 uses ByteLevel(add_prefix_space=False),
    where `" Pikachu"` and `"Pikachu"` tokenize completely differently; querying both
    yields exact separate counts and an exact sum.
    """
    if tokenizer_family == "llama2" or term == "":
        return [("canonical", term)]
    if term.startswith(" "):
        return [("leading_space", term)]
    return [("leading_space", f" {term}"), ("bare", term)]


def _dolma2_clause(terms: list[str], max_disjuncts: int = MAX_SKIFF_DISJUNCTS) -> str:
    """Build one CNF OR-clause for dolma2 preserving leading spaces after OR.

    AI2's Skiff CNF parser splits on `' OR '` (single space around OR), so
    `'A OR  A'` preserves the second leading space and matches both bare and `Ġ` tokens.
    When `2 * len(terms) > max_disjuncts`, falls back to leading-space forms only to
    stay within the server's per-clause disjunct limit.
    """
    expanded: list[str] = []
    if len(terms) * 2 <= max_disjuncts:
        for t in terms:
            bare = t.lstrip(" ")
            expanded.append(bare)
            expanded.append(f" {bare}")
    else:
        for t in terms[:max_disjuncts]:
            bare = t.lstrip(" ")
            expanded.append(f" {bare}")
    return " OR ".join(expanded)


def format_cnf_query(left_terms: list[str], right_terms: list[str], tokenizer_family: str) -> str:
    """Build a 2-clause CNF boolean co-occurrence query for the target tokenizer."""
    if not left_terms or not right_terms:
        raise ValueError("Both left_terms and right_terms must be non-empty.")
    if tokenizer_family == "llama2":
        left = " OR ".join(t.strip() for t in left_terms)
        right = " OR ".join(t.strip() for t in right_terms)
        return f"{left} AND {right}"
    left = _dolma2_clause(left_terms)
    right = _dolma2_clause(right_terms)
    return f"{left} AND {right}"


def build_request(spec: IndexSpec, query_kind: str, query_text: str) -> tuple[str, dict[str, Any]]:
    """Build `(url, json_payload)` for either a single `count` or CNF `count_cnf` query."""
    if spec.protocol == "classic":
        return spec.endpoint, {
            "index": spec.index_id,
            "query_type": "count",
            "query": query_text,
        }
    suffix = "count_cnf" if query_kind == "count_cnf" else "count"
    return f"{spec.endpoint.rstrip('/')}/{suffix}", {"query": query_text}


class SQLiteQueryCache:
    """Thread-safe resumable cache for Infini-gram query responses."""

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        self.read_only = bool(read_only)
        self._lock = threading.Lock()
        if self.read_only:
            if not self.path.exists():
                raise FileNotFoundError(f"Infini-gram cache does not exist: {self.path}")
            self._con = sqlite3.connect(
                f"{self.path.resolve().as_uri()}?mode=ro",
                uri=True,
                check_same_thread=False,
            )
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(self.path), check_same_thread=False)
        self._con.execute(
            """
            CREATE TABLE IF NOT EXISTS query_cache (
                index_id TEXT NOT NULL,
                query_kind TEXT NOT NULL,
                query_text TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                response_json TEXT NOT NULL,
                fetched_at TEXT NOT NULL,
                PRIMARY KEY (index_id, query_kind, query_text)
            )
            """
        )
        self._con.commit()

    def __enter__(self) -> SQLiteQueryCache:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def get(self, index_id: str, query_kind: str, query_text: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._con.execute(
                "SELECT response_json FROM query_cache WHERE index_id=? AND query_kind=? AND query_text=? AND status_code=200",
                (index_id, query_kind, query_text),
            ).fetchone()
        return json.loads(row[0]) if row else None

    @staticmethod
    def _spec_for(index_id: str) -> IndexSpec:
        spec = INDEX_SPECS.get(index_id)
        if spec is None:
            raise ValueError(f"Unknown Infini-gram index_id {index_id!r}; known: {sorted(INDEX_SPECS)}")
        return spec

    def count_term_offline(
        self,
        index_id: str,
        term: str,
        *,
        require_all_variants: bool = True,
    ) -> dict[str, Any] | None:
        """Read a cached single-term count offline, summing all tokenizer variants.

        For `dolma2` indices, normalizes leading ASCII spaces on non-empty terms and
        sums both `" " + term` and `term` so callers never silently drop bare or
        leading-space BPE tokens by querying `query_cache` directly.
        Returns `None` if no variant is cached, or if `require_all_variants=True`
        and any required variant is missing.
        """
        spec = self._spec_for(index_id)
        norm_term = "" if term == "" else term.lstrip(" ")
        variants = format_single_variants(norm_term, spec.tokenizer_family)
        breakdown: dict[str, dict[str, Any]] = {}
        total = 0
        any_approx = False
        missing: list[str] = []
        for label, q in variants:
            res = self.get(spec.index_id, "count", q)
            if res is None:
                missing.append(label)
                continue
            if "count" not in res:
                raise ValueError(f"Cached Infini-gram response for {index_id}/{q!r} is missing 'count'")
            cnt = int(res["count"])
            approx = bool(res.get("approx", False))
            total += cnt
            any_approx = any_approx or approx
            breakdown[label] = {
                "query": q,
                "count": cnt,
                "approx": approx,
                "tokens": res.get("tokens", []),
            }
        if not breakdown or (require_all_variants and missing):
            return None
        return {
            "term": norm_term,
            "count": total,
            "approx": any_approx,
            "tokenizer_family": spec.tokenizer_family,
            "variants": breakdown,
            "missing_variants": missing,
        }

    def count_cooccurrence_offline(
        self,
        index_id: str,
        left_terms: list[str],
        right_terms: list[str],
    ) -> dict[str, Any] | None:
        """Read a cached 2-clause CNF co-occurrence count offline."""
        spec = self._spec_for(index_id)
        query_text = format_cnf_query(left_terms, right_terms, spec.tokenizer_family)
        res = self.get(spec.index_id, "count_cnf", query_text)
        if res is None:
            return None
        if "count" not in res:
            raise ValueError(f"Cached Infini-gram response for {index_id}/{query_text!r} is missing 'count'")
        return {
            "query": query_text,
            "count": int(res["count"]),
            "approx": bool(res.get("approx", False)),
            "tokens": res.get("tokens", []),
        }

    def put(
        self,
        index_id: str,
        query_kind: str,
        query_text: str,
        status_code: int,
        payload: dict[str, Any],
    ) -> None:
        if self.read_only:
            raise RuntimeError(f"Cannot write to read-only Infini-gram cache: {self.path}")
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._con.execute(
                """
                INSERT OR REPLACE INTO query_cache
                (index_id, query_kind, query_text, status_code, response_json, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (index_id, query_kind, query_text, status_code, json.dumps(payload, ensure_ascii=False), ts),
            )
            self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()


class InfiniGramError(RuntimeError):
    """Raised when an Infini-gram request fails after all retries."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class InfiniGramClient:
    """Resumable Infini-gram API client with retry/backoff and tokenizer-aware helpers."""

    def __init__(
        self,
        cache: SQLiteQueryCache | None = None,
        transport: TransportFn = default_transport,
        timeout: float = 25.0,
        max_retries: int = 4,
        backoff_base: float = 0.8,
        sleep_fn: Callable[[float], None] = time.sleep,
        min_interval_sec: float = 0.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cache = cache
        self.transport = transport
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.sleep_fn = sleep_fn
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.clock_fn = clock_fn
        self._stats_lock = threading.Lock()
        self._pace_lock = threading.Lock()
        self._next_allowed_at = 0.0
        self.cache_hits = 0
        self.live_requests = 0

    def _pace(self) -> None:
        if self.min_interval_sec <= 0.0:
            return
        with self._pace_lock:
            now = self.clock_fn()
            wait = self._next_allowed_at - now
            if wait > 0.0:
                self.sleep_fn(wait)
                now = self.clock_fn()
            self._next_allowed_at = now + self.min_interval_sec

    def _raw_query(self, spec: IndexSpec, query_kind: str, query_text: str) -> dict[str, Any]:
        if self.cache is not None:
            cached = self.cache.get(spec.index_id, query_kind, query_text)
            if cached is not None:
                with self._stats_lock:
                    self.cache_hits += 1
                return cached
        url, payload = build_request(spec, query_kind, query_text)
        data = self._send_with_retries(spec, url, payload)
        if self.cache is not None:
            self.cache.put(spec.index_id, query_kind, query_text, 200, data)
        return data

    def _send_with_retries(self, spec: IndexSpec, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        last_status: int | None = None
        last_err = ""
        for attempt in range(self.max_retries):
            self._pace()
            with self._stats_lock:
                self.live_requests += 1
            try:
                resp = self.transport(url, payload, self.timeout)
            except Exception as exc:
                last_status, last_err = None, str(exc)
            else:
                if resp.status == 200:
                    return json.loads(resp.body)
                last_status, last_err = resp.status, resp.body[:240]
                if resp.status not in RETRYABLE_STATUSES:
                    raise InfiniGramError(f"{spec.index_id} HTTP {resp.status}: {last_err}", resp.status)
            if attempt + 1 < self.max_retries:
                self.sleep_fn(self.backoff_base * (2**attempt))
        raise InfiniGramError(
            f"{spec.index_id} failed after {self.max_retries} attempts (status={last_status}): {last_err}",
            last_status,
        )

    def check_health(self, index_id: str, probe_query: str = "Pikachu") -> dict[str, Any]:
        """Verify that a hosted index responds with HTTP 200 and return its total token count."""
        spec = INDEX_SPECS[index_id]
        try:
            total_res = self._raw_query(spec, "count", "")
            sample_q = f" {probe_query}" if spec.tokenizer_family == "dolma2" else probe_query
            sample_res = self._raw_query(spec, "count", sample_q)
        except InfiniGramError as exc:
            return {
                "index_id": index_id,
                "reader_name": spec.reader_name,
                "status": f"unavailable_{exc.status_code}" if exc.status_code else "unavailable_error",
                "error": str(exc),
                "total_tokens": None,
            }
        return {
            "index_id": index_id,
            "reader_name": spec.reader_name,
            "status": "ok",
            "total_tokens": int(total_res["count"]),
            "probe_query": sample_q,
            "probe_count": int(sample_res["count"]),
        }

    def count_term(self, index_id: str, term: str) -> dict[str, Any]:
        """Count a single literal term, returning tokenizer-appropriate variant breakdowns."""
        spec = INDEX_SPECS[index_id]
        variants = format_single_variants(term, spec.tokenizer_family)
        breakdown: dict[str, dict[str, Any]] = {}
        total = 0
        any_approx = False
        for label, q in variants:
            res = self._raw_query(spec, "count", q)
            cnt = int(res["count"])
            approx = bool(res.get("approx", False))
            total += cnt
            any_approx = any_approx or approx
            breakdown[label] = {
                "query": q,
                "count": cnt,
                "approx": approx,
                "tokens": res.get("tokens", []),
            }
        return {
            "term": term,
            "count": total,
            "approx": any_approx,
            "tokenizer_family": spec.tokenizer_family,
            "variants": breakdown,
        }

    def count_cooccurrence(
        self,
        index_id: str,
        left_terms: list[str],
        right_terms: list[str],
    ) -> dict[str, Any]:
        """Count CNF co-occurrences between left_terms and right_terms on one index."""
        spec = INDEX_SPECS[index_id]
        query_text = format_cnf_query(left_terms, right_terms, spec.tokenizer_family)
        res = self._raw_query(spec, "count_cnf", query_text)
        return {
            "query": query_text,
            "count": int(res["count"]),
            "approx": bool(res.get("approx", False)),
            "tokens": res.get("tokens", []),
        }

    MAX_CNF_CLAUSES = 4

    def count_cnf_clauses(
        self,
        index_id: str,
        clauses: list[list[str]],
    ) -> dict[str, Any]:
        """Count multi-clause CNF `AND` co-occurrences on one index (2 to 4 clauses)."""
        if len(clauses) < 2 or len(clauses) > self.MAX_CNF_CLAUSES or any(not c for c in clauses):
            raise ValueError(f"clauses must contain 2 to {self.MAX_CNF_CLAUSES} non-empty term lists.")
        spec = INDEX_SPECS[index_id]
        if spec.tokenizer_family == "llama2":
            parts = [" OR ".join(t.strip() for t in c) for c in clauses]
        else:
            parts = [_dolma2_clause(c) for c in clauses]
        query_text = " AND ".join(parts)
        res = self._raw_query(spec, "count_cnf", query_text)
        if "count" not in res:
            raise InfiniGramError(f"{index_id} count_cnf returned no count for {query_text!r}: {res}")
        return {
            "query": query_text,
            "count": int(res["count"]),
            "approx": bool(res.get("approx", False)),
            "tokens": res.get("tokens", []),
        }

    def attribute_spans(
        self,
        index_id: str,
        response: str,
        *,
        prompt: str = "",
        delimiters: list[str] | tuple[str, ...] = ("\n",),
        mode_tag: str = "line",
        allow_spans_with_partial_words: bool = False,
        minimum_span_length: int = 8,
        maximum_frequency: int = 1_000_000,
        maximum_span_density: float = 1.0,
        span_ranking_method: str = "length",
        maximum_context_length: int = 250,
        maximum_documents_per_span: int = 3,
    ) -> dict[str, Any]:
        """Run OLMoTrace verbatim span attribution (`/attribution`) on a Skiff index."""
        spec = INDEX_SPECS[index_id]
        if spec.protocol != "skiff":
            raise ValueError(f"OLMoTrace /attribution requires a Skiff index, not {spec.index_id!r}")
        cache_kind = f"attribution:{mode_tag}:min{minimum_span_length}:f{maximum_frequency}:d{maximum_documents_per_span}"
        cache_key = response if not prompt else f"{prompt}\u0000{response}"
        if self.cache is not None:
            cached = self.cache.get(spec.index_id, cache_kind, cache_key)
            if cached is not None:
                with self._stats_lock:
                    self.cache_hits += 1
                return cached
        url = f"{spec.endpoint.rstrip('/')}/attribution"
        payload = {
            "prompt": prompt,
            "response": response,
            "delimiters": list(delimiters),
            "allow_spans_with_partial_words": bool(allow_spans_with_partial_words),
            "minimum_span_length": int(minimum_span_length),
            "maximum_frequency": int(maximum_frequency),
            "maximum_span_density": float(maximum_span_density),
            "span_ranking_method": str(span_ranking_method),
            "maximum_context_length": int(maximum_context_length),
            "maximum_documents_per_span": int(maximum_documents_per_span),
        }
        data = self._send_with_retries(spec, url, payload)
        if self.cache is not None:
            self.cache.put(spec.index_id, cache_kind, cache_key, 200, data)
        return data
