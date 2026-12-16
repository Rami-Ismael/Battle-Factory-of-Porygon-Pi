"""Measure each decision model's real context window and option limit with smoke calls.

Probes decision models over OpenRouter's general-availability Decisions endpoint
(`POST /api/v1/decisions`), native TypeSafe Jev (`POST /v1/systemone`), and OpenRouter
Chat Completions (`POST /api/v1/chat/completions`) while enforcing a strict pre-request
spend cap.
"""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

import jev_fill
import jev_species
import mask_paste

DEFAULT_HELDOUT_LOG = Path.home() / 'vgc-data/jev/heldout-calls.jsonl'
LONGEST_JEV_LINE = 2465
SAMPLE_TEAM_BLOCK = (
    'Incineroar @ Sitrus Berry\n'
    'Ability: Intimidate\n'
    'Level: 50\n'
    'Careful Nature\n'
    '- Fake Out\n'
    '- Flare Blitz\n'
    '- Knock Off\n'
    '- Parting Shot\n\n'
)
SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r'sk-or-v1-[A-Za-z0-9_-]+'), '<redacted-openrouter-key>'),
    (re.compile(r'apikey_[A-Za-z0-9_-]+'), '<redacted-typesafe-key>'),
    (re.compile(r'AIza[0-9A-Za-z_-]{20,}'), '<redacted-google-key>'),
    (re.compile(r'Bearer\s+[A-Za-z0-9._-]+'), 'Bearer <redacted>'),
    (re.compile(r'\b(?:gen-dec|gen|req)-[A-Za-z0-9_-]+\b'), '<request-id>'),
    (re.compile(r'\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b', re.IGNORECASE), '<request-id>'),
)
ERROR_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('options_limit', ('option', 'choice', 'criteria', '255', 'too many', 'maxitems')),
    ('context_limit', ('context', 'token', 'max_length', 'max_len', 'length', 'too long', 'exceeds maximum')),
    ('bytes_limit', ('byte', 'kib', 'mib', 'payload', 'body too large', 'entity too large', 'size limit')),
    ('route_unsupported', ('not supported', 'unsupported', 'modalit', 'no endpoints', 'invalid model')),
    ('rate_limit', ('rate limit', 'too many requests')),
    ('quota', ('credit', 'quota', 'insufficient', 'billing', 'payment')),
)


class BudgetExceeded(RuntimeError):
    """Raised before sending a probe whose worst-case cost would exceed the spend cap."""


class SpendReservation(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    amount_usd: float


class ChoiceProbe(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    question_key: str
    state: Any
    instructions: str
    criteria: dict[str, Any]
    canonical_sha256: str | None = None


class SpendGuard:
    """Tracks reserved and settled spend against a hard dollar cap."""

    def __init__(self, cap_usd: float) -> None:
        if cap_usd < 0:
            raise ValueError('cap_usd must be non-negative')
        self.cap_usd = cap_usd
        self.spent_usd = 0.0
        self.reserved_usd = 0.0

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.cap_usd - self.spent_usd - self.reserved_usd)

    def reserve(self, worst_case_usd: float) -> SpendReservation:
        if worst_case_usd < 0:
            raise ValueError('worst_case_usd must be non-negative')
        if self.spent_usd + self.reserved_usd + worst_case_usd > self.cap_usd + 1e-12:
            raise BudgetExceeded(
                f'probe worst-case ${worst_case_usd:.4f} exceeds remaining budget '
                f'${self.remaining_usd:.4f} (cap ${self.cap_usd:.4f})'
            )
        self.reserved_usd += worst_case_usd
        return SpendReservation(amount_usd=worst_case_usd)

    def settle(self, reservation: SpendReservation, actual_usd: float | None) -> None:
        self.reserved_usd = max(0.0, self.reserved_usd - reservation.amount_usd)
        charged = reservation.amount_usd if actual_usd is None else max(0.0, actual_usd)
        self.spent_usd += charged

    def record_settled(self, amount_usd: float) -> None:
        """Fold settled spend from a child per-model guard into this parent guard."""
        if amount_usd < 0:
            raise ValueError('amount_usd must be non-negative')
        self.spent_usd += amount_usd


def build_option_probe(option_count: int) -> ChoiceProbe:
    """Build a deterministic option-limit probe matching the preregistered Clef schema."""
    if option_count < 1:
        raise ValueError('option_count must be positive')
    criteria = {f'o{i:04d}': 'x' for i in range(option_count)}
    return ChoiceProbe(
        question_key='pick',
        state='Pick the first option.',
        instructions='Pick the first option.',
        criteria=criteria,
    )


def build_context_probe(target_chars: int, tail_choice: str = 'o0001') -> ChoiceProbe:
    """Build a deterministic team-block context probe with begin and tail markers."""
    header = 'BEGIN_MARKER: o0000\n\n'
    footer = f'\nTAIL_MARKER: {tail_choice}\n'
    body_budget = max(0, target_chars - len(header) - len(footer))
    blocks: list[str] = []
    used = 0
    idx = 0
    while used < body_budget:
        block = f'Team #{idx:05d}\n{SAMPLE_TEAM_BLOCK}'
        remaining = body_budget - used
        blocks.append(block[:remaining])
        used += min(len(block), remaining)
        idx += 1
    state = f'{header}{"".join(blocks)}{footer}'
    return ChoiceProbe(
        question_key='pick',
        state=state,
        instructions='Pick the option named in TAIL_MARKER at the end of the state.',
        criteria={'o0000': 'Option o0000', 'o0001': 'Option o0001'},
    )


def _read_jsonl_line(path: Path, line_number: int) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        for idx, line in enumerate(handle, 1):
            if idx == line_number:
                return json.loads(line)
    raise ValueError(f'{path} has fewer than {line_number} lines')


def reconstruct_longest_jev_fixture(
    log_path: Path = DEFAULT_HELDOUT_LOG,
    line_number: int = LONGEST_JEV_LINE,
) -> ChoiceProbe:
    """Reconstruct the longest historical Jev baseline question from heldout logs."""
    row = _read_jsonl_line(log_path, line_number)
    q_key = next(iter(row['questions']))
    q_info = row['questions'][q_key]
    meta = jev_fill.meta_pastes()
    state = {
        'format': mask_paste.FORMAT_NAME,
        'rules': mask_paste.RULES,
        'meta': meta,
        'team': row['team'],
        'asking_about': row['asking_about'],
    }
    criteria = {name: jev_species.species_text(name) for name in q_info['options']}
    probe = ChoiceProbe(
        question_key=q_key,
        state=state,
        instructions=q_info['instructions'],
        criteria=criteria,
    )
    canon = json.dumps(_build_choice_payload(probe), sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canon.encode('utf-8')).hexdigest()
    return probe.model_copy(update={'canonical_sha256': digest})


def _check_probabilities(
    probabilities: dict[str, float],
    offered_set: set[str],
    sum_tol: float,
) -> list[str]:
    issues: list[str] = []
    prob_keys = set(probabilities)
    if prob_keys != offered_set:
        missing = len(offered_set - prob_keys)
        extra = len(prob_keys - offered_set)
        issues.append(f'probability key mismatch (missing={missing}, extra={extra})')
    values = list(probabilities.values())
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0 for v in values):
        issues.append('probabilities contain non-finite or negative value')
    elif values and abs(sum(values) - 1.0) > sum_tol:
        issues.append(f'probabilities sum to {sum(values):.6f}, outside 1±{sum_tol}')
    return issues


def validate_choice_answer(
    choice: str | None,
    probabilities: dict[str, float] | None,
    offered: Sequence[str],
    sum_tol: float = 0.02,
) -> tuple[bool, list[str]]:
    """Verify offered-set membership and probability distribution sanity."""
    offered_set = set(offered)
    issues: list[str] = []
    if not choice or choice not in offered_set:
        issues.append(f'choice {choice!r} was not offered')
    if probabilities is not None:
        issues.extend(_check_probabilities(probabilities, offered_set, sum_tol))
    return len(issues) == 0, issues


def scrub_error_text(text: str, max_len: int = 300) -> str:
    """Remove secrets and request identifiers from error text before logging."""
    cleaned = ' '.join(text.split())
    for pattern, repl in SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned[:max_len]


def classify_error(status_code: int | None, message: str) -> str:
    """Classify an HTTP or client error into a preregistered failure category."""
    low = message.lower()
    if status_code in (401, 403):
        return 'auth'
    if status_code == 402:
        return 'quota'
    if status_code == 429:
        return 'rate_limit'
    for category, needles in ERROR_RULES:
        if any(needle in low for needle in needles):
            return category
    if status_code == 413:
        return 'bytes_limit'
    if status_code is not None and status_code >= 500:
        return 'provider_error'
    return 'transport' if status_code is None else 'schema_or_other'


RouteKind = Literal['openrouter_decisions', 'typesafe_native']


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    name: str
    route: RouteKind
    model_id: str
    provider_tag: str
    price_per_million_input: float
    advertised_context: int


class ChatCompatResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    model_id: str
    provider_tag: str
    status_code: int | None = None
    ok: bool
    returned_model: str | None = None
    usage: dict[str, Any] | None = None
    error: str | None = None
    latency_s: float | None = None


class ProbeOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    ok: bool
    status_code: int | None = None
    returned_model: str | None = None
    provider_name: str | None = None
    choice: str | None = None
    probabilities: dict[str, float] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    request_bytes: int = 0
    option_count: int = 0
    valid_response: bool = False
    validation_issues: list[str] = Field(default_factory=list)
    error_category: str | None = None
    error_message: str | None = None
    latency_s: float | None = None


class OptionLimitResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    max_accepted_options: int | None = None
    first_rejected_options: int | None = None
    first_rejected_category: str | None = None
    first_rejected_error: str | None = None
    exact_boundary: bool = False
    stopped_reason: str = 'complete'
    probes: list[ProbeOutcome] = Field(default_factory=list)


class ContextLimitResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    max_accepted_tokens: int | None = None
    max_accepted_bytes: int | None = None
    first_rejected_est_tokens: int | None = None
    first_rejected_bytes: int | None = None
    first_rejected_category: str | None = None
    first_rejected_error: str | None = None
    silent_truncation: bool = False
    tail_marker_matched: bool | None = None
    bytes_per_token: float | None = None
    stopped_reason: str = 'complete'
    probes: list[ProbeOutcome] = Field(default_factory=list)


class ModelSmokeReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    spec: ModelSpec
    utc_time: str
    returned_model: str | None = None
    returned_provider: str | None = None
    returns_probabilities: bool | None = None
    option_result: OptionLimitResult
    jev_longest_outcome: ProbeOutcome | None = None
    jev_longest_sanitized_key_outcome: ProbeOutcome | None = None
    context_result: ContextLimitResult
    context_result_initial: ContextLimitResult | None = None
    typesafe_header_mode: str | None = None
    total_cost_usd: float = 0.0


class SmokeRunArtifact(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    utc_date: str
    cap_usd: float
    openrouter_billed_usd: float | None = None
    typesafe_native_estimated_usd: float | None = None
    total_estimated_usd: float
    jev_fixture_sha256: str | None = None
    chat_compat_checks: list[ChatCompatResult] = Field(default_factory=list)
    client_metadata: dict[str, str] = Field(default_factory=dict)
    reports: list[ModelSmokeReport] = Field(default_factory=list)


class ProbeClient(Protocol):
    def send(self, spec: ModelSpec, probe: ChoiceProbe) -> ProbeOutcome:
        ...


OPENROUTER_DECISIONS_URL = 'https://openrouter.ai/api/v1/decisions'
OPENROUTER_CHAT_URL = 'https://openrouter.ai/api/v1/chat/completions'
TYPESAFE_URL = 'https://api.typesafe.ai/v1/systemone'

DEFAULT_ROSTER: tuple[ModelSpec, ...] = (
    ModelSpec(
        name='Liquid d1.3 Ultra',
        route='openrouter_decisions',
        model_id='liquid/d1.3-ultra',
        provider_tag='liquid',
        price_per_million_input=0.042,
        advertised_context=65_536,
    ),
    ModelSpec(
        name='Mammoth 1',
        route='openrouter_decisions',
        model_id='baseten/mammoth-1',
        provider_tag='baseten',
        price_per_million_input=0.10,
        advertised_context=16_384,
    ),
    ModelSpec(
        name='Cloudflare Clef',
        route='openrouter_decisions',
        model_id='cloudflare/clef',
        provider_tag='cloudflare',
        price_per_million_input=0.24,
        advertised_context=65_536,
    ),
    ModelSpec(
        name='GPT-6 Luna',
        route='openrouter_decisions',
        model_id='openai/gpt-6-luna-decisions',
        provider_tag='openai',
        price_per_million_input=0.10,
        advertised_context=1_050_000,
    ),
    ModelSpec(
        name='Gemini Decision 1',
        route='openrouter_decisions',
        model_id='google/gemini-decision-1',
        provider_tag='google-ai-studio',
        price_per_million_input=0.10,
        advertised_context=262_144,
    ),
    ModelSpec(
        name='Microsoft Decision 1.1',
        route='openrouter_decisions',
        model_id='microsoft/microsoft-decision-1.1',
        provider_tag='azure',
        price_per_million_input=0.042,
        advertised_context=32_768,
    ),
    ModelSpec(
        name='TypeSafe Jev 1.14 (OpenRouter)',
        route='openrouter_decisions',
        model_id='typesafe/jev-1.14',
        provider_tag='typesafe',
        price_per_million_input=0.042,
        advertised_context=262_144,
    ),
    ModelSpec(
        name='PPLX Decider v1.2',
        route='openrouter_decisions',
        model_id='perplexity/pplx-decider-v1.2',
        provider_tag='perplexity',
        price_per_million_input=0.02,
        advertised_context=262_144,
    ),
    ModelSpec(
        name='TypeSafe Jev 1.14 (Native)',
        route='typesafe_native',
        model_id='jev-1.14.0',
        provider_tag='typesafe',
        price_per_million_input=0.042,
        advertised_context=32_768,
    ),
)


def _clamp_bpt(bpt: float) -> float:
    return max(1.5, min(6.0, bpt))


def _build_choice_payload(probe: ChoiceProbe) -> dict[str, Any]:
    return {
        'state': probe.state,
        'questions': {
            probe.question_key: {
                'type': 'choice',
                'instructions': probe.instructions,
                'criteria': probe.criteria,
            }
        },
    }


def payload_utf8_bytes(probe: ChoiceProbe) -> int:
    return len(json.dumps(_build_choice_payload(probe), ensure_ascii=False).encode('utf-8'))


def estimate_worst_case_usd(spec: ModelSpec, probe: ChoiceProbe) -> float:
    raw_bytes = payload_utf8_bytes(probe)
    est_tokens = max(256, int(raw_bytes / 2.2))
    return (est_tokens * spec.price_per_million_input / 1_000_000.0) * 1.15


def send_with_budget(
    spec: ModelSpec,
    probe: ChoiceProbe,
    client: ProbeClient,
    guard: SpendGuard,
) -> ProbeOutcome:
    worst_case = estimate_worst_case_usd(spec, probe)
    reservation = guard.reserve(worst_case)
    try:
        outcome = client.send(spec, probe)
    except Exception:
        guard.settle(reservation, actual_usd=None)
        raise
    settled = outcome.cost_usd
    if settled is None and not outcome.ok and outcome.status_code is not None and 400 <= outcome.status_code < 500:
        settled = 0.0
    elif settled is None and outcome.ok and outcome.input_tokens is not None:
        settled = outcome.input_tokens * spec.price_per_million_input / 1_000_000.0
    guard.settle(reservation, actual_usd=settled)
    return outcome


def _bisect_options(
    spec: ModelSpec,
    client: ProbeClient,
    guard: SpendGuard,
    lo: int,
    hi: int,
    first_fail: ProbeOutcome,
    probes: list[ProbeOutcome],
) -> tuple[int, int, ProbeOutcome, str]:
    stopped = 'complete'
    while hi - lo > 1:
        mid = (lo + hi) // 2
        try:
            outcome = send_with_budget(spec, build_option_probe(mid), client, guard)
        except BudgetExceeded:
            stopped = 'budget'
            break
        probes.append(outcome)
        if outcome.ok:
            lo = mid
        else:
            hi, first_fail = mid, outcome
    return lo, hi, first_fail, stopped


def measure_option_limit(
    spec: ModelSpec,
    client: ProbeClient,
    guard: SpendGuard,
    max_options: int = 1024,
) -> OptionLimitResult:
    """Measure a model's option limit using fixed-width deterministic choice probes."""
    ladder = [n for n in (2, 50, 100, 255, 256, 347, 512, 768, 1024) if n <= max_options]
    probes: list[ProbeOutcome] = []
    last_ok: int | None = None
    first_fail_n: int | None = None
    first_fail: ProbeOutcome | None = None
    stopped = 'complete'

    for count in ladder:
        try:
            outcome = send_with_budget(spec, build_option_probe(count), client, guard)
        except BudgetExceeded:
            stopped = 'budget'
            break
        probes.append(outcome)
        if outcome.ok:
            last_ok = count
            continue
        first_fail_n, first_fail = count, outcome
        break

    if last_ok is not None and first_fail_n is not None and first_fail is not None:
        last_ok, first_fail_n, first_fail, stopped = _bisect_options(
            spec, client, guard, last_ok, first_fail_n, first_fail, probes
        )
    exact = last_ok is not None and first_fail_n is not None and first_fail_n == last_ok + 1
    return OptionLimitResult(
        max_accepted_options=last_ok,
        first_rejected_options=first_fail_n,
        first_rejected_category=first_fail.error_category if first_fail else None,
        first_rejected_error=first_fail.error_message if first_fail else None,
        exact_boundary=exact,
        stopped_reason=stopped,
        probes=probes,
    )


def _is_silently_truncated(outcome: ProbeOutcome, expected_tokens: float) -> bool:
    if not outcome.ok or outcome.input_tokens is None or expected_tokens < 2_000:
        return False
    return outcome.input_tokens < 0.88 * expected_tokens


def _context_targets(spec: ModelSpec, bytes_per_token: float) -> list[int]:
    cap = spec.advertised_context
    if cap >= 400_000:
        raw_tokens = [45_000, 80_000, 260_000, 600_000, int(cap * 0.95), int(cap * 1.15)]
    else:
        raw_tokens = [int(cap * 0.90), int(cap * 1.20)]
    return [max(2_000, int(t * bytes_per_token)) for t in raw_tokens]


def _step_down_for_pass(
    spec: ModelSpec,
    client: ProbeClient,
    guard: SpendGuard,
    lo_chars: int,
    hi_chars: int,
    first_fail: ProbeOutcome,
    probes: list[ProbeOutcome],
) -> tuple[int, int, ProbeOutcome, ProbeOutcome | None, str]:
    best_ok: ProbeOutcome | None = None
    stopped = 'complete'
    cur = hi_chars // 2
    while cur > lo_chars * 2:
        try:
            outcome = send_with_budget(spec, build_context_probe(cur), client, guard)
        except BudgetExceeded:
            stopped = 'budget'
            break
        probes.append(outcome)
        if outcome.ok:
            return cur, hi_chars, first_fail, outcome, stopped
        hi_chars, first_fail = cur, outcome
        cur //= 2
    return lo_chars, hi_chars, first_fail, best_ok, stopped


def _bisect_context(
    spec: ModelSpec,
    client: ProbeClient,
    guard: SpendGuard,
    lo_chars: int,
    hi_chars: int,
    best_ok: ProbeOutcome,
    first_fail: ProbeOutcome,
    probes: list[ProbeOutcome],
    max_steps: int = 4,
) -> tuple[ProbeOutcome, int, ProbeOutcome, str]:
    stopped = 'complete'
    for _ in range(max_steps):
        if hi_chars - lo_chars <= max(2_000, int(lo_chars * 0.03)):
            break
        mid = (lo_chars + hi_chars) // 2
        try:
            outcome = send_with_budget(spec, build_context_probe(mid), client, guard)
        except BudgetExceeded:
            stopped = 'budget'
            break
        probes.append(outcome)
        if outcome.ok:
            lo_chars, best_ok = mid, outcome
        else:
            hi_chars, first_fail = mid, outcome
    return best_ok, hi_chars, first_fail, stopped


def _calibrate_context_probe(
    spec: ModelSpec,
    client: ProbeClient,
    guard: SpendGuard,
) -> tuple[list[ProbeOutcome], ProbeOutcome | None, float, float, str]:
    cal_probes: list[ProbeOutcome] = []
    try:
        p1 = send_with_budget(spec, build_context_probe(2_000), client, guard)
    except BudgetExceeded:
        return cal_probes, None, 4.0, 0.0, 'budget'
    cal_probes.append(p1)
    if not p1.ok:
        return cal_probes, p1, 4.0, 0.0, 'calibration_failed'
    try:
        p2 = send_with_budget(spec, build_context_probe(10_000), client, guard)
    except BudgetExceeded:
        bpt = (p1.request_bytes / p1.input_tokens) if p1.input_tokens else 4.0
        return cal_probes, p1, _clamp_bpt(bpt), 0.0, 'budget'
    cal_probes.append(p2)
    if not p2.ok:
        bpt = (p1.request_bytes / p1.input_tokens) if p1.input_tokens else 4.0
        return cal_probes, p1, _clamp_bpt(bpt), 0.0, 'ok'
    if p1.input_tokens and p2.input_tokens and p2.input_tokens > p1.input_tokens:
        bpt = _clamp_bpt((p2.request_bytes - p1.request_bytes) / (p2.input_tokens - p1.input_tokens))
        overhead = max(0.0, p1.input_tokens - p1.request_bytes / bpt)
        return cal_probes, p2, bpt, overhead, 'ok'
    bpt = (p2.request_bytes / p2.input_tokens) if p2.input_tokens else 4.0
    return cal_probes, p2, _clamp_bpt(bpt), 0.0, 'ok'


def _bracket_context(
    spec: ModelSpec,
    client: ProbeClient,
    guard: SpendGuard,
    cal: ProbeOutcome,
    bpt: float,
    overhead: float,
    probes: list[ProbeOutcome],
) -> tuple[int, ProbeOutcome, int | None, ProbeOutcome | None, bool, float, str]:
    lo_chars, best_ok = cal.request_bytes, cal
    hi_chars: int | None = None
    first_fail: ProbeOutcome | None = None
    silent_trunc = False
    stopped = 'complete'
    for target_chars in _context_targets(spec, bpt):
        if target_chars <= lo_chars:
            continue
        try:
            outcome = send_with_budget(spec, build_context_probe(target_chars), client, guard)
        except BudgetExceeded:
            stopped = 'budget'
            break
        probes.append(outcome)
        if not outcome.ok:
            hi_chars, first_fail = target_chars, outcome
            break
        expected = overhead + outcome.request_bytes / bpt
        if _is_silently_truncated(outcome, expected):
            return lo_chars, outcome, None, None, True, bpt, stopped
        lo_chars, best_ok = target_chars, outcome
        if outcome.input_tokens and outcome.input_tokens > overhead:
            bpt = _clamp_bpt(outcome.request_bytes / (outcome.input_tokens - overhead))
    return lo_chars, best_ok, hi_chars, first_fail, silent_trunc, bpt, stopped


def measure_context_limit(
    spec: ModelSpec,
    client: ProbeClient,
    guard: SpendGuard,
    bisect_steps: int = 4,
) -> ContextLimitResult:
    """Measure a model's real context limit and detect hard rejection vs silent truncation."""
    probes, cal, bpt, overhead, status = _calibrate_context_probe(spec, client, guard)
    if cal is None or not cal.ok:
        return ContextLimitResult(
            first_rejected_bytes=cal.request_bytes if cal else None,
            first_rejected_category=cal.error_category if cal else None,
            first_rejected_error=cal.error_message if cal else None,
            stopped_reason=status,
            probes=probes,
        )

    lo_chars, best_ok, hi_chars, first_fail, silent_trunc, bpt, stopped = _bracket_context(
        spec, client, guard, cal, bpt, overhead, probes
    )
    if hi_chars is not None and first_fail is not None and not silent_trunc:
        if lo_chars == cal.request_bytes:
            lo_chars, hi_chars, first_fail, stepped_ok, stopped = _step_down_for_pass(
                spec, client, guard, lo_chars, hi_chars, first_fail, probes
            )
            best_ok = stepped_ok or best_ok
        if stopped == 'complete':
            best_ok, hi_chars, first_fail, stopped = _bisect_context(
                spec, client, guard, lo_chars, hi_chars, best_ok, first_fail, probes, bisect_steps
            )

    rej_est = round(overhead + first_fail.request_bytes / bpt) if first_fail else None
    return ContextLimitResult(
        max_accepted_tokens=best_ok.input_tokens,
        max_accepted_bytes=best_ok.request_bytes,
        first_rejected_est_tokens=rej_est,
        first_rejected_bytes=first_fail.request_bytes if first_fail else None,
        first_rejected_category=first_fail.error_category if first_fail else None,
        first_rejected_error=first_fail.error_message if first_fail else None,
        silent_truncation=silent_trunc,
        tail_marker_matched=(best_ok.choice == 'o0001') if best_ok.choice else None,
        bytes_per_token=round(bpt, 3),
        stopped_reason=stopped,
        probes=probes,
    )


def run_model_smoke(
    spec: ModelSpec,
    client: ProbeClient,
    guard: SpendGuard,
    jev_fixture: ChoiceProbe | None = None,
    max_options: int = 1024,
    skip_options: bool = False,
    skip_context: bool = False,
) -> ModelSmokeReport:
    """Run option-limit, longest-Jev-question, and context-limit smoke probes for one model."""
    start_spent = guard.spent_usd
    opt_res = (
        OptionLimitResult(stopped_reason='skipped')
        if skip_options
        else measure_option_limit(spec, client, guard, max_options=max_options)
    )
    can_continue = skip_options or opt_res.max_accepted_options is not None
    jev_out: ProbeOutcome | None = None
    if jev_fixture is not None and can_continue:
        try:
            jev_out = send_with_budget(spec, jev_fixture, client, guard)
        except BudgetExceeded:
            jev_out = None
    if skip_context:
        ctx_res = ContextLimitResult(stopped_reason='skipped')
    elif can_continue:
        ctx_res = measure_context_limit(spec, client, guard)
    else:
        ctx_res = ContextLimitResult(stopped_reason='skipped_after_canary_failure')
    all_ok = [p for p in [*opt_res.probes, *([jev_out] if jev_out else []), *ctx_res.probes] if p.ok]
    first_ok = all_ok[0] if all_ok else None
    return ModelSmokeReport(
        spec=spec,
        utc_time=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        returned_model=first_ok.returned_model if first_ok else None,
        returned_provider=first_ok.provider_name if first_ok else None,
        returns_probabilities=(first_ok.probabilities is not None) if first_ok else None,
        option_result=opt_res,
        jev_longest_outcome=jev_out,
        context_result=ctx_res,
        total_cost_usd=round(guard.spent_usd - start_spent, 6),
    )


def _post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float = 120.0,
) -> tuple[int | None, dict[str, Any] | None, str, float]:
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers=headers, method='POST')
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode('utf-8', errors='replace')
            elapsed = time.monotonic() - started
            return resp.status, json.loads(raw), raw, elapsed
    except urllib.error.HTTPError as err:
        raw = err.read().decode('utf-8', errors='replace')
        return err.code, None, raw, time.monotonic() - started
    except Exception as err:
        return None, None, f'{type(err).__name__}: {err}', time.monotonic() - started


def _extract_error_message(raw_text: str) -> str:
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            err = parsed.get('error', parsed)
            if isinstance(err, dict):
                parts = [str(err.get('message', '')), str((err.get('metadata') or {}).get('raw', ''))]
                joined = ' | '.join(p for p in parts if p)
                if joined:
                    return scrub_error_text(joined)
            return scrub_error_text(str(err))
    except Exception:
        pass
    return scrub_error_text(raw_text)


def _parse_decision_response(
    spec: ModelSpec,
    probe: ChoiceProbe,
    status: int | None,
    body: dict[str, Any] | None,
    raw: str,
    elapsed: float,
    req_bytes: int,
    default_provider: str | None = None,
) -> ProbeOutcome:
    if status != 200 or not isinstance(body, dict):
        msg = _extract_error_message(raw)
        return ProbeOutcome(
            ok=False,
            status_code=status,
            error_category=classify_error(status, msg),
            error_message=msg,
            request_bytes=req_bytes,
            option_count=len(probe.criteria),
            latency_s=round(elapsed, 3),
        )
    ans = (body.get('answers') or {}).get(probe.question_key) or {}
    usage = body.get('usage') or {}
    choice = ans.get('choice')
    probs = ans.get('probabilities')
    in_tok = usage.get('input_tokens')
    cost = usage.get('cost')
    if cost is None and in_tok is not None:
        cost = in_tok * spec.price_per_million_input / 1_000_000.0
    valid, issues = validate_choice_answer(choice, probs, list(probe.criteria))
    return ProbeOutcome(
        ok=valid,
        status_code=status,
        returned_model=body.get('model'),
        provider_name=body.get('provider') or default_provider,
        choice=choice,
        probabilities=probs,
        input_tokens=in_tok,
        output_tokens=usage.get('output_tokens'),
        cost_usd=cost,
        request_bytes=req_bytes,
        option_count=len(probe.criteria),
        valid_response=valid,
        validation_issues=issues,
        error_category=None if valid else 'invalid_response',
        error_message=None if valid else '; '.join(issues),
        latency_s=round(elapsed, 3),
    )


def _send_decision_http(
    url: str,
    api_key: str,
    payload: dict[str, Any],
    spec: ModelSpec,
    probe: ChoiceProbe,
    timeout_s: float,
    default_provider: str | None = None,
) -> ProbeOutcome:
    headers = {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}
    req_bytes = len(json.dumps(payload, ensure_ascii=False).encode('utf-8'))
    status, body, raw, elapsed = _post_json(url, headers, payload, timeout_s)
    return _parse_decision_response(spec, probe, status, body, raw, elapsed, req_bytes, default_provider)


class OpenRouterDecisionsClient:
    """HTTP client for OpenRouter's general-availability Decisions endpoint (POST /api/v1/decisions)."""

    def __init__(self, api_key: str, timeout_s: float = 120.0) -> None:
        self._api_key = api_key
        self._timeout_s = timeout_s

    def send(self, spec: ModelSpec, probe: ChoiceProbe) -> ProbeOutcome:
        payload: dict[str, Any] = {
            'model': spec.model_id,
            'provider': {'order': [spec.provider_tag], 'allow_fallbacks': False},
            **_build_choice_payload(probe),
        }
        return _send_decision_http(OPENROUTER_DECISIONS_URL, self._api_key, payload, spec, probe, self._timeout_s)


class TypeSafeNativeClient:
    """HTTP client for TypeSafe's native System One endpoint (no automatic retries)."""

    def __init__(self, api_key: str, timeout_s: float = 120.0) -> None:
        self._api_key = api_key
        self._timeout_s = timeout_s

    def send(self, spec: ModelSpec, probe: ChoiceProbe) -> ProbeOutcome:
        payload = {'model': spec.model_id, **_build_choice_payload(probe)}
        return _send_decision_http(
            TYPESAFE_URL, self._api_key, payload, spec, probe, self._timeout_s, default_provider='TypeSafe'
        )


def check_openrouter_chat_compat(
    api_key: str,
    spec: ModelSpec,
    guard: SpendGuard,
) -> ChatCompatResult:
    """Minimal 2-option compatibility check on OpenRouter Chat Completions."""
    reservation = guard.reserve(0.001)
    payload = {
        'model': spec.model_id,
        'provider': {'order': [spec.provider_tag], 'allow_fallbacks': False},
        'messages': [{'role': 'user', 'content': 'Pick the first option: o0000 or o0001.'}],
        'response_format': {
            'type': 'json_schema',
            'json_schema': {
                'name': 'choice_judgment',
                'strict': True,
                'schema': {
                    'type': 'object',
                    'properties': {'choice': {'type': 'string', 'enum': ['o0000', 'o0001']}},
                    'required': ['choice'],
                    'additionalProperties': False,
                },
            },
        },
        'max_tokens': 32,
    }
    headers = {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}
    try:
        status, body, raw, elapsed = _post_json(OPENROUTER_CHAT_URL, headers, payload, timeout_s=60.0)
    except Exception:
        guard.settle(reservation, actual_usd=None)
        raise
    ok = status == 200 and isinstance(body, dict)
    usage = body.get('usage') if isinstance(body, dict) else None
    cost = (usage or {}).get('cost') if isinstance(usage, dict) else None
    guard.settle(reservation, actual_usd=0.0 if (not ok and status is not None and 400 <= status < 500) else cost)
    return ChatCompatResult(
        model_id=spec.model_id,
        provider_tag=spec.provider_tag,
        status_code=status,
        ok=ok,
        returned_model=body.get('model') if isinstance(body, dict) else None,
        usage=usage,
        error=None if ok else _extract_error_message(raw),
        latency_s=round(elapsed, 3),
    )


def _load_secret(env_var: str, key_file: Path | None, keychain_service: str | None) -> str | None:
    if key_file is not None and key_file.exists():
        return key_file.read_text(encoding='utf-8').strip()
    if os.environ.get(env_var):
        return os.environ[env_var].strip()
    if keychain_service:
        res = subprocess.run(
            ['security', 'find-generic-password', '-s', keychain_service, '-w'],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    return None


def _make_client(spec: ModelSpec, or_key: str | None, ts_key: str | None) -> ProbeClient:
    if spec.route == 'openrouter_decisions':
        if not or_key:
            raise SystemExit('Missing OpenRouter API key')
        return OpenRouterDecisionsClient(or_key)
    if not ts_key:
        raise SystemExit('Missing TypeSafe API key')
    return TypeSafeNativeClient(ts_key)


def _select_specs(names: Sequence[str] | None) -> list[ModelSpec]:
    if not names:
        return list(DEFAULT_ROSTER)
    wanted = {n.lower() for n in names}
    return [s for s in DEFAULT_ROSTER if s.model_id.lower() in wanted or s.name.lower() in wanted]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Run decision-model context and option-limit smoke calls.')
    parser.add_argument('--cap-usd', type=float, default=1.00, help='Total spend cap in USD.')
    parser.add_argument('--per-model-cap-usd', type=float, default=0.35, help='Per-model spend cap in USD.')
    parser.add_argument('--max-options', type=int, default=1024, help='Maximum option count to probe.')
    parser.add_argument('--models', nargs='*', help='Optional subset of model IDs or names.')
    parser.add_argument('--openrouter-key-file', type=Path, help='File containing the OpenRouter API key.')
    parser.add_argument('--skip-options', action='store_true', help='Skip option-limit ladder.')
    parser.add_argument('--skip-context', action='store_true', help='Skip context-limit sweep.')
    parser.add_argument('--skip-jev-fixture', action='store_true', help='Skip longest Jev baseline question.')
    parser.add_argument('--jev-question-key', help='Override question key name for longest Jev fixture.')
    parser.add_argument('--chat-compat-model', default='liquid/d1.3-ultra', help='Model for Chat Completions check.')
    parser.add_argument('--out-json', type=Path, required=True, help='Path to save structured JSON results.')
    args = parser.parse_args(argv)

    or_key = _load_secret('OPENROUTER_API_KEY', args.openrouter_key_file, 'openrouter')
    ts_key = _load_secret('TYPESAFE_API_KEY', None, 'typesafe')
    guard = SpendGuard(cap_usd=args.cap_usd)
    fixture = None if args.skip_jev_fixture else reconstruct_longest_jev_fixture()
    if fixture is not None and args.jev_question_key:
        fixture = fixture.model_copy(update={'question_key': args.jev_question_key})
    reports: list[ModelSmokeReport] = []

    for spec in _select_specs(args.models):
        model_cap = min(args.per_model_cap_usd, guard.remaining_usd)
        model_guard = SpendGuard(cap_usd=model_cap)
        client = _make_client(spec, or_key, ts_key)
        report = run_model_smoke(
            spec,
            client,
            model_guard,
            jev_fixture=fixture,
            max_options=args.max_options,
            skip_options=args.skip_options,
            skip_context=args.skip_context,
        )
        guard.record_settled(model_guard.spent_usd)
        reports.append(report)
        print(
            f'{spec.name:32s} opts={report.option_result.max_accepted_options}/{report.option_result.first_rejected_options} '
            f'ctx={report.context_result.max_accepted_tokens} trunc={report.context_result.silent_truncation} '
            f'jev_ok={report.jev_longest_outcome.ok if report.jev_longest_outcome else None} '
            f'cost=${report.total_cost_usd:.4f} total=${guard.spent_usd:.4f}'
        )

    compat_checks: list[ChatCompatResult] = []
    if or_key and args.chat_compat_model:
        spec_match = next((s for s in DEFAULT_ROSTER if s.model_id == args.chat_compat_model), None)
        if spec_match:
            compat = check_openrouter_chat_compat(or_key, spec_match, guard)
            compat_checks.append(compat)
            print('chat_compat:', compat.model_dump())

    artifact = SmokeRunArtifact(
        utc_date=datetime.now(timezone.utc).strftime('%Y-%m-%d'),
        cap_usd=args.cap_usd,
        total_estimated_usd=round(guard.spent_usd, 6),
        jev_fixture_sha256=fixture.canonical_sha256 if fixture else None,
        chat_compat_checks=compat_checks,
        client_metadata={
            'adapter': 'decision_model_smoke.py (Python stdlib urllib.request; zero LiteLLM; no automatic retries)',
            'openrouter_decisions_endpoint': OPENROUTER_DECISIONS_URL,
            'openrouter_chat_endpoint': OPENROUTER_CHAT_URL,
            'typesafe_native_endpoint': TYPESAFE_URL,
            'provider_pinning': 'allow_fallbacks=False with pinned upstream provider tag',
            'token_count_source': 'provider-reported usage.input_tokens on HTTP 200 responses',
        },
        reports=reports,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(artifact.model_dump_json(indent=2) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
