import unittest

import repo_paths  # noqa: F401 -- puts src/ first on sys.path
import decision_model_smoke as S


class SpendGuardTest(unittest.TestCase):
    def test_reserves_within_cap_and_settles_actual_cost(self):
        guard = S.SpendGuard(cap_usd=0.10)
        token = guard.reserve(0.04)
        self.assertAlmostEqual(guard.reserved_usd, 0.04)
        self.assertAlmostEqual(guard.remaining_usd, 0.06)

        guard.settle(token, actual_usd=0.015)
        self.assertAlmostEqual(guard.spent_usd, 0.015)
        self.assertAlmostEqual(guard.reserved_usd, 0.0)
        self.assertAlmostEqual(guard.remaining_usd, 0.085)

    def test_refuses_reservation_past_cap(self):
        guard = S.SpendGuard(cap_usd=0.05)
        token = guard.reserve(0.04)
        with self.assertRaises(S.BudgetExceeded):
            guard.reserve(0.02)
        guard.settle(token, actual_usd=None)
        self.assertAlmostEqual(guard.spent_usd, 0.04)


class ProbeBuilderTest(unittest.TestCase):
    def test_option_probe_builds_fixed_width_deterministic_criteria(self):
        probe = S.build_option_probe(50)
        self.assertEqual(probe.question_key, 'pick')
        self.assertEqual(len(probe.criteria), 50)
        self.assertEqual(list(probe.criteria)[:3], ['o0000', 'o0001', 'o0002'])
        self.assertEqual(list(probe.criteria)[-1], 'o0049')
        self.assertTrue(all(v == 'x' for v in probe.criteria.values()))

    def test_context_probe_reaches_target_length_with_begin_and_tail_markers(self):
        probe = S.build_context_probe(target_chars=8_000, tail_choice='o0001')
        self.assertEqual(list(probe.criteria), ['o0000', 'o0001'])
        self.assertIsInstance(probe.state, str)
        self.assertGreaterEqual(len(probe.state), 7_900)
        self.assertLessEqual(len(probe.state), 8_200)
        self.assertIn('BEGIN_MARKER: o0000', probe.state[:200])
        self.assertIn('TAIL_MARKER: o0001', probe.state[-200:])

    def test_reconstruct_longest_jev_fixture_matches_frozen_sha256(self):
        fixture = S.reconstruct_longest_jev_fixture()
        self.assertEqual(fixture.question_key, 'team[5].species')
        self.assertEqual(len(fixture.criteria), 114)
        self.assertEqual(len(fixture.state['meta']), 48)
        self.assertEqual(
            fixture.canonical_sha256,
            '36525c4bbecba027e791e2ef4aeb4bf3e0092f8425730c81aad9a956f1f9d90d',
        )


class ValidationAndErrorTest(unittest.TestCase):
    def test_validates_complete_probability_distribution(self):
        ok, issues = S.validate_choice_answer(
            choice='o0000',
            probabilities={'o0000': 0.75, 'o0001': 0.25},
            offered=['o0000', 'o0001'],
        )
        self.assertTrue(ok)
        self.assertEqual(issues, [])

    def test_flags_missing_key_or_out_of_set_choice(self):
        ok, issues = S.validate_choice_answer(
            choice='bogus',
            probabilities={'o0000': 1.0},
            offered=['o0000', 'o0001'],
        )
        self.assertFalse(ok)
        self.assertTrue(any('not offered' in msg for msg in issues))
        self.assertTrue(any('missing' in msg for msg in issues))

    def test_classifies_limit_errors_and_scrubs_secrets(self):
        self.assertEqual(
            S.classify_error(400, 'choice question has 256 options, maximum is 255'),
            'options_limit',
        )
        self.assertEqual(
            S.classify_error(400, 'maximum context length is 16384 tokens, got 20000'),
            'context_limit',
        )
        self.assertEqual(
            S.classify_error(413, 'Request body exceeds 256 KiB payload limit'),
            'bytes_limit',
        )
        self.assertEqual(
            S.classify_error(413, '{"error":"question_context_limit","processed_input_tokens":33010}'),
            'context_limit',
        )
        self.assertEqual(
            S.classify_error(422, "over the model's input limit of 65536 tokens, or 250000 bytes of text."),
            'context_limit',
        )
        scrubbed = S.scrub_error_text(
            'Bearer sk-or-v1-abc1234567890 failed id=gen-dec-1791209504-abcXYZ123 (5007a9f3-e721-417e-ad2b-4b3982a0e09a)'
        )
        self.assertNotIn('sk-or-v1-', scrubbed)
        self.assertNotIn('gen-dec-1791209504', scrubbed)
        self.assertNotIn('5007a9f3-e721-417e-ad2b-4b3982a0e09a', scrubbed)


class FakeProbeClient:
    """Deterministic in-memory ProbeClient for testing option and context searches."""

    def __init__(
        self,
        max_options: int | None = 255,
        max_tokens: int = 16_384,
        truncate_silently: bool = False,
        chars_per_token: float = 4.0,
        fixed_overhead_tokens: int = 0,
        price_per_million: float = 0.10,
        returned_model: str = 'fake/model-20261215',
    ) -> None:
        self.max_options = max_options
        self.max_tokens = max_tokens
        self.truncate_silently = truncate_silently
        self.chars_per_token = chars_per_token
        self.fixed_overhead_tokens = fixed_overhead_tokens
        self.price_per_million = price_per_million
        self.returned_model = returned_model
        self.calls: list[dict[str, object]] = []

    def send(self, spec: S.ModelSpec, probe: S.ChoiceProbe) -> S.ProbeOutcome:
        raw_bytes = S.payload_utf8_bytes(probe)
        est_tokens = self.fixed_overhead_tokens + max(1, round(raw_bytes / self.chars_per_token))
        n_opts = len(probe.criteria)
        self.calls.append({'model': spec.model_id, 'options': n_opts, 'bytes': raw_bytes, 'tokens': est_tokens})
        if self.max_options is not None and n_opts > self.max_options:
            msg = f'choice question has {n_opts} options, maximum is {self.max_options}'
            return S.ProbeOutcome(
                ok=False,
                status_code=400,
                error_category=S.classify_error(400, msg),
                error_message=msg,
                request_bytes=raw_bytes,
                option_count=n_opts,
                cost_usd=0.0,
            )
        if est_tokens > self.max_tokens and not self.truncate_silently:
            msg = f'input has {est_tokens} tokens, exceeds maximum context length {self.max_tokens}'
            return S.ProbeOutcome(
                ok=False,
                status_code=400,
                error_category=S.classify_error(400, msg),
                error_message=msg,
                request_bytes=raw_bytes,
                option_count=n_opts,
                cost_usd=0.0,
            )
        used_tokens = min(est_tokens, self.max_tokens) if self.truncate_silently else est_tokens
        keys = list(probe.criteria)
        truncated = self.truncate_silently and est_tokens > self.max_tokens
        picked = keys[0] if truncated else keys[-1]
        probs = {k: (0.9 if k == picked else 0.1 / max(1, len(keys) - 1)) for k in keys}
        cost = used_tokens * self.price_per_million / 1_000_000.0
        return S.ProbeOutcome(
            ok=True,
            status_code=200,
            returned_model=self.returned_model,
            provider_name=spec.provider_tag,
            choice=picked,
            probabilities=probs,
            input_tokens=used_tokens,
            output_tokens=0,
            cost_usd=cost,
            request_bytes=raw_bytes,
            option_count=n_opts,
            valid_response=True,
        )


class BoundarySearchTest(unittest.TestCase):
    def _spec(self, advertised_context: int = 16_384) -> S.ModelSpec:
        return S.ModelSpec(
            name='Fake Decision Model',
            route='openrouter_decisions',
            model_id='fake/model',
            provider_tag='fake',
            price_per_million_input=0.10,
            advertised_context=advertised_context,
        )

    def test_option_search_finds_exact_255_boundary(self):
        client = FakeProbeClient(max_options=255)
        guard = S.SpendGuard(cap_usd=0.50)
        res = S.measure_option_limit(self._spec(), client, guard, max_options=512)
        self.assertEqual(res.max_accepted_options, 255)
        self.assertEqual(res.first_rejected_options, 256)
        self.assertEqual(res.first_rejected_category, 'options_limit')
        self.assertTrue(res.exact_boundary)

    def test_option_search_bisects_nonstandard_boundary(self):
        client = FakeProbeClient(max_options=400)
        guard = S.SpendGuard(cap_usd=0.50)
        res = S.measure_option_limit(self._spec(), client, guard, max_options=512)
        self.assertEqual(res.max_accepted_options, 400)
        self.assertEqual(res.first_rejected_options, 401)
        self.assertTrue(res.exact_boundary)

    def test_context_search_finds_hard_context_limit(self):
        client = FakeProbeClient(max_tokens=16_384, truncate_silently=False)
        guard = S.SpendGuard(cap_usd=0.50)
        res = S.measure_context_limit(self._spec(16_384), client, guard)
        self.assertIsNotNone(res.max_accepted_tokens)
        assert res.max_accepted_tokens is not None
        self.assertGreaterEqual(res.max_accepted_tokens, 15_500)
        self.assertLessEqual(res.max_accepted_tokens, 16_384)
        self.assertEqual(res.first_rejected_category, 'context_limit')
        self.assertFalse(res.silent_truncation)

    def test_context_search_detects_silent_truncation(self):
        client = FakeProbeClient(max_tokens=16_384, truncate_silently=True)
        guard = S.SpendGuard(cap_usd=0.50)
        res = S.measure_context_limit(self._spec(16_384), client, guard)
        self.assertTrue(res.silent_truncation)
        self.assertEqual(res.max_accepted_tokens, 16_384)

    def test_fixed_prompt_overhead_does_not_trigger_false_truncation(self):
        client = FakeProbeClient(
            max_tokens=32_768,
            truncate_silently=False,
            chars_per_token=2.8,
            fixed_overhead_tokens=500,
        )
        guard = S.SpendGuard(cap_usd=0.50)
        res = S.measure_context_limit(self._spec(32_768), client, guard)
        self.assertFalse(res.silent_truncation)
        self.assertEqual(res.first_rejected_category, 'context_limit')
        self.assertIsNotNone(res.max_accepted_tokens)
        assert res.max_accepted_tokens is not None
        self.assertGreaterEqual(res.max_accepted_tokens, 31_000)

    def test_saved_artifact_validates_against_pydantic_schema(self):
        from pathlib import Path
        artifact_path = Path(__file__).resolve().parents[2] / 'artifacts/decision-model-smoke-682/results.json'
        artifact = S.SmokeRunArtifact.model_validate_json(artifact_path.read_text(encoding='utf-8'))
        self.assertEqual(len(artifact.reports), 9)
        self.assertAlmostEqual(artifact.openrouter_billed_usd or 0.0, 0.549703, places=6)


if __name__ == '__main__':
    unittest.main()
