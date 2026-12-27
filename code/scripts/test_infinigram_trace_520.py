"""Offline unit tests for the #520 5-slice Pokémon Infini-gram trace pipeline."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE_DIR / "src"), str(CODE_DIR / "scripts")]

import echarts_chart
import infinigram_client as ig
import olmo_trace_520_figures as fig520
import pokemon_trace_catalog as cat
import run_infinigram_trace_520 as runner


class TestInfiniGramClient(unittest.TestCase):
    def test_single_variants_respect_tokenizer(self) -> None:
        self.assertEqual(ig.format_single_variants("Pikachu", "llama2"), [("canonical", "Pikachu")])
        self.assertEqual(
            ig.format_single_variants("Pikachu", "dolma2"),
            [("leading_space", " Pikachu"), ("bare", "Pikachu")],
        )
        self.assertEqual(ig.format_single_variants("", "dolma2"), [("canonical", "")])

    def test_count_term_dolma2_sums_bare_and_leading_space_variants(self) -> None:
        counts_by_query = {" Dragonite": 858031, "Dragonite": 71344}

        def fake_transport(url: str, payload: dict, timeout: float) -> ig.TransportResponse:
            q = payload["query"]
            return ig.TransportResponse(
                status=200,
                body=json.dumps({"count": counts_by_query[q], "approx": False}),
            )

        with tempfile.TemporaryDirectory() as tmp:
            cache = ig.SQLiteQueryCache(Path(tmp) / "cache.sqlite")
            try:
                client = ig.InfiniGramClient(cache=cache, transport=fake_transport, sleep_fn=lambda _: None)
                res = client.count_term("olmo-3-0625-32b-instruct", "Dragonite")
                self.assertEqual(res["count"], 929375)
                self.assertEqual(res["variants"]["bare"]["count"], 71344)
                self.assertEqual(res["variants"]["leading_space"]["count"], 858031)
            finally:
                cache.close()

    def test_cnf_formatting_preserves_dolma2_leading_space_and_disjunct_cap(self) -> None:
        self.assertEqual(
            ig.format_cnf_query(["Incineroar"], ["Intimidate"], "llama2"),
            "Incineroar AND Intimidate",
        )
        self.assertEqual(
            ig.format_cnf_query(["Incineroar"], ["Intimidate"], "dolma2"),
            "Incineroar OR  Incineroar AND Intimidate OR  Intimidate",
        )
        # 3 right terms * 2 > 4 disjunct cap -> falls back to leading-space forms (3 disjuncts)
        q = ig.format_cnf_query(["Stat Points"], ["Pokemon", "Pokémon", "VGC"], "dolma2")
        self.assertEqual(q, "Stat Points OR  Stat Points AND  Pokemon OR  Pokémon OR  VGC")

    def test_build_request_classic_vs_skiff(self) -> None:
        u1, p1 = ig.build_request(ig.INDEX_SPECS["v4_olmo-mix-1124_llama"], "count_cnf", "A AND B")
        self.assertEqual(u1, "https://api.infini-gram.io/")
        self.assertEqual(p1, {"index": "v4_olmo-mix-1124_llama", "query_type": "count", "query": "A AND B"})

        u2, p2 = ig.build_request(ig.INDEX_SPECS["olmo-3p5"], "count_cnf", "A AND B")
        self.assertEqual(u2, "https://infinigram-api.allen.ai/olmo-3p5/count_cnf")
        self.assertEqual(p2, {"query": "A AND B"})

    def test_cache_and_retry_on_transient_503(self) -> None:
        calls: list[tuple[str, dict]] = []

        def fake_transport(url: str, payload: dict, timeout: float) -> ig.TransportResponse:
            calls.append((url, payload))
            if len(calls) == 1:
                return ig.TransportResponse(status=503, body='{"type":"server-overloaded"}')
            return ig.TransportResponse(
                status=200,
                body=json.dumps({"count": 42421, "approx": False, "tokens": ["▁Inc", "in", "ero", "ar"]}),
            )

        with tempfile.TemporaryDirectory() as tmp:
            cache = ig.SQLiteQueryCache(Path(tmp) / "cache.sqlite")
            try:
                client = ig.InfiniGramClient(
                    cache=cache,
                    transport=fake_transport,
                    max_retries=3,
                    backoff_base=0.0,
                    sleep_fn=lambda _: None,
                )
                first = client.count_term("v4_olmo-mix-1124_llama", "Incineroar")
                second = client.count_term("v4_olmo-mix-1124_llama", "Incineroar")
                self.assertEqual(first["count"], 42421)
                self.assertEqual(second["count"], 42421)
                self.assertEqual(len(calls), 2)
                self.assertEqual(client.cache_hits, 1)
            finally:
                cache.close()

    def test_health_check_reports_unavailable_503(self) -> None:
        def always_503(url: str, payload: dict, timeout: float) -> ig.TransportResponse:
            return ig.TransportResponse(status=503, body='{"type":"server-overloaded"}')

        client = ig.InfiniGramClient(
            cache=None,
            transport=always_503,
            max_retries=2,
            backoff_base=0.0,
            sleep_fn=lambda _: None,
        )
        health = client.check_health("olmo-3-0625-32b-instruct")
        self.assertEqual(health["status"], "unavailable_503")
        self.assertIsNone(health["total_tokens"])

    def test_polite_pacing_sleeps_between_live_requests(self) -> None:
        sleeps: list[float] = []
        now = [10.0]

        def fake_clock() -> float:
            return now[0]

        def fake_sleep(dt: float) -> None:
            sleeps.append(dt)
            now[0] += dt

        def ok_transport(url: str, payload: dict, timeout: float) -> ig.TransportResponse:
            return ig.TransportResponse(status=200, body='{"count": 7, "approx": false}')

        client = ig.InfiniGramClient(
            cache=None,
            transport=ok_transport,
            min_interval_sec=0.5,
            sleep_fn=fake_sleep,
            clock_fn=fake_clock,
        )
        client.count_term("v4_olmo-mix-1124_llama", "Pikachu")
        client.count_term("v4_olmo-mix-1124_llama", "Charizard")
        self.assertEqual(len(sleeps), 1)
        self.assertAlmostEqual(sleeps[0], 0.5)


class TestPokemonTraceCatalog(unittest.TestCase):
    def test_catalog_contains_all_five_slices_and_35_snapshots(self) -> None:
        c = cat.build_catalog()
        self.assertEqual(len(c["slice5_checkpoint_ladder"]), 35)
        sp_names = {r["name"] for r in c["slice1_species"]}
        for must_have in ("Pikachu", "Charizard", "Incineroar", "Flutter Mane", "Gholdengo", "Ogerpon", "Archaludon"):
            self.assertIn(must_have, sp_names)
        self.assertGreaterEqual(sum(1 for r in c["slice1_species"] if r["in_reg_f"]), 140)
        self.assertGreaterEqual(sum(1 for r in c["slice1_species"] if r["in_reg_mb"]), 200)
        incin_type = next(p for p in c["slice2_kandpal_pairs"] if p["species"] == "Incineroar" and p["relation"] == "species_to_type")
        self.assertEqual(incin_type["answer_aliases"], ["Fire-type", "Fire type"])

    def test_bijective_he_pairs_flag_xy_megas_non_bijective(self) -> None:
        c = cat.build_catalog()
        he = c["slice2_he_pairs"]
        by_key = {(p["relation"], p["subject"], p["object"]): p["bijective_1to1"] for p in he}
        self.assertFalse(by_key[("species_to_mega_stone", "Charizard", "Charizardite X")])
        self.assertFalse(by_key[("species_to_mega_stone", "Charizard", "Charizardite Y")])
        self.assertTrue(by_key[("species_to_mega_stone", "Metagross", "Metagrossite")])
        self.assertTrue(by_key[("species_to_exclusive_move", "Gholdengo", "Make It Rain")])
        self.assertTrue(by_key[("species_to_exclusive_ability", "Gholdengo", "Good as Gold")])

    def test_stratification_math_helpers(self) -> None:
        self.assertEqual(cat.kandpal_bin(0), "0")
        self.assertEqual(cat.kandpal_bin(1), "[1,10)")
        self.assertEqual(cat.kandpal_bin(42421), "[10,000,100,000)")
        self.assertAlmostEqual(cat.log10_count(99), 2.0)

        df_hl, reg_hl = cat.he_frequency_regime(100_000, 100, median_count=1000.0)
        self.assertGreaterEqual(df_hl, 1.0)
        self.assertEqual(reg_hl, "High->Low")
        _, reg_lh = cat.he_frequency_regime(100, 100_000, median_count=1000.0)
        self.assertEqual(reg_lh, "Low->High")
        _, reg_bh = cat.he_frequency_regime(50_000, 40_000, median_count=1000.0)
        self.assertEqual(reg_bh, "Balanced-High")

        exp = cat.expected_stage1_exposure(1000, stage1_tokens_b=2000.0, index_total_tokens=4_000_000_000_000)
        self.assertAlmostEqual(exp["token_fraction"], 0.5)
        self.assertAlmostEqual(exp["expected_count"], 500.0)
        self.assertAlmostEqual(exp["log10_expected"], math.log10(501.0))


class TestEndToEndRunnerAndFigures(unittest.TestCase):
    def test_runner_and_echarts_figures_offline(self) -> None:
        def fake_transport(url: str, payload: dict, timeout: float) -> ig.TransportResponse:
            if "olmo-3-0625-32b-instruct" in url:
                return ig.TransportResponse(status=503, body='{"type":"server-overloaded"}')
            q = payload.get("query", "")
            if q == "":
                return ig.TransportResponse(status=200, body=json.dumps({"count": 4_575_475_702_047, "approx": False}))
            if "Regulation M-B" in q or ("Stat Points" in q and "AND" in q):
                cnt = 0
            elif "Tera Type:" in q:
                cnt = 7000 if "olmo-3p5" in url else 1
            elif "Flutter Mane" in q:
                cnt = 8000 if "olmo-3p5" in url else 50
            elif "Pikachu" in q:
                cnt = 3_600_000
            elif "AND" in q:
                cnt = 250
            else:
                cnt = 1000 + (abs(hash(q)) % 50_000)
            return ig.TransportResponse(status=200, body=json.dumps({"count": cnt, "approx": "AND" in q, "tokens": []}))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache = ig.SQLiteQueryCache(tmp_path / "cache.sqlite")
            try:
                client = ig.InfiniGramClient(
                    cache=cache,
                    transport=fake_transport,
                    max_retries=1,
                    backoff_base=0.0,
                    sleep_fn=lambda _: None,
                )
                payload = runner.run_trace(
                    out_dir=tmp_path / "out",
                    artifact_dir=tmp_path / "artifacts",
                    index_scopes={
                        "v4_olmo-mix-1124_llama": "core",
                        "olmo-3-0625-32b-instruct": "core",
                        "olmo-3p5": "core",
                    },
                    workers_classic=2,
                    workers_skiff=2,
                    client=client,
                )
            finally:
                cache.close()

            self.assertEqual(payload["metadata"]["paid_spend_usd"], 0.0)
            self.assertEqual(payload["indexes"]["olmo-3-0625-32b-instruct"]["health"]["status"], "unavailable_503")
            self.assertEqual(payload["indexes"]["v4_olmo-mix-1124_llama"]["health"]["status"], "ok")

            summary = json.loads((tmp_path / "artifacts" / "trace_summary.json").read_text())
            captured: list = []
            prev = echarts_chart.CAPTURE
            echarts_chart.CAPTURE = captured
            try:
                paths = fig520.generate_figures(summary, tmp_path / "figs")
            finally:
                echarts_chart.CAPTURE = prev

            self.assertEqual(len(paths), 4)
            self.assertEqual(len(captured), 4)
            for _path, opt, texts, _kw in captured:
                self.assertIn("series", opt)
                self.assertGreater(len(opt["series"]), 0)
                self.assertTrue(texts[0])


if __name__ == "__main__":
    unittest.main()
