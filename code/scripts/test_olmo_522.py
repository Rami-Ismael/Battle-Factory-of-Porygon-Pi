"""Offline unit tests for #522 OLMoTrace attribution client, span metrics, and battle selection."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "src"))
if str(CODE_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "scripts"))

from infinigram_client import InfiniGramClient, SQLiteQueryCache, TransportResponse
import run_olmo_522 as R522


class TestOLMoTraceClientAndMetrics(unittest.TestCase):
    def test_attribute_spans_caches_and_sends_delimiters(self) -> None:
        calls: list[tuple[str, dict]] = []

        def fake_transport(url: str, payload: dict, timeout: float) -> TransportResponse:
            calls.append((url, payload))
            return TransportResponse(
                status=200,
                body=json.dumps({"index": "olmo-2-0325-32b", "inputTokens": [1, 2, 3, 4], "spans": []}),
            )

        with tempfile.TemporaryDirectory() as td:
            cache = SQLiteQueryCache(Path(td) / "cache.sqlite")
            client = InfiniGramClient(cache=cache, transport=fake_transport)
            r1 = client.attribute_spans("olmo-2-0325-32b", "Pikachu @ Light Ball", delimiters=("\n",), mode_tag="line")
            r2 = client.attribute_spans("olmo-2-0325-32b", "Pikachu @ Light Ball", delimiters=("\n",), mode_tag="line")
            r3 = client.attribute_spans("olmo-2-0325-32b", "Pikachu @ Light Ball", delimiters=(), mode_tag="block")
            cache.close()

        self.assertEqual(r1, r2)
        self.assertEqual(r3["inputTokens"], [1, 2, 3, 4])
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0][0].endswith("/olmo-2-0325-32b/attribution"))
        self.assertEqual(calls[0][1]["delimiters"], ["\n"])
        self.assertEqual(calls[1][1]["delimiters"], [])
        self.assertEqual(client.live_requests, 2)
        self.assertEqual(client.cache_hits, 1)

    def test_attribute_spans_rejects_classic_index(self) -> None:
        client = InfiniGramClient()
        with self.assertRaises(ValueError):
            client.attribute_spans("v4_olmo-mix-1124_llama", "test")

    def test_summarize_attribution_interval_union_and_40bit_filter(self) -> None:
        # 50 tokens total:
        # Span 1: [0, 20) len=20, substantive (50 bits)
        # Span 2: [10, 30) len=20, substantive (60 bits) -> union [0, 30) = 30 tokens -> cov_8_sub = cov_16_sub = 0.6
        # Span 3: [30, 40) len=10, boilerplate (20 bits < 40 bits) -> counted in _all (40/50 = 0.8), excluded from _sub
        raw = {
            "inputTokens": list(range(50)),
            "spans": [
                {
                    "left": 0,
                    "right": 20,
                    "length": 20,
                    "count": 4,
                    "unigramLogprobSum": -50.0 * math.log(2.0),
                    "text": "span1",
                    "documents": [
                        {
                            "metadata": {"path": "dclm-0001.json.zst", "metadata": {"id": "https://www.smogon.com/forums/1"}},
                            "textSnippet": "snip1",
                        }
                    ],
                },
                {
                    "left": 10,
                    "right": 30,
                    "length": 20,
                    "count": 2,
                    "unigramLogprobSum": -60.0 * math.log(2.0),
                    "text": "span2",
                    "documents": [
                        {
                            "metadata": {
                                "path": "dolmino-001.json.zst",
                                "metadata": {
                                    "id": "uuid-123",
                                    "metadata": {
                                        "WARC-Target-URI": "https://pokepast.es/abc",
                                        "WARC-Date": "2024-02-01T00:00:00Z",
                                    },
                                },
                            },
                            "textSnippet": "snip2",
                        }
                    ],
                },
                {
                    "left": 30,
                    "right": 40,
                    "length": 10,
                    "count": 5000,
                    "unigramLogprobSum": -20.0 * math.log(2.0),
                    "text": "Level: 50",
                    "documents": [],
                },
            ],
        }
        summ = R522.summarize_attribution_response(raw)
        self.assertEqual(summ["n_tokens"], 50)
        self.assertEqual(summ["n_spans_all"], 3)
        self.assertEqual(summ["n_spans_sub"], 2)
        self.assertAlmostEqual(summ["cov_8_all"], 0.8, places=6)
        self.assertAlmostEqual(summ["cov_8_sub"], 0.6, places=6)
        self.assertAlmostEqual(summ["cov_16_sub"], 0.6, places=6)
        self.assertAlmostEqual(summ["cov_32_sub"], 0.0, places=6)
        self.assertEqual(summ["max_span_len_sub"], 20)
        self.assertAlmostEqual(summ["median_surprise_bits_sub"], 55.0, places=2)
        self.assertEqual(summ["top_spans"][0]["documents"][0]["domain"], "pokepast.es")
        self.assertEqual(summ["top_spans"][0]["documents"][0]["source_group"], "stage2_dolmino")
        self.assertEqual(summ["top_spans"][1]["documents"][0]["domain"], "smogon.com")
        self.assertEqual(summ["top_spans"][1]["documents"][0]["source_group"], "web_commoncrawl")

    def test_exemplar_line_overlap_excludes_boilerplate_and_team3(self) -> None:
        prompt = (
            "### Team 1 (6 Pokémon)\n"
            "Incineroar @ Sitrus Berry\n"
            "Ability: Intimidate\n"
            "Level: 50\n"
            "- Protect\n"
            "- Fake Out\n\n"
            "### Team 3 (6 Pokémon)\n"
            "Amoonguss @ Rocky Helmet\n"
        )
        ex = R522.extract_exemplar_lines(prompt)
        self.assertIn("incineroar @ sitrus berry", ex)
        self.assertNotIn("level: 50", ex)
        self.assertNotIn("- protect", ex)
        self.assertNotIn("amoonguss @ rocky helmet", ex)

        comp = "Incineroar @ Sitrus Berry\nAbility: Intimidate\nLevel: 50\n- Protect\n- Flare Blitz\n- Knock Off\n"
        # Non-boilerplate lines: Incineroar @ Sitrus Berry (hit), Ability: Intimidate (hit), - Flare Blitz (miss), - Knock Off (miss)
        self.assertAlmostEqual(R522.compute_exemplar_line_overlap(comp, ex), 0.5, places=6)

    def test_selection_scopes(self) -> None:
        rows = [
            {"checkpoint_key": "olmo2_13b__main", "revision": "main", "format": R522.REGMB_FORMAT, "legal": True, "reads_as_team": True, "trimmed_completion": "A"},
            {"checkpoint_key": "olmo2_13b__stage1-step60000-tokens504B", "revision": "stage1-step60000-tokens504B", "format": R522.REGF_FORMAT, "legal": True, "reads_as_team": True, "trimmed_completion": "B"},
            {"checkpoint_key": "olmo2_1b__stage1-step23100-tokens49B", "revision": "stage1-step23100-tokens49B", "format": R522.REGMB_FORMAT, "legal": True, "reads_as_team": True, "trimmed_completion": "C"},
            {"checkpoint_key": "olmo2_1b__main", "revision": "main", "format": R522.REGMB_FORMAT, "legal": False, "reads_as_team": True, "trimmed_completion": "D"},
        ]
        self.assertEqual(len(R522.select_completions_for_olmotrace(rows, "all-parsed")), 4)
        self.assertEqual(len(R522.select_completions_for_olmotrace(rows, "legal-only")), 3)
        self.assertEqual(len(R522.select_completions_for_olmotrace(rows, "finals")), 2)
        self.assertEqual(len(R522.select_legal_rows_for_battles(rows, "finals")), 1)
        self.assertEqual(len(R522.select_legal_rows_for_battles(rows, "finals+transitions")), 2)
        self.assertEqual(len(R522.select_legal_rows_for_battles(rows, "all")), 3)

    def test_count_cnf_clauses_and_single_set_ladder(self) -> None:
        calls: list[tuple[str, dict]] = []

        def fake_transport(url: str, payload: dict, timeout: float) -> TransportResponse:
            calls.append((url, payload))
            return TransportResponse(status=200, body=json.dumps({"count": 42, "approx": False, "tokens": []}))

        client = InfiniGramClient(transport=fake_transport)
        res_o2 = client.count_cnf_clauses("olmo-2-0325-32b", [["Charizardite Y"], ["- Heat Wave"], ["- Solar Beam"]])
        res_o3 = client.count_cnf_clauses(
            "olmo-3-0625-32b-instruct", [["Charizardite Y"], ["- Heat Wave"], ["- Solar Beam"]]
        )
        self.assertEqual(res_o2["count"], 42)
        self.assertEqual(res_o2["query"], "Charizardite Y AND - Heat Wave AND - Solar Beam")
        self.assertEqual(
            res_o3["query"],
            "Charizardite Y OR  Charizardite Y AND - Heat Wave OR  - Heat Wave AND - Solar Beam OR  - Solar Beam",
        )

        qs = R522.build_single_set_queries(
            {
                "species": "Charizard",
                "item": "Charizardite Y",
                "ability": "Drought",
                "moves": ["Heat Wave (STAB)", "Solar Beam", "Protect", "Air Slash"],
            }
        )
        labels = [q["label"] for q in qs]
        self.assertIn("Charizard @ Charizardite Y (exact header)", labels)
        self.assertIn("Charizardite Y AND - Heat Wave AND - Solar Beam", labels)
        # Protect is separated into the final `(incl. generic)` query so core move combos stay exact
        self.assertTrue(labels[-1].endswith("(incl. generic)"))
        self.assertIn("- Protect", labels[-1])
        # Every CNF query must stay within Infini-gram's 4-clause cap
        for q in qs:
            if q["kind"] == "cnf":
                self.assertLessEqual(len(q["clauses"]), InfiniGramClient.MAX_CNF_CLAUSES)
        with self.assertRaises(ValueError):
            client.count_cnf_clauses("olmo-2-0325-32b", [["A"], ["B"], ["C"], ["D"], ["E"]])

    def test_trace_single_block_combines_exact_count_and_attribution(self) -> None:
        def fake_transport(url: str, payload: dict, timeout: float) -> TransportResponse:
            if url.endswith("/attribution"):
                body = {
                    "spans": [
                        {
                            "text": " @ Grassy Seed\nAbility: Grassy Surge\n- Grassy Glide\n- Fake Out",
                            "length": 24,
                            "documents": [
                                {"metadata": {"metadata": {"metadata": {"WARC-Target-URI": "https://pokemondb.net/pokebase/rmt/55941"}}}}
                            ],
                        }
                    ]
                }
                return TransportResponse(status=200, body=json.dumps(body))
            q = str(payload.get("query") or "")
            cnt = 0 if q.startswith(" ") else 1
            return TransportResponse(status=200, body=json.dumps({"count": cnt, "approx": False, "tokens": []}))

        client = InfiniGramClient(transport=fake_transport)
        block = "Rillaboom-Gmax @ Grassy Seed\nAbility: Grassy Surge\n- Grassy Glide\n- Fake Out"
        res = R522.trace_single_block(client, block, ["olmo-3-0625-32b-instruct", "v4_olmo-mix-1124_llama"])
        o3 = res["olmo-3-0625-32b-instruct"]
        self.assertEqual(o3["exact_block_count"], 1)
        self.assertTrue(o3["attribution_supported"])
        self.assertEqual(o3["span_count"], 1)
        self.assertEqual(o3["longest_span_tokens"], 24)
        self.assertEqual(o3["spans"][0]["urls"], ["https://pokemondb.net/pokebase/rmt/55941"])
        o2_old = res["v4_olmo-mix-1124_llama"]
        self.assertEqual(o2_old["exact_block_count"], 1)
        self.assertFalse(o2_old["attribution_supported"])

        args = R522.build_parser().parse_args(["check-set", "--paste", block, "--trace-block"])
        self.assertTrue(args.trace_block)
        mon, raw = R522._load_single_set_from_args(args)
        self.assertEqual(mon["species"], "Rillaboom-Gmax")
        self.assertEqual(raw, block)


if __name__ == "__main__":
    unittest.main()
