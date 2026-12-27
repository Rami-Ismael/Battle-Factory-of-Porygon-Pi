"""Unit tests for shared evaluation invariants: offline Infini-gram cache, species canonicalization, and checkpoints."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from infinigram_client import SQLiteQueryCache
from score_checkpoint import checkpoint_fingerprint, load_score_checkpoint, save_score_checkpoint
from team_codec import canonical_species_name, dex_entry


class OfflineInfiniGramCacheTests(unittest.TestCase):
    def test_dolma2_sums_bare_and_leading_space_variants_and_handles_leading_space_input(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "counts.sqlite"
            with SQLiteQueryCache(db_path) as cache:
                idx = "olmo-3-0625-32b-instruct"
                cache.put(idx, "count", "Dragonite", 200, {"count": 71_344, "approx": False})
                self.assertIsNone(cache.count_term_offline(idx, "Dragonite", require_all_variants=True))

                partial = cache.count_term_offline(idx, "Dragonite", require_all_variants=False)
                self.assertIsNotNone(partial)
                assert partial is not None
                self.assertEqual(partial["count"], 71_344)
                self.assertEqual(partial["missing_variants"], ["leading_space"])

                cache.put(idx, "count", " Dragonite", 200, {"count": 858_031, "approx": False})
                full = cache.count_term_offline(idx, "Dragonite", require_all_variants=True)
                full_spaced = cache.count_term_offline(idx, " Dragonite", require_all_variants=True)
                self.assertIsNotNone(full)
                self.assertIsNotNone(full_spaced)
                assert full is not None and full_spaced is not None
                self.assertEqual(full["count"], 929_375)
                self.assertEqual(full_spaced["count"], 929_375)
                self.assertEqual(full_spaced["missing_variants"], [])

            with SQLiteQueryCache(db_path, read_only=True) as ro:
                ro_res = ro.count_term_offline("olmo-3-0625-32b-instruct", "Dragonite")
                self.assertIsNotNone(ro_res)
                assert ro_res is not None
                self.assertEqual(ro_res["count"], 929_375)
                with self.assertRaises(RuntimeError):
                    ro.put("olmo-3-0625-32b-instruct", "count", "X", 200, {"count": 1})

    def test_read_only_missing_file_and_unknown_index_fail_fast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.sqlite"
            with self.assertRaises(FileNotFoundError):
                SQLiteQueryCache(missing, read_only=True)
            self.assertFalse(missing.exists())

            with SQLiteQueryCache(Path(td) / "counts.sqlite") as cache:
                with self.assertRaises(ValueError):
                    cache.count_term_offline("no-such-index", "Pikachu")
                cache.put("v4_olmo-mix-1124_llama", "count", "", 200, {"count": 4_500_000})
                total = cache.count_term_offline("v4_olmo-mix-1124_llama", "")
                self.assertIsNotNone(total)
                assert total is not None
                self.assertEqual(total["count"], 4_500_000)

    def test_llama2_and_cooccurrence_offline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with SQLiteQueryCache(Path(td) / "counts.sqlite") as cache:
                idx = "v4_olmo-mix-1124_llama"
                cache.put(idx, "count", "Pikachu", 200, {"count": 12_345, "approx": False})
                res = cache.count_term_offline(idx, "Pikachu")
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res["count"], 12_345)

                cache.put(idx, "count_cnf", "Pikachu AND EVs:", 200, {"count": 99, "approx": True})
                cnf = cache.count_cooccurrence_offline(idx, ["Pikachu"], ["EVs:"])
                self.assertIsNotNone(cnf)
                assert cnf is not None
                self.assertEqual(cnf["count"], 99)
                self.assertTrue(cnf["approx"])


class CanonicalSpeciesNameTests(unittest.TestCase):
    def test_edge_cases_normalize_cleanly(self) -> None:
        import unicodedata

        self.assertIsNotNone(dex_entry("Flab\u00e9b\u00e9"))
        self.assertIsNotNone(dex_entry("FLAB\u00c9B\u00c9"))
        cases = {
            "Kommo-o-Totem": "Kommo-o",
            "Raticate-Alola-Totem": "Raticate-Alola",
            "Farfetch\u2019d": "Farfetch'd",
            "Sirfetch\u2019d": "Sirfetch'd",
            "Flabe\u0301be\u0301": "Flab\u00e9b\u00e9",
            "FLAB\u00c9B\u00c9": "Flab\u00e9b\u00e9",
            "flabebe": "Flab\u00e9b\u00e9",
            "Nidoran-F": "Nidoran-F",
            "Nidoran\u2640": "Nidoran-F",
            "Nidoran\u2642": "Nidoran-M",
            "Charizard-Mega-Y": "Charizard",
            "charizardmegax": "Charizard",
            "Absol-Mega-Z": "Absol",
            "Garchomp-Mega-Z": "Garchomp",
            "Lucario-Mega-Z": "Lucario",
            "Kyogre-Primal": "Kyogre",
            "Ho-Oh": "Ho-Oh",
            "Porygon-Z": "Porygon-Z",
            "NotAPokemon-Mega": "NotAPokemon-Mega",
        }
        for raw, expected in cases.items():
            self.assertEqual(canonical_species_name(raw), unicodedata.normalize("NFC", expected), msg=raw)
        self.assertEqual(canonical_species_name("Charizard-Mega-X", collapse_mega_primal=False), "Charizard-Mega-X")
        self.assertEqual(canonical_species_name("Kommo-o-Totem", collapse_totem=False), "Kommo-o-Totem")


class ScoreCheckpointTests(unittest.TestCase):
    def test_fingerprint_tracks_separator_and_quantization_case_insensitively(self) -> None:
        fp_base = checkpoint_fingerprint(prompts_key="p1", model="m1", separator=True, quantization=None)
        fp_none_str = checkpoint_fingerprint(prompts_key="p1", model="m1", separator=True, quantization="None")
        fp_no_sep = checkpoint_fingerprint(prompts_key="p1", model="m1", separator=False, quantization=None)
        fp_fp8 = checkpoint_fingerprint(prompts_key="p1", model="m1", separator=True, quantization="fp8")
        self.assertEqual(fp_base, fp_none_str)
        self.assertNotEqual(fp_base, fp_no_sep)
        self.assertNotEqual(fp_base, fp_fp8)

    def test_roundtrip_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Non-.npz suffix must still save and load cleanly via binary file handle.
            ckpt = Path(td) / "scores.ckpt"
            fp = save_score_checkpoint(
                ckpt,
                {"years": np.zeros((1, 4), dtype=np.float32)},
                prompts_key="p1",
                model="m1",
                separator=True,
            )
            partial = load_score_checkpoint(
                ckpt, expected_fingerprint=fp, expected_shapes={"years": (3, 4)}, require_complete=False
            )
            self.assertEqual(partial["years"].shape, (1, 4))

            with self.assertRaises(ValueError):
                load_score_checkpoint(ckpt, expected_fingerprint=fp, require_complete=True)
            with self.assertRaises(ValueError):
                load_score_checkpoint(
                    ckpt, expected_fingerprint=fp, expected_shapes={"years": (3, 4)}, require_complete=True
                )
            with self.assertRaises(ValueError):
                load_score_checkpoint(ckpt, expected_fingerprint="wrong", expected_shapes={"years": (3, 4)})
            with self.assertRaises(ValueError):
                save_score_checkpoint(
                    ckpt,
                    {"model": np.zeros((1, 4), dtype=np.float32)},
                    prompts_key="p1",
                    model="m1",
                    separator=True,
                )
            with self.assertRaises(ValueError):
                save_score_checkpoint(
                    ckpt,
                    {"file": np.zeros((1, 4), dtype=np.float32)},
                    prompts_key="p1",
                    model="m1",
                    separator=True,
                )
            with self.assertRaises(ValueError):
                save_score_checkpoint(
                    ckpt,
                    {"years": np.zeros((4,), dtype=np.float32)},
                    prompts_key="p1",
                    model="m1",
                    separator=True,
                )
            with self.assertRaises(ValueError):
                save_score_checkpoint(
                    ckpt,
                    {"years": np.zeros((2, 0), dtype=np.float32)},
                    prompts_key="p1",
                    model="m1",
                    separator=True,
                )
            with self.assertRaises(ValueError):
                save_score_checkpoint(
                    ckpt,
                    {"years": np.zeros((1, 4), dtype=np.float32)},
                    fingerprint="mismatched",
                    prompts_key="p1",
                    model="m1",
                    separator=True,
                )
            with self.assertRaises(ValueError):
                save_score_checkpoint(
                    ckpt,
                    {"years": np.array([[1.0, float("nan")]], dtype=np.float32)},
                    prompts_key="p1",
                    model="m1",
                    separator=True,
                )


if __name__ == "__main__":
    unittest.main()
