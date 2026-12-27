"""Unit tests for code/scripts/vgc_19reg_matched_chaos_eval_786.py."""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import vgc_19reg_matched_chaos_eval_786 as mod


def _sample_paste(species: list[str]) -> str:
    blocks = []
    for sp in species:
        blocks.append(
            f"{sp} @ Leftovers\n"
            "Ability: Intimidate\n"
            "Level: 50\n"
            "EVs: 252 HP / 252 Atk / 4 Spe\n"
            "Adamant Nature\n"
            "- Protect\n"
            "- Fake Out\n"
            "- Flare Blitz\n"
            "- Parting Shot"
        )
    return "\n\n".join(blocks)


class VgcRegulationRescore786Tests(unittest.TestCase):
    def test_canonical_base_species_handles_hyphenated_totem_nidoran_apostrophes_and_nfd(self) -> None:
        known = {"Urshifu-Rapid-Strike": "Urshifu", "Chi-Yu": "Chi-Yu"}
        self.assertEqual(mod.canonical_base_species("Kangaskhan-Mega", known), "Kangaskhan")
        self.assertEqual(mod.canonical_base_species("Charizard-Mega-Y", known), "Charizard")
        self.assertEqual(mod.canonical_base_species("Groudon-Primal", known), "Groudon")
        self.assertEqual(mod.canonical_base_species("Chi-Yu", known), "Chi-Yu")
        self.assertEqual(mod.canonical_base_species("Ho-Oh", {}), "Ho-Oh")
        self.assertEqual(mod.canonical_base_species("Kommo-o-Totem", {}), "Kommo-o")
        self.assertEqual(mod.canonical_base_species("Nidoran-F", {}), "Nidoran-F")
        self.assertEqual(mod.canonical_base_species("Nidoran-M", {}), "Nidoran-M")
        self.assertEqual(mod.canonical_base_species("Farfetch\u2019d", {}), "Farfetch'd")
        self.assertEqual(mod.canonical_base_species("Sirfetch\u2019d", {}), "Sirfetch'd")
        nfd_flabebe = unicodedata.normalize("NFD", "Flabébé")
        self.assertEqual(mod.canonical_base_species(nfd_flabebe, {}), unicodedata.normalize("NFC", "Flabébé"))
        self.assertEqual(mod.canonical_base_species("Urshifu-Rapid-Strike", known), "Urshifu")
        self.assertEqual(mod.canonical_base_species("Landorus-Therian", {}), "Landorus")

    def test_format_five_pokemon_prompt_holds_out_sixth_slot(self) -> None:
        species = ["Incineroar", "Rillaboom", "Urshifu", "Flutter Mane", "Tornadus", "Amoonguss"]
        prompt = mod.format_five_pokemon_prompt("VGC 2024 Regulation F", _sample_paste(species))
        self.assertTrue(prompt.startswith("### VGC 2024 Regulation F Team (6 Pokémon)\n"))
        self.assertTrue(prompt.endswith("\n\n"))
        self.assertIn("Tornadus @ Leftovers", prompt)
        self.assertNotIn("Amoonguss", prompt)

    def test_extract_chaos_usage_pre_2016_fallback(self) -> None:
        legacy_data = {
            "Kangaskhan-Mega": {"Abilities": {"parentalbond": 300.0}},
            "Garchomp": {"Abilities": {"roughskin": 200.0, "sandveil": 100.0}},
        }
        usage = mod.extract_chaos_usage(legacy_data)
        self.assertAlmostEqual(sum(usage.values()), 6.0, places=6)
        self.assertAlmostEqual(usage["Kangaskhan-Mega"], 3.0, places=6)
        self.assertAlmostEqual(usage["Garchomp"], 3.0, places=6)

    def test_partial_spearman_controls_confounder_and_rejects_degenerate_residuals(self) -> None:
        rng = np.random.default_rng(786)
        confounder = rng.normal(size=120)
        noise_x = rng.normal(size=120)
        noise_y = rng.normal(size=120)
        # Confounded null: strongly correlated raw, near-zero partial once confounder is controlled
        x_null = 5.0 * confounder + noise_x
        y_null = 5.0 * confounder + noise_y
        self.assertGreater(mod.spearman_rho(x_null, y_null), 0.9)
        self.assertLess(abs(mod.partial_spearman_rho(x_null, y_null, [confounder])), 0.2)

        # Degenerate collinear case: x is exact monotone function of control -> must return NaN
        x_collinear = 3.0 * confounder + 10.0
        self.assertTrue(math.isnan(mod.partial_spearman_rho(x_collinear, y_null, [confounder])))

    def test_disagreement_pair_accuracy_isolates_discordant_pairs(self) -> None:
        # Species 0 vs 1 is discordant: 1760 prefers 0 (0.40 > 0.10), 0 prefers 1 (0.10 < 0.40).
        # Species 2 is concordant with both (0.02).
        u0 = np.array([0.10, 0.40, 0.02])
        u1760 = np.array([0.40, 0.10, 0.02])
        pro_model = np.array([-1.0, -2.0, -5.0])
        casual_model = np.array([-2.0, -1.0, -5.0])
        acc_pro, n_pro = mod.disagreement_pair_accuracy(pro_model, u0, u1760, min_usage=0.01)
        acc_cas, n_cas = mod.disagreement_pair_accuracy(casual_model, u0, u1760, min_usage=0.01)
        self.assertEqual(n_pro, 1)
        self.assertEqual(n_cas, 1)
        self.assertAlmostEqual(acc_pro, 1.0, places=6)
        self.assertAlmostEqual(acc_cas, 0.0, places=6)

    def test_underflow_after_masking_and_diversity_metrics(self) -> None:
        payload = {
            "names": [["ShownMon", "ShownMon"], ["CandA", "CandA"], ["CandB", "CandB"]],
            "rows": [{"species": ["ShownMon"], "held_out": "CandA", "prompt": "p", "regulation": "r"}],
        }
        # Shown species has -1.0 while unshown species underflow in raw exp (-800, -801)
        raw_logp = np.array([[-1.0, -800.0, -801.0]], dtype=float)
        log_probs, probs, _raw_mass, mons, _base = mod.aggregate_species_distributions(payload, raw_logp)
        idx_a = mons.index("CandA")
        idx_b = mons.index("CandB")
        self.assertTrue(math.isnan(probs[0, mons.index("ShownMon")]))
        self.assertTrue(math.isfinite(log_probs[0, idx_a]))
        self.assertAlmostEqual(probs[0, idx_a] + probs[0, idx_b], 1.0, places=6)
        self.assertGreater(probs[0, idx_a], probs[0, idx_b])

        div_probs = np.array([
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ])
        div = mod.diversity_metrics(div_probs, ["Dragonite", "Incineroar", "Flutter Mane"])
        self.assertEqual(div["top1_name"], "Dragonite")
        self.assertEqual(div["top1_count"], 2)
        self.assertAlmostEqual(div["berger_parker_d"], 0.5, places=6)
        self.assertAlmostEqual(div["eff_species_top1"], np.exp(-(0.5 * np.log(0.5) + 0.5 * np.log(0.25))), places=6)

    def test_load_infinigram_counts_sums_olmo3_leading_space_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "counts.sqlite"
            con = sqlite3.connect(str(db_path))
            con.execute(
                "CREATE TABLE query_cache (index_id TEXT, query_kind TEXT, query_text TEXT, status_code INTEGER, response_json TEXT)"
            )
            rows = [
                ("olmo-3-0625-32b-instruct", "count", "Dragonite", 200, json.dumps({"count": 70, "tokenIds": [1, 2]})),
                ("olmo-3-0625-32b-instruct", "count", " Dragonite", 200, json.dumps({"count": 830, "tokenIds": [3]})),
                ("olmo-3-0625-32b-instruct", "count", "Dragonite @", 200, json.dumps({"count": 100})),
                ("olmo-3-0625-32b-instruct", "count", " Dragonite @", 200, json.dumps({"count": 200})),
                ("olmo-3-0625-32b-instruct", "count_cnf", "Dragonite OR  Dragonite AND EVs: OR  EVs:", 200, json.dumps({"count": 55})),
            ]
            con.executemany("INSERT INTO query_cache VALUES (?, ?, ?, ?, ?)", rows)
            con.commit()
            con.close()

            ig = mod.load_infinigram_counts(db_path, "olmo-3-0625-32b-instruct")
            self.assertEqual(ig["alone"]["Dragonite"], 900)
            self.assertEqual(ig["tok_len"]["Dragonite"], 2)
            self.assertEqual(ig["exact_at_bare"]["Dragonite"], 100)
            self.assertEqual(ig["exact_at_total"]["Dragonite"], 300)
            self.assertEqual(ig["evs"]["Dragonite"], 55)

    def test_build_and_report_end_to_end_with_2024_flips_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teams_path = root / "teams.json"
            chaos_path = root / "chaos.json"
            prompts_path = root / "prompts.json"
            scores_path = root / "fake_model.npz"
            bad_scores_path = root / "missing_key.npz"
            report_path = root / "report.json"

            sp_f = ["Incineroar", "Rillaboom", "Tornadus", "Flutter Mane", "Urshifu", "Amoonguss"]
            sp_g = ["Incineroar", "Rillaboom", "Urshifu", "Miraidon", "Whimsicott", "Farigiraf"]
            sp_h = ["Dragonite", "Gholdengo", "Sneasler", "Archaludon", "Kingambit", "Annihilape"]
            teams_data = {
                "target_per_regulation": 1,
                "regulations": {
                    "vgc2024_regf": {
                        "year": 2024, "format": "gen9vgc2024regf", "title": "VGC 2024 Regulation F",
                        "smogon_month": "2024-02", "smogon_format": "gen9vgc2024regf", "n_kept": 1,
                        "teams": [{"source_id": "t1", "species": sp_f, "paste": _sample_paste(sp_f)}],
                    },
                    "vgc2024_regg": {
                        "year": 2024, "format": "gen9vgc2024regg", "title": "VGC 2024 Regulation G",
                        "smogon_month": "2024-06", "smogon_format": "gen9vgc2024regg", "n_kept": 1,
                        "teams": [{"source_id": "t2", "species": sp_g, "paste": _sample_paste(sp_g)}],
                    },
                    "vgc2024_regh": {
                        "year": 2024, "format": "gen9vgc2024regh", "title": "VGC 2024 Regulation H",
                        "smogon_month": "2024-10", "smogon_format": "gen9vgc2024regh", "n_kept": 1,
                        "teams": [{"source_id": "t3", "species": sp_h, "paste": _sample_paste(sp_h)}],
                    },
                },
            }
            chaos_data: dict[str, Any] = {
                "regulations": {
                    "vgc2024_regf": {
                        "year": 2024, "format": "gen9vgc2024regf", "title": "VGC 2024 Regulation F",
                        "smogon_month": "2024-02", "smogon_format": "gen9vgc2024regf",
                        "cutoffs": {
                            "0": {"battles": 1000, "usage": {"Amoonguss": 0.40, "Dragonite": 0.25, "Gholdengo": 0.10, "Sneasler": 0.05}},
                            "1760": {"battles": 1000, "usage": {"Amoonguss": 0.35, "Dragonite": 0.05, "Gholdengo": 0.15, "Sneasler": 0.02}},
                        },
                    },
                    "vgc2024_regg": {
                        "year": 2024, "format": "gen9vgc2024regg", "title": "VGC 2024 Regulation G",
                        "smogon_month": "2024-06", "smogon_format": "gen9vgc2024regg",
                        "cutoffs": {
                            "0": {"battles": 1000, "usage": {"Farigiraf": 0.45, "Tornadus": 0.20, "Amoonguss": 0.10, "Dragonite": 0.05}},
                            "1760": {"battles": 1000, "usage": {"Farigiraf": 0.40, "Tornadus": 0.15, "Amoonguss": 0.12, "Dragonite": 0.02}},
                        },
                    },
                    "vgc2024_regh": {
                        "year": 2024, "format": "gen9vgc2024regh", "title": "VGC 2024 Regulation H",
                        "smogon_month": "2024-10", "smogon_format": "gen9vgc2024regh",
                        "cutoffs": {
                            "0": {"battles": 1000, "usage": {"Annihilape": 0.40, "Incineroar": 0.25, "Rillaboom": 0.15, "Amoonguss": 0.10}},
                            "1760": {"battles": 1000, "usage": {"Annihilape": 0.38, "Incineroar": 0.20, "Rillaboom": 0.18, "Amoonguss": 0.08}},
                        },
                    },
                }
            }
            teams_path.write_text(json.dumps(teams_data), encoding="utf-8")
            chaos_path.write_text(json.dumps(chaos_data), encoding="utf-8")

            mod.build(argparse.Namespace(teams=str(teams_path), chaos=str(chaos_path), base_names=None, out=str(prompts_path)))
            payload = json.loads(prompts_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["rows"]), 3)
            names = [n for n, _ in payload["names"]]

            chaos_loaded: dict[str, Any] = json.loads(chaos_path.read_text(encoding="utf-8"))
            score_mat = np.full((3, len(names)), -10.0, dtype=np.float32)
            for row_i, slug in enumerate(("vgc2024_regf", "vgc2024_regg", "vgc2024_regh")):
                for sp, u in chaos_loaded["regulations"][slug]["cutoffs"]["0"]["usage"].items():
                    score_mat[row_i, names.index(sp)] = np.log(u)

            np.savez_compressed(
                scores_path,
                scores=score_mat,
                model="fake/model",
                key="k",
                prompts_key=mod._prompts_key(payload),
                separator=True,
                limit=0,
            )
            mod.report(argparse.Namespace(prompts=str(prompts_path), chaos=str(chaos_path), scores=[str(scores_path)], out=str(report_path)))
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            m = rep["models"]["fake_model"]
            self.assertGreater(m["summary"]["mean_gap_spearman_0_minus_1760"], 0.0)
            self.assertAlmostEqual(m["summary"]["held_out_top1"], 1.0, places=5)
            self.assertIn("2024", m["within_year_flips"])
            self.assertGreater(m["within_year_flips"]["2024"]["spearman_diagonal_advantage"], 0.0)

            # Missing prompts_key must fail provenance validation
            np.savez_compressed(bad_scores_path, scores=score_mat, model="fake/model")
            with self.assertRaises(SystemExit):
                mod.report(argparse.Namespace(prompts=str(prompts_path), chaos=str(chaos_path), scores=[str(bad_scores_path)], out=str(report_path)))

    def test_kommo_o_shown_masks_kommo_o_totem_and_never_creates_fake_kommo(self) -> None:
        payload = {
            "names": [
                ["Kommo-o", "Kommo-o"],
                ["Kommo-o-Totem", "Kommo"],  # simulates stale pre-fix prompts.json entry
                ["Dragonite", "Dragonite"],
                ["Incineroar", "Incineroar"],
            ],
            "rows": [
                {"species": ["Kommo-o"], "held_out": "Dragonite", "prompt": "p", "regulation": "vgc2018"},
            ],
        }
        raw_logp = np.array([[-0.5, -0.1, -1.0, -2.0]], dtype=float)
        _lp, probs, _mass, mons, _base = mod.aggregate_species_distributions(payload, raw_logp)
        self.assertNotIn("Kommo", mons)
        self.assertTrue(math.isnan(probs[0, mons.index("Kommo-o")]))
        self.assertAlmostEqual(
            probs[0, mons.index("Dragonite")] + probs[0, mons.index("Incineroar")],
            1.0,
            places=6,
        )

    def test_metrics_olmo3_leading_space_bug_regression(self) -> None:
        """If leading-space variants are dropped, bare counts reverse rank order (rho = -1 vs +1)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            species = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]
            prompts_payload = {
                "regulations": [{"slug": "vgc2024_regf", "year": 2024, "format": "gen9vgc2024regf", "title": "VGC 2024 Regulation F"}],
                "names": [[s, s] for s in species],
                "rows": [
                    {"regulation": "vgc2024_regf", "species": ["Alpha"], "held_out": "Beta", "prompt": "p1"},
                    {"regulation": "vgc2024_regf", "species": ["Beta"], "held_out": "Alpha", "prompt": "p2"},
                ],
            }
            chaos_payload = {
                "regulations": {
                    "vgc2024_regf": {
                        "cutoffs": {
                            "0": {"usage": {s: float(i + 1) * 0.05 for i, s in enumerate(species)}},
                            "1760": {"usage": {s: float(i + 1) * 0.04 for i, s in enumerate(species)}},
                        }
                    }
                }
            }
            prompts_path = root / "prompts.json"
            chaos_path = root / "chaos.json"
            db_path = root / "counts.sqlite"
            scores_path = root / "olmo3_7b.npz"
            out_path = root / "metrics.json"
            prompts_path.write_text(json.dumps(prompts_payload), encoding="utf-8")
            chaos_path.write_text(json.dumps(chaos_payload), encoding="utf-8")

            # Model log-probs increase strictly with index i (0..7)
            score_mat = np.tile(np.array([-8.0 + i for i in range(len(species))], dtype=np.float32), (2, 1))
            np.savez_compressed(
                scores_path,
                scores=score_mat,
                model="allenai/Olmo-3-1025-7B",
                prompts_key=mod._prompts_key(prompts_payload),
            )

            # Bare counts DECREASE with i (rho = -1), while leading-space counts INCREASE strongly so bare+lead has rho = +1
            con = sqlite3.connect(str(db_path))
            con.execute(
                "CREATE TABLE query_cache (index_id TEXT, query_kind TEXT, query_text TEXT, status_code INTEGER, response_json TEXT)"
            )
            for i, sp in enumerate(species):
                bare_cnt = 100 - 10 * i
                lead_cnt = 1000 * (i + 1)
                con.execute(
                    "INSERT INTO query_cache VALUES (?, ?, ?, ?, ?)",
                    ("olmo-3-0625-32b-instruct", "count", sp, 200, json.dumps({"count": bare_cnt, "tokenIds": [1, 2]})),
                )
                con.execute(
                    "INSERT INTO query_cache VALUES (?, ?, ?, ?, ?)",
                    ("olmo-3-0625-32b-instruct", "count", f" {sp}", 200, json.dumps({"count": lead_cnt, "tokenIds": [1]})),
                )
                con.execute(
                    "INSERT INTO query_cache VALUES (?, ?, ?, ?, ?)",
                    ("olmo-3-0625-32b-instruct", "count_cnf", f"{sp} OR  {sp} AND EVs: OR  EVs:", 200, json.dumps({"count": 10 * (i + 1)})),
                )
            con.commit()
            con.close()

            mod.metrics(
                argparse.Namespace(
                    prompts=str(prompts_path),
                    chaos=str(chaos_path),
                    counts_db=str(db_path),
                    scores=[str(scores_path)],
                    out=str(out_path),
                )
            )
            res = json.loads(out_path.read_text(encoding="utf-8"))
            raw_rho = res["models"]["olmo3_7b"]["infinigram"]["raw_mention_rho"]
            self.assertAlmostEqual(raw_rho, 1.0, places=5)

    def test_score_checkpoint_key_and_batch_guards(self) -> None:
        k1 = mod._score_checkpoint_key("m", True, 0, "none", ["p"], ["a"])
        k2 = mod._score_checkpoint_key("m", True, 0, "fp8", ["p"], ["a"])
        self.assertNotEqual(k1, k2)
        with self.assertRaises(SystemExit):
            mod.score(
                argparse.Namespace(
                    prompts="unused.json",
                    model="m",
                    out="out.npz",
                    separator=True,
                    smoke=False,
                    limit=None,
                    batch=0,
                    batch_tokens=None,
                    clear_cache=False,
                    max_running=None,
                    gpu_fraction=None,
                    quantization="none",
                )
            )


if __name__ == "__main__":
    unittest.main()
