"""Run: /tmp/vgc-pilot/.venv/bin/python scripts/test_foul_play_surrogates.py  (no battles, no laptop DB; CI runs it).

Tests the issue #507 Foul Play surrogate library (src/foul_play_surrogates.py) and benchmark
runner (src/foul_play_surrogate_benchmark.py) at their public seams:
  1. SpeciesBoundFeatureMap: exact 0.0 slot-order invariance, fold-local vocab isolation, nonzero delta
     on held-item swaps and Stat-Point spread swaps, and functional dead-item indicator increment on
     the canonical Kingambit @ Black Glasses + Whimsicott @ Focus Sash swap.
  2. All four surrogate arms (surr_ridge_bag49, surr_ridge_species_bound, surr_xgb_species_bound,
     surr_deepsets_mlp) + surr_train_mean: output bounds, predict_with_std, exact 0.0 slot-order
     invariance, Deep Sets architectural symmetry (canonicalize=False < 1e-5), and exact repeatability.
  3. Sensitivity contract: surr_ridge_bag49 has 0.0 delta on item swaps & spread swaps; species-bound
     surrogates and Deep Sets detect species-item signal and clean->dead item swaps.
  4. End-to-end synthetic CV, swap probes, decision rule, ECharts figures, and Markdown report.
"""
from __future__ import annotations

import copy
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import foul_play_matchup_predictor as MP
import foul_play_surrogate_benchmark as SB
import foul_play_surrogates as SR


REAL_SLOTS = [
    ("Kingambit", "Defiant", ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Protect"], "Adamant"),
    ("Whimsicott", "Prankster", ["Tailwind", "Moonblast", "Encore", "Protect"], "Timid"),
    ("Incineroar", "Intimidate", ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"], "Careful"),
    ("Garchomp", "Rough Skin", ["Earthquake", "Dragon Claw", "Stomping Tantrum", "Protect"], "Jolly"),
    ("Basculegion", "Swift Swim", ["Wave Crash", "Last Respects", "Flip Turn", "Aqua Jet"], "Adamant"),
    ("Flutter Mane", "Protosynthesis", ["Moonblast", "Shadow Ball", "Dazzling Gleam", "Protect"], "Timid"),
    ("Rillaboom", "Grassy Surge", ["Fake Out", "Grassy Glide", "Wood Hammer", "U-turn"], "Adamant"),
    ("Amoonguss", "Regenerator", ["Spore", "Rage Powder", "Pollen Puff", "Protect"], "Bold"),
    ("Pelipper", "Drizzle", ["Hurricane", "Weather Ball", "Tailwind", "Protect"], "Modest"),
    ("Archaludon", "Stamina", ["Electro Shot", "Flash Cannon", "Body Press", "Protect"], "Modest"),
    ("Torkoal", "Drought", ["Eruption", "Heat Wave", "Earth Power", "Protect"], "Quiet"),
    ("Indeedee-F", "Psychic Surge", ["Follow Me", "Psychic", "Helping Hand", "Trick Room"], "Bold"),
]
ITEMS = ["Black Glasses", "Mystic Water", "Focus Sash", "Life Orb", "Sitrus Berry", "Safety Goggles", "Choice Scarf", "Leftovers"]


def make_realistic_team(idx: int, rng: random.Random) -> list[dict]:
    chosen = rng.sample(REAL_SLOTS, 6)
    items = rng.sample(ITEMS, 6)
    slots = []
    for j, (sp, ab, moves, nat) in enumerate(chosen):
        spe = (idx * 7 + j * 5) % 33
        hp = min(32, max(0, 66 - spe - 20))
        slots.append(
            {
                "species": sp,
                "ability": ab,
                "item": items[j],
                "nature": nat,
                "moves": list(moves),
                "evs": {"HP": hp, "Atk": 16 if j % 2 == 0 else 0, "Def": 4, "SpA": 0 if j % 2 == 0 else 16, "SpD": 2, "Spe": spe},
            }
        )
    return slots


def make_synthetic_dataset(n: int = 40, seed: int = 419):
    rng = random.Random(seed)
    team_ids = list(range(1000, 1000 + n))
    teams = {tid: make_realistic_team(i, rng) for i, tid in enumerate(team_ids)}
    wr49, turns49 = {}, {}
    for tid, slots in teams.items():
        dead = sum(SR.slot_functional_features(s)[:6].sum() for s in slots)
        has_tr = sum(1.0 for s in slots if "Trick Room" in s["moves"])
        has_inc = sum(1.0 for s in slots if s["species"] == "Incineroar")
        wr = 0.42 - 0.04 * dead + 0.05 * has_inc - 0.02 * has_tr + rng.uniform(-0.01, 0.01)
        tu = 8.2 + 0.7 * has_tr + 0.4 * has_inc + rng.uniform(-0.1, 0.1)
        wr49[tid] = float(np.clip(wr, 0.02, 0.95))
        turns49[tid] = float(max(tu, 2.0))
    return team_ids, teams, wr49, turns49


class TestSpeciesBoundFeatures(unittest.TestCase):
    def test_six_orthogonal_dead_item_categories(self):
        # Every rule paired with both a dead case and an active case
        cases = [
            # 1. Wrong Mega Stone vs matching Mega Stone
            ({"species": "Kingambit", "ability": "Defiant", "item": "Charizardite Y", "moves": ["Kowtow Cleave"]}, "dead_wrong_mega_stone"),
            ({"species": "Charizard", "ability": "Blaze", "item": "Charizardite Y", "moves": ["Heat Wave"]}, "active_mega_stone"),
            # 2. Dead vs active type-boost item
            ({"species": "Whimsicott", "ability": "Prankster", "item": "Black Glasses", "moves": ["Moonblast", "Tailwind"]}, "dead_type_boost"),
            ({"species": "Kingambit", "ability": "Defiant", "item": "Black Glasses", "moves": ["Kowtow Cleave"]}, "active_type_boost"),
            # 3. Dead vs active resist berry
            ({"species": "Garchomp", "ability": "Rough Skin", "item": "Chople Berry", "moves": ["Earthquake"]}, "dead_resist_berry"),
            ({"species": "Kingambit", "ability": "Defiant", "item": "Chople Berry", "moves": ["Kowtow Cleave"]}, "active_resist_berry"),
            # 4. Dead vs active stat/category/attack-only boost items
            ({"species": "Whimsicott", "ability": "Prankster", "item": "Choice Band", "moves": ["Moonblast", "Tailwind"]}, "dead_stat_boost"),
            ({"species": "Kingambit", "ability": "Defiant", "item": "Choice Band", "moves": ["Kowtow Cleave", "Iron Head"]}, "active_other"),
            ({"species": "Kingambit", "ability": "Defiant", "item": "Choice Specs", "moves": ["Kowtow Cleave", "Protect"]}, "dead_stat_boost"),
            ({"species": "Whimsicott", "ability": "Prankster", "item": "Choice Specs", "moves": ["Moonblast", "Dazzling Gleam"]}, "active_other"),
            ({"species": "Kingambit", "ability": "Defiant", "item": "Eviolite", "moves": ["Kowtow Cleave"]}, "dead_stat_boost"),
            ({"species": "Porygon2", "ability": "Download", "item": "Eviolite", "moves": ["Ice Beam", "Trick Room"]}, "active_other"),
            ({"species": "Incineroar", "ability": "Intimidate", "item": "Booster Energy", "moves": ["Fake Out"]}, "dead_stat_boost"),
            ({"species": "Flutter Mane", "ability": "Protosynthesis", "item": "Booster Energy", "moves": ["Moonblast"]}, "active_other"),
            ({"species": "Amoonguss", "ability": "Regenerator", "item": "Assault Vest", "moves": ["Spore", "Rage Powder", "Protect", "Pollen Puff"]}, "dead_stat_boost"),
            ({"species": "Incineroar", "ability": "Intimidate", "item": "Assault Vest", "moves": ["Fake Out", "Flare Blitz", "Knock Off", "U-turn"]}, "active_other"),
            ({"species": "Klefki", "ability": "Prankster", "item": "Life Orb", "moves": ["Calm Mind", "Protect", "Reflect", "Trick Room"]}, "dead_stat_boost"),
            ({"species": "Whimsicott", "ability": "Prankster", "item": "Life Orb", "moves": ["Moonblast", "Tailwind", "Encore", "Protect"]}, "active_other"),
            ({"species": "Whimsicott", "ability": "Prankster", "item": "Expert Belt", "moves": ["Tailwind", "Encore", "Helping Hand", "Protect"]}, "dead_stat_boost"),
            ({"species": "Garchomp", "ability": "Rough Skin", "item": "Expert Belt", "moves": ["Earthquake", "Dragon Claw", "Protect"]}, "active_other"),
            ({"species": "Lycanroc-Dusk", "ability": "Tough Claws", "item": "Scope Lens", "moves": ["Bulk Up", "Howl", "Protect", "Scary Face"]}, "dead_stat_boost"),
            ({"species": "Lycanroc-Dusk", "ability": "Tough Claws", "item": "Scope Lens", "moves": ["Rock Slide", "Close Combat", "Protect"]}, "active_other"),
            ({"species": "Sinistcha", "ability": "Hospitality", "item": "Shell Bell", "moves": ["Life Dew", "Protect", "Rage Powder", "Trick Room"]}, "dead_stat_boost"),
            ({"species": "Sinistcha", "ability": "Hospitality", "item": "Shell Bell", "moves": ["Matcha Gotcha", "Protect", "Rage Powder", "Trick Room"]}, "active_other"),
            ({"species": "Corviknight", "ability": "Mirror Armor", "item": "Metronome", "moves": ["Bulk Up", "Protect", "Rain Dance", "Tailwind"]}, "dead_stat_boost"),
            ({"species": "Corviknight", "ability": "Mirror Armor", "item": "Metronome", "moves": ["Brave Bird", "Protect", "Tailwind"]}, "active_other"),
            ({"species": "Corviknight", "ability": "Mirror Armor", "item": "King's Rock", "moves": ["Light Screen", "Protect", "Scary Face", "Taunt"]}, "dead_stat_boost"),
            ({"species": "Garchomp", "ability": "Rough Skin", "item": "King's Rock", "moves": ["Rock Slide", "Earthquake", "Protect"]}, "active_other"),
            # 5. Dead vs active utility items (including Wide Lens / Zoom Lens)
            ({"species": "Incineroar", "ability": "Intimidate", "item": "Light Clay", "moves": ["Fake Out", "Flare Blitz"]}, "dead_utility"),
            ({"species": "Klefki", "ability": "Prankster", "item": "Light Clay", "moves": ["Reflect", "Light Screen", "Protect"]}, "active_other"),
            ({"species": "Incineroar", "ability": "Intimidate", "item": "Throat Spray", "moves": ["Fake Out", "Flare Blitz"]}, "dead_utility"),
            ({"species": "Sylveon", "ability": "Pixilate", "item": "Throat Spray", "moves": ["Hyper Voice", "Protect"]}, "active_other"),
            ({"species": "Incineroar", "ability": "Intimidate", "item": "Loaded Dice", "moves": ["Fake Out", "Flare Blitz"]}, "dead_utility"),
            ({"species": "Garchomp", "ability": "Rough Skin", "item": "Loaded Dice", "moves": ["Scale Shot", "Earthquake", "Protect"]}, "active_other"),
            ({"species": "Whimsicott", "ability": "Prankster", "item": "Wide Lens", "moves": ["Dazzling Gleam", "Encore", "Tailwind", "U-turn"]}, "dead_utility"),
            ({"species": "Gengar", "ability": "Cursed Body", "item": "Wide Lens", "moves": ["Ice Punch", "Protect", "Psychic Noise", "Sludge Bomb"]}, "dead_utility"),
            ({"species": "Charizard", "ability": "Blaze", "item": "Wide Lens", "moves": ["Heat Wave", "Protect", "Air Slash", "Solar Beam"]}, "active_other"),
            ({"species": "Whimsicott", "ability": "Prankster", "item": "Zoom Lens", "moves": ["Dazzling Gleam", "Moonblast", "Protect", "Solar Beam"]}, "dead_utility"),
            ({"species": "Gengar", "ability": "Cursed Body", "item": "Zoom Lens", "moves": ["Will-O-Wisp", "Sludge Bomb", "Protect"]}, "active_other"),
            # 6. Empty item
            ({"species": "Incineroar", "ability": "Intimidate", "item": "", "moves": ["Fake Out", "Flare Blitz"]}, "empty_item"),
        ]
        for slot, expected in cases:
            self.assertEqual(SR.classify_slot_item_category(slot), expected, slot)
            vec = SR.slot_functional_features(slot)
            # Orthogonal one-hot invariant: at most one of the 9 dead/active item buckets is active
            self.assertLessEqual(float(vec[:9].sum()), 1.0, slot)

    def test_slot_and_move_order_invariance_and_swap_sensitivity(self):
        _, teams, _, _ = make_synthetic_dataset(24, seed=7)
        tlist = list(teams.values())
        fmap = SR.SpeciesBoundFeatureMap.fit(tlist, min_pair=2, min_bound=2, min_sp_species=2)
        base_map = MP.FeatureMap.fit(tlist, min_pair=2)

        rng = random.Random(99)
        permuted = []
        for team in tlist:
            cp = [copy.deepcopy(s) for s in team]
            for s in cp:
                rng.shuffle(s["moves"])
            rng.shuffle(cp)
            permuted.append(cp)
        self.assertEqual(float(np.max(np.abs(fmap.transform(tlist) - fmap.transform(permuted)))), 0.0)

        clean, swapped = SB._canonical_kingambit_whimsicott_pair()
        self.assertEqual(float(np.max(np.abs(base_map.transform([clean]) - base_map.transform([swapped])))), 0.0)
        x_clean, x_swap = fmap.transform([clean])[0], fmap.transform([swapped])[0]
        self.assertGreater(float(np.max(np.abs(x_clean - x_swap))), 0.0)
        dead_idx = fmap.feature_names.index("func:dead_type_boost")
        self.assertGreater(x_swap[dead_idx], x_clean[dead_idx])

        sp_swap = SB._swap_spreads(clean, 0, 1)
        self.assertEqual(float(np.max(np.abs(base_map.transform([clean]) - base_map.transform([sp_swap])))), 0.0)
        self.assertGreater(float(np.max(np.abs(fmap.transform([clean]) - fmap.transform([sp_swap])))), 0.0)

    def test_fold_local_vocab_ignores_unseen_test_tokens(self):
        _, teams, _, _ = make_synthetic_dataset(20, seed=11)
        train = list(teams.values())[:15]
        fmap = SR.SpeciesBoundFeatureMap.fit(train, min_pair=2, min_bound=2, min_sp_species=2)
        test_team = copy.deepcopy(train[0])
        test_team[0]["species"] = "UnseenMonXYZ"
        test_team[0]["item"] = "UnseenItemXYZ"
        vec = fmap.transform([test_team])
        self.assertEqual(vec.shape, (1, fmap.dim))
        self.assertTrue(np.all(np.isfinite(vec)))


class TestSurrogateModelsAndBenchmark(unittest.TestCase):
    def test_all_arms_invariance_repeatability_and_bounds(self):
        team_ids, teams, wr49, turns49 = make_synthetic_dataset(36, seed=419)
        tlist = [teams[t] for t in team_ids]
        y_wr = np.array([wr49[t] for t in team_ids])
        y_tu = np.array([turns49[t] for t in team_ids])

        models = {}
        for arm_id in (*SR.PRIMARY_ARMS, "surr_train_mean"):
            if arm_id == "surr_xgb_species_bound":
                m = SR.SpeciesBoundXGBSurrogate.fit(
                    tlist, y_wr, y_tu, seed=419, min_pair=2, min_bound=2, min_sp_species=2, grid=((2, 5.0, 0.5),), n_bag=2
                )
                m2 = SR.SpeciesBoundXGBSurrogate.fit(
                    tlist, y_wr, y_tu, seed=419, min_pair=2, min_bound=2, min_sp_species=2, grid=((2, 5.0, 0.5),), n_bag=2
                )
            elif arm_id == "surr_deepsets_mlp":
                m = SR.DeepSetsSurrogate.fit(tlist, y_wr, y_tu, seed=419, n_members=2, max_epochs=25, patience=10)
                m2 = SR.DeepSetsSurrogate.fit(tlist, y_wr, y_tu, seed=419, n_members=2, max_epochs=25, patience=10)
            else:
                m = SR.fit_surrogate(arm_id, tlist, y_wr, y_tu, seed=419)
                m2 = SR.fit_surrogate(arm_id, tlist, y_wr, y_tu, seed=419)

            pw, sw, pt, st = m.predict_with_std(tlist)
            self.assertTrue(np.all((pw >= 0.0) & (pw <= 1.0)))
            self.assertTrue(np.all(pt >= 1.0))
            self.assertTrue(np.all(sw >= 0.0) and np.all(st >= 0.0))
            pw2, pt2 = m2.predict(tlist)
            self.assertEqual(float(np.max(np.abs(pw - pw2))), 0.0)
            self.assertEqual(float(np.max(np.abs(pt - pt2))), 0.0)
            models[arm_id] = m

        inv = SB.probe_slot_order_invariance(models, tlist[:12], seed=419)
        self.assertTrue(inv["passed"], inv)

        # Verify Deep Sets itself (even with canonicalize=False) has zero slot-index dependence (< 1e-5 float32 rounding)
        ds = models["surr_deepsets_mlp"]
        rng = random.Random(123)
        shuf = [rng.sample(team, len(team)) for team in tlist[:12]]
        w_a, t_a = ds.predict(tlist[:12], canonicalize=False)
        w_b, t_b = ds.predict(shuf, canonicalize=False)
        self.assertLess(float(np.max(np.abs(w_a - w_b))), 1e-5)
        self.assertLess(float(np.max(np.abs(t_a - t_b))), 1e-4)

        # Bag-of-fields ridge is blind to canonical item swap; species-bound ridge detects negative dead-item shift
        clean, swapped = SB._canonical_kingambit_whimsicott_pair()
        bw, _ = models["surr_ridge_bag49"].predict([clean, swapped])
        self.assertEqual(float(bw[1] - bw[0]), 0.0)
        sw_r, _ = models["surr_ridge_species_bound"].predict([clean, swapped])
        self.assertLess(float(sw_r[1] - sw_r[0]), 0.0)

    def test_synthetic_end_to_end_report_and_figures(self):
        team_ids, teams, wr49, turns49 = make_synthetic_dataset(30, seed=419)
        folds = MP.make_folds(team_ids, k=3, seed=419)
        arms = ("surr_ridge_bag49", "surr_ridge_species_bound", "surr_train_mean")
        cv, fold_models = SB.evaluate_cv(team_ids, teams, wr49, turns49, folds, arms, boot=200, seed=419, keep_models=True)
        full_models, speed = SB.benchmark_full_refit_and_inference(team_ids, teams, wr49, turns49, arms, infer_n=60, seed=419)
        swaps = SB.run_swap_probes(team_ids, teams, folds, fold_models, full_models, n=10, seed=419)
        self.assertEqual(swaps["general_item_swap"]["surr_ridge_bag49"]["wr_nonzero_share"], 0.0)
        self.assertEqual(swaps["spread_swap"]["surr_ridge_bag49"]["wr_nonzero_share"], 0.0)
        self.assertGreater(swaps["single_sp_edit"]["surr_ridge_species_bound"]["wr_nonzero_share"], 0.0)
        self.assertGreater(swaps["clean_to_dead_item_swap"]["surr_ridge_species_bound"]["wr_nonzero_share"], 0.0)
        self.assertLess(swaps["clean_to_dead_item_swap"]["surr_ridge_species_bound"]["wr_mean_delta"], 0.0)
        self.assertIn("z_std", cv["wr49"]["arms"]["surr_ridge_species_bound"]["uncertainty"])

        # Build a complete synthetic payload for all 8 arms by duplicating metrics so figure/report builders run end-to-end
        full_arms = list(SB.ALL_RUN_ARMS)
        for target_key in ("wr49", "turns49"):
            for a in full_arms:
                if a not in cv[target_key]["arms"]:
                    cv[target_key]["arms"][a] = copy.deepcopy(cv[target_key]["arms"]["surr_ridge_species_bound"])
                    cv[target_key]["arms"][a]["reader_name"] = SR.ARM_SPECS[a].reader_name
                    cv[target_key]["comparisons"][f"{a}_minus_surr_ridge_bag49"] = copy.deepcopy(
                        cv[target_key]["comparisons"]["surr_ridge_species_bound_minus_surr_ridge_bag49"]
                    )
        for a in full_arms:
            if a not in speed:
                speed[a] = copy.deepcopy(speed["surr_ridge_species_bound"])
            for sk in ("general_item_swap", "clean_to_dead_item_swap", "spread_swap", "single_sp_edit", "canonical_kingambit_whimsicott"):
                if a not in swaps[sk]:
                    swaps[sk][a] = copy.deepcopy(swaps[sk]["surr_ridge_species_bound"])

        inv = {a: {"max_wr_diff": 0.0, "max_turns_diff": 0.0, "passed": True} for a in full_arms}
        payload = {
            "battle_noise_floor": {"wr49_rmse_floor": 0.0386, "turns49_rmse_floor": 0.2717},
            "preflight": {"invariance_slot_order": {"per_arm": inv, "passed": True}},
            "standard_cv": cv,
            "grouped_cv": cv,
            "swap_probes": swaps,
            "speed": speed,
        }
        payload["decision"] = SB.decide_winner(payload)
        self.assertIn(payload["decision"]["status"], ("winner_selected", "refuted"))
        md = SB.format_markdown_report(payload)
        self.assertIn("Decision:", md)
        with tempfile.TemporaryDirectory() as td:
            paths = SB.write_storyboard_figures(payload, Path(td))
            self.assertEqual(len(paths), 4)
            for p in paths:
                self.assertTrue(p.exists() and "echarts" in p.read_text())

    def test_weighted_targets_supports_one_and_two_games_per_cell(self):
        top50 = {10: 1.0, 20: 2.0}
        games_1 = {(1, 10): {0: (1.0, 6)}, (1, 20): {0: (0.0, 9)}, (2, 10): {0: (0.5, 8)}, (2, 20): {0: (1.0, 10)}}
        res1 = SB._weighted_targets([1, 2], top50, games_1)
        self.assertAlmostEqual(res1["wr49"][1], 1.0 / 3.0)
        self.assertAlmostEqual(res1["turns49"][1], (6.0 + 18.0) / 3.0)
        self.assertIsNone(res1["noise_floor"]["wr49_split_r"])

        games_2 = {
            (1, 10): {0: (1.0, 6), 1: (0.0, 8)},
            (1, 20): {0: (0.0, 9), 1: (1.0, 11)},
            (2, 10): {0: (1.0, 7), 1: (1.0, 7)},
            (2, 20): {0: (1.0, 10), 1: (1.0, 12)},
        }
        res2 = SB._weighted_targets([1, 2], top50, games_2)
        self.assertAlmostEqual(res2["wr49"][1], 0.5)
        self.assertGreater(res2["noise_floor"]["wr49_rmse_floor"], 0.0)
        self.assertGreater(res2["noise_floor"]["turns49_rmse_floor"], 0.0)

    def test_bc_arms_invariance_uncertainty_and_serialization_roundtrip(self):
        team_ids, teams, wr49, turns49 = make_synthetic_dataset(36, seed=709)
        t_list = [teams[t] for t in team_ids]
        y_wr = np.array([wr49[t] for t in team_ids], dtype=np.float64)
        y_tu = np.array([turns49[t] for t in team_ids], dtype=np.float64)
        rng = np.random.default_rng(709)
        bc_wr = np.clip(0.1 + 0.85 * y_wr + rng.normal(0.0, 0.03, len(y_wr)), 0.01, 0.99)
        rng_py = random.Random(709)
        shuffled = [rng_py.sample(copy.deepcopy(t), 6) for t in t_list[:10]]

        # BC control arms
        for ctrl in SR.BC_CONTROL_ARMS:
            mc = SR.fit_surrogate(ctrl, t_list, y_wr, y_tu, seed=709, bc_wr=bc_wr)
            pw, sw, pt, st = mc.predict_with_std(t_list[:10], bc_wr=bc_wr[:10])
            self.assertTrue(np.all((pw >= 0.0) & (pw <= 1.0)))
            self.assertTrue(np.all(sw >= 0.0) and np.all(pt >= 1.0) and np.all(st >= 0.0))

        # All 4 BC surrogate families + serialization round-trip
        models = {
            "ridge_bag_bc": SR.BagOfFieldsRidgeSurrogate.fit(
                t_list, y_wr, y_tu, use_bc=True, bc_wr=bc_wr, min_pair=2, lam_grid=(1.0, 10.0), target_noise_var=0.001
            ),
            "ridge_sb_bc": SR.SpeciesBoundRidgeSurrogate.fit(
                t_list, y_wr, y_tu, use_bc=True, bc_wr=bc_wr, min_pair=2, min_bound=2, min_sp_species=2,
                lam_grid=(1.0, 10.0), func_lam_grid=(1.0,), target_noise_var=0.001,
            ),
            "xgb_sb_bc": SR.SpeciesBoundXGBSurrogate.fit(
                t_list, y_wr, y_tu, use_bc=True, bc_wr=bc_wr, seed=709, min_pair=2, min_bound=2, min_sp_species=2,
                grid=((2, 5.0, 0.6),), n_bag=2,
            ),
            "ds_bc": SR.DeepSetsSurrogate.fit(
                t_list, y_wr, y_tu, use_bc=True, bc_wr=bc_wr, seed=709, n_members=2, max_epochs=25, patience=10
            ),
            "ds_only": SR.DeepSetsSurrogate.fit(
                t_list, y_wr, y_tu, use_bc=False, seed=709, n_members=2, max_epochs=25, patience=10
            ),
            "ridge_sb_only": SR.SpeciesBoundRidgeSurrogate.fit(
                t_list, y_wr, y_tu, use_bc=False, min_pair=2, min_bound=2, min_sp_species=2,
                lam_grid=(1.0, 10.0), func_lam_grid=(1.0,), target_noise_var=0.001,
            ),
            "train_mean": SR.TrainMeanSurrogate.fit(t_list, y_wr, y_tu),
            "bc_id": SR.BcIdentitySurrogate.fit(t_list, y_wr, y_tu, bc_wr=bc_wr),
            "bc_cal": SR.BcLinearCalibrationSurrogate.fit(t_list, y_wr, y_tu, bc_wr=bc_wr),
        }
        stamp = {"predictor_name": "test_p15_v1", "target_policy_id": 15, "fit_date": "2026-12-14"}
        with tempfile.TemporaryDirectory() as td:
            for name, m in models.items():
                uses_bc = bool(getattr(m, "use_bc", False) or isinstance(m, (SR.BcIdentitySurrogate, SR.BcLinearCalibrationSurrogate)))
                bc_in = bc_wr[:10] if uses_bc else None
                pw0, sw0, pt0, st0 = m.predict_with_std(t_list[:10], bc_wr=bc_in)
                pw_sh, pt_sh = m.predict(shuffled, bc_wr=bc_in)
                self.assertEqual(float(np.max(np.abs(pw0 - pw_sh))), 0.0, msg=f"{name} wr invariance")
                self.assertEqual(float(np.max(np.abs(pt0 - pt_sh))), 0.0, msg=f"{name} turns invariance")
                self.assertTrue(np.all((pw0 >= 0.0) & (pw0 <= 1.0)))

                saved = SR.save_surrogate(m, Path(td) / name, version_stamp=stamp)
                if (saved / "weights.npz").exists():
                    with np.load(saved / "weights.npz", allow_pickle=False) as arrs:
                        self.assertNotIn("allow_pickle", arrs.files)
                loaded, loaded_stamp = SR.load_surrogate(saved)
                self.assertEqual(loaded_stamp, stamp)
                pw1, sw1, pt1, st1 = loaded.predict_with_std(t_list[:10], bc_wr=bc_in)
                np.testing.assert_allclose(pw0, pw1, atol=1e-7)
                np.testing.assert_allclose(sw0, sw1, atol=1e-7)
                np.testing.assert_allclose(pt0, pt1, atol=1e-7)
                np.testing.assert_allclose(st0, st1, atol=1e-7)

        # Extra 1-battle BC sampling variance strictly widens Ridge posterior SD vs 2-battle input
        rm = models["ridge_sb_bc"]
        _, sd2, ep2 = rm.predict_wr_decomp(t_list[:10], bc_wr=bc_wr[:10], bc_battles=np.full(10, 98), bc_opponents=np.full(10, 49))
        _, sd1, ep1 = rm.predict_wr_decomp(t_list[:10], bc_wr=bc_wr[:10], bc_battles=np.full(10, 49), bc_opponents=np.full(10, 49))
        np.testing.assert_allclose(ep2, ep1, atol=1e-12)
        self.assertTrue(np.all(sd1 > sd2))

    def test_code_review_edge_cases_sd_floors_nan_turns_and_zero_true_resid(self):
        # 1. sigma_true_resid == 0.0 must NOT revert true_std to obs_std
        head = SR._fit_ridge_head(
            np.eye(6), np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7]),
            lambda ls, _lb, _lf: np.full(6, ls), [(1.0, 1.0, 1.0)], target_noise_var=1.0,
        )
        self.assertEqual(head.sigma_true_resid, 0.0)
        _, obs_sd, true_sd, ep_sd = head.predict_with_decomp(np.eye(6))
        np.testing.assert_allclose(true_sd, ep_sd, atol=1e-12)
        self.assertTrue(np.all(true_sd < obs_sd))

        # 2. Laplace-smoothed _extra_bc_var is strictly positive at extreme 0.0 / 1.0 win rates
        ev = SR._extra_bc_var(np.array([0.0, 0.5, 1.0]), 0.8, np.array([49, 49, 49]), np.array([49, 49, 49]))
        self.assertTrue(np.all(ev > 0.0))

        # 3. SD floors prevent rare binary functional flags & wasted SP spikes in DeepSetsEncoder & SpeciesBoundFeatureMap
        team_ids, teams, wr49, turns49 = make_synthetic_dataset(40, seed=710)
        t_list = [copy.deepcopy(teams[t]) for t in team_ids]
        t_list[0][0]["item"] = ""  # single empty_item in entire 40-team / 240-slot training set
        enc = SR.DeepSetsEncoder.fit(t_list, use_functional_indicators=True)
        self.assertTrue(np.all(enc.cont_sd[9 : 9 + SR.N_DISCRETE_FUNC_COUNTS] >= 0.5))
        self.assertTrue(np.all(enc.cont_sd[9 + SR.N_DISCRETE_FUNC_COUNTS : 9 + SR.N_DISCRETE_FUNC_COUNTS + 2] >= SR.WASTED_SP_SD_FLOOR))
        fmap = SR.SpeciesBoundFeatureMap.fit(t_list, min_pair=2, min_bound=2, min_sp_species=2)
        self.assertTrue(np.all(fmap.func_sd[: SR.N_DISCRETE_FUNC_COUNTS] >= 0.5))
        self.assertTrue(np.all(fmap.func_sd[SR.N_DISCRETE_FUNC_COUNTS : SR.N_DISCRETE_FUNC_COUNTS + 2] >= SR.WASTED_SP_SD_FLOOR))
        self.assertEqual(fmap.transform([]).shape, (0, fmap.dim))

        # 4. DeepSetsSurrogate handles NaN turns via masked loss and validates bc_wr length/finiteness
        y_wr = np.array([wr49[t] for t in team_ids], dtype=np.float64)
        y_tu = np.array([turns49[t] for t in team_ids], dtype=np.float64)
        y_tu[10:] = np.nan
        ds = SR.DeepSetsSurrogate.fit(t_list, y_wr, y_tu, seed=710, n_members=2, max_epochs=15, patience=5)
        self.assertEqual(ds.meta["turns_observed"], 10)
        pw, pt = ds.predict(t_list[:5])
        self.assertTrue(np.all(np.isfinite(pw)) and np.all(np.isfinite(pt)))
        with self.assertRaises(ValueError):
            SR.BcIdentitySurrogate.fit(t_list, y_wr, y_tu, bc_wr=np.full(len(t_list), 0.5)).predict(
                t_list[:2], bc_wr=np.full(5, 0.5)
            )


if __name__ == "__main__":
    unittest.main()
