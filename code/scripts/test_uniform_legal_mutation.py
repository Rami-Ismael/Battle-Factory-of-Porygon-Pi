"""Unit, statistical uniformity, and Showdown TeamValidator closure tests for uniform_legal_mutation.py (#645)."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR / "src"))

import showdown_validator as SV
import uniform_legal_mutation as ULM


def _exact_marginal_cdf() -> np.ndarray:
    """Analytical 1D CDF of a single stat under Unif(P_{6,66,32})."""
    total = float(ULM.BOUNDED_SIMPLEX_DP[6][66])
    pmf = np.array([ULM.BOUNDED_SIMPLEX_DP[5][66 - k] / total for k in range(ULM.MAX_STAT + 1)], dtype=np.float64)
    return np.cumsum(pmf)


def _empirical_1d_ks(values: np.ndarray, exact_cdf: np.ndarray) -> float:
    counts = np.bincount(values, minlength=ULM.MAX_STAT + 1).astype(np.float64)
    emp_cdf = np.cumsum(counts / counts.sum())
    return float(np.max(np.abs(emp_cdf - exact_cdf)))


def _make_sample_team(mutator: ULM.CorpusFreeUniformMutator) -> list[dict]:
    """Construct a valid 6-Pokémon starting team purely from the legal tables (zero corpus)."""
    team: list[dict] = []
    used_bases: set[str] = set()
    used_items: set[str] = set()
    for slot_idx in range(ULM.N_SLOTS):
        dom_sp = [sp for sp in mutator.tables.swap_species if mutator.tables.base_of[sp] not in used_bases]
        sp = dom_sp[int(mutator.rng.integers(0, len(dom_sp)))]
        items = mutator.tables.legal_items_for(sp, used_items)
        it = items[int(mutator.rng.integers(0, len(items)))]
        abs_ = mutator.tables.legal_abilities_for(sp, it)
        ab = abs_[int(mutator.rng.integers(0, len(abs_)))]
        mvs = mutator.tables.moves_of[sp]
        picked = mutator.rng.choice(len(mvs), size=min(4, len(mvs)), replace=False)
        team.append(
            {
                "species": mutator.tables.display_species(sp),
                "item": mutator.tables.display_item(it),
                "ability": mutator.tables.display_ability(ab),
                "nature": ULM.CANONICAL_ALIGNMENTS[int(mutator.rng.integers(0, len(ULM.CANONICAL_ALIGNMENTS)))],
                "moves": [mutator.tables.display_move(mvs[int(i)]) for i in picked],
                "evs": mutator.sp_sampler.sample(slot=slot_idx),
            }
        )
        used_bases.add(mutator.tables.base_of[sp])
        used_items.add(it)
    return team


class BoundedSimplexStatPointsTests(unittest.TestCase):
    def test_exact_dp_count_and_corners(self) -> None:
        self.assertEqual(ULM.BOUNDED_SIMPLEX_DP[6][66], 10_008_272)
        lo_corner = ULM.inverse_rosenblatt_spread([0.0, 0.0, 0.0, 0.0, 0.0])
        hi_corner = ULM.inverse_rosenblatt_spread([1.0 - 1e-12] * 5)
        self.assertEqual([lo_corner[s] for s in ULM.STATS], [0, 0, 0, 2, 32, 32])
        self.assertEqual([hi_corner[s] for s in ULM.STATS], [32, 32, 2, 0, 0, 0])

    def test_hard_legality_and_reproducibility_all_methods(self) -> None:
        for method in ("sobol", "lhs", "iid"):
            s1 = ULM.BoundedSimplexStatPointSampler(method=method, seed=123, lhs_block_size=16)
            s2 = ULM.BoundedSimplexStatPointSampler(method=method, seed=123, lhs_block_size=16)
            for slot in range(ULM.N_SLOTS):
                b1 = s1.sample_batch(64, slot=slot)
                b2 = s2.sample_batch(64, slot=slot)
                self.assertEqual(b1, b2)
                for sp in b1:
                    vals = [sp[k] for k in ULM.STATS]
                    self.assertEqual(sum(vals), ULM.MAX_TOTAL)
                    self.assertTrue(all(0 <= v <= ULM.MAX_STAT for v in vals))

    def test_sobol_zero_duplicates_at_2048(self) -> None:
        sampler = ULM.BoundedSimplexStatPointSampler(method="sobol", seed=7)
        spreads = [tuple(sp[k] for k in ULM.STATS) for sp in sampler.sample_batch(2048, slot=0)]
        self.assertEqual(len(set(spreads)), 2048)

    def test_exact_uniformity_and_cross_stat_symmetry_sobol_and_lhs(self) -> None:
        exact_cdf = _exact_marginal_cdf()
        for method in ("sobol", "lhs"):
            sampler = ULM.BoundedSimplexStatPointSampler(method=method, seed=42, lhs_block_size=64)
            rows = []
            for slot in range(ULM.N_SLOTS):
                for sp in sampler.sample_batch(512, slot=slot):
                    rows.append([sp[k] for k in ULM.STATS])
            arr = np.asarray(rows, dtype=np.int64)
            self.assertEqual(arr.shape, (3072, 6))
            self.assertTrue(np.all((arr >= 0) & (arr <= 32)))
            self.assertTrue(np.all(arr.sum(axis=1) == 66))

            # Exact uniform moments: mean=11.0, sd=8.334, P(max=32)=4.42%, P(s_i=0)=5.86%
            for j in range(6):
                self.assertAlmostEqual(float(arr[:, j].mean()), 11.0, delta=0.35)
                self.assertAlmostEqual(float(arr[:, j].std()), 8.334, delta=0.35)
                self.assertLess(_empirical_1d_ks(arr[:, j], exact_cdf), 0.015)
            p_max_32 = float(np.mean(arr.max(axis=1) == 32))
            p_zero = float(np.mean(arr == 0))
            self.assertGreater(p_max_32, 0.032)
            self.assertLess(p_max_32, 0.058)
            self.assertGreater(p_zero, 0.050)
            self.assertLess(p_zero, 0.068)

    def test_sobol_and_lhs_beat_iid_on_1d_ks(self) -> None:
        exact_cdf = _exact_marginal_cdf()
        ks_by_method: dict[str, list[float]] = {"sobol": [], "lhs": [], "iid": []}
        for rep in range(16):
            for method in ("sobol", "lhs", "iid"):
                sampler = ULM.BoundedSimplexStatPointSampler(method=method, seed=1000 + rep, lhs_block_size=64)
                arr = np.array([[sp[k] for k in ULM.STATS] for sp in sampler.sample_batch(64, slot=0)], dtype=np.int64)
                ks_by_method[method].append(float(np.mean([_empirical_1d_ks(arr[:, j], exact_cdf) for j in range(6)])))
        self.assertLess(np.mean(ks_by_method["sobol"]), np.mean(ks_by_method["iid"]))
        self.assertLess(np.mean(ks_by_method["lhs"]), np.mean(ks_by_method["iid"]))


class LegalTablesAndOperatorsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tables = ULM.RegMBLegalTables()

    def test_reconciled_counts_and_no_cosmetic_bias(self) -> None:
        self.assertEqual(len(self.tables.all_species), 347)
        self.assertEqual(len(self.tables.distinct_species), 236)
        # Maushold-Four differs from Maushold only in weight (Low Kick, Grass Knot): mechanically distinct.
        self.assertIn("mausholdfour", self.tables.distinct_species)
        self.assertEqual([s for s in self.tables.distinct_species if s.startswith("vivillon")], ["vivillon"])
        self.assertEqual([s for s in self.tables.distinct_species if s.startswith("alcremie")], ["alcremie"])
        self.assertEqual(self.tables.moves_of["ditto"], ("transform",))

    def test_exact_mega_stone_ownership_edge_cases(self) -> None:
        self.assertIn("meowsticite", self.tables.items_of["meowstic"])
        self.assertIn("meowsticite", self.tables.items_of["meowsticf"])
        self.assertIn("raichunitex", self.tables.items_of["raichu"])
        self.assertNotIn("raichunitex", self.tables.items_of["raichualola"])
        self.assertNotIn("raichunitey", self.tables.items_of["raichualola"])
        self.assertIn("slowbronite", self.tables.items_of["slowbro"])
        self.assertNotIn("slowbronite", self.tables.items_of["slowbrogalar"])
        self.assertIn("floettite", self.tables.items_of["floetteeternal"])
        self.assertNotIn("venusaurite", self.tables.items_of["pikachu"])

    def test_zero_corpus_references_in_module_source(self) -> None:
        src = (CODE_DIR / "src" / "uniform_legal_mutation.py").read_text()
        self.assertNotIn("learnset_true.json", src)
        self.assertNotIn("load_corpus", src)
        self.assertNotIn("vgc-bench/teams", src)

    def test_charizard_mega_ability_auto_repair_on_item_swap(self) -> None:
        mut = ULM.CorpusFreeUniformMutator(self.tables, seed=99)
        team = _make_sample_team(mut)
        team[0] = {
            "species": "Charizard",
            "item": "Charizardite Y",
            "ability": "Drought",
            "nature": "Timid",
            "moves": ["Flamethrower", "Air Slash", "Protect", "Heat Wave"],
            "evs": {"HP": 0, "Atk": 0, "Def": 2, "SpA": 32, "SpD": 0, "Spe": 32},
        }
        status = mut.op_item_swap(team, slot_idx=0)
        self.assertIsNone(status)
        self.assertNotEqual(ULM.norm(team[0]["item"]), "charizarditey")
        self.assertTrue(
            self.tables.is_ability_legal("charizard", ULM.norm(team[0]["ability"]), ULM.norm(team[0]["item"]))
        )

    def test_ditto_move_swap_noop_and_paste_roundtrip(self) -> None:
        mut = ULM.CorpusFreeUniformMutator(self.tables, seed=11)
        team = _make_sample_team(mut)
        team[0] = {
            "species": "Ditto",
            "item": "Choice Scarf",
            "ability": "Imposter",
            "nature": "Timid",
            "moves": ["Transform"],
            "evs": {"HP": 32, "Atk": 0, "Def": 2, "SpA": 0, "SpD": 0, "Spe": 32},
        }
        self.assertEqual(mut.op_move_swap(team, slot_idx=0), "noop:empty-move-domain")
        parsed = ULM.parse_paste(ULM.team_to_paste(team))
        self.assertEqual(len(parsed), 6)
        self.assertEqual(ULM.team_edit_distance(team, parsed)["total"], 0)

    def test_all_seven_schedules_and_state_feedback(self) -> None:
        mut = ULM.CorpusFreeUniformMutator(self.tables, seed=55)
        parent = _make_sample_team(mut)
        state = ULM.ScheduleState(total_rounds=10)
        self.assertEqual(len(ULM.SCHEDULE_SPECS), 7)
        for sched_id in ULM.SCHEDULE_SPECS:
            state.start_round(0)
            child, diag = ULM.apply_schedule_mutation(mut, parent, sched_id, state, parent_cell=(2, 3))
            self.assertEqual(len(child), 6)
            self.assertIn("d_edit", diag)
            self.assertFalse(self.tables.has_wrong_mega_stone(child))

        # Adaptive schedule shrinks on high improvement, expands on stagnation.
        st = ULM.ScheduleState(total_rounds=10, adapt_mean_k=2.0)
        st.record_round_outcome(improved_count=10, evaluated_count=32)
        self.assertLess(st.adapt_mean_k, 2.0)
        low_k = st.adapt_mean_k
        st.record_round_outcome(improved_count=0, evaluated_count=32)
        self.assertGreater(st.adapt_mean_k, low_k)

        # Cell-age schedule escalates on failures and resets on improvement.
        cell = (1, 1)
        for _ in range(6):
            st.record_parent_result(cell, child_improved=False)
        self.assertEqual(st.cell_failures[cell], 6)
        _, diag = ULM.apply_schedule_mutation(mut, parent, "nosurr_sched_cell_age", st, parent_cell=cell)
        self.assertEqual(diag["requested_k"], 4)
        # A child that improves some other cell neither fails nor resets its parent cell...
        st.record_parent_result(cell, child_improved=True)
        self.assertEqual(st.cell_failures[cell], 6)
        # ...only the cell's own incumbent improving resets it.
        st.reset_cell(cell)
        self.assertEqual(st.cell_failures[cell], 0)

    def test_noop_steps_are_redrawn_so_k_edits_land(self) -> None:
        mut = ULM.CorpusFreeUniformMutator(self.tables, seed=7)
        parent = _make_sample_team(mut)
        for k in (1, 2, 3, 5):
            _, diag = mut.mutate_atomic_k(parent, k)
            self.assertEqual(diag["requested_k"], k)
            self.assertEqual(len(diag["ops_applied"]), k)


class SamplerStreamTests(unittest.TestCase):
    def test_cyclic_stat_shift_is_fixed_per_slot(self) -> None:
        orders = [ULM.cyclic_stat_order(p) for p in range(ULM.N_SLOTS)]
        self.assertEqual(len(set(orders)), ULM.N_SLOTS)
        for p, order in enumerate(orders):
            self.assertEqual(sorted(order), sorted(orders[0]))
            self.assertEqual(order, ULM.cyclic_stat_order(p))  # deterministic per slot
        sampler = ULM.BoundedSimplexStatPointSampler("sobol", seed=3)
        self.assertEqual(sampler.stat_orders, tuple(orders))

    def test_per_slot_sobol_streams_are_independent(self) -> None:
        a = ULM.BoundedSimplexStatPointSampler("sobol", seed=3)
        b = ULM.BoundedSimplexStatPointSampler("sobol", seed=3)
        # Drawing from slot 0 must not move slot 1's stream.
        for _ in range(5):
            a.sample(slot=0)
        self.assertEqual([a.sample(slot=1) for _ in range(4)], [b.sample(slot=1) for _ in range(4)])
        self.assertEqual(a.draws_per_slot[0], 5)
        self.assertGreater(len({tuple(sorted(a.sample(slot=p).items())) for p in range(6)}), 1)

    def test_rng_state_roundtrip_resumes_identically(self) -> None:
        tables = ULM.RegMBLegalTables()
        for method in ("sobol", "lhs", "iid"):
            m1 = ULM.CorpusFreeUniformMutator(tables, seed=99, stat_sampler=method)
            parent = _make_sample_team(m1)
            for _ in range(3):
                m1.mutate_atomic_k(parent, 2)
            blob = m1.get_rng_state()
            m2 = ULM.CorpusFreeUniformMutator(tables, seed=12345, stat_sampler=method)
            m2.set_rng_state(blob)
            for _ in range(4):
                c1, _ = m1.mutate_atomic_k(parent, 3)
                c2, _ = m2.mutate_atomic_k(parent, 3)
                self.assertEqual(ULM.team_edit_distance(c1, c2)["total"], 0, method)


class ShowdownValidatorClosureTests(unittest.TestCase):
    @unittest.skipUnless((SV.SHOWDOWN / "validate-teams-batch.js").exists(), "Showdown validator runtime not present")
    def test_showdown_closure_single_ops_and_multistep_chains(self) -> None:
        tables = ULM.RegMBLegalTables()
        val = SV.Validator()
        try:
            for sampler_method in ("sobol", "lhs"):
                mut = ULM.CorpusFreeUniformMutator(tables, seed=2026, stat_sampler=sampler_method)
                base_teams = [_make_sample_team(mut) for _ in range(25)]
                for t in base_teams:
                    self.assertIsNone(val(ULM.team_to_paste(t)))
                    self.assertFalse(tables.has_wrong_mega_stone(t))

                # Single-step closure across all 6 atomic operators + per-field masking.
                for op_name in ULM.ATOMIC_OPERATORS:
                    for idx in range(25):
                        child = copy.deepcopy(base_teams[idx])
                        mut.apply_atomic(child, op_name)
                        err = val(ULM.team_to_paste(child))
                        self.assertIsNone(err, f"{sampler_method}/{op_name} invalid: {err}")
                        self.assertFalse(tables.has_wrong_mega_stone(child))

                for idx in range(25):
                    child, _ = mut.mutate_per_field_mask(base_teams[idx], 0.25)
                    err = val(ULM.team_to_paste(child))
                    self.assertIsNone(err, f"{sampler_method}/mask invalid: {err}")
                    self.assertFalse(tables.has_wrong_mega_stone(child))

                # Multi-step chains across all 7 schedules.
                state = ULM.ScheduleState(total_rounds=10)
                for sched_id in ULM.SCHEDULE_SPECS:
                    cur = copy.deepcopy(base_teams[0])
                    for step in range(10):
                        state.start_round(step)
                        cur, _ = ULM.apply_schedule_mutation(mut, cur, sched_id, state, parent_cell=(step % 8, 0))
                        err = val(ULM.team_to_paste(cur))
                        self.assertIsNone(err, f"{sampler_method}/{sched_id} step {step} invalid: {err}")
                        self.assertFalse(tables.has_wrong_mega_stone(cur))
        finally:
            val.close()


if __name__ == "__main__":
    unittest.main()
