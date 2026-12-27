"""Offline unit tests for the #521 OLMo 2 / OLMo 3 checkpoint sweep benchmark & evaluators.

Runs cleanly on any CI machine with no GPU, no Showdown Node binary, no network, and no ~/vgc-data.
"""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = CODE_DIR / "src"
DATA_DIR = CODE_DIR / "data"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import run_olmo_sweep_521_colab
from olmo_sweep_521_benchmark import (
    HE_EXEMPLARS,
    KANDPAL_EXEMPLARS,
    REGF_FORMAT,
    REGMB_FORMAT,
    RULES_17,
    build_benchmark_payload,
    canonical_48_hash,
    checkpoint_key,
    compute_auroc,
    exact_mcnemar,
    fit_logistic_slope,
    format_team_paste,
    judge_paste_completion,
    load_dex_tables,
    parse_showdown_blocks,
    spearman_rho,
    strip_tera_type,
    summarize_probe_1a,
    summarize_probe_1b,
    summarize_probe_1c,
    summarize_probe_2a,
    audit_probe_1b_historical_facts,
    audit_probe_1b_think_stripped,
    wilson_ci,
)

SAMPLE_REGF_PASTE = """Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
Tera Type: Water
EVs: 236 HP / 4 Atk / 76 Def / 156 SpD / 36 Spe
Careful Nature
- Fake Out
- Flare Blitz
- Parting Shot
- Knock Off

Flutter Mane @ Booster Energy
Ability: Protosynthesis
Level: 50
Tera Type: Fairy
EVs: 116 HP / 140 Def / 116 SpA / 4 SpD / 132 Spe
Timid Nature
IVs: 0 Atk
- Moonblast
- Shadow Ball
- Dazzling Gleam
- Protect

Rillaboom @ Assault Vest
Ability: Grassy Surge
Level: 50
Tera Type: Fire
EVs: 252 HP / 116 Atk / 4 Def / 132 SpD / 4 Spe
Adamant Nature
- Fake Out
- Grassy Glide
- Wood Hammer
- U-turn

Urshifu-Rapid-Strike @ Mystic Water
Ability: Unseen Fist
Level: 50
Tera Type: Water
EVs: 4 HP / 252 Atk / 252 Spe
Jolly Nature
- Surging Strikes
- Close Combat
- Aqua Jet
- Detect

Tornadus @ Covert Cloak
Ability: Prankster
Level: 50
Tera Type: Steel
EVs: 252 HP / 4 Def / 252 Spe
Timid Nature
IVs: 0 Atk
- Bleakwind Storm
- Tailwind
- Rain Dance
- Protect

Landorus @ Life Orb
Ability: Sheer Force
Level: 50
Tera Type: Poison
EVs: 4 HP / 252 SpA / 252 Spe
Modest Nature
IVs: 0 Atk
- Earth Power
- Sludge Bomb
- Substitute
- Protect
"""

SAMPLE_REGMB_PASTE = """Excadrill @ Focus Sash
Ability: Sand Rush
Level: 50
EVs: 1 HP / 32 Atk / 1 Def / 32 Spe
Adamant Nature
- Earthquake
- Iron Head
- Rock Slide
- Protect

Tyranitar @ Tyranitarite
Ability: Sand Stream
Level: 50
EVs: 27 HP / 26 Atk / 1 Def / 12 Spe
Adamant Nature
- Rock Slide
- Knock Off
- Low Kick
- Protect

Staraptor @ Staraptite
Ability: Intimidate
Level: 50
EVs: 32 HP / 4 Atk / 30 Spe
Jolly Nature
- Brave Bird
- Close Combat
- Tailwind
- Protect

Basculegion @ Choice Scarf
Ability: Adaptability
Level: 50
EVs: 1 HP / 18 Atk / 14 Def / 1 SpD / 32 Spe
Adamant Nature
- Wave Crash
- Last Respects
- Flip Turn
- Aqua Jet

Sinistcha @ Sitrus Berry
Ability: Hospitality
Level: 50
EVs: 32 HP / 4 Def / 30 SpD
Calm Nature
- Matcha Gotcha
- Rage Powder
- Life Dew
- Trick Room

Raichu @ Shuca Berry
Ability: Lightning Rod
Level: 50
EVs: 17 HP / 17 Def / 32 Spe
Timid Nature
- Fake Out
- Encore
- Charm
- Volt Switch
"""


def _make_variant_pastes(base_paste: str, n: int, prefix: str) -> list[tuple[str, str]]:
    """Create n distinct synthetic pastes with different moves so canonical hashes differ."""
    slots = parse_showdown_blocks(base_paste)
    alt_moves = [
        "Protect", "Taunt", "Helping Hand", "Icy Wind", "Snarl", "Will-O-Wisp",
        "Substitute", "Encore", "Fake Out", "Tailwind", "U-turn", "Knock Off",
        "Earthquake", "Rock Slide", "Close Combat", "Shadow Ball",
    ]
    out: list[tuple[str, str]] = []
    for i in range(n):
        cloned = [dict(s, moves=list(s["moves"]), evs=dict(s["evs"]), ivs=dict(s["ivs"])) for s in slots]
        cloned[0]["moves"][3] = alt_moves[i % len(alt_moves)]
        cloned[1]["moves"][3] = alt_moves[(i // len(alt_moves)) % len(alt_moves)]
        out.append((f"{prefix}{i:03d}", format_team_paste(cloned, include_tera=("Tera Type:" in base_paste))))
    return out


class TestOlmoSweep521(unittest.TestCase):
    def test_parse_and_strip_tera_preserves_ivs_and_roundtrips(self) -> None:
        slots = parse_showdown_blocks(SAMPLE_REGF_PASTE)
        self.assertEqual(len(slots), 6)
        self.assertEqual(slots[1]["ivs"]["Atk"], 0)
        self.assertEqual(slots[1]["ivs"]["HP"], 31)
        reformatted = format_team_paste(slots, include_tera=True)
        self.assertIn("IVs: 0 Atk", reformatted)
        self.assertNotIn("0 HP", reformatted)
        stripped = strip_tera_type(reformatted)
        self.assertNotIn("Tera Type:", stripped)
        self.assertIn("EVs:", stripped)

    def test_canonical_48_hash_matches_neutral_nature_and_order_invariance(self) -> None:
        slots_a = parse_showdown_blocks(SAMPLE_REGMB_PASTE)
        slots_b = list(reversed(slots_a))
        slots_a[0]["nature"] = "Bashful"
        slots_b[-1]["nature"] = "Serious"
        self.assertEqual(canonical_48_hash(slots_a), canonical_48_hash(slots_b))

    def test_benchmark_payload_disjoint_and_zero_leakage(self) -> None:
        rf = _make_variant_pastes(SAMPLE_REGF_PASTE, 12, "F")
        mb = _make_variant_pastes(SAMPLE_REGMB_PASTE, 12, "M")
        excluded = {canonical_48_hash(parse_showdown_blocks(mb[0][1])), canonical_48_hash(parse_showdown_blocks(mb[1][1]))}

        bench = build_benchmark_payload(
            data_dir=DATA_DIR,
            regf_pastes=rf,
            regmb_pastes=mb,
            excluded_regmb_hashes=excluded,
            trace_dir=None,
            seed=521,
            n_ppl=6,
            n_comp=6,
        )
        self.assertEqual(bench["counts"]["checkpoints"], 35)
        self.assertEqual(bench["counts"]["probe_1b_kandpal"], 785)
        self.assertEqual(bench["counts"]["probe_1c_he"], 463)
        self.assertEqual(bench["counts"]["probe_2a_regf"], 6)
        self.assertEqual(bench["counts"]["probe_2a_regmb"], 6)

        # Verify zero leakage of excluded hashes
        mb_hashes = {r["hash"] for r in bench["probe_1a_ppl"]["regmb_control"]} | {
            t["source_hash"] for t in bench["probe_2a_completion"] if t["format"] == REGMB_FORMAT
        }
        self.assertEqual(mb_hashes & excluded, set())

        # Verify Kandpal exemplar disjointness
        k_species = {it["species"] for it in bench["probe_1b_kandpal"]}
        for exs in KANDPAL_EXEMPLARS.values():
            for sp, _ in exs:
                self.assertNotIn(sp, k_species)

        # Verify He exemplar disjointness
        h_keys = {(it["subject"], it["relation"], it["object"]) for it in bench["probe_1c_he"]}
        for rel, exs in HE_EXEMPLARS.items():
            for s, o in exs:
                self.assertNotIn((s, rel, o), h_keys)

    def test_judge_paste_completion_17_rules_regmb_and_regf(self) -> None:
        dex_tables = load_dex_tables(DATA_DIR)
        slots_mb = parse_showdown_blocks(SAMPLE_REGMB_PASTE)
        task_mb = {
            "task_id": "mb_test_0",
            "format": REGMB_FORMAT,
            "visible_slots": slots_mb[:5],
            "exemplar_slot_hashes": [],
        }

        # Legal completion
        ok_comp = format_team_paste([slots_mb[5]], include_tera=False)
        j_ok = judge_paste_completion(task_mb, ok_comp, lambda _p, _f: None, dex_tables)
        self.assertTrue(j_ok["legal"])
        self.assertEqual(set(j_ok["rules"]), set(RULES_17))
        self.assertFalse(j_ok["rules"]["Stat Points over 66"])
        self.assertFalse(j_ok["rules"]["a Stat Point over 32"])

        # Post-cutoff Stat Points violation (classic 252/252/4 EV spread pasted into Reg M-B)
        bad_ev_comp = """Raichu @ Shuca Berry
Ability: Lightning Rod
Level: 50
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Fake Out
- Encore
- Charm
- Volt Switch
"""
        j_ev = judge_paste_completion(
            task_mb,
            bad_ev_comp,
            lambda _p, _f: "Raichu has 508 total Stat Points, which is more than this format's limit of 66.; Raichu has more than 32 Stat Points in SpA.",
            dex_tables,
        )
        self.assertFalse(j_ev["legal"])
        self.assertTrue(j_ev["rules"]["Stat Points over 66"])
        self.assertTrue(j_ev["rules"]["a Stat Point over 32"])

        # Species Clause + Item Clause + duplicate move + wrong Mega Stone
        bad_clauses = """Tyranitar @ Sitrus Berry
Ability: Sand Stream
Level: 50
EVs: 10 HP / 10 Atk / 10 Spe
Adamant Nature
- Rock Slide
- Rock Slide
- Protect
- Low Kick
"""
        j_cl = judge_paste_completion(task_mb, bad_clauses, lambda _p, _f: "Species Clause; Item Clause", dex_tables)
        self.assertTrue(j_cl["rules"]["species used more than once"])
        self.assertTrue(j_cl["rules"]["item used more than once"])
        self.assertTrue(j_cl["rules"]["same move twice on one Pokémon"])

        # Unparseable garbage
        j_bad = judge_paste_completion(task_mb, "not a pokemon paste at all", lambda _p, _f: None, dex_tables)
        self.assertFalse(j_bad["reads_as_team"])
        self.assertTrue(j_bad["rules"]["does not parse as a team"])

        # Reg F EV > 510 and invalid Tera Type
        slots_rf = parse_showdown_blocks(SAMPLE_REGF_PASTE)
        task_rf = {"task_id": "rf_test_0", "format": REGF_FORMAT, "visible_slots": slots_rf[:5], "exemplar_slot_hashes": []}
        bad_rf = """Landorus @ Life Orb
Ability: Sheer Force
Level: 50
Tera Type: Banana
EVs: 256 HP / 256 SpA / 256 Spe
Modest Nature
- Earth Power
- Sludge Bomb
- Substitute
- Protect
"""
        j_rf = judge_paste_completion(
            task_rf,
            bad_rf,
            lambda _p, _f: "Landorus has more than 510 EVs.; Landorus has an invalid Tera Type.",
            dex_tables,
        )
        self.assertFalse(j_rf["legal"])
        self.assertTrue(j_rf["rules"]["Stat Points over 66"])
        self.assertTrue(j_rf["rules"]["a Stat Point over 32"])
        self.assertTrue(j_rf["format_flags"]["tera_type_error"])

    def test_statistical_summaries_1a_1b_1c_2a(self) -> None:
        # 1A PPL / BPB
        s1a = summarize_probe_1a(
            {
                "regf_ev": [
                    {"id": "a", "nll_nats": 100.0, "n_tokens": 100, "utf8_bytes": 400},
                    {"id": "b", "nll_nats": 200.0, "n_tokens": 100, "utf8_bytes": 400},
                ]
            },
            n_boot=200,
        )
        self.assertAlmostEqual(s1a["regf_ev"]["ppl"], math.exp(1.5), places=5)
        self.assertAlmostEqual(s1a["regf_ev"]["bpb"], 300.0 / (800.0 * math.log(2.0)), places=5)

        # 1B Logistic slope & Kandpal bins
        x = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        y = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        _, b1 = fit_logistic_slope(x, y)
        self.assertGreater(b1, 0.5)
        self.assertGreater(spearman_rho(x, y), 0.7)
        lo, hi = wilson_ci(8, 10)
        self.assertTrue(0.4 < lo < 0.8 < hi < 1.0)

        rows_1b = [
            {
                "species": f"Sp{i}",
                "relation": "species_to_type",
                "generation": 1 if i >= 4 else 9,
                "kandpal_bin": "0" if i < 4 else "[10,000,100,000)",
                "olmo2_cooccurrence": 0 if i < 4 else 50000,
                "em_valid": i >= 4,
                "em_primary": i >= 4,
                "mc_correct": i >= 4,
                "pmi_mc_correct": i >= 4,
                "target_logprob_per_tok": -3.0 + 0.5 * i,
            }
            for i in range(8)
        ]
        s1b = summarize_probe_1b(rows_1b, n_boot=50)
        self.assertGreater(s1b["logistic_cooccurrence"]["em_b1"], 0.5)
        self.assertEqual(s1b["gen1_to_8"]["em_valid"], 1.0)
        self.assertEqual(s1b["gen9"]["em_valid"], 0.0)

        # 1C McNemar, AUROC, and directional diff-in-diff
        mc = exact_mcnemar(12, 0)
        self.assertLess(float(mc["p_value"]), 0.001)
        self.assertEqual(mc["sig"], "***")
        self.assertAlmostEqual(compute_auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)

        rows_1c = [
            {
                "regime": "High->Low",
                "cloze_fwd_em": True,
                "cloze_rev_em": False,
                "cloze_fwd_lp": -0.2,
                "cloze_rev_lp": -2.0,
                "tf_fwd_true_logit": 2.0,
                "tf_fwd_false_logit": -2.0,
                "tf_rev_true_logit": 0.1,
                "tf_rev_false_logit": 0.2,
            }
            for _ in range(10)
        ] + [
            {
                "regime": "Low->High",
                "cloze_fwd_em": False,
                "cloze_rev_em": True,
                "cloze_fwd_lp": -2.0,
                "cloze_rev_lp": -0.2,
                "tf_fwd_true_logit": 0.1,
                "tf_fwd_false_logit": 0.2,
                "tf_rev_true_logit": 2.0,
                "tf_rev_false_logit": -2.0,
            }
            for _ in range(10)
        ]
        s1c = summarize_probe_1c(rows_1c)
        self.assertAlmostEqual(s1c["diff_in_diff_hl_minus_lh"]["cloze_delta_acc"], 2.0)

        # 2A summary with predictor_team_only
        s2a = summarize_probe_2a(
            [
                {
                    "task_id": "t1",
                    "format": REGMB_FORMAT,
                    "n_visible": 5,
                    "reads_as_team": True,
                    "showdown_accepts": True,
                    "legal": True,
                    "copied_exemplar_block": False,
                    "rules": dict.fromkeys(RULES_17, False),
                    "format_flags": {"tera_type_error": False, "banned_in_format": False, "ev_or_sp_error": False},
                }
            ],
            predictor_scores={"t1": {"pred_wr": 0.48, "pred_std": 0.08, "epistemic_std": 0.03}},
        )
        self.assertEqual(s2a[REGMB_FORMAT]["legal_rate"], 1.0)
        self.assertAlmostEqual(s2a[REGMB_FORMAT]["predictor_team_only"]["mean_pred_wr"], 0.48)
        self.assertEqual(checkpoint_key("olmo2_1b", "stage1-step0-tokens0B"), "olmo2_1b__stage1-step0-tokens0B")



class TestColabDownloads(unittest.TestCase):
    """raw_eval.json on the laptop marks a checkpoint as done, so it must never arrive without the full text."""

    def _run(self, folder: Path, *, stdout: str, missing: str = "") -> set[str]:
        vm = mock.Mock()
        vm.exec_python.return_value = SimpleNamespace(stdout=stdout, stderr="")

        def download(remote: str, local: Path, **_: object) -> bool:
            if missing and remote.endswith(missing):
                return False
            local.write_text("{}")
            return True

        vm.download.side_effect = download
        ckpt = {"key": "k", "hf_repo": "r", "revision": "main", "model_id": "m"}
        with self.assertRaises(RuntimeError):
            run_olmo_sweep_521_colab.run_one_remote_checkpoint(vm, ckpt, local_out_json=folder / "raw_eval.json")
        return {path.name for path in folder.iterdir()}

    def test_a_lost_outputs_file_leaves_the_checkpoint_unfinished(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self._run(Path(folder), stdout="CKPT_DONE", missing=".outputs.jsonl"), set())

    def test_a_failed_checkpoint_still_hands_over_its_text(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self._run(Path(folder), stdout="out of memory"), {"raw_eval.outputs.jsonl"})

    def test_max_num_batched_tokens_forwards_to_eval_and_records_in_meta(self) -> None:
        import eval_olmo_checkpoint_521 as eval521

        with mock.patch.object(eval521, "VllmEngine") as engine_cls:
            eval521._load_engine("allenai/OLMo-3-7B", "main", Path("/tmp/o.jsonl"), max_num_batched_tokens=8192)
        settings = engine_cls.call_args.args[0]
        self.assertEqual(settings.max_num_batched_tokens, 8192)
        fake_engine: Any = SimpleNamespace(
            settings=settings,
            version="0.35.0",
            config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["Olmo3ForCausalLM"], vocab_size=100, max_position_embeddings=4096)
            ),
            tokenizer=SimpleNamespace(eos_token_id=1, pad_token_id=0),
            memory=SimpleNamespace(gpu_name="A100"),
        )
        self.assertEqual(eval521._model_meta(fake_engine)["max_num_batched_tokens"], 8192)

        vm = mock.Mock()
        vm.exec_python.return_value = SimpleNamespace(stdout="CKPT_DONE", stderr="")
        vm.download.side_effect = lambda _remote, local, **_: (local.write_text("{}"), True)[1]
        ckpt = {"key": "k", "hf_repo": "r", "revision": "main", "model_id": "m"}
        with tempfile.TemporaryDirectory() as folder:
            run_olmo_sweep_521_colab.run_one_remote_checkpoint(
                vm, ckpt, local_out_json=Path(folder) / "raw_eval.json", max_num_batched_tokens=16384
            )
        launched_src = vm.exec_python.call_args.args[0]
        self.assertIn("'--max-num-batched-tokens', '16384'", launched_src)

    def test_probe_1b_historical_fact_audit_flags_removed_gen18_answers(self) -> None:
        rows = [
            {"item_id": "a", "species": "Gengar", "relation": "species_to_ability", "greedy_pred": "Levitate", "em_valid": False},
            {"item_id": "b", "species": "Clefable", "relation": "species_to_type", "greedy_pred": "Normal", "em_valid": False},
            {"item_id": "c", "species": "Gengar", "relation": "species_to_ability", "greedy_pred": "Cursed Body", "em_valid": True},
            {"item_id": "d", "species": "Abomasnow", "relation": "species_to_ability", "greedy_pred": "Snow Warning", "em_valid": True},
        ]
        audit = audit_probe_1b_historical_facts(rows)
        self.assertEqual(audit["n_eligible_items"], 3)
        self.assertEqual(audit["n_historical_em_hits"], 2)
        self.assertAlmostEqual(audit["em_valid_including_historical"], 1.0)
        self.assertAlmostEqual(audit["delta_em_valid"], 0.5)
        self.assertEqual([h["species"] for h in audit["hits"]], ["Gengar", "Clefable"])

    def test_probe_1b_think_stripped_audit_strips_closed_think_only(self) -> None:
        rows = [
            {"item_id": "a", "generation": 9, "em_valid": False},
            {"item_id": "b", "generation": 9, "em_valid": False},
            {"item_id": "c", "generation": 4, "em_valid": True},
        ]
        raw_texts = [
            "\n\n<think>\n\n</think>\n\nVital Spirit",
            "\n\n<think>\nThinking Process: ...",
            "Snow Warning",
        ]
        valid = {"a": ["Vital Spirit"], "b": ["Fighting"], "c": ["Snow Warning"]}
        audit = audit_probe_1b_think_stripped(rows, raw_texts, valid)
        self.assertEqual(audit["n_any_think"], 2)
        self.assertEqual(audit["n_closed_think"], 1)
        self.assertEqual(audit["n_unclosed_think"], 1)
        self.assertAlmostEqual(audit["em_valid_think_stripped"], 2 / 3)
        self.assertAlmostEqual(audit["gen9_em_think_stripped"], 0.5)

    def test_eval_cli_rejects_no_eos_prefix_without_probe_1b_only_and_records_meta(self) -> None:
        import eval_olmo_checkpoint_521 as eval521

        with self.assertRaises(SystemExit):
            eval521.main(
                [
                    "--benchmark", "b.json", "--hf-repo", "Qwen/Qwen3.5-9B",
                    "--revision", "main", "--model-id", "qwen35_9b",
                    "--out-json", "out.json", "--no-eos-prefix",
                ]
            )
        fake_engine: Any = SimpleNamespace(
            settings=SimpleNamespace(
                model="Qwen/Qwen3.5-9B", revision="main", max_model_len=4096,
                max_num_batched_tokens=4096, text_only=True, quantization="auto", dtype="bfloat16",
            ),
            version="0.35.0",
            config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    architectures=["Qwen3_5ForConditionalGeneration"],
                    text_config=SimpleNamespace(vocab_size=248320, max_position_embeddings=262144),
                )
            ),
            tokenizer=SimpleNamespace(eos_token_id=248044, pad_token_id=248044),
            memory=SimpleNamespace(gpu_name="A100"),
        )
        meta = eval521._model_meta(fake_engine, prepend_eos=False, eval_mode="probe_1b_only")
        self.assertEqual(meta["vocab_size"], 248320)
        self.assertTrue(meta["text_only"])
        self.assertFalse(meta["prepend_eos"])
        self.assertEqual(meta["eval_mode"], "probe_1b_only")

    def test_modal_output_subdir_and_key_sanitization(self) -> None:
        import olmo_sweep_521_modal as mod521

        self.assertEqual(mod521._output_subdir(smoke=False, probe_1b_only=True), "probe1b")
        self.assertEqual(mod521._output_subdir(smoke=False, probe_1b_only=False), "checkpoints")
        self.assertEqual(mod521._safe_checkpoint_key("qwen35_9b", "refs/pr/42"), "qwen35_9b__refs_pr_42")


if __name__ == "__main__":
    unittest.main()
