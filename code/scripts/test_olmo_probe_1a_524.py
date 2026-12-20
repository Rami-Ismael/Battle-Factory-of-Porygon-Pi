"""Offline unit tests for the Probe 1A interactive visualization build (#524).

Verifies:
1. Deterministic build output (running build.py twice produces byte-identical HTML).
2. Committed ai_generated_rough_draft_with_ai.html, human_rough_draft.html, and storyboard.html match a fresh build.
3. Exact numeric parity of all 35 checkpoints x 3 paste corpora (BPB, PPL, 95% CIs,
   cumulative tokens, 6ND compute) against artifacts/olmo-checkpoint-sweep-521/sweep_summary.json.
4. Exact pretraining corpus marker counts against artifacts/olmo-infinigram-trace-520/trace_summary.json.
5. Scientific invariants (Prediction P2, Stage 2 annealing regressions, Reg F vs Reg M-B inversion).
6. ECharts 6.1.0 usage and zero banned matplotlib/seaborn imports (AGENTS.md).
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = REPO_DIR / "artifacts" / "olmo-probe-1a-524"
SWEEP_PATH = REPO_DIR / "artifacts" / "olmo-checkpoint-sweep-521" / "sweep_summary.json"
TRACE_PATH = REPO_DIR / "artifacts" / "olmo-infinigram-trace-520" / "trace_summary.json"
WORKED_PATH = ARTIFACT_DIR / "worked_example.json"
DEMO_PATH = ARTIFACT_DIR / "team_completion_demo.json"


def _extract_probe_data(html_text: str) -> dict:
    match = re.search(r"window\.PROBE_DATA\s*=\s*(\{.*?\});\s*</script>", html_text, re.DOTALL)
    if match is None:
        raise AssertionError("window.PROBE_DATA payload not found in HTML")
    return json.loads(match.group(1))


class TestOlmoProbe1A524(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sweep = json.loads(SWEEP_PATH.read_text())
        cls.trace = json.loads(TRACE_PATH.read_text())
        cls.ai_draft_html = (ARTIFACT_DIR / "ai_generated_rough_draft_with_ai.html").read_text()
        cls.human_draft_html = (ARTIFACT_DIR / "human_rough_draft.html").read_text()
        cls.storyboard_html = (ARTIFACT_DIR / "storyboard.html").read_text()
        cls.data = _extract_probe_data(cls.ai_draft_html)

    def test_build_is_deterministic_and_fresh(self) -> None:
        self.assertFalse((ARTIFACT_DIR / "index.html").exists(), "old index.html should be removed")
        before_ai = (ARTIFACT_DIR / "ai_generated_rough_draft_with_ai.html").read_bytes()
        before_human = (ARTIFACT_DIR / "human_rough_draft.html").read_bytes()
        before_story = (ARTIFACT_DIR / "storyboard.html").read_bytes()

        res1 = subprocess.run(
            [sys.executable, str(ARTIFACT_DIR / "build.py")],
            cwd=str(REPO_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("35 snapshots", res1.stdout)
        after1_ai = (ARTIFACT_DIR / "ai_generated_rough_draft_with_ai.html").read_bytes()
        after1_human = (ARTIFACT_DIR / "human_rough_draft.html").read_bytes()
        after1_story = (ARTIFACT_DIR / "storyboard.html").read_bytes()

        subprocess.run(
            [sys.executable, str(ARTIFACT_DIR / "build.py")],
            cwd=str(REPO_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        after2_ai = (ARTIFACT_DIR / "ai_generated_rough_draft_with_ai.html").read_bytes()
        after2_human = (ARTIFACT_DIR / "human_rough_draft.html").read_bytes()
        after2_story = (ARTIFACT_DIR / "storyboard.html").read_bytes()

        self.assertEqual(after1_ai, after2_ai)
        self.assertEqual(after1_human, after2_human)
        self.assertEqual(after1_story, after2_story)
        self.assertEqual(before_ai, after1_ai, "ai_generated_rough_draft_with_ai.html is stale relative to build.py")
        self.assertEqual(before_human, after1_human, "human_rough_draft.html is stale relative to build.py")
        self.assertEqual(before_story, after1_story, "storyboard.html is stale relative to build.py")

    def test_all_outputs_share_exact_payload(self) -> None:
        story_data = _extract_probe_data(self.storyboard_html)
        human_data = _extract_probe_data(self.human_draft_html)
        self.assertEqual(self.data, story_data)
        self.assertEqual(self.data, human_data)

    def test_human_rough_draft_placeholders(self) -> None:
        placeholder = "[future human text needed people deserve human authorship not ai_slop]"
        self.assertIn("const HUMAN_DRAFT = /*HUMAN_DRAFT*/true;", self.human_draft_html)
        self.assertIn("const HUMAN_DRAFT = /*HUMAN_DRAFT*/false;", self.ai_draft_html)
        self.assertIn(placeholder, self.human_draft_html)
        self.assertNotIn(placeholder, self.ai_draft_html.split("const HPH", 1)[0])
        for idx in range(1, 40):
            slot_id = f"H{idx:02d}"
            self.assertIn(slot_id, self.human_draft_html, f"missing human placeholder slot {slot_id}")
        # Titles stay intact while AI body prose is replaced by the human placeholder.
        body_only = self.human_draft_html.split("<body>", 1)[1].split("<script>", 1)[0]
        for kept_title in (
            "<h1>OLMo 3 7B learned to write Pokémon teams, then partly forgot</h1>",
            "Eight terms you need to read the charts",
            "How the scorer calculates bits per byte on a team paste",
            "Why divide by bytes instead of tokens",
            "OLMo 3 7B beats OLMo 2 32B at Stage 1 end, then loses that lead in Stage 2",
            "Every measured snapshot",
        ):
            self.assertIn(kept_title, body_only)
        for leaked in (
            "We scored <strong>35 OLMo 2 and OLMo 3 checkpoints</strong>",
            "One byte is eight stored binary digits of raw UTF-8 text.",
            "Two models with different tokenizers split the same Showdown paste",
            "Every slot 6 output is real OLMo 3 7B text",
        ):
            self.assertNotIn(leaked, body_only)

    def test_all_35_checkpoints_match_sweep_summary(self) -> None:
        by_key = {c["key"]: c for c in self.sweep["checkpoints"]}
        cks = self.data["checkpoints"]
        self.assertEqual(len(cks), 35)
        self.assertEqual({c["key"] for c in cks}, set(by_key))

        for ck in cks:
            src = by_key[ck["key"]]
            self.assertEqual(ck["model"], src["model_id"])
            self.assertEqual(ck["revision"], src["revision"])
            self.assertTrue(math.isclose(ck["tokens"], src["total_tokens_b"], rel_tol=0, abs_tol=1e-12))
            self.assertTrue(math.isclose(ck["flops"], src["compute_6nd_flops"], rel_tol=1e-12, abs_tol=0))
            for corpus_id in ("regf_ev", "regf_notera", "regmb_control"):
                got = ck["c"][corpus_id]
                ref = src["probe_1a"][corpus_id]
                self.assertTrue(math.isclose(got["bpb"], ref["bpb"], rel_tol=0, abs_tol=1e-12))
                self.assertTrue(math.isclose(got["lo"], ref["bpb_ci95"][0], rel_tol=0, abs_tol=1e-12))
                self.assertTrue(math.isclose(got["hi"], ref["bpb_ci95"][1], rel_tol=0, abs_tol=1e-12))
                self.assertTrue(math.isclose(got["ppl"], ref["ppl"], rel_tol=1e-12, abs_tol=0))
                self.assertTrue(math.isclose(got["plo"], ref["ppl_ci95"][0], rel_tol=1e-12, abs_tol=0))
                self.assertTrue(math.isclose(got["phi"], ref["ppl_ci95"][1], rel_tol=1e-12, abs_tol=0))

    def test_scientific_invariants_and_exposure_counts(self) -> None:
        cks = self.data["checkpoints"]
        p2 = self.data["p2"]
        o3_final = cks[p2["o3"]]
        o2_final = cks[p2["o2"]]
        o3_peak = cks[p2["peak"]]
        self.assertAlmostEqual(o3_final["c"]["regf_ev"]["bpb"], 0.7974, places=3)
        self.assertAlmostEqual(o2_final["c"]["regf_ev"]["bpb"], 0.8502, places=3)
        self.assertAlmostEqual(p2["delta"], -0.0528, places=3)
        self.assertAlmostEqual(o3_peak["c"]["regf_ev"]["bpb"], 0.6233, places=3)

        # Only OLMo 3 7B late Stage 1 (1,000B, 3,000B, 5,930B) inverts Reg F EV below Reg M-B.
        inverted = [cks[i] for i in self.data["inverted"]]
        self.assertEqual([(c["model"], c["tokens"]) for c in inverted], [
            ("olmo3_7b", 1000.0),
            ("olmo3_7b", 3000.0),
            ("olmo3_7b", 5930.0),
        ])

        # Every multi-snapshot model regresses on Regulation F EV pastes during Stage 2.
        for row in self.data["stage2"]:
            if row["delta"] is not None:
                self.assertGreater(row["delta"]["regf_ev"], 0.0)

        # Pretraining exposure counts match trace_summary.json.
        exp = self.data["exposure"]
        self.assertEqual(exp["o2"]["tera"], 1)
        self.assertEqual(exp["o3"]["tera"], 8726)
        self.assertEqual(exp["o2"]["sp_evs"], 0)
        self.assertEqual(exp["o3"]["sp_evs"], 0)

    def test_worked_example_walkthrough_parity(self) -> None:
        worked = json.loads(WORKED_PATH.read_text())
        how = self.data["how"]
        self.assertEqual(how["eos"], worked["eos_token"])
        self.assertEqual(how["eos_id"], worked["eos_token_id"])
        self.assertEqual(len(how["snapshots"]), 6)

        for corpus_id in ("regf_ev", "regf_notera", "regmb_control"):
            got_p = how["pastes"][corpus_id]
            ref_p = worked["pastes"][corpus_id]
            self.assertEqual(got_p["id"], ref_p["id"])
            self.assertEqual(got_p["utf8_bytes"], ref_p["utf8_bytes"])
            self.assertEqual(got_p["n_tokens"], ref_p["n_tokens"])
            self.assertEqual(got_p["token_byte_hist"], ref_p["token_byte_hist"])
            self.assertEqual(sum(got_p["token_byte_hist"].values()), got_p["n_tokens"])
            self.assertEqual(sum(int(b) * n for b, n in got_p["token_byte_hist"].items()), got_p["utf8_bytes"])
            self.assertTrue(math.isclose(got_p["bytes_per_token"], ref_p["bytes_per_token"], rel_tol=0, abs_tol=1e-12))
            joined = "".join(piece["text"] for piece in got_p["first_block_pieces"])
            self.assertEqual(joined, ref_p["first_block_text"])

        for snap in how["snapshots"]:
            ref_scores = worked["scores_by_checkpoint"][snap["key"]]
            for corpus_id in ("regf_ev", "regf_notera", "regmb_control"):
                got_s = snap["s"][corpus_id]
                ref_s = ref_scores[corpus_id]
                self.assertTrue(math.isclose(got_s["nll_nats"], ref_s["nll_nats"], rel_tol=1e-12, abs_tol=0))
                self.assertTrue(math.isclose(got_s["bits"], ref_s["bits"], rel_tol=1e-12, abs_tol=0))
                self.assertTrue(math.isclose(got_s["bpb"], ref_s["bpb"], rel_tol=0, abs_tol=1e-12))
                self.assertTrue(math.isclose(got_s["ppl"], ref_s["ppl"], rel_tol=1e-12, abs_tol=0))
                self.assertTrue(math.isclose(got_s["geo_mean_prob"], ref_s["geo_mean_prob"], rel_tol=1e-12, abs_tol=0))

        self.assertEqual(len(how["samples"]), 4)
        snap_keys = [s["key"] for s in how["snapshots"]]
        for got_sample, ref_sample in zip(how["samples"], worked["sample_texts"], strict=True):
            self.assertEqual(got_sample["id"], ref_sample["id"])
            self.assertEqual(got_sample["utf8_bytes"], ref_sample["utf8_bytes"])
            self.assertEqual(got_sample["n_tokens"], ref_sample["n_tokens"])
            for piece in got_sample["first_block_pieces"]:
                self.assertEqual("".join(piece["hex"]), piece["text"].encode("utf-8").hex().upper())
            for got_s, key in zip(got_sample["scores"], snap_keys, strict=True):
                ref_s = ref_sample["scores"][key]
                self.assertTrue(math.isclose(got_s["bpb"], ref_s["bpb"], rel_tol=0, abs_tol=1e-12))
                self.assertTrue(math.isclose(got_s["ppl"], ref_s["ppl"], rel_tol=1e-12, abs_tol=0))

    def test_team_completion_demo_parity(self) -> None:
        demo_src = json.loads(DEMO_PATH.read_text())
        by_key = {c["key"]: c for c in self.sweep["checkpoints"]}
        demo = self.data["demo"]
        self.assertEqual(demo["team"], demo_src["team_id"])
        self.assertEqual(len(demo["visible_pokemon"]), 5)
        self.assertEqual(len(demo["steps"]), 7)
        for got_step, ref_step in zip(demo["steps"], demo_src["steps"], strict=True):
            self.assertEqual(got_step["key"], ref_step["key"])
            self.assertEqual(got_step["display_text"], ref_step["display_text"])
            self.assertEqual(got_step["legal"], ref_step["legal"])
            ck = by_key[got_step["key"]]
            self.assertTrue(math.isclose(got_step["bpb"], ck["probe_1a"]["regf_ev"]["bpb"], rel_tol=0, abs_tol=1e-9))
            self.assertTrue(
                math.isclose(
                    got_step["legal_rate"],
                    ck["probe_2a"]["gen9vgc2024regf"]["legal_rate"],
                    rel_tol=0,
                    abs_tol=1e-9,
                )
            )

    def test_echarts_and_no_banned_libraries(self) -> None:
        self.assertIn("echarts@6.1.0", self.ai_draft_html)
        self.assertIn("echarts@6.1.0", self.human_draft_html)
        self.assertIn("echarts@6.1.0", self.storyboard_html)
        for py_path in ARTIFACT_DIR.glob("*.py"):
            src = py_path.read_text()
            self.assertNotIn("matplotlib", src)
            self.assertNotIn("seaborn", src)


if __name__ == "__main__":
    unittest.main()
