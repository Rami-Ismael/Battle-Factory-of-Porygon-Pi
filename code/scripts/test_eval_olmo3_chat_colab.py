"""Unit tests for code/scripts/eval_olmo3_chat_colab.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import eval_olmo3_chat_colab as mod


class TestEvalChatColab(unittest.TestCase):
    def _parse(self, extra: list[str]) -> tuple[mod.argparse.Namespace, dict]:
        base = [
            "--hf-repo",
            "Qwen/Qwen3.5-9B",
            "--session",
            "test_sess",
            "--tasks",
            "/tmp/tasks.json",
            "--out-dir",
            "/tmp/out",
            *extra,
        ]
        args = mod.build_arg_parser().parse_args(base)
        sampling = mod.resolve_sampling_config(args)
        return args, sampling

    def test_qwen35_three_official_presets(self) -> None:
        _, precise = self._parse(["--sampling-preset", "qwen35_think_precise"])
        self.assertEqual(precise["thinking_mode"], "on")
        self.assertEqual(precise["temperature"], 0.6)
        self.assertEqual(precise["top_p"], 0.95)
        self.assertEqual(precise["top_k"], 20)
        self.assertEqual(precise["presence_penalty"], 0.0)

        _, general = self._parse(["--sampling-preset", "qwen35_think_general"])
        self.assertEqual(general["thinking_mode"], "on")
        self.assertEqual(general["temperature"], 1.0)
        self.assertEqual(general["top_p"], 0.95)
        self.assertEqual(general["top_k"], 20)
        self.assertEqual(general["presence_penalty"], 1.5)

        _, nonthink = self._parse(["--sampling-preset", "qwen35_nonthink_general"])
        self.assertEqual(nonthink["thinking_mode"], "off")
        self.assertEqual(nonthink["temperature"], 0.7)
        self.assertEqual(nonthink["top_p"], 0.8)
        self.assertEqual(nonthink["top_k"], 20)
        self.assertEqual(nonthink["presence_penalty"], 1.5)

    def test_cli_flags_override_preset(self) -> None:
        args, sampling = self._parse([
            "--sampling-preset",
            "qwen35_think_general",
            "--temperature",
            "0.8",
            "--n-samples",
            "16",
            "--presence-penalty",
            "0.5",
        ])
        mod.validate_runtime_args(args, sampling)
        self.assertEqual(sampling["temperature"], 0.8)
        self.assertEqual(sampling["presence_penalty"], 0.5)
        self.assertEqual(sampling["top_k"], 20)
        self.assertEqual(sampling["thinking_mode"], "on")

    def test_fail_fast_validation(self) -> None:
        args, sampling = self._parse(["--engine", "vllm", "--n-samples", "16", "--temperature", "0.0"])
        with self.assertRaises(ValueError):
            mod.validate_runtime_args(args, sampling)

        args2, sampling2 = self._parse(["--engine", "transformers", "--quantization", "fp8"])
        with self.assertRaises(ValueError):
            mod.validate_runtime_args(args2, sampling2)

        args3, sampling3 = self._parse(["--engine", "transformers", "--n-samples", "4"])
        with self.assertRaises(ValueError):
            mod.validate_runtime_args(args3, sampling3)

    def test_extract_answer_prefilled_and_full_think_and_special_tokens(self) -> None:
        specials = ["<|im_end|>", "<|endoftext|>", "<think>", "</think>"]
        # Qwen3.5 / OLMo 3 Think style: prompt pre-filled <think>\n
        thought, ans, hit = mod.extract_answer(
            "Let us pick Rillaboom.\n</think>\n\n```text\nRillaboom @ Assault Vest\n```<|im_end|>",
            is_think=True,
            special_tokens=specials,
        )
        self.assertTrue(hit)
        self.assertEqual(thought, "Let us pick Rillaboom.")
        self.assertEqual(ans, "Rillaboom @ Assault Vest")

        # Qwen3 style: completion emits both <think> and </think>
        thought2, ans2, hit2 = mod.extract_answer(
            "<think>\nCheck clauses.\n</think>\nGarchomp @ Life Orb<|endoftext|>",
            is_think=True,
            special_tokens=specials,
        )
        self.assertTrue(hit2)
        self.assertEqual(thought2, "Check clauses.")
        self.assertEqual(ans2, "Garchomp @ Life Orb")

        # Unclosed thinking
        thought3, ans3, hit3 = mod.extract_answer("Still thinking...", is_think=True, special_tokens=specials)
        self.assertFalse(hit3)
        self.assertEqual(thought3, "Still thinking...")
        self.assertEqual(ans3, "")

        # Non-thinking with residual empty think tag
        thought4, ans4, hit4 = mod.extract_answer(
            "<think>\n\n</think>\n\nIncineroar @ Sitrus Berry<|im_end|>",
            is_think=False,
            special_tokens=specials,
        )
        self.assertFalse(hit4)
        self.assertEqual(thought4, "")
        self.assertEqual(ans4, "Incineroar @ Sitrus Berry")

    def test_worker_and_launch_scripts_compile_and_forward_flags(self) -> None:
        compile(mod.REMOTE_WORKER_SCRIPT, "<remote_worker>", "exec")
        args, sampling = self._parse([
            "--sampling-preset",
            "qwen35_think_precise",
            "--quantization",
            "auto",
            "--language-model-only",
            "auto",
            "--think-budget",
            "32768",
            "--out-name",
            "o'clock_test.json",
        ])
        argv = mod.build_worker_argv(args, sampling, "/content/olmo3_chat_eval/o'clock_test.json")
        self.assertIn("--quantization", argv)
        self.assertIn("auto", argv)
        self.assertIn("--language-model-only", argv)
        self.assertIn("--top-k", argv)
        self.assertIn("20", argv)
        self.assertIn("--presence-penalty", argv)
        launch_src = mod.build_detached_launch_script(
            argv,
            "/content/olmo3_chat_eval/o'clock_test.json",
            "/content/olmo3_chat_eval/o'clock_test.json.log",
            "/content/olmo3_chat_eval/o'clock_test.json.rc",
            "/content/olmo3_chat_eval/o'clock_test.json.pid",
        )
        compile(launch_src, "<launch_script>", "exec")
        self.assertIn("already_running", launch_src)
        self.assertIn("already_running_ps", launch_src)
        self.assertIn("State:\\tZ", launch_src)


    def test_nvml_peak_monitor_tracks_real_peak_and_never_fabricates(self) -> None:
        # Execute just the _NvmlPeakMonitor class definition from REMOTE_WORKER_SCRIPT in isolation
        import ast
        from unittest import mock

        tree = ast.parse(mod.REMOTE_WORKER_SCRIPT)
        cls_node = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_NvmlPeakMonitor"
        )
        ns: dict = {}
        exec(
            "import os, subprocess, threading\n" + ast.unparse(cls_node),
            ns,
        )
        mon_cls = ns["_NvmlPeakMonitor"]

        # 1. Rising peak across samples, honoring CUDA_VISIBLE_DEVICES=1
        samples = iter(["1000, 24576\n12000, 81920\n", "1000, 24576\n68000, 81920\n", "1000, 24576\n54000, 81920\n"])
        with (
            mock.patch.dict(ns["os"].environ, {"CUDA_VISIBLE_DEVICES": "1"}),
            mock.patch.object(ns["subprocess"], "check_output", side_effect=lambda *a, **kw: next(samples)),
        ):
            mon = mon_cls(interval_sec=10.0)
            mon._sample_once()
            mon._sample_once()
            mon._sample_once()
            self.assertEqual(mon.peak_used_mb, 68000.0)
            self.assertEqual(mon.total_mb, 81920.0)
            self.assertEqual(mon.n_samples, 3)

        # 2. When nvidia-smi fails, peak stays None (never fabricated)
        with mock.patch.object(ns["subprocess"], "check_output", side_effect=FileNotFoundError("no nvidia-smi")):
            mon2 = mon_cls(interval_sec=10.0)
            mon2._sample_once()
            self.assertIsNone(mon2.peak_used_mb)
            self.assertEqual(mon2.n_samples, 0)

        # 3. Ensure no hardcoded 0.82 VRAM fabrication remains in REMOTE_WORKER_SCRIPT
        self.assertNotIn("* 0.82", mod.REMOTE_WORKER_SCRIPT)


if __name__ == "__main__":
    unittest.main()
