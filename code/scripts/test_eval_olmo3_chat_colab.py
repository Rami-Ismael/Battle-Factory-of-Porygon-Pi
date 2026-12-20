"""Unit tests for code/scripts/eval_olmo3_chat_colab.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import eval_olmo3_chat_colab as mod
import vllm_inference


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
        sampling = vllm_inference.resolve_sampling_config(args)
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
        mod.build_sampling(args)
        self.assertEqual(sampling["temperature"], 0.8)
        self.assertEqual(sampling["presence_penalty"], 0.5)
        self.assertEqual(sampling["top_k"], 20)
        self.assertEqual(sampling["thinking_mode"], "on")

    def test_bad_sampling_fails_before_a_gpu_starts(self) -> None:
        args, _ = self._parse(["--n-samples", "16", "--temperature", "0.0"])
        with self.assertRaises(ValueError):
            mod.build_sampling(args)

    def test_strip_no_copy_edits_the_uploaded_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            tasks = Path(folder) / "tasks.json"
            tasks.write_text(json.dumps({"tasks": [{"user_prompt": f"Build.{mod.NO_COPY_SENTENCE} Go."}]}))
            out = mod.write_remote_tasks(tasks, Path(folder) / "out", strip_no_copy=True)
            self.assertEqual(json.loads(out.read_text())["tasks"][0]["user_prompt"], "Build. Go.")
            self.assertEqual(mod.write_remote_tasks(tasks, Path(folder), strip_no_copy=False), tasks)
            with self.assertRaises(RuntimeError):
                mod.write_remote_tasks(out, Path(folder), strip_no_copy=True)

    def _run_main(self, folder: Path, *, missing: str = "", setup_error: bool = False) -> tuple[mock.Mock, Path]:
        """Run the launcher on a fake Colab session that cannot download files ending in `missing`."""
        vm = mock.Mock()
        vm.name = "s"
        vm.exec_python.return_value = SimpleNamespace(returncode=0, stdout="LAUNCHED_PID=1", stderr="")

        def download(remote: str, local: Path, *, required: bool, **_: object) -> bool:
            if missing and remote.endswith(missing):
                if required:
                    raise RuntimeError(remote)
                return False
            local.write_text("{}")
            return True

        vm.download.side_effect = download
        tasks = folder / "tasks.json"
        tasks.write_text('{"tasks": []}')
        argv = ["--hf-repo", "m", "--session", "s", "--tasks", str(tasks), "--out-dir", str(folder)]
        setup = mock.Mock(side_effect=RuntimeError("install failed") if setup_error else None)
        with (
            mock.patch.object(mod, "ColabSession", return_value=vm),
            mock.patch.object(mod, "provision_and_setup", setup),
            mock.patch.object(mod, "_poll_detached_worker", return_value=0),
            self.assertRaises(RuntimeError),
        ):
            mod.main(argv)
        return vm, folder / "raw_chat_eval.json"

    def test_a_lost_outputs_file_does_not_cost_the_results(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            vm, results = self._run_main(Path(folder), missing=".outputs.jsonl")
            self.assertTrue(results.exists())
            vm.stop.assert_called_once()

    def test_a_failed_setup_stops_the_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            vm, _ = self._run_main(Path(folder), setup_error=True)
            vm.stop.assert_called_once()

    def test_worker_and_launch_scripts_compile_and_forward_flags(self) -> None:
        compile(mod.build_setup_script(), "<setup>", "exec")
        args, _ = self._parse([
            "--sampling-preset",
            "qwen35_think_precise",
            "--quantization",
            "auto",
            "--language-model-only",
            "auto",
            "--think-budget",
            "32768",
            "--max-num-batched-tokens",
            "16384",
            "--gdn-prefill-backend",
            "triton",
            "--use-replayssm",
            "off",
            "--out-name",
            "o'clock_test.json",
        ])
        argv = mod.build_worker_argv(args, "/content/olmo3_chat_eval/o'clock_test.json")
        # The vLLM command line must read back every flag the launcher was given.
        remote = vllm_inference.build_arg_parser().parse_args(argv[1:])
        self.assertEqual(vllm_inference.build_sampling(remote), mod.build_sampling(args))
        self.assertEqual(
            (remote.model, remote.think_budget, remote.max_num_batched_tokens, remote.gdn_prefill_backend, remote.use_replayssm),
            ("Qwen/Qwen3.5-9B", 32768, 16384, "triton", "off"),
        )
        # Default flags also round-trip without adding an unset batch size.
        default_args, _ = self._parse([])
        default_argv = mod.build_worker_argv(default_args, "/content/olmo3_chat_eval/default.json")
        self.assertNotIn("--max-num-batched-tokens", default_argv)
        default_remote = vllm_inference.build_arg_parser().parse_args(default_argv[1:])
        self.assertEqual(
            (default_remote.max_num_batched_tokens, default_remote.gdn_prefill_backend, default_remote.use_replayssm),
            (None, "auto", "auto"),
        )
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


if __name__ == "__main__":
    unittest.main()
