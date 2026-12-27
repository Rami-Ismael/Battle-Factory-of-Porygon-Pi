"""Unit tests for `run_on_colab.py` using `FakeColabCli` (no live Colab calls)."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPTS_DIR.parent / "src"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SRC_DIR))

import run_on_colab as R
from colab_transport import CliResult, ColabCommandError, ColabSession, FakeColabCli


def _ok(argv: list[str], stdout: str = "", stderr: str = "") -> CliResult:
    return CliResult(argv=tuple(argv), returncode=0, stdout=stdout, stderr=stderr)


def _fail(argv: list[str], stderr: str = "error", stdout: str = "", rc: int = 1) -> CliResult:
    return CliResult(argv=tuple(argv), returncode=rc, stdout=stdout, stderr=stderr)


def _write_npz(path: Path, n: int) -> None:
    with path.open("wb") as fh:
        np.savez_compressed(fh, years=np.zeros((n,), dtype=np.float32))


def _route_exec(argv: list[str], stdin_text: str | None, routes: dict[str, tuple[str, str]]) -> CliResult:
    text = stdin_text or ""
    for needle, (out, err) in routes.items():
        if needle in text:
            return _ok(argv, stdout=out, stderr=err)
    return _ok(argv)


class RunOnColabTests(unittest.TestCase):
    def test_validate_args_rejects_bad_values(self) -> None:
        base = dict(wait=600.0, max_wait=3600.0, poll=60.0, tries=4, copy_every=5, max_active=2)
        R.validate_args(argparse.Namespace(**base))
        for bad in (
            dict(wait=0.0),
            dict(wait=-10.0),
            dict(wait=float("nan")),
            dict(wait=float("inf")),
            dict(max_wait=300.0),
            dict(poll=0.0),
            dict(copy_every=0),
            dict(tries=0),
            dict(max_active=0),
        ):
            with self.assertRaises(SystemExit, msg=str(bad)):
                R.validate_args(argparse.Namespace(**(base | bad)))

    def test_exponential_backoff_and_max_active_wait(self) -> None:
        slept: list[float] = []

        def fake_sleep(s: float) -> None:
            slept.append(s)
            if len(slept) >= 5:
                raise StopIteration

        def handler(argv: list[str], **_kw) -> CliResult:
            if argv[0] == "status":
                return _fail(argv, stderr="Session not found")
            if argv[0] == "sessions":
                return _ok(argv, stdout="")
            return _fail(argv, stderr="Allocation refused (precondition failed)")

        vm = ColabSession("s32", FakeColabCli(handler))
        with patch.object(R.time, "sleep", side_effect=fake_sleep):
            with self.assertRaises(StopIteration):
                R.get_machine(vm, ["A100-80GB", "H100"], 75, 600, 3600, max_active=2)
        self.assertEqual(slept, [600, 1200, 2400, 3600, 3600])

    def test_max_active_1_waits_for_slot_without_calling_new(self) -> None:
        sessions_calls = new_calls = 0
        exists = False

        def handler(argv: list[str], **_kw) -> CliResult:
            nonlocal sessions_calls, new_calls, exists
            if argv[0] == "status":
                return _ok(argv, stdout="[s32] A100") if exists else _fail(argv, stderr="Session not found")
            if argv[0] == "sessions":
                sessions_calls += 1
                return _ok(argv, stdout="[other_job] A100\n" if sessions_calls < 3 else "")
            if argv[0] == "new":
                new_calls += 1
                exists = True
                return _ok(argv)
            if argv[0] == "exec":
                return _ok(argv, stdout="GPU|NVIDIA A100-SXM4-80GB, 81920\n")
            return _ok(argv)

        vm = ColabSession("s32", FakeColabCli(handler))
        with patch.object(R.time, "sleep", return_value=None):
            R.get_machine(vm, ["A100-80GB"], 75, 600, 3600, max_active=1)
        self.assertEqual(sessions_calls, 3)
        self.assertEqual(new_calls, 1)

    def test_permanent_error_fails_fast(self) -> None:
        def handler(argv: list[str], **_kw) -> CliResult:
            if argv[0] == "status":
                return _fail(argv, stderr="Session not found")
            if argv[0] == "sessions":
                return _ok(argv, stdout="")
            return _fail(argv, stderr="[colab] Backend rejected accelerator 'H100'. You may not have quota or entitlement.")

        vm = ColabSession("s32", FakeColabCli(handler))
        with patch.object(R.time, "sleep") as mock_sleep:
            with self.assertRaises(ColabCommandError):
                R.get_machine(vm, ["H100"], 75, 600, 3600, max_active=1)
        mock_sleep.assert_not_called()

    def test_session_exists_fails_closed_on_network_error(self) -> None:
        vm = ColabSession("s1", FakeColabCli(lambda argv, **_kw: _fail(argv, stderr="HTTPSConnectionPool: network down")))
        with self.assertRaises(ColabCommandError):
            R.session_exists(vm)

    def test_get_machine_reuses_session_after_timeout_orphan(self) -> None:
        status_seq = [False, True, True]
        new_calls = 0

        def handler(argv: list[str], **_kw) -> CliResult:
            nonlocal new_calls
            if argv[0] == "status":
                ex = status_seq.pop(0) if status_seq else True
                return _ok(argv, stdout="[s32] A100") if ex else _fail(argv, stderr="Session not found")
            if argv[0] == "sessions":
                return _ok(argv, stdout="")
            if argv[0] == "new":
                new_calls += 1
                return _ok(argv)
            if argv[0] == "exec":
                return _ok(argv, stdout="GPU|NVIDIA A100-SXM4-80GB, 81920\n")
            return _ok(argv)

        vm = ColabSession("s32", FakeColabCli(handler))
        R.get_machine(vm, ["A100-80GB"], 75, 600, 3600, max_active=1)
        self.assertEqual(new_calls, 0)

    def test_stop_session_verifies_disappearance_and_reports_failure(self) -> None:
        checks = [True, False]

        def handler_ok(argv: list[str], **_kw) -> CliResult:
            if argv[0] == "status":
                return _ok(argv, stdout="[s1] A100") if checks.pop(0) else _fail(argv, stderr="Session not found")
            return _ok(argv)

        vm_ok = ColabSession("s1", FakeColabCli(handler_ok))
        with patch.object(R.time, "sleep", return_value=None):
            self.assertTrue(R.stop_session(vm_ok, tries=3, sleep_sec=0))

        vm_stuck = ColabSession("s1", FakeColabCli(lambda argv, **_kw: _ok(argv, stdout="[s1] A100")))
        with patch.object(R.time, "sleep", return_value=None):
            self.assertFalse(R.stop_session(vm_stuck, tries=2, sleep_sec=0))

    def test_set_up_catches_exit_0_remote_exception(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f1 = Path(td) / "script.py"
            f1.write_text("v1")
            routes = {
                "READY_STATE|": ('READY_STATE|{"manifest": {"pip": ["vllm==0.35.0", "hf_xet"], "files": {}}, "files": []}\n', ""),
                "MKDIR_OK": ("MKDIR_OK\n", ""),
                "SETUP_OK": ("", "PackageNotFoundError: hf_xet\n"),
            }
            vm = ColabSession("s1", FakeColabCli(lambda argv, stdin_text=None, **_kw: _route_exec(argv, stdin_text, routes) if argv[0] == "exec" else _ok(argv)))
            with self.assertRaises(RuntimeError):
                R.set_up(vm, {"files": [str(f1)], "pip": ["vllm==0.35.0", "hf_xet"]})

    def test_set_up_catches_nonzero_pip_exit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f1 = Path(td) / "script.py"
            f1.write_text("v1")
            routes = {
                "READY_STATE|": ('READY_STATE|{"manifest": {}, "files": []}\n', ""),
                "MKDIR_OK": ("MKDIR_OK\n", ""),
                "LAUNCHED_PID": ("LAUNCHED_PID 123\n", ""),
                "ALIVE": ("DONE\n", ""),
                "PIP_EXIT|": ("PIP_EXIT|1\n", ""),
            }
            vm = ColabSession("s1", FakeColabCli(lambda argv, stdin_text=None, **_kw: _route_exec(argv, stdin_text, routes) if argv[0] == "exec" else _ok(argv)))
            with patch.object(R.time, "sleep", return_value=None):
                with self.assertRaises(RuntimeError):
                    R.set_up(vm, {"files": [str(f1)], "pip": ["vllm==0.35.0", "hf_xet"]})

    def test_set_up_syncs_changed_files_without_reinstalling_pip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f1 = Path(td) / "script.py"
            f1.write_text("v1")
            uploads: list[tuple[str, str]] = []
            pip_launched = False
            routes = {
                "READY_STATE|": ('READY_STATE|{"manifest": {"pip": ["vllm==0.35.0", "hf_xet"], "files": {"script.py": "oldhash"}}, "files": ["script.py"]}\n', ""),
                "MKDIR_OK": ("MKDIR_OK\n", ""),
                "SETUP_OK": ("SETUP_OK\n", ""),
            }

            def handler(argv: list[str], stdin_text: str | None = None, **_kw) -> CliResult:
                nonlocal pip_launched
                if argv[0] == "upload":
                    uploads.append((argv[3], argv[4]))
                    return _ok(argv)
                if argv[0] == "exec" and stdin_text and "LAUNCHED_PID" in stdin_text:
                    pip_launched = True
                    return _ok(argv, stdout="LAUNCHED_PID 123\n")
                return _route_exec(argv, stdin_text, routes) if argv[0] == "exec" else _ok(argv)

            R.set_up(ColabSession("s1", FakeColabCli(handler)), {"files": [str(f1)], "pip": ["vllm==0.35.0", "hf_xet"]})
            self.assertFalse(pip_launched)
            self.assertEqual(len(uploads), 1)
            self.assertTrue(uploads[0][1].endswith("/script.py"))

    def test_run_job_reattaches_without_overwriting_newer_remote_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "scores"
            out.mkdir()
            _write_npz(out / "olmo2_13b.npz", 323)
            uploads: list[list[str]] = []
            routes = {
                "GPU|": ("GPU|NVIDIA A100-SXM4-40GB, 40960\n", ""),
                "PROBE|": ('PROBE|{"same_pids": [15623], "other_pids": [], "exit_code": "", "remote_n": 374}\n', ""),
                "STATE|": ("STATE|0|finished\n", ""),
            }

            def handler(argv: list[str], stdin_text: str | None = None, **_kw) -> CliResult:
                if argv[0] == "status":
                    return _ok(argv, stdout="[s1] A100")
                if argv[0] == "upload":
                    uploads.append(argv)
                    return _ok(argv)
                if argv[0] == "download":
                    dst = Path(argv[4])
                    _write_npz(dst, 432) if argv[3].endswith(".npz") else dst.write_text("done\n")
                    return _ok(argv)
                return _route_exec(argv, stdin_text, routes) if argv[0] == "exec" else _ok(argv)

            vm = ColabSession("s1", FakeColabCli(handler))
            args = argparse.Namespace(gpus=["A100"], out=out, wait=60, max_wait=300, max_active=2, poll=0.01, copy_every=5)
            with patch.object(R.time, "sleep", return_value=None):
                ok = R.run_job(vm, {"name": "olmo2_13b", "min_vram_gb": 36, "cmd": "echo hi"}, {"files": [], "pip": []}, args)
            self.assertTrue(ok)
            self.assertEqual(uploads, [])
            self.assertEqual(R.npz_value_count(out / "olmo2_13b.npz"), 432)

    def test_run_job_dead_wrapper_fails_immediately_instead_of_hanging(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "scores"
            out.mkdir()
            polls = 0
            routes = {
                "GPU|": ("GPU|NVIDIA A100-SXM4-40GB, 40960\n", ""),
                "PROBE|": ('PROBE|{"same_pids": [], "other_pids": [], "exit_code": "", "remote_n": -1}\n', ""),
                "READY_STATE|": ('READY_STATE|{"manifest": {"pip": [], "files": {}}, "files": []}\n', ""),
                "MKDIR_OK": ("MKDIR_OK\n", ""),
                "SETUP_OK": ("SETUP_OK\n", ""),
                "CLEAR_EXIT_OK": ("CLEAR_EXIT_OK\n", ""),
                "LAUNCHED_PID": ("LAUNCHED_PID 999\n", ""),
            }

            def handler(argv: list[str], stdin_text: str | None = None, **_kw) -> CliResult:
                nonlocal polls
                if argv[0] == "status":
                    return _ok(argv, stdout="[s1] A100")
                if argv[0] == "download":
                    return _fail(argv, stderr="not found")
                if argv[0] == "exec" and stdin_text and "'STATE|'" in stdin_text:
                    polls += 1
                    return _ok(argv, stdout="STATE|DEAD|Killed\n")
                return _route_exec(argv, stdin_text, routes) if argv[0] == "exec" else _ok(argv)

            vm = ColabSession("s1", FakeColabCli(handler))
            args = argparse.Namespace(gpus=["A100"], out=out, wait=60, max_wait=300, max_active=2, poll=0.01, copy_every=5)
            with patch.object(R.time, "sleep", return_value=None):
                ok = R.run_job(vm, {"name": "qwen", "min_vram_gb": 30, "cmd": "echo hi"}, {"files": [], "pip": []}, args)
            self.assertFalse(ok)
            self.assertEqual(polls, 1)

    def test_run_job_stops_other_job_pids_and_retries_final_download(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "scores"
            out.mkdir()
            _write_npz(out / "job2.npz", 10)
            stopped_other = False
            dl_attempts = 0
            routes = {
                "GPU|": ("GPU|NVIDIA A100-SXM4-40GB, 40960\n", ""),
                "PROBE|": ('PROBE|{"same_pids": [], "other_pids": [777], "exit_code": "", "remote_n": 20}\n', ""),
                "READY_STATE|": ('READY_STATE|{"manifest": {"pip": [], "files": {}}, "files": []}\n', ""),
                "MKDIR_OK": ("MKDIR_OK\n", ""),
                "SETUP_OK": ("SETUP_OK\n", ""),
                "CLEAR_EXIT_OK": ("CLEAR_EXIT_OK\n", ""),
                "LAUNCHED_PID": ("LAUNCHED_PID 888\n", ""),
                "STATE|": ("STATE|0|done\n", ""),
            }

            def handle_download(argv: list[str]) -> CliResult:
                nonlocal dl_attempts
                if not argv[3].endswith(".npz"):
                    Path(argv[4]).write_text("log\n")
                    return _ok(argv)
                dl_attempts += 1
                if dl_attempts < 4:
                    return _fail(argv, stderr="transient")
                _write_npz(Path(argv[4]), 50)
                return _ok(argv)

            def handler(argv: list[str], stdin_text: str | None = None, **_kw) -> CliResult:
                nonlocal stopped_other
                if argv[0] == "status":
                    return _ok(argv, stdout="[s1] A100")
                if argv[0] == "download":
                    return handle_download(argv)
                if argv[0] == "exec" and stdin_text and "STOP_OTHER_OK" in stdin_text:
                    stopped_other = True
                    return _ok(argv, stdout="STOP_OTHER_OK\n")
                return _route_exec(argv, stdin_text, routes) if argv[0] == "exec" else _ok(argv)

            vm = ColabSession("s1", FakeColabCli(handler))
            args = argparse.Namespace(gpus=["A100"], out=out, wait=60, max_wait=300, max_active=2, poll=0.01, copy_every=5)
            with patch.object(R.time, "sleep", return_value=None):
                ok = R.run_job(vm, {"name": "job2", "min_vram_gb": 30, "cmd": "echo hi"}, {"files": [], "pip": []}, args)
            self.assertTrue(ok)
            self.assertTrue(stopped_other)
            self.assertGreaterEqual(dl_attempts, 4)
            self.assertEqual(R.npz_value_count(out / "job2.npz"), 50)

    def test_run_job_recovers_completed_remote_job_without_rerunning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "scores"
            out.mkdir()
            _write_npz(out / "job1.npz", 10)
            launched = uploaded = False
            routes = {
                "GPU|": ("GPU|NVIDIA A100-SXM4-40GB, 40960\n", ""),
                "PROBE|": ('PROBE|{"same_pids": [], "other_pids": [], "exit_code": "0", "remote_n": 100}\n', ""),
            }

            def handler(argv: list[str], stdin_text: str | None = None, **_kw) -> CliResult:
                nonlocal launched, uploaded
                if argv[0] == "status":
                    return _ok(argv, stdout="[s1] A100")
                if argv[0] == "upload":
                    uploaded = True
                    return _ok(argv)
                if argv[0] == "download":
                    dst = Path(argv[4])
                    _write_npz(dst, 100) if argv[3].endswith(".npz") else dst.write_text("log\n")
                    return _ok(argv)
                if argv[0] == "exec" and stdin_text and "LAUNCHED_PID" in stdin_text:
                    launched = True
                    return _ok(argv, stdout="LAUNCHED_PID 1\n")
                return _route_exec(argv, stdin_text, routes) if argv[0] == "exec" else _ok(argv)

            vm = ColabSession("s1", FakeColabCli(handler))
            args = argparse.Namespace(gpus=["A100"], out=out, wait=60, max_wait=300, max_active=2, poll=0.01, copy_every=5)
            with patch.object(R.time, "sleep", return_value=None):
                ok = R.run_job(vm, {"name": "job1", "min_vram_gb": 30, "cmd": "echo hi"}, {"files": [], "pip": []}, args)
            self.assertTrue(ok)
            self.assertFalse(launched)
            self.assertFalse(uploaded)
            self.assertEqual(R.npz_value_count(out / "job1.npz"), 100)

    def test_wrapper_shell_preserves_cache_on_failure_and_cleans_before_exit_on_success(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hf = root / "hf"
            hf.mkdir()
            (hf / "weights.bin").write_bytes(b"abc")

            def make_shell(cmd: str) -> str:
                return (
                    f": run_on_colab:j1; {cmd}; rc=$?; "
                    f'if [ "$rc" -eq 0 ]; then rm -rf {hf}; fi; '
                    "printf '%s\\n' \"$rc\" > j1.exit.tmp && mv j1.exit.tmp j1.exit"
                )

            subprocess.run(["bash", "-c", make_shell("false")], cwd=root, check=True)
            self.assertEqual((root / "j1.exit").read_text().strip(), "1")
            self.assertTrue((hf / "weights.bin").exists())
            self.assertFalse((root / "j1.exit.tmp").exists())

            subprocess.run(["bash", "-c", make_shell("true")], cwd=root, check=True)
            self.assertEqual((root / "j1.exit").read_text().strip(), "0")
            self.assertFalse(hf.exists())
            self.assertFalse((root / "j1.exit.tmp").exists())

    def test_job_pattern_matches_current_and_legacy_and_escapes_special_chars(self) -> None:
        pat = re.compile(R.job_pattern("qwen3.5+9b"))
        self.assertIsNotNone(pat.search("  41218 bash -c : run_on_colab:qwen3.5+9b; python3 foo.py"))
        self.assertIsNotNone(pat.search("  41218 bash -c rm -f qwen3.5+9b.exit; python3 foo.py"))
        self.assertIsNone(pat.search("  41218 bash -c : run_on_colab:qwen3X59b; python3 foo.py"))

    def test_get_machine_probes_one_gpu_per_backoff_step(self) -> None:
        events: list[str] = []

        def fake_sleep(s: float) -> None:
            events.append(f"sleep:{int(s)}")
            if len([e for e in events if e.startswith("sleep:")]) >= 4:
                raise StopIteration

        def handler(argv: list[str], **_kw) -> CliResult:
            if argv[0] == "status":
                return _fail(argv, stderr="Session not found")
            if argv[0] == "sessions":
                return _ok(argv, stdout="")
            if argv[0] == "new":
                gpu_idx = argv.index("--gpu") + 1
                tag = f"{argv[gpu_idx]}-highmem" if "--high-mem" in argv else argv[gpu_idx]
                events.append(f"new:{tag}")
                return _fail(argv, stderr="Allocation refused")
            return _ok(argv)

        vm = ColabSession("s32", FakeColabCli(handler))
        with patch.object(R.time, "sleep", side_effect=fake_sleep):
            with self.assertRaises(StopIteration):
                R.get_machine(vm, ["A100-80GB", "H100"], 75, 120, 960, max_active=1)
        self.assertEqual(
            events,
            [
                "new:A100-highmem",
                "sleep:120",
                "new:H100",
                "sleep:240",
                "new:A100-highmem",
                "sleep:480",
                "new:H100",
                "sleep:960",
            ],
        )

    def test_cli_defaults_to_single_active_session(self) -> None:
        args = R.build_parser().parse_args(["--queue", "q.json", "--out", "out"])
        self.assertEqual(args.max_active, 1)

    def test_acquire_session_lock_blocks_second_holder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "s1.lock"
            with R.acquire_session_lock(lock_path):
                with self.assertRaises(RuntimeError):
                    with R.acquire_session_lock(lock_path):
                        pass
            with R.acquire_session_lock(lock_path):
                pass
            with R.acquire_session_lock(None):
                pass

    def test_default_lock_path_sanitizes_traversal_and_slashes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_dir = Path(td)
            for raw in ("a/b", "../out", "/tmp/evil", ".."):
                p = R.default_lock_path(raw, lock_dir=lock_dir)
                self.assertEqual(p.parent, lock_dir, msg=raw)
                self.assertTrue(p.name.endswith(".lock"), msg=raw)
                self.assertNotIn("/", p.name, msg=raw)
                self.assertNotIn("..", p.name, msg=raw)
            self.assertNotEqual(
                R.default_lock_path("a/b", lock_dir=lock_dir),
                R.default_lock_path("a_b", lock_dir=lock_dir),
            )


if __name__ == "__main__":
    unittest.main()
