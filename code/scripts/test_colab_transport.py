"""Interface-level tests for `code/src/colab_transport.py` and `code/src/bundle_archive.py`."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import stat
import sys
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import bundle_archive as ba
import colab_transport as ct


def _make_executable(path: Path, body: str) -> Path:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _exec_capture(code: str) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            exec(compile(code, '<remote-payload>', 'exec'), {})
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
    return buf.getvalue()


class ColabTransportTests(unittest.TestCase):
    def test_parse_active_sessions_ignores_banners_and_blanks(self) -> None:
        mixed = (
            '[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)\n'
            '[colab] No active sessions found on server.\n'
            '[ ]\n'
            '  [ettin17m_run] GPU=L4\n'
            '[s1] Hardware: L4\n'
        )
        self.assertEqual(ct.parse_active_sessions(mixed), ['ettin17m_run', 's1'])

    def test_wait_for_free_slot_fails_closed_on_cli_error(self) -> None:
        responses = [
            ct.CliResult(argv=('sessions',), returncode=1, stdout='', stderr='transient network error'),
            ct.CliResult(argv=('sessions',), returncode=0, stdout='[a] L4\n[b] L4\n', stderr=''),
            ct.CliResult(argv=('sessions',), returncode=0, stdout='[a] L4\n', stderr=''),
        ]
        idx = {'n': 0}

        def _handler(_args, **_kw):
            r = responses[idx['n']]
            idx['n'] += 1
            return r

        cli = ct.FakeColabCli(_handler)
        sleeps: list[float] = []
        active = ct.wait_for_free_slot(cli, 'target', max_active=2, poll_sec=5.0, sleep=sleeps.append)
        self.assertEqual(active, ['a'])
        self.assertEqual(len(cli.calls), 3)
        self.assertEqual(sleeps, [5.0, 5.0])

    def test_subprocess_colab_cli_argv_env_stdin_timeout_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock = root / 'cli.lock'
            fake_bin = _make_executable(
                root / 'fake-colab',
                '#!/bin/sh\n'
                'if [ "$1" = "sleep" ]; then sleep 2; exit 0; fi\n'
                'if [ "$1" = "fail" ]; then echo "boom-tail"; exit 3; fi\n'
                'printf "ARGV=%s\\n" "$*"\n'
                'printf "REQ=%s\\n" "$COLAB_CLI_REQUEST_TIMEOUT"\n'
                'printf "RET=%s\\n" "$COLAB_CLI_ASSIGN_RETRIES"\n'
                'printf "STDIN=%s\\n" "$(cat)"\n',
            )
            with mock.patch.dict(os.environ, {'COLAB_CLI_ASSIGN_RETRIES': '9'}, clear=False):
                cli = ct.SubprocessColabCli(bin_path=str(fake_bin), lock_file=lock)
                res = cli.run(['exec', '-s', 's1'], stdin_text='hello-stdin', timeout=10)
            self.assertTrue(res.ok)
            self.assertIn('ARGV=exec -s s1', res.stdout)
            self.assertIn('REQ=65', res.stdout)
            self.assertIn('RET=9', res.stdout)
            self.assertIn('STDIN=hello-stdin', res.stdout)

            timed = cli.run(['sleep'], timeout=0.15)
            self.assertFalse(timed.ok)
            self.assertEqual(timed.returncode, ct.TIMEOUT_RETURNCODE)
            self.assertTrue(timed.timed_out)

            fail_bin = _make_executable(
                root / 'fail-colab',
                '#!/bin/sh\n'
                'echo "stdout-error-tail"\n'
                'exit 3\n',
            )
            vm = ct.ColabSession('s1', ct.SubprocessColabCli(bin_path=str(fail_bin), lock_file=lock))
            with self.assertRaises(ct.ColabCommandError) as ctx:
                vm.exec_python('print(1)', check=True)
            self.assertIn('rc=3', str(ctx.exception))
            self.assertIn('stdout-error-tail', str(ctx.exception))

    def test_subprocess_colab_cli_serializes_concurrent_threads_with_flock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock = root / 'shared.lock'
            trace = root / 'intervals.log'
            fake_bin = _make_executable(
                root / 'slow-colab',
                f'#!{sys.executable}\n'
                'import sys, time\n'
                f'p = {str(trace)!r}\n'
                't0 = time.monotonic()\n'
                'time.sleep(0.2)\n'
                't1 = time.monotonic()\n'
                "with open(p, 'a') as fh:\n"
                "    fh.write(f'{t0:.6f} {t1:.6f}\\n')\n",
            )
            cli = ct.SubprocessColabCli(bin_path=str(fake_bin), lock_file=lock)
            errors: list[Exception] = []

            def _worker() -> None:
                try:
                    res = cli.run(['sessions'], timeout=10)
                    assert res.ok
                except Exception as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=_worker)
            t2 = threading.Thread(target=_worker)
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)
            self.assertEqual(errors, [])

            intervals = [
                tuple(float(x) for x in line.split())
                for line in trace.read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(intervals), 2)
            intervals.sort()
            self.assertLessEqual(intervals[0][1], intervals[1][0] + 1e-4)

    def test_resolve_colab_bin_and_lock_file_precedence(self) -> None:
        fake_home = '/tmp/isolated_home_test'
        # 1) Explicit env vars win.
        self.assertEqual(
            ct.resolve_colab_bin({'COLAB_CLI_BIN': '/custom/colab', 'HOME': fake_home, 'PATH': ''}),
            '/custom/colab',
        )
        self.assertEqual(
            ct.resolve_lock_file({'COLAB_CLI_LOCK': '/custom/lock', 'HOME': fake_home}),
            Path('/custom/lock'),
        )
        # 2) shutil.which wins over home default when env var unset.
        with mock.patch.object(shutil, 'which', return_value='/opt/bin/colab'):
            resolved_which = ct.resolve_colab_bin({'HOME': fake_home, 'PATH': '/opt/bin'})
        self.assertEqual(resolved_which, '/opt/bin/colab')
        self.assertNotIn('/Users/ramiismael', resolved_which)
        # 3) Home default uses active HOME and never hardcodes a personal path.
        with mock.patch.object(shutil, 'which', return_value=None):
            resolved_home = ct.resolve_colab_bin({'HOME': fake_home, 'PATH': ''})
        self.assertEqual(resolved_home, f'{fake_home}/.local/bin/colab')
        self.assertNotIn('/Users/ramiismael', resolved_home)
        lock_default = ct.resolve_lock_file({'HOME': fake_home})
        self.assertEqual(lock_default, Path(fake_home) / 'vgc-data/ettin_17m_runs/colab_cli.lock')
        self.assertNotIn('/Users/ramiismael', str(lock_default))

    def test_upload_small_chunked_error_and_local_reassembly_script(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            small = root / 'small.bin'
            small.write_bytes(b'abc')
            cli_small = ct.FakeColabCli()
            vm_small = ct.ColabSession('s1', cli_small)
            vm_small.upload(small, '/content/small.bin', chunk_bytes=1024)
            self.assertEqual(len(cli_small.calls), 1)
            self.assertEqual(cli_small.calls[0].argv[:3], ('upload', '-s', 's1'))

            big = root / 'big.bin'
            big_bytes = os.urandom(2560)
            big.write_bytes(big_bytes)

            def _chunk_ok(args, **_kw):
                if args[0] == 'exec' and 'UPLOAD_OK' in (_kw.get('stdin_text') or ''):
                    return ct.CliResult(argv=tuple(args), returncode=0, stdout=f'UPLOAD_OK {len(big_bytes)}\n', stderr='')
                return ct.CliResult(argv=tuple(args), returncode=0, stdout='', stderr='')

            cli_big = ct.FakeColabCli(_chunk_ok)
            vm_big = ct.ColabSession('s1', cli_big)
            vm_big.upload(big, '/content/big.bin', chunk_bytes=1024)
            # 1 mkdir + 3 part uploads + 1 reassembly = 5 calls
            self.assertEqual([c.argv[0] for c in cli_big.calls], ['exec', 'upload', 'upload', 'upload', 'exec'])

            cli_bad = ct.FakeColabCli(lambda args, **_kw: ct.CliResult(argv=tuple(args), returncode=0, stdout='', stderr=''))
            vm_bad = ct.ColabSession('s1', cli_bad)
            with self.assertRaises(ct.ColabTransferError):
                vm_bad.upload(big, '/content/big.bin', chunk_bytes=1024)

            # Execute reassembly_script locally on real temp paths.
            parts_dir = root / 'parts_ok'
            parts_dir.mkdir()
            (parts_dir / 'part_000').write_bytes(big_bytes[:1024])
            (parts_dir / 'part_001').write_bytes(big_bytes[1024:2048])
            (parts_dir / 'part_002').write_bytes(big_bytes[2048:])
            dst = root / 'out' / 'rebuilt.bin'
            script = ct.reassembly_script(
                parts_dir=str(parts_dir),
                parts=['part_000', 'part_001', 'part_002'],
                remote_path=str(dst),
                size=len(big_bytes),
                sha256=hashlib.sha256(big_bytes).hexdigest(),
            )
            out = _exec_capture(script)
            self.assertIn(f'UPLOAD_OK {len(big_bytes)}', out)
            self.assertEqual(dst.read_bytes(), big_bytes)
            self.assertFalse(parts_dir.exists())

            # Corrupted chunk fails assertion without replacing dst or leaving .part.
            parts_corrupt = root / 'parts_bad'
            parts_corrupt.mkdir()
            (parts_corrupt / 'part_000').write_bytes(b'X' * 1024)
            (parts_corrupt / 'part_001').write_bytes(big_bytes[1024:2048])
            (parts_corrupt / 'part_002').write_bytes(big_bytes[2048:])
            dst_keep = root / 'out' / 'keep.bin'
            dst_keep.write_bytes(b'original-intact')
            bad_script = ct.reassembly_script(
                parts_dir=str(parts_corrupt),
                parts=['part_000', 'part_001', 'part_002'],
                remote_path=str(dst_keep),
                size=len(big_bytes),
                sha256=hashlib.sha256(big_bytes).hexdigest(),
            )
            with self.assertRaises(AssertionError):
                _exec_capture(bad_script)
            self.assertEqual(dst_keep.read_bytes(), b'original-intact')
            self.assertFalse((dst_keep.parent / (dst_keep.name + '.part')).exists())

    def test_download_is_atomic_and_rejects_empty_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            best = Path(td) / 'best.pt'
            best.write_bytes(b'good')

            def _partial_fail(args, **_kw):
                Path(args[4]).write_bytes(b'par')
                return ct.CliResult(argv=tuple(args), returncode=1, stdout='', stderr='interrupted')

            vm_fail = ct.ColabSession('s1', ct.FakeColabCli(_partial_fail))
            self.assertFalse(vm_fail.download('/content/best.pt', best, required=False))
            self.assertEqual(best.read_bytes(), b'good')
            self.assertFalse((best.parent / (best.name + '.part')).exists())

            def _empty_ok(args, **_kw):
                Path(args[4]).write_bytes(b'')
                return ct.CliResult(argv=tuple(args), returncode=0, stdout='', stderr='')

            vm_empty = ct.ColabSession('s1', ct.FakeColabCli(_empty_ok))
            with self.assertRaises(ct.ColabTransferError):
                vm_empty.download('/content/best.pt', best, required=True)
            self.assertEqual(best.read_bytes(), b'good')
            self.assertFalse(vm_empty.download('/content/best.pt', best, required=False))
            self.assertEqual(best.read_bytes(), b'good')

    def test_launch_script_runs_locally_and_honors_guard_pattern(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log_file = root / 'job.log'
            script = ct.launch_script(
                [sys.executable, '-c', 'print(42)'],
                log_path=str(log_file),
                cwd=str(root),
                env={'PYTHONUNBUFFERED': '1'},
                guard_pattern=None,
                append=True,
            )
            out = _exec_capture(script)
            res = ct.parse_launch_output(out)
            self.assertIsNotNone(res.pid)
            self.assertIsNone(res.already_running)
            assert res.pid is not None
            with contextlib.suppress(ChildProcessError):
                os.waitpid(int(res.pid), 0)
            self.assertIn('42', log_file.read_text())

            # Guard matching our own live python process returns already_running.
            guard_script = ct.launch_script(
                [sys.executable, '-c', 'print(99)'],
                log_path=str(root / 'guarded.log'),
                cwd=str(root),
                env={},
                guard_pattern=r'python',
                append=True,
            )
            guard_out = _exec_capture(guard_script)
            guard_res = ct.parse_launch_output(guard_out)
            self.assertIsNone(guard_res.pid)
            self.assertIsNotNone(guard_res.already_running)
            self.assertFalse((root / 'guarded.log').exists())

            # launch_detached raises if remote output contains neither LAUNCHED_PID nor ALREADY_RUNNING.
            vm_garbled = ct.ColabSession(
                's1', ct.FakeColabCli(lambda a, **_kw: ct.CliResult(argv=tuple(a), returncode=0, stdout='unexpected banner only\n', stderr='')),
            )
            with self.assertRaises(RuntimeError):
                vm_garbled.launch_detached(['echo', 'hi'], log_path='/tmp/x.log', cwd='/tmp')

    def test_wait_pid_done_failure_cap_timeout_and_local_probe(self) -> None:
        # 1) DONE returns immediately after one poll.
        vm_done = ct.ColabSession('s1', ct.FakeColabCli(lambda a, **_kw: ct.CliResult(argv=tuple(a), returncode=0, stdout='DONE ok\n', stderr='')))
        vm_done.wait_pid('123', log_path='/tmp/x.log', label='job', poll_sec=0, sleep=lambda _s: None)

        # 2) 3 consecutive failures raise RuntimeError when max_failures=3.
        cli_err = ct.FakeColabCli(lambda a, **_kw: ct.CliResult(argv=tuple(a), returncode=1, stdout='', stderr='gone'))
        vm_err = ct.ColabSession('s1', cli_err)
        with self.assertRaises(RuntimeError):
            vm_err.wait_pid('123', log_path='/tmp/x.log', label='job', poll_sec=0, max_failures=3, sleep=lambda _s: None)
        self.assertEqual(len(cli_err.calls), 3)

        # 3) Fake clock past deadline raises TimeoutError.
        ticks = iter([0.0, 100.0])
        vm_to = ct.ColabSession('s1', ct.FakeColabCli())
        with self.assertRaises(TimeoutError):
            vm_to.wait_pid(
                '123', log_path='/tmp/x.log', label='job', poll_sec=0, timeout_sec=10.0,
                sleep=lambda _s: None, clock=lambda: next(ticks),
            )

        # 4) Local execution of pid_probe_script on live pid vs non-existent pid.
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / 'probe.log'
            lp.write_text('line1\nline2\n')
            alive_out = _exec_capture(ct.pid_probe_script(str(os.getpid()), str(lp)))
            self.assertTrue(alive_out.strip().startswith('ALIVE '))
            self.assertIn('line2', alive_out)
            done_out = _exec_capture(ct.pid_probe_script('99999999', str(lp)))
            self.assertTrue(done_out.strip().startswith('DONE '))

    def test_provision_reuse_fallback_and_exhaustion(self) -> None:
        # 1) Existing session is reused with zero `new` calls.
        cli_reuse = ct.FakeColabCli(lambda a, **_kw: ct.CliResult(argv=tuple(a), returncode=0, stdout='[s1] active\n', stderr=''))
        vm_reuse = ct.ColabSession('s1', cli_reuse)
        pr = vm_reuse.provision(['L4', 'A100'])
        self.assertEqual(pr, ct.ProvisionResult(gpu=None, reused=True))
        self.assertFalse(any(c.argv[0] == 'new' for c in cli_reuse.calls))

        # 2) L4 refusal followed by A100 success returns gpu='A100'.
        def _fallback(args, **_kw):
            if args[0] == 'status':
                return ct.CliResult(argv=tuple(args), returncode=1, stdout='', stderr='session not found')
            if args[0] == 'new' and 'L4' in args:
                return ct.CliResult(argv=tuple(args), returncode=1, stdout='', stderr='L4 quota exhausted')
            return ct.CliResult(argv=tuple(args), returncode=0, stdout='ok\n', stderr='')

        vm_fb = ct.ColabSession('s1', ct.FakeColabCli(_fallback))
        self.assertEqual(vm_fb.provision(['L4', 'A100']), ct.ProvisionResult(gpu='A100', reused=False))

        # 3) All GPUs refuse -> ColabCommandError.
        def _all_fail(args, **_kw):
            return ct.CliResult(argv=tuple(args), returncode=1, stdout='', stderr='unavailable')

        vm_fail = ct.ColabSession('s1', ct.FakeColabCli(_all_fail))
        with self.assertRaises(ct.ColabCommandError):
            vm_fail.provision(['L4', 'A100'])

        # 4) Timed-out `status` fails closed (raises ColabCommandError) and never issues `new`.
        cli_timeout = ct.FakeColabCli(
            lambda a, **_kw: ct.CliResult(argv=tuple(a), returncode=ct.TIMEOUT_RETURNCODE, stdout='', stderr='timeout', timed_out=True),
        )
        vm_timeout = ct.ColabSession('s1', cli_timeout)
        with self.assertRaises(ct.ColabCommandError):
            vm_timeout.provision(['L4', 'A100'])
        self.assertEqual([c.argv[0] for c in cli_timeout.calls], ['status'])

    def test_offline_wandb_pull_and_sync_dedup_and_no_bin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_a = root / 'offline-run-1'
            run_a.mkdir()
            link_a = root / 'offline-run-1-link'
            link_a.symlink_to(run_a)

            invoked: list[list[str]] = []

            def _fake_runner(argv: list[str]) -> ct.CliResult:
                invoked.append(argv)
                return ct.CliResult(argv=tuple(argv), returncode=0, stdout='Syncing run\nView run https://wandb.ai/x\n', stderr='')

            synced = ct.sync_offline_wandb([run_a, link_a], wandb_bin='/fake/wandb', runner=_fake_runner)
            self.assertEqual(len(synced), 1)
            self.assertEqual(len(invoked), 1)
            self.assertEqual(invoked[0], ['/fake/wandb', 'sync', '--include-synced', '--yes', str(run_a)])

            # Without a binary, sync_offline_wandb is a no-op.
            invoked.clear()
            with mock.patch.object(ct, 'resolve_wandb_bin', return_value=None):
                self.assertEqual(ct.sync_offline_wandb([run_a], runner=_fake_runner), [])
            self.assertEqual(invoked, [])

            # pull_offline_wandb downloads remote .wandb files into local_root/<run_dir>/.
            def _wb_cli(args, **_kw):
                if args[0] == 'exec':
                    return ct.CliResult(argv=tuple(args), returncode=0, stdout='/content/outputs/wandb/offline-run-9/run-9.wandb\n', stderr='')
                if args[0] == 'download':
                    Path(args[4]).write_bytes(b'wandb-binary-data')
                    return ct.CliResult(argv=tuple(args), returncode=0, stdout='', stderr='')
                return ct.CliResult(argv=tuple(args), returncode=0, stdout='', stderr='')

            vm = ct.ColabSession('s1', ct.FakeColabCli(_wb_cli))
            local_wb = root / 'wb_local'
            pulled = ct.pull_offline_wandb(vm, remote_root='/content/outputs/wandb', local_root=local_wb)
            self.assertEqual(pulled, [local_wb / 'offline-run-9'])
            self.assertEqual((local_wb / 'offline-run-9' / 'run-9.wandb').read_bytes(), b'wandb-binary-data')

    def test_bundle_archive_golden_sha_roundtrip_filter_and_atomic_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_a = root / 'a.py'
            src_b = root / 'b.py'
            extra = root / 'data.bin'
            src_a.write_text('print("a")\n')
            src_b.write_text('print("b")\n')
            extra.write_bytes(b'1234')

            entries = [
                (src_b, 'repo/code/scripts/b.py'),
                (src_a, 'repo/code/src/a.py'),
                (extra, 'results/data.bin'),
            ]
            # Golden formula check matching pre-refactor build_ettin_colab_bundle.py.
            expected_hashes = {
                arc: hashlib.sha256(src.read_bytes()).hexdigest()
                for src, arc in sorted(entries, key=lambda pair: pair[1])
                if arc.startswith('repo/code/') and src.is_file()
            }
            expected_sha = hashlib.sha256(
                json.dumps(expected_hashes, sort_keys=True, separators=(',', ':')).encode('utf-8')
            ).hexdigest()
            manifest = ba.bundle_manifest(entries, git_commit='abcdef123456')
            self.assertEqual(list(manifest.keys()), ['git_commit', 'bundle_sha256', 'files'])
            self.assertEqual(manifest['bundle_sha256'], expected_sha)

            out_tgz = root / 'bundle.tar.gz'
            ba.write_bundle(entries, out_tgz, manifest=manifest)
            self.assertEqual(ba.read_bundle_manifest(out_tgz), manifest)

            # tar_filter drops cache dirs, .pyc, and .bak files.
            for dropped in (
                'repo/code/__pycache__/x.py',
                'repo/.git/HEAD',
                'repo/code/a.pyc',
                'repo/code/y.bak.py',
            ):
                self.assertIsNone(ba.tar_filter(tarfile.TarInfo(name=dropped)), msg=dropped)
            self.assertIsNotNone(ba.tar_filter(tarfile.TarInfo(name='repo/code/src/a.py')))

            # Missing input raises before touching disk; existing bundle stays intact and no .tmp remains.
            orig_bytes = out_tgz.read_bytes()
            with self.assertRaises(FileNotFoundError):
                ba.write_bundle([(root / 'missing.py', 'repo/code/missing.py')], out_tgz, manifest=manifest)
            self.assertEqual(out_tgz.read_bytes(), orig_bytes)
            self.assertFalse(out_tgz.with_suffix('.tar.gz.tmp').exists())

            missing_out = root / 'never_created.tar.gz'
            with self.assertRaises(FileNotFoundError):
                ba.write_bundle([(root / 'missing.py', 'repo/code/missing.py')], missing_out)
            self.assertFalse(missing_out.exists())
            self.assertFalse(missing_out.with_suffix('.tar.gz.tmp').exists())

            # Mid-archive write exception deletes `.tar.gz.tmp` and preserves pre-existing bundle.
            with mock.patch.object(tarfile.TarFile, 'add', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    ba.write_bundle(entries, out_tgz, manifest=manifest)
            self.assertEqual(out_tgz.read_bytes(), orig_bytes)
            self.assertFalse(out_tgz.with_suffix('.tar.gz.tmp').exists())


if __name__ == '__main__':
    unittest.main()
