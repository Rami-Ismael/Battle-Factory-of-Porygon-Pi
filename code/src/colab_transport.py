"""Deep Google Colab CLI transport, session control, and offline W&B sync module.

Exposes one narrow subprocess seam (`ColabCli` with production `SubprocessColabCli` and
in-memory `FakeColabCli`) behind `ColabSession`, hiding CLI argv formatting, flock
serialization, `[colab]` banner filtering, fail-closed slot waiting, chunked SHA-256
uploads, atomic `.part` downloads, detached launches, and PID polling.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pydantic import BaseModel, ConfigDict
from pathlib import Path
from typing import Any, Protocol

from bundle_archive import sha256_file

_DEFAULT_LOCK_REL = Path('vgc-data/ettin_17m_runs/colab_cli.lock')
DEFAULT_LOCK_FILE = Path.home() / _DEFAULT_LOCK_REL
CLI_ENV_DEFAULTS: dict[str, str] = {
    'COLAB_CLI_REQUEST_TIMEOUT': '65',
    'COLAB_CLI_ASSIGN_RETRIES': '2',
    'COLAB_CLI_RETRY_BACKOFF': '10',
}
DEFAULT_CHUNK_BYTES = 20 * 1024 * 1024
TIMEOUT_RETURNCODE = 124
_DEFAULT_WANDB_VENV_BIN = '/tmp/vgc-pilot/.venv/bin/wandb'


def log(msg: str) -> None:
    """Emit a timestamped supervisor log line immediately."""
    print(f'[{time.strftime("%m-%d %H:%M:%S")}] {msg}', flush=True)


def _home_from_env(env: Mapping[str, str]) -> Path:
    raw = env.get('HOME', '').strip()
    return Path(raw) if raw else Path.home()


def resolve_colab_bin(env: Mapping[str, str] | None = None) -> str:
    """Resolve the `colab` CLI path: `COLAB_CLI_BIN` -> `PATH` -> `~/.local/bin/colab`."""
    mapping = os.environ if env is None else env
    override = mapping.get('COLAB_CLI_BIN', '').strip()
    if override:
        return override
    found = shutil.which('colab', path=mapping.get('PATH'))
    if found:
        return found
    return str(_home_from_env(mapping) / '.local/bin/colab')


def resolve_lock_file(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the shared Colab CLI flock file: `COLAB_CLI_LOCK` -> shared home default."""
    mapping = os.environ if env is None else env
    override = mapping.get('COLAB_CLI_LOCK', '').strip()
    if override:
        return Path(override)
    return _home_from_env(mapping) / _DEFAULT_LOCK_REL


def resolve_wandb_bin(env: Mapping[str, str] | None = None) -> str | None:
    """Resolve the `wandb` CLI path: `WANDB_CLI_BIN` -> pilot venv -> `PATH` -> `None`."""
    mapping = os.environ if env is None else env
    override = mapping.get('WANDB_CLI_BIN', '').strip()
    if override:
        return override
    if Path(_DEFAULT_WANDB_VENV_BIN).exists():
        return _DEFAULT_WANDB_VENV_BIN
    return shutil.which('wandb', path=mapping.get('PATH'))


class CliResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def last_line(self) -> str:
        for line in reversed(self.stdout.splitlines()):
            stripped = line.strip()
            if stripped:
                return stripped
        return ''


class ColabCommandError(RuntimeError):
    """Raised when a required Colab CLI command fails or times out."""

    def __init__(self, result: CliResult) -> None:
        self.result = result
        super().__init__(
            f'colab {" ".join(result.argv)} failed (rc={result.returncode}):\n'
            f'STDOUT: {result.stdout[-800:]}\nSTDERR: {result.stderr[-800:]}'
        )


class ColabTransferError(RuntimeError):
    """Raised when a Colab file upload or required download fails verification."""

    def __init__(self, message: str, *, remote: str, local: Path) -> None:
        self.remote = remote
        self.local = local
        super().__init__(message)


class ColabCli(Protocol):
    def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout: float = 180,
    ) -> CliResult: ...


@contextlib.contextmanager
def _exclusive_lock(lock_file: Path):
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_file, 'a') as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _decode_stream(raw: str | bytes | None) -> str:
    if raw is None:
        return ''
    if isinstance(raw, bytes):
        return raw.decode('utf-8', errors='replace')
    return raw


class SubprocessColabCli:
    """Production `ColabCli` adapter backed by `subprocess.run` and an exclusive `flock`."""

    def __init__(
        self,
        *,
        bin_path: str | None = None,
        lock_file: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._bin_path = bin_path or resolve_colab_bin()
        self._lock_file = lock_file if lock_file is not None else resolve_lock_file()
        self._extra_env = dict(env) if env is not None else None

    def _build_env(self) -> dict[str, str]:
        merged = dict(os.environ)
        for key, val in CLI_ENV_DEFAULTS.items():
            merged.setdefault(key, val)
        if self._extra_env:
            merged.update(self._extra_env)
        return merged

    def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout: float = 180,
    ) -> CliResult:
        args_tuple = tuple(str(a) for a in argv)
        env = self._build_env()
        with _exclusive_lock(self._lock_file):
            try:
                proc = subprocess.run(
                    [self._bin_path, *args_tuple],
                    input=stdin_text,
                    text=True,
                    capture_output=True,
                    timeout=timeout,
                    env=env,
                )
            except subprocess.TimeoutExpired as exc:
                return CliResult(
                    argv=args_tuple,
                    returncode=TIMEOUT_RETURNCODE,
                    stdout=_decode_stream(exc.stdout),
                    stderr=_decode_stream(exc.stderr),
                    timed_out=True,
                )
        return CliResult(
            argv=args_tuple,
            returncode=int(proc.returncode),
            stdout=proc.stdout or '',
            stderr=proc.stderr or '',
            timed_out=False,
        )


class FakeCall(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    argv: tuple[str, ...]
    stdin_text: str | None
    timeout: float


class FakeColabCli:
    """In-memory `ColabCli` adapter for deterministic tests without live Colab calls."""

    def __init__(self, handler: Callable[..., Any] | None = None) -> None:
        self._handler = handler
        self.calls: list[FakeCall] = []

    def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout: float = 180,
    ) -> CliResult:
        args_tuple = tuple(str(a) for a in argv)
        self.calls.append(FakeCall(argv=args_tuple, stdin_text=stdin_text, timeout=float(timeout)))
        if self._handler is None:
            return CliResult(argv=args_tuple, returncode=0, stdout='', stderr='')
        raw = self._handler(list(args_tuple), stdin_text=stdin_text, timeout=timeout)
        if raw is None:
            return CliResult(argv=args_tuple, returncode=0, stdout='', stderr='')
        if isinstance(raw, CliResult):
            return raw
        return CliResult(
            argv=args_tuple,
            returncode=int(raw.returncode),
            stdout=str(raw.stdout or ''),
            stderr=str(raw.stderr or ''),
            timed_out=bool(getattr(raw, 'timed_out', False)),
        )


def parse_active_sessions(stdout: str) -> list[str]:
    """Extract active Colab session tags from `[tag] ...` lines, ignoring `[colab]` banners."""
    names: list[str] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith('[') and ']' in stripped:
            tag = stripped[1:stripped.index(']')].strip()
            if tag and tag.lower() != 'colab':
                names.append(tag)
    return names


def list_active_sessions(cli: ColabCli) -> list[str] | None:
    """Query `colab sessions`; return `None` on failure so callers fail closed."""
    res = cli.run(['sessions'], timeout=45)
    if not res.ok:
        return None
    return parse_active_sessions(res.stdout)


def wait_for_free_slot(
    cli: ColabCli,
    session: str,
    *,
    max_active: int,
    poll_sec: float = 60,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Poll `colab sessions` until `session` is active or active sessions < `max_active`."""
    while True:
        active = list_active_sessions(cli)
        if active is None:
            log(f'[{session}] Could not query active Colab sessions; retrying in {poll_sec}s...')
            sleep(poll_sec)
            continue
        if session in active or len(active) < max_active:
            log(f'[{session}] Slot available (active={active}, max={max_active}).')
            return active
        log(f'[{session}] Waiting for free Colab GPU slot (active={active}); retrying in {poll_sec}s...')
        sleep(poll_sec)


class ProvisionResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    gpu: str | None
    reused: bool


class LaunchResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    pid: str | None
    already_running: str | None
    stdout: str


def mkdir_script(path: str, *, clean: bool) -> str:
    """Build a remote Python snippet that creates `path`, wiping it first when `clean=True`."""
    clean_stmt = 'shutil.rmtree(d, ignore_errors=True); ' if clean else ''
    return (
        f'import shutil; from pathlib import Path; d = Path({path!r}); '
        f'{clean_stmt}d.mkdir(parents=True, exist_ok=True)'
    )


def reassembly_script(
    *,
    parts_dir: str,
    parts: Sequence[str],
    remote_path: str,
    size: int,
    sha256: str,
) -> str:
    """Build a remote Python snippet that atomically reassembles and SHA-256-verifies chunks."""
    part_list = list(parts)
    return (
        'import hashlib, os, shutil\n'
        'from pathlib import Path\n'
        f'd, dst = Path({parts_dir!r}), Path({remote_path!r})\n'
        'dst.parent.mkdir(parents=True, exist_ok=True)\n'
        "tmp = dst.parent / (dst.name + '.part')\n"
        'h = hashlib.sha256()\n'
        'total = 0\n'
        'try:\n'
        "    with open(tmp, 'wb') as out:\n"
        f'        for p in {part_list!r}:\n'
        '            data = (d / p).read_bytes()\n'
        '            out.write(data)\n'
        '            h.update(data)\n'
        '            total += len(data)\n'
        f'    assert total == {int(size)} and h.hexdigest() == {sha256!r}, (total, h.hexdigest())\n'
        '    os.replace(tmp, dst)\n'
        '    shutil.rmtree(d, ignore_errors=True)\n'
        'except Exception:\n'
        '    tmp.unlink(missing_ok=True)\n'
        '    raise\n'
        "print('UPLOAD_OK', total, flush=True)\n"
    )


def launch_script(
    cmd: Sequence[str],
    *,
    log_path: str,
    cwd: str,
    env: Mapping[str, str],
    guard_pattern: str | None,
    append: bool,
) -> str:
    """Build a remote Python snippet that starts `cmd` detached with an optional process guard."""
    mode = 'a' if append else 'w'
    guard_block = ''
    if guard_pattern:
        guard_block = (
            "ps = subprocess.check_output(['ps', '-eo', 'pid=,args='], text=True)\n"
            f'matches = [ln.strip() for ln in ps.splitlines() if re.search({guard_pattern!r}, ln)]\n'
            'if matches:\n'
            "    print('ALREADY_RUNNING', matches[0], flush=True)\n"
            '    raise SystemExit(0)\n'
        )
    return (
        'import os, re, subprocess\n'
        'from pathlib import Path\n'
        + guard_block
        + f'Path({log_path!r}).parent.mkdir(parents=True, exist_ok=True)\n'
        + f'env = dict(os.environ, **{dict(env)!r})\n'
        + f'with open({log_path!r}, {mode!r}) as lf:\n'
        + f'    proc = subprocess.Popen({list(cmd)!r}, cwd={cwd!r}, env=env, '
        + 'stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, '
        + 'start_new_session=True, close_fds=True)\n'
        + "print('LAUNCHED_PID', proc.pid, flush=True)\n"
    )


def pid_probe_script(pid: str, log_path: str) -> str:
    """Build a remote Python snippet that probes PID liveness and prints the last 2 log lines."""
    return (
        'import os, pathlib\n'
        f'pid = int({int(pid)})\n'
        "proc_root = pathlib.Path('/proc')\n"
        'if proc_root.is_dir():\n'
        "    sp = proc_root / str(pid) / 'status'\n"
        "    alive = sp.exists() and ('State:\\tZ' not in sp.read_text(errors='ignore'))\n"
        'else:\n'
        '    try:\n'
        '        os.kill(pid, 0)\n'
        '        alive = True\n'
        '    except ProcessLookupError:\n'
        '        alive = False\n'
        '    except PermissionError:\n'
        '        alive = True\n'
        f'lp = pathlib.Path({log_path!r})\n'
        "tail = lp.read_text(errors='ignore').splitlines()[-2:] if lp.exists() else []\n"
        "print('ALIVE' if alive else 'DONE', ' | '.join(tail), flush=True)\n"
    )


def parse_launch_output(stdout: str) -> LaunchResult:
    """Parse `LAUNCHED_PID <pid>` or `ALREADY_RUNNING <detail>` from `launch_script` output."""
    cleaned = stdout.strip()
    for line in reversed(cleaned.splitlines()):
        s = line.strip()
        if s.startswith('ALREADY_RUNNING'):
            detail = s[len('ALREADY_RUNNING'):].strip()
            return LaunchResult(pid=None, already_running=detail or s, stdout=cleaned)
        if s.startswith('LAUNCHED_PID'):
            parts = s.split()
            pid = parts[1] if len(parts) >= 2 else None
            return LaunchResult(pid=pid, already_running=None, stdout=cleaned)
    return LaunchResult(pid=None, already_running=None, stdout=cleaned)


class ColabSession:
    """High-level control interface for one named Google Colab session."""

    def __init__(self, name: str, cli: ColabCli) -> None:
        self.name = name
        self.cli = cli

    def exists(self) -> bool:
        res = self.cli.run(['status', '-s', self.name], timeout=45)
        if res.timed_out:
            raise ColabCommandError(res)
        return res.ok and 'not found' not in (res.stdout + res.stderr).lower()

    def _try_new(self, gpu: str, *, timeout: float) -> CliResult:
        log(f'[{self.name}] Provisioning Colab {gpu} session...')
        return self.cli.run(['new', '-s', self.name, '--gpu', gpu], timeout=timeout)

    def provision(
        self,
        gpus: Sequence[str],
        *,
        max_active: int | None = None,
        poll_sec: float = 60,
        new_timeout: float = 240,
        sleep: Callable[[float], None] = time.sleep,
    ) -> ProvisionResult:
        """Reuse an existing session or wait for a slot and try each GPU in order."""
        if self.exists():
            return ProvisionResult(gpu=None, reused=True)
        if not gpus:
            raise ValueError('gpus must contain at least one GPU type')
        if max_active is not None:
            wait_for_free_slot(self.cli, self.name, max_active=max_active, poll_sec=poll_sec, sleep=sleep)
        last_res: CliResult | None = None
        for gpu in gpus:
            res = self._try_new(gpu, timeout=new_timeout)
            if res.ok:
                return ProvisionResult(gpu=gpu, reused=False)
            last_res = res
            log(f'[{self.name}] GPU {gpu} unavailable: {(res.stderr or res.stdout)[-240:]}')
        assert last_res is not None
        raise ColabCommandError(last_res)

    def exec_python(
        self,
        code: str,
        *,
        remote_timeout: int = 30,
        timeout: float | None = None,
        check: bool = True,
    ) -> CliResult:
        local_timeout = float(remote_timeout + 30) if timeout is None else float(timeout)
        res = self.cli.run(
            ['exec', '-s', self.name, '--timeout', str(int(remote_timeout))],
            stdin_text=code,
            timeout=local_timeout,
        )
        if check and not res.ok:
            raise ColabCommandError(res)
        return res

    def _upload_chunks(self, local: Path, tmp_remote: str, chunk_bytes: int) -> list[str]:
        parts: list[str] = []
        with tempfile.TemporaryDirectory(prefix='colab_up_') as td, open(local, 'rb') as src:
            idx = 0
            while buf := src.read(chunk_bytes):
                pname = f'part_{idx:03d}'
                pfile = Path(td) / pname
                pfile.write_bytes(buf)
                res = self.cli.run(['upload', '-s', self.name, str(pfile), f'{tmp_remote}/{pname}'], timeout=180)
                if not res.ok:
                    raise ColabTransferError(
                        f'Chunk upload {pname} failed for {tmp_remote}/{pname} (rc={res.returncode})',
                        remote=f'{tmp_remote}/{pname}',
                        local=local,
                    )
                parts.append(pname)
                idx += 1
        return parts

    def upload(self, local: Path, remote: str, *, chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> None:
        """Upload `local` to `remote`, using SHA-256-verified chunked reassembly above `chunk_bytes`."""
        size = local.stat().st_size
        if size <= chunk_bytes:
            res = self.cli.run(['upload', '-s', self.name, str(local), remote], timeout=300)
            if not res.ok:
                raise ColabTransferError(
                    f'Upload failed (rc={res.returncode}): {(res.stderr or res.stdout)[-400:]}',
                    remote=remote,
                    local=local,
                )
            return
        expected_sha = sha256_file(local)
        tmp_remote = f'/content/tmp_chunks_{local.name}'
        self.exec_python(mkdir_script(tmp_remote, clean=True), remote_timeout=30, timeout=60, check=True)
        parts = self._upload_chunks(local, tmp_remote, chunk_bytes)
        reasm = reassembly_script(
            parts_dir=tmp_remote, parts=parts, remote_path=remote, size=size, sha256=expected_sha,
        )
        res = self.exec_python(reasm, remote_timeout=60, timeout=90, check=False)
        if not res.ok or 'UPLOAD_OK' not in res.stdout:
            raise ColabTransferError(
                f'Chunked upload failed for {remote}: {res.stdout[-400:]}\n{res.stderr[-400:]}',
                remote=remote,
                local=local,
            )

    def download(
        self,
        remote: str,
        local: Path,
        *,
        required: bool = True,
        timeout: float = 300,
        tries: int = 1,
    ) -> bool:
        """Download `remote` atomically through `<local>.part` so an existing file is never truncated."""
        local.parent.mkdir(parents=True, exist_ok=True)
        part = local.parent / (local.name + '.part')
        for _ in range(max(tries, 1)):
            part.unlink(missing_ok=True)
            res = self.cli.run(['download', '-s', self.name, remote, str(part)], timeout=timeout)
            if res.ok and part.exists() and part.stat().st_size > 0:
                os.replace(part, local)
                return True
        part.unlink(missing_ok=True)
        if required:
            raise ColabTransferError(
                f'Downloaded file missing or empty: {local} (from {remote}, rc={res.returncode})',
                remote=remote,
                local=local,
            )
        return False

    def stop(self, *, timeout: float = 60) -> CliResult:
        return self.cli.run(['stop', '-s', self.name], timeout=timeout)

    def launch_detached(
        self,
        cmd: Sequence[str],
        *,
        log_path: str,
        cwd: str,
        env: Mapping[str, str] | None = None,
        guard_pattern: str | None = None,
        append: bool = True,
    ) -> LaunchResult:
        """Launch a detached remote process and return its parsed `LaunchResult`."""
        script = launch_script(
            cmd,
            log_path=log_path,
            cwd=cwd,
            env={} if env is None else env,
            guard_pattern=guard_pattern,
            append=append,
        )
        res = self.exec_python(script, remote_timeout=45, timeout=90, check=True)
        parsed = parse_launch_output(res.stdout)
        if parsed.pid is None and parsed.already_running is None:
            raise RuntimeError(
                f'[{self.name}] remote launch returned neither LAUNCHED_PID nor ALREADY_RUNNING: '
                f'{res.stdout[-400:]!r}'
            )
        return parsed

    def wait_pid(
        self,
        pid: str,
        *,
        log_path: str,
        label: str,
        poll_sec: float = 30.0,
        max_failures: int = 5,
        timeout_sec: float = 7200.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Poll a remote PID until `DONE`, failing after `max_failures` consecutive probe errors or timeout."""
        deadline = clock() + float(timeout_sec)
        failures = 0
        probe = pid_probe_script(pid, log_path)
        while True:
            if clock() >= deadline:
                raise TimeoutError(f'[{label}] remote pid={pid} timed out after {timeout_sec:.0f}s')
            sleep(poll_sec)
            chk = self.exec_python(probe, remote_timeout=30, timeout=60, check=False)
            if not chk.ok:
                failures += 1
                log(f'[{label}] poll error ({failures}/{max_failures}): rc={chk.returncode}')
                if failures >= max_failures:
                    raise RuntimeError(f'[{label}] lost Colab session while waiting for pid={pid}')
                continue
            failures = 0
            line = chk.last_line()
            log(f'[{label}] {line}')
            if line.startswith('DONE'):
                return


def pull_offline_wandb(vm: ColabSession, *, remote_root: str, local_root: Path) -> list[Path]:
    """List and download remote `.wandb` files into `local_root/<run_dir>/`, returning synced run dirs."""
    list_code = (
        'from pathlib import Path\n'
        f"for p in sorted(Path({remote_root!r}).rglob('*.wandb')): print(p)\n"
    )
    res = vm.exec_python(list_code, remote_timeout=30, timeout=60, check=False)
    if not res.ok:
        return []
    synced_dirs: list[Path] = []
    seen: set[Path] = set()
    for line in res.stdout.splitlines():
        remote_path = line.strip()
        if not remote_path.endswith('.wandb'):
            continue
        rp = Path(remote_path)
        local_run_dir = local_root / rp.parent.name
        if vm.download(remote_path, local_run_dir / rp.name, required=False, timeout=120):
            if local_run_dir not in seen:
                seen.add(local_run_dir)
                synced_dirs.append(local_run_dir)
    return synced_dirs


def _default_wandb_runner(argv: list[str]) -> CliResult:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=120, check=False)
    except subprocess.TimeoutExpired as exc:
        return CliResult(
            argv=tuple(argv),
            returncode=TIMEOUT_RETURNCODE,
            stdout=_decode_stream(exc.stdout),
            stderr=_decode_stream(exc.stderr),
            timed_out=True,
        )
    return CliResult(
        argv=tuple(argv),
        returncode=int(proc.returncode),
        stdout=proc.stdout or '',
        stderr=proc.stderr or '',
    )


def _log_wandb_sync_output(run_name: str, res: CliResult) -> None:
    out = (res.stdout + '\n' + res.stderr).strip()
    for line in out.splitlines():
        if 'View run' in line or 'Syncing' in line or 'uploading history' in line:
            log(f'  W&B: {line.strip()}')
    if not res.ok and 'incomplete record' not in out:
        log(f'  W&B sync warning ({run_name}, rc={res.returncode}): {out[-400:]}')


def sync_offline_wandb(
    run_dirs: Iterable[Path],
    *,
    wandb_bin: str | None = None,
    runner: Callable[[list[str]], CliResult] | None = None,
) -> list[Path]:
    """Run `wandb sync --include-synced --yes` on unique resolved local offline run directories."""
    exe = wandb_bin if wandb_bin is not None else resolve_wandb_bin()
    if not exe or (runner is None and not Path(exe).exists() and shutil.which(exe) is None):
        return []
    run_fn = _default_wandb_runner if runner is None else runner
    seen: set[Path] = set()
    synced: list[Path] = []
    for run_dir in run_dirs:
        resolved = run_dir.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        res = run_fn([exe, 'sync', '--include-synced', '--yes', str(run_dir)])
        _log_wandb_sync_output(run_dir.name, res)
        if res.ok:
            synced.append(run_dir)
    return synced
