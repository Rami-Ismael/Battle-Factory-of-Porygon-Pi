"""Run a queue of GPU scripts one after another on one Google Colab session.

The queue file lists the files to upload and the jobs:
    {"files": ["/path/a.py"], "pip": ["vllm==0.35.0"], "jobs": [{"name": "olmo2_7b", "min_vram_gb": 30, "cmd": "python a.py --out out/olmo2_7b.npz"}]}

Each job writes out/<name>.npz and must continue from that file when it exists. The file is copied to the
laptop every few minutes, so a lost Colab machine costs minutes: the copy goes back up and the job continues.
A finished job leaves <name>.done in the output folder. Rerun the same command to continue a stopped queue.

    uv run --no-project --python 3.13 --with numpy --with pydantic python code/scripts/run_on_colab.py --queue queue.json --out scores
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import sys
import time
from collections.abc import Generator
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from colab_transport import ColabCommandError, ColabSession, SubprocessColabCli, log, wait_for_free_slot

WORK = "/content/work"
LOG_TAIL_BYTES = 8192
DEFAULT_LOCK_DIR = Path.home() / ".cache" / "run_on_colab"
ANY_JOB_PATTERN = r"^\s*(\d+)\s+bash\s+-c\s+(?::\s+run_on_colab:[^;]+;|rm\s+-f\s+\S+\.exit)"
PERMANENT_ERROR_MARKERS = (
    "backend rejected accelerator",
    "not have quota or entitlement",
    "invalid value for '--gpu'",
    "no such option",
    "oauth",
    "credentials",
    "re-authenticate",
    "authentication failed",
    "invalid_grant",
)


def job_pattern(name: str) -> str:
    """Regex matching this job's detached bash wrapper (both current and legacy formats)."""
    esc = re.escape(name)
    return rf"^\s*(\d+)\s+bash\s+-c\s+(?::\s+run_on_colab:{esc};|rm\s+-f\s+{esc}\.exit)"


def is_permanent_error(err: Exception | str) -> bool:
    """Return True for config, entitlement, or auth errors that retrying cannot fix."""
    text = str(err).lower()
    return any(m in text for m in PERMANENT_ERROR_MARKERS)


def exec_checked(vm: ColabSession, code: str, sentinel: str, *, remote_timeout: int = 30, timeout: float | None = None) -> str:
    """Run remote Python and require a stdout line starting with `sentinel`.

    `colab exec` prints remote tracebacks to stderr while exiting 0, so checking an explicit
    stdout sentinel catches remote Python exceptions that `returncode` misses.
    """
    res = vm.exec_python(code, remote_timeout=remote_timeout, timeout=timeout)
    for line in res.stdout.splitlines():
        if line.startswith(sentinel):
            return line
    detail = (res.stderr or res.stdout)[-300:]
    raise RuntimeError(f"remote check missing {sentinel!r}: {detail}")


def session_exists(vm: ColabSession) -> bool:
    """Fail-closed check for whether `vm.name` exists; raises on non-'not found' errors."""
    res = vm.cli.run(["status", "-s", vm.name], timeout=45)
    combined = (res.stdout + "\n" + res.stderr).lower()
    if res.timed_out:
        raise ColabCommandError(res)
    if res.ok and "not found" not in combined and "no active session" not in combined:
        return True
    if "not found" in combined or "no active session" in combined:
        return False
    raise ColabCommandError(res)


def stop_session(vm: ColabSession, *, tries: int = 3, timeout: float = 120, sleep_sec: float = 5) -> bool:
    """Stop `vm.name` and verify disappearance, retrying boundedly. Returns True when confirmed gone."""
    for attempt in range(tries):
        res = vm.stop(timeout=timeout)
        combined = (res.stdout + "\n" + res.stderr).lower()
        if "not found" in combined or "no active session" in combined:
            return True
        try:
            if not session_exists(vm):
                return True
        except Exception as e:
            log(f"[{vm.name}] stop verification error (attempt {attempt + 1}/{tries}): {str(e)[-160:]}")
        if attempt + 1 < tries:
            time.sleep(sleep_sec)
    return False


def machine(vm: ColabSession) -> tuple[str, float]:
    """The session's GPU name and memory in GB."""
    code = (
        "import subprocess\n"
        "out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], text=True)\n"
        "print('GPU|' + out.splitlines()[0], flush=True)"
    )
    line = exec_checked(vm, code, "GPU|", remote_timeout=60)
    name, mb = line.split("|", 1)[1].rsplit(",", 1)
    return name.strip(), float(mb) / 1024


def _reuse_existing_machine(vm: ColabSession, need_gb: float) -> bool:
    """Return True if an existing session already has enough GPU memory, else stop it."""
    try:
        if not session_exists(vm):
            return False
        name, gb = machine(vm)
    except Exception as e:
        if is_permanent_error(e):
            raise
        log(f"existing session check failed: {str(e)[-200:]}")
        stop_session(vm, tries=2)
        return False
    if gb >= need_gb:
        return True
    log(f"{name} has {gb:.0f} GB, the next job needs {need_gb:.0f} GB")
    if not stop_session(vm):
        log(f"failed to stop undersized session {vm.name}")
    return False


def _cleanup_broken_session(vm: ColabSession) -> None:
    try:
        if session_exists(vm):
            stop_session(vm, tries=2)
    except Exception:
        pass


def _try_provision_gpu(vm: ColabSession, gpu: str, need_gb: float, max_active: int) -> bool:
    """Try one GPU tier; return True if Colab gave a card with at least `need_gb`."""
    try:
        wait_for_free_slot(vm.cli, vm.name, max_active=max_active, sleep=time.sleep)
        if session_exists(vm):
            log(f"[{vm.name}] reusing session that appeared before provisioning")
        elif gpu == "A100-80GB":  # Colab gives the 80 GB card with the high-RAM machine, which provision() has no option for
            res = vm.cli.run(["new", "-s", vm.name, "--gpu", "A100", "--high-mem"], timeout=300)
            if not res.ok:
                raise ColabCommandError(res)
        else:
            vm.provision([gpu], max_active=None, new_timeout=300)
        name, gb = machine(vm)
        log(f"Colab gave {name}, {gb:.0f} GB")
        if gb >= need_gb:
            return True
        if not stop_session(vm):
            log(f"[{vm.name}] warning: could not stop undersized {name}")
    except Exception as e:
        if is_permanent_error(e):
            raise
        log(f"{gpu}: {str(e)[-200:]}")
        _cleanup_broken_session(vm)
    return False


def default_lock_path(session: str, *, lock_dir: Path = DEFAULT_LOCK_DIR) -> Path:
    """Return a sanitized lock file path strictly inside `lock_dir` for `session`."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", session).strip("._") or "session"
    if safe != session:
        safe = f"{safe}-{hashlib.sha256(session.encode('utf-8')).hexdigest()[:8]}"
    return lock_dir / f"{safe}.lock"


@contextlib.contextmanager
def acquire_session_lock(lock_path: Path | None) -> Generator[None, None, None]:
    """Hold a non-blocking exclusive local lock so two queues cannot race on one Colab session."""
    if lock_path is None:
        yield
        return
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another run_on_colab process already holds {lock_path}; wait for it to finish before starting another."
            ) from exc
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def get_machine(
    vm: ColabSession,
    gpus: list[str],
    need_gb: float,
    wait: float,
    max_wait: float = 3600,
    max_active: int = 1,
) -> None:
    """Keep the session if its GPU is large enough, else probe one GPU tier per exponential-backoff step."""
    if not gpus:
        raise ValueError("gpus must be non-empty")
    delay, cap = wait, max(wait, max_wait)
    attempt = 0
    while True:
        if _reuse_existing_machine(vm, need_gb):
            return
        gpu = gpus[attempt % len(gpus)]
        attempt += 1
        if _try_provision_gpu(vm, gpu, need_gb, max_active):
            return
        next_gpu = gpus[attempt % len(gpus)]
        log(
            f"no GPU with {need_gb:.0f} GB from {gpu} now, trying {next_gpu} in {delay / 60:g} min "
            f"(backoff cap {cap / 60:g} min)"
        )
        time.sleep(delay)
        delay = min(delay * 2, cap)


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_pip_requirement(req: str) -> tuple[str, str | None]:
    """Extract `(package_name, exact_version_or_None)` from a simple pip spec."""
    base = req.split(";", 1)[0].strip()
    if "==" in base:
        pkg, ver = base.split("==", 1)
        return pkg.split("[", 1)[0].strip(), ver.strip()
    pkg = re.split(r"[<>=!~ ]", base, maxsplit=1)[0]
    return pkg.split("[", 1)[0].strip(), None


def set_up(vm: ColabSession, queue: dict) -> None:
    """Sync uploaded files and install packages, verifying every step via explicit sentinels."""
    local_files = {Path(f).name: (Path(f).expanduser(), sha256_path(Path(f).expanduser())) for f in queue["files"]}
    want_pip = list(queue["pip"])

    probe_code = (
        "import json\n"
        "from pathlib import Path\n"
        f"p = Path('{WORK}/.ready')\n"
        "data = {}\n"
        "if p.exists():\n"
        "    try:\n"
        "        parsed = json.loads(p.read_text())\n"
        "        if isinstance(parsed, dict): data = parsed\n"
        "    except Exception:\n"
        "        data = {}\n"
        f"existing = sorted(f.name for f in Path('{WORK}').iterdir() if f.is_file()) if Path('{WORK}').exists() else []\n"
        "print('READY_STATE|' + json.dumps({'manifest': data, 'files': existing}), flush=True)"
    )
    state = json.loads(exec_checked(vm, probe_code, "READY_STATE|").split("|", 1)[1])
    manifest = state["manifest"]
    remote_files = set(state["files"])
    have_hashes = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    have_pip = manifest.get("pip")

    exec_checked(
        vm,
        f"from pathlib import Path; Path('{WORK}/out').mkdir(parents=True, exist_ok=True); print('MKDIR_OK', flush=True)",
        "MKDIR_OK",
    )

    for fname, (path, digest) in local_files.items():
        if fname not in remote_files or have_hashes.get(fname) != digest:
            vm.upload(path, f"{WORK}/{fname}")

    if have_pip != want_pip:
        pip_cmd = " ".join(["python3", "-m", "pip", "install", "-q", *(shlex.quote(p) for p in want_pip)])
        pip_shell = f"rm -f pip.exit pip.exit.tmp; {pip_cmd}; rc=$?; printf '%s\\n' \"$rc\" > pip.exit.tmp && mv pip.exit.tmp pip.exit"
        pid = vm.launch_detached(["bash", "-c", pip_shell], log_path=f"{WORK}/pip.log", cwd=WORK).pid
        vm.wait_pid(str(pid), log_path=f"{WORK}/pip.log", label="install", poll_sec=20, timeout_sec=1800, sleep=time.sleep)
        pip_exit = exec_checked(
            vm,
            f"from pathlib import Path; p = Path('{WORK}/pip.exit'); print('PIP_EXIT|' + (p.read_text().strip() if p.exists() else 'MISSING'), flush=True)",
            "PIP_EXIT|",
        ).split("|", 1)[1]
        if pip_exit != "0":
            raise RuntimeError(f"pip install failed with exit code {pip_exit}")

    checks = [parse_pip_requirement(p) for p in want_pip]
    new_manifest = {"pip": want_pip, "files": {k: d for k, (_, d) in local_files.items()}}
    verify_code = (
        "import json\n"
        "from importlib.metadata import version\n"
        "from pathlib import Path\n"
        f"for pkg, want in {checks!r}:\n"
        "    got = version(pkg)\n"
        "    if want is not None:\n"
        "        assert got == want, (pkg, got, want)\n"
        f"tmp = Path('{WORK}/.ready.tmp')\n"
        f"tmp.write_text(json.dumps({new_manifest!r}))\n"
        f"tmp.replace(Path('{WORK}/.ready'))\n"
        "print('SETUP_OK', flush=True)"
    )
    exec_checked(vm, verify_code, "SETUP_OK", remote_timeout=60)


def npz_value_count(path: Path) -> int:
    """Total array values in a readable `.npz`, or `-1` if missing/corrupt."""
    if not path.exists():
        return -1
    try:
        with np.load(path) as z:
            return int(sum(z[k].size for k in z.files))
    except Exception:
        return -1


def fetch(vm: ColabSession, name: str, out: Path) -> bool:
    """Copy a result file down, and keep it only if every array in it reads."""
    new = out / f"{name}.new"
    if not vm.download(f"{WORK}/out/{name}.npz", new, required=False, tries=3):
        return False
    n = npz_value_count(new)
    if n < 0:
        log(f"{name}: copy not readable, kept the previous one")
        new.unlink(missing_ok=True)
        return False
    new.replace(out / f"{name}.npz")
    log(f"{name}: saved {n} values on the laptop")
    return True


def fetch_with_retries(vm: ColabSession, name: str, out: Path, *, tries: int = 5, delay: float = 10) -> bool:
    """Retry fetching a completed result without re-running the remote job."""
    for attempt in range(tries):
        if fetch(vm, name, out):
            return True
        if attempt + 1 < tries:
            log(f"{name}: final download attempt {attempt + 1}/{tries} failed, retrying in {delay:.0f}s")
            time.sleep(delay)
    return False


def probe_remote(vm: ColabSession, name: str) -> dict:
    """Inspect remote job processes, exit marker, and readable `.npz` size before uploading or launching."""
    code = (
        "import json, re, subprocess\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "ps = subprocess.check_output(['ps', '-eo', 'pid=,args='], text=True)\n"
        f"same_pat = re.compile({job_pattern(name)!r})\n"
        f"any_pat = re.compile({ANY_JOB_PATTERN!r})\n"
        "same_pids, other_pids = [], []\n"
        "for ln in ps.splitlines():\n"
        "    m = same_pat.search(ln)\n"
        "    if m:\n"
        "        same_pids.append(int(m.group(1)))\n"
        "    else:\n"
        "        m2 = any_pat.search(ln)\n"
        "        if m2:\n"
        "            other_pids.append(int(m2.group(1)))\n"
        f"d = Path('{WORK}')\n"
        f"ef = d / {f'{name}.exit'!r}\n"
        "exit_code = ef.read_text().strip() if ef.exists() else ''\n"
        f"nf = d / 'out' / {f'{name}.npz'!r}\n"
        "remote_n = -1\n"
        "if nf.exists():\n"
        "    try:\n"
        "        with np.load(nf) as z:\n"
        "            remote_n = int(sum(z[k].size for k in z.files))\n"
        "    except Exception:\n"
        "        remote_n = -1\n"
        "print('PROBE|' + json.dumps({'same_pids': same_pids, 'other_pids': other_pids, 'exit_code': exit_code, 'remote_n': remote_n}), flush=True)"
    )
    return json.loads(exec_checked(vm, code, "PROBE|", remote_timeout=30, timeout=90).split("|", 1)[1])


def stop_remote_pids(vm: ColabSession, pids: list[int]) -> None:
    """Terminate surviving wrapper process groups from an earlier job before launching a new GPU workload."""
    code = (
        "import os, signal, time\n"
        f"pids = {list(pids)!r}\n"
        "for sig in (signal.SIGTERM, signal.SIGKILL):\n"
        "    alive = []\n"
        "    for pid in pids:\n"
        "        try:\n"
        "            os.killpg(pid, sig)\n"
        "            alive.append(pid)\n"
        "        except ProcessLookupError:\n"
        "            pass\n"
        "        except PermissionError:\n"
        "            try: os.kill(pid, sig); alive.append(pid)\n"
        "            except ProcessLookupError: pass\n"
        "    if not alive:\n"
        "        break\n"
        "    time.sleep(3)\n"
        "print('STOP_OTHER_OK', flush=True)"
    )
    exec_checked(vm, code, "STOP_OTHER_OK", remote_timeout=30, timeout=90)


def poll(vm: ColabSession, name: str, pid: int | None) -> str:
    """Return `STATE|<exit_code|RUNNING|DEAD>|<last_log_line>` reading only the log tail."""
    code = (
        "import os\n"
        "from pathlib import Path\n"
        f"d = Path('{WORK}')\n"
        f"ef = d / {f'{name}.exit'!r}\n"
        f"lf = d / {f'{name}.log'!r}\n"
        "tail = ''\n"
        "if lf.exists():\n"
        "    with lf.open('rb') as fh:\n"
        "        fh.seek(0, os.SEEK_END)\n"
        f"        fh.seek(max(0, fh.tell() - {LOG_TAIL_BYTES}))\n"
        "        lines = fh.read().decode('utf-8', errors='ignore').splitlines()\n"
        "        tail = lines[-1][-300:] if lines else ''\n"
        "code = ef.read_text().strip() if ef.exists() else ''\n"
        "if not code:\n"
        f"    pid = {pid!r}\n"
        "    if pid is None:\n"
        "        code = 'RUNNING'\n"
        "    else:\n"
        "        sp = Path('/proc') / str(pid) / 'status'\n"
        "        if Path('/proc').is_dir():\n"
        "            alive = sp.exists() and ('State:\\tZ' not in sp.read_text(errors='ignore'))\n"
        "        else:\n"
        "            try: os.kill(pid, 0); alive = True\n"
        "            except ProcessLookupError: alive = False\n"
        "            except PermissionError: alive = True\n"
        "        code = 'RUNNING' if alive else 'DEAD'\n"
        "print('STATE|' + code + '|' + tail, flush=True)"
    )
    return exec_checked(vm, code, "STATE|", remote_timeout=30, timeout=90)


def _launch_job(
    vm: ColabSession,
    job: dict,
    queue: dict,
    local_path: Path,
    local_n: int,
    remote_n: int,
    other_pids: list[int],
) -> int | None:
    """Stop any leftover job, sync setup/checkpoint, clear old exit markers, and launch `job`."""
    name = job["name"]
    if other_pids:
        log(f"{name}: stopping surviving prior job wrapper pids {other_pids}")
        stop_remote_pids(vm, other_pids)
    set_up(vm, queue)
    if local_n > remote_n:
        log(f"{name}: restoring laptop checkpoint ({local_n} > remote {remote_n} values)")
        vm.upload(local_path, f"{WORK}/out/{name}.npz")
    elif remote_n >= 0:
        log(f"{name}: keeping newer remote checkpoint ({remote_n} >= laptop {local_n} values)")

    exec_checked(
        vm,
        f"from pathlib import Path\nfor s in ({f'{name}.exit'!r}, {f'{name}.exit.tmp'!r}): Path('{WORK}', s).unlink(missing_ok=True)\nprint('CLEAR_EXIT_OK', flush=True)",
        "CLEAR_EXIT_OK",
    )
    q_exit = shlex.quote(f"{name}.exit")
    q_exit_tmp = shlex.quote(f"{name}.exit.tmp")
    shell = (
        f": run_on_colab:{name}; {job['cmd']}; rc=$?; "
        f'if [ "$rc" -eq 0 ]; then rm -rf /content/hf; fi; '
        f"printf '%s\\n' \"$rc\" > {q_exit_tmp} && mv {q_exit_tmp} {q_exit}"
    )
    got = vm.launch_detached(
        ["bash", "-c", shell],
        log_path=f"{WORK}/{name}.log",
        cwd=WORK,
        env={"HF_HOME": "/content/hf", "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1"},
        guard_pattern=job_pattern(name),
    )
    if got.already_running:
        m = re.match(r"^\s*(\d+)", got.already_running)
        log(f"{name}: already running")
        return int(m.group(1)) if m else None
    pid = int(got.pid) if got.pid else None
    log(f"{name}: started (pid {pid})")
    return pid


def _wait_job(vm: ColabSession, name: str, pid: int | None, a: argparse.Namespace) -> bool:
    """Poll a running job until exit or wrapper death, syncing checkpoints along the way."""
    failures = polls = 0
    while True:
        time.sleep(a.poll)
        try:
            state = poll(vm, name, pid)
            failures = 0
        except Exception as e:
            failures += 1
            log(f"{name}: no answer {failures} of 5: {str(e)[-160:]}")
            if failures == 5:
                raise
            continue
        _, code, tail = state.split("|", 2)
        polls += 1
        log(f"{name}: {tail}")
        if code == "RUNNING":
            if polls % a.copy_every == 0:
                fetch(vm, name, a.out)
            continue
        if code == "DEAD":
            log(f"{name}: wrapper pid {pid} exited without writing {name}.exit")
            fetch(vm, name, a.out)
            vm.download(f"{WORK}/{name}.log", a.out / f"{name}.log", required=False)
            return False
        saved = fetch_with_retries(vm, name, a.out) if code == "0" else fetch(vm, name, a.out)
        vm.download(f"{WORK}/{name}.log", a.out / f"{name}.log", required=False)
        return code == "0" and saved


def run_job(vm: ColabSession, job: dict, queue: dict, a: argparse.Namespace) -> bool:
    """Run one job to its end on a machine that fits it. True when it exits with 0 and result is saved."""
    name = job["name"]
    get_machine(vm, a.gpus, job["min_vram_gb"], a.wait, a.max_wait, a.max_active)

    state0 = probe_remote(vm, name)
    local_path = a.out / f"{name}.npz"
    local_n = npz_value_count(local_path)
    remote_n = int(state0["remote_n"])
    same_pids = state0["same_pids"]

    if same_pids:
        pid: int | None = int(same_pids[0])
        log(f"{name}: already running (pid {pid}), keeping remote checkpoint ({remote_n} values)")
        return _wait_job(vm, name, pid, a)
    if state0["exit_code"] == "0" and remote_n >= max(local_n, 0):
        log(f"{name}: already finished remotely ({remote_n} values), downloading result")
        saved = fetch_with_retries(vm, name, a.out)
        vm.download(f"{WORK}/{name}.log", a.out / f"{name}.log", required=False)
        return saved
    pid = _launch_job(vm, job, queue, local_path, local_n, remote_n, state0["other_pids"])
    return _wait_job(vm, name, pid, a)


def validate_args(a: argparse.Namespace) -> None:
    for flag, val in (("--wait", a.wait), ("--max-wait", a.max_wait), ("--poll", a.poll)):
        if not math.isfinite(val) or val <= 0:
            raise SystemExit(f"{flag} must be a finite positive number, got {val!r}")
    if a.max_wait < a.wait:
        raise SystemExit(f"--max-wait ({a.max_wait}) must be >= --wait ({a.wait})")
    for flag, val in (("--tries", a.tries), ("--copy-every", a.copy_every), ("--max-active", a.max_active)):
        if val < 1:
            raise SystemExit(f"{flag} must be >= 1, got {val!r}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--session", default="run_on_colab")
    p.add_argument("--gpus", nargs="+", default=["A100", "A100-80GB", "H100"], help="GPU types to probe one at a time in rotation; A100-80GB asks for the high-RAM machine")
    p.add_argument("--tries", type=int, default=4, help="attempts per job")
    p.add_argument("--poll", type=float, default=60, help="seconds between two checks")
    p.add_argument("--copy-every", type=int, default=5, help="checks between two copies to the laptop")
    p.add_argument("--wait", type=float, default=600, help="initial seconds before asking again for a GPU (doubles each retry)")
    p.add_argument("--max-wait", type=float, default=3600, help="maximum seconds between GPU retries")
    p.add_argument("--max-active", type=int, default=1, help="max concurrent Colab sessions to assume before requesting another")
    p.add_argument("--lock-file", type=Path, default=None, help="local lock file path (defaults to ~/.cache/run_on_colab/<session>.lock)")
    p.add_argument("--no-lock", action="store_true", help="disable the local single-session lock file")
    return p


def main() -> int:
    a = build_parser().parse_args()
    validate_args(a)
    queue = json.loads(a.queue.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    lock_path = None if a.no_lock else (a.lock_file or default_lock_path(a.session))
    vm = ColabSession(a.session, SubprocessColabCli())
    failed: list[str] = []
    stop_ok = True
    with acquire_session_lock(lock_path):
        try:
            for job in queue["jobs"]:
                done = a.out / f"{job['name']}.done"
                for attempt in range(a.tries):
                    if done.exists():
                        break
                    try:
                        if run_job(vm, job, queue, a):
                            done.touch()
                            log(f"{job['name']}: JOB_DONE")
                        else:
                            log(f"{job['name']}: attempt {attempt + 1} failed, log in {a.out}")
                    except Exception as e:
                        if is_permanent_error(e):
                            log(f"{job['name']}: permanent error, stopping retries: {str(e)[-300:]}")
                            break
                        log(f"{job['name']}: attempt {attempt + 1} lost: {str(e)[-300:]}")
                        time.sleep(60)
                if not done.exists():
                    failed.append(job["name"])
        finally:
            stop_ok = stop_session(vm)
            log(f"stopping Colab: {'OK' if stop_ok else 'FAILED'}")
    log(f"QUEUE_DONE failed={failed} stop_ok={stop_ok}")
    return int(bool(failed) or not stop_ok)


if __name__ == "__main__":
    raise SystemExit(main())
