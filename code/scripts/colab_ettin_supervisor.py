"""Reusable self-healing Google Colab GPU supervisor for Ettin MDLM training & Stage 2 eval.

Replaces ad-hoc external scripts under `~/vgc-data/` and enforces both the `AGENTS.md`
Google Colab GPU memory utilization contract and the mandatory eye-read confirmation gate:
  - Exports `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on every CUDA subprocess.
  - Runs `ettin_mdlm_preflight.py --mode cuda-preflight --target-vram-frac 0.85` and validates
    cached receipts against `(gpu_name, scale, global_batch, legality_teams, target_vram_frac)`.
  - Enforces the `AGENTS.md` eye-read gate: prints the 3 CUDA smoke decodes and stops the VM
    until launched with `--confirm-eye-read <12-char-preview-sha>`.
  - Passes preflight-tuned batches + `--vram-receipt` when the live GPU matches, or live
    `--auto-batch --target-vram-frac 0.85` if reconnected to a different GPU.
  - Uses a 3-state heartbeat (`running` / `stopped` / `unknown`) plus remote `ALREADY_RUNNING`
    guard, syncs every completed epoch's JSON, logs, best `.pt`, periodic `_resume.pt`,
    matched-epoch `.pt`, and offline `.wandb` files locally, uploads `_resume.pt` on VM recycle,
    waits for the trainer to exit before Stage 2, verifies every terminal artifact locally before
    stopping the VM, and never loops on a failed preflight.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from ettin_mdlm_launch import EttinLaunch, TrainConfig

COLAB_BIN = os.environ.get('COLAB_CLI_BIN', '/Users/ramiismael/.local/bin/colab')
WANDB_BIN = os.environ.get('WANDB_CLI_BIN', '/tmp/vgc-pilot/.venv/bin/wandb')
TERMINAL_REASONS = frozenset({'early_stopping', 'epoch_cap'})
FATAL_STOP_REASONS = frozenset({'non_finite_loss', 'worse_than_control', 'scheduled_stop'})
FATAL_TRAINER_MARKERS: tuple[str, ...] = (
    'provenance mismatch',
    'ordering bias',
    'unrecognized arguments',
    'validation ordering mismatch',
    'missing config metadata',
    'filenotfounderror',
)


class FatalSupervisorError(RuntimeError):
    """Non-retryable supervisor halt (failed preflight or pending manual eye-read gate)."""


def log(msg: str) -> None:
    print(f'[{time.strftime("%m-%d %H:%M:%S")}] {msg}', flush=True)


@contextlib.contextmanager
def colab_lock(lock_file: Path):
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_file, 'w') as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def run_colab(
    args: Sequence[str],
    *,
    lock_file: Path,
    stdin_text: str | None = None,
    timeout: int = 180,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.setdefault('COLAB_CLI_REQUEST_TIMEOUT', '65')
    env.setdefault('COLAB_CLI_ASSIGN_RETRIES', '2')
    env.setdefault('COLAB_CLI_RETRY_BACKOFF', '10')
    with colab_lock(lock_file):
        proc = subprocess.run(
            [COLAB_BIN, *args],
            input=stdin_text,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=env,
        )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f'colab {" ".join(args)} failed (rc={proc.returncode}):\n'
            f'STDOUT: {proc.stdout[-800:]}\nSTDERR: {proc.stderr[-800:]}'
        )
    return proc


def read_bundle_manifest(bundle_local: Path) -> dict[str, Any] | None:
    """Read `repo/bundle_manifest.json` from a local `.tar.gz` bundle, or return `None` if absent."""
    if not bundle_local.exists():
        return None
    try:
        with tarfile.open(bundle_local, 'r:gz') as tf:
            fh = tf.extractfile('repo/bundle_manifest.json')
            if fh is None:
                return None
            raw = json.loads(fh.read().decode('utf-8'))
            return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def parse_active_sessions(stdout: str) -> list[str]:
    names: list[str] = []
    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith('[') and ']' in s:
            tag = s[1:s.index(']')].strip()
            if tag and tag.lower() != 'colab':
                names.append(tag)
    return names


def wait_for_free_slot(session: str, *, max_active: int, lock_file: Path, poll_sec: int = 60) -> None:
    while True:
        res = run_colab(['sessions'], lock_file=lock_file, timeout=45, check=False)
        active = parse_active_sessions(res.stdout) if res.returncode == 0 else []
        if session in active or len(active) < max_active:
            log(f'[{session}] Slot available (active={active}, max={max_active}).')
            return
        log(f'[{session}] Waiting for free Colab GPU slot (active={active}); retrying in {poll_sec}s...')
        time.sleep(poll_sec)


def upload_file_chunked(
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    lock_file: Path,
    chunk_mb: int = 20,
) -> None:
    size = local_path.stat().st_size
    if size <= chunk_mb * 1024 * 1024:
        run_colab(['upload', '-s', session, str(local_path), remote_path], lock_file=lock_file, timeout=300)
        return
    h = hashlib.sha256()
    with open(local_path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    expected_sha = h.hexdigest()
    tmp_dir = f'/content/tmp_chunks_{local_path.name}'
    run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        lock_file=lock_file,
        stdin_text=(
            f"import shutil; from pathlib import Path; d=Path({tmp_dir!r}); "
            "shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True, exist_ok=True)"
        ),
        timeout=60,
    )
    parts: list[str] = []
    chunk_bytes = chunk_mb * 1024 * 1024
    with tempfile.TemporaryDirectory(prefix='colab_up_') as td, open(local_path, 'rb') as src:
        idx = 0
        while buf := src.read(chunk_bytes):
            pname = f'part_{idx:03d}'
            pfile = Path(td) / pname
            pfile.write_bytes(buf)
            run_colab(['upload', '-s', session, str(pfile), f'{tmp_dir}/{pname}'], lock_file=lock_file, timeout=180)
            parts.append(pname)
            idx += 1
    reassemble = f"""
import hashlib, os, shutil
from pathlib import Path
d, dst = Path({tmp_dir!r}), Path({remote_path!r})
dst.parent.mkdir(parents=True, exist_ok=True)
tmp = dst.with_suffix(dst.suffix + '.part')
h = hashlib.sha256(); total = 0
with open(tmp, 'wb') as out:
    for p in {parts!r}:
        data = (d / p).read_bytes(); out.write(data); h.update(data); total += len(data)
assert total == {size} and h.hexdigest() == {expected_sha!r}, (total, h.hexdigest())
os.replace(tmp, dst); shutil.rmtree(d, ignore_errors=True)
print('UPLOAD_OK', total, flush=True)
"""
    res = run_colab(['exec', '-s', session, '--timeout', '60'], lock_file=lock_file, stdin_text=reassemble, timeout=90)
    if 'UPLOAD_OK' not in res.stdout:
        raise RuntimeError(f'Chunked upload failed: {res.stdout}\n{res.stderr}')


def format_heartbeat_vram(nvidia_smi_csv: str) -> str:
    parts = [p.strip() for p in nvidia_smi_csv.split(',')]
    if len(parts) != 3:
        return nvidia_smi_csv
    try:
        used = float(parts[1].split()[0])
        total = float(parts[2].split()[0])
        pct = 100.0 * used / max(total, 1.0)
        return f'{parts[0]}, {used:.0f} / {total:.0f} MiB ({pct:.1f}% VRAM)'
    except (ValueError, IndexError):
        return nvidia_smi_csv


def heartbeat(session: str, arm: str, *, lock_file: Path) -> tuple[str, str]:
    """Return `(state, line)` where `state` is `'running'`, `'stopped'`, or `'unknown'`."""
    code = (
        "import subprocess\n"
        "gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader']).decode().strip()\n"
        f"ps = subprocess.check_output(['bash', '-c', 'ps aux | grep ettin_mdlm_train | grep {arm} | grep -v grep || true']).decode().strip()\n"
        "print('ALIVE', 'RUNNING' if ps else 'STOPPED', '| GPU:', gpu, flush=True)\n"
    )
    res = run_colab(['exec', '-s', session, '--timeout', '30'], lock_file=lock_file, stdin_text=code, timeout=60, check=False)
    if res.returncode != 0:
        return 'unknown', f'heartbeat error rc={res.returncode}'
    line = (res.stdout.strip().splitlines() or [''])[-1]
    if not line.startswith('ALIVE '):
        return 'unknown', f'ambiguous heartbeat: {line!r}'
    if '| GPU:' in line:
        prefix, gpu_csv = line.split('| GPU:', 1)
        line = f'{prefix}| GPU: {format_heartbeat_vram(gpu_csv.strip())}'
    if 'ALIVE RUNNING' in line:
        return 'running', line
    if 'ALIVE STOPPED' in line:
        return 'stopped', line
    return 'unknown', line


def _local_last_epoch(local_arm_dir: Path, arm: str) -> int:
    jp = local_arm_dir / f'{arm}.json'
    if not jp.exists():
        return -1
    try:
        curves = json.loads(jp.read_text()).get('curves') or []
        return int(curves[-1].get('epoch', -1)) if curves else -1
    except Exception:
        return -1


def _upload_arm_resume_files(
    session: str,
    arm: str,
    run_stem: str,
    local_arm_dir: Path,
    *,
    lock_file: Path,
) -> None:
    for fname in (f'{run_stem}_resume.pt', f'{run_stem}.pt', f'{run_stem}.json', f'{run_stem}_wandb_id.txt'):
        fpath = local_arm_dir / fname
        if fpath.exists():
            upload_file_chunked(session, fpath, f'/content/outputs/{arm}/{fname}', lock_file=lock_file)


def ensure_remote_resume_state(
    session: str,
    arm: str,
    local_arm_dir: Path,
    *,
    lock_file: Path,
    cooldown_epochs: int = 0,
    cooldown_arm: str | None = None,
) -> bool:
    """Upload local resume checkpoint & metadata when local state is ahead of a recycled VM."""
    cd_stem = cooldown_arm or f'{arm}_cooldown'
    has_local_trunk = (local_arm_dir / f'{arm}_resume.pt').exists()
    has_local_cd = int(cooldown_epochs) > 0 and (local_arm_dir / f'{cd_stem}_resume.pt').exists()
    if not (has_local_trunk or has_local_cd):
        return False
    local_ep = _local_last_epoch(local_arm_dir, arm)
    local_cd_ep = _local_last_epoch(local_arm_dir, cd_stem) if has_local_cd else -1
    probe_py = f"""
import json, subprocess
from pathlib import Path
ps = subprocess.check_output(['bash', '-c', 'ps aux | grep ettin_mdlm_train | grep {arm} | grep -v grep || true']).decode().strip()
if ps:
    print('SKIP_RUNNING', flush=True)
else:
    def _last_ep(stem):
        jp = Path(f'/content/outputs/{arm}/{{stem}}.json')
        if not jp.exists():
            return -1
        try:
            c = json.loads(jp.read_text()).get('curves') or []
            return int(c[-1].get('epoch', -1)) if c else -1
        except Exception:
            return -1
    r_res = Path('/content/outputs/{arm}/{arm}_resume.pt').exists()
    r_cd_res = Path('/content/outputs/{arm}/{cd_stem}_resume.pt').exists()
    print(f'REMOTE_STATE has_resume={{int(r_res)}} ep={{_last_ep({arm!r})}} has_cd={{int(r_cd_res)}} cd_ep={{_last_ep({cd_stem!r})}}', flush=True)
"""
    res = run_colab(['exec', '-s', session, '--timeout', '30'], lock_file=lock_file, stdin_text=probe_py, timeout=60)
    out = res.stdout.strip()
    if 'SKIP_RUNNING' in out:
        return False
    kv = dict(tok.split('=', 1) for tok in out.split() if '=' in tok)
    trunk_ok = (not has_local_trunk) or (kv.get('has_resume') == '1' and int(kv.get('ep', -1)) >= local_ep)
    cd_ok = (not has_local_cd) or (kv.get('has_cd') == '1' and int(kv.get('cd_ep', -1)) >= local_cd_ep)
    if trunk_ok and cd_ok:
        return False
    log(f'[{arm}] Uploading local resume state (trunk ep {local_ep}, cooldown ep {local_cd_ep})...')
    run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        lock_file=lock_file,
        stdin_text=f"from pathlib import Path; Path('/content/outputs/{arm}').mkdir(parents=True, exist_ok=True)",
        timeout=60,
    )
    if has_local_trunk and not trunk_ok:
        _upload_arm_resume_files(session, arm, arm, local_arm_dir, lock_file=lock_file)
    if has_local_cd and not cd_ok:
        _upload_arm_resume_files(session, arm, cd_stem, local_arm_dir, lock_file=lock_file)
    log(f'[{arm}] Uploaded local resume state.')
    return True


def sync_wandb_to_cloud(session: str, arm: str, local_arm_dir: Path, *, lock_file: Path) -> None:
    list_res = run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        lock_file=lock_file,
        stdin_text="from pathlib import Path\nfor p in sorted(Path('/content/outputs/wandb').rglob('*.wandb')): print(p)",
        timeout=60,
        check=False,
    )
    if list_res.returncode != 0:
        return
    wb_local_root = local_arm_dir / 'wandb_sync'
    for remote_path in [ln.strip() for ln in list_res.stdout.splitlines() if ln.strip().endswith('.wandb')]:
        rp = Path(remote_path)
        local_run_dir = wb_local_root / rp.parent.name
        local_run_dir.mkdir(parents=True, exist_ok=True)
        local_file = local_run_dir / rp.name
        dl = run_colab(['download', '-s', session, remote_path, str(local_file)], lock_file=lock_file, timeout=120, check=False)
        if dl.returncode == 0 and local_file.exists() and Path(WANDB_BIN).exists():
            sync_proc = subprocess.run(
                [WANDB_BIN, 'sync', '--include-synced', '--yes', str(local_run_dir)],
                capture_output=True, text=True, timeout=120, check=False,
            )
            if sync_proc.returncode == 0:
                log(f'[{arm}] synced offline W&B run {rp.parent.name}.')


def _download_verified(session: str, remote_path: str, local_path: Path, *, lock_file: Path, timeout: int = 300) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    run_colab(['download', '-s', session, remote_path, str(local_path)], lock_file=lock_file, timeout=timeout, check=True)
    if not local_path.exists() or local_path.stat().st_size == 0:
        raise RuntimeError(f'Downloaded file missing or empty: {local_path} (from {remote_path})')


def _local_stop_reason(json_local: Path) -> str:
    if not json_local.exists():
        return 'running'
    try:
        return str(json.loads(json_local.read_text()).get('stop_reason', 'running'))
    except Exception:
        return 'running'


def _download_checked(
    session: str,
    remote_path: str,
    local_path: Path,
    *,
    lock_file: Path,
    timeout: int = 300,
    verified: bool = False,
) -> bool:
    if verified:
        _download_verified(session, remote_path, local_path, lock_file=lock_file, timeout=timeout)
        return True
    local_path.parent.mkdir(parents=True, exist_ok=True)
    res = run_colab(['download', '-s', session, remote_path, str(local_path)], lock_file=lock_file, timeout=timeout, check=False)
    return res.returncode == 0 and local_path.exists() and local_path.stat().st_size > 0


def sync_epoch_files(
    session: str,
    arm: str,
    local_arm_dir: Path,
    runs_root: Path,
    last_synced_ep: int,
    matched_epochs: set[int],
    *,
    lock_file: Path,
    require_terminal: bool = False,
) -> tuple[int, dict[str, Any] | None]:
    """Sync completed epoch outputs locally; guarantee verified terminal trunk backups before cooldown."""
    local_arm_dir.mkdir(parents=True, exist_ok=True)
    json_local = local_arm_dir / f'{arm}.json'
    json_tmp = local_arm_dir / f'{arm}.json.tmp'
    log_local = runs_root / f'{arm}.log'
    prev_stop_reason = _local_stop_reason(json_local)
    res = run_colab(
        ['download', '-s', session, f'/content/outputs/{arm}/{arm}.json', str(json_tmp)],
        lock_file=lock_file, timeout=60, check=require_terminal,
    )
    run_colab(
        ['download', '-s', session, f'/content/outputs/logs/{arm}.log', str(log_local)],
        lock_file=lock_file, timeout=60, check=False,
    )
    if res.returncode != 0 or not json_tmp.exists():
        json_tmp.unlink(missing_ok=True)
        return last_synced_ep, None
    data = json.loads(json_tmp.read_text())
    ep = int(data.get('stopped_epoch', -1))
    stop_reason = str(data.get('stop_reason', 'running'))
    trunk_just_terminated = stop_reason in TERMINAL_REASONS and prev_stop_reason not in TERMINAL_REASONS
    force_trunk_backup = require_terminal or trunk_just_terminated
    if not (ep > last_synced_ep or force_trunk_backup):
        json_tmp.replace(json_local)
        return last_synced_ep, data

    run_colab(
        ['download', '-s', session, f'/content/outputs/{arm}/{arm}_wandb_id.txt', str(local_arm_dir / f'{arm}_wandb_id.txt')],
        lock_file=lock_file, timeout=60, check=False,
    )
    if data.get('best_epoch') == ep or ep == 0 or force_trunk_backup:
        _download_checked(
            session, f'/content/outputs/{arm}/{arm}.pt', local_arm_dir / f'{arm}.pt',
            lock_file=lock_file, timeout=300, verified=force_trunk_backup,
        )
    if ep == 1 or ep % 3 == 0 or force_trunk_backup:
        _download_checked(
            session, f'/content/outputs/{arm}/{arm}_resume.pt', local_arm_dir / f'{arm}_resume.pt',
            lock_file=lock_file, timeout=420, verified=force_trunk_backup,
        )
    if ep in matched_epochs:
        ep_name = f'{arm}_ep{ep:02d}.pt'
        (local_arm_dir / arm).mkdir(parents=True, exist_ok=True)
        _download_checked(
            session, f'/content/outputs/{arm}/{arm}/{ep_name}', local_arm_dir / arm / ep_name,
            lock_file=lock_file, timeout=300, verified=require_terminal,
        )
    if require_terminal:
        _download_verified(session, f'/content/outputs/{arm}/{arm}_final.pt', local_arm_dir / f'{arm}_final.pt', lock_file=lock_file, timeout=300)
        for mep in sorted(m for m in matched_epochs if m <= ep):
            ep_name = f'{arm}_ep{mep:02d}.pt'
            dst = local_arm_dir / arm / ep_name
            if not dst.exists():
                _download_verified(session, f'/content/outputs/{arm}/{arm}/{ep_name}', dst, lock_file=lock_file, timeout=300)
    json_tmp.replace(json_local)
    sync_wandb_to_cloud(session, arm, local_arm_dir, lock_file=lock_file)
    best_ill = data.get('best_illegal_share')
    best_note = f', best_ep={data.get("best_epoch")}' + (f' best_illegal={float(best_ill):.1%}' if best_ill is not None else '')
    log(f'[{arm}] local backup synced at ep {ep:02d} (stop_reason={stop_reason}{best_note}).')
    return ep, data


def _launch_remote_detached(
    session: str,
    cmd: Sequence[str],
    log_remote: str,
    *,
    lock_file: Path,
    extra_env: dict[str, str],
    guard_pattern: str | None = None,
) -> str:
    guard_block = ''
    if guard_pattern:
        guard_block = (
            f"ps = subprocess.check_output(['bash', '-c', 'ps aux | grep {guard_pattern} | grep -v grep || true']).decode().strip()\n"
            "if ps:\n"
            "    print('ALREADY_RUNNING', ps.splitlines()[0], flush=True)\n"
            "    raise SystemExit(0)\n"
        )
    launch_py = (
        "import os, subprocess\n"
        "from pathlib import Path\n"
        + guard_block
        + f"Path({log_remote!r}).parent.mkdir(parents=True, exist_ok=True)\n"
        + f"env = dict(os.environ, **{extra_env!r})\n"
        + f"with open({log_remote!r}, 'a') as lf:\n"
        + f"    proc = subprocess.Popen({list(cmd)!r}, cwd='/content/ettin_work/repo/code', env=env, "
        + "stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
        + "print('LAUNCHED_PID', proc.pid, flush=True)\n"
    )
    res = run_colab(['exec', '-s', session, '--timeout', '45'], lock_file=lock_file, stdin_text=launch_py, timeout=90)
    return res.stdout.strip()


def _wait_remote_pid(
    session: str,
    tag: str,
    pid: str,
    log_remote: str,
    *,
    lock_file: Path,
    poll_sec: float = 30.0,
    max_failures: int = 5,
    timeout_sec: float = 7200.0,
) -> None:
    deadline = time.monotonic() + float(timeout_sec)
    failures = 0
    while True:
        if time.monotonic() >= deadline:
            raise TimeoutError(f'[{tag}] remote pid={pid} timed out after {timeout_sec:.0f}s')
        time.sleep(poll_sec)
        chk = run_colab(
            ['exec', '-s', session, '--timeout', '30'],
            lock_file=lock_file,
            stdin_text=(
                f"import pathlib\n"
                f"sp = pathlib.Path('/proc/{pid}/status')\n"
                "alive = sp.exists() and ('State:\\tZ' not in sp.read_text(errors='ignore'))\n"
                f"lp = pathlib.Path({log_remote!r})\n"
                "tail = lp.read_text(errors='ignore').splitlines()[-2:] if lp.exists() else []\n"
                "print('ALIVE' if alive else 'DONE', ' | '.join(tail), flush=True)\n"
            ),
            timeout=60,
            check=False,
        )
        if chk.returncode != 0:
            failures += 1
            log(f'[{tag}] poll error ({failures}/{max_failures}): rc={chk.returncode}')
            if failures >= max_failures:
                raise RuntimeError(f'[{tag}] lost Colab session while waiting for pid={pid}')
            continue
        failures = 0
        line = (chk.stdout.strip().splitlines() or [''])[-1]
        log(f'[{tag}] {line}')
        if line.startswith('DONE'):
            return


def _wait_trainer_exit(
    session: str,
    arm: str,
    *,
    lock_file: Path,
    poll_sec: float = 15.0,
    timeout_sec: float = 600.0,
) -> None:
    """Wait until the remote trainer exits so `_final.pt` is written and GPU VRAM is freed."""
    deadline = time.monotonic() + float(timeout_sec)
    while True:
        state, line = heartbeat(session, arm, lock_file=lock_file)
        if state == 'stopped':
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f'[{arm}] trainer still {state!r} after {timeout_sec:.0f}s: {line}')
        time.sleep(poll_sec)


def _ensure_remote_setup(
    session: str,
    gpu: str,
    bundle_local: Path,
    *,
    lock_file: Path,
    max_active: int,
    expected_bundle_sha256: str | None = None,
) -> str:
    status = run_colab(['status', '-s', session], lock_file=lock_file, timeout=45, check=False)
    if status.returncode != 0 or 'not found' in (status.stdout + status.stderr).lower():
        wait_for_free_slot(session, max_active=max_active, lock_file=lock_file)
        log(f'Provisioning fresh Colab {gpu} session {session!r}...')
        run_colab(['new', '-s', session, '--gpu', gpu], lock_file=lock_file, timeout=180)
    chk = run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        lock_file=lock_file,
        stdin_text=(
            "import importlib.metadata, json, torch; from pathlib import Path\n"
            f"exp_sha = {expected_bundle_sha256!r}\n"
            "mpath = Path('/content/ettin_work/repo/bundle_manifest.json')\n"
            "rem_sha = json.loads(mpath.read_text()).get('bundle_sha256') if mpath.exists() else None\n"
            "sha_ok = (exp_sha is None) or (rem_sha == exp_sha)\n"
            "ok = Path('/content/ettin_work/repo/code/scripts/ettin_mdlm_train.py').exists() "
            "and Path('/content/ettin_work/repo/code/scripts/ettin_mdlm_eval.py').exists() "
            "and importlib.metadata.version('transformers') == '4.57.3' and sha_ok\n"
            "print(('READY' if ok else 'NOT_READY') + '|' + torch.cuda.get_device_name(0), flush=True)"
        ),
        timeout=60,
    )
    line = (chk.stdout.strip().splitlines() or ['NOT_READY|unknown'])[-1]
    ready_flag, gpu_name = [*line.split('|', 1), 'unknown'][:2]
    if ready_flag == 'READY':
        return gpu_name
    log(f'Uploading bundle {bundle_local.name} and setting up Colab VM ({gpu_name})...')
    upload_file_chunked(session, bundle_local, f'/content/{bundle_local.name}', lock_file=lock_file)
    setup_py = f"""
import importlib.metadata, shutil, subprocess, sys, tarfile, torch
from pathlib import Path
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
if shutil.which('node') is None:
    subprocess.check_call(['apt-get', '-qq', 'update'])
    subprocess.check_call(['apt-get', '-qq', 'install', '-y', 'nodejs'])
if importlib.metadata.version('transformers') != '4.57.3':
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.3', 'wandb'])
WORK = Path('/content/ettin_work')
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True)
with tarfile.open('/content/{bundle_local.name}', 'r:gz') as tf:
    tf.extractall(WORK, filter='data')
for sub in ('logs', 'wandb', 'eval'):
    (Path('/content/outputs') / sub).mkdir(parents=True, exist_ok=True)
print('SETUP_OK|' + torch.cuda.get_device_name(0), flush=True)
"""
    res = run_colab(['exec', '-s', session, '--timeout', '180'], lock_file=lock_file, stdin_text=setup_py, timeout=240)
    if 'SETUP_OK|' not in res.stdout:
        raise RuntimeError(f'Remote setup failed:\n{res.stdout}\n{res.stderr}')
    return res.stdout.strip().splitlines()[-1].split('|', 1)[1]


def _run_fresh_preflight(
    session: str,
    launch: EttinLaunch,
    local_receipt: Path,
    *,
    lock_file: Path,
) -> dict[str, Any]:
    remote_receipt = launch.preflight_receipt_path
    run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        lock_file=lock_file,
        stdin_text=f"from pathlib import Path\nPath({remote_receipt!r}).unlink(missing_ok=True)\n",
        timeout=60,
        check=False,
    )
    cmd = launch.preflight_cmd()
    log_remote = launch.log_path(f'cuda_preflight_{launch.config.scale}')
    out = _launch_remote_detached(
        session, cmd, log_remote, lock_file=lock_file, extra_env=launch.cuda_env(wandb_mode='offline'),
    )
    _wait_remote_pid(session, f'preflight:{launch.config.scale}', out.split()[-1], log_remote, lock_file=lock_file, timeout_sec=3600.0)
    try:
        _download_verified(session, remote_receipt, local_receipt, lock_file=lock_file, timeout=120)
        return json.loads(local_receipt.read_text())
    except Exception as exc:
        run_colab(['stop', '-s', session], lock_file=lock_file, timeout=60, check=False)
        raise FatalSupervisorError(
            f'CUDA preflight did not produce a valid receipt ({exc}); stopped Colab VM {session!r}.'
        ) from exc


def _ensure_preflight(
    session: str,
    launch: EttinLaunch,
    runs_root: Path,
    *,
    gpu_name: str,
    lock_file: Path,
    bundle_sha256: str | None = None,
) -> tuple[dict[str, Any], str]:
    remote_receipt = launch.preflight_receipt_path
    local_receipt = runs_root / f'cuda_preflight_{launch.config.scale}.json'
    cached: dict[str, Any] | None = None
    if local_receipt.exists():
        with contextlib.suppress(Exception):
            cached = json.loads(local_receipt.read_text())
    cached_status = launch.check_receipt(cached, gpu_name=gpu_name, bundle_sha256=bundle_sha256)
    if cached_status.batches_reusable and cached is not None:
        run_colab(['upload', '-s', session, str(local_receipt), remote_receipt], lock_file=lock_file, timeout=120)
        receipt = cached
    else:
        receipt = _run_fresh_preflight(session, launch, local_receipt, lock_file=lock_file)
    status = launch.check_receipt(receipt, gpu_name=gpu_name, bundle_sha256=bundle_sha256)
    if not status.valid:
        run_colab(['stop', '-s', session], lock_file=lock_file, timeout=60, check=False)
        raise FatalSupervisorError(
            f'CUDA preflight FAILED ({local_receipt}: {"; ".join(status.reasons)}); stopped Colab VM {session!r}.'
        )
    return receipt, remote_receipt


def _enforce_eye_read_gate(
    session: str,
    launch: EttinLaunch,
    receipt: dict[str, Any],
    confirm_token: str | None,
    *,
    lock_file: Path,
) -> None:
    digest = launch.check_receipt(receipt).preview_digest
    if confirm_token and confirm_token.strip() == digest:
        return
    log('--- Mandatory CUDA eye-read previews (AGENTS.md) ---')
    for idx, prev in enumerate(receipt.get('sample_previews') or (), start=1):
        sp = (prev.get('emitted_special_tokens') or {}).get('slot_special_counts')
        raw = (prev.get('raw_text') or prev.get('text') or '').replace('\n', ' ')
        log(f'  [{idx}] ask={prev.get("ask")} legal={prev.get("legal")} slot_special={sp} raw={raw[:200]}')
    run_colab(['stop', '-s', session], lock_file=lock_file, timeout=60, check=False)
    raise FatalSupervisorError(
        f'Eye-read confirmation required before paid training (AGENTS.md). '
        f'Stopped Colab VM {session!r}. Inspect the previews above and relaunch with --confirm-eye-read {digest}'
    )


def _sync_cooldown_files(
    session: str,
    arm: str,
    local_arm_dir: Path,
    *,
    lock_file: Path,
    cooldown_arm: str | None = None,
    require_terminal: bool = False,
) -> dict[str, Any] | None:
    cd_stem = cooldown_arm or f'{arm}_cooldown'
    json_local = local_arm_dir / f'{cd_stem}.json'
    json_tmp = local_arm_dir / f'{cd_stem}.json.tmp'
    prev_ep = _local_last_epoch(local_arm_dir, cd_stem)
    res = run_colab(
        ['download', '-s', session, f'/content/outputs/{arm}/{cd_stem}.json', str(json_tmp)],
        lock_file=lock_file, timeout=60, check=require_terminal,
    )
    if res.returncode != 0 or not json_tmp.exists():
        json_tmp.unlink(missing_ok=True)
        return None
    cd_data = json.loads(json_tmp.read_text())
    cd_ep = int(cd_data.get('stopped_epoch', -1))
    if not (cd_ep > prev_ep or require_terminal):
        json_tmp.unlink(missing_ok=True)
        return cd_data
    run_colab(
        ['download', '-s', session, f'/content/outputs/{arm}/{cd_stem}_wandb_id.txt', str(local_arm_dir / f'{cd_stem}_wandb_id.txt')],
        lock_file=lock_file, timeout=60, check=False,
    )
    pt_ok = _download_checked(
        session, f'/content/outputs/{arm}/{cd_stem}.pt', local_arm_dir / f'{cd_stem}.pt',
        lock_file=lock_file, timeout=300, verified=require_terminal,
    )
    res_ok = _download_checked(
        session, f'/content/outputs/{arm}/{cd_stem}_resume.pt', local_arm_dir / f'{cd_stem}_resume.pt',
        lock_file=lock_file, timeout=420, verified=require_terminal,
    )
    if require_terminal:
        _download_verified(
            session, f'/content/outputs/{arm}/{cd_stem}_final.pt', local_arm_dir / f'{cd_stem}_final.pt',
            lock_file=lock_file, timeout=300,
        )
    if pt_ok and res_ok:
        json_tmp.replace(json_local)
    else:
        json_tmp.unlink(missing_ok=True)
        log(f'[{cd_stem}] cooldown checkpoint download incomplete at ep {cd_ep:02d} (pt_ok={pt_ok}, resume_ok={res_ok}); will retry.')
        return cd_data
    sync_wandb_to_cloud(session, arm, local_arm_dir, lock_file=lock_file)
    best_ill = cd_data.get('best_illegal_share')
    best_note = f', best_ep={cd_data.get("best_epoch")}' + (f' best_illegal={float(best_ill):.1%}' if best_ill is not None else '')
    log(f'[{cd_stem}] cooldown backup synced at ep {cd_ep:02d} (stop_reason={cd_data.get("stop_reason", "running")}{best_note}).')
    return cd_data


def _is_run_terminal(data: dict[str, Any] | None, *, cooldown_epochs: int) -> bool:
    if not isinstance(data, dict):
        return False
    if str(data.get('stop_reason', 'running')) not in TERMINAL_REASONS:
        return False
    if int(cooldown_epochs) <= 0:
        return True
    cd = data.get('cooldown')
    return isinstance(cd, dict) and str(cd.get('stop_reason', 'running')) in TERMINAL_REASONS


def _run_verified_stage2(
    session: str,
    launch: EttinLaunch,
    runs_root: Path,
    *,
    checkpoint_name: str | None = None,
    lock_file: Path,
) -> Path:
    ckpt_file = checkpoint_name or f'{launch.arm}.pt'
    out_stem = Path(ckpt_file).stem
    s2_cmd = launch.stage2_cmd(checkpoint_name=ckpt_file)
    s2_log = launch.log_path(f'stage2_{out_stem}')
    s2_out = _launch_remote_detached(
        session, s2_cmd, s2_log, lock_file=lock_file, extra_env=launch.cuda_env(wandb_mode='offline'),
    )
    _wait_remote_pid(session, f'stage2:{out_stem}', s2_out.split()[-1], s2_log, lock_file=lock_file, timeout_sec=7200.0)
    s2_local = runs_root / f'stage2_{out_stem}.json'
    _download_verified(session, launch.stage2_out_path(out_stem), s2_local, lock_file=lock_file, timeout=120)
    parsed = json.loads(s2_local.read_text())
    if 'unconstrained_256' not in parsed or 'nats_check_1024' not in parsed:
        raise RuntimeError(f'Stage 2 JSON incomplete: {s2_local}')
    return s2_local


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Self-healing Google Colab GPU supervisor for Ettin MDLM.')
    p.add_argument('--session', required=True, help='Colab session name')
    p.add_argument('--bundle', required=True, help='Path to ettin_<scale>_colab_bundle.tar.gz')
    p.add_argument('--runs-root', required=True, help='Local directory for synced checkpoints, logs, and receipts')
    p.add_argument('--gpu', default='L4', choices=('L4', 'A100'))
    TrainConfig.add_cli_args(p, profile='supervisor')
    p.add_argument('--confirm-eye-read', default=None, help='12-char preview SHA confirming manual CUDA eye-read')
    p.add_argument('--max-active-sessions', type=int, default=2)
    p.add_argument('--heartbeat-sec', type=float, default=240.0)
    p.add_argument('--skip-stage2', action='store_true')
    return p


def _finish_terminal_run(
    session: str,
    launch: EttinLaunch,
    args: argparse.Namespace,
    local_arm_dir: Path,
    runs_root: Path,
    last_synced_ep: int,
    matched_set: set[int],
    *,
    lock_file: Path,
) -> dict[str, Any]:
    arm = launch.arm
    _wait_trainer_exit(session, arm, lock_file=lock_file)
    _, final_data = sync_epoch_files(
        session, arm, local_arm_dir, runs_root, last_synced_ep, matched_set,
        lock_file=lock_file, require_terminal=True,
    )
    if not final_data:
        raise RuntimeError(f'[{arm}] terminal run JSON missing after trainer exit')
    deliverable_ckpt = f'{arm}.pt'
    if int(launch.config.cooldown_epochs) > 0:
        cd_arm = launch.cooldown_arm
        cd_data = _sync_cooldown_files(
            session, arm, local_arm_dir, lock_file=lock_file, cooldown_arm=cd_arm, require_terminal=True,
        )
        if not cd_data or str(cd_data.get('stop_reason', '')) not in TERMINAL_REASONS:
            raise RuntimeError(f'[{arm}] WSD cooldown did not finish cleanly')
        deliverable_ckpt = f'{cd_arm}.pt'
    if not args.skip_stage2:
        _run_verified_stage2(session, launch, runs_root, checkpoint_name=deliverable_ckpt, lock_file=lock_file)
    run_colab(['stop', '-s', session], lock_file=lock_file, timeout=60, check=False)
    best_ill = final_data.get('best_illegal_share')
    ill_note = f' best_illegal={float(best_ill):.4f}' if best_ill is not None else ''
    (local_arm_dir / 'SUPERVISOR_DONE').write_text(
        f'{final_data.get("stop_reason")} ep={final_data.get("stopped_epoch")} best={final_data.get("best_epoch")}{ill_note}\n'
    )
    log(f'[{arm}] COMPLETE and Colab VM stopped.')
    return final_data


def detect_fatal_trainer_error(log_tail: str) -> str | None:
    """Return the matched fatal marker if `log_tail` shows a non-retryable trainer configuration/provenance error."""
    lower = log_tail.lower()
    for marker in FATAL_TRAINER_MARKERS:
        if marker in lower:
            return marker
    return None


def _detect_fatal_stop_reason(data: dict[str, Any] | None) -> str | None:
    if not isinstance(data, dict):
        return None
    reason = str(data.get('stop_reason', 'running'))
    if reason in FATAL_STOP_REASONS:
        return reason
    cd = data.get('cooldown')
    if isinstance(cd, dict):
        cd_reason = str(cd.get('stop_reason', 'running'))
        if cd_reason in FATAL_STOP_REASONS:
            return f'cooldown:{cd_reason}'
    return None


def _check_fatal_remote_log(session: str, arm: str, *, log_remote: str, lock_file: Path) -> None:
    res = run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        lock_file=lock_file,
        stdin_text=(
            f"from pathlib import Path\n"
            f"p = Path({log_remote!r})\n"
            f"print(p.read_text()[-4000:] if p.exists() else '', end='', flush=True)\n"
        ),
        timeout=60,
        check=False,
    )
    matched = detect_fatal_trainer_error(res.stdout)
    if matched is not None:
        run_colab(['stop', '-s', session], lock_file=lock_file, timeout=60, check=False)
        raise FatalSupervisorError(
            f'[{arm}] trainer exited with non-retryable error ({matched!r}); stopped Colab VM {session!r}.'
        )


def _monitor_training_loop(
    session: str,
    launch: EttinLaunch,
    args: argparse.Namespace,
    local_arm_dir: Path,
    runs_root: Path,
    last_synced_ep: int,
    matched_set: set[int],
    *,
    lock_file: Path,
) -> tuple[bool, int]:
    arm = launch.arm
    unknown_streak = 0
    while True:
        time.sleep(args.heartbeat_sec)
        state, hb_line = heartbeat(session, arm, lock_file=lock_file)
        log(f'[{arm}] heartbeat ({state}): {hb_line}')
        if state == 'unknown':
            unknown_streak += 1
            if unknown_streak >= 3:
                return False, last_synced_ep
            continue
        unknown_streak = 0
        last_synced_ep, data = sync_epoch_files(
            session, arm, local_arm_dir, runs_root, last_synced_ep, matched_set, lock_file=lock_file,
        )
        if int(launch.config.cooldown_epochs) > 0 and str((data or {}).get('stop_reason', 'running')) in TERMINAL_REASONS:
            _sync_cooldown_files(
                session, arm, local_arm_dir, lock_file=lock_file,
                cooldown_arm=launch.cooldown_arm, require_terminal=False,
            )
        fatal_reason = _detect_fatal_stop_reason(data)
        if fatal_reason is not None:
            run_colab(['stop', '-s', session], lock_file=lock_file, timeout=60, check=False)
            raise FatalSupervisorError(
                f'[{arm}] trainer halted with non-retryable stop_reason={fatal_reason!r}; stopped Colab VM {session!r}.'
            )
        if _is_run_terminal(data, cooldown_epochs=launch.config.cooldown_epochs):
            _finish_terminal_run(
                session, launch, args, local_arm_dir, runs_root, last_synced_ep, matched_set, lock_file=lock_file,
            )
            return True, last_synced_ep
        if state == 'stopped':
            _check_fatal_remote_log(session, arm, log_remote=launch.log_path(), lock_file=lock_file)
            return False, last_synced_ep


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    launch = EttinLaunch.for_colab_vm(TrainConfig.from_args(args), wandb_group=args.wandb_group)
    arm = launch.arm
    runs_root = Path(args.runs_root)
    local_arm_dir = runs_root / arm
    local_arm_dir.mkdir(parents=True, exist_ok=True)
    lock_file = runs_root / 'colab_cli.lock'
    matched_set = set(launch.config.matched_epochs)
    if (local_arm_dir / 'SUPERVISOR_DONE').exists():
        log(f'[{arm}] already marked SUPERVISOR_DONE; exiting.')
        return

    bundle_path = Path(args.bundle)
    bundle_manifest = read_bundle_manifest(bundle_path)
    bundle_sha256 = str(bundle_manifest['bundle_sha256']) if bundle_manifest and bundle_manifest.get('bundle_sha256') else None
    last_synced_ep = _local_last_epoch(local_arm_dir, arm)
    while True:
        try:
            gpu_name = _ensure_remote_setup(
                args.session, args.gpu, bundle_path,
                lock_file=lock_file, max_active=args.max_active_sessions,
                expected_bundle_sha256=bundle_sha256,
            )
            receipt, remote_receipt = _ensure_preflight(
                args.session, launch, runs_root, gpu_name=gpu_name, lock_file=lock_file,
                bundle_sha256=bundle_sha256,
            )
            _enforce_eye_read_gate(args.session, launch, receipt, args.confirm_eye_read, lock_file=lock_file)
            ensure_remote_resume_state(
                args.session, arm, local_arm_dir, lock_file=lock_file,
                cooldown_epochs=launch.config.cooldown_epochs,
                cooldown_arm=launch.cooldown_arm,
            )
            state, hb_line = heartbeat(args.session, arm, lock_file=lock_file)
            if state == 'unknown':
                raise RuntimeError(f'[{arm}] refusing to launch trainer on unknown heartbeat: {hb_line}')
            if state == 'stopped':
                cmd = launch.train_cmd(
                    preflight_receipt=receipt,
                    live_gpu_name=gpu_name,
                    receipt_path=remote_receipt,
                    bundle_sha256=bundle_sha256,
                    require_valid_receipt=True,
                )
                msg = _launch_remote_detached(
                    args.session, cmd, launch.log_path(),
                    lock_file=lock_file, extra_env=launch.cuda_env(wandb_mode='offline'),
                    guard_pattern=f'ettin_mdlm_train.*{arm}',
                )
                log(f'[{arm}] launch check: {msg}')

            done, last_synced_ep = _monitor_training_loop(
                args.session, launch, args, local_arm_dir, runs_root, last_synced_ep, matched_set, lock_file=lock_file,
            )
            if done:
                return
        except FatalSupervisorError:
            raise
        except Exception as exc:
            log(f'[{arm}] supervisor error: {exc!r}; retrying in 60s...')
            time.sleep(60)


if __name__ == '__main__':
    main()
