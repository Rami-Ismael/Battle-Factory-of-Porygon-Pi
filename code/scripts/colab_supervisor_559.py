#!/usr/bin/env python3
"""Self-healing, keepalive, epoch-syncing Colab L4 supervisor for Ettin 17M phase-change bundle (#559).

Features:
  - Optional slot-wait gate (`--wait-for-slot`) that polls `colab sessions` until fewer than
    `--max-active-sessions` (default 2) sessions are active before provisioning a fresh L4 VM.
  - Mandatory CUDA preflight (`ettin_mdlm_preflight.py --mode cuda-preflight --scale 17m
    --global-attn-every-n-layers 1`) verifying table SHA-256, `amp_bf16` parity < 0.5,
    128-pass CFG throughput, single-pass constraint-mass probe timing, and 3 CUDA eye-read
    smoke decodes before training begins.
  - Launches `ettin_mdlm_train.py` with all `#559` guardrails (all-global attention `n=1`,
    50/20/30 field-span + whole-Pokémon + token masking with flat `w(t)=2.0`, WSD constant
    or `1-sqrt` cooldown schedule, `patience=0`, `val_unweighted_ce` best checkpoint selection,
    and both per-epoch hidden-progress probes + all 17 `rule_shares`).
  - Sends 4-minute kernel keepalives, syncs every completed epoch's JSON, best EMA checkpoint,
    matched-epoch checkpoints, periodic resume state, and offline W&B logs locally (running
    `wandb sync` on-device so `~/.netrc` stays local), auto-recovers on VM recycle with `--resume`,
    runs Stage 2 evaluation on the warm GPU at completion, and stops the VM immediately.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

RUNS_ROOT = Path.home() / 'vgc-data/ettin_17m_phase_change'
BUNDLE_LOCAL = RUNS_ROOT / 'ettin_17m_phase_bundle_colab.tar.gz'
LOCK_FILE = RUNS_ROOT / 'colab_cli.lock'
COLAB_BIN = '/Users/ramiismael/.local/bin/colab'
DEFAULT_MATCHED_EPOCHS = '1,5,10,20,30,33,40,50,60,70,80'
TERMINAL_REASONS = frozenset({'early_stopping', 'epoch_cap'})


def log(msg: str) -> None:
    ts = time.strftime('%m-%d %H:%M:%S')
    print(f'[{ts}] {msg}', flush=True)


@contextlib.contextmanager
def colab_lock():
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_FILE, 'w') as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def run_colab(
    args: list[str],
    *,
    stdin_text: str | None = None,
    timeout: int = 180,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.setdefault('COLAB_CLI_REQUEST_TIMEOUT', '65')
    env.setdefault('COLAB_CLI_ASSIGN_RETRIES', '2')
    env.setdefault('COLAB_CLI_RETRY_BACKOFF', '10')
    with colab_lock():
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


def list_active_sessions() -> list[str]:
    res = run_colab(['sessions'], timeout=45, check=False)
    if res.returncode != 0:
        return []
    names: list[str] = []
    for line in res.stdout.splitlines():
        s = line.strip()
        if s.startswith('[') and ']' in s:
            names.append(s[1:s.index(']')])
    return names


def wait_for_free_slot(session: str, max_active: int, poll_sec: int = 60) -> None:
    while True:
        active = list_active_sessions()
        if session in active or len(active) < max_active:
            log(f'[{session}] Slot available (active={active}, max={max_active}).')
            return
        log(f'[{session}] Waiting for free Colab L4 slot (active={active}); retrying in {poll_sec}s...')
        time.sleep(poll_sec)


def session_exists(session: str) -> bool:
    res = run_colab(['status', '-s', session], timeout=45, check=False)
    return res.returncode == 0 and 'not found' not in (res.stdout + res.stderr).lower()


def remote_workspace_ready(session: str) -> bool:
    res = run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        stdin_text=(
            "import importlib.metadata; from pathlib import Path\n"
            "ok = Path('/content/ettin_work/repo/code/scripts/ettin_mdlm_train.py').exists() "
            "and Path('/content/ettin_work/repo/code/scripts/ettin_mdlm_eval.py').exists() "
            "and importlib.metadata.version('transformers') == '4.57.3'\n"
            "print('READY' if ok else 'NOT_READY', flush=True)"
        ),
        timeout=60,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f'remote_workspace_ready failed (rc={res.returncode}): {res.stderr[-400:]}')
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if 'READY' in lines:
        return True
    if 'NOT_READY' in lines:
        return False
    raise RuntimeError(f'remote_workspace_ready ambiguous output: {res.stdout[-400:]!r}')


def upload_file_chunked(session: str, local_path: Path, remote_path: str, chunk_mb: int = 20) -> None:
    size = local_path.stat().st_size
    if size <= chunk_mb * 1024 * 1024:
        run_colab(['upload', '-s', session, str(local_path), remote_path], timeout=300)
        return
    h = hashlib.sha256()
    with open(local_path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    expected_sha = h.hexdigest()
    tmp_remote_dir = f'/content/tmp_chunks_{local_path.name}'
    run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        stdin_text=(
            f"import shutil; from pathlib import Path; "
            f"d=Path({tmp_remote_dir!r}); shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True, exist_ok=True)"
        ),
        timeout=60,
    )
    part_names: list[str] = []
    chunk_bytes = chunk_mb * 1024 * 1024
    with tempfile.TemporaryDirectory(prefix='colab_up_') as td:
        with open(local_path, 'rb') as src:
            idx = 0
            while True:
                buf = src.read(chunk_bytes)
                if not buf:
                    break
                pname = f'part_{idx:03d}'
                pfile = Path(td) / pname
                pfile.write_bytes(buf)
                run_colab(['upload', '-s', session, str(pfile), f'{tmp_remote_dir}/{pname}'], timeout=180)
                part_names.append(pname)
                idx += 1
    reassemble_py = f"""
import hashlib, os, shutil
from pathlib import Path
d = Path({tmp_remote_dir!r})
dst = Path({remote_path!r})
dst.parent.mkdir(parents=True, exist_ok=True)
tmp = dst.with_suffix(dst.suffix + '.part')
h = hashlib.sha256()
total = 0
with open(tmp, 'wb') as out:
    for pname in {part_names!r}:
        data = (d / pname).read_bytes()
        out.write(data)
        h.update(data)
        total += len(data)
assert total == {size} and h.hexdigest() == {expected_sha!r}, (total, h.hexdigest())
os.replace(tmp, dst)
shutil.rmtree(d, ignore_errors=True)
print('UPLOAD_OK', total, flush=True)
"""
    res = run_colab(['exec', '-s', session, '--timeout', '60'], stdin_text=reassemble_py, timeout=90)
    if 'UPLOAD_OK' not in res.stdout:
        raise RuntimeError(f'Chunked upload reassembly failed for {remote_path}: {res.stdout}\n{res.stderr}')


def _ensure_remote_init_checkpoint(session: str, arm: str, init_from_ckpt: Path | None) -> str | None:
    if init_from_ckpt is None:
        return None
    remote_init_ckpt = f'/content/init_ckpts/{init_from_ckpt.name}'
    chk = run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        stdin_text=f"from pathlib import Path; print('EXISTS' if Path({remote_init_ckpt!r}).exists() else 'MISSING')",
        timeout=60,
    )
    if 'MISSING' in chk.stdout:
        run_colab(
            ['exec', '-s', session, '--timeout', '30'],
            stdin_text="from pathlib import Path; Path('/content/init_ckpts').mkdir(parents=True, exist_ok=True)",
            timeout=60,
        )
        log(f'[{arm}] Uploading init checkpoint {init_from_ckpt.name}...')
        upload_file_chunked(session, init_from_ckpt, remote_init_ckpt)
    return remote_init_ckpt


def _read_local_last_epoch(local_json: Path) -> int:
    if not local_json.exists():
        return -1
    try:
        curves = json.loads(local_json.read_text()).get('curves') or []
        return int(curves[-1].get('epoch', -1)) if curves else -1
    except Exception:
        return -1


def _parse_remote_ep(out: str) -> int:
    for tok in out.split():
        if tok.startswith('ep='):
            try:
                return int(tok.split('=', 1)[1])
            except ValueError:
                pass
    return -1


def ensure_remote_resume_state(
    session: str,
    arm: str,
    local_arm_dir: Path,
    init_from_ckpt: Path | None = None,
) -> str | None:
    remote_init_ckpt = _ensure_remote_init_checkpoint(session, arm, init_from_ckpt)
    if not (local_arm_dir / f'{arm}_resume.pt').exists():
        return remote_init_ckpt
    local_ep = _read_local_last_epoch(local_arm_dir / f'{arm}.json')
    probe_py = f"""
import json, subprocess
from pathlib import Path
ps = subprocess.check_output(['bash', '-c', 'ps aux | grep ettin_mdlm_train | grep {arm} | grep -v grep || true']).decode().strip()
if ps:
    print('SKIP_RUNNING', flush=True)
else:
    r_res = Path('/content/outputs/{arm}/{arm}_resume.pt').exists()
    r_ep = -1
    jp = Path('/content/outputs/{arm}/{arm}.json')
    if jp.exists():
        try:
            c = (json.loads(jp.read_text()).get('curves') or [])
            if c:
                r_ep = int(c[-1].get('epoch', -1))
        except Exception:
            pass
    print(f'REMOTE_STATE has_resume={{int(r_res)}} ep={{r_ep}}', flush=True)
"""
    res = run_colab(['exec', '-s', session, '--timeout', '30'], stdin_text=probe_py, timeout=60)
    out = res.stdout.strip()
    if 'SKIP_RUNNING' in out:
        return remote_init_ckpt
    if 'has_resume=1' in out and _parse_remote_ep(out) >= local_ep:
        return remote_init_ckpt
    log(f'[{arm}] Uploading local resume state (local ep {local_ep} > remote ep {_parse_remote_ep(out)})...')
    run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        stdin_text=f"from pathlib import Path; Path('/content/outputs/{arm}').mkdir(parents=True, exist_ok=True)",
        timeout=60,
    )
    for fname in (f'{arm}_resume.pt', f'{arm}.pt', f'{arm}.json', f'{arm}_wandb_id.txt'):
        fpath = local_arm_dir / fname
        if fpath.exists():
            upload_file_chunked(session, fpath, f'/content/outputs/{arm}/{fname}')
    log(f'[{arm}] Uploaded local resume state.')
    return remote_init_ckpt


def ensure_session_and_setup(
    session: str,
    gpu: str,
    arm: str,
    local_arm_dir: Path,
    *,
    global_attn_n: int | None,
    init_from_ckpt: Path | None,
    max_active_sessions: int,
) -> str | None:
    if not session_exists(session):
        wait_for_free_slot(session, max_active=max_active_sessions)
        log(f'Provisioning fresh Colab {gpu} session {session!r}...')
        run_colab(['new', '-s', session, '--gpu', gpu], timeout=180)
        log(f'Session {session!r} READY.')

    if not remote_workspace_ready(session):
        log(f'Uploading bundle and running setup on {session!r}...')
        upload_file_chunked(session, BUNDLE_LOCAL, '/content/ettin_17m_phase_bundle_colab.tar.gz')
        setup_py = """
import importlib.metadata, shutil, subprocess, sys, tarfile, torch
from pathlib import Path
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print('GPU:', torch.cuda.get_device_name(0), '| bf16:', torch.cuda.is_bf16_supported(), flush=True)
if shutil.which('node') is None:
    subprocess.check_call(['apt-get', '-qq', 'update'])
    subprocess.check_call(['apt-get', '-qq', 'install', '-y', 'nodejs'])
if importlib.metadata.version('transformers') != '4.57.3':
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.3', 'wandb'])
assert importlib.metadata.version('transformers') == '4.57.3', importlib.metadata.version('transformers')
WORK = Path('/content/ettin_work')
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True)
with tarfile.open('/content/ettin_17m_phase_bundle_colab.tar.gz', 'r:gz') as tf:
    tf.extractall(WORK, filter='data')
OUT = Path('/content/outputs')
(OUT / 'logs').mkdir(parents=True, exist_ok=True)
(OUT / 'wandb').mkdir(parents=True, exist_ok=True)
print('SETUP_OK', flush=True)
"""
        res = run_colab(['exec', '-s', session, '--timeout', '180'], stdin_text=setup_py, timeout=240)
        if 'SETUP_OK' not in res.stdout:
            raise RuntimeError(f'setup_py did not print SETUP_OK:\n{res.stdout}\n{res.stderr}')
        log(f'Setup complete: {res.stdout.strip().splitlines()[-1]}')

    preflight_local = RUNS_ROOT / f'cuda_preflight_17m_n{global_attn_n or "default"}.json'
    if not preflight_local.exists():
        log(f'[{arm}] Running mandatory CUDA preflight (global_attn_every_n_layers={global_attn_n})...')
        cmd = [
            '/usr/bin/python3', '-u', '/content/ettin_work/repo/code/scripts/ettin_mdlm_preflight.py',
            '--mode', 'cuda-preflight',
            '--scale', '17m',
            '--table', '/content/ettin_work/results/lossdata84_foul_play_ridge_214k.npz',
            '--out-dir', '/content/outputs',
            '--showdown-dir', '/content/ettin_work/runtime/validator-913da36',
        ]
        if global_attn_n is not None:
            cmd.extend(['--global-attn-every-n-layers', str(global_attn_n)])
        run_remote_detached_and_wait(session, f'cuda-preflight:{arm}', cmd, f'/content/outputs/logs/cuda_preflight_{arm}.log')
        run_colab(['download', '-s', session, '/content/outputs/cuda_preflight_17m.json', str(preflight_local)], timeout=120)
        pf = json.loads(preflight_local.read_text())
        if not pf.get('passed'):
            raise RuntimeError(f'CUDA preflight FAILED: {preflight_local}')
        log(
            f'[{arm}] CUDA preflight PASSED: gpu={pf.get("gpu_name")} '
            f'bf16_max_diff={pf["bf16_parity"]["max_logit_diff"]:.4f} '
            f'probe_sec={pf.get("constraint_probe_benchmark", {}).get("seconds")} '
            f'global_attn_n={pf.get("global_attn_every_n_layers")}'
        )

    return ensure_remote_resume_state(session, arm, local_arm_dir, init_from_ckpt=init_from_ckpt)


def launch_training_if_needed(
    session: str,
    *,
    args: argparse.Namespace,
    remote_init_ckpt: str | None,
) -> str:
    cmd_parts = [
        "sys.executable", "'-u'",
        "str(WORK / 'repo/code/scripts/ettin_mdlm_train.py')",
        "'--scale'", "'17m'",
        "'--init-mode'", "'pretrained'",
        "'--run-name'", repr(args.arm),
        "'--reader-name'", repr(args.reader_name),
        "'--table'", "str(WORK / 'results/lossdata84_foul_play_ridge_214k.npz')",
        "'--out-dir'", f"str(OUT / {args.arm!r})",
        "'--epochs'", repr(str(args.epochs)),
        "'--global-batch'", "'128'",
        "'--micro-batch'", repr(str(args.micro_batch)),
        "'--val-batch'", "'32'",
        "'--peak-lr'", repr(str(args.peak_lr)),
        "'--lr-schedule'", repr(args.lr_schedule),
        "'--warmup-steps'", repr(str(args.warmup_steps)),
        "'--weight-decay'", "'0.01'",
        "'--adam-beta2'", repr(str(args.adam_beta2)),
        "'--ema-decay'", "'0.999'",
        "'--patience'", repr(str(args.patience)),
        "'--best-metric'", repr(args.best_metric),
        *(
            ["'--stop-metric'", repr(args.best_metric)]
            if args.best_metric in ('val_loss', 'val_unweighted_ce')
            else []
        ),
        "'--mask-mix'", repr(args.mask_mix),
        "'--loss-weighting'", repr(args.loss_weighting),
        "'--constraint-probe-teams'", "'64'",
        "'--matched-epochs'", repr(args.matched_epochs),
        "'--seed'", "'0'",
        "'--device'", "'cuda'",
        "'--amp-bf16'",
        "'--legality-teams'", "'64'",
        "'--legality-steps'", repr(str(args.legality_steps)),
        "'--legality-batch'", "'16'",
        "'--showdown-dir'", "str(WORK / 'runtime/validator-913da36')",
        "'--wandb-group'", repr(args.wandb_group),
        "'--resume'",
    ]
    if args.min_lr is not None:
        cmd_parts.extend(["'--min-lr'", repr(str(args.min_lr))])
    if args.global_attn_every_n_layers is not None:
        cmd_parts.extend(["'--global-attn-every-n-layers'", repr(str(args.global_attn_every_n_layers))])
    if remote_init_ckpt is not None:
        cmd_parts.extend(["'--init-from-checkpoint'", repr(remote_init_ckpt)])

    cmd_expr = '[\n        ' + ',\n        '.join(cmd_parts) + ',\n    ]'
    check_and_launch = f"""
import os, subprocess, sys
from pathlib import Path
ps = subprocess.check_output(['bash', '-c', 'ps aux | grep ettin_mdlm_train | grep {args.arm} | grep -v grep || true']).decode().strip()
if ps:
    print('ALREADY_RUNNING', ps.splitlines()[0], flush=True)
else:
    WORK = Path('/content/ettin_work')
    OUT = Path('/content/outputs')
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    (OUT / 'wandb').mkdir(parents=True, exist_ok=True)
    (OUT / {args.arm!r}).mkdir(parents=True, exist_ok=True)
    log_path = OUT / 'logs' / {f'{args.arm}.log'!r}
    env = dict(os.environ, PYTHONUNBUFFERED='1', WANDB_DIR=str(OUT / 'wandb'), WANDB_MODE='offline')
    cmd = {cmd_expr}
    with open(log_path, 'a') as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(WORK / 'repo/code'),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    print('LAUNCHED_PID', proc.pid, flush=True)
"""
    res = run_colab(['exec', '-s', session, '--timeout', '45'], stdin_text=check_and_launch, timeout=90)
    return res.stdout.strip()


def heartbeat(session: str, arm: str) -> tuple[bool, str]:
    code = f"""
import subprocess
gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader']).decode().strip()
ps = subprocess.check_output(['bash', '-c', 'ps aux | grep ettin_mdlm_train | grep {arm} | grep -v grep || true']).decode().strip()
print('ALIVE', 'RUNNING' if ps else 'STOPPED', '| GPU:', gpu, flush=True)
"""
    res = run_colab(['exec', '-s', session, '--timeout', '30'], stdin_text=code, timeout=60, check=False)
    if res.returncode != 0:
        return False, f'heartbeat error rc={res.returncode}'
    line = (res.stdout.strip().splitlines() or [''])[-1]
    return ('RUNNING' in line), line


def sync_wandb_to_cloud(session: str, arm: str, local_arm_dir: Path) -> None:
    list_res = run_colab(
        ['exec', '-s', session, '--timeout', '30'],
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
        dl = run_colab(['download', '-s', session, remote_path, str(local_file)], timeout=120, check=False)
        if dl.returncode == 0 and local_file.exists():
            sync_proc = subprocess.run(
                ['/tmp/vgc-pilot/.venv/bin/wandb', 'sync', '--include-synced', '--yes', str(local_run_dir)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            out_lines = [ln for ln in (sync_proc.stdout + '\n' + sync_proc.stderr).splitlines() if 'http' in ln or 'Syncing' in ln or 'View' in ln]
            if out_lines:
                log(f'[{arm}] W&B sync: ' + ' | '.join(out_lines[-2:]))


def sync_epoch_files(
    session: str,
    arm: str,
    local_arm_dir: Path,
    last_synced_ep: int,
    matched_epochs: set[int],
) -> tuple[int, dict[str, Any] | None]:
    local_arm_dir.mkdir(parents=True, exist_ok=True)
    json_local = local_arm_dir / f'{arm}.json'
    log_local = RUNS_ROOT / f'{arm}.log'
    res = run_colab(['download', '-s', session, f'/content/outputs/{arm}/{arm}.json', str(json_local)], timeout=60, check=False)
    run_colab(['download', '-s', session, f'/content/outputs/logs/{arm}.log', str(log_local)], timeout=60, check=False)
    if res.returncode != 0 or not json_local.exists():
        return last_synced_ep, None
    data = json.loads(json_local.read_text())
    ep = int(data.get('stopped_epoch', -1))
    stop_reason = str(data.get('stop_reason', 'running'))
    if ep > last_synced_ep or stop_reason in TERMINAL_REASONS:
        c = (data.get('curves') or [{}])[-1]
        log(
            f'[{arm}] ep {ep:02d} ({stop_reason}) | best_ep={data.get("best_epoch")} | '
            f'val={c.get("val_loss", float("nan")):.4f} unw={c.get("val_unweighted_ce", float("nan")):.4f} | '
            f'illegal={c.get("illegal_share", 1.0):.1%} | '
            f'sp<=66={c.get("probe_stat_points_legal_mass", float("nan")):.1%} '
            f'dupIt={c.get("probe_dup_item_forbidden_valid_share", float("nan")):.1%} — syncing...'
        )
        run_colab(['download', '-s', session, f'/content/outputs/{arm}/{arm}_wandb_id.txt', str(local_arm_dir / f'{arm}_wandb_id.txt')], timeout=60, check=False)
        if data.get('best_epoch') == ep or ep == 0 or stop_reason in TERMINAL_REASONS:
            run_colab(['download', '-s', session, f'/content/outputs/{arm}/{arm}.pt', str(local_arm_dir / f'{arm}.pt')], timeout=300, check=False)
        if ep == 1 or ep % 3 == 0 or stop_reason in TERMINAL_REASONS:
            run_colab(['download', '-s', session, f'/content/outputs/{arm}/{arm}_resume.pt', str(local_arm_dir / f'{arm}_resume.pt')], timeout=420, check=False)
        if ep in matched_epochs:
            ep_dir = local_arm_dir / arm
            ep_dir.mkdir(parents=True, exist_ok=True)
            ep_name = f'{arm}_ep{ep:02d}.pt'
            run_colab(['download', '-s', session, f'/content/outputs/{arm}/{arm}/{ep_name}', str(ep_dir / ep_name)], timeout=300, check=False)
        if stop_reason in TERMINAL_REASONS:
            run_colab(['download', '-s', session, f'/content/outputs/{arm}/{arm}_final.pt', str(local_arm_dir / f'{arm}_final.pt')], timeout=300, check=False)
            for mep in sorted(matched_epochs):
                ep_dir = local_arm_dir / arm
                ep_dir.mkdir(parents=True, exist_ok=True)
                ep_name = f'{arm}_ep{mep:02d}.pt'
                if not (ep_dir / ep_name).exists():
                    run_colab(['download', '-s', session, f'/content/outputs/{arm}/{arm}/{ep_name}', str(ep_dir / ep_name)], timeout=300, check=False)
        sync_wandb_to_cloud(session, arm, local_arm_dir)
        log(f'[{arm}] local backup synced at ep {ep:02d}.')
        return ep, data
    return last_synced_ep, data


def run_remote_detached_and_wait(session: str, tag: str, cmd_list: list[str], log_remote: str) -> None:
    launch_py = f"""
import os, subprocess
from pathlib import Path
Path({log_remote!r}).parent.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PYTHONUNBUFFERED='1')
with open({log_remote!r}, 'w') as lf:
    p = subprocess.Popen({cmd_list!r}, cwd='/content/ettin_work/repo/code', env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
print('PID', p.pid, flush=True)
"""
    res = run_colab(['exec', '-s', session, '--timeout', '45'], stdin_text=launch_py, timeout=90)
    pid = res.stdout.strip().split()[-1]
    log(f'[{tag}] launched remote pid={pid}')
    while True:
        time.sleep(30)
        chk = run_colab(
            ['exec', '-s', session, '--timeout', '30'],
            stdin_text=(
                f"import pathlib\n"
                f"sp = pathlib.Path('/proc/{pid}/status')\n"
                f"alive = sp.exists() and ('State:\\tZ' not in sp.read_text(errors='ignore'))\n"
                f"lp = pathlib.Path({log_remote!r})\n"
                f"tail = lp.read_text(errors='ignore').splitlines()[-2:] if lp.exists() else []\n"
                f"print('ALIVE' if alive else 'DONE', ' | '.join(tail), flush=True)\n"
            ),
            timeout=60,
            check=False,
        )
        line = (chk.stdout.strip().splitlines() or [''])[-1]
        log(f'[{tag}] {line}')
        if line.startswith('DONE'):
            break


def run_stage2_on_gpu(session: str, arm: str) -> None:
    eval_dir_local = RUNS_ROOT / 'eval'
    eval_dir_local.mkdir(parents=True, exist_ok=True)
    stage2_remote = f'/content/outputs/eval/stage2_{arm}.json'
    stage2_local = eval_dir_local / f'stage2_{arm}.json'
    if stage2_local.exists():
        return
    run_remote_detached_and_wait(
        session,
        f'stage2:{arm}',
        [
            '/usr/bin/python3', '-u', '/content/ettin_work/repo/code/scripts/ettin_mdlm_eval.py',
            'stage2',
            '--checkpoint', f'/content/outputs/{arm}/{arm}.pt',
            '--table', '/content/ettin_work/results/lossdata84_foul_play_ridge_214k.npz',
            '--out', stage2_remote,
            '--device', 'cuda', '--amp-bf16',
            '--val-batch', '8', '--sample-batch', '8',
            '--showdown-dir', '/content/ettin_work/runtime/validator-913da36',
        ],
        f'/content/outputs/logs/stage2_{arm}.log',
    )
    run_colab(['download', '-s', session, stage2_remote, str(stage2_local)], timeout=120)
    s2 = json.loads(stage2_local.read_text())
    u256 = s2.get('unconstrained_256') or {}
    rate = (u256.get('first_try_legal') or {}).get('rate', 0.0)
    log(f'[{arm}] Stage 2 complete: first_try_legal={rate:.1%}, gate_a_passed={bool(u256.get("gate_a_passed"))}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', default='ettin17m_phase559')
    ap.add_argument('--arm', default='enc_mdlm_full_17m_phase_bundle')
    ap.add_argument(
        '--reader-name',
        default='All-global, 50/20/30 flat, constant 3e-4 WSD (enc_mdlm_full_17m_phase_bundle)',
    )
    ap.add_argument('--gpu', default='L4')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--micro-batch', type=int, default=32)
    ap.add_argument('--peak-lr', type=float, default=3e-4)
    ap.add_argument('--min-lr', type=float, default=None)
    ap.add_argument('--lr-schedule', default='wsd_constant')
    ap.add_argument('--warmup-steps', type=int, default=1000)
    ap.add_argument('--adam-beta2', type=float, default=0.98)
    ap.add_argument('--patience', type=int, default=0)
    ap.add_argument('--best-metric', default='val_unweighted_ce')
    ap.add_argument('--global-attn-every-n-layers', type=int, default=1)
    ap.add_argument('--mask-mix', default='0.5,0.2,0.3')
    ap.add_argument('--loss-weighting', default='uniform')
    ap.add_argument('--matched-epochs', default=DEFAULT_MATCHED_EPOCHS)
    ap.add_argument('--legality-steps', type=int, default=128)
    ap.add_argument('--init-from-checkpoint', default=None)
    ap.add_argument('--wandb-group', default='ettin-17m-phase-change-559')
    ap.add_argument('--max-active-sessions', type=int, default=2)
    ap.add_argument('--heartbeat-sec', type=int, default=240)
    args = ap.parse_args()

    matched_set = {int(x.strip()) for x in args.matched_epochs.split(',') if x.strip()}
    init_ckpt = Path(args.init_from_checkpoint) if args.init_from_checkpoint else None
    local_arm_dir = RUNS_ROOT / args.arm
    local_arm_dir.mkdir(parents=True, exist_ok=True)
    done_marker = local_arm_dir / 'SUPERVISOR_DONE'
    if done_marker.exists():
        log(f'[{args.arm}] already marked SUPERVISOR_DONE; exiting.')
        return

    last_synced_ep = -1
    log(
        f'Starting Colab supervisor for {args.arm} (session={args.session}, gpu={args.gpu}, '
        f'schedule={args.lr_schedule}, global_attn_n={args.global_attn_every_n_layers}, '
        f'mask_mix={args.mask_mix}, loss_weighting={args.loss_weighting})'
    )
    while True:
        try:
            remote_init_ckpt = ensure_session_and_setup(
                args.session,
                args.gpu,
                args.arm,
                local_arm_dir,
                global_attn_n=args.global_attn_every_n_layers,
                init_from_ckpt=init_ckpt,
                max_active_sessions=args.max_active_sessions,
            )
            launch_msg = launch_training_if_needed(args.session, args=args, remote_init_ckpt=remote_init_ckpt)
            log(f'[{args.arm}] launch check: {launch_msg}')

            while True:
                time.sleep(args.heartbeat_sec)
                if not session_exists(args.session):
                    log(f'[{args.arm}] Session {args.session!r} vanished — will re-provision and --resume!')
                    break
                running, hb_line = heartbeat(args.session, args.arm)
                log(f'[{args.arm}] heartbeat: {hb_line}')
                last_synced_ep, data = sync_epoch_files(args.session, args.arm, local_arm_dir, last_synced_ep, matched_set)
                stop_reason = (data or {}).get('stop_reason', 'running')
                if stop_reason in TERMINAL_REASONS:
                    log(f'[{args.arm}] TRAINING FINISHED ({stop_reason} at ep {data.get("stopped_epoch")}, best_ep={data.get("best_epoch")})!')
                    run_stage2_on_gpu(args.session, args.arm)
                    log(f'[{args.arm}] Stopping Colab session {args.session!r} to stop compute burn...')
                    run_colab(['stop', '-s', args.session], timeout=60, check=False)
                    done_marker.write_text(f'{stop_reason} ep={data.get("stopped_epoch")} best={data.get("best_epoch")}\n')
                    log(f'[{args.arm}] ALL COLAB WORK COMPLETE.')
                    return
                if not running:
                    log(f'[{args.arm}] Trainer not running and stop_reason={stop_reason!r} — re-checking launch...')
                    break
        except Exception as exc:
            log(f'[{args.arm}] supervisor error: {exc!r}; retrying in 60s...')
            time.sleep(60)


if __name__ == '__main__':
    main()
