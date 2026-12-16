"""Reusable self-healing Google Colab GPU supervisor for Ettin MDLM training & Stage 2 eval.

Replaces ad-hoc external scripts under `~/vgc-data/` and enforces both the `AGENTS.md`
Google Colab GPU memory utilization contract and the mandatory eye-read confirmation gate:
  - Exports `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on every CUDA subprocess.
  - Runs `ettin_mdlm_preflight.py --mode cuda-preflight --target-vram-frac 0.85` and validates
    cached receipts against `(gpu_name, scale, global_batch, legality_teams, guided_legality_mode, target_vram_frac)`.
  - Enforces the `AGENTS.md` eye-read gate: prints the 3 CUDA smoke decodes and stops the VM
    until launched with `--confirm-eye-read <12-char-preview-sha>`.
  - Passes preflight-tuned batches + `--vram-receipt` when the live GPU matches, or live
    `--auto-batch --target-vram-frac 0.85` if reconnected to a different GPU.
  - Uploads a local `--init-from-checkpoint` file to the VM (SHA-256 verified, re-uploaded after a VM recycle)
    and points the trainer at the uploaded copy, so one command can branch arms from a trunk checkpoint.
  - Uses a 3-state heartbeat (`running` / `stopped` / `unknown`) plus remote `ALREADY_RUNNING`
    guard, syncs every completed epoch's JSON, logs, best `.pt`, periodic `_resume.pt`,
    matched-epoch `.pt`, and offline `.wandb` files locally, uploads `_resume.pt` on VM recycle,
    waits for the trainer to exit before Stage 2, verifies every terminal artifact locally before
    stopping the VM, and never loops on a failed preflight.
  - With `--profile-args`, skips preflight, the eye-read gate, training and Stage 2, and instead runs
    `ettin_mdlm_profile.py` on the VM (CUDA, bf16 autocast), downloads its receipt, summary and log, and
    stops the VM whether the profiler succeeds or fails.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import shlex
import sys
import time
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from bundle_archive import read_bundle_manifest
from colab_transport import (
    ColabSession,
    SubprocessColabCli,
    log,
    mkdir_script,
    pull_offline_wandb,
    resolve_lock_file,
    sync_offline_wandb,
)
from ettin_mdlm_launch import EttinLaunch, TrainConfig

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
_REMOTE_CODE_DIR = '/content/ettin_work/repo/code'
PROFILE_EXIT_MARKER = 'PROFILE_EXIT_CODE='
PROFILE_OUTPUT_FILES: tuple[str, ...] = ('profile_receipt.json', 'profile_summary.md')
PROFILE_RESERVED_FLAGS: tuple[str, ...] = ('--device', '--table', '--out-dir')
PROFILE_TIMEOUT_SEC = 6 * 3600.0


class FatalSupervisorError(RuntimeError):
    """Non-retryable supervisor halt (failed preflight or pending manual eye-read gate)."""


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


def heartbeat(vm: ColabSession, arm: str) -> tuple[str, str]:
    """Return `(state, line)` where `state` is `'running'`, `'stopped'`, or `'unknown'`."""
    code = (
        "import subprocess\n"
        "gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader']).decode().strip()\n"
        f"ps = subprocess.check_output(['bash', '-c', 'ps aux | grep ettin_mdlm_train | grep {arm} | grep -v grep || true']).decode().strip()\n"
        "print('ALIVE', 'RUNNING' if ps else 'STOPPED', '| GPU:', gpu, flush=True)\n"
    )
    res = vm.exec_python(code, remote_timeout=30, timeout=60, check=False)
    if not res.ok:
        return 'unknown', f'heartbeat error rc={res.returncode}'
    line = res.last_line()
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
    vm: ColabSession,
    arm: str,
    run_stem: str,
    local_arm_dir: Path,
) -> None:
    for fname in (f'{run_stem}_resume.pt', f'{run_stem}.pt', f'{run_stem}.json', f'{run_stem}_wandb_id.txt'):
        fpath = local_arm_dir / fname
        if fpath.exists():
            vm.upload(fpath, f'/content/outputs/{arm}/{fname}')


def ensure_remote_resume_state(
    vm: ColabSession,
    arm: str,
    local_arm_dir: Path,
    *,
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
    res = vm.exec_python(probe_py, remote_timeout=30, timeout=60, check=True)
    out = res.stdout.strip()
    if 'SKIP_RUNNING' in out:
        return False
    kv = dict(tok.split('=', 1) for tok in out.split() if '=' in tok)
    trunk_ok = (not has_local_trunk) or (kv.get('has_resume') == '1' and int(kv.get('ep', -1)) >= local_ep)
    cd_ok = (not has_local_cd) or (kv.get('has_cd') == '1' and int(kv.get('cd_ep', -1)) >= local_cd_ep)
    if trunk_ok and cd_ok:
        return False
    log(f'[{arm}] Uploading local resume state (trunk ep {local_ep}, cooldown ep {local_cd_ep})...')
    vm.exec_python(mkdir_script(f'/content/outputs/{arm}', clean=False), remote_timeout=30, timeout=60, check=True)
    if has_local_trunk and not trunk_ok:
        _upload_arm_resume_files(vm, arm, arm, local_arm_dir)
    if has_local_cd and not cd_ok:
        _upload_arm_resume_files(vm, arm, cd_stem, local_arm_dir)
    log(f'[{arm}] Uploaded local resume state.')
    return True


def _remote_sha256(vm: ColabSession, remote_path: str) -> str | None:
    code = (
        "import hashlib\nfrom pathlib import Path\n"
        f"p = Path({remote_path!r})\n"
        "print('SHA256', hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else 'NONE', flush=True)\n"
    )
    line = vm.exec_python(code, remote_timeout=120, timeout=180, check=True).last_line()
    digest = line.split()[-1] if line.startswith('SHA256 ') else 'NONE'
    return None if digest == 'NONE' else digest


INIT_CHECKPOINT_UPLOAD_ATTEMPTS = 2


def ensure_remote_init_checkpoint(vm: ColabSession, local_path: Path, remote_path: str) -> bool:
    """Upload the local `--init-from-checkpoint` file unless the VM already holds an identical copy."""
    local_sha = hashlib.sha256(local_path.read_bytes()).hexdigest()
    if _remote_sha256(vm, remote_path) == local_sha:
        return False
    log(f'Uploading init checkpoint {local_path.name} to {remote_path}...')
    vm.exec_python(mkdir_script(str(PurePosixPath(remote_path).parent), clean=False), remote_timeout=30, timeout=60, check=True)
    remote_sha: str | None = None
    for _attempt in range(INIT_CHECKPOINT_UPLOAD_ATTEMPTS):
        vm.upload(local_path, remote_path)
        remote_sha = _remote_sha256(vm, remote_path)
        if remote_sha == local_sha:
            return True
    # Fatal, not retried by the main loop: each retry would re-upload the file on a billed GPU session.
    raise FatalSupervisorError(
        f'init checkpoint upload mismatch for {remote_path} after {INIT_CHECKPOINT_UPLOAD_ATTEMPTS} attempts: '
        f'{remote_sha} != {local_sha}'
    )


def resolve_init_checkpoint(launch: EttinLaunch) -> tuple[EttinLaunch, Path | None]:
    """Point `launch` at the VM copy of a local `--init-from-checkpoint` file; return the local file to upload."""
    init_path = launch.config.init_from_checkpoint
    if not init_path:
        return launch, None
    local_path = Path(init_path).expanduser().resolve()
    if not local_path.is_file() and str(init_path).startswith('/content/'):
        return launch, None  # already a VM path: pass it to the trainer unchanged, as before
    if not local_path.is_file():
        raise FatalSupervisorError(f'--init-from-checkpoint {init_path!r} is not a local file to upload')
    remote_cfg = launch.config.with_updates(init_from_checkpoint=launch.remote_init_checkpoint_path(local_path))
    return launch.with_updates(config=remote_cfg), local_path


def _local_stop_reason(json_local: Path) -> str:
    if not json_local.exists():
        return 'running'
    try:
        return str(json.loads(json_local.read_text()).get('stop_reason', 'running'))
    except Exception:
        return 'running'


def _sync_terminal_matched_checkpoints(
    vm: ColabSession,
    arm: str,
    local_arm_dir: Path,
    ep: int,
    matched_epochs: set[int],
) -> None:
    vm.download(f'/content/outputs/{arm}/{arm}_final.pt', local_arm_dir / f'{arm}_final.pt', required=True, timeout=300)
    for mep in sorted(m for m in matched_epochs if m <= ep):
        ep_name = f'{arm}_ep{mep:02d}.pt'
        dst = local_arm_dir / arm / ep_name
        if not dst.exists():
            vm.download(f'/content/outputs/{arm}/{arm}/{ep_name}', dst, required=True, timeout=300)


def _download_epoch_artifacts(
    vm: ColabSession,
    arm: str,
    local_arm_dir: Path,
    data: dict[str, Any],
    ep: int,
    matched_epochs: set[int],
    *,
    force_trunk_backup: bool,
    require_terminal: bool,
) -> None:
    vm.download(
        f'/content/outputs/{arm}/{arm}_wandb_id.txt', local_arm_dir / f'{arm}_wandb_id.txt',
        required=False, timeout=60,
    )
    if data.get('best_epoch') == ep or ep == 0 or force_trunk_backup:
        vm.download(
            f'/content/outputs/{arm}/{arm}.pt', local_arm_dir / f'{arm}.pt',
            required=force_trunk_backup, timeout=300,
        )
    if ep == 1 or ep % 3 == 0 or force_trunk_backup:
        vm.download(
            f'/content/outputs/{arm}/{arm}_resume.pt', local_arm_dir / f'{arm}_resume.pt',
            required=force_trunk_backup, timeout=420,
        )
    if ep in matched_epochs:
        ep_name = f'{arm}_ep{ep:02d}.pt'
        (local_arm_dir / arm).mkdir(parents=True, exist_ok=True)
        matched_local = local_arm_dir / arm / ep_name
        # A VM recycled after the last epoch never rewrites matched-epoch files; keep the copy already synced.
        if not (matched_local.is_file() and matched_local.stat().st_size > 0):
            vm.download(
                f'/content/outputs/{arm}/{arm}/{ep_name}', matched_local,
                required=require_terminal, timeout=300,
            )
    if require_terminal:
        _sync_terminal_matched_checkpoints(vm, arm, local_arm_dir, ep, matched_epochs)


def sync_epoch_files(
    vm: ColabSession,
    arm: str,
    local_arm_dir: Path,
    runs_root: Path,
    last_synced_ep: int,
    matched_epochs: set[int],
    *,
    require_terminal: bool = False,
) -> tuple[int, dict[str, Any] | None]:
    """Sync completed epoch outputs locally; guarantee verified terminal trunk backups before cooldown."""
    local_arm_dir.mkdir(parents=True, exist_ok=True)
    json_local = local_arm_dir / f'{arm}.json'
    json_tmp = local_arm_dir / f'{arm}.json.tmp'
    log_local = runs_root / f'{arm}.log'
    prev_stop_reason = _local_stop_reason(json_local)
    got_json = vm.download(
        f'/content/outputs/{arm}/{arm}.json', json_tmp, required=require_terminal, timeout=60,
    )
    vm.download(f'/content/outputs/logs/{arm}.log', log_local, required=False, timeout=60)
    if not got_json or not json_tmp.exists():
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

    _download_epoch_artifacts(
        vm, arm, local_arm_dir, data, ep, matched_epochs,
        force_trunk_backup=force_trunk_backup, require_terminal=require_terminal,
    )
    json_tmp.replace(json_local)
    sync_offline_wandb(
        pull_offline_wandb(vm, remote_root='/content/outputs/wandb', local_root=local_arm_dir / 'wandb_sync'),
    )
    best_ill = data.get('best_illegal_share')
    best_note = f', best_ep={data.get("best_epoch")}' + (f' best_illegal={float(best_ill):.1%}' if best_ill is not None else '')
    log(f'[{arm}] local backup synced at ep {ep:02d} (stop_reason={stop_reason}{best_note}).')
    return ep, data


def _wait_trainer_exit(
    vm: ColabSession,
    arm: str,
    *,
    poll_sec: float = 15.0,
    timeout_sec: float = 600.0,
) -> None:
    """Wait until the remote trainer exits so `_final.pt` is written and GPU VRAM is freed."""
    deadline = time.monotonic() + float(timeout_sec)
    while True:
        state, line = heartbeat(vm, arm)
        if state == 'stopped':
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f'[{arm}] trainer still {state!r} after {timeout_sec:.0f}s: {line}')
        time.sleep(poll_sec)


def _ensure_remote_setup(
    vm: ColabSession,
    gpu: str,
    bundle_local: Path,
    *,
    max_active: int,
    expected_bundle_sha256: str | None = None,
) -> str:
    vm.provision([gpu], max_active=max_active, new_timeout=180)
    chk = vm.exec_python(
        (
            "import importlib.metadata, json, torch; from pathlib import Path\n"
            f"exp_sha = {expected_bundle_sha256!r}\n"
            "mpath = Path('/content/ettin_work/repo/bundle_manifest.json')\n"
            "rem_sha = json.loads(mpath.read_text()).get('bundle_sha256') if mpath.exists() else None\n"
            "sha_ok = (exp_sha is None) or (rem_sha == exp_sha)\n"
            "ok = Path('/content/ettin_work/repo/code/scripts/ettin_mdlm_train.py').exists() "
            "and Path('/content/ettin_work/repo/code/scripts/ettin_mdlm_eval.py').exists() "
            "and importlib.metadata.version('transformers') == '5.27.0' and sha_ok\n"
            "print(('READY' if ok else 'NOT_READY') + '|' + torch.cuda.get_device_name(0), flush=True)"
        ),
        remote_timeout=30,
        timeout=60,
        check=True,
    )
    line = chk.last_line() or 'NOT_READY|unknown'
    ready_flag, gpu_name = [*line.split('|', 1), 'unknown'][:2]
    if ready_flag == 'READY':
        return gpu_name
    log(f'Uploading bundle {bundle_local.name} and setting up Colab VM ({gpu_name})...')
    vm.upload(bundle_local, f'/content/{bundle_local.name}')
    setup_py = f"""
import importlib.metadata, importlib.util, shutil, subprocess, sys, tarfile, torch
from pathlib import Path
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
if shutil.which('node') is None:
    subprocess.check_call(['apt-get', '-qq', 'update'])
    subprocess.check_call(['apt-get', '-qq', 'install', '-y', 'nodejs'])
if (
    importlib.metadata.version('transformers') != '5.27.0'
    or importlib.util.find_spec('jaxtyping') is None
    or importlib.util.find_spec('beartype') is None
):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.27.0', 'jaxtyping>=0.3.11', 'beartype>=0.23', 'wandb'])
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
    res = vm.exec_python(setup_py, remote_timeout=180, timeout=240, check=True)
    if 'SETUP_OK|' not in res.stdout:
        raise RuntimeError(f'Remote setup failed:\n{res.stdout}\n{res.stderr}')
    return res.last_line().split('|', 1)[1]


def _run_fresh_preflight(
    vm: ColabSession,
    launch: EttinLaunch,
    local_receipt: Path,
) -> dict[str, Any]:
    remote_receipt = launch.preflight_receipt_path
    vm.exec_python(
        f"from pathlib import Path\nPath({remote_receipt!r}).unlink(missing_ok=True)\n",
        remote_timeout=30, timeout=60, check=False,
    )
    cmd = launch.preflight_cmd()
    log_remote = launch.log_path(f'cuda_preflight_{launch.config.scale}')
    launched = vm.launch_detached(
        cmd, log_path=log_remote, cwd=_REMOTE_CODE_DIR, env=launch.cuda_env(wandb_mode='offline'),
    )
    assert launched.pid is not None
    vm.wait_pid(launched.pid, log_path=log_remote, label=f'preflight:{launch.config.scale}', timeout_sec=3600.0)
    try:
        vm.download(remote_receipt, local_receipt, required=True, timeout=120)
        return json.loads(local_receipt.read_text())
    except Exception as exc:
        vm.stop()
        raise FatalSupervisorError(
            f'CUDA preflight did not produce a valid receipt ({exc}); stopped Colab VM {vm.name!r}.'
        ) from exc


def _ensure_preflight(
    vm: ColabSession,
    launch: EttinLaunch,
    runs_root: Path,
    *,
    gpu_name: str,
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
        vm.upload(local_receipt, remote_receipt)
        receipt = cached
    else:
        receipt = _run_fresh_preflight(vm, launch, local_receipt)
    status = launch.check_receipt(receipt, gpu_name=gpu_name, bundle_sha256=bundle_sha256)
    if not status.valid:
        vm.stop()
        raise FatalSupervisorError(
            f'CUDA preflight FAILED ({local_receipt}: {"; ".join(status.reasons)}); stopped Colab VM {vm.name!r}.'
        )
    return receipt, remote_receipt


def _enforce_eye_read_gate(
    vm: ColabSession,
    launch: EttinLaunch,
    receipt: dict[str, Any],
    confirm_token: str | None,
) -> None:
    digest = launch.check_receipt(receipt).preview_digest
    if confirm_token and confirm_token.strip() == digest:
        return
    log('--- Mandatory CUDA eye-read previews (AGENTS.md) ---')
    for idx, prev in enumerate(receipt.get('sample_previews') or (), start=1):
        sp = (prev.get('emitted_special_tokens') or {}).get('slot_special_counts')
        raw = (prev.get('raw_text') or prev.get('text') or '').replace('\n', ' ')
        log(f'  [{idx}] ask={prev.get("ask")} legal={prev.get("legal")} slot_special={sp} raw={raw[:200]}')
    vm.stop()
    raise FatalSupervisorError(
        f'Eye-read confirmation required before paid training (AGENTS.md). '
        f'Stopped Colab VM {vm.name!r}. Inspect the previews above and relaunch with --confirm-eye-read {digest}'
    )


def _sync_cooldown_files(
    vm: ColabSession,
    arm: str,
    local_arm_dir: Path,
    *,
    cooldown_arm: str | None = None,
    require_terminal: bool = False,
) -> dict[str, Any] | None:
    cd_stem = cooldown_arm or f'{arm}_cooldown'
    json_local = local_arm_dir / f'{cd_stem}.json'
    json_tmp = local_arm_dir / f'{cd_stem}.json.tmp'
    prev_ep = _local_last_epoch(local_arm_dir, cd_stem)
    got_json = vm.download(
        f'/content/outputs/{arm}/{cd_stem}.json', json_tmp, required=require_terminal, timeout=60,
    )
    if not got_json or not json_tmp.exists():
        json_tmp.unlink(missing_ok=True)
        return None
    cd_data = json.loads(json_tmp.read_text())
    cd_ep = int(cd_data.get('stopped_epoch', -1))
    if not (cd_ep > prev_ep or require_terminal):
        json_tmp.unlink(missing_ok=True)
        return cd_data
    vm.download(
        f'/content/outputs/{arm}/{cd_stem}_wandb_id.txt', local_arm_dir / f'{cd_stem}_wandb_id.txt',
        required=False, timeout=60,
    )
    pt_ok = vm.download(
        f'/content/outputs/{arm}/{cd_stem}.pt', local_arm_dir / f'{cd_stem}.pt',
        required=require_terminal, timeout=300,
    )
    res_ok = vm.download(
        f'/content/outputs/{arm}/{cd_stem}_resume.pt', local_arm_dir / f'{cd_stem}_resume.pt',
        required=require_terminal, timeout=420,
    )
    if require_terminal:
        vm.download(
            f'/content/outputs/{arm}/{cd_stem}_final.pt', local_arm_dir / f'{cd_stem}_final.pt',
            required=True, timeout=300,
        )
    if pt_ok and res_ok:
        json_tmp.replace(json_local)
    else:
        json_tmp.unlink(missing_ok=True)
        log(f'[{cd_stem}] cooldown checkpoint download incomplete at ep {cd_ep:02d} (pt_ok={pt_ok}, resume_ok={res_ok}); will retry.')
        return cd_data
    sync_offline_wandb(
        pull_offline_wandb(vm, remote_root='/content/outputs/wandb', local_root=local_arm_dir / 'wandb_sync'),
    )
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
    vm: ColabSession,
    launch: EttinLaunch,
    runs_root: Path,
    *,
    checkpoint_name: str | None = None,
    extra_args: Sequence[str] = (),
) -> Path:
    ckpt_file = checkpoint_name or f'{launch.arm}.pt'
    out_stem = Path(ckpt_file).stem
    s2_cmd = launch.stage2_cmd(checkpoint_name=ckpt_file, extra_args=extra_args)
    s2_log = launch.log_path(f'stage2_{out_stem}')
    launched = vm.launch_detached(
        s2_cmd, log_path=s2_log, cwd=_REMOTE_CODE_DIR, env=launch.cuda_env(wandb_mode='offline'),
    )
    assert launched.pid is not None
    vm.wait_pid(launched.pid, log_path=s2_log, label=f'stage2:{out_stem}', timeout_sec=7200.0)
    s2_local = runs_root / f'stage2_{out_stem}.json'
    vm.download(launch.stage2_out_path(out_stem), s2_local, required=True, timeout=120)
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
    p.add_argument('--lock-file', default=str(resolve_lock_file()), help='Shared flock file serializing Colab CLI calls')
    p.add_argument('--max-active-sessions', type=int, default=2)
    p.add_argument('--heartbeat-sec', type=float, default=240.0)
    p.add_argument('--skip-stage2', action='store_true')
    p.add_argument(
        '--stage2-checkpoint', default='best', choices=('best', 'final'),
        help='Checkpoint Stage 2 scores: the selected best EMA checkpoint, or the EMA at the last epoch '
             '(<arm>_final.pt), which compares arms at the same step count',
    )
    p.add_argument(
        '--stage2-args', default=None,
        help='Extra ettin_mdlm_eval.py stage2 flags as one quoted string, appended last so they override the '
             'defaults (e.g. "--n-teams 2048 --ask n/a --guidance 1.0")',
    )
    p.add_argument(
        '--profile-args', default=None,
        help='Run ettin_mdlm_profile.py with these flags (one quoted string, e.g. "--phases none '
        '--weights-mode-sweep"; use --profile-args=--flag for a single flag) instead of preflight, '
        'training and Stage 2. The supervisor sets --device, --table and --out-dir, downloads the '
        'receipt, summary and log into <runs-root>/<arm>/, and stops the VM.',
    )
    return p


def parse_profile_args(raw: str) -> list[str]:
    """Split `--profile-args` into profiler flags, refusing the flags the supervisor sets itself."""
    tokens = shlex.split(raw)
    reserved = [tok for tok in tokens if tok.split('=', 1)[0] in PROFILE_RESERVED_FLAGS]
    if reserved:
        raise FatalSupervisorError(f'--profile-args must not set {reserved}; the supervisor sets {PROFILE_RESERVED_FLAGS}')
    return tokens


def profile_cmd(launch: EttinLaunch, profile_tokens: Sequence[str]) -> list[str]:
    """Render the remote `ettin_mdlm_profile.py` command writing into this arm's VM output directory."""
    cmd = [
        launch.python_bin, '-u', f'{launch.repo_code_dir}/scripts/ettin_mdlm_profile.py',
        '--device', launch.device,
    ]
    if launch.amp_bf16:
        cmd.append('--amp-bf16')
    cmd.extend(['--table', launch.table_path, '--out-dir', launch.arm_out_dir, *profile_tokens])
    return cmd


def profile_shell_cmd(cmd: Sequence[str]) -> list[str]:
    """Wrap `cmd` in bash so its exit code lands in the log as `PROFILE_EXIT_CODE=<n>`."""
    return ['bash', '-c', f'{shlex.join(cmd)}; echo "{PROFILE_EXIT_MARKER}$?"']


def profile_guard_pattern(launch: EttinLaunch) -> str:
    return f'ettin_mdlm_profile.*{re.escape(launch.arm_out_dir)}'


def parse_profile_exit_code(log_tail: str) -> int | None:
    """Return the last `PROFILE_EXIT_CODE=<n>` in `log_tail`, or `None` when the wrapper never finished."""
    codes = re.findall(rf'{PROFILE_EXIT_MARKER}(\d+)', log_tail)
    return int(codes[-1]) if codes else None


def _profile_prepare_script(launch: EttinLaunch) -> str:
    """Remote snippet: report a running profiler, a finished one, or wipe the output directory for a fresh launch."""
    out_dir, log_remote = launch.arm_out_dir, launch.log_path()
    exit_code_regex = PROFILE_EXIT_MARKER + r'(\d+)'
    return (
        'import re, shutil, subprocess\n'
        'from pathlib import Path\n'
        "ps = subprocess.check_output(['ps', '-eo', 'pid=,args='], text=True)\n"
        f'matches = [ln.strip() for ln in ps.splitlines() if re.search({profile_guard_pattern(launch)!r}, ln)]\n'
        f'out, lp = Path({out_dir!r}), Path({log_remote!r})\n'
        "tail = lp.read_text(errors='ignore')[-4000:] if lp.exists() else ''\n"
        f'codes = re.findall({exit_code_regex!r}, tail)\n'
        'if matches:\n'
        "    print('PROFILE_RUNNING', matches[0].split()[0], flush=True)\n"
        f"elif codes and codes[-1] == '0' and (out / {PROFILE_OUTPUT_FILES[0]!r}).exists():\n"
        "    print('PROFILE_FINISHED', flush=True)\n"
        'else:\n'
        '    shutil.rmtree(out, ignore_errors=True)\n'
        '    out.mkdir(parents=True, exist_ok=True)\n'
        "    print('PROFILE_CLEAN', flush=True)\n"
    )


def _remote_log_tail(vm: ColabSession, log_remote: str, *, chars: int = 4000) -> str:
    res = vm.exec_python(
        (
            f"from pathlib import Path\n"
            f"p = Path({log_remote!r})\n"
            f"print(p.read_text(errors='ignore')[-{int(chars)}:] if p.exists() else '', end='', flush=True)\n"
        ),
        remote_timeout=30,
        timeout=60,
        check=False,
    )
    return res.stdout


def run_remote_profile(
    vm: ColabSession,
    launch: EttinLaunch,
    profile_tokens: Sequence[str],
    runs_root: Path,
    *,
    gpu_name: str,
) -> Path:
    """Run `ettin_mdlm_profile.py` on a set-up VM, download its outputs, mark done, and stop the VM.

    Re-attaches to a profiler that is still running and skips the relaunch when a finished run's receipt
    is still on the VM, so a retry after a download error does not repeat the run.
    """
    arm = launch.arm
    local_arm_dir = runs_root / arm
    log_remote = launch.log_path()
    state_line = vm.exec_python(_profile_prepare_script(launch), remote_timeout=60, timeout=120, check=True).last_line()
    if state_line.startswith('PROFILE_RUNNING'):
        pid: str | None = state_line.split()[1]
        log(f'[{arm}] re-attaching to running profiler pid={pid}.')
    elif state_line.startswith('PROFILE_FINISHED'):
        pid = None
        log(f'[{arm}] profiler already finished on the VM; downloading outputs.')
    elif state_line.startswith('PROFILE_CLEAN'):
        cmd = profile_cmd(launch, profile_tokens)
        log(f'[{arm}] launching profiler on {gpu_name}: {shlex.join(cmd)}')
        launched = vm.launch_detached(
            profile_shell_cmd(cmd), log_path=log_remote, cwd=_REMOTE_CODE_DIR,
            env=launch.cuda_env(wandb_mode='offline'),
            guard_pattern=profile_guard_pattern(launch), append=False,
        )
        pid = launched.pid or (launched.already_running or '').split()[0]
    else:
        raise RuntimeError(f'[{arm}] unexpected profiler state probe output: {state_line!r}')
    if pid is not None:
        try:
            vm.wait_pid(pid, log_path=log_remote, label=f'profile:{arm}', timeout_sec=PROFILE_TIMEOUT_SEC)
        except TimeoutError as exc:
            vm.stop()
            raise FatalSupervisorError(f'[{arm}] profiler timed out ({exc}); stopped Colab VM {vm.name!r}.') from exc
    tail = _remote_log_tail(vm, log_remote)
    local_log = runs_root / f'{arm}.log'
    vm.download(log_remote, local_log, required=False, timeout=120)
    exit_code = parse_profile_exit_code(tail)
    if exit_code is None and local_log.is_file():
        # The tail call's output can be a Colab CLI notice instead of the log; the downloaded log is authoritative.
        local_text = local_log.read_text(errors='replace')
        exit_code = parse_profile_exit_code(local_text)
        if exit_code is not None:
            tail = local_text
    if exit_code != 0:
        vm.stop()
        raise FatalSupervisorError(
            f'[{arm}] profiler exited with code {exit_code}; stopped Colab VM {vm.name!r}. Log tail:\n{tail[-2000:]}'
        )
    for name in PROFILE_OUTPUT_FILES:
        vm.download(f'{launch.arm_out_dir}/{name}', local_arm_dir / name, required=True, timeout=180)
    receipt = json.loads((local_arm_dir / PROFILE_OUTPUT_FILES[0]).read_text())
    vm.stop()
    (local_arm_dir / 'SUPERVISOR_DONE').write_text(
        f'profile exit=0 gpu={gpu_name} weights_mode_rows={len(receipt.get("weights_mode_sweep") or ())}\n'
    )
    log(f'[{arm}] PROFILE COMPLETE ({local_arm_dir}) and Colab VM stopped.')
    return local_arm_dir


def _finish_terminal_run(
    vm: ColabSession,
    launch: EttinLaunch,
    args: argparse.Namespace,
    local_arm_dir: Path,
    runs_root: Path,
    last_synced_ep: int,
    matched_set: set[int],
) -> dict[str, Any]:
    arm = launch.arm
    _wait_trainer_exit(vm, arm)
    _, final_data = sync_epoch_files(
        vm, arm, local_arm_dir, runs_root, last_synced_ep, matched_set, require_terminal=True,
    )
    if not final_data:
        raise RuntimeError(f'[{arm}] terminal run JSON missing after trainer exit')
    deliverable_ckpt = f'{arm}.pt'
    if int(launch.config.cooldown_epochs) > 0:
        cd_arm = launch.cooldown_arm
        cd_data = _sync_cooldown_files(
            vm, arm, local_arm_dir, cooldown_arm=cd_arm, require_terminal=True,
        )
        if not cd_data or str(cd_data.get('stop_reason', '')) not in TERMINAL_REASONS:
            raise RuntimeError(f'[{arm}] WSD cooldown did not finish cleanly')
        deliverable_ckpt = f'{cd_arm}.pt'
    if not args.skip_stage2:
        if args.stage2_checkpoint == 'final':
            deliverable_ckpt = f'{Path(deliverable_ckpt).stem}_final.pt'
        _run_verified_stage2(
            vm, launch, runs_root, checkpoint_name=deliverable_ckpt,
            extra_args=shlex.split(args.stage2_args) if args.stage2_args else (),
        )
    vm.stop()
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


def _check_fatal_remote_log(vm: ColabSession, arm: str, *, log_remote: str) -> None:
    res = vm.exec_python(
        (
            f"from pathlib import Path\n"
            f"p = Path({log_remote!r})\n"
            f"print(p.read_text()[-4000:] if p.exists() else '', end='', flush=True)\n"
        ),
        remote_timeout=30,
        timeout=60,
        check=False,
    )
    matched = detect_fatal_trainer_error(res.stdout)
    if matched is not None:
        vm.stop()
        raise FatalSupervisorError(
            f'[{arm}] trainer exited with non-retryable error ({matched!r}); stopped Colab VM {vm.name!r}.'
        )


def _monitor_training_loop(
    vm: ColabSession,
    launch: EttinLaunch,
    args: argparse.Namespace,
    local_arm_dir: Path,
    runs_root: Path,
    last_synced_ep: int,
    matched_set: set[int],
) -> tuple[bool, int]:
    arm = launch.arm
    unknown_streak = 0
    while True:
        time.sleep(args.heartbeat_sec)
        state, hb_line = heartbeat(vm, arm)
        log(f'[{arm}] heartbeat ({state}): {hb_line}')
        if state == 'unknown':
            unknown_streak += 1
            if unknown_streak >= 3:
                return False, last_synced_ep
            continue
        unknown_streak = 0
        last_synced_ep, data = sync_epoch_files(
            vm, arm, local_arm_dir, runs_root, last_synced_ep, matched_set,
        )
        if int(launch.config.cooldown_epochs) > 0 and str((data or {}).get('stop_reason', 'running')) in TERMINAL_REASONS:
            _sync_cooldown_files(
                vm, arm, local_arm_dir, cooldown_arm=launch.cooldown_arm, require_terminal=False,
            )
        fatal_reason = _detect_fatal_stop_reason(data)
        if fatal_reason is not None:
            vm.stop()
            raise FatalSupervisorError(
                f'[{arm}] trainer halted with non-retryable stop_reason={fatal_reason!r}; stopped Colab VM {vm.name!r}.'
            )
        if _is_run_terminal(data, cooldown_epochs=launch.config.cooldown_epochs):
            _finish_terminal_run(vm, launch, args, local_arm_dir, runs_root, last_synced_ep, matched_set)
            return True, last_synced_ep
        if state == 'stopped':
            _check_fatal_remote_log(vm, arm, log_remote=launch.log_path())
            return False, last_synced_ep


def _build_train_cmd(
    launch: EttinLaunch,
    receipt: dict[str, Any],
    gpu_name: str,
    remote_receipt: str,
    bundle_sha256: str | None,
) -> list[str]:
    if launch.micro_batch_override > 0:
        status = launch.check_receipt(receipt, gpu_name=gpu_name, bundle_sha256=bundle_sha256)
        log(f'[{launch.arm}] {status.batch_summary}')
    return launch.train_cmd(
        preflight_receipt=receipt,
        live_gpu_name=gpu_name,
        receipt_path=remote_receipt,
        bundle_sha256=bundle_sha256,
        require_valid_receipt=True,
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    profile_tokens = parse_profile_args(args.profile_args) if args.profile_args is not None else None
    launch = EttinLaunch.for_colab_vm(
        TrainConfig.from_args(args), wandb_group=args.wandb_group, micro_batch_override=args.micro_batch,
    )
    launch, local_init_checkpoint = resolve_init_checkpoint(launch)
    arm = launch.arm
    runs_root = Path(args.runs_root)
    local_arm_dir = runs_root / arm
    local_arm_dir.mkdir(parents=True, exist_ok=True)
    vm = ColabSession(args.session, SubprocessColabCli(lock_file=Path(args.lock_file)))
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
                vm, args.gpu, bundle_path,
                max_active=args.max_active_sessions,
                expected_bundle_sha256=bundle_sha256,
            )
            if profile_tokens is not None:
                run_remote_profile(vm, launch, profile_tokens, runs_root, gpu_name=gpu_name)
                return
            receipt, remote_receipt = _ensure_preflight(
                vm, launch, runs_root, gpu_name=gpu_name, bundle_sha256=bundle_sha256,
            )
            _enforce_eye_read_gate(vm, launch, receipt, args.confirm_eye_read)
            if local_init_checkpoint is not None:
                ensure_remote_init_checkpoint(vm, local_init_checkpoint, str(launch.config.init_from_checkpoint))
            ensure_remote_resume_state(
                vm, arm, local_arm_dir,
                cooldown_epochs=launch.config.cooldown_epochs,
                cooldown_arm=launch.cooldown_arm,
            )
            state, hb_line = heartbeat(vm, arm)
            if state == 'unknown':
                raise RuntimeError(f'[{arm}] refusing to launch trainer on unknown heartbeat: {hb_line}')
            if state == 'stopped':
                cmd = _build_train_cmd(launch, receipt, gpu_name, remote_receipt, bundle_sha256)
                launched = vm.launch_detached(
                    cmd, log_path=launch.log_path(), cwd=_REMOTE_CODE_DIR,
                    env=launch.cuda_env(wandb_mode='offline'),
                    guard_pattern=f'ettin_mdlm_train.*{arm}',
                )
                log(f'[{arm}] launch check: {launched.stdout}')

            done, last_synced_ep = _monitor_training_loop(
                vm, launch, args, local_arm_dir, runs_root, last_synced_ep, matched_set,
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
