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

import cuda_vram_autotune as vram_tune
import ettin_mdlm_data as edata
import ettin_mdlm_sample as esample
import lr_schedule84 as lr_sched
from early_stopping import BEST_METRICS, STOP_METRICS

COLAB_BIN = os.environ.get('COLAB_CLI_BIN', '/Users/ramiismael/.local/bin/colab')
WANDB_BIN = os.environ.get('WANDB_CLI_BIN', '/tmp/vgc-pilot/.venv/bin/wandb')
DEFAULT_ALLOC_CONF = 'expandable_segments:True'
TERMINAL_REASONS = frozenset({'early_stopping', 'epoch_cap'})
FATAL_TRAINER_MARKERS: tuple[str, ...] = (
    'provenance mismatch',
    'ordering bias',
    'unrecognized arguments',
    'validation ordering mismatch',
    'missing config metadata',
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


def remote_cuda_env(*, wandb_dir: str = '/content/outputs/wandb', wandb_mode: str = 'offline') -> dict[str, str]:
    """Environment overrides required on every Colab CUDA subprocess."""
    return {
        'PYTHONUNBUFFERED': '1',
        'WANDB_DIR': wandb_dir,
        'WANDB_MODE': wandb_mode,
        'PYTORCH_CUDA_ALLOC_CONF': DEFAULT_ALLOC_CONF,
    }


def eye_read_preview_digest(receipt: dict[str, Any]) -> str:
    """Stable 12-char SHA-256 digest of a preflight receipt's eye-read `sample_previews`."""
    previews = receipt.get('sample_previews') or []
    blob = json.dumps(previews, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(blob).hexdigest()[:12]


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


def _receipt_ordering_and_bundle_ok(receipt: dict[str, Any], bundle_sha256: str | None) -> bool:
    ord_chk = receipt.get('ordering_bias_check')
    if not isinstance(ord_chk, dict) or ord_chk.get('passed') is not True:
        return False
    return bundle_sha256 is None or receipt.get('bundle_sha256') == bundle_sha256


def preflight_receipt_matches(
    receipt: dict[str, Any],
    *,
    gpu_name: str,
    global_batch: int,
    legality_teams: int,
    target_vram_frac: float,
    bundle_sha256: str | None = None,
    global_attn_every_n_layers: int | None = None,
) -> bool:
    """True only when a cached preflight receipt passed on the same GPU, bundle, ordering audit, and tuning settings."""
    if receipt.get('passed') is not True or receipt.get('gpu_name') != gpu_name:
        return False
    if not _receipt_ordering_and_bundle_ok(receipt, bundle_sha256):
        return False
    if global_attn_every_n_layers is not None:
        if receipt.get('global_attn_every_n_layers') != int(global_attn_every_n_layers):
            return False
    rec = receipt.get('recommended_batches')
    if not isinstance(rec, dict) or rec.get('passed') is not True:
        return False
    if int(rec.get('global_batch', -1)) != int(global_batch):
        return False
    if abs(float(rec.get('target_vram_frac', -1.0)) - float(target_vram_frac)) > 1e-6:
        return False
    leg_probes = (rec.get('probes') or {}).get('legality_batch') or []
    if leg_probes and max(int(r['batch_size']) for r in leg_probes) > int(legality_teams):
        return False
    return int(rec.get('legality_batch', 0)) <= int(legality_teams)


def build_preflight_cmd(
    *,
    scale: str,
    target_vram_frac: float = vram_tune.DEFAULT_TARGET_VRAM_FRAC,
    global_batch: int = 128,
    legality_teams: int = 64,
    global_attn_every_n_layers: int | None = None,
    python_bin: str = '/usr/bin/python3',
) -> list[str]:
    cmd = [
        python_bin, '-u', '/content/ettin_work/repo/code/scripts/ettin_mdlm_preflight.py',
        '--mode', 'cuda-preflight',
        '--scale', scale,
        '--table', '/content/ettin_work/results/lossdata84_foul_play_ridge_214k.npz',
        '--out-dir', '/content/outputs',
        '--global-batch', str(int(global_batch)),
        '--legality-teams', str(int(legality_teams)),
        '--target-vram-frac', str(float(target_vram_frac)),
        '--showdown-dir', '/content/ettin_work/runtime/validator-913da36',
    ]
    if global_attn_every_n_layers is not None:
        cmd.extend(['--global-attn-every-n-layers', str(int(global_attn_every_n_layers))])
    return cmd


def _optional_selection_flags(
    *,
    best_metric: str | None,
    stop_metric: str | None,
    unguided_legality_teams: int | None,
) -> list[str]:
    flags: list[str] = []
    if best_metric is not None:
        flags.extend(['--best-metric', str(best_metric)])
    if stop_metric is not None:
        flags.extend(['--stop-metric', str(stop_metric)])
    if unguided_legality_teams is not None:
        if int(unguided_legality_teams) < 0:
            raise ValueError(f'unguided_legality_teams must be >= 0, got {unguided_legality_teams}')
        flags.extend(['--unguided-legality-teams', str(int(unguided_legality_teams))])
    return flags


def _resolve_min_lr(lr_schedule: str, peak_lr: float, min_lr: float | None) -> float:
    if min_lr is not None:
        return float(min_lr)
    if lr_schedule in ('wsd_sqrt', 'cosine'):
        return 0.0
    if lr_schedule == 'wsd_constant':
        return float(peak_lr)
    return float(peak_lr) * 0.1


def _optional_schedule_and_cooldown_flags(
    *,
    lr_schedule: str,
    adam_beta2: float,
    global_attn_every_n_layers: int | None,
    cooldown_epochs: int,
    cooldown_beta2: float,
) -> list[str]:
    flags = [
        '--lr-schedule', str(lr_schedule),
        '--adam-beta2', str(float(adam_beta2)),
    ]
    if global_attn_every_n_layers is not None:
        flags.extend(['--global-attn-every-n-layers', str(int(global_attn_every_n_layers))])
    if int(cooldown_epochs) > 0:
        flags.extend([
            '--cooldown-epochs', str(int(cooldown_epochs)),
            '--cooldown-beta2', str(float(cooldown_beta2)),
        ])
    return flags


def build_train_cmd(
    *,
    scale: str,
    init_mode: str,
    arm: str,
    reader_name: str = '',
    epochs: int = 80,
    global_batch: int = 128,
    peak_lr: float | None = None,
    min_lr: float | None = None,
    lr_schedule: str = 'gidd_cosine',
    adam_beta2: float = 0.98,
    global_attn_every_n_layers: int | None = None,
    cooldown_epochs: int = 0,
    cooldown_beta2: float = 0.99,
    warmup_steps: int = 1000,
    patience: int = 3,
    best_metric: str | None = None,
    stop_metric: str | None = None,
    seed: int = 0,
    legality_teams: int = 64,
    legality_steps: int = esample.DEFAULT_STEPS,
    unguided_legality_teams: int | None = None,
    wandb_group: str | None = None,
    target_vram_frac: float = vram_tune.DEFAULT_TARGET_VRAM_FRAC,
    preflight_receipt: dict[str, Any] | None = None,
    live_gpu_name: str | None = None,
    remote_receipt_path: str | None = None,
    shuffle_moves: bool = True,
    val_shuffle_slots: bool = True,
    python_bin: str = '/usr/bin/python3',
) -> list[str]:
    """Build the remote `ettin_mdlm_train.py` command using preflight batches or live `--auto-batch`."""
    selection_flags = _optional_selection_flags(
        best_metric=best_metric,
        stop_metric=stop_metric,
        unguided_legality_teams=unguided_legality_teams,
    )
    sched_flags = _optional_schedule_and_cooldown_flags(
        lr_schedule=lr_schedule,
        adam_beta2=adam_beta2,
        global_attn_every_n_layers=global_attn_every_n_layers,
        cooldown_epochs=cooldown_epochs,
        cooldown_beta2=cooldown_beta2,
    )
    spec = edata.ETTIN_SCALES[scale]
    eff_peak_lr = spec.peak_lr if peak_lr is None else float(peak_lr)
    eff_min_lr = _resolve_min_lr(lr_schedule, eff_peak_lr, min_lr)
    reader_flags = ['--reader-name', reader_name.strip()] if reader_name.strip() else []
    cmd = [
        python_bin, '-u', '/content/ettin_work/repo/code/scripts/ettin_mdlm_train.py',
        '--scale', scale,
        '--init-mode', init_mode,
        '--run-name', arm,
        *reader_flags,
        '--table', '/content/ettin_work/results/lossdata84_foul_play_ridge_214k.npz',
        '--out-dir', f'/content/outputs/{arm}',
        '--epochs', str(int(epochs)),
        '--global-batch', str(int(global_batch)),
        '--peak-lr', str(eff_peak_lr),
        '--min-lr', str(eff_min_lr),
        '--warmup-steps', str(int(warmup_steps)),
        '--patience', str(int(patience)),
        *sched_flags,
        '--shuffle-moves' if shuffle_moves else '--no-shuffle-moves',
        '--val-shuffle-slots' if val_shuffle_slots else '--no-val-shuffle-slots',
        '--seed', str(int(seed)),
        '--device', 'cuda',
        '--amp-bf16',
        '--legality-teams', str(int(legality_teams)),
        '--legality-steps', str(int(legality_steps)),
        *selection_flags,
        '--showdown-dir', '/content/ettin_work/runtime/validator-913da36',
        '--wandb-group', wandb_group or f'ettin-{scale}-mdlm',
        '--resume',
    ]
    rec = (preflight_receipt or {}).get('recommended_batches') or {}
    same_gpu = bool(rec and live_gpu_name and (preflight_receipt or {}).get('gpu_name') == live_gpu_name)
    if same_gpu and all(k in rec for k in ('micro_batch', 'val_batch', 'legality_batch')):
        cmd.extend([
            '--micro-batch', str(int(rec['micro_batch'])),
            '--val-batch', str(int(rec['val_batch'])),
            '--legality-batch', str(int(rec['legality_batch'])),
            '--no-auto-batch',
        ])
        if remote_receipt_path:
            cmd.extend(['--vram-receipt', remote_receipt_path])
    else:
        cmd.extend(['--auto-batch', '--target-vram-frac', str(float(target_vram_frac))])
    return cmd


def build_stage2_cmd(
    *,
    arm: str,
    checkpoint_name: str | None = None,
    steps: int = esample.DEFAULT_STEPS,
    target_vram_frac: float = vram_tune.DEFAULT_TARGET_VRAM_FRAC,
    python_bin: str = '/usr/bin/python3',
) -> list[str]:
    ckpt_file = checkpoint_name or f'{arm}.pt'
    out_stem = Path(ckpt_file).stem
    return [
        python_bin, '-u', '/content/ettin_work/repo/code/scripts/ettin_mdlm_eval.py',
        'stage2',
        '--checkpoint', f'/content/outputs/{arm}/{ckpt_file}',
        '--table', '/content/ettin_work/results/lossdata84_foul_play_ridge_214k.npz',
        '--out', f'/content/outputs/eval/stage2_{out_stem}.json',
        '--steps', str(int(steps)),
        '--device', 'cuda',
        '--amp-bf16',
        '--auto-batch',
        '--target-vram-frac', str(float(target_vram_frac)),
        '--showdown-dir', '/content/ettin_work/runtime/validator-913da36',
    ]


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
) -> bool:
    """Upload local resume checkpoint & metadata when local state is ahead of a recycled VM."""
    cd_stem = f'{arm}_cooldown'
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
    args: argparse.Namespace,
    remote_receipt: str,
    local_receipt: Path,
    *,
    lock_file: Path,
) -> dict[str, Any]:
    run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        lock_file=lock_file,
        stdin_text=f"from pathlib import Path\nPath({remote_receipt!r}).unlink(missing_ok=True)\n",
        timeout=60,
        check=False,
    )
    cmd = build_preflight_cmd(
        scale=args.scale,
        target_vram_frac=args.target_vram_frac,
        global_batch=args.global_batch,
        legality_teams=args.legality_teams,
        global_attn_every_n_layers=args.global_attn_every_n_layers,
    )
    log_remote = f'/content/outputs/logs/cuda_preflight_{args.scale}.log'
    out = _launch_remote_detached(session, cmd, log_remote, lock_file=lock_file, extra_env=remote_cuda_env())
    _wait_remote_pid(session, f'preflight:{args.scale}', out.split()[-1], log_remote, lock_file=lock_file, timeout_sec=3600.0)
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
    args: argparse.Namespace,
    runs_root: Path,
    *,
    gpu_name: str,
    lock_file: Path,
    bundle_sha256: str | None = None,
) -> tuple[dict[str, Any], str]:
    remote_receipt = f'/content/outputs/cuda_preflight_{args.scale}.json'
    local_receipt = runs_root / f'cuda_preflight_{args.scale}.json'
    cached: dict[str, Any] | None = None
    if local_receipt.exists():
        with contextlib.suppress(Exception):
            cached = json.loads(local_receipt.read_text())
    reuse = bool(
        cached
        and preflight_receipt_matches(
            cached,
            gpu_name=gpu_name,
            global_batch=args.global_batch,
            legality_teams=args.legality_teams,
            target_vram_frac=args.target_vram_frac,
            bundle_sha256=bundle_sha256,
            global_attn_every_n_layers=args.global_attn_every_n_layers,
        )
    )
    if reuse:
        run_colab(['upload', '-s', session, str(local_receipt), remote_receipt], lock_file=lock_file, timeout=120)
        receipt = cached
    else:
        receipt = _run_fresh_preflight(session, args, remote_receipt, local_receipt, lock_file=lock_file)
    if receipt.get('passed') is not True or not _receipt_ordering_and_bundle_ok(receipt, bundle_sha256):
        run_colab(['stop', '-s', session], lock_file=lock_file, timeout=60, check=False)
        raise FatalSupervisorError(f'CUDA preflight FAILED ({local_receipt}); stopped Colab VM {session!r}.')
    return receipt, remote_receipt


def _enforce_eye_read_gate(session: str, receipt: dict[str, Any], confirm_token: str | None, *, lock_file: Path) -> None:
    digest = eye_read_preview_digest(receipt)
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
    require_terminal: bool = False,
) -> dict[str, Any] | None:
    cd_stem = f'{arm}_cooldown'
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
    arm: str,
    runs_root: Path,
    *,
    checkpoint_name: str | None = None,
    steps: int = esample.DEFAULT_STEPS,
    target_vram_frac: float,
    lock_file: Path,
) -> Path:
    ckpt_file = checkpoint_name or f'{arm}.pt'
    out_stem = Path(ckpt_file).stem
    s2_cmd = build_stage2_cmd(arm=arm, checkpoint_name=ckpt_file, steps=steps, target_vram_frac=target_vram_frac)
    s2_log = f'/content/outputs/logs/stage2_{out_stem}.log'
    s2_out = _launch_remote_detached(session, s2_cmd, s2_log, lock_file=lock_file, extra_env=remote_cuda_env())
    _wait_remote_pid(session, f'stage2:{out_stem}', s2_out.split()[-1], s2_log, lock_file=lock_file, timeout_sec=7200.0)
    s2_local = runs_root / f'stage2_{out_stem}.json'
    _download_verified(session, f'/content/outputs/eval/stage2_{out_stem}.json', s2_local, lock_file=lock_file, timeout=120)
    parsed = json.loads(s2_local.read_text())
    if 'unconstrained_256' not in parsed or 'nats_check_1024' not in parsed:
        raise RuntimeError(f'Stage 2 JSON incomplete: {s2_local}')
    return s2_local


def _nonneg_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError(f'must be >= 0, got {n}')
    return n


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Self-healing Google Colab GPU supervisor for Ettin MDLM.')
    p.add_argument('--session', required=True, help='Colab session name')
    p.add_argument('--scale', choices=tuple(edata.ETTIN_SCALES), default='17m')
    p.add_argument('--init-mode', choices=('pretrained', 'random'), default='pretrained')
    p.add_argument('--arm', default='', help='Run name override (default: enc_mdlm_full/rand_<scale>)')
    p.add_argument('--reader-name', default='', help='Reader-facing display name for W&B and run JSON (AGENTS.md)')
    p.add_argument('--bundle', required=True, help='Path to ettin_<scale>_colab_bundle.tar.gz')
    p.add_argument('--runs-root', required=True, help='Local directory for synced checkpoints, logs, and receipts')
    p.add_argument('--gpu', default='L4', choices=('L4', 'A100'))
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--global-batch', type=int, default=128)
    p.add_argument('--peak-lr', type=float, default=None)
    p.add_argument('--min-lr', type=float, default=None)
    p.add_argument('--lr-schedule', choices=lr_sched.SCHEDULES, default='gidd_cosine')
    p.add_argument('--adam-beta2', type=float, default=0.98)
    p.add_argument('--global-attn-every-n-layers', type=int, default=None)
    p.add_argument('--cooldown-epochs', type=_nonneg_int, default=0)
    p.add_argument('--cooldown-beta2', type=float, default=0.99)
    p.add_argument('--warmup-steps', type=int, default=1000)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--best-metric', choices=BEST_METRICS, default=None)
    p.add_argument('--stop-metric', choices=STOP_METRICS, default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--legality-teams', type=int, default=64)
    p.add_argument('--legality-steps', type=int, default=esample.DEFAULT_STEPS)
    p.add_argument('--unguided-legality-teams', type=_nonneg_int, default=None)
    p.add_argument('--matched-epochs', default=','.join(str(e) for e in edata.MATCHED_EPOCHS))
    p.add_argument('--wandb-group', default=None)
    p.add_argument('--target-vram-frac', type=float, default=vram_tune.DEFAULT_TARGET_VRAM_FRAC)
    p.add_argument('--confirm-eye-read', default=None, help='12-char preview SHA confirming manual CUDA eye-read')
    p.add_argument('--max-active-sessions', type=int, default=2)
    p.add_argument('--heartbeat-sec', type=float, default=240.0)
    p.add_argument('--skip-stage2', action='store_true')
    return p


def _finish_terminal_run(
    session: str,
    args: argparse.Namespace,
    arm: str,
    local_arm_dir: Path,
    runs_root: Path,
    last_synced_ep: int,
    matched_set: set[int],
    *,
    lock_file: Path,
) -> dict[str, Any]:
    _wait_trainer_exit(session, arm, lock_file=lock_file)
    _, final_data = sync_epoch_files(
        session, arm, local_arm_dir, runs_root, last_synced_ep, matched_set,
        lock_file=lock_file, require_terminal=True,
    )
    if not final_data:
        raise RuntimeError(f'[{arm}] terminal run JSON missing after trainer exit')
    deliverable_ckpt = f'{arm}.pt'
    if int(args.cooldown_epochs) > 0:
        cd_data = _sync_cooldown_files(session, arm, local_arm_dir, lock_file=lock_file, require_terminal=True)
        if not cd_data or str(cd_data.get('stop_reason', '')) not in TERMINAL_REASONS:
            raise RuntimeError(f'[{arm}] WSD cooldown did not finish cleanly')
        deliverable_ckpt = f'{arm}_cooldown.pt'
    if not args.skip_stage2:
        _run_verified_stage2(
            session, arm, runs_root, checkpoint_name=deliverable_ckpt,
            steps=args.legality_steps, target_vram_frac=args.target_vram_frac, lock_file=lock_file,
        )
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


def _check_fatal_remote_log(session: str, arm: str, *, lock_file: Path) -> None:
    res = run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        lock_file=lock_file,
        stdin_text=(
            f"from pathlib import Path\n"
            f"p = Path('/content/outputs/logs/{arm}.log')\n"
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
    args: argparse.Namespace,
    arm: str,
    local_arm_dir: Path,
    runs_root: Path,
    last_synced_ep: int,
    matched_set: set[int],
    *,
    lock_file: Path,
) -> tuple[bool, int]:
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
        if int(args.cooldown_epochs) > 0 and str((data or {}).get('stop_reason', 'running')) in TERMINAL_REASONS:
            _sync_cooldown_files(session, arm, local_arm_dir, lock_file=lock_file, require_terminal=False)
        if _is_run_terminal(data, cooldown_epochs=args.cooldown_epochs):
            _finish_terminal_run(
                session, args, arm, local_arm_dir, runs_root, last_synced_ep, matched_set, lock_file=lock_file,
            )
            return True, last_synced_ep
        if state == 'stopped':
            _check_fatal_remote_log(session, arm, lock_file=lock_file)
            return False, last_synced_ep


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    spec = edata.ETTIN_SCALES[args.scale]
    arm = args.arm or spec.arm_code(args.init_mode)
    runs_root = Path(args.runs_root)
    local_arm_dir = runs_root / arm
    local_arm_dir.mkdir(parents=True, exist_ok=True)
    lock_file = runs_root / 'colab_cli.lock'
    matched_set = {int(x.strip()) for x in str(args.matched_epochs).split(',') if x.strip()}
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
                args.session, args, runs_root, gpu_name=gpu_name, lock_file=lock_file,
                bundle_sha256=bundle_sha256,
            )
            _enforce_eye_read_gate(args.session, receipt, args.confirm_eye_read, lock_file=lock_file)
            ensure_remote_resume_state(
                args.session, arm, local_arm_dir, lock_file=lock_file, cooldown_epochs=args.cooldown_epochs,
            )
            state, hb_line = heartbeat(args.session, arm, lock_file=lock_file)
            if state == 'unknown':
                raise RuntimeError(f'[{arm}] refusing to launch trainer on unknown heartbeat: {hb_line}')
            if state == 'stopped':
                cmd = build_train_cmd(
                    scale=args.scale, init_mode=args.init_mode, arm=arm,
                    reader_name=args.reader_name,
                    epochs=args.epochs, global_batch=args.global_batch,
                    peak_lr=args.peak_lr, min_lr=args.min_lr,
                    lr_schedule=args.lr_schedule, adam_beta2=args.adam_beta2,
                    global_attn_every_n_layers=args.global_attn_every_n_layers,
                    cooldown_epochs=args.cooldown_epochs, cooldown_beta2=args.cooldown_beta2,
                    warmup_steps=args.warmup_steps,
                    patience=args.patience, best_metric=args.best_metric, stop_metric=args.stop_metric,
                    seed=args.seed,
                    legality_teams=args.legality_teams, legality_steps=args.legality_steps,
                    unguided_legality_teams=args.unguided_legality_teams,
                    wandb_group=args.wandb_group, target_vram_frac=args.target_vram_frac,
                    preflight_receipt=receipt, live_gpu_name=gpu_name,
                    remote_receipt_path=remote_receipt,
                )
                msg = _launch_remote_detached(
                    args.session, cmd, f'/content/outputs/logs/{arm}.log',
                    lock_file=lock_file, extra_env=remote_cuda_env(),
                    guard_pattern=f'ettin_mdlm_train.*{arm}',
                )
                log(f'[{arm}] launch check: {msg}')

            done, last_synced_ep = _monitor_training_loop(
                args.session, args, arm, local_arm_dir, runs_root, last_synced_ep, matched_set, lock_file=lock_file,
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
