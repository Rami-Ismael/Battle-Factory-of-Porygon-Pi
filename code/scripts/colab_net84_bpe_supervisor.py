"""Self-healing Google Colab GPU supervisor for the Net84 vs. BPE 50k phase-change experiment (#566).

Follows `AGENTS.md` Google Colab GPU memory utilization contract:
  - Exports `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on every CUDA subprocess.
  - Builds a self-contained `.tar.gz` bundle with `bundle_manifest.json` SHA-256 stamp.
  - Cooperates with `~/vgc-data/ettin_17m_runs/colab_cli.lock` and `--max-active-sessions 2`.
  - Runs `net84_bpe_train.py --mode preflight --target-vram-frac 0.85` on the assigned GPU, verifies
    all probes pass, and launches training with preflight-tuned batches + `--vram-receipt` (or live
    `--auto-batch` if reconnected to a different GPU).
  - Syncs every completed epoch's JSON, best checkpoint, resume checkpoint, matched-epoch checkpoints,
    logs, and offline `.wandb` files locally (`wandb sync`), recovers seamlessly from VM recycles,
    and stops the Colab VM cleanly once `status == "done"`.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import io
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
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import ettin_mdlm_data as edata

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / 'code'
HOME = Path.home()
RUNTIME = HOME / '.local/share/vgc-pilot-runtime'
RESULTS = HOME / 'Documents/code/vgc-team-generator-pilot/results'
VALIDATOR = RUNTIME / 'validator-913da36'
DEFAULT_TABLE = RESULTS / 'lossdata84_foul_play_ridge_214k.npz'
DEFAULT_BUNDLE = HOME / 'vgc-data/net84_bpe_566/net84_bpe_566_colab_bundle.tar.gz'
DEFAULT_RUNS_ROOT = HOME / 'vgc-data/net84_bpe_566'
DEFAULT_LOCK_FILE = HOME / 'vgc-data/ettin_17m_runs/colab_cli.lock'
COLAB_BIN = os.environ.get('COLAB_CLI_BIN', '/Users/ramiismael/.local/bin/colab')
WANDB_BIN = os.environ.get('WANDB_CLI_BIN', '/tmp/vgc-pilot/.venv/bin/wandb')
DEFAULT_ALLOC_CONF = 'expandable_segments:True'

REPO_SCRIPT_FILES: tuple[str, ...] = (
    'net84_bpe_data.py',
    'net84_bpe_models.py',
    'net84_bpe_train.py',
    'ettin_mdlm_data.py',
    'inplace_prompt_grid.py',
    'mask_paste.py',
    'masked_diffusion_text.py',
    'masked_diffusion_sampler.py',
    'masked_diffusion_memory_bench.py',
)
REPO_SRC_FILES: tuple[str, ...] = (
    'team_codec.py',
    'lr_schedule84.py',
    'early_stopping.py',
    'wandb_tracking.py',
    'checkpoints.py',
    'showdown_validator.py',
)
REPO_DATA_FILES: tuple[str, ...] = (
    'regmb-vocabulary.json',
    'pokedex.json',
    'nats_check_1024.npz',
    'inplace-example-team.json',
)
VALIDATOR_ENTRIES: tuple[str, ...] = (
    'dist',
    'config',
    'node_modules',
    'validate-teams-batch.js',
    'package.json',
)


def log(msg: str) -> None:
    print(f'[{time.strftime("%m-%d %H:%M:%S")}] {msg}', flush=True)


def _tar_filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(tarinfo.name).parts
    if any(p in ('__pycache__', '.git', '.pytest_cache') for p in parts):
        return None
    if tarinfo.name.endswith('.pyc') or '.bak' in Path(tarinfo.name).name:
        return None
    return tarinfo


def build_bundle(
    out_path: Path = DEFAULT_BUNDLE,
    *,
    code_dir: Path = CODE_DIR,
    validator_dir: Path = VALIDATOR,
    table_path: Path = DEFAULT_TABLE,
) -> Path:
    items: list[tuple[Path, str]] = []
    for name in REPO_SCRIPT_FILES:
        items.append((code_dir / 'scripts' / name, f'repo/code/scripts/{name}'))
    for name in REPO_SRC_FILES:
        items.append((code_dir / 'src' / name, f'repo/code/src/{name}'))
    for name in REPO_DATA_FILES:
        items.append((code_dir / 'data' / name, f'repo/code/data/{name}'))
    for entry in VALIDATOR_ENTRIES:
        items.append((validator_dir / entry, f'runtime/validator-913da36/{entry}'))
    items.append((table_path, f'results/{table_path.name}'))

    missing = [str(src) for src, _ in items if not src.exists()]
    if missing:
        raise FileNotFoundError(f'Missing bundle inputs: {missing}')
    sha = hashlib.sha256(table_path.read_bytes()).hexdigest()
    if sha != edata.EXPECTED_TABLE_SHA256:
        raise ValueError(f'Table SHA-256 mismatch: {sha} != {edata.EXPECTED_TABLE_SHA256}')

    file_hashes = {
        arc: hashlib.sha256(src.read_bytes()).hexdigest()
        for src, arc in sorted(items, key=lambda pair: pair[1])
        if arc.startswith('repo/code/') and src.is_file()
    }
    digest_blob = json.dumps(file_hashes, sort_keys=True, separators=(',', ':')).encode('utf-8')
    manifest = {'bundle_sha256': hashlib.sha256(digest_blob).hexdigest(), 'files': file_hashes}
    manifest_bytes = (json.dumps(manifest, indent=2) + '\n').encode('utf-8')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.tar.gz.tmp')
    with tarfile.open(tmp, 'w:gz', compresslevel=6) as tf:
        for src, arc in items:
            tf.add(src, arcname=arc, filter=_tar_filter)
        info = tarfile.TarInfo(name='repo/bundle_manifest.json')
        info.size = len(manifest_bytes)
        tf.addfile(info, io.BytesIO(manifest_bytes))
    tmp.replace(out_path)
    log(f'Built bundle {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, sha={manifest["bundle_sha256"][:12]})')
    return out_path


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


def list_active_sessions(lock_file: Path) -> list[str]:
    proc = run_colab(['status'], lock_file=lock_file, timeout=60, check=False)
    sessions: list[str] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith('[') and ']' in line and 'Hardware:' in line:
            name = line[1:line.index(']')]
            if name and name != 'colab':
                sessions.append(name)
    return sessions


def upload_chunked(session: str, local_path: Path, remote_path: str, *, lock_file: Path, chunk_mb: int = 18) -> None:
    size = local_path.stat().st_size
    if size <= chunk_mb * 1024 * 1024:
        run_colab(['upload', '-s', session, str(local_path), remote_path], lock_file=lock_file, timeout=300)
        return
    h = hashlib.sha256()
    with open(local_path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    expected_sha = h.hexdigest()
    tmp_remote = f'/content/tmp_chunks_{local_path.name}'
    run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        lock_file=lock_file,
        stdin_text=(
            f'import shutil; from pathlib import Path; '
            f'd=Path({tmp_remote!r}); shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True, exist_ok=True)'
        ),
        timeout=60,
    )
    parts: list[str] = []
    chunk_bytes = chunk_mb * 1024 * 1024
    with tempfile.TemporaryDirectory(prefix='colab_up_') as td:
        with open(local_path, 'rb') as src:
            idx = 0
            while buf := src.read(chunk_bytes):
                pname = f'part_{idx:03d}'
                pfile = Path(td) / pname
                pfile.write_bytes(buf)
                run_colab(['upload', '-s', session, str(pfile), f'{tmp_remote}/{pname}'], lock_file=lock_file, timeout=180)
                parts.append(pname)
                idx += 1
    reassemble = f"""
import hashlib, os, shutil
from pathlib import Path
d, dst = Path({tmp_remote!r}), Path({remote_path!r})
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
        raise RuntimeError(f'Chunk reassembly failed: {res.stdout[-400:]}')


def sync_wandb_offline(local_wandb_dir: Path, *, only_names: set[str] | None = None) -> None:
    if not local_wandb_dir.exists() or not Path(WANDB_BIN).exists():
        return
    seen: set[str] = set()
    for run_dir in sorted(local_wandb_dir.rglob('offline-run-*')):
        if not run_dir.is_dir():
            continue
        if only_names is not None and run_dir.name not in only_names:
            continue
        key = str(run_dir.resolve())
        if key in seen:
            continue
        seen.add(key)
        proc = subprocess.run(
            [WANDB_BIN, 'sync', '--include-synced', '--yes', str(run_dir)],
            text=True, capture_output=True, timeout=120, check=False,
        )
        out = (proc.stdout + '\n' + proc.stderr).strip()
        for ln in out.splitlines():
            if 'View run' in ln or 'Syncing' in ln or 'uploading history' in ln:
                log(f'  W&B: {ln.strip()}')
        if proc.returncode != 0 and 'incomplete record' not in out:
            log(f'  W&B sync warning ({run_dir.name}, rc={proc.returncode}): {out[-400:]}')


def _ensure_remote_setup(
    session: str,
    gpu: str,
    bundle_local: Path,
    arm: str,
    local_arm_dir: Path,
    *,
    lock_file: Path,
    max_active_sessions: int,
) -> str:
    """Connect/start session, upload bundle + resume checkpoint if needed, return live GPU name."""
    active = list_active_sessions(lock_file)
    if session not in active:
        while len(active) >= max_active_sessions:
            log(f'[{session}] Waiting for free Colab GPU slot (active={active}); retrying in 60s...')
            time.sleep(60)
            active = list_active_sessions(lock_file)
        gpu_list = [g.strip() for g in str(gpu).split(',') if g.strip()]
        last_err: Exception | None = None
        for cand_gpu in gpu_list:
            try:
                log(f'[{session}] Starting Colab {cand_gpu} session...')
                run_colab(['new', '-s', session, '--gpu', cand_gpu], lock_file=lock_file, timeout=240)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                log(f'[{session}] {cand_gpu} assignment failed: {str(exc).splitlines()[-1]}')
        if last_err is not None:
            raise last_err

    check_code = """
import json, subprocess, torch
from pathlib import Path
assert torch.cuda.is_available(), 'NO_CUDA'
gpu = torch.cuda.get_device_name(0)
work = Path('/content/net84_566')
manifest = work / 'repo/bundle_manifest.json'
sha = json.loads(manifest.read_text()).get('bundle_sha256') if manifest.exists() else None
node_ok = subprocess.run(['which', 'node'], capture_output=True).returncode == 0
print('STATE_JSON', json.dumps({'gpu': gpu, 'bundle_sha': sha, 'node_ok': node_ok}), flush=True)
"""
    res = run_colab(['exec', '-s', session, '--timeout', '60'], lock_file=lock_file, stdin_text=check_code, timeout=90)
    state_line = [ln for ln in res.stdout.splitlines() if ln.startswith('STATE_JSON ')][-1]
    state = json.loads(state_line.split('STATE_JSON ', 1)[1])
    live_gpu = state['gpu']

    # Read local bundle manifest sha
    with tarfile.open(bundle_local, 'r:gz') as tf:
        fh = tf.extractfile('repo/bundle_manifest.json')
        local_sha = json.loads(fh.read().decode('utf-8'))['bundle_sha256'] if fh else None

    if state.get('bundle_sha') != local_sha:
        log(f'[{session}] Uploading bundle to {live_gpu} ({bundle_local.stat().st_size / 1e6:.1f} MB)...')
        upload_chunked(session, bundle_local, '/content/net84_bpe_566_bundle.tar.gz', lock_file=lock_file)
        unpack_code = """
import shutil, subprocess, tarfile
from pathlib import Path
work = Path('/content/net84_566')
shutil.rmtree(work, ignore_errors=True)
work.mkdir(parents=True, exist_ok=True)
with tarfile.open('/content/net84_bpe_566_bundle.tar.gz', 'r:gz') as tf:
    tf.extractall(work)
Path('/content/outputs').mkdir(parents=True, exist_ok=True)
if subprocess.run(['which', 'node'], capture_output=True).returncode != 0:
    subprocess.run(['apt-get', 'update', '-qq'], check=True)
    subprocess.run(['apt-get', 'install', '-y', '-qq', 'nodejs'], check=True)
subprocess.run(['/usr/bin/python3', '-m', 'pip', 'install', '-q', 'transformers==4.57.3', 'wandb'], check=True)
print('UNPACK_OK', flush=True)
"""
        r2 = run_colab(['exec', '-s', session, '--timeout', '300'], lock_file=lock_file, stdin_text=unpack_code, timeout=360)
        if 'UNPACK_OK' not in r2.stdout:
            raise RuntimeError(f'Remote unpack failed: {r2.stdout[-600:]}')
        log(f'[{session}] Remote workspace unpacked on {live_gpu}.')

    # Upload local resume checkpoint if remote lacks one
    local_resume = local_arm_dir / f'{arm}_resume.pt'
    if local_resume.exists():
        chk = run_colab(
            ['exec', '-s', session, '--timeout', '30'],
            lock_file=lock_file,
            stdin_text=f"from pathlib import Path; print('HAS_RESUME', Path('/content/outputs/{arm}/{arm}_resume.pt').exists())",
            timeout=60,
        )
        if 'HAS_RESUME False' in chk.stdout:
            log(f'[{session}] Uploading local resume checkpoint {local_resume.name}...')
            upload_chunked(session, local_resume, f'/content/outputs/{arm}/{arm}_resume.pt', lock_file=lock_file)
    return live_gpu


def _run_remote_preflight(
    session: str,
    arm: str,
    global_batch: int,
    target_vram_frac: float,
    local_runs_root: Path,
    *,
    lock_file: Path,
) -> dict[str, Any]:
    local_rcpt = local_runs_root / f'cuda_preflight_{arm}.json'
    remote_rcpt = f'/content/outputs/preflight_{arm}.json'
    code = f"""
import os, subprocess, sys
env = dict(os.environ, PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF={DEFAULT_ALLOC_CONF!r})
cmd = [
    '/usr/bin/python3', '-u', '/content/net84_566/repo/code/scripts/net84_bpe_train.py',
    '--mode', 'preflight',
    '--arm', {arm!r},
    '--table', '/content/net84_566/results/lossdata84_foul_play_ridge_214k.npz',
    '--out-dir', '/content/outputs',
    '--global-batch', str({int(global_batch)}),
    '--target-vram-frac', str({float(target_vram_frac)}),
    '--device', 'cuda',
    '--amp-bf16',
    '--showdown-dir', '/content/net84_566/runtime/validator-913da36',
]
proc = subprocess.run(cmd, env=env, text=True)
assert proc.returncode == 0, f'preflight rc={{proc.returncode}}'
print('PREFLIGHT_OK', flush=True)
"""
    log(f'[{session}] Running CUDA preflight + VRAM autotune for {arm}...')
    res = run_colab(['exec', '-s', session, '--timeout', '300'], lock_file=lock_file, stdin_text=code, timeout=360)
    if 'PREFLIGHT_OK' not in res.stdout:
        raise RuntimeError(f'CUDA preflight failed:\n{res.stdout[-1000:]}\n{res.stderr[-600:]}')
    local_rcpt.parent.mkdir(parents=True, exist_ok=True)
    run_colab(['download', '-s', session, remote_rcpt, str(local_rcpt)], lock_file=lock_file, timeout=120)
    receipt = json.loads(local_rcpt.read_text())
    if receipt.get('passed') is not True:
        raise RuntimeError(f'CUDA preflight receipt did not pass: {local_rcpt}')
    rec = receipt.get('recommended_batches') or {}
    log(
        f'[{session}] CUDA preflight PASSED on {receipt.get("gpu_name")}: '
        f'micro={rec.get("micro_batch")} ({rec.get("micro_batch_vram_pct")}%), '
        f'val={rec.get("val_batch")} ({rec.get("val_batch_vram_pct")}%), '
        f'legality={rec.get("legality_batch")} ({rec.get("legality_batch_vram_pct")}%)'
    )
    return receipt


def _launch_remote_trainer(
    session: str,
    arm: str,
    *,
    epochs: int,
    global_batch: int,
    target_vram_frac: float,
    wandb_group: str,
    receipt: dict[str, Any],
    live_gpu: str,
    lock_file: Path,
) -> None:
    rec = receipt.get('recommended_batches') or {}
    same_gpu = bool(rec.get('passed') and receipt.get('gpu_name') == live_gpu)
    if same_gpu:
        batch_args = [
            '--micro-batch', str(int(rec['micro_batch'])),
            '--val-batch', str(int(rec['val_batch'])),
            '--legality-batch', str(int(rec['legality_batch'])),
            '--vram-receipt', f'/content/outputs/preflight_{arm}.json',
            '--no-auto-batch',
        ]
    else:
        batch_args = ['--auto-batch', '--target-vram-frac', str(float(target_vram_frac))]

    cmd = [
        '/usr/bin/python3', '-u', '/content/net84_566/repo/code/scripts/net84_bpe_train.py',
        '--mode', 'train',
        '--arm', arm,
        '--table', '/content/net84_566/results/lossdata84_foul_play_ridge_214k.npz',
        '--out-dir', f'/content/outputs/{arm}',
        '--epochs', str(int(epochs)),
        '--global-batch', str(int(global_batch)),
        *batch_args,
        '--device', 'cuda',
        '--amp-bf16',
        '--showdown-dir', '/content/net84_566/runtime/validator-913da36',
        '--wandb-group', wandb_group,
        '--wandb-mode', 'offline',
        '--resume',
    ]
    launcher = f"""
import os, subprocess
from pathlib import Path
ps = subprocess.run(['ps', 'aux'], capture_output=True, text=True).stdout
running = [ln for ln in ps.splitlines() if 'net84_bpe_train.py' in ln and '--mode train' in ln and {arm!r} in ln]
if running:
    print('ALREADY_RUNNING', running[0], flush=True)
else:
    Path('/content/outputs/wandb').mkdir(parents=True, exist_ok=True)
    log_path = Path('/content/outputs/{arm}.log')
    env = dict(
        os.environ,
        PYTHONUNBUFFERED='1',
        WANDB_DIR='/content/outputs/wandb',
        WANDB_MODE='offline',
        PYTORCH_CUDA_ALLOC_CONF={DEFAULT_ALLOC_CONF!r},
    )
    with open(log_path, 'a') as lf:
        p = subprocess.Popen({cmd!r}, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    print('LAUNCHED_PID', p.pid, flush=True)
"""
    res = run_colab(['exec', '-s', session, '--timeout', '60'], lock_file=lock_file, stdin_text=launcher, timeout=90)
    log(f'[{session}] trainer launch: {res.stdout.strip()}')


def _sync_remote_outputs(
    session: str,
    arm: str,
    local_arm_dir: Path,
    local_wandb_dir: Path,
    *,
    lock_file: Path,
    download_resume: bool,
) -> dict[str, Any] | None:
    local_arm_dir.mkdir(parents=True, exist_ok=True)
    local_json = local_arm_dir / f'{arm}.json'
    remote_json = f'/content/outputs/{arm}/{arm}.json'
    chk = run_colab(
        ['exec', '-s', session, '--timeout', '30'],
        lock_file=lock_file,
        stdin_text=(
            f"import json; from pathlib import Path; "
            f"p=Path({remote_json!r}); "
            f"mp=Path('/content/outputs/{arm}/matched_epochs'); "
            f"matched=sorted(x.name for x in mp.glob('*.pt')) if mp.exists() else []; "
            f"wp=Path('/content/outputs/wandb'); "
            f"wruns=sorted(x.name for x in wp.rglob('offline-run-*') if x.is_dir()) if wp.exists() else []; "
            f"print('SYNC_LIST', json.dumps({{'has_json': p.exists(), 'matched': matched, 'wruns': wruns}}))"
        ),
        timeout=60,
    )
    info_line = [ln for ln in chk.stdout.splitlines() if ln.startswith('SYNC_LIST ')][-1]
    info = json.loads(info_line.split('SYNC_LIST ', 1)[1])
    if not info['has_json']:
        return None

    run_colab(['download', '-s', session, remote_json, str(local_json)], lock_file=lock_file, timeout=120)
    run_colab(['download', '-s', session, f'/content/outputs/{arm}.log', str(local_arm_dir / f'{arm}.log')], lock_file=lock_file, timeout=120, check=False)
    run_colab(['download', '-s', session, f'/content/outputs/{arm}/{arm}.pt', str(local_arm_dir / f'{arm}.pt')], lock_file=lock_file, timeout=240, check=False)
    if download_resume:
        run_colab(['download', '-s', session, f'/content/outputs/{arm}/{arm}_resume.pt', str(local_arm_dir / f'{arm}_resume.pt')], lock_file=lock_file, timeout=300, check=False)

    matched_local = local_arm_dir / 'matched_epochs'
    matched_local.mkdir(parents=True, exist_ok=True)
    for mname in info['matched']:
        dst = matched_local / mname
        if not dst.exists():
            run_colab(['download', '-s', session, f'/content/outputs/{arm}/matched_epochs/{mname}', str(dst)], lock_file=lock_file, timeout=240, check=False)

    # Sync offline wandb tarballs
    if info['wruns']:
        local_wandb_dir.mkdir(parents=True, exist_ok=True)
        tar_code = """
import shutil, tarfile
from pathlib import Path
wp = Path('/content/outputs/wandb')
snap = Path('/tmp/wandb_sync_snap')
if snap.exists():
    shutil.rmtree(snap)
snap.mkdir(parents=True, exist_ok=True)
for d in sorted(wp.rglob('offline-run-*')):
    if d.is_dir():
        shutil.copytree(d, snap / d.name, dirs_exist_ok=True)
with tarfile.open('/content/outputs/wandb_sync.tar.gz', 'w:gz') as tf:
    for d in sorted(snap.glob('offline-run-*')):
        tf.add(d, arcname=d.name)
print('W_TAR_OK')
"""
        run_colab(['exec', '-s', session, '--timeout', '60'], lock_file=lock_file, stdin_text=tar_code, timeout=90, check=False)
        local_tar = local_wandb_dir / f'{arm}_wandb_sync.tar.gz'
        dl = run_colab(['download', '-s', session, '/content/outputs/wandb_sync.tar.gz', str(local_tar)], lock_file=lock_file, timeout=120, check=False)
        if dl.returncode == 0 and local_tar.exists():
            with tarfile.open(local_tar, 'r:gz') as tf:
                tf.extractall(local_wandb_dir)
            sync_wandb_offline(local_wandb_dir, only_names=set(info['wruns']))

    return json.loads(local_json.read_text())


def _poll_remote_heartbeat(session: str, arm: str, *, lock_file: Path) -> dict[str, Any]:
    hb_code = f"""
import json, subprocess
from pathlib import Path
ps = subprocess.run(['ps', 'aux'], capture_output=True, text=True).stdout
running = any('net84_bpe_train.py' in ln and '--mode train' in ln and {arm!r} in ln for ln in ps.splitlines())
smi = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
jp = Path('/content/outputs/{arm}/{arm}.json')
doc = json.loads(jp.read_text()) if jp.exists() else {{}}
curves = doc.get('curves') or []
last = curves[-1] if curves else {{}}
print('HB_JSON', json.dumps({{
    'running': running,
    'smi': smi,
    'status': doc.get('status'),
    'stop_reason': doc.get('stop_reason'),
    'epoch': last.get('epoch', 0),
    'val_loss': last.get('val_loss'),
    'illegal_share': last.get('illegal_share'),
    'unguided_illegal': (last.get('unguided') or {{}}).get('illegal_share'),
    'vram_pct': last.get('cuda_vram_pct'),
}}), flush=True)
"""
    hb = run_colab(['exec', '-s', session, '--timeout', '45'], lock_file=lock_file, stdin_text=hb_code, timeout=75)
    hb_line = [ln for ln in hb.stdout.splitlines() if ln.startswith('HB_JSON ')][-1]
    return json.loads(hb_line.split('HB_JSON ', 1)[1])


def _ensure_preflight_receipt(
    args: argparse.Namespace,
    arm: str,
    live_gpu: str,
    preflight_receipt: dict[str, Any] | None,
    *,
    runs_root: Path,
    lock_file: Path,
) -> dict[str, Any]:
    local_rcpt = runs_root / f'cuda_preflight_{arm}.json'
    if (
        preflight_receipt is None
        or preflight_receipt.get('passed') is not True
        or preflight_receipt.get('gpu_name') != live_gpu
    ):
        return _run_remote_preflight(
            args.session, arm, args.global_batch, args.target_vram_frac,
            runs_root, lock_file=lock_file,
        )
    upload_chunked(args.session, local_rcpt, f'/content/outputs/preflight_{arm}.json', lock_file=lock_file)
    return preflight_receipt


def _monitor_arm_until_stop(
    args: argparse.Namespace,
    arm: str,
    *,
    local_arm_dir: Path,
    local_wandb_dir: Path,
    lock_file: Path,
    last_synced_ep: int,
    stop_vm_on_done: bool,
) -> tuple[bool, int]:
    while True:
        time.sleep(args.heartbeat_sec)
        st = _poll_remote_heartbeat(args.session, arm, lock_file=lock_file)
        ep = int(st.get('epoch') or 0)
        log(
            f'[{args.session}] {arm} {"RUNNING" if st["running"] else "STOPPED"} | GPU: {st["smi"]} | '
            f'ep={ep} val={st.get("val_loss")} ill(g2/g1)={st.get("illegal_share")}/{st.get("unguided_illegal")} '
            f'vram={st.get("vram_pct")}% status={st.get("status")}'
        )
        if ep > last_synced_ep or st.get('status') == 'done':
            dl_res = (ep % max(1, args.resume_sync_every) == 0) or st.get('status') == 'done'
            doc = _sync_remote_outputs(
                args.session, arm, local_arm_dir, local_wandb_dir,
                lock_file=lock_file, download_resume=dl_res,
            )
            if doc is not None:
                last_synced_ep = ep
                if doc.get('status') == 'done':
                    log(f'[{args.session}] {arm} COMPLETE ({doc.get("stop_reason")} at ep {doc.get("stopped_epoch")}).')
                    if stop_vm_on_done:
                        log(f'[{args.session}] Stopping Colab VM...')
                        run_colab(['stop', '-s', args.session], lock_file=lock_file, timeout=120, check=False)
                    return True, last_synced_ep
        if not st['running']:
            log(f'[{args.session}] Trainer stopped before status=done; checking log tail and re-entering recovery loop...')
            tail = run_colab(
                ['exec', '-s', args.session, '--timeout', '30'],
                lock_file=lock_file,
                stdin_text=f"from pathlib import Path; p=Path('/content/outputs/{arm}.log'); print(p.read_text()[-1500:] if p.exists() else 'NO_LOG')",
                timeout=60, check=False,
            )
            log(f'[{args.session}] Remote log tail:\n{tail.stdout[-1200:]}')
            return False, last_synced_ep


def supervise_one_arm(args: argparse.Namespace, arm: str, *, stop_vm_on_done: bool) -> int:
    bundle_local = Path(args.bundle)
    if args.rebuild_bundle or not bundle_local.exists():
        build_bundle(bundle_local)
    runs_root = Path(args.runs_root)
    local_arm_dir = runs_root / arm
    local_wandb_dir = runs_root / 'wandb'
    lock_file = Path(args.lock_file)

    local_json = local_arm_dir / f'{arm}.json'
    if local_json.exists() and (existing := json.loads(local_json.read_text())).get('status') == 'done':
        log(f'[{args.session}] {arm} already completed locally ({existing.get("stop_reason")} at ep {existing.get("stopped_epoch")}).')
        return 0

    last_synced_ep = 0
    local_rcpt = runs_root / f'cuda_preflight_{arm}.json'
    preflight_receipt = json.loads(local_rcpt.read_text()) if local_rcpt.exists() else None

    while True:
        try:
            live_gpu = _ensure_remote_setup(
                args.session, args.gpu, bundle_local, arm, local_arm_dir,
                lock_file=lock_file, max_active_sessions=args.max_active_sessions,
            )
            preflight_receipt = _ensure_preflight_receipt(
                args, arm, live_gpu, preflight_receipt, runs_root=runs_root, lock_file=lock_file,
            )
            _launch_remote_trainer(
                args.session, arm,
                epochs=args.epochs,
                global_batch=args.global_batch,
                target_vram_frac=args.target_vram_frac,
                wandb_group=args.wandb_group,
                receipt=preflight_receipt,
                live_gpu=live_gpu,
                lock_file=lock_file,
            )
            done, last_synced_ep = _monitor_arm_until_stop(
                args, arm,
                local_arm_dir=local_arm_dir,
                local_wandb_dir=local_wandb_dir,
                lock_file=lock_file,
                last_synced_ep=last_synced_ep,
                stop_vm_on_done=stop_vm_on_done,
            )
            if done:
                return 0
        except Exception as exc:
            log(f'[{args.session}] Supervisor error: {exc}; retrying in 60s...')
            time.sleep(60)


def supervise(args: argparse.Namespace) -> int:
    arms = [a.strip() for a in args.arms.split(',') if a.strip()] if args.arms else [args.arm]
    for idx, arm in enumerate(arms):
        is_last = idx == len(arms) - 1
        rc = supervise_one_arm(args, arm, stop_vm_on_done=is_last)
        if rc != 0:
            return rc
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description='Colab GPU supervisor for Net84 vs. BPE 50k (#566).')
    p.add_argument('--build-bundle-only', action='store_true')
    p.add_argument('--session', default='net84_bpe566')
    p.add_argument('--arm', choices=('net84_atomic_shuffled_moves', 'net84_bpe50k_endpad_shuffled', 'net84_atomic_onehead_shuffled'), default='net84_atomic_shuffled_moves')
    p.add_argument('--arms', default='', help='Comma-separated arms to run sequentially on the same warm VM')
    p.add_argument('--gpu', default='L4')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--global-batch', type=int, default=256)
    p.add_argument('--target-vram-frac', type=float, default=0.85)
    p.add_argument('--bundle', default=str(DEFAULT_BUNDLE))
    p.add_argument('--rebuild-bundle', action='store_true')
    p.add_argument('--runs-root', default=str(DEFAULT_RUNS_ROOT))
    p.add_argument('--lock-file', default=str(DEFAULT_LOCK_FILE))
    p.add_argument('--wandb-group', default='net84-bpe-50k-phase-change-566')
    p.add_argument('--max-active-sessions', type=int, default=2)
    p.add_argument('--heartbeat-sec', type=int, default=120)
    p.add_argument('--resume-sync-every', type=int, default=5)
    args = p.parse_args(argv)
    if args.build_bundle_only:
        build_bundle(Path(args.bundle))
        return 0
    return supervise(args)


if __name__ == '__main__':
    raise SystemExit(main())
