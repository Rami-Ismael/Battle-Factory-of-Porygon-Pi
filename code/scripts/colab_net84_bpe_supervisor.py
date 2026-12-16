"""Self-healing Google Colab GPU supervisor for the Net84 vs. BPE 50k phase-change experiment (#566).

Follows `AGENTS.md` Google Colab GPU memory utilization contract:
  - Exports `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on every CUDA subprocess.
  - Builds a self-contained `.tar.gz` bundle with `bundle_manifest.json` SHA-256 stamp.
  - Cooperates with the shared Colab CLI flock file and `--max-active-sessions 2`.
  - Runs `net84_bpe_train.py --mode preflight --target-vram-frac 0.85` on the assigned GPU, verifies
    all probes pass, and launches training with preflight-tuned batches + `--vram-receipt` (or live
    `--auto-batch` if reconnected to a different GPU).
  - Syncs every completed epoch's JSON, best checkpoint, resume checkpoint, matched-epoch checkpoints,
    logs, and offline `.wandb` files locally (`wandb sync`), recovers seamlessly from VM recycles,
    and stops the Colab VM cleanly once `status == "done"`.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import bundle_archive
import ettin_mdlm_data as edata
from colab_transport import (
    ColabSession,
    SubprocessColabCli,
    log,
    resolve_lock_file,
    sync_offline_wandb,
)

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / 'code'
HOME = Path.home()
RUNTIME = HOME / '.local/share/vgc-pilot-runtime'
RESULTS = HOME / 'Documents/code/vgc-team-generator-pilot/results'
VALIDATOR = RUNTIME / 'validator-913da36'
DEFAULT_TABLE = RESULTS / 'lossdata84_foul_play_ridge_214k.npz'
DEFAULT_BUNDLE = HOME / 'vgc-data/net84_bpe_566/net84_bpe_566_colab_bundle.tar.gz'
DEFAULT_RUNS_ROOT = HOME / 'vgc-data/net84_bpe_566'
DEFAULT_ALLOC_CONF = 'expandable_segments:True'
DECODING_ORDERS: tuple[str, ...] = ('confidence', 'random')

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

    missing = bundle_archive.missing_entries(items)
    if missing:
        raise FileNotFoundError(f'Missing bundle inputs: {missing}')
    sha = bundle_archive.sha256_file(table_path)
    if sha != edata.EXPECTED_TABLE_SHA256:
        raise ValueError(f'Table SHA-256 mismatch: {sha} != {edata.EXPECTED_TABLE_SHA256}')

    manifest = bundle_archive.bundle_manifest(items, git_commit=bundle_archive.repo_git_commit(code_dir))
    bundle_archive.write_bundle(items, out_path, manifest=manifest)
    log(f'Built bundle {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, sha={manifest["bundle_sha256"][:12]})')
    return out_path


def _ensure_remote_setup(
    vm: ColabSession,
    gpu: str,
    bundle_local: Path,
    arm: str,
    local_arm_dir: Path,
    *,
    max_active_sessions: int,
) -> str:
    """Connect/start session, upload bundle + resume checkpoint if needed, return live GPU name."""
    gpu_list = [g.strip() for g in str(gpu).split(',') if g.strip()]
    vm.provision(gpu_list, max_active=max_active_sessions, new_timeout=240)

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
    res = vm.exec_python(check_code, remote_timeout=60, timeout=90, check=True)
    state_line = [ln for ln in res.stdout.splitlines() if ln.startswith('STATE_JSON ')][-1]
    state = json.loads(state_line.split('STATE_JSON ', 1)[1])
    live_gpu = state['gpu']

    manifest = bundle_archive.read_bundle_manifest(bundle_local)
    local_sha = manifest.get('bundle_sha256') if manifest else None

    if state.get('bundle_sha') != local_sha:
        log(f'[{vm.name}] Uploading bundle to {live_gpu} ({bundle_local.stat().st_size / 1e6:.1f} MB)...')
        vm.upload(bundle_local, '/content/net84_bpe_566_bundle.tar.gz')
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
subprocess.run(['/usr/bin/python3', '-m', 'pip', 'install', '-q', 'transformers==4.57.3', 'jaxtyping>=0.3.11', 'beartype>=0.23', 'wandb'], check=True)
print('UNPACK_OK', flush=True)
"""
        r2 = vm.exec_python(unpack_code, remote_timeout=300, timeout=360, check=True)
        if 'UNPACK_OK' not in r2.stdout:
            raise RuntimeError(f'Remote unpack failed: {r2.stdout[-600:]}')
        log(f'[{vm.name}] Remote workspace unpacked on {live_gpu}.')

    local_resume = local_arm_dir / f'{arm}_resume.pt'
    if local_resume.exists():
        chk = vm.exec_python(
            f"from pathlib import Path; print('HAS_RESUME', Path('/content/outputs/{arm}/{arm}_resume.pt').exists())",
            remote_timeout=30,
            timeout=60,
            check=True,
        )
        if 'HAS_RESUME False' in chk.stdout:
            log(f'[{vm.name}] Uploading local resume checkpoint {local_resume.name}...')
            vm.upload(local_resume, f'/content/outputs/{arm}/{arm}_resume.pt')
    return live_gpu


def _run_remote_preflight(
    vm: ColabSession,
    arm: str,
    global_batch: int,
    target_vram_frac: float,
    local_runs_root: Path,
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
    log(f'[{vm.name}] Running CUDA preflight + VRAM autotune for {arm}...')
    res = vm.exec_python(code, remote_timeout=300, timeout=360, check=True)
    if 'PREFLIGHT_OK' not in res.stdout:
        raise RuntimeError(f'CUDA preflight failed:\n{res.stdout[-1000:]}\n{res.stderr[-600:]}')
    vm.download(remote_rcpt, local_rcpt, required=True, timeout=120)
    receipt = json.loads(local_rcpt.read_text())
    if receipt.get('passed') is not True:
        raise RuntimeError(f'CUDA preflight receipt did not pass: {local_rcpt}')
    rec = receipt.get('recommended_batches') or {}
    log(
        f'[{vm.name}] CUDA preflight PASSED on {receipt.get("gpu_name")}: '
        f'micro={rec.get("micro_batch")} ({rec.get("micro_batch_vram_pct")}%), '
        f'val={rec.get("val_batch")} ({rec.get("val_batch_vram_pct")}%), '
        f'legality={rec.get("legality_batch")} ({rec.get("legality_batch_vram_pct")}%)'
    )
    return receipt


def build_train_cmd(
    arm: str,
    *,
    epochs: int,
    global_batch: int,
    target_vram_frac: float,
    wandb_group: str,
    receipt: dict[str, Any],
    live_gpu: str,
    guided_decoding_order: str | None = None,
    unguided_decoding_order: str | None = None,
) -> list[str]:
    """Build remote `net84_bpe_train.py` command, forwarding decoding orders only when explicitly set."""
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
    if guided_decoding_order is not None:
        cmd.extend(['--guided-decoding-order', str(guided_decoding_order)])
    if unguided_decoding_order is not None:
        cmd.extend(['--unguided-decoding-order', str(unguided_decoding_order)])
    return cmd


def _launch_remote_trainer(
    vm: ColabSession,
    arm: str,
    *,
    epochs: int,
    global_batch: int,
    target_vram_frac: float,
    wandb_group: str,
    receipt: dict[str, Any],
    live_gpu: str,
    guided_decoding_order: str | None = None,
    unguided_decoding_order: str | None = None,
) -> None:
    cmd = build_train_cmd(
        arm,
        epochs=epochs,
        global_batch=global_batch,
        target_vram_frac=target_vram_frac,
        wandb_group=wandb_group,
        receipt=receipt,
        live_gpu=live_gpu,
        guided_decoding_order=guided_decoding_order,
        unguided_decoding_order=unguided_decoding_order,
    )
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
    res = vm.exec_python(launcher, remote_timeout=60, timeout=90, check=True)
    log(f'[{vm.name}] trainer launch: {res.stdout.strip()}')


def _sync_offline_wandb_tarball(
    vm: ColabSession,
    arm: str,
    local_wandb_dir: Path,
    wruns: Sequence[str],
) -> None:
    if not wruns:
        return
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
    vm.exec_python(tar_code, remote_timeout=60, timeout=90, check=False)
    local_tar = local_wandb_dir / f'{arm}_wandb_sync.tar.gz'
    if vm.download('/content/outputs/wandb_sync.tar.gz', local_tar, required=False, timeout=120):
        with tarfile.open(local_tar, 'r:gz') as tf:
            tf.extractall(local_wandb_dir)
        only = set(wruns)
        run_dirs = [
            d for d in sorted(local_wandb_dir.rglob('offline-run-*'))
            if d.is_dir() and d.name in only
        ]
        sync_offline_wandb(run_dirs)


def _sync_remote_outputs(
    vm: ColabSession,
    arm: str,
    local_arm_dir: Path,
    local_wandb_dir: Path,
    *,
    download_resume: bool,
) -> dict[str, Any] | None:
    local_arm_dir.mkdir(parents=True, exist_ok=True)
    local_json = local_arm_dir / f'{arm}.json'
    remote_json = f'/content/outputs/{arm}/{arm}.json'
    chk = vm.exec_python(
        (
            f"import json; from pathlib import Path; "
            f"p=Path({remote_json!r}); "
            f"mp=Path('/content/outputs/{arm}/matched_epochs'); "
            f"matched=sorted(x.name for x in mp.glob('*.pt')) if mp.exists() else []; "
            f"wp=Path('/content/outputs/wandb'); "
            f"wruns=sorted(x.name for x in wp.rglob('offline-run-*') if x.is_dir()) if wp.exists() else []; "
            f"print('SYNC_LIST', json.dumps({{'has_json': p.exists(), 'matched': matched, 'wruns': wruns}}))"
        ),
        remote_timeout=30,
        timeout=60,
        check=True,
    )
    info_line = [ln for ln in chk.stdout.splitlines() if ln.startswith('SYNC_LIST ')][-1]
    info = json.loads(info_line.split('SYNC_LIST ', 1)[1])
    if not info['has_json']:
        return None

    vm.download(remote_json, local_json, required=True, timeout=120)
    vm.download(f'/content/outputs/{arm}.log', local_arm_dir / f'{arm}.log', required=False, timeout=120)
    vm.download(f'/content/outputs/{arm}/{arm}.pt', local_arm_dir / f'{arm}.pt', required=False, timeout=240)
    if download_resume:
        vm.download(f'/content/outputs/{arm}/{arm}_resume.pt', local_arm_dir / f'{arm}_resume.pt', required=False, timeout=300)

    matched_local = local_arm_dir / 'matched_epochs'
    matched_local.mkdir(parents=True, exist_ok=True)
    for mname in info['matched']:
        dst = matched_local / mname
        if not dst.exists():
            vm.download(f'/content/outputs/{arm}/matched_epochs/{mname}', dst, required=False, timeout=240)

    _sync_offline_wandb_tarball(vm, arm, local_wandb_dir, info['wruns'])
    return json.loads(local_json.read_text())


def _poll_remote_heartbeat(vm: ColabSession, arm: str) -> dict[str, Any]:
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
    hb = vm.exec_python(hb_code, remote_timeout=45, timeout=75, check=True)
    hb_line = [ln for ln in hb.stdout.splitlines() if ln.startswith('HB_JSON ')][-1]
    return json.loads(hb_line.split('HB_JSON ', 1)[1])


def _ensure_preflight_receipt(
    vm: ColabSession,
    args: argparse.Namespace,
    arm: str,
    live_gpu: str,
    preflight_receipt: dict[str, Any] | None,
    *,
    runs_root: Path,
) -> dict[str, Any]:
    local_rcpt = runs_root / f'cuda_preflight_{arm}.json'
    if (
        preflight_receipt is None
        or preflight_receipt.get('passed') is not True
        or preflight_receipt.get('gpu_name') != live_gpu
    ):
        return _run_remote_preflight(
            vm, arm, args.global_batch, args.target_vram_frac, runs_root,
        )
    vm.upload(local_rcpt, f'/content/outputs/preflight_{arm}.json')
    return preflight_receipt


def _monitor_arm_until_stop(
    vm: ColabSession,
    args: argparse.Namespace,
    arm: str,
    *,
    local_arm_dir: Path,
    local_wandb_dir: Path,
    last_synced_ep: int,
    stop_vm_on_done: bool,
) -> tuple[bool, int]:
    while True:
        time.sleep(args.heartbeat_sec)
        st = _poll_remote_heartbeat(vm, arm)
        ep = int(st.get('epoch') or 0)
        log(
            f'[{vm.name}] {arm} {"RUNNING" if st["running"] else "STOPPED"} | GPU: {st["smi"]} | '
            f'ep={ep} val={st.get("val_loss")} ill(g2/g1)={st.get("illegal_share")}/{st.get("unguided_illegal")} '
            f'vram={st.get("vram_pct")}% status={st.get("status")}'
        )
        if ep > last_synced_ep or st.get('status') == 'done':
            dl_res = (ep % max(1, args.resume_sync_every) == 0) or st.get('status') == 'done'
            doc = _sync_remote_outputs(
                vm, arm, local_arm_dir, local_wandb_dir, download_resume=dl_res,
            )
            if doc is not None:
                last_synced_ep = ep
                if doc.get('status') == 'done':
                    log(f'[{vm.name}] {arm} COMPLETE ({doc.get("stop_reason")} at ep {doc.get("stopped_epoch")}).')
                    if stop_vm_on_done:
                        log(f'[{vm.name}] Stopping Colab VM...')
                        vm.stop(timeout=120)
                    return True, last_synced_ep
        if not st['running']:
            log(f'[{vm.name}] Trainer stopped before status=done; checking log tail and re-entering recovery loop...')
            tail = vm.exec_python(
                f"from pathlib import Path; p=Path('/content/outputs/{arm}.log'); print(p.read_text()[-1500:] if p.exists() else 'NO_LOG')",
                remote_timeout=30,
                timeout=60,
                check=False,
            )
            log(f'[{vm.name}] Remote log tail:\n{tail.stdout[-1200:]}')
            return False, last_synced_ep


def supervise_one_arm(args: argparse.Namespace, arm: str, *, stop_vm_on_done: bool) -> int:
    bundle_local = Path(args.bundle)
    if args.rebuild_bundle or not bundle_local.exists():
        build_bundle(bundle_local)
    runs_root = Path(args.runs_root)
    local_arm_dir = runs_root / arm
    local_wandb_dir = runs_root / 'wandb'
    vm = ColabSession(args.session, SubprocessColabCli(lock_file=Path(args.lock_file)))

    local_json = local_arm_dir / f'{arm}.json'
    if local_json.exists() and (existing := json.loads(local_json.read_text())).get('status') == 'done':
        log(f'[{vm.name}] {arm} already completed locally ({existing.get("stop_reason")} at ep {existing.get("stopped_epoch")}).')
        return 0

    last_synced_ep = 0
    local_rcpt = runs_root / f'cuda_preflight_{arm}.json'
    preflight_receipt = json.loads(local_rcpt.read_text()) if local_rcpt.exists() else None

    while True:
        try:
            live_gpu = _ensure_remote_setup(
                vm, args.gpu, bundle_local, arm, local_arm_dir,
                max_active_sessions=args.max_active_sessions,
            )
            preflight_receipt = _ensure_preflight_receipt(
                vm, args, arm, live_gpu, preflight_receipt, runs_root=runs_root,
            )
            _launch_remote_trainer(
                vm, arm,
                epochs=args.epochs,
                global_batch=args.global_batch,
                target_vram_frac=args.target_vram_frac,
                wandb_group=args.wandb_group,
                receipt=preflight_receipt,
                live_gpu=live_gpu,
                guided_decoding_order=args.guided_decoding_order,
                unguided_decoding_order=args.unguided_decoding_order,
            )
            done, last_synced_ep = _monitor_arm_until_stop(
                vm, args, arm,
                local_arm_dir=local_arm_dir,
                local_wandb_dir=local_wandb_dir,
                last_synced_ep=last_synced_ep,
                stop_vm_on_done=stop_vm_on_done,
            )
            if done:
                return 0
        except Exception as exc:
            log(f'[{vm.name}] Supervisor error: {exc}; retrying in 60s...')
            time.sleep(60)


def supervise(args: argparse.Namespace) -> int:
    arms = [a.strip() for a in args.arms.split(',') if a.strip()] if args.arms else [args.arm]
    for idx, arm in enumerate(arms):
        is_last = idx == len(arms) - 1
        rc = supervise_one_arm(args, arm, stop_vm_on_done=is_last)
        if rc != 0:
            return rc
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Colab GPU supervisor for Net84 vs. BPE 50k (#566).')
    p.add_argument('--build-bundle-only', action='store_true')
    p.add_argument('--session', default='net84_bpe566')
    p.add_argument('--arm', choices=('net84_atomic_shuffled_moves', 'net84_bpe50k_endpad_shuffled', 'net84_atomic_onehead_shuffled'), default='net84_atomic_shuffled_moves')
    p.add_argument('--arms', default='', help='Comma-separated arms to run sequentially on the same warm VM')
    p.add_argument('--gpu', default='L4')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--global-batch', type=int, default=256)
    p.add_argument('--target-vram-frac', type=float, default=0.85)
    p.add_argument('--guided-decoding-order', choices=DECODING_ORDERS, default=None, help='Optional override forwarded to net84_bpe_train.py')
    p.add_argument('--unguided-decoding-order', choices=DECODING_ORDERS, default=None, help='Optional override forwarded to net84_bpe_train.py')
    p.add_argument('--bundle', default=str(DEFAULT_BUNDLE))
    p.add_argument('--rebuild-bundle', action='store_true')
    p.add_argument('--runs-root', default=str(DEFAULT_RUNS_ROOT))
    p.add_argument('--lock-file', default=str(resolve_lock_file()))
    p.add_argument('--wandb-group', default='net84-bpe-50k-phase-change-566')
    p.add_argument('--max-active-sessions', type=int, default=2)
    p.add_argument('--heartbeat-sec', type=int, default=120)
    p.add_argument('--resume-sync-every', type=int, default=5)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.build_bundle_only:
        build_bundle(Path(args.bundle))
        return 0
    return supervise(args)


if __name__ == '__main__':
    raise SystemExit(main())
