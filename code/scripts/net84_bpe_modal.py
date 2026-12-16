"""Modal GPU launcher for the Net84 vs. BPE 50,280-token phase-change experiment (#566).

Runs CUDA preflight + VRAM auto-tuning (`--target-vram-frac 0.85`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`)
followed by full training on Modal NVIDIA L4 (bf16 autocast), persisting every epoch's JSON, checkpoints,
matched-epoch snapshots, log, and offline W&B run into the `vgc-train84` Modal volume under `/vol/net84_bpe_566/`.

Usage:
    modal run code/scripts/net84_bpe_modal.py::main --arm net84_bpe50k_endpad_shuffled --smoke
    modal run --detach code/scripts/net84_bpe_modal.py::main --arm net84_atomic_shuffled_moves
    modal run --detach code/scripts/net84_bpe_modal.py::main --arm net84_bpe50k_endpad_shuffled
    modal run --detach code/scripts/net84_bpe_modal.py::both
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REMOTE_CODE = '/root/repo/code'
HOME = Path.home()
RUNTIME = HOME / '.local/share/vgc-pilot-runtime'
RESULTS = HOME / 'Documents/code/vgc-team-generator-pilot/results'
VALIDATOR = RUNTIME / 'validator-913da36'
TABLE_LOCAL = RESULTS / 'lossdata84_foul_play_ridge_214k.npz'
REMOTE_TABLE = '/opt/vgc/lossdata84_foul_play_ridge_214k.npz'
REMOTE_VALIDATOR = '/opt/vgc/validator-913da36'

VOLUME_NAME = 'vgc-train84'
HF_VOLUME_NAME = 'vgc-hf-cache'
VOLUME = '/vol'
HF_CACHE = '/hf-cache'
VOL_SUBDIR = 'net84_bpe_566'
GPU = ['L4', 'A10G']
CPU, MEMORY_MB = 4.0, 24_576
TIMEOUT_SECONDS = 6 * 3600

SCRIPT_FILES = (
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
SRC_FILES = (
    'team_codec.py',
    'lr_schedule84.py',
    'early_stopping.py',
    'wandb_tracking.py',
    'checkpoints.py',
    'showdown_validator.py',
)
DATA_FILES = (
    'regmb-vocabulary.json',
    'pokedex.json',
    'nats_check_1024.npz',
    'inplace-example-team.json',
)
VALIDATOR_ENTRIES = (
    'dist',
    'config',
    'node_modules',
    'validate-teams-batch.js',
    'package.json',
)
PACKAGES = (
    'torch==2.7.1',
    'numpy==2.2.6',
    'transformers==4.57.3',
    'tokenizers>=0.21,<0.23',
    'pydantic>=2.0',
    'jaxtyping>=0.3.11',
    'beartype>=0.23',
    'wandb==0.19.11',
)


def _stream(cmd: list[str], log_path: Path, env: dict[str, str], commit) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'a') as lf:
        proc = subprocess.Popen(
            cmd, env=env, cwd=REMOTE_CODE,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        last_commit = time.monotonic()
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            lf.write(line)
            lf.flush()
            if time.monotonic() - last_commit > 180:
                commit()
                last_commit = time.monotonic()
        rc = proc.wait()
        commit()
        return rc


def _run_arm_in_container(
    arm: str,
    *,
    epochs: int = 80,
    global_batch: int = 256,
    target_vram_frac: float = 0.85,
    smoke: bool = False,
    reprobe: bool = False,
    commit=lambda: None,
) -> dict:
    import torch

    assert torch.cuda.is_available(), 'CUDA device required on Modal'
    gpu_name = torch.cuda.get_device_name(0)
    run_tag = f'smoke_{arm}' if smoke else arm
    out_root = Path(VOLUME) / VOL_SUBDIR
    arm_dir = out_root / run_tag
    wandb_dir = out_root / 'wandb'
    arm_dir.mkdir(parents=True, exist_ok=True)
    wandb_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_root / f'{run_tag}.log'

    env = dict(
        os.environ,
        PYTHONUNBUFFERED='1',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        HF_HOME=HF_CACHE,
        WANDB_DIR=str(wandb_dir),
        WANDB_MODE='disabled' if smoke else 'offline',
    )
    t0 = time.perf_counter()

    # 1. CUDA preflight + VRAM auto-tune on the live GPU (always refresh if --reprobe or missing)
    rcpt_path = arm_dir / f'preflight_{arm}.json'
    if reprobe or not rcpt_path.exists():
        pf_cmd = [
            sys.executable, '-u', f'{REMOTE_CODE}/scripts/net84_bpe_train.py',
            '--mode', 'preflight',
            '--arm', arm,
            '--table', REMOTE_TABLE,
            '--out-dir', str(arm_dir),
            '--global-batch', str(int(global_batch)),
            '--target-vram-frac', str(float(target_vram_frac)),
            '--device', 'cuda',
            '--amp-bf16',
            '--showdown-dir', REMOTE_VALIDATOR,
        ]
        rc = _stream(pf_cmd, log_path, env, commit)
        if rc != 0:
            raise RuntimeError(f'CUDA preflight failed for {arm} (rc={rc})')

    receipt = json.loads(rcpt_path.read_text())
    if receipt.get('passed') is not True:
        raise RuntimeError(f'CUDA preflight receipt did not pass for {arm}')
    rec = receipt.get('recommended_batches') or {}
    if rec.get('passed') and receipt.get('gpu_name') == gpu_name:
        batch_flags = [
            '--micro-batch', str(int(rec['micro_batch'])),
            '--val-batch', str(int(rec['val_batch'])),
            '--legality-batch', str(int(rec['legality_batch'])),
            '--vram-receipt', str(rcpt_path),
            '--no-auto-batch',
        ]
    else:
        batch_flags = ['--auto-batch', '--target-vram-frac', str(float(target_vram_frac))]

    # 2. Launch training (smoke or full)
    tr_cmd = [
        sys.executable, '-u', f'{REMOTE_CODE}/scripts/net84_bpe_train.py',
        '--mode', 'train',
        '--arm', arm,
        '--run-name', run_tag,
        '--table', REMOTE_TABLE,
        '--out-dir', str(arm_dir),
        '--epochs', '1' if smoke else str(int(epochs)),
        '--global-batch', str(int(global_batch)),
        *batch_flags,
        '--device', 'cuda',
        '--amp-bf16',
        '--showdown-dir', REMOTE_VALIDATOR,
        '--wandb-group', 'net84-bpe-50k-phase-change-566',
        '--wandb-mode', 'disabled' if smoke else 'offline',
        '--resume',
    ]
    if smoke:
        tr_cmd += ['--smoke', '--max-train-rows', '1024', '--max-val-rows', '128', '--legality-teams', '8']

    rc = _stream(tr_cmd, log_path, env, commit)
    if rc != 0:
        raise RuntimeError(f'Training failed for {arm} (rc={rc})')

    result_path = arm_dir / f'{run_tag}.json'
    summary = json.loads(result_path.read_text()) if result_path.exists() else {}
    return {
        'arm': arm,
        'run_tag': run_tag,
        'gpu': gpu_name,
        'minutes': round((time.perf_counter() - t0) / 60.0, 2),
        'status': summary.get('status'),
        'stop_reason': summary.get('stop_reason'),
        'best_epoch': summary.get('best_epoch'),
        'best_val_loss': summary.get('best_val_loss'),
        'stopped_epoch': summary.get('stopped_epoch'),
        'recommended_batches': {k: v for k, v in rec.items() if k != 'probes'},
    }


try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    image = (
        modal.Image.from_registry('node:22-bookworm-slim', add_python='3.11')
        .pip_install(*PACKAGES)
        .env({'PYTHONUNBUFFERED': '1', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
    )
    for name in SCRIPT_FILES:
        image = image.add_local_file(CODE_DIR / 'scripts' / name, f'{REMOTE_CODE}/scripts/{name}')
    for name in SRC_FILES:
        image = image.add_local_file(CODE_DIR / 'src' / name, f'{REMOTE_CODE}/src/{name}')
    for name in DATA_FILES:
        image = image.add_local_file(CODE_DIR / 'data' / name, f'{REMOTE_CODE}/data/{name}')
    for entry in VALIDATOR_ENTRIES:
        local = VALIDATOR / entry
        remote = f'{REMOTE_VALIDATOR}/{entry}'
        image = (
            image.add_local_dir(local, remote, ignore=['**/__pycache__/**', '**/.git/**'])
            if local.is_dir()
            else image.add_local_file(local, remote)
        )
    image = image.add_local_file(TABLE_LOCAL, REMOTE_TABLE)

    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    hf_volume = modal.Volume.from_name(HF_VOLUME_NAME, create_if_missing=True)
    app = modal.App('net84-bpe50k-566')

    @app.function(
        image=image,
        gpu=GPU,
        cpu=CPU,
        memory=MEMORY_MB,
        timeout=TIMEOUT_SECONDS,
        volumes={VOLUME: volume, HF_CACHE: hf_volume},
    )
    def run_arm(
        arm: str,
        epochs: int = 80,
        global_batch: int = 256,
        target_vram_frac: float = 0.85,
        smoke: bool = False,
        reprobe: bool = False,
    ) -> dict:
        def _commit() -> None:
            volume.commit()
            hf_volume.commit()

        return _run_arm_in_container(
            arm,
            epochs=epochs,
            global_batch=global_batch,
            target_vram_frac=target_vram_frac,
            smoke=smoke,
            reprobe=reprobe,
            commit=_commit,
        )

    @app.local_entrypoint()
    def main(
        arm: str = 'net84_atomic_shuffled_moves',
        epochs: int = 80,
        global_batch: int = 256,
        target_vram_frac: float = 0.85,
        smoke: bool = False,
        reprobe: bool = False,
    ) -> None:
        print(f'[net84_bpe_modal] Launching {arm} (smoke={smoke}, reprobe={reprobe}, epochs={epochs}, gpu={GPU})', flush=True)
        out = run_arm.remote(arm, epochs, global_batch, target_vram_frac, smoke, reprobe)
        print(json.dumps(out, indent=2), flush=True)

    @app.local_entrypoint()
    def both(epochs: int = 80, global_batch: int = 256, target_vram_frac: float = 0.85) -> None:
        """Launch Stage 1 and Stage 2 in parallel on two Modal L4 GPUs."""
        arms = ('net84_atomic_shuffled_moves', 'net84_bpe50k_endpad_shuffled')
        print(f'[net84_bpe_modal] Launching Stage 1 + Stage 2 in parallel on {GPU}...', flush=True)
        handles = [run_arm.spawn(arm, epochs, global_batch, target_vram_frac, False) for arm in arms]
        results = [h.get() for h in handles]
        print(json.dumps(results, indent=2), flush=True)
