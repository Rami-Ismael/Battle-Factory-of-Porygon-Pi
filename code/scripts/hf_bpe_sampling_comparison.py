"""Hugging Face Jobs GPU runner for `code/scripts/bpe_sampling_comparison.py`.

Stages code, data, validator, frozen checkpoints, and completed local cells into a private Hugging Face
dataset repo, runs remaining checkpoints on Hugging Face Jobs (`a100-large` by default), and union-merges
completed results and kept legal team pools back locally.

Usage:
    ~/.local/share/vgc-pilot-runtime/venv/bin/python code/scripts/hf_bpe_sampling_comparison.py launch --flavor a100-large
    ~/.local/share/vgc-pilot-runtime/venv/bin/python code/scripts/hf_bpe_sampling_comparison.py sync
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _SCRIPTS_DIR.parent
_SRC_DIR = _CODE_DIR / 'src'
for _d in (str(_SCRIPTS_DIR), str(_SRC_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import bpe_sampling_comparison as sampling_comparison
import heldout as HO

HOME = Path.home()
RUNTIME = HOME / '.local/share/vgc-pilot-runtime'
RESULTS = HOME / 'Documents/code/vgc-team-generator-pilot/results'
VALIDATOR = RUNTIME / 'validator-913da36'
TABLE_LOCAL = RESULTS / 'lossdata84_foul_play_ridge_214k.npz'
DEFAULT_LOCAL_OUT = sampling_comparison.DEFAULT_OUT_DIR

DEFAULT_REPO_ID = 'Rami/vgc-stage0-screen-585'
DEFAULT_IMAGE = 'pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime'
DEFAULT_FLAVOR = 'a100-large'
DEFAULT_TIMEOUT = '2h'

LOCAL_CHECKPOINTS: dict[str, Path] = {
    spec.key: Path(spec.default_path)
    for spec in sampling_comparison.CHECKPOINT_SPECS
}

SCRIPT_FILES: tuple[str, ...] = (
    'bpe_sampling_comparison.py',
    'ettin_mdlm_data.py',
    'ettin_mdlm_checkpoint.py',
    'ettin_mdlm_objective.py',
    'ettin_mdlm_precision.py',
    'ettin_mdlm_sample.py',
    'net84_bpe_data.py',
    'net84_bpe_models.py',
    'net84_bpe_train.py',
    'masked_diffusion_text.py',
    'masked_diffusion_sampler.py',
    'masked_diffusion_memory_bench.py',
    'mask_paste.py',
    'inplace_prompt_grid.py',
)
SRC_FILES: tuple[str, ...] = (
    'checkpoints.py',
    'cuda_vram_autotune.py',
    'echarts_chart.py',
    'early_stopping.py',
    'heldout.py',
    'lr_schedule84.py',
    'phase_timer.py',
    'showdown_validator.py',
    'team_codec.py',
    'top50.py',
    'wandb_tracking.py',
)
DATA_FILES: tuple[str, ...] = (
    'regmb-vocabulary.json',
    'pokedex.json',
    'masked-lora-excluded-teams.json',
    'inplace-example-team.json',
    'nats_check_1024.npz',
)
VALIDATOR_ENTRIES: tuple[str, ...] = (
    'dist',
    'config',
    'node_modules',
    'validate-teams-batch.js',
    'package.json',
)

REMOTE_DRIVER_SCRIPT = r"""
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

REPO_ID = os.environ['BPE_COMP_REPO_ID']
CHECKPOINTS = [c for c in os.environ.get('BPE_COMP_CHECKPOINTS', 'ettin_allglobal,ettin_cd50,net84_bpe_cls').split(',') if c]
BSZ_ETTIN = os.environ.get('BPE_COMP_BSZ_ETTIN', '')
BSZ_NET84 = os.environ.get('BPE_COMP_BSZ_NET84', '')

WORK = Path('/tmp/bpe_comp_work')
OUT = Path('/tmp/bpe_comp_out')
CKPTS = Path('/tmp/bpe_comp_ckpts')
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'kept_teams').mkdir(parents=True, exist_ok=True)
CKPTS.mkdir(parents=True, exist_ok=True)

api = HfApi()


def sync_outputs(tag: str) -> None:
    print(f'[hf-driver] Syncing outputs to {REPO_ID} ({tag})...', flush=True)
    res_file = OUT / 'stage0_results.json'
    if res_file.is_file():
        api.upload_file(
            path_or_fileobj=str(res_file),
            path_in_repo='outputs/stage0_results.json',
            repo_id=REPO_ID,
            repo_type='dataset',
            commit_message=f'Update stage0_results.json ({tag})',
        )
    kept_dir = OUT / 'kept_teams'
    if kept_dir.is_dir() and any(kept_dir.glob('*.json')):
        api.upload_folder(
            folder_path=str(kept_dir),
            path_in_repo='outputs/kept_teams',
            repo_id=REPO_ID,
            repo_type='dataset',
            commit_message=f'Update kept_teams ({tag})',
        )
    log_file = OUT / 'screen.log'
    if log_file.is_file():
        api.upload_file(
            path_or_fileobj=str(log_file),
            path_in_repo='outputs/screen.log',
            repo_id=REPO_ID,
            repo_type='dataset',
            commit_message=f'Update screen.log ({tag})',
        )


print(f'[hf-driver] Downloading bundle and checkpoints from {REPO_ID}...', flush=True)
bundle_path = hf_hub_download(repo_id=REPO_ID, repo_type='dataset', filename='bpe_sampling_bundle.tar.gz')
with tarfile.open(bundle_path, 'r:gz') as tf:
    tf.extractall(WORK, filter='data')

ckpt_map = {
    'ettin_allglobal': 'enc_mdlm_full_17m_allglobal_wsd_cooldown.pt',
    'ettin_cd50': 'enc_mdlm_full_17m_phase_bundle_cd50.pt',
    'net84_bpe_cls': 'net84_bpe50k_cls_endpad_wsd_cooldown_best.pt',
}
for ck in CHECKPOINTS:
    fname = ckpt_map[ck]
    local_p = hf_hub_download(repo_id=REPO_ID, repo_type='dataset', filename=f'checkpoints/{fname}')
    dst = CKPTS / fname
    if not dst.exists():
        dst.symlink_to(local_p)

# Fail fast if outputs/stage0_results.json exists on Hub but fails to download, avoiding Hub overwrites.
has_prior_results = api.file_exists(
    repo_id=REPO_ID, repo_type='dataset', filename='outputs/stage0_results.json',
)
if has_prior_results:
    seed_dir = snapshot_download(repo_id=REPO_ID, repo_type='dataset', allow_patterns=['outputs/*'])
    seed_out = Path(seed_dir) / 'outputs'
    if not (seed_out / 'stage0_results.json').is_file():
        raise RuntimeError('Expected outputs/stage0_results.json in downloaded snapshot')
    (OUT / 'stage0_results.json').write_bytes((seed_out / 'stage0_results.json').read_bytes())
    if (seed_out / 'kept_teams').is_dir():
        for kf in (seed_out / 'kept_teams').glob('*.json'):
            (OUT / 'kept_teams' / kf.name).write_bytes(kf.read_bytes())
    print('[hf-driver] Seeded prior outputs from Hub.', flush=True)
else:
    print('[hf-driver] Starting fresh (no prior outputs/stage0_results.json on Hub).', flush=True)

import torch
props = torch.cuda.get_device_properties(0)
print(f'[hf-driver] GPU: {props.name} ({props.total_memory / (1024**3):.1f} GB VRAM)', flush=True)

env = {
    **os.environ,
    'PYTHONUNBUFFERED': '1',
    'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
    'HF_HUB_DISABLE_XET': '1',
}

try:
    for ck in CHECKPOINTS:
        t0 = time.perf_counter()
        print(
            f'[hf-driver] Starting checkpoint {ck} (bsz_ettin={BSZ_ETTIN or "auto"}, bsz_net84={BSZ_NET84 or "auto"})...',
            flush=True,
        )
        cmd = [
            sys.executable,
            str(WORK / 'repo/code/scripts/bpe_sampling_comparison.py'),
            'run',
            '--checkpoints', ck,
            '--device', 'cuda',
            '--precision', 'auto',
            '--ettin-allglobal-ckpt', str(CKPTS / ckpt_map['ettin_allglobal']),
            '--ettin-cd50-ckpt', str(CKPTS / ckpt_map['ettin_cd50']),
            '--net84-bpe-cls-ckpt', str(CKPTS / ckpt_map['net84_bpe_cls']),
            '--table-214k', str(WORK / 'lossdata84_foul_play_ridge_214k.npz'),
            '--showdown-dir', str(WORK / 'validator-913da36'),
            '--heldout-keys-json', str(WORK / 'heldout_set_copy_keys.json'),
            '--out-dir', str(OUT),
        ]
        if BSZ_ETTIN:
            cmd.extend(['--batch-size-ettin', BSZ_ETTIN])
        if BSZ_NET84:
            cmd.extend(['--batch-size-net84', BSZ_NET84])
        with (OUT / 'screen.log').open('a', encoding='utf-8') as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=str(WORK / 'repo/code'),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                lf.write(line)
                lf.flush()
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f'Checkpoint {ck} failed with exit code {rc}')
        print(f'[hf-driver] Finished {ck} in {time.perf_counter() - t0:.1f}s', flush=True)
        sync_outputs(f'after_{ck}')
finally:
    sync_outputs('final')
"""


def _expected_cells_for_checkpoint(ckpt_key: str) -> int:
    spec = sampling_comparison.CHECKPOINT_BY_KEY[ckpt_key]
    arm_count = len(sampling_comparison.ARMS_BY_FAMILY[spec.family])
    return arm_count * len(sampling_comparison.ASKS) * len(sampling_comparison.SEEDS)


def _remaining_checkpoints(local_out: Path, requested: Sequence[str]) -> list[str]:
    res_file = local_out / 'stage0_results.json'
    if not res_file.is_file():
        return list(requested)
    state = json.loads(res_file.read_text(encoding='utf-8'))
    checkpoints_state = state.get('checkpoints') or {}
    remaining: list[str] = []
    for ck in requested:
        ck_cells = (checkpoints_state.get(ck) or {}).get('cells') or {}
        completed = sum(len(arm_cells) for arm_cells in ck_cells.values())
        if completed < _expected_cells_for_checkpoint(ck):
            remaining.append(ck)
    return remaining


def _build_bundle(bundle_path: Path, heldout_keys: Sequence[str]) -> Path:
    """Create a self-contained tar.gz with scripts, src, data, validator, 214k table, and held-out keys."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='bpe_comp_bundle_') as td:
        ho_file = Path(td) / 'heldout_set_copy_keys.json'
        ho_file.write_text(json.dumps(list(heldout_keys)), encoding='utf-8')
        tmp = bundle_path.with_suffix('.tmp')
        with tarfile.open(tmp, 'w:gz', compresslevel=1) as tf:
            for name in SCRIPT_FILES:
                tf.add(_CODE_DIR / 'scripts' / name, arcname=f'repo/code/scripts/{name}')
            for name in SRC_FILES:
                tf.add(_CODE_DIR / 'src' / name, arcname=f'repo/code/src/{name}')
            for name in DATA_FILES:
                tf.add(_CODE_DIR / 'data' / name, arcname=f'repo/code/data/{name}')
            for entry in VALIDATOR_ENTRIES:
                p = VALIDATOR / entry
                if p.exists():
                    tf.add(p, arcname=f'validator-913da36/{entry}')
            tf.add(TABLE_LOCAL, arcname='lossdata84_foul_play_ridge_214k.npz')
            tf.add(ho_file, arcname='heldout_set_copy_keys.json')
        os.replace(tmp, bundle_path)
    return bundle_path


def _merge_results(local_blob: dict[str, Any], remote_blob: dict[str, Any]) -> dict[str, Any]:
    """Union-merge remote and local checkpoint cells so local work is never lost on sync."""
    merged = json.loads(json.dumps(remote_blob))
    if 'preflight' in local_blob and 'preflight' not in merged:
        merged['preflight'] = local_blob['preflight']
    merged_ckpts = merged.setdefault('checkpoints', {})
    for ck_key, local_ck in (local_blob.get('checkpoints') or {}).items():
        if ck_key not in merged_ckpts:
            merged_ckpts[ck_key] = local_ck
            continue
        rem_ck = merged_ckpts[ck_key]
        rem_cells = rem_ck.setdefault('cells', {})
        for arm_code, local_arm_cells in (local_ck.get('cells') or {}).items():
            target_arm_cells = rem_cells.setdefault(arm_code, {})
            for ckey, cell_val in local_arm_cells.items():
                if ckey not in target_arm_cells:
                    target_arm_cells[ckey] = cell_val
    return merged


def _import_hf_hub() -> Any:
    import huggingface_hub  # ty: ignore[import-not-found]

    return huggingface_hub


def _upload_stage(repo_id: str, local_out: Path, ckpt_keys: Sequence[str]) -> None:
    api = _import_hf_hub().HfApi()
    api.create_repo(repo_id=repo_id, repo_type='dataset', private=True, exist_ok=True)
    heldout_keys = sorted(HO.identities())
    assert len(heldout_keys) == 50, f'Expected 50 held-out keys, got {len(heldout_keys)}'

    bundle_path = local_out / 'bpe_sampling_bundle.tar.gz'
    print(f'[hf] Rebuilding bundle {bundle_path.name}...', flush=True)
    _build_bundle(bundle_path, heldout_keys)

    print(f'[hf] Uploading bundle to {repo_id}...', flush=True)
    api.upload_file(
        path_or_fileobj=str(bundle_path),
        path_in_repo='bpe_sampling_bundle.tar.gz',
        repo_id=repo_id,
        repo_type='dataset',
        commit_message='Upload BPE sampling comparison code, data, and validator bundle',
    )

    existing_files = set(api.list_repo_files(repo_id=repo_id, repo_type='dataset'))
    for ck in ckpt_keys:
        lp = LOCAL_CHECKPOINTS[ck]
        if not lp.is_file():
            raise FileNotFoundError(f'Missing checkpoint: {lp}')
        rp = f'checkpoints/{lp.name}'
        if rp in existing_files:
            print(f'[hf] Checkpoint {rp} already present on {repo_id}; skipping upload.', flush=True)
            continue
        print(f'[hf] Uploading {lp.name} ({lp.stat().st_size / 1e6:.1f} MB)...', flush=True)
        api.upload_file(
            path_or_fileobj=str(lp),
            path_in_repo=rp,
            repo_id=repo_id,
            repo_type='dataset',
            commit_message=f'Upload frozen checkpoint {lp.name}',
        )

    local_res = local_out / 'stage0_results.json'
    if local_res.is_file():
        print(f'[hf] Uploading seed stage0_results.json to {repo_id}...', flush=True)
        api.upload_file(
            path_or_fileobj=str(local_res),
            path_in_repo='outputs/stage0_results.json',
            repo_id=repo_id,
            repo_type='dataset',
            commit_message='Seed existing completed cells',
        )
    local_kept = local_out / 'kept_teams'
    if local_kept.is_dir() and any(local_kept.glob('*.json')):
        print(f'[hf] Uploading seed kept_teams to {repo_id}...', flush=True)
        api.upload_folder(
            folder_path=str(local_kept),
            path_in_repo='outputs/kept_teams',
            repo_id=repo_id,
            repo_type='dataset',
            commit_message='Seed existing kept legal teams',
        )

    with tempfile.TemporaryDirectory(prefix='hf_driver_') as td:
        drv = Path(td) / 'run_hf_job.py'
        drv.write_text(REMOTE_DRIVER_SCRIPT.lstrip(), encoding='utf-8')
        api.upload_file(
            path_or_fileobj=str(drv),
            path_in_repo='run_hf_job.py',
            repo_id=repo_id,
            repo_type='dataset',
            commit_message='Upload HF Jobs driver script',
        )
    print(f'[hf] Upload complete -> https://huggingface.co/datasets/{repo_id}', flush=True)


def _sync_local(repo_id: str, local_out: Path) -> int:
    local_out.mkdir(parents=True, exist_ok=True)
    local_kept = local_out / 'kept_teams'
    local_kept.mkdir(parents=True, exist_ok=True)
    snap = Path(_import_hf_hub().snapshot_download(repo_id=repo_id, repo_type='dataset', allow_patterns=['outputs/*']))
    rem_out = snap / 'outputs'
    rem_res = rem_out / 'stage0_results.json'
    if not rem_res.is_file():
        raise FileNotFoundError(f'No outputs/stage0_results.json found in {repo_id}')

    local_res = local_out / 'stage0_results.json'
    remote_blob = json.loads(rem_res.read_text(encoding='utf-8'))
    if local_res.is_file():
        local_blob = json.loads(local_res.read_text(encoding='utf-8'))
        merged_blob = _merge_results(local_blob, remote_blob)
    else:
        merged_blob = remote_blob

    tmp = local_res.with_suffix('.tmp')
    tmp.write_text(json.dumps(merged_blob, indent=1, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, local_res)

    if (rem_out / 'kept_teams').is_dir():
        for kf in (rem_out / 'kept_teams').glob('*.json'):
            target = local_kept / Path(kf.name).name
            tmp_kf = target.with_suffix('.tmp')
            tmp_kf.write_bytes(kf.read_bytes())
            os.replace(tmp_kf, target)
    if (rem_out / 'screen.log').is_file():
        (local_out / 'hf_screen.log').write_bytes((rem_out / 'screen.log').read_bytes())

    total_cells = sum(
        len(v)
        for ck in (merged_blob.get('checkpoints') or {}).values()
        for v in (ck.get('cells') or {}).values()
    )
    expected_total = sum(
        _expected_cells_for_checkpoint(spec.key)
        for spec in sampling_comparison.CHECKPOINT_SPECS
    )
    print(f'[hf] Synced {total_cells}/{expected_total} cells into {local_res}', flush=True)
    return total_cells


def _launch_job(args: argparse.Namespace) -> int:
    local_out = Path(args.out_dir)
    todo_ckpts = _remaining_checkpoints(local_out, args.checkpoints)
    if not todo_ckpts:
        print('[hf] All requested cells are already complete locally.', flush=True)
        return 0
    _upload_stage(args.repo_id, local_out, todo_ckpts)

    bootstrap = (
        'set -euo pipefail; '
        'if ! command -v curl >/dev/null 2>&1 || ! command -v xz >/dev/null 2>&1; then '
        'apt-get -qq update && apt-get -qq install -y curl xz-utils ca-certificates; fi; '
        'curl -fsSL https://nodejs.org/dist/v22.14.0/node-v22.14.0-linux-x64.tar.xz '
        '| tar -xJ -C /usr/local --strip-components=1; '
        'node -v; '
        'python -m pip install -q --upgrade "huggingface_hub>=0.30" transformers==5.27.0 "pydantic>=2.0"; '
        'python -c "import os, shutil; from huggingface_hub import hf_hub_download; '
        'p = hf_hub_download(repo_id=os.environ[\'BPE_COMP_REPO_ID\'], repo_type=\'dataset\', filename=\'run_hf_job.py\'); '
        'shutil.copyfile(p, \'/tmp/run_hf_job.py\')"; '
        'python /tmp/run_hf_job.py'
    )
    cmd = [
        'hf', 'jobs', 'run',
        '--flavor', args.flavor,
        '--timeout', args.timeout,
        '--secrets', 'HF_TOKEN',
        '-e', f'BPE_COMP_REPO_ID={args.repo_id}',
        '-e', f'BPE_COMP_CHECKPOINTS={",".join(todo_ckpts)}',
        '-e', f'BPE_COMP_BSZ_ETTIN={args.batch_size_ettin or ""}',
        '-e', f'BPE_COMP_BSZ_NET84={args.batch_size_net84 or ""}',
        '-e', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
        '-e', 'HF_HUB_DISABLE_XET=1',
    ]
    if args.detach:
        cmd.append('--detach')
    cmd.extend([args.image, 'bash', '-lc', bootstrap])
    print(f'[hf] Launching HF Job ({args.flavor}, timeout={args.timeout}, checkpoints={todo_ckpts})...', flush=True)
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Hugging Face Jobs runner for BPE sampling comparison')
    p.add_argument('command', choices=('upload', 'launch', 'sync'))
    p.add_argument('--repo-id', default=DEFAULT_REPO_ID)
    p.add_argument('--flavor', default=DEFAULT_FLAVOR)
    p.add_argument('--image', default=DEFAULT_IMAGE)
    p.add_argument('--timeout', default=DEFAULT_TIMEOUT)
    p.add_argument('--batch-size-ettin', type=int, default=None, help='Leave unset to auto-detect from remote GPU VRAM')
    p.add_argument('--batch-size-net84', type=int, default=None, help='Leave unset to auto-detect from remote GPU VRAM')
    p.add_argument('--detach', action='store_true', default=False)
    p.add_argument('--out-dir', default=str(DEFAULT_LOCAL_OUT))
    p.add_argument(
        '--checkpoints',
        nargs='+',
        choices=tuple(LOCAL_CHECKPOINTS.keys()),
        default=list(LOCAL_CHECKPOINTS.keys()),
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == 'upload':
        _upload_stage(args.repo_id, Path(args.out_dir), args.checkpoints)
        return 0
    if args.command == 'sync':
        _sync_local(args.repo_id, Path(args.out_dir))
        return 0
    return _launch_job(args)


if __name__ == '__main__':
    raise SystemExit(main())
