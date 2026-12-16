"""General, flag-driven Modal NVIDIA GPU runner for Pretrained Ettin MDLM training (`ettin_mdlm_train.py`).

Runs CUDA preflight + VRAM auto-tuning (`ettin_mdlm_preflight.py --mode cuda-preflight --target-vram-frac 0.85`,
cached per `(gpu_name, scale, global_batch, guided_legality_mode, compile_model, ce_chunk_tokens, target_vram_frac)`)
followed by `ettin_mdlm_train.py` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, persisting every epoch's
authoritative JSON, checkpoints, logs, and offline Weights & Biases run to the `vgc-train84` Modal volume.

Usage:
    modal run code/scripts/ettin_mdlm_modal.py::main --run-name smoke_b256 --global-batch 256 --smoke
    modal run code/scripts/ettin_mdlm_modal.py::main --run-name preflight_b256 --global-batch 256 --preflight-only
    modal run code/scripts/ettin_mdlm_modal.py::run_batch --specs-file /path/to/specs.json
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pydantic import BaseModel, ConfigDict, model_validator
from pathlib import Path
from typing import Any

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
GPU = 'L4'
PRICE_PER_HOUR_USD = 0.80
CPU, MEMORY_MB = 4.0, 24_576
TIMEOUT_SECONDS = 6 * 3600
COMMIT_INTERVAL_SECONDS = 180.0

SCRIPT_FILES: tuple[str, ...] = (
    'ettin_mdlm_data.py',
    'ettin_mdlm_checkpoint.py',
    'ettin_mdlm_objective.py',
    'ettin_mdlm_precision.py',
    'ettin_mdlm_sample.py',
    'ettin_mdlm_launch.py',
    'ettin_mdlm_train.py',
    'ettin_mdlm_eval.py',
    'ettin_mdlm_preflight.py',
    'ettin_mdlm_profile.py',
    'masked_diffusion_text.py',
    'masked_diffusion_sampler.py',
    'masked_diffusion_memory_bench.py',
    'mask_paste.py',
    'inplace_prompt_grid.py',
)
SRC_FILES: tuple[str, ...] = (
    'cuda_vram_autotune.py',
    'phase_timer.py',
    'team_codec.py',
    'lr_schedule84.py',
    'early_stopping.py',
    'wandb_tracking.py',
    'checkpoints.py',
    'matchup_cache_metrics.py',
    'showdown_validator.py',
)
DATA_FILES: tuple[str, ...] = (
    'regmb-vocabulary.json',
    'pokedex.json',
    'masked-lora-excluded-teams.json',
    'inplace-example-team.json',
    'nats_check_1024.npz',
    'ettin_17m_control_curve.json',
)
VALIDATOR_ENTRIES: tuple[str, ...] = (
    'dist',
    'config',
    'node_modules',
    'validate-teams-batch.js',
    'package.json',
)
PACKAGES: tuple[str, ...] = (
    'torch==2.7.1',
    'numpy==2.2.6',
    'transformers==5.27.0',
    'tokenizers>=0.23.1,<0.24.0',
    'pydantic>=2.0',
    'jaxtyping>=0.3.11',
    'beartype>=0.23',
    'wandb==0.19.11',
)


class ModalRunSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    run_name: str
    reader_name: str = ''
    scale: str = '17m'
    init_mode: str = 'pretrained'
    epochs: int = 80
    stop_after_epoch: int | None = None
    global_batch: int = 256
    peak_lr: float = 3e-4
    min_lr: float | None = None
    lr_schedule: str = 'wsd_constant'
    warmup_steps: int = 500
    weight_decay: float = 0.01
    adam_beta2: float = 0.98
    grad_clip: float = 1.0
    ema_decay: float = 0.998
    patience: int = 0
    best_metric: str = 'unguided_illegal_share'
    stop_metric: str = 'val_loss'
    global_attn_every_n_layers: int = 1
    mask_mix: str = '0.0,0.0,1.0'
    loss_weighting: str = 'weighted_ce'
    shuffle_moves: bool = True
    val_shuffle_slots: bool = True
    seed: int = 0
    weights_mode: str = 'fp32'
    compile_model: bool = True
    ce_chunk_tokens: int = 2048
    masked_token_selection: str = 'nonzero'
    legality_teams: int = 64
    legality_steps: int = 324
    unguided_legality_teams: int = 64
    guided_legality_mode: str = 'off'
    guided_legality_every: int | None = None
    guided_decoding_order: str = 'confidence'
    unguided_decoding_order: str = 'random'
    constraint_probe_teams: int = 64
    matched_epochs: str = '1,5,10,15,20'
    target_vram_frac: float = 0.85
    wandb_group: str = ''
    wandb_mode: str = 'offline'
    vol_subdir: str = 'ettin_17m_modal'
    resume: bool = True
    smoke: bool = False
    reprobe: bool = False
    preflight_only: bool = False

    @model_validator(mode='after')
    def _validate_spec(self) -> ModalRunSpec:
        if self.masked_token_selection not in MASKED_TOKEN_SELECTIONS:
            raise ValueError(
                f'Unknown masked_token_selection {self.masked_token_selection!r}; choose from {MASKED_TOKEN_SELECTIONS}'
            )
        return self


_SPEC_FIELD_NAMES = frozenset(ModalRunSpec.model_fields)


# Mirrors `ettin_mdlm_objective.MASKED_TOKEN_SELECTIONS` (this launcher does not import torch); a test keeps them equal.
MASKED_TOKEN_SELECTIONS: tuple[str, ...] = ('nonzero', 'all_slots', 'host_noise')


def spec_from_mapping(data: Mapping[str, Any]) -> ModalRunSpec:
    unknown = sorted(set(data) - _SPEC_FIELD_NAMES)
    if unknown:
        raise ValueError(f'Unknown ModalRunSpec fields: {", ".join(unknown)}')
    if not data.get('run_name'):
        raise ValueError('ModalRunSpec requires a non-empty run_name')
    return ModalRunSpec(**dict(data))


def load_specs_file(path: Path) -> list[ModalRunSpec]:
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, list):
        return [spec_from_mapping(item) for item in raw]
    if not isinstance(raw, dict) or not isinstance(raw.get('arms'), list):
        raise ValueError(f'Specs file {path} must be a JSON list or an object with an "arms" list')
    shared = raw.get('shared') or {}
    if not isinstance(shared, dict):
        raise ValueError(f'Specs file {path} "shared" field must be a JSON object')
    specs: list[ModalRunSpec] = []
    for arm in raw['arms']:
        if not isinstance(arm, dict):
            raise ValueError(f'Each entry in {path} "arms" must be a JSON object')
        merged = {**shared, **arm}
        specs.append(spec_from_mapping(merged))
    return specs


def preflight_receipt_filename(scale: str, global_batch: int, guided_legality_mode: str) -> str:
    return f'cuda_preflight_{scale}_b{int(global_batch)}_guided_{guided_legality_mode}.json'


def _expected_legality_teams_cap(spec: ModalRunSpec) -> int:
    if spec.guided_legality_mode == 'off':
        return int(spec.unguided_legality_teams)
    return max(int(spec.legality_teams), int(spec.unguided_legality_teams))


def receipt_matches_spec(receipt: Mapping[str, Any], spec: ModalRunSpec, *, gpu_name: str) -> bool:
    if not isinstance(receipt, Mapping) or not receipt.get('passed'):
        return False
    rec = receipt.get('recommended_batches')
    if not isinstance(rec, Mapping) or not rec.get('passed'):
        return False
    cap = rec.get('legality_teams_cap')
    return (
        str(receipt.get('gpu_name') or '') == str(gpu_name)
        and str(receipt.get('scale') or '') == spec.scale
        and receipt.get('global_attn_every_n_layers') == spec.global_attn_every_n_layers
        and bool(receipt.get('compile_model')) == bool(spec.compile_model)
        and int(receipt.get('ce_chunk_tokens') or 0) == int(spec.ce_chunk_tokens)
        and str(receipt.get('guided_legality_mode') or '') == spec.guided_legality_mode
        and int(rec.get('global_batch') or 0) == int(spec.global_batch)
        and math.isclose(float(rec.get('target_vram_frac') or 0.0), float(spec.target_vram_frac), abs_tol=1e-6)
        and (cap is None or int(cap) == _expected_legality_teams_cap(spec))
    )


def build_container_env(
    *,
    base_env: Mapping[str, str] | None = None,
    wandb_dir: str | None = None,
) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env.update({
        'PYTHONUNBUFFERED': '1',
        'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
        'HF_HUB_DISABLE_XET': '1',
        'HF_HOME': HF_CACHE,
    })
    if wandb_dir:
        env['WANDB_DIR'] = wandb_dir
    return env


def build_preflight_cmd(spec: ModalRunSpec, *, out_dir: str) -> list[str]:
    return [
        sys.executable,
        '-u',
        f'{REMOTE_CODE}/scripts/ettin_mdlm_preflight.py',
        '--mode', 'cuda-preflight',
        '--scale', spec.scale,
        '--table', REMOTE_TABLE,
        '--out-dir', out_dir,
        '--global-attn-every-n-layers', str(int(spec.global_attn_every_n_layers)),
        '--compile' if spec.compile_model else '--no-compile',
        '--ce-chunk-tokens', str(int(spec.ce_chunk_tokens)),
        '--global-batch', str(int(spec.global_batch)),
        '--legality-teams', str(int(spec.legality_teams)),
        '--unguided-legality-teams', str(int(spec.unguided_legality_teams)),
        '--guided-legality-mode', spec.guided_legality_mode,
        '--target-vram-frac', str(float(spec.target_vram_frac)),
        '--showdown-dir', REMOTE_VALIDATOR,
    ]


def _non_default_step_flags(spec: ModalRunSpec) -> list[str]:
    """Trainer flags for weight precision and masked-token selection, emitted only when they leave the default."""
    flags: list[str] = []
    if spec.weights_mode != 'fp32':
        flags += ['--weights-mode', spec.weights_mode]
    if spec.masked_token_selection != 'nonzero':
        flags += ['--masked-token-selection', spec.masked_token_selection]
    return flags


def build_train_cmd(
    spec: ModalRunSpec,
    *,
    out_dir: str,
    receipt_path: str | None = None,
    recommended_batches: Mapping[str, Any] | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        '-u',
        f'{REMOTE_CODE}/scripts/ettin_mdlm_train.py',
        '--scale', spec.scale,
        '--init-mode', spec.init_mode,
        '--table', REMOTE_TABLE,
        '--out-dir', out_dir,
        '--run-name', spec.run_name,
        '--epochs', '1' if spec.smoke else str(int(spec.epochs)),
        '--global-batch', str(int(spec.global_batch)),
        '--peak-lr', str(float(spec.peak_lr)),
        '--lr-schedule', spec.lr_schedule,
        '--warmup-steps', str(int(spec.warmup_steps)),
        '--weight-decay', str(float(spec.weight_decay)),
        '--adam-beta2', str(float(spec.adam_beta2)),
        '--grad-clip', str(float(spec.grad_clip)),
        '--ema-decay', str(float(spec.ema_decay)),
        '--patience', str(int(spec.patience)),
        '--best-metric', spec.best_metric,
        '--stop-metric', spec.stop_metric,
        '--global-attn-every-n-layers', str(int(spec.global_attn_every_n_layers)),
        '--mask-mix', spec.mask_mix,
        '--loss-weighting', spec.loss_weighting,
        '--shuffle-moves' if spec.shuffle_moves else '--no-shuffle-moves',
        '--val-shuffle-slots' if spec.val_shuffle_slots else '--no-val-shuffle-slots',
        '--seed', str(int(spec.seed)),
        '--device', 'cuda',
        '--amp-bf16',
        '--tf32',
        '--pin-memory',
        '--prefetch-batches', '2',
        '--compile' if spec.compile_model else '--no-compile',
        '--ce-chunk-tokens', str(int(spec.ce_chunk_tokens)),
        '--guided-legality-mode', spec.guided_legality_mode,
        '--guided-decoding-order', spec.guided_decoding_order,
        '--unguided-decoding-order', spec.unguided_decoding_order,
        '--constraint-probe-teams', str(int(spec.constraint_probe_teams)),
        '--matched-epochs', spec.matched_epochs,
        '--target-vram-frac', str(float(spec.target_vram_frac)),
        '--showdown-dir', REMOTE_VALIDATOR,
        '--wandb-mode', 'disabled' if spec.smoke else spec.wandb_mode,
    ]
    if spec.guided_legality_mode == 'stride' and spec.guided_legality_every is not None:
        cmd += ['--guided-legality-every', str(int(spec.guided_legality_every))]
    cmd += _non_default_step_flags(spec)
    if spec.reader_name:
        cmd += ['--reader-name', spec.reader_name]
    if spec.min_lr is not None:
        cmd += ['--min-lr', str(float(spec.min_lr))]
    if spec.wandb_group and not spec.smoke:
        cmd += ['--wandb-group', spec.wandb_group]
    if spec.stop_after_epoch is not None and not spec.smoke:
        cmd += ['--stop-after-epoch', str(int(spec.stop_after_epoch))]
    if spec.resume and not spec.smoke:
        cmd.append('--resume')

    if recommended_batches is not None and receipt_path:
        cmd += [
            '--micro-batch', str(int(recommended_batches['micro_batch'])),
            '--val-batch', str(int(recommended_batches['val_batch'])),
            '--legality-batch', str(int(recommended_batches['legality_batch'])),
            '--no-auto-batch',
            '--vram-receipt', receipt_path,
        ]
    else:
        cmd.append('--auto-batch')

    if spec.smoke:
        cmd += [
            '--smoke',
            '--max-train-rows', '512',
            '--max-val-rows', '64',
            '--legality-teams', '8',
            '--unguided-legality-teams', '8',
            '--legality-steps', '16',
        ]
    else:
        cmd += [
            '--legality-teams', str(int(spec.legality_teams)),
            '--unguided-legality-teams', str(int(spec.unguided_legality_teams)),
            '--legality-steps', str(int(spec.legality_steps)),
        ]
    return cmd


def _stream(
    cmd: list[str],
    log_path: Path,
    env: dict[str, str],
    commit: Callable[[], None],
    *,
    commit_interval: float = COMMIT_INTERVAL_SECONDS,
    cwd: str = REMOTE_CODE,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stop_evt = threading.Event()
    commit_lock = threading.Lock()

    def _safe_commit() -> None:
        with commit_lock:
            commit()

    def _heartbeat() -> None:
        while not stop_evt.wait(commit_interval):
            _safe_commit()

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()
    try:
        with open(log_path, 'a') as lf, subprocess.Popen(
            cmd,
            env=env,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                lf.write(line)
                lf.flush()
            rc = proc.wait()
    finally:
        stop_evt.set()
        hb_thread.join(timeout=5.0)
    _safe_commit()
    return rc


def _run_spec_in_container(spec: ModalRunSpec, *, commit: Callable[[], None]) -> dict[str, Any]:
    import torch

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    root_dir = Path(VOLUME) / spec.vol_subdir
    preflight_dir = root_dir / 'preflight'
    arm_dir = root_dir / spec.run_name
    preflight_dir.mkdir(parents=True, exist_ok=True)
    arm_dir.mkdir(parents=True, exist_ok=True)

    receipt_name = preflight_receipt_filename(spec.scale, spec.global_batch, spec.guided_legality_mode)
    receipt_path = preflight_dir / receipt_name
    env = build_container_env(wandb_dir=str(arm_dir))

    receipt: dict[str, Any] | None = None
    if receipt_path.is_file() and not spec.reprobe:
        try:
            loaded = json.loads(receipt_path.read_text())
            if receipt_matches_spec(loaded, spec, gpu_name=gpu_name):
                receipt = loaded
                print(f'[ettin_mdlm_modal] Reusing valid preflight receipt: {receipt_path}', flush=True)
        except (OSError, ValueError):
            receipt = None

    if receipt is None:
        tmp_pf = preflight_dir / f'_run_{spec.run_name}'
        tmp_pf.mkdir(parents=True, exist_ok=True)
        pf_cmd = build_preflight_cmd(spec, out_dir=str(tmp_pf))
        pf_log = preflight_dir / f'{receipt_path.stem}.log'
        print(f'[ettin_mdlm_modal] Running CUDA preflight on {gpu_name}: {" ".join(pf_cmd)}', flush=True)
        rc = _stream(pf_cmd, pf_log, env, commit)
        raw_receipt = tmp_pf / f'cuda_preflight_{spec.scale}.json'
        if rc != 0 or not raw_receipt.is_file():
            raise RuntimeError(f'CUDA preflight failed for {spec.run_name} (rc={rc})')
        receipt = json.loads(raw_receipt.read_text())
        if not receipt_matches_spec(receipt, spec, gpu_name=gpu_name):
            raise RuntimeError(f'CUDA preflight did not pass compatibility check for {spec.run_name}')
        shutil.copy2(raw_receipt, receipt_path)
        commit()

    rec_batches = receipt['recommended_batches']
    if spec.preflight_only:
        return {
            'mode': 'preflight_only',
            'run_name': spec.run_name,
            'gpu_name': gpu_name,
            'receipt_path': str(receipt_path),
            'recommended_batches': {k: v for k, v in rec_batches.items() if k != 'probes'},
            'bf16_parity': receipt.get('bf16_parity'),
            'compiled_train_vram': receipt.get('compiled_train_vram'),
            'sample_previews': receipt.get('sample_previews'),
            'minutes': round((time.perf_counter() - t0) / 60.0, 2),
        }

    tr_cmd = build_train_cmd(
        spec,
        out_dir=str(arm_dir),
        receipt_path=str(receipt_path),
        recommended_batches=rec_batches,
    )
    print(f'[ettin_mdlm_modal] Launching training for {spec.run_name} on {gpu_name}', flush=True)
    rc = _stream(tr_cmd, arm_dir / 'train.log', env, commit)
    if rc != 0:
        raise RuntimeError(f'Training failed for {spec.run_name} (rc={rc})')

    result_path = arm_dir / f'{spec.run_name}.json'
    summary = json.loads(result_path.read_text()) if result_path.is_file() else {}
    last_curve = (summary.get('curves') or [{}])[-1]
    last_ung = last_curve.get('unguided_legality') or {}
    return {
        'run_name': spec.run_name,
        'reader_name': summary.get('reader_name', spec.reader_name),
        'gpu_name': gpu_name,
        'vol_dir': str(arm_dir),
        'minutes': round((time.perf_counter() - t0) / 60.0, 2),
        'stop_reason': summary.get('stop_reason'),
        'stopped_epoch': summary.get('stopped_epoch'),
        'best_epoch': summary.get('best_epoch'),
        'best_metric': summary.get('best_metric'),
        'best_metric_value': summary.get('best_metric_value'),
        'best_val_loss': summary.get('best_val_loss'),
        'best_val_loss_epoch': summary.get('best_val_loss_epoch'),
        'last_epoch_val_loss': last_curve.get('val_loss'),
        'last_epoch_unguided_illegal_share': last_ung.get('illegal_share'),
        'recommended_batches': {k: v for k, v in rec_batches.items() if k != 'probes'},
    }


try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    image = (
        modal.Image.from_registry('node:22-bookworm-slim', add_python='3.11')
        .apt_install('build-essential', 'ca-certificates')
        .pip_install(*PACKAGES)
        .env({
            'PYTHONUNBUFFERED': '1',
            'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
            'HF_HUB_DISABLE_XET': '1',
        })
    )
    for _name in SCRIPT_FILES:
        image = image.add_local_file(CODE_DIR / 'scripts' / _name, f'{REMOTE_CODE}/scripts/{_name}')
    for _name in SRC_FILES:
        image = image.add_local_file(CODE_DIR / 'src' / _name, f'{REMOTE_CODE}/src/{_name}')
    for _name in DATA_FILES:
        image = image.add_local_file(CODE_DIR / 'data' / _name, f'{REMOTE_CODE}/data/{_name}')
    for _entry in VALIDATOR_ENTRIES:
        _local = VALIDATOR / _entry
        _remote = f'{REMOTE_VALIDATOR}/{_entry}'
        if _local.exists():
            image = (
                image.add_local_dir(_local, _remote, ignore=['**/__pycache__/**', '**/.git/**'])
                if _local.is_dir()
                else image.add_local_file(_local, _remote)
            )
    if TABLE_LOCAL.is_file():
        image = image.add_local_file(TABLE_LOCAL, REMOTE_TABLE)

    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    hf_volume = modal.Volume.from_name(HF_VOLUME_NAME, create_if_missing=True)
    app = modal.App('ettin-mdlm-train')

    @app.function(
        image=image,
        gpu=GPU,
        cpu=CPU,
        memory=MEMORY_MB,
        timeout=TIMEOUT_SECONDS,
        volumes={VOLUME: volume, HF_CACHE: hf_volume},
    )
    def run_arm_remote(spec_dict: dict[str, Any]) -> dict[str, Any]:
        spec = spec_from_mapping(spec_dict)

        def _commit() -> None:
            volume.commit()
            hf_volume.commit()

        return _run_spec_in_container(spec, commit=_commit)

    def _check_local_assets() -> None:
        missing = [str(p) for p in (TABLE_LOCAL, *(VALIDATOR / e for e in VALIDATOR_ENTRIES)) if not p.exists()]
        if missing:
            raise FileNotFoundError(f'Missing required local assets for Modal image: {missing}')

    @app.local_entrypoint()
    def main(
        run_name: str = 'enc_mdlm_full_17m_b256_lr3e4',
        reader_name: str = '',
        scale: str = '17m',
        init_mode: str = 'pretrained',
        epochs: int = 80,
        stop_after_epoch: int = 0,
        global_batch: int = 256,
        peak_lr: float = 3e-4,
        min_lr: float = -1.0,
        lr_schedule: str = 'wsd_constant',
        warmup_steps: int = 500,
        weight_decay: float = 0.01,
        adam_beta2: float = 0.98,
        grad_clip: float = 1.0,
        ema_decay: float = 0.998,
        patience: int = 0,
        global_attn_every_n_layers: int = 1,
        mask_mix: str = '0.0,0.0,1.0',
        loss_weighting: str = 'weighted_ce',
        seed: int = 0,
        weights_mode: str = 'fp32',
        compile_model: bool = True,
        ce_chunk_tokens: int = 2048,
        masked_token_selection: str = 'nonzero',
        legality_teams: int = 64,
        legality_steps: int = 324,
        unguided_legality_teams: int = 64,
        guided_legality_mode: str = 'off',
        wandb_group: str = '',
        vol_subdir: str = 'ettin_17m_modal',
        smoke: bool = False,
        reprobe: bool = False,
        preflight_only: bool = False,
    ) -> None:
        _check_local_assets()
        spec = ModalRunSpec(
            run_name=run_name,
            reader_name=reader_name,
            scale=scale,
            init_mode=init_mode,
            epochs=epochs,
            stop_after_epoch=stop_after_epoch if stop_after_epoch > 0 else None,
            global_batch=global_batch,
            peak_lr=peak_lr,
            min_lr=min_lr if min_lr >= 0.0 else None,
            lr_schedule=lr_schedule,
            warmup_steps=warmup_steps,
            weight_decay=weight_decay,
            adam_beta2=adam_beta2,
            grad_clip=grad_clip,
            ema_decay=ema_decay,
            patience=patience,
            global_attn_every_n_layers=global_attn_every_n_layers,
            mask_mix=mask_mix,
            loss_weighting=loss_weighting,
            seed=seed,
            weights_mode=weights_mode,
            compile_model=compile_model,
            ce_chunk_tokens=ce_chunk_tokens,
            masked_token_selection=masked_token_selection,
            legality_teams=legality_teams,
            legality_steps=legality_steps,
            unguided_legality_teams=unguided_legality_teams,
            guided_legality_mode=guided_legality_mode,
            wandb_group=wandb_group,
            vol_subdir=vol_subdir,
            smoke=smoke,
            reprobe=reprobe,
            preflight_only=preflight_only,
        )
        print(f'[ettin_mdlm_modal] Launching {spec.run_name} on Modal {GPU}...', flush=True)
        out = run_arm_remote.remote(spec.model_dump())
        print(json.dumps(out, indent=2), flush=True)

    @app.local_entrypoint()
    def run_batch(
        specs_file: str,
        preflight_only: bool = False,
        smoke: bool = False,
        reprobe: bool = False,
    ) -> None:
        _check_local_assets()
        specs = load_specs_file(Path(specs_file))
        overrides = {'preflight_only': preflight_only, 'smoke': smoke, 'reprobe': reprobe}
        payloads = [{**s.model_dump(), **{k: v for k, v in overrides.items() if v}} for s in specs]
        names = [p['run_name'] for p in payloads]
        print(f'[ettin_mdlm_modal] Spawning {len(payloads)} arm(s) in parallel on Modal {GPU}: {names}', flush=True)
        handles = [run_arm_remote.spawn(p) for p in payloads]
        results = [h.get() for h in handles]
        print(json.dumps(results, indent=2), flush=True)
