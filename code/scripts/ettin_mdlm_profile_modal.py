"""Modal NVIDIA L4 runner for the Pretrained Ettin 17M diagnostic profiler (`#620`).

Runs `code/scripts/ettin_mdlm_profile.py` on a single Modal NVIDIA L4 GPU (`$0.80/hr`, matching the
active Google Colab L4 `644`-token all-global attention, `global_batch=128`, `amp_bf16`,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--target-vram-frac 0.85` recipe).
Persists full traces, `cProfile` dumps, CUDA memory snapshots, and `profile_receipt.json` into the
`vgc-train84` Modal volume under `/vol/ettin_17m_profile_620/<tag>/`, and writes the receipt JSON
and Markdown summary locally under `~/vgc-data/ettin_17m_profile_620/<tag>/`.

Usage:
    modal run code/scripts/ettin_mdlm_profile_modal.py
    modal run code/scripts/ettin_mdlm_profile_modal.py --smoke
    modal run code/scripts/ettin_mdlm_profile_modal.py --tag after_621 --train-timing-steps 16
    modal run code/scripts/ettin_mdlm_profile_modal.py --tag weights_mode_629 --phases none --weights-mode-sweep
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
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
LOCAL_OUT_ROOT = HOME / 'vgc-data/ettin_17m_profile_620'

VOLUME_NAME = 'vgc-train84'
HF_VOLUME_NAME = 'vgc-hf-cache'
VOLUME = '/vol'
HF_CACHE = '/hf-cache'
VOL_SUBDIR = 'ettin_17m_profile_620'
GPU = 'L4'
PRICE_PER_HOUR_USD = 0.80
# Mirrors `ettin_mdlm_objective.MASKED_TOKEN_SELECTIONS` (this launcher does not import torch); a test keeps them equal.
MASKED_TOKEN_SELECTIONS: tuple[str, ...] = ('nonzero', 'all_slots', 'host_noise')
CPU, MEMORY_MB = 4.0, 24_576
# 60 min: `--weights-mode-sweep` recompiles the model for each of its 5 compiled arms.
TIMEOUT_SECONDS = 60 * 60

SCRIPT_FILES: tuple[str, ...] = (
    'ettin_mdlm_data.py',
    'ettin_mdlm_checkpoint.py',
    'ettin_mdlm_objective.py',
    'ettin_mdlm_sample.py',
    'ettin_mdlm_launch.py',
    'ettin_mdlm_precision.py',
    'ettin_mdlm_train.py',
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
    'showdown_validator.py',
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


COMMIT_INTERVAL_SECONDS = 180.0


def _stream(
    cmd: list[str],
    log_path: Path,
    env: dict[str, str],
    commit,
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
        with open(log_path, 'w') as lf, subprocess.Popen(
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


def build_profile_cmd(
    *,
    out_dir: str,
    scale: str = '17m',
    global_attn_every_n_layers: int = 1,
    global_batch: int = 128,
    micro_batch: int = 0,
    val_batch: int = 0,
    legality_batch: int = 0,
    target_vram_frac: float = 0.85,
    train_timing_steps: int = 12,
    train_profile_steps: int = 4,
    val_rows: int = 0,
    legality_teams: int = 64,
    legality_steps: int = 324,
    profile_decode_steps: int = 16,
    phases: str = '',
    train_batch_sweep: str = '',
    precision_sweep: bool = False,
    opt_sweep: bool = False,
    weights_mode_sweep: bool = False,
    compile_model: bool = True,
    compile_lm_head_chunk: bool = True,
    ce_chunk_tokens: int = 2048,
    masked_token_selection: str = 'nonzero',
    smoke: bool = False,
) -> list[str]:
    cmd = [
        sys.executable,
        '-u',
        f'{REMOTE_CODE}/scripts/ettin_mdlm_profile.py',
        '--scale', scale,
        '--init-mode', 'pretrained',
        '--table', REMOTE_TABLE,
        '--out-dir', out_dir,
        '--device', 'cuda',
        '--amp-bf16',
        '--compile' if compile_model else '--no-compile',
        '--compile-lm-head-chunk' if compile_lm_head_chunk else '--no-compile-lm-head-chunk',
        '--ce-chunk-tokens', str(int(ce_chunk_tokens)),
        '--masked-token-selection', masked_token_selection,
        '--global-attn-every-n-layers', str(int(global_attn_every_n_layers)),
        '--global-batch', str(int(global_batch)),
        '--micro-batch', str(int(micro_batch)),
        '--val-batch', str(int(val_batch)),
        '--legality-batch', str(int(legality_batch)),
        '--target-vram-frac', str(float(target_vram_frac)),
        '--showdown-dir', REMOTE_VALIDATOR,
    ]
    if phases:
        cmd += ['--phases', phases]
    if train_batch_sweep:
        cmd += ['--train-batch-sweep', train_batch_sweep]
    if precision_sweep:
        cmd.append('--precision-sweep')
    if opt_sweep:
        cmd.append('--opt-sweep')
    if weights_mode_sweep:
        cmd.append('--weights-mode-sweep')
    if smoke:
        cmd.append('--smoke')
    else:
        cmd += [
            '--train-timing-steps', str(int(train_timing_steps)),
            '--train-profile-steps', str(int(train_profile_steps)),
            '--val-rows', str(int(val_rows)),
            '--legality-teams', str(int(legality_teams)),
            '--legality-steps', str(int(legality_steps)),
            '--profile-decode-steps', str(int(profile_decode_steps)),
        ]
    return cmd


try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    image = (
        modal.Image.from_registry('node:22-bookworm-slim', add_python='3.11')
        .apt_install('build-essential')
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
    app = modal.App('ettin-17m-profile-620')

    @app.function(
        image=image,
        gpu=GPU,
        cpu=CPU,
        memory=MEMORY_MB,
        timeout=TIMEOUT_SECONDS,
        volumes={VOLUME: volume, HF_CACHE: hf_volume},
    )
    def run_profile_remote(
        tag: str = 'l4_baseline',
        scale: str = '17m',
        global_attn_every_n_layers: int = 1,
        global_batch: int = 128,
        micro_batch: int = 0,
        val_batch: int = 0,
        legality_batch: int = 0,
        target_vram_frac: float = 0.85,
        train_timing_steps: int = 12,
        train_profile_steps: int = 4,
        val_rows: int = 0,
        legality_teams: int = 64,
        legality_steps: int = 324,
        profile_decode_steps: int = 16,
        phases: str = '',
        train_batch_sweep: str = '',
        precision_sweep: bool = False,
        opt_sweep: bool = False,
        weights_mode_sweep: bool = False,
        compile_model: bool = True,
        compile_lm_head_chunk: bool = True,
        ce_chunk_tokens: int = 2048,
        masked_token_selection: str = 'nonzero',
        smoke: bool = False,
    ) -> dict[str, str]:
        out_dir = Path(VOLUME) / VOL_SUBDIR / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / 'profile.log'
        env = dict(
            os.environ,
            PYTHONUNBUFFERED='1',
            PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
            HF_HUB_DISABLE_XET='1',
            HF_HOME=HF_CACHE,
        )
        cmd = build_profile_cmd(
            out_dir=str(out_dir),
            scale=scale,
            global_attn_every_n_layers=global_attn_every_n_layers,
            global_batch=global_batch,
            micro_batch=micro_batch,
            val_batch=val_batch,
            legality_batch=legality_batch,
            target_vram_frac=target_vram_frac,
            train_timing_steps=train_timing_steps,
            train_profile_steps=train_profile_steps,
            val_rows=val_rows,
            legality_teams=legality_teams,
            legality_steps=legality_steps,
            profile_decode_steps=profile_decode_steps,
            phases=phases,
            train_batch_sweep=train_batch_sweep,
            precision_sweep=precision_sweep,
            opt_sweep=opt_sweep,
            weights_mode_sweep=weights_mode_sweep,
            compile_model=compile_model,
            compile_lm_head_chunk=compile_lm_head_chunk,
            ce_chunk_tokens=ce_chunk_tokens,
            masked_token_selection=masked_token_selection,
            smoke=smoke,
        )

        rc = _stream(cmd, log_path, env, volume.commit)
        hf_volume.commit()
        if rc != 0:
            raise RuntimeError(f'ettin_mdlm_profile.py failed on Modal L4 (rc={rc})')
        return {
            'receipt_json': (out_dir / 'profile_receipt.json').read_text(),
            'summary_md': (out_dir / 'profile_summary.md').read_text(),
            'volume_out_dir': str(out_dir),
        }

    @app.local_entrypoint()
    def main(
        tag: str = 'l4_baseline',
        scale: str = '17m',
        global_attn_every_n_layers: int = 1,
        global_batch: int = 128,
        micro_batch: int = 0,
        val_batch: int = 0,
        legality_batch: int = 0,
        target_vram_frac: float = 0.85,
        train_timing_steps: int = 12,
        train_profile_steps: int = 4,
        val_rows: int = 0,
        legality_teams: int = 64,
        legality_steps: int = 324,
        profile_decode_steps: int = 16,
        phases: str = '',
        train_batch_sweep: str = '',
        precision_sweep: bool = False,
        opt_sweep: bool = False,
        weights_mode_sweep: bool = False,
        compile_model: bool = True,
        compile_lm_head_chunk: bool = True,
        ce_chunk_tokens: int = 2048,
        masked_token_selection: str = 'nonzero',
        smoke: bool = False,
    ) -> None:
        if masked_token_selection not in MASKED_TOKEN_SELECTIONS:
            raise ValueError(f'Unknown masked_token_selection {masked_token_selection!r}')
        missing = [str(p) for p in (TABLE_LOCAL, *(VALIDATOR / e for e in VALIDATOR_ENTRIES)) if not p.exists()]
        if missing:
            raise FileNotFoundError(f'Missing required local Modal asset(s) before launch: {missing}')
        print(
            f'[ettin_mdlm_profile_modal] Launching {tag} on Modal {GPU} (${PRICE_PER_HOUR_USD:.2f}/hr, '
            f'smoke={smoke}, global_batch={global_batch}, all_global={global_attn_every_n_layers == 1}, '
            f'compile={compile_model}, compile_lm_head_chunk={compile_lm_head_chunk}, ce_chunk_tokens={ce_chunk_tokens}, '
            f'masked_token_selection={masked_token_selection})',
            flush=True,
        )
        t0 = time.time()
        payload = run_profile_remote.remote(
            tag=tag,
            scale=scale,
            global_attn_every_n_layers=global_attn_every_n_layers,
            global_batch=global_batch,
            micro_batch=micro_batch,
            val_batch=val_batch,
            legality_batch=legality_batch,
            target_vram_frac=target_vram_frac,
            train_timing_steps=train_timing_steps,
            train_profile_steps=train_profile_steps,
            val_rows=val_rows,
            legality_teams=legality_teams,
            legality_steps=legality_steps,
            profile_decode_steps=profile_decode_steps,
            phases=phases,
            train_batch_sweep=train_batch_sweep,
            precision_sweep=precision_sweep,
            opt_sweep=opt_sweep,
            weights_mode_sweep=weights_mode_sweep,
            compile_model=compile_model,
            compile_lm_head_chunk=compile_lm_head_chunk,
            ce_chunk_tokens=ce_chunk_tokens,
            masked_token_selection=masked_token_selection,
            smoke=smoke,
        )
        wall_min = (time.time() - t0) / 60.0
        est_cost = PRICE_PER_HOUR_USD * (wall_min / 60.0)
        local_dir = LOCAL_OUT_ROOT / tag
        local_dir.mkdir(parents=True, exist_ok=True)
        receipt = json.loads(payload['receipt_json'])
        receipt['modal_wall_minutes'] = round(wall_min, 2)
        receipt['modal_est_cost_usd'] = round(est_cost, 4)
        receipt['modal_volume_dir'] = payload['volume_out_dir']
        (local_dir / 'profile_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        (local_dir / 'profile_summary.md').write_text(payload['summary_md'])
        print(payload['summary_md'], flush=True)
        print(
            f'[ettin_mdlm_profile_modal] Saved to {local_dir} | wall={wall_min:.2f} min | est_cost=${est_cost:.4f}',
            flush=True,
        )
