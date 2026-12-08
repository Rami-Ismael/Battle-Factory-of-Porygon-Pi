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
import json
import sys
import time
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from colab_transport import (
    ColabSession,
    SubprocessColabCli,
    log,
    mkdir_script,
    pull_offline_wandb,
    resolve_lock_file,
    sync_offline_wandb,
)

RUNS_ROOT = Path.home() / 'vgc-data/ettin_17m_phase_change'
BUNDLE_LOCAL = RUNS_ROOT / 'ettin_17m_phase_bundle_colab.tar.gz'
LOCK_FILE = resolve_lock_file()
DEFAULT_MATCHED_EPOCHS = '1,5,10,20,30,33,40,50,60,70,80'
TERMINAL_REASONS = frozenset({'early_stopping', 'epoch_cap'})


def remote_workspace_ready(vm: ColabSession) -> bool:
    res = vm.exec_python(
        (
            "import importlib.metadata; from pathlib import Path\n"
            "ok = Path('/content/ettin_work/repo/code/scripts/ettin_mdlm_train.py').exists() "
            "and Path('/content/ettin_work/repo/code/scripts/ettin_mdlm_eval.py').exists() "
            "and importlib.metadata.version('transformers') == '4.57.3'\n"
            "print('READY' if ok else 'NOT_READY', flush=True)"
        ),
        remote_timeout=30,
        timeout=60,
        check=False,
    )
    if not res.ok:
        raise RuntimeError(f'remote_workspace_ready failed (rc={res.returncode}): {res.stderr[-400:]}')
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if 'READY' in lines:
        return True
    if 'NOT_READY' in lines:
        return False
    raise RuntimeError(f'remote_workspace_ready ambiguous output: {res.stdout[-400:]!r}')


def _ensure_remote_init_checkpoint(vm: ColabSession, arm: str, init_from_ckpt: Path | None) -> str | None:
    if init_from_ckpt is None:
        return None
    remote_init_ckpt = f'/content/init_ckpts/{init_from_ckpt.name}'
    chk = vm.exec_python(
        f"from pathlib import Path; print('EXISTS' if Path({remote_init_ckpt!r}).exists() else 'MISSING')",
        remote_timeout=30,
        timeout=60,
        check=True,
    )
    if 'MISSING' in chk.stdout:
        vm.exec_python(mkdir_script('/content/init_ckpts', clean=False), remote_timeout=30, timeout=60, check=True)
        log(f'[{arm}] Uploading init checkpoint {init_from_ckpt.name}...')
        vm.upload(init_from_ckpt, remote_init_ckpt)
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
    vm: ColabSession,
    arm: str,
    local_arm_dir: Path,
    init_from_ckpt: Path | None = None,
) -> str | None:
    remote_init_ckpt = _ensure_remote_init_checkpoint(vm, arm, init_from_ckpt)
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
    res = vm.exec_python(probe_py, remote_timeout=30, timeout=60, check=True)
    out = res.stdout.strip()
    if 'SKIP_RUNNING' in out:
        return remote_init_ckpt
    if 'has_resume=1' in out and _parse_remote_ep(out) >= local_ep:
        return remote_init_ckpt
    log(f'[{arm}] Uploading local resume state (local ep {local_ep} > remote ep {_parse_remote_ep(out)})...')
    vm.exec_python(mkdir_script(f'/content/outputs/{arm}', clean=False), remote_timeout=30, timeout=60, check=True)
    for fname in (f'{arm}_resume.pt', f'{arm}.pt', f'{arm}.json', f'{arm}_wandb_id.txt'):
        fpath = local_arm_dir / fname
        if fpath.exists():
            vm.upload(fpath, f'/content/outputs/{arm}/{fname}')
    log(f'[{arm}] Uploaded local resume state.')
    return remote_init_ckpt


def ensure_session_and_setup(
    vm: ColabSession,
    gpu: str,
    arm: str,
    local_arm_dir: Path,
    *,
    global_attn_n: int | None,
    init_from_ckpt: Path | None,
    max_active_sessions: int,
) -> str | None:
    prov = vm.provision([gpu], max_active=max_active_sessions, new_timeout=180)
    if not prov.reused:
        log(f'Session {vm.name!r} READY.')

    if not remote_workspace_ready(vm):
        log(f'Uploading bundle and running setup on {vm.name!r}...')
        vm.upload(BUNDLE_LOCAL, '/content/ettin_17m_phase_bundle_colab.tar.gz')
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
        res = vm.exec_python(setup_py, remote_timeout=180, timeout=240, check=True)
        if 'SETUP_OK' not in res.stdout:
            raise RuntimeError(f'setup_py did not print SETUP_OK:\n{res.stdout}\n{res.stderr}')
        log(f'Setup complete: {res.last_line()}')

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
        run_remote_detached_and_wait(vm, f'cuda-preflight:{arm}', cmd, f'/content/outputs/logs/cuda_preflight_{arm}.log')
        vm.download('/content/outputs/cuda_preflight_17m.json', preflight_local, required=True, timeout=120)
        pf = json.loads(preflight_local.read_text())
        if not pf.get('passed'):
            raise RuntimeError(f'CUDA preflight FAILED: {preflight_local}')
        log(
            f'[{arm}] CUDA preflight PASSED: gpu={pf.get("gpu_name")} '
            f'bf16_max_diff={pf["bf16_parity"]["max_logit_diff"]:.4f} '
            f'probe_sec={pf.get("constraint_probe_benchmark", {}).get("seconds")} '
            f'global_attn_n={pf.get("global_attn_every_n_layers")}'
        )

    return ensure_remote_resume_state(vm, arm, local_arm_dir, init_from_ckpt=init_from_ckpt)


def launch_training_if_needed(
    vm: ColabSession,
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
    res = vm.exec_python(check_and_launch, remote_timeout=45, timeout=90, check=True)
    return res.stdout.strip()


def heartbeat(vm: ColabSession, arm: str) -> tuple[bool, str]:
    code = f"""
import subprocess
gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader']).decode().strip()
ps = subprocess.check_output(['bash', '-c', 'ps aux | grep ettin_mdlm_train | grep {arm} | grep -v grep || true']).decode().strip()
print('ALIVE', 'RUNNING' if ps else 'STOPPED', '| GPU:', gpu, flush=True)
"""
    res = vm.exec_python(code, remote_timeout=30, timeout=60, check=False)
    if not res.ok:
        return False, f'heartbeat error rc={res.returncode}'
    line = res.last_line()
    return ('RUNNING' in line), line


def _download_epoch_checkpoints(
    vm: ColabSession,
    arm: str,
    local_arm_dir: Path,
    data: dict[str, Any],
    ep: int,
    stop_reason: str,
    matched_epochs: set[int],
) -> None:
    vm.download(
        f'/content/outputs/{arm}/{arm}_wandb_id.txt', local_arm_dir / f'{arm}_wandb_id.txt',
        required=False, timeout=60,
    )
    if data.get('best_epoch') == ep or ep == 0 or stop_reason in TERMINAL_REASONS:
        vm.download(f'/content/outputs/{arm}/{arm}.pt', local_arm_dir / f'{arm}.pt', required=False, timeout=300)
    if ep == 1 or ep % 3 == 0 or stop_reason in TERMINAL_REASONS:
        vm.download(
            f'/content/outputs/{arm}/{arm}_resume.pt', local_arm_dir / f'{arm}_resume.pt',
            required=False, timeout=420,
        )
    if ep in matched_epochs:
        ep_dir = local_arm_dir / arm
        ep_dir.mkdir(parents=True, exist_ok=True)
        ep_name = f'{arm}_ep{ep:02d}.pt'
        vm.download(f'/content/outputs/{arm}/{arm}/{ep_name}', ep_dir / ep_name, required=False, timeout=300)
    if stop_reason in TERMINAL_REASONS:
        vm.download(
            f'/content/outputs/{arm}/{arm}_final.pt', local_arm_dir / f'{arm}_final.pt',
            required=False, timeout=300,
        )
        ep_dir = local_arm_dir / arm
        ep_dir.mkdir(parents=True, exist_ok=True)
        for mep in sorted(matched_epochs):
            ep_name = f'{arm}_ep{mep:02d}.pt'
            if not (ep_dir / ep_name).exists():
                vm.download(f'/content/outputs/{arm}/{arm}/{ep_name}', ep_dir / ep_name, required=False, timeout=300)


def sync_epoch_files(
    vm: ColabSession,
    arm: str,
    local_arm_dir: Path,
    last_synced_ep: int,
    matched_epochs: set[int],
) -> tuple[int, dict[str, Any] | None]:
    local_arm_dir.mkdir(parents=True, exist_ok=True)
    json_local = local_arm_dir / f'{arm}.json'
    log_local = RUNS_ROOT / f'{arm}.log'
    got_json = vm.download(f'/content/outputs/{arm}/{arm}.json', json_local, required=False, timeout=60)
    vm.download(f'/content/outputs/logs/{arm}.log', log_local, required=False, timeout=60)
    if not got_json or not json_local.exists():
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
        _download_epoch_checkpoints(vm, arm, local_arm_dir, data, ep, stop_reason, matched_epochs)
        sync_offline_wandb(
            pull_offline_wandb(vm, remote_root='/content/outputs/wandb', local_root=local_arm_dir / 'wandb_sync'),
        )
        log(f'[{arm}] local backup synced at ep {ep:02d}.')
        return ep, data
    return last_synced_ep, data


def run_remote_detached_and_wait(vm: ColabSession, tag: str, cmd_list: list[str], log_remote: str) -> None:
    launched = vm.launch_detached(
        cmd_list,
        log_path=log_remote,
        cwd='/content/ettin_work/repo/code',
        env={'PYTHONUNBUFFERED': '1'},
        append=False,
    )
    pid = launched.pid or (launched.stdout.split()[-1] if launched.stdout.split() else '')
    log(f'[{tag}] launched remote pid={pid}')
    vm.wait_pid(pid, log_path=log_remote, label=tag)


def run_stage2_on_gpu(vm: ColabSession, arm: str) -> None:
    eval_dir_local = RUNS_ROOT / 'eval'
    eval_dir_local.mkdir(parents=True, exist_ok=True)
    stage2_remote = f'/content/outputs/eval/stage2_{arm}.json'
    stage2_local = eval_dir_local / f'stage2_{arm}.json'
    if stage2_local.exists():
        return
    run_remote_detached_and_wait(
        vm,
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
    vm.download(stage2_remote, stage2_local, required=True, timeout=120)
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

    vm = ColabSession(args.session, SubprocessColabCli(lock_file=LOCK_FILE))
    last_synced_ep = -1
    log(
        f'Starting Colab supervisor for {args.arm} (session={args.session}, gpu={args.gpu}, '
        f'schedule={args.lr_schedule}, global_attn_n={args.global_attn_every_n_layers}, '
        f'mask_mix={args.mask_mix}, loss_weighting={args.loss_weighting})'
    )
    while True:
        try:
            remote_init_ckpt = ensure_session_and_setup(
                vm,
                args.gpu,
                args.arm,
                local_arm_dir,
                global_attn_n=args.global_attn_every_n_layers,
                init_from_ckpt=init_ckpt,
                max_active_sessions=args.max_active_sessions,
            )
            launch_msg = launch_training_if_needed(vm, args=args, remote_init_ckpt=remote_init_ckpt)
            log(f'[{args.arm}] launch check: {launch_msg}')

            while True:
                time.sleep(args.heartbeat_sec)
                if not vm.exists():
                    log(f'[{args.arm}] Session {args.session!r} vanished — will re-provision and --resume!')
                    break
                running, hb_line = heartbeat(vm, args.arm)
                log(f'[{args.arm}] heartbeat: {hb_line}')
                last_synced_ep, data = sync_epoch_files(vm, args.arm, local_arm_dir, last_synced_ep, matched_set)
                stop_reason = (data or {}).get('stop_reason', 'running')
                if stop_reason in TERMINAL_REASONS:
                    log(f'[{args.arm}] TRAINING FINISHED ({stop_reason} at ep {data.get("stopped_epoch")}, best_ep={data.get("best_epoch")})!')
                    run_stage2_on_gpu(vm, args.arm)
                    log(f'[{args.arm}] Stopping Colab session {args.session!r} to stop compute burn...')
                    vm.stop()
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
