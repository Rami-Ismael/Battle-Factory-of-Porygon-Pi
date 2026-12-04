"""Self-contained Google Colab GPU runner for Net84 (Matched-214k) EDM2 diagnostics + post-hoc EMA sweep (#541).

Builds a compact runtime bundle, provisions a dedicated Colab GPU session (`A100` with `L4` fallback)
through the local `colab` CLI (cooperating with ~/vgc-data/ettin_17m_runs/colab_cli.lock), runs:
  1. The instrumented 80-epoch `foul_play_ridge_214k_edm2_diag` training run (saving raw, fixed-0.999,
     and 4 power-function EMA snapshot tracks every 4 epochs + per-epoch training dynamics and rule_shares).
  2. The full post-hoc EMA sweep (`eval_net84_phema_sweep.py`: No EMA, Fixed 0.999 EMA, and 9 post-hoc
     power-function EMA profiles x CFG 1.0 / 2.0 / 4.0 + epoch 20/40/60/80 trajectories) on the same warm GPU.
  3. Downloads the authoritative JSONs, checkpoints, manifest, and logs locally, then stops the Colab VM.

Usage:
    /tmp/vgc-pilot/.venv/bin/python -u code/scripts/colab_net84_edm2_diag.py --gpu A100
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
HOME = Path.home()
RUNTIME = HOME / ".local/share/vgc-pilot-runtime"
CHECKPOINTS = RUNTIME / "lossdown"
RESULTS = HOME / "Documents/code/vgc-team-generator-pilot/results"
PILOT_SRC = Path("/tmp/vgc-pilot/src").resolve()
VALIDATOR = RUNTIME / "validator-913da36"

ARM = "foul_play_ridge_214k_edm2_diag"
CKPT_NAME = "stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_edm2_diag_cap80"
BUNDLE_LOCAL = HOME / "vgc-data/net84_edm2_diag_colab_bundle.tar.gz"
LOCK_FILE = HOME / "vgc-data/ettin_17m_runs/colab_cli.lock"
COLAB_BIN = "/Users/ramiismael/.local/bin/colab"

BOOT = r'''
import importlib.abc, os, runpy, sys, torch
assert torch.cuda.is_available(), "no CUDA device"
GPU_NAME = torch.cuda.get_device_name(0)
DEVICE_MODULES = ("diffusion", "propose")
class CudaDevice(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name not in DEVICE_MODULES: return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"): continue
            spec = finder.find_spec(name, path, target)
            if spec is not None: break
        else: return None
        run = spec.loader.exec_module
        def exec_module(module):
            run(module); module.DEV = "cuda"
            print(f"[colab] {name}.DEV -> cuda ({GPU_NAME})", flush=True)
        spec.loader.exec_module = exec_module
        return spec
sys.meta_path.insert(0, CudaDevice())
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
'''


def log(msg: str) -> None:
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


@contextlib.contextmanager
def colab_lock():
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_FILE, "w") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def run_colab(args: list[str], *, stdin_text: str | None = None, timeout: int = 180, check: bool = True):
    env = dict(os.environ)
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "65")
    env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "2")
    env.setdefault("COLAB_CLI_RETRY_BACKOFF", "10")
    with colab_lock():
        proc = subprocess.run([COLAB_BIN, *args], input=stdin_text, text=True, capture_output=True, timeout=timeout, env=env)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"colab {' '.join(args)} failed (rc={proc.returncode}):\n"
            f"STDOUT: {proc.stdout[-800:]}\nSTDERR: {proc.stderr[-800:]}"
        )
    return proc


def _tar_filter(tarinfo: tarfile.TarInfo):
    parts = Path(tarinfo.name).parts
    if any(p in ("__pycache__", ".git", ".pytest_cache") for p in parts):
        return None
    if tarinfo.name.endswith(".pyc") or ".bak" in Path(tarinfo.name).name:
        return None
    return tarinfo


def build_bundle(out_path: Path = BUNDLE_LOCAL) -> Path:
    """Package code/src, eval_net84_phema_sweep.py, pilot_src, validator, and Matched-214k + shuffled tables."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = [
        (CODE_DIR / "src", "repo/code/src"),
        (CODE_DIR / "scripts/eval_net84_phema_sweep.py", "repo/code/scripts/eval_net84_phema_sweep.py"),
        (PILOT_SRC, "pilot_src"),
        (RUNTIME / "data", "runtime/data"),
        (RUNTIME / "files/learnset_true.json", "runtime/files/learnset_true.json"),
        (RUNTIME / "files/top50_evs.json", "runtime/files/top50_evs.json"),
        (RUNTIME / "teams/reg_mb", "runtime/teams/reg_mb"),
        (VALIDATOR / "dist", "runtime/validator-913da36/dist"),
        (VALIDATOR / "config", "runtime/validator-913da36/config"),
        (VALIDATOR / "node_modules", "runtime/validator-913da36/node_modules"),
        (VALIDATOR / "validate-teams-batch.js", "runtime/validator-913da36/validate-teams-batch.js"),
        (VALIDATOR / "package.json", "runtime/validator-913da36/package.json"),
        (RESULTS / "lossdata84_foul_play_ridge_214k.npz", "results/lossdata84_foul_play_ridge_214k.npz"),
        (RESULTS / "lossdata84_shuffled_only.npz", "results/lossdata84_shuffled_only.npz"),
        (RESULTS / "heldout_next50_evs.json", "results/heldout_next50_evs.json"),
        (CHECKPOINTS / "F1_final_medium_noheldout_regmb_v3.pt", "lossdown/F1_final_medium_noheldout_regmb_v3.pt"),
    ]
    missing = [str(src) for src, _ in items if not src.exists()]
    if missing:
        raise FileNotFoundError(f"Missing bundle inputs: {missing}")
    tmp = out_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
        for src, arcname in items:
            tf.add(src, arcname=arcname, filter=_tar_filter)
    tmp.replace(out_path)
    log(f"Built bundle {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def upload_chunked(session: str, local_path: Path, remote_path: str, chunk_mb: int = 20) -> None:
    size = local_path.stat().st_size
    if size <= chunk_mb * 1024 * 1024:
        run_colab(["upload", "-s", session, str(local_path), remote_path], timeout=300)
        return
    h = hashlib.sha256()
    with open(local_path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    expected_sha = h.hexdigest()
    tmp_remote = f"/content/tmp_chunks_{local_path.name}"
    run_colab(["exec", "-s", session, "--timeout", "30"],
              stdin_text=f"import shutil; from pathlib import Path; d=Path({tmp_remote!r}); shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True, exist_ok=True)",
              timeout=60)
    parts: list[str] = []
    chunk_bytes = chunk_mb * 1024 * 1024
    with tempfile.TemporaryDirectory(prefix="colab_up_") as td:
        with open(local_path, "rb") as src:
            idx = 0
            while buf := src.read(chunk_bytes):
                pname = f"part_{idx:03d}"
                pfile = Path(td) / pname
                pfile.write_bytes(buf)
                run_colab(["upload", "-s", session, str(pfile), f"{tmp_remote}/{pname}"], timeout=180)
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
    res = run_colab(["exec", "-s", session, "--timeout", "60"], stdin_text=reassemble, timeout=90)
    if "UPLOAD_OK" not in res.stdout:
        raise RuntimeError(f"Chunked upload failed: {res.stdout}\n{res.stderr}")


CHARTS_OUT = HOME / "vgc-data/results/net84_edm2_diag_charts"
DONE_SENTINEL = HOME / "vgc-data/net84_edm2_diag_colab_done.json"


def parse_active_sessions(stdout: str) -> list[str]:
    """Extract active Colab session names from `colab sessions` output."""
    names = []
    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("[") and "]" in s:
            names.append(s[1:s.index("]")])
    return names


def active_sessions() -> list[str]:
    res = run_colab(["sessions"], timeout=45, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"colab sessions failed: {(res.stderr or res.stdout)[-300:]}")
    return parse_active_sessions(res.stdout)


def _try_provision_once(session: str, gpu: str) -> str | None:
    status = run_colab(["status", "-s", session], timeout=45, check=False)
    if status.returncode == 0 and "not found" not in (status.stdout + status.stderr).lower():
        log(f"Reusing existing Colab session {session!r}.")
        return gpu
    order = [gpu] + [g for g in ("L4", "A100") if g != gpu]
    for cand in order:
        log(f"Provisioning Colab {cand} session {session!r}...")
        res = run_colab(["new", "-s", session, "--gpu", cand], timeout=180, check=False)
        if res.returncode == 0:
            log(f"Session {session!r} provisioned on {cand}.")
            return cand
        log(f"GPU {cand} unavailable: {(res.stderr or res.stdout)[-240:]}")
    return None


def provision_session(session: str, gpu: str, *, wait_for_slot: bool = False, wait_poll_sec: int = 300, max_active_sessions: int = 2) -> str:
    """Provision a Colab GPU session, optionally waiting until an active slot frees up."""
    while True:
        if wait_for_slot:
            try:
                active = active_sessions()
            except Exception as exc:
                log(f"Transient error listing Colab sessions: {exc}; retrying in {wait_poll_sec}s...")
                time.sleep(wait_poll_sec)
                continue
            if session not in active and len(active) >= max_active_sessions:
                log(f"Waiting for a Colab GPU slot ({len(active)}/{max_active_sessions} active: {active}); re-checking in {wait_poll_sec}s...")
                time.sleep(wait_poll_sec)
                continue
        chosen = _try_provision_once(session, gpu)
        if chosen is not None:
            return chosen
        if not wait_for_slot:
            raise RuntimeError(f"Could not provision Colab GPU session {session!r}")
        log(f"Provisioning refused/unavailable; retrying in {wait_poll_sec}s...")
        time.sleep(wait_poll_sec)


def setup_remote(session: str, bundle_path: Path) -> None:
    log("Uploading bundle to Colab VM...")
    upload_chunked(session, bundle_path, "/content/net84_edm2_diag_colab_bundle.tar.gz")
    laptop_home = str(HOME)
    setup_py = f"""
import os, shutil, subprocess, sys, tarfile, torch
from pathlib import Path
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'Need bf16-capable CUDA GPU'
print('GPU:', torch.cuda.get_device_name(0), '| PyTorch:', torch.__version__, '| bf16:', torch.cuda.is_bf16_supported(), flush=True)
if shutil.which('node') is None:
    subprocess.check_call(['apt-get', '-qq', 'update'])
    subprocess.check_call(['apt-get', '-qq', 'install', '-y', 'nodejs'])
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'beartype', 'jaxtyping', 'tqdm', 'wandb'])
WORK = Path('/content/vgc_work')
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True)
with tarfile.open('/content/net84_edm2_diag_colab_bundle.tar.gz', 'r:gz') as tf:
    tf.extractall(WORK, filter='data')
OUT = Path('/content/vgc_outputs')
for sub in ('lossdown', 'results', 'logs', 'wandb'):
    (OUT / sub).mkdir(parents=True, exist_ok=True)
shutil.copy2(WORK / 'lossdown/F1_final_medium_noheldout_regmb_v3.pt', OUT / 'lossdown/F1_final_medium_noheldout_regmb_v3.pt')
for fn in ('lossdata84_foul_play_ridge_214k.npz', 'lossdata84_shuffled_only.npz', 'heldout_next50_evs.json'):
    shutil.copy2(WORK / 'results' / fn, OUT / 'results' / fn)
FAKE_HOME = Path({laptop_home!r})
RUNTIME = FAKE_HOME / '.local/share/vgc-pilot-runtime'
RESULTS_DIR = FAKE_HOME / 'Documents/code/vgc-team-generator-pilot/results'
for link, target in [
    (RUNTIME / 'data', WORK / 'runtime/data'),
    (RUNTIME / 'files', WORK / 'runtime/files'),
    (RUNTIME / 'teams', WORK / 'runtime/teams'),
    (RUNTIME / 'validator-913da36', WORK / 'runtime/validator-913da36'),
    (RUNTIME / 'lossdown', OUT / 'lossdown'),
    (RESULTS_DIR, OUT / 'results'),
    (Path('/tmp/vgc-pilot/src'), WORK / 'pilot_src'),
    (Path('/tmp/vgc-pilot/data'), WORK / 'runtime/data'),
    (Path('/tmp/vgc-pilot/learnset_true.json'), WORK / 'runtime/files/learnset_true.json'),
    (Path('/tmp/vgc-pilot/top50_evs.json'), WORK / 'runtime/files/top50_evs.json'),
    (Path('/tmp/vgc-pilot/vgc-bench/teams'), WORK / 'runtime/teams'),
    (Path('/tmp/vgc-pilot/vgc-bench/pokemon-showdown'), WORK / 'runtime/validator-913da36'),
]:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        shutil.rmtree(link) if (link.is_dir() and not link.is_symlink()) else link.unlink()
    link.symlink_to(target)
print('SETUP_OK', flush=True)
"""
    res = run_colab(["exec", "-s", session, "--timeout", "240"], stdin_text=setup_py, timeout=300)
    log(res.stdout.strip())
    if "SETUP_OK" not in res.stdout:
        raise RuntimeError(f"Remote setup failed:\n{res.stdout}\n{res.stderr}")


def launch_remote_job(session: str, *, job_name: str, script_rel: str, script_args: list[str], log_remote: str, done_flag: str) -> None:
    import json
    cfg = dict(
        home=str(HOME),
        boot=BOOT,
        script=f"/content/vgc_work/repo/code/{script_rel}",
        args=list(script_args),
        log_remote=log_remote,
        done_flag=done_flag,
    )
    cfg_json = json.dumps(cfg)
    launch_py = f"""
import json, os, subprocess, sys
from pathlib import Path
cfg = json.loads({cfg_json!r})
Path(cfg['done_flag']).unlink(missing_ok=True)
cfg_path = Path('/content/cfg_{job_name}.json')
cfg_path.write_text(json.dumps(cfg))
wrapper = Path('/content/run_{job_name}.py')
wrapper.write_text('''import json, os, subprocess, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text())
env = dict(os.environ, HOME=cfg['home'], PYTHONUNBUFFERED='1', WANDB_DIR='/content/vgc_outputs/wandb', WANDB_MODE='offline', PYTORCH_CUDA_ALLOC_CONF=os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True'))
cmd = [sys.executable, '-u', '-c', cfg['boot'], cfg['script'], *cfg['args']]
with open(cfg['log_remote'], 'w') as lf:
    rc = subprocess.call(cmd, env=env, cwd='/content/vgc_work/repo/code', stdout=lf, stderr=subprocess.STDOUT)
Path(cfg['done_flag']).write_text(str(rc))
''')
p = subprocess.Popen([sys.executable, '-u', str(wrapper), str(cfg_path)], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('LAUNCHED_PID', p.pid, flush=True)
"""
    res = run_colab(["exec", "-s", session, "--timeout", "45"], stdin_text=launch_py, timeout=60)
    log(f"[{job_name}] {res.stdout.strip()}")
    if "LAUNCHED_PID" not in res.stdout:
        raise RuntimeError(f"Failed to launch {job_name}: {res.stdout}\n{res.stderr}")


def _probe_remote_job(session: str, log_remote: str, done_flag: str) -> str:
    probe = f"""
from pathlib import Path
df, lp = Path({done_flag!r}), Path({log_remote!r})
tail = ''
if lp.exists():
    lines = [ln for ln in lp.read_text(errors='replace').splitlines() if ln.strip()]
    tail = lines[-1] if lines else ''
if df.exists():
    print('DONE', df.read_text().strip(), '|', tail, flush=True)
else:
    print('RUNNING |', tail, flush=True)
"""
    res = run_colab(["exec", "-s", session, "--timeout", "45"], stdin_text=probe, timeout=60)
    lines = [ln for ln in res.stdout.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def wait_for_remote_job(session: str, *, job_name: str, log_remote: str, done_flag: str, heartbeat_sec: int = 120) -> int:
    last_line = ""
    failures = 0
    while True:
        try:
            out = _probe_remote_job(session, log_remote, done_flag)
            failures = 0
        except Exception as exc:
            failures += 1
            log(f"[{job_name}] transient poll error ({failures}/5): {exc}")
            if failures >= 5:
                raise
            time.sleep(min(30, heartbeat_sec))
            continue
        if out != last_line:
            log(f"[{job_name}] {out}")
            last_line = out
        if out.startswith("DONE "):
            return int(out.split()[1])
        time.sleep(heartbeat_sec)


def download_outputs(session: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    snap_local = CHECKPOINTS / f"{CKPT_NAME}_phema"
    snap_local.mkdir(parents=True, exist_ok=True)
    files = [
        (f"/content/vgc_outputs/results/{CKPT_NAME}.json", RESULTS / f"{CKPT_NAME}.json"),
        (f"/content/vgc_outputs/results/{CKPT_NAME}_phema_sweep.json", RESULTS / f"{CKPT_NAME}_phema_sweep.json"),
        (f"/content/vgc_outputs/logs/{CKPT_NAME}.log", RESULTS / f"{CKPT_NAME}_colab.log"),
        (f"/content/vgc_outputs/logs/{CKPT_NAME}_phema_sweep.log", RESULTS / f"{CKPT_NAME}_phema_sweep_colab.log"),
        (f"/content/vgc_outputs/lossdown/{CKPT_NAME}.pt", CHECKPOINTS / f"{CKPT_NAME}.pt"),
        (f"/content/vgc_outputs/lossdown/{CKPT_NAME}_best_phema.pt", CHECKPOINTS / f"{CKPT_NAME}_best_phema.pt"),
        (f"/content/vgc_outputs/lossdown/{CKPT_NAME}_phema/manifest.json", snap_local / "manifest.json"),
    ]
    for remote, local in files:
        log(f"Downloading {remote} -> {local.name}...")
        run_colab(["download", "-s", session, remote, str(local)], timeout=300)
    log("All Colab outputs downloaded cleanly.")


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", default="net84-edm2-diag", help="Colab session name")
    p.add_argument("--gpu", default="L4", choices=("L4", "A100"), help="Preferred Colab GPU (default L4)")
    p.add_argument("--wait-for-slot", action="store_true",
                   help="wait until fewer than --max-active-sessions Colab sessions are running before provisioning")
    p.add_argument("--wait-poll-sec", type=int, default=300, help="seconds between slot-availability polls (default 300)")
    p.add_argument("--max-active-sessions", type=int, default=2, help="Colab concurrent GPU session limit (default 2)")
    p.add_argument("--heartbeat-sec", type=int, default=120, help="Keepalive & progress poll interval in seconds")
    p.add_argument("--keep-vm", action="store_true", help="Do not stop Colab VM after downloading outputs")
    return p.parse_args(argv)


def _print_remote_tail(session: str, log_remote: str, n_lines: int = 40) -> None:
    res = run_colab(
        ["exec", "-s", session, "--timeout", "30"],
        stdin_text=f"from pathlib import Path; p=Path({log_remote!r}); print('\\n'.join(p.read_text(errors='replace').splitlines()[-{n_lines}:]) if p.exists() else 'NO_LOG', flush=True)",
        timeout=45, check=False,
    )
    log(f"--- remote tail ({log_remote}) ---\n{res.stdout}")


def render_charts() -> list[str]:
    run_json = RESULTS / f"{CKPT_NAME}.json"
    sweep_json = RESULTS / f"{CKPT_NAME}_phema_sweep.json"
    cmd = [
        sys.executable, str(CODE_DIR / "scripts/plot_net84_edm2_diagnostics.py"),
        "--run-json", str(run_json), "--sweep-json", str(sweep_json), "--out-dir", str(CHARTS_OUT),
    ]
    res = subprocess.run(cmd, text=True, capture_output=True, check=True)
    log(res.stdout.strip())
    return [str(p) for p in sorted(CHARTS_OUT.glob("*.html"))]


def _write_sentinel(status: str, **extra) -> None:
    import json
    payload = dict(status=status, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), **extra)
    DONE_SENTINEL.parent.mkdir(parents=True, exist_ok=True)
    DONE_SENTINEL.write_text(json.dumps(payload, indent=1))


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    bundle = build_bundle()
    gpu = provision_session(
        args.session, args.gpu,
        wait_for_slot=args.wait_for_slot,
        wait_poll_sec=args.wait_poll_sec,
        max_active_sessions=args.max_active_sessions,
    )
    try:
        setup_remote(args.session, bundle)
        train_log = f"/content/vgc_outputs/logs/{CKPT_NAME}.log"
        train_done = "/content/vgc_outputs/train.rc"
        launch_remote_job(
            args.session, job_name="train84", script_rel="src/train84.py",
            script_args=[ARM, "--legality-teams", "64", "--wandb-mode", "offline"],
            log_remote=train_log, done_flag=train_done,
        )
        rc = wait_for_remote_job(args.session, job_name="train84", log_remote=train_log, done_flag=train_done,
                                 heartbeat_sec=args.heartbeat_sec)
        if rc != 0:
            _print_remote_tail(args.session, train_log)
            raise RuntimeError(f"Remote training failed with exit code {rc}")

        sweep_log = f"/content/vgc_outputs/logs/{CKPT_NAME}_phema_sweep.log"
        sweep_done = "/content/vgc_outputs/sweep.rc"
        launch_remote_job(
            args.session, job_name="phema_sweep", script_rel="scripts/eval_net84_phema_sweep.py",
            script_args=[
                CKPT_NAME, "--nats-teams", "1024", "--legality-teams", "256",
                "--traj-epochs", "20,40,60,80",
                "--save-best-ckpt", f"/content/vgc_outputs/lossdown/{CKPT_NAME}_best_phema.pt",
            ],
            log_remote=sweep_log, done_flag=sweep_done,
        )
        rc = wait_for_remote_job(args.session, job_name="phema_sweep", log_remote=sweep_log, done_flag=sweep_done,
                                 heartbeat_sec=60)
        if rc != 0:
            _print_remote_tail(args.session, sweep_log)
            raise RuntimeError(f"Remote post-hoc EMA sweep failed with exit code {rc}")

        download_outputs(args.session)
        charts = render_charts()
        _write_sentinel("ok", gpu=gpu, run_json=str(RESULTS / f"{CKPT_NAME}.json"),
                        sweep_json=str(RESULTS / f"{CKPT_NAME}_phema_sweep.json"), charts=charts)
        log(f"Pipeline complete! Sentinel written to {DONE_SENTINEL}")
    except Exception as exc:
        _write_sentinel("error", gpu=gpu, error=str(exc))
        raise
    finally:
        if not args.keep_vm:
            log(f"Stopping Colab session {args.session!r}...")
            run_colab(["stop", "-s", args.session], timeout=60, check=False)
            log("Colab session stopped.")


if __name__ == "__main__":
    main()
