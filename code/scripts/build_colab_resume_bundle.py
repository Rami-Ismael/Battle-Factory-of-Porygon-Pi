"""Package a self-contained Google Colab bundle + notebook to resume
Ridge-predicted Foul Play diffusion training from epoch 42 -> 80 on Colab GPU (L4/A100).

Usage:
    /tmp/vgc-pilot/.venv/bin/python code/scripts/build_colab_resume_bundle.py
"""
from __future__ import annotations

import json
import os
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
HOME = Path.home()
RUNTIME = HOME / ".local/share/vgc-pilot-runtime"
CHECKPOINTS = RUNTIME / "lossdown"
RESULTS = HOME / "Documents/code/vgc-team-generator-pilot/results"
PILOT_SRC = Path("/tmp/vgc-pilot/src").resolve()
VALIDATOR = RUNTIME / "validator-913da36"

ARM = "foul_play_ridge_gidd_lr_no_table_loss"
CKPT_NAME = "stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80"
RESUME_EPOCH = 42
BUNDLE_OUT = HOME / "vgc-data" / "foul_play_ridge_colab_bundle.tar.gz"
NOTEBOOK_OUT = CODE_DIR / "notebooks" / "resume_foul_play_ridge_ep42_to_80.ipynb"


def _tar_filter(tarinfo: tarfile.TarInfo):
    parts = Path(tarinfo.name).parts
    if any(p in ("__pycache__", ".git", ".pytest_cache") for p in parts):
        return None
    if tarinfo.name.endswith(".pyc") or ".bak" in Path(tarinfo.name).name:
        return None
    return tarinfo


def build_bundle(out_path: Path = BUNDLE_OUT) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items: list[tuple[Path, str]] = [
        (CODE_DIR / "src", "repo/code/src"),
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
        (RESULTS / "lossdata84_foul_play_ridge.npz", "results/lossdata84_foul_play_ridge.npz"),
        (RESULTS / "heldout_next50_evs.json", "results/heldout_next50_evs.json"),
        (RESULTS / f"{CKPT_NAME}.json", f"results/{CKPT_NAME}.json"),
        (CHECKPOINTS / "F1_final_medium_noheldout_regmb_v3.pt", "lossdown/F1_final_medium_noheldout_regmb_v3.pt"),
        (CHECKPOINTS / f"{CKPT_NAME}.pt", f"lossdown/{CKPT_NAME}.pt"),
    ]
    missing = [str(src) for src, _ in items if not src.exists()]
    if missing:
        raise FileNotFoundError(f"Missing bundle inputs: {missing}")

    tmp = out_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
        for src, arcname in items:
            tf.add(src, arcname=arcname, filter=_tar_filter)
    tmp.replace(out_path)
    return out_path


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def _md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def build_notebook(out_path: Path = NOTEBOOK_OUT) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    laptop_home = str(HOME)

    cells = [
        _md_cell(f"""# Resume Ridge-predicted Foul Play 84-field diffusion training (epochs 43 → 80)

Resumes `{CKPT_NAME}` from epoch **{RESUME_EPOCH}** (`best_val_loss = 1.2155`) through epoch **80** on a Google Colab GPU (**L4** ~65–75 min or **A100** ~25–35 min; avoid T4 because bf16 autocast is slow/unsupported on T4).

### Before running
1. In Colab: **Runtime → Change runtime type → L4 GPU** (or **A100 GPU**).
2. Upload `foul_play_ridge_colab_bundle.tar.gz` to Google Drive at `MyDrive/vgc_foul_play_ridge/foul_play_ridge_colab_bundle.tar.gz` (or upload it when prompted in Cell 2).
3. Click **Runtime → Run all**. Every epoch checkpoint (`ep43..ep80`), the best checkpoint, and the full 1–80 results JSON (including all 8 `rule_shares` per epoch) save directly into Google Drive so nothing is lost if Colab disconnects.
"""),
        _code_cell("""# Cell 1: Mount Google Drive and verify GPU + Node.js
import os, shutil, subprocess, torch
from google.colab import drive

drive.mount('/content/drive')
DRIVE_DIR = '/content/drive/MyDrive/vgc_foul_play_ridge'
os.makedirs(DRIVE_DIR, exist_ok=True)

assert torch.cuda.is_available(), 'No CUDA GPU detected! Switch Runtime -> Change runtime type -> L4 or A100.'
gpu_name = torch.cuda.get_device_name(0)
bf16_ok = torch.cuda.is_bf16_supported()
print(f'GPU: {gpu_name} | bf16 supported: {bf16_ok} | PyTorch: {torch.__version__}')
if 'T4' in gpu_name:
    print('WARNING: T4 lacks native bf16; L4 or A100 is strongly recommended (will fall back to VGC_AMP=0 on T4).')

if shutil.which('node') is None:
    subprocess.check_call(['apt-get', '-qq', 'update'])
    subprocess.check_call(['apt-get', '-qq', 'install', '-y', 'nodejs'])
print('Node:', subprocess.check_output(['node', '-v']).decode().strip())
"""),
        _code_cell(f"""# Cell 2: Unpack bundle & recreate exact training layout (outputs written directly to Google Drive)
import os, shutil, subprocess, tarfile
from pathlib import Path

DRIVE_DIR = Path('/content/drive/MyDrive/vgc_foul_play_ridge')
BUNDLE = DRIVE_DIR / 'foul_play_ridge_colab_bundle.tar.gz'

if not BUNDLE.exists():
    from google.colab import files
    print('Upload foul_play_ridge_colab_bundle.tar.gz now (or cancel and place it in MyDrive/vgc_foul_play_ridge/):')
    uploaded = files.upload()
    fname = next(iter(uploaded))
    shutil.move(fname, BUNDLE)

WORK = Path('/content/vgc_work')
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True)

print(f'Extracting {{BUNDLE}} ({{BUNDLE.stat().st_size / 1e6:.1f}} MB)...')
with tarfile.open(BUNDLE, 'r:gz') as tf:
    tf.extractall(WORK)

# Mirror the laptop HOME layout so hardcoded paths in asked_vs_got.py / lossdown.py match
FAKE_HOME = Path({laptop_home!r})
RUNTIME = FAKE_HOME / '.local/share/vgc-pilot-runtime'
RESULTS_DIR = FAKE_HOME / 'Documents/code/vgc-team-generator-pilot/results'
OUT_DRIVE = DRIVE_DIR / 'outputs'
(OUT_DRIVE / 'lossdown').mkdir(parents=True, exist_ok=True)
(OUT_DRIVE / 'results').mkdir(parents=True, exist_ok=True)
(OUT_DRIVE / 'logs').mkdir(parents=True, exist_ok=True)

# Seed Drive output folders with starting ep42 checkpoint, seed checkpoint, table, and ep1..42 JSON
for fn in ['F1_final_medium_noheldout_regmb_v3.pt', '{CKPT_NAME}.pt']:
    dst = OUT_DRIVE / 'lossdown' / fn
    if not dst.exists():
        shutil.copy2(WORK / 'lossdown' / fn, dst)
for fn in ['lossdata84_foul_play_ridge.npz', 'heldout_next50_evs.json', '{CKPT_NAME}.json']:
    dst = OUT_DRIVE / 'results' / fn
    if not dst.exists():
        shutil.copy2(WORK / 'results' / fn, dst)

# Recreate symlinks matching train84_modal.py
RUNTIME.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.parent.mkdir(parents=True, exist_ok=True)
for link, target in [
    (RUNTIME / 'data', WORK / 'runtime/data'),
    (RUNTIME / 'files', WORK / 'runtime/files'),
    (RUNTIME / 'teams', WORK / 'runtime/teams'),
    (RUNTIME / 'validator-913da36', WORK / 'runtime/validator-913da36'),
    (RUNTIME / 'lossdown', OUT_DRIVE / 'lossdown'),
    (RESULTS_DIR, OUT_DRIVE / 'results'),
    (Path('/tmp/vgc-pilot/src'), WORK / 'pilot_src'),
    (Path('/tmp/vgc-pilot/data'), WORK / 'runtime/data'),
    (Path('/tmp/vgc-pilot/learnset_true.json'), WORK / 'runtime/files/learnset_true.json'),
    (Path('/tmp/vgc-pilot/top50_evs.json'), WORK / 'runtime/files/top50_evs.json'),
    (Path('/tmp/vgc-pilot/vgc-bench/teams'), WORK / 'runtime/teams'),
    (Path('/tmp/vgc-pilot/vgc-bench/pokemon-showdown'), WORK / 'runtime/validator-913da36'),
]:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        if link.is_dir() and not link.is_symlink():
            shutil.rmtree(link)
        else:
            link.unlink()
    link.symlink_to(target)

# Install lightweight dependencies if missing (keep Colab's preinstalled CUDA PyTorch)
subprocess.check_call(['pip', 'install', '-q', 'beartype', 'jaxtyping', 'tqdm'])
print('Layout ready! Checkpoints & JSON will stream directly to:', OUT_DRIVE)
"""),
        _code_cell(f"""# Cell 3: Resume training epochs 43 -> 80 on CUDA GPU (auto-detects latest saved epoch if re-run!)
import os, re, subprocess, sys, torch
from pathlib import Path

FAKE_HOME = {laptop_home!r}
OUT_DRIVE = Path('/content/drive/MyDrive/vgc_foul_play_ridge/outputs')
CKPT_DIR = OUT_DRIVE / 'lossdown'
EP_DIR = CKPT_DIR / '{CKPT_NAME}'

# Auto-detect highest completed epoch in Drive so re-running this cell after any disconnect picks up cleanly
resume_epoch = {RESUME_EPOCH}
resume_ckpt = CKPT_DIR / '{CKPT_NAME}.pt'
if EP_DIR.is_dir():
    eps = []
    for p in EP_DIR.glob('{CKPT_NAME}_ep*.pt'):
        m = re.search(r'_ep(\\d+)\\.pt$', p.name)
        if m:
            eps.append((int(m.group(1)), p))
    if eps:
        max_ep, max_p = max(eps)
        if max_ep > resume_epoch:
            resume_epoch, resume_ckpt = max_ep, max_p

print(f'Resuming from epoch {{resume_epoch}}: {{resume_ckpt}}')

BOOT = r'''
import importlib.abc, os, runpy, sys, torch
assert torch.cuda.is_available(), "no CUDA device"
GPU_NAME = torch.cuda.get_device_name()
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
            print(f"[colab] {{name}}.DEV -> cuda ({{GPU_NAME}})", flush=True)
        spec.loader.exec_module = exec_module
        return spec
sys.meta_path.insert(0, CudaDevice())
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
'''

env = dict(
    os.environ,
    HOME=FAKE_HOME,
    PYTHONUNBUFFERED='1',
    VGC_AMP='1' if torch.cuda.is_bf16_supported() else '0',
    PYTORCH_CUDA_ALLOC_CONF=os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True'),
)
cmd = [
    sys.executable, '-u', '-c', BOOT,
    '/content/vgc_work/repo/code/src/train84.py',
    '{ARM}',
    '--resume-from', str(resume_ckpt),
    '--resume-epoch', str(resume_epoch),
    '--resume-warmup', '200',
    '--resume-json', str(OUT_DRIVE / 'results' / '{CKPT_NAME}.json'),
    '--legality-teams', '64',
    '--no-wandb',
]

log_path = OUT_DRIVE / 'logs' / '{CKPT_NAME}_colab_resume.log'
with open(log_path, 'a') as lf:
    proc = subprocess.Popen(cmd, env=env, cwd='/content/vgc_work/repo/code', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        sys.stdout.write(line)
        lf.write(line)
        lf.flush()
    rc = proc.wait()
assert rc == 0, f'Training exited with code {{rc}}; see {{log_path}}'
print('DONE! All outputs saved in:', OUT_DRIVE)
"""),
        _code_cell(f"""# Cell 4: Verify finished run JSON & list outputs ready to download back to the laptop
import json
from pathlib import Path

OUT_DRIVE = Path('/content/drive/MyDrive/vgc_foul_play_ridge/outputs')
res = json.loads((OUT_DRIVE / 'results' / '{CKPT_NAME}.json').read_text())
curves = res.get('curves', [])
last = curves[-1] if curves else {{}}
print(f"Stopped epoch: {{res.get('stopped_epoch')}} | Best epoch: {{res.get('best_epoch')}} | Best val loss: {{res.get('best_val_loss'):.4f}}")
print(f"Last epoch {{last.get('epoch')}}: val_loss={{last.get('val_loss'):.4f}}, illegal_share={{last.get('illegal_share')}}, rules={{last.get('rule_shares')}}")
print('\\nCopy these two files from Google Drive back to your Mac:')
print('  1. outputs/lossdown/{CKPT_NAME}.pt  -> ~/.local/share/vgc-pilot-runtime/lossdown/')
print('  2. outputs/results/{CKPT_NAME}.json -> ~/Documents/code/vgc-team-generator-pilot/results/')
print('  (Optional) outputs/lossdown/{CKPT_NAME}/ -> ~/.local/share/vgc-pilot-runtime/lossdown/{CKPT_NAME}/')
"""),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    out_path.write_text(json.dumps(nb, indent=1) + "\n")
    return out_path


def main():
    nb_path = build_notebook()
    print(f"Wrote notebook: {nb_path}")
    bundle_path = build_bundle()
    print(f"Wrote bundle:   {bundle_path} ({os.path.getsize(bundle_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
