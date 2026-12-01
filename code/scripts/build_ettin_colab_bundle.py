"""Package a self-contained Google Colab L4/A100 bundle + notebook to train Ettin 17M MDLM
(`enc_mdlm_full_17m` pretrained and `enc_mdlm_rand_17m` paired random-init control) up to
80 epochs with Drive checkpoint streaming, deterministic 8-stratum fixed-t validation, and
per-epoch unconstrained `rule_shares` logging (#502, #503).

Patterned after `code/scripts/build_colab_resume_bundle.py`.

Usage:
    ~/.local/share/vgc-pilot-runtime/venv-dlm/bin/python code/scripts/build_ettin_colab_bundle.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
from collections.abc import Sequence
from pathlib import Path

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
DEFAULT_BUNDLE_OUT = HOME / 'vgc-data/ettin_17m_colab_bundle.tar.gz'
DEFAULT_NOTEBOOK_OUT = CODE_DIR / 'notebooks/train_ettin_17m_mdlm_colab.ipynb'

REPO_SCRIPT_FILES: tuple[str, ...] = (
    'ettin_mdlm_data.py',
    'ettin_mdlm_sample.py',
    'ettin_mdlm_train.py',
    'ettin_mdlm_preflight.py',
    'masked_diffusion_text.py',
    'masked_diffusion_sampler.py',
    'masked_diffusion_memory_bench.py',
    'mask_paste.py',
    'inplace_prompt_grid.py',
    'masked_lora_trainer.py',
)
REPO_SRC_FILES: tuple[str, ...] = (
    'lr_schedule84.py',
    'early_stopping.py',
    'wandb_tracking.py',
    'checkpoints.py',
    'showdown_validator.py',
)
REPO_DATA_FILES: tuple[str, ...] = (
    'regmb-vocabulary.json',
    'pokedex.json',
    'masked-lora-excluded-teams.json',
    'inplace-example-team.json',
)
VALIDATOR_ENTRIES: tuple[str, ...] = (
    'dist',
    'config',
    'node_modules',
    'validate-teams-batch.js',
    'package.json',
)


def _tar_filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(tarinfo.name).parts
    if any(p in ('__pycache__', '.git', '.pytest_cache') for p in parts):
        return None
    if tarinfo.name.endswith('.pyc') or '.bak' in Path(tarinfo.name).name:
        return None
    return tarinfo


def bundle_items(
    *,
    code_dir: Path = CODE_DIR,
    validator_dir: Path = VALIDATOR,
    table_path: Path = DEFAULT_TABLE,
) -> list[tuple[Path, str]]:
    """Return `(src_path, archive_name)` pairs for the self-contained Colab bundle."""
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
    return items


def build_bundle(
    out_path: Path = DEFAULT_BUNDLE_OUT,
    *,
    code_dir: Path = CODE_DIR,
    validator_dir: Path = VALIDATOR,
    table_path: Path = DEFAULT_TABLE,
    verify_table_sha: bool = True,
) -> Path:
    """Create the self-contained `.tar.gz` bundle atomically."""
    items = bundle_items(code_dir=code_dir, validator_dir=validator_dir, table_path=table_path)
    missing = [str(src) for src, _ in items if not src.exists()]
    if missing:
        raise FileNotFoundError(f'Missing bundle inputs: {missing}')
    if verify_table_sha:
        sha = hashlib.sha256(table_path.read_bytes()).hexdigest()
        if sha != edata.EXPECTED_TABLE_SHA256:
            raise ValueError(f'Table SHA-256 mismatch: {sha} != {edata.EXPECTED_TABLE_SHA256}')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.tar.gz.tmp')
    with tarfile.open(tmp, 'w:gz', compresslevel=6) as tf:
        for src, arcname in items:
            tf.add(src, arcname=arcname, filter=_tar_filter)
    tmp.replace(out_path)
    return out_path


def _code_cell(source: str) -> dict:
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [line + '\n' for line in source.strip('\n').splitlines()],
    }


def _md_cell(source: str) -> dict:
    return {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [line + '\n' for line in source.strip('\n').splitlines()],
    }


def _train_arm_cell(
    cell_num: int,
    *,
    scale: str,
    init_mode: str,
    spec: edata.EttinScaleSpec,
    drive_folder: str,
) -> dict:
    arm = spec.arm_code(init_mode)
    label = (
        f'Pretrained Ettin {scale.upper()} ({arm})'
        if init_mode == 'pretrained'
        else f'Random-init Ettin {scale.upper()} ({arm}, paired control)'
    )
    return _code_cell(f"""# Cell {cell_num}: Train {label}, up to 80 epochs, auto-resumable on Google Drive
import os, subprocess, sys
from pathlib import Path

WORK = Path('/content/ettin_work')
OUT_DRIVE = Path('/content/drive/MyDrive/{drive_folder}/outputs')
TABLE = WORK / 'results/lossdata84_foul_play_ridge_214k.npz'
VALIDATOR_DIR = WORK / 'runtime/validator-913da36'
ARM = '{arm}'

env = dict(os.environ, PYTHONUNBUFFERED='1')
cmd = [
    sys.executable, '-u',
    str(WORK / 'repo/code/scripts/ettin_mdlm_train.py'),
    '--scale', '{scale}',
    '--init-mode', '{init_mode}',
    '--run-name', ARM,
    '--table', str(TABLE),
    '--out-dir', str(OUT_DRIVE / ARM),
    '--epochs', '80',
    '--global-batch', '128',
    '--micro-batch', '{spec.default_micro_batch}',
    '--val-batch', '32',
    '--peak-lr', '{spec.peak_lr}',
    '--min-lr', '{spec.min_lr}',
    '--warmup-steps', '1000',
    '--patience', '3',
    '--seed', '0',
    '--device', 'cuda',
    '--amp-bf16',
    '--legality-teams', '64',
    '--legality-steps', '128',
    '--legality-batch', '16',
    '--showdown-dir', str(VALIDATOR_DIR),
    '--wandb-group', 'ettin-{scale}-mdlm',
    '--resume',
]
log_path = OUT_DRIVE / 'logs' / f'{{ARM}}.log'
with open(log_path, 'a') as lf:
    proc = subprocess.Popen(cmd, env=env, cwd=str(WORK / 'repo/code'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        sys.stdout.write(line)
        lf.write(line)
        lf.flush()
    rc = proc.wait()
assert rc == 0, f'{{ARM}} exited with code {{rc}}; see {{log_path}}'
print(f'DONE: {label} saved to {{OUT_DRIVE / ARM}}')
""")


def _notebook_cells(scale: str = '17m') -> list[dict]:
    spec = edata.ETTIN_SCALES[scale]
    arm_pre = spec.arm_code('pretrained')
    arm_rnd = spec.arm_code('random')
    bundle_name = f'ettin_{scale}_colab_bundle.tar.gz'
    drive_folder = f'vgc_ettin_{scale}'

    return [
        _md_cell(f"""# Train Ettin {scale.upper()} Masked Diffusion Language Model on Colab L4/A100 (`#503` / `#504`)

Trains both paired arms from the locked pre-registration (`code/docs/ettin-encoder-diffusion.md`):
1. **Pretrained Ettin {scale.upper()}** (`{arm_pre}`): `from_pretrained` (`{spec.repo}@{spec.revision[:8]}`)
2. **Random-init Ettin {scale.upper()}** (`{arm_rnd}`): `from_config` (identical tokenizer, data, seed, schedule)

Shared contract: `lossdata84_foul_play_ridge_214k.npz` (`214,055` train / `4,368` val), 644-token fixed-width JSON template with fixed-width `n/a` null ask, pure token-level absorbing Masked Diffusion Language Modeling (MDLM), global batch `128`, Generalized Interpolating Discrete Diffusion (GIDD) cosine learning rate `{spec.peak_lr:g} -> {spec.min_lr:g}` (`1,000`-step warmup), **80-epoch cap** with deterministic 8-stratum fixed-`t` validation early stopping (`patience = 3`), and per-epoch 64-team unconstrained Classifier-Free Guidance (CFG) `rule_shares` + `[PAD]` commit-rank logging into authoritative run JSON and Weights & Biases (`rule_shares/<rule>`).

### Before running
1. In Colab: **Runtime -> Change runtime type -> L4 GPU** (or **A100 GPU**; avoid T4, which lacks native `bf16`).
2. Upload `{bundle_name}` to Google Drive at `MyDrive/{drive_folder}/{bundle_name}` (or upload when prompted in Cell 2).
3. Optional: store `WANDB_API_KEY` in Colab **Secrets** (key icon in left sidebar) for online Weights & Biases mirroring.
4. Click **Runtime -> Run all**. Every epoch streams checkpoints and results JSON directly into Google Drive so disconnects resume cleanly with `--resume`.
"""),
        _code_cell(f"""# Cell 1: Mount Google Drive and verify CUDA GPU (L4/A100) + Node.js
import os, shutil, subprocess, torch
from google.colab import drive

drive.mount('/content/drive')
DRIVE_DIR = '/content/drive/MyDrive/{drive_folder}'
os.makedirs(DRIVE_DIR, exist_ok=True)

assert torch.cuda.is_available(), 'No CUDA GPU detected! Switch Runtime -> Change runtime type -> L4 or A100.'
gpu_name = torch.cuda.get_device_name(0)
bf16_ok = torch.cuda.is_bf16_supported()
print(f'GPU: {{gpu_name}} | bf16 supported: {{bf16_ok}} | PyTorch: {{torch.__version__}}')
assert bf16_ok, f'GPU {{gpu_name}} does not support native bf16; switch to L4 or A100.'

if shutil.which('node') is None:
    subprocess.check_call(['apt-get', '-qq', 'update'])
    subprocess.check_call(['apt-get', '-qq', 'install', '-y', 'nodejs'])
print('Node:', subprocess.check_output(['node', '-v']).decode().strip())
"""),
        _code_cell(f"""# Cell 2: Unpack bundle, install pinned transformers==4.57.3 + wandb, configure Drive outputs
import os, shutil, subprocess, sys, tarfile
from pathlib import Path

DRIVE_DIR = Path('/content/drive/MyDrive/{drive_folder}')
BUNDLE = DRIVE_DIR / '{bundle_name}'
if not BUNDLE.exists():
    from google.colab import files
    print('Upload {bundle_name} now (or cancel and place it in MyDrive/{drive_folder}/):')
    uploaded = files.upload()
    fname = next(iter(uploaded))
    shutil.move(fname, BUNDLE)

WORK = Path('/content/ettin_work')
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True)

print(f'Extracting {{BUNDLE}} ({{BUNDLE.stat().st_size / 1e6:.1f}} MB)...')
with tarfile.open(BUNDLE, 'r:gz') as tf:
    tf.extractall(WORK)

OUT_DRIVE = DRIVE_DIR / 'outputs'
OUT_DRIVE.mkdir(parents=True, exist_ok=True)
(OUT_DRIVE / 'logs').mkdir(parents=True, exist_ok=True)

# Keep Colab's preinstalled CUDA PyTorch; pin transformers==4.57.3 to match audited ModernBERT version
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.3', 'wandb'])

# Optional Weights & Biases key from Colab Secrets
try:
    from google.colab import userdata
    wb_key = userdata.get('WANDB_API_KEY')
    if wb_key:
        os.environ['WANDB_API_KEY'] = wb_key
        print('Loaded WANDB_API_KEY from Colab Secrets (online W&B enabled).')
except Exception:
    print('No WANDB_API_KEY secret found; W&B will fall back cleanly to offline/disabled.')

print('Workspace ready:', WORK)
print('Drive outputs:  ', OUT_DRIVE)
"""),
        _code_cell(f"""# Cell 3: Mandatory CUDA preflight (SHA-256, amp_bf16 parity < 0.5, 128-pass benchmark, 3 eye-read smoke decodes)
import subprocess, sys
from pathlib import Path

WORK = Path('/content/ettin_work')
OUT_DRIVE = Path('/content/drive/MyDrive/{drive_folder}/outputs')
TABLE = WORK / 'results/lossdata84_foul_play_ridge_214k.npz'
VALIDATOR_DIR = WORK / 'runtime/validator-913da36'

cmd = [
    sys.executable, '-u',
    str(WORK / 'repo/code/scripts/ettin_mdlm_preflight.py'),
    '--mode', 'cuda-preflight',
    '--scale', '{scale}',
    '--table', str(TABLE),
    '--out-dir', str(OUT_DRIVE),
    '--showdown-dir', str(VALIDATOR_DIR),
]
rc = subprocess.call(cmd, cwd=str(WORK / 'repo/code'))
assert rc == 0, f'CUDA preflight failed with exit code {{rc}} — STOP before training!'
"""),
        _train_arm_cell(4, scale=scale, init_mode='pretrained', spec=spec, drive_folder=drive_folder),
        _train_arm_cell(5, scale=scale, init_mode='random', spec=spec, drive_folder=drive_folder),
        _code_cell(f"""# Cell 6: Verify finished run JSONs, inspect rule-breaking curves, & list checkpoints for #504
import json
from pathlib import Path

OUT_DRIVE = Path('/content/drive/MyDrive/{drive_folder}/outputs')
ARMS = (
    ('Pretrained Ettin {scale.upper()}', '{arm_pre}'),
    ('Random-init Ettin {scale.upper()}', '{arm_rnd}'),
)


def _fmt_pct(value):
    return 'n/a' if value is None else f'{{value:.1%}}'


for label, arm in ARMS:
    jpath = OUT_DRIVE / arm / f'{{arm}}.json'
    if not jpath.exists():
        print(f'[pending] {{label}} ({{arm}}): {{jpath}} not found yet')
        continue
    res = json.loads(jpath.read_text())
    curves = res.get('curves') or []
    last = curves[-1] if curves else {{}}
    best_ep = res.get('best_epoch')
    best = next((c for c in curves if c.get('epoch') == best_ep), last)
    best_val = res.get('best_val_loss')
    best_val_s = f'{{best_val:.4f}}' if best_val is not None else 'n/a'
    print(f'=== {{label}} ({{arm}}, {{res.get("stop_reason")}}) ===')
    print(f'  Best epoch: {{best_ep}} | Best validation loss: {{best_val_s}} | Stopped epoch: {{res.get("stopped_epoch")}}')
    if last:
        print(
            f"  Last epoch {{last.get('epoch')}}: validation loss={{last['val_loss']:.4f}} "
            f"(value-token CE={{last['val_value_ce']:.3f}}, [PAD]-token CE={{last['val_pad_ce']:.3f}})"
        )
        print(
            f"  Illegal share: {{_fmt_pct(last.get('illegal_share'))}} | "
            f"Copied share: {{_fmt_pct(last.get('copied_share'))}} | "
            f"Mid-slot [PAD] rate: {{_fmt_pct(last.get('mid_slot_pad_rate'))}}"
        )
    print('  Rule-breaking curve over training:')
    for row in curves:
        tr = f"{{row['train_loss']:.4f}}" if 'train_loss' in row else '  n/a '
        rshares = row.get('rule_shares') or {{}}
        active = sorted(
            ((r, v) for r, v in rshares.items() if v is not None and v > 0),
            key=lambda kv: (-kv[1], kv[0]),
        )
        top_rules = ', '.join(f'{{r}}={{v:.1%}}' for r, v in active[:4]) or 'none'
        print(
            f"    ep {{row.get('epoch', 0):02d}} | train {{tr}} | val {{row['val_loss']:.4f}} | "
            f"illegal {{_fmt_pct(row.get('illegal_share'))}} | top rules: {{top_rules}}"
        )
    first = curves[0] if curves else {{}}
    rule_names = list((last.get('rule_shares') or first.get('rule_shares') or {{}}).keys())
    if rule_names:
        print(
            f"  Rule-by-rule violation shares "
            f"(ep {{first.get('epoch', 0):02d}} -> best ep {{best.get('epoch', 0):02d}} -> last ep {{last.get('epoch', 0):02d}}):"
        )
        for rule in rule_names:
            s0 = _fmt_pct((first.get('rule_shares') or {{}}).get(rule))
            sb = _fmt_pct((best.get('rule_shares') or {{}}).get(rule))
            sl = _fmt_pct((last.get('rule_shares') or {{}}).get(rule))
            print(f'    {{rule:34s}}: {{s0:>6s}} -> {{sb:>6s}} -> {{sl:>6s}}')
    print(f'  Copy outputs/{{arm}}/ back to ~/vgc-data/ettin_{scale}_runs/{{arm}}/ for local 5-stage evaluation (#504).')
"""),
    ]


def build_notebook(out_path: Path = DEFAULT_NOTEBOOK_OUT, *, scale: str = '17m') -> Path:
    """Write the Google Colab notebook JSON atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = {
        'nbformat': 4,
        'nbformat_minor': 5,
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.11'},
            'accelerator': 'GPU',
        },
        'cells': _notebook_cells(scale=scale),
    }
    tmp = out_path.with_suffix('.ipynb.tmp')
    tmp.write_text(json.dumps(nb, indent=1) + '\n')
    os.replace(tmp, out_path)
    return out_path


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description='Package Ettin MDLM Google Colab L4/A100 training bundle & notebook.')
    p.add_argument('--scale', choices=tuple(edata.ETTIN_SCALES), default='17m')
    p.add_argument('--table', default=str(DEFAULT_TABLE))
    p.add_argument('--bundle-out', default=str(DEFAULT_BUNDLE_OUT))
    p.add_argument('--notebook-out', default=str(DEFAULT_NOTEBOOK_OUT))
    p.add_argument('--notebook-only', action='store_true')
    args = p.parse_args(argv)

    nb_path = build_notebook(Path(args.notebook_out), scale=args.scale)
    print(f'Wrote notebook: {nb_path}')
    if not args.notebook_only:
        bundle_path = build_bundle(Path(args.bundle_out), table_path=Path(args.table))
        print(f'Wrote bundle:   {bundle_path} ({os.path.getsize(bundle_path) / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
