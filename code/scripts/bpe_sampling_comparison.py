"""Compare BPE diffusion sampling strategies across cooled text diffusion checkpoints.

Evaluates unconstrained sampling methods (default: no legal construction tables, no lookahead, no Stat
Alignment repair, 1 token per pass) on Showdown legality, 5-team effective species, and line-up, set,
and exact copy rates across cooled standard Byte-Pair Encoding checkpoints:

  1. Pretrained Ettin 17M, all-global clean 1/t ELBO Warmup-Stable-Decay cooldown (`ettin_allglobal`)
  2. Pretrained Ettin 17M, epoch-50 Warmup-Stable-Decay cooldown (`ettin_cd50`)
  3. Small from-scratch [CLS]-anchored [SEP]-padded BPE, Warmup-Stable-Decay cooldown (`net84_bpe_cls`)

Saves results JSON, kept legal team pools for Foul Play battles, interactive light/dark ECharts figures,
and `summary.md`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict

_SCRIPTS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _SCRIPTS_DIR.parent
_SRC_DIR = _CODE_DIR / 'src'
_REPO_ROOT = _CODE_DIR.parent
for _d in (str(_SCRIPTS_DIR), str(_SRC_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import checkpoints as ckpt_io
import cuda_vram_autotune as vram_tune
import echarts_chart as EC
import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_data as edata
import ettin_mdlm_sample as esamp
import heldout as HO
import inplace_prompt_grid as ipg
import mask_paste
import masked_diffusion_text as diffusion_text
import net84_bpe_data as bdata
import net84_bpe_models as bmodels
import net84_bpe_train as btrain
import showdown_validator as sv
import team_codec

DEFAULT_ETTIN_ALLGLOBAL_CKPT = (
    Path.home() / 'vgc-data/ettin_17m_644_wsd/enc_mdlm_full_17m_allglobal_wsd/enc_mdlm_full_17m_allglobal_wsd_cooldown.pt'
)
DEFAULT_ETTIN_CD50_CKPT = (
    Path.home() / 'vgc-data/ettin_17m_phase_change/enc_mdlm_full_17m_phase_bundle_cd50/enc_mdlm_full_17m_phase_bundle_cd50.pt'
)
DEFAULT_NET84_BPE_CLS_CKPT = (
    Path.home() / 'vgc-data/net84_bpe_594/net84_bpe50k_cls_endpad_wsd/net84_bpe50k_cls_endpad_wsd_cooldown_best.pt'
)
DEFAULT_TABLE_214K = Path.home() / 'Documents/code/vgc-team-generator-pilot/results/lossdata84_foul_play_ridge_214k.npz'
DEFAULT_OUT_DIR = Path.home() / 'vgc-data/bpe_tables_off_screen_585'
DEFAULT_ARTIFACTS_DIR = _REPO_ROOT / 'artifacts/bpe-tables-off-screen-585'

ASKS: tuple[tuple[str, float, float], ...] = (
    ('12/24', 12.0 / 24.0, 11.69),
    ('0.531', 0.531, 11.07),
)
SEEDS: tuple[int, ...] = (1, 2, 3)
SMOKE_SEEDS: tuple[int, ...] = (1,)
BASE_ROW_SEED = 20261215
DEFAULT_FIRST_BATCH = 96
DEFAULT_KEEP = 64
DEFAULT_REDRAW_MULT = 8
SMOKE_FIRST_BATCH = 12
SMOKE_KEEP = 6


class CheckpointSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    key: str
    family: str  # 'ettin17m' | 'net84_bpe'
    reader_name: str
    short_label: str
    default_path: str


class ArmSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    code: str
    reader_name: str
    short_label: str
    role: str  # 'control' | 'reference' | 'candidate'
    family: str  # 'ettin17m' | 'net84_bpe'
    decoding_order: str
    guidance: float
    temperature: float


class DrawTallies(BaseModel):
    """Running per-cell tallies collected while drawing legal teams up to `keep_target`."""

    model_config = ConfigDict(extra='forbid', validate_assignment=True)

    tried: int = 0
    rejected: int = 0
    heldout_dropped: int = 0
    exact_copies: int = 0
    set_copies: int = 0
    lineup_copies: int = 0


class CheckpointRunConfig(BaseModel):
    """Immutable execution parameters checked on resume so incompatible cells never mix."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    checkpoint_sha256: str
    first_batch: int
    keep_target: int
    precision: str


class HardwareRuntimeProfile(BaseModel):
    """Auto-detected hardware precision and sampling batch-size profile for one model family."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    device_type: str
    hardware: str
    vram_gb: float | None = None
    bf16_supported: bool = False
    use_amp_bf16: bool = False
    precision: str = 'fp32'
    batch_size: int = 32


def _default_batch_for_hardware(device_type: str, vram_gb: float | None) -> int:
    if device_type == 'cuda':
        vram = float(vram_gb or 0.0)
        for threshold_gb, batch_size in ((70.0, 256), (36.0, 192), (20.0, 96)):
            if vram >= threshold_gb:
                return batch_size
        return 32
    return 32 if device_type == 'mps' else 16


def _build_hardware_profile(
    family: str,
    *,
    device_type: str,
    hardware: str,
    vram_gb: float | None,
    bf16_supported: bool,
    requested_precision: str = 'auto',
    batch_size_override: int | None = None,
) -> HardwareRuntimeProfile:
    """Resolve precision and sampling batch size from detected hardware and optional CLI overrides."""
    if requested_precision not in ('auto', 'bf16', 'fp32'):
        raise ValueError(f'Unsupported precision {requested_precision!r}; expected auto, bf16, or fp32')

    batch_size = (
        int(batch_size_override)
        if batch_size_override is not None
        else _default_batch_for_hardware(device_type, vram_gb)
    )
    if batch_size <= 0:
        raise ValueError(f'batch_size must be > 0, got {batch_size}')

    rounded_vram = round(float(vram_gb), 2) if vram_gb is not None else None
    if family != 'ettin17m':
        # Small from-scratch BPE stays fp32 by default because bf16 shifts its outputs.
        return HardwareRuntimeProfile(
            device_type=device_type,
            hardware=hardware,
            vram_gb=rounded_vram,
            bf16_supported=bf16_supported,
            use_amp_bf16=False,
            precision='fp32',
            batch_size=batch_size,
        )

    if requested_precision == 'bf16' and (device_type not in ('cuda', 'mps') or not bf16_supported):
        raise ValueError(
            f'bfloat16 requires a CUDA or Apple MPS GPU with native bf16 support, got {device_type} ({hardware})'
        )
    use_amp_bf16 = requested_precision == 'bf16' or (
        requested_precision == 'auto' and device_type in ('cuda', 'mps') and bf16_supported
    )
    return HardwareRuntimeProfile(
        device_type=device_type,
        hardware=hardware,
        vram_gb=rounded_vram,
        bf16_supported=bf16_supported,
        use_amp_bf16=use_amp_bf16,
        precision='bf16' if use_amp_bf16 else 'fp32',
        batch_size=batch_size,
    )


def _mps_supports_bf16() -> bool:
    if not torch.backends.mps.is_available():
        return False
    try:
        probe = torch.ones((1, 1), device='mps')
        with torch.amp.autocast('mps', dtype=torch.bfloat16):
            out = probe @ probe
        return out.dtype == torch.bfloat16
    except RuntimeError:
        return False


def detect_hardware_runtime(
    family: str,
    device: torch.device,
    *,
    requested_precision: str = 'auto',
    use_amp_bf16_ettin: bool = False,
    batch_size_override: int | None = None,
) -> HardwareRuntimeProfile:
    """Detect active GPU/VRAM/bf16 support and pick the right precision and batch size automatically."""
    effective_precision = 'bf16' if (use_amp_bf16_ettin and requested_precision == 'auto') else requested_precision
    if device.type == 'cuda':
        props = torch.cuda.get_device_properties(device)
        hardware = str(props.name)
        vram_gb: float | None = float(props.total_memory) / (1024.0 ** 3)
        bf16_supported = bool(torch.cuda.is_bf16_supported())
    elif device.type == 'mps':
        hardware = 'Apple MPS'
        vram_gb = None
        bf16_supported = _mps_supports_bf16()
    else:
        hardware = 'CPU'
        vram_gb = None
        bf16_supported = False

    return _build_hardware_profile(
        family,
        device_type=device.type,
        hardware=hardware,
        vram_gb=vram_gb,
        bf16_supported=bf16_supported,
        requested_precision=effective_precision,
        batch_size_override=batch_size_override,
    )


SAMPLING_BATCH_LADDER: tuple[int, ...] = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512)


def _make_sampling_probe_workload(
    family: str,
    model: torch.nn.Module,
    *,
    device: torch.device,
    use_amp_bf16: bool,
    ettin_batcher: edata.EttinFastBatcher | None = None,
    compact_batcher: bdata.CompactBpeBatcher | None = None,
) -> Any:
    """Build a 1-step worst-case guided forward pass (2*B, all slots masked) for CUDA VRAM probing."""
    if family == 'ettin17m':
        assert ettin_batcher is not None
        base_cond = torch.from_numpy(ettin_batcher.blank_canvas_ids(0.531)).to(device=device, dtype=torch.long)
        base_uncond = torch.from_numpy(ettin_batcher.blank_canvas_ids(None)).to(device=device, dtype=torch.long)
        slot_positions = torch.tensor(ettin_batcher.slot_indices, dtype=torch.long, device=device)

        def _ettin_workload(bsz: int) -> None:
            x_cond = base_cond.unsqueeze(0).expand(bsz, -1).contiguous()
            x_uncond = base_uncond.unsqueeze(0).expand(bsz, -1).contiguous()
            with torch.no_grad():
                _ = esamp._step_branch_log_probs(
                    model,
                    x_cond,
                    x_uncond,
                    slot_positions,
                    guidance=2.0,
                    mask_id=ettin_batcher.mask_id,
                    use_amp_bf16=use_amp_bf16,
                    need_branches=False,
                )

        return _ettin_workload

    assert compact_batcher is not None
    seq_len = int(compact_batcher.max_seq_len)
    mask_id = int(compact_batcher.mask_id)

    def _compact_workload(bsz: int) -> None:
        x_in = torch.full((2 * bsz, seq_len), mask_id, dtype=torch.long, device=device)
        t_in = torch.ones(2 * bsz, dtype=torch.float32, device=device)
        ask_in = torch.cat([
            torch.full((bsz,), 0.531, dtype=torch.float32, device=device),
            torch.full((bsz,), -1.0, dtype=torch.float32, device=device),
        ])
        with torch.no_grad():
            _ = model(x_in, t_in, ask_in)

    return _compact_workload


def _autotune_sampling_batch(
    family: str,
    model: torch.nn.Module,
    *,
    device: torch.device,
    base_batch: int,
    max_batch: int,
    use_amp_bf16: bool,
    target_vram_frac: float = vram_tune.DEFAULT_TARGET_VRAM_FRAC,
    ettin_batcher: edata.EttinFastBatcher | None = None,
    compact_batcher: bdata.CompactBpeBatcher | None = None,
    adapter: vram_tune.CudaMemoryAdapter | None = None,
    probe_workload: Any | None = None,
) -> tuple[int, dict[str, Any]]:
    """Probe the largest safe guided sampling batch size under `target_vram_frac` via `cuda_vram_autotune`."""
    candidates = tuple(b for b in SAMPLING_BATCH_LADDER if b <= max(max_batch, base_batch))
    if base_batch not in candidates:
        candidates = tuple(sorted({*candidates, int(base_batch)}))
    workload = (
        probe_workload
        if probe_workload is not None
        else _make_sampling_probe_workload(
            family,
            model,
            device=device,
            use_amp_bf16=use_amp_bf16,
            ettin_batcher=ettin_batcher,
            compact_batcher=compact_batcher,
        )
    )
    knob = vram_tune.BatchKnob(
        name='sample_batch',
        base=int(base_batch),
        candidates=candidates,
        workload=workload,
        tune=True,
    )
    report = vram_tune.autotune_cuda_batches(
        [knob],
        device=device if adapter is None else None,
        adapter=adapter,
        target_vram_frac=float(target_vram_frac),
        metadata={'family': family, 'precision': 'bf16' if use_amp_bf16 else 'fp32'},
    )
    receipt = report.to_receipt_dict()
    tuned_batch = report.batch_for('sample_batch')
    return int(tuned_batch), receipt


def _snapshot_peak_vram(device: torch.device) -> dict[str, float | None]:
    """Capture peak allocated and reserved GPU memory for the current cell."""
    if device.type == 'cuda':
        alloc_bytes = float(torch.cuda.max_memory_allocated(device))
        res_bytes = float(torch.cuda.max_memory_reserved(device))
        total_bytes = float(torch.cuda.get_device_properties(device).total_memory)
        mib = 1024.0 ** 2
        return {
            'peak_vram_allocated_mib': round(alloc_bytes / mib, 1),
            'peak_vram_reserved_mib': round(res_bytes / mib, 1),
            'peak_vram_pct': round(100.0 * res_bytes / max(total_bytes, 1.0), 1),
        }
    if device.type == 'mps' and hasattr(torch.mps, 'current_allocated_memory'):
        alloc_mib = round(float(torch.mps.current_allocated_memory()) / (1024.0 ** 2), 1)
        return {
            'peak_vram_allocated_mib': alloc_mib,
            'peak_vram_reserved_mib': None,
            'peak_vram_pct': None,
        }
    return {
        'peak_vram_allocated_mib': None,
        'peak_vram_reserved_mib': None,
        'peak_vram_pct': None,
    }


def _validate_or_init_checkpoint_config(
    ck_state: dict[str, Any],
    expected: CheckpointRunConfig,
    *,
    fresh: bool,
) -> None:
    """Validate resume config against existing checkpoint cells so precision or targets cannot drift."""
    has_cells = any(bool(arm_cells) for arm_cells in (ck_state.get('cells') or {}).values())
    if fresh or not has_cells:
        ck_state['checkpoint_sha256'] = expected.checkpoint_sha256
        ck_state['run_config'] = expected.model_dump()
        return

    existing_raw = ck_state.get('run_config')
    if existing_raw is not None:
        existing = CheckpointRunConfig.model_validate(existing_raw)
        if existing != expected:
            raise ValueError(
                f'Resume config mismatch for {ck_state.get("key")}: '
                f'existing={existing.model_dump()} vs requested={expected.model_dump()}. '
                'Match the original precision/config or pass --fresh.'
            )
        return

    # Legacy checkpoint state without `run_config`: validate checkpoint hash and cell-level fields if present.
    old_sha = ck_state.get('checkpoint_sha256')
    if old_sha and old_sha != expected.checkpoint_sha256:
        raise ValueError(
            f'Resume checkpoint SHA mismatch for {ck_state.get("key")}: '
            f'existing={old_sha} vs requested={expected.checkpoint_sha256}. Pass --fresh to overwrite.'
        )
    for arm_cells in (ck_state.get('cells') or {}).values():
        for cell in arm_cells.values():
            if cell.get('first_batch') is not None and int(cell['first_batch']) != expected.first_batch:
                raise ValueError(
                    f'Resume first_batch mismatch: existing={cell["first_batch"]} vs requested={expected.first_batch}'
                )
            if cell.get('keep_target') is not None and int(cell['keep_target']) != expected.keep_target:
                raise ValueError(
                    f'Resume keep_target mismatch: existing={cell["keep_target"]} vs requested={expected.keep_target}'
                )
            cell_prec = cell.get('precision')
            if cell_prec is not None and cell_prec != expected.precision:
                raise ValueError(
                    f'Resume precision mismatch: existing={cell_prec} vs requested={expected.precision}'
                )
    ck_state['run_config'] = expected.model_dump()


CHECKPOINT_SPECS: tuple[CheckpointSpec, ...] = (
    CheckpointSpec(
        key='ettin_allglobal',
        family='ettin17m',
        reader_name='Pretrained Ettin 17M, all-global clean 1/t ELBO Warmup-Stable-Decay cooldown',
        short_label='Ettin 17M all-global WSD',
        default_path=str(DEFAULT_ETTIN_ALLGLOBAL_CKPT),
    ),
    CheckpointSpec(
        key='ettin_cd50',
        family='ettin17m',
        reader_name='Pretrained Ettin 17M, epoch-50 Warmup-Stable-Decay cooldown',
        short_label='Ettin 17M ep50 WSD',
        default_path=str(DEFAULT_ETTIN_CD50_CKPT),
    ),
    CheckpointSpec(
        key='net84_bpe_cls',
        family='net84_bpe',
        reader_name='Small from-scratch [CLS]-anchored [SEP]-padded BPE, Warmup-Stable-Decay cooldown',
        short_label='Small [CLS] BPE WSD',
        default_path=str(DEFAULT_NET84_BPE_CLS_CKPT),
    ),
)
CHECKPOINT_BY_KEY: dict[str, CheckpointSpec] = {c.key: c for c in CHECKPOINT_SPECS}

ETTIN_ARMS: tuple[ArmSpec, ...] = (
    ArmSpec(
        code='ettin_conf_g2_t1',
        reader_name='Guidance 2.0, confidence order',
        short_label='g=2.0 conf (ctrl)',
        role='control',
        family='ettin17m',
        decoding_order='confidence',
        guidance=2.0,
        temperature=1.0,
    ),
    ArmSpec(
        code='ettin_conf_g1_t1',
        reader_name='Guidance 1.0, confidence order',
        short_label='g=1.0 conf (ref)',
        role='reference',
        family='ettin17m',
        decoding_order='confidence',
        guidance=1.0,
        temperature=1.0,
    ),
    ArmSpec(
        code='ettin_conf_g15_t1',
        reader_name='Guidance 1.5, confidence order',
        short_label='g=1.5 conf',
        role='candidate',
        family='ettin17m',
        decoding_order='confidence',
        guidance=1.5,
        temperature=1.0,
    ),
    ArmSpec(
        code='ettin_rand_g2_t1',
        reader_name='Uniform random order, guidance 2.0',
        short_label='Random g=2.0 T=1.0',
        role='candidate',
        family='ettin17m',
        decoding_order='random_perm',
        guidance=2.0,
        temperature=1.0,
    ),
)

NET84_BPE_ARMS: tuple[ArmSpec, ...] = (
    ArmSpec(
        code='bpe_conf_g2_t1',
        reader_name='Guidance 2.0, confidence order',
        short_label='g=2.0 conf (ctrl)',
        role='control',
        family='net84_bpe',
        decoding_order='confidence',
        guidance=2.0,
        temperature=1.0,
    ),
    ArmSpec(
        code='bpe_conf_g1_t1',
        reader_name='Guidance 1.0, confidence order',
        short_label='g=1.0 conf (ref)',
        role='reference',
        family='net84_bpe',
        decoding_order='confidence',
        guidance=1.0,
        temperature=1.0,
    ),
    ArmSpec(
        code='bpe_conf_g15_t1',
        reader_name='Guidance 1.5, confidence order',
        short_label='g=1.5 conf',
        role='candidate',
        family='net84_bpe',
        decoding_order='confidence',
        guidance=1.5,
        temperature=1.0,
    ),
    ArmSpec(
        code='bpe_rand_g2_t1',
        reader_name='Uniform random order, guidance 2.0, temperature 1.0',
        short_label='Random g=2.0 T=1.0',
        role='candidate',
        family='net84_bpe',
        decoding_order='random_perm',
        guidance=2.0,
        temperature=1.0,
    ),
    ArmSpec(
        code='bpe_rand_g2_t075',
        reader_name='Uniform random order, guidance 2.0, temperature 0.75',
        short_label='Random g=2.0 T=0.75',
        role='candidate',
        family='net84_bpe',
        decoding_order='random_perm',
        guidance=2.0,
        temperature=0.75,
    ),
)

ARMS_BY_FAMILY: dict[str, tuple[ArmSpec, ...]] = {
    'ettin17m': ETTIN_ARMS,
    'net84_bpe': NET84_BPE_ARMS,
}
ARM_BY_CODE: dict[str, ArmSpec] = {a.code: a for arms in ARMS_BY_FAMILY.values() for a in arms}


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _sync_device(device: torch.device) -> None:
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()


def _clear_device_cache(device: torch.device) -> None:
    if device.type == 'mps':
        torch.mps.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()


def _resolve_device(device_str: str) -> torch.device:
    if device_str != 'auto':
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _species_diversity_metrics(
    lineups: Sequence[tuple[str, ...]],
    seed: int,
    *,
    subsets: int = 200,
    size: int = 5,
) -> dict[str, Any]:
    """Compute 5-team effective species (`eff5`), pooled effective species, distinct line-ups, and top-6 share."""
    n = len(lineups)
    if n == 0:
        return {
            'teams': 0,
            'eff5': None,
            'pooled_eff': None,
            'distinct_lineups': 0,
            'top6_share': None,
            'top_species_share': None,
        }
    counts = Counter(sp for lu in lineups for sp in lu)
    total = float(sum(counts.values()))
    shares = np.array(list(counts.values()), dtype=np.float64) / total
    pooled_eff = float(np.exp(-(shares * np.log(shares)).sum()))
    top6_share = float(sum(v for _, v in counts.most_common(6)) / total)
    distinct_lineups = len({tuple(lu) for lu in lineups})

    rng = np.random.default_rng(seed)
    k = min(size, n)
    effs: list[float] = []
    tops: list[float] = []
    for _ in range(subsets):
        pick = rng.choice(n, k, replace=False)
        c = Counter(sp for i in pick for sp in lineups[int(i)])
        arr = np.array(list(c.values()), dtype=np.float64)
        sh = arr / arr.sum()
        effs.append(float(np.exp(-(sh * np.log(sh)).sum())))
        tops.append(float(sh.max()))
    return {
        'teams': n,
        'eff5': round(float(np.mean(effs)), 4),
        'pooled_eff': round(pooled_eff, 4),
        'distinct_lineups': distinct_lineups,
        'top6_share': round(top6_share, 4),
        'top_species_share': round(float(np.mean(tops)), 4),
    }


def _load_heldout_identities(keys_json: str | None) -> frozenset[str]:
    if keys_json:
        return frozenset(json.loads(Path(keys_json).read_text(encoding='utf-8')))
    return HO.identities()


def _load_train_reference(
    table_path: Path,
    vocab: edata.RegMBVocab,
    heldout_ids: frozenset[str],
) -> tuple[set[tuple[tuple[Any, ...], ...]], set[str], set[tuple[str, ...]], np.ndarray, dict[str, Any]]:
    """Load 214k training copy sets (exact copy, set copy, line-up copy) and verify held-out separation."""
    raw = np.load(table_path)
    keep = (~raw['all_val']) & np.isfinite(raw['all_W'])
    train_x = np.asarray(raw['all_X'][keep], dtype=np.int64)
    known_exact_keys = team_codec.canonical_team_keys_from_npz(train_x, vocab)
    known_set_copy_keys = team_codec.canonical_set_copy_keys_from_npz(train_x, vocab)
    known_lineups = team_codec.canonical_lineups_from_npz(train_x, vocab)

    # Separation check against nats_check_1024.npz
    nats_path = _CODE_DIR / 'data/nats_check_1024.npz'
    nats_overlap = 0
    if nats_path.exists():
        nats_raw = np.load(nats_path)
        key_name = 'rows' if 'rows' in nats_raw else ('X' if 'X' in nats_raw else 'all_X')
        nats_x = np.asarray(nats_raw[key_name], dtype=np.int64)
        nats_keys = team_codec.canonical_team_keys_from_npz(nats_x, vocab)
        nats_overlap = len(known_exact_keys & nats_keys)

    heldout_meta_overlap = len(known_set_copy_keys & heldout_ids)
    sep = {
        'train_rows': len(train_x),
        'heldout_keys_loaded': len(heldout_ids),
        'nats_check_1024_overlap': int(nats_overlap),
        'heldout_meta_overlap': int(heldout_meta_overlap),
        'passed': nats_overlap == 0 and heldout_meta_overlap == 0 and len(heldout_ids) == 50,
    }
    return known_exact_keys, known_set_copy_keys, known_lineups, train_x[:40], sep


def _ckpt_path_for(args: argparse.Namespace, ckpt_key: str) -> Path:
    overrides = {
        'ettin_allglobal': args.ettin_allglobal_ckpt,
        'ettin_cd50': args.ettin_cd50_ckpt,
        'net84_bpe_cls': args.net84_bpe_cls_ckpt,
    }
    return Path(overrides[ckpt_key])


def _load_net84_bpe_model(ckpt_path: Path, device: torch.device) -> tuple[bmodels.Net84Bpe50k, int, bool]:
    ck = ckpt_io.load_checkpoint(ckpt_path, trusted_objects=True, map_location='cpu')
    meta = ck.get('meta') or {}
    max_len = int(meta.get('max_seq_len', bdata.MAX_SEQ_LEN))
    prepend_cls = bool(meta.get('prepend_cls', True))
    model = bmodels.Net84Bpe50k(max_seq_len=max_len).to(device)
    state_dict = ck.get('ema_state_dict') or ck.get('model_state_dict') or ck.get('state_dict')
    if state_dict is None:
        raise KeyError(f'No model state_dict found in {ckpt_path}')
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, max_len, prepend_cls


def _draw_ettin_batch(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    arm: ArmSpec,
    ask_val: float,
    row_seeds: Sequence[int],
    *,
    device: torch.device,
    batch_size: int,
    use_amp_bf16: bool,
) -> tuple[np.ndarray, float]:
    cond_row = torch.from_numpy(batcher.blank_canvas_ids(ask_val)).to(device=device)
    uncond_row = torch.from_numpy(batcher.blank_canvas_ids(None)).to(device=device) if float(arm.guidance) != 1.0 else None
    all_ids: list[torch.Tensor] = []
    _sync_device(device)
    t0 = time.perf_counter()
    for offset in range(0, len(row_seeds), batch_size):
        chunk_seeds = row_seeds[offset:offset + batch_size]
        bsz = len(chunk_seeds)
        res = esamp.sample_ettin_mdlm(
            model,
            cond_row.unsqueeze(0).expand(bsz, -1),
            batcher.slot_indices,
            mask_id=batcher.mask_id,
            canvas_uncond=None if uncond_row is None else uncond_row.unsqueeze(0).expand(bsz, -1),
            guidance=arm.guidance,
            temperature=arm.temperature,
            steps=len(batcher.slot_indices),
            row_seeds=chunk_seeds,
            use_amp_bf16=use_amp_bf16,
            decoding_order=arm.decoding_order,
            sparse_masked_only=True,
        )
        all_ids.append(res.ids.cpu())
    _sync_device(device)
    elapsed = time.perf_counter() - t0
    return torch.cat(all_ids, dim=0).numpy(), elapsed


def _draw_net84_bpe_batch(
    model: bmodels.Net84Bpe50k,
    compact_batcher: bdata.CompactBpeBatcher,
    arm: ArmSpec,
    ask_val: float,
    row_seeds: Sequence[int],
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, float]:
    all_ids: list[torch.Tensor] = []
    _sync_device(device)
    t0 = time.perf_counter()
    for offset in range(0, len(row_seeds), batch_size):
        chunk_seeds = row_seeds[offset:offset + batch_size]
        bsz = len(chunk_seeds)
        ids, _ = btrain.sample_single_head(
            model,
            bsz,
            seq_len=compact_batcher.max_seq_len,
            mask_id=compact_batcher.mask_id,
            device=device,
            ask=ask_val,
            guidance=arm.guidance,
            decoding_order=arm.decoding_order,
            temperature=arm.temperature,
            row_seeds=chunk_seeds,
            prefix_ids=compact_batcher.prefix_ids,
            use_amp_bf16=False,  # float32 per pre-registration to prevent bf16 early [EOS] clipping
        )
        all_ids.append(ids.cpu())
    _sync_device(device)
    elapsed = time.perf_counter() - t0
    return torch.cat(all_ids, dim=0).numpy(), elapsed


def _judge_batch(
    family: str,
    ids_np: np.ndarray,
    *,
    ask_val: float,
    validate: sv.Validator,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]],
    known_train_lineups: set[tuple[str, ...]],
    ettin_batcher: edata.EttinFastBatcher | None = None,
    compact_batcher: bdata.CompactBpeBatcher | None = None,
) -> tuple[list[team_codec.TeamVerdict], list[str]]:
    if family == 'ettin17m':
        assert ettin_batcher is not None
        blank_task = edata.make_blank_all6_task()
        built = diffusion_text.in_place_text(
            blank_task, ask_val, ettin_batcher.tokenizer, edata.TEXT_LIMIT, null_ask=ettin_batcher.null_ask,
        )
        raw_verdicts = esamp.decode_and_judge_samples(
            ids_np, built, blank_task, ettin_batcher.tokenizer, validate,
            regmb_names=regmb_names,
            known_train_keys=known_train_keys,
            known_train_lineups=known_train_lineups,
        )
        team_verdicts = [team_codec.TeamVerdict.model_validate(raw_verdict) for raw_verdict in raw_verdicts]
        raw_texts = [
            ettin_batcher.tokenizer.decode(row.tolist(), skip_special_tokens=False)
            for row in ids_np
        ]
        return team_verdicts, raw_texts

    assert compact_batcher is not None
    team_verdicts = []
    raw_texts = []
    for row in ids_np:
        raw_text = compact_batcher.decode_ids(row.tolist())
        raw_verdict = bdata.judge_compact_team(
            raw_text,
            validate,
            regmb_names=regmb_names,
            known_train_keys=known_train_keys,
            eos_token=compact_batcher.eos_token,
            cls_token=compact_batcher.cls_token,
        )
        team_verdicts.append(team_codec.TeamVerdict.model_validate(raw_verdict))
        raw_texts.append(raw_text)
    return team_verdicts, raw_texts


def _consume_cell_verdicts(
    team_verdicts: Sequence[team_codec.TeamVerdict],
    row_seeds: Sequence[int],
    start_idx: int,
    *,
    ask_label: str,
    ask_val: float,
    seed: int,
    keep_target: int,
    heldout_ids: frozenset[str],
    known_train_set_copy_keys: set[str],
    known_train_lineups: set[tuple[str, ...]],
    kept_records: list[dict[str, Any]],
    kept_lineups: list[tuple[str, ...]],
    draw_tallies: DrawTallies,
) -> None:
    for offset, (team_verdict, row_seed) in enumerate(zip(team_verdicts, row_seeds, strict=True)):
        if len(kept_records) >= keep_target:
            break
        draw_tallies.tried += 1
        paste = team_verdict.showdown_paste() if team_verdict.legal else None
        if paste is None:
            draw_tallies.rejected += 1
            continue
        team_set_copy_hash = team_codec.canonical_set_copy_hash_from_paste(paste)
        if team_set_copy_hash in heldout_ids:
            draw_tallies.heldout_dropped += 1
            continue
        species_lineup = team_verdict.canonical_lineup()
        if species_lineup is None:
            draw_tallies.rejected += 1
            continue
        kept_lineups.append(species_lineup)
        is_exact_copy = team_verdict.copied_train
        is_set_copy = team_set_copy_hash in known_train_set_copy_keys
        is_lineup_copy = species_lineup in known_train_lineups
        draw_tallies.exact_copies += int(is_exact_copy)
        draw_tallies.set_copies += int(is_set_copy)
        draw_tallies.lineup_copies += int(is_lineup_copy)
        kept_records.append({
            'ask_label': ask_label,
            'ask_val': ask_val,
            'seed': seed,
            'draw_idx': start_idx + offset,
            'row_seed': row_seed,
            'lineup': list(species_lineup),
            'exact_copy': is_exact_copy,
            'set_copy': is_set_copy,
            'lineup_copy': is_lineup_copy,
            'paste': paste,
        })


def _run_cell(
    *,
    family: str,
    model: torch.nn.Module,
    arm: ArmSpec,
    ask_idx: int,
    ask_label: str,
    ask_val: float,
    seed: int,
    first_batch: int,
    keep_target: int,
    max_tries: int,
    batch_size: int,
    device: torch.device,
    hardware: str,
    precision: str,
    use_amp_bf16: bool,
    validate: sv.Validator,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]],
    known_train_set_copy_keys: set[str],
    known_train_lineups: set[tuple[str, ...]],
    heldout_ids: frozenset[str],
    ettin_batcher: edata.EttinFastBatcher | None = None,
    compact_batcher: bdata.CompactBpeBatcher | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one `(ask, seed)` cell with uncensored first batch + redraw loop up to `keep_target`."""
    cell_seed_base = BASE_ROW_SEED + ask_idx * 1_000_000 + seed * 100_000
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    def _draw_and_judge(start_idx: int, count: int) -> tuple[list[team_codec.TeamVerdict], list[str], float, list[int]]:
        row_seeds = [cell_seed_base + start_idx + i for i in range(count)]
        if family == 'ettin17m':
            assert ettin_batcher is not None
            ids_np, elapsed = _draw_ettin_batch(
                model, ettin_batcher, arm, ask_val, row_seeds,
                device=device, batch_size=batch_size, use_amp_bf16=use_amp_bf16,
            )
        else:
            assert compact_batcher is not None
            assert isinstance(model, bmodels.Net84Bpe50k)
            ids_np, elapsed = _draw_net84_bpe_batch(
                model, compact_batcher, arm, ask_val, row_seeds,
                device=device, batch_size=batch_size,
            )
        verdicts, raw_texts = _judge_batch(
            family, ids_np, ask_val=ask_val, validate=validate, regmb_names=regmb_names,
            known_train_keys=known_train_keys, known_train_lineups=known_train_lineups,
            ettin_batcher=ettin_batcher, compact_batcher=compact_batcher,
        )
        return verdicts, raw_texts, elapsed, row_seeds

    first_verdicts, first_raw, total_sec, first_seeds = _draw_and_judge(0, first_batch)
    first_agg = esamp.aggregate_legality_verdicts(first_verdicts, known_train_lineups=known_train_lineups)
    pre_val_lineups = [
        species_lineup
        for team_verdict in first_verdicts
        if (species_lineup := team_verdict.canonical_lineup()) is not None
    ]
    pre_val_div = _species_diversity_metrics(pre_val_lineups, seed=cell_seed_base + 7)

    kept_records: list[dict[str, Any]] = []
    kept_lineups: list[tuple[str, ...]] = []
    draw_tallies = DrawTallies()

    _consume_cell_verdicts(
        first_verdicts, first_seeds, 0,
        ask_label=ask_label, ask_val=ask_val, seed=seed, keep_target=keep_target,
        heldout_ids=heldout_ids, known_train_set_copy_keys=known_train_set_copy_keys,
        known_train_lineups=known_train_lineups,
        kept_records=kept_records, kept_lineups=kept_lineups, draw_tallies=draw_tallies,
    )
    next_draw = first_batch
    while len(kept_records) < keep_target and next_draw < max_tries:
        still_need = keep_target - len(kept_records)
        est_rate = max(first_agg['legal_count'] / max(first_batch, 1), 0.15)
        want = min(max_tries - next_draw, max(batch_size, math.ceil(still_need / est_rate)))
        if want > batch_size:
            want = min(max_tries - next_draw, math.ceil(want / batch_size) * batch_size)
        extra_verdicts, _, dt, extra_seeds = _draw_and_judge(next_draw, want)
        total_sec += dt
        _consume_cell_verdicts(
            extra_verdicts, extra_seeds, next_draw,
            ask_label=ask_label, ask_val=ask_val, seed=seed, keep_target=keep_target,
            heldout_ids=heldout_ids, known_train_set_copy_keys=known_train_set_copy_keys,
            known_train_lineups=known_train_lineups,
            kept_records=kept_records, kept_lineups=kept_lineups, draw_tallies=draw_tallies,
        )
        next_draw += want

    kept_div = _species_diversity_metrics(kept_lineups, seed=cell_seed_base + 13)
    pre_eff5 = pre_val_div['eff5']
    kept_eff5 = kept_div['eff5']
    redraw_delta = round(kept_eff5 - pre_eff5, 4) if (kept_eff5 is not None and pre_eff5 is not None) else None

    first_legal_rate = first_agg['legal_count'] / max(first_batch, 1)
    n_kept = len(kept_records)
    cell_summary = {
        'ask_label': ask_label,
        'ask_val': ask_val,
        'seed': seed,
        'first_batch': first_batch,
        'first_legal_count': int(first_agg['legal_count']),
        'first_try_legal': round(float(first_legal_rate), 6),
        'first_unreadable_share': round(float(first_agg['unreadable_share']), 6),
        'first_errors_per_team': round(float(first_agg['errors_per_team']), 4),
        'first_rule_shares': {
            k: (round(float(v), 6) if v is not None else None)
            for k, v in first_agg['rule_shares'].items()
        },
        'first_rule_counts': {
            k: [int(v['broken']), int(v['of'])]
            for k, v in (first_agg.get('rule_counts') or {}).items()
        },
        'pre_val_div': pre_val_div,
        'device': str(device),
        'hardware': hardware,
        'precision': precision,
        'use_amp_bf16': bool(use_amp_bf16),
        'batch_size': int(batch_size),
        **_snapshot_peak_vram(device),
        'tried_total': int(next_draw),
        'tried_until_keep': draw_tallies.tried,
        'kept': n_kept,
        'keep_target': int(keep_target),
        'reached_keep_target': bool(n_kept >= keep_target),
        'rejected': draw_tallies.rejected,
        'heldout_dropped': draw_tallies.heldout_dropped,
        'kept_div': kept_div,
        'validator_delta_eff5': redraw_delta,
        'kept_exact_copy_share': round(draw_tallies.exact_copies / max(n_kept, 1), 6) if n_kept else None,
        'kept_set_copy_share': round(draw_tallies.set_copies / max(n_kept, 1), 6) if n_kept else None,
        'kept_lineup_copy_share': round(draw_tallies.lineup_copies / max(n_kept, 1), 6) if n_kept else None,
        'kept_lineups': [list(lu) for lu in kept_lineups],
        'sample_seconds': round(float(total_sec), 2),
        'first_preview_raw': first_raw[0] if first_raw else '',
        'first_preview_legal': bool(first_verdicts[0].legal) if first_verdicts else False,
    }
    return cell_summary, kept_records


def _aggregate_arm(
    arm: ArmSpec,
    cells: dict[str, dict[str, Any]],
    asks: Sequence[tuple[str, float, float]],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Aggregate per-cell measurements into per-ask and overall arm statistics."""
    by_ask: dict[str, dict[str, Any]] = {}
    all_rule_keys: list[str] = list(ipg.RULES)
    total_first_n = 0
    total_first_legal = 0
    total_unrd = 0.0
    total_err = 0.0
    total_sec = 0.0
    pooled_rule_broken: dict[str, float] = {r: 0.0 for r in all_rule_keys}
    pooled_rule_of: dict[str, float] = {r: 0.0 for r in all_rule_keys}

    for ask_label, ask_val, floor_eff5 in asks:
        ask_cells = [cells[f'{ask_label}__s{s}'] for s in seeds if f'{ask_label}__s{s}' in cells]
        if not ask_cells:
            continue
        f_n = sum(c['first_batch'] for c in ask_cells)
        f_leg = sum(c['first_legal_count'] for c in ask_cells)
        f_unrd = sum(c['first_unreadable_share'] * c['first_batch'] for c in ask_cells)
        f_err = sum(c['first_errors_per_team'] * c['first_batch'] for c in ask_cells)
        ask_rules: dict[str, float] = {}
        for r in all_rule_keys:
            if all('first_rule_counts' in c and r in c['first_rule_counts'] for c in ask_cells):
                r_broken = float(sum(c['first_rule_counts'][r][0] for c in ask_cells))
                r_of = float(sum(c['first_rule_counts'][r][1] for c in ask_cells))
            else:
                r_broken = sum((c['first_rule_shares'].get(r) or 0.0) * c['first_batch'] for c in ask_cells)
                r_of = float(f_n)
            ask_rules[r] = round(r_broken / r_of, 6) if r_of > 0 else 0.0
            pooled_rule_broken[r] += r_broken
            pooled_rule_of[r] += r_of

        total_first_n += f_n
        total_first_legal += f_leg
        total_unrd += f_unrd
        total_err += f_err
        total_sec += sum(c['sample_seconds'] for c in ask_cells)

        eff5_by_seed = [c['kept_div']['eff5'] for c in ask_cells]
        valid_eff5 = [v for v in eff5_by_seed if v is not None]
        pre_eff5_vals = [c['pre_val_div']['eff5'] for c in ask_cells if c['pre_val_div']['eff5'] is not None]
        all_kept_lus = [tuple(lu) for c in ask_cells for lu in c['kept_lineups']]
        pooled_div = _species_diversity_metrics(all_kept_lus, seed=BASE_ROW_SEED + 99)

        kept_tot = sum(c['kept'] for c in ask_cells)
        exact_tot = sum(round((c['kept_exact_copy_share'] or 0.0) * c['kept']) for c in ask_cells)
        has_set_copy = any('kept_set_copy_share' in c for c in ask_cells)
        set_tot = sum(round((c.get('kept_set_copy_share') or 0.0) * c['kept']) for c in ask_cells)
        lu_copy_tot = sum(round((c['kept_lineup_copy_share'] or 0.0) * c['kept']) for c in ask_cells)
        eff5_mean = round(float(np.mean(valid_eff5)), 4) if valid_eff5 else None
        pre_mean = round(float(np.mean(pre_eff5_vals)), 4) if pre_eff5_vals else None
        delta_val = round(eff5_mean - pre_mean, 4) if (eff5_mean is not None and pre_mean is not None) else None

        by_ask[ask_label] = {
            'ask_val': ask_val,
            'floor_eff5': floor_eff5,
            'first_batch_total': int(f_n),
            'first_legal_total': int(f_leg),
            'first_try_legal': round(f_leg / max(f_n, 1), 6),
            'unreadable_share': round(f_unrd / max(f_n, 1), 6),
            'errors_per_team': round(f_err / max(f_n, 1), 4),
            'rule_shares': ask_rules,
            'kept_total': int(kept_tot),
            'kept_target_total': int(sum(c['keep_target'] for c in ask_cells)),
            'tried_total': int(sum(c['tried_total'] for c in ask_cells)),
            'heldout_dropped': int(sum(c['heldout_dropped'] for c in ask_cells)),
            'eff5_mean': eff5_mean,
            'eff5_by_seed': eff5_by_seed,
            'pooled_eff': pooled_div['pooled_eff'],
            'distinct_lineups_pooled': pooled_div['distinct_lineups'],
            'distinct_lineups_by_seed': [c['kept_div']['distinct_lineups'] for c in ask_cells],
            'top6_share': pooled_div['top6_share'],
            'exact_copy_share': round(exact_tot / max(kept_tot, 1), 6) if kept_tot else None,
            'set_copy_share': round(set_tot / max(kept_tot, 1), 6) if (kept_tot and has_set_copy) else None,
            'lineup_copy_share': round(lu_copy_tot / max(kept_tot, 1), 6) if kept_tot else None,
            'pre_val_eff5_mean': pre_mean,
            'validator_delta_eff5': delta_val,
        }

    gate_a_pass = all(
        ask_label in by_ask and by_ask[ask_label]['first_try_legal'] > 0.50
        for ask_label, _, _ in asks
    )
    eff5_means = [by_ask[a]['eff5_mean'] for a, _, _ in asks if a in by_ask and by_ask[a]['eff5_mean'] is not None]
    return {
        'code': arm.code,
        'reader_name': arm.reader_name,
        'short_label': arm.short_label,
        'role': arm.role,
        'family': arm.family,
        'decoding_order': arm.decoding_order,
        'guidance': arm.guidance,
        'temperature': arm.temperature,
        'first_try_legal_pooled': round(total_first_legal / max(total_first_n, 1), 6),
        'unreadable_share_pooled': round(total_unrd / max(total_first_n, 1), 6),
        'errors_per_team_pooled': round(total_err / max(total_first_n, 1), 4),
        'rule_shares_pooled': {
            r: (round(pooled_rule_broken[r] / pooled_rule_of[r], 6) if pooled_rule_of[r] > 0 else 0.0)
            for r in all_rule_keys
        },
        'eff5_mean_across_asks': round(float(np.mean(eff5_means)), 4) if eff5_means else None,
        'gate_a_pass': bool(gate_a_pass),
        'sample_seconds': round(total_sec, 2),
        'by_ask': by_ask,
    }


def _eval_candidate_arm(
    code: str,
    arm: dict[str, Any],
    ctrl: dict[str, Any],
    asks: Sequence[tuple[str, float, float]],
) -> dict[str, Any]:
    per_ask_eval: dict[str, dict[str, Any]] = {}
    all_higher = True
    all_close50 = True
    all_plus1 = True
    closures_all: list[float] = []
    deltas_all: list[float] = []

    for ask_label, _, floor_eff5 in asks:
        a_ask = arm['by_ask'].get(ask_label)
        c_ask = ctrl['by_ask'].get(ask_label)
        a_seeds = a_ask['eff5_by_seed'] if a_ask else []
        c_seeds = c_ask['eff5_by_seed'] if c_ask else []
        valid_pair = bool(a_seeds) and len(a_seeds) == len(c_seeds) and all(
            a is not None and c is not None for a, c in zip(a_seeds, c_seeds, strict=True)
        )
        if not valid_pair:
            all_higher = all_close50 = all_plus1 = False
            continue
        deltas = [round(float(a - c), 4) for a, c in zip(a_seeds, c_seeds, strict=True)]
        closures = [
            round(
                (1.0 if float(a) >= float(c) else 0.0)
                if (floor_eff5 - float(c)) <= 1e-9
                else (float(a) - float(c)) / (floor_eff5 - float(c)),
                4,
            )
            for a, c in zip(a_seeds, c_seeds, strict=True)
        ]
        n_s = len(deltas)
        higher_cnt = sum(d > 0.0 for d in deltas)
        close50_cnt = sum(cl >= 0.50 for cl in closures)
        plus1_cnt = sum(d >= 1.0 for d in deltas)
        all_higher = all_higher and (higher_cnt == n_s)
        all_close50 = all_close50 and (close50_cnt == n_s)
        all_plus1 = all_plus1 and (plus1_cnt == n_s)
        closures_all.extend(closures)
        deltas_all.extend(deltas)
        per_ask_eval[ask_label] = {
            'deltas_by_seed': deltas,
            'delta_mean': round(float(np.mean(deltas)), 4),
            'closures_by_seed': closures,
            'closure_mean': round(float(np.mean(closures)), 4),
            'seeds_higher': higher_cnt,
            'seeds_closing_50pct': close50_cnt,
            'seeds_plus_1': plus1_cnt,
            'n_seeds': n_s,
        }

    qualifies = bool(arm['gate_a_pass'] and all_higher)
    return {
        'code': code,
        'reader_name': arm['reader_name'],
        'gate_a_pass': bool(arm['gate_a_pass']),
        'first_try_legal_pooled': float(arm.get('first_try_legal_pooled', 0.0)),
        'eff5_mean_across_asks': (
            float(arm['eff5_mean_across_asks']) if arm.get('eff5_mean_across_asks') is not None else None
        ),
        'all_asks_3of3_higher': bool(all_higher),
        'mean_closure': round(float(np.mean(closures_all)), 4) if closures_all else None,
        'mean_delta_eff5': round(float(np.mean(deltas_all)), 4) if deltas_all else None,
        'qualifies': qualifies,
        'per_ask': per_ask_eval,
    }


def _select_pareto_candidates(
    qualifying: Sequence[dict[str, Any]],
    *,
    max_candidates: int = 2,
) -> list[str]:
    """Select up to `max_candidates` non-dominated Pareto-frontier candidates ranked by diversity lift."""
    if not qualifying:
        return []
    points = [
        {
            'code': item['code'],
            'value': [
                float(item.get('first_try_legal_pooled', 0.0)),
                float(item['eff5_mean_across_asks'])
                if item.get('eff5_mean_across_asks') is not None
                else (-999.0 if item.get('mean_delta_eff5') is None else float(item['mean_delta_eff5'])),
            ],
            'eval': item,
        }
        for item in qualifying
    ]
    frontier_codes = {pt['code'] for pt in _pareto_frontier(points)}
    frontier_items = [item for item in qualifying if item['code'] in frontier_codes]
    ranked = sorted(
        frontier_items,
        key=lambda item: (
            -999.0 if item['mean_delta_eff5'] is None else float(item['mean_delta_eff5']),
            -999.0 if item['mean_closure'] is None else float(item['mean_closure']),
        ),
        reverse=True,
    )
    return [item['code'] for item in ranked[:max_candidates]]


def evaluate_checkpoint_advancement(
    ckpt_arms: dict[str, dict[str, Any]],
    asks: Sequence[tuple[str, float, float]] = ASKS,
) -> dict[str, Any]:
    """Select Battle Stage 1 arms from each checkpoint's non-dominated Pareto frontier (no tiers)."""
    ctrl = next((a for a in ckpt_arms.values() if a['role'] == 'control'), None)
    ref = next((a for a in ckpt_arms.values() if a['role'] == 'reference'), None)
    if ctrl is None:
        return {'error': 'missing control arm', 'advancing': [], 'stop_at_stage0': True}

    evaluations = {
        code: _eval_candidate_arm(code, arm, ctrl, asks)
        for code, arm in ckpt_arms.items()
        if arm['role'] == 'candidate'
    }
    chosen_candidates = _select_pareto_candidates([ev for ev in evaluations.values() if ev['qualifies']])
    advancing: list[str] = []
    if chosen_candidates:
        advancing.append(ctrl['code'])
        advancing.extend(chosen_candidates)

    return {
        'control_code': ctrl['code'],
        'reference_code': ref['code'] if ref is not None else None,
        'reference_clears_gate_a': bool(ref is not None and ref['gate_a_pass']),
        'candidate_evaluations': evaluations,
        'chosen_candidates': chosen_candidates,
        'advancing': advancing,
        'stop_at_stage0': len(chosen_candidates) == 0,
    }


def _round_trip_preflight(
    sample_rows: np.ndarray,
    vocab: edata.RegMBVocab,
    ettin_batcher: edata.EttinFastBatcher,
    compact_batcher: bdata.CompactBpeBatcher,
    validate: sv.Validator,
) -> dict[str, Any]:
    regmb_names = ipg.vocabulary()
    blank_task = edata.make_blank_all6_task()
    built = diffusion_text.in_place_text(
        blank_task, 0.50, ettin_batcher.tokenizer, edata.TEXT_LIMIT, null_ask=ettin_batcher.null_ask,
    )
    ettin_ok = 0
    net84_ok = 0
    checked = 0
    for row in sample_rows:
        if checked >= 20:
            break
        team_orig = edata.decode_team_84(row, vocab)
        paste_orig = mask_paste.team_paste(team_orig)
        if validate(paste_orig) is not None:
            continue
        checked += 1
        key_orig = team_codec.canonical_team_key_from_team(team_orig)

        batch_e, _, _ = ettin_batcher.assemble(row[None, :], np.array([0.50], dtype=np.float32))
        ettin_verdict = team_codec.TeamVerdict.model_validate(
            esamp.decode_and_judge_samples(
                batch_e.input_ids.numpy(), built, blank_task, ettin_batcher.tokenizer, validate, regmb_names=regmb_names,
            )[0]
        )
        if (
            ettin_verdict.legal
            and ettin_verdict.team is not None
            and team_codec.canonical_team_key_from_team(ettin_verdict.team) == key_orig
        ):
            ettin_ok += 1

        ids_b, _ = compact_batcher.encode_batch(row[None, :])
        raw_text = compact_batcher.decode_ids(ids_b[0].tolist())
        compact_verdict = team_codec.TeamVerdict.model_validate(
            bdata.judge_compact_team(
                raw_text, validate, regmb_names=regmb_names,
                eos_token=compact_batcher.eos_token, cls_token=compact_batcher.cls_token,
            )
        )
        if (
            compact_verdict.legal
            and compact_verdict.team is not None
            and team_codec.canonical_team_key_from_team(compact_verdict.team) == key_orig
        ):
            net84_ok += 1

    return {
        'teams_checked': checked,
        'repair': False,
        'ettin17m_matched': ettin_ok,
        'net84_bpe_cls_matched': net84_ok,
        'passed': checked == 20 and ettin_ok == 20 and net84_ok == 20,
    }


def _run_preflight(args: argparse.Namespace) -> Path:
    device = _resolve_device(args.device)
    out_dir = Path(args.out_dir)
    res_path = out_dir / ('stage0_results_smoke.json' if args.smoke else 'stage0_results.json')
    state: dict[str, Any] = (
        json.loads(res_path.read_text(encoding='utf-8'))
        if (res_path.exists() and not args.fresh)
        else {'checkpoints': {}}
    )

    tok = eckpt.load_tokenizer('17m')
    vocab = edata.load_regmb_vocab()
    ettin_batcher = edata.EttinFastBatcher(tok, vocab)
    regmb_names = ipg.vocabulary()
    heldout_ids = _load_heldout_identities(args.heldout_keys_json)
    known_keys, _, known_lineups, sample_rows, sep = _load_train_reference(Path(args.table_214k), vocab, heldout_ids)

    net84_path = _ckpt_path_for(args, 'net84_bpe_cls')
    ck_meta = (ckpt_io.load_checkpoint(net84_path, trusted_objects=True, map_location='cpu').get('meta') or {})
    compact_batcher = bdata.CompactBpeBatcher(
        tok, vocab,
        max_seq_len=int(ck_meta.get('max_seq_len', bdata.MAX_SEQ_LEN)),
        prepend_cls=bool(ck_meta.get('prepend_cls', True)),
    )

    val = sv.Validator(showdown=Path(args.showdown_dir))
    eye_reads: dict[str, list[dict[str, Any]]] = {}
    condition_checks: dict[str, dict[str, Any]] = {}
    ckpt_receipts: dict[str, dict[str, Any]] = {}
    try:
        rt = _round_trip_preflight(sample_rows, vocab, ettin_batcher, compact_batcher, val)
        selected_ckpts = list(args.checkpoints)

        # Eye-read 3 teams per new sampler mode + condition sensitivity g=1.0 -> 1.5 -> 2.0 on each selected checkpoint
        for ckpt_key in selected_ckpts:
            spec = CHECKPOINT_BY_KEY[ckpt_key]
            cpath = _ckpt_path_for(args, ckpt_key)
            ckpt_receipts[ckpt_key] = {
                'path': str(cpath),
                'sha256': _sha256_file(cpath) if cpath.exists() else None,
                'reader_name': spec.reader_name,
                'family': spec.family,
            }
            if not cpath.exists():
                raise FileNotFoundError(f'Missing checkpoint for {ckpt_key}: {cpath}')

            print(f'[preflight:{ckpt_key}] Loading {cpath.name} on {device}...', flush=True)
            if spec.family == 'ettin17m':
                model, _ = eckpt.load_ema_checkpoint(cpath, device=device)
                model.eval()
                modes = ('ettin_conf_g2_t1', 'ettin_rand_g2_t1')
                cond_arms = ('ettin_conf_g1_t1', 'ettin_conf_g15_t1', 'ettin_conf_g2_t1')
                profile = detect_hardware_runtime(
                    spec.family,
                    device,
                    requested_precision=str(getattr(args, 'precision', 'auto')),
                    use_amp_bf16_ettin=bool(args.use_amp_bf16_ettin),
                    batch_size_override=args.batch_size_ettin,
                )
                amp = profile.use_amp_bf16
                for mcode in modes:
                    ids_np, dt = _draw_ettin_batch(
                        model, ettin_batcher, ARM_BY_CODE[mcode], 0.531, [9001, 9002, 9003],
                        device=device, batch_size=3, use_amp_bf16=amp,
                    )
                    team_verdicts, raws = _judge_batch(
                        'ettin17m', ids_np, ask_val=0.531, validate=val, regmb_names=regmb_names,
                        known_train_keys=known_keys, known_train_lineups=known_lineups,
                        ettin_batcher=ettin_batcher,
                    )
                    eye_reads[f'{ckpt_key}:{mcode}'] = [
                        {
                            'seed': 9001 + i,
                            'legal': team_verdict.legal,
                            'reads_as_team': team_verdict.reads_as_team,
                            'leftover_mask_tokens': int(np.sum(ids_np[i] == ettin_batcher.mask_id)),
                            'reasons': list(team_verdict.reasons),
                            'raw_text': raws[i],
                            'paste': team_verdict.showdown_paste(),
                        }
                        for i, team_verdict in enumerate(team_verdicts)
                    ]
                    print(
                        f'  eye-read {ckpt_key}:{mcode}: legal={sum(team_verdict.legal for team_verdict in team_verdicts)}/3 ({dt:.1f}s)',
                        flush=True,
                    )

                cond_out: dict[str, Any] = {}
                prev_ids: np.ndarray | None = None
                for acode in cond_arms:
                    arm = ARM_BY_CODE[acode]
                    ids_np, _ = _draw_ettin_batch(
                        model, ettin_batcher, arm, 0.531, [9101, 9102, 9103, 9104],
                        device=device, batch_size=4, use_amp_bf16=amp,
                    )
                    team_verdicts, _ = _judge_batch(
                        'ettin17m', ids_np, ask_val=0.531, validate=val, regmb_names=regmb_names,
                        known_train_keys=known_keys, known_train_lineups=known_lineups,
                        ettin_batcher=ettin_batcher,
                    )
                    diff_vs_prev = float((ids_np != prev_ids).mean()) if prev_ids is not None else 0.0
                    prev_ids = ids_np
                    cond_out[acode] = {
                        'guidance': arm.guidance,
                        'legal_count': sum(1 for team_verdict in team_verdicts if team_verdict.legal),
                        'n': len(team_verdicts),
                        'token_diff_vs_prev': round(diff_vs_prev, 4),
                    }
                condition_checks[ckpt_key] = cond_out
                del model
                _clear_device_cache(device)
            else:
                model_b, max_len, prepend_cls = _load_net84_bpe_model(cpath, device)
                cb = bdata.CompactBpeBatcher(tok, vocab, max_seq_len=max_len, prepend_cls=prepend_cls)
                modes = ('bpe_conf_g2_t1', 'bpe_rand_g2_t075')
                cond_arms = ('bpe_conf_g1_t1', 'bpe_conf_g15_t1', 'bpe_conf_g2_t1')
                for mcode in modes:
                    ids_np, dt = _draw_net84_bpe_batch(
                        model_b, cb, ARM_BY_CODE[mcode], 0.531, [9001, 9002, 9003],
                        device=device, batch_size=3,
                    )
                    team_verdicts, raws = _judge_batch(
                        'net84_bpe', ids_np, ask_val=0.531, validate=val, regmb_names=regmb_names,
                        known_train_keys=known_keys, known_train_lineups=known_lineups,
                        compact_batcher=cb,
                    )
                    eye_reads[f'{ckpt_key}:{mcode}'] = [
                        {
                            'seed': 9001 + i,
                            'legal': team_verdict.legal,
                            'reads_as_team': team_verdict.reads_as_team,
                            'leftover_mask_tokens': int(np.sum(ids_np[i] == cb.mask_id)),
                            'reasons': list(team_verdict.reasons),
                            'raw_text': raws[i],
                            'paste': team_verdict.showdown_paste(),
                        }
                        for i, team_verdict in enumerate(team_verdicts)
                    ]
                    print(
                        f'  eye-read {ckpt_key}:{mcode}: legal={sum(team_verdict.legal for team_verdict in team_verdicts)}/3 ({dt:.1f}s)',
                        flush=True,
                    )

                cond_out = {}
                prev_ids = None
                for acode in cond_arms:
                    arm = ARM_BY_CODE[acode]
                    ids_np, _ = _draw_net84_bpe_batch(
                        model_b, cb, arm, 0.531, [9101, 9102, 9103, 9104],
                        device=device, batch_size=4,
                    )
                    team_verdicts, _ = _judge_batch(
                        'net84_bpe', ids_np, ask_val=0.531, validate=val, regmb_names=regmb_names,
                        known_train_keys=known_keys, known_train_lineups=known_lineups,
                        compact_batcher=cb,
                    )
                    diff_vs_prev = float((ids_np != prev_ids).mean()) if prev_ids is not None else 0.0
                    prev_ids = ids_np
                    cond_out[acode] = {
                        'guidance': arm.guidance,
                        'legal_count': sum(1 for team_verdict in team_verdicts if team_verdict.legal),
                        'n': len(team_verdicts),
                        'token_diff_vs_prev': round(diff_vs_prev, 4),
                    }
                condition_checks[ckpt_key] = cond_out
                del model_b
                _clear_device_cache(device)
    finally:
        val.close()

    zero_masks = all(
        row['leftover_mask_tokens'] == 0
        for rows in eye_reads.values()
        for row in rows
    )
    cond_shifts = all(
        any(v['token_diff_vs_prev'] > 0.0 for v in ck.values())
        for ck in condition_checks.values()
    )
    state['preflight'] = {
        'device': str(device),
        'tables': False,
        'lookahead': False,
        'repair': False,
        'top_p': 1.0,
        'tokens_per_pass': 1,
        'table_214k': str(args.table_214k),
        'table_214k_sha256': _sha256_file(Path(args.table_214k)),
        'checkpoints': ckpt_receipts,
        'round_trip': rt,
        'separation': sep,
        'condition_sensitivity': condition_checks,
        'eye_read_zero_leftover_masks': zero_masks,
        'condition_shifts_nonzero': cond_shifts,
        'eye_reads': eye_reads,
        'passed': bool(rt['passed'] and sep['passed'] and zero_masks and cond_shifts),
    }
    _save_json(res_path, state)
    print(f"PREFLIGHT_DONE passed={state['preflight']['passed']} -> {res_path}", flush=True)
    return res_path


def _run_checkpoint_screen(
    args: argparse.Namespace,
    ckpt_key: str,
    state: dict[str, Any],
    res_path: Path,
    kept_dir: Path,
    *,
    seeds: Sequence[int],
    first_batch: int,
    keep_target: int,
    max_tries: int,
    device: torch.device,
    tok: Any,
    vocab: edata.RegMBVocab,
    ettin_batcher: edata.EttinFastBatcher,
    regmb_names: dict[str, frozenset[str]],
    known_keys: set[tuple[tuple[Any, ...], ...]],
    known_set_copy_keys: set[str],
    known_lineups: set[tuple[str, ...]],
    heldout_ids: frozenset[str],
    val: sv.Validator,
) -> None:
    spec = CHECKPOINT_BY_KEY[ckpt_key]
    cpath = _ckpt_path_for(args, ckpt_key)
    if not cpath.exists():
        raise FileNotFoundError(f'Missing checkpoint for {ckpt_key}: {cpath}')
    checkpoint_sha256 = _sha256_file(cpath)
    batch_override = args.batch_size_ettin if spec.family == 'ettin17m' else args.batch_size_net84
    runtime_profile = detect_hardware_runtime(
        spec.family,
        device,
        requested_precision=str(getattr(args, 'precision', 'auto')),
        use_amp_bf16_ettin=bool(args.use_amp_bf16_ettin),
        batch_size_override=batch_override,
    )
    use_amp = runtime_profile.use_amp_bf16
    precision = runtime_profile.precision
    hardware = runtime_profile.hardware
    bsz = runtime_profile.batch_size
    ck_state = state['checkpoints'].setdefault(ckpt_key, {
        'key': ckpt_key,
        'family': spec.family,
        'reader_name': spec.reader_name,
        'short_label': spec.short_label,
        'checkpoint_path': str(cpath),
        'checkpoint_sha256': checkpoint_sha256,
        'cells': {},
        'arms': {},
    })
    ck_state.setdefault('cells', {})
    ck_state.setdefault('arms', {})
    _validate_or_init_checkpoint_config(
        ck_state,
        CheckpointRunConfig(
            checkpoint_sha256=checkpoint_sha256,
            first_batch=int(first_batch),
            keep_target=int(keep_target),
            precision=precision,
        ),
        fresh=bool(args.fresh),
    )

    arms = ARMS_BY_FAMILY[spec.family]
    if args.arms:
        sel = set(args.arms)
        arms = tuple(a for a in arms if a.code in sel)
    needed_cells = [
        (arm, ask_idx, ask_label, ask_val, s)
        for arm in arms
        for ask_idx, (ask_label, ask_val, _) in enumerate(ASKS)
        for s in seeds
        if args.fresh or f'{ask_label}__s{s}' not in ck_state['cells'].setdefault(arm.code, {})
    ]
    if needed_cells:
        if spec.family == 'ettin17m':
            model: torch.nn.Module = eckpt.load_ema_checkpoint(cpath, device=device)[0]
            model.eval()
            compact_batcher: bdata.CompactBpeBatcher | None = None
        else:
            model_b, max_len, prepend_cls = _load_net84_bpe_model(cpath, device)
            model = model_b
            compact_batcher = bdata.CompactBpeBatcher(tok, vocab, max_seq_len=max_len, prepend_cls=prepend_cls)

        auto_batch_enabled = bool(getattr(args, 'auto_batch', True)) and batch_override is None
        if auto_batch_enabled and device.type == 'cuda':
            bsz, vram_receipt = _autotune_sampling_batch(
                spec.family,
                model,
                device=device,
                base_batch=bsz,
                max_batch=max(first_batch, max_tries),
                use_amp_bf16=use_amp,
                target_vram_frac=float(getattr(args, 'target_vram_frac', vram_tune.DEFAULT_TARGET_VRAM_FRAC)),
                ettin_batcher=ettin_batcher if spec.family == 'ettin17m' else None,
                compact_batcher=compact_batcher,
            )
            ck_state['vram_autotune'] = vram_receipt
            print(
                f'[{ckpt_key}] CUDA VRAM autotune ({vram_receipt["gpu_name"]}, '
                f'{vram_receipt["total_mem_mib"]:.0f} MiB): sample_batch={bsz} '
                f'({vram_receipt.get("sample_batch_vram_pct", 0.0):.1f}% peak VRAM)',
                flush=True,
            )

        vram_note = f', {runtime_profile.vram_gb:.1f} GB VRAM' if runtime_profile.vram_gb is not None else ''
        print(
            f'[{ckpt_key}] Running {cpath.name} on {device} '
            f'({hardware}{vram_note}, {precision}, batch_size={bsz}, {len(needed_cells)} cells)...',
            flush=True,
        )

        for arm, ask_idx, ask_label, ask_val, s in needed_cells:
            ckey = f'{ask_label}__s{s}'
            cell_summary, kept_records = _run_cell(
                family=spec.family,
                model=model,
                arm=arm,
                ask_idx=ask_idx,
                ask_label=ask_label,
                ask_val=ask_val,
                seed=s,
                first_batch=first_batch,
                keep_target=keep_target,
                max_tries=max_tries,
                batch_size=bsz,
                device=device,
                hardware=hardware,
                precision=precision,
                use_amp_bf16=use_amp,
                validate=val,
                regmb_names=regmb_names,
                known_train_keys=known_keys,
                known_train_set_copy_keys=known_set_copy_keys,
                known_train_lineups=known_lineups,
                heldout_ids=heldout_ids,
                ettin_batcher=ettin_batcher if spec.family == 'ettin17m' else None,
                compact_batcher=compact_batcher,
            )
            ck_state['cells'].setdefault(arm.code, {})[ckey] = cell_summary
            kept_path = kept_dir / f'{ckpt_key}__{arm.code}.json'
            kept_blob = json.loads(kept_path.read_text(encoding='utf-8')) if kept_path.exists() else {}
            kept_blob[ckey] = kept_records
            _save_json(kept_path, kept_blob)

            ck_state['arms'][arm.code] = _aggregate_arm(arm, ck_state['cells'][arm.code], ASKS, seeds)
            _save_json(res_path, state)
            print(
                f"  [{ckpt_key}] {arm.code:32s} {ckey:10s} "
                f"leg={cell_summary['first_try_legal']:5.1%} "
                f"kept={cell_summary['kept']:2d}/{keep_target} "
                f"eff5={cell_summary['kept_div']['eff5'] or 0:5.2f} "
                f"LU={cell_summary['kept_div']['distinct_lineups']:2d} "
                f"({cell_summary['sample_seconds']:5.1f}s)",
                flush=True,
            )

        del model
        _clear_device_cache(device)

    for arm in ARMS_BY_FAMILY[spec.family]:
        if ck_state['cells'].get(arm.code):
            ck_state['arms'][arm.code] = _aggregate_arm(arm, ck_state['cells'][arm.code], ASKS, seeds)
    ck_state['advancement'] = evaluate_checkpoint_advancement(ck_state['arms'], ASKS)
    _save_json(res_path, state)


def _run_screen(args: argparse.Namespace) -> Path:
    device = _resolve_device(args.device)
    out_dir = Path(args.out_dir)
    kept_dir = out_dir / ('kept_teams_smoke' if args.smoke else 'kept_teams')
    kept_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / ('stage0_results_smoke.json' if args.smoke else 'stage0_results.json')
    state: dict[str, Any] = (
        json.loads(res_path.read_text(encoding='utf-8'))
        if (res_path.exists() and not args.fresh)
        else {'checkpoints': {}}
    )
    state.setdefault('checkpoints', {})

    seeds = SMOKE_SEEDS if args.smoke else SEEDS
    first_batch = int(args.first_batch or (SMOKE_FIRST_BATCH if args.smoke else DEFAULT_FIRST_BATCH))
    keep_target = int(args.keep or (SMOKE_KEEP if args.smoke else DEFAULT_KEEP))
    max_tries = int(DEFAULT_REDRAW_MULT * keep_target)

    tok = eckpt.load_tokenizer('17m')
    vocab = edata.load_regmb_vocab()
    ettin_batcher = edata.EttinFastBatcher(tok, vocab)
    regmb_names = ipg.vocabulary()
    heldout_ids = _load_heldout_identities(args.heldout_keys_json)
    known_keys, known_set_copy_keys, known_lineups, _, _ = _load_train_reference(Path(args.table_214k), vocab, heldout_ids)
    val = sv.Validator(showdown=Path(args.showdown_dir))
    try:
        for ckpt_key in args.checkpoints:
            _run_checkpoint_screen(
                args, ckpt_key, state, res_path, kept_dir,
                seeds=seeds, first_batch=first_batch, keep_target=keep_target, max_tries=max_tries,
                device=device, tok=tok, vocab=vocab, ettin_batcher=ettin_batcher,
                regmb_names=regmb_names,
                known_keys=known_keys, known_set_copy_keys=known_set_copy_keys, known_lineups=known_lineups,
                heldout_ids=heldout_ids, val=val,
            )
    finally:
        val.close()

    print(f'SCREEN_DONE -> {res_path}', flush=True)
    return res_path


def _ordered_arms(ck: dict[str, Any]) -> list[dict[str, Any]]:
    arms_map = ck.get('arms') or {}
    family = ck.get('family', 'ettin17m')
    order = [a.code for a in ARMS_BY_FAMILY.get(family, ())]
    ordered = [arms_map[c] for c in order if c in arms_map]
    seen = {a['code'] for a in ordered}
    ordered.extend(v for k, v in arms_map.items() if k not in seen)
    return ordered


def _pareto_frontier(points: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return non-dominated points maximizing both x (legality %) and y (eff5), sorted by x ascending."""
    ordered = sorted(points, key=lambda p: (-float(p['value'][0]), -float(p['value'][1])))
    frontier: list[dict[str, Any]] = []
    best_y = float('-inf')
    last_x: float | None = None
    for pt in ordered:
        x = float(pt['value'][0])
        y = float(pt['value'][1])
        is_exact_tie = last_x is not None and abs(x - last_x) <= 1e-12 and abs(y - best_y) <= 1e-12
        if y > best_y + 1e-12 or is_exact_tie:
            frontier.append(pt)
            if y > best_y:
                best_y = y
            last_x = x
    frontier.reverse()
    return frontier


def _build_pareto_chart(state: dict[str, Any], out_dir: Path) -> Path:
    """Interactive scatter chart with per-checkpoint Pareto curves: legality vs eff5."""
    series: list[dict[str, Any]] = []
    colors = {
        'ettin_allglobal': '#2563eb',
        'ettin_cd50': '#0d9488',
        'net84_bpe_cls': '#d97706',
    }
    legend_names = {
        'ettin_allglobal': 'Ettin 17M, all-global',
        'ettin_cd50': 'Ettin 17M, epoch-50',
        'net84_bpe_cls': 'Small BPE, [CLS]-anchored',
    }
    plain_arm_labels = {
        'ettin_conf_g2_t1': 'Control, g=2.0',
        'ettin_conf_g1_t1': 'Guidance 1.0',
        'ettin_conf_g15_t1': 'Guidance 1.5',
        'ettin_stc_gsp10_tsp100_tset075': 'Species-first, T=1.0',
        'ettin_stc_gsp10_tsp1125_tset075': 'Species-first, T=1.125',
        'ettin_stc_gsp10_tsp125_tset075': 'Species-first, T=1.25',
        'ettin_sched_g1_to_g2_t075': 'Pass-scheduled, T=1.0',
        'ettin_rand_g2_t1': 'Random order, g=2.0',
        'bpe_conf_g2_t1': 'Control, g=2.0',
        'bpe_conf_g1_t1': 'Guidance 1.0',
        'bpe_conf_g15_t1': 'Guidance 1.5',
        'bpe_sched_g1_to_g2_t075': 'Pass-scheduled, T=1.0',
        'bpe_sched_g1_t125_to_g2_t075': 'Pass-scheduled, T=1.25',
        'bpe_rand_g2_t1': 'Random order, g=2.0',
        'bpe_rand_g2_t075': 'Random order, T=0.75',
    }
    label_positions = {
        ('ettin_allglobal', 'ettin_rand_g2_t1'): 'top',
        ('ettin_allglobal', 'ettin_stc_gsp10_tsp125_tset075'): 'right',
        ('ettin_allglobal', 'ettin_stc_gsp10_tsp100_tset075'): 'right',
        ('ettin_allglobal', 'ettin_sched_g1_to_g2_t075'): 'right',
        ('ettin_cd50', 'ettin_rand_g2_t1'): 'top',
        ('ettin_cd50', 'ettin_stc_gsp10_tsp125_tset075'): 'left',
        ('ettin_cd50', 'ettin_stc_gsp10_tsp1125_tset075'): 'left',
        ('ettin_cd50', 'ettin_stc_gsp10_tsp100_tset075'): 'left',
        ('ettin_cd50', 'ettin_conf_g2_t1'): 'left',
        ('net84_bpe_cls', 'bpe_conf_g15_t1'): 'top',
        ('net84_bpe_cls', 'bpe_rand_g2_t1'): 'right',
        ('net84_bpe_cls', 'bpe_rand_g2_t075'): 'top',
        ('net84_bpe_cls', 'bpe_conf_g2_t1'): 'left',
    }
    symbols = {'control': 'diamond', 'reference': 'triangle', 'candidate': 'circle'}

    first_ckpt_key = next(iter(state.get('checkpoints', {})), '')
    for ckpt_key, ck in state.get('checkpoints', {}).items():
        color = colors.get(ckpt_key, '#64748b')
        series_name = legend_names.get(ckpt_key, ck['short_label'])
        raw_pts: list[dict[str, Any]] = []
        for arm in _ordered_arms(ck):
            leg_pct = round(100.0 * float(arm['first_try_legal_pooled']), 2)
            eff5 = arm.get('eff5_mean_across_asks')
            if eff5 is None:
                continue
            raw_pts.append({
                'value': [leg_pct, round(float(eff5), 3)],
                'name': plain_arm_labels.get(arm['code'], arm['short_label']),
                'fullName': f"{series_name} | {arm['reader_name']}",
                'code': arm['code'],
                'role': arm['role'],
                'gateA': arm['gate_a_pass'],
                'symbol': symbols.get(arm['role'], 'circle'),
                'symbolSize': 14 if arm['role'] == 'control' else 11,
            })

        frontier = _pareto_frontier(raw_pts)
        frontier_codes = {pt['code'] for pt in frontier}
        pts: list[dict[str, Any]] = []
        for pt in raw_pts:
            on_frontier = pt['code'] in frontier_codes
            enriched = dict(pt)
            enriched['onFrontier'] = on_frontier
            enriched['symbolSize'] = (14 if pt['role'] == 'control' else 11) if on_frontier else 8
            enriched['itemStyle'] = {
                'color': color,
                'opacity': 1.0 if on_frontier else 0.35,
                'borderColor': '#ffffff' if on_frontier else color,
                'borderWidth': 1.5 if on_frontier else 0.5,
            }
            enriched['label'] = {
                'show': on_frontier,
                'position': label_positions.get((ckpt_key, pt['code']), 'top'),
                'distance': 6,
                'fontSize': 10,
                'formatter': '{b}',
            }
            pts.append(enriched)

        if len(frontier) >= 2:
            series.append({
                'name': series_name,
                'type': 'line',
                'data': [
                    {'value': pt['value'], 'name': pt['name']}
                    for pt in frontier
                ],
                'showSymbol': False,
                'smooth': False,
                'z': 2,
                'lineStyle': {
                    'color': color,
                    'width': 2.5,
                    'type': 'solid',
                },
                'itemStyle': {'color': color},
                'emphasis': {'focus': 'series'},
                'tooltip': {'show': False},
            })

        scatter_entry: dict[str, Any] = {
            'name': series_name,
            'type': 'scatter',
            'data': pts,
            'z': 4,
            'itemStyle': {'color': color},
            'emphasis': {'focus': 'series'},
            'labelLayout': {'hideOverlap': True, 'moveOverlap': 'shiftY'},
        }
        if ckpt_key == first_ckpt_key:
            scatter_entry['markLine'] = {
                'silent': True,
                'symbol': 'none',
                'lineStyle': {'color': '#94a3b8', 'type': 'dashed', 'width': 1.2},
                'label': {'color': '#94a3b8', 'fontSize': 10},
                'data': [
                    {'xAxis': 50.0, 'label': {'formatter': '50% legality bar'}},
                    {'yAxis': 11.38, 'label': {'formatter': '214k floor (11.38)'}},
                ],
            }
        series.append(scatter_entry)

    option = {
        'tooltip': {
            'trigger': 'item',
            'formatter': '{a}<br/>{b}<br/>Legality (%) and effective species: {c}',
        },
        'legend': {'top': 6},
        'grid': {'left': 56, 'right': 138, 'top': 64, 'bottom': 52},
        'xAxis': {
            'type': 'value',
            'name': 'First-try Showdown legality (%)',
            'nameLocation': 'middle',
            'nameGap': 32,
            'min': 0,
            'max': 102,
        },
        'yAxis': {
            'type': 'value',
            'name': '5-team effective species',
            'nameGap': 18,
            'min': 5,
            'max': 12,
        },
        'series': series,
    }
    path = out_dir / 'legality_vs_eff5_pareto.html'
    EC.write_chart(
        option,
        path,
        title='BPE sampling comparison: legality versus 5-team effective species',
        subtitle="Solid curves trace each checkpoint's Pareto frontier. Faded points are dominated and remain inspectable on hover. Dashed lines mark the 50% legality bar and the 214k training floor.",
        height=460,
    )
    return path


def _build_eff5_bar_chart(state: dict[str, Any], out_dir: Path) -> Path:
    """Grouped bar chart comparing eff5 on asks 12/24 and 0.531 across every checkpoint and arm."""
    labels: list[str] = []
    vals_12: list[float] = []
    vals_531: list[float] = []
    for ck in state.get('checkpoints', {}).values():
        for arm in _ordered_arms(ck):
            labels.append(f"{ck['short_label']}: {arm['short_label']}")
            v12 = (arm['by_ask'].get('12/24') or {}).get('eff5_mean')
            v531 = (arm['by_ask'].get('0.531') or {}).get('eff5_mean')
            vals_12.append(round(float(v12), 3) if v12 is not None else 0.0)
            vals_531.append(round(float(v531), 3) if v531 is not None else 0.0)

    option = {
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'shadow'}},
        'legend': {'top': 8},
        'grid': {'left': 60, 'right': 36, 'top': 48, 'bottom': 150},
        'dataZoom': [{'type': 'inside'}, {'type': 'slider', 'bottom': 12}],
        'xAxis': {
            'type': 'category',
            'data': labels,
            'axisLabel': {'rotate': 35, 'interval': 0, 'fontSize': 10},
        },
        'yAxis': {'type': 'value', 'name': '5-team effective species (eff5)'},
        'series': [
            {
                'name': 'Ask 12/24 (floor 11.69)',
                'type': 'bar',
                'data': vals_12,
                'itemStyle': {'color': '#2563eb'},
                'emphasis': {'focus': 'series'},
                'markLine': {
                    'silent': True,
                    'symbol': 'none',
                    'lineStyle': {'type': 'dashed', 'color': '#2563eb'},
                    'data': [{'yAxis': 11.69}],
                },
            },
            {
                'name': 'Ask 0.531 (floor 11.07)',
                'type': 'bar',
                'data': vals_531,
                'itemStyle': {'color': '#0d9488'},
                'emphasis': {'focus': 'series'},
                'markLine': {
                    'silent': True,
                    'symbol': 'none',
                    'lineStyle': {'type': 'dashed', 'color': '#0d9488'},
                    'data': [{'yAxis': 11.07}],
                },
            },
        ],
    }
    path = out_dir / 'eff5_by_ask.html'
    EC.write_chart(
        option,
        path,
        title='5-team effective species by ask across cooled BPE checkpoints',
        subtitle='Dashed lines mark 214k ridge training floors: 11.69 at 12/24 and 11.07 at 0.531.',
        height=460,
    )
    return path


def _build_rules_chart(state: dict[str, Any], out_dir: Path) -> Path:
    """Stacked bar chart of primary Pokémon Showdown rule-violation shares across all arms."""
    key_rules = (
        ('unreadable_share_pooled', 'Unreadable output', '#111827'),
        ('not a Reg M-B move', 'Unknown move', '#dc2626'),
        ("move the species can't learn", "Move species can't learn", '#7c3aed'),
        ('same move twice on one Pokémon', 'Duplicate move', '#2563eb'),
        ('species used more than once', 'Duplicate species', '#0891b2'),
        ('item used more than once', 'Duplicate item', '#0d9488'),
        ('Stat Points over 66', 'Stat Points over 66', '#64748b'),
        ('not a Reg M-B species', 'Unknown species', '#ea580c'),
    )
    labels: list[str] = []
    by_rule: dict[str, list[float]] = {rk: [] for rk, _, _ in key_rules}
    for ck in state.get('checkpoints', {}).values():
        for arm in _ordered_arms(ck):
            labels.append(f"{ck['short_label']}: {arm['short_label']}")
            rs = arm.get('rule_shares_pooled') or {}
            for rk, _, _ in key_rules:
                val = arm['unreadable_share_pooled'] if rk == 'unreadable_share_pooled' else rs.get(rk, 0.0)
                by_rule[rk].append(round(100.0 * float(val), 2))

    series = [
        {
            'name': rlabel,
            'type': 'bar',
            'data': by_rule[rk],
            'itemStyle': {'color': col},
            'emphasis': {'focus': 'series'},
        }
        for rk, rlabel, col in key_rules
    ]
    option = {
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'shadow'}},
        'legend': {'top': 8},
        'grid': {'left': 60, 'right': 30, 'top': 64, 'bottom': 150},
        'dataZoom': [{'type': 'inside'}, {'type': 'slider', 'bottom': 12}],
        'xAxis': {
            'type': 'category',
            'data': labels,
            'axisLabel': {'rotate': 35, 'interval': 0, 'fontSize': 10},
        },
        'yAxis': {'type': 'value', 'name': 'Violation share (%)', 'min': 0, 'max': 100},
        'series': series,
    }
    path = out_dir / 'rule_violations_breakdown.html'
    EC.write_chart(
        option,
        path,
        title='Rule-violation shares across BPE sampling arms',
        subtitle='Unreadable share is over all first-batch drafts; individual rule bars are conditional shares over readable teams.',
        height=460,
    )
    return path


def _build_copy_and_redraw_chart(state: dict[str, Any], out_dir: Path) -> Path:
    """Grouped bar chart of line-up copy (6 fields), set copy (48 fields), exact copy (84 fields), and redraw delta."""
    labels: list[str] = []
    lu_copy_pct: list[float] = []
    set_copy_pct: list[float] = []
    exact_copy_pct: list[float] = []
    redraw_delta: list[float] = []
    for ck in state.get('checkpoints', {}).values():
        for arm in _ordered_arms(ck):
            labels.append(f"{ck['short_label']}: {arm['short_label']}")
            ask_vals = list(arm.get('by_ask', {}).values())
            lc = [a['lineup_copy_share'] for a in ask_vals if a.get('lineup_copy_share') is not None]
            sc = [a['set_copy_share'] for a in ask_vals if a.get('set_copy_share') is not None]
            ec = [a['exact_copy_share'] for a in ask_vals if a.get('exact_copy_share') is not None]
            rd = [a['validator_delta_eff5'] for a in ask_vals if a.get('validator_delta_eff5') is not None]
            lu_copy_pct.append(round(100.0 * float(np.mean(lc)), 2) if lc else 0.0)
            set_copy_pct.append(round(100.0 * float(np.mean(sc)), 2) if sc else 0.0)
            exact_copy_pct.append(round(100.0 * float(np.mean(ec)), 2) if ec else 0.0)
            redraw_delta.append(round(float(np.mean(rd)), 3) if rd else 0.0)

    option = {
        'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'shadow'}},
        'legend': {'top': 8},
        'grid': {'left': 60, 'right': 64, 'top': 48, 'bottom': 150},
        'dataZoom': [{'type': 'inside'}, {'type': 'slider', 'bottom': 12}],
        'xAxis': {
            'type': 'category',
            'data': labels,
            'axisLabel': {'rotate': 35, 'interval': 0, 'fontSize': 10},
        },
        'yAxis': [
            {'type': 'value', 'name': 'Training copy rate (%)'},
            {'type': 'value', 'name': 'Validator redraw eff5 delta'},
        ],
        'series': [
            {
                'name': 'Line-up copy, 6 fields (%)',
                'type': 'bar',
                'yAxisIndex': 0,
                'data': lu_copy_pct,
                'itemStyle': {'color': '#ea580c'},
                'emphasis': {'focus': 'series'},
            },
            {
                'name': 'Set copy, 48 fields (%)',
                'type': 'bar',
                'yAxisIndex': 0,
                'data': set_copy_pct,
                'itemStyle': {'color': '#7c3aed'},
                'emphasis': {'focus': 'series'},
            },
            {
                'name': 'Exact copy, 84 fields (%)',
                'type': 'bar',
                'yAxisIndex': 0,
                'data': exact_copy_pct,
                'itemStyle': {'color': '#dc2626'},
                'emphasis': {'focus': 'series'},
            },
            {
                'name': 'Post- minus pre-validator eff5',
                'type': 'line',
                'yAxisIndex': 1,
                'data': redraw_delta,
                'itemStyle': {'color': '#2563eb'},
                'emphasis': {'focus': 'series'},
            },
        ],
    }
    path = out_dir / 'copy_rates_and_redraw_delta.html'
    EC.write_chart(
        option,
        path,
        title='Training copy rates and validator redraw delta across arms',
        subtitle='Line-up copy (6 fields), set copy (48 fields), exact copy (84 fields), and redraw delta across asks 12/24 and 0.531.',
        height=460,
    )
    return path


def _write_summary_md(state: dict[str, Any], artifacts_dir: Path, charts: Sequence[Path]) -> Path:
    lines: list[str] = [
        '# BPE sampling comparison across cooled checkpoints',
        '',
        'Every arm ran with frozen weights, 1 token per pass, `top_p = 1.0`, and default unconstrained sampling with no legal construction tables or repair.',
        '',
    ]
    for ckpt_key, ck in state.get('checkpoints', {}).items():
        adv = ck.get('advancement') or evaluate_checkpoint_advancement(ck.get('arms', {}), ASKS)
        lines.append(f"## {ck['reader_name']}")
        lines.append('')
        lines.append(
            f"Checkpoint `{Path(ck['checkpoint_path']).name}` with SHA-256 prefix `{ck['checkpoint_sha256'][:12]}`."
        )
        if adv.get('stop_at_stage0'):
            lines.append('Verdict: stop at Stage 0 because zero candidate arms cleared Gate A and beat the control on all 3 seeds.')
        else:
            adv_names = [f"{ck['arms'][c]['reader_name']} (`{c}`)" for c in adv['advancing'] if c in ck['arms']]
            lines.append('Advancing shortlist to Battle Stage 1: ' + '; '.join(adv_names) + '.')
        lines.append('')
        lines.append(
            '| Role | Reader name | Code ID | Legal `12/24` | Legal `0.531` | `eff5` `12/24` | `eff5` `0.531` | Distinct LU `12/24` / `0.531` | Line-up copy | Set copy | Exact copy | Redraw delta `eff5` | Gate A |'
        )
        lines.append('| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |')
        for arm in _ordered_arms(ck):
            a12 = arm['by_ask'].get('12/24') or {}
            a531 = arm['by_ask'].get('0.531') or {}
            l12 = f"{100.0 * a12.get('first_try_legal', 0.0):.1f}%"
            l531 = f"{100.0 * a531.get('first_try_legal', 0.0):.1f}%"
            e12 = f"{a12['eff5_mean']:.2f}" if a12.get('eff5_mean') is not None else 'n/a'
            e531 = f"{a531['eff5_mean']:.2f}" if a531.get('eff5_mean') is not None else 'n/a'
            lu_str = f"{a12.get('distinct_lineups_pooled', 0)} / {a531.get('distinct_lineups_pooled', 0)}"
            lu_copies = [x for x in (a12.get('lineup_copy_share'), a531.get('lineup_copy_share')) if x is not None]
            set_copies = [x for x in (a12.get('set_copy_share'), a531.get('set_copy_share')) if x is not None]
            ex_copies = [x for x in (a12.get('exact_copy_share'), a531.get('exact_copy_share')) if x is not None]
            rds = [x for x in (a12.get('validator_delta_eff5'), a531.get('validator_delta_eff5')) if x is not None]
            lu_c = f"{100.0 * float(np.mean(lu_copies)):.1f}%" if lu_copies else 'n/a'
            set_c = f"{100.0 * float(np.mean(set_copies)):.1f}%" if set_copies else 'n/a'
            ex_c = f"{100.0 * float(np.mean(ex_copies)):.1f}%" if ex_copies else 'n/a'
            rd_s = f"{float(np.mean(rds)):+.2f}" if rds else 'n/a'
            gate_s = 'Pass' if arm['gate_a_pass'] else 'Fail'
            lines.append(
                f"| {arm['role']} | {arm['reader_name']} | `{arm['code']}` | {l12} | {l531} | {e12} | {e531} | {lu_str} | {lu_c} | {set_c} | {ex_c} | {rd_s} | {gate_s} |"
            )
        lines.append('')

    lines.append('## Figures')
    lines.append('')
    for ch in charts:
        lines.append(f'- `{ch.name}`')
    lines.append('')
    out_path = artifacts_dir / 'summary.md'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(lines), encoding='utf-8')
    return out_path


def _run_report(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    res_path = out_dir / ('stage0_results_smoke.json' if args.smoke else 'stage0_results.json')
    if not res_path.exists():
        raise FileNotFoundError(f'Missing Stage 0 results JSON: {res_path}')
    state = json.loads(res_path.read_text(encoding='utf-8'))
    for ck in state.get('checkpoints', {}).values():
        ck['advancement'] = evaluate_checkpoint_advancement(ck.get('arms', {}), ASKS)
    _save_json(res_path, state)

    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    charts = [
        _build_pareto_chart(state, artifacts_dir),
        _build_eff5_bar_chart(state, artifacts_dir),
        _build_rules_chart(state, artifacts_dir),
        _build_copy_and_redraw_chart(state, artifacts_dir),
    ]
    summary = _write_summary_md(state, artifacts_dir, charts)
    print(f'REPORT_DONE summary={summary} charts={len(charts)}', flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Compare BPE diffusion sampling strategies across cooled checkpoints')
    p.add_argument('command', choices=('preflight', 'run', 'report', 'all'))
    p.add_argument(
        '--checkpoints',
        nargs='+',
        choices=tuple(CHECKPOINT_BY_KEY.keys()),
        default=list(CHECKPOINT_BY_KEY.keys()),
    )
    p.add_argument('--arms', nargs='+', default=None, help='Optional subset of arm code IDs to run')
    p.add_argument('--first-batch', type=int, default=None)
    p.add_argument('--keep', type=int, default=None)
    p.add_argument('--batch-size-ettin', type=int, default=None, help='Override auto-detected Ettin batch size')
    p.add_argument('--batch-size-net84', type=int, default=None, help='Override auto-detected small BPE batch size')
    p.add_argument(
        '--auto-batch',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Probe CUDA VRAM with cuda_vram_autotune when batch size flags are omitted (default: True)',
    )
    p.add_argument(
        '--target-vram-frac',
        type=float,
        default=vram_tune.DEFAULT_TARGET_VRAM_FRAC,
        help='Peak VRAM ceiling fraction for CUDA --auto-batch (default: 0.85)',
    )
    p.add_argument(
        '--precision',
        choices=('auto', 'bf16', 'fp32'),
        default='auto',
        help='auto enables bfloat16 on supported CUDA or Apple MPS GPUs for Ettin and fp32 elsewhere',
    )
    p.add_argument('--use-amp-bf16-ettin', action='store_true', default=False, help='Alias for --precision bf16')
    p.add_argument('--device', default='auto')
    p.add_argument('--ettin-allglobal-ckpt', default=str(DEFAULT_ETTIN_ALLGLOBAL_CKPT))
    p.add_argument('--ettin-cd50-ckpt', default=str(DEFAULT_ETTIN_CD50_CKPT))
    p.add_argument('--net84-bpe-cls-ckpt', default=str(DEFAULT_NET84_BPE_CLS_CKPT))
    p.add_argument('--table-214k', default=str(DEFAULT_TABLE_214K))
    p.add_argument('--showdown-dir', default=str(sv.SHOWDOWN))
    p.add_argument('--heldout-keys-json', default=None, help='Optional JSON list of 50 held-out set-copy SHA-1 hashes')
    p.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR))
    p.add_argument('--artifacts-dir', default=str(DEFAULT_ARTIFACTS_DIR))
    p.add_argument('--smoke', action='store_true', default=False)
    p.add_argument('--fresh', action='store_true', default=False)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in ('preflight', 'all'):
        _run_preflight(args)
    if args.command in ('run', 'all'):
        _run_screen(args)
    if args.command in ('report', 'all'):
        _run_report(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
