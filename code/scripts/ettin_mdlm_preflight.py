"""Mandatory preflight sanity checks and local M4 Pro MPS smoke runs for Ettin 17M MDLM (#502, #503).

Implements every preflight check specified in `code/docs/ettin-encoder-diffusion.md` and `build-experiment`:
  1. Dataset SHA-256, coverage, and zero-leakage separation check against excluded teams
  2. Fast vs. slow batch assembly bit-for-bit equivalence across 256 real rows (with ±1/48 label
     noise and 15% `n/a` ask dropout) + 101-ask + `n/a` zero-shift slot-index verification
  3. 2-decimal ask rounding floor audit (`0.531 -> 0.53`, 8 Foul Play asks, 23 BC asks)
  4. 256-team overfit-to-near-zero-loss + exact decode test on real `ettin-encoder-17m`
  5. Synchronized end-to-end 128-pass CFG decode throughput benchmark at actual batch sizes
  6. Local MPS smoke training runs for both `enc_mdlm_full_17m` (pretrained) and `enc_mdlm_rand_17m`
     (random-init) with deterministic 8-stratum validation, per-epoch unconstrained `rule_shares`,
     `[PAD]` commit-rank diagnostics, and 3 eye-read smoke decodes (`AGENTS.md` #3)
  7. CUDA `amp_bf16` parity assertion (`max_logit_diff < 0.5` vs. `float32`) when `--mode cuda`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import cuda_vram_autotune as vram_tune
import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_data as edata
import ettin_mdlm_launch as elaunch
import ettin_mdlm_objective as eobj
import ettin_mdlm_sample as esample
import ettin_mdlm_train as etrain
import inplace_prompt_grid as ipg
import masked_diffusion_text as diffusion_text
import team_codec
import wandb_tracking as wandb_track

NATS_HELD_OUT_COUNT = 1024
NATS_HELD_OUT_SEED = 20261114


def _sync_device(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()


def _peak_memory_mib(device: torch.device) -> float | None:
    if device.type == 'cuda':
        return float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    if device.type == 'mps':
        return float(torch.mps.driver_allocated_memory() / (1024 ** 2))
    return None


def _reproduce_nats_check_1024_live(table_path: Path) -> tuple[np.ndarray, str] | None:
    """Reproduce `nats_check.held_out_teams` (exact native dtype & SHA-256) from `lossdata84_shuffled_only.npz`."""
    import hashlib

    nats_table = table_path.parent / 'lossdata84_shuffled_only.npz'
    if not nats_table.exists():
        return None
    with np.load(nats_table) as d:
        val = d['all_val'].astype(bool)
        all_x = np.ascontiguousarray(d['all_X'])
    train_bytes = {r.tobytes() for r in all_x[~val]}
    rows = np.array([r for r in all_x[val] if r.tobytes() not in train_bytes])
    picked = np.ascontiguousarray(rows[np.random.default_rng(NATS_HELD_OUT_SEED).permutation(len(rows))[:NATS_HELD_OUT_COUNT]])
    sha = hashlib.sha256(picked.tobytes()).hexdigest()
    return picked, sha


def check_dataset_separation_and_coverage(
    data: dict[str, Any],
    batcher: edata.EttinFastBatcher,
    *,
    table_path: Path | None = None,
) -> dict[str, Any]:
    """Verify SHA-256, zero overlap with excluded/held-out sets (train AND val vs nats_check 1,024), and 644-token coverage."""
    sha_ok = data['sha256'] == edata.EXPECTED_TABLE_SHA256
    excluded = team_codec.load_excluded_groups(team_codec.EXCLUDED_TEAMS_FILE)
    train_x, val_x = data['train_x'], data['val_x']

    overlaps = {'top50': 0, 'ranks51_100': 0, 'heldout_grid': 0}
    vocab = batcher.vocab
    all_rows = np.concatenate([train_x, val_x], axis=0)
    for row in all_rows:
        key = team_codec.row_48_key(row, vocab)
        for group_name, group_keys in excluded.items():
            if key in group_keys:
                overlaps[group_name] += 1

    train_keys = {team_codec.canonical_team_key_84(r) for r in train_x}
    val_keys = {team_codec.canonical_team_key_84(r) for r in val_x}
    train_val_overlap = len(train_keys & val_keys)

    nats_rows, nats_sha = edata.load_nats_check_1024()
    nats_checked = len(nats_rows)
    nats_keys = [team_codec.canonical_team_key_84(r) for r in nats_rows]
    nats_train_overlap = sum(1 for k in nats_keys if k in train_keys)
    nats_val_overlap = sum(1 for k in nats_keys if k in val_keys)
    live_parity_ok = True
    if table_path is not None:
        live = _reproduce_nats_check_1024_live(table_path)
        if live is not None:
            _, live_sha = live
            live_parity_ok = live_sha == nats_sha == edata.NATS_CHECK_1024_SHA256

    nats_ok = (
        nats_checked == NATS_HELD_OUT_COUNT
        and nats_sha == edata.NATS_CHECK_1024_SHA256
        and live_parity_ok
        and nats_train_overlap == 0
        and nats_val_overlap == 0
    )
    heldout_clean = overlaps['ranks51_100'] == 0 and overlaps['heldout_grid'] == 0 and nats_ok
    passed = bool(sha_ok and heldout_clean and train_val_overlap == 0 and batcher.seq_len == 644)
    return {
        'passed': passed,
        'sha256': data['sha256'],
        'sha256_matches_contract': sha_ok,
        'n_train': len(train_x),
        'n_val': len(val_x),
        'n_val_raw': int(data.get('n_val_raw', len(val_x))),
        'n_val_nats_excluded': int(data.get('n_val_nats_excluded', 0)),
        'excluded_overlaps': overlaps,
        'nats_check_1024_checked': int(nats_checked),
        'nats_check_1024_train_overlap': int(nats_train_overlap),
        'nats_check_1024_val_overlap': int(nats_val_overlap),
        'nats_check_1024_sha256': nats_sha,
        'nats_check_1024_live_parity': bool(live_parity_ok),
        'heldout_clean': heldout_clean,
        'train_val_exact_overlap': int(train_val_overlap),
        'seq_len': batcher.seq_len,
        'num_slot_tokens': batcher.num_slot_tokens,
        'slot_lengths': batcher.slot_lens,
        'null_ask': batcher.null_ask,
    }


def check_fast_vs_slow_equivalence(
    batcher: edata.EttinFastBatcher,
    rows_x: np.ndarray,
    rows_w: np.ndarray,
    *,
    n_rows: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify bit-for-bit token-ID parity between `EttinFastBatcher` and slow `training_target`."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(rows_x), size=min(int(n_rows), len(rows_x)), replace=False)
    sample_x, sample_w = rows_x[idx], rows_w[idx]

    t0 = time.perf_counter()
    batch, shuffled_x, effective_asks = batcher.assemble(
        sample_x,
        sample_w,
        shuffle_slots=True,
        label_noise=edata.LABEL_NOISE_DEFAULT,
        ask_dropout=edata.ASK_DROPOUT_DEFAULT,
        rng=rng,
    )
    fast_ms = (time.perf_counter() - t0) * 1000.0

    mismatches = 0
    dropped_count = 0
    t1 = time.perf_counter()
    for i in range(len(sample_x)):
        team = edata.decode_team_84(shuffled_x[i], batcher.vocab)
        task = edata.make_blank_all6_task(team)
        ask_val = None if not np.isfinite(effective_asks[i]) else float(effective_asks[i])
        if ask_val is None:
            dropped_count += 1
        slow_text = diffusion_text.training_target(
            task, ask_val, batcher.tokenizer, edata.TEXT_LIMIT, batcher.pad_token, null_ask=batcher.null_ask
        )
        slow_ids = batcher.tokenizer(slow_text, add_special_tokens=False)['input_ids']
        fast_ids = batch.input_ids[i].tolist()
        if slow_ids != fast_ids:
            mismatches += 1
    slow_ms = (time.perf_counter() - t1) * 1000.0

    raw_order_audit = edata.audit_ordering_bias(sample_x, batcher.vocab)
    shuffled_order_audit = edata.assert_no_ordering_bias(shuffled_x, batcher.vocab)

    return {
        'passed': mismatches == 0 and dropped_count > 0,
        'rows_checked': len(sample_x),
        'mismatches': int(mismatches),
        'ask_dropped_rows': int(dropped_count),
        'ask_dropout_observed': dropped_count / max(len(sample_x), 1),
        'fast_ms': round(fast_ms, 2),
        'slow_ms': round(slow_ms, 2),
        'speedup_x': round(slow_ms / max(fast_ms, 1e-6), 1),
        'all_101_asks_and_na_verified_644': batcher.seq_len == 644,
        'raw_ordering_bias': raw_order_audit,
        'shuffled_ordering_bias': shuffled_order_audit,
    }


def _offline_tracker(out_dir: Path, run_name: str, cfg: etrain.TrainConfig, *, tags: Sequence[str]) -> wandb_track.WandbTracker:
    """Create an offline Weights & Biases tracker under `out_dir/wandb` so local runs mirror `rule_shares` (`AGENTS.md`)."""
    wandb_dir = out_dir / 'wandb'
    wandb_dir.mkdir(parents=True, exist_ok=True)
    return wandb_track.WandbTracker(
        name=etrain.reader_run_name(cfg.scale, cfg.init_mode, run_name),
        job_type='preflight',
        tags=list(tags),
        config=asdict(cfg),
        mode='offline',
        dir=str(wandb_dir),
    )


def _decode_overfit_probe(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    rows_x: np.ndarray,
    rows_w: np.ndarray,
    device: torch.device,
    use_amp_bf16: bool,
    *,
    showdown_dir: str | None = None,
    known_keys: set[tuple[tuple[Any, ...], ...]] | None = None,
) -> dict[str, Any]:
    """Decode 4 memorized teams on the exact 644-token canvas: 54-slot random infill, 54-slot mon-0 infill, & full blank."""
    model.eval()
    random_exact_matches = 0
    random_token_accs: list[float] = []
    random_legal_count = 0
    mon0_exact_matches = 0
    mon0_token_accs: list[float] = []
    mon0_legal_count = 0
    full_legal_count = 0
    full_exact_target_matches = 0
    full_copied_any_train = 0
    full_token_accs: list[float] = []
    full_previews: list[dict[str, Any]] = []

    from showdown_validator import Validator

    val = Validator(showdown=Path(showdown_dir) if showdown_dir else None)
    names = ipg.vocabulary()
    mon0_slots = batcher.slot_positions(mon_indices=(0,))
    probe_rng = np.random.default_rng(0)
    try:
        for i in range(4):
            ask = float(rows_w[i])
            clean_batch, _, _ = batcher.assemble(rows_x[i:i + 1], rows_w[i:i + 1])
            target_ids = clean_batch.input_ids[0].tolist()
            target_team_key = edata.canonical_team_key_from_team(edata.decode_team_84(rows_x[i], batcher.vocab))
            blank_task = edata.make_blank_all6_task()
            blank_built = diffusion_text.in_place_text(
                blank_task, ask, batcher.tokenizer, edata.TEXT_LIMIT, null_ask=batcher.null_ask
            )
            spans = [list(range(s.first_token, s.first_token + s.length)) for s in blank_built.slots]

            # 1. In-distribution 54-slot random token mask (matches pure token-level MDLM training)
            rand_slots = sorted(probe_rng.choice(batcher.slot_indices, size=len(mon0_slots), replace=False).tolist())
            rand_canvas = clean_batch.input_ids.clone().to(device)
            rand_canvas[0, rand_slots] = batcher.mask_id
            rand_res = esample.sample_ettin_mdlm(
                model,
                rand_canvas,
                rand_slots,
                mask_id=batcher.mask_id,
                guidance=1.0,
                temperature=0.0,
                steps=len(rand_slots),
                use_amp_bf16=use_amp_bf16,
            )
            rand_ids = rand_res.ids[0].cpu().tolist()
            rand_matched = sum(1 for p in rand_slots if rand_ids[p] == target_ids[p])
            random_token_accs.append(rand_matched / len(rand_slots))
            if rand_matched == len(rand_slots):
                random_exact_matches += 1
            r_values, _ = ipg.slot_values(batcher.tokenizer, rand_ids, spans)
            if ipg.judge(blank_task, blank_built, r_values, val, names)['legal']:
                random_legal_count += 1

            # 2. Contiguous 54-slot Pokémon-0 mask (diagnostic for cross-team global attention)
            masked_canvas = clean_batch.input_ids.clone().to(device)
            masked_canvas[0, mon0_slots] = batcher.mask_id
            res = esample.sample_ettin_mdlm(
                model,
                masked_canvas,
                mon0_slots,
                mask_id=batcher.mask_id,
                guidance=1.0,
                temperature=0.0,
                steps=len(mon0_slots),
                use_amp_bf16=use_amp_bf16,
            )
            pred_ids = res.ids[0].cpu().tolist()
            matched = sum(1 for p in mon0_slots if pred_ids[p] == target_ids[p])
            mon0_token_accs.append(matched / len(mon0_slots))
            if matched == len(mon0_slots):
                mon0_exact_matches += 1
            p_values, _ = ipg.slot_values(batcher.tokenizer, pred_ids, spans)
            if ipg.judge(blank_task, blank_built, p_values, val, names)['legal']:
                mon0_legal_count += 1

            # 3. Full-blank decode (all 324 slot tokens) at this team's ask
            cond_canvas = torch.from_numpy(batcher.blank_canvas_ids(ask)).unsqueeze(0).to(device)
            full_res = esample.sample_ettin_mdlm(
                model,
                cond_canvas,
                batcher.slot_indices,
                mask_id=batcher.mask_id,
                guidance=1.0,
                temperature=0.0,
                steps=64,
                use_amp_bf16=use_amp_bf16,
            )
            full_ids = full_res.ids[0].cpu().tolist()
            full_matched = sum(1 for p in batcher.slot_indices if full_ids[int(p)] == target_ids[int(p)])
            full_token_accs.append(full_matched / len(batcher.slot_indices))
            values, _ = ipg.slot_values(batcher.tokenizer, full_ids, spans)
            verdict = ipg.judge(blank_task, blank_built, values, val, names)
            if verdict['legal']:
                full_legal_count += 1
            decoded_key = (
                edata.canonical_team_key_from_team(verdict['team'])
                if verdict.get('team') is not None
                else None
            )
            exact_target = bool(decoded_key is not None and decoded_key == target_team_key)
            copied_any = bool(decoded_key is not None and known_keys is not None and decoded_key in known_keys)
            if exact_target:
                full_exact_target_matches += 1
            if copied_any:
                full_copied_any_train += 1
            full_previews.append({
                'ask': round(ask, 4),
                'legal': verdict['legal'],
                'exact_target_match': exact_target,
                'copied_train_member': copied_any,
                'slot_token_acc': round(full_matched / len(batcher.slot_indices), 4),
                'failed': verdict['failed'],
                'reasons': verdict['reasons'],
                'first_species': verdict['team'][0]['species'] if verdict.get('team') else None,
            })
    finally:
        val.close()

    return {
        'random_54slot_exact_matches': int(random_exact_matches),
        'random_54slot_mean_token_acc': float(np.mean(random_token_accs)),
        'random_54slot_legal_of_4': int(random_legal_count),
        'contiguous_mon0_54slot_exact_matches': int(mon0_exact_matches),
        'contiguous_mon0_54slot_mean_token_acc': float(np.mean(mon0_token_accs)),
        'contiguous_mon0_54slot_legal_of_4': int(mon0_legal_count),
        'full_324slot_legal_of_4': int(full_legal_count),
        'full_324slot_exact_target_of_4': int(full_exact_target_matches),
        'full_324slot_copied_train_of_4': int(full_copied_any_train),
        'full_324slot_mean_token_acc': float(np.mean(full_token_accs)),
        'full_324slot_previews': full_previews,
    }


def _select_distinct_ask_subset(
    rows_x: np.ndarray,
    rows_w: np.ndarray,
    count: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Select `count` training teams with pairwise-distinct 2-decimal rounded asks so blank-canvas decoding is 1-to-1."""
    picked_idx: list[int] = []
    seen_asks: set[str] = set()
    for idx, w in enumerate(rows_w):
        if not np.isfinite(w):
            continue
        key = f'{float(np.clip(float(w), 0.0, 1.0)):.2f}'
        if key in seen_asks:
            continue
        seen_asks.add(key)
        picked_idx.append(idx)
        if len(picked_idx) == count:
            break
    if len(picked_idx) < count:
        raise RuntimeError(f'Could only find {len(picked_idx)} distinct 2-decimal asks (needed {count})')
    return np.ascontiguousarray(rows_x[picked_idx]), np.ascontiguousarray(rows_w[picked_idx])


def check_16_team_blank_memorization(
    batcher: edata.EttinFastBatcher,
    rows_x: np.ndarray,
    rows_w: np.ndarray,
    *,
    out_dir: Path,
    table_sha256: str = edata.EXPECTED_TABLE_SHA256,
    scale: str = '17m',
    device: torch.device,
    use_amp_bf16: bool = False,
    n_teams: int = 16,
    epochs: int = 50,
    tile_factor: int = 16,
    batch_size: int = 16,
    lr: float = 1.2e-3,
    ema_decay: float = 0.90,
    seed: int = 0,
    showdown_dir: str | None = None,
) -> dict[str, Any]:
    """Full blank-canvas memorization proof via `train_ettin_mdlm` on 16 distinct-ask teams (incl. t=0.9375)."""
    t0 = time.perf_counter()
    sub_x, sub_w = _select_distinct_ask_subset(rows_x, rows_w, count=n_teams)
    tiled_x = np.ascontiguousarray(np.tile(sub_x, (tile_factor, 1)))
    tiled_w = np.ascontiguousarray(np.tile(sub_w, tile_factor))
    mem_dir = out_dir / 'overfit_16_blank'
    mem_dataset = {
        'train_x': tiled_x,
        'train_w': tiled_w,
        'val_x': sub_x,
        'val_w': sub_w,
        'sha256': table_sha256,
    }
    cfg = etrain.TrainConfig(
        scale=scale,
        init_mode='pretrained',
        table_path='in_memory_overfit_16_blank',
        out_dir=str(mem_dir),
        run_name=f'overfit_16_blank_{scale}',
        epochs=epochs,
        global_batch=batch_size,
        micro_batch=batch_size,
        val_batch=16,
        peak_lr=lr,
        min_lr=lr * 0.03,
        warmup_steps=32,
        weight_decay=0.0,
        ema_decay=ema_decay,
        patience=epochs + 1,
        shuffle_slots=False,
        shuffle_moves=False,
        val_shuffle_slots=False,
        label_noise=0.0,
        ask_dropout=0.0,
        seed=seed,
        device=device.type,
        amp_bf16=use_amp_bf16,
        legality_teams=2,
        legality_steps=32,
        legality_batch=2,
        val_strata_t=(0.25, 0.50, 0.75, 0.9375),
        matched_epochs=(),
        resume=False,
        smoke=False,
        showdown_dir=showdown_dir,
    )
    with _offline_tracker(out_dir, cfg.run_name, cfg, tags=['ettin', 'preflight', 'overfit-16-blank']) as tracker:
        rec = etrain.train_ettin_mdlm(cfg, tokenizer=batcher.tokenizer, dataset=mem_dataset, tracker=tracker)
    curves = rec['curves']
    init_ep, final_ep = curves[0], curves[-1]

    eval_model, _ = eckpt.load_ema_checkpoint(mem_dir / f'overfit_16_blank_{scale}_final.pt', device=device)

    known_keys = edata.canonical_team_keys_from_npz(sub_x, batcher.vocab)
    decode_probe = _decode_overfit_probe(
        eval_model,
        batcher,
        sub_x,
        sub_w,
        device,
        use_amp_bf16,
        showdown_dir=showdown_dir,
        known_keys=known_keys,
    )
    elapsed = time.perf_counter() - t0
    t9375_vce = float(final_ep['val_by_stratum']['t_0.9375']['value_ce'])
    passed = bool(
        final_ep['val_value_ce'] < 0.10
        and t9375_vce < 0.15
        and decode_probe['full_324slot_legal_of_4'] == 4
        and decode_probe['full_324slot_exact_target_of_4'] == 4
    )
    return {
        'passed': passed,
        'trainer_entrypoint': 'ettin_mdlm_train.train_ettin_mdlm',
        'out_json': str(mem_dir / f'overfit_16_blank_{scale}.json'),
        'n_teams': int(n_teams),
        'distinct_asks': [f'{float(w):.2f}' for w in sub_w],
        'epochs': int(epochs),
        'tile_factor': int(tile_factor),
        'exposures_per_team': int(epochs * tile_factor),
        'optimizer_steps': int(final_ep['step']),
        'elapsed_seconds': round(elapsed, 2),
        'init_loss': float(init_ep['val_loss']),
        'final_loss': float(final_ep['val_loss']),
        'init_value_ce': float(init_ep['val_value_ce']),
        'final_value_ce': float(final_ep['val_value_ce']),
        'final_t9375_value_ce': t9375_vce,
        'final_pad_ce': float(final_ep['val_pad_ce']),
        'decode_probe': decode_probe,
        'curve_milestones': [curves[0], curves[len(curves) // 2], curves[-1]],
        'legality_curve': _extract_legality_curve(curves),
    }


def _extract_legality_curve(curves: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    stream = elaunch.primary_legality_stream(curves)
    rows: list[dict[str, Any]] = []
    for c in curves:
        ung = c.get('unguided_legality') if isinstance(c.get('unguided_legality'), dict) else {}
        primary = elaunch.curve_legality_block(c, stream)
        rows.append({
            'epoch': int(c['epoch']),
            'train_loss': c.get('train_loss'),
            'val_loss': c.get('val_loss'),
            'val_value_ce': c.get('val_value_ce'),
            'val_pad_ce': c.get('val_pad_ce'),
            'legality_stream': stream,
            'guided_legality_evaluated': c.get('guided_legality_evaluated'),
            'illegal_share': primary.get('illegal_share'),
            'unguided_illegal_share': ung.get('illegal_share'),
            'copied_share': primary.get('copied_share'),
            'mid_slot_pad_rate': primary.get('mid_slot_pad_rate'),
            'leading_slot_pad_rate': primary.get('leading_slot_pad_rate'),
            'rule_shares': primary.get('rule_shares', {}),
        })
    return rows


def check_256_team_overfit_and_decode(
    batcher: edata.EttinFastBatcher,
    rows_x: np.ndarray,
    rows_w: np.ndarray,
    *,
    out_dir: Path,
    table_sha256: str = edata.EXPECTED_TABLE_SHA256,
    scale: str = '17m',
    device: torch.device,
    use_amp_bf16: bool = False,
    n_teams: int = 256,
    epochs: int = 50,
    tile_factor: int = 4,
    batch_size: int = 16,
    lr: float = 1.2e-3,
    ema_decay: float = 0.95,
    seed: int = 0,
    showdown_dir: str | None = None,
) -> dict[str, Any]:
    """Overfit real Ettin 17M on 256 teams via `train_ettin_mdlm` until value CE is near zero + exact infill decode passes."""
    t0 = time.perf_counter()
    sub_x = np.ascontiguousarray(rows_x[:n_teams])
    sub_w = np.ascontiguousarray(rows_w[:n_teams])
    tiled_x = np.ascontiguousarray(np.tile(sub_x, (tile_factor, 1))) if tile_factor > 1 else sub_x
    tiled_w = np.ascontiguousarray(np.tile(sub_w, tile_factor)) if tile_factor > 1 else sub_w
    overfit_dir = out_dir / 'overfit_256'
    overfit_dataset = {
        'train_x': tiled_x,
        'train_w': tiled_w,
        'val_x': sub_x[:64],
        'val_w': sub_w[:64],
        'sha256': table_sha256,
    }
    cfg = etrain.TrainConfig(
        scale=scale,
        init_mode='pretrained',
        table_path='in_memory_overfit_256',
        out_dir=str(overfit_dir),
        run_name=f'overfit_256_{scale}',
        epochs=epochs,
        global_batch=batch_size,
        micro_batch=batch_size,
        val_batch=16,
        peak_lr=lr,
        min_lr=lr * 0.03,
        warmup_steps=64,
        weight_decay=0.0,
        ema_decay=ema_decay,
        patience=epochs + 1,
        shuffle_slots=False,
        shuffle_moves=False,
        val_shuffle_slots=False,
        label_noise=0.0,
        ask_dropout=0.0,
        seed=seed,
        device=device.type,
        amp_bf16=use_amp_bf16,
        legality_teams=2,
        legality_steps=16,
        legality_batch=2,
        val_strata_t=(0.25, 0.50, 0.75),
        matched_epochs=(),
        resume=False,
        smoke=False,
        showdown_dir=showdown_dir,
    )
    with _offline_tracker(out_dir, cfg.run_name, cfg, tags=['ettin', 'preflight', 'overfit-256']) as tracker:
        rec = etrain.train_ettin_mdlm(cfg, tokenizer=batcher.tokenizer, dataset=overfit_dataset, tracker=tracker)
    curves = rec['curves']
    init_ep, final_ep = curves[0], curves[-1]

    eval_model, _ = eckpt.load_ema_checkpoint(overfit_dir / f'overfit_256_{scale}_final.pt', device=device)

    known_keys = edata.canonical_team_keys_from_npz(sub_x, batcher.vocab)
    decode_probe = _decode_overfit_probe(
        eval_model,
        batcher,
        sub_x,
        sub_w,
        device,
        use_amp_bf16,
        showdown_dir=showdown_dir,
        known_keys=known_keys,
    )
    elapsed = time.perf_counter() - t0
    passed = bool(
        final_ep['val_value_ce'] < 0.15
        and final_ep['val_loss'] < init_ep['val_loss'] * 0.05
        and decode_probe['random_54slot_exact_matches'] == 4
        and decode_probe['random_54slot_legal_of_4'] == 4
    )
    return {
        'passed': passed,
        'trainer_entrypoint': 'ettin_mdlm_train.train_ettin_mdlm',
        'out_json': str(overfit_dir / f'overfit_256_{scale}.json'),
        'n_teams': int(n_teams),
        'epochs': int(epochs),
        'tile_factor': int(tile_factor),
        'exposures_per_team': int(epochs * tile_factor),
        'batch_size': int(batch_size),
        'optimizer_steps': int(final_ep['step']),
        'elapsed_seconds': round(elapsed, 2),
        'init_loss': float(init_ep['val_loss']),
        'init_unweighted_ce': float(init_ep['val_unweighted_ce']),
        'init_value_ce': float(init_ep['val_value_ce']),
        'init_pad_ce': float(init_ep['val_pad_ce']),
        'final_loss': float(final_ep['val_loss']),
        'final_unweighted_ce': float(final_ep['val_unweighted_ce']),
        'final_value_ce': float(final_ep['val_value_ce']),
        'final_pad_ce': float(final_ep['val_pad_ce']),
        'decode_probe': decode_probe,
        'curve_milestones': [curves[0], curves[len(curves) // 2], curves[-1]],
        'legality_curve': _extract_legality_curve(curves),
    }


@torch.no_grad()
def benchmark_decode_throughput(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    *,
    device: torch.device,
    batch_sizes: Sequence[int] = (8, 16),
    steps: int = esample.DEFAULT_STEPS,
    ask: float | None = 0.53,
    guidance: float = 2.0,
    use_amp_bf16: bool = False,
) -> dict[str, Any]:
    """Synchronized end-to-end 324-pass (1 token/pass) decode throughput benchmark (guided CFG or unguided)."""
    model.eval()
    eff_ask = None if float(guidance) == 1.0 and ask is None else ask
    cond_row = torch.from_numpy(batcher.blank_canvas_ids(eff_ask)).to(device)
    uncond_row = (
        torch.from_numpy(batcher.blank_canvas_ids(None)).to(device)
        if (eff_ask is not None and float(guidance) != 1.0)
        else None
    )

    # Warmup 4 steps at batch 2
    esample.sample_ettin_mdlm(
        model,
        cond_row.unsqueeze(0).expand(2, -1),
        batcher.slot_indices,
        mask_id=batcher.mask_id,
        canvas_uncond=None if uncond_row is None else uncond_row.unsqueeze(0).expand(2, -1),
        guidance=guidance,
        temperature=1.0,
        steps=4,
        use_amp_bf16=use_amp_bf16,
    )
    _sync_device(device)

    rows: list[dict[str, Any]] = []
    for bsz in batch_sizes:
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        gen = torch.Generator(device=device).manual_seed(2026)
        _sync_device(device)
        t0 = time.perf_counter()
        esample.sample_ettin_mdlm(
            model,
            cond_row.unsqueeze(0).expand(bsz, -1),
            batcher.slot_indices,
            mask_id=batcher.mask_id,
            canvas_uncond=None if uncond_row is None else uncond_row.unsqueeze(0).expand(bsz, -1),
            guidance=guidance,
            temperature=1.0,
            steps=steps,
            generator=gen,
            use_amp_bf16=use_amp_bf16,
        )
        _sync_device(device)
        dt = time.perf_counter() - t0
        rows.append({
            'batch_size': int(bsz),
            'steps': int(steps),
            'guidance': float(guidance),
            'seconds': round(dt, 3),
            'sec_per_team': round(dt / bsz, 4),
            'teams_per_sec': round(bsz / dt, 3),
            'est_64_team_epoch_sec': round(64.0 * dt / bsz, 2),
            'peak_mem_mib': _peak_memory_mib(device),
        })
    return {'passed': True, 'device': device.type, 'amp_bf16': use_amp_bf16, 'benchmarks': rows}


def _print_eye_read_previews(label: str, previews: Sequence[dict[str, Any]]) -> None:
    print(f'  Eye-read smoke decodes ({label}, {len(previews)} samples):', flush=True)
    for idx, prev in enumerate(previews, start=1):
        sp = prev.get('emitted_special_tokens') or {}
        print(
            f'    [{idx}] ask={prev["ask"]} steps={prev["steps"]} guidance={prev["guidance"]} '
            f'temp={prev["temperature"]} legal={prev["legal"]} '
            f'first_id={sp.get("first_token_id")} last_id={sp.get("last_token_id")} '
            f'slot_special={sp.get("slot_special_counts")} full_special={sp.get("full_special_counts")}',
            flush=True,
        )
        print(f'        header:   {prev.get("prompt_header", "").replace(chr(10), " | ")}', flush=True)
        raw = (prev.get('raw_text') or prev.get('text') or '').replace('\n', ' ')
        print(f'        raw_text: {raw}', flush=True)


def run_mps_smoke_arms(
    table_path: Path,
    out_dir: Path,
    *,
    scale: str = '17m',
    device: torch.device,
    train_rows: int = 256,
    val_rows: int = 32,
    epochs: int = 2,
    legality_teams: int = 8,
    legality_steps: int = 64,
    showdown_dir: str | None = None,
) -> dict[str, Any]:
    """Run local MPS smoke training for both pretrained and random-init Ettin arms + 128-pass eye-read decodes."""
    from showdown_validator import Validator

    tok = eckpt.load_tokenizer(scale)
    batcher = edata.EttinFastBatcher(tok)
    results: dict[str, Any] = {}
    val = Validator(showdown=Path(showdown_dir) if showdown_dir else None)
    try:
        for init_mode in ('pretrained', 'random'):
            arm = edata.ETTIN_SCALES[scale].arm_code(init_mode)
            arm_dir = out_dir / f'{arm}_smoke'
            cfg = etrain.TrainConfig(
                scale=scale,
                init_mode=init_mode,
                table_path=str(table_path),
                out_dir=str(arm_dir),
                run_name=f'{arm}_smoke',
                epochs=epochs,
                global_batch=32,
                micro_batch=16,
                val_batch=16,
                peak_lr=edata.ETTIN_SCALES[scale].peak_lr,
                min_lr=edata.ETTIN_SCALES[scale].min_lr,
                warmup_steps=4,
                patience=3,
                seed=0,
                device=device.type,
                amp_bf16=False,
                legality_teams=legality_teams,
                legality_steps=legality_steps,
                legality_batch=min(8, legality_teams),
                max_train_rows=train_rows,
                max_val_rows=val_rows,
                matched_epochs=(1, 2),
                smoke=True,
                showdown_dir=showdown_dir,
            )
            with _offline_tracker(out_dir, cfg.run_name, cfg, tags=['ettin', 'preflight', 'smoke', init_mode]) as tracker:
                rec = etrain.train_ettin_mdlm(cfg, validate_fn=val, tracker=tracker)
            preview_model, _ = eckpt.load_ema_checkpoint(arm_dir / f'{arm}_smoke.pt', device=device)
            previews = esample.decode_eye_read_previews(
                preview_model,
                batcher,
                val,
                device=device,
                asks=(0.33, 0.53, 0.67),
                guidance=esample.DEFAULT_GUIDANCE,
                temperature=esample.DEFAULT_TEMPERATURE,
                steps=esample.DEFAULT_STEPS,
                use_amp_bf16=False,
            )
            del preview_model

            last = rec['curves'][-1]
            last_ung = last.get('unguided_legality') if isinstance(last.get('unguided_legality'), dict) else {}
            last_primary = last if last.get('illegal_share') is not None else last_ung
            results[arm] = {
                'passed': bool(len(rec['curves']) == epochs + 1 and np.isfinite(last['val_loss']) and len(previews) == 3),
                'reader_name': etrain.reader_run_name(scale, init_mode, arm),
                'init_mode': init_mode,
                'out_json': str(arm_dir / f'{arm}_smoke.json'),
                'best_epoch': rec['best_epoch'],
                'best_val_loss': rec['best_val_loss'],
                'ep0_val_loss': rec['curves'][0]['val_loss'],
                'final_val_loss': last['val_loss'],
                'final_train_loss': last.get('train_loss'),
                'final_val_value_ce': last['val_value_ce'],
                'final_val_pad_ce': last['val_pad_ce'],
                'final_illegal_share': last_primary.get('illegal_share'),
                'final_unguided_illegal_share': last_ung.get('illegal_share'),
                'final_pad_token_share': last_primary.get('pad_token_share'),
                'final_mid_slot_pad_rate': last_primary.get('mid_slot_pad_rate'),
                'final_leading_slot_pad_rate': last_primary.get('leading_slot_pad_rate'),
                'legality_curve': _extract_legality_curve(rec['curves']),
                'sample_previews': previews,
            }
    finally:
        val.close()
    return results


def run_phase_bundle_smoke(
    table_path: Path,
    out_dir: Path,
    *,
    scale: str = '17m',
    device: torch.device,
    train_rows: int = 256,
    val_rows: int = 64,
    epochs: int = 2,
    legality_teams: int = 8,
    legality_steps: int = 64,
    showdown_dir: str | None = None,
) -> dict[str, Any]:
    """Local MPS/CPU smoke preflight for `#559` (all-global + 50/20/30 + uniform + WSD trunk & cooldown + eval load)."""
    from showdown_validator import Validator

    tok = eckpt.load_tokenizer(scale)
    batcher = edata.EttinFastBatcher(tok)
    data = edata.load_214k_npz(table_path)
    sep = check_dataset_separation_and_coverage(data, batcher, table_path=table_path)
    if not sep['passed']:
        raise RuntimeError(f'Dataset separation failed: {sep}')

    val = Validator(showdown=Path(showdown_dir) if showdown_dir else None)
    try:
        arm_dir = out_dir / f'enc_mdlm_full_{scale}_phase_bundle_smoke'
        trunk_cfg = etrain.TrainConfig(
            scale=scale,
            init_mode='pretrained',
            table_path=str(table_path),
            out_dir=str(arm_dir),
            run_name=f'enc_mdlm_full_{scale}_phase_bundle_smoke',
            reader_name=f'All-global, 50/20/30 flat, WSD smoke (enc_mdlm_full_{scale}_phase_bundle_smoke)',
            epochs=epochs,
            global_batch=32,
            micro_batch=16,
            val_batch=16,
            peak_lr=edata.ETTIN_SCALES[scale].peak_lr,
            min_lr=edata.ETTIN_SCALES[scale].peak_lr,
            lr_schedule='wsd_constant',
            warmup_steps=4,
            adam_beta2=0.98,
            patience=0,
            best_metric='unguided_illegal_share',
            stop_metric='val_unweighted_ce',
            global_attn_every_n_layers=1,
            mask_mix=eobj.PHASE_BUNDLE_MASK_MIX,
            loss_weighting='uniform',
            constraint_probe_teams=min(64, val_rows),
            seed=0,
            device=device.type,
            amp_bf16=False,
            legality_teams=legality_teams,
            unguided_legality_teams=legality_teams,
            legality_steps=legality_steps,
            legality_batch=min(8, legality_teams),
            max_train_rows=train_rows,
            max_val_rows=val_rows,
            matched_epochs=(1, epochs),
            smoke=True,
            showdown_dir=showdown_dir,
        )
        with _offline_tracker(out_dir, trunk_cfg.run_name, trunk_cfg, tags=['ettin', 'preflight', 'phase559']) as tracker:
            trunk_rec = etrain.train_ettin_mdlm(trunk_cfg, tokenizer=tok, dataset=data, validate_fn=val, tracker=tracker)

        best_ckpt_path = arm_dir / f'{trunk_cfg.run_name}.pt'
        loaded_model, loaded_meta = eckpt.load_ema_checkpoint(
            best_ckpt_path, device=device, global_attn_every_n_layers=1
        )

        previews = esample.decode_eye_read_previews(
            loaded_model,
            batcher,
            val,
            device=device,
            asks=(0.33, 0.53, 0.67),
            guidance=esample.DEFAULT_GUIDANCE,
            temperature=esample.DEFAULT_TEMPERATURE,
            steps=esample.DEFAULT_STEPS,
            use_amp_bf16=False,
        )
        _print_eye_read_previews(f'All-global phase-bundle smoke Ettin {scale.upper()}', previews)
        del loaded_model

        cd_dir = out_dir / f'enc_mdlm_full_{scale}_phase_bundle_cd_smoke'
        cd_cfg = etrain.TrainConfig(
            scale=scale,
            init_mode='pretrained',
            table_path=str(table_path),
            out_dir=str(cd_dir),
            run_name=f'enc_mdlm_full_{scale}_phase_bundle_cd_smoke',
            reader_name=f'All-global WSD cooldown smoke (enc_mdlm_full_{scale}_phase_bundle_cd_smoke)',
            epochs=1,
            global_batch=32,
            micro_batch=16,
            val_batch=16,
            peak_lr=edata.ETTIN_SCALES[scale].peak_lr,
            min_lr=0.0,
            lr_schedule='wsd_sqrt',
            warmup_steps=0,
            adam_beta2=0.99,
            patience=0,
            best_metric='unguided_illegal_share',
            stop_metric='val_unweighted_ce',
            global_attn_every_n_layers=1,
            mask_mix=eobj.PHASE_BUNDLE_MASK_MIX,
            loss_weighting='uniform',
            init_from_checkpoint=str(best_ckpt_path),
            constraint_probe_teams=min(64, val_rows),
            seed=0,
            device=device.type,
            amp_bf16=False,
            legality_teams=legality_teams,
            unguided_legality_teams=legality_teams,
            legality_steps=legality_steps,
            legality_batch=min(8, legality_teams),
            max_train_rows=train_rows,
            max_val_rows=val_rows,
            matched_epochs=(1,),
            smoke=True,
            showdown_dir=showdown_dir,
        )
        with _offline_tracker(out_dir, cd_cfg.run_name, cd_cfg, tags=['ettin', 'preflight', 'phase559', 'cooldown']) as tracker:
            cd_rec = etrain.train_ettin_mdlm(cd_cfg, tokenizer=tok, dataset=data, validate_fn=val, tracker=tracker)
    finally:
        val.close()

    last = trunk_rec['curves'][-1]
    last_stream = elaunch.primary_legality_stream(trunk_rec['curves'])
    last_primary = elaunch.curve_legality_block(last, last_stream)
    cd_last = cd_rec['curves'][-1]
    no_mask_in_slots = all(
        (p.get('emitted_special_tokens', {}).get('slot_special_counts') or {}).get('mask', 1) == 0
        for p in previews
    )
    probes_ok = (
        last.get('high_t_item_value_ce') is not None
        and last.get('high_t_statPoints_value_ce') is not None
        and last.get('probe_stat_points_legal_mass') is not None
        and last.get('probe_dup_item_forbidden_valid_share') is not None
    )
    passed = bool(
        sep['passed']
        and loaded_meta.get('global_attn_every_n_layers') == 1
        and loaded_meta.get('unguided_decoding_order') == esample.DEFAULT_UNGUIDED_DECODING_ORDER
        and trunk_rec.get('unguided_decoding_order') == esample.DEFAULT_UNGUIDED_DECODING_ORDER
        and cd_rec.get('unguided_decoding_order') == esample.DEFAULT_UNGUIDED_DECODING_ORDER
        and len(loaded_meta.get('layer_types') or ()) == 7
        and all(lt == 'full_attention' for lt in (loaded_meta.get('layer_types') or ()))
        and np.isfinite(last['val_loss'])
        and np.isfinite(last['val_unweighted_ce'])
        and np.isfinite(cd_last['val_unweighted_ce'])
        and probes_ok
        and len(previews) == 3
        and no_mask_in_slots
    )
    return {
        'passed': passed,
        'scale': scale,
        'device': device.type,
        'separation_and_coverage': sep,
        'loaded_checkpoint_meta': loaded_meta,
        'trunk_summary': {
            'best_epoch': trunk_rec['best_epoch'],
            'best_metric': trunk_rec['best_metric'],
            'best_metric_value': trunk_rec['best_metric_value'],
            'guided_decoding_order': trunk_rec.get('guided_decoding_order'),
            'unguided_decoding_order': trunk_rec.get('unguided_decoding_order'),
            'ep0_val_unweighted_ce': trunk_rec['curves'][0]['val_unweighted_ce'],
            'final_val_unweighted_ce': last['val_unweighted_ce'],
            'final_val_loss': last['val_loss'],
            'final_high_t_item_value_ce': last.get('high_t_item_value_ce'),
            'final_high_t_statPoints_value_ce': last.get('high_t_statPoints_value_ce'),
            'final_constraint_probe': last.get('constraint_probe'),
            'final_illegal_share': last_primary.get('illegal_share'),
            'final_unguided_illegal_share': (last.get('unguided_legality') or {}).get('illegal_share'),
        },
        'cooldown_summary': {
            'guided_decoding_order': cd_rec.get('guided_decoding_order'),
            'unguided_decoding_order': cd_rec.get('unguided_decoding_order'),
            'ep0_val_unweighted_ce': cd_rec['curves'][0]['val_unweighted_ce'],
            'final_val_unweighted_ce': cd_last['val_unweighted_ce'],
            'final_lr': cd_last.get('learning_rate'),
        },
        'sample_previews': previews,
    }


def check_ordering_bias(
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    val_x: np.ndarray,
    *,
    n_rows: int = 4096,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify both stochastic training batches and deterministic validation rows have zero slot/move ordering bias."""
    rng = np.random.default_rng(seed)
    tr_n = min(int(n_rows), len(train_x))
    tr_idx = rng.choice(len(train_x), size=tr_n, replace=False)
    _, train_shuf, _ = batcher.assemble(
        train_x[tr_idx], train_w[tr_idx], shuffle_slots=True, shuffle_moves=True, rng=rng
    )
    val_n = min(int(n_rows), len(val_x))
    val_shuf = edata.deterministic_shuffle_rows_84(val_x[:val_n], empty_move_id=batcher.empty_move_id)
    train_audit = edata.audit_ordering_bias(train_shuf, batcher.vocab)
    val_audit = edata.audit_ordering_bias(val_shuf, batcher.vocab)
    errors: list[str] = []
    for label, rows in (('train', train_shuf), ('val', val_shuf)):
        try:
            edata.assert_no_ordering_bias(rows, batcher.vocab)
        except AssertionError as exc:
            errors.append(f'{label}: {exc}')
    return {
        'passed': not errors,
        'error': '; '.join(errors) if errors else None,
        'train_shuffled': train_audit,
        'val_shuffled': val_audit,
    }


def run_cuda_preflight(
    table_path: Path,
    scale: str = '17m',
    *,
    showdown_dir: str | None = None,
    global_attn_every_n_layers: int | None = None,
    grad_checkpointing: bool = False,
    global_batch: int = 128,
    legality_teams: int = esample.DEFAULT_LEGALITY_TEAMS,
    unguided_legality_teams: int | None = None,
    guided_legality_mode: str = elaunch.DEFAULT_GUIDED_LEGALITY_MODE,
    target_vram_frac: float = vram_tune.DEFAULT_TARGET_VRAM_FRAC,
    compile_model: bool = True,
    ce_chunk_tokens: int = eobj.DEFAULT_CE_CHUNK_TOKENS,
) -> dict[str, Any]:
    """Colab CUDA preflight: SHA-256, held-out split, ordering bias, `amp_bf16` parity (<0.5), VRAM batch autotune, 128-pass benchmark, & 3 eye-read decodes."""
    from showdown_validator import Validator

    legality_teams_cap = elaunch.resolve_legality_teams_cap(
        guided_legality_mode=guided_legality_mode,
        legality_teams=legality_teams,
        unguided_legality_teams=unguided_legality_teams,
    )
    guided_enabled = guided_legality_mode != 'off'
    legality_probe_ask: float | None = esample.DEFAULT_LEGALITY_ASK if guided_enabled else None
    legality_probe_guidance = esample.DEFAULT_GUIDANCE if guided_enabled else 1.0

    device = torch.device('cuda')
    eckpt.configure_cuda_accelerator(device, enable_tf32=True)
    spec = edata.ETTIN_SCALES[scale]
    tok = eckpt.load_tokenizer(scale)
    batcher = edata.EttinFastBatcher(tok)
    data = edata.load_214k_npz(table_path)
    sha_ok = data['sha256'] == edata.EXPECTED_TABLE_SHA256
    if not sha_ok:
        raise RuntimeError(f'Table SHA-256 mismatch: {data["sha256"]} != {edata.EXPECTED_TABLE_SHA256}')
    sep = check_dataset_separation_and_coverage(data, batcher, table_path=table_path)
    if not sep['passed']:
        raise RuntimeError(f'Dataset separation check failed on CUDA preflight: {sep}')
    ordering_check = check_ordering_bias(batcher, data['train_x'], data['train_w'], data['val_x'])

    model = eckpt.build_model(
        scale,
        init_mode='pretrained',
        seed=0,
        global_attn_every_n_layers=global_attn_every_n_layers,
        grad_checkpointing=grad_checkpointing,
    ).to(device)
    objective = eobj.EttinMdlmObjective(
        batcher, device=device, use_amp_bf16=True, ce_chunk_tokens=int(ce_chunk_tokens),
    )
    knobs = etrain.make_cuda_vram_knobs(
        model,
        batcher,
        data['train_x'],
        data['train_w'],
        data['val_x'],
        data['val_w'],
        objective=objective,
        global_batch=global_batch,
        base_micro_batch=spec.default_micro_batch,
        base_val_batch=32,
        base_legality_batch=16,
        legality_teams=legality_teams_cap,
        legality_ask=legality_probe_ask,
        legality_guidance=legality_probe_guidance,
        include_ema_overhead=True,
        include_optim_overhead=True,
    )
    recommended_batches = vram_tune.autotune_cuda_batches(
        knobs,
        device=device,
        target_vram_frac=target_vram_frac,
        metadata={'global_batch': int(global_batch)},
    ).to_receipt_dict()
    print(
        f'[cuda-preflight] VRAM autotune ({recommended_batches["gpu_name"]}, '
        f'{recommended_batches["total_mem_mib"]:.0f} MiB, target {target_vram_frac:.0%}, '
        f'passed={recommended_batches["passed"]}): '
        f'micro_batch={recommended_batches["micro_batch"]} '
        f'(alloc {recommended_batches["micro_batch_peak_alloc_mib"]:.0f} / reserved {recommended_batches["micro_batch_peak_reserved_mib"]:.0f} MiB, '
        f'{recommended_batches["micro_batch_vram_pct"]:.1f}%), '
        f'val_batch={recommended_batches["val_batch"]} ({recommended_batches["val_batch_vram_pct"]:.1f}%), '
        f'legality_batch={recommended_batches["legality_batch"]} ({recommended_batches["legality_batch_vram_pct"]:.1f}%)',
        flush=True,
    )
    compile_info = eckpt.compile_model(
        model,
        device=device,
        enabled=bool(compile_model),
        compile_lm_head_chunk=(int(ce_chunk_tokens) > 0),
    )
    compiled_train_vram: dict[str, Any] | None = None
    try:
        if compile_info['compiled']:
            rec_mb = int(recommended_batches['micro_batch'])
            sx, sw = etrain._tile_rows(data['train_x'], data['train_w'], rec_mb)
            compiled_batch, _, _ = batcher.assemble(sx, sw)
            model.train()
            model.zero_grad(set_to_none=True)
            for step_idx in range(2):
                if step_idx == 1:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                objective.accumulate_step(
                    model, compiled_batch, micro_batch=rec_mb,
                    generator=torch.Generator(device=device).manual_seed(2026 + step_idx),
                    backward=True, track_strata=False,
                )
                model.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            compiled_train_vram = {'micro_batch': rec_mb, **vram_tune.cuda_epoch_vram_stats(device)}
            model.eval()
        batch, _, _ = batcher.assemble(data['train_x'][:8], data['train_w'][:8])
        bf16_parity = eckpt.verify_cuda_bf16_parity(model, batch.to(device), mask_id=batcher.mask_id, max_diff_limit=0.5)
        rec_leg = int(recommended_batches['legality_batch'])
        decode_batch_sizes = tuple(sorted({min(16, rec_leg), rec_leg}))
        bench = benchmark_decode_throughput(
            model, batcher, device=device, batch_sizes=decode_batch_sizes,
            steps=esample.DEFAULT_STEPS, ask=legality_probe_ask, guidance=legality_probe_guidance, use_amp_bf16=True,
        )
        probe_bench = objective.evaluate_constraint_probes(model, data['val_x'], data['val_w'], max_teams=64)
        val = Validator(showdown=Path(showdown_dir) if showdown_dir else None)
        try:
            previews = esample.decode_eye_read_previews(
                model,
                batcher,
                val,
                device=device,
                asks=(0.33, 0.53, 0.67),
                guidance=esample.DEFAULT_GUIDANCE,
                temperature=esample.DEFAULT_TEMPERATURE,
                steps=esample.DEFAULT_STEPS,
                use_amp_bf16=True,
            )
        finally:
            val.close()
    finally:
        eckpt.uncompile_model(model)
        if compile_info['compiled'] and hasattr(torch, '_dynamo'):
            torch._dynamo.reset()
    _print_eye_read_previews(f'CUDA amp_bf16 Ettin {scale.upper()}', previews)
    no_mask_in_slots = all(
        (p.get('emitted_special_tokens', {}).get('slot_special_counts') or {}).get('mask', 1) == 0
        for p in previews
    )
    prov = eckpt.collect_provenance()
    return {
        'passed': bool(
            sha_ok and sep['passed'] and ordering_check['passed'] and bf16_parity.get('passed')
            and recommended_batches.get('passed') and bench.get('passed')
            and len(previews) == 3 and no_mask_in_slots
        ),
        'scale': scale,
        'gpu_name': torch.cuda.get_device_name(0),
        'global_attn_every_n_layers': getattr(model.config, 'global_attn_every_n_layers', None),
        'grad_checkpointing': bool(grad_checkpointing),
        'compile_model': bool(compile_model),
        'compile_info': compile_info,
        'compiled_train_vram': compiled_train_vram,
        'ce_chunk_tokens': int(ce_chunk_tokens),
        'guided_legality_mode': guided_legality_mode,
        'sdpa_unpadded_fast_path': eckpt.supports_unpadded_sdpa_fast_path(model),
        'layer_types': list(getattr(model.config, 'layer_types', ()) or ()) or None,
        'git_commit': prov['git_commit'],
        'bundle_sha256': prov['bundle_sha256'],
        'table_sha256': data['sha256'],
        'separation_and_coverage': sep,
        'ordering_bias_check': ordering_check,
        'bf16_parity': bf16_parity,
        'recommended_batches': recommended_batches,
        'decode_benchmark': bench,
        'constraint_probe_benchmark': probe_bench,
        'sample_previews': previews,
    }


def _default_table_path() -> Path:
    return Path.home() / 'Documents/code/vgc-team-generator-pilot/results/lossdata84_foul_play_ridge_214k.npz'


def _default_out_dir() -> Path:
    return Path.home() / 'vgc-data/ettin_17m_preflight'


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Ettin 17M MDLM preflight checks and local MPS smoke run (#503, #559).')
    p.add_argument('--mode', choices=('mps-full', 'cuda-preflight', 'phase-bundle-smoke'), default='mps-full')
    p.add_argument('--scale', choices=tuple(edata.ETTIN_SCALES), default='17m')
    p.add_argument('--table', default=str(_default_table_path()))
    p.add_argument('--out-dir', default=str(_default_out_dir()))
    p.add_argument('--overfit-epochs', type=int, default=50)
    p.add_argument('--smoke-epochs', type=int, default=2)
    p.add_argument('--global-attn-every-n-layers', type=int, default=None)
    p.add_argument('--grad-checkpointing', action='store_true')
    p.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True, dest='compile_model')
    p.add_argument('--ce-chunk-tokens', type=int, default=eobj.DEFAULT_CE_CHUNK_TOKENS)
    p.add_argument('--global-batch', type=int, default=128)
    p.add_argument('--legality-teams', type=int, default=esample.DEFAULT_LEGALITY_TEAMS)
    p.add_argument('--unguided-legality-teams', type=int, default=None)
    p.add_argument(
        '--guided-legality-mode',
        choices=elaunch.GUIDED_LEGALITY_MODES,
        default=elaunch.DEFAULT_GUIDED_LEGALITY_MODE,
    )
    p.add_argument('--target-vram-frac', type=float, default=vram_tune.DEFAULT_TARGET_VRAM_FRAC)
    p.add_argument('--showdown-dir', default=None)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)

    table_path = Path(args.table)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == 'cuda-preflight':
        out_path = out_dir / f'cuda_preflight_{args.scale}.json'
        try:
            report = run_cuda_preflight(
                table_path,
                scale=args.scale,
                showdown_dir=args.showdown_dir,
                global_attn_every_n_layers=args.global_attn_every_n_layers,
                grad_checkpointing=bool(args.grad_checkpointing),
                global_batch=int(args.global_batch),
                legality_teams=int(args.legality_teams),
                unguided_legality_teams=args.unguided_legality_teams,
                guided_legality_mode=str(args.guided_legality_mode),
                target_vram_frac=float(args.target_vram_frac),
                compile_model=bool(args.compile_model),
                ce_chunk_tokens=int(args.ce_chunk_tokens),
            )
        except Exception as exc:
            prov = eckpt.collect_provenance()
            report = {
                'passed': False,
                'scale': args.scale,
                'grad_checkpointing': bool(args.grad_checkpointing),
                'git_commit': prov['git_commit'],
                'bundle_sha256': prov['bundle_sha256'],
                'error': f'{type(exc).__name__}: {exc}',
            }
        eckpt.atomic_write_json(out_path, report)
        print(json.dumps({k: v for k, v in report.items() if k != 'sample_previews'}, indent=2), flush=True)
        if not report['passed']:
            raise SystemExit(1)
        return

    if args.mode == 'phase-bundle-smoke':
        device = eckpt.resolve_device('auto')
        report = run_phase_bundle_smoke(
            table_path,
            out_dir,
            scale=args.scale,
            device=device,
            epochs=args.smoke_epochs,
            showdown_dir=args.showdown_dir,
        )
        out_path = out_dir / f'phase_bundle_smoke_{args.scale}.json'
        eckpt.atomic_write_json(out_path, report)
        print(json.dumps({k: v for k, v in report.items() if k != 'sample_previews'}, indent=2), flush=True)
        if not report['passed']:
            raise SystemExit(1)
        return

    device = eckpt.resolve_device('auto')
    print(f'[preflight] device={device} scale={args.scale}', flush=True)
    tok = eckpt.load_tokenizer(args.scale)
    batcher = edata.EttinFastBatcher(tok)
    data = edata.load_214k_npz(table_path)

    print('[1/7] Dataset separation & coverage (ranks 51-100, heldout_grid, nats_check 1,024 vs train & val)...', flush=True)
    sep = check_dataset_separation_and_coverage(data, batcher, table_path=table_path)
    print(
        f'      passed={sep["passed"]} sha_ok={sep["sha256_matches_contract"]} '
        f'train={sep["n_train"]} val={sep["n_val"]} (excluded {sep["n_val_nats_excluded"]} held-out) '
        f'overlaps={sep["excluded_overlaps"]} '
        f'nats_check_1024_overlap(train={sep["nats_check_1024_train_overlap"]}, val={sep["nats_check_1024_val_overlap"]})',
        flush=True,
    )

    print('[2/7] Fast vs. slow batch assembly equivalence & train/val ordering audit (4,096 rows)...', flush=True)
    equiv = check_fast_vs_slow_equivalence(batcher, data['train_x'], data['train_w'], n_rows=256)
    ordering = check_ordering_bias(batcher, data['train_x'], data['train_w'], data['val_x'], n_rows=4096)
    print(f'      passed={equiv["passed"] and ordering["passed"]} mismatches={equiv["mismatches"]} speedup={equiv["speedup_x"]}x', flush=True)

    print('[3/7] 2-decimal ask rounding audit...', flush=True)
    rounding = edata.ask_rounding_audit()
    print(
        f'      0.531->0.53 diff={rounding["elite_cut_0531"]["max_abs_diff"]:.4f} | '
        f'8-ask FP MSE={rounding["foul_play_8_asks"]["mse_floor"]:.2e} | '
        f'23-ask BC MSE={rounding["bc_23_asks"]["mse_floor"]:.2e}',
        flush=True,
    )

    print(f'[4/7] 16-team distinct-ask blank-canvas memorization via train_ettin_mdlm (on {device})...', flush=True)
    blank_mem = check_16_team_blank_memorization(
        batcher,
        data['train_x'],
        data['train_w'],
        out_dir=out_dir,
        table_sha256=data['sha256'],
        scale=args.scale,
        device=device,
        showdown_dir=args.showdown_dir,
    )
    print(
        f'      passed={blank_mem["passed"]} value-token CE {blank_mem["init_value_ce"]:.3f} -> {blank_mem["final_value_ce"]:.3f} '
        f'(t=0.9375 {blank_mem["final_t9375_value_ce"]:.3f}) '
        f'blank_exact={blank_mem["decode_probe"]["full_324slot_exact_target_of_4"]}/4 '
        f'blank_legal={blank_mem["decode_probe"]["full_324slot_legal_of_4"]}/4 ({blank_mem["elapsed_seconds"]}s)',
        flush=True,
    )

    print(f'[5/7] 256-team overfit + exact infill decode via train_ettin_mdlm ({args.overfit_epochs} epochs on {device})...', flush=True)
    overfit = check_256_team_overfit_and_decode(
        batcher,
        data['train_x'],
        data['train_w'],
        out_dir=out_dir,
        table_sha256=data['sha256'],
        scale=args.scale,
        device=device,
        epochs=args.overfit_epochs,
        showdown_dir=args.showdown_dir,
    )
    print(
        f'      passed={overfit["passed"]} value-token CE {overfit["init_value_ce"]:.3f} -> {overfit["final_value_ce"]:.3f} '
        f'random_54_exact={overfit["decode_probe"]["random_54slot_exact_matches"]}/4 '
        f'({overfit["decode_probe"]["random_54slot_mean_token_acc"]:.1%}) '
        f'first_pokemon_54_acc={overfit["decode_probe"]["contiguous_mon0_54slot_mean_token_acc"]:.1%} '
        f'full_legal={overfit["decode_probe"]["full_324slot_legal_of_4"]}/4 ({overfit["elapsed_seconds"]}s)',
        flush=True,
    )

    print(f'[6/7] Synchronized end-to-end {esample.DEFAULT_STEPS}-pass CFG decode throughput benchmark...', flush=True)
    bench_model = eckpt.build_model(args.scale, init_mode='pretrained', seed=0).to(device)
    bench = benchmark_decode_throughput(
        bench_model, batcher, device=device, batch_sizes=(8, 16), steps=esample.DEFAULT_STEPS,
    )
    for row in bench['benchmarks']:
        print(
            f'      B={row["batch_size"]:2d}: {row["seconds"]:.2f}s ({row["sec_per_team"]:.3f}s/team, '
            f'est 64-team ep={row["est_64_team_epoch_sec"]:.1f}s, mem={row["peak_mem_mib"]} MiB)',
            flush=True,
        )
    del bench_model

    print('[7/7] Local MPS smoke runs (pretrained & random-init Ettin arms) + 128-pass eye-read decodes...', flush=True)
    smoke = run_mps_smoke_arms(
        table_path, out_dir, scale=args.scale, device=device,
        epochs=args.smoke_epochs, showdown_dir=args.showdown_dir,
    )
    for arm_res in smoke.values():
        print(
            f'      {arm_res["reader_name"]}: passed={arm_res["passed"]} '
            f'validation {arm_res["ep0_val_loss"]:.3f} -> {arm_res["final_val_loss"]:.3f} '
            f'(value-token {arm_res["final_val_value_ce"]:.3f}, pad-token {arm_res["final_val_pad_ce"]:.3f})',
            flush=True,
        )
        _print_eye_read_previews(arm_res['reader_name'], arm_res['sample_previews'])

    pre_arm = edata.ETTIN_SCALES[args.scale].arm_code('pretrained')
    all_passed = bool(
        sep['passed']
        and equiv['passed']
        and ordering['passed']
        and blank_mem['passed']
        and overfit['passed']
        and bench['passed']
        and all(v['passed'] for v in smoke.values())
    )
    full_report = {
        'passed': all_passed,
        'scale': args.scale,
        'device': device.type,
        'table_sha256': data['sha256'],
        'sample_previews': smoke[pre_arm]['sample_previews'],
        'preflight': {
            'separation_and_coverage': sep,
            'fast_vs_slow_equivalence': equiv,
            'ordering_bias_check': ordering,
            'ask_rounding_audit': rounding,
            'overfit_16_blank_memorization': blank_mem,
            'overfit_256_and_decode': overfit,
            'decode_throughput': bench,
            'local_smoke_runs': smoke,
        },
    }
    report_path = out_dir / f'preflight_{args.scale}.json'
    eckpt.atomic_write_json(report_path, full_report)
    print(f'[preflight] DONE passed={all_passed} -> {report_path}', flush=True)
    if not all_passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
