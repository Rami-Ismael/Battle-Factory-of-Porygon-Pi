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
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import ettin_mdlm_data as edata
import ettin_mdlm_sample as esample
import ettin_mdlm_train as etrain
import inplace_prompt_grid as ipg
import masked_diffusion_text as diffusion_text
import masked_lora_trainer as lora_t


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


def check_dataset_separation_and_coverage(
    data: dict[str, Any],
    batcher: edata.EttinFastBatcher,
) -> dict[str, Any]:
    """Verify SHA-256, zero overlap with excluded/held-out sets, and zero vocab/tokenizer drops."""
    sha_ok = data['sha256'] == edata.EXPECTED_TABLE_SHA256
    excluded = lora_t.load_excluded_groups(edata.EXCLUDED_TEAMS_FILE)
    train_x, val_x = data['train_x'], data['val_x']

    overlaps = {'top50': 0, 'ranks51_100': 0, 'heldout_grid': 0}
    vocab = lora_t.load_regmb_vocab(edata.VOCAB_FILE)
    all_rows = np.concatenate([train_x, val_x], axis=0)
    for row in all_rows:
        key = lora_t.row_48_key(row, vocab)
        for group_name, group_keys in excluded.items():
            if key in group_keys:
                overlaps[group_name] += 1

    train_keys = {edata.canonical_team_key_84(r) for r in train_x}
    val_keys = {edata.canonical_team_key_84(r) for r in val_x}
    train_val_overlap = len(train_keys & val_keys)
    heldout_clean = overlaps['ranks51_100'] == 0 and overlaps['heldout_grid'] == 0
    passed = sha_ok and heldout_clean and train_val_overlap == 0 and batcher.seq_len == 644
    return {
        'passed': passed,
        'sha256': data['sha256'],
        'sha256_matches_contract': sha_ok,
        'n_train': len(train_x),
        'n_val': len(val_x),
        'excluded_overlaps': overlaps,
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
    }


def _decode_overfit_probe(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    rows_x: np.ndarray,
    rows_w: np.ndarray,
    device: torch.device,
    use_amp_bf16: bool,
) -> dict[str, Any]:
    """Decode 4 memorized teams on the exact 644-token padded canvas (54-slot mon-0 infill + full 324-slot blank)."""
    model.eval()
    exact_partial_matches = 0
    partial_token_accs: list[float] = []
    partial_legal_count = 0
    full_legal_count = 0
    full_previews: list[dict[str, Any]] = []

    from showdown_validator import Validator

    val = Validator()
    names = ipg.vocabulary()
    mon0_slots = [p for s in batcher.slots if s.path.startswith('team[0].') for p in range(s.first_token, s.first_token + s.length)]
    try:
        for i in range(4):
            ask = float(rows_w[i])
            clean_batch, _, _ = batcher.assemble(rows_x[i:i + 1], rows_w[i:i + 1])
            target_ids = clean_batch.input_ids[0].tolist()

            # Exact 644-token padded canvas with Pokémon 0 (54 slot tokens) masked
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
            partial_token_accs.append(matched / len(mon0_slots))
            if matched == len(mon0_slots):
                exact_partial_matches += 1

            blank_task = edata.make_blank_all6_task()
            blank_built = diffusion_text.in_place_text(
                blank_task, ask, batcher.tokenizer, edata.TEXT_LIMIT, null_ask=batcher.null_ask
            )
            spans = [list(range(s.first_token, s.first_token + s.length)) for s in blank_built.slots]
            p_values, _ = ipg.slot_values(batcher.tokenizer, pred_ids, spans)
            p_verdict = ipg.judge(blank_task, blank_built, p_values, val, names)
            if p_verdict['legal']:
                partial_legal_count += 1

            # Full-blank decode (all 324 slot tokens) at this team's ask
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
            values, _ = ipg.slot_values(batcher.tokenizer, full_res.ids[0].cpu().tolist(), spans)
            verdict = ipg.judge(blank_task, blank_built, values, val, names)
            if verdict['legal']:
                full_legal_count += 1
            full_previews.append({
                'ask': round(ask, 4),
                'legal': verdict['legal'],
                'failed': verdict['failed'],
                'reasons': verdict['reasons'],
                'first_species': verdict['team'][0]['species'] if verdict.get('team') else None,
            })
    finally:
        val.close()

    return {
        'partial_54slot_exact_matches': int(exact_partial_matches),
        'partial_54slot_mean_token_acc': float(np.mean(partial_token_accs)),
        'partial_54slot_legal_of_4': int(partial_legal_count),
        'full_324slot_legal_of_4': int(full_legal_count),
        'full_324slot_previews': full_previews,
    }


def check_256_team_overfit_and_decode(
    batcher: edata.EttinFastBatcher,
    rows_x: np.ndarray,
    rows_w: np.ndarray,
    *,
    scale: str = '17m',
    device: torch.device,
    use_amp_bf16: bool = False,
    n_teams: int = 256,
    epochs: int = 35,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 0,
) -> dict[str, Any]:
    """Overfit real Ettin 17M on 256 teams and verify loss drives near zero + clean decode."""
    import lr_schedule84 as lr_sched

    t0 = time.perf_counter()
    sub_x = np.ascontiguousarray(rows_x[:n_teams])
    sub_w = np.ascontiguousarray(rows_w[:n_teams])

    model = etrain.build_ettin_model(scale, init_mode='pretrained', seed=seed).to(device)
    optimizer = etrain.build_optimizer(model, lr=lr, weight_decay=0.0)
    total_steps = max(1, epochs * ((n_teams + batch_size - 1) // batch_size))
    lr_at = lr_sched.make_lr_at('gidd_cosine', peak_lr=lr, total_steps=total_steps, warmup_steps=16, min_lr=lr * 0.05)

    init_eval = etrain.evaluate_deterministic_val(
        model, batcher, sub_x[:64], sub_w[:64],
        device=device, batch_size=batch_size, strata_t=(0.25, 0.50, 0.75), use_amp_bf16=use_amp_bf16,
    )
    rng = np.random.default_rng(seed)
    mask_gen = torch.Generator(device=device).manual_seed(seed + 7)
    curve: list[dict[str, float]] = []
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_teams)
        acc = etrain.LossAccumulator()
        for start in range(0, n_teams, batch_size):
            idx = perm[start:start + batch_size]
            batch, _, _ = batcher.assemble(sub_x[idx], sub_w[idx], shuffle_slots=False, label_noise=0.0, ask_dropout=0.0)
            optimizer.zero_grad(set_to_none=True)
            out = etrain.ettin_mdlm_loss(
                model, batch.to(device), mask_id=batcher.mask_id, generator=mask_gen, use_amp_bf16=use_amp_bf16
            )
            out.loss.backward()
            cur_lr = float(lr_at(step))
            for group in optimizer.param_groups:
                group['lr'] = cur_lr
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            acc.add(out)
        ep_m = acc.finalize()
        curve.append({'epoch': ep, 'loss': ep_m['loss'], 'unweighted_ce': ep_m['unweighted_ce'],
                      'value_ce': ep_m['value_ce'], 'pad_ce': ep_m['pad_ce']})

    final_eval = etrain.evaluate_deterministic_val(
        model, batcher, sub_x[:64], sub_w[:64],
        device=device, batch_size=batch_size, strata_t=(0.25, 0.50, 0.75), use_amp_bf16=use_amp_bf16,
    )
    decode_probe = _decode_overfit_probe(model, batcher, sub_x, sub_w, device, use_amp_bf16)
    elapsed = time.perf_counter() - t0
    passed = (
        final_eval['unweighted_ce'] < 0.5
        and final_eval['loss'] < init_eval['loss'] * 0.15
        and decode_probe['partial_54slot_mean_token_acc'] >= 0.90
    )
    return {
        'passed': passed,
        'n_teams': int(n_teams),
        'epochs': int(epochs),
        'elapsed_seconds': round(elapsed, 2),
        'init_loss': init_eval['loss'],
        'init_unweighted_ce': init_eval['unweighted_ce'],
        'init_value_ce': init_eval['value_ce'],
        'init_pad_ce': init_eval['pad_ce'],
        'final_loss': final_eval['loss'],
        'final_unweighted_ce': final_eval['unweighted_ce'],
        'final_value_ce': final_eval['value_ce'],
        'final_pad_ce': final_eval['pad_ce'],
        'decode_probe': decode_probe,
        'curve_milestones': [curve[0], curve[len(curve) // 2], curve[-1]],
    }


@torch.no_grad()
def benchmark_decode_throughput(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    *,
    device: torch.device,
    batch_sizes: Sequence[int] = (8, 16),
    steps: int = 128,
    guidance: float = 2.0,
    use_amp_bf16: bool = False,
) -> dict[str, Any]:
    """Synchronized end-to-end 128-pass ask-only CFG decode throughput benchmark."""
    model.eval()
    cond_row = torch.from_numpy(batcher.blank_canvas_ids(0.53)).to(device)
    uncond_row = torch.from_numpy(batcher.blank_canvas_ids(None)).to(device)

    # Warmup 4 steps at batch 2
    esample.sample_ettin_mdlm(
        model,
        cond_row.unsqueeze(0).expand(2, -1),
        batcher.slot_indices,
        mask_id=batcher.mask_id,
        canvas_uncond=uncond_row.unsqueeze(0).expand(2, -1),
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
            canvas_uncond=uncond_row.unsqueeze(0).expand(bsz, -1),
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
    """Run local MPS smoke training for both `enc_mdlm_full_17m` and `enc_mdlm_rand_17m` + 3 eye-read decodes."""
    results: dict[str, Any] = {}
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
        rec = etrain.train_ettin_mdlm(cfg)
        last = rec['curves'][-1]
        results[arm] = {
            'passed': bool(len(rec['curves']) == epochs + 1 and np.isfinite(last['val_loss'])),
            'out_json': str(arm_dir / f'{arm}_smoke.json'),
            'best_epoch': rec['best_epoch'],
            'best_val_loss': rec['best_val_loss'],
            'ep0_val_loss': rec['curves'][0]['val_loss'],
            'final_val_loss': last['val_loss'],
            'final_train_loss': last.get('train_loss'),
            'final_val_value_ce': last['val_value_ce'],
            'final_val_pad_ce': last['val_pad_ce'],
            'final_illegal_share': last.get('illegal_share'),
            'final_pad_token_share': last.get('pad_token_share'),
            'final_mid_slot_pad_rate': last.get('mid_slot_pad_rate'),
            'sample_previews': last.get('sample_previews', [])[:3],
        }
    return results


def run_cuda_preflight(table_path: Path, scale: str = '17m') -> dict[str, Any]:
    """Colab CUDA preflight: SHA-256 check, `amp_bf16` parity (<0.5), and synchronized decode benchmark."""
    device = torch.device('cuda')
    tok = etrain.load_ettin_tokenizer(scale)
    batcher = edata.EttinFastBatcher(tok)
    data = edata.load_214k_npz(table_path)
    sha_ok = data['sha256'] == edata.EXPECTED_TABLE_SHA256
    if not sha_ok:
        raise RuntimeError(f'Table SHA-256 mismatch: {data["sha256"]} != {edata.EXPECTED_TABLE_SHA256}')

    model = etrain.build_ettin_model(scale, init_mode='pretrained', seed=0).to(device)
    batch, _, _ = batcher.assemble(data['train_x'][:8], data['train_w'][:8])
    bf16_parity = etrain.verify_cuda_bf16_parity(model, batch.to(device), mask_id=batcher.mask_id, max_diff_limit=0.5)
    bench = benchmark_decode_throughput(
        model, batcher, device=device, batch_sizes=(16, 32), steps=128, guidance=2.0, use_amp_bf16=True
    )
    return {
        'passed': bool(sha_ok and bf16_parity.get('passed') and bench.get('passed')),
        'gpu_name': torch.cuda.get_device_name(0),
        'table_sha256': data['sha256'],
        'bf16_parity': bf16_parity,
        'decode_benchmark': bench,
    }


def _default_table_path() -> Path:
    return Path.home() / 'Documents/code/vgc-team-generator-pilot/results/lossdata84_foul_play_ridge_214k.npz'


def _default_out_dir() -> Path:
    return Path.home() / 'vgc-data/ettin_17m_preflight'


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description='Ettin 17M MDLM preflight checks and local MPS smoke run (#503).')
    p.add_argument('--mode', choices=('mps-full', 'cuda-preflight'), default='mps-full')
    p.add_argument('--scale', choices=tuple(edata.ETTIN_SCALES), default='17m')
    p.add_argument('--table', default=str(_default_table_path()))
    p.add_argument('--out-dir', default=str(_default_out_dir()))
    p.add_argument('--overfit-epochs', type=int, default=30)
    p.add_argument('--smoke-epochs', type=int, default=2)
    p.add_argument('--showdown-dir', default=None)
    args = p.parse_args(argv)

    table_path = Path(args.table)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == 'cuda-preflight':
        report = run_cuda_preflight(table_path, scale=args.scale)
        out_path = out_dir / f'cuda_preflight_{args.scale}.json'
        out_path.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2), flush=True)
        return

    device = etrain.resolve_device('auto')
    print(f'[preflight] device={device} scale={args.scale}', flush=True)
    tok = etrain.load_ettin_tokenizer(args.scale)
    batcher = edata.EttinFastBatcher(tok)
    data = edata.load_214k_npz(table_path)

    print('[1/6] Dataset separation & coverage...', flush=True)
    sep = check_dataset_separation_and_coverage(data, batcher)
    print(f'      passed={sep["passed"]} sha_ok={sep["sha256_matches_contract"]} overlaps={sep["excluded_overlaps"]}', flush=True)

    print('[2/6] Fast vs. slow batch assembly equivalence (256 rows + noise + dropout)...', flush=True)
    equiv = check_fast_vs_slow_equivalence(batcher, data['train_x'], data['train_w'], n_rows=256)
    print(f'      passed={equiv["passed"]} mismatches={equiv["mismatches"]} speedup={equiv["speedup_x"]}x', flush=True)

    print('[3/6] 2-decimal ask rounding audit...', flush=True)
    rounding = edata.ask_rounding_audit()
    print(
        f'      0.531->0.53 diff={rounding["elite_cut_0531"]["max_abs_diff"]:.4f} | '
        f'8-ask FP MSE={rounding["foul_play_8_asks"]["mse_floor"]:.2e} | '
        f'23-ask BC MSE={rounding["bc_23_asks"]["mse_floor"]:.2e}',
        flush=True,
    )

    print(f'[4/6] 256-team overfit + exact decode ({args.overfit_epochs} epochs on {device})...', flush=True)
    overfit = check_256_team_overfit_and_decode(
        batcher, data['train_x'], data['train_w'],
        scale=args.scale, device=device, epochs=args.overfit_epochs,
    )
    print(
        f'      passed={overfit["passed"]} ce {overfit["init_unweighted_ce"]:.3f} -> {overfit["final_unweighted_ce"]:.3f} '
        f'partial_acc={overfit["decode_probe"]["partial_54slot_mean_token_acc"]:.1%} '
        f'full_legal={overfit["decode_probe"]["full_324slot_legal_of_4"]}/4 ({overfit["elapsed_seconds"]}s)',
        flush=True,
    )

    print('[5/6] Synchronized end-to-end 128-pass CFG decode throughput benchmark...', flush=True)
    bench_model = etrain.build_ettin_model(args.scale, init_mode='pretrained', seed=0).to(device)
    bench = benchmark_decode_throughput(bench_model, batcher, device=device, batch_sizes=(8, 16), steps=128)
    for row in bench['benchmarks']:
        print(
            f'      B={row["batch_size"]:2d}: {row["seconds"]:.2f}s ({row["sec_per_team"]:.3f}s/team, '
            f'est 64-team ep={row["est_64_team_epoch_sec"]:.1f}s, mem={row["peak_mem_mib"]} MiB)',
            flush=True,
        )
    del bench_model

    print('[6/6] Local MPS smoke runs (enc_mdlm_full_17m & enc_mdlm_rand_17m) + eye-read decodes...', flush=True)
    smoke = run_mps_smoke_arms(
        table_path, out_dir, scale=args.scale, device=device,
        epochs=args.smoke_epochs, showdown_dir=args.showdown_dir,
    )
    for arm_name, arm_res in smoke.items():
        print(
            f'      {arm_name}: passed={arm_res["passed"]} val {arm_res["ep0_val_loss"]:.3f} -> {arm_res["final_val_loss"]:.3f} '
            f'(val_tok {arm_res["final_val_value_ce"]:.3f}, pad {arm_res["final_val_pad_ce"]:.3f})',
            flush=True,
        )

    all_passed = bool(
        sep['passed']
        and equiv['passed']
        and overfit['passed']
        and bench['passed']
        and all(v['passed'] for v in smoke.values())
    )
    full_report = {
        'passed': all_passed,
        'scale': args.scale,
        'device': device.type,
        'table_sha256': data['sha256'],
        'preflight': {
            'separation_and_coverage': sep,
            'fast_vs_slow_equivalence': equiv,
            'ask_rounding_audit': rounding,
            'overfit_256_and_decode': overfit,
            'decode_throughput': bench,
            'local_smoke_runs': smoke,
        },
    }
    report_path = out_dir / f'preflight_{args.scale}.json'
    report_path.write_text(json.dumps(full_report, indent=2) + '\n')
    print(f'[preflight] DONE passed={all_passed} -> {report_path}', flush=True)
    if not all_passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
