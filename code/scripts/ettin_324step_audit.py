"""Reproducible guided/unguided 324-step (1 token/pass) legality & diversity audit for Ettin MDLM checkpoints (#559)."""
from __future__ import annotations

import argparse
import collections
import math
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _p in (_SCRIPTS_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ettin_mdlm_data as edata
import ettin_mdlm_eval as eeval
import ettin_mdlm_sample as esample
import ettin_mdlm_train as etrain

_SPECIES_RE = re.compile(r'"species":"([^"]+)"')


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _effective_count(counts: collections.Counter[str]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    entropy = -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)
    return round(math.exp(entropy), 2)


def diversity_stats(previews: Sequence[dict[str, Any]]) -> dict[str, Any]:
    lineups_all: set[tuple[str, ...]] = set()
    lineups_legal: set[tuple[str, ...]] = set()
    species_all: collections.Counter[str] = collections.Counter()
    species_legal: collections.Counter[str] = collections.Counter()
    for preview in previews:
        sp = tuple(sorted(_SPECIES_RE.findall(str(preview.get('text', '')))))
        if not sp:
            continue
        lineups_all.add(sp)
        species_all.update(sp)
        if preview.get('legal'):
            lineups_legal.add(sp)
            species_legal.update(sp)
    return {
        'distinct_lineups_all': len(lineups_all),
        'distinct_species_all': len(species_all),
        'effective_species_all': _effective_count(species_all),
        'distinct_lineups_legal': len(lineups_legal),
        'distinct_species_legal': len(species_legal),
        'effective_species_legal': _effective_count(species_legal),
        'top_species_all': species_all.most_common(8),
    }


def _mode_specs(
    modes: Sequence[str],
    *,
    ask: float,
    guidance: float,
    steps: int,
    n_teams: int,
) -> list[tuple[str, float | None, float]]:
    out: list[tuple[str, float | None, float]] = []
    for m in modes:
        if m == 'guided':
            out.append((f'guided_{steps}_n{n_teams}', float(ask), float(guidance)))
        elif m == 'unguided':
            out.append((f'unguided_{steps}_n{n_teams}', None, 1.0))
        else:
            raise ValueError(f'Unknown mode {m!r}; choose from guided, unguided')
    return out


def _audit_one_checkpoint(
    ckpt_path: Path,
    *,
    batcher: edata.EttinFastBatcher | None,
    known_keys: set[tuple[tuple[Any, ...], ...]] | None,
    known_lineups: set[tuple[str, ...]] | None = None,
    train_x: np.ndarray | None,
    validator: Any,
    device: torch.device,
    modes: Sequence[tuple[str, float | None, float]],
    steps: int,
    n_teams: int,
    batch_size: int,
    temperature: float,
    seed: int,
    use_amp_bf16: bool,
) -> tuple[
    dict[str, Any],
    edata.EttinFastBatcher,
    set[tuple[tuple[Any, ...], ...]] | None,
    set[tuple[str, ...]] | None,
]:
    model, meta = eeval.load_ettin_ema_checkpoint(ckpt_path, device=device)
    if batcher is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(meta['repo'], revision=meta['revision'])
        batcher = edata.EttinFastBatcher(tok)
        if train_x is not None and known_keys is None:
            known_keys = edata.canonical_team_keys_from_npz(train_x, batcher.vocab)
        if train_x is not None and known_lineups is None:
            known_lineups = edata.canonical_lineups_from_npz(train_x, batcher.vocab)
    record: dict[str, Any] = {'checkpoint': meta}
    for mode_name, ask_val, guidance_val in modes:
        t0 = time.perf_counter()
        res = esample.evaluate_epoch_legality(
            model,
            batcher,
            validator,
            device=device,
            n_teams=n_teams,
            batch_size=batch_size,
            ask=ask_val,
            guidance=guidance_val,
            temperature=temperature,
            steps=steps,
            seed=seed,
            use_amp_bf16=use_amp_bf16,
            known_train_keys=known_keys,
            known_train_lineups=known_lineups,
            keep_samples=n_teams,
        )
        dt = round(time.perf_counter() - t0, 1)
        div = diversity_stats(res.get('sample_previews') or ())
        lc, lt = int(res['legal_count']), int(res['legality_teams'])
        record[mode_name] = {
            'ask': ask_val,
            'guidance': guidance_val,
            'temperature': float(temperature),
            'steps': int(steps),
            'seed': int(seed),
            'n': lt,
            'legal_count': lc,
            'legal_rate': lc / max(lt, 1),
            'ci95': wilson_ci(lc, lt),
            'copied_share': res.get('copied_share'),
            'novel_lineup_share': res.get('novel_lineup_share'),
            'novel_legal_lineup_share': res.get('novel_legal_lineup_share'),
            'novel_legal_team_share': res.get('novel_legal_team_share'),
            'distinct_novel_lineups': res.get('distinct_novel_lineups'),
            'distinct_novel_lineups_legal': res.get('distinct_novel_lineups_legal'),
            'seconds': dt,
            'diversity': div,
            'rule_shares': res.get('rule_shares'),
        }
        print(
            f'[{ckpt_path.name} | {mode_name}] legal={lc}/{lt} ({lc / max(lt, 1):.1%}) '
            f'copied={res.get("copied_share")} eff_sp={div["effective_species_all"]} '
            f'lineups={div["distinct_lineups_all"]}/{lt} '
            f'novel_lu={res.get("distinct_novel_lineups_legal")} ({dt:.1f}s)',
            flush=True,
        )
    return record, batcher, known_keys, known_lineups


def parse_checkpoint_args(items: Sequence[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for item in items:
        if '=' in item:
            name, raw_path = item.split('=', 1)
            out.append((name.strip(), Path(raw_path.strip())))
        else:
            p = Path(item.strip())
            out.append((p.stem, p))
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Guided/unguided 324-step legality and diversity audit for Ettin MDLM.')
    p.add_argument('--checkpoint', action='append', required=True, help='label=/path/to/ckpt.pt (repeatable)')
    p.add_argument('--table', default=None, help='Optional 214k .npz table path for exact train-copy checks')
    p.add_argument('--out', required=True, help='Output JSON path')
    p.add_argument('--modes', default='unguided,guided', help='Comma-separated modes from {guided,unguided}')
    p.add_argument('--steps', type=int, default=324)
    p.add_argument('--n-teams', type=int, default=32)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--ask', type=float, default=esample.DEFAULT_LEGALITY_ASK)
    p.add_argument('--guidance', type=float, default=esample.DEFAULT_GUIDANCE)
    p.add_argument('--temperature', type=float, default=esample.DEFAULT_TEMPERATURE)
    p.add_argument('--seed', type=int, default=esample.DEFAULT_LEGALITY_SEED)
    p.add_argument('--device', default='auto')
    p.add_argument('--amp-bf16', action='store_true')
    p.add_argument('--showdown-dir', default=None)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    from showdown_validator import Validator

    args = build_arg_parser().parse_args(argv)
    device = etrain.resolve_device(args.device)
    use_amp = etrain.resolve_amp_bf16(bool(args.amp_bf16), device)
    mode_list = [m.strip() for m in args.modes.split(',') if m.strip()]
    specs = _mode_specs(mode_list, ask=args.ask, guidance=args.guidance, steps=args.steps, n_teams=args.n_teams)
    ckpts = parse_checkpoint_args(args.checkpoint)

    train_x: np.ndarray | None = None
    table_sha: str | None = None
    if args.table:
        data = edata.load_214k_npz(Path(args.table))
        train_x = data['train_x']
        table_sha = str(data['sha256'])

    val = Validator(showdown=Path(args.showdown_dir) if args.showdown_dir else None)
    results: dict[str, Any] = {
        'git_commit': etrain._git_head_sha(),
        'device': device.type,
        'amp_dtype': 'bfloat16' if use_amp else 'float32',
        'table_path': str(args.table) if args.table else None,
        'table_sha256': table_sha,
        'steps': int(args.steps),
        'n_teams': int(args.n_teams),
        'seed': int(args.seed),
        'temperature': float(args.temperature),
        'arms': {},
    }
    try:
        batcher: edata.EttinFastBatcher | None = None
        known_keys: set[tuple[tuple[Any, ...], ...]] | None = None
        known_lineups: set[tuple[str, ...]] | None = None
        for label, ck_path in ckpts:
            rec, batcher, known_keys, known_lineups = _audit_one_checkpoint(
                ck_path,
                batcher=batcher,
                known_keys=known_keys,
                known_lineups=known_lineups,
                train_x=train_x,
                validator=val,
                device=device,
                modes=specs,
                steps=int(args.steps),
                n_teams=int(args.n_teams),
                batch_size=int(args.batch_size),
                temperature=float(args.temperature),
                seed=int(args.seed),
                use_amp_bf16=use_amp,
            )
            results['arms'][label] = rec
    finally:
        val.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    etrain._atomic_write_json(out_path, results)
    print(f'Wrote {out_path}', flush=True)


if __name__ == '__main__':
    main()
