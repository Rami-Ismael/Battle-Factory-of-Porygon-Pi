"""Post-training 272-pass decoding-order, diversity, and temperature audit for Net84 BPE 50k (#572).

Evaluates a saved `Net84Bpe50k` checkpoint across:
  - Decoding orders: `standard_conf` (1-token/pass confidence order) and `random_order` (uniform random order)
  - Guidance modes: guided (`ask = 0.53, g = 2.0`) and unguided (`ask = None, g = 1.0`)
  - Temperatures: default `1.0`, or an explicit ablation grid (e.g. `0.6,0.8,0.9,1.0`)

Checks Gate A with diversity (`#572`):
  - `legal_share >= 0.50` (unconstrained first-try Showdown legality, `tables = False`, `repair = False`)
  - `distinct_lineups >= 20` (at `n = 64`; proportionally `ceil(20 * n / 64)` for other `n`)
  - `effective_species >= 15.0`
  - `copied_share == 0.0`
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import checkpoints as ckpt_io
import ettin_mdlm_data as edata
import inplace_prompt_grid as ipg
import net84_bpe_data as bdata
import net84_bpe_models as bmodels
import net84_bpe_train as btrain
import showdown_validator as sv

GATE_A_MIN_LEGAL_SHARE = 0.50
GATE_A_MIN_DISTINCT_LINEUPS_AT_64 = 20
GATE_A_MIN_EFFECTIVE_SPECIES = 15.0


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval for a binomial proportion `k / n`."""
    if n <= 0:
        return (0.0, 0.0)
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    return (max(0.0, round(center - half, 4)), min(1.0, round(center + half, 4)))


def check_gate_a_with_diversity(summary: dict[str, Any]) -> dict[str, Any]:
    """Evaluate `#572` Gate A with diversity on one decoded evaluation mode summary."""
    n = int(summary.get('legality_teams', 0))
    legal_share = float(summary.get('legal_share', 1.0 - float(summary.get('illegal_share', 1.0))))
    distinct_lineups = int(summary.get('distinct_lineups', 0))
    effective_species = float(summary.get('effective_species', 0.0))
    copied_share = float(summary.get('copied_share', 1.0))
    min_lineups = math.ceil(GATE_A_MIN_DISTINCT_LINEUPS_AT_64 * n / 64.0) if n > 0 else GATE_A_MIN_DISTINCT_LINEUPS_AT_64

    checks = {
        'legal_ge_50pct': legal_share >= GATE_A_MIN_LEGAL_SHARE,
        'distinct_lineups_ge_bar': distinct_lineups >= min_lineups,
        'effective_species_ge_15': effective_species >= GATE_A_MIN_EFFECTIVE_SPECIES,
        'zero_exact_copies': copied_share == 0.0,
    }
    return {
        'passed': all(checks.values()),
        'min_distinct_lineups_required': int(min_lineups),
        'checks': checks,
    }


def enrich_mode_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Attach Wilson 95% CIs, parseable-conditional legality, and Gate A verdict to one mode."""
    n = int(summary.get('legality_teams', 0))
    legal_count = int(summary.get('legal_count', 0))
    unreadable_share = float(summary.get('unreadable_share', 1.0))
    parseable_count = max(0, round(n * (1.0 - unreadable_share)))
    parseable_share = round(parseable_count / float(n), 4) if n > 0 else 0.0
    legal_given_parseable = round(legal_count / float(parseable_count), 4) if parseable_count > 0 else 0.0
    lo, hi = wilson_ci_95(legal_count, n)
    out = dict(summary)
    out['legal_share_ci95'] = [lo, hi]
    out['parseable_count'] = parseable_count
    out['parseable_share'] = parseable_share
    out['legal_given_parseable'] = legal_given_parseable
    out['gate_a'] = check_gate_a_with_diversity(out)
    return out


def load_bpe_checkpoint_model(
    checkpoint_path: Path,
    *,
    vocab: edata.RegMBVocab,
    max_seq_len: int,
    device: torch.device,
) -> tuple[bmodels.Net84Bpe50k, dict[str, Any]]:
    """Load a `Net84Bpe50k` EMA checkpoint with strict state_dict and tied-head verification."""
    ck = ckpt_io.load_checkpoint(checkpoint_path, map_location='cpu')
    sd = ck.get('state_dict') or ck.get('ema_sd') or ck.get('model_state_dict')
    if not isinstance(sd, dict):
        raise ValueError(f'Checkpoint {checkpoint_path} has no state_dict/ema_sd')
    model, _ = bmodels.build_arm_model('net84_bpe50k_endpad_shuffled', vocab=vocab, max_seq_len=max_seq_len, seed=0)
    assert isinstance(model, bmodels.Net84Bpe50k)
    model.load_state_dict(sd, strict=True)
    model.lm_head.weight = model.tok_emb.weight
    if not model.verify_tied():
        raise RuntimeError('Failed to verify tied weights after checkpoint load')
    model = model.to(device).eval()
    return model, {'epoch': ck.get('epoch'), 'arm': ck.get('arm'), 'path': str(checkpoint_path)}


def audit_checkpoint(
    checkpoint_path: Path,
    *,
    table_path: Path,
    orders: Sequence[str] = ('standard_conf', 'random_order'),
    temperatures: Sequence[float] = (1.0,),
    n_teams: int = 64,
    batch_size: int = 64,
    ask: float = 0.53,
    guidance: float = 2.0,
    seed: int = 12345,
    max_seq_len: int = bdata.MAX_SEQ_LEN,
    device_name: str = 'auto',
    amp_bf16: bool = True,
    keep_samples: int = 2,
    showdown_dir: str | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Run the full decoding-order and temperature audit on one `Net84Bpe50k` checkpoint."""
    device = btrain.resolve_device(device_name)
    use_amp = btrain.resolve_amp_bf16(amp_bf16, device)
    vocab = edata.load_regmb_vocab()
    regmb_names = ipg.vocabulary()
    data = edata.load_214k_npz(table_path, exclude_nats_heldout=True)
    known_train_keys = edata.canonical_team_keys_from_npz(data['train_x'], vocab)
    known_train_lineups = edata.canonical_lineups_from_npz(data['train_x'], vocab)

    encoder = btrain.ArmDataEncoder('net84_bpe50k_endpad_shuffled', vocab, tokenizer=tokenizer, max_seq_len=max_seq_len)
    model, ckpt_meta = load_bpe_checkpoint_model(checkpoint_path, vocab=vocab, max_seq_len=encoder.seq_len, device=device)

    validator = sv.Validator(showdown=showdown_dir)
    modes: dict[str, dict[str, Any]] = {}
    any_gate_a_passed = False
    try:
        for order in orders:
            for temp in temperatures:
                for label, ask_v, g_v, seed_v in (
                    ('guided', ask, guidance, seed),
                    ('unguided', None, 1.0, seed + 10_000),
                ):
                    key = f'{order}__T{temp:g}__{label}'
                    raw = btrain.evaluate_legality_mode(
                        'net84_bpe50k_endpad_shuffled', model, encoder, validator,
                        device=device, n_teams=n_teams, ask=ask_v, guidance=g_v,
                        seed=seed_v, batch_size=batch_size,
                        regmb_names=regmb_names, known_train_keys=known_train_keys,
                        known_train_lineups=known_train_lineups,
                        use_amp_bf16=use_amp, keep_samples=keep_samples,
                        decoding_order=order, temperature=float(temp),
                    )
                    enriched = enrich_mode_summary(raw)
                    enriched['decoding_order'] = order
                    enriched['temperature'] = float(temp)
                    enriched['ask'] = ask_v
                    enriched['guidance'] = float(g_v)
                    modes[key] = enriched
                    any_gate_a_passed = any_gate_a_passed or bool(enriched['gate_a']['passed'])
                    print(
                        f"[audit] {key:32s} | legal={100.0 * enriched['legal_share']:5.1f}% "
                        f"(parseable={100.0 * enriched['parseable_share']:5.1f}%, "
                        f"legal|parse={100.0 * enriched['legal_given_parseable']:5.1f}%) "
                        f"| lineups={enriched['distinct_lineups']:2d}/{n_teams} "
                        f"| effSp={enriched['effective_species']:4.1f} "
                        f"| eosPos={enriched.get('mean_first_eos_pos', 0.0):5.1f} "
                        f"| gateA={'PASS' if enriched['gate_a']['passed'] else 'FAIL'}",
                        flush=True,
                    )
    finally:
        validator.close()

    return {
        'checkpoint': ckpt_meta,
        'device': str(device),
        'amp_bf16': use_amp,
        'n_teams': int(n_teams),
        'orders': list(orders),
        'temperatures': [float(t) for t in temperatures],
        'gate_a_passed_any_mode': any_gate_a_passed,
        'modes': modes,
    }


def _parse_csv_floats(raw: str) -> list[float]:
    return [float(x.strip()) for x in str(raw).split(',') if x.strip()]


def _parse_csv_strs(raw: str) -> list[str]:
    return [x.strip() for x in str(raw).split(',') if x.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='272-pass decoding-order, diversity & temperature audit (#572).')
    p.add_argument('--checkpoint', required=True, help='Path to Net84Bpe50k .pt checkpoint')
    p.add_argument('--table', required=True, help='Path to lossdata84_foul_play_ridge_214k.npz')
    p.add_argument('--out', required=True, help='Output JSON file path')
    p.add_argument('--orders', default='standard_conf,random_order')
    p.add_argument('--temperatures', default='1.0', help='Comma-separated temperatures, e.g. 0.6,0.8,0.9,1.0')
    p.add_argument('--n-teams', type=int, default=64)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--ask', type=float, default=0.53)
    p.add_argument('--guidance', type=float, default=2.0)
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--max-seq-len', type=int, default=bdata.MAX_SEQ_LEN)
    p.add_argument('--device', default='auto')
    p.add_argument('--amp-bf16', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--keep-samples', type=int, default=2)
    p.add_argument('--showdown-dir', default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = audit_checkpoint(
        Path(args.checkpoint),
        table_path=Path(args.table),
        orders=_parse_csv_strs(args.orders),
        temperatures=_parse_csv_floats(args.temperatures),
        n_teams=args.n_teams,
        batch_size=args.batch_size,
        ask=args.ask,
        guidance=args.guidance,
        seed=args.seed,
        max_seq_len=args.max_seq_len,
        device_name=args.device,
        amp_bf16=args.amp_bf16,
        keep_samples=args.keep_samples,
        showdown_dir=args.showdown_dir,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=float) + '\n')
    print(f'[audit] wrote {out_path} (gate_a_passed_any_mode={report["gate_a_passed_any_mode"]})', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
