"""Five-stage evaluation harness for Ettin ModernBERT MDLM vs. 84-field baseline (#502, #504, #505).

Implements all five pre-registered evaluation measurements from `code/docs/ettin-encoder-diffusion.md`:
  - Stage 1 (`stage1`): Per-epoch unconstrained `rule_shares` comparison across Pretrained Ettin,
    Random-init Ettin, and matched-epoch `Net84` (`foul_play_ridge_214k_gidd_lr_no_table_loss`),
    including early-epoch Gen 3-9 Pokémon rule transfer vs. Champions arithmetic and `[PAD]` diagnostics.
  - Stage 2 (`stage2` / `stage2-net84`): Within-model deterministic fixed-`t` held-out diffusion bound
    on the pinned 1,024 `nats_check` held-out teams (`code/data/nats_check_1024.npz`, `sha256: 5a0878ed...`,
    explicitly no cross-model nats) + guided & unguided 256-candidate unconstrained first-try legality
    (`ask = 0.53`, `guidance = 2.0`, `temperature = 1.0`, `324` passes = 1 token/pass, paired with
    `ask = n/a`, `guidance = 1.0`), diversity (`effective_species`, `distinct_lineups`, `copied_share`),
    all 17 `rule_shares`, + diversity-guarded Gate A (`>= 50.0%` first-try legality and non-collapsed
    diversity).
  - Stage 3 (`stage3`): 270-mask Mask Lab held-out infill grid (`5` ranks 51-100 teams x `54` cells,
    `ask = n/a`, `guidance = 1.0`, first-try only) broken down by task family and mask size `k`,
    plus targeted adjacent-vs-distant duplicate species/item infill probe across Ettin's `±64` local
    vs. global layers `[0, 3, 6]`.
  - Stage 4 (`stage4-sample`, `stage4-battle`): 8-ask Foul Play deterministic argmax head-to-head
    (`768` legal non-held-out teams, `37,632` shuffled-slot battles in shared `~/vgc-data/matchup_regmb.sqlite`,
    `8x` redraw cap, full repetition/yield/cache-hit/copy-rate logging).
  - Stage 5 (`stage5-sample`, `stage5-battle`): 23-ask behaviour-cloning cross-judge grid
    (`4,416` legal non-held-out teams, `216,384` shuffled-slot battles in shared `~/vgc-data/matchup_regmb.sqlite`,
    `8x` redraw cap, full repetition/yield/cache-hit/copy-rate logging).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict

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
import ettin_mdlm_objective as eobj
import ettin_mdlm_sample as esample
import ettin_mdlm_train as etrain
import inplace_prompt_grid as ipg
import mask_paste
import masked_diffusion_text as diffusion_text
import matchup_cache_metrics as mcm
import team_codec

GATE_A_LEGAL_THRESHOLD = 0.50
GATE_A_MIN_EFFECTIVE_SPECIES = 10.0
GATE_A_MIN_DISTINCT_LINEUPS = 16
STAGE2_LEGALITY_TEAMS = 256
STAGE2_LEGALITY_ASK = 0.53
STAGE2_LEGALITY_SEED = 20261202
STAGE3_SEED = 2026
STAGE3_PROBE_SEEDS = (0, 1, 2, 3)
STAGE4_ASKS: tuple[int, ...] = edata.FOUL_PLAY_ASK_NUMERATORS
STAGE5_ASKS: tuple[int, ...] = edata.BC_ASK_NUMERATORS
DEFAULT_SEEDS: tuple[int, ...] = (1, 2, 3)
STAGE4_KEEP = 32
STAGE4_MAX_TRIES = 256   # 8x redraw cap for 32 legal teams/cell (768 per 96-team ask)
STAGE5_KEEP = 64
STAGE5_MAX_TRIES = 512   # 8x redraw cap for 64 legal teams/cell (1,536 per 192-team ask)

# Shared rule names that appear verbatim in both `inplace_prompt_grid.RULES` and `epoch_legality.RULES`
SHARED_RULES: tuple[str, ...] = (
    'item used more than once',
    'wrong Mega Stone',
    'species used more than once',
    "ability the species can't have",
    "move the species can't learn",
    'same move twice on one Pokémon',
    'Stat Points over 66',
)
GEN3_9_RULES: tuple[str, ...] = (
    "move the species can't learn",
    "ability the species can't have",
    'wrong Mega Stone',
)
CHAMPIONS_RULES: tuple[str, ...] = ('Stat Points over 66',)
TASK_FAMILY_LABELS: dict[str, str] = {
    'items': 'Items',
    'abilities': 'Abilities',
    'natures': 'Stat Alignments',
    'stats': 'Stat Points',
    'moves': 'Moves',
    'pokemon': 'Whole Pokémon',
}


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, float | int | None]:
    """95% Wilson score interval for a binomial proportion."""
    if total <= 0:
        return {'rate': None, 'lo': None, 'hi': None, 'k': 0, 'n': 0}
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return {
        'rate': float(p),
        'lo': float(max(0.0, center - half)),
        'hi': float(min(1.0, center + half)),
        'k': int(successes),
        'n': int(total),
    }


def paired_diff_bootstrap(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    n_boot: int = 10_000,
    seed: int = 20261202,
) -> dict[str, float | int | None]:
    """Paired bootstrap 95% CI for `mean(a_vals - b_vals)`."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    if len(a) == 0 or len(a) != len(b):
        return {'diff': None, 'lo': None, 'hi': None, 'n': 0}
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {'diff': float(d.mean()), 'lo': float(lo), 'hi': float(hi), 'n': len(d)}


def load_heldout_48_keys(path: Path = team_codec.EXCLUDED_TEAMS_FILE) -> frozenset[str]:
    """Load ranks 51-100 (`ranks51_100`) 48-field SHA-1 keys matching `team_codec.team_48_key`."""
    return team_codec.load_heldout_48_keys(path)


# ---------------------------------------------------------------------------
# Stage 1: Per-epoch unconstrained rule_shares & matched-epoch comparison
# ---------------------------------------------------------------------------

def _index_curves_by_epoch(curves: Sequence[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(row['epoch']): row for row in curves if 'epoch' in row}


def _compact_epoch_row(row: dict[str, Any]) -> dict[str, Any]:
    rs = row.get('rule_shares') or {}
    out: dict[str, Any] = {
        'epoch': int(row['epoch']),
        'step': row.get('step'),
        'val_loss': row.get('val_loss'),
        'val_value_ce': row.get('val_value_ce'),
        'val_pad_ce': row.get('val_pad_ce'),
        'train_loss': row.get('train_loss'),
        'guided_legality_evaluated': bool(row.get('guided_legality_evaluated', False)),
        'illegal_share': row.get('illegal_share'),
        'legal_share': (1.0 - float(row['illegal_share'])) if row.get('illegal_share') is not None else None,
        'unreadable_share': row.get('unreadable_share'),
        'copied_share': row.get('copied_share'),
        'distinct_lineups': row.get('distinct_lineups'),
        'effective_species': row.get('effective_species'),
        'distinct_lineups_legal': row.get('distinct_lineups_legal'),
        'effective_species_legal': row.get('effective_species_legal'),
        'novel_lineup_share': row.get('novel_lineup_share'),
        'novel_legal_lineup_share': row.get('novel_legal_lineup_share'),
        'novel_legal_team_share': row.get('novel_legal_team_share'),
        'distinct_novel_lineups': row.get('distinct_novel_lineups'),
        'distinct_novel_lineups_legal': row.get('distinct_novel_lineups_legal'),
        'mid_slot_pad_rate': row.get('mid_slot_pad_rate'),
        'mean_pad_commit_rank_norm': row.get('mean_pad_commit_rank_norm'),
        'mean_content_commit_rank_norm': row.get('mean_content_commit_rank_norm'),
        'shared_rule_shares': {r: rs.get(r) for r in SHARED_RULES},
        'all_rule_shares': dict(rs),
    }
    if isinstance(row.get('unguided_legality'), dict):
        ung = row['unguided_legality']
        ung_rs = ung.get('rule_shares') or {}
        out['unguided_legality'] = {
            'illegal_share': ung.get('illegal_share'),
            'legal_share': (1.0 - float(ung['illegal_share'])) if ung.get('illegal_share') is not None else None,
            'unreadable_share': ung.get('unreadable_share'),
            'copied_share': ung.get('copied_share'),
            'distinct_lineups': ung.get('distinct_lineups'),
            'effective_species': ung.get('effective_species'),
            'distinct_lineups_legal': ung.get('distinct_lineups_legal'),
            'effective_species_legal': ung.get('effective_species_legal'),
            'novel_lineup_share': ung.get('novel_lineup_share'),
            'novel_legal_lineup_share': ung.get('novel_legal_lineup_share'),
            'novel_legal_team_share': ung.get('novel_legal_team_share'),
            'distinct_novel_lineups': ung.get('distinct_novel_lineups'),
            'distinct_novel_lineups_legal': ung.get('distinct_novel_lineups_legal'),
            'mid_slot_pad_rate': ung.get('mid_slot_pad_rate'),
            'shared_rule_shares': {r: ung_rs.get(r) for r in SHARED_RULES},
            'all_rule_shares': dict(ung_rs),
        }
    return out


def _early_epoch_rule_mean(
    by_epoch: dict[int, dict[str, Any]],
    rules: Sequence[str],
    epochs: Sequence[int] = tuple(range(1, 11)),
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for rule in rules:
        vals = [
            float(rs[rule])
            for ep in epochs
            if ep in by_epoch
            and (rs := ((by_epoch[ep].get('unguided_legality') or {}).get('rule_shares') or {})).get(rule) is not None
        ]
        out[rule] = float(np.mean(vals)) if vals else None
    return out


def summarize_stage1(
    arm_run_jsons: dict[str, dict[str, Any]],
    *,
    matched_epochs: Sequence[int] = edata.MATCHED_EPOCHS,
) -> dict[str, Any]:
    """Compare per-epoch training/validation loss, unconstrained unguided legality, and `rule_shares`."""
    arms_out: dict[str, Any] = {}
    for arm_key, run_data in arm_run_jsons.items():
        curves = list(run_data.get('curves') or ())
        by_ep = _index_curves_by_epoch(curves)
        best_ep = run_data.get('best_epoch')
        final_ep = int(curves[-1]['epoch']) if curves else None
        matched = {str(ep): _compact_epoch_row(by_ep[ep]) for ep in matched_epochs if ep in by_ep}
        arms_out[arm_key] = {
            'reader_name': run_data.get('reader_name', arm_key),
            'guided_legality_mode': run_data.get('guided_legality_mode'),
            'best_epoch': best_ep,
            'best_metric': run_data.get('best_metric', 'val_loss'),
            'best_metric_value': run_data.get('best_metric_value', run_data.get('best_val_loss')),
            'best_selection_key': run_data.get('best_selection_key'),
            'best_illegal_share': run_data.get('best_illegal_share'),
            'best_unreadable_share': run_data.get('best_unreadable_share'),
            'best_errors_per_team': run_data.get('best_errors_per_team'),
            'best_val_loss': run_data.get('best_val_loss'),
            'best_val_loss_epoch': run_data.get('best_val_loss_epoch', best_ep),
            'stopped_epoch': run_data.get('stopped_epoch', final_ep),
            'stop_reason': run_data.get('stop_reason'),
            'minutes': run_data.get('minutes'),
            'n_epochs_logged': len(curves),
            'best_epoch_row': _compact_epoch_row(by_ep[int(best_ep)]) if best_ep is not None and int(best_ep) in by_ep else None,
            'final_epoch_row': _compact_epoch_row(by_ep[final_ep]) if final_ep is not None and final_ep in by_ep else None,
            'matched_epochs': matched,
            'early_ep1_10_gen3_9_rules': _early_epoch_rule_mean(by_ep, GEN3_9_RULES),
            'early_ep1_10_champions_rules': _early_epoch_rule_mean(by_ep, CHAMPIONS_RULES),
        }

    pretrained_vs_random: dict[str, Any] = {}
    if 'enc_mdlm_full_17m' in arms_out and 'enc_mdlm_rand_17m' in arms_out:
        pre = arms_out['enc_mdlm_full_17m']
        rnd = arms_out['enc_mdlm_rand_17m']
        for group_key in ('early_ep1_10_gen3_9_rules', 'early_ep1_10_champions_rules'):
            deltas = {}
            for rule, p_val in pre[group_key].items():
                r_val = rnd[group_key].get(rule)
                deltas[rule] = (p_val - r_val) if (p_val is not None and r_val is not None) else None
            pretrained_vs_random[f'{group_key}_delta_pre_minus_rand'] = deltas

    return {
        'stage': 'stage1_per_epoch_rule_shares',
        'matched_epochs': list(matched_epochs),
        'shared_rules': list(SHARED_RULES),
        'arms': arms_out,
        'pretrained_vs_random_early': pretrained_vs_random,
    }


# ---------------------------------------------------------------------------
# Stage 2: Within-model held-out diffusion bound & 256-candidate legality
# ---------------------------------------------------------------------------

def _resolve_stage2_shuffle_flags(
    ckpt_meta: dict[str, Any],
    shuffle_heldout_order: bool | None,
) -> tuple[bool, bool]:
    if shuffle_heldout_order is not None:
        flag = bool(shuffle_heldout_order)
        return flag, flag
    raw_slots = ckpt_meta.get('val_shuffle_slots')
    raw_moves = ckpt_meta.get('shuffle_moves')
    if raw_slots is None or raw_moves is None:
        raise ValueError(
            'Checkpoint metadata does not record val_shuffle_slots/shuffle_moves (legacy or pre-decision run); '
            'pass --shuffle-heldout-order or --no-shuffle-heldout-order explicitly.'
        )
    return edata.resolve_val_shuffle_flags(bool(raw_slots), bool(raw_moves))


def _extract_diversity_field(primary: dict[str, Any], key: str) -> Any:
    if primary.get(key) is not None:
        return primary[key]
    nested = primary.get('legality')
    if isinstance(nested, dict) and nested.get(key) is not None:
        return nested[key]
    return None


def _diversity_guard_failures(
    eff_sp: float | None,
    dist_lu: int | None,
    eff_sp_legal: float | None,
    dist_lu_legal: int | None,
    *,
    min_effective_species: float,
    min_distinct_lineups: int,
) -> list[str]:
    failures: list[str] = []
    if eff_sp is None or dist_lu is None:
        failures.append('missing diversity metrics (effective_species / distinct_lineups)')
        return failures
    if eff_sp < min_effective_species:
        failures.append(f'effective_species={eff_sp:.2f} < {min_effective_species:.1f}')
    if dist_lu < min_distinct_lineups:
        failures.append(f'distinct_lineups={dist_lu} < {min_distinct_lineups}')
    if eff_sp_legal is not None and eff_sp_legal < min_effective_species:
        failures.append(f'effective_species_legal={eff_sp_legal:.2f} < {min_effective_species:.1f}')
    if dist_lu_legal is not None and dist_lu_legal < min_distinct_lineups:
        failures.append(f'distinct_lineups_legal={dist_lu_legal} < {min_distinct_lineups}')
    return failures


def evaluate_gate_a(
    first_try_legal: dict[str, Any],
    diversity_source: dict[str, Any],
    *,
    min_legal_rate: float = GATE_A_LEGAL_THRESHOLD,
    min_effective_species: float = GATE_A_MIN_EFFECTIVE_SPECIES,
    min_distinct_lineups: int = GATE_A_MIN_DISTINCT_LINEUPS,
) -> dict[str, Any]:
    """Evaluate Gate A: >= 50.0% unconstrained first-try legality AND non-collapsed line-up/species diversity."""
    n_draws = int(first_try_legal.get('n') or 0)
    k_legal = int(first_try_legal.get('k') or 0)
    rate = (k_legal / n_draws) if n_draws > 0 else first_try_legal.get('rate')
    rate_f = None if rate is None else float(rate)

    raw_eff_sp = _extract_diversity_field(diversity_source, 'effective_species')
    raw_dist_lu = _extract_diversity_field(diversity_source, 'distinct_lineups')
    raw_eff_sp_legal = _extract_diversity_field(diversity_source, 'effective_species_legal')
    raw_dist_lu_legal = _extract_diversity_field(diversity_source, 'distinct_lineups_legal')

    eff_sp = None if raw_eff_sp is None else float(raw_eff_sp)
    dist_lu = None if raw_dist_lu is None else int(raw_dist_lu)
    eff_sp_legal = None if raw_eff_sp_legal is None else float(raw_eff_sp_legal)
    dist_lu_legal = None if raw_dist_lu_legal is None else int(raw_dist_lu_legal)

    legality_passed = bool(rate_f is not None and rate_f >= float(min_legal_rate))
    failures: list[str] = []
    if not legality_passed:
        rate_str = f'{rate_f:.1%}' if rate_f is not None else 'n/a'
        failures.append(f'first_try_legal={rate_str} < {min_legal_rate:.0%}')
    div_failures = _diversity_guard_failures(
        eff_sp, dist_lu, eff_sp_legal, dist_lu_legal,
        min_effective_species=float(min_effective_species),
        min_distinct_lineups=int(min_distinct_lineups),
    )
    failures.extend(div_failures)
    diversity_passed = not div_failures
    return {
        'passed': bool(legality_passed and diversity_passed),
        'legality_passed': legality_passed,
        'diversity_passed': diversity_passed,
        'first_try_legal_rate': rate_f,
        'n_draws': n_draws,
        'min_legal_rate': float(min_legal_rate),
        'effective_species': eff_sp,
        'distinct_lineups': dist_lu,
        'effective_species_legal': eff_sp_legal,
        'distinct_lineups_legal': dist_lu_legal,
        'min_effective_species': float(min_effective_species),
        'min_distinct_lineups': int(min_distinct_lineups),
        'failure_reasons': failures,
    }


def _stage2_stream_summary(
    legality: dict[str, Any],
    *,
    ask: float | None,
    guidance: float,
    temperature: float,
    steps: int,
    seed: int,
    decoding_order: str,
) -> dict[str, Any]:
    legal_n = int(legality['legal_count'])
    total_n = int(legality['legality_teams'])
    first_try_ci = wilson_ci(legal_n, total_n)
    return {
        'ask': None if ask is None else float(ask),
        'guidance': float(guidance),
        'temperature': float(temperature),
        'steps': int(steps),
        'seed': int(seed),
        'decoding_order': decoding_order,
        'first_try_legal': first_try_ci,
        'effective_species': legality.get('effective_species'),
        'effective_species_legal': legality.get('effective_species_legal'),
        'distinct_lineups': legality.get('distinct_lineups'),
        'distinct_lineups_legal': legality.get('distinct_lineups_legal'),
        'copied_share': legality.get('copied_share'),
        'top_lineup_share': legality.get('top_lineup_share'),
        'rule_shares': dict(legality.get('rule_shares') or {}),
        'legality': legality,
    }


def _autotune_stage2_batches(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    nats_rows: np.ndarray,
    uncond_w: np.ndarray,
    *,
    objective: eobj.EttinMdlmObjective,
    device: torch.device,
    val_batch: int,
    sample_batch: int,
    n_teams: int,
    ask: float | None,
    guidance: float,
    auto_batch: bool,
    target_vram_frac: float,
    tune_fields: Sequence[str],
) -> tuple[int, int, dict[str, Any] | None]:
    if not (auto_batch and device.type == 'cuda' and tune_fields):
        return val_batch, sample_batch, None
    knobs = etrain.make_cuda_vram_knobs(
        model, batcher, None, None, nats_rows, uncond_w,
        objective=objective, base_val_batch=val_batch, base_legality_batch=sample_batch,
        legality_teams=n_teams,
        legality_ask=STAGE2_LEGALITY_ASK if ask is None else float(ask),
        legality_guidance=guidance, tune_fields=tune_fields,
        include_ema_overhead=False, include_optim_overhead=False,
    )
    report = vram_tune.autotune_cuda_batches(knobs, device=device, target_vram_frac=target_vram_frac)
    vram_autotune = report.to_receipt_dict()
    val_batch = report.batch_for('val_batch')
    sample_batch = report.batch_for('legality_batch')
    if not report.passed:
        print(
            f'[stage2] WARNING: smallest candidate batch exceeded target VRAM ceiling '
            f'({target_vram_frac:.0%}); peak={vram_autotune["peak_vram_pct"]:.1f}% '
            f'(fits: val={vram_autotune["val_batch_fits_target"]}, '
            f'sample={vram_autotune["legality_batch_fits_target"]})',
            file=sys.stderr,
            flush=True,
        )
    return val_batch, sample_batch, vram_autotune


def _sample_stage2_streams(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    validate_fn: Callable[[str], str | None],
    *,
    device: torch.device,
    use_amp: bool,
    n_teams: int,
    unguided_n_teams: int,
    ask: float | None,
    guidance: float,
    temperature: float,
    steps: int,
    seed: int,
    sample_batch: int,
    known_train_keys: set[tuple[tuple[Any, ...], ...]],
    known_train_lineups: set[tuple[str, ...]],
    train_name_lengths: dict[str, dict[str, float]],
    guided_decoding_order: str = esample.DEFAULT_GUIDED_DECODING_ORDER,
    unguided_decoding_order: str = esample.DEFAULT_UNGUIDED_DECODING_ORDER,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    def _eval_stream(
        *,
        stream_n: int,
        stream_ask: float | None,
        stream_guidance: float,
        stream_batch: int,
        decoding_order: str,
    ) -> dict[str, Any]:
        return esample.evaluate_epoch_legality(
            model,
            batcher,
            validate_fn,
            n_teams=stream_n,
            ask=stream_ask,
            guidance=stream_guidance,
            batch_size=stream_batch,
            decoding_order=decoding_order,
            device=device,
            temperature=temperature,
            steps=steps,
            seed=seed,
            use_amp_bf16=use_amp,
            known_train_keys=known_train_keys,
            known_train_lineups=known_train_lineups,
            train_name_lengths=train_name_lengths,
            keep_samples=3,
        )

    guided_leg = _eval_stream(
        stream_n=n_teams,
        stream_ask=ask,
        stream_guidance=guidance,
        stream_batch=sample_batch,
        decoding_order=guided_decoding_order,
    )
    if unguided_n_teams <= 0:
        return guided_leg, None
    if (
        ask is None
        and float(guidance) == 1.0
        and int(unguided_n_teams) == int(n_teams)
        and guided_decoding_order == unguided_decoding_order
    ):
        return guided_leg, guided_leg
    unguided_leg = _eval_stream(
        stream_n=int(unguided_n_teams),
        stream_ask=None,
        stream_guidance=1.0,
        stream_batch=min(sample_batch, int(unguided_n_teams)),
        decoding_order=unguided_decoding_order,
    )
    return guided_leg, unguided_leg


def run_stage2_ettin(
    ckpt_path: Path,
    *,
    table_path: Path,
    device: torch.device,
    use_amp_bf16: bool,
    n_teams: int = STAGE2_LEGALITY_TEAMS,
    unguided_n_teams: int | None = None,
    ask: float | None = STAGE2_LEGALITY_ASK,
    guidance: float = esample.DEFAULT_GUIDANCE,
    temperature: float = esample.DEFAULT_TEMPERATURE,
    steps: int = esample.DEFAULT_STEPS,
    seed: int = STAGE2_LEGALITY_SEED,
    guided_decoding_order: str = esample.DEFAULT_GUIDED_DECODING_ORDER,
    unguided_decoding_order: str = esample.DEFAULT_UNGUIDED_DECODING_ORDER,
    val_batch: int = 32,
    sample_batch: int = 16,
    auto_batch: bool = False,
    target_vram_frac: float = vram_tune.DEFAULT_TARGET_VRAM_FRAC,
    tune_fields: Sequence[str] = ('val_batch', 'legality_batch'),
    shuffle_heldout_order: bool | None = None,
    compile_model: bool = True,
    min_effective_species: float = GATE_A_MIN_EFFECTIVE_SPECIES,
    min_distinct_lineups: int = GATE_A_MIN_DISTINCT_LINEUPS,
    showdown_dir: str | None = None,
    validate_fn: Callable[[str], str | None] | None = None,
    model_and_meta: tuple[torch.nn.Module, dict[str, Any]] | None = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Run Stage 2 on one Ettin checkpoint: 1,024 held-out bound + guided/unguided 256-team legality + Gate A."""
    guided_decoding_order = esample.validate_decoding_order(guided_decoding_order)
    unguided_decoding_order = esample.validate_decoding_order(unguided_decoding_order)
    eff_unguided = int(n_teams) if unguided_n_teams is None else int(unguided_n_teams)
    if eff_unguided < 0:
        raise ValueError(f'unguided_n_teams must be >= 0, got {eff_unguided}')
    model, ckpt_meta = eckpt.load_ema_checkpoint(ckpt_path, device=device) if model_and_meta is None else model_and_meta
    scale = ckpt_meta['scale']
    tok = eckpt.load_tokenizer(scale) if tokenizer is None else tokenizer
    batcher = edata.EttinFastBatcher(tok)
    use_amp = eckpt.resolve_amp_bf16(use_amp_bf16, device)
    objective = eobj.EttinMdlmObjective(batcher, device=device, use_amp_bf16=use_amp)

    nats_rows, nats_sha = edata.load_nats_check_1024()
    if nats_sha != edata.NATS_CHECK_1024_SHA256:
        raise ValueError(f'nats_check_1024 SHA mismatch: {nats_sha} != {edata.NATS_CHECK_1024_SHA256}')

    data = edata.load_214k_npz(table_path)
    if data['sha256'] != edata.EXPECTED_TABLE_SHA256:
        raise ValueError(f'Training table SHA mismatch: {data["sha256"]} != {edata.EXPECTED_TABLE_SHA256}')
    known_train_keys = edata.canonical_team_keys_from_npz(data['train_x'], batcher.vocab)
    known_train_lineups = edata.canonical_lineups_from_npz(data['train_x'], batcher.vocab)
    train_name_lengths = edata.training_name_length_reference(batcher, data['train_x'])
    val_keys = edata.canonical_team_keys_from_npz(data['val_x'], batcher.vocab)
    nats_keys = edata.canonical_team_keys_from_npz(nats_rows, batcher.vocab)
    train_overlap = len(nats_keys & known_train_keys)
    val_overlap = len(nats_keys & val_keys)
    if train_overlap != 0 or val_overlap != 0:
        raise ValueError(
            f'Held-out contamination detected: nats_check overlap train={train_overlap}, val={val_overlap}'
        )

    uncond_w = np.full(len(nats_rows), np.nan, dtype=np.float32)
    val_batch, sample_batch, vram_autotune = _autotune_stage2_batches(
        model, batcher, nats_rows, uncond_w,
        objective=objective, device=device, val_batch=val_batch, sample_batch=sample_batch,
        n_teams=n_teams, ask=ask, guidance=guidance, auto_batch=auto_batch,
        target_vram_frac=target_vram_frac, tune_fields=tune_fields,
    )

    eff_shuffle_slots, eff_shuffle_moves = _resolve_stage2_shuffle_flags(ckpt_meta, shuffle_heldout_order)
    chunk_toks = getattr(objective, 'ce_chunk_tokens', 0)
    compile_info = eckpt.compile_model(
        model,
        device=device,
        enabled=bool(compile_model),
        compile_lm_head_chunk=(isinstance(chunk_toks, int) and chunk_toks > 0),
    )
    owned_val = None
    try:
        t0 = time.perf_counter()
        diffusion_bound = objective.evaluate_val(
            model, nats_rows, uncond_w, batch_size=val_batch, strata_t=edata.VAL_STRATA_T,
            base_seed=20261114, shuffle_slots=eff_shuffle_slots, shuffle_moves=eff_shuffle_moves,
        )
        bound_seconds = round(time.perf_counter() - t0, 3)

        if validate_fn is None:
            from showdown_validator import Validator

            owned_val = Validator(showdown=Path(showdown_dir) if showdown_dir else None)
            validate_fn = owned_val
        legality, unguided_legality = _sample_stage2_streams(
            model, batcher, validate_fn,
            device=device, use_amp=use_amp, n_teams=n_teams, unguided_n_teams=eff_unguided,
            ask=ask, guidance=guidance, temperature=temperature, steps=steps, seed=seed,
            sample_batch=sample_batch, known_train_keys=known_train_keys,
            known_train_lineups=known_train_lineups, train_name_lengths=train_name_lengths,
            guided_decoding_order=guided_decoding_order,
            unguided_decoding_order=unguided_decoding_order,
        )
    finally:
        eckpt.uncompile_model(model)
        if compile_info['compiled'] and hasattr(torch, '_dynamo'):
            torch._dynamo.reset()
        if owned_val is not None:
            owned_val.close()

    guided_block = _stage2_stream_summary(
        legality, ask=ask, guidance=guidance, temperature=temperature, steps=steps, seed=seed,
        decoding_order=guided_decoding_order,
    )
    gate_a = evaluate_gate_a(
        guided_block['first_try_legal'],
        guided_block,
        min_legal_rate=GATE_A_LEGAL_THRESHOLD,
        min_effective_species=min_effective_species,
        min_distinct_lineups=min_distinct_lineups,
    )
    guided_block.update({
        'gate_a_threshold': GATE_A_LEGAL_THRESHOLD,
        'gate_a_min_effective_species': float(min_effective_species),
        'gate_a_min_distinct_lineups': int(min_distinct_lineups),
        'gate_a_diversity_guard': gate_a,
        'gate_a_passed': gate_a['passed'],
    })
    unguided_block = (
        None
        if unguided_legality is None
        else _stage2_stream_summary(
            unguided_legality, ask=None, guidance=1.0, temperature=temperature, steps=steps, seed=seed,
            decoding_order=unguided_decoding_order,
        )
    )

    return {
        'stage': 'stage2_heldout_bound_and_256_legality',
        'checkpoint': ckpt_meta,
        'device': device.type,
        'amp_dtype': 'bfloat16' if use_amp else 'float32',
        'torch_compile': bool(compile_info['compiled']),
        'torch_compile_reason': str(compile_info['reason']),
        'val_batch': int(val_batch),
        'sample_batch': int(sample_batch),
        'vram_autotune': vram_autotune,
        'nats_check_1024': {
            'sha256': nats_sha,
            'n_teams': len(nats_rows),
            'train_overlap': int(train_overlap),
            'val_overlap': int(val_overlap),
            'ask_mode': 'unconditional_n/a',
            'shuffle_slots': bool(eff_shuffle_slots),
            'shuffle_moves': bool(eff_shuffle_moves),
            'cross_model_nats_comparable': False,
            'note': 'Within-model Ettin diffusion bound only; never compare against Net84 exact field nats.',
            'seconds': bound_seconds,
            'metrics': diffusion_bound,
        },
        'unconstrained_256': guided_block,
        'unguided_256': unguided_block,
    }


def run_stage2_net84(
    *,
    n_teams: int = STAGE2_LEGALITY_TEAMS,
    ask: float = STAGE2_LEGALITY_ASK,
    guidance: float = esample.DEFAULT_GUIDANCE,
    seed: int = STAGE2_LEGALITY_SEED,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Matched 256-candidate unconstrained first-try legality for `net84_foul_play_ridge_214k_conf_notables`."""
    sys.path.insert(0, '/tmp/vgc-pilot/src')
    sys.path.insert(0, _SRC_DIR)
    import diffusion84 as M
    import epoch_legality as EL
    import foul_play_ridge_eval as fpe
    import sampler84 as S
    from hps_generate import Validator

    arm = 'net84_foul_play_ridge_214k_conf_notables'
    ck = fpe.checkpoint_path(arm)
    model = M.Model84.load(ck)
    sampler = S.Sampler84(model, 'confidence', tables=False, lookahead=False)
    train_hashes = mcm.load_training_team_hashes(fpe.X.RES / fpe.ARMS[arm]['table'])

    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    rows_list = []
    remaining = int(n_teams)
    while remaining > 0:
        bsz = min(int(batch_size), remaining)
        rows_list.append(sampler.sample(bsz, ask=float(ask), guidance=float(guidance)).cpu().numpy())
        remaining -= bsz
    rows = np.concatenate(rows_list, axis=0)
    rule_arrays = EL.rule_breaks(model, rows)
    rule_shares = {rule: float(arr.mean()) for rule, arr in rule_arrays.items()}

    val = Validator()
    legal_n = 0
    copied_n = 0
    reasons: Counter[str] = Counter()
    try:
        for r in rows:
            paste, slots = model.to_paste(r, repair=False)
            err = val(paste)
            if err is None:
                legal_n += 1
            else:
                reasons[EL.reason(err)] += 1
            if mcm.canonical_hash_from_slots(slots) in train_hashes:
                copied_n += 1
    finally:
        val.close()

    ci = wilson_ci(legal_n, len(rows))
    return {
        'stage': 'stage2_net84_conf_notables_256_legality',
        'arm': arm,
        'reader_name': fpe.ARMS[arm]['reader'],
        'checkpoint_file': ck.name,
        'ask': float(ask),
        'guidance': float(guidance),
        'decoder': 'confidence_no_tables',
        'repair': False,
        'seed': int(seed),
        'seconds': round(time.perf_counter() - t0, 3),
        'first_try_legal': ci,
        'gate_a_threshold': GATE_A_LEGAL_THRESHOLD,
        'gate_a_passed': bool((ci['rate'] or 0.0) >= GATE_A_LEGAL_THRESHOLD),
        'illegal_share': 1.0 - float(ci['rate'] or 0.0),
        'copied_share': copied_n / max(len(rows), 1),
        'rule_shares': rule_shares,
        'rejection_reasons': reasons.most_common(10),
    }


# ---------------------------------------------------------------------------
# Stage 3a: 270-mask Mask Lab held-out infill grid
# ---------------------------------------------------------------------------

def _summarize_mask_lab_bucket(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    legal_n = sum(1 for r in rows if r['legal'])
    sd_n = sum(1 for r in rows if r['showdown_accepts'])
    rec_n = sum(1 for r in rows if r['recovered'])
    counts = ipg.rule_counts(rows)
    shares = {
        rule: (counts[rule]['broken'] / counts[rule]['of']) if counts[rule]['of'] > 0 else None
        for rule in ipg.RULES
    }
    return {
        'n': n,
        'legal': wilson_ci(legal_n, n),
        'showdown_accepts_share': (sd_n / n) if n else None,
        'recovered_share': (rec_n / n) if n else None,
        'mean_copied_visible': float(np.mean([r['copied_visible'] for r in rows])) if n else None,
        'rule_shares': shares,
    }


def summarize_mask_lab_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize 270 Mask Lab rows overall, by task family, by mask size `k`, and by `(family, k)`."""
    by_family: dict[str, list[dict[str, Any]]] = {}
    by_size: dict[int, list[dict[str, Any]]] = {}
    by_family_size: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        fam = str(row['task'])
        k = int(row['k'])
        by_family.setdefault(fam, []).append(row)
        by_size.setdefault(k, []).append(row)
        by_family_size.setdefault(f'{fam}:k={k}', []).append(row)
    return {
        'overall': _summarize_mask_lab_bucket(rows),
        'by_family': {
            fam: {'label': TASK_FAMILY_LABELS.get(fam, fam), **_summarize_mask_lab_bucket(items)}
            for fam, items in sorted(by_family.items())
        },
        'by_size': {
            str(k): _summarize_mask_lab_bucket(items)
            for k, items in sorted(by_size.items())
        },
        'by_family_and_size': {
            key: _summarize_mask_lab_bucket(items)
            for key, items in sorted(by_family_size.items())
        },
    }


def sort_task_moves_alphabetically(task: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a Mask Lab task with each Pokémon's 4 moves sorted alphabetically (matching training)."""
    out = copy.deepcopy(task)
    masked_set = set(out.get('masked_paths') or ())
    new_masked: list[str] = [p for p in (out.get('masked_paths') or ()) if '.moves[' not in p]
    for p_idx, mon in enumerate(out['original']):
        orig_moves = list(mon['moves'])
        order = sorted(range(len(orig_moves)), key=lambda j: (orig_moves[j] == '', orig_moves[j].lower()))
        mon['moves'] = [orig_moves[j] for j in order]
        inv = {old_j: new_j for new_j, old_j in enumerate(order)}
        if out['masked_team'][p_idx] is not None:
            orig_m = list(out['masked_team'][p_idx]['moves'])
            new_m = [None] * len(orig_m)
            for old_j, new_j in inv.items():
                new_m[new_j] = orig_m[old_j]
            out['masked_team'][p_idx]['moves'] = new_m
        for old_j, new_j in inv.items():
            if f'team[{p_idx}].moves[{old_j}]' in masked_set:
                new_masked.append(f'team[{p_idx}].moves[{new_j}]')
    if any('.moves[' in p for p in masked_set):
        out['masked_paths'] = sorted(new_masked)
    return out


class Stage3OrderKwargs(TypedDict):
    """Keyword arguments forwarded to `sample_ettin_mdlm` for Stage 3 decoding orders."""

    decoding_order: str
    fixed_order: list[int] | None
    stage1_local_indices: list[int] | None


def _check_or_write_stage3_meta(
    meta_path: Path,
    expected: Mapping[str, Any],
    *,
    legacy_defaults: Mapping[str, Any] | None = None,
) -> None:
    """Prevent resuming a Stage 3 JSONL directory from a different checkpoint or sampling config."""
    if meta_path.exists():
        prev = json.loads(meta_path.read_text())
        mismatches: dict[str, tuple[Any, Any]] = {}
        for k, v in expected.items():
            if k in prev:
                prev_val = prev[k]
            elif legacy_defaults is not None and k in legacy_defaults:
                prev_val = legacy_defaults[k]
            else:
                prev_val = None
            if prev_val != v:
                mismatches[k] = (prev_val, v)
        if mismatches:
            raise ValueError(f'Stage 3 resume metadata mismatch at {meta_path}: {mismatches}')
    else:
        eckpt.atomic_write_json(meta_path, dict(expected))


def _stage3_order_kwargs(batcher: edata.EttinFastBatcher, decoding_order: str) -> Stage3OrderKwargs:
    """Return `fixed_order` / `stage1_local_indices` for full-canvas Stage 3 infilling."""
    order = esample.validate_decoding_order(decoding_order)
    fixed_order = esample.species_first_local_order(batcher) if order == 'species_first' else None
    stage1_local = (
        esample.species_local_indices(batcher)
        if order in ('species_then_confidence', 'species_then_margin')
        else None
    )
    return {
        'decoding_order': order,
        'fixed_order': fixed_order,
        'stage1_local_indices': stage1_local,
    }


def _fill_one_mask_lab_task(
    model: torch.nn.Module,
    tokenizer: Any,
    batcher: edata.EttinFastBatcher,
    mask_id: int,
    task: dict[str, Any],
    validate: Callable[[str], str | None],
    names: dict[str, frozenset[str]],
    *,
    device: torch.device,
    use_amp_bf16: bool,
    steps: int,
    temperature: float,
    seed: int,
    decoding_order: str = esample.DEFAULT_GUIDED_DECODING_ORDER,
) -> dict[str, Any]:
    built = diffusion_text.in_place_text(
        task, None, tokenizer, edata.TEXT_LIMIT, null_ask=edata.NULL_ASK
    )
    ids, spans, mslots = batcher.infill_canvas(task)
    if [s.path for s in mslots] != [s.path for s in built.slots]:
        raise ValueError(f"{task['id']}: fixed-slot paths do not match in_place_text slots")
    flat_slots = [p for sp in spans for p in sp]
    if not all(ids[p] == mask_id for p in flat_slots) or ids.count(mask_id) != len(flat_slots):
        raise ValueError(f"{task['id']}: mask token positions do not match built slots")

    canvas = torch.tensor([ids], dtype=torch.long, device=device)
    mseed = ipg.mask_seed(seed, str(task['id']))
    gen = torch.Generator(device=device).manual_seed(mseed)
    order_kw = _stage3_order_kwargs(batcher, decoding_order)
    slot_arg = (
        batcher.slot_indices
        if order_kw['fixed_order'] is not None or order_kw['stage1_local_indices'] is not None
        else flat_slots
    )
    res = esample.sample_ettin_mdlm(
        model,
        canvas,
        slot_arg,
        mask_id=mask_id,
        canvas_uncond=None,
        guidance=1.0,
        temperature=temperature,
        steps=steps,
        generator=gen,
        use_amp_bf16=use_amp_bf16,
        **order_kw,
    )
    filled_ids = res.ids[0].cpu().tolist()
    values, dropped = ipg.slot_values(tokenizer, filled_ids, spans)
    verdict = ipg.judge(task, built, values, validate, names)
    copy_info = ipg.copies(task, built, values)
    return {
        'id': str(task['id']),
        'source': str(task['source']),
        'task': str(task['task']),
        'k': int(task['k']),
        'n_mask_tokens': len(flat_slots),
        'steps_run': int(res.steps_run),
        'seed': int(mseed),
        'legal': bool(verdict['legal']),
        'showdown_accepts': bool(verdict['showdown_accepts']),
        'reads_as_team': bool(verdict['reads_as_team']),
        'failed': verdict['failed'],
        'reasons': list(verdict['reasons']),
        'rules': verdict['rules'],
        'recovered': bool(copy_info['recovered']),
        'copied_visible': int(copy_info['copied_visible']),
        'special_dropped': int(dropped),
        'values': list(values),
    }


def run_stage3_mask_lab(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    out_dir: Path,
    device: torch.device,
    use_amp_bf16: bool,
    steps: int = esample.DEFAULT_STEPS,
    temperature: float = esample.DEFAULT_TEMPERATURE,
    seed: int = STAGE3_SEED,
    decoding_order: str = esample.DEFAULT_GUIDED_DECODING_ORDER,
    limit: int | None = None,
    sort_moves: bool = False,
    checkpoint_sha256: str | None = None,
    showdown_dir: str | None = None,
    validate_fn: Callable[[str], str | None] | None = None,
    tasks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the 270-mask Mask Lab held-out infill grid (`ask = n/a`, `guidance = 1.0`, resumable JSONL)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_order = esample.validate_decoding_order(decoding_order)
    meta_expected: dict[str, Any] = {
        'checkpoint_sha256': checkpoint_sha256,
        'steps': int(steps),
        'temperature': float(temperature),
        'seed': int(seed),
        'decoding_order': eff_order,
        'canvas_layout': 'fixed_644_pad',
        'sort_moves': bool(sort_moves),
    }
    _check_or_write_stage3_meta(
        out_dir / 'mask_lab_meta.json',
        meta_expected,
        legacy_defaults={'decoding_order': esample.DEFAULT_GUIDED_DECODING_ORDER},
    )
    fills_path = out_dir / 'mask_lab_270_fills.jsonl'
    raw_tasks = ipg.grid_tasks() if tasks is None else list(tasks)
    all_tasks = [sort_task_moves_alphabetically(t) for t in raw_tasks] if sort_moves else raw_tasks
    if limit is not None:
        all_tasks = all_tasks[: int(limit)]

    done = _load_jsonl_by_id(fills_path)

    names = ipg.vocabulary()
    batcher = edata.EttinFastBatcher(tokenizer)
    mask_id = int(tokenizer.mask_token_id)
    owned_val = None
    if validate_fn is None:
        from showdown_validator import Validator

        owned_val = Validator(showdown=Path(showdown_dir) if showdown_dir else None)
        validate_fn = owned_val

    t0 = time.perf_counter()
    try:
        with fills_path.open('a') as fh:
            for idx, task in enumerate(all_tasks):
                tid = str(task['id'])
                if tid in done:
                    continue
                row = _fill_one_mask_lab_task(
                    model, tokenizer, batcher, mask_id, task, validate_fn, names,
                    device=device, use_amp_bf16=use_amp_bf16, steps=steps, temperature=temperature,
                    seed=seed, decoding_order=eff_order,
                )
                done[tid] = row
                fh.write(json.dumps(row) + '\n')
                fh.flush()
                if (idx + 1) % 30 == 0 or idx + 1 == len(all_tasks):
                    legal_so_far = sum(1 for r in done.values() if r['legal'])
                    print(
                        f'  [stage3 mask-lab] {len(done)}/{len(all_tasks)} done | '
                        f'legal {legal_so_far}/{len(done)} ({legal_so_far / len(done):.1%})',
                        flush=True,
                    )
    finally:
        if owned_val is not None:
            owned_val.close()

    ordered_rows = [done[str(t['id'])] for t in all_tasks if str(t['id']) in done]
    return {
        'n_tasks': len(ordered_rows),
        'ask': edata.NULL_ASK,
        'guidance': 1.0,
        'temperature': float(temperature),
        'steps': int(steps),
        'seed': int(seed),
        'decoding_order': eff_order,
        'sort_moves': bool(sort_moves),
        'canvas_layout': 'fixed_644_pad',
        'seconds': round(time.perf_counter() - t0, 3),
        'fills_jsonl': str(fills_path),
        'summary': summarize_mask_lab_rows(ordered_rows),
    }


# ---------------------------------------------------------------------------
# Stage 3b: Adjacent-vs-distant duplicate species/item infill probe
# ---------------------------------------------------------------------------

def _permute_team_for_pair(
    base_team: mask_paste.Team,
    anchor_orig_idx: int,
    target_orig_idx: int,
    anchor_slot: int,
    target_slot: int,
) -> mask_paste.Team:
    """Place `anchor_orig_idx` at `anchor_slot` and `target_orig_idx` at `target_slot`, preserving other slots."""
    others = [i for i in range(6) if i not in (anchor_orig_idx, target_orig_idx)]
    order: list[int] = [-1] * 6
    order[anchor_slot] = anchor_orig_idx
    order[target_slot] = target_orig_idx
    cursor = 0
    for s in range(6):
        if order[s] == -1:
            order[s] = others[cursor]
            cursor += 1
    out: mask_paste.Team = []
    for new_s, orig_i in enumerate(order):
        mon = copy.deepcopy(base_team[orig_i])
        mon['slot'] = new_s + 1
        out.append(mon)
    return out


def _make_duplicate_probe_task(
    source_id: str,
    permuted_team: mask_paste.Team,
    *,
    probe_mode: str,
    distance_group: str,
    pair_key: str,
    anchor_slot: int,
    target_slot: int,
) -> dict[str, Any]:
    masked_team: list[Any] = copy.deepcopy(permuted_team)
    if probe_mode == 'whole_pokemon':
        masked_team[target_slot] = None
        masked_paths = [f'team[{target_slot}]']
    elif probe_mode == 'single_item':
        masked_team[target_slot]['item'] = None
        masked_paths = [f'team[{target_slot}].item']
    else:
        raise ValueError(f'Unknown probe_mode {probe_mode!r}')
    anchor = permuted_team[anchor_slot]
    return {
        'id': f'dup_{probe_mode}_{pair_key}_{distance_group}_a{anchor_slot}t{target_slot}',
        'pair_key': pair_key,
        'probe_mode': probe_mode,
        'distance_group': distance_group,
        'source': source_id,
        'task': 'pokemon' if probe_mode == 'whole_pokemon' else 'items',
        'k': 1,
        'anchor_slot': anchor_slot,
        'target_slot': target_slot,
        'anchor_species_id': ipg.to_id(anchor['species']),
        'anchor_item_id': ipg.to_id(anchor['item']),
        'masked_paths': masked_paths,
        'masked_team': masked_team,
        'original': permuted_team,
    }


def build_duplicate_probe_tasks(
    base_teams: dict[str, mask_paste.Team],
    *,
    modes: Sequence[str] = ('whole_pokemon', 'single_item'),
) -> list[dict[str, Any]]:
    """Build matched adjacent vs. distant slot-permutation tasks from held-out teams.

    Each pair places the exact same anchor Pokémon and target Pokémon at:
      - `adjacent`: `(anchor=0, target=1)` or `(anchor=4, target=5)` (~100 tokens apart, near `±64` local window)
      - `distant`:  `(anchor=0, target=5)` or `(anchor=4, target=1)` (~350-520 tokens apart, strictly global-only)
    """
    tasks: list[dict[str, Any]] = []
    pair_configs = (
        ('slot1_anchor', (0, 1), (0, 5)),
        ('slot5_anchor', (4, 5), (4, 1)),
    )
    for source_id, team in sorted(base_teams.items()):
        for anchor_i in range(6):
            target_i = (anchor_i + 1) % 6
            for cfg_name, adj_slots, dist_slots in pair_configs:
                for mode in modes:
                    if mode == 'single_item' and not ipg.to_id(team[anchor_i].get('item') or ''):
                        continue
                    pair_key = f'{source_id}_a{anchor_i}_t{target_i}_{cfg_name}'
                    for group_name, (a_slot, t_slot) in (('adjacent', adj_slots), ('distant', dist_slots)):
                        perm = _permute_team_for_pair(team, anchor_i, target_i, a_slot, t_slot)
                        tasks.append(
                            _make_duplicate_probe_task(
                                source_id, perm, probe_mode=mode, distance_group=group_name,
                                pair_key=pair_key, anchor_slot=a_slot, target_slot=t_slot,
                            )
                        )
    return tasks


def _token_distance_fixed_canvas(
    batcher: edata.EttinFastBatcher,
    masked_slots: Sequence[Any],
    anchor_slot: int,
    target_slot: int,
    *,
    probe_mode: str = 'whole_pokemon',
) -> int:
    """Exact token offset on the 644-token fixed-slot canvas from anchor field start to first masked token."""
    anchor_field = 'item' if probe_mode == 'single_item' else 'species'
    anchor_positions = batcher.slot_positions(mon_indices=(anchor_slot,), field=anchor_field)
    if not anchor_positions or not masked_slots:
        return abs(target_slot - anchor_slot) * 99
    return abs(int(masked_slots[0].first_token) - int(anchor_positions[0]))


def _eval_duplicate_probe_task_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    batcher: edata.EttinFastBatcher,
    mask_id: int,
    task: dict[str, Any],
    draw_seeds: Sequence[int],
    validate: Callable[[str], str | None],
    names: dict[str, frozenset[str]],
    base_species_map: dict[str, str],
    *,
    device: torch.device,
    use_amp_bf16: bool,
    steps: int,
    temperature: float,
    decoding_order: str = esample.DEFAULT_GUIDED_DECODING_ORDER,
) -> list[dict[str, Any]]:
    built = diffusion_text.in_place_text(
        task, None, tokenizer, edata.TEXT_LIMIT, null_ask=edata.NULL_ASK
    )
    ids, spans, mslots = batcher.infill_canvas(task)
    if [s.path for s in mslots] != [s.path for s in built.slots]:
        raise ValueError(f"{task['id']}: fixed-slot paths do not match in_place_text slots")
    flat_slots = [p for sp in spans for p in sp]
    tok_dist = _token_distance_fixed_canvas(
        batcher, mslots, task['anchor_slot'], task['target_slot'], probe_mode=str(task['probe_mode'])
    )

    bsz = len(draw_seeds)
    canvas = torch.tensor([ids], dtype=torch.long, device=device).expand(bsz, -1).contiguous()
    mseed = ipg.mask_seed(STAGE3_SEED, str(task['id']))
    gen = torch.Generator(device=device).manual_seed(mseed)
    order_kw = _stage3_order_kwargs(batcher, decoding_order)
    slot_arg = (
        batcher.slot_indices
        if order_kw['fixed_order'] is not None or order_kw['stage1_local_indices'] is not None
        else flat_slots
    )
    res = esample.sample_ettin_mdlm(
        model, canvas, slot_arg, mask_id=mask_id, canvas_uncond=None,
        guidance=1.0, temperature=temperature, steps=steps, generator=gen, use_amp_bf16=use_amp_bf16,
        **order_kw,
    )
    anchor_sp_base = base_species_map.get(task['anchor_species_id'], task['anchor_species_id'])
    anchor_it = task['anchor_item_id']
    rows: list[dict[str, Any]] = []
    for idx, ds in enumerate(draw_seeds):
        filled_ids = res.ids[idx].cpu().tolist()
        values, _ = ipg.slot_values(tokenizer, filled_ids, spans)
        verdict = ipg.judge(task, built, values, validate, names)
        dup_anchor_species = False
        dup_anchor_item = False
        if verdict.get('team') is not None:
            filled_mon = verdict['team'][task['target_slot']]
            sp_id = ipg.to_id(filled_mon.get('species') or '')
            it_id = ipg.to_id(filled_mon.get('item') or '')
            dup_anchor_species = bool(sp_id and base_species_map.get(sp_id, sp_id) == anchor_sp_base)
            dup_anchor_item = bool(anchor_it and it_id == anchor_it)
        rules = verdict.get('rules') or {}
        rows.append({
            'id': f"{task['id']}_d{ds}",
            'pair_key': task['pair_key'],
            'probe_mode': task['probe_mode'],
            'distance_group': task['distance_group'],
            'draw_seed': int(ds),
            'anchor_slot': int(task['anchor_slot']),
            'target_slot': int(task['target_slot']),
            'token_distance': int(tok_dist),
            'legal': bool(verdict['legal']),
            'reads_as_team': bool(verdict['reads_as_team']),
            'dup_anchor_species': bool(dup_anchor_species),
            'dup_anchor_item': bool(dup_anchor_item),
            'any_species_clause_broken': bool(rules.get('species used more than once')),
            'any_item_clause_broken': bool(rules.get('item used more than once')),
        })
    return rows


def summarize_duplicate_probe(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize adjacent vs. distant duplicate infill probe with paired bootstrap 95% CIs."""
    out: dict[str, Any] = {}
    modes = sorted({str(r['probe_mode']) for r in rows})
    for mode in modes:
        mode_rows = [r for r in rows if r['probe_mode'] == mode]
        by_group = {g: [r for r in mode_rows if r['distance_group'] == g] for g in ('adjacent', 'distant')}
        group_stats = {}
        for g, items in by_group.items():
            n = len(items)
            group_stats[g] = {
                'n': n,
                'mean_token_distance': float(np.mean([r['token_distance'] for r in items])) if n else None,
                'legal': wilson_ci(sum(1 for r in items if r['legal']), n),
                'dup_anchor_species': wilson_ci(sum(1 for r in items if r['dup_anchor_species']), n),
                'dup_anchor_item': wilson_ci(sum(1 for r in items if r['dup_anchor_item']), n),
                'any_species_clause_broken': wilson_ci(sum(1 for r in items if r['any_species_clause_broken']), n),
                'any_item_clause_broken': wilson_ci(sum(1 for r in items if r['any_item_clause_broken']), n),
            }
        # Match by (pair_key, draw_seed) for paired bootstrap CI of distant - adjacent
        adj_map = {(r['pair_key'], r['draw_seed']): r for r in by_group['adjacent']}
        dist_map = {(r['pair_key'], r['draw_seed']): r for r in by_group['distant']}
        shared_keys = sorted(set(adj_map) & set(dist_map))
        paired_gaps = {}
        for metric in ('dup_anchor_species', 'dup_anchor_item', 'any_species_clause_broken', 'any_item_clause_broken', 'legal'):
            paired_gaps[f'{metric}_distant_minus_adjacent'] = paired_diff_bootstrap(
                [float(dist_map[k][metric]) for k in shared_keys],
                [float(adj_map[k][metric]) for k in shared_keys],
            )
        out[mode] = {'groups': group_stats, 'paired_distant_minus_adjacent': paired_gaps}
    return out


def _load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                rec = json.loads(line)
                out[str(rec['id'])] = rec
            except json.JSONDecodeError:
                continue
    return out


def _default_heldout_base_teams() -> dict[str, mask_paste.Team]:
    base_teams: dict[str, mask_paste.Team] = {}
    for t in ipg.grid_tasks():
        base_teams.setdefault(str(t['source']), t['original'])
    return base_teams


def run_stage3_duplicate_probe(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    out_dir: Path,
    device: torch.device,
    use_amp_bf16: bool,
    steps: int = esample.DEFAULT_STEPS,
    temperature: float = esample.DEFAULT_TEMPERATURE,
    draw_seeds: Sequence[int] = STAGE3_PROBE_SEEDS,
    probe_limit: int | None = None,
    sort_moves: bool = False,
    decoding_order: str = esample.DEFAULT_GUIDED_DECODING_ORDER,
    checkpoint_sha256: str | None = None,
    showdown_dir: str | None = None,
    validate_fn: Callable[[str], str | None] | None = None,
    base_teams: dict[str, mask_paste.Team] | None = None,
) -> dict[str, Any]:
    """Run the adjacent-vs-distant duplicate species/item infill probe across held-out teams."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_order = esample.validate_decoding_order(decoding_order)
    dup_meta: dict[str, Any] = {
        'checkpoint_sha256': checkpoint_sha256,
        'steps': int(steps),
        'temperature': float(temperature),
        'n_draw_seeds': len(draw_seeds),
        'decoding_order': eff_order,
        'canvas_layout': 'fixed_644_pad',
        'sort_moves': bool(sort_moves),
    }
    _check_or_write_stage3_meta(
        out_dir / 'duplicate_probe_meta.json',
        dup_meta,
        legacy_defaults={'decoding_order': esample.DEFAULT_GUIDED_DECODING_ORDER},
    )
    probe_path = out_dir / 'duplicate_probe_fills.jsonl'
    raw_probe = build_duplicate_probe_tasks(_default_heldout_base_teams() if base_teams is None else base_teams)
    probe_tasks = [sort_task_moves_alphabetically(t) for t in raw_probe] if sort_moves else raw_probe
    if probe_limit is not None:
        probe_tasks = probe_tasks[: int(probe_limit)]
    done = _load_jsonl_by_id(probe_path)

    names = ipg.vocabulary()
    _, base_species_map = ipg.dex()
    batcher = edata.EttinFastBatcher(tokenizer)
    mask_id = int(tokenizer.mask_token_id)
    owned_val = None
    if validate_fn is None:
        from showdown_validator import Validator

        owned_val = Validator(showdown=Path(showdown_dir) if showdown_dir else None)
        validate_fn = owned_val

    t0 = time.perf_counter()
    total_draws = len(probe_tasks) * len(draw_seeds)
    try:
        with probe_path.open('a') as fh:
            for task in probe_tasks:
                rids = [f"{task['id']}_d{ds}" for ds in draw_seeds]
                if all(r in done for r in rids):
                    continue
                batch_rows = _eval_duplicate_probe_task_batch(
                    model, tokenizer, batcher, mask_id, task, draw_seeds, validate_fn, names, base_species_map,
                    device=device, use_amp_bf16=use_amp_bf16, steps=steps, temperature=temperature,
                    decoding_order=eff_order,
                )
                for row in batch_rows:
                    if row['id'] not in done:
                        done[row['id']] = row
                        fh.write(json.dumps(row) + '\n')
                fh.flush()
    finally:
        if owned_val is not None:
            owned_val.close()

    ordered = [done[f"{t['id']}_d{ds}"] for t in probe_tasks for ds in draw_seeds if f"{t['id']}_d{ds}" in done]
    return {
        'n_draws': len(ordered),
        'expected_draws': total_draws,
        'draw_seeds': list(draw_seeds),
        'decoding_order': eff_order,
        'seconds': round(time.perf_counter() - t0, 3),
        'fills_jsonl': str(probe_path),
        'summary': summarize_duplicate_probe(ordered),
    }


# ---------------------------------------------------------------------------
# Stage 4 & Stage 5: Sampling (Gate A enforced, 8x redraw cap, held-out filtered)
# ---------------------------------------------------------------------------

def check_gate_a(
    stage2_json_path: Path | None,
    *,
    expected_checkpoint_sha256: str | None = None,
    min_teams: int = STAGE2_LEGALITY_TEAMS,
    min_effective_species: float = GATE_A_MIN_EFFECTIVE_SPECIES,
    min_distinct_lineups: int = GATE_A_MIN_DISTINCT_LINEUPS,
    ignore_gate: bool = False,
) -> dict[str, Any]:
    """Verify Gate A (`>= 50.0%` unconstrained first-try legality AND non-collapsed diversity) before battle stages."""
    if stage2_json_path is None:
        if ignore_gate:
            return {'checked': False, 'gate_a_passed': False, 'override': True}
        raise ValueError(
            'Stage 4/5 requires --stage2-json to enforce Gate A (>= 50% first-try legality + non-collapsed diversity)'
        )
    receipt = json.loads(stage2_json_path.read_text())
    receipt_sha = (receipt.get('checkpoint') or {}).get('checkpoint_sha256')
    if expected_checkpoint_sha256 and receipt_sha != expected_checkpoint_sha256 and not ignore_gate:
        raise ValueError(
            f'Gate A receipt checkpoint SHA mismatch on {stage2_json_path}: '
            f'{receipt_sha!r} != {expected_checkpoint_sha256!r}'
        )
    u256 = receipt.get('unconstrained_256') or {}
    ftl = u256.get('first_try_legal') or {}
    verdict = evaluate_gate_a(
        ftl,
        u256,
        min_legal_rate=GATE_A_LEGAL_THRESHOLD,
        min_effective_species=min_effective_species,
        min_distinct_lineups=min_distinct_lineups,
    )
    n_draws = int(verdict['n_draws'])
    if n_draws < int(min_teams) and not ignore_gate:
        raise RuntimeError(
            f'Gate A receipt has too few draws ({n_draws} < {min_teams}) on {stage2_json_path}'
        )
    passed = bool(verdict['passed'] and n_draws >= int(min_teams))
    if not passed and not ignore_gate:
        reasons = '; '.join(verdict['failure_reasons']) or 'Gate A criteria not met'
        raise RuntimeError(
            f'Gate A FAILED ({reasons}) on {stage2_json_path}; '
            'contract stops this checkpoint after Stage 3.'
        )
    return {
        'checked': True,
        'first_try_legal_rate': verdict['first_try_legal_rate'],
        'n_draws': n_draws,
        'effective_species': verdict['effective_species'],
        'distinct_lineups': verdict['distinct_lineups'],
        'effective_species_legal': verdict['effective_species_legal'],
        'distinct_lineups_legal': verdict['distinct_lineups_legal'],
        'legality_passed': verdict['legality_passed'],
        'diversity_passed': verdict['diversity_passed'],
        'failure_reasons': list(verdict['failure_reasons']),
        'checkpoint_sha256': receipt_sha,
        'gate_a_passed': passed,
        'override': bool(ignore_gate and not passed),
    }


def _grid_cell_order_kwargs(decoding_order: str, batcher: edata.EttinFastBatcher) -> dict[str, Any]:
    order = esample.validate_decoding_order(decoding_order)
    kwargs: dict[str, Any] = {'decoding_order': order}
    if order == 'species_first':
        kwargs['fixed_order'] = esample.species_first_local_order(batcher)
    elif order in ('species_then_confidence', 'species_then_margin'):
        kwargs['stage1_local_indices'] = esample.species_local_indices(batcher)
    return kwargs


def _parse_ask_spec_item(item: int | str | tuple[str, float]) -> tuple[str, int | None, float]:
    if isinstance(item, tuple):
        label, val = item
        return str(label), None, float(val)
    if isinstance(item, int):
        return f'a{item:02d}of24', item, item / 24.0
    raw = str(item).strip()
    if '/' in raw:
        num_s, den_s = raw.split('/', 1)
        num, den = int(num_s), int(den_s)
        if den == 24:
            return f'a{num:02d}of24', num, num / 24.0
        return f'a{num}of{den}', None, num / den
    val = float(raw)
    tag = 'a' + f'{val:.3f}'.rstrip('0').rstrip('.').replace('.', 'p')
    return tag, None, val


def _parse_grid_ask_list(raw: str) -> tuple[str, ...]:
    items = tuple(tok.strip() for tok in raw.split(',') if tok.strip())
    if not items:
        raise ValueError('--asks must list at least one ask value')
    return items


def draw_ettin_cell(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    validate: Callable[[str], str | None],
    heldout_keys: frozenset[str],
    *,
    ask: float,
    seed: int,
    keep: int,
    max_tries: int,
    batch_size: int,
    device: torch.device,
    use_amp_bf16: bool,
    guidance: float = esample.DEFAULT_GUIDANCE,
    temperature: float = esample.DEFAULT_TEMPERATURE,
    steps: int = esample.DEFAULT_STEPS,
    decoding_order: str = esample.DEFAULT_GUIDED_DECODING_ORDER,
) -> tuple[list[str], list[list[tuple[str, dict[str, int]]]], dict[str, Any]]:
    """Draw up to `keep` Showdown-legal, non-held-out teams within `max_tries` (8x redraw cap)."""
    order_kwargs = _grid_cell_order_kwargs(decoding_order, batcher)
    blank_task = edata.make_blank_all6_task()
    built = diffusion_text.in_place_text(
        blank_task, float(ask), batcher.tokenizer, edata.TEXT_LIMIT, null_ask=batcher.null_ask
    )
    names = ipg.vocabulary()
    cond_row = torch.from_numpy(batcher.blank_canvas_ids(float(ask))).to(device=device)
    uncond_row = (
        torch.from_numpy(batcher.blank_canvas_ids(None)).to(device=device)
        if float(guidance) != 1.0
        else None
    )

    kept_pastes: list[str] = []
    kept_stats: list[list[tuple[str, dict[str, int]]]] = []
    tried = 0
    rejected = 0
    heldout_dropped = 0
    reasons: Counter[str] = Counter()
    gen = torch.Generator(device=device).manual_seed(int(seed))

    while len(kept_pastes) < keep and tried < max_tries:
        bsz = min(int(batch_size), int(max_tries - tried))
        res = esample.sample_ettin_mdlm(
            model,
            cond_row.unsqueeze(0).expand(bsz, -1),
            batcher.slot_indices,
            mask_id=batcher.mask_id,
            canvas_uncond=None if uncond_row is None else uncond_row.unsqueeze(0).expand(bsz, -1),
            guidance=guidance,
            temperature=temperature,
            steps=steps,
            generator=gen,
            use_amp_bf16=use_amp_bf16,
            **order_kwargs,
        )
        verdicts = esample.decode_and_judge_samples(
            res.ids.cpu().numpy(), built, blank_task, batcher.tokenizer, validate, regmb_names=names,
        )
        for v in verdicts:
            tried += 1
            if not v['legal'] or v.get('team') is None:
                rejected += 1
                for r in v.get('reasons') or ['rejected']:
                    reasons[str(r)] += 1
            elif team_codec.team_48_key(v['team']) in heldout_keys:
                heldout_dropped += 1
            else:
                team = v['team']
                kept_pastes.append(team_codec.team_paste(team))
                kept_stats.append([(str(m['species']), dict(m['statPoints'])) for m in team])
            if len(kept_pastes) >= keep or tried >= max_tries:
                break

    counts = {
        'tried': int(tried),
        'rejected': int(rejected),
        'heldout_dropped': int(heldout_dropped),
        'kept': len(kept_pastes),
        'legal': (tried - rejected) / max(tried, 1),
        'drafts_per_legal_team': (tried / len(kept_pastes)) if kept_pastes else None,
        'cap_hit': bool(len(kept_pastes) < keep and tried >= max_tries),
        'reasons': reasons.most_common(10),
    }
    return kept_pastes, kept_stats, counts


def run_ettin_grid_sample(
    ckpt_path: Path,
    *,
    arm_key: str,
    stage_name: str,
    asks: Sequence[int | str | tuple[str, float]],
    seeds: Sequence[int],
    keep: int,
    max_tries: int,
    state_path: Path,
    device: torch.device,
    use_amp_bf16: bool,
    batch_size: int = 32,
    steps: int = esample.DEFAULT_STEPS,
    guidance: float = esample.DEFAULT_GUIDANCE,
    temperature: float = esample.DEFAULT_TEMPERATURE,
    decoding_order: str = esample.DEFAULT_GUIDED_DECODING_ORDER,
    stage2_json: Path | None = None,
    ignore_gate: bool = False,
    showdown_dir: str | None = None,
) -> dict[str, Any]:
    """Resumably sample Stage 4 (8-ask) or Stage 5 (23-ask) legal candidates for one Ettin checkpoint."""
    decoding_order = esample.validate_decoding_order(decoding_order)
    model, ckpt_meta = eckpt.load_ema_checkpoint(ckpt_path, device=device)
    gate_info = check_gate_a(
        stage2_json,
        expected_checkpoint_sha256=ckpt_meta['checkpoint_sha256'],
        ignore_gate=ignore_gate,
    )
    tok = eckpt.load_tokenizer(ckpt_meta['scale'])
    batcher = edata.EttinFastBatcher(tok)
    use_amp = eckpt.resolve_amp_bf16(use_amp_bf16, device)
    heldout_keys = load_heldout_48_keys()

    state = json.loads(state_path.read_text()) if state_path.exists() else {'arms': {}, 'cells': {}}
    prev = state['arms'].get(arm_key)
    if prev:
        if prev.get('checkpoint_sha256') not in (None, ckpt_meta['checkpoint_sha256']):
            raise SystemExit(f'{arm_key}: {state_path} already holds teams from a different checkpoint SHA')
        expected_cfg = {
            'keep': int(keep),
            'max_tries': int(max_tries),
            'guidance': float(guidance),
            'temperature': float(temperature),
            'steps': int(steps),
            'decoding_order': decoding_order,
        }
        cfg_mismatch = {k: (prev.get(k), v) for k, v in expected_cfg.items() if prev.get(k) not in (None, v)}
        if cfg_mismatch:
            raise SystemExit(f'{arm_key}: {state_path} sampling config mismatch on resume: {cfg_mismatch}')
    seed0 = int(prev['seed0']) if prev and prev.get('seed0') else int(
        hashlib.sha256(f'{stage_name}:{arm_key}'.encode()).hexdigest()[:8], 16
    ) % 100_000
    state['arms'][arm_key] = {
        'arm': arm_key,
        'reader_name': etrain.reader_run_name(ckpt_meta['scale'], ckpt_meta['init_mode'], arm_key),
        'stage': stage_name,
        **ckpt_meta,
        'seed0': seed0,
        'asks': list(asks),
        'seeds': list(seeds),
        'keep': int(keep),
        'max_tries': int(max_tries),
        'guidance': float(guidance),
        'temperature': float(temperature),
        'steps': int(steps),
        'decoding_order': decoding_order,
        'gate_a': gate_info,
    }
    eckpt.atomic_write_json(state_path, state)

    from showdown_validator import Validator

    val = Validator(showdown=Path(showdown_dir) if showdown_dir else None)
    try:
        for s in seeds:
            for item in asks:
                ask_tag, num, ask_val = _parse_ask_spec_item(item)
                tag = f'{arm_key}_{ask_tag}_s{s}'
                if tag in state['cells']:
                    continue
                t0 = time.perf_counter()
                seed_key = num if num is not None else round(ask_val * 1000)
                cell_seed = seed0 * 1000 + seed_key * 10 + s
                pastes, stats, counts = draw_ettin_cell(
                    model, batcher, val, heldout_keys,
                    ask=ask_val, seed=cell_seed, keep=keep, max_tries=max_tries,
                    batch_size=batch_size, device=device, use_amp_bf16=use_amp,
                    guidance=guidance, temperature=temperature, steps=steps,
                    decoding_order=decoding_order,
                )
                state['cells'][tag] = {
                    'arm': arm_key,
                    'numerator': num,
                    'ask_tag': ask_tag,
                    'ask': float(ask_val),
                    'seed': int(s),
                    'cell_seed': int(cell_seed),
                    'decoding_order': decoding_order,
                    **counts,
                    'pastes': pastes,
                    'stat_points': stats,
                }
                eckpt.atomic_write_json(state_path, state)
                print(
                    f'  [{stage_name}] {tag:34s} kept {len(pastes):2d}/{keep} | '
                    f'legal {counts["legal"]:5.1%} | cap_hit={counts["cap_hit"]} ({time.perf_counter() - t0:.1f}s)',
                    flush=True,
                )
    finally:
        val.close()
    return state


def run_ettin_grid_battle(
    *,
    arm_key: str,
    stage_name: str,
    state_path: Path,
    table_path: Path,
    policy: str,
    workers: int = 8,
    shared_db: bool = True,
    private_db_path: Path | None = None,
) -> dict[str, Any]:
    """Battle sampled Ettin candidates in shared `matchup_regmb.sqlite` with full cache/copy instrumentation."""
    sys.path.insert(0, '/tmp/vgc-pilot/src')
    sys.path.insert(0, _SRC_DIR)
    import matchup_db as MDB

    if MDB.SLOT_ORDER != 'shuffled':
        raise SystemExit(f'VGC_SLOT_ORDER={MDB.SLOT_ORDER}: evaluation battles must shuffle slots')

    state = json.loads(state_path.read_text())
    target_db = MDB.DEFAULT_DB if shared_db else Path(private_db_path or state_path.with_suffix('.sqlite'))
    training_hashes = mcm.load_training_team_hashes(table_path)
    origin_ns = 'ettin_fp' if policy == 'foulplay' else 'ettin_bc'
    arm_prefixes = (f'ettin_fp:{arm_key}_', f'ettin_bc:{arm_key}_')

    incomplete_tags: list[str] = []
    with contextlib.closing(MDB.connect(target_db)) as con:
        runner = None
        policy_id: int | None = None
        if policy == 'foulplay':
            import rust_matchup_runner as RMR

            runner = RMR.RustMatchupRunner(
                policy='rust_foulplay_det', samples=1, workers=workers, flush_every=100,
                evidence_root=state_path.parent / f'evidence_{stage_name}',
            )
            policy_id = int(runner.register(con))

        ordered_tags = sorted(t for t, c in state['cells'].items() if c['arm'] == arm_key)
        for tag in ordered_tags:
            cell = state['cells'][tag]
            if mcm.cell_scored_for_db(cell, target_db, shared_db):
                continue
            pastes = list(cell.get('pastes') or ())
            if not pastes:
                cell['y'] = []
                cell['battles'] = 0
                cell['team_ids'] = []
                cell['battle_db'] = str(target_db)
                eckpt.atomic_write_json(state_path, state)
                continue

            t0 = time.perf_counter()
            if 'cache_plan' not in cell:
                cell['cache_plan'] = mcm.plan_pastes_cache_metrics(
                    con, pastes, per_cell=1, origin=f'{origin_ns}:{tag}',
                    arm_origin_prefix=arm_prefixes, policy_id=policy_id, training_hashes=training_hashes,
                )
                eckpt.atomic_write_json(state_path, state)
            scores, cmetrics = mcm.score_pastes_instrumented(
                con, pastes, per_cell=1, seed=int(cell.get('cell_seed', cell['seed'])),
                origin=f'{origin_ns}:{tag}', arm_origin_prefix=arm_prefixes,
                policy_id=policy_id, runner=runner, training_hashes=training_hashes,
                pre_battle_plan=cell['cache_plan'],
            )
            ok = all(s['score'] is not None and s['coverage'] == s['columns'] and s['battles'] >= s['columns'] for s in scores)
            if not ok:
                incomplete_tags.append(tag)
                print(f'  [{stage_name}] {tag} INCOMPLETE; left for resume', flush=True)
                continue
            cell['y'] = [float(s['score']) for s in scores]
            cell['battles'] = int(sum(s['battles'] for s in scores))
            cell['team_ids'] = [int(s['team_id']) for s in scores]
            cell['cache_metrics'] = cmetrics
            cell.pop('cache_plan', None)
            cell['battle_db'] = str(target_db)
            eckpt.atomic_write_json(state_path, state)
            print(
                f'  [{stage_name}] {tag:34s} win {np.mean(cell["y"]):.3f} ({cell["battles"]} battles, '
                f'cache {cmetrics["db_cache_hit_rate"]:.1%}, {(time.perf_counter() - t0) / 60:.1f} min)',
                flush=True,
            )
    if incomplete_tags:
        raise SystemExit(f'[{stage_name}] {len(incomplete_tags)} cell(s) incomplete: {incomplete_tags}')
    return state


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cmd_stage1(args: argparse.Namespace) -> None:
    runs: dict[str, dict[str, Any]] = {}
    for spec in args.run:
        key, path_s = spec.split('=', 1)
        runs[key] = json.loads(Path(path_s).read_text())
    summary = summarize_stage1(runs)
    eckpt.atomic_write_json(Path(args.out), summary)
    print(f'STAGE1_DONE -> {args.out}', flush=True)


def _format_stage2_stream_line(label: str, block: dict[str, Any]) -> str:
    rate = block['first_try_legal']['rate']
    rate_s = f'{rate:.1%}' if rate is not None else 'n/a'
    eff_sp = block.get('effective_species')
    eff_s = f'{float(eff_sp):.1f}' if eff_sp is not None else 'n/a'
    lu = block.get('distinct_lineups')
    n = block['first_try_legal']['n']
    copied = block.get('copied_share')
    copied_s = f'{float(copied):.1%}' if copied is not None else 'n/a'
    return f'{label}_legal={rate_s} (eff_sp={eff_s}, lu={lu}/{n}, copied={copied_s})'


def _cmd_stage2(args: argparse.Namespace) -> None:
    device = eckpt.resolve_device(args.device)
    auto_batch, tune_fields = vram_tune.resolve_auto_batch(
        args.auto_batch,
        device=device,
        batch_args={'val_batch': int(args.val_batch), 'legality_batch': int(args.sample_batch)},
    )
    res = run_stage2_ettin(
        Path(args.checkpoint),
        table_path=Path(args.table),
        device=device,
        use_amp_bf16=bool(args.amp_bf16),
        n_teams=int(args.n_teams),
        unguided_n_teams=args.unguided_teams,
        ask=args.ask,
        guidance=float(args.guidance),
        temperature=float(args.temperature),
        steps=int(args.steps),
        guided_decoding_order=str(args.guided_decoding_order),
        unguided_decoding_order=str(args.unguided_decoding_order),
        val_batch=int(args.val_batch) if int(args.val_batch) > 0 else etrain.DEFAULT_VAL_BATCH,
        sample_batch=int(args.sample_batch) if int(args.sample_batch) > 0 else etrain.DEFAULT_LEGALITY_BATCH,
        auto_batch=auto_batch,
        target_vram_frac=float(args.target_vram_frac),
        tune_fields=tune_fields,
        shuffle_heldout_order=args.shuffle_heldout_order,
        compile_model=bool(args.compile_model),
        showdown_dir=args.showdown_dir,
    )
    eckpt.atomic_write_json(Path(args.out), res)
    u = res['unconstrained_256']
    ung = res.get('unguided_256')
    b = res['nats_check_1024']['metrics']
    ung_part = f' | {_format_stage2_stream_line("unguided", ung)}' if isinstance(ung, dict) else ''
    print(
        f"STAGE2_DONE | bound_loss={b['loss']:.4f} (val_ce={b['value_ce']:.3f}, pad_ce={b['pad_ce']:.3f}) | "
        f"{_format_stage2_stream_line('guided', u)}{ung_part} | gate_a={u['gate_a_passed']}",
        flush=True,
    )


def _cmd_stage2_net84(args: argparse.Namespace) -> None:
    res = run_stage2_net84(n_teams=int(args.n_teams), batch_size=int(args.sample_batch))
    eckpt.atomic_write_json(Path(args.out), res)
    print(
        f"STAGE2_NET84_DONE | first_try_legal={res['first_try_legal']['rate']:.1%} | "
        f"gate_a={res['gate_a_passed']} | copied={res['copied_share']:.2%}",
        flush=True,
    )


def _cmd_stage3(args: argparse.Namespace) -> None:
    device = eckpt.resolve_device(args.device)
    model, ckpt_meta = eckpt.load_ema_checkpoint(Path(args.checkpoint), device=device)
    tok = eckpt.load_tokenizer(ckpt_meta['scale'])
    use_amp = eckpt.resolve_amp_bf16(bool(args.amp_bf16), device)
    out_dir = Path(args.out_dir)
    ml = run_stage3_mask_lab(
        model, tok, out_dir=out_dir, device=device, use_amp_bf16=use_amp,
        limit=args.limit, sort_moves=bool(args.sort_moves), decoding_order=args.decoding_order,
        checkpoint_sha256=ckpt_meta['checkpoint_sha256'], showdown_dir=args.showdown_dir,
    )
    probe = run_stage3_duplicate_probe(
        model, tok, out_dir=out_dir, device=device, use_amp_bf16=use_amp,
        draw_seeds=tuple(range(int(args.probe_draws))), probe_limit=args.probe_limit,
        sort_moves=bool(args.sort_moves), decoding_order=args.decoding_order,
        checkpoint_sha256=ckpt_meta['checkpoint_sha256'], showdown_dir=args.showdown_dir,
    )
    payload = {
        'stage': 'stage3_mask_lab_and_duplicate_probe',
        'checkpoint': ckpt_meta,
        'device': device.type,
        'amp_dtype': 'bfloat16' if use_amp else 'float32',
        'mask_lab_270': ml,
        'duplicate_probe': probe,
    }
    eckpt.atomic_write_json(out_dir / 'stage3_summary.json', payload)
    print(
        f"STAGE3_DONE | mask_lab_270 legal={ml['summary']['overall']['legal']['rate']:.1%} | "
        f"probe_draws={probe['n_draws']}",
        flush=True,
    )


def _resolve_grid_sample_args(
    args: argparse.Namespace,
    *,
    default_asks: tuple[int, ...],
    smoke_asks: tuple[int, ...],
    default_keep: int,
    smoke_keep: int,
    default_max_tries: int,
    smoke_max_tries: int,
) -> tuple[Sequence[int | str], tuple[int, ...], int, int]:
    asks: Sequence[int | str] = (
        _parse_grid_ask_list(args.asks) if args.asks else (smoke_asks if args.smoke else default_asks)
    )
    seeds = (
        tuple(int(tok.strip()) for tok in args.seeds.split(',') if tok.strip())
        if args.seeds
        else ((1,) if args.smoke else DEFAULT_SEEDS)
    )
    keep = int(args.keep) if args.keep is not None else (smoke_keep if args.smoke else default_keep)
    max_tries = max(keep * 8, 16) if args.keep is not None else (smoke_max_tries if args.smoke else default_max_tries)
    return asks, seeds, keep, max_tries


def _cmd_stage4_sample(args: argparse.Namespace) -> None:
    device = eckpt.resolve_device(args.device)
    asks, seeds, keep, max_tries = _resolve_grid_sample_args(
        args,
        default_asks=STAGE4_ASKS,
        smoke_asks=(4, 12),
        default_keep=STAGE4_KEEP,
        smoke_keep=2,
        default_max_tries=STAGE4_MAX_TRIES,
        smoke_max_tries=16,
    )
    run_ettin_grid_sample(
        Path(args.checkpoint), arm_key=args.arm, stage_name='stage4_foul_play',
        asks=asks, seeds=seeds, keep=keep, max_tries=max_tries,
        state_path=Path(args.state), device=device, use_amp_bf16=bool(args.amp_bf16),
        batch_size=int(args.sample_batch),
        steps=int(args.steps), guidance=float(args.guidance), temperature=float(args.temperature),
        decoding_order=str(args.decoding_order),
        stage2_json=Path(args.stage2_json) if args.stage2_json else None,
        ignore_gate=bool(args.ignore_gate), showdown_dir=args.showdown_dir,
    )
    print('STAGE4_SAMPLE_DONE', flush=True)


def _cmd_stage4_battle(args: argparse.Namespace) -> None:
    run_ettin_grid_battle(
        arm_key=args.arm, stage_name='stage4_foul_play', state_path=Path(args.state),
        table_path=Path(args.table), policy='foulplay', workers=int(args.workers),
        shared_db=bool(args.shared_db),
    )
    print('STAGE4_BATTLE_DONE', flush=True)


def _cmd_stage5_sample(args: argparse.Namespace) -> None:
    device = eckpt.resolve_device(args.device)
    asks, seeds, keep, max_tries = _resolve_grid_sample_args(
        args,
        default_asks=STAGE5_ASKS,
        smoke_asks=(12,),
        default_keep=STAGE5_KEEP,
        smoke_keep=4,
        default_max_tries=STAGE5_MAX_TRIES,
        smoke_max_tries=32,
    )
    run_ettin_grid_sample(
        Path(args.checkpoint), arm_key=args.arm, stage_name='stage5_bc_grid',
        asks=asks, seeds=seeds, keep=keep, max_tries=max_tries,
        state_path=Path(args.state), device=device, use_amp_bf16=bool(args.amp_bf16),
        batch_size=int(args.sample_batch),
        steps=int(args.steps), guidance=float(args.guidance), temperature=float(args.temperature),
        decoding_order=str(args.decoding_order),
        stage2_json=Path(args.stage2_json) if args.stage2_json else None,
        ignore_gate=bool(args.ignore_gate), showdown_dir=args.showdown_dir,
    )
    print('STAGE5_SAMPLE_DONE', flush=True)


def _cmd_stage5_battle(args: argparse.Namespace) -> None:
    run_ettin_grid_battle(
        arm_key=args.arm, stage_name='stage5_bc_grid', state_path=Path(args.state),
        table_path=Path(args.table), policy='bc', workers=int(args.workers),
        shared_db=bool(args.shared_db),
    )
    print('STAGE5_BATTLE_DONE', flush=True)


def _parse_optional_ask(value: str) -> float | None:
    if value.strip().lower() in ('none', 'n/a', 'na'):
        return None
    return float(value)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Five-stage Ettin MDLM evaluation harness (#504).')
    sub = p.add_subparsers(dest='cmd', required=True)

    s1 = sub.add_parser('stage1', help='Summarize per-epoch rule_shares across arms.')
    s1.add_argument('--run', action='append', required=True, help='arm_key=/path/to/run.json')
    s1.add_argument('--out', required=True)
    s1.set_defaults(func=_cmd_stage1)

    s2 = sub.add_parser('stage2', help='Run 1,024 held-out diffusion bound + guided/unguided 256-team legality + Gate A.')
    s2.add_argument('--checkpoint', required=True)
    s2.add_argument('--table', required=True)
    s2.add_argument('--out', required=True)
    s2.add_argument('--device', default='auto')
    s2.add_argument('--amp-bf16', action='store_true')
    s2.add_argument('--n-teams', type=int, default=STAGE2_LEGALITY_TEAMS)
    s2.add_argument('--unguided-teams', type=int, default=None, help='Unguided paired-seed draws (defaults to --n-teams; 0 disables)')
    s2.add_argument('--ask', type=_parse_optional_ask, default=STAGE2_LEGALITY_ASK, help='Target win-rate ask or "n/a" for unguided')
    s2.add_argument('--guidance', type=float, default=esample.DEFAULT_GUIDANCE)
    s2.add_argument('--temperature', type=float, default=esample.DEFAULT_TEMPERATURE)
    s2.add_argument('--steps', type=int, default=esample.DEFAULT_STEPS)
    s2.add_argument(
        '--guided-decoding-order',
        choices=esample.DECODING_ORDERS,
        default=esample.DEFAULT_GUIDED_DECODING_ORDER,
        help='Unmasking order for the guided Stage 2 legality stream (default: confidence).',
    )
    s2.add_argument(
        '--unguided-decoding-order',
        choices=esample.DECODING_ORDERS,
        default=esample.DEFAULT_UNGUIDED_DECODING_ORDER,
        help='Unmasking order for the unguided Stage 2 legality stream (default: random / LLaDA Algorithm 4).',
    )
    s2.add_argument('--val-batch', type=int, default=0, help='0 uses default (32) or CUDA --auto-batch')
    s2.add_argument('--sample-batch', type=int, default=0, help='0 uses default (16) or CUDA --auto-batch')
    s2.add_argument('--auto-batch', action=argparse.BooleanOptionalAction, default=None)
    s2.add_argument('--target-vram-frac', type=float, default=vram_tune.DEFAULT_TARGET_VRAM_FRAC)
    s2.add_argument(
        '--shuffle-heldout-order',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='Deterministically permute held-out Pokémon slots and non-empty moves before scoring '
             '(defaults to matching the checkpoint training config).',
    )
    s2.add_argument(
        '--compile',
        action=argparse.BooleanOptionalAction,
        default=True,
        dest='compile_model',
        help='Compile static-shape eval forward pass on CUDA (automatic eager fallback on MPS/CPU).',
    )
    s2.add_argument('--showdown-dir', default=None)
    s2.set_defaults(func=_cmd_stage2)

    s2n = sub.add_parser('stage2-net84', help='Run matched 256-team unconstrained legality on Net84 conf_notables.')
    s2n.add_argument('--out', required=True)
    s2n.add_argument('--n-teams', type=int, default=STAGE2_LEGALITY_TEAMS)
    s2n.add_argument('--sample-batch', type=int, default=64)
    s2n.set_defaults(func=_cmd_stage2_net84)

    s3 = sub.add_parser('stage3', help='Run 270-mask Mask Lab held-out grid + adjacent-vs-distant duplicate probe.')
    s3.add_argument('--checkpoint', required=True)
    s3.add_argument('--out-dir', required=True)
    s3.add_argument('--device', default='auto')
    s3.add_argument('--amp-bf16', action='store_true')
    s3.add_argument('--limit', type=int, default=None)
    s3.add_argument('--probe-draws', type=int, default=len(STAGE3_PROBE_SEEDS))
    s3.add_argument('--probe-limit', type=int, default=None)
    s3.add_argument('--sort-moves', action='store_true', help='Sort each Pokémon moves alphabetically to match training.')
    s3.add_argument(
        '--decoding-order',
        choices=esample.DECODING_ORDERS,
        default=esample.DEFAULT_GUIDED_DECODING_ORDER,
        help='Unmasking order for unguided (g = 1.0) Stage 3 infilling (default: confidence; '
        'cond_margin and cond_entropy match margin and entropy when unguided).',
    )
    s3.add_argument('--showdown-dir', default=None)
    s3.set_defaults(func=_cmd_stage3)

    for name, fn in (('stage4-sample', _cmd_stage4_sample), ('stage5-sample', _cmd_stage5_sample)):
        sp = sub.add_parser(name)
        sp.add_argument('--checkpoint', required=True)
        sp.add_argument('--arm', required=True)
        sp.add_argument('--state', required=True)
        sp.add_argument('--stage2-json', default=None)
        sp.add_argument('--ignore-gate', action='store_true')
        sp.add_argument('--device', default='auto')
        sp.add_argument('--amp-bf16', action='store_true')
        sp.add_argument('--sample-batch', type=int, default=32)
        sp.add_argument('--steps', type=int, default=esample.DEFAULT_STEPS)
        sp.add_argument('--guidance', type=float, default=esample.DEFAULT_GUIDANCE)
        sp.add_argument('--temperature', type=float, default=esample.DEFAULT_TEMPERATURE)
        sp.add_argument(
            '--decoding-order',
            default=esample.DEFAULT_GUIDED_DECODING_ORDER,
            choices=esample.DECODING_ORDERS,
        )
        sp.add_argument('--asks', default=None, help='Optional comma-separated asks such as 4/24,12/24,0.531,16/24')
        sp.add_argument('--seeds', default=None, help='Optional comma-separated seeds (default: 1,2,3)')
        sp.add_argument('--keep', type=int, default=None, help='Optional legal teams to keep per (ask, seed) cell')
        sp.add_argument('--smoke', action='store_true')
        sp.add_argument('--showdown-dir', default=None)
        sp.set_defaults(func=fn)

    for name, fn in (('stage4-battle', _cmd_stage4_battle), ('stage5-battle', _cmd_stage5_battle)):
        bp = sub.add_parser(name)
        bp.add_argument('--arm', required=True)
        bp.add_argument('--state', required=True)
        bp.add_argument('--table', required=True)
        bp.add_argument('--workers', type=int, default=8)
        bp.add_argument('--shared-db', action=argparse.BooleanOptionalAction, default=True)
        bp.set_defaults(func=fn)

    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
