"""The 23-ask battle protocol for an 84-field model (issues #61 and #62; docs/stat-points-84-fields.md, "Battles").

Asks 1/24 to 23/24, seeds 1-3, guidance 2, temperature 1, legal Pokémon construction filter on, species first, Stat Alignment repaired to match
the moves. Each cell draws until 64 teams pass Showdown and are not held-out teams, at most 1,280 tries. Each team plays
one battle against each of the 49 distinct top-50 meta teams, behaviour-cloning policy on both sides, slots shuffled.
Fields the model generates: all 84, except that the repair replaces its Stat Alignment.

    AG84_MODEL=gen84_all_ep21 python ask_grid84.py preflight | gen | battle | report      (AG84_SMOKE=1: plumbing check)

AG84_MODEL is a name in MODELS, or the checkpoint name train84.py --label-noise printed, with no row to add:
    AG84_MODEL=stat84_all_teams_es3_cap80_labelnoise1over48 python ask_grid84.py gen
    AG84_MODEL=stat84_labelled_noise_byepoch_es3_cap80_labelnoise1over48_ep03 python ask_grid84.py gen

AG84_ASKS=12 draws only ask 12/24 (comma-separated numerators for several); AG84_SEEDS=1 likewise narrows the seeds.
AG84_GUIDANCE sets the guidance, default 2. Another value gets its own results file and cell tags, with "_g4" or "_g8"
after the model name, so guidance 2 keeps every stored name. AG84_UNGUIDED=1 draws one cell per seed with no ask and no
guidance into "<model>_unguided". A model row that names decoder="random" samples in random order with the lookahead on;
decoder="random_no_lookahead" samples in random order with the lookahead off, so only Showdown's validator stops illegal
teams (issue #358); decoder="species_first_corrected_t" samples in species-first order and tells each pass the corrected t;
decoder="confidence" fills each team's most confident masked field each pass (confidence_order84.py); decoder="entropy_init"
fills the field with the highest entropy first, at temperature 1.5, then follows confidence order (entropy-guided
initialization, entropy_init84.py); decoder="species_first_no_tables" samples in species-first order with the legal
Pokémon construction tables off, so only Showdown's validator stops illegal teams (issue #438). A row may name its own try cap per cell (max_tries) and seed base (seed0).

Cell seed s draws with torch.manual_seed(seed0 + s) (grid_seeds.py): a stored grid keeps the base its file records,
7300 for every grid before 2026-11-15; a new grid gets a base from its own name, so it cannot replay another grid's teams.
AG84_SEED0=N redraws on base N into its own file, "..._seedN".

Run preflight with MATCHUP_DB pointing at a private database. Finished cells are skipped, so every step resumes.
"""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/tmp/vgc-pilot/src")
sys.path.insert(0, str(HERE))
import lossdown as L                                     # before diffusion84: its imports put /tmp/vgc-pilot/src first
sys.path.insert(0, str(HERE))
import asked_vs_got as X
import diffusion84 as M
import grid_novelty
import grid_seeds
from checkpoints import load_checkpoint
from ask_line import headline, line_measures
from label_noise import flagged_checkpoint, flagged_row
import heldout as HO
import matchup_cache_metrics as MCM
import matchup_db as MDB
import team84 as T
import top50 as T50
from corpus import parse_team_text
from epoch_legality import reason
from hps_generate import Validator
sys.path.insert(0, str(HERE))                            # the imports above put /tmp/vgc-pilot/src first again, and its
from team_diversity import slots_from_paste              # team_diversity drops an item-less Pokémon's slot
from team_diversity import summary as diversity_summary
sys.path.pop(0)

OLDER_TABLE, DEFAULT_TABLE = "lossdata84.npz", "lossdata84_shuffled_only.npz"   # a new model row trains on the shuffled-only table
MODELS = {
    "gen84_all_ep21": dict(checkpoint="stat84_all_teams_ep21", reader="Generated, all teams, 21 epochs", epochs=dict(all_teams=21),
                           stopped="owner stopped training at epoch 21 of a cap of 80; validation loss was still falling"),
    "gen84_all_noise_ep21": dict(checkpoint="stat84_all_teams_noise_ep21", reader="Label noise ±1/48, all teams, 21 epochs", epochs=dict(all_teams=21),
                                 stopped="planned stop at epoch 21, to match the run without label noise"),
    "gen84_same": dict(checkpoint="stat84_same_teams", reader="Generated, same teams, 80 and 60 epochs",
                       epochs=dict(loop_teams=80, battle_records=60), stopped="fixed epoch counts, as planned"),
}
BYEPOCH = "stat84_labelled_noise_byepoch_es3_cap80"
for _ep in range(1, 81):
    MODELS[f"gen84_noise_byepoch_ep{_ep:02d}"] = dict(checkpoint=f"{BYEPOCH}/{BYEPOCH}_ep{_ep:02d}", reader=f"Epoch {_ep}, labelled teams, label noise",
                                                      epochs=dict(labelled_teams=_ep), stopped="one training, a checkpoint per epoch", labelled=True)
for _t, _r in (("01", "0.1"), ("03", "0.3")):
    MODELS[f"gen84_ddom_tau{_t}"] = dict(checkpoint=f"stat84_labelled_noise_ddom_tau{_t}_ep21", reader=f"Tau {_r} weights, 21 epochs",
                                         epochs=dict(labelled_teams=21), stopped="planned stop at epoch 21, to match the control", labelled=True)
for _arm, _r in (("subset_10_39", "10 to 39 opponents per label"), ("subset_1_39", "1 to 39 opponents per label"),
                 ("subset_39", "All 39 opponents per label")):    # docs/subset-size-labels.md
    MODELS[f"gen65_{_arm}"] = dict(checkpoint=f"stat65_{_arm}", reader=_r, epochs=dict(shuffled_table="early stopping, cap 80, patience 3"),
                                   stopped="early stopping on validation rows", table65=True)
MODELS["ft_hindsight_relabel"] = dict(checkpoint="stat84_labelled_noise_byepoch_ep21_ft_hindsight_relabel_es3_cap40",   # issue #106, src/hindsight_relabel.py
                                      reader="Hindsight-relabeled fine-tune, epoch 21", epochs=dict(labelled_teams=21, relabelled_fine_tune="early stopping"),
                                      stopped="epoch 21 fine-tuned on its own battled teams, labelled with measured win rate; best pass by validation loss", labelled=True)
for _arm, _reader in (("pos_per_field_s0", "No split, first seed"), ("pos_per_field_s1", "No split, second seed"),   # docs/position-embedding-split.md
                      ("pos_slot_learned", "Learned slot vectors"), ("pos_slot_fixed", "Fixed slot vectors"), ("pos_no_slot", "No slot vectors")):
    MODELS[_arm] = dict(checkpoint=f"stat84_{_arm}_noise_ep21", reader=f"{_reader}, label noise ±1/48, shuffled-only table, 21 epochs",
                        epochs=dict(all_teams=21), stopped="planned stop at epoch 21, patience off", table="lossdata84_shuffled_only.npz")
SCHED_EPOCHS = dict(labelled_teams=80)                   # docs/masking-rate-rows.md: four rows on two checkpoints, three battled
for _id, _rate, _reader, _decoder in (("sched_species_first", "per_field", "Per-field, uncorrected t. The control", "species_first"),
                                      ("sched_species_first_t", "per_field", "Per-field, corrected t", "species_first_corrected_t"),
                                      ("sched_linear_species_first", "linear", "Linear, species-first", "species_first"),
                                      ("sched_linear_random", "linear", "Linear, random order", "random"),
                                      ("sched_linear_species_then_random", "linear", "Linear, species then random order", "species_then_random"),   # issue #322
                                      ("sched_per_field_random", "per_field", "Per-field, random order", "random"),   # issue #335
                                      ("sched_linear_confidence", "linear", "Linear, confidence order", "confidence"),   # issue #332
                                      ("sched_linear_entropy_init", "linear", "Linear, entropy-guided initialization then confidence order", "entropy_init")):   # issue #333
    MODELS[_id] = dict(checkpoint=f"stat84_shuffled_noise_{_rate}_es3_cap80", reader=_reader, epochs=SCHED_EPOCHS, labelled=True, decoder=_decoder,
                       stopped="early stopping never fired in 80 epochs, so the model is read at the cap", table=DEFAULT_TABLE)
# Issue #358: Linear, random order with the lookahead off, redrawn until Showdown accepts. At about 1% accepted per try,
# 64 legal teams need about 6,400 tries, so the row has its own cap. Seed base 7300, the stored random-order row's.
MODELS["sched_linear_random_reject"] = dict(MODELS["sched_linear_random"], reader="Linear, random order, no lookahead, redrawn until legal",
                                            decoder="random_no_lookahead", max_tries=20_000, seed0=grid_seeds.LEGACY)
# Issue #385 / maps #291 and #270: retrained default checkpoint on the filtered shuffled-only table without wrong-stone teams.
MODELS["linear_masked_filter"] = dict(checkpoint="stat84_shuffled_noise_linear_filtered_es3_cap80", reader="Linear masked, full filter",
                                      epochs=dict(labelled_teams=80),
                                      stopped="early stopping on validation loss (patience 3, threshold 0, cap 80)",
                                      labelled=True, decoder="species_first", table=DEFAULT_TABLE)
# Map #270 (owner decision 2026-11-30: no rule tables during inference): 4e-4 linear masked checkpoint trained without
# legality tables (#361) and sampled with tables off (Showdown validates complete teams afterward, matching Uniform).
MODELS["linear_masked_nofilter"] = dict(MODELS["linear_masked_filter"],
                                        checkpoint="stat84_shuffled_noise_linear_no_table_loss_es3_cap80",
                                        reader="Masked, 4e-4 recipe", decoder="species_first_no_tables")
# Map #270 / issues #275, #277: paper-faithful UDLM (Schiff et al. 2024, alpha(t) = 1 - t, unconstrained sampling,
# Showdown checks after pass K). Issue #277 locked K* = 84 passes at guidance 1 across {84, 128, 256}.
MODELS["udlm_loglinear_nofilter"] = dict(checkpoint="stat84_udlm_loglinear_es3_cap80", reader="Uniform",
                                         epochs=dict(labelled_teams=80),
                                         stopped="early stopping on validation loss (patience 3, threshold 0, cap 80)",
                                         labelled=True, decoder="uniform_nofilter", uniform=True, passes=84,
                                         table=DEFAULT_TABLE)
# Issue #431 / #438: both arms retrained with one shared GIDD-style learning-rate recipe (peak 5e-4, cosine to a 5e-5
# floor) on a Modal GPU. The masked row draws on seed base 7300, the base its 4e-4 twin's grids record, so the two
# recipes meet the same random numbers and their differences pair cell by cell.
GIDD_LR_STOPPED = "early stopping on validation loss (patience 3, threshold 0, cap 80); reached the cap still improving"
MODELS["shuffled_linear_filtered_gidd_lr"] = dict(MODELS["linear_masked_filter"], checkpoint="stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_es3_cap80",
                                                  reader="Masked, full filter, shared GIDD-style recipe", stopped=GIDD_LR_STOPPED,
                                                  seed0=grid_seeds.LEGACY)
MODELS["shuffled_linear_filtered_gidd_lr_no_table_loss"] = dict(MODELS["linear_masked_filter"],
                                                                checkpoint="stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80",
                                                                reader="Behaviour-cloning labels, table-free 5e-4 recipe",
                                                                stopped=GIDD_LR_STOPPED)
MODELS["foul_play_ridge_gidd_lr_no_table_loss"] = dict(MODELS["linear_masked_filter"],
                                                       checkpoint="stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80",
                                                       reader="Ridge-predicted Foul Play labels, full 450k corpus, table-free 5e-4 recipe",
                                                       stopped="early stopping on validation loss (patience 3, threshold 0, cap 80)",
                                                       table="lossdata84_foul_play_ridge.npz")
MODELS["foul_play_ridge_214k_gidd_lr_no_table_loss"] = dict(MODELS["linear_masked_filter"],
                                                            checkpoint="stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_es3_cap80",
                                                            reader="Ridge-predicted Foul Play labels, matched 214k rows, table-free 5e-4 recipe",
                                                            stopped="early stopping on validation loss (patience 3, threshold 0, cap 80)",
                                                            table="lossdata84_foul_play_ridge_214k.npz")
# Issue #502/#503: matched table-free confidence-order re-sample of Net84 (tables=False, lookahead=False, repair=False)
# for apples-to-apples comparison against Ettin MDLM (8x redraw cap = 512 tries per 64-team cell).
MODELS["net84_foul_play_ridge_214k_conf_notables"] = dict(
    MODELS["foul_play_ridge_214k_gidd_lr_no_table_loss"],
    reader="Confidence-order, sampling tables off, no repair (matched 214k)",
    decoder="confidence_no_tables",
    repair=False,
    max_tries=512,
)
MODELS["udlm_loglinear_gidd_lr"] = dict(MODELS["udlm_loglinear_nofilter"], checkpoint="stat84_udlm_loglinear_lr5e4_min5e5_es3_cap80",
                                        reader="Uniform, shared GIDD-style recipe", stopped=GIDD_LR_STOPPED, passes=None, max_tries=20_000)
for _passes in (84, 128, 256):
    MODELS[f"udlm_loglinear_gidd_lr_k{_passes}"] = dict(MODELS["udlm_loglinear_gidd_lr"], passes=_passes)
# Map #270 / #438: the masked model trained without the legal Pokémon construction tables in the loss
# (#451's table-free arm on the shared 5e-4 -> 5e-5 recipe), drawn with the tables off too, so that, as for Uniform,
# only Showdown's validator stops illegal teams. Inherits from linear_masked_filter (fresh grid_seeds.seed0, never 7300).
MODELS["masked_tablefree_gidd_lr_tables_off"] = dict(
    MODELS["linear_masked_filter"], checkpoint="stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80",
    reader="Masked, shared GIDD-style recipe", stopped=GIDD_LR_STOPPED, decoder="species_first_no_tables", max_tries=20_000)
MODEL = os.environ.get("AG84_MODEL", "gen84_all_ep21")


def table_from_info(info):
    """The training table a checkpoint's run info names (train84 records it). A checkpoint saved before the info
    carried one trained on the older table."""
    return (info or {}).get("table", OLDER_TABLE)


if MODEL not in MODELS and flagged_checkpoint(MODEL):
    _info = load_checkpoint(L.CK / f"{flagged_checkpoint(MODEL)}.pt", map_location="cpu")["info"]
    MODELS[MODEL] = dict(flagged_row(MODEL, _info), table=table_from_info(_info))
for _row in MODELS.values():                             # every row so far trained on the older table unless it names another
    if not _row.get("table65"): _row.setdefault("table", OLDER_TABLE)
SMOKE = bool(os.environ.get("AG84_SMOKE"))
UNGUIDED = bool(os.environ.get("AG84_UNGUIDED"))           # one cell per seed with no ask: the row's unguided baseline
GUIDANCE, KEEP, BATCH, MAX_TRIES, BATTLES_PER_OPPONENT = 1.0 if UNGUIDED else float(os.environ.get("AG84_GUIDANCE", "2")), 64, 96, MODELS[MODEL].get("max_tries", 1280), 1
PASSES_OVERRIDE = os.environ.get("AG84_PASSES")
PASSES = int(PASSES_OVERRIDE) if PASSES_OVERRIDE else MODELS[MODEL].get("passes")


def grid_suffix(unguided, guidance, passes_override, model_name="", model_row=None):
    """Filename, cell-tag, and seed-name suffix: separates guidance weights and pass counts.

    For uniform rows whose model name does not already embed `_k<N>` (such as `udlm_loglinear_nofilter`
    after #277 locked `passes=84`), include `_k<N>` whenever a pass count is active so locked runs reuse
    their `_k<N>` grids and seed bases whether or not `AG84_PASSES` is set explicitly.
    """
    base = "_unguided" if unguided else "" if guidance == 2 else f"_g{guidance:g}"
    passes = int(passes_override) if passes_override else None
    if passes is None and model_row and model_row.get("uniform") and model_row.get("passes"):
        locked = int(model_row["passes"])
        if f"_k{locked}" not in model_name:
            passes = locked
    return base + (f"_k{passes}" if passes else "")


SUFFIX = grid_suffix(UNGUIDED, GUIDANCE, PASSES_OVERRIDE, MODEL, MODELS[MODEL])   # guidance 2 without passes keeps every stored name
def ask_numerators(env):
    """The ask numerators k of k/24 to draw: all 23, or the comma-separated ones AG84_ASKS names."""
    return [int(k) for k in env["AG84_ASKS"].split(",")] if env.get("AG84_ASKS") else list(range(1, 24))


ASK_NUMERATORS, SEEDS = [0] if UNGUIDED else ask_numerators(os.environ), [1, 2, 3]
if os.environ.get("AG84_SEEDS"): SEEDS = [int(s) for s in os.environ["AG84_SEEDS"].split(",")]
if SMOKE: KEEP, BATCH, MAX_TRIES, ASK_NUMERATORS, SEEDS = 4, 8, 64, [0] if UNGUIDED else [12], [1]
DIVERSITY_SUBSETS, SUBSET_SIZE = 200, 5
OFF_GRID_ASKS = [0.3, 0.531, 0.6, 0.7]                   # not multiples of 1/24; the 48-field runs battled these too
NUDGE_NUMERATORS, NUDGES = (6, 8, 10, 11, 12, 13, 14, 16), (0.0, 0.002, -0.002, 1 / 48)
if SMOKE: OFF_GRID_ASKS, NUDGE_NUMERATORS, NUDGES = [0.3], (11,), (0.0, 0.002)
RES = Path(os.environ.get("AG84_RESULTS_DIR", Path.home() / "vgc-data/results"))
SEED_OVERRIDE = os.environ.get("AG84_SEED0")             # a redraw on other seeds, into its own file "..._seed<N>"
# AG84_DRAFTS_LOG=path: append every draft, rejected ones included, as one JSON line (ask, seed, status, reason, paste),
# so novelty can be measured before the validator filters. Off by default.
DRAFTS_LOG = open(os.environ["AG84_DRAFTS_LOG"], "a", buffering=1) if os.environ.get("AG84_DRAFTS_LOG") else None
OUT = RES / f"stat_points_84_{MODEL}{SUFFIX}{f'_seed{SEED_OVERRIDE}' if SEED_OVERRIDE else ''}{'_smoke' if SMOKE else ''}.json"
SEED0 = int(SEED_OVERRIDE) if SEED_OVERRIDE else MODELS[MODEL].get("seed0") or grid_seeds.seed0(f"{MODEL}{SUFFIX}", OUT)   # stored grids keep 7300; new ones their own
DATA = X.RES / OLDER_TABLE                               # training teams of the older-table models that remask84, nucleus84, trade84 and lineup_reference score
UNIFORM_LEGAL = Path.home() / "vgc-data/teams/hps_reg_mb_100k.jsonl"


def load_out():
    return json.load(open(OUT)) if OUT.exists() else {"model": MODEL, "cells": {}}


def save(out):
    tmp = OUT.with_suffix(".tmp"); json.dump(out, open(tmp, "w")); os.replace(tmp, OUT)


def tag_of(numerator, seed): return f"{MODEL}{SUFFIX}_a{numerator:02d}of24_s{seed}"


def ask_of(numerator):
    """The ask of a cell: numerator/24, or no ask at all in an unguided cell."""
    return None if UNGUIDED else numerator / 24


def checkpoint_path(): return L.CK / f"{MODELS[MODEL]['checkpoint']}.pt"


def load_model():
    if MODELS[MODEL].get("uniform"):
        import uniform_diffusion84 as UM
        return UM.UniformModel84.load(checkpoint_path())
    return M.Model84.load(checkpoint_path())


def load_sampler(w=None):
    """The row's decoder, an object with sample() and to_paste(): the model itself in species-first order; for any
    other decoding order, a configured Sampler84 (sampler84.py) or UniformSampler84 (uniform_diffusion84.py)."""
    w = w or load_model()
    decoder = MODELS[MODEL].get("decoder", "species_first")
    if decoder == "species_first": return w
    if decoder == "uniform_nofilter":
        if PASSES is None:
            raise SystemExit(f"{MODEL}: set AG84_PASSES=84|128|256 explicitly or pick a row with a locked pass count")
        import uniform_diffusion84 as UM
        return UM.UniformSampler84(w, passes=PASSES)
    import sampler84 as S
    if decoder == "species_first_corrected_t": return S.Sampler84(w, decoder)
    if decoder in ("random", "species_then_random", "confidence", "entropy_init"):
        return S.Sampler84(w, decoder, lookahead=True)
    if decoder == "random_no_lookahead": return S.Sampler84(w, "random", lookahead=False)
    if decoder == "species_first_no_tables": return S.Sampler84(w, "species_first", tables=False)
    if decoder == "confidence_no_tables": return S.Sampler84(w, "confidence", tables=False, lookahead=False)
    raise ValueError(f"unknown decoder {decoder!r}")


def table_of(row):
    """The training table a model row names. A row that names none trained on the shuffled-only table, the default
    since 2026-11-11, so a new model is never compared with the older table's teams by accident."""
    return row.get("table", DEFAULT_TABLE)


def subset_diversity(pastes, seed):
    """Mean over random 5-team subsets: effective species, distinct line-ups and top-species share."""
    teams = [slots_from_paste(p) for p in pastes]
    species = [sorted(s["species"] for s in t) for t in teams]
    rng = np.random.default_rng(seed); eff, lineups, top = [], [], []
    size = min(SUBSET_SIZE, len(species))
    for _ in range(DIVERSITY_SUBSETS):
        pick = rng.choice(len(species), size, replace=False)
        counts = np.array(list(Counter(x for i in pick for x in species[i]).values()), float)
        share = counts / counts.sum()
        eff.append(float(np.exp(-(share * np.log(share)).sum()))); top.append(float(share.max()))
        lineups.append(len({tuple(species[i]) for i in pick}))
    return dict(effective_species=float(np.mean(eff)), distinct_lineups=float(np.mean(lineups)), top_species_share=float(np.mean(top)))


def _batch_meta(w, n_rows):
    """Extract optional per-team refusal and uniform revision records from the sampler's last batch."""
    refusals = w.last_refusals if hasattr(w, "last_refusals") else None
    if refusals is not None and len(refusals) != n_rows:
        raise ValueError(f"the arm gave {len(refusals)} refusal records for {n_rows} teams; they must pair one to one")
    tracker = getattr(w, "last_revisions", None)
    revisions = tracker.per_team_records() if tracker is not None else None
    if revisions is not None and len(revisions) != n_rows:
        raise ValueError(f"the arm gave {len(revisions)} revision records for {n_rows} teams; they must pair one to one")
    return refusals, revisions, tracker


def _attach_draw_meta(counts, records_refusals, refusals, tracker, all_revisions, kept_revisions):
    if records_refusals:
        counts["refusals"] = refusals
    if tracker is not None:
        import uniform_diffusion84 as UM
        counts["revisions"] = dict(
            all_tries=UM.summarize_revision_records(all_revisions, tracker.vocab_sizes, tracker.passes, eps=tracker.eps),
            kept=UM.summarize_revision_records(kept_revisions, tracker.vocab_sizes, tracker.passes, eps=tracker.eps),
        )


def log_draft(ask, seed, paste, err):
    """With AG84_DRAFTS_LOG set, append one draft and its fate (kept, held-out or rejected and why)."""
    if DRAFTS_LOG is None: return
    status = "rejected" if err is not None else "heldout" if HO.is_heldout_text(paste) else "kept"
    DRAFTS_LOG.write(json.dumps(dict(ask=ask, seed=seed, status=status, reason=None if err is None else reason(err), paste=paste)) + "\n")


def draw(w, ask, seed, repair=None):
    """Sample until KEEP teams pass Showdown and are not held-out teams, counting every try and every rejection.
    An arm that keeps last_refusals also gives counts["refusals"]; a uniform sampler keeping last_revisions also gives
    counts["revisions"] with per-field-type summaries over all tries and over kept teams."""
    use_repair = MODELS[MODEL].get("repair", True) if repair is None else bool(repair)
    torch.manual_seed(SEED0 + seed)
    val = Validator(); kept, stats, tried, rejected, heldout, reasons = [], [], 0, 0, 0, Counter()
    refusals, all_rev, kept_rev, last_tracker = [], [], [], None
    records_refusals = hasattr(w, "last_refusals")
    try:
        while len(kept) < KEEP and tried < MAX_TRIES:
            rows = w.sample(BATCH, ask=ask, guidance=GUIDANCE).cpu().numpy()
            records, rev_records, tracker = _batch_meta(w, len(rows))
            if tracker is not None: last_tracker = tracker
            for i, r in enumerate(rows):
                tried += 1
                if rev_records is not None: all_rev.append(rev_records[i])
                p, slots = w.to_paste(r, repair=use_repair)
                err = val(p)
                log_draft(ask, seed, p, err)
                if err is not None: rejected += 1; reasons[reason(err)] += 1
                elif HO.is_heldout_text(p): heldout += 1
                else:
                    kept.append(p); stats.append([(s["species"], s["evs"]) for s in slots])
                    if records is not None: refusals.append(records[i])
                    if rev_records is not None: kept_rev.append(rev_records[i])
                if len(kept) >= KEEP or tried >= MAX_TRIES: break
    finally:
        val.close()
    counts = dict(tried=tried, rejected=rejected, heldout_dropped=heldout, legal=(tried - rejected) / max(tried, 1), reasons=reasons.most_common(10))
    _attach_draw_meta(counts, records_refusals, refusals, last_tracker, all_rev, kept_rev)
    return kept, stats, counts


def require_same_checkpoint(out):
    """Teams already drawn belong to the checkpoint and pass count that wrote them: never mix weights or K in one file."""
    sha = hashlib.sha256(checkpoint_path().read_bytes()).hexdigest()
    has_data = bool(out.get("cells") or out.get("off_grid"))
    if has_data and out.get("checkpoint_sha256") not in (None, sha):
        raise SystemExit(f"{MODEL}: this results file holds teams from another checkpoint; move it before drawing more")
    if has_data and PASSES is not None and out.get("passes") not in (None, PASSES):
        raise SystemExit(f"{MODEL}: this results file holds teams from passes={out.get('passes')}, not passes={PASSES}")
    return sha


def gen():
    out = load_out(); sha = require_same_checkpoint(out)
    out.update(reader=MODELS[MODEL]["reader"], epochs_trained=MODELS[MODEL]["epochs"], stopped=MODELS[MODEL]["stopped"],
               checkpoint=checkpoint_path().name, checkpoint_sha256=sha,
               guidance=GUIDANCE, unguided=UNGUIDED, decoder=MODELS[MODEL].get("decoder", "species_first"), keep=KEEP, max_tries=MAX_TRIES, seed0=SEED0)
    if PASSES is not None: out["passes"] = PASSES
    save(out)
    w = load_sampler()
    for seed in SEEDS:
        for k in ASK_NUMERATORS:
            t = tag_of(k, seed)
            if t in out["cells"]: continue
            kept, stats, counts = draw(w, ask_of(k), seed)
            out["cells"][t] = dict(ask=ask_of(k), numerator=k, seed=seed, **counts, pastes=kept, stat_points=stats,
                                   div=subset_diversity(kept, SEED0 + seed) if kept else None)
            save(out)
            print(f"  {t:32s} kept {len(kept):3d} · legal {counts['legal']:6.1%} · eff species "
                  f"{(out['cells'][t]['div'] or {}).get('effective_species', 0):.1f}", flush=True)


def require_shuffled():
    if MDB.SLOT_ORDER != "shuffled": raise SystemExit(f"VGC_SLOT_ORDER={MDB.SLOT_ORDER}: these battles must shuffle slots")


def complete(scores):
    return all(s["score"] is not None and s["coverage"] == s["columns"] and s["battles"] >= BATTLES_PER_OPPONENT * s["columns"] for s in scores)


def record_scores(cell, scores):
    cell["y"] = [s["score"] for s in scores]; cell["battles"] = sum(s["battles"] for s in scores)
    cell["team_ids"] = [s["team_id"] for s in scores]


def _optional_training_hashes():
    if MODELS[MODEL].get("table65"):
        return None
    table_path = X.RES / table_of(MODELS[MODEL])
    if not table_path.exists():
        return None
    try:
        return MCM.load_training_team_hashes(table_path)
    except Exception as exc:
        print(f"  [cache_metrics] skipping training-copy hashes ({exc})", flush=True)
        return None


def battle():
    require_shuffled(); con = MDB.connect(); out = load_out()
    unscored = [c for c in out["cells"].values() if "y" not in c and c.get("pastes")]
    training_hashes = _optional_training_hashes() if unscored else None
    arm_prefixes = (f"statpoints84:{MODEL}{SUFFIX}_", f"fp_ridge_eval:{MODEL}_")
    for t, c in out["cells"].items():
        if "y" in c: continue
        if not c["pastes"]:
            if MODEL.startswith("udlm_loglinear_gidd_lr") or MODEL in ("net84_foul_play_ridge_214k_conf_notables", "masked_tablefree_gidd_lr_tables_off"):
                record_scores(c, []); save(out)
            continue
        if "cache_plan" not in c:
            c["cache_plan"] = MCM.plan_pastes_cache_metrics(
                con, c["pastes"], per_cell=BATTLES_PER_OPPONENT,
                origin=f"statpoints84:{t}", arm_origin_prefix=arm_prefixes,
                training_hashes=training_hashes,
            )
            save(out)
        sc, cmetrics = MCM.score_pastes_instrumented(
            con, c["pastes"], per_cell=BATTLES_PER_OPPONENT, seed=SEED0 + c["seed"],
            origin=f"statpoints84:{t}", arm_origin_prefix=arm_prefixes,
            training_hashes=training_hashes, pre_battle_plan=c["cache_plan"],
        )
        if not complete(sc): print(f"  {t} INCOMPLETE: left for the next run", flush=True); continue
        c["cache_metrics"] = cmetrics
        c.pop("cache_plan", None)
        record_scores(c, sc); save(out); print(f"  {t:32s} win {np.mean(c['y']):.3f}", flush=True)


def offgrid():
    """Generate and battle the asks that are not multiples of 1/24, kept apart from the 23-ask grid."""
    require_shuffled(); con = MDB.connect(); out = load_out(); require_same_checkpoint(out); w = load_sampler(); cells = out.setdefault("off_grid", {})
    for seed in SEEDS:
        for ask in OFF_GRID_ASKS:
            t = f"{MODEL}{SUFFIX}_a{ask}_s{seed}" if PASSES_OVERRIDE else f"{MODEL}_a{ask}_s{seed}"
            if "y" in cells.get(t, {}): continue
            if t not in cells:
                kept, stats, counts = draw(w, ask, seed)
                cells[t] = dict(ask=ask, seed=seed, **counts, pastes=kept, stat_points=stats); save(out)
            sc = MDB.score_pastes(con, cells[t]["pastes"], per_cell=BATTLES_PER_OPPONENT, seed=SEED0 + seed, origin=f"statpoints84:{t}")
            if not complete(sc): print(f"  {t} INCOMPLETE: left for the next run", flush=True); continue
            record_scores(cells[t], sc); save(out); print(f"  {t:36s} win {np.mean(cells[t]['y']):.3f}", flush=True)


def nudge():
    """Share of Pokémon with fewer than four moves at k/24 and just beside it: sampling only, no battles."""
    out = load_out(); w = load_sampler(); E = w.w.V.stoi["move"][""] if hasattr(w, "w") else w.V.stoi["move"][""]; rows = {}
    for k in NUDGE_NUMERATORS:
        for d in NUDGES:
            r = w.sample(16 if SMOKE else 256, ask=k / 24 + d, guidance=GUIDANCE, seed=SEED0).cpu().numpy()
            moves = r[:, :T.COLS48].reshape(len(r), 6, -1)[:, :, 3:7]
            rows[f"{k}/24{d:+.4f}"] = float((moves == E).any(-1).mean())
            print(f"  ask {k}/24 {d:+.4f}: {rows[f'{k}/24{d:+.4f}']:.3f}", flush=True)
    out["nudge"] = rows; save(out)


def win_with_interval(y):
    """Mean win rate with a 95% interval over teams (each team's battles form one cluster)."""
    se = y.std(ddof=1) / np.sqrt(len(y)) if len(y) > 1 else float("nan")
    return dict(teams=len(y), win=float(y.mean()), lo=float(y.mean() - 1.96 * se), hi=float(y.mean() + 1.96 * se))


def mean_distance(cells):
    return float(diversity_summary([slots_from_paste(p) for c in cells for p in c["pastes"]])["mean_distance"])


def off_grid_table(cells):
    """Per ask off the grid: win rate, line-ups among all that ask's teams, and mean slot-matched distance."""
    rows = []
    for ask in sorted({c["ask"] for c in cells}):
        at = [c for c in cells if c["ask"] == ask]
        y = np.array([v for c in at for v in c.get("y", []) if v is not None], float)
        if not len(y): continue
        d = diversity_summary([slots_from_paste(p) for c in at for p in c["pastes"]])
        rows.append(dict(ask=ask, **win_with_interval(y), distinct_lineups=d["distinct_lineups"], mean_distance=float(d["mean_distance"])))
    return rows


def ask_table(cells):
    """Per ask: win rate with a 95% interval, legality, diversity, and mean slot-matched distance."""
    rows = []
    for k in sorted({c["numerator"] for c in cells}):
        at = [c for c in cells if c["numerator"] == k]
        y = np.array([v for c in at for v in c.get("y", []) if v is not None], float)
        if not len(y): continue
        rows.append(dict(numerator=k, ask=k / 24, **win_with_interval(y), mean_distance=mean_distance(at),
                         legal=sum(c["tried"] - c["rejected"] for c in at) / max(sum(c["tried"] for c in at), 1),
                         **{m: float(np.mean([c["div"][m] for c in at if c["div"]])) for m in ("effective_species", "distinct_lineups", "top_species_share")}))
    return rows


def stat_point_measures(cells, corpus_sets):
    slots = [(T.norm(sp), ev) for c in cells for team in c["stat_points"] for sp, ev in team]   # corpus_sets holds normalised species
    if not slots: return {}
    key = lambda ev: tuple(sorted(ev.items()))
    per_species = {}
    for sp, ev in slots: per_species.setdefault(sp, set()).add(key(ev))
    moves = [len(s["moves"]) for c in cells for p in c["pastes"] for s in slots_from_paste(p)]
    return dict(pokemon=len(slots), share_spending_66=float(np.mean([sum(ev.values()) == 66 for _, ev in slots])),
                mean_stat_points_spent=float(np.mean([sum(ev.values()) for _, ev in slots])),
                share_under_four_moves=float(np.mean([m < 4 for m in moves])),
                mean_distinct_sets_per_species=float(np.mean([len(v) for v in per_species.values()])),
                share_matching_corpus_set=float(np.mean([(sp, key(ev)) in corpus_sets for sp, ev in slots])))


def corpus_stat_sets(V):
    sets = set()
    for team in X.setup()[0]:
        try: row = T.encode(V, team)
        except ValueError: continue
        for s in T.decode(V, row): sets.add((s["species"], tuple(sorted(s["evs"].items()))))
    return sets


def report():
    out = load_out(); cells = list(out["cells"].values()); w = load_model()
    rows = ask_table(cells); reasons = Counter()
    for c in cells: reasons.update(dict(c["reasons"]))
    summary = dict(asks=rows, off_grid=off_grid_table(list(out.get("off_grid", {}).values())), line=line_measures(rows), stat_points=stat_point_measures(cells, corpus_stat_sets(w.V)),
                   legal=sum(c["tried"] - c["rejected"] for c in cells) / max(sum(c["tried"] for c in cells), 1),
                   tries=sum(c["tried"] for c in cells), teams=sum(len(c["pastes"]) for c in cells),
                   battles=sum(c.get("battles", BATTLES_PER_OPPONENT * 49 * len(c.get("y", []))) for c in cells), rejections=reasons.most_common(10),
                   win_rate_definition="against the 49 distinct top-50 meta teams, behaviour-cloning policy on both sides, slots shuffled, one battle per opponent",
                   novelty=grid_novelty.from_cells(cells, grid_novelty.training_line_ups(table_of(MODELS[MODEL]))))
    has_instrumented_cells = any(c.get("cache_metrics") for c in cells)
    cache_recs = (
        [
            dict(
                ask_key="unguided" if c.get("numerator") is None else f"{c['numerator']}/24",
                tried=c.get("tried", 0),
                kept=len(c.get("pastes", ())),
                cap_hit=bool(len(c.get("pastes", ())) < KEEP and c.get("tried", 0) >= MAX_TRIES),
                **(c.get("cache_metrics") or {}),
            )
            for c in cells
            if c.get("cache_metrics") or (c.get("tried", 0) > 0 and not c.get("pastes"))
        ]
        if has_instrumented_cells
        else []
    )
    if cache_recs:
        summary["repetition_and_cache"] = MCM.summarize_stage_repetition(
            cache_recs, training_hashes=_optional_training_hashes()
        )
    out["summary"] = summary; save(out)
    print(f"{out['reader']} ({MODEL}): {summary['teams']} teams, {summary['battles']} battles, legal {summary['legal']:.1%}")
    print(f"{'ask':>8s} {'win':>6s} {'95% interval':>17s} {'legal':>7s} {'eff species':>12s} {'line-ups':>9s} {'top share':>10s}")
    for r in rows:
        print(f"{r['numerator']:>5d}/24 {r['win']:6.3f}   [{r['lo']:.3f}, {r['hi']:.3f}] {r['legal']:7.1%} {r['effective_species']:12.1f} {r['distinct_lineups']:9.2f} {r['top_species_share']:10.3f}")
    line = summary["line"]
    print(headline(line))
    print(grid_novelty.summary_line(summary["novelty"]))
    if "repetition_and_cache" in summary:
        ov = summary["repetition_and_cache"]["overall"]
        dpl = "n/a" if ov["drafts_per_legal_team"] is None else f"{ov['drafts_per_legal_team']:.2f}"
        cp = f" · train copy {ov['exact_training_copy_rate']:.1%}" if "exact_training_copy_rate" in ov else ""
        print(
            f"cache/repetition: drafts/legal {dpl} · dup {ov['within_model_duplicate_rate']:.1%}"
            f" · db cache hit {ov['db_cache_hit_rate']:.1%} · cross-model {ov['cross_model_team_overlap_rate']:.1%}{cp}"
        )
    print("line:", json.dumps(line)); print("Stat Points:", json.dumps(summary["stat_points"]))
    print("AG84_REPORT_DONE")


# ---------------------------------------------------------------- preflight (run-experiment step 2)
def slot_key(s):
    return (s["species"], s["ability"], s["item"], tuple(sorted(s["moves"])), tuple(sorted(s["evs"].items())))


def _normalized_parsed_slots(text):
    """Normalize parse_team_text slots to match team84.decode keys, even when unconstrained Stat Points exceed 66."""
    parsed = parse_team_text(text, blank_ends_slot=True)
    return [
        dict(
            species=T.norm(s["species"]),
            ability=T.norm(s["ability"]),
            item=T.norm(s["item"]),
            moves=[T.norm(m) for m in s["moves"]],
            evs=s["evs"],
        )
        for s in parsed
    ]


def round_trip(w, rows, repair=None):
    """Every generated field reaches the paste: re-read the paste, compare everything except any repaired Stat Alignment."""
    use_repair = MODELS[MODEL].get("repair", True) if repair is None else bool(repair)
    bad = 0
    for r in rows:
        p, _ = w.to_paste(r, repair=use_repair)
        try:
            back = T.decode(w.V, T.encode(w.V, parse_team_text(p, blank_ends_slot=True)))
        except ValueError:
            back = _normalized_parsed_slots(p)
        if sorted(map(str, map(slot_key, T.decode(w.V, r)))) != sorted(map(str, map(slot_key, back))): bad += 1
    return dict(teams=len(rows), mismatched=bad, passed=bad == 0)


def shares(field, slot_lists, top=10):
    c = Counter(x for team in slot_lists for s in team for x in (s[field] if field == "moves" else [s[field]]))
    n = sum(c.values()); return {k: round(v / n, 4) for k, v in c.most_common(top)}


def separation(V, train_keys):
    held = 0; overlap = 0
    for path in HO.files():
        team = parse_team_text(Path(path).read_text())
        try: row = T.encode(V, team)
        except ValueError: continue
        held += 1; overlap += team_key(row) in train_keys
    return dict(heldout_teams_encoded=held, overlap_with_training=overlap, passed=overlap == 0)


def team_key(row):
    return b"".join(sorted(slot_bytes(row)))


def slot_bytes(row):
    """Six slot keys: each Pokémon's 8 fields plus its 6 Stat Points."""
    r = np.asarray(row, np.int64); a, b = r[:T.COLS48].reshape(6, -1), r[T.COLS48:].reshape(6, -1)
    return [np.concatenate([a[i], b[i]]).tobytes() for i in range(6)]


def copies(rows, train):
    keys = {team_key(r) for r in train}
    index = {}
    for i, r in enumerate(train):
        for sb in slot_bytes(r): index.setdefault(sb, []).append(i)
    shared = []
    for r in rows[:64]:
        c = Counter(j for sb in set(slot_bytes(r)) for j in index.get(sb, []))
        shared.append(max(c.values()) if c else 0)
    identical = sum(team_key(r) in keys for r in rows)
    return keys, dict(generated=len(rows), identical_to_training=identical, share_identical=identical / len(rows),
                      mean_shared_slots_nearest=float(np.mean(shared)), max_shared_slots_nearest=int(max(shared)))


def controls():
    """Battle known teams through the real scorer in a private database."""
    if "MATCHUP_DB" not in os.environ: raise SystemExit("run preflight with MATCHUP_DB pointing at a private database")
    require_shuffled(); con = MDB.connect(); val = Validator()
    try:
        with con:
            con.execute("DELETE FROM team_set WHERE set_name='top50'")
            for t in json.load(open(T50.TOP50)):
                tid = MDB.add_team(con, Path(T50.resolve(t["id"])).read_text(), "vgcpastes", val)[0]
                con.execute("INSERT INTO team_set VALUES ('top50', ?, 1) ON CONFLICT (set_name, team_id) DO UPDATE SET weight = weight + 1", (tid,))
    finally:
        val.close()
    meta = [Path(T50.resolve(t["id"])).read_text() for t in json.load(open(T50.TOP50))[:6]]
    uniform = [json.loads(line)["team"] for _, line in zip(range(6), open(UNIFORM_LEGAL))]
    y = lambda ps, o: [s["score"] for s in MDB.score_pastes(con, ps, per_cell=1, seed=SEED0, origin=o)]
    a, b = y(meta, "preflight:meta"), y(uniform, "preflight:uniform")
    return dict(top50_win=float(np.mean(a)), uniform_legal_win=float(np.mean(b)), teams_each=6,
                passed=bool(0.35 < np.mean(a) < 0.65 and np.mean(b) < 0.12))


def preflight():
    w = load_model(); V = w.V; out = load_out(); pf = dict(out.get("preflight", {}))   # keeps a training_smoke probe run before training
    sampler = load_sampler(w)                               # the probes read teams drawn by the row's own decoder
    if MODELS[MODEL].get("table65"):                        # trained on the shuffled-slot table (src/train65.py)
        import train65
        d, tr_rows, _, _ = train65.load(); tr = d["X"][tr_rows].astype(np.int64)
    else:
        d = np.load(X.RES / table_of(MODELS[MODEL])); tr_rows = ~d["all_val"] & (~np.isnan(d["all_W"]) if MODELS[MODEL].get("labelled") else True)
        tr = d["all_X"][tr_rows].astype(np.int64)
    torch.manual_seed(SEED0 + 1)
    rows = sampler.sample(256, ask=0.5, guidance=GUIDANCE).cpu().numpy()
    pf["round_trip"] = round_trip(w, rows[:20])
    pf["coverage"] = dict(vocabulary="regulation tables directly", n_train=(w.info or {}).get("n_train"), dropped_by_tables=(w.info or {}).get("dropped_by_tables"),
                          explanation="teams the legal Pokémon construction tables reject are dropped before training")
    gen_slots = [T.decode(V, r) for r in rows]
    rng = np.random.default_rng(0); real_slots = [T.decode(V, tr[i]) for i in rng.choice(len(tr), 256, replace=False)]
    use_repair = MODELS[MODEL].get("repair", True)
    pf["decoder"] = dict(name=MODELS[MODEL].get("decoder", "species_first"), sampler=type(sampler).__name__, guidance=GUIDANCE, repair=use_repair)
    pf["read_teams"] = dict(pastes=[w.to_paste(r, repair=use_repair)[0] for r in rows[:20]],
                            **{f"{f}_generated": shares(f, gen_slots) for f in ("species", "item", "ability", "moves")},
                            **{f"{f}_training": shares(f, real_slots) for f in ("species", "item", "ability", "moves")})
    pf.setdefault("training_smoke", dict(skipped="the checkpoint is already trained; the loss curve is in the training log and the tracer covers the pipeline"))
    pf["controls"] = controls()
    pf["invariance"] = dict(skipped="no new scorer; every battle shuffles slots and require_shuffled refuses any other order")
    pf["repeat"] = dict(skipped="scorer unchanged since the line-up repeats run; the seed reaches the schedule through score_pastes as there")
    keys, pf["copies"] = copies(rows, tr)
    pf["separation"] = separation(V, keys)
    torch.manual_seed(SEED0); low = sampler.sample(128, ask=0.1, guidance=GUIDANCE).cpu().numpy()
    torch.manual_seed(SEED0); high = sampler.sample(128, ask=0.7, guidance=GUIDANCE).cpu().numpy()
    a, b = shares("species", [T.decode(V, r) for r in low], 8), shares("species", [T.decode(V, r) for r in high], 8)
    pf["condition"] = dict(share_teams_changed=float(np.mean((low != high).any(1))), species_low_ask=a, species_high_ask=b, passed=bool((low != high).any(1).mean() > 0.5),
                           note="direction is measured by the grid itself")
    out.setdefault("seed0", SEED0)
    out["preflight"] = pf; save(out)
    print(json.dumps({k: {x: y for x, y in v.items() if x != "pastes"} for k, v in pf.items()}, indent=1)[:6000])
    print("\n\n---\n\n".join(pf["read_teams"]["pastes"]))
    print("AG84_PREFLIGHT_DONE", "PASS" if all(v.get("passed", True) for v in pf.values()) else "FAIL")


if __name__ == "__main__":
    {"preflight": preflight, "gen": gen, "battle": battle, "offgrid": offgrid, "nudge": nudge, "report": report}[sys.argv[1]]()
