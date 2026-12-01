"""5-minute battle-free tables-off decoding-order probe on the 450k ridge Foul Play model (issue #511).

Evaluates every candidate 1-field-per-pass decoding order from #510 (plus two optional diagnostics)
on the Full-corpus 450k ridge Foul Play labels, table-free 5e-4 model (epoch 80) with the legal
Pokémon construction filter OFF (tables=False, lookahead=False), guidance 2.0, value temperature 1.0,
and top_p = 1.0:

  - 576-try first-try Showdown legality & rule-by-rule violation breakdown across representative asks
    (4/24, 10/24, 16/24) x 3 sampling seeds (1, 2, 3) x 64 first-batch tries.
  - Validator redraw cost to collect 32 Showdown-legal non-held-out teams per cell (cap 1,280 tries),
    yielding 288 legal teams per order for distinct line-ups, effective species, novelty vs. 450k and
    214k training tables, exact training copies, and Stat Points spent.
  - 256-team unconstrained legality check at ask = 0.531 (seed 12345, matching nats_check.py).
  - Decoding-order diagnostics: 1st / 6th species pass, 6-field-type fill timeline, non-top draw share,
    within-order and cross-order fill-order edit distance, column-pass Spearman correlation, and sampling
    wall-clock speed (seconds per 96 teams).
  - Interactive ECharts summary pages via code/src/echarts_chart.py.

    /tmp/vgc-pilot/.venv/bin/python code/src/tables_off_orders_probe84.py run [--smoke]
    /tmp/vgc-pilot/.venv/bin/python code/src/tables_off_orders_probe84.py report [--smoke]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, "/tmp/vgc-pilot/src")
sys.path.insert(0, str(HERE))
import lossdown as L  # before diffusion84: its imports put /tmp/vgc-pilot/src first
sys.path.insert(0, str(HERE))
import diffusion84 as M
import echarts_chart as EC
import entropy_init84 as EI
import epoch_legality as EL
import foul_play_ridge_eval as FPE
import grid_novelty as GN
import heldout as HO
import line_up_yield as LY
import nats_check as NC
import sampler84 as S
import team84 as T
from hps_generate import Validator

CHECKPOINT = "stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80"
TRAIN_TABLE_450K = "lossdata84_foul_play_ridge.npz"
TRAIN_TABLE_214K = "lossdata84_shuffled_only.npz"
OUT_DIR = Path(os.environ.get("DECODING_PROBE_OUT", Path.home() / "vgc-data" / "decoding_orders_probe_511"))
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "decoding-orders-probe-511"

ASKS = (4, 10, 16)
SEEDS = (1, 2, 3)
KEEP = 32
BATCH = 64
MAX_TRIES = 1280
GUIDANCE = 2.0
CUT_ASK = EL.ASK
CUT_SEED = EL.SEED
CUT_TEAMS = NC.LEGALITY_TEAMS
CELL_SEED0 = 20261201
NATS_CHECK_SPECIES_FIRST_LEGAL = 222 / 256  # stored 86.7% from nats_check
SIM_PER_ASK = 16  # 16 first-try teams x 3 asks = 48 fill orders per mode for cross-order edit distance

FIELD_TYPE_LABELS = ("species", "ability", "item", "move", "Stat Alignment", "Stat Points")
KEY_TO_LABEL = {"species": "species", "ability": "ability", "item": "item", "move": "move", "nature": "Stat Alignment"}
RULE_SHORT = {
    "Stat Points over 66": "Stat Points > 66",
    "move the species can't learn": "Move can't learn",
    "same move twice on one Pokémon": "Same move twice",
    "species used more than once": "Species > 1",
    "item used more than once": "Item > 1",
    "wrong Mega Stone": "Wrong Mega Stone",
    "ability the species can't have": "Ability can't have",
    "other item the species can't hold": "Other illegal item",
}
RULE_ORDER = tuple(RULE_SHORT.keys())

ARMS = (
    dict(code="species_first", reader="Species-first", family="Fixed domain", role="control"),
    dict(code="pokemon_by_pokemon", reader="Pokémon-by-Pokémon", family="Fixed domain", role="candidate"),
    dict(code="random_perm", reader="Random permutation", family="Random", role="candidate"),
    dict(code="species_then_random_perm", reader="Random set after species", family="Domain + random", role="candidate"),
    dict(code="confidence", reader="Top-probability confidence", family="Adaptive (pick-then-draw)", role="candidate"),
    dict(code="margin", reader="Top-2 probability margin", family="Adaptive (pick-then-draw)", role="candidate"),
    dict(code="entropy", reader="Lowest entropy", family="Adaptive (pick-then-draw)", role="candidate"),
    dict(code="norm_entropy", reader="Vocabulary-normalized entropy", family="Adaptive (pick-then-draw)", role="candidate"),
    dict(code="tempered_confidence_t1", reader="Position-tempered confidence (position temperature 1)", family="Adaptive (stochastic order)", role="candidate"),
    dict(code="surest_draw", reader="Surest-draw", family="Adaptive (draw-first)", role="candidate"),
    dict(code="species_then_confidence", reader="Confidence set after species", family="Domain + adaptive", role="candidate"),
    dict(code="reverse_species_last", reader="Reverse, species last", family="Diagnostic", role="diagnostic"),
    dict(code="entropy_init_t1", reader="Entropy-first confidence (temperature 1)", family="Diagnostic", role="diagnostic"),
    dict(code="rand_plain", reader="Binomial random, independent unmasking", family="Diagnostic", role="diagnostic"),
)
ARM_BY_CODE = {a["code"]: a for a in ARMS}


def _col_field_type(col):
    return "Stat Points" if col >= M.STAT0 else KEY_TO_LABEL[L.KEY_OF_COL[col]]


def _save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, path)


def _sync_device():
    dev_type = torch.device(M.DEV).type
    if dev_type == "mps":
        torch.mps.synchronize()
    elif dev_type == "cuda":
        torch.cuda.synchronize()


def _sample_batch(sampler, n, ask, seed):
    """Draw one tables-off batch, returning (rows [n,84], fill_orders [n,84], non_top [n], seconds)."""
    _sync_device()
    t0 = time.perf_counter()
    rows = sampler.sample(n, ask=ask, guidance=GUIDANCE, seed=seed).cpu().numpy()
    _sync_device()
    elapsed = time.perf_counter() - t0
    refs = sampler.last_refusals or []
    orders = np.array([r["fill_order"] for r in refs], dtype=np.int16)
    non_top = np.array([r["non_top_fields"] for r in refs], dtype=np.int16)
    return rows, orders, non_top, elapsed


def _validate_batch(model, val, rows):
    """Validate each row with Showdown after Stat Alignment repair; return per-row (paste, slots, err_count, is_legal)."""
    out = []
    for row in rows:
        paste, slots = model.to_paste(row, repair=True)
        err = val(paste)
        n_err = 0 if err is None else len(EL.errors(err))
        out.append((paste, slots, n_err, err is None))
    return out


def _probe_cell(model, sampler, val, ask_num, seed, keep, batch, max_tries):
    """Run batch 1 (first-try diagnostics) and continue redrawing until `keep` legal non-held-out teams."""
    cell_seed = CELL_SEED0 + 100 * ask_num + seed
    ask = ask_num / 24.0
    rows0, orders0, non_top0, sec0 = _sample_batch(sampler, batch, ask, cell_seed)
    checked0 = _validate_batch(model, val, rows0)
    breaks0 = EL.rule_breaks(model, rows0)
    first_legal = [int(ok) for _, _, _, ok in checked0]
    first_err_counts = [int(ne) for _, _, ne, _ in checked0]

    kept_pastes, kept_rows, kept_sp = [], [], []
    tried, rejected, heldout, batch_idx = 0, 0, 0, 0
    total_sample_sec, total_sampled = sec0, len(rows0)
    cur_rows, cur_checked = rows0, checked0

    while len(kept_pastes) < keep and tried < max_tries:
        for row, (paste, slots, _, ok) in zip(cur_rows, cur_checked):
            tried += 1
            if not ok:
                rejected += 1
            elif HO.is_heldout_text(paste):
                heldout += 1
            else:
                kept_pastes.append(paste)
                kept_rows.append(row.tolist())
                kept_sp.append([sum(s["evs"].values()) for s in slots])
            if len(kept_pastes) >= keep or tried >= max_tries:
                break
        if len(kept_pastes) >= keep or tried >= max_tries:
            break
        batch_idx += 1
        next_n = min(batch, max_tries - tried)
        cur_rows, _, _, sec_extra = _sample_batch(sampler, next_n, ask, cell_seed + 10_000 * batch_idx)
        total_sample_sec += sec_extra
        total_sampled += len(cur_rows)
        cur_checked = _validate_batch(model, val, cur_rows)

    return dict(
        numerator=ask_num,
        ask=ask,
        seed=seed,
        first_batch_n=len(rows0),
        first_legal_count=int(sum(first_legal)),
        first_errors_sum=int(sum(first_err_counts)),
        first_rule_counts={r: int(breaks0[r].sum()) for r in RULE_ORDER},
        first_orders=orders0,
        first_non_top=non_top0,
        redraw_tries=tried,
        redraw_rejected=rejected,
        heldout_dropped=heldout,
        cap_hit=len(kept_pastes) < keep,
        kept_n=len(kept_pastes),
        kept_pastes=kept_pastes,
        kept_rows=kept_rows,
        kept_sp=kept_sp,
        div=FPE.subset_diversity(kept_pastes, cell_seed),
        sample_seconds=total_sample_sec,
        sampled_teams=total_sampled,
    )


def _probe_256_at_cut(model, sampler, val, n_teams):
    """Unconstrained legality check at ask = 0.531, seed 12345 (matching nats_check.first_try_legality)."""
    rows, _, _, sec = _sample_batch(sampler, n_teams, CUT_ASK, CUT_SEED)
    checked = _validate_batch(model, val, rows)
    legal_count = sum(int(ok) for _, _, _, ok in checked)
    err_sum = sum(ne for _, _, ne, _ in checked)
    shares = EL.rule_shares(model, rows)
    return dict(
        teams=n_teams,
        ask=CUT_ASK,
        seed=CUT_SEED,
        legal_share=legal_count / n_teams,
        legal_count=legal_count,
        errors_per_team=err_sum / n_teams,
        rule_shares=shares,
        seconds=round(sec, 3),
    )


def _species_and_field_timing(all_orders):
    """From [N, 84] 0-indexed fill orders, compute 1-indexed pass stats for species and all 6 field types."""
    n = len(all_orders)
    pass_of_col = np.empty_like(all_orders)
    rows = np.arange(n)[:, None]
    pass_of_col[rows, all_orders] = np.arange(1, M.COLS + 1, dtype=all_orders.dtype)[None, :]
    sp_passes = np.sort(pass_of_col[:, S.SPECIES], axis=1)
    cum_species = [(sp_passes <= p).sum(axis=1).mean() for p in range(1, M.COLS + 1)]
    by_type = {}
    for label in FIELD_TYPE_LABELS:
        cols = [c for c in range(M.COLS) if _col_field_type(c) == label]
        by_type[label] = float(pass_of_col[:, cols].mean())
    return dict(
        first_species_pass=float(sp_passes[:, 0].mean()),
        sixth_species_pass=float(sp_passes[:, -1].mean()),
        mean_species_pass=float(sp_passes.mean()),
        field_type_mean_pass=by_type,
        column_mean_pass=[float(v) for v in pass_of_col.mean(axis=0)],
        species_cum_by_pass=[round(float(v), 4) for v in cum_species],
    )


def _balanced_orders_by_ask(cells, cap_per_ask):
    """Group first-try fill orders by ask, sampling evenly across all sampling seeds up to cap_per_ask."""
    by_ask = {}
    for c in cells:
        by_ask.setdefault(c["numerator"], []).append(c["first_orders"])
    out = {}
    for k, chunks in sorted(by_ask.items()):
        per_seed = max(1, cap_per_ask // len(chunks))
        out[k] = np.concatenate([ch[:per_seed] for ch in chunks], axis=0)[:cap_per_ask]
    return out


def _within_order_edit(cells):
    """Mean pairwise normalized Levenshtein edit distance (/84) within each ask, balanced across sampling seeds."""
    per_ask = {
        str(k): (float(EI.edit_distances(arr).mean() / M.COLS) if len(arr) > 1 else 0.0)
        for k, arr in _balanced_orders_by_ask(cells, 48).items()
    }
    return dict(mean=float(np.mean(list(per_ask.values()))) if per_ask else 0.0, by_ask=per_ask)


def _select_sample_orders(cells, per_ask=SIM_PER_ASK):
    """Collect up to `per_ask` first-try fill orders per ask, balanced across all sampling seeds."""
    return np.concatenate(list(_balanced_orders_by_ask(cells, per_ask).values()), axis=0).tolist()


def _summarize_arm(spec, cells, cut_256, train_lu_450k, train_lu_214k, train_keys_450k):
    total_first = sum(c["first_batch_n"] for c in cells)
    total_first_legal = sum(c["first_legal_count"] for c in cells)
    total_first_errs = sum(c["first_errors_sum"] for c in cells)
    rule_shares = {r: sum(c["first_rule_counts"][r] for c in cells) / total_first for r in RULE_ORDER}

    per_ask = {}
    for k in sorted({c["numerator"] for c in cells}):
        at = [c for c in cells if c["numerator"] == k]
        n_k = sum(c["first_batch_n"] for c in at)
        pastes_k = [p for c in at for p in c["kept_pastes"]]
        lus_k = [LY.line_up(p) for p in pastes_k]
        per_ask[str(k)] = dict(
            first_try_legal=sum(c["first_legal_count"] for c in at) / n_k,
            redraw_tries_mean=float(np.mean([c["redraw_tries"] for c in at])),
            kept=len(pastes_k),
            distinct_lineups=len(set(lus_k)),
        )

    all_pastes = [p for c in cells for p in c["kept_pastes"]]
    all_lus = [LY.line_up(p) for p in all_pastes]
    all_rows = [r for c in cells for r in c["kept_rows"]]
    all_sp = [v for c in cells for team_sp in c["kept_sp"] for v in team_sp]
    all_orders = np.concatenate([c["first_orders"] for c in cells], axis=0)
    all_non_top = np.concatenate([c["first_non_top"] for c in cells], axis=0)
    timing = _species_and_field_timing(all_orders)
    within_ed = _within_order_edit(cells)
    total_sec = sum(c["sample_seconds"] for c in cells)
    total_sampled = sum(c["sampled_teams"] for c in cells)

    peak_k = str(max(int(k) for k in per_ask))
    return dict(
        **spec,
        first_try_tries=total_first,
        first_try_legal=total_first_legal / total_first,
        errors_per_team=total_first_errs / total_first,
        rule_shares=rule_shares,
        cut_256=cut_256,
        per_ask=per_ask,
        redraw_tries_mean=float(np.mean([c["redraw_tries"] for c in cells])),
        redraw_tries_max=int(max(c["redraw_tries"] for c in cells)),
        cap_hits=int(sum(int(c["cap_hit"]) for c in cells)),
        cells_total=len(cells),
        heldout_dropped=int(sum(c["heldout_dropped"] for c in cells)),
        legal_kept=len(all_pastes),
        distinct_lineups=len(set(all_lus)),
        peak_ask_distinct_lineups=per_ask[peak_k]["distinct_lineups"],
        effective_species=float(np.mean(eff_vals)) if (eff_vals := [c["div"]["effective_species"] for c in cells if c.get("div")]) else 0.0,
        novel_450k=float(np.mean([lu not in train_lu_450k for lu in all_lus])) if all_lus else 0.0,
        novel_214k=float(np.mean([lu not in train_lu_214k for lu in all_lus])) if all_lus else 0.0,
        exact_copy_450k=float(np.mean([EL.team_key(r) in train_keys_450k for r in all_rows])) if all_rows else 0.0,
        mean_stat_points=float(np.mean(all_sp)) if all_sp else 0.0,
        share_stat_points_66=float(np.mean([v == 66 for v in all_sp])) if all_sp else 0.0,
        non_top_draw_share=float(all_non_top.mean() / M.COLS),
        within_order_edit=within_ed,
        seconds_per_96=float(total_sec * 96.0 / max(total_sampled, 1)),
        total_sample_seconds=round(total_sec, 2),
        timing=timing,
        sample_orders=_select_sample_orders(cells),
        sample_pastes=all_pastes[:3],
    )


def _load_training_references():
    """Load 450k and 214k training line-ups plus exact 450k team keys for novelty and copy checks."""
    lu_214k = GN.training_line_ups(TRAIN_TABLE_214K)
    lu_450k = GN.training_line_ups(TRAIN_TABLE_450K)
    raw = np.load(LY.X.RES / TRAIN_TABLE_450K)
    keep = ~raw["all_val"] & ~np.isnan(raw["all_W"])
    keys_450k = EL.team_keys(raw["all_X"][keep])
    return lu_450k, lu_214k, keys_450k


def _round_trip_check(model, val, rows):
    """Verify decode -> paste -> Showdown validate -> re-encode preserves all 84 generated fields (canonical key)."""
    checked, matched = 0, 0
    for row in rows[:20]:
        row_arr = np.asarray(row, dtype=np.int64)
        _, slots = model.to_paste(row_arr, repair=False)
        reencoded = T.encode(model.V, slots)
        paste_rep, _ = model.to_paste(row_arr, repair=True)
        if EL.team_key(row_arr) == EL.team_key(reencoded) and val(paste_rep) is None:
            matched += 1
        checked += 1
    return dict(teams_checked=checked, matched=matched, passed=checked > 0 and matched == checked)


def _run_preflight(model, val, arms_out, ck_path, sample_rows):
    """Build-experiment preflight checks saved into probe_results.json."""
    sf = arms_out.get("species_first")
    repro_ok = None
    repro_share = None
    if sf is not None:
        repro_share = sf["cut_256"]["legal_share"]
        repro_ok = abs(repro_share - NATS_CHECK_SPECIES_FIRST_LEGAL) <= 0.01

    cond_check = None
    if sf is not None:
        cond_check = {k: round(v["first_try_legal"], 4) for k, v in sf["per_ask"].items()}

    return dict(
        checkpoint=ck_path.name,
        checkpoint_sha256=hashlib.sha256(ck_path.read_bytes()).hexdigest(),
        device=str(M.DEV),
        tables=False,
        lookahead=False,
        guidance=GUIDANCE,
        temperature=1.0,
        top_p=1.0,
        nats_check_repro=dict(expected=round(NATS_CHECK_SPECIES_FIRST_LEGAL, 4), got=repro_share, passed=repro_ok),
        round_trip=_round_trip_check(model, val, sample_rows),
        condition_ask_first_try_legal=cond_check,
        sample_teams={c: arms_out[c]["sample_pastes"][:2] for c in ("species_first", "species_then_confidence", "norm_entropy", "surest_draw") if c in arms_out},
    )


def _cross_edit_distance(orders_a, orders_b):
    """Mean normalized Levenshtein edit distance (/84) between pairs (orders_a[i], orders_b[i])."""
    a = np.asarray(orders_a, dtype=np.int16)
    b = np.asarray(orders_b, dtype=np.int16)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    length = a.shape[1]
    prev = np.tile(np.arange(length + 1, dtype=np.int16), (n, 1))
    for r in range(1, length + 1):
        cur = np.empty_like(prev)
        cur[:, 0] = r
        sub = prev[:, :-1] + (a[:, r - 1:r] != b)
        best = np.minimum(prev[:, 1:] + 1, sub)
        for c in range(1, length + 1):
            cur[:, c] = np.minimum(best[:, c - 1], cur[:, c - 1] + 1)
        prev = cur
    return float(prev[:, length].mean() / length)


def compute_pairwise_similarity(arms_out):
    """14x14 Spearman correlation of mean column fill passes + cross-order normalized edit distance."""
    codes = [a["code"] for a in ARMS if a["code"] in arms_out]
    n = len(codes)
    spearman_mat = [[1.0] * n for _ in range(n)]
    edit_mat = [[0.0] * n for _ in range(n)]
    for i, ci in enumerate(codes):
        pi = arms_out[ci]["timing"]["column_mean_pass"]
        oi = arms_out[ci]["sample_orders"]
        edit_mat[i][i] = round(arms_out[ci]["within_order_edit"]["mean"], 4)
        for j in range(i + 1, n):
            cj = codes[j]
            pj = arms_out[cj]["timing"]["column_mean_pass"]
            rho = NC.spearman(pi, pj)
            rho = 0.0 if rho is None else round(float(rho), 4)
            ed = round(_cross_edit_distance(oi, arms_out[cj]["sample_orders"]), 4)
            spearman_mat[i][j] = spearman_mat[j][i] = rho
            edit_mat[i][j] = edit_mat[j][i] = ed
    return dict(codes=codes, column_pass_spearman=spearman_mat, cross_order_edit_distance=edit_mat)


def run_probe(out_dir=OUT_DIR, smoke=False, selected_modes=None, fresh=False):
    out_dir = Path(out_dir)
    res_path = out_dir / ("probe_results_smoke.json" if smoke else "probe_results.json")
    state = {"arms": {}} if fresh or not res_path.exists() else json.loads(res_path.read_text())
    asks = (4, 16) if smoke else ASKS
    seeds = (1,) if smoke else SEEDS
    keep = 4 if smoke else KEEP
    batch = 8 if smoke else BATCH
    max_tries = 64 if smoke else MAX_TRIES
    cut_teams = 16 if smoke else CUT_TEAMS

    ck_path = L.CK / f"{CHECKPOINT}.pt"
    if not ck_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ck_path}")
    print(f"Loading {ck_path.name} on {M.DEV}...", flush=True)
    model = M.Model84.load(ck_path)
    lu_450k, lu_214k, keys_450k = _load_training_references()
    val = Validator()
    modes = [a for a in ARMS if selected_modes is None or a["code"] in selected_modes]

    t_all = time.perf_counter()
    rt_rows = []
    try:
        for spec in modes:
            code = spec["code"]
            if code in state["arms"] and not smoke:
                print(f"[{code}] cached — skipping (delete from JSON to re-run)", flush=True)
                continue
            t0 = time.perf_counter()
            sampler = S.Sampler84(model, code, tables=False)
            cells = [
                _probe_cell(model, sampler, val, k, s, keep, batch, max_tries)
                for k in asks
                for s in seeds
            ]
            if code == "species_first" or not rt_rows:
                rt_rows = [r for c in cells for r in c["kept_rows"]][:20]
            cut_256 = _probe_256_at_cut(model, sampler, val, cut_teams)
            summary = _summarize_arm(spec, cells, cut_256, lu_450k, lu_214k, keys_450k)
            state["arms"][code] = summary
            state["config"] = dict(asks=list(asks), seeds=list(seeds), keep=keep, batch=batch,
                                   max_tries=max_tries, guidance=GUIDANCE, cut_teams=cut_teams, smoke=smoke)
            _save_json(res_path, state)
            print(
                f"  {code:26s} 576-legal {summary['first_try_legal']:5.1%} · "
                f"256-legal {summary['cut_256']['legal_share']:5.1%} · "
                f"LU {summary['distinct_lineups']:3d}/{summary['legal_kept']} · "
                f"eff {summary['effective_species']:4.1f} · "
                f"sp1/6 {summary['timing']['first_species_pass']:4.1f}/{summary['timing']['sixth_species_pass']:4.1f} · "
                f"{time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        if rt_rows or "preflight" not in state:
            state["preflight"] = _run_preflight(model, val, state["arms"], ck_path, rt_rows)
        state["pairwise_similarity"] = compute_pairwise_similarity(state["arms"])
        if rt_rows or "total_wall_seconds" not in state:
            state["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
        _save_json(res_path, state)
    finally:
        val.close()
    print(f"PROBE_RUN_DONE ({time.perf_counter() - t_all:.1f}s) -> {res_path}", flush=True)
    return res_path


def _sorted_arms(arms_out):
    return sorted(arms_out.values(), key=lambda a: (-a["first_try_legal"], -a["distinct_lineups"]))


def _sync_arm_metadata(arms_out):
    """Refresh reader names, families, and roles from ARM_BY_CODE so report edits take effect without resampling."""
    for code, entry in arms_out.items():
        if code in ARM_BY_CODE:
            for k in ("reader", "family", "role"):
                entry[k] = ARM_BY_CODE[code][k]


def _probe_counts(ordered):
    first_n = ordered[0]["first_try_tries"] if ordered else 0
    cut_n = ordered[0]["cut_256"]["teams"] if ordered else 0
    kept_n = max((a["legal_kept"] for a in ordered), default=0)
    top_ask = max((int(k) for a in ordered for k in a.get("per_ask", {})), default=16)
    top_ask_kept = max((a["per_ask"].get(str(top_ask), {}).get("kept", 0) for a in ordered), default=0)
    return first_n, cut_n, kept_n, top_ask, top_ask_kept


def format_summary_markdown(data):
    _sync_arm_metadata(data["arms"])
    ordered = _sorted_arms(data["arms"])
    first_n, cut_n, _kept_n, top_ask, _top_ask_kept = _probe_counts(ordered)
    lines = [
        "### Main Probe Comparison Table",
        "",
        "*Shared by every arm: 84 passes (1 field per pass except binomial random), plain masking with carry-over, value temperature 1.0, nucleus share 1.0, classifier-free guidance 2.0, legal Pokémon construction filter off, lookahead off, Showdown validator redraw, on the Full-corpus 450k ridge Foul Play labels, table-free 5e-4 model (epoch 80). Novelty compares legal line-ups against the 450k ridge-labelled and 214k shuffled training corpora.*",
        "",
        f"| Decoding order | Role | Code ID | {first_n}-try legal | {cut_n}-team (ask 0.531) legal | Errors / team | Redraw tries / cell (cap hits) | Legal kept | Distinct line-ups (highest ask {top_ask}/24) | Effective species (5-team subsets) | Novel (450k ridge / 214k shuffled) | Mean Stat Points (=66) | 1st / 6th species draw | Non-top draws | Within-order edit distance | Seconds / 96 teams |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in ordered:
        t = a["timing"]
        lines.append(
            f"| {a['reader']} | {a['role'].capitalize()} | `{a['code']}` | {a['first_try_legal']:.1%} | {a['cut_256']['legal_share']:.1%} | "
            f"{a['errors_per_team']:.2f} | {a['redraw_tries_mean']:.1f} ({a['cap_hits']}/{a['cells_total']}) | "
            f"{a['legal_kept']} | {a['distinct_lineups']} ({a['peak_ask_distinct_lineups']}) | "
            f"{a['effective_species']:.1f} | {a['novel_450k']:.1%} / {a['novel_214k']:.1%} | "
            f"{a['mean_stat_points']:.1f} ({a['share_stat_points_66']:.0%}) | "
            f"{t['first_species_pass']:.1f} / {t['sixth_species_pass']:.1f} | "
            f"{a['non_top_draw_share']:.1%} | {a['within_order_edit']['mean']:.2f} | {a['seconds_per_96']:.1f} |"
        )
    lines += [
        "",
        f"### Rule-by-Rule Violation Shares ({first_n} First-Try Draws)",
        "",
        f"| Decoding order | {first_n}-try legal | " + " | ".join(RULE_SHORT[r] for r in RULE_ORDER) + " |",
        "| --- | ---: | " + " | ".join("---:" for _ in RULE_ORDER) + " |",
    ]
    for a in ordered:
        rs = a["rule_shares"]
        lines.append(
            f"| {a['reader']} | {a['first_try_legal']:.1%} | "
            + " | ".join(f"{rs[r]:.1%}" for r in RULE_ORDER) + " |"
        )
    return "\n".join(lines) + "\n"


def _pareto_frontier(items):
    """Upper-right Pareto frontier maximizing (first_try_legal, distinct_lineups), sorted by legality ascending."""
    pts = sorted(items, key=lambda a: (-a["first_try_legal"], -a["distinct_lineups"]))
    front, best_lu = [], -1
    for a in pts:
        if a["distinct_lineups"] > best_lu:
            front.append(a)
            best_lu = a["distinct_lineups"]
    return list(reversed(front))


def _pareto_subtitle(cand_front, candidates, ctrl, first_n):
    """Dynamic factual subtitle describing the sample Pareto frontier and its binomial standard error."""
    se_pp = 100.0 * (0.68 * 0.32 / max(first_n, 1)) ** 0.5
    best_non_collapsed = max((a for a in cand_front if a["distinct_lineups"] >= ctrl["distinct_lineups"]),
                             key=lambda a: a["first_try_legal"], default=None)
    if best_non_collapsed is None:
        return f"Upper-right is higher legality and higher line-up diversity ({len(cand_front)} >50% candidates on the sample frontier; SE ~{se_pp:.1f} pp per arm)."
    beaten = [
        a for a in candidates
        if a["code"] not in (best_non_collapsed["code"], ctrl["code"])
        and a["first_try_legal"] <= best_non_collapsed["first_try_legal"]
        and a["distinct_lineups"] <= best_non_collapsed["distinct_lineups"]
    ]
    return (
        f"Upper-right is higher legality and higher line-up diversity ({len(cand_front)} >50% candidates on the sample frontier; "
        f"binomial SE ~{se_pp:.1f} pp per arm). {best_non_collapsed['reader']} sits ahead of {ctrl['reader']} (control) "
        f"and {len(beaten)} other candidates on both sample axes."
    )


def _scatter_point(a, label_pos="right"):
    return dict(
        value=[round(a["first_try_legal"] * 100, 2), a["distinct_lineups"]],
        name=a["reader"],
        code=a["code"],
        cut256=round(a["cut_256"]["legal_share"] * 100, 1),
        eff=round(a["effective_species"], 1),
        novel=round(a["novel_450k"] * 100, 1),
        peak16=a["peak_ask_distinct_lineups"],
        redraw=round(a["redraw_tries_mean"], 1),
        label=dict(position=label_pos),
    )


def _chart_legality_vs_diversity(ordered, fig_dirs):
    first_n, cut_n, kept_n, top_ask, top_ask_kept = _probe_counts(ordered)
    candidates = [a for a in ordered if a["role"] != "diagnostic" and a["first_try_legal"] >= 0.5]
    cand_front = _pareto_frontier(candidates)
    front_codes = {a["code"] for a in cand_front}
    ctrl = next((a for a in ordered if a["code"] == "species_first"), ordered[0])
    diag_rev = next((a for a in ordered if a["code"] == "reverse_species_last"), None)

    dominated_cands = [a for a in candidates if a["role"] == "candidate" and a["code"] not in front_codes]
    diagnostics = [a for a in ordered if a["role"] == "diagnostic" or (a["role"] == "candidate" and a["first_try_legal"] < 0.5)]

    series = [
        dict(
            type="line",
            name="Candidate Pareto frontier (>50% legal)",
            color="#059669",
            symbol="none",
            lineStyle=dict(width=2.6),
            areaStyle=dict(color="#059669", opacity=0.07),
            emphasis=dict(focus="series"),
            tooltip=dict(show=False),
            data=[[round(a["first_try_legal"] * 100, 2), a["distinct_lineups"]] for a in cand_front],
        ),
        dict(
            type="scatter",
            name="On candidate Pareto frontier",
            color="#059669",
            symbolSize=15,
            itemStyle=dict(borderColor="#ffffff", borderWidth=1.5),
            emphasis=dict(focus="series"),
            label=dict(show=True, distance=8, fontSize=11, fontWeight="bold", formatter="js:p => p.data.name"),
            data=[
                _scatter_point(a, "left" if a["code"] == "surest_draw" else "top" if a["code"] == "tempered_confidence_t1" else "right")
                for a in cand_front
            ],
        ),
        dict(
            type="scatter",
            name=f"{ctrl['reader']} (control)",
            color="#2563eb",
            symbol="diamond",
            symbolSize=15,
            itemStyle=dict(borderColor="#ffffff", borderWidth=1.5),
            emphasis=dict(focus="series"),
            label=dict(show=True, position="bottom", distance=8, fontSize=11, fontWeight="bold", formatter="js:p => p.data.name"),
            data=[_scatter_point(ctrl, "bottom")],
        ),
        dict(
            type="scatter",
            name="Dominated candidates (>50% legal)",
            color="#7c3aed",
            symbolSize=10,
            itemStyle=dict(opacity=0.72),
            emphasis=dict(focus="series"),
            label=dict(show=False),
            data=[_scatter_point(a) for a in dominated_cands],
        ),
        dict(
            type="scatter",
            name="Diagnostics",
            color="#94a3b8",
            symbol="rect",
            symbolSize=10,
            itemStyle=dict(opacity=0.8),
            emphasis=dict(focus="series"),
            label=dict(show=True, position="top", distance=6, fontSize=10, formatter="js:p => p.data.code === 'reverse_species_last' ? p.data.name : ''"),
            data=[_scatter_point(a, "top") for a in diagnostics],
        ),
    ]
    if diag_rev is not None and cand_front:
        series.insert(1, dict(
            type="line",
            name="Extension below 50% bar",
            color="#94a3b8",
            symbol="none",
            lineStyle=dict(width=1.4, type="dashed"),
            emphasis=dict(focus="series"),
            tooltip=dict(show=False),
            data=[
                [round(diag_rev["first_try_legal"] * 100, 2), diag_rev["distinct_lineups"]],
                [round(cand_front[0]["first_try_legal"] * 100, 2), cand_front[0]["distinct_lineups"]],
            ],
        ))
    series[0]["markLine"] = dict(
        silent=True,
        symbol="none",
        lineStyle=dict(type="dashed", color="#6f6e69", width=1.2),
        data=[dict(xAxis=50, label=dict(formatter="50% legality bar", position="insideStartBottom", distance=6))],
    )
    x_min = min(40, max(0, int(min(a["first_try_legal"] * 100 for a in ordered)) - 5))
    y_max = max(240, max(a["distinct_lineups"] for a in ordered) + 25)
    opt = dict(
        grid=dict(left=64, right=32, top=84, bottom=56),
        legend=dict(top=0),
        dataZoom=[dict(type="inside", xAxisIndex=0), dict(type="inside", yAxisIndex=0)],
        tooltip=dict(
            trigger="item",
            formatter=(
                f"js:p => p.data.name + ' (' + p.data.code + ')<br>{first_n}-try legal: ' + p.data.value[0] + "
                f"'% · {cut_n}-team (ask 0.531): ' + p.data.cut256 + '%<br>Distinct line-ups: ' + p.data.value[1] + "
                f"' (highest ask {top_ask}/24: ' + p.data.peak16 + '/{top_ask_kept})<br>Effective species (5-team subsets): ' + "
                "p.data.eff + ' · Novel vs. 450k ridge corpus: ' + p.data.novel + '%<br>Redraw tries per cell: ' + p.data.redraw"
            ),
        ),
        xAxis=dict(type="value", min=x_min, max=100, name=f"First-try Showdown legality ({first_n} tries, %)", nameLocation="middle", nameGap=34),
        yAxis=dict(type="value", min=0, max=y_max, name=f"Distinct line-ups (up to {kept_n} legal teams)", nameLocation="middle", nameGap=46),
        series=series,
        animation=False,
    )
    for d in fig_dirs:
        EC.write_chart(
            opt,
            Path(d) / "legality_vs_diversity.html",
            title="Pareto frontier of decoding orders without the legal Pokémon construction filter",
            subtitle=_pareto_subtitle(cand_front, candidates, ctrl, first_n),
            note="Full-corpus 450k ridge Foul Play labels, table-free 5e-4 model (epoch 80), legal Pokémon construction filter off, lookahead off, value temperature 1.0, nucleus share 1.0, guidance 2.0. Hover any purple dot for dominated candidates; scroll to zoom.",
            height=480,
        )


def _chart_rule_violations(ordered, fig_dirs):
    first_n, *_ = _probe_counts(ordered)
    names = [a["reader"] for a in reversed(ordered)]
    colors = ["#dc2626", "#ea580c", "#f59e0b", "#7c3aed", "#2563eb", "#0891b2", "#059669", "#64748b"]
    series = [
        dict(
            type="bar",
            name=RULE_SHORT[r],
            stack="rules",
            color=colors[idx],
            emphasis=dict(focus="series"),
            data=[round(a["rule_shares"][r] * 100, 2) for a in reversed(ordered)],
        )
        for idx, r in enumerate(RULE_ORDER)
    ]
    opt = dict(
        grid=dict(left=285, right=28, top=84, bottom=48),
        legend=dict(top=0),
        tooltip=dict(trigger="axis", axisPointer=dict(type="shadow"), valueFormatter="js:v => v.toFixed(1) + '%'"),
        xAxis=dict(type="value", name=f"Sum of rule violation shares across {first_n} first-try draws (%)", nameLocation="middle", nameGap=30),
        yAxis=dict(type="category", data=names, axisLabel=dict(fontSize=11)),
        series=series,
        animation=False,
    )
    for d in fig_dirs:
        EC.write_chart(
            opt,
            Path(d) / "rule_violations_breakdown.html",
            title=f"Rule-by-rule violation breakdown across decoding orders (filter off, {first_n} first-try draws)",
            subtitle=f"Teams can break multiple rules at once; each segment is the share of {first_n} draws breaking that rule. Ordered by first-try legality (highest at top).",
            note="Measured directly on raw 84-field tokens via per-rule token compatibility checks on the Full-corpus 450k ridge Foul Play labels, table-free 5e-4 model (epoch 80).",
            height=520,
        )


def _chart_field_timing(ordered, fig_dirs):
    first_n, *_ = _probe_counts(ordered)
    names = [a["reader"] for a in reversed(ordered)]
    ft_colors = {
        "species": "#2563eb",
        "ability": "#7c3aed",
        "item": "#db2777",
        "move": "#059669",
        "Stat Alignment": "#d97706",
        "Stat Points": "#64748b",
    }
    series = [
        dict(
            type="scatter",
            name=label.capitalize() if label[0].islower() else label,
            color=ft_colors[label],
            symbolSize=10,
            emphasis=dict(focus="series"),
            data=[[round(a["timing"]["field_type_mean_pass"][label], 1), idx] for idx, a in enumerate(reversed(ordered))],
        )
        for label in FIELD_TYPE_LABELS
    ]
    series.append(dict(
        type="scatter",
        name="6th species draw",
        color="#0b0b0b",
        symbol="diamond",
        symbolSize=9,
        emphasis=dict(focus="series"),
        data=[[round(a["timing"]["sixth_species_pass"], 1), idx] for idx, a in enumerate(reversed(ordered))],
    ))
    opt = dict(
        grid=dict(left=285, right=28, top=64, bottom=52),
        legend=dict(top=0),
        tooltip=dict(trigger="axis", axisPointer=dict(type="shadow"), valueFormatter="js:v => 'Draw ' + (Array.isArray(v) ? v[0] : v)"),
        xAxis=dict(type="value", min=1, max=84, name="Mean fill order position (1 = first draw, 84 = last draw)", nameLocation="middle", nameGap=32),
        yAxis=dict(type="category", data=names, axisLabel=dict(fontSize=11)),
        series=series,
        animation=False,
    )
    for d in fig_dirs:
        EC.write_chart(
            opt,
            Path(d) / "field_timing_and_species_pass.html",
            title="When each decoding order fills species versus set fields and Stat Points (draws 1–84)",
            subtitle=f"Each dot is the mean draw index of that field type over {first_n} first-try draws; black diamond marks the 6th (last) species draw.",
            note="Draw index equals pass index 1–84 for strict 1-field-per-pass orders; Binomial random, independent unmasking breaks same-pass multi-field ties in species-first order. Legal Pokémon construction filter off, guidance 2.0.",
            height=520,
        )


def _chart_cross_similarity(data, fig_dirs):
    sim = data["pairwise_similarity"]
    codes = sim["codes"]
    labels = [ARM_BY_CODE[c]["reader"] for c in codes]
    rho = sim["column_pass_spearman"]
    ed = sim["cross_order_edit_distance"]
    cells = [
        [j, i, round(rho[i][j], 2), round(ed[i][j], 2)]
        for i in range(len(codes))
        for j in range(len(codes))
    ]
    opt = dict(
        grid=dict(left=275, right=72, top=28, bottom=195),
        tooltip=dict(
            position="top",
            formatter="js:p => 'Spearman rho: ' + p.data.value[2].toFixed(2) + ' · Fill-order edit distance: ' + p.data.value[3].toFixed(2) + '<br>' + p.name",
        ),
        xAxis=dict(type="category", data=labels, axisLabel=dict(rotate=40, fontSize=10)),
        yAxis=dict(type="category", data=labels, axisLabel=dict(fontSize=10)),
        visualMap=dict(
            dimension=2,
            min=-1,
            max=1,
            calculable=True,
            orient="vertical",
            right=8,
            top="middle",
            inRange=dict(color=["#2563eb", "#f8fafc", "#dc2626"]),
        ),
        series=[dict(
            type="heatmap",
            name="Column-order Spearman correlation",
            data=[dict(value=c, name=f"{labels[c[1]]} vs. {labels[c[0]]}") for c in cells],
            label=dict(show=True, fontSize=9, color="#111827", formatter="js:p => p.data.value[2].toFixed(2)"),
            emphasis=dict(itemStyle=dict(shadowBlur=8, shadowColor="rgba(0,0,0,0.35)")),
        )],
        animation=False,
    )
    for d in fig_dirs:
        EC.write_chart(
            opt,
            Path(d) / "cross_order_similarity.html",
            title="Pairwise decoding-order similarity: column fill-order Spearman correlation and edit distance",
            subtitle="Cell value is Spearman rho between two orders' 84-column mean fill positions (+1 = same progression, -1 = reversed); hover for normalized Levenshtein fill-order edit distance.",
            note="Diagonal edit distance is within-order mean pairwise edit distance across teams at the same ask (0.00 for fixed orders). Random permutation column means are flat near 42.5 (small Spearman entries are sampling noise); Binomial random breaks same-pass ties in species-first order.",
            height=640,
        )


def write_report(out_dir=OUT_DIR, smoke=False, artifacts_dir=None):
    out_dir = Path(out_dir)
    res_path = out_dir / ("probe_results_smoke.json" if smoke else "probe_results.json")
    data = json.loads(res_path.read_text())
    _sync_arm_metadata(data["arms"])
    if "pairwise_similarity" not in data:
        data["pairwise_similarity"] = compute_pairwise_similarity(data["arms"])
    _save_json(res_path, data)
    md = format_summary_markdown(data)
    md_path = out_dir / ("probe_summary_smoke.md" if smoke else "probe_summary.md")
    md_path.write_text(md)

    fig_dirs = [out_dir / ("figures_smoke" if smoke else "figures")]
    if not smoke:
        fig_dirs.append(Path(artifacts_dir or ARTIFACTS_DIR))
    ordered = _sorted_arms(data["arms"])
    _chart_legality_vs_diversity(ordered, fig_dirs)
    _chart_rule_violations(ordered, fig_dirs)
    _chart_field_timing(ordered, fig_dirs)
    _chart_cross_similarity(data, fig_dirs)
    print(f"PROBE_REPORT_DONE -> {md_path} and {[str(d) for d in fig_dirs]}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tables-off decoding-order probe on the 450k ridge Foul Play model (#511)")
    parser.add_argument("cmd", choices=("run", "report", "all"))
    parser.add_argument("--smoke", action="store_true", help="Fast smoke run (2 asks x 1 seed x 8 tries)")
    parser.add_argument("--fresh", action="store_true", help="Ignore any existing cached results JSON")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--modes", nargs="+", default=None, help="Subset of decoding-order code IDs to run")
    args = parser.parse_args(argv)
    if args.cmd in ("run", "all"):
        run_probe(out_dir=args.out_dir, smoke=args.smoke, selected_modes=args.modes, fresh=args.fresh)
    if args.cmd in ("report", "all"):
        write_report(out_dir=args.out_dir, smoke=args.smoke)


if __name__ == "__main__":
    main()
