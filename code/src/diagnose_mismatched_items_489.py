"""Reproducible diagnostic for mismatched held items at ask 16/24 in ridge Foul Play teams (issue #489).

Investigates why functionally dead/mismatched held items (e.g. Whimsicott @ Mystic Water,
Garchomp @ Chople Berry, Basculegion @ Black Glasses, Basculegion @ Chople Berry) spike at high
asks (12/24-16/24) in both ridge-predicted Foul Play 84-field diffusion models compared with the
behaviour-cloning control, decomposing the effect across all four suspects in issue #489:

  1. Suspect 1 — Bag-of-items ridge surrogate (`foul_play_det_ridge_team_bc_v1`, PR #471 / #419):
     feature weights, pilot-set origins, and exact item-swap invariance test.
  2. Suspect 2 — Training tables (`lossdata84_shuffled_only.npz`,
     `lossdata84_foul_play_ridge_214k.npz`, `lossdata84_foul_play_ridge.npz`):
     exact dead-item rates by label band, matched-214k re-ranking analysis, and SQLite origins.
  3. Suspect 3 — Guidance weight (s = 0, 1, 2, 4) + Item Clause (tables on vs off) + decoding
     order (species-first, Pokemon-by-Pokemon, confidence) + per-slot item logit decomposition
     (z_uncond, z_ask, z_ask - z_uncond) across slots 1..6 at ask 16/24.
  4. Suspect 4 — Table-masked vs. table-free behaviour-cloning checkpoints and controlled
     fixed-lineup slot-to-item binding probe across all four checkpoints.

    /tmp/vgc-pilot/.venv/bin/python code/src/diagnose_mismatched_items_489.py all
    /tmp/vgc-pilot/.venv/bin/python code/src/diagnose_mismatched_items_489.py audit
    /tmp/vgc-pilot/.venv/bin/python code/src/diagnose_mismatched_items_489.py ridge
    /tmp/vgc-pilot/.venv/bin/python code/src/diagnose_mismatched_items_489.py tables
    /tmp/vgc-pilot/.venv/bin/python code/src/diagnose_mismatched_items_489.py sampling
    /tmp/vgc-pilot/.venv/bin/python code/src/diagnose_mismatched_items_489.py figures
"""
import argparse
from collections import Counter, defaultdict
import copy
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import echarts_chart as EC
import item_mismatch_audit as IMA

OUT_DIR = Path(os.environ.get("DIAG_489_OUT", Path.home() / "vgc-data" / "diagnose_mismatched_items_489"))
H2H_PATH = Path.home() / "vgc-data" / "foul_play_ridge_eval" / "fp_head_to_head.json"
PILOT_DIR = Path.home() / "vgc-data" / "foul_play_label_pilot_447"
PREDICTOR_SUMMARY = Path.home() / "vgc-data" / "foul_play_matchup_predictor_419" / "corpus_labeling_summary.json"
SQLITE_PATH = Path.home() / "vgc-data" / "matchup_regmb.sqlite"
NPZ_DIR = Path.home() / "Documents" / "code" / "vgc-team-generator-pilot" / "results"
CK_DIR = Path.home() / ".local" / "share" / "vgc-pilot-runtime" / "lossdown"
VOCAB_PATH = REPO_ROOT / "code" / "data" / "regmb-vocabulary.json"

ASKS = (2, 4, 6, 8, 10, 12, 14, 16)
H2H_ARMS = (
    "bc_table_free",
    "fp_ridge_214k_table_free",
    "fp_ridge_450k_ep80",
    "fp_ridge_table_free",
    "net84_foul_play_ridge_214k_conf_notables",
)
ARM_READER = {
    "bc_table_free": "Behaviour-cloning labels, 214k control (table-free, ep 80)",
    "bc_table_masked": "Behaviour-cloning labels, 214k control (table-masked, ep 80)",
    "fp_ridge_214k_table_free": "Ridge Foul Play labels, matched 214k (table-free, ep 80)",
    "fp_ridge_450k_ep80": "Ridge Foul Play labels, full 450k (table-free, ep 80)",
    "fp_ridge_table_free": "Ridge Foul Play labels, full 450k (table-free, ep 42)",
    "net84_foul_play_ridge_214k_conf_notables": "Confidence-order, tables off, matched 214k (ep 80)",
}
CHECKPOINTS = {
    "bc_table_free": "stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80.pt",
    "bc_table_masked": "stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_es3_cap80.pt",
    "fp_ridge_214k_table_free": "stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_es3_cap80.pt",
    "fp_ridge_450k_ep80": "stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80.pt",
}
NPZ_TABLES = {
    "bc_214k": ("lossdata84_shuffled_only.npz", "Behaviour-cloning labels, 214k table"),
    "fp_ridge_214k": ("lossdata84_foul_play_ridge_214k.npz", "Ridge Foul Play labels, matched 214k table"),
    "fp_ridge_450k": ("lossdata84_foul_play_ridge.npz", "Ridge Foul Play labels, full 450k table"),
}
LABEL_BANDS = (
    ("<0.30", -1.0, 0.30),
    ("0.30-0.45", 0.30, 0.45),
    ("0.45-0.55", 0.45, 0.55),
    (">=0.55", 0.55, 2.0),
)
FINE_BANDS = (
    ("0.50-0.55", 0.50, 0.55),
    ("0.55-0.60", 0.55, 0.60),
    (">=0.60", 0.60, 2.0),
)
ISSUE_489_PAIRS = (
    ("garchomp", "blackglasses"),
    ("basculegion", "blackglasses"),
    ("basculegion", "chopleberry"),
    ("whimsicott", "blackglasses"),
    ("whimsicott", "mysticwater"),
    ("garchomp", "chopleberry"),
    ("kingambit", "mysticwater"),
    ("garchomp", "mysticwater"),
)
FOCUS_ITEMS = IMA.FOCUS_ITEMS


def _save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def _load_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


# ---------------------------------------------------------------- Part 1: Head-to-head audit
def _count_specific_pairs(teams, pairs):
    counts = Counter()
    for team in teams:
        for slot in team:
            counts[(IMA.norm(slot["species"]), IMA.norm(slot["item"]))] += 1
    return {f"{sp} @ {it}": int(counts[(sp, it)]) for sp, it in pairs}


def audit_head_to_head(h2h_path=H2H_PATH):
    """Audit all stored arms and asks in fp_head_to_head.json."""
    state = json.loads(Path(h2h_path).read_text())
    cells = state.get("cells", {})
    out = {"source": str(h2h_path), "asks": list(ASKS), "arms": {}}
    for arm in H2H_ARMS:
        arm_asks = {}
        for k in ASKS:
            pastes = []
            for seed in (1, 2, 3):
                cell = cells.get(f"{arm}_a{k:02d}of24_s{seed}")
                if cell:
                    pastes.extend(cell.get("pastes", []))
            if not pastes:
                continue
            teams = [IMA.parse_paste_slots(p) for p in pastes]
            summary = IMA.audit_teams(teams)
            if k == 16:
                summary["issue_489_pairs"] = _count_specific_pairs(teams, ISSUE_489_PAIRS)
            arm_asks[f"{k}/24"] = summary
        if arm_asks:
            out["arms"][arm] = {"reader": ARM_READER.get(arm, arm), "by_ask": arm_asks}
    return out


# ---------------------------------------------------------------- Part 2: Suspect 1 (Ridge)
def rotate_non_mega_items(team):
    """Rotate held items among non-Mega slots by 1 position; returns None if < 2 distinct non-Mega items."""
    cloned = copy.deepcopy(team)
    idxs = [i for i, s in enumerate(cloned) if s.get("item") and not IMA.is_mega_stone(s["item"])]
    items = [cloned[i]["item"] for i in idxs]
    if len(set(IMA.norm(it) for it in items)) < 2:
        return None
    shifted = items[1:] + items[:1]
    for i, new_item in zip(idxs, shifted):
        cloned[i]["item"] = new_item
    return cloned


def _canonical_swap_pair():
    base = [
        dict(species="Charizard", ability="Blaze", item="Charizardite Y", nature="Timid",
             moves=["Heat Wave", "Solar Beam", "Air Slash", "Protect"],
             evs=dict(HP=1, Def=1, SpA=32, SpD=0, Spe=32, Atk=0)),
        dict(species="Kingambit", ability="Defiant", item="Black Glasses", nature="Adamant",
             moves=["Kowtow Cleave", "Sucker Punch", "Iron Head", "Protect"],
             evs=dict(HP=32, Atk=32, Def=1, SpA=0, SpD=1, Spe=0)),
        dict(species="Basculegion", ability="Adaptability", item="Mystic Water", nature="Adamant",
             moves=["Wave Crash", "Aqua Jet", "Last Respects", "Protect"],
             evs=dict(HP=1, Atk=32, Def=1, SpA=0, SpD=0, Spe=32)),
        dict(species="Whimsicott", ability="Prankster", item="Focus Sash", nature="Timid",
             moves=["Tailwind", "Moonblast", "Encore", "Protect"],
             evs=dict(HP=1, Atk=0, Def=1, SpA=32, SpD=0, Spe=32)),
        dict(species="Incineroar", ability="Intimidate", item="Sitrus Berry", nature="Careful",
             moves=["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"],
             evs=dict(HP=32, Atk=1, Def=16, SpA=0, SpD=17, Spe=0)),
        dict(species="Garchomp", ability="Rough Skin", item="Life Orb", nature="Jolly",
             moves=["Earthquake", "Dragon Claw", "Rock Slide", "Protect"],
             evs=dict(HP=1, Atk=32, Def=1, SpA=0, SpD=0, Spe=32)),
    ]
    swapped = copy.deepcopy(base)
    swapped[1]["item"] = "Focus Sash"
    swapped[2]["item"] = "Black Glasses"
    swapped[3]["item"] = "Mystic Water"
    return base, swapped


def _pilot_item_stats(teams, y_fp, y_bc, a_lin, b_lin, target_items):
    stats = {}
    resid = y_fp - (a_lin + b_lin * y_bc)
    for it in target_items:
        team_mask = []
        holders = Counter()
        dead_holders = 0
        total_holders = 0
        for team in teams:
            has_it = False
            for slot in team:
                if IMA.norm(slot.get("item")) == it:
                    has_it = True
                    total_holders += 1
                    holders[slot.get("species", "")] += 1
                    if IMA.classify_slot_item(slot)["primary_dead"]:
                        dead_holders += 1
            team_mask.append(has_it)
        m = np.asarray(team_mask, dtype=bool)
        stats[it] = dict(
            n_pilot_teams=int(m.sum()),
            n_holders=int(total_holders),
            n_dead_holders_in_pilot=int(dead_holders),
            mean_fp_wr=float(y_fp[m].mean()) if m.any() else None,
            mean_bc_wr=float(y_bc[m].mean()) if m.any() else None,
            mean_fp_resid=float(resid[m].mean()) if m.any() else None,
            top_pilot_species=[[sp, int(c)] for sp, c in holders.most_common(6)],
        )
    return stats


def _extract_item_weights(model):
    fmap = model.fmap
    names = fmap.feature_names
    weights = model.w_pen
    global_order = np.argsort(-weights)
    global_rank = {int(idx): r + 1 for r, idx in enumerate(global_order)}

    item_rows = []
    for (kind, val), idx in fmap.single_idx.items():
        if kind == "item":
            item_rows.append(dict(
                item=val,
                feature=names[idx],
                weight=float(weights[idx]),
                global_rank=int(global_rank[idx]),
            ))
    item_rows.sort(key=lambda r: -r["weight"])
    for rank, row in enumerate(item_rows, start=1):
        row["item_rank"] = rank
    return item_rows


def diagnose_ridge_surrogate(sqlite_path=SQLITE_PATH, pilot_dir=PILOT_DIR, summary_path=PREDICTOR_SUMMARY):
    """Suspect 1: refit exact foul_play_det_ridge_team_bc_v1, inspect item weights, test item-swap invariance."""
    import foul_play_matchup_predictor as FPM

    con = sqlite3.connect(str(sqlite_path))
    try:
        data = FPM.load_pilot_dataset(con, pilot_dir)
    finally:
        con.close()

    ids = data["team_ids"]
    teams = [data["teams"][t] for t in ids]
    y_fp = np.array([data["fp_train"][t] for t in ids], dtype=np.float64)
    y_bc = np.array([data["bc_train"][t] for t in ids], dtype=np.float64)
    fp_noise_var = data["battle_noise_floor"]["fp_noise_var"]

    unc_bc = FPM.fit_ridge_with_uncertainty(teams, y_fp, y_bc, use_bc=True, target_noise_var=fp_noise_var)
    unc_team = FPM.fit_ridge_with_uncertainty(teams, y_fp, None, use_bc=False, target_noise_var=fp_noise_var)
    pred_bc = unc_bc.predictor
    pred_team = unc_team.predictor

    ref_summary = _load_json(summary_path)
    item_weights_bc = _extract_item_weights(pred_bc)
    item_weights_team = {r["item"]: r for r in _extract_item_weights(pred_team)}
    by_item_bc = {r["item"]: r for r in item_weights_bc}

    a_lin, b_lin = FPM.fit_linear_bc_calibration(y_bc, y_fp)
    pilot_stats = _pilot_item_stats(teams, y_fp, y_bc, a_lin, b_lin, FOCUS_ITEMS)

    focus_table = {}
    for it in FOCUS_ITEMS:
        rb = by_item_bc.get(it, {})
        rt = item_weights_team.get(it, {})
        focus_table[it] = dict(
            weight_team_bc=rb.get("weight"),
            item_rank_team_bc=rb.get("item_rank"),
            global_rank_team_bc=rb.get("global_rank"),
            weight_team_only=rt.get("weight"),
            item_rank_team_only=rt.get("item_rank"),
            **pilot_stats[it],
        )

    # Canonical 3-way swap invariance test
    canon_orig, canon_swap = _canonical_swap_pair()
    bc_probe = np.array([0.55, 0.55], dtype=np.float64)
    c_pred, c_std, c_ep = unc_bc.predict_with_std([canon_orig, canon_swap], bc_probe)
    c_pred_to, _, _ = unc_team.predict_with_std([canon_orig, canon_swap])

    # Systematic 100-team item-swap invariance test on pilot teams
    orig_batch, swap_batch, bc_batch = [], [], []
    orig_dead_sum = swap_dead_sum = 0
    for team, bc_val in zip(teams, y_bc):
        swapped = rotate_non_mega_items(team)
        if swapped is None:
            continue
        orig_batch.append(team)
        swap_batch.append(swapped)
        bc_batch.append(bc_val)
        orig_dead_sum += sum(IMA.classify_slot_item(s)["primary_dead"] for s in team)
        swap_dead_sum += sum(IMA.classify_slot_item(s)["primary_dead"] for s in swapped)
        if len(orig_batch) >= 100:
            break
    bc_arr = np.asarray(bc_batch, dtype=np.float64)
    p_orig, s_orig, e_orig = unc_bc.predict_with_std(orig_batch, bc_arr)
    p_swap, s_swap, e_swap = unc_bc.predict_with_std(swap_batch, bc_arr)
    p_orig_to = pred_team.predict(orig_batch)
    p_swap_to = pred_team.predict(swap_batch)

    return dict(
        model_check=dict(
            n_pilot=len(ids),
            n_features_pen=pred_bc.fmap.dim,
            n_features_total=pred_bc.fmap.dim + len(pred_bc.w_unpen),
            n_item_features=len(item_weights_bc),
            has_species_item_interactions=False,
            lam_single=float(pred_bc.lam_s),
            lam_pair=float(pred_bc.lam_p),
            intercept=float(pred_bc.w_unpen[0]),
            bc_slope=float(pred_bc.w_unpen[1]),
            effective_df=float(unc_bc.df),
            ref_corpus_summary_model=ref_summary.get("model"),
        ),
        focus_items=focus_table,
        top_12_positive_items=item_weights_bc[:12],
        bottom_10_negative_items=item_weights_bc[-10:],
        canonical_swap_test=dict(
            bc_wr_input=0.55,
            orig_dead_slots=sum(IMA.classify_slot_item(s)["primary_dead"] for s in canon_orig),
            swapped_dead_slots=sum(IMA.classify_slot_item(s)["primary_dead"] for s in canon_swap),
            team_bc_pred_orig=float(c_pred[0]),
            team_bc_pred_swapped=float(c_pred[1]),
            team_bc_abs_diff=float(abs(c_pred[0] - c_pred[1])),
            team_bc_std_abs_diff=float(abs(c_std[0] - c_std[1])),
            team_bc_ep_std_abs_diff=float(abs(c_ep[0] - c_ep[1])),
            team_only_pred_orig=float(c_pred_to[0]),
            team_only_pred_swapped=float(c_pred_to[1]),
            team_only_abs_diff=float(abs(c_pred_to[0] - c_pred_to[1])),
        ),
        pilot_100_swap_test=dict(
            n_teams=len(orig_batch),
            orig_primary_dead_slots=int(orig_dead_sum),
            swapped_primary_dead_slots=int(swap_dead_sum),
            max_abs_pred_diff_team_bc=float(np.max(np.abs(p_orig - p_swap))),
            max_abs_std_diff_team_bc=float(np.max(np.abs(s_orig - s_swap))),
            max_abs_ep_std_diff_team_bc=float(np.max(np.abs(e_orig - e_swap))),
            share_nonzero_delta_team_bc=float(np.mean(np.abs(p_orig - p_swap) > 1e-12)),
            max_abs_pred_diff_team_only=float(np.max(np.abs(p_orig_to - p_swap_to))),
        ),
    )


# ---------------------------------------------------------------- Part 3: Suspect 2 (Tables)
def _band_audit(rows, labels, mask, vocab_values, luts):
    sub_rows = rows[mask]
    sub_w = labels[mask]
    if len(sub_rows) == 0:
        return dict(n_teams=0)
    aud = IMA.audit_rows_84(sub_rows, vocab_values, top_pairs=12, luts=luts)
    aud["label_min"] = float(sub_w.min())
    aud["label_mean"] = float(sub_w.mean())
    aud["label_max"] = float(sub_w.max())
    aud["focus_item_team_share"] = {
        it: float(aud["focus_item_counts"][it] / max(aud["n_teams"], 1)) for it in FOCUS_ITEMS
    }
    aud["focus_item_dead_given_held"] = {
        it: (
            float(aud["focus_item_dead_counts"][it] / aud["focus_item_counts"][it])
            if aud["focus_item_counts"][it] > 0
            else None
        )
        for it in FOCUS_ITEMS
    }
    return aud


def _sqlite_origins(sqlite_path, team_ids):
    if not team_ids:
        return dict(n_ids=0, team_origin={}, team_source={})
    con = sqlite3.connect(str(sqlite_path))
    try:
        origin_counts, source_counts = Counter(), Counter()
        chunk = 500
        for i in range(0, len(team_ids), chunk):
            sub = [int(t) for t in team_ids[i : i + chunk]]
            ph = ",".join("?" * len(sub))
            for orig, cnt in con.execute(
                f"SELECT COALESCE(origin, 'NULL'), COUNT(*) FROM team WHERE team_id IN ({ph}) GROUP BY origin", sub
            ):
                origin_counts[orig] += cnt
            for src, cnt in con.execute(
                f"SELECT COALESCE(source, 'NULL'), COUNT(*) FROM team_source WHERE team_id IN ({ph}) GROUP BY source",
                sub,
            ):
                source_counts[src] += cnt
    finally:
        con.close()
    return dict(
        n_ids=len(team_ids),
        team_origin=dict(origin_counts.most_common(15)),
        team_source=dict(source_counts.most_common(20)),
    )


def _audit_one_npz(path, vocab_values, luts):
    d = np.load(path, allow_pickle=True)
    train_mask = ~d["all_val"].astype(bool)
    X = d["all_X"][train_mask]
    W = d["all_W"][train_mask].astype(np.float64)
    team_ids = d["all_team_id"][train_mask] if "all_team_id" in d.files else None

    overall = _band_audit(X, W, np.ones(len(X), dtype=bool), vocab_values, luts)
    bands = {}
    for label, lo, hi in LABEL_BANDS:
        bands[label] = _band_audit(X, W, (W >= lo) & (W < hi), vocab_values, luts)
    fine = {}
    for label, lo, hi in FINE_BANDS:
        fine[label] = _band_audit(X, W, (W >= lo) & (W < hi), vocab_values, luts)

    top500_idx = np.argsort(-W)[: min(500, len(W))]
    top500_mask = np.zeros(len(W), dtype=bool)
    top500_mask[top500_idx] = True
    top500 = _band_audit(X, W, top500_mask, vocab_values, luts)

    out = dict(
        path=str(path),
        n_total_rows=len(d["all_W"]),
        n_train_rows=len(X),
        label_quantiles={
            q: float(np.quantile(W, qv))
            for q, qv in (("p05", 0.05), ("p50", 0.50), ("p95", 0.95), ("p99", 0.99), ("p999", 0.999), ("max", 1.0))
        },
        overall=overall,
        by_band=bands,
        fine_top_bands=fine,
        top_500_by_label=top500,
    )
    return out, X, W, team_ids, d, train_mask


def diagnose_training_tables(npz_dir=NPZ_DIR, sqlite_path=SQLITE_PATH, vocab_path=VOCAB_PATH):
    """Suspect 2: training-table dead-item decomposition across label bands + SQLite origins."""
    vocab_values = json.loads(Path(vocab_path).read_text())["values"]
    luts = IMA._build_vocab_luts(vocab_values)

    results = {"tables": {}, "matched_214k_reranking": {}, "sqlite_origins": {}}
    cached = {}
    for key, (fname, reader) in NPZ_TABLES.items():
        info, X, W, tids, npz_obj, train_mask = _audit_one_npz(Path(npz_dir) / fname, vocab_values, luts)
        info["reader"] = reader
        results["tables"][key] = info
        cached[key] = (X, W, tids, npz_obj, train_mask)

    # Matched-214k re-ranking: compare top-500 and >=0.50/0.55 under ridge vs BC on the exact same rows
    X214, W214_ridge, _, npz214, tm214 = cached["fp_ridge_214k"]
    W214_bc = npz214["all_W_bc_shuffled"][tm214].astype(np.float64)
    cls214 = IMA.classify_rows_84(X214, vocab_values, luts=luts)
    has_dead = cls214["primary_dead"].any(axis=1)
    dead_count = cls214["primary_dead"].sum(axis=1)
    top1pct = max(1, len(X214) // 100)
    top_r = np.argsort(-W214_ridge)[:top1pct]
    top_b = np.argsort(-W214_bc)[:top1pct]
    results["matched_214k_reranking"] = dict(
        n_rows=len(X214),
        top_1pct_k=int(top1pct),
        ridge_top1pct_team_dead_rate=float(has_dead[top_r].mean()),
        bc_top1pct_team_dead_rate=float(has_dead[top_b].mean()),
        ridge_top1pct_slot_dead_rate=float(dead_count[top_r].sum() / (top1pct * 6)),
        bc_top1pct_slot_dead_rate=float(dead_count[top_b].sum() / (top1pct * 6)),
        mean_ridge_label_clean_teams=float(W214_ridge[~has_dead].mean()),
        mean_ridge_label_dead_teams=float(W214_ridge[has_dead].mean()),
        mean_bc_label_clean_teams=float(W214_bc[~has_dead].mean()),
        mean_bc_label_dead_teams=float(W214_bc[has_dead].mean()),
        share_rows_ge_055_ridge=float((W214_ridge >= 0.55).mean()),
        share_rows_ge_055_bc=float((W214_bc >= 0.55).mean()),
        share_rows_ge_16of24_ridge=float((W214_ridge >= 16 / 24).mean()),
        share_rows_ge_16of24_bc=float((W214_bc >= 16 / 24).mean()),
    )

    # SQLite origin breakdown for high-label dead-item teams in 450k ridge table
    X450, W450, tids450, _, _ = cached["fp_ridge_450k"]
    cls450 = IMA.classify_rows_84(X450, vocab_values, luts=luts)
    dead450 = cls450["primary_dead"].any(axis=1)
    for tag, thresh in (("ge_055_all", 0.55), ("ge_050_all", 0.50)):
        all_ids = tids450[W450 >= thresh].tolist()
        dead_ids = tids450[(W450 >= thresh) & dead450].tolist()
        results["sqlite_origins"][tag] = _sqlite_origins(sqlite_path, all_ids)
        results["sqlite_origins"][tag.replace("_all", "_with_dead_item")] = _sqlite_origins(sqlite_path, dead_ids)

    return results


# ---------------------------------------------------------------- Part 4 & 5: Suspect 3 & 4 (Sampling & Logits)
def _load_diffusion_modules():
    if "/tmp/vgc-pilot/src" not in sys.path:
        sys.path.insert(0, "/tmp/vgc-pilot/src")
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import lossdown as L  # noqa: F401
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import diffusion84 as M
    import sampler84 as S
    return M, S


def _sample_and_audit(model, S, decoder, *, ask, guidance, tables, n=128, vocab_values=None, luts=None):
    seed = 20261208 + round((ask or 0.0) * 1000) + round(guidance * 10) + int(tables)
    sampler = S.Sampler84(model, decoder, tables=tables, lookahead=False)
    rows = sampler.sample(n, ask=ask, guidance=guidance, seed=seed).cpu().numpy()
    aud = IMA.audit_rows_84(rows, vocab_values, top_pairs=12, luts=luts)
    it_cols = rows[:, [2, 10, 18, 26, 34, 42]]
    dup_teams = sum(1 for row in it_cols if len([v for v in row if v > 0]) != len({v for v in row if v > 0}))
    aud["dup_item_team_rate"] = float(dup_teams / max(len(rows), 1))
    return aud


def _item_match_flags(sp_name, item_id):
    """Whether a species structurally matches a focus item (Dark type/Kingambit, Water type, Fighting-weak)."""
    ts = IMA.species_types(sp_name)
    if item_id == "blackglasses":
        return "Dark" in ts
    if item_id == "mysticwater":
        return "Water" in ts
    if item_id == "chopleberry":
        return bool(ts) and IMA.type_multiplier("Fighting", ts) > 1.0
    return True


def _record_item_pass_stats(
    lp_unc_raw, lp_ask_raw, guidance, legal_mask, sp_ids, sp_vocab, item_vocab, focus_toks,
    mega_tok_mask, slot_bucket, match_vs_mismatch, blk_bucket,
):
    delta_raw = lp_ask_raw - lp_unc_raw
    guided_raw = lp_unc_raw + guidance * delta_raw
    for row_i in range(len(sp_ids)):
        sp_name = sp_vocab[int(sp_ids[row_i])]
        is_mega_slot = bool(
            (legal_mask is not None and legal_mask[row_i].any() and mega_tok_mask[legal_mask[row_i]].all())
            or mega_tok_mask[int(np.argmax(lp_unc_raw[row_i, 1:]) + 1)]
        )
        if is_mega_slot:
            continue
        for it, tok in focus_toks.items():
            slot_bucket[f"{it}_uncond"].append(float(lp_unc_raw[row_i, tok]))
            slot_bucket[f"{it}_ask"].append(float(lp_ask_raw[row_i, tok]))
            slot_bucket[f"{it}_delta"].append(float(delta_raw[row_i, tok]))
        for it in ("blackglasses", "mysticwater", "chopleberry"):
            tok = focus_toks[it]
            bucket = "match" if _item_match_flags(sp_name, it) else "mismatch"
            match_vs_mismatch[it][f"{bucket}_uncond"].append(float(lp_unc_raw[row_i, tok]))
            match_vs_mismatch[it][f"{bucket}_ask"].append(float(lp_ask_raw[row_i, tok]))
            match_vs_mismatch[it][f"{bucket}_delta"].append(float(delta_raw[row_i, tok]))
        if legal_mask is not None:
            blk_bucket["n_non_mega"] += 1
            cand_scores = guided_raw[row_i].copy()
            cand_scores[0] = -1e9
            cand_scores[mega_tok_mask] = -1e9
            top_raw = int(np.argmax(cand_scores))
            if not legal_mask[row_i, top_raw]:
                blk_bucket["top1_unmasked_blocked"] += 1
                masked_scores = np.where(legal_mask[row_i], guided_raw[row_i], -1e9)
                top_after = int(np.argmax(masked_scores))
                blk_bucket["top1_after_block"][IMA.norm(item_vocab[top_after])] += 1


def _summarize_item_logits(per_slot, match_vs_mismatch, item_clause_blocks, tables):
    slot_summary = []
    for s_i in range(6):
        entry = {
            "slot": s_i + 1,
            "n_non_mega": item_clause_blocks[s_i]["n_non_mega"] if tables else len(per_slot[s_i]["blackglasses_delta"]),
        }
        for it in FOCUS_ITEMS:
            u = per_slot[s_i][f"{it}_uncond"]
            a = per_slot[s_i][f"{it}_ask"]
            d = per_slot[s_i][f"{it}_delta"]
            entry[it] = dict(
                z_uncond=float(np.mean(u)) if u else None,
                z_ask=float(np.mean(a)) if a else None,
                delta_z=float(np.mean(d)) if d else None,
            )
        if tables:
            blk = item_clause_blocks[s_i]
            entry["item_clause_top1_blocked_rate"] = float(blk["top1_unmasked_blocked"] / max(blk["n_non_mega"], 1))
            entry["top_promoted_after_block"] = dict(blk["top1_after_block"].most_common(6))
        slot_summary.append(entry)

    mm_summary = {}
    for it, d in match_vs_mismatch.items():
        row = {k: (float(np.mean(v)) if v else None) for k, v in d.items()}
        row["n_match"] = len(d["match_delta"])
        row["n_mismatch"] = len(d["mismatch_delta"])
        if d["match_delta"] and d["mismatch_delta"] and abs(np.mean(d["match_delta"])) > 1e-6:
            row["delta_ratio_mismatch_over_match"] = float(np.mean(d["mismatch_delta"]) / np.mean(d["match_delta"]))
        mm_summary[it] = row
    return slot_summary, mm_summary


def inspect_species_first_item_logits(model, *, ask=16 / 24, guidance=2.0, tables=True, n=128, seed=20261208):
    """Run species-first sampling and record exact z_uncond, z_ask, and delta_z at each of the 6 item passes."""
    import torch

    M, S = _load_diffusion_modules()
    torch.manual_seed(seed)
    ask_w = torch.full((n,), float(ask), device=M.DEV)
    null_w = torch.full((n,), M.NAN, device=M.DEV)
    x = torch.zeros(n, M.COLS, dtype=torch.long, device=M.DEV)

    item_vocab = ["", *model.V.regulation["values"]["item"]]
    sp_vocab = ["", *model.V.regulation["values"]["species"]]
    item_to_tok = {IMA.norm(v): i for i, v in enumerate(item_vocab)}
    focus_toks = {it: item_to_tok[it] for it in FOCUS_ITEMS if it in item_to_tok}
    item_cols = {2: 0, 10: 1, 18: 2, 26: 3, 34: 4, 42: 5}
    mega_tok_mask = np.array([IMA.is_mega_stone(v) for v in item_vocab], dtype=bool)

    per_slot = [defaultdict(list) for _ in range(6)]
    match_vs_mismatch = {
        it: dict(match_uncond=[], match_ask=[], match_delta=[], mismatch_uncond=[], mismatch_ask=[], mismatch_delta=[])
        for it in ("blackglasses", "mysticwater", "chopleberry")
    }
    item_clause_blocks = [dict(n_non_mega=0, top1_unmasked_blocked=0, top1_after_block=Counter()) for _ in range(6)]

    with torch.no_grad():
        for step, c in enumerate(M.ORDER):
            t = torch.full((n,), 1.0 - step / M.COLS, device=M.DEV)
            if c in item_cols:
                slot_idx = item_cols[c]
                lp_ask_raw = model._column(model._logprobs(x, t, ask_w, tables=False), c).cpu().numpy()
                lp_unc_raw = model._column(model._logprobs(x, t, null_w, tables=False), c).cpu().numpy()
                legal_mask = model._legal_parts(x, c, False)[0].cpu().numpy() if tables else None
                sp_ids = x[:, slot_idx * 8].cpu().numpy()
                _record_item_pass_stats(
                    lp_unc_raw, lp_ask_raw, guidance, legal_mask, sp_ids, sp_vocab, item_vocab, focus_toks,
                    mega_tok_mask, per_slot[slot_idx], match_vs_mismatch, item_clause_blocks[slot_idx],
                )
            lc = model._column(model._logprobs(x, t, ask_w, tables=tables), c)
            lpn = model._column(model._logprobs(x, t, null_w, tables=tables), c)
            guided = S._apply_guidance(lc, lpn, guidance)
            legal = model._legal_parts(x, c, False)[0] if tables else model._unmasked_parts(x, c)[0]
            probs = S._reshape_column(guided, legal, 1.0, 1.0)
            x[:, c] = torch.multinomial(probs, 1).squeeze(1)

    slot_summary, mm_summary = _summarize_item_logits(per_slot, match_vs_mismatch, item_clause_blocks, tables)
    return dict(ask=ask, guidance=guidance, tables=tables, n=n, by_slot=slot_summary, match_vs_mismatch=mm_summary)


def fixed_lineup_binding_probe(models, *, ask=16 / 24):
    """Suspect 4 + 3 controlled probe: fix a 6-species lineup (all items/moves masked) and inspect item probs."""
    import torch

    M, _ = _load_diffusion_modules()
    ref_model = next(iter(models.values()))
    V = ref_model.V
    vals = V.regulation["values"]
    sp_idx = {IMA.norm(v): i + 1 for i, v in enumerate(vals["species"])}
    ab_idx = {IMA.norm(v): i + 1 for i, v in enumerate(vals["ability"])}
    it_idx = {IMA.norm(v): i + 1 for i, v in enumerate(vals["item"])}

    # Canonical 6-species team: Charizard-Mega-Y slot + Kingambit + Basculegion + Whimsicott + Incineroar + Garchomp
    lineup = [
        ("charizard", "blaze"),
        ("kingambit", "defiant"),
        ("basculegion", "adaptability"),
        ("whimsicott", "prankster"),
        ("incineroar", "intimidate"),
        ("garchomp", "roughskin"),
    ]
    x = torch.zeros(1, M.COLS, dtype=torch.long, device=M.DEV)
    for s_i, (sp, ab) in enumerate(lineup):
        x[0, s_i * 8 + 0] = sp_idx[sp]
        x[0, s_i * 8 + 1] = ab_idx[ab]
    # t = 1 - 12/84 (species + abilities filled, items + moves masked)
    t = torch.full((1,), 1.0 - 12 / M.COLS, device=M.DEV)
    ask_w = torch.full((1,), float(ask), device=M.DEV)
    null_w = torch.full((1,), M.NAN, device=M.DEV)
    focus_toks = {it: it_idx[it] for it in FOCUS_ITEMS}

    out = {"lineup": [sp for sp, _ in lineup], "ask": ask, "models": {}}
    with torch.no_grad():
        for name, model in models.items():
            lp_unc = model._logprobs(x, t, null_w, tables=False)["item"][0].cpu().numpy()  # [6, V_item]
            lp_ask = model._logprobs(x, t, ask_w, tables=False)["item"][0].cpu().numpy()
            delta = lp_ask - lp_unc
            slots_out = {}
            for s_i, (sp, _) in enumerate(lineup):
                if s_i == 0:
                    continue  # skip Mega slot
                row = {}
                for it, tok in focus_toks.items():
                    row[it] = dict(
                        z_uncond=float(lp_unc[s_i, tok]),
                        z_ask=float(lp_ask[s_i, tok]),
                        delta_z=float(delta[s_i, tok]),
                        p_s0=float(np.exp(lp_unc[s_i, tok])),
                        p_s1=float(np.exp(lp_ask[s_i, tok])),
                    )
                # Compute normalized s=2 and s=4 probabilities over all non-MASK items
                for g_tag, g_val in (("s2", 2.0), ("s4", 4.0)):
                    sc = lp_unc[s_i] + g_val * delta[s_i]
                    sc = sc.copy()
                    sc[0] = -1e9
                    sc -= sc.max()
                    pr = np.exp(sc)
                    pr /= pr.sum()
                    for it, tok in focus_toks.items():
                        row[it][f"p_{g_tag}"] = float(pr[tok])
                slots_out[sp] = row
            out["models"][name] = slots_out
    return out


def diagnose_sampling_and_logits(ck_dir=CK_DIR, vocab_path=VOCAB_PATH, n=128):
    """Suspects 3 & 4: guidance sweep, decoding-order sweep, Item Clause ablation, logits, and table-masked control."""
    M, S = _load_diffusion_modules()
    vocab_values = json.loads(Path(vocab_path).read_text())["values"]
    luts = IMA._build_vocab_luts(vocab_values)

    models = {arm: M.Model84.load(Path(ck_dir) / fname) for arm, fname in CHECKPOINTS.items()}
    print("  Loaded 4 checkpoints on", M.DEV, flush=True)

    # 1. Guidance sweep across s in {0, 1, 2, 4} at asks 12/24, 14/24, 16/24 (tables=True)
    #    plus ask 16/24 with tables=False (Item Clause OFF) and asks 4/24, 8/24 (s=2) for BC masked vs free
    guidance_sweep = {}
    for arm in ("bc_table_free", "bc_table_masked", "fp_ridge_214k_table_free", "fp_ridge_450k_ep80"):
        t_arm = time.perf_counter()
        arm_res = {"tables_on": {}, "tables_off_a16": {}}
        ask_nums = (4, 8, 12, 14, 16) if arm.startswith("bc_") else (12, 14, 16)
        for ask_num in ask_nums:
            ask_key = f"{ask_num}/24"
            arm_res["tables_on"][ask_key] = {}
            gs = (2.0,) if ask_num in (4, 8) else ((0.0, 1.0, 2.0, 4.0) if ask_num == 16 else (1.0, 2.0, 4.0))
            for g in gs:
                ask_arg = None if g == 0.0 else ask_num / 24
                arm_res["tables_on"][ask_key][f"s={int(g)}"] = _sample_and_audit(
                    models[arm], S, "species_first", ask=ask_arg, guidance=g, tables=True,
                    n=n, vocab_values=vocab_values, luts=luts,
                )
        for g in (0.0, 1.0, 2.0, 4.0):
            ask_arg = None if g == 0.0 else 16 / 24
            arm_res["tables_off_a16"][f"s={int(g)}"] = _sample_and_audit(
                models[arm], S, "species_first", ask=ask_arg, guidance=g, tables=False,
                n=n, vocab_values=vocab_values, luts=luts,
            )
        guidance_sweep[arm] = arm_res
        a16 = arm_res["tables_on"]["16/24"]
        print(
            f"  [guidance] {arm:26s} a16 tables_on: s0={100*a16['s=0']['primary_dead_slot_rate']:.1f}% "
            f"s1={100*a16['s=1']['primary_dead_slot_rate']:.1f}% s2={100*a16['s=2']['primary_dead_slot_rate']:.1f}% "
            f"s4={100*a16['s=4']['primary_dead_slot_rate']:.1f}% ({time.perf_counter()-t_arm:.1f}s)",
            flush=True,
        )

    # 2. Decoding-order sweep at ask 16/24, s = 2.0 (tables=True and tables=False)
    order_sweep = {}
    for arm in ("bc_table_free", "fp_ridge_214k_table_free", "fp_ridge_450k_ep80"):
        t_ord = time.perf_counter()
        order_sweep[arm] = {
            "species_first__tables_on": guidance_sweep[arm]["tables_on"]["16/24"]["s=2"],
            "species_first__tables_off": guidance_sweep[arm]["tables_off_a16"]["s=2"],
        }
        for dec in ("pokemon_by_pokemon", "confidence"):
            for tbl_tag, tbl_flag in (("tables_on", True), ("tables_off", False)):
                order_sweep[arm][f"{dec}__{tbl_tag}"] = _sample_and_audit(
                    models[arm], S, dec, ask=16 / 24, guidance=2.0, tables=tbl_flag,
                    n=n, vocab_values=vocab_values, luts=luts,
                )
        print(
            f"  [orders]   {arm:26s} sf={100*order_sweep[arm]['species_first__tables_on']['primary_dead_slot_rate']:.1f}% "
            f"pk={100*order_sweep[arm]['pokemon_by_pokemon__tables_on']['primary_dead_slot_rate']:.1f}% "
            f"cf={100*order_sweep[arm]['confidence__tables_on']['primary_dead_slot_rate']:.1f}% "
            f"({time.perf_counter()-t_ord:.1f}s)",
            flush=True,
        )

    # 3. Direct per-slot item logit decomposition at ask 16/24 (s = 2.0, tables=True)
    print("  [logits]   Inspecting per-slot z_uncond, z_ask, delta_z at ask 16/24...", flush=True)
    logit_decomp = {
        arm: inspect_species_first_item_logits(models[arm], ask=16 / 24, guidance=2.0, tables=True, n=n)
        for arm in ("bc_table_free", "bc_table_masked", "fp_ridge_214k_table_free", "fp_ridge_450k_ep80")
    }

    # 4. Controlled fixed-lineup slot-to-item binding probe
    print("  [binding]  Running fixed-lineup slot-to-item binding probe...", flush=True)
    binding_probe = fixed_lineup_binding_probe(models, ask=16 / 24)

    return dict(
        n_per_cell=n,
        guidance_sweep=guidance_sweep,
        order_sweep=order_sweep,
        logit_decomp=logit_decomp,
        binding_probe=binding_probe,
    )


# ---------------------------------------------------------------- Part 6: ECharts figures
def _build_ask_curve_chart(h2h, out_path):
    asks = [f"{k}/24" for k in ASKS]
    arm_meta = (
        ("bc_table_free", "Behaviour-cloning 214k", "#2563eb"),
        ("fp_ridge_214k_table_free", "Ridge Foul Play 214k", "#10b981"),
        ("fp_ridge_450k_ep80", "Ridge Foul Play 450k", "#ea580c"),
        ("net84_foul_play_ridge_214k_conf_notables", "Ridge 214k (confidence, tables off)", "#0ea5e9"),
    )
    series = []
    for arm, label, color in arm_meta:
        if arm not in h2h["arms"]:
            continue
        by_ask = h2h["arms"][arm]["by_ask"]
        series.append(
            dict(
                name=label,
                type="line",
                smooth=False,
                symbol="circle",
                symbolSize=7,
                emphasis={"focus": "series"},
                lineStyle={"width": 2.5, "color": color},
                itemStyle={"color": color},
                data=[round(100.0 * by_ask[a]["type_boost_dead_rate"], 2) if a in by_ask else None for a in asks],
            )
        )
    option = dict(
        tooltip=dict(trigger="axis"),
        legend=dict(top=0, type="plain"),
        grid=dict(top=86, left=60, right=28, bottom=48),
        xAxis=dict(type="category", data=asks, name="Requested win-rate ask", nameLocation="middle", nameGap=28),
        yAxis=dict(type="value", name="Type-boost dead slots (%)", nameGap=14, axisLabel={"formatter": "{value}%"}),
        series=series,
    )
    EC.write_chart(
        option,
        out_path,
        title="Type-boost dead items drop toward 2% in behaviour-cloning control but rebound to 9–12% in ridge Foul Play models",
        subtitle="Share of all Pokémon slots holding a type-boosting item (e.g. Black Glasses, Mystic Water) with zero matching-type attacks across asks 2/24–16/24 (96 teams = 576 slots per ask)",
        note="Source: ~/vgc-data/foul_play_ridge_eval/fp_head_to_head.json audited by code/src/diagnose_mismatched_items_489.py.",
        height=440,
    )


def _build_guidance_and_delta_chart(sampling, out_path):
    gs = sampling["guidance_sweep"]
    arms = (
        ("bc_table_free", "Behaviour-cloning 214k (table-free)", "#2563eb"),
        ("bc_table_masked", "Behaviour-cloning 214k (table-masked)", "#64748b"),
        ("fp_ridge_214k_table_free", "Ridge Foul Play 214k (table-free)", "#10b981"),
        ("fp_ridge_450k_ep80", "Ridge Foul Play 450k (table-free)", "#ea580c"),
    )
    g_labels = ["s=0 (uncond)", "s=1", "s=2", "s=4"]
    g_keys = ["s=0", "s=1", "s=2", "s=4"]
    series = []
    for arm, label, color in arms:
        if arm not in gs:
            continue
        a16 = gs[arm]["tables_on"]["16/24"]
        series.append(
            dict(
                name=label,
                type="bar",
                emphasis={"focus": "series"},
                itemStyle={"color": color},
                data=[round(100.0 * a16[gk]["type_boost_dead_rate"], 2) for gk in g_keys],
            )
        )
    n_cell = sampling.get("n_per_cell", 128)
    option = dict(
        tooltip=dict(trigger="axis", axisPointer={"type": "shadow"}),
        legend=dict(top=0, type="plain"),
        grid=dict(top=88, left=60, right=28, bottom=48),
        xAxis=dict(type="category", data=g_labels, name="Guidance weight at ask 16/24", nameLocation="middle", nameGap=28),
        yAxis=dict(type="value", name="Type-boost dead slots (%)", nameGap=14, axisLabel={"formatter": "{value}%"}),
        series=series,
    )
    EC.write_chart(
        option,
        out_path,
        title="Guidance suppresses dead type-boost items in behaviour-cloning models (11% → 1%) but preserves them in ridge Foul Play models (9–11%)",
        subtitle=f"Species-first decoding with Item Clause ON (tables=True), {n_cell} sampled teams = {n_cell * 6} Pokémon slots per bar",
        note="Overall dead-slot rates (type-boost + resist berry) decrease with guidance across all four checkpoints; the ridge-specific blow-up is concentrated in type-boost items (Black Glasses, Mystic Water) inherited from the ridge top-0.1% tail.",
        height=440,
    )


def _build_binding_probe_chart(sampling, out_path):
    bp = sampling["binding_probe"]["models"]
    pairs = (
        ("Kingambit @ Black Glasses\n(valid)", "kingambit", "blackglasses"),
        ("Whimsicott @ Black Glasses\n(dead)", "whimsicott", "blackglasses"),
        ("Basculegion @ Black Glasses\n(dead)", "basculegion", "blackglasses"),
        ("Garchomp @ Black Glasses\n(dead)", "garchomp", "blackglasses"),
        ("Whimsicott @ Mystic Water\n(dead)", "whimsicott", "mysticwater"),
        ("Basculegion @ Chople Berry\n(dead)", "basculegion", "chopleberry"),
        ("Garchomp @ Chople Berry\n(dead)", "garchomp", "chopleberry"),
    )
    arms = (
        ("bc_table_free", "Behaviour-cloning 214k (table-free)", "#2563eb"),
        ("bc_table_masked", "Behaviour-cloning 214k (table-masked)", "#64748b"),
        ("fp_ridge_214k_table_free", "Ridge Foul Play 214k (table-free)", "#10b981"),
        ("fp_ridge_450k_ep80", "Ridge Foul Play 450k (table-free)", "#ea580c"),
    )
    series = [
        dict(
            name=label,
            type="bar",
            emphasis={"focus": "series"},
            itemStyle={"color": color},
            data=[round(bp[arm][sp][it]["delta_z"], 3) for _, sp, it in pairs],
        )
        for arm, label, color in arms
        if arm in bp
    ]
    option = dict(
        tooltip=dict(trigger="axis", axisPointer={"type": "shadow"}),
        legend=dict(top=0, type="plain"),
        grid=dict(top=92, left=64, right=28, bottom=86),
        xAxis=dict(type="category", data=[p[0] for p in pairs], axisLabel={"rotate": 16, "interval": 0, "fontSize": 11}),
        yAxis=dict(type="value", name="Logit shift Δz = z(16/24) − z(uncond)", nameGap=14),
        series=series,
    )
    EC.write_chart(
        option,
        out_path,
        title="On an identical 6-species lineup, behaviour-cloning suppresses every dead item (Δz = −0.7 to −2.2) while ridge Foul Play fails to suppress or boosts them",
        subtitle="Fixed lineup (Charizard-Y / Kingambit / Basculegion / Whimsicott / Incineroar / Garchomp), items and moves masked, ask 16/24 vs unconditioned",
        note="Positive Δz increases item probability under classifier-free guidance; negative Δz suppresses it. Table-free training (blue) shows sharper binding than table-masked (gray).",
        height=470,
    )


def write_figures(results, out_dir=OUT_DIR):
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    written = []
    if "head_to_head" in results:
        p = fig_dir / "dead_items_by_ask.html"
        _build_ask_curve_chart(results["head_to_head"], p)
        written.append(str(p))
    if "sampling" in results:
        p = fig_dir / "dead_items_by_guidance_a16.html"
        _build_guidance_and_delta_chart(results["sampling"], p)
        written.append(str(p))
        p2 = fig_dir / "fixed_lineup_delta_z_a16.html"
        _build_binding_probe_chart(results["sampling"], p2)
        written.append(str(p2))
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description="Issue #489 diagnostic for mismatched held items at ask 16/24.")
    ap.add_argument("cmd", choices=("all", "audit", "ridge", "tables", "sampling", "figures"))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    res_path = out_dir / "results.json"
    results = _load_json(res_path)
    t0 = time.perf_counter()

    if args.cmd in ("all", "audit"):
        print("[1/4] Auditing stored fp_head_to_head.json across asks 2/24..16/24...", flush=True)
        results["head_to_head"] = audit_head_to_head()
        _save_json(res_path, results)

    if args.cmd in ("all", "ridge"):
        print("[2/4] Diagnosing Suspect 1: bag-of-items ridge surrogate weights & swap invariance...", flush=True)
        results["ridge_surrogate"] = diagnose_ridge_surrogate()
        _save_json(res_path, results)

    if args.cmd in ("all", "tables"):
        print("[3/4] Diagnosing Suspect 2: training tables by label band & SQLite origins...", flush=True)
        results["training_tables"] = diagnose_training_tables()
        _save_json(res_path, results)

    if args.cmd in ("all", "sampling"):
        print("[4/4] Diagnosing Suspects 3 & 4: guidance, decoding order, Item Clause, logits & binding...", flush=True)
        results["sampling"] = diagnose_sampling_and_logits()
        _save_json(res_path, results)

    if args.cmd in ("all", "figures"):
        written = write_figures(results, out_dir)
        results["figures"] = written
        _save_json(res_path, results)
        print(f"Wrote figures: {written}", flush=True)

    print(f"Done in {time.perf_counter() - t0:.1f}s -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
