"""Build the 84-field training table labelled by the Foul Play ridge matchup predictor (predictor_id = 1).

Reads every legal team scored by `foul_play_det_ridge_team_bc_v1` in `~/vgc-data/matchup_regmb.sqlite`'s
`team_predicted_score` table (PR #471 / issue #419), encodes each team into the 84-field Regulation M-B
vocabulary (`team84.regulation_vocab`), and applies every project hygiene filter:

  1. Neutral/missing Stat Alignments normalised to Serious (matching `lossdata.neutral_as_serious`).
  2. Exact 84-field deduplication (ties averaged if any exist).
  3. Exclusion of the 50 held-out meta teams (ranks 51-100, 48-field match via `heldout.identities()`).
  4. Exclusion of the 500 test teams (`lossdata.test_split`, 48-field match).
  5. Exclusion of wrong-Mega-Stone teams (`lossdown.Tables.rejects`, every field visible).
  6. Validation split (`all_val`): every team whose 84-field row is in `lossdata84_shuffled_only.npz`'s
     validation split is pinned to `all_val = True` so none of the 1,024 `nats_check.py` held-out teams
     can leak into training; rows not in `lossdata84_shuffled_only.npz` receive a seeded 2% validation
     split (`VAL_SEED = 0`), keeping overall validation share near 2%.

    /tmp/vgc-pilot/.venv/bin/python code/src/lossdata84_foul_play_ridge.py
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/tmp/vgc-pilot/src")
sys.path.insert(0, str(HERE))
import asked_vs_got as X
sys.path.insert(0, str(HERE))
import heldout as HO
import lossdata as LD
import lossdata84 as LD84
import matchup_db as MDB
import stat_points as SP
import team84 as T
from corpus import parse_team_text

PREDICTOR_NAME = "foul_play_det_ridge_team_bc_v1"
DEFAULT_NAME = "lossdata84_foul_play_ridge"
VAL_SHARE = LD84.VAL_SHARE
VAL_SEED = LD84.VAL_SEED
NEUTRAL_NORM = MDB.NEUTRAL
STAT_INDEX = {s: i for i, s in enumerate(SP.STATS)}


def _norm_alnum(text):
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _parse_header(first_line):
    if " @ " in first_line:
        sp_part, item = first_line.split(" @ ", 1)
    else:
        sp_part, item = first_line, ""
    sp = sp_part.strip()
    if sp.endswith((" (M)", " (F)")):
        sp = sp[:-4].strip()
    if "(" in sp and sp.endswith(")"):
        sp = sp[sp.rfind("(") + 1 : -1].strip()
    return sp, item.strip()


def _parse_block(block):
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return None
    sp, item = _parse_header(lines[0])
    ability, nature = "", "Serious"
    evs = {k: 0 for k in SP.STATS}
    moves = []
    for ln in lines[1:]:
        if ln.startswith("Ability:"):
            ability = ln[8:].strip()
        elif ln.startswith("EVs:"):
            for part in ln[4:].split("/"):
                bits = part.strip().split()
                if len(bits) == 2 and bits[1] in STAT_INDEX:
                    evs[bits[1]] = int(bits[0])
        elif ln.endswith(" Nature"):
            nat = ln[:-7].strip()
            nature = "Serious" if _norm_alnum(nat) in NEUTRAL_NORM else nat
        elif ln.startswith("- "):
            moves.append(ln[2:].strip())
    return dict(species=sp, item=item, ability=ability, nature=nature, evs=evs, moves=moves)


def parse_canonical_paste_fast(paste):
    """Fast parser for canonical pastes stored in matchup_db.team.paste (verified against parse_team_text)."""
    blocks = [b for b in paste.strip().split("\n\n") if b.strip()]
    if len(blocks) != 6:
        return None
    slots = [_parse_block(b) for b in blocks]
    return None if any(s is None for s in slots) else slots


def encode_slot_fast(Vreg, slots):
    """Encode 6 parsed slots into int16[84] matching team84.encode(Vreg, slots)."""
    return T.encode(Vreg, slots).astype(np.int16)


def verify_fast_parser(Vreg, sample_pastes):
    """Verify fast parser matches corpus.parse_team_text + neutral_as_serious + team84.encode bit-for-bit."""
    mismatches = 0
    for paste in sample_pastes:
        fast = parse_canonical_paste_fast(paste)
        ref = []
        for block in paste.strip().split("\n\n"):
            ref += parse_team_text(block)
        ref = LD.neutral_as_serious(ref)
        fast_enc = None
        if fast is not None:
            try:
                fast_enc = encode_slot_fast(Vreg, fast)
            except ValueError:
                fast_enc = None
        ref_enc = None
        if len(ref) == 6:
            try:
                ref_enc = T.encode(Vreg, ref).astype(np.int16)
            except ValueError:
                ref_enc = None
        if (fast_enc is None) != (ref_enc is None) or (
            fast_enc is not None and not np.array_equal(fast_enc, ref_enc)
        ):
            mismatches += 1
    if mismatches:
        raise RuntimeError(f"Fast parser disagreed with reference parse_team_text on {mismatches}/{len(sample_pastes)} teams")
    return len(sample_pastes)


def _dist_summary(arr):
    a = np.asarray(arr, dtype=np.float64)
    q = np.quantile(a, [0.05, 0.25, 0.5, 0.75, 0.95])
    return dict(
        mean=round(float(a.mean()), 5),
        sd=round(float(a.std()), 5),
        min=round(float(a.min()), 5),
        p05=round(float(q[0]), 5),
        p25=round(float(q[1]), 5),
        median=round(float(q[2]), 5),
        p75=round(float(q[3]), 5),
        p95=round(float(q[4]), 5),
        max=round(float(a.max()), 5),
    )


def _encode_db_rows(db_rows, Vreg, held, test_grid_keys):
    dropped = dict(parse_fail=0, unencodable=0, heldout_51_100=0, test_500=0, duplicate_84=0)
    seen = set()
    cols = ([], [], [], [], [], [], [])
    for tid, paste, ghash, pwr, psd, esd, bwr, pilot in db_rows:
        if ghash in held:
            dropped["heldout_51_100"] += 1
            continue
        if ghash in test_grid_keys:
            dropped["test_500"] += 1
            continue
        slots = parse_canonical_paste_fast(paste)
        if slots is None:
            dropped["parse_fail"] += 1
            continue
        try:
            enc = encode_slot_fast(Vreg, slots)
        except ValueError:
            dropped["unencodable"] += 1
            continue
        key = enc.tobytes()
        if key in seen:
            dropped["duplicate_84"] += 1
            continue
        seen.add(key)
        for acc, val in zip(cols, (enc, float(pwr), float(bwr), float(psd), float(esd), bool(pilot), int(tid))):
            acc.append(val)
    arrays = dict(
        all_X=np.stack(cols[0]).astype(np.int16),
        all_W=np.array(cols[1], dtype=np.float32),
        all_W_bc=np.array(cols[2], dtype=np.float32),
        all_pred_std=np.array(cols[3], dtype=np.float32),
        all_epistemic_std=np.array(cols[4], dtype=np.float32),
        all_in_pilot=np.array(cols[5], dtype=bool),
        all_team_id=np.array(cols[6], dtype=np.int32),
    )
    return arrays, dropped


def _filter_arrays(arrays, mask):
    return {k: v[mask] for k, v in arrays.items()}


def _split_pinned_validation(X_all, ref_val_bytes, ref_train_bytes):
    val = np.zeros(len(X_all), dtype=bool)
    new_indices = []
    pinned_val = pinned_train = 0
    for i, r in enumerate(X_all):
        b = r.tobytes()
        if b in ref_val_bytes:
            val[i] = True
            pinned_val += 1
        elif b in ref_train_bytes:
            pinned_train += 1
        else:
            new_indices.append(i)
    new_arr = np.array(new_indices, dtype=np.int64)
    n_new_val = round(VAL_SHARE * len(new_arr))
    if n_new_val > 0:
        pick = np.random.default_rng(VAL_SEED).permutation(len(new_arr))[:n_new_val]
        val[new_arr[pick]] = True
    breakdown = dict(
        pinned_from_shuffled_only_train=pinned_train,
        pinned_from_shuffled_only_val=pinned_val,
        new_corpus_train=len(new_arr) - n_new_val,
        new_corpus_val=n_new_val,
    )
    return val, breakdown


def build_table(
    *,
    db_path=None,
    predictor_name=PREDICTOR_NAME,
    out_name=DEFAULT_NAME,
    out_dir=None,
    ref_table_path=None,
):
    t0 = time.perf_counter()
    out_dir = Path(out_dir or X.RES)
    out_path = out_dir / f"{out_name}.npz"
    counts_path = out_dir / f"{out_name}_counts.json"
    ref_table_path = Path(ref_table_path or (X.RES / "lossdata84_shuffled_only.npz"))

    _, V48, *_ = X.setup()
    Vreg = T.regulation_vocab()
    rejects = LD84.table_rejects(Vreg)
    held = HO.identities()

    test_xte_raw = LD.test_split(V48, nature_as_serious=False)[0]
    test_xte_ser = LD.test_split(V48, nature_as_serious=True)[0]
    test_grid_keys = {HO.row_key(r, V48) for r in test_xte_raw} | {HO.row_key(r, V48) for r in test_xte_ser}

    ref = np.load(ref_table_path)
    ref_sha = hashlib.sha256(ref_table_path.read_bytes()).hexdigest()
    ref_val_mask = ref["all_val"].astype(bool)
    ref_val_bytes = {r.tobytes() for r in ref["all_X"][ref_val_mask].astype(np.int16)}
    ref_train_bytes = {r.tobytes() for r in ref["all_X"][~ref_val_mask].astype(np.int16)}

    con = MDB.connect(db_path) if db_path else MDB.connect()
    pred_row = con.execute(
        "SELECT predictor_id, predictor_name, kind, target_policy_id, input_policy_id, training_n, git_commit, created_at "
        "FROM team_score_predictor WHERE predictor_name = ?",
        (predictor_name,),
    ).fetchone()
    if pred_row is None:
        raise RuntimeError(f"Predictor {predictor_name!r} not found in team_score_predictor")
    predictor_id = int(pred_row[0])

    db_rows = con.execute(
        """
        SELECT t.team_id, t.paste, t.grid_hash, ps.pred_win_rate, ps.pred_std, ps.epistemic_std,
               ps.bc_win_rate, ps.in_pilot_train
        FROM team_predicted_score ps
        JOIN team t ON t.team_id = ps.team_id
        WHERE ps.predictor_id = ? AND t.legal = 1
        ORDER BY t.team_id
        """,
        (predictor_id,),
    ).fetchall()
    print(f"Loaded {len(db_rows)} predicted-score rows for {predictor_name} (id={predictor_id}) in {time.perf_counter() - t0:.1f}s", flush=True)

    step = max(1, len(db_rows) // 500)
    verified = verify_fast_parser(Vreg, [r[1] for r in db_rows[::step][:500]])
    print(f"Verified fast parser bit-for-bit against parse_team_text on {verified} teams", flush=True)

    arrays, dropped = _encode_db_rows(db_rows, Vreg, held, test_grid_keys)
    print(f"Encoded {len(arrays['all_X'])} unique rows in {time.perf_counter() - t0:.1f}s (dropped: {dropped})", flush=True)

    row_keys_48 = [HO.row_key(r, Vreg) for r in arrays["all_X"]]
    bad_held = np.array([k in held for k in row_keys_48], dtype=bool)
    bad_test = np.array([k in test_grid_keys for k in row_keys_48], dtype=bool)
    dropped["heldout_51_100"] += int(bad_held.sum())
    dropped["test_500"] += int((bad_test & ~bad_held).sum())
    arrays = _filter_arrays(arrays, ~(bad_held | bad_test))

    wrong = rejects(arrays["all_X"])
    dropped["wrong_mega_stone"] = int(wrong.sum())
    arrays = _filter_arrays(arrays, ~wrong)

    val, split_breakdown = _split_pinned_validation(arrays["all_X"], ref_val_bytes, ref_train_bytes)
    arrays["all_val"] = val

    assert LD84.legal_stat_points(arrays["all_X"]), "Stat Points outside Regulation M-B limits"
    train_bytes = {r.tobytes() for r in arrays["all_X"][~val]}
    assert not (train_bytes & ref_val_bytes), "A validation row of lossdata84_shuffled_only.npz leaked into training"
    side_rejects = LD84.tables_check_by_side(Vreg, arrays["all_X"], val)
    assert not any(side_rejects.values()), f"Saved rows fail legal Pokémon construction tables: {side_rejects}"

    LD84.save_npz(out_path, arrays)
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()

    import nats_check as NC
    import train84 as TR

    picked, _ = NC.held_out_teams(TR)
    nats_overlap = sum(r.astype(np.int16).tobytes() in train_bytes for r in picked)
    assert nats_overlap == 0, f"{nats_overlap} nats_check held-out teams leaked into training"

    W_all, BC_all, STD_all, PILOT_all = arrays["all_W"], arrays["all_W_bc"], arrays["all_pred_std"], arrays["all_in_pilot"]
    counts = dict(
        table=out_path.name,
        sha256=sha256,
        predictor=dict(
            predictor_id=predictor_id,
            predictor_name=pred_row[1],
            kind=pred_row[2],
            target_policy_id=pred_row[3],
            input_policy_id=pred_row[4],
            training_n=pred_row[5],
            git_commit=pred_row[6],
            created_at=pred_row[7],
        ),
        reference_table=dict(name=ref_table_path.name, sha256=ref_sha),
        db_rows_read=len(db_rows),
        dropped=dropped,
        rows=len(arrays["all_X"]),
        train_rows=int((~val).sum()),
        val_rows=int(val.sum()),
        val_share=round(float(val.mean()), 5),
        split_breakdown=split_breakdown,
        pilot_teams_in_table=int(PILOT_all.sum()),
        pilot_teams_in_train=int((PILOT_all & ~val).sum()),
        pilot_teams_in_val=int((PILOT_all & val).sum()),
        nats_check_heldout_overlap_with_train=int(nats_overlap),
        tables_check_rejects=side_rejects,
        fast_parser_verified_teams=verified,
        all_W_foul_play_ridge=_dist_summary(W_all),
        all_W_bc_39=_dist_summary(BC_all),
        all_pred_std=_dist_summary(STD_all),
        corr_fp_ridge_vs_bc=round(float(np.corrcoef(W_all, BC_all)[0, 1]), 5),
        minutes=round((time.perf_counter() - t0) / 60, 2),
    )
    counts_path.write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts, indent=1), flush=True)
    return counts


def build_matched_214k_table(
    *,
    full_ridge_path=None,
    ref_table_path=None,
    out_name="lossdata84_foul_play_ridge_214k",
    out_dir=None,
):
    """Build the matched-dataset label ablation table: exact 214,055 train and 4,368 val rows of
    `lossdata84_shuffled_only.npz` with ridge-predicted Foul Play labels (`all_W`) from
    `lossdata84_foul_play_ridge.npz`. Zero row changes, zero split changes — isolates the pure label effect."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir or X.RES)
    out_path = out_dir / f"{out_name}.npz"
    counts_path = out_dir / f"{out_name}_counts.json"
    ref_table_path = Path(ref_table_path or (X.RES / "lossdata84_shuffled_only.npz"))
    full_ridge_path = Path(full_ridge_path or (X.RES / f"{DEFAULT_NAME}.npz"))

    Vreg = T.regulation_vocab()
    ref = np.load(ref_table_path)
    full = np.load(full_ridge_path)
    ref_sha = hashlib.sha256(ref_table_path.read_bytes()).hexdigest()
    full_sha = hashlib.sha256(full_ridge_path.read_bytes()).hexdigest()

    has = ~np.isnan(ref["all_W"])
    ref_X = ref["all_X"][has].astype(np.int16)
    ref_val = ref["all_val"][has].astype(bool)
    ref_W_bc = ref["all_W"][has].astype(np.float32)

    full_index = {}
    full_X = full["all_X"].astype(np.int16)
    full_val = full["all_val"].astype(bool)
    for i, r in enumerate(full_X):
        full_index[r.tobytes()] = i

    idx = np.empty(len(ref_X), dtype=np.int64)
    missing = 0
    split_mismatches = 0
    for i, r in enumerate(ref_X):
        j = full_index.get(r.tobytes())
        if j is None:
            missing += 1
            continue
        if bool(full_val[j]) != bool(ref_val[i]):
            split_mismatches += 1
        idx[i] = j
    assert missing == 0, f"{missing} rows of {ref_table_path.name} missing from {full_ridge_path.name}"
    assert split_mismatches == 0, f"{split_mismatches} cross-split mismatches between {ref_table_path.name} and {full_ridge_path.name}"

    W_fp = full["all_W"][idx].astype(np.float32)
    assert not np.isnan(W_fp).any(), "NaN labels found in matched 214k ridge labels"
    arrays = dict(
        all_X=ref_X,
        all_W=W_fp,
        all_val=ref_val,
        all_W_bc_shuffled=ref_W_bc,
        all_W_bc_39=full["all_W_bc"][idx].astype(np.float32),
        all_pred_std=full["all_pred_std"][idx].astype(np.float32),
        all_epistemic_std=full["all_epistemic_std"][idx].astype(np.float32),
        all_in_pilot=full["all_in_pilot"][idx].astype(bool),
        all_team_id=full["all_team_id"][idx].astype(np.int32),
    )

    assert LD84.legal_stat_points(arrays["all_X"]), "Stat Points outside Regulation M-B limits"
    side_rejects = LD84.tables_check_by_side(Vreg, arrays["all_X"], ref_val)
    assert not any(side_rejects.values()), f"Saved rows fail legal Pokémon construction tables: {side_rejects}"

    LD84.save_npz(out_path, arrays)
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()

    import nats_check as NC
    import train84 as TR

    picked, _ = NC.held_out_teams(TR)
    train_bytes = {r.tobytes() for r in ref_X[~ref_val]}
    nats_overlap = sum(r.astype(np.int16).tobytes() in train_bytes for r in picked)
    assert nats_overlap == 0, f"{nats_overlap} nats_check held-out teams leaked into training"

    counts = dict(
        table=out_path.name,
        sha256=sha256,
        reference_table=dict(name=ref_table_path.name, sha256=ref_sha),
        full_ridge_table=dict(name=full_ridge_path.name, sha256=full_sha),
        rows=len(ref_X),
        train_rows=int((~ref_val).sum()),
        val_rows=int(ref_val.sum()),
        val_share=round(float(ref_val.mean()), 5),
        missing_rows=missing,
        cross_split_mismatches=split_mismatches,
        nats_check_heldout_overlap_with_train=int(nats_overlap),
        tables_check_rejects=side_rejects,
        all_W_foul_play_ridge=_dist_summary(W_fp),
        all_W_bc_shuffled=_dist_summary(ref_W_bc),
        corr_fp_ridge_vs_bc_shuffled=round(float(np.corrcoef(W_fp, ref_W_bc)[0, 1]), 5),
        seconds=round(time.perf_counter() - t0, 2),
    )
    counts_path.write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts, indent=1), flush=True)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default=None)
    ap.add_argument("--predictor-name", default=PREDICTOR_NAME)
    ap.add_argument("--name", default=DEFAULT_NAME)
    ap.add_argument("--matched-214k", action="store_true",
                    help="build the matched-dataset 214,055-train / 4,368-val ablation table from lossdata84_shuffled_only.npz + lossdata84_foul_play_ridge.npz")
    a = ap.parse_args(argv)
    if a.matched_214k:
        out_name = "lossdata84_foul_play_ridge_214k" if a.name == DEFAULT_NAME else a.name
        build_matched_214k_table(out_name=out_name)
    else:
        build_table(db_path=a.db, predictor_name=a.predictor_name, out_name=a.name)


if __name__ == "__main__":
    main()
