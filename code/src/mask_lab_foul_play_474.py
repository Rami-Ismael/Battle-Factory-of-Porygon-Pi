"""Score the 270-task Mask Lab candidates with Foul Play ridge predictors and shuffled-slot Foul Play battles (issue #474).

Evaluates the already-generated 270-task Mask Lab candidates (Inkling 2 Mini regmb@16384, Ling 3.0 Flash VL
regmb@16384, Diffusion v3, Random legal fill, and the 5 unmasked HPS starting teams) under:
  1. Team-only ridge predictor (`predictor_team_only`, issue #419 ridge predictor)
  2. Team and behaviour-cloning ridge predictor (`predictor_team_bc`, issue #419 ridge predictor + policy_id = 8 BC)
  3. Measured behaviour cloning, shuffled slots (`policy_id = 8`, bc_100.zip)
  4. Measured Foul Play battles, shuffled slots (`policy_id = 10`, rust_foulplay_det, 30,000 iterations, 1 sample)

All ground-truth battles (policy_id = 10) and shuffled-slot behaviour-cloning battles (policy_id = 8) are stored in
the shared ~/vgc-data/matchup_regmb.sqlite database (owner decision 2026-11-29).

    PY=/tmp/vgc-pilot/.venv/bin/python
    $PY code/src/mask_lab_foul_play_474.py preflight
    $PY code/src/mask_lab_foul_play_474.py score-ridge
    $PY code/src/mask_lab_foul_play_474.py battle-bc
    $PY code/src/mask_lab_foul_play_474.py battle-fp
    $PY code/src/mask_lab_foul_play_474.py report
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parent
sys.path.insert(0, str(HERE))

import echarts_chart as EC
import foul_play_matchup_predictor as FPM
import heldout as HO
import matchup_db as MDB
import rust_matchup_runner as RMR
from showdown_validator import Validator

SEED = 474
BOOTSTRAP = 10_000
PER_CELL_START = 4
PER_CELL_CAND = 1
BC_POLICY = 8
FP_POLICY = 10
EXPECTED_STARTS = 5
EXPECTED_TASKS = 270
EXPECTED_PILOT_N = 500
EXPECTED_TRAIN_OPPS = 39
EXPECTED_VAL_OPPS = 10
EXPECTED_ILLEGAL_TASK = "df5eeab8bf0f33c5"
EXPECTED_ILLEGAL_HASH = "ba5f11375dd3272dae4f3296906c287cb6d75f9bc8d2822011bec3a7e0bd248c"
NEUTRAL_NATURES = frozenset({"bashful", "docile", "hardy", "quirky", "serious"})
STATS = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")
FAMILIES = ("stats", "items", "moves", "pokemon", "abilities", "natures")
FAMILY_LABELS = {
    "stats": "Stat Points",
    "items": "Items",
    "moves": "Moves",
    "pokemon": "Whole Pokémon",
    "abilities": "Abilities",
    "natures": "Natures",
}
ARM_ORDER = ("inkling_regmb", "ling_regmb", "diffusion_v3", "random_fill")
ARM_NAMES = {
    "inkling_regmb": "Inkling 2 Mini",
    "ling_regmb": "Ling 3.0 Flash VL",
    "diffusion_v3": "Diffusion v3, 84-field masked completion",
    "random_fill": "Random legal fill",
    "unmasked": "Unmasked starting teams",
}
ARM_SHORT = {
    "inkling_regmb": "Inkling 2 Mini",
    "ling_regmb": "Ling 3.0 Flash VL",
    "diffusion_v3": "Diffusion v3",
    "random_fill": "Random fill",
    "unmasked": "Unmasked starts",
}
ARM_COLORS = {
    "inkling_regmb": "#d97706",
    "ling_regmb": "#2563eb",
    "diffusion_v3": "#059669",
    "random_fill": "#6b7280",
    "unmasked": "#7c3aed",
}
SCORER_NAMES = {
    "foul_play_det_top50": "Measured Foul Play battles, shuffled slots",
    "predictor_team_only": "Team-only ridge predictor",
    "predictor_team_bc": "Team and behaviour-cloning ridge predictor",
    "bc_shuffled_top50": "Measured behaviour cloning, shuffled slots",
    "bc_listed_legacy": "Measured behaviour cloning, listed slots (historical)",
}

DEFAULT_DATA_JSON = ROOT / "notes/Blog/visuals/mask-lab-ling/data.json"
DEFAULT_INKLING_JSONL = ROOT / "notes/team_completion_pipeline/runs/inkling-2-mini/eval-masklab-darkbloom.jsonl"
FALLBACK_INKLING_JSONL = Path.home() / "vgc-data/mask_lab_runs/inkling-2-mini/eval-masklab-darkbloom.jsonl"
DEFAULT_MASK_DB = Path.home() / "vgc-data/mask_lab_matrix.sqlite"
DEFAULT_OPPONENT_SPLIT = CODE / "docs/opponent-split.json"
DEFAULT_OUT = Path(os.environ.get("MASK_LAB_FP_OUT", Path.home() / "vgc-data/mask_lab_foul_play_474"))
DEFAULT_ARTIFACTS = ROOT / "artifacts/mask-lab-foul-play-474"


def resolve_inkling_jsonl(path=None):
    if path is not None:
        return Path(path)
    return DEFAULT_INKLING_JSONL if DEFAULT_INKLING_JSONL.exists() else FALLBACK_INKLING_JSONL


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_provenance():
    commit, dirty = "unknown", None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip() or "unknown"
        st = subprocess.run(
            ["git", "status", "--porcelain", "--", "code/src/mask_lab_foul_play_474.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        dirty = bool(st)
    except OSError:
        pass
    return {"git_commit": commit, "script_dirty": dirty, "script_sha256": sha256_file(__file__)}


def _atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------- candidate reconstruction
def team_to_paste(team):
    blocks = []
    for mon in team:
        lines = [
            mon["species"] + (f" @ {mon['item']}" if mon.get("item") else ""),
            f"Ability: {mon['ability']}",
            "Level: 50",
        ]
        spread = " / ".join(f"{mon['statPoints'][k]} {k}" for k in STATS if mon["statPoints"].get(k))
        if spread:
            lines.append(f"EVs: {spread}")
        lines.append(f"{mon['nature']} Nature")
        lines += [f"- {mv}" for mv in mon["moves"] if mv]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def apply_fill(start_team, task, fill):
    team = copy.deepcopy(start_team)
    fam = task["f"]
    sls = task["sl"]
    if len(sls) != len(fill):
        raise ValueError(f"Task {task['id']} ({fam}): expected {len(sls)} fills, got {len(fill)}")
    max_idx = 24 if fam == "moves" else 6
    for idx, val in zip(sls, fill):
        if not isinstance(idx, int) or idx < 0 or idx >= max_idx:
            raise ValueError(f"Task {task['id']} ({fam}): slot index {idx!r} out of range [0, {max_idx})")
        if fam == "stats":
            team[idx]["statPoints"] = dict(val)
        elif fam == "items":
            team[idx]["item"] = val
        elif fam == "abilities":
            team[idx]["ability"] = val
        elif fam == "natures":
            team[idx]["nature"] = val
        elif fam == "pokemon":
            team[idx] = dict(val)
        elif fam == "moves":
            team[idx // 4]["moves"][idx % 4] = val
        else:
            raise ValueError(f"Unknown mask family: {fam}")
    return team


def load_mask_lab_dataset(data_json=DEFAULT_DATA_JSON, inkling_jsonl=None, *, require_panels=True):  # noqa: C901
    """Load the 5 unmasked starts, 270 tasks, and all 4 arm outputs with canonical pastes and hashes."""
    data_path = Path(data_json)
    ink_path = resolve_inkling_jsonl(inkling_jsonl)
    panels_path = ink_path.with_name(ink_path.stem + ".panels.json")

    ref = json.loads(data_path.read_text())
    if len(ref.get("starts") or ()) != EXPECTED_STARTS:
        raise ValueError(f"Expected {EXPECTED_STARTS} starting teams in {data_path}, got {len(ref.get('starts') or ())}")
    if len(ref.get("tasks") or ()) != EXPECTED_TASKS:
        raise ValueError(f"Expected {EXPECTED_TASKS} tasks in {data_path}, got {len(ref.get('tasks') or ())}")

    ink_raw = [json.loads(line) for line in ink_path.read_text().splitlines() if line.strip()]
    ink_by_task = {}
    for r in ink_raw:
        if r.get("status") == "transport":
            continue
        tid = r["task_id"]
        if tid in ink_by_task:
            raise ValueError(f"Duplicate non-transport Inkling row for task_id={tid!r} in {ink_path}")
        ink_by_task[tid] = r

    task_ids = [t["id"] for t in ref["tasks"]]
    if len(set(task_ids)) != len(task_ids):
        raise ValueError(f"Duplicate task IDs in {data_path}")
    missing_ink = sorted(set(task_ids) - set(ink_by_task))
    if missing_ink:
        raise ValueError(f"{len(missing_ink)} Mask Lab tasks missing from {ink_path}: {missing_ink[:5]}")

    if require_panels and not panels_path.exists():
        raise FileNotFoundError(
            f"Missing historical Inkling panels file {panels_path}; pass require_panels=False only when legacy BC scores are intentionally omitted."
        )
    ink_panels = json.loads(panels_path.read_text()) if panels_path.exists() else {}
    teams_by_hash = {}

    def register_team(raw_team, first_origin, label, display_label):
        paste = team_to_paste(raw_team)
        canon = MDB.canonical_paste(paste)
        chash = MDB.canon_hash(canon)
        if chash not in teams_by_hash:
            teams_by_hash[chash] = {
                "canon_hash": chash,
                "canon_paste": canon,
                "raw_team": raw_team,
                "first_origin": first_origin,
                "labels": [],
                "display_labels": [],
            }
        teams_by_hash[chash]["labels"].append(label)
        teams_by_hash[chash]["display_labels"].append(display_label)
        return chash

    starts = []
    for idx, st in enumerate(ref["starts"]):
        chash = register_team(st["team"], "mask_lab_474:unmasked", f"unmasked:{st['id']}", f"Unmasked {st['id']}")
        orig_legacy = (ref.get("originals") or {}).get(st["id"]) or {}
        starts.append({
            "index": idx,
            "id": st["id"],
            "canon_hash": chash,
            "legacy_bc_win": orig_legacy.get("win"),
        })

    tasks = []
    for t in ref["tasks"]:
        tid = t["id"]
        st = ref["starts"][t["s"]]
        res = ref["results"][tid]
        arms = {}
        fam_lbl = FAMILY_LABELS.get(t["f"], t["f"])

        # Inkling 2 Mini regmb@16384
        ir = ink_by_task[tid]
        if ir.get("status") == "legal" and ir.get("team"):
            chash = register_team(
                ir["team"],
                "mask_lab_474:inkling_regmb",
                f"inkling_regmb:{tid}",
                f"{st['id']} · {fam_lbl} (task {tid[:8]})",
            )
            ip = ink_panels.get(tid) or {}
            arms["inkling_regmb"] = {
                "ok": True,
                "canon_hash": chash,
                "legacy_bc_win": ip.get("score"),
                "legacy_illegal": bool(ip.get("illegal")),
            }
        else:
            arms["inkling_regmb"] = {
                "ok": False,
                "canon_hash": None,
                "stage": ir.get("stage"),
                "legacy_bc_win": None,
            }

        # Ling regmb@16384, Diffusion v3, Random fill
        for code_id, src in (
            ("ling_regmb", res["arms"]["regmb@16384"]),
            ("diffusion_v3", res["arms"]["diffusion@v3"]),
            ("random_fill", res["random"]),
        ):
            is_ok = bool(src and (src.get("ok", True) if code_id != "random_fill" else ("fill" in src)))
            if is_ok and "fill" in src:
                filled = apply_fill(st["team"], t, src["fill"])
                chash = register_team(
                    filled,
                    f"mask_lab_474:{code_id}",
                    f"{code_id}:{tid}",
                    f"{st['id']} · {fam_lbl} (task {tid[:8]})",
                )
                arms[code_id] = {
                    "ok": True,
                    "canon_hash": chash,
                    "legacy_bc_win": src.get("win"),
                }
            else:
                arms[code_id] = {
                    "ok": False,
                    "canon_hash": None,
                    "stage": (src or {}).get("stage"),
                    "legacy_bc_win": None,
                }

        tasks.append({
            "id": tid,
            "start_index": t["s"],
            "start_id": st["id"],
            "start_hash": starts[t["s"]]["canon_hash"],
            "family": t["f"],
            "k": t["k"],
            "slots": t["sl"],
            "arms": arms,
        })

    return {
        "inputs": {
            "data_json": str(data_path),
            "data_json_sha256": sha256_file(data_path),
            "inkling_jsonl": str(ink_path),
            "inkling_jsonl_sha256": sha256_file(ink_path),
            "inkling_panels": str(panels_path) if panels_path.exists() else None,
            "inkling_panels_sha256": sha256_file(panels_path) if panels_path.exists() else None,
        },
        "starts": starts,
        "tasks": tasks,
        "teams_by_hash": teams_by_hash,
    }


def validate_candidates(teams_by_hash, validator=None):
    """Validate all canonical pastes with Showdown Validator; returns {canon_hash: (legal_bool, err_or_none)}."""
    own = validator is None
    val = validator or Validator()
    verdicts = {}
    try:
        for chash, info in teams_by_hash.items():
            err = val(info["canon_paste"])
            verdicts[chash] = (err is None, err)
    finally:
        if own:
            val.close()
    return verdicts


# ---------------------------------------------------------------- contract & ridge predictors
def opponent_sets(con, pilot_dir=FPM.PILOT_DIR, split_json=DEFAULT_OPPONENT_SPLIT):
    """Return (top50_weights_dict, train39_ids, val10_ids) with strict disjointness and split verification."""
    weights = {
        int(tid): float(w)
        for tid, w in con.execute("SELECT team_id, weight FROM team_set WHERE set_name='top50' ORDER BY team_id")
    }
    pilot = json.loads((Path(pilot_dir) / "pilot_teams.json").read_text())
    train39 = [int(t) for t in pilot["training_opponents"]]
    val10 = [int(t) for t in pilot["validation_opponents"]]
    if len(train39) != EXPECTED_TRAIN_OPPS or len(set(train39)) != EXPECTED_TRAIN_OPPS:
        raise ValueError(f"Expected {EXPECTED_TRAIN_OPPS} unique training opponents, got {len(train39)} ({len(set(train39))} unique)")
    if len(val10) != EXPECTED_VAL_OPPS or len(set(val10)) != EXPECTED_VAL_OPPS:
        raise ValueError(f"Expected {EXPECTED_VAL_OPPS} unique validation opponents, got {len(val10)} ({len(set(val10))} unique)")
    if set(train39) & set(val10):
        raise ValueError(f"Training and validation opponents overlap: {sorted(set(train39) & set(val10))}")
    if set(train39) | set(val10) != set(weights):
        raise ValueError("train39 + val10 does not equal top50 set_members")

    # Cross-check exact membership against pinned opponent-split.json via team_source
    if split_json is not None:
        split_path = Path(split_json)
        if not split_path.exists():
            raise FileNotFoundError(f"Pinned opponent split file not found: {split_path}")
        sp = json.loads(split_path.read_text())
        sp_train = sp.get("training") or ()
        sp_val = sp.get("validation") or ()
        if len(sp_train) != EXPECTED_TRAIN_OPPS or len(sp_val) != EXPECTED_VAL_OPPS:
            raise ValueError(f"Unexpected split sizes in {split_path}: {len(sp_train)}/{len(sp_val)}")
        sid_to_tid = {
            sid: int(tid)
            for tid, sid in con.execute(
                "SELECT ts.team_id, s.source_id FROM team_set ts "
                "JOIN team_source s ON s.team_id = ts.team_id "
                "WHERE ts.set_name='top50' AND s.source='vgcpastes'"
            )
        }
        missing_sids = sorted((set(sp_train) | set(sp_val)) - set(sid_to_tid))
        if missing_sids:
            raise ValueError(f"Opponent split IDs missing from team_source: {missing_sids[:5]}")
        expected_train_tids = {sid_to_tid[sid] for sid in sp_train}
        expected_val_tids = {sid_to_tid[sid] for sid in sp_val}
        if set(train39) != expected_train_tids or set(val10) != expected_val_tids:
            raise ValueError(
                f"Pilot opponent split does not match {split_path}: "
                f"train diff={sorted(set(train39) ^ expected_train_tids)}, "
                f"val diff={sorted(set(val10) ^ expected_val_tids)}"
            )
    return weights, train39, val10


def fit_pilot_predictors(con, pilot_dir=FPM.PILOT_DIR, *, candidate_hashes=None, split_json=DEFAULT_OPPONENT_SPLIT):
    """Verify pilot contract (500 distinct teams, policy_id=10, 0 held-out, 0 candidate overlap) then fit both ridge arms."""
    pilot_meta = json.loads((Path(pilot_dir) / "pilot_teams.json").read_text())
    if "behaviour_cloning_policy_id" in pilot_meta and int(pilot_meta["behaviour_cloning_policy_id"]) != BC_POLICY:
        raise ValueError(
            f"Pilot manifest behaviour_cloning_policy_id={pilot_meta['behaviour_cloning_policy_id']}, expected {BC_POLICY}"
        )
    opponent_sets(con, pilot_dir=pilot_dir, split_json=split_json)

    pilot = FPM.load_pilot_dataset(con, Path(pilot_dir))
    ids = pilot["team_ids"]
    if len(ids) != EXPECTED_PILOT_N or len(set(ids)) != EXPECTED_PILOT_N:
        raise ValueError(f"Expected {EXPECTED_PILOT_N} unique pilot teams, got {len(ids)} ({len(set(ids))} unique)")
    if "policy_id" not in pilot:
        raise KeyError("Pilot dataset missing required 'policy_id' key")
    if int(pilot["policy_id"]) != FP_POLICY:
        raise ValueError(f"Pilot dataset loaded policy_id={pilot['policy_id']}, expected {FP_POLICY}")
    if "bc_policy_id" in pilot and int(pilot["bc_policy_id"]) != BC_POLICY:
        raise ValueError(f"Pilot dataset loaded bc_policy_id={pilot['bc_policy_id']}, expected {BC_POLICY}")

    held_ids = HO.team_ids(con)
    pilot_held = sorted(set(ids) & held_ids)
    if pilot_held:
        raise HO.HeldoutLeak(f"Pilot training set contains held-out team IDs: {pilot_held}")

    pilot_hashes = {
        r[0]
        for r in con.execute(
            f"SELECT canon_hash FROM team WHERE team_id IN ({','.join('?' * len(ids))})",
            ids,
        )
    }
    if candidate_hashes is not None:
        overlap = sorted(set(candidate_hashes) & pilot_hashes)
        if overlap:
            raise ValueError(f"Candidate teams overlap pilot training set ({len(overlap)} teams): {overlap[:3]}")

    teams = [pilot["teams"][t] for t in ids]
    y = np.array([pilot["fp_train"][t] for t in ids], dtype=np.float64)
    bc = np.array([pilot["bc_train"][t] for t in ids], dtype=np.float64)
    fp_noise_var = pilot["battle_noise_floor"]["fp_noise_var"]

    m_only = FPM.fit_ridge_with_uncertainty(teams, y, use_bc=False, target_noise_var=fp_noise_var)
    m_bc = FPM.fit_ridge_with_uncertainty(teams, y, bc, use_bc=True, target_noise_var=fp_noise_var)
    return pilot, m_only, m_bc, pilot_hashes


def _raw_linear_pred(predictor, parsed_teams, bc_wr=None):
    X_pen = predictor.fmap.transform(parsed_teams)
    U = FPM._unpenalized_matrix(len(parsed_teams), bc_wr, predictor.use_bc)
    return U @ predictor.w_unpen + X_pen @ predictor.w_pen


def score_team_only_ridge(model_only, teams_by_hash, hashes=None):
    target_hashes = sorted(teams_by_hash if hashes is None else hashes)
    parsed = [FPM._parse_paste(teams_by_hash[h]["canon_paste"]) for h in target_hashes]
    pred, pred_std, ep_std = model_only.predict_with_std(parsed)
    raw = _raw_linear_pred(model_only.predictor, parsed)
    return {
        h: {
            "pred": float(p),
            "raw_pred": float(r),
            "clipped_zero": bool(r <= 0.0),
            "pred_std": float(sd),
            "epistemic_std": float(ep),
        }
        for h, p, r, sd, ep in zip(target_hashes, pred, raw, pred_std, ep_std)
    }


def score_team_bc_ridge(model_bc, teams_by_hash, bc_stats_by_hash, hashes=None):
    """Score teams using pooled shuffled-slot policy_id = 8 BC win rate over the 39 training opponents."""
    pool = sorted(teams_by_hash if hashes is None else hashes)
    target_hashes = [h for h in pool if h in bc_stats_by_hash]
    if not target_hashes:
        return {}
    parsed = [FPM._parse_paste(teams_by_hash[h]["canon_paste"]) for h in target_hashes]
    # Use pooled_wr to match the pilot training estimand in foul_play_label_pilot.py even under uneven depth.
    bc_wr = np.array([bc_stats_by_hash[h].get("pooled_wr", bc_stats_by_hash[h]["wr"]) for h in target_hashes], dtype=np.float64)
    bc_bats = np.array([bc_stats_by_hash[h]["battles"] for h in target_hashes], dtype=np.int64)
    bc_opps = np.array([bc_stats_by_hash[h]["opponents"] for h in target_hashes], dtype=np.int64)
    pred, pred_std, ep_std = model_bc.predict_with_std(parsed, bc_wr, bc_battles=bc_bats, bc_opponents=bc_opps)
    raw = _raw_linear_pred(model_bc.predictor, parsed, bc_wr)
    return {
        h: {
            "pred": float(p),
            "raw_pred": float(r),
            "clipped_zero": bool(r <= 0.0),
            "pred_std": float(sd),
            "epistemic_std": float(ep),
            "bc_wr": float(b),
        }
        for h, p, r, sd, ep, b in zip(target_hashes, pred, raw, pred_std, ep_std, bc_wr)
    }


# ---------------------------------------------------------------- preflight probes & gating
def preflight_fingerprint(con, ds, pilot_dir=FPM.PILOT_DIR, split_json=DEFAULT_OPPONENT_SPLIT):
    db_path = str(con.execute("PRAGMA database_list").fetchone()[2])
    pilot_dir_p = Path(pilot_dir)
    pilot_manifest = pilot_dir_p / "pilot_teams.json"
    pilot_report = pilot_dir_p / "report_pilot.json"
    split_path = Path(split_json) if split_json is not None else None
    pol_sig = None
    try:
        r = con.execute("SELECT row_policy, simulator FROM policy WHERE policy_id=?", (FP_POLICY,)).fetchone()
        if r:
            pol_sig = hashlib.sha256(f"{r[0]}|{r[1]}".encode()).hexdigest()[:16]
    except sqlite3.OperationalError:
        pol_sig = None
    return {
        "data_json_sha256": ds["inputs"]["data_json_sha256"],
        "inkling_jsonl_sha256": ds["inputs"]["inkling_jsonl_sha256"],
        "inkling_panels_sha256": ds["inputs"].get("inkling_panels_sha256"),
        "opponent_split_sha256": sha256_file(split_path) if (split_path and split_path.exists()) else None,
        "pilot_manifest_sha256": sha256_file(pilot_manifest) if pilot_manifest.exists() else None,
        "pilot_report_sha256": sha256_file(pilot_report) if pilot_report.exists() else None,
        "db_path": db_path,
        "fp_policy_id": FP_POLICY,
        "fp_policy_sig": pol_sig,
        "bc_policy_id": BC_POLICY,
    }


def require_valid_preflight(con, ds, pilot_dir, out_dir):
    pf_path = Path(out_dir) / "preflight.json"
    if not pf_path.exists():
        raise RuntimeError(f"Missing preflight file {pf_path}. Run `preflight` first.")
    pf = json.loads(pf_path.read_text())
    if not pf.get("all_passed"):
        raise RuntimeError(f"Preflight in {pf_path} did not pass (`all_passed={pf.get('all_passed')}`).")
    expected = preflight_fingerprint(con, ds, pilot_dir)
    got = pf.get("fingerprint")
    if got != expected:
        raise RuntimeError(
            f"Stale preflight in {pf_path}: fingerprint mismatch.\n"
            f"  saved:    {got}\n"
            f"  expected: {expected}\n"
            "Re-run `preflight` before launching battles or writing the final report."
        )
    return pf


def _norm_mon_signature(species, item, ability, nature, stat_points, moves):
    nat = FPM._norm(nature)
    if nat in NEUTRAL_NATURES:
        nat = "serious"
    evs = tuple(int(stat_points.get(k, 0) or 0) for k in STATS)
    mvs = tuple(sorted(FPM._norm(m) for m in moves if m))
    return (FPM._norm(species), FPM._norm(item or ""), FPM._norm(ability), nat, evs, mvs)


def _check_round_trip(teams_by_hash, n=20):
    """Verify parsed canonical pastes match source JSON teams across all 84 fields (modulo slot/move sort & neutral nature)."""
    hashes = sorted(teams_by_hash)[:n]
    mismatches = 0
    for h in hashes:
        raw_sigs = sorted(
            _norm_mon_signature(m["species"], m.get("item", ""), m["ability"], m["nature"], m["statPoints"], m["moves"])
            for m in teams_by_hash[h]["raw_team"]
        )
        parsed = FPM._parse_paste(teams_by_hash[h]["canon_paste"])
        parsed_sigs = sorted(
            _norm_mon_signature(s["species"], s["item"], s["ability"], s["nature"], s["evs"], s["moves"])
            for s in parsed
        )
        if raw_sigs != parsed_sigs:
            mismatches += 1
    return {"passed": mismatches == 0, "checked": len(hashes), "mismatches": mismatches}


def _check_invariance(model_only, teams_by_hash, n=50):
    hashes = sorted(teams_by_hash)[:n]
    orig = [FPM._parse_paste(teams_by_hash[h]["canon_paste"]) for h in hashes]
    rng = random.Random(SEED)
    perm = []
    for t in orig:
        cp = list(t)
        rng.shuffle(cp)
        perm.append(cp)
    p0 = model_only.predictor.predict(orig)
    p1 = model_only.predictor.predict(perm)
    diff = float(np.max(np.abs(p0 - p1)))
    return {"passed": diff == 0.0, "checked": len(hashes), "max_abs_diff": diff}


def _pilot_seat_balance(pilot_dir, policy_id=FP_POLICY):
    """Measure empirical p1 vs p2 win rate across seat-balanced policy_id evidence logs."""
    ev_root = Path(pilot_dir) / "evidence"
    if not ev_root.exists():
        return None
    p1_w = p2_w = 0
    for jf in sorted(ev_root.rglob("battles.jsonl")):
        cfg_p = jf.parent / "config.json"
        if cfg_p.exists():
            cfg = json.loads(cfg_p.read_text())
            if cfg.get("policy_id") != policy_id:
                continue
        for line in jf.read_text().splitlines():
            if not line.strip():
                continue
            w = json.loads(line).get("winner")
            if w == "p1":
                p1_w += 1
            elif w == "p2":
                p2_w += 1
    total = p1_w + p2_w
    if total == 0:
        return None
    return {"battles": total, "p1_wins": p1_w, "p2_wins": p2_w, "p1_win_rate": round(p1_w / total, 4)}


def _check_controls(con, pilot, out_dir, *, pilot_dir=FPM.PILOT_DIR, run_smoke=True):
    folds = FPM.make_folds(pilot["team_ids"], k=FPM.K_FOLDS, seed=FPM.SEED)
    oof_only, oof_bc, y_all = [], [], []
    for test_ids in folds:
        ts = set(test_ids)
        tr = [t for t in pilot["team_ids"] if t not in ts]
        tr_teams = [pilot["teams"][t] for t in tr]
        tr_y = np.array([pilot["fp_train"][t] for t in tr], dtype=np.float64)
        tr_bc = np.array([pilot["bc_train"][t] for t in tr], dtype=np.float64)
        te_teams = [pilot["teams"][t] for t in test_ids]
        te_bc = np.array([pilot["bc_train"][t] for t in test_ids], dtype=np.float64)
        m1 = FPM.fit_ridge_arm(tr_teams, tr_y, use_bc=False)
        m2 = FPM.fit_ridge_arm(tr_teams, tr_y, tr_bc, use_bc=True)
        oof_only.extend(m1.predict(te_teams))
        oof_bc.extend(m2.predict(te_teams, te_bc))
        y_all.extend(pilot["fp_train"][t] for t in test_ids)
    rmse_only = float(np.sqrt(np.mean((np.asarray(oof_only) - np.asarray(y_all)) ** 2)))
    rmse_bc = float(np.sqrt(np.mean((np.asarray(oof_bc) - np.asarray(y_all)) ** 2)))

    # Policy ID check (read-only lookup matching RMR.get_rust_policy provenance)
    prov = RMR.provenance()
    row_pol, sim = RMR.policy_strings("rust_foulplay_det", 30000, 1, prov)
    hit = con.execute(
        "SELECT policy_id FROM policy WHERE row_policy=? AND col_policy=? AND simulator=?",
        (row_pol, row_pol, sim),
    ).fetchone()
    pid = int(hit[0]) if hit else None

    # Meta x meta coverage + empirical p1/p2 seat balance from seat-balanced policy_id=10 evidence logs
    meta = MDB.set_members(con, "top50")
    ph = ",".join("?" * len(meta))
    w_row = con.execute(
        f"SELECT SUM(battles), COUNT(*) FROM cell "
        f"WHERE policy_id=? AND lo IN ({ph}) AND hi IN ({ph})",
        [FP_POLICY, *meta, *meta],
    ).fetchone()
    meta_battles, meta_cells = (int(x or 0) for x in w_row)
    seat_bal = _pilot_seat_balance(pilot_dir, policy_id=FP_POLICY)
    seat_ok = seat_bal is None or abs(seat_bal["p1_win_rate"] - 0.5) < 0.02
    meta_ok = meta_battles >= 9000 and meta_cells >= 1176 and seat_ok

    smoke_res = {"skipped": True}
    if run_smoke:
        sdir = Path(out_dir) / "smoke"
        sdir.mkdir(parents=True, exist_ok=True)
        sdb = sdir / "smoke.sqlite"
        if sdb.exists():
            sdb.unlink()
        scon = MDB.connect(sdb)
        try:
            ids = [
                MDB.add_team(scon, con.execute("SELECT paste FROM team WHERE team_id=?", (t,)).fetchone()[0], "smoke")[0]
                for t in meta[:2]
            ]
            runner = RMR.RustMatchupRunner(
                "rust_foulplay_det", samples=1, iterations=30000, workers=2, evidence=sdir / "evidence"
            )
            spid = runner.register(scon)
            ran = MDB.ensure(scon, spid, ids, ids, 2, seed=SEED, runner=runner, note="issue 474 smoke")
            unattr = int(scon.execute("SELECT COALESCE(SUM(unattributed), 0) FROM batch").fetchone()[0])
            smoke_res = {
                "passed": ran == 2 and unattr == 0 and runner.last["errors"] == 0 and runner.last["fallbacks"] == 0,
                "battles": ran,
                "unattributed": unattr,
                "errors": runner.last["errors"],
                "fallbacks": runner.last["fallbacks"],
                "rejected": runner.last["rejected"],
            }
        finally:
            scon.close()

    passed = (
        abs(rmse_only - 0.09130) < 0.00015
        and abs(rmse_bc - 0.08182) < 0.00015
        and pid == FP_POLICY
        and meta_ok
        and (smoke_res.get("passed", True))
    )
    return {
        "passed": passed,
        "pilot_oof_rmse_team_only": round(rmse_only, 5),
        "pilot_oof_rmse_team_bc": round(rmse_bc, 5),
        "matched_rust_policy_id": pid,
        "stored_meta_x_meta_battles": meta_battles,
        "stored_meta_x_meta_cells": meta_cells,
        "pilot_seat_balance": seat_bal,
        "smoke": smoke_res,
    }


def run_preflight(con, ds, *, pilot_dir=FPM.PILOT_DIR, mask_db=DEFAULT_MASK_DB, out_dir=DEFAULT_OUT, run_smoke=True):
    teams = ds["teams_by_hash"]
    verdicts = validate_candidates(teams)
    illegal = {h: err for h, (ok, err) in verdicts.items() if not ok}

    # Check exact illegal task and hash identity
    illegal_task_hits = [
        t["id"]
        for t in ds["tasks"]
        for arm in ARM_ORDER
        if t["arms"][arm]["canon_hash"] in illegal
    ]
    illegal_matches_pinned = (
        list(illegal.keys()) == [EXPECTED_ILLEGAL_HASH]
        and illegal_task_hits == [EXPECTED_ILLEGAL_TASK]
    )

    # Check hash parity against mask_lab_matrix.sqlite (fail closed unless explicitly disabled with mask_db=None)
    missing_mask_db = None
    mask_db_checked = mask_db is not None
    if mask_db_checked:
        if Path(mask_db).exists():
            mcon = sqlite3.connect(f"file:{mask_db}?mode=ro", uri=True)
            mhashes = {r[0] for r in mcon.execute("SELECT canon_hash FROM team")}
            mcon.close()
            missing_mask_db = sum(1 for h in teams if h not in mhashes)
        else:
            missing_mask_db = -1

    # Separation: held-out ranks 51-100 and pilot training teams (verified before fitting!)
    held_hits = [h for h, info in teams.items() if HO.is_heldout_text(info["canon_paste"])]
    pilot, m_only, _m_bc, pilot_hashes = fit_pilot_predictors(con, pilot_dir=pilot_dir, candidate_hashes=teams.keys())
    pilot_overlap = sorted(set(teams) & pilot_hashes)

    # Repeatability of team-only ridge fit
    _, m_only_2, _, _ = fit_pilot_predictors(con, pilot_dir=pilot_dir, candidate_hashes=teams.keys())
    s1 = score_team_only_ridge(m_only, teams)
    s2 = score_team_only_ridge(m_only_2, teams)
    repeat_diff = max(abs(s1[h]["pred"] - s2[h]["pred"]) for h in teams)

    mask_db_ok = (not mask_db_checked) or (missing_mask_db == 0)
    probes = {
        "inputs_and_coverage": {
            "passed": (
                len(ds["starts"]) == EXPECTED_STARTS
                and len(ds["tasks"]) == EXPECTED_TASKS
                and len(teams) == 777
                and illegal_matches_pinned
                and mask_db_ok
            ),
            "starts": len(ds["starts"]),
            "tasks": len(ds["tasks"]),
            "distinct_teams": len(teams),
            "showdown_legal": len(teams) - len(illegal),
            "showdown_illegal": illegal,
            "illegal_task_ids": illegal_task_hits,
            "missing_from_mask_lab_matrix": missing_mask_db,
        },
        "round_trip": _check_round_trip(teams),
        "separation": {
            "passed": len(held_hits) == 0 and len(pilot_overlap) == 0,
            "heldout_51_100_hits": len(held_hits),
            "pilot_train_overlap": len(pilot_overlap),
        },
        "invariance": _check_invariance(m_only, teams),
        "repeat": {"passed": repeat_diff == 0.0, "max_abs_diff": repeat_diff},
        "controls": _check_controls(con, pilot, out_dir, pilot_dir=pilot_dir, run_smoke=run_smoke),
        "skipped": {
            "training_smoke": "Fixed already-generated candidates; no generative model trained.",
            "condition": "No generative conditioning ask varied in this evaluation.",
            "copies": "Candidates are fixed masked completions of the 5 HPS starters; no new sampling.",
        },
    }
    all_passed = all(probes[k]["passed"] for k in ("inputs_and_coverage", "round_trip", "separation", "invariance", "repeat", "controls"))
    return {
        "all_passed": all_passed,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fingerprint": preflight_fingerprint(con, ds, pilot_dir),
        "probes": probes,
        "verdicts": {h: ok for h, (ok, _) in verdicts.items()},
    }


# ---------------------------------------------------------------- DB registration & battles
def register_legal_teams(con, ds):
    """Insert all Showdown-legal Mask Lab teams into matchup_regmb.sqlite and return {canon_hash: team_id}."""
    verdicts = validate_candidates(ds["teams_by_hash"])
    legal_hashes = sorted(h for h, (ok, _) in verdicts.items() if ok)
    held_ids = HO.team_ids(con)
    val = Validator()
    hash_to_tid = {}
    try:
        with con:
            for chash in legal_hashes:
                info = ds["teams_by_hash"][chash]
                tid, _created = MDB.add_team(con, info["canon_paste"], info["first_origin"], val)
                legal = con.execute("SELECT legal FROM team WHERE team_id=?", (tid,)).fetchone()[0]
                if legal != 1:
                    raise RuntimeError(f"Expected legal=1 for {chash} ({info['labels'][:2]}), got {legal}")
                if tid in held_ids:
                    raise HO.HeldoutLeak(f"Mask Lab team {tid} ({info['labels'][:2]}) matched held-out set")
                hash_to_tid[chash] = int(tid)
    finally:
        val.close()
    return hash_to_tid, verdicts


def battle_bc_all(con, ds, *, chunk=64, log=print):
    """Battle all 776 legal Mask Lab teams under shuffled-slot BC (policy_id = 8) in matchup_regmb.sqlite."""
    row = con.execute("SELECT row_policy, col_policy FROM policy WHERE policy_id=?", (BC_POLICY,)).fetchone()
    if not row or not row[0].startswith("bc_100.zip:") or "+slots-shuffled" not in row[0] or row[0] != row[1]:
        raise ValueError(f"policy {BC_POLICY} is {row}, expected shuffled-slot bc_100.zip")

    hash_to_tid, _ = register_legal_teams(con, ds)
    meta = MDB.set_members(con, "top50")
    start_ids = [hash_to_tid[s["canon_hash"]] for s in ds["starts"]]
    start_set = set(start_ids)
    cand_ids = sorted(tid for tid in set(hash_to_tid.values()) if tid not in start_set)

    t0 = time.perf_counter()
    n0 = MDB.ensure(con, BC_POLICY, start_ids, meta, PER_CELL_START, seed=SEED, note="issue 474 mask lab starts bc")
    log(f"BC policy_id={BC_POLICY} starts ({len(start_ids)} x {len(meta)} x {PER_CELL_START}): {n0} new battles in {time.perf_counter() - t0:.1f}s", flush=True)

    total = n0
    t_all = time.perf_counter()
    for i in range(0, len(cand_ids), chunk):
        part = cand_ids[i : i + chunk]
        tc = time.perf_counter()
        n = MDB.ensure(con, BC_POLICY, part, meta, PER_CELL_CAND, seed=SEED, note="issue 474 mask lab completions bc")
        total += n
        log(
            f"BC chunk {i + len(part)}/{len(cand_ids)}: {n} new battles in {time.perf_counter() - tc:.1f}s "
            f"(total {total} in {time.perf_counter() - t_all:.0f}s)",
            flush=True,
        )
    return {"policy_id": BC_POLICY, "new_battles": total, "teams": len(hash_to_tid)}


def battle_fp_all(con, ds, *, out_dir=DEFAULT_OUT, workers=8, chunk=32, allow_other_policy=False, log=print):
    """Battle all 776 legal Mask Lab teams under shuffled-slot Foul Play deterministic argmax (policy_id = 10)."""
    hash_to_tid, _ = register_legal_teams(con, ds)
    meta = MDB.set_members(con, "top50")
    start_ids = [hash_to_tid[s["canon_hash"]] for s in ds["starts"]]
    start_set = set(start_ids)
    cand_ids = sorted(tid for tid in set(hash_to_tid.values()) if tid not in start_set)

    RMR.EVIDENCE = Path(out_dir) / "evidence"
    runner = RMR.RustMatchupRunner(
        "rust_foulplay_det",
        samples=1,
        iterations=30000,
        workers=workers,
        allow_errors=False,
    )
    pid = runner.register(con)
    if not allow_other_policy and pid != FP_POLICY:
        raise RuntimeError(f"Expected policy_id={FP_POLICY}, got {pid}")

    t0 = time.perf_counter()
    n0 = MDB.ensure(
        con, pid, start_ids, meta, PER_CELL_START, seed=SEED, runner=runner, note="issue 474 mask lab starts fp"
    )
    if n0 > 0 and runner.last.get("errors", 0) > 0:
        raise RMR.RustRunnerError(f"Starts chunk had {runner.last['errors']} errors")
    log(
        f"FP policy_id={pid} starts ({len(start_ids)} x {len(meta)} x {PER_CELL_START}): "
        f"{n0} new battles in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    total_cand = 0
    t_all = time.perf_counter()
    for i in range(0, len(cand_ids), chunk):
        part = cand_ids[i : i + chunk]
        tc = time.perf_counter()
        n = MDB.ensure(
            con, pid, part, meta, PER_CELL_CAND, seed=SEED, runner=runner, note="issue 474 mask lab completions fp"
        )
        if n > 0 and runner.last.get("errors", 0) > 0:
            raise RMR.RustRunnerError(f"Chunk {i} had {runner.last['errors']} errors")
        total_cand += n
        done = i + len(part)
        elapsed = time.perf_counter() - t_all
        rate = total_cand / max(elapsed, 1e-6)
        rem_teams = len(cand_ids) - done
        eta_min = (rem_teams * len(meta) / max(rate, 0.1)) / 60.0 if total_cand > 0 else 0.0
        log(
            f"FP chunk {done}/{len(cand_ids)}: {n} new battles in {time.perf_counter() - tc:.1f}s "
            f"(cum {n0 + total_cand} battles, {rate:.2f}/s, ETA ~{eta_min:.1f}m)",
            flush=True,
        )
    return {"policy_id": pid, "new_battles": n0 + total_cand, "teams": len(hash_to_tid)}


# ---------------------------------------------------------------- reading cells & computing scores
def read_policy_scores(con, policy_id, hash_to_tid, weights, train39, val10):
    """Read directed cells for policy_id and compute top50 (weighted), train39, val10 win rates, counts, and per-opponent cells."""
    tids = sorted(set(hash_to_tid.values()))
    if not tids:
        return {}
    all_opps = sorted(weights)
    ph_t = ",".join("?" * len(tids))
    ph_o = ",".join("?" * len(all_opps))
    rows_lo = con.execute(
        f"SELECT lo, hi, lo_wins, hi_wins, ties, battles FROM cell "
        f"WHERE policy_id=? AND lo IN ({ph_t}) AND hi IN ({ph_o})",
        [policy_id, *tids, *all_opps],
    ).fetchall()
    rows_hi = con.execute(
        f"SELECT hi, lo, hi_wins, lo_wins, ties, battles FROM cell "
        f"WHERE policy_id=? AND hi IN ({ph_t}) AND lo IN ({ph_o})",
        [policy_id, *tids, *all_opps],
    ).fetchall()

    by_team = {tid: {} for tid in tids}
    for t, o, w, l, ti, b in rows_lo + rows_hi:
        if b > 0:
            by_team[int(t)][int(o)] = (int(w), int(l), int(ti), int(b))

    def agg(cell_map, opp_list, use_weights=False):
        num = 0.0
        den = 0.0
        tot_w = 0.0
        tot_b = 0
        cov = 0
        sub_cells = {}
        for o in opp_list:
            rec = cell_map.get(o)
            if rec is None:
                continue
            w, _, ti, b = rec
            wr_o = (w + 0.5 * ti) / b
            wt = weights[o] if use_weights else 1.0
            num += wt * wr_o
            den += wt
            tot_w += w + 0.5 * ti
            tot_b += b
            cov += 1
            sub_cells[o] = (w, ti, b, wt)
        if cov != len(opp_list) or den <= 0:
            return None
        wr = float(num / den)
        # Weighted binomial upper-bound variance for the panel average: sum((w_o/W)^2 * wr*(1-wr)/b_o)
        # Note: with b_o = 1 on a fixed panel, this conflates across-opponent difficulty variance with repeatability
        # and therefore serves only as an upper-bound binomial variance reference.
        w_sq_over_b = sum(((wt / den) ** 2) / b for _, _, b, wt in sub_cells.values())
        binom_ub_var = float(wr * (1.0 - wr) * w_sq_over_b)
        eff_n = float(1.0 / w_sq_over_b) if w_sq_over_b > 0 else float(tot_b)
        return {
            "wr": wr,
            "pooled_wr": float(tot_w / tot_b),
            "opponents": cov,
            "battles": tot_b,
            "effective_n": round(eff_n, 3),
            "binomial_upper_bound_var": binom_ub_var,
            "cells": sub_cells,
        }

    out = {}
    for chash, tid in hash_to_tid.items():
        cm = by_team[tid]
        top50 = agg(cm, all_opps, use_weights=True)
        t39 = agg(cm, train39, use_weights=False)
        v10 = agg(cm, val10, use_weights=False)
        if top50 and t39 and v10:
            out[chash] = {"team_id": tid, "top50": top50, "train39": t39, "val10": v10}
    return out


# ---------------------------------------------------------------- statistics & design-aware bootstrap
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def bootstrap_mean_ci(values, seed=SEED, n_boot=BOOTSTRAP):
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 5), round(float(hi), 5)]


def _draw_start_baselines(starts_meta, n_boot, rng):
    """Draw n_boot pooled-binomial resampled baseline win rates for each starting team.

    Approximates fixed-panel starting-team repeatability on each starter's total battles (b_tot = 196)
    at its weighted panel win rate; complementary to the joint opponent-panel bootstrap below.
    """
    n_s = len(starts_meta)
    draws = np.empty((n_boot, n_s), dtype=np.float64)
    for si, sm in enumerate(starts_meta):
        cells = sm.get("cells")
        if not cells:
            draws[:, si] = sm["wr"]
            continue
        b_tot = int(sm["battles"])
        p_hat = min(max(float(sm["wr"]), 0.0), 1.0)
        draws[:, si] = rng.binomial(b_tot, p_hat, size=n_boot) / max(b_tot, 1)
    return draws


def bootstrap_net_delta_with_baseline_ci(cand_vals, start_indices, starts_meta, *, seed=SEED, n_boot=BOOTSTRAP):
    """Bootstrap net delta vs unmasked starting team, propagating both task resampling AND baseline battle noise.

    cand_vals: array of length n_tasks with candidate win rate when legal/scored, or np.nan when illegal (contributes 0).
    start_indices: int array of length n_tasks giving index into starts_meta.
    """
    cand = np.asarray(cand_vals, dtype=np.float64)
    sidx = np.asarray(start_indices, dtype=np.int64)
    n = len(cand)
    if n == 0:
        return None
    rng = np.random.default_rng(seed)
    base_draws = _draw_start_baselines(starts_meta, n_boot, rng)  # (n_boot, n_starts)
    t_idx = rng.integers(0, n, size=(n_boot, n))
    c_samp = cand[t_idx]  # (n_boot, n)
    s_samp = sidx[t_idx]  # (n_boot, n)
    row_ix = np.arange(n_boot)[:, None]
    b_samp = base_draws[row_ix, s_samp]
    deltas = np.where(np.isfinite(c_samp), c_samp - b_samp, 0.0)
    means = deltas.mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 5), round(float(hi), 5)]


def bootstrap_h2h_net_with_baseline_ci(cand_a, cand_b, start_indices, starts_meta, *, seed=SEED, n_boot=BOOTSTRAP):
    """Paired bootstrap of (net_delta_a - net_delta_b) propagating baseline battle noise when only one arm is legal."""
    ca = np.asarray(cand_a, dtype=np.float64)
    cb = np.asarray(cand_b, dtype=np.float64)
    sidx = np.asarray(start_indices, dtype=np.int64)
    n = len(ca)
    if n == 0:
        return None
    rng = np.random.default_rng(seed)
    base_draws = _draw_start_baselines(starts_meta, n_boot, rng)
    t_idx = rng.integers(0, n, size=(n_boot, n))
    sa = ca[t_idx]
    sb = cb[t_idx]
    b_samp = base_draws[np.arange(n_boot)[:, None], sidx[t_idx]]
    da = np.where(np.isfinite(sa), sa - b_samp, 0.0)
    db = np.where(np.isfinite(sb), sb - b_samp, 0.0)
    means = (da - db).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 5), round(float(hi), 5)]


def bootstrap_opponent_panel_ci(ds, policy_scores, split_key, arm, *, opp_ids, opp_weights, seed=SEED, n_boot=BOOTSTRAP):
    """Jointly resample opponent columns across all teams (preserving shared starters, reused cells, and opponent correlation)."""
    if not policy_scores or not opp_ids:
        return None
    opps = list(opp_ids)
    w_vec = np.array([opp_weights[o] for o in opps], dtype=np.float64)
    m = len(opps)

    # Precompute (n_tasks, m) matrix of per-opponent delta contributions for this arm
    n_t = len(ds["tasks"])
    mat = np.zeros((n_t, m), dtype=np.float64)
    for ti, t in enumerate(ds["tasks"]):
        sh = t["start_hash"]
        ae = t["arms"][arm]
        ch = ae["canon_hash"] if (ae["ok"] and ae["canon_hash"]) else None
        if sh not in policy_scores or ch not in policy_scores:
            continue
        sc = policy_scores[sh][split_key]["cells"]
        cc = policy_scores[ch][split_key]["cells"]
        for oi, o in enumerate(opps):
            sw, sti, sb, _ = sc[o]
            cw, cti, cb, _ = cc[o]
            mat[ti, oi] = (cw + 0.5 * cti) / cb - (sw + 0.5 * sti) / sb
    col_means = mat.mean(axis=0)  # (m,) mean net delta across all 270 tasks vs each opponent
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    w_s = w_vec[idx]
    boot_vals = np.sum(col_means[idx] * w_s, axis=1) / np.sum(w_s, axis=1)
    lo, hi = np.quantile(boot_vals, [0.025, 0.975])
    return [round(float(lo), 5), round(float(hi), 5)]


def pearson_r(a, b):
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _avg_ranks(arr):
    x = np.asarray(arr, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def spearman_rho(a, b):
    if len(a) < 2:
        return None
    return pearson_r(_avg_ranks(a), _avg_ranks(b))


def calibration_metrics(pred, true, *, binom_ub_var=None, seed=SEED, n_boot=BOOTSTRAP):
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(true, dtype=np.float64)
    if len(p) < 2:
        return None
    err = p - y
    mse = float(np.mean(err * err))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    var_y = float(np.var(y))
    r2 = float(1.0 - mse / var_y) if var_y > 1e-12 else None
    r = pearson_r(p, y)
    rho = spearman_rho(p, y)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(p), size=(n_boot, len(p)))
    b_rmse = np.sqrt(np.mean((p[idx] - y[idx]) ** 2, axis=1))
    px = p[idx] - p[idx].mean(axis=1, keepdims=True)
    yx = y[idx] - y[idx].mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(px * px, axis=1) * np.sum(yx * yx, axis=1))
    b_r = np.where(denom > 1e-12, np.sum(px * yx, axis=1) / np.maximum(denom, 1e-12), np.nan)
    b_r = b_r[np.isfinite(b_r)]
    out = {
        "n": len(p),
        "mean_pred": round(float(p.mean()), 5),
        "mean_true": round(float(y.mean()), 5),
        "bias": round(bias, 5),
        "rmse": round(rmse, 5),
        "rmse_ci95": [round(float(x), 5) for x in np.quantile(b_rmse, [0.025, 0.975])],
        "mae": round(mae, 5),
        "r2": round(r2, 4) if r2 is not None else None,
        "pearson_r": round(r, 4) if r is not None else None,
        "pearson_r_ci95": [round(float(x), 4) for x in np.quantile(b_r, [0.025, 0.975])] if len(b_r) else None,
        "spearman_rho": round(rho, 4) if rho is not None else None,
    }
    if binom_ub_var is not None:
        nv = float(binom_ub_var)
        out["binomial_upper_bound_rmse_floor"] = round(math.sqrt(max(nv, 0.0)), 5)
    return out


def paired_surrogate_comparison(pred_a, pred_b, true, *, seed=SEED, n_boot=BOOTSTRAP):
    """Paired bootstrap 95% CIs for (r_a - r_b) and (rmse_a - rmse_b) on identical teams."""
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64)
    y = np.asarray(true, dtype=np.float64)
    if len(y) < 2:
        return None
    ra, rb = pearson_r(pa, y), pearson_r(pb, y)
    rmsea = float(math.sqrt(np.mean((pa - y) ** 2)))
    rmseb = float(math.sqrt(np.mean((pb - y) ** 2)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    ya = y[idx]
    yx = ya - ya.mean(axis=1, keepdims=True)
    yy = np.sum(yx * yx, axis=1)

    def _boot_r(arr):
        s = arr[idx]
        sx = s - s.mean(axis=1, keepdims=True)
        d = np.sqrt(np.sum(sx * sx, axis=1) * yy)
        return np.where(d > 1e-12, np.sum(sx * yx, axis=1) / np.maximum(d, 1e-12), np.nan)

    dr = _boot_r(pa) - _boot_r(pb)
    dr = dr[np.isfinite(dr)]
    drmse = np.sqrt(np.mean((pa[idx] - ya) ** 2, axis=1)) - np.sqrt(np.mean((pb[idx] - ya) ** 2, axis=1))
    return {
        "n": len(y),
        "r_diff": round(float(ra - rb), 4) if (ra is not None and rb is not None) else None,
        "r_diff_ci95": [round(float(x), 4) for x in np.quantile(dr, [0.025, 0.975])] if len(dr) else None,
        "rmse_diff": round(float(rmsea - rmseb), 5),
        "rmse_diff_ci95": [round(float(x), 5) for x in np.quantile(drmse, [0.025, 0.975])],
    }


# ---------------------------------------------------------------- full analysis
def summarize_scorer(  # noqa: C901
    ds,
    score_lookup,
    scorer_key,
    *,
    policy_scores=None,
    split_key=None,
    opp_ids=None,
    opp_weights=None,
):
    """Compute arm-level metrics, design-aware CIs, starter sensitivity, family breakdown, and paired head-to-head."""
    starts_val = {s["canon_hash"]: score_lookup.get(s["canon_hash"]) for s in ds["starts"]}
    start_scores = [v for v in starts_val.values() if v is not None]
    starts_meta = []
    for s in ds["starts"]:
        h = s["canon_hash"]
        meta_entry = {"id": s["id"], "wr": starts_val.get(h)}
        if policy_scores and split_key and h in policy_scores:
            meta_entry["battles"] = policy_scores[h][split_key]["battles"]
            meta_entry["cells"] = policy_scores[h][split_key]["cells"]
        starts_meta.append(meta_entry)
    has_start_battles = all("battles" in m for m in starts_meta) and len(starts_meta) == len(ds["starts"])

    arms_out = {}
    for arm in ARM_ORDER:
        cond_w, cond_orig, cond_rand, net_d = [], [], [], []
        cand_arr, sidx_arr = [], []
        by_fam = {f: {"cond_w": [], "cond_orig": [], "net_d": [], "cand": [], "sidx": [], "legal": 0, "n": 0} for f in FAMILIES}
        by_starter = {s["id"]: [] for s in ds["starts"]}
        legal_showdown = 0
        legal_unscored = 0
        diff_on_arm_legal = []

        for t in ds["tasks"]:
            fam = t["family"]
            si = t["start_index"]
            sid = t["start_id"]
            by_fam[fam]["n"] += 1
            orig_s = starts_val.get(t["start_hash"])
            rand_h = t["arms"]["random_fill"]["canon_hash"]
            rand_s = score_lookup.get(rand_h) if rand_h else None
            ae = t["arms"][arm]
            if ae["ok"]:
                legal_showdown += 1
            val = score_lookup.get(ae["canon_hash"]) if (ae["ok"] and ae["canon_hash"]) else None
            if ae["ok"] and val is None:
                legal_unscored += 1
            if val is not None and orig_s is not None:
                delta = val - orig_s
                is_noop = ae["canon_hash"] == t["start_hash"]
                # Identical-to-starter completions have exact 0.0 delta (no baseline resampling noise).
                boot_cand_val = np.nan if is_noop else val
                cond_w.append(val)
                cond_orig.append(delta)
                if rand_s is not None:
                    cond_rand.append(val - rand_s)
                diff_entry = t["arms"].get("diffusion_v3")
                if diff_entry and diff_entry["ok"] and diff_entry["canon_hash"] in score_lookup:
                    diff_on_arm_legal.append(score_lookup[diff_entry["canon_hash"]])
                net_d.append(delta)
                cand_arr.append(boot_cand_val)
                sidx_arr.append(si)
                by_starter[sid].append(delta)
                by_fam[fam]["legal"] += 1
                by_fam[fam]["cond_w"].append(val)
                by_fam[fam]["cond_orig"].append(delta)
                by_fam[fam]["net_d"].append(delta)
                by_fam[fam]["cand"].append(boot_cand_val)
                by_fam[fam]["sidx"].append(si)
            elif orig_s is not None:
                net_d.append(0.0)
                cand_arr.append(np.nan)
                sidx_arr.append(si)
                by_starter[sid].append(0.0)
                by_fam[fam]["net_d"].append(0.0)
                by_fam[fam]["cand"].append(np.nan)
                by_fam[fam]["sidx"].append(si)

        fam_summary = {}
        for f in FAMILIES:
            fd = by_fam[f]
            if fd["net_d"]:
                if has_start_battles:
                    f_ci = bootstrap_net_delta_with_baseline_ci(fd["cand"], fd["sidx"], starts_meta, seed=SEED + 11)
                else:
                    f_ci = bootstrap_mean_ci(fd["net_d"], seed=SEED + 11)
            else:
                f_ci = None
            fam_summary[f] = {
                "n": fd["n"],
                "legal_scored": fd["legal"],
                "cond_win_rate": round(float(np.mean(fd["cond_w"])), 5) if fd["cond_w"] else None,
                "cond_delta_vs_orig_pp": round(100.0 * float(np.mean(fd["cond_orig"])), 3) if fd["cond_orig"] else None,
                "net_delta_vs_orig_pp": round(100.0 * float(np.mean(fd["net_d"])), 3) if fd["net_d"] else None,
                "net_delta_ci95_pp": [round(100.0 * x, 3) for x in f_ci] if f_ci else None,
            }

        task_only_ci = bootstrap_mean_ci(net_d, seed=SEED + 3) if net_d else None
        primary_ci = (
            bootstrap_net_delta_with_baseline_ci(cand_arr, sidx_arr, starts_meta, seed=SEED + 3)
            if (net_d and has_start_battles)
            else task_only_ci
        )
        opp_ci = (
            bootstrap_opponent_panel_ci(
                ds, policy_scores, split_key, arm, opp_ids=opp_ids, opp_weights=opp_weights, seed=SEED + 4
            )
            if (policy_scores and split_key and opp_ids and opp_weights)
            else None
        )
        starter_means = {sid: round(100.0 * float(np.mean(vals)), 3) for sid, vals in by_starter.items() if vals}
        loso = {}
        if len(starter_means) >= 2:
            for drop_sid in starter_means:
                kept = [v for sid, vals in by_starter.items() if sid != drop_sid for v in vals]
                loso[drop_sid] = round(100.0 * float(np.mean(kept)), 3)

        pk_legal = by_fam["pokemon"]["legal"]
        arms_out[arm] = {
            "reader_name": ARM_NAMES[arm],
            "tasks": len(ds["tasks"]),
            "legal_showdown": legal_showdown,
            "legal_scored": len(cond_w),
            "legal_unscored": legal_unscored,
            "legal_rate": round(legal_showdown / len(ds["tasks"]), 4),
            "legal_ci95": wilson_ci(legal_showdown, len(ds["tasks"])),
            "legal_whole_pokemon_share": round(pk_legal / len(cond_w), 4) if cond_w else None,
            "diffusion_on_arm_legal_win_rate": round(float(np.mean(diff_on_arm_legal)), 5) if diff_on_arm_legal else None,
            "cond_win_rate": round(float(np.mean(cond_w)), 5) if cond_w else None,
            "cond_win_ci95": bootstrap_mean_ci(cond_w, seed=SEED + 1),
            "cond_delta_vs_orig_pp": round(100.0 * float(np.mean(cond_orig)), 3) if cond_orig else None,
            "cond_delta_vs_orig_ci95_pp": [round(100.0 * x, 3) for x in bootstrap_mean_ci(cond_orig, seed=SEED + 2)]
            if cond_orig
            else None,
            "cond_delta_vs_rand_pp": round(100.0 * float(np.mean(cond_rand)), 3) if cond_rand else None,
            "net_delta_vs_orig_pp": round(100.0 * float(np.mean(net_d)), 3) if net_d else None,
            "net_delta_vs_orig_ci95_pp": [round(100.0 * x, 3) for x in primary_ci] if primary_ci else None,
            "net_delta_task_only_ci95_pp": [round(100.0 * x, 3) for x in task_only_ci] if task_only_ci else None,
            "net_delta_opp_panel_ci95_pp": [round(100.0 * x, 3) for x in opp_ci] if opp_ci else None,
            "by_starter_net_delta_pp": starter_means,
            "leave_one_starter_out_pp": {
                "min": min(loso.values()),
                "max": max(loso.values()),
                "by_dropped_starter": loso,
            }
            if loso
            else None,
            "by_family": fam_summary,
        }

    # Paired head-to-head on jointly legal tasks AND full 270-task net deltas (with baseline noise)
    h2h = {}
    for a, b in (("inkling_regmb", "diffusion_v3"), ("inkling_regmb", "ling_regmb"), ("ling_regmb", "diffusion_v3")):
        joint_diffs, net_diffs = [], []
        ca_arr, cb_arr, sidx_arr = [], [], []
        for t in ds["tasks"]:
            orig_s = starts_val.get(t["start_hash"])
            ha, hb = t["arms"][a]["canon_hash"], t["arms"][b]["canon_hash"]
            sa = score_lookup.get(ha) if (t["arms"][a]["ok"] and ha) else None
            sb = score_lookup.get(hb) if (t["arms"][b]["ok"] and hb) else None
            if sa is not None and sb is not None:
                joint_diffs.append(sa - sb)
            if orig_s is not None:
                da = (sa - orig_s) if sa is not None else 0.0
                db = (sb - orig_s) if sb is not None else 0.0
                net_diffs.append(da - db)
                ca_arr.append(sa if sa is not None else np.nan)
                cb_arr.append(sb if sb is not None else np.nan)
                sidx_arr.append(t["start_index"])
        net_ci = (
            bootstrap_h2h_net_with_baseline_ci(ca_arr, cb_arr, sidx_arr, starts_meta, seed=SEED + 8)
            if (net_diffs and has_start_battles)
            else (bootstrap_mean_ci(net_diffs, seed=SEED + 8) if net_diffs else None)
        )
        h2h[f"{a}_minus_{b}"] = {
            "jointly_legal_n": len(joint_diffs),
            "jointly_legal_diff_pp": round(100.0 * float(np.mean(joint_diffs)), 3) if joint_diffs else None,
            "jointly_legal_ci95_pp": [round(100.0 * x, 3) for x in bootstrap_mean_ci(joint_diffs, seed=SEED + 7)]
            if joint_diffs
            else None,
            "net_270_diff_pp": round(100.0 * float(np.mean(net_diffs)), 3) if net_diffs else None,
            "net_270_ci95_pp": [round(100.0 * x, 3) for x in net_ci] if net_ci else None,
        }

    return {
        "scorer": scorer_key,
        "reader_name": SCORER_NAMES.get(scorer_key, scorer_key),
        "ci_method": "tasks_plus_baseline_battle_resample" if has_start_battles else "tasks_bootstrap",
        "unmasked_starts_mean": round(float(np.mean(start_scores)), 5) if start_scores else None,
        "unmasked_starts": {s["id"]: starts_val.get(s["canon_hash"]) for s in ds["starts"]},
        "arms": arms_out,
        "head_to_head": h2h,
    }


def evaluate_surrogate_vs_truth(ds, pred_lookup, fp_scores, split_key="top50", *, raw_pred_lookup=None):  # noqa: C901
    """Evaluate one predictor against ground-truth Foul Play (policy_id = 10), including zero-clipping and unclipped diagnostics."""
    hashes = [h for h in sorted(fp_scores) if h in pred_lookup]
    if len(hashes) < 2:
        return None
    p = [pred_lookup[h] for h in hashes]
    y = [fp_scores[h][split_key]["wr"] for h in hashes]
    noise_vars = [fp_scores[h][split_key].get("binomial_upper_bound_var", 0.0) for h in hashes]
    overall = calibration_metrics(p, y, binom_ub_var=float(np.mean(noise_vars)))

    # Zero-clipping diagnostics and unclipped linear evaluation
    clipped_zero_count = sum(1 for v in p if v <= 0.0)
    unclipped_overall = None
    if raw_pred_lookup is not None and all(h in raw_pred_lookup for h in hashes):
        p_raw = [raw_pred_lookup[h] for h in hashes]
        unclipped_overall = calibration_metrics(p_raw, y, binom_ub_var=float(np.mean(noise_vars)))

    # Excluding Whole Pokémon teams (diagnostics on non-Whole-Pokémon subset)
    pk_hashes = {
        t["arms"][arm]["canon_hash"]
        for t in ds["tasks"]
        if t["family"] == "pokemon"
        for arm in ARM_ORDER
        if t["arms"][arm]["ok"] and t["arms"][arm]["canon_hash"]
    }
    non_pk = [h for h in hashes if h not in pk_hashes]
    excl_pokemon = (
        calibration_metrics(
            [pred_lookup[h] for h in non_pk],
            [fp_scores[h][split_key]["wr"] for h in non_pk],
            binom_ub_var=float(np.mean([fp_scores[h][split_key].get("binomial_upper_bound_var", 0.0) for h in non_pk])),
        )
        if len(non_pk) >= 2
        else None
    )

    # Within-starter Pearson r (distinct teams descending from each starting team)
    within_starter_r = {}
    for s in ds["starts"]:
        sid = s["id"]
        sh_set = {s["canon_hash"]}
        for t in ds["tasks"]:
            if t["start_id"] != sid:
                continue
            for arm in ARM_ORDER:
                h = t["arms"][arm]["canon_hash"]
                if t["arms"][arm]["ok"] and h:
                    sh_set.add(h)
        s_hashes = sorted(h for h in sh_set if h in fp_scores and h in pred_lookup)
        if len(s_hashes) >= 2:
            sr = pearson_r([pred_lookup[h] for h in s_hashes], [fp_scores[h][split_key]["wr"] for h in s_hashes])
            if sr is not None:
                within_starter_r[sid] = round(sr, 4)

    # By arm (distinct teams belonging to each arm)
    by_arm = {}
    for arm in ARM_ORDER:
        ah = sorted({
            t["arms"][arm]["canon_hash"]
            for t in ds["tasks"]
            if t["arms"][arm]["ok"] and t["arms"][arm]["canon_hash"] in fp_scores and t["arms"][arm]["canon_hash"] in pred_lookup
        })
        if len(ah) >= 2:
            pa = [pred_lookup[h] for h in ah]
            ya = [fp_scores[h][split_key]["wr"] for h in ah]
            nva = [fp_scores[h][split_key].get("binomial_upper_bound_var", 0.0) for h in ah]
            by_arm[arm] = calibration_metrics(pa, ya, binom_ub_var=float(np.mean(nva)))

    # Delta vs unmasked across all legal task-arm instances, overall and by family (clipped + unclipped)
    dp_all, dy_all, dp_raw_all = [], [], []
    by_fam_delta, by_fam_delta_raw, by_fam_zero_delta = {}, {}, {}
    for fam in FAMILIES:
        dp_f, dy_f, dp_raw_f = [], [], []
        for t in ds["tasks"]:
            if t["family"] != fam:
                continue
            sh = t["start_hash"]
            if sh not in fp_scores or sh not in pred_lookup:
                continue
            for arm in ARM_ORDER:
                h = t["arms"][arm]["canon_hash"]
                if not t["arms"][arm]["ok"] or h not in fp_scores or h not in pred_lookup:
                    continue
                dp = pred_lookup[h] - pred_lookup[sh]
                dy = fp_scores[h][split_key]["wr"] - fp_scores[sh][split_key]["wr"]
                dp_f.append(dp)
                dy_f.append(dy)
                dp_all.append(dp)
                dy_all.append(dy)
                if raw_pred_lookup is not None and h in raw_pred_lookup and sh in raw_pred_lookup:
                    dpr = raw_pred_lookup[h] - raw_pred_lookup[sh]
                    dp_raw_f.append(dpr)
                    dp_raw_all.append(dpr)
        if len(dp_f) >= 2:
            by_fam_delta[fam] = calibration_metrics(dp_f, dy_f)
            by_fam_zero_delta[fam] = round(sum(1 for v in dp_f if abs(v) < 1e-12) / len(dp_f), 4)
        if len(dp_raw_f) >= 2:
            by_fam_delta_raw[fam] = calibration_metrics(dp_raw_f, dy_f)
    delta_overall = calibration_metrics(dp_all, dy_all) if len(dp_all) >= 2 else None
    delta_overall_raw = calibration_metrics(dp_raw_all, dy_all) if len(dp_raw_all) == len(dy_all) and len(dp_raw_all) >= 2 else None

    # Within-task selection across distinct legal candidates (ties scored 0.5 in primary concordance, plus strict)
    sel_pred_fp, sel_best_obs_fp, sel_rand_fp = [], [], []
    pairwise_strict = 0
    pairwise_ties = 0
    pairwise_total = 0
    for t in ds["tasks"]:
        cands = []
        seen_h = set()
        for arm in ARM_ORDER:
            h = t["arms"][arm]["canon_hash"]
            if t["arms"][arm]["ok"] and h and h not in seen_h and h in fp_scores and h in pred_lookup:
                seen_h.add(h)
                cands.append((pred_lookup[h], fp_scores[h][split_key]["wr"]))
        if len(cands) < 2:
            continue
        # Average observed FP across tied top predictions so tie-breaking does not depend on arm order
        max_p = max(x[0] for x in cands)
        top_cands = [x[1] for x in cands if abs(x[0] - max_p) <= 1e-12]
        sel_pred_fp.append(float(np.mean(top_cands)))
        sel_best_obs_fp.append(max(x[1] for x in cands))
        sel_rand_fp.append(float(np.mean([x[1] for x in cands])))
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                dy = cands[i][1] - cands[j][1]
                if abs(dy) > 1e-12:
                    pairwise_total += 1
                    dp = cands[i][0] - cands[j][0]
                    if abs(dp) <= 1e-12:
                        pairwise_ties += 1
                    elif dp * dy > 0:
                        pairwise_strict += 1

    selection = {
        "tasks_with_2plus_distinct": len(sel_pred_fp),
        "predictor_pick_mean_fp": round(float(np.mean(sel_pred_fp)), 5) if sel_pred_fp else None,
        "random_pick_mean_fp": round(float(np.mean(sel_rand_fp)), 5) if sel_rand_fp else None,
        "best_observed_pick_mean_fp": round(float(np.mean(sel_best_obs_fp)), 5) if sel_best_obs_fp else None,
        "gain_over_random_pp": round(100.0 * (float(np.mean(sel_pred_fp)) - float(np.mean(sel_rand_fp))), 3)
        if sel_pred_fp
        else None,
        "gain_over_random_ci95_pp": [
            round(100.0 * x, 3)
            for x in bootstrap_mean_ci([a - b for a, b in zip(sel_pred_fp, sel_rand_fp)], seed=SEED + 21)
        ]
        if sel_pred_fp
        else None,
        "pairwise_concordance": round((pairwise_strict + 0.5 * pairwise_ties) / pairwise_total, 4) if pairwise_total else None,
        "pairwise_concordance_strict": round(pairwise_strict / pairwise_total, 4) if pairwise_total else None,
        "pairwise_pred_ties": pairwise_ties,
        "pairwise_n": pairwise_total,
    }
    return {
        "split": split_key,
        "overall": overall,
        "unclipped_overall": unclipped_overall,
        "zero_clipped_count": clipped_zero_count,
        "zero_clipped_share": round(clipped_zero_count / len(p), 4),
        "excluding_pokemon": excl_pokemon,
        "within_starter_r": within_starter_r,
        "by_arm": by_arm,
        "delta_vs_unmasked": {
            "overall": delta_overall,
            "unclipped_overall": delta_overall_raw,
            "by_family": by_fam_delta,
            "by_family_unclipped": by_fam_delta_raw,
            "by_family_zero_delta_share": by_fam_zero_delta,
        },
        "within_task_selection": selection,
    }


# ---------------------------------------------------------------- ECharts figures
def write_figures(results, out_dirs):  # noqa: C901
    """Write the 3 pre-registered interactive ECharts HTML pages to each directory in out_dirs."""
    pages = []
    scorers = results["scorers"]
    has_fp = "foul_play_det_top50" in scorers

    # Figure 1: Arm net win-rate gain vs unmasked team across scorers (with 95% CI whiskers on Measured Foul Play)
    scorer_specs = [
        ("foul_play_det_top50", SCORER_NAMES["foul_play_det_top50"], "#0f766e"),
        ("predictor_team_only", SCORER_NAMES["predictor_team_only"], "#d97706"),
        ("predictor_team_bc", SCORER_NAMES["predictor_team_bc"], "#2563eb"),
        ("bc_shuffled_top50", SCORER_NAMES["bc_shuffled_top50"], "#7c3aed"),
        ("bc_listed_legacy", SCORER_NAMES["bc_listed_legacy"], "#9ca3af"),
    ]
    active_specs = [(k, lbl, col) for k, lbl, col in scorer_specs if k in scorers]
    arm_cats = [ARM_SHORT[a] for a in ARM_ORDER]
    series_1 = []
    for k, lbl, col in active_specs:
        vals = [scorers[k]["arms"][a]["net_delta_vs_orig_pp"] for a in ARM_ORDER]
        data_items = [
            {"value": v, "label": {"position": "bottom" if v < 0 else "top"}}
            for v in vals
        ]
        series_1.append({
            "name": lbl,
            "type": "bar",
            "barGap": "15%",
            "itemStyle": {"color": col},
            "emphasis": {"focus": "series"},
            "label": {
                "show": True,
                "fontSize": 10,
                "formatter": "js:p => (p.value >= 0 ? '+' : '') + p.value.toFixed(2)",
            },
            "labelLayout": {"hideOverlap": True},
            "data": data_items,
        })

    # Add 95% CI whiskers (tasks + baseline battle noise) on Measured Foul Play bars
    if has_fp:
        n_bars = len(active_specs)
        # First bar in the cluster: offset fraction from category center for barWidth default
        ci_rows = []
        for idx_a, a in enumerate(ARM_ORDER):
            ci = scorers["foul_play_det_top50"]["arms"][a].get("net_delta_vs_orig_ci95_pp")
            if ci:
                ci_rows.append([idx_a, ci[0], ci[1]])
        if ci_rows:
            series_1.append({
                "name": "95% confidence interval (Measured Foul Play)",
                "type": "custom",
                "silent": True,
                "tooltip": {"show": False},
                "z": 10,
                "renderItem": (
                    "js:(params, api) => {"
                    "const xIdx = api.value(0), lo = api.value(1), hi = api.value(2);"
                    f"const layout = api.barLayout({{barGap:'15%', count:{n_bars}}});"
                    "const xOff = layout[0].offsetCenter;"
                    "const pLo = api.coord([xIdx, lo]), pHi = api.coord([xIdx, hi]);"
                    "const x = pLo[0] + xOff, cap = 4;"
                    "const col = matchMedia('(prefers-color-scheme: dark)').matches ? '#f2f1ee' : '#0b0b0b';"
                    "return {type:'group', children:["
                    "{type:'line', shape:{x1:x, y1:pLo[1], x2:x, y2:pHi[1]}, style:{stroke:col, lineWidth:1.6}},"
                    "{type:'line', shape:{x1:x-cap, y1:pLo[1], x2:x+cap, y2:pLo[1]}, style:{stroke:col, lineWidth:1.6}},"
                    "{type:'line', shape:{x1:x-cap, y1:pHi[1], x2:x+cap, y2:pHi[1]}, style:{stroke:col, lineWidth:1.6}}"
                    "]};}"
                ),
                "data": ci_rows,
            })

    opt1 = {
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "valueFormatter": "js:v => (v >= 0 ? '+' : '') + v.toFixed(2) + ' percentage points'",
        },
        "legend": {"top": 4, "itemGap": 12, "data": [lbl for _, lbl, _ in active_specs]},
        "grid": {"left": 74, "right": 24, "top": 88, "bottom": 42},
        "xAxis": {"type": "category", "data": arm_cats},
        "yAxis": {
            "type": "value",
            "name": "Net win-rate change vs. unmasked (percentage points)",
            "nameLocation": "middle",
            "nameGap": 50,
        },
        "series": series_1,
    }
    n_battle_legal = (results.get("counts") or {}).get("battle_legal")
    n_legal_str = str(n_battle_legal) if n_battle_legal is not None else "all"
    if has_fp:
        fp_arms = scorers["foul_play_det_top50"]["arms"]

        def _arm_note(arm_key, include_diff_on_ink=False):
            a = fp_arms[arm_key]
            n_t = a.get("tasks", EXPECTED_TASKS)
            n_s = a.get("legal_scored", 0)
            pk_sh = a.get("legal_whole_pokemon_share")
            parts = [f"{n_s}/{n_t} scored"]
            if pk_sh is not None:
                parts.append(f"{100.0 * pk_sh:.1f}% Whole Pokémon")
            if include_diff_on_ink:
                ink_a = fp_arms["inkling_regmb"]
                d_on_ink = ink_a.get("diffusion_on_arm_legal_win_rate")
                if d_on_ink is not None:
                    parts.append(f"{100.0 * d_on_ink:.2f}% on Inkling's {ink_a.get('legal_scored', 0)} legal tasks")
            return f"{ARM_SHORT[arm_key]} {100.0 * a['cond_win_rate']:.2f}% ({'; '.join(parts)})"

        legal_note = (
            "Whiskers show 95% confidence intervals resampling tasks and starting-team baseline battles. "
            "Unmatched legal-only Foul Play means (not directly comparable across arms because each arm passes a different mix of task families and mask depths): "
            + ", ".join([
                _arm_note("inkling_regmb"),
                _arm_note("ling_regmb"),
                _arm_note("diffusion_v3", include_diff_on_ink=True),
                _arm_note("random_fill"),
            ])
            + "."
        )
    else:
        legal_note = "Both language-model arms use the Regulation M-B prompt."

    # Figure 2: Scatter of predicted vs measured Foul Play win rate (2 panels, zoomable, reader-friendly tooltips)
    opt2 = None
    sub2 = ""
    if has_fp and "team_table" in results:
        svt = results.get("surrogate_vs_truth") or {}
        panel_specs = [("pred_team_only", "predictor_team_only_vs_fp_top50", SCORER_NAMES["predictor_team_only"])]
        has_bc_pred = (
            "predictor_team_bc_vs_fp_top50" in svt
            and any(r.get("pred_team_bc") is not None for r in results["team_table"])
        )
        if has_bc_pred:
            panel_specs.append(("pred_team_bc", "predictor_team_bc_vs_fp_top50", SCORER_NAMES["predictor_team_bc"]))

        all_vals = []
        for field_k, _, _ in panel_specs:
            for r in results["team_table"]:
                if r.get("fp_top50") is not None and r.get(field_k) is not None:
                    all_vals.extend([100.0 * r[field_k], 100.0 * r["fp_top50"]])
        max_xy = math.ceil(max([*all_vals, 50.0]) / 10.0) * 10.0

        n_p = len(panel_specs)
        grids_2, xaxes_2, yaxes_2, titles_2, series_2 = [], [], [], [], []
        for pi, (field_k, cal_k, ptitle) in enumerate(panel_specs):
            cal = svt[cal_k]["overall"]
            if n_p == 1:
                grids_2.append({"left": 68, "right": 24, "top": 68, "bottom": 54})
                t_left = "50%"
            else:
                left_pct = 8 + pi * 48
                grids_2.append({"left": f"{left_pct}%", "width": "39%", "top": 80, "bottom": 54})
                t_left = f"{left_pct + 19.5}%"
            titles_2.append({
                "text": (
                    f"{ptitle}\n"
                    f"Pearson r = {cal['pearson_r']:.3f} · Spearman = {cal['spearman_rho']:.3f} · "
                    f"RMSE = {100*cal['rmse']:.2f} pp"
                ),
                "left": t_left,
                "top": 30 if n_p > 1 else 26,
                "textAlign": "center",
                "textStyle": {"fontSize": 11.5, "fontWeight": "bold"},
            })
            xaxes_2.append({
                "gridIndex": pi,
                "type": "value",
                "name": "Predicted Foul Play win rate (%)",
                "nameLocation": "middle",
                "nameGap": 32,
                "min": 0,
                "max": max_xy,
            })
            yaxes_2.append({
                "gridIndex": pi,
                "type": "value",
                "name": "Measured Foul Play win rate (%)" if pi == 0 else "",
                "nameLocation": "middle",
                "nameGap": 42,
                "min": 0,
                "max": max_xy,
            })
            series_2.append({
                "name": "Perfect calibration (y = x)",
                "type": "line",
                "xAxisIndex": pi,
                "yAxisIndex": pi,
                "data": [[0, 0], [max_xy, max_xy]],
                "symbol": "none",
                "lineStyle": {"type": "dashed", "color": "#6f6e69", "width": 1.2},
                "emphasis": {"focus": "series"},
                "silent": True,
                "tooltip": {"show": False},
            })
            by_arm_pts = {a: [] for a in (*ARM_ORDER, "unmasked")}
            for r in results["team_table"]:
                if r.get("fp_top50") is not None and r.get(field_k) is not None:
                    by_arm_pts[r["primary_arm"]].append([
                        round(100.0 * r[field_k], 2),
                        round(100.0 * r["fp_top50"], 2),
                        r.get("display_label") or r["first_label"],
                    ])
            for arm in (*ARM_ORDER, "unmasked"):
                if not by_arm_pts[arm]:
                    continue
                series_2.append({
                    "name": ARM_SHORT[arm],
                    "type": "scatter",
                    "xAxisIndex": pi,
                    "yAxisIndex": pi,
                    "symbolSize": 6 if arm != "unmasked" else 10,
                    "itemStyle": {"color": ARM_COLORS[arm], "opacity": 0.68 if arm != "unmasked" else 1.0},
                    "emphasis": {"focus": "series"},
                    "data": by_arm_pts[arm],
                })
        cal_only = svt["predictor_team_only_vs_fp_top50"]
        axis_idxs = list(range(n_p))
        opt2 = {
            "title": titles_2,
            "tooltip": {
                "trigger": "item",
                "axisPointer": {"type": "cross"},
                "formatter": "js:p => `${p.seriesName}<br>${p.value[2]}<br>Predicted: ${p.value[0].toFixed(2)}%<br>Measured Foul Play: ${p.value[1].toFixed(2)}%`",
            },
            "dataZoom": [
                {"type": "inside", "xAxisIndex": axis_idxs},
                {"type": "inside", "yAxisIndex": axis_idxs},
            ],
            "legend": {"top": 2, "data": [ARM_SHORT[a] for a in (*ARM_ORDER, "unmasked")]},
            "grid": grids_2,
            "xAxis": xaxes_2,
            "yAxis": yaxes_2,
            "series": series_2,
        }
        z_cnt = cal_only.get("zero_clipped_count", 0)
        z_pct = 100.0 * cal_only.get("zero_clipped_share", 0.0)
        sub2 = (
            f"All {cal_only['overall']['n']} battle-legal Mask Lab teams against 49 distinct top-50 meta opponents "
            f"(scroll to zoom). {z_cnt} team-only predictions ({z_pct:.1f}%) clip to 0%."
        )

    # Figure 3: Net delta by masked family (2-panel Measured Foul Play vs Team-only ridge predictor)
    fam_cats = [FAMILY_LABELS[f] for f in FAMILIES]
    if has_fp:
        fam_panels = [
            ("foul_play_det_top50", SCORER_NAMES["foul_play_det_top50"]),
            ("predictor_team_only", SCORER_NAMES["predictor_team_only"]),
        ]
        all_fv = [
            scorers[sk]["arms"][a]["by_family"][f]["net_delta_vs_orig_pp"]
            for sk, _ in fam_panels
            for a in ARM_ORDER
            for f in FAMILIES
        ]
        y_lo = math.floor(min([*all_fv, -1.0]) - 0.5)
        y_hi = math.ceil(max([*all_fv, 2.0]) + 1.0)
        grids_3 = [
            {"left": 74, "right": 24, "top": 68, "height": "33%"},
            {"left": 74, "right": 24, "top": "59%", "height": "33%"},
        ]
        titles_3 = [
            {"text": fam_panels[0][1], "left": 74, "top": 36, "textStyle": {"fontSize": 12.5, "fontWeight": "bold"}},
            {"text": fam_panels[1][1], "left": 74, "top": "52%", "textStyle": {"fontSize": 12.5, "fontWeight": "bold"}},
        ]
        xaxes_3 = [
            {"gridIndex": 0, "type": "category", "data": fam_cats},
            {"gridIndex": 1, "type": "category", "data": fam_cats},
        ]
        yaxes_3 = [
            {
                "gridIndex": 0,
                "type": "value",
                "name": "Net win-rate change (pp)",
                "nameLocation": "middle",
                "nameGap": 46,
                "min": y_lo,
                "max": y_hi,
            },
            {
                "gridIndex": 1,
                "type": "value",
                "name": "Net win-rate change (pp)",
                "nameLocation": "middle",
                "nameGap": 46,
                "min": y_lo,
                "max": y_hi,
            },
        ]
        series_3 = []
        for pi, (sk, _) in enumerate(fam_panels):
            for arm in ARM_ORDER:
                vals = [scorers[sk]["arms"][arm]["by_family"][f]["net_delta_vs_orig_pp"] for f in FAMILIES]
                series_3.append({
                    "name": ARM_SHORT[arm],
                    "type": "bar",
                    "xAxisIndex": pi,
                    "yAxisIndex": pi,
                    "itemStyle": {"color": ARM_COLORS[arm]},
                    "emphasis": {"focus": "series"},
                    "data": vals,
                })
        opt3 = {
            "title": titles_3,
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
                "valueFormatter": "js:v => (v >= 0 ? '+' : '') + v.toFixed(2) + ' percentage points'",
            },
            "legend": {"top": 4, "data": [ARM_SHORT[a] for a in ARM_ORDER]},
            "grid": grids_3,
            "xAxis": xaxes_3,
            "yAxis": yaxes_3,
            "series": series_3,
        }
        height_3 = 560
    else:
        series_3 = []
        for arm in ARM_ORDER:
            vals = [scorers["predictor_team_only"]["arms"][arm]["by_family"][f]["net_delta_vs_orig_pp"] for f in FAMILIES]
            series_3.append({
                "name": ARM_SHORT[arm],
                "type": "bar",
                "itemStyle": {"color": ARM_COLORS[arm]},
                "emphasis": {"focus": "series"},
                "data": vals,
            })
        opt3 = {
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
                "valueFormatter": "js:v => (v >= 0 ? '+' : '') + v.toFixed(2) + ' percentage points'",
            },
            "legend": {"top": 4},
            "grid": {"left": 74, "right": 24, "top": 48, "bottom": 40},
            "xAxis": {"type": "category", "data": fam_cats},
            "yAxis": {
                "type": "value",
                "name": "Net win-rate change vs. unmasked (percentage points)",
                "nameLocation": "middle",
                "nameGap": 48,
            },
            "series": series_3,
        }
        height_3 = 440

    for out_dir in out_dirs:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pages.append(
            EC.write_chart(
                opt1,
                out_dir / "fig1_arm_net_delta_by_scorer.html",
                title="Mask Lab 270-task net win-rate change across scorers",
                subtitle="Mean net win-rate change in percentage points (pp) relative to unmasked starting teams across all 270 tasks (illegal completions fall back to 0 pp); both language-model arms use the Regulation M-B prompt.",
                note=legal_note,
                height=440,
            )
        )
        if opt2 is not None:
            pages.append(
                EC.write_chart(
                    opt2,
                    out_dir / "fig2_ridge_vs_foul_play_scatter.html",
                    title="Foul Play ridge predictors versus measured shuffled-slot Foul Play win rate",
                    subtitle=sub2,
                    note=f"Root mean squared error (RMSE), Pearson correlation (r), and Spearman rank correlation across {n_legal_str} battle-legal teams (1 battle per opponent for completions, 4 per opponent for the 5 unmasked starts). Shared teams are colored by first-listed arm.",
                    height=480,
                )
            )
        pages.append(
            EC.write_chart(
                opt3,
                out_dir / "fig3_net_delta_by_family.html",
                title="Net win-rate change by masked family: measured Foul Play versus team-only ridge predictor"
                if has_fp
                else "Net win-rate change by masked family (Team-only ridge predictor)",
                subtitle="Mean net win-rate change in percentage points (pp) relative to unmasked starting teams across the 6 Mask Lab families (120 move tasks; 30 tasks each for the other five families).",
                note=f"Illegal completions contribute 0 percentage points (fallback to the unmasked starting team) on the exact same {n_legal_str} battle-legal teams across both panels.",
                height=height_3,
            )
        )
    return pages


def format_markdown_report(results):  # noqa: C901
    sc = results["scorers"]
    n_legal = results["counts"]["battle_legal"]
    ink_ref = sc.get("foul_play_det_top50", sc["predictor_team_only"])["arms"]["inkling_regmb"]
    lines = [
        "# Issue #474: Mask Lab 270-task Foul Play ridge predictor and shuffled-slot Foul Play battle baseline",
        "",
        f"- **Generated:** {results['generated_at']} (`git {results['git_commit']}`, script dirty: `{results.get('script_dirty')}`)",
        f"- **Database:** `{results['db_path']}` (ground truth: `policy_id = {FP_POLICY}`, shuffled-slot Foul Play deterministic argmax; shuffled-slot behaviour cloning: `policy_id = {BC_POLICY}`)",
        f"- **Teams:** {results['counts']['distinct_teams']} distinct canonical teams ({n_legal} Showdown-legal; 1 documented neutral-nature 0-Stat-Point edge case: task `{EXPECTED_ILLEGAL_TASK}`, canonical hash `{EXPECTED_ILLEGAL_HASH[:16]}…`)",
        "",
        "## 1. Arm-level net win-rate change vs. unmasked starting teams across all 270 Mask Lab tasks",
        "",
        f"All primary scorers evaluate the exact same {n_legal} Showdown-legal teams ({ink_ref['legal_scored']}/{ink_ref['tasks']} canonical-paste-legal and scored for Inkling 2 Mini out of {ink_ref['legal_showdown']}/{ink_ref['tasks']} source-legal). Illegal completions fall back to the unmasked starting team (0 percentage points). Measured Foul Play 95% confidence intervals resample both tasks and starting-team baseline battles (10,000 resamples). Warning: legal-only win rates average over different task subsets per arm (selection bias across families and mask depths) and are not directly comparable; use the paired jointly legal table below for matched-task comparisons.",
        "",
        f"| Arm | Source-legal (scored) | {SCORER_NAMES['foul_play_det_top50']} [95% CI] | Legal-only Foul Play win rate | {SCORER_NAMES['predictor_team_only']} | {SCORER_NAMES['predictor_team_bc']} | {SCORER_NAMES['bc_shuffled_top50']} | {SCORER_NAMES['bc_listed_legacy']} |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def fmt_net(k, arm):
        if k not in sc:
            return "—"
        d = sc[k]["arms"][arm]
        if d["net_delta_vs_orig_pp"] is None:
            return "—"
        ci = d.get("net_delta_vs_orig_ci95_pp")
        if ci and k == "foul_play_det_top50":
            return f"**{d['net_delta_vs_orig_pp']:+.2f} pp** [{ci[0]:+.2f}, {ci[1]:+.2f}]"
        return f"{d['net_delta_vs_orig_pp']:+.2f} pp"

    def fmt_wr(k, arm):
        if k not in sc or sc[k]["arms"][arm]["cond_win_rate"] is None:
            return "—"
        return f"{100.0 * sc[k]['arms'][arm]['cond_win_rate']:.2f}%"

    for arm in ARM_ORDER:
        ref_arm = sc["predictor_team_only"]["arms"][arm]
        fp_scored = sc["foul_play_det_top50"]["arms"][arm]["legal_scored"] if "foul_play_det_top50" in sc else ref_arm["legal_scored"]
        lines.append(
            f"| {ARM_NAMES[arm]} | {ref_arm['legal_showdown']}/270 ({fp_scored}) | "
            f"{fmt_net('foul_play_det_top50', arm)} | {fmt_wr('foul_play_det_top50', arm)} | "
            f"{fmt_net('predictor_team_only', arm)} | {fmt_net('predictor_team_bc', arm)} | "
            f"{fmt_net('bc_shuffled_top50', arm)} | {fmt_net('bc_listed_legacy', arm)} |"
        )

    if "foul_play_det_top50" in sc:
        lines += [
            "",
            f"Unmasked starting teams mean win rate: **{100.0 * sc['foul_play_det_top50']['unmasked_starts_mean']:.2f}%** (Measured Foul Play, 4 battles/opponent), "
            f"**{100.0 * sc['predictor_team_only']['unmasked_starts_mean']:.2f}%** (Team-only ridge predictor).",
            "",
            "### Uncertainty sensitivity (tasks + baseline vs. opponent panel vs. leave-one-starter-out)",
            "",
            "| Arm | Net Δ | 95% CI (tasks + baseline) | 95% CI (task-only) | 95% CI (joint opponent panel) | Leave-one-starter-out range |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm in ARM_ORDER:
            d = sc["foul_play_det_top50"]["arms"][arm]
            c_b = d["net_delta_vs_orig_ci95_pp"]
            c_t = d["net_delta_task_only_ci95_pp"]
            c_o = d["net_delta_opp_panel_ci95_pp"]
            loso = d["leave_one_starter_out_pp"]
            lines.append(
                f"| {ARM_NAMES[arm]} | {d['net_delta_vs_orig_pp']:+.2f} pp | "
                f"[{c_b[0]:+.2f}, {c_b[1]:+.2f}] | [{c_t[0]:+.2f}, {c_t[1]:+.2f}] | "
                f"[{c_o[0]:+.2f}, {c_o[1]:+.2f}] | [{loso['min']:+.2f}, {loso['max']:+.2f}] |"
            )

        lines += [
            "",
            "### Paired head-to-head under Measured Foul Play battles, shuffled slots (top-50 meta)",
            "",
            "| Comparison | Jointly legal n | Jointly legal diff [95% CI] | Full 270-task net diff [95% CI, w/ baseline noise] |",
            "| --- | ---: | ---: | ---: |",
        ]
        for key, label in (
            ("inkling_regmb_minus_diffusion_v3", "Inkling 2 Mini − Diffusion v3"),
            ("inkling_regmb_minus_ling_regmb", "Inkling 2 Mini − Ling 3.0 Flash VL"),
            ("ling_regmb_minus_diffusion_v3", "Ling 3.0 Flash VL − Diffusion v3"),
        ):
            h = sc["foul_play_det_top50"]["head_to_head"][key]
            jci, nci = h["jointly_legal_ci95_pp"], h["net_270_ci95_pp"]
            lines.append(
                f"| {label} | {h['jointly_legal_n']} | "
                f"{h['jointly_legal_diff_pp']:+.2f} pp [{jci[0]:+.2f}, {jci[1]:+.2f}] | "
                f"{h['net_270_diff_pp']:+.2f} pp [{nci[0]:+.2f}, {nci[1]:+.2f}] |"
            )

    if results.get("surrogate_vs_truth"):
        lines += [
            "",
            "## 2. Surrogate calibration and ranking against Measured Foul Play battles, shuffled slots",
            "",
            "Calibration and top-1 pick CIs use i.i.d. resampling over teams/tasks (conditioned on the 5 starters and 49 opponents). Pairwise concordance drops measured ties, credits prediction ties at 0.5 (strict counts only strict prediction wins over the same denominator of non-tied measured pairs).",
            "",
            "| Surrogate vs. target | n | Raw RMSE (pooled binom. ref.) | Bias | Pearson *r* [95% CI] | Spearman ρ | Zero share | Pairwise acc. (ties=0.5 / strict) | Top-1 pick gain vs. random |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for key, label in (
            ("predictor_team_only_vs_fp_top50", f"{SCORER_NAMES['predictor_team_only']} vs. all 49 meta"),
            ("predictor_team_only_vs_fp_train39", f"{SCORER_NAMES['predictor_team_only']} vs. 39 train opponents"),
            ("predictor_team_only_vs_fp_val10", f"{SCORER_NAMES['predictor_team_only']} vs. 10 unseen val opponents"),
            ("predictor_team_bc_vs_fp_top50", f"{SCORER_NAMES['predictor_team_bc']} vs. all 49 meta"),
            ("predictor_team_bc_vs_fp_train39", f"{SCORER_NAMES['predictor_team_bc']} vs. 39 train opponents"),
            ("predictor_team_bc_vs_fp_val10", f"{SCORER_NAMES['predictor_team_bc']} vs. 10 unseen val opponents"),
            ("bc_shuffled_vs_fp_top50", f"{SCORER_NAMES['bc_shuffled_top50']} vs. all 49 meta"),
        ):
            ev = results["surrogate_vs_truth"].get(key)
            if not ev or not ev.get("overall"):
                continue
            ov = ev["overall"]
            sel = ev["within_task_selection"]
            rci = ov["pearson_r_ci95"]
            zero_lbl = (
                f"{100.0 * ev['zero_clipped_share']:.1f}% (obs. 0%)"
                if key == "bc_shuffled_vs_fp_top50"
                else f"{100.0 * ev['zero_clipped_share']:.1f}% (clipped)"
            )
            lines.append(
                f"| {label} | {ov['n']} | {ov['rmse']:.4f} ({ov.get('binomial_upper_bound_rmse_floor', 0):.4f}) | "
                f"{ov['bias']:+.4f} | **{ov['pearson_r']:.3f}** [{rci[0]:.3f}, {rci[1]:.3f}] | {ov['spearman_rho']:.3f} | "
                f"{zero_lbl} | "
                f"{100.0 * sel['pairwise_concordance']:.1f}% / {100.0 * sel['pairwise_concordance_strict']:.1f}% (n={sel['pairwise_n']}, ties={sel['pairwise_pred_ties']}) | "
                f"{sel['gain_over_random_pp']:+.2f} pp |"
            )

        ev_only = results["surrogate_vs_truth"].get("predictor_team_only_vs_fp_top50") or {}
        ev_bc = results["surrogate_vs_truth"].get("predictor_team_bc_vs_fp_top50") or {}
        diag_parts = []
        d_only = ((ev_only.get("delta_vs_unmasked") or {}).get("overall") or {}).get("pearson_r")
        d_bc = ((ev_bc.get("delta_vs_unmasked") or {}).get("overall") or {}).get("pearson_r")
        if d_only is not None:
            bc_txt = f", team + BC ridge **r = {d_bc:.3f}**" if d_bc is not None else ""
            diag_parts.append(f"Delta vs. unmasked across legal task-arm completions: team-only ridge **r = {d_only:.3f}**{bc_txt}")
        ex_pk = (ev_only.get("excluding_pokemon") or {}).get("pearson_r")
        if ex_pk is not None:
            diag_parts.append(
                f"Excluding Whole Pokémon (n={ev_only['excluding_pokemon']['n']}): team-only ridge **r = {ex_pk:.3f}**"
            )
        ws_r = ev_only.get("within_starter_r") or {}
        if ws_r:
            vals_r = list(ws_r.values())
            diag_parts.append(f"Within-starter team-only ridge *r* across the {len(vals_r)} starters: **{min(vals_r):.3f}–{max(vals_r):.3f}**")
        if diag_parts:
            lines += ["", "- " + "\n- ".join(diag_parts)]

    ref_k = "foul_play_det_top50" if "foul_play_det_top50" in sc else "predictor_team_only"
    lines += [
        "",
        f"## 3. Masked-family net win-rate change breakdown ({SCORER_NAMES.get(ref_k, ref_k)})",
        "",
        "| Family (tasks) | Inkling 2 Mini | Ling 3.0 Flash VL | Diffusion v3 | Random legal fill |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for fam in FAMILIES:
        n_f = sc[ref_k]["arms"]["diffusion_v3"]["by_family"][fam]["n"]
        vals = [f"{sc[ref_k]['arms'][a]['by_family'][fam]['net_delta_vs_orig_pp']:+.2f} pp" for a in ARM_ORDER]
        lines.append(f"| {FAMILY_LABELS[fam]} ({n_f}) | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _verify_complete_coverage(ds, legal_hashes, scores, policy_id):
    if len(scores) != len(legal_hashes):
        raise RuntimeError(
            f"Incomplete policy_id={policy_id} coverage: {len(scores)}/{len(legal_hashes)} battle-legal teams have full 49-opponent coverage."
        )
    start_hashes = {s["canon_hash"] for s in ds["starts"]}
    for h in legal_hashes:
        req_per_cell = PER_CELL_START if h in start_hashes else PER_CELL_CAND
        top50 = scores[h]["top50"]
        cells = top50.get("cells") or {}
        if len(cells) != 49:
            raise RuntimeError(
                f"Incomplete policy_id={policy_id} opponent coverage for team {h[:12]}: {len(cells)}/49 cells."
            )
        underfilled = [(opp, int(rec[2])) for opp, rec in cells.items() if int(rec[2]) < req_per_cell]
        if underfilled:
            opp, got = underfilled[0]
            raise RuntimeError(
                f"Underfilled policy_id={policy_id} cell for team {h[:12]} vs opp {opp}: "
                f"{got} battles < expected {req_per_cell} ({len(underfilled)} underfilled cells)."
            )
        min_b = 49 * req_per_cell
        got_b = top50["battles"]
        if got_b < min_b:
            raise RuntimeError(f"Underfilled policy_id={policy_id} team {h[:12]}: {got_b} battles < expected {min_b}.")


def _verify_legal_unscored(scorers):
    """Fail if any primary scorer silently dropped legal completions beyond the single pinned canonicalization edge case."""
    for sk in ("predictor_team_only", "predictor_team_bc", "bc_shuffled_top50", "foul_play_det_top50", "bc_listed_legacy"):
        if sk not in scorers:
            continue
        for arm in ARM_ORDER:
            max_allowed = 1 if arm == "inkling_regmb" else 0
            got = int(scorers[sk]["arms"][arm].get("legal_unscored", 0))
            if got > max_allowed:
                raise RuntimeError(
                    f"Scorer {sk} left {got} legal completions unscored for arm {arm} (max allowed: {max_allowed})."
                )


def build_report(  # noqa: C901
    con,
    ds,
    *,
    pilot_dir=FPM.PILOT_DIR,
    out_dir=DEFAULT_OUT,
    artifacts_dir=DEFAULT_ARTIFACTS,
    preflight=None,
    require_complete=True,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _pilot, m_only, m_bc, _pilot_hashes = fit_pilot_predictors(
        con, pilot_dir=pilot_dir, candidate_hashes=ds["teams_by_hash"].keys()
    )
    weights, train39, val10 = opponent_sets(con, pilot_dir=pilot_dir)

    verdicts = validate_candidates(ds["teams_by_hash"])
    legal_hashes = sorted(h for h, (ok, _) in verdicts.items() if ok)
    ph = ",".join("?" * len(legal_hashes))
    hash_to_tid = {
        h: int(tid)
        for h, tid in con.execute(f"SELECT canon_hash, team_id FROM team WHERE canon_hash IN ({ph})", legal_hashes)
    }

    # Score the exact 776 battle-legal teams for primary cross-scorer parity; keep all-777 as diagnostic.
    ridge_only_legal = score_team_only_ridge(m_only, ds["teams_by_hash"], hashes=legal_hashes)
    ridge_only_all777 = score_team_only_ridge(m_only, ds["teams_by_hash"])
    bc_scores = read_policy_scores(con, BC_POLICY, hash_to_tid, weights, train39, val10) if hash_to_tid else {}
    fp_scores = read_policy_scores(con, FP_POLICY, hash_to_tid, weights, train39, val10) if hash_to_tid else {}

    if require_complete:
        _verify_complete_coverage(ds, legal_hashes, bc_scores, BC_POLICY)
        _verify_complete_coverage(ds, legal_hashes, fp_scores, FP_POLICY)

    ridge_bc = score_team_bc_ridge(
        m_bc,
        ds["teams_by_hash"],
        {h: bc_scores[h]["train39"] for h in bc_scores},
        hashes=legal_hashes,
    )

    legacy_lookup = {}
    for s in ds["starts"]:
        if s["legacy_bc_win"] is not None:
            legacy_lookup[s["canon_hash"]] = float(s["legacy_bc_win"])
    for t in ds["tasks"]:
        for arm in ARM_ORDER:
            ae = t["arms"][arm]
            if ae["ok"] and ae["canon_hash"] and ae["legacy_bc_win"] is not None:
                legacy_lookup.setdefault(ae["canon_hash"], float(ae["legacy_bc_win"]))

    all_opps = sorted(weights)
    scorers = {
        "predictor_team_only": summarize_scorer(
            ds, {h: v["pred"] for h, v in ridge_only_legal.items()}, "predictor_team_only"
        ),
        "bc_listed_legacy": summarize_scorer(ds, legacy_lookup, "bc_listed_legacy"),
    }
    if len(bc_scores) == len(legal_hashes):
        scorers["bc_shuffled_top50"] = summarize_scorer(
            ds,
            {h: v["top50"]["wr"] for h, v in bc_scores.items()},
            "bc_shuffled_top50",
            policy_scores=bc_scores,
            split_key="top50",
            opp_ids=all_opps,
            opp_weights=weights,
        )
        scorers["bc_shuffled_train39"] = summarize_scorer(
            ds,
            {h: v["train39"]["wr"] for h, v in bc_scores.items()},
            "bc_shuffled_train39",
            policy_scores=bc_scores,
            split_key="train39",
            opp_ids=train39,
            opp_weights={o: 1.0 for o in train39},
        )
    if len(ridge_bc) == len(legal_hashes):
        scorers["predictor_team_bc"] = summarize_scorer(
            ds, {h: v["pred"] for h, v in ridge_bc.items()}, "predictor_team_bc"
        )
    if len(fp_scores) == len(legal_hashes):
        scorers["foul_play_det_top50"] = summarize_scorer(
            ds,
            {h: v["top50"]["wr"] for h, v in fp_scores.items()},
            "foul_play_det_top50",
            policy_scores=fp_scores,
            split_key="top50",
            opp_ids=all_opps,
            opp_weights=weights,
        )
        scorers["foul_play_det_train39"] = summarize_scorer(
            ds,
            {h: v["train39"]["wr"] for h, v in fp_scores.items()},
            "foul_play_det_train39",
            policy_scores=fp_scores,
            split_key="train39",
            opp_ids=train39,
            opp_weights={o: 1.0 for o in train39},
        )
        scorers["foul_play_det_val10"] = summarize_scorer(
            ds,
            {h: v["val10"]["wr"] for h, v in fp_scores.items()},
            "foul_play_det_val10",
            policy_scores=fp_scores,
            split_key="val10",
            opp_ids=val10,
            opp_weights={o: 1.0 for o in val10},
        )

    if require_complete:
        _verify_legal_unscored(scorers)

    surrogate_vs_truth = {}
    paired_surrogates = {}
    if len(fp_scores) == len(legal_hashes):
        only_map = {h: v["pred"] for h, v in ridge_only_legal.items()}
        only_raw = {h: v["raw_pred"] for h, v in ridge_only_legal.items()}
        for sp in ("top50", "train39", "val10"):
            surrogate_vs_truth[f"predictor_team_only_vs_fp_{sp}"] = evaluate_surrogate_vs_truth(
                ds, only_map, fp_scores, sp, raw_pred_lookup=only_raw
            )
        if len(ridge_bc) == len(legal_hashes):
            bc_map = {h: v["pred"] for h, v in ridge_bc.items()}
            bc_raw = {h: v["raw_pred"] for h, v in ridge_bc.items()}
            for sp in ("top50", "train39", "val10"):
                surrogate_vs_truth[f"predictor_team_bc_vs_fp_{sp}"] = evaluate_surrogate_vs_truth(
                    ds, bc_map, fp_scores, sp, raw_pred_lookup=bc_raw
                )
        if len(bc_scores) == len(legal_hashes):
            raw_bc_map = {h: v["top50"]["wr"] for h, v in bc_scores.items()}
            surrogate_vs_truth["bc_shuffled_vs_fp_top50"] = evaluate_surrogate_vs_truth(ds, raw_bc_map, fp_scores, "top50")
            if len(ridge_bc) == len(legal_hashes):
                hs = sorted(legal_hashes)
                paired_surrogates["predictor_team_bc_minus_bc_shuffled_top50"] = paired_surrogate_comparison(
                    [ridge_bc[h]["pred"] for h in hs],
                    [bc_scores[h]["top50"]["wr"] for h in hs],
                    [fp_scores[h]["top50"]["wr"] for h in hs],
                )
                paired_surrogates["predictor_team_bc_minus_predictor_team_only_top50"] = paired_surrogate_comparison(
                    [ridge_bc[h]["pred"] for h in hs],
                    [ridge_only_legal[h]["pred"] for h in hs],
                    [fp_scores[h]["top50"]["wr"] for h in hs],
                )

    team_table = []
    for h in sorted(ds["teams_by_hash"]):
        info = ds["teams_by_hash"][h]
        primary_arm = info["first_origin"].split(":")[-1]
        r_all = ridge_only_all777[h]
        team_table.append({
            "canon_hash": h,
            "team_id": hash_to_tid.get(h),
            "primary_arm": primary_arm,
            "first_label": info["labels"][0],
            "display_label": info["display_labels"][0],
            "showdown_legal": bool(verdicts[h][0]),
            "pred_team_only": round(r_all["pred"], 5),
            "pred_team_only_raw": round(r_all["raw_pred"], 5),
            "pred_team_only_std": round(r_all["pred_std"], 5),
            "pred_team_bc": round(ridge_bc[h]["pred"], 5) if h in ridge_bc else None,
            "pred_team_bc_raw": round(ridge_bc[h]["raw_pred"], 5) if h in ridge_bc else None,
            "bc_top50": round(bc_scores[h]["top50"]["wr"], 5) if h in bc_scores else None,
            "bc_train39": round(bc_scores[h]["train39"]["wr"], 5) if h in bc_scores else None,
            "fp_top50": round(fp_scores[h]["top50"]["wr"], 5) if h in fp_scores else None,
            "fp_train39": round(fp_scores[h]["train39"]["wr"], 5) if h in fp_scores else None,
            "fp_val10": round(fp_scores[h]["val10"]["wr"], 5) if h in fp_scores else None,
            "fp_battles": fp_scores[h]["top50"]["battles"] if h in fp_scores else 0,
            "legacy_bc": legacy_lookup.get(h),
        })

    pf_path = out_dir / "preflight.json"
    if preflight is None and pf_path.exists():
        preflight = json.loads(pf_path.read_text())

    prov = git_provenance()
    results = {
        "issue": 474,
        "parent_map": 473,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **prov,
        "db_path": str(con.execute("PRAGMA database_list").fetchone()[2]),
        "inputs": ds["inputs"],
        "counts": {
            "tasks": len(ds["tasks"]),
            "starts": len(ds["starts"]),
            "distinct_teams": len(ds["teams_by_hash"]),
            "battle_legal": len(legal_hashes),
            "bc_scored": len(bc_scores),
            "fp_scored": len(fp_scores),
        },
        "ridge_models": {
            "predictor_team_only": {
                "lam_single": m_only.predictor.lam_s,
                "lam_pair": m_only.predictor.lam_p,
                "n_features": m_only.predictor.fmap.dim + len(m_only.predictor.w_unpen),
                "sigma_resid": round(m_only.sigma_resid, 5),
            },
            "predictor_team_bc": {
                "lam_single": m_bc.predictor.lam_s,
                "lam_pair": m_bc.predictor.lam_p,
                "bc_slope": round(float(m_bc.predictor.w_unpen[1]), 5),
                "n_features": m_bc.predictor.fmap.dim + len(m_bc.predictor.w_unpen),
                "sigma_resid": round(m_bc.sigma_resid, 5),
            },
        },
        "preflight": preflight,
        "scorers": scorers,
        "diagnostics": {
            "predictor_team_only_all_777": summarize_scorer(
                ds, {h: v["pred"] for h, v in ridge_only_all777.items()}, "predictor_team_only"
            ),
            "paired_surrogates": paired_surrogates,
        },
        "surrogate_vs_truth": surrogate_vs_truth,
        "team_table": team_table,
    }

    _atomic_write_text(out_dir / "results.json", json.dumps(results, indent=1) + "\n")
    md = format_markdown_report(results)
    _atomic_write_text(out_dir / "report.md", md)
    fig_dirs = [out_dir / "figures"]
    if artifacts_dir is not None:
        fig_dirs.append(Path(artifacts_dir))
    pages = write_figures(results, fig_dirs)
    return results, md, pages


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default=str(MDB.DEFAULT_DB))
    ap.add_argument("--data-json", default=str(DEFAULT_DATA_JSON))
    ap.add_argument("--inkling-jsonl", default=None)
    ap.add_argument("--pilot-dir", default=str(FPM.PILOT_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--artifacts", default=str(DEFAULT_ARTIFACTS))
    ap.add_argument("--skip-preflight-check", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pf_p = sub.add_parser("preflight")
    pf_p.add_argument("--no-smoke", action="store_true")
    sub.add_parser("score-ridge")
    bc_p = sub.add_parser("battle-bc")
    bc_p.add_argument("--chunk", type=int, default=64)
    fp_p = sub.add_parser("battle-fp")
    fp_p.add_argument("--workers", type=int, default=8)
    fp_p.add_argument("--chunk", type=int, default=32)
    sub.add_parser("report")
    a = ap.parse_args(argv)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_mask_lab_dataset(a.data_json, a.inkling_jsonl)
    con = MDB.connect(a.db)
    try:
        if a.cmd == "preflight":
            pf = run_preflight(con, ds, pilot_dir=a.pilot_dir, out_dir=out_dir, run_smoke=not a.no_smoke)
            _atomic_write_text(out_dir / "preflight.json", json.dumps(pf, indent=1) + "\n")
            print(json.dumps(pf, indent=1))
            if not pf["all_passed"]:
                raise SystemExit(1)
        elif a.cmd == "score-ridge":
            # Write partial ridge-only output to a dedicated subdirectory so it never overwrites final results/figures.
            ridge_out = out_dir / "ridge_only"
            _results, md, pages = build_report(
                con,
                ds,
                pilot_dir=a.pilot_dir,
                out_dir=ridge_out,
                artifacts_dir=None,
                require_complete=False,
            )
            print(md)
            print("Figures:", [str(p) for p in pages])
        elif a.cmd == "battle-bc":
            if not a.skip_preflight_check:
                require_valid_preflight(con, ds, a.pilot_dir, out_dir)
            res = battle_bc_all(con, ds, chunk=a.chunk)
            print(json.dumps(res, indent=1))
        elif a.cmd == "battle-fp":
            if not a.skip_preflight_check:
                require_valid_preflight(con, ds, a.pilot_dir, out_dir)
            res = battle_fp_all(con, ds, out_dir=out_dir, workers=a.workers, chunk=a.chunk)
            print(json.dumps(res, indent=1))
        elif a.cmd == "report":
            pf = None if a.skip_preflight_check else require_valid_preflight(con, ds, a.pilot_dir, out_dir)
            _results, md, pages = build_report(
                con,
                ds,
                pilot_dir=a.pilot_dir,
                out_dir=out_dir,
                artifacts_dir=a.artifacts,
                preflight=pf,
                require_complete=True,
            )
            print(md)
            print("Figures:", [str(p) for p in pages])
    finally:
        con.close()


if __name__ == "__main__":
    main()
