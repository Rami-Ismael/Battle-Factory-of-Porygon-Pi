"""Score the 270-task Mask Lab candidates with Foul Play ridge predictors and shuffled-slot Foul Play battles (issue #474).

Evaluates the already-generated 270-task Mask Lab candidates (Inkling 2 Mini regmb@16384, Ling 3.0 Flash VL
regmb@16384, Diffusion v3, Random legal fill, and the 5 unmasked HPS starting teams) under:
  1. Team only, no behaviour-cloning win rate (`predictor_team_only`, issue #419 ridge predictor)
  2. Team and behaviour-cloning win rate (`predictor_team_bc`, issue #419 ridge predictor + policy_id = 8 BC)
  3. Shuffled-slot behaviour cloning (`policy_id = 8`, bc_100.zip)
  4. Shuffled-slot Foul Play deterministic argmax (`policy_id = 10`, rust_foulplay_det, 30,000 iterations, 1 sample)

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
    "inkling_regmb": "Inkling 2 Mini, Reg M-B prompt",
    "ling_regmb": "Ling 3.0 Flash VL, Reg M-B prompt",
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

DEFAULT_DATA_JSON = ROOT / "notes/Blog/visuals/mask-lab-ling/data.json"
DEFAULT_INKLING_JSONL = ROOT / "notes/team_completion_pipeline/runs/inkling-2-mini/eval-masklab-darkbloom.jsonl"
FALLBACK_INKLING_JSONL = Path.home() / "vgc-data/mask_lab_runs/inkling-2-mini/eval-masklab-darkbloom.jsonl"
DEFAULT_MASK_DB = Path.home() / "vgc-data/mask_lab_matrix.sqlite"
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


def git_head():
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        return "unknown"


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
    for idx, val in zip(sls, fill):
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


def load_mask_lab_dataset(data_json=DEFAULT_DATA_JSON, inkling_jsonl=None):
    """Load the 5 unmasked starts, 270 tasks, and all 4 arm outputs with canonical pastes and hashes."""
    data_path = Path(data_json)
    ink_path = resolve_inkling_jsonl(inkling_jsonl)
    panels_path = ink_path.with_name(ink_path.stem + ".panels.json")

    ref = json.loads(data_path.read_text())
    ink_raw = [json.loads(line) for line in ink_path.read_text().splitlines() if line.strip()]
    ink_by_task = {r["task_id"]: r for r in ink_raw if r.get("status") != "transport"}
    ink_panels = json.loads(panels_path.read_text()) if panels_path.exists() else {}

    teams_by_hash = {}

    def register_team(raw_team, first_origin, label):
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
            }
        teams_by_hash[chash]["labels"].append(label)
        return chash

    starts = []
    for idx, st in enumerate(ref["starts"]):
        chash = register_team(st["team"], "mask_lab_474:unmasked", f"unmasked:{st['id']}")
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

        # Inkling 2 Mini regmb@16384
        ir = ink_by_task[tid]
        if ir.get("status") == "legal" and ir.get("team"):
            chash = register_team(ir["team"], "mask_lab_474:inkling_regmb", f"inkling_regmb:{tid}")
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
                chash = register_team(filled, f"mask_lab_474:{code_id}", f"{code_id}:{tid}")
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


# ---------------------------------------------------------------- ridge predictors
def fit_pilot_predictors(con, pilot_dir=FPM.PILOT_DIR):
    """Fit both issue #419 ridge predictors on all 500 issue #447 pilot teams."""
    pilot = FPM.load_pilot_dataset(con, Path(pilot_dir))
    ids = pilot["team_ids"]
    teams = [pilot["teams"][t] for t in ids]
    y = np.array([pilot["fp_train"][t] for t in ids], dtype=np.float64)
    bc = np.array([pilot["bc_train"][t] for t in ids], dtype=np.float64)
    fp_noise_var = pilot["battle_noise_floor"]["fp_noise_var"]

    m_only = FPM.fit_ridge_with_uncertainty(teams, y, use_bc=False, target_noise_var=fp_noise_var)
    m_bc = FPM.fit_ridge_with_uncertainty(teams, y, bc, use_bc=True, target_noise_var=fp_noise_var)
    return pilot, m_only, m_bc


def score_team_only_ridge(model_only, teams_by_hash):
    hashes = sorted(teams_by_hash)
    parsed = [FPM._parse_paste(teams_by_hash[h]["canon_paste"]) for h in hashes]
    pred, pred_std, ep_std = model_only.predict_with_std(parsed)
    return {
        h: {"pred": float(p), "pred_std": float(sd), "epistemic_std": float(ep)}
        for h, p, sd, ep in zip(hashes, pred, pred_std, ep_std)
    }


def score_team_bc_ridge(model_bc, teams_by_hash, bc_stats_by_hash):
    """Score teams that have a shuffled-slot policy_id = 8 BC win rate over the 39 training opponents."""
    hashes = [h for h in sorted(teams_by_hash) if h in bc_stats_by_hash]
    if not hashes:
        return {}
    parsed = [FPM._parse_paste(teams_by_hash[h]["canon_paste"]) for h in hashes]
    bc_wr = np.array([bc_stats_by_hash[h]["wr"] for h in hashes], dtype=np.float64)
    bc_bats = np.array([bc_stats_by_hash[h]["battles"] for h in hashes], dtype=np.int64)
    bc_opps = np.array([bc_stats_by_hash[h]["opponents"] for h in hashes], dtype=np.int64)
    pred, pred_std, ep_std = model_bc.predict_with_std(parsed, bc_wr, bc_battles=bc_bats, bc_opponents=bc_opps)
    return {
        h: {"pred": float(p), "pred_std": float(sd), "epistemic_std": float(ep), "bc_wr": float(b)}
        for h, p, sd, ep, b in zip(hashes, pred, pred_std, ep_std, bc_wr)
    }


# ---------------------------------------------------------------- preflight probes
def _check_round_trip(teams_by_hash, n=20):
    hashes = sorted(teams_by_hash)[:n]
    mismatches = 0
    for h in hashes:
        parsed = FPM._parse_paste(teams_by_hash[h]["canon_paste"])
        rebuilt = MDB.canonical_paste(team_to_paste([
            {
                "species": s["species"],
                "item": s["item"],
                "ability": s["ability"],
                "nature": s["nature"],
                "statPoints": s["evs"],
                "moves": s["moves"],
            }
            for s in parsed
        ]))
        if rebuilt != teams_by_hash[h]["canon_paste"]:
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


def _check_controls(con, pilot, out_dir, run_smoke=True):
    folds = FPM.make_folds(pilot["team_ids"], k=FPM.K_FOLDS, seed=FPM.SEED)
    oof_only, oof_bc = [], []
    y_all = []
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

    # Policy ID check (read-only lookup of current provenance)
    prov = RMR.provenance()
    row_pol, sim = RMR.policy_strings("rust_foulplay_det", 30000, 1, prov)
    hit = con.execute(
        "SELECT policy_id FROM policy WHERE row_policy=? AND col_policy=? AND simulator=?",
        (row_pol, row_pol, sim),
    ).fetchone()
    pid = int(hit[0]) if hit else None

    # Meta x meta mean win rate under policy_id = 10
    meta = MDB.set_members(con, "top50")
    ph = ",".join("?" * len(meta))
    w_row = con.execute(
        f"SELECT SUM(lo_wins + hi_wins), SUM(ties), SUM(battles) FROM cell "
        f"WHERE policy_id=? AND lo IN ({ph}) AND hi IN ({ph})",
        [FP_POLICY, *meta, *meta],
    ).fetchone()
    meta_battles = int(w_row[2] or 0)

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
            smoke_res = {
                "passed": ran == 2 and runner.last["errors"] == 0 and runner.last["fallbacks"] == 0,
                "battles": ran,
                "errors": runner.last["errors"],
                "fallbacks": runner.last["fallbacks"],
                "rejected": runner.last["rejected"],
            }
        finally:
            scon.close()

    passed = (
        abs(rmse_only - 0.0913) < 0.0005
        and abs(rmse_bc - 0.0818) < 0.0005
        and pid == FP_POLICY
        and meta_battles >= 9000
        and (smoke_res.get("passed", True))
    )
    return {
        "passed": passed,
        "pilot_oof_rmse_team_only": round(rmse_only, 5),
        "pilot_oof_rmse_team_bc": round(rmse_bc, 5),
        "matched_rust_policy_id": pid,
        "stored_meta_x_meta_battles": meta_battles,
        "smoke": smoke_res,
    }


def run_preflight(con, ds, *, pilot_dir=FPM.PILOT_DIR, mask_db=DEFAULT_MASK_DB, out_dir=DEFAULT_OUT, run_smoke=True):
    teams = ds["teams_by_hash"]
    verdicts = validate_candidates(teams)
    illegal = {h: err for h, (ok, err) in verdicts.items() if not ok}

    # Check hash parity against mask_lab_matrix.sqlite if present
    missing_mask_db = None
    if Path(mask_db).exists():
        mcon = sqlite3.connect(f"file:{mask_db}?mode=ro", uri=True)
        mhashes = {r[0] for r in mcon.execute("SELECT canon_hash FROM team")}
        mcon.close()
        missing_mask_db = sum(1 for h in teams if h not in mhashes)

    # Separation: held-out ranks 51-100 and pilot training teams
    held_hits = [h for h, info in teams.items() if HO.is_heldout_text(info["canon_paste"])]
    pilot, m_only, _m_bc = fit_pilot_predictors(con, pilot_dir=pilot_dir)
    pilot_hashes = {
        r[0]
        for r in con.execute(
            f"SELECT canon_hash FROM team WHERE team_id IN ({','.join('?' * len(pilot['team_ids']))})",
            pilot["team_ids"],
        )
    }
    pilot_overlap = sorted(set(teams) & pilot_hashes)

    # Repeatability of team-only ridge fit
    _, m_only_2, _ = fit_pilot_predictors(con, pilot_dir=pilot_dir)
    s1 = score_team_only_ridge(m_only, teams)
    s2 = score_team_only_ridge(m_only_2, teams)
    repeat_diff = max(abs(s1[h]["pred"] - s2[h]["pred"]) for h in teams)

    probes = {
        "inputs_and_coverage": {
            "passed": len(teams) == 777 and len(illegal) == 1 and (missing_mask_db in (None, 0)),
            "distinct_teams": len(teams),
            "showdown_legal": len(teams) - len(illegal),
            "showdown_illegal": illegal,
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
        "controls": _check_controls(con, pilot, out_dir, run_smoke=run_smoke),
        "skipped": {
            "training_smoke": "Fixed already-generated candidates; no generative model trained.",
            "condition": "No generative conditioning ask varied in this evaluation.",
            "copies": "Candidates are fixed masked completions of the 5 HPS starters; no new sampling.",
        },
    }
    all_passed = all(probes[k]["passed"] for k in ("inputs_and_coverage", "round_trip", "separation", "invariance", "repeat", "controls"))
    return {"all_passed": all_passed, "probes": probes, "verdicts": {h: ok for h, (ok, _) in verdicts.items()}}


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


def opponent_sets(con, pilot_dir=FPM.PILOT_DIR):
    """Return (top50_weights_dict, train39_ids, val10_ids) from matchup_regmb.sqlite and pilot_teams.json."""
    weights = {
        int(tid): float(w)
        for tid, w in con.execute("SELECT team_id, weight FROM team_set WHERE set_name='top50' ORDER BY team_id")
    }
    pilot = json.loads((Path(pilot_dir) / "pilot_teams.json").read_text())
    train39 = [int(t) for t in pilot["training_opponents"]]
    val10 = [int(t) for t in pilot["validation_opponents"]]
    if set(train39) | set(val10) != set(weights):
        raise ValueError("train39 + val10 does not equal top50 set_members")
    return weights, train39, val10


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
    )
    pid = runner.register(con)
    if not allow_other_policy and pid != FP_POLICY:
        raise RuntimeError(f"Expected policy_id={FP_POLICY}, got {pid}")

    t0 = time.perf_counter()
    n0 = MDB.ensure(
        con, pid, start_ids, meta, PER_CELL_START, seed=SEED, runner=runner, note="issue 474 mask lab starts fp"
    )
    log(
        f"FP policy_id={pid} starts ({len(start_ids)} x {len(meta)} x {PER_CELL_START}): "
        f"{n0} new battles in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    total = n0
    t_all = time.perf_counter()
    for i in range(0, len(cand_ids), chunk):
        part = cand_ids[i : i + chunk]
        tc = time.perf_counter()
        n = MDB.ensure(
            con, pid, part, meta, PER_CELL_CAND, seed=SEED, runner=runner, note="issue 474 mask lab completions fp"
        )
        total += n
        done = i + len(part)
        elapsed = time.perf_counter() - t_all
        rate = total / max(elapsed, 1e-6)
        rem_teams = len(cand_ids) - done
        eta_min = (rem_teams * len(meta) / max(rate, 0.1)) / 60.0 if total > 0 else 0.0
        log(
            f"FP chunk {done}/{len(cand_ids)}: {n} new battles in {time.perf_counter() - tc:.1f}s "
            f"(cum {total} battles, {rate:.2f}/s, ETA ~{eta_min:.1f}m)",
            flush=True,
        )
    return {"policy_id": pid, "new_battles": total, "teams": len(hash_to_tid)}


# ---------------------------------------------------------------- reading cells & computing scores
def read_policy_scores(con, policy_id, hash_to_tid, weights, train39, val10):
    """Read directed cells for policy_id and compute top50 (weighted), train39, and val10 win rates + battle counts."""
    tids = sorted(set(hash_to_tid.values()))
    if not tids:
        return {}
    all_opps = sorted(weights)
    ph_t = ",".join("?" * len(tids))
    ph_o = ",".join("?" * len(all_opps))
    # Query only cells touching (tids, all_opps)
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
        if cov != len(opp_list) or den <= 0:
            return None
        return {
            "wr": float(num / den),
            "pooled_wr": float(tot_w / tot_b),
            "opponents": cov,
            "battles": tot_b,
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


# ---------------------------------------------------------------- statistics & bootstrap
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


def calibration_metrics(pred, true, *, noise_var=None, seed=SEED, n_boot=2000):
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
    # Vectorized Pearson bootstrap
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
    if noise_var is not None:
        nv = float(noise_var)
        out["battle_noise_rmse_floor"] = round(math.sqrt(max(nv, 0.0)), 5)
        true_mse = max(0.0, mse - nv)
        true_var = max(1e-12, var_y - nv)
        out["noise_corrected_rmse"] = round(math.sqrt(true_mse), 5)
        out["noise_corrected_r2"] = round(float(1.0 - true_mse / true_var), 4) if var_y > nv else None
        if r is not None and var_y > nv:
            out["noise_corrected_r"] = round(min(1.0, float(r * math.sqrt(var_y / true_var))), 4)
    return out


# ---------------------------------------------------------------- full analysis
def summarize_scorer(ds, score_lookup, scorer_key):  # noqa: C901
    """Compute arm-level metrics, family breakdown, and paired head-to-head for one scalar scorer lookup."""
    starts_val = {s["canon_hash"]: score_lookup.get(s["canon_hash"]) for s in ds["starts"]}
    start_scores = [v for v in starts_val.values() if v is not None]
    arms_out = {}

    for arm in ARM_ORDER:
        cond_w, cond_orig, cond_rand, net_d = [], [], [], []
        by_fam = {f: {"cond_w": [], "cond_orig": [], "net_d": [], "legal": 0, "n": 0} for f in FAMILIES}
        legal_showdown = 0
        for t in ds["tasks"]:
            fam = t["family"]
            by_fam[fam]["n"] += 1
            orig_s = starts_val.get(t["start_hash"])
            rand_h = t["arms"]["random_fill"]["canon_hash"]
            rand_s = score_lookup.get(rand_h) if rand_h else None
            ae = t["arms"][arm]
            if ae["ok"]:
                legal_showdown += 1
            val = score_lookup.get(ae["canon_hash"]) if (ae["ok"] and ae["canon_hash"]) else None
            if val is not None and orig_s is not None:
                cond_w.append(val)
                cond_orig.append(val - orig_s)
                if rand_s is not None:
                    cond_rand.append(val - rand_s)
                net_d.append(val - orig_s)
                by_fam[fam]["legal"] += 1
                by_fam[fam]["cond_w"].append(val)
                by_fam[fam]["cond_orig"].append(val - orig_s)
                by_fam[fam]["net_d"].append(val - orig_s)
            elif orig_s is not None:
                net_d.append(0.0)
                by_fam[fam]["net_d"].append(0.0)

        fam_summary = {}
        for f in FAMILIES:
            fd = by_fam[f]
            fam_summary[f] = {
                "n": fd["n"],
                "legal_scored": fd["legal"],
                "cond_win_rate": round(float(np.mean(fd["cond_w"])), 5) if fd["cond_w"] else None,
                "cond_delta_vs_orig_pp": round(100.0 * float(np.mean(fd["cond_orig"])), 3) if fd["cond_orig"] else None,
                "net_delta_vs_orig_pp": round(100.0 * float(np.mean(fd["net_d"])), 3) if fd["net_d"] else None,
                "net_delta_ci95_pp": [round(100.0 * x, 3) for x in bootstrap_mean_ci(fd["net_d"], seed=SEED + 11)]
                if fd["net_d"]
                else None,
            }

        arms_out[arm] = {
            "reader_name": ARM_NAMES[arm],
            "tasks": len(ds["tasks"]),
            "legal_showdown": legal_showdown,
            "legal_scored": len(cond_w),
            "legal_rate": round(legal_showdown / len(ds["tasks"]), 4),
            "legal_ci95": wilson_ci(legal_showdown, len(ds["tasks"])),
            "cond_win_rate": round(float(np.mean(cond_w)), 5) if cond_w else None,
            "cond_win_ci95": bootstrap_mean_ci(cond_w, seed=SEED + 1),
            "cond_delta_vs_orig_pp": round(100.0 * float(np.mean(cond_orig)), 3) if cond_orig else None,
            "cond_delta_vs_orig_ci95_pp": [round(100.0 * x, 3) for x in bootstrap_mean_ci(cond_orig, seed=SEED + 2)]
            if cond_orig
            else None,
            "cond_delta_vs_rand_pp": round(100.0 * float(np.mean(cond_rand)), 3) if cond_rand else None,
            "net_delta_vs_orig_pp": round(100.0 * float(np.mean(net_d)), 3) if net_d else None,
            "net_delta_vs_orig_ci95_pp": [round(100.0 * x, 3) for x in bootstrap_mean_ci(net_d, seed=SEED + 3)]
            if net_d
            else None,
            "by_family": fam_summary,
        }

    # Paired head-to-head on jointly legal tasks AND full 270-task net deltas
    h2h = {}
    for a, b in (("inkling_regmb", "diffusion_v3"), ("inkling_regmb", "ling_regmb"), ("ling_regmb", "diffusion_v3")):
        joint_diffs, net_diffs = [], []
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
        h2h[f"{a}_minus_{b}"] = {
            "jointly_legal_n": len(joint_diffs),
            "jointly_legal_diff_pp": round(100.0 * float(np.mean(joint_diffs)), 3) if joint_diffs else None,
            "jointly_legal_ci95_pp": [round(100.0 * x, 3) for x in bootstrap_mean_ci(joint_diffs, seed=SEED + 7)]
            if joint_diffs
            else None,
            "net_270_diff_pp": round(100.0 * float(np.mean(net_diffs)), 3) if net_diffs else None,
            "net_270_ci95_pp": [round(100.0 * x, 3) for x in bootstrap_mean_ci(net_diffs, seed=SEED + 8)]
            if net_diffs
            else None,
        }

    return {
        "scorer": scorer_key,
        "unmasked_starts_mean": round(float(np.mean(start_scores)), 5) if start_scores else None,
        "unmasked_starts": {s["id"]: starts_val.get(s["canon_hash"]) for s in ds["starts"]},
        "arms": arms_out,
        "head_to_head": h2h,
    }


def evaluate_surrogate_vs_truth(ds, pred_lookup, fp_scores, split_key="top50"):  # noqa: C901
    """Evaluate one predictor against ground-truth Foul Play (policy_id = 10) across teams, deltas, and within-task picks."""
    hashes = [h for h in sorted(fp_scores) if h in pred_lookup]
    if len(hashes) < 2:
        return None
    p = [pred_lookup[h] for h in hashes]
    y = [fp_scores[h][split_key]["wr"] for h in hashes]
    # Single-battle binomial noise variance estimate per team: p*(1-p)/battles
    noise_vars = [
        (fp_scores[h][split_key]["wr"] * (1.0 - fp_scores[h][split_key]["wr"])) / max(fp_scores[h][split_key]["battles"], 1)
        for h in hashes
    ]
    overall = calibration_metrics(p, y, noise_var=float(np.mean(noise_vars)))

    # By arm (distinct teams belonging to each arm)
    by_arm = {}
    for arm in ARM_ORDER:
        ah = sorted({t["arms"][arm]["canon_hash"] for t in ds["tasks"] if t["arms"][arm]["ok"] and t["arms"][arm]["canon_hash"] in fp_scores and t["arms"][arm]["canon_hash"] in pred_lookup})
        if len(ah) >= 2:
            pa = [pred_lookup[h] for h in ah]
            ya = [fp_scores[h][split_key]["wr"] for h in ah]
            nva = [
                (fp_scores[h][split_key]["wr"] * (1.0 - fp_scores[h][split_key]["wr"])) / max(fp_scores[h][split_key]["battles"], 1)
                for h in ah
            ]
            by_arm[arm] = calibration_metrics(pa, ya, noise_var=float(np.mean(nva)))

    # Delta vs unmasked across all legal task-arm instances, overall and by family
    dp_all, dy_all = [], []
    by_fam_delta = {}
    for fam in FAMILIES:
        dp_f, dy_f = [], []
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
        if len(dp_f) >= 2:
            by_fam_delta[fam] = calibration_metrics(dp_f, dy_f)
    delta_overall = calibration_metrics(dp_all, dy_all) if len(dp_all) >= 2 else None

    # Within-task selection across legal candidates from the 4 arms
    sel_pred_fp, sel_oracle_fp, sel_rand_fp = [], [], []
    pairwise_correct = 0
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
        sel_pred_fp.append(max(cands, key=lambda x: x[0])[1])
        sel_oracle_fp.append(max(cands, key=lambda x: x[1])[1])
        sel_rand_fp.append(float(np.mean([x[1] for x in cands])))
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                if abs(cands[i][1] - cands[j][1]) > 1e-12:
                    pairwise_total += 1
                    if (cands[i][0] - cands[j][0]) * (cands[i][1] - cands[j][1]) > 0:
                        pairwise_correct += 1

    selection = {
        "tasks_with_2plus_distinct": len(sel_pred_fp),
        "predictor_pick_mean_fp": round(float(np.mean(sel_pred_fp)), 5) if sel_pred_fp else None,
        "random_pick_mean_fp": round(float(np.mean(sel_rand_fp)), 5) if sel_rand_fp else None,
        "oracle_pick_mean_fp": round(float(np.mean(sel_oracle_fp)), 5) if sel_oracle_fp else None,
        "gain_over_random_pp": round(100.0 * (float(np.mean(sel_pred_fp)) - float(np.mean(sel_rand_fp))), 3)
        if sel_pred_fp
        else None,
        "gain_over_random_ci95_pp": [
            round(100.0 * x, 3)
            for x in bootstrap_mean_ci([a - b for a, b in zip(sel_pred_fp, sel_rand_fp)], seed=SEED + 21)
        ]
        if sel_pred_fp
        else None,
        "pairwise_concordance": round(pairwise_correct / pairwise_total, 4) if pairwise_total else None,
        "pairwise_n": pairwise_total,
    }
    return {
        "split": split_key,
        "overall": overall,
        "by_arm": by_arm,
        "delta_vs_unmasked": {"overall": delta_overall, "by_family": by_fam_delta},
        "within_task_selection": selection,
    }


# ---------------------------------------------------------------- ECharts figures
def write_figures(results, out_dirs):  # noqa: C901
    """Write the 3 pre-registered interactive ECharts HTML pages to each directory in out_dirs."""
    pages = []
    scorers = results["scorers"]
    has_fp = "foul_play_det_top50" in scorers

    # Figure 1: Arm net win-rate gain vs unmasked team across scorers
    scorer_specs = [
        ("foul_play_det_top50", "Measured Foul Play battles, shuffled slots (ground truth)", "#0f766e"),
        ("predictor_team_only", "Predicted Foul Play, team fields only", "#d97706"),
        ("predictor_team_bc", "Predicted Foul Play, team fields + behaviour cloning", "#2563eb"),
        ("bc_shuffled_top50", "Measured behaviour cloning, shuffled slots", "#7c3aed"),
        ("bc_listed_legacy", "Measured behaviour cloning, listed slots (legacy)", "#9ca3af"),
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
    opt1 = {
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "valueFormatter": "js:v => (v >= 0 ? '+' : '') + v.toFixed(2) + ' pp'",
        },
        "legend": {"top": 4, "itemGap": 14},
        "grid": {"left": 70, "right": 24, "top": 88, "bottom": 40},
        "xAxis": {"type": "category", "data": arm_cats},
        "yAxis": {
            "type": "value",
            "name": "Net win-rate gain vs. unmasked (pp)",
            "nameLocation": "middle",
            "nameGap": 48,
        },
        "series": series_1,
    }

    # Figure 2: Scatter of predicted vs measured Foul Play win rate (1 or 2 panels depending on predictor_team_bc)
    opt2 = None
    sub2 = ""
    if has_fp and "team_table" in results:
        svt = results.get("surrogate_vs_truth") or {}
        panel_specs = [("pred_team_only", "predictor_team_only_vs_fp_top50", "Team-only ridge predictor")]
        has_bc_pred = (
            "predictor_team_bc_vs_fp_top50" in svt
            and any(r.get("pred_team_bc") is not None for r in results["team_table"])
        )
        if has_bc_pred:
            panel_specs.append(("pred_team_bc", "predictor_team_bc_vs_fp_top50", "Team + behaviour-cloning ridge predictor"))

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
                grids_2.append({"left": 64, "right": 24, "top": 64, "bottom": 52})
                t_left = "50%"
            else:
                left_pct = 8 + pi * 48
                grids_2.append({"left": f"{left_pct}%", "width": "39%", "top": 78, "bottom": 54})
                t_left = f"{left_pct + 19.5}%"
            titles_2.append({
                "text": f"{ptitle}\nr = {cal['pearson_r']:.3f} · ρ = {cal['spearman_rho']:.3f} · RMSE = {100*cal['rmse']:.2f} pp",
                "left": t_left,
                "top": 30 if n_p > 1 else 26,
                "textAlign": "center",
                "textStyle": {"fontSize": 12, "fontWeight": "bold"},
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
                "name": "y = x (perfect calibration)",
                "type": "line",
                "xAxisIndex": pi,
                "yAxisIndex": pi,
                "data": [[0, 0], [max_xy, max_xy]],
                "symbol": "none",
                "lineStyle": {"type": "dashed", "color": "#6f6e69", "width": 1.2},
                "silent": True,
                "tooltip": {"show": False},
            })
            by_arm_pts = {a: [] for a in (*ARM_ORDER, "unmasked")}
            for r in results["team_table"]:
                if r.get("fp_top50") is not None and r.get(field_k) is not None:
                    by_arm_pts[r["primary_arm"]].append([
                        round(100.0 * r[field_k], 2),
                        round(100.0 * r["fp_top50"], 2),
                        r["first_label"],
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
        cal_only = svt["predictor_team_only_vs_fp_top50"]["overall"]
        opt2 = {
            "title": titles_2,
            "tooltip": {
                "trigger": "item",
                "formatter": "js:p => `${p.seriesName}<br>${p.value[2]}<br>Predicted: ${p.value[0].toFixed(2)}%<br>Measured Foul Play: ${p.value[1].toFixed(2)}%`",
            },
            "legend": {"top": 2, "data": [ARM_SHORT[a] for a in (*ARM_ORDER, "unmasked")]},
            "grid": grids_2,
            "xAxis": xaxes_2,
            "yAxis": yaxes_2,
            "series": series_2,
        }
        sub2 = (
            f"All {cal_only['n']} battle-legal Mask Lab teams vs. 49 distinct top-50 meta teams. "
            f"Single-battle Foul Play noise floor = {100*cal_only['battle_noise_rmse_floor']:.2f} pp."
        )

    # Figure 3: Net delta by masked family (2-panel Foul Play vs Team-only ridge when battles exist)
    fam_cats = [FAMILY_LABELS[f] for f in FAMILIES]
    if has_fp:
        fam_panels = [
            ("foul_play_det_top50", "Measured Foul Play battles, shuffled slots (ground truth)"),
            ("predictor_team_only", "Predicted Foul Play, team fields only (ridge surrogate)"),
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
            {"left": 70, "right": 24, "top": 68, "height": "33%"},
            {"left": 70, "right": 24, "top": "59%", "height": "33%"},
        ]
        titles_3 = [
            {"text": fam_panels[0][1], "left": 70, "top": 36, "textStyle": {"fontSize": 12.5, "fontWeight": "bold"}},
            {"text": fam_panels[1][1], "left": 70, "top": "52%", "textStyle": {"fontSize": 12.5, "fontWeight": "bold"}},
        ]
        xaxes_3 = [
            {"gridIndex": 0, "type": "category", "data": fam_cats},
            {"gridIndex": 1, "type": "category", "data": fam_cats},
        ]
        yaxes_3 = [
            {"gridIndex": 0, "type": "value", "name": "Net Δ (pp)", "nameLocation": "middle", "nameGap": 42, "min": y_lo, "max": y_hi},
            {"gridIndex": 1, "type": "value", "name": "Net Δ (pp)", "nameLocation": "middle", "nameGap": 42, "min": y_lo, "max": y_hi},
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
                "valueFormatter": "js:v => (v >= 0 ? '+' : '') + v.toFixed(2) + ' pp'",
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
                "valueFormatter": "js:v => (v >= 0 ? '+' : '') + v.toFixed(2) + ' pp'",
            },
            "legend": {"top": 4},
            "grid": {"left": 60, "right": 24, "top": 48, "bottom": 40},
            "xAxis": {"type": "category", "data": fam_cats},
            "yAxis": {"type": "value", "name": "Net Δ vs. unmasked (pp)"},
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
                title="Mask Lab 270-task net win-rate delta across scorers",
                subtitle="Net Δ vs. unmasked starting team across all 270 tasks (illegal completion = 0 Δ), 49 distinct top-50 meta teams.",
                note="Issue #474. Shuffled-slot Foul Play deterministic argmax (policy_id = 10) vs. issue #419 ridge predictors and behaviour-cloning baselines.",
                height=440,
            )
        )
        if opt2 is not None:
            pages.append(
                EC.write_chart(
                    opt2,
                    out_dir / "fig2_ridge_vs_foul_play_scatter.html",
                    title="Foul Play ridge predictors vs. measured shuffled-slot Foul Play win rate",
                    subtitle=sub2,
                    note="Issue #474. Measured win rate from matchup_regmb.sqlite policy_id = 10 (1 battle/meta opp for completions, 4/opp for 5 unmasked starts).",
                    height=480,
                )
            )
        pages.append(
            EC.write_chart(
                opt3,
                out_dir / "fig3_net_delta_by_family.html",
                title="Net win-rate delta by masked family: measured Foul Play vs. team-only ridge predictor" if has_fp else "Net win-rate delta by masked family (Team-only ridge predictor)",
                subtitle="Mean net Δ vs. unmasked starting team across the 6 Mask Lab families (270 tasks total: 120 moves, 30 each for the other five families).",
                note="Issue #474. Illegal completions contribute 0 Δ (fallback to unmasked team).",
                height=height_3,
            )
        )
    return pages


def format_markdown_report(results):  # noqa: C901
    lines = [
        "# Issue #474: Mask Lab 270-Task Foul Play Ridge Predictor & Shuffled-Slot Foul Play Battle Baseline",
        "",
        f"- **Generated:** {results['generated_at']} (`git {results['git_commit']}`)",
        f"- **Database:** `{results['db_path']}` (ground truth: `policy_id = {FP_POLICY}`, shuffled-slot Foul Play deterministic argmax; shuffled-slot BC: `policy_id = {BC_POLICY}`)",
        f"- **Teams:** {results['counts']['distinct_teams']} distinct canonical teams ({results['counts']['battle_legal']} Showdown-legal; 1 documented neutral-nature 0-Stat-Point edge case `df5eeab8bf0f33c5`)",
        "",
        "## 1. Arm-level net win-rate gain vs. unmasked team across all 270 Mask Lab tasks",
        "",
        "Each column reports the mean net win-rate change in percentage points (pp) relative to the unmasked starting team across all 270 tasks (an illegal completion falls back to the unmasked team, contributing 0 pp). Conditional win rate averages only over legal scored completions.",
        "",
        "| Arm | Legal (scored) | Measured Foul Play, shuffled slots [95% CI] | Measured Foul Play, legal-only win rate | Predicted Foul Play, team fields only | Predicted Foul Play, team fields + behaviour cloning | Measured behaviour cloning, shuffled slots | Measured behaviour cloning, listed slots (legacy) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    sc = results["scorers"]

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
            f"Unmasked starting teams mean win rate: **{100.0 * sc['foul_play_det_top50']['unmasked_starts_mean']:.2f}%** (Foul Play `policy_id = 10`, 4 battles/opp), "
            f"**{100.0 * sc['predictor_team_only']['unmasked_starts_mean']:.2f}%** (`predictor_team_only`).",
            "",
            "### Paired head-to-head under shuffled-slot Foul Play (`policy_id = 10`, top-50 meta)",
            "",
            "| Comparison | Jointly legal n | Jointly legal diff [95% CI] | Full 270-task net diff [95% CI] |",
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
            "## 2. Surrogate calibration and ranking against shuffled-slot Foul Play battles (`policy_id = 10`)",
            "",
            "| Surrogate vs. target | n | RMSE (noise floor) | Noise-corr. RMSE | Bias | Pearson *r* [95% CI] | Spearman ρ | Within-task pairwise acc. | Pick gain vs. random |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for key, label in (
            ("predictor_team_only_vs_fp_top50", "Predicted Foul Play, team fields only vs. measured Foul Play (all 49 meta)"),
            ("predictor_team_only_vs_fp_train39", "Predicted Foul Play, team fields only vs. measured Foul Play (39 train opp.)"),
            ("predictor_team_only_vs_fp_val10", "Predicted Foul Play, team fields only vs. measured Foul Play (10 unseen val opp.)"),
            ("predictor_team_bc_vs_fp_top50", "Predicted Foul Play, team fields + behaviour cloning vs. measured Foul Play (all 49 meta)"),
            ("predictor_team_bc_vs_fp_train39", "Predicted Foul Play, team fields + behaviour cloning vs. measured Foul Play (39 train opp.)"),
            ("predictor_team_bc_vs_fp_val10", "Predicted Foul Play, team fields + behaviour cloning vs. measured Foul Play (10 unseen val opp.)"),
            ("bc_shuffled_vs_fp_top50", "Measured behaviour cloning, shuffled slots vs. measured Foul Play (all 49 meta)"),
        ):
            ev = results["surrogate_vs_truth"].get(key)
            if not ev or not ev.get("overall"):
                continue
            ov = ev["overall"]
            sel = ev["within_task_selection"]
            rci = ov["pearson_r_ci95"]
            lines.append(
                f"| {label} | {ov['n']} | {ov['rmse']:.4f} ({ov.get('battle_noise_rmse_floor', 0):.4f}) | "
                f"{ov.get('noise_corrected_rmse', 0):.4f} | {ov['bias']:+.4f} | "
                f"**{ov['pearson_r']:.3f}** [{rci[0]:.3f}, {rci[1]:.3f}] | {ov['spearman_rho']:.3f} | "
                f"{100.0 * sel['pairwise_concordance']:.1f}% (n={sel['pairwise_n']}) | {sel['gain_over_random_pp']:+.2f} pp |"
            )

    # Family breakdown under Foul Play (or ridge if battles not run yet)
    ref_k = "foul_play_det_top50" if "foul_play_det_top50" in sc else "predictor_team_only"
    lines += [
        "",
        f"## 3. Masked-family net Δ breakdown (`{ref_k}`)",
        "",
        "| Family (tasks) | Inkling 2 Mini | Ling 3.0 Flash VL | Diffusion v3 | Random legal fill |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for fam in FAMILIES:
        n_f = sc[ref_k]["arms"]["diffusion_v3"]["by_family"][fam]["n"]
        vals = [f"{sc[ref_k]['arms'][a]['by_family'][fam]['net_delta_vs_orig_pp']:+.2f} pp" for a in ARM_ORDER]
        lines.append(f"| {FAMILY_LABELS[fam]} ({n_f}) | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def build_report(con, ds, *, pilot_dir=FPM.PILOT_DIR, out_dir=DEFAULT_OUT, artifacts_dir=DEFAULT_ARTIFACTS, preflight=None):  # noqa: C901
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _pilot, m_only, m_bc = fit_pilot_predictors(con, pilot_dir=pilot_dir)
    weights, train39, val10 = opponent_sets(con, pilot_dir=pilot_dir)

    verdicts = validate_candidates(ds["teams_by_hash"])
    legal_hashes = [h for h, (ok, _) in verdicts.items() if ok]
    # Look up team_ids already in DB (without mutating if report is run read-only after battles)
    ph = ",".join("?" * len(legal_hashes))
    hash_to_tid = {
        h: int(tid)
        for h, tid in con.execute(f"SELECT canon_hash, team_id FROM team WHERE canon_hash IN ({ph})", legal_hashes)
    }

    ridge_only = score_team_only_ridge(m_only, ds["teams_by_hash"])
    bc_scores = read_policy_scores(con, BC_POLICY, hash_to_tid, weights, train39, val10) if hash_to_tid else {}
    fp_scores = read_policy_scores(con, FP_POLICY, hash_to_tid, weights, train39, val10) if hash_to_tid else {}

    ridge_bc = score_team_bc_ridge(
        m_bc,
        ds["teams_by_hash"],
        {h: bc_scores[h]["train39"] for h in bc_scores},
    )

    # Legacy policy_id = 1 lookup (from data.json & inkling panels.json)
    legacy_lookup = {}
    for s in ds["starts"]:
        if s["legacy_bc_win"] is not None:
            legacy_lookup[s["canon_hash"]] = float(s["legacy_bc_win"])
    for t in ds["tasks"]:
        for arm in ARM_ORDER:
            ae = t["arms"][arm]
            if ae["ok"] and ae["canon_hash"] and ae["legacy_bc_win"] is not None:
                legacy_lookup.setdefault(ae["canon_hash"], float(ae["legacy_bc_win"]))

    scorers = {
        "predictor_team_only": summarize_scorer(ds, {h: v["pred"] for h, v in ridge_only.items()}, "predictor_team_only"),
        "bc_listed_legacy": summarize_scorer(ds, legacy_lookup, "bc_listed_legacy"),
    }
    if len(bc_scores) == len(legal_hashes):
        scorers["bc_shuffled_top50"] = summarize_scorer(ds, {h: v["top50"]["wr"] for h, v in bc_scores.items()}, "bc_shuffled_top50")
        scorers["bc_shuffled_train39"] = summarize_scorer(ds, {h: v["train39"]["wr"] for h, v in bc_scores.items()}, "bc_shuffled_train39")
    if len(ridge_bc) == len(legal_hashes):
        scorers["predictor_team_bc"] = summarize_scorer(ds, {h: v["pred"] for h, v in ridge_bc.items()}, "predictor_team_bc")
    if len(fp_scores) == len(legal_hashes):
        scorers["foul_play_det_top50"] = summarize_scorer(ds, {h: v["top50"]["wr"] for h, v in fp_scores.items()}, "foul_play_det_top50")
        scorers["foul_play_det_train39"] = summarize_scorer(ds, {h: v["train39"]["wr"] for h, v in fp_scores.items()}, "foul_play_det_train39")
        scorers["foul_play_det_val10"] = summarize_scorer(ds, {h: v["val10"]["wr"] for h, v in fp_scores.items()}, "foul_play_det_val10")

    surrogate_vs_truth = {}
    if len(fp_scores) == len(legal_hashes):
        only_map = {h: v["pred"] for h, v in ridge_only.items()}
        for sp in ("top50", "train39", "val10"):
            surrogate_vs_truth[f"predictor_team_only_vs_fp_{sp}"] = evaluate_surrogate_vs_truth(ds, only_map, fp_scores, sp)
        if len(ridge_bc) == len(legal_hashes):
            bc_map = {h: v["pred"] for h, v in ridge_bc.items()}
            for sp in ("top50", "train39", "val10"):
                surrogate_vs_truth[f"predictor_team_bc_vs_fp_{sp}"] = evaluate_surrogate_vs_truth(ds, bc_map, fp_scores, sp)
        if len(bc_scores) == len(legal_hashes):
            raw_bc_map = {h: v["top50"]["wr"] for h, v in bc_scores.items()}
            surrogate_vs_truth["bc_shuffled_vs_fp_top50"] = evaluate_surrogate_vs_truth(ds, raw_bc_map, fp_scores, "top50")

    # Compact per-team table for scatter plots and downstream inspection
    team_table = []
    for h in sorted(ds["teams_by_hash"]):
        info = ds["teams_by_hash"][h]
        primary_arm = info["first_origin"].split(":")[-1]
        team_table.append({
            "canon_hash": h,
            "team_id": hash_to_tid.get(h),
            "primary_arm": primary_arm,
            "first_label": info["labels"][0],
            "showdown_legal": bool(verdicts[h][0]),
            "pred_team_only": round(ridge_only[h]["pred"], 5),
            "pred_team_only_std": round(ridge_only[h]["pred_std"], 5),
            "pred_team_bc": round(ridge_bc[h]["pred"], 5) if h in ridge_bc else None,
            "bc_top50": round(bc_scores[h]["top50"]["wr"], 5) if h in bc_scores else None,
            "bc_train39": round(bc_scores[h]["train39"]["wr"], 5) if h in bc_scores else None,
            "fp_top50": round(fp_scores[h]["top50"]["wr"], 5) if h in fp_scores else None,
            "fp_train39": round(fp_scores[h]["train39"]["wr"], 5) if h in fp_scores else None,
            "fp_val10": round(fp_scores[h]["val10"]["wr"], 5) if h in fp_scores else None,
            "fp_battles": fp_scores[h]["top50"]["battles"] if h in fp_scores else 0,
            "legacy_bc": legacy_lookup.get(h),
        })

    # Load saved preflight if not provided
    pf_path = out_dir / "preflight.json"
    if preflight is None and pf_path.exists():
        preflight = json.loads(pf_path.read_text())

    results = {
        "issue": 474,
        "parent_map": 473,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_head(),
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
        "surrogate_vs_truth": surrogate_vs_truth,
        "team_table": team_table,
    }

    (out_dir / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    md = format_markdown_report(results)
    (out_dir / "report.md").write_text(md)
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
            (out_dir / "preflight.json").write_text(json.dumps(pf, indent=1) + "\n")
            print(json.dumps(pf, indent=1))
            if not pf["all_passed"]:
                raise SystemExit(1)
        elif a.cmd == "score-ridge":
            _results, md, pages = build_report(
                con, ds, pilot_dir=a.pilot_dir, out_dir=out_dir, artifacts_dir=a.artifacts
            )
            print(md)
            print("Figures:", [str(p) for p in pages])
        elif a.cmd == "battle-bc":
            res = battle_bc_all(con, ds, chunk=a.chunk)
            print(json.dumps(res, indent=1))
        elif a.cmd == "battle-fp":
            res = battle_fp_all(con, ds, out_dir=out_dir, workers=a.workers, chunk=a.chunk)
            print(json.dumps(res, indent=1))
        elif a.cmd == "report":
            _results, md, pages = build_report(
                con, ds, pilot_dir=a.pilot_dir, out_dir=out_dir, artifacts_dir=a.artifacts
            )
            print(md)
            print("Figures:", [str(p) for p in pages])
    finally:
        con.close()


if __name__ == "__main__":
    main()
