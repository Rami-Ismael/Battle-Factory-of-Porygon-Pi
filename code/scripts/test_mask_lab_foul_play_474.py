"""Unit tests for code/src/mask_lab_foul_play_474.py (issue #474)."""
import json
import re
import sqlite3
import sys
import tempfile
import types
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "src"))

import mask_lab_foul_play_474 as M


def _ci_parse_slot_block(block):
    lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return []
    spec, _, item = lines[0].partition(" @ ")
    evs = {s: 0 for s in M.STATS}
    ability, nature, moves = "", "", []
    for ln in lines[1:]:
        if ln.startswith("Ability:"):
            ability = ln.split(":", 1)[1].strip()
        elif ln.startswith("EVs:"):
            evs.update({st: int(val) for val, st in re.findall(r"(\d+)\s+(HP|Atk|Def|SpA|SpD|Spe)", ln)})
        elif ln.endswith("Nature"):
            nature = ln.removesuffix("Nature").strip()
        elif ln.startswith("- "):
            moves.append(ln[2:].strip())
    return [{"species": spec.strip(), "item": item.strip(), "ability": ability, "nature": nature, "evs": evs, "moves": moves}]


@contextmanager
def _corpus_fallback_if_ci():
    """CI has no /tmp/vgc-pilot/data/pokedex.json; stub only corpus.parse_team_text so matchup_db's
    neutral-nature normalization, 0-EV omission, move/slot sorting, and SHA-256 still execute."""
    if Path("/tmp/vgc-pilot/data/pokedex.json").exists():
        yield
        return
    fake_corpus = types.SimpleNamespace(parse_team_text=_ci_parse_slot_block)
    with mock.patch.object(M.MDB, "_corpus", return_value=fake_corpus):
        yield


def _sample_team(base_species="Garchomp"):
    return [
        {
            "species": f"{base_species}{i}" if i else base_species,
            "item": "Focus Sash",
            "ability": "Rough Skin",
            "nature": "Jolly",
            "statPoints": {"HP": 2, "Atk": 32, "Def": 0, "SpA": 0, "SpD": 0, "Spe": 32},
            "moves": ["Protect", "Earthquake", "Dragon Claw", "Rock Slide"],
        }
        for i in range(6)
    ]


def test_apply_fill_all_six_families_and_bounds():
    base = _sample_team()
    t_stats = M.apply_fill(base, {"id": "t1", "f": "stats", "sl": [2]}, [{"HP": 32, "Atk": 0, "Def": 32, "SpA": 0, "SpD": 2, "Spe": 0}])
    assert t_stats[2]["statPoints"]["Def"] == 32 and base[2]["statPoints"]["Def"] == 0
    t_items = M.apply_fill(base, {"id": "t2", "f": "items", "sl": [1]}, ["Life Orb"])
    assert t_items[1]["item"] == "Life Orb"
    t_ab = M.apply_fill(base, {"id": "t3", "f": "abilities", "sl": [0]}, ["Sand Veil"])
    assert t_ab[0]["ability"] == "Sand Veil"
    t_nat = M.apply_fill(base, {"id": "t4", "f": "natures", "sl": [5]}, ["Adamant"])
    assert t_nat[5]["nature"] == "Adamant"
    t_mv = M.apply_fill(base, {"id": "t5", "f": "moves", "sl": [7, 12]}, ["Swords Dance", "Crunch"])
    assert t_mv[1]["moves"][3] == "Swords Dance"
    assert t_mv[3]["moves"][0] == "Crunch"
    donor = dict(base[0], species="Incineroar", ability="Intimidate")
    t_pk = M.apply_fill(base, {"id": "t6", "f": "pokemon", "sl": [4]}, [donor])
    assert t_pk[4]["species"] == "Incineroar" and t_pk[4]["ability"] == "Intimidate"

    # Negative and out-of-range indices must raise
    for bad_task, bad_fill in (
        ({"id": "bad1", "f": "items", "sl": [-1]}, ["Leftovers"]),
        ({"id": "bad2", "f": "items", "sl": [6]}, ["Leftovers"]),
        ({"id": "bad3", "f": "moves", "sl": [-1]}, ["Protect"]),
        ({"id": "bad4", "f": "moves", "sl": [24]}, ["Protect"]),
    ):
        try:
            M.apply_fill(base, bad_task, bad_fill)
            raise AssertionError(f"Expected ValueError for {bad_task}")
        except ValueError:
            pass


def test_summarize_scorer_baseline_noise_and_surrogate_ties():
    ds = {
        "starts": [
            {"index": 0, "id": "S0", "canon_hash": "h_start0", "legacy_bc_win": 0.10},
            {"index": 1, "id": "S1", "canon_hash": "h_start1", "legacy_bc_win": 0.10},
        ],
        "tasks": [
            {
                "id": "t1",
                "start_index": 0,
                "start_id": "S0",
                "start_hash": "h_start0",
                "family": "pokemon",
                "k": 1,
                "slots": [0],
                "arms": {
                    "inkling_regmb": {"ok": True, "canon_hash": "h_ink1"},
                    "ling_regmb": {"ok": True, "canon_hash": "h_ling1"},
                    "diffusion_v3": {"ok": True, "canon_hash": "h_diff1"},
                    "random_fill": {"ok": True, "canon_hash": "h_rand1"},
                },
            },
            {
                "id": "t2",
                "start_index": 1,
                "start_id": "S1",
                "start_hash": "h_start1",
                "family": "moves",
                "k": 1,
                "slots": [0],
                "arms": {
                    "inkling_regmb": {"ok": False, "canon_hash": None},
                    "ling_regmb": {"ok": True, "canon_hash": "h_ling2"},
                    "diffusion_v3": {"ok": True, "canon_hash": "h_diff2"},
                    "random_fill": {"ok": True, "canon_hash": "h_rand2"},
                },
            },
        ],
    }
    truth = {
        "h_start0": 0.10,
        "h_start1": 0.10,
        "h_ink1": 0.30,
        "h_ling1": 0.20,
        "h_diff1": 0.22,
        "h_rand1": 0.10,
        "h_ling2": 0.12,
        "h_diff2": 0.14,
        "h_rand2": 0.10,
    }
    # Supply opponent cells so baseline-noise & opponent-panel CIs run
    pol_scores = {
        k: {
            "team_id": i + 1,
            "top50": {
                "wr": v,
                "pooled_wr": v,
                "battles": 196 if k.startswith("h_start") else 49,
                "opponents": 2,
                "binomial_upper_bound_var": v * (1 - v) / 49,
                "cells": {1: (round(v * 20), 0, 20, 1.0), 2: (round(v * 20), 0, 20, 1.0)},
            },
        }
        for i, (k, v) in enumerate(truth.items())
    }
    summ = M.summarize_scorer(
        ds, truth, "test_truth", policy_scores=pol_scores, split_key="top50", opp_ids=[1, 2], opp_weights={1: 1.0, 2: 1.0}
    )
    assert summ["ci_method"] == "tasks_plus_baseline_battle_resample"
    assert summ["arms"]["inkling_regmb"]["legal_scored"] == 1
    assert abs(summ["arms"]["inkling_regmb"]["net_delta_vs_orig_pp"] - 10.0) < 1e-6
    # Random fill has identical 0.0 delta on both tasks -> task-only CI is [0, 0], baseline-noise CI is strictly wider!
    rf = summ["arms"]["random_fill"]
    assert rf["net_delta_task_only_ci95_pp"] == [0.0, 0.0]
    assert rf["net_delta_vs_orig_ci95_pp"][0] < 0.0 < rf["net_delta_vs_orig_ci95_pp"][1]
    assert rf["leave_one_starter_out_pp"] is not None

    # Surrogate evaluation with tied predictions (both clipped to 0.0 on task t2 -> ties scored 0.5!)
    pred = {
        "h_start0": 0.0,
        "h_start1": 0.0,
        "h_ink1": 0.25,
        "h_ling1": 0.15,
        "h_diff1": 0.18,
        "h_rand1": 0.0,
        "h_ling2": 0.0,
        "h_diff2": 0.0,
        "h_rand2": 0.0,
    }
    raw_pred = {k: (v - 0.05 if v == 0.0 else v) for k, v in pred.items()}
    ev = M.evaluate_surrogate_vs_truth(ds, pred, pol_scores, "top50", raw_pred_lookup=raw_pred)
    sel = ev["within_task_selection"]
    assert sel["pairwise_pred_ties"] > 0
    assert sel["pairwise_concordance"] > sel["pairwise_concordance_strict"]
    assert ev["zero_clipped_count"] == 6
    assert ev["unclipped_overall"] is not None
    assert ev["excluding_pokemon"] is not None


def test_read_policy_scores_both_directions_unequal_depth_and_missing():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE cell (policy_id INT, lo INT, hi INT, lo_wins INT, hi_wins INT, ties INT, battles INT)")
    # Team 100 (hi > opps 1,2,3): unequal depths (2, 1, 1) and tie on opp 3
    # Team 0 (lo < opps 1,2,3): tests the lo branch
    # Team 200: missing opp 3 -> must be excluded
    con.executemany(
        "INSERT INTO cell VALUES (?,?,?,?,?,?,?)",
        [
            (10, 1, 100, 0, 2, 0, 2),  # team 100 wins 2/2 vs opp 1 (w=2)
            (10, 2, 100, 1, 0, 0, 1),  # team 100 loses 0/1 vs opp 2 (w=1)
            (10, 3, 100, 0, 0, 1, 1),  # team 100 ties 1/1 vs opp 3 (w=1)
            (10, 0, 1, 1, 0, 0, 1),    # team 0 (lo) wins 1/1 vs opp 1
            (10, 0, 2, 0, 1, 0, 1),    # team 0 (lo) loses 0/1 vs opp 2
            (10, 0, 3, 1, 0, 0, 1),    # team 0 (lo) wins 1/1 vs opp 3
            (10, 1, 200, 0, 1, 0, 1),  # team 200 incomplete (missing opp 2,3)
        ],
    )
    scores = M.read_policy_scores(
        con, 10, {"h100": 100, "h0": 0, "h200": 200}, {1: 2.0, 2: 1.0, 3: 1.0}, [1, 2], [3]
    )
    assert "h200" not in scores
    assert abs(scores["h100"]["top50"]["wr"] - 0.625) < 1e-9
    # train39 for team 100: opponent mean = (1.0 + 0.0)/2 = 0.5, pooled = (2 + 0)/(2 + 1) = 2/3!
    assert abs(scores["h100"]["train39"]["wr"] - 0.5) < 1e-9
    assert abs(scores["h100"]["train39"]["pooled_wr"] - (2.0 / 3.0)) < 1e-9
    assert abs(scores["h0"]["top50"]["wr"] - 0.75) < 1e-9
    con.close()


def test_preflight_gating_and_coverage_protection():
    con = sqlite3.connect(":memory:")
    ds = {
        "inputs": {"data_json_sha256": "aaa", "inkling_jsonl_sha256": "bbb"},
        "starts": [{"canon_hash": "s0"}],
    }
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Missing preflight raises
        try:
            M.require_valid_preflight(con, ds, td_p, td_p)
            raise AssertionError("Expected RuntimeError for missing preflight")
        except RuntimeError:
            pass
        # Failed preflight raises
        fp = M.preflight_fingerprint(con, ds, td_p)
        (td_p / "preflight.json").write_text(json.dumps({"all_passed": False, "fingerprint": fp}))
        try:
            M.require_valid_preflight(con, ds, td_p, td_p)
            raise AssertionError("Expected RuntimeError for failed preflight")
        except RuntimeError:
            pass
        # Stale fingerprint raises
        (td_p / "preflight.json").write_text(json.dumps({"all_passed": True, "fingerprint": {**fp, "data_json_sha256": "old"}}))
        try:
            M.require_valid_preflight(con, ds, td_p, td_p)
            raise AssertionError("Expected RuntimeError for stale preflight")
        except RuntimeError:
            pass
        # Valid preflight passes
        (td_p / "preflight.json").write_text(json.dumps({"all_passed": True, "fingerprint": fp}))
        got = M.require_valid_preflight(con, ds, td_p, td_p)
        assert got["all_passed"] is True

    # Underfilled coverage check raises before touching existing files
    full_49_start = {o: (0, 0, 4, 1.0) for o in range(1, 50)}
    try:
        M._verify_complete_coverage(ds, ["s0", "c1"], {"s0": {"top50": {"battles": 196, "cells": full_49_start}}}, 10)
        raise AssertionError("Expected RuntimeError for incomplete coverage")
    except RuntimeError:
        pass
    try:
        M._verify_complete_coverage(
            ds, ["s0"], {"s0": {"top50": {"battles": 49, "cells": {o: (0, 0, 1, 1.0) for o in range(1, 50)}}}}, 10
        )
        raise AssertionError("Expected RuntimeError for underfilled start")
    except RuntimeError:
        pass
    # 3+5 per-cell starter regression: total battles == 196, but opp 1 has 3 and opp 2 has 5 -> MUST fail!
    uneven_cells = dict(full_49_start)
    uneven_cells[1] = (0, 0, 3, 1.0)
    uneven_cells[2] = (0, 0, 5, 1.0)
    try:
        M._verify_complete_coverage(ds, ["s0"], {"s0": {"top50": {"battles": 196, "cells": uneven_cells}}}, 10)
        raise AssertionError("Expected RuntimeError for 3+5 per-cell starter underfill")
    except RuntimeError:
        pass
    # Valid 4/cell passes
    M._verify_complete_coverage(ds, ["s0"], {"s0": {"top50": {"battles": 196, "cells": full_49_start}}}, 10)

    # Legal-unscored guard fails if >1 for inkling or >0 for other arms
    M._verify_legal_unscored({
        "foul_play_det_top50": {
            "arms": {a: {"legal_unscored": 1 if a == "inkling_regmb" else 0} for a in M.ARM_ORDER}
        }
    })
    try:
        M._verify_legal_unscored({
            "bc_listed_legacy": {
                "arms": {a: {"legal_unscored": 2 if a == "inkling_regmb" else 0} for a in M.ARM_ORDER}
            }
        })
        raise AssertionError("Expected RuntimeError for >1 legal_unscored on inkling_regmb")
    except RuntimeError:
        pass
    try:
        M._verify_legal_unscored({
            "foul_play_det_top50": {
                "arms": {a: {"legal_unscored": 1 if a == "ling_regmb" else 0} for a in M.ARM_ORDER}
            }
        })
        raise AssertionError("Expected RuntimeError for legal_unscored > 0 on ling_regmb")
    except RuntimeError:
        pass
    con.close()


def test_opponent_sets_and_pilot_policy_guards():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE team_set (set_name TEXT, team_id INT, weight REAL)")
    con.execute("CREATE TABLE team_source (source TEXT, source_id TEXT, team_id INT)")
    train_ids = list(range(1, 40))
    val_ids = list(range(40, 50))
    for tid in train_ids + val_ids:
        con.execute("INSERT INTO team_set VALUES ('top50', ?, ?)", (tid, 2.0 if tid == 1 else 1.0))
        con.execute("INSERT INTO team_source VALUES ('vgcpastes', ?, ?)", (f"MB{tid}", tid))

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        split_p = td_p / "opponent-split.json"
        split_p.write_text(json.dumps({
            "training": [f"MB{t}" for t in train_ids],
            "validation": [f"MB{t}" for t in val_ids],
        }))
        # Exact match passes
        (td_p / "pilot_teams.json").write_text(json.dumps({
            "training_opponents": train_ids,
            "validation_opponents": val_ids,
        }))
        w, tr, va = M.opponent_sets(con, pilot_dir=td_p, split_json=split_p)
        assert len(w) == 49 and tr == train_ids and va == val_ids

        # Same-size swap of one training and one validation opponent MUST fail
        swapped_tr = [*train_ids[:-1], val_ids[0]]
        swapped_va = [train_ids[-1], *val_ids[1:]]
        (td_p / "pilot_teams.json").write_text(json.dumps({
            "training_opponents": swapped_tr,
            "validation_opponents": swapped_va,
        }))
        try:
            M.opponent_sets(con, pilot_dir=td_p, split_json=split_p)
            raise AssertionError("Expected ValueError for same-size train/val swap")
        except ValueError as exc:
            assert "does not match" in str(exc)

        # Wrong policy_id from FPM.load_pilot_dataset MUST fail in fit_pilot_predictors
        (td_p / "pilot_teams.json").write_text(json.dumps({
            "training_opponents": train_ids,
            "validation_opponents": val_ids,
            "behaviour_cloning_policy_id": 8,
        }))
        orig_loader = M.FPM.load_pilot_dataset
        try:
            M.FPM.load_pilot_dataset = lambda _con, _pdir: {
                "team_ids": list(range(100, 600)),
                "policy_id": 9,
                "bc_policy_id": 8,
            }
            try:
                M.fit_pilot_predictors(con, pilot_dir=td_p, split_json=split_p)
                raise AssertionError("Expected ValueError for policy_id=9")
            except ValueError as exc:
                assert "policy_id=9" in str(exc)

            M.FPM.load_pilot_dataset = lambda _con, _pdir: {"team_ids": list(range(100, 600))}
            try:
                M.fit_pilot_predictors(con, pilot_dir=td_p, split_json=split_p)
                raise AssertionError("Expected KeyError for missing policy_id")
            except KeyError:
                pass
        finally:
            M.FPM.load_pilot_dataset = orig_loader
    con.close()


def test_noop_fill_and_zero_sp_hardy_canonicalization():
    # No-op completion (cand_hash == start_hash) must keep exact [0.0, 0.0] baseline-resampled CI
    ds = {
        "starts": [{"index": 0, "id": "S0", "canon_hash": "h_s0"}],
        "tasks": [{
            "id": "t0",
            "start_index": 0,
            "start_id": "S0",
            "start_hash": "h_s0",
            "family": "items",
            "k": 1,
            "slots": [0],
            "arms": {a: {"ok": True, "canon_hash": "h_s0"} for a in M.ARM_ORDER},
        }],
    }
    pol = {
        "h_s0": {
            "team_id": 1,
            "top50": {
                "wr": 0.25,
                "pooled_wr": 0.25,
                "battles": 196,
                "opponents": 1,
                "binomial_upper_bound_var": 0.001,
                "cells": {1: (49, 0, 196, 1.0)},
            },
        }
    }
    summ = M.summarize_scorer(ds, {"h_s0": 0.25}, "test_noop", policy_scores=pol, split_key="top50")
    assert summ["arms"]["diffusion_v3"]["net_delta_vs_orig_ci95_pp"] == [0.0, 0.0]

    # Source-to-paste fixture for df5eeab8bf0f33c5: Hardy + 0 Stat Points serializes as Hardy, canonicalizes to Serious
    team = _sample_team("Dragapult")
    team[0]["nature"] = "Hardy"
    team[0]["statPoints"] = {k: 0 for k in M.STATS}
    raw_paste = M.team_to_paste(team)
    assert "Hardy Nature" in raw_paste
    with _corpus_fallback_if_ci():
        canon = M.MDB.canonical_paste(raw_paste)
    assert "Hardy Nature" not in canon and "Serious Nature" in canon


def test_load_mask_lab_dataset_fail_closed_panels_and_duplicates():
    base = _sample_team()
    with tempfile.TemporaryDirectory() as td, _corpus_fallback_if_ci():
        td_p = Path(td)
        starts = [{"id": f"S{i}", "team": base} for i in range(M.EXPECTED_STARTS)]
        tasks = [{"id": f"t{i:03d}", "s": i % M.EXPECTED_STARTS, "f": "items", "k": 1, "sl": [0]} for i in range(M.EXPECTED_TASKS)]
        results = {
            t["id"]: {
                "arms": {
                    "regmb@16384": {"ok": True, "fill": ["Leftovers"], "win": 0.1},
                    "diffusion@v3": {"ok": True, "fill": ["Leftovers"], "win": 0.1},
                },
                "random": {"fill": ["Leftovers"], "win": 0.1},
            }
            for t in tasks
        }
        data_p = td_p / "data.json"
        data_p.write_text(json.dumps({"starts": starts, "tasks": tasks, "results": results, "originals": {}}))
        ink_p = td_p / "eval.jsonl"
        lines = [json.dumps({"task_id": "t000", "status": "transport"})] + [
            json.dumps({"task_id": t["id"], "status": "legal", "team": base}) for t in tasks
        ]
        ink_p.write_text("\n".join(lines) + "\n")

        # Missing panels file must fail closed when require_panels=True
        try:
            M.load_mask_lab_dataset(data_p, ink_p, require_panels=True)
            raise AssertionError("Expected FileNotFoundError for missing panels.json")
        except FileNotFoundError:
            pass

        # Succeeds when panels file exists (transport row skipped cleanly)
        (td_p / "eval.panels.json").write_text(json.dumps({t["id"]: {"score": 0.1} for t in tasks}))
        ds = M.load_mask_lab_dataset(data_p, ink_p, require_panels=True)
        assert len(ds["tasks"]) == M.EXPECTED_TASKS and ds["inputs"]["inkling_panels_sha256"] is not None

        # Duplicate non-transport Inkling row must raise ValueError
        ink_p.write_text("\n".join([*lines, json.dumps({"task_id": "t000", "status": "illegal"})]) + "\n")
        try:
            M.load_mask_lab_dataset(data_p, ink_p, require_panels=True)
            raise AssertionError("Expected ValueError for duplicate non-transport Inkling row")
        except ValueError as exc:
            assert "Duplicate non-transport" in str(exc)


def test_write_figures_both_modes():
    dummy_arm = {
        "tasks": 10,
        "legal_showdown": 8,
        "legal_scored": 8,
        "legal_unscored": 0,
        "legal_whole_pokemon_share": 0.25,
        "diffusion_on_arm_legal_win_rate": 0.05,
        "net_delta_vs_orig_pp": 1.2,
        "net_delta_vs_orig_ci95_pp": [0.5, 1.9],
        "net_delta_task_only_ci95_pp": [0.6, 1.8],
        "net_delta_opp_panel_ci95_pp": [0.7, 1.7],
        "leave_one_starter_out_pp": {"min": 1.0, "max": 1.4},
        "cond_win_rate": 0.04,
        "by_family": {f: {"n": 2, "net_delta_vs_orig_pp": 0.5} for f in M.FAMILIES},
    }
    dummy_h2h = {
        k: {
            "jointly_legal_n": 5,
            "jointly_legal_diff_pp": 0.2,
            "jointly_legal_ci95_pp": [-0.1, 0.5],
            "net_270_diff_pp": 0.1,
            "net_270_ci95_pp": [-0.2, 0.4],
        }
        for k in ("inkling_regmb_minus_diffusion_v3", "inkling_regmb_minus_ling_regmb", "ling_regmb_minus_diffusion_v3")
    }
    cal = {"n": 2, "pearson_r": 0.8, "pearson_r_ci95": [0.5, 0.95], "spearman_rho": 0.8, "rmse": 0.05, "bias": 0.01}
    sel = {
        "pairwise_concordance": 0.75,
        "pairwise_concordance_strict": 0.6,
        "pairwise_pred_ties": 1,
        "pairwise_n": 4,
        "gain_over_random_pp": 1.1,
    }
    res_full = {
        "generated_at": "2026-12-01 00:00:00",
        "git_commit": "abc1234",
        "script_dirty": False,
        "db_path": "/tmp/test.sqlite",
        "counts": {"distinct_teams": 3, "battle_legal": 2},
        "scorers": {
            "predictor_team_only": {"unmasked_starts_mean": 0.02, "arms": {a: dummy_arm for a in M.ARM_ORDER}, "head_to_head": dummy_h2h},
            "predictor_team_bc": {"unmasked_starts_mean": 0.02, "arms": {a: dummy_arm for a in M.ARM_ORDER}, "head_to_head": dummy_h2h},
            "foul_play_det_top50": {"unmasked_starts_mean": 0.02, "arms": {a: dummy_arm for a in M.ARM_ORDER}, "head_to_head": dummy_h2h},
        },
        "surrogate_vs_truth": {
            "predictor_team_only_vs_fp_top50": {
                "overall": cal,
                "zero_clipped_count": 1,
                "zero_clipped_share": 0.5,
                "excluding_pokemon": {"n": 2, "pearson_r": 0.3},
                "within_starter_r": {"S0": 0.7, "S1": 0.85},
                "delta_vs_unmasked": {"overall": {"pearson_r": 0.75}},
                "within_task_selection": sel,
            },
            "predictor_team_bc_vs_fp_top50": {
                "overall": cal,
                "zero_clipped_count": 0,
                "zero_clipped_share": 0.0,
                "delta_vs_unmasked": {"overall": {"pearson_r": 0.88}},
                "within_task_selection": sel,
            },
            "bc_shuffled_vs_fp_top50": {
                "overall": cal,
                "zero_clipped_count": 1,
                "zero_clipped_share": 0.5,
                "within_task_selection": sel,
            },
        },
        "team_table": [
            {"primary_arm": "inkling_regmb", "first_label": "inkling:1", "display_label": "HPS1 · Moves", "pred_team_only": 0.2, "pred_team_bc": 0.21, "fp_top50": 0.18},
            {"primary_arm": "diffusion_v3", "first_label": "diff:1", "display_label": "HPS1 · Moves", "pred_team_only": 0.0, "pred_team_bc": 0.11, "fp_top50": 0.12},
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        pages = M.write_figures(res_full, [Path(td)])
        assert len(pages) == 3
        f1, f2, f3 = [p.read_text() for p in pages]
        assert "echarts" in f1 and "95% confidence interval" in f1
        # Verify figure notes derive numbers from results rather than hard-coding 127/270 or 776
        assert "8/10 scored" in f1 and "127/270" not in f1
        assert "across 2 battle-legal teams" in f2 and "776" not in f2
        assert "same 2 battle-legal teams" in f3 and "776" not in f3
        assert "dataZoom" in f2 and "Team and behaviour-cloning ridge predictor" in f2
        assert "Net win-rate change" in f3

    md = M.format_markdown_report(res_full)
    assert "exact same 2 Showdown-legal teams" in md and "776" not in md
    assert "pooled binom. ref." in md and "(obs. 0%)" in md
    assert "Delta vs. unmasked" in md and "Within-starter team-only ridge" in md

    # No-battles branch produces 2 figures cleanly
    res_partial = {
        "counts": {"battle_legal": 2},
        "scorers": {"predictor_team_only": {"arms": {a: dummy_arm for a in M.ARM_ORDER}}},
    }
    with tempfile.TemporaryDirectory() as td:
        pages = M.write_figures(res_partial, [Path(td)])
        assert len(pages) == 2


if __name__ == "__main__":
    test_apply_fill_all_six_families_and_bounds()
    test_summarize_scorer_baseline_noise_and_surrogate_ties()
    test_read_policy_scores_both_directions_unequal_depth_and_missing()
    test_preflight_gating_and_coverage_protection()
    test_opponent_sets_and_pilot_policy_guards()
    test_noop_fill_and_zero_sp_hardy_canonicalization()
    test_load_mask_lab_dataset_fail_closed_panels_and_duplicates()
    test_write_figures_both_modes()
    print("ALL 8 UNIT TESTS PASSED")
