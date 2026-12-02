"""Unit tests for code/src/mask_lab_foul_play_474.py (issue #474)."""
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "src"))

import mask_lab_foul_play_474 as M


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
    try:
        M._verify_complete_coverage(ds, ["s0", "c1"], {"s0": {"top50": {"battles": 196}}}, 10)
        raise AssertionError("Expected RuntimeError for incomplete coverage")
    except RuntimeError:
        pass
    try:
        M._verify_complete_coverage(
            ds, ["s0"], {"s0": {"top50": {"battles": 49}}}, 10
        )
        raise AssertionError("Expected RuntimeError for underfilled start")
    except RuntimeError:
        pass
    con.close()


def test_write_figures_both_modes():
    dummy_arm = {
        "net_delta_vs_orig_pp": 1.2,
        "net_delta_vs_orig_ci95_pp": [0.5, 1.9],
        "cond_win_rate": 0.04,
        "by_family": {f: {"net_delta_vs_orig_pp": 0.5} for f in M.FAMILIES},
    }
    cal = {"n": 2, "pearson_r": 0.8, "spearman_rho": 0.8, "rmse": 0.05, "bias": 0.01}
    res_full = {
        "scorers": {
            "predictor_team_only": {"arms": {a: dummy_arm for a in M.ARM_ORDER}},
            "predictor_team_bc": {"arms": {a: dummy_arm for a in M.ARM_ORDER}},
            "foul_play_det_top50": {"arms": {a: dummy_arm for a in M.ARM_ORDER}},
        },
        "surrogate_vs_truth": {
            "predictor_team_only_vs_fp_top50": {"overall": cal, "zero_clipped_count": 1, "zero_clipped_share": 0.5},
            "predictor_team_bc_vs_fp_top50": {"overall": cal, "zero_clipped_count": 0, "zero_clipped_share": 0.0},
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
        assert "dataZoom" in f2 and "Team and behaviour-cloning ridge predictor" in f2
        assert "Net win-rate change" in f3

    # No-battles branch produces 2 figures cleanly
    res_partial = {"scorers": {"predictor_team_only": {"arms": {a: dummy_arm for a in M.ARM_ORDER}}}}
    with tempfile.TemporaryDirectory() as td:
        pages = M.write_figures(res_partial, [Path(td)])
        assert len(pages) == 2


if __name__ == "__main__":
    test_apply_fill_all_six_families_and_bounds()
    test_summarize_scorer_baseline_noise_and_surrogate_ties()
    test_read_policy_scores_both_directions_unequal_depth_and_missing()
    test_preflight_gating_and_coverage_protection()
    test_write_figures_both_modes()
    print("ALL 5 UNIT TESTS PASSED")
