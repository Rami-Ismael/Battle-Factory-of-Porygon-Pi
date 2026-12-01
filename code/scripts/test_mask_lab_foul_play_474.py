"""Unit tests for code/src/mask_lab_foul_play_474.py (issue #474)."""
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


def test_apply_fill_all_six_families():
    base = _sample_team()
    # stats
    t_stats = M.apply_fill(base, {"id": "t1", "f": "stats", "sl": [2]}, [{"HP": 32, "Atk": 0, "Def": 32, "SpA": 0, "SpD": 2, "Spe": 0}])
    assert t_stats[2]["statPoints"]["Def"] == 32 and base[2]["statPoints"]["Def"] == 0
    # items
    t_items = M.apply_fill(base, {"id": "t2", "f": "items", "sl": [1]}, ["Life Orb"])
    assert t_items[1]["item"] == "Life Orb"
    # abilities
    t_ab = M.apply_fill(base, {"id": "t3", "f": "abilities", "sl": [0]}, ["Sand Veil"])
    assert t_ab[0]["ability"] == "Sand Veil"
    # natures
    t_nat = M.apply_fill(base, {"id": "t4", "f": "natures", "sl": [5]}, ["Adamant"])
    assert t_nat[5]["nature"] == "Adamant"
    # moves (slot 1 move 3 -> idx = 7, slot 3 move 0 -> idx = 12)
    t_mv = M.apply_fill(base, {"id": "t5", "f": "moves", "sl": [7, 12]}, ["Swords Dance", "Crunch"])
    assert t_mv[1]["moves"][3] == "Swords Dance"
    assert t_mv[3]["moves"][0] == "Crunch"
    # pokemon
    donor = dict(base[0], species="Incineroar", ability="Intimidate")
    t_pk = M.apply_fill(base, {"id": "t6", "f": "pokemon", "sl": [4]}, [donor])
    assert t_pk[4]["species"] == "Incineroar" and t_pk[4]["ability"] == "Intimidate"


def test_summarize_scorer_and_surrogate_eval():
    ds = {
        "starts": [{"index": 0, "id": "S0", "canon_hash": "h_start", "legacy_bc_win": 0.10}],
        "tasks": [
            {
                "id": "t1",
                "start_index": 0,
                "start_id": "S0",
                "start_hash": "h_start",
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
                "start_index": 0,
                "start_id": "S0",
                "start_hash": "h_start",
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
        "h_start": 0.10,
        "h_ink1": 0.30,   # +20 pp on t1, illegal on t2 -> net +10 pp
        "h_ling1": 0.20,  # +10 pp on t1
        "h_ling2": 0.12,  # +2 pp on t2 -> net +6 pp
        "h_diff1": 0.22,  # +12 pp on t1
        "h_diff2": 0.14,  # +4 pp on t2 -> net +8 pp
        "h_rand1": 0.08,  # -2 pp
        "h_rand2": 0.08,  # -2 pp -> net -2 pp
    }
    summ = M.summarize_scorer(ds, truth, "test_truth")
    assert summ["arms"]["inkling_regmb"]["legal_scored"] == 1
    assert abs(summ["arms"]["inkling_regmb"]["net_delta_vs_orig_pp"] - 10.0) < 1e-6
    assert abs(summ["arms"]["inkling_regmb"]["cond_delta_vs_orig_pp"] - 20.0) < 1e-6
    assert abs(summ["arms"]["diffusion_v3"]["net_delta_vs_orig_pp"] - 8.0) < 1e-6
    assert summ["head_to_head"]["inkling_regmb_minus_diffusion_v3"]["jointly_legal_n"] == 1
    assert abs(summ["head_to_head"]["inkling_regmb_minus_diffusion_v3"]["jointly_legal_diff_pp"] - 8.0) < 1e-6
    assert abs(summ["head_to_head"]["inkling_regmb_minus_diffusion_v3"]["net_270_diff_pp"] - 2.0) < 1e-6

    # Surrogate evaluation: monotone predictor should give 100% pairwise concordance and positive pick gain
    pred = {k: 0.9 * v + 0.02 for k, v in truth.items()}
    fp_scores = {
        k: {"team_id": i + 1, "top50": {"wr": v, "battles": 49, "opponents": 49}}
        for i, (k, v) in enumerate(truth.items())
    }
    ev = M.evaluate_surrogate_vs_truth(ds, pred, fp_scores, "top50")
    assert ev["overall"]["pearson_r"] > 0.999
    assert ev["within_task_selection"]["pairwise_concordance"] == 1.0
    assert ev["within_task_selection"]["gain_over_random_pp"] > 0


def test_read_policy_scores_weighted_top50():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE cell (policy_id INT, lo INT, hi INT, lo_wins INT, hi_wins INT, ties INT, battles INT)")
    # Team 100 vs opps 1 (weight 2), 2 (weight 1), 3 (weight 1)
    # Opp 1: team 100 wins 1/1; Opp 2: team 100 loses 0/1; Opp 3: team 100 ties 1/1 (0.5)
    # Weighted top50 = (2*1.0 + 1*0.0 + 1*0.5) / 4 = 0.625
    # train39 = [1, 2] -> (1.0 + 0.0) / 2 = 0.5
    # val10 = [3] -> 0.5
    con.executemany(
        "INSERT INTO cell VALUES (?,?,?,?,?,?,?)",
        [
            (10, 1, 100, 0, 1, 0, 1),
            (10, 2, 100, 1, 0, 0, 1),
            (10, 3, 100, 0, 0, 1, 1),
        ],
    )
    scores = M.read_policy_scores(con, 10, {"h100": 100}, {1: 2.0, 2: 1.0, 3: 1.0}, [1, 2], [3])
    assert abs(scores["h100"]["top50"]["wr"] - 0.625) < 1e-9
    assert abs(scores["h100"]["train39"]["wr"] - 0.5) < 1e-9
    assert abs(scores["h100"]["val10"]["wr"] - 0.5) < 1e-9
    con.close()


def test_write_figures_smoke():
    dummy_arm = {
        "net_delta_vs_orig_pp": 1.2,
        "by_family": {f: {"net_delta_vs_orig_pp": 0.5} for f in M.FAMILIES},
    }
    res = {
        "scorers": {
            "predictor_team_only": {"arms": {a: dummy_arm for a in M.ARM_ORDER}},
            "foul_play_det_top50": {"arms": {a: dummy_arm for a in M.ARM_ORDER}},
        },
        "surrogate_vs_truth": {
            "predictor_team_only_vs_fp_top50": {
                "overall": {
                    "n": 2,
                    "pearson_r": 0.8,
                    "spearman_rho": 0.8,
                    "rmse": 0.05,
                    "battle_noise_rmse_floor": 0.03,
                    "bias": 0.01,
                }
            }
        },
        "team_table": [
            {"primary_arm": "inkling_regmb", "first_label": "inkling:1", "pred_team_only": 0.2, "fp_top50": 0.18},
            {"primary_arm": "diffusion_v3", "first_label": "diff:1", "pred_team_only": 0.1, "fp_top50": 0.12},
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        pages = M.write_figures(res, [Path(td)])
        assert len(pages) == 3
        for p in pages:
            assert p.exists() and "echarts" in p.read_text()


if __name__ == "__main__":
    test_apply_fill_all_six_families()
    test_summarize_scorer_and_surrogate_eval()
    test_read_policy_scores_weighted_top50()
    test_write_figures_smoke()
    print("ALL 4 UNIT TESTS PASSED")
