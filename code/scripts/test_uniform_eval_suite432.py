import tempfile
import unittest
from pathlib import Path

import repo_paths  # noqa: F401
import uniform_eval_suite432 as S


class UniformEvalSuite432Test(unittest.TestCase):
    def test_arms_cover_all_six_checkpoints_with_clean_reader_names(self):
        ids = [a["id"] for a in S.ARMS]
        self.assertEqual(
            ids,
            [
                "uniform_4e4",
                "uniform_gidd_lr",
                "masked_full_filter_4e4",
                "masked_full_filter_gidd_lr",
                "masked_no_table_4e4",
                "masked_no_table_gidd_lr",
            ],
        )
        for arm in S.ARMS:
            # Owner decision 2026-11-27: never label Uniform as "Uniform, no filter"
            self.assertNotIn("no filter", arm["reader"].lower())

    def test_bootstrap_diff_and_swap_perm(self):
        perm = S.species_swap_perm(0, 3)
        self.assertEqual(len(perm), 84)
        self.assertEqual([perm[i] for i in perm], list(range(84)))
        diff = S.bootstrap_diff([0.64, 0.66, 0.62], [0.60, 0.62, 0.58], draws=500, seed=42)
        self.assertAlmostEqual(diff["mean"], 0.04, places=6)
        self.assertLess(diff["interval"][0], diff["mean"])
        self.assertGreater(diff["interval"][1], diff["mean"])
        exact = S.bootstrap_diff([0.64, 0.64], [0.60, 0.60], draws=200, seed=42)
        self.assertAlmostEqual(exact["interval"][0], 0.04, places=6)
        self.assertAlmostEqual(exact["interval"][1], 0.04, places=6)

    def test_figures_and_comment_render_from_synthetic_payloads(self):
        sb = {
            "issue": 432,
            "epochs": [45, 49, 55, 61, 80],
            "n_val_teams": 256,
            "arms": {
                arm["id"]: {
                    "reader": arm["reader"],
                    "checkpoint": arm["checkpoint"],
                    "uniform": arm["uniform"],
                    "by_epoch": {
                        str(ep): {
                            "species_first_prefix": {
                                field: {
                                    "own": {"mean": 0.85 if ep == 80 else 0.35, "interval": [0.80, 0.90]},
                                    "other": {"mean": 0.08, "interval": [0.05, 0.11]},
                                    "none": {"mean": 0.07, "interval": [0.04, 0.10]},
                                }
                                for field in ("ability", "first_move")
                            }
                        }
                        for ep in (45, 49, 55, 61, 80)
                    },
                    "low_noise_t005": (
                        {
                            "ability_own": {"mean": 0.83, "interval": [0.81, 0.85]},
                            "ability_top1_legal": {"mean": 1.0, "interval": [1.0, 1.0]},
                            "first_move_own": {"mean": 0.94, "interval": [0.92, 0.96]},
                            "first_move_top1_legal": {"mean": 0.99, "interval": [0.98, 1.0]},
                        }
                        if arm["uniform"]
                        else None
                    ),
                }
                for arm in S.ARMS
            },
        }
        sw = {
            "issue": 432,
            "epoch": 80,
            "n_val_teams": 256,
            "arms": {
                arm["id"]: {
                    "reader": arm["reader"],
                    "checkpoint": arm["checkpoint"],
                    "species_swap_tracking": {
                        "ability": {
                            "similarity_1_minus_tv": {"mean": 0.90, "interval": [0.89, 0.91]},
                            "top1_match": {"mean": 0.91, "interval": [0.90, 0.92]},
                            "new_species_legal": {"mean": 0.50, "interval": [0.48, 0.52]},
                            "old_species_only_legal": {"mean": 0.02, "interval": [0.01, 0.03]},
                        },
                        "first_move": {
                            "similarity_1_minus_tv": {"mean": 0.91, "interval": [0.90, 0.92]},
                            "top1_match": {"mean": 0.92, "interval": [0.91, 0.93]},
                            "new_species_legal": {"mean": 0.60, "interval": [0.58, 0.62]},
                            "old_species_only_legal": {"mean": 0.08, "interval": [0.07, 0.09]},
                        },
                        "stat_points": {
                            "similarity_1_minus_tv": {"mean": 0.94, "interval": [0.93, 0.95]},
                            "top1_match": {"mean": 0.93, "interval": [0.92, 0.94]},
                        },
                    },
                    "full_slot_equivariance_tv_shift": {
                        "ability": {"mean": 0.025, "interval": [0.022, 0.028]},
                        "moves": {"mean": 0.028, "interval": [0.025, 0.031]},
                        "stat_points": {"mean": 0.019, "interval": [0.017, 0.021]},
                    },
                }
                for arm in S.ARMS
            },
        }
        sm = {
            "issue": 432,
            "rows": [
                {
                    "arm_id": arm["id"],
                    "reader": arm["reader"],
                    "passes": 84,
                    "guidance": 2.0,
                    "tables_in_sampling": (not arm["uniform"]) and arm["table_loss"],
                    "first_try_legality": 0.50 if arm["uniform"] else 1.0,
                    "first_try_legality_interval": [0.43, 0.57] if arm["uniform"] else [1.0, 1.0],
                    "legal_teams": 96 if arm["uniform"] else 192,
                    "tries": 192,
                    "seconds_per_try": 0.12,
                    "seconds_per_valid_team": 0.24 if arm["uniform"] else 0.12,
                    "seconds_per_valid_team_interval": [0.21, 0.28] if arm["uniform"] else [0.12, 0.12],
                    "peak_gib": 1.15,
                    "ceiling_gib": 17.76,
                    "fits_ceiling": True,
                }
                for arm in S.ARMS
            ],
        }
        vl = {
            "issue": 432,
            "val_rows": 4368,
            "arms": {
                arm["id"]: {
                    "reader": arm["reader"],
                    "checkpoint": arm["checkpoint"],
                    "val_loss": 1.35,
                    "stored_best_val_loss": 1.35,
                    "note": "synthetic loss",
                }
                for arm in S.ARMS
            },
        }
        part2 = {
            "issue": 432,
            "elite_yield": {
                "udlm_loglinear_gidd_lr_k84_g8": {
                    "reader": "Uniform, shared recipe (g=8)",
                    "elite_candidates": 623,
                    "held_at_4": 498,
                    "novel_held_at_4": 96,
                    "held_at_16": 529,
                    "novel_held_at_16": 98,
                    "flip_share": 0.143,
                    "flip_share_interval": [0.117, 0.170],
                    "yield_per_1000_d4": 290.0,
                },
                "shuffled_linear_filtered_gidd_lr_g8": {
                    "reader": "Masked, full filter, shared recipe (g=8)",
                    "elite_candidates": 567,
                    "held_at_4": 436,
                    "novel_held_at_4": 126,
                    "held_at_16": None,
                    "novel_held_at_16": None,
                    "flip_share": None,
                    "flip_share_interval": None,
                    "yield_per_1000_d4": 260.0,
                },
                "linear_masked_filter_g8": {
                    "reader": "Masked, full filter, 4e-4 recipe (g=8)",
                    "elite_candidates": 510,
                    "held_at_4": 390,
                    "novel_held_at_4": 110,
                    "held_at_16": None,
                    "novel_held_at_16": None,
                    "flip_share": None,
                    "flip_share_interval": None,
                    "yield_per_1000_d4": 240.0,
                },
            },
            "pass_at_k": {
                "k_values": list(range(1, 65)),
                "fang_bound_k": 48,
                "grids": {
                    "udlm_loglinear_gidd_lr_k84_g8": {
                        "reader": "Uniform, shared recipe (g=8)",
                        "arm_family": "uniform_gidd_lr",
                        "guidance": 8.0,
                        "bands": {
                            "asks_13_to_17": {
                                "definition": "held",
                                "pass_at_k": [min(1.0, 0.79 + 0.01 * k) for k in range(64)],
                                "pass_at_1": 0.795,
                                "pass_at_8": 1.0,
                                "pass_at_48": 1.0,
                                "pass_at_64": 1.0,
                                "nfe_per_legal_team": 405.0,
                            }
                        },
                    },
                    "linear_masked_filter_g8": {
                        "reader": "Masked, full filter, 4e-4 recipe (g=8)",
                        "arm_family": "masked_full_filter_4e4",
                        "guidance": 8.0,
                        "bands": {
                            "asks_13_to_17": {
                                "definition": "held",
                                "pass_at_k": [min(1.0, 0.65 + 0.02 * k) for k in range(64)],
                                "pass_at_1": 0.650,
                                "pass_at_8": 0.995,
                                "pass_at_48": 1.0,
                                "pass_at_64": 1.0,
                                "nfe_per_legal_team": 168.0,
                            }
                        },
                    },
                },
            },
            "heldout": {
                "arms": {
                    "udlm_loglinear_gidd_lr_k84_g8": {
                        "reader": "Uniform, shared recipe (g=8)",
                        "arm_family": "uniform_gidd_lr",
                        "n_teams": 16,
                        "battles": 3200,
                        "top50_rebattle_mean": 0.681,
                        "heldout_win": {"mean": 0.629, "interval": [0.608, 0.647]},
                    },
                    "shuffled_linear_filtered_gidd_lr_g8": {
                        "reader": "Masked, full filter, shared recipe (g=8)",
                        "arm_family": "masked_full_filter_gidd_lr",
                        "n_teams": 16,
                        "battles": 3200,
                        "top50_rebattle_mean": 0.702,
                        "heldout_win": {"mean": 0.627, "interval": [0.612, 0.642]},
                    },
                },
                "uniform_g8_minus_masked_g8": {"mean": 0.002, "interval": [-0.024, 0.028]},
            },
            "high_asks": {
                "arms": {
                    "Uniform, shared recipe": {
                        "8": {
                            "high_asks_win": {"mean": 0.588, "interval": [0.582, 0.593]},
                            "mse_asks_18_to_23": 0.0821,
                            "high_asks_swaps": {"0_swaps_exact": 0.864, "1_swap": 0.135, "2_swaps": 0.002, "3_plus_swaps": 0.0},
                            "by_ask": {str(k): {"win": {"mean": 0.58}} for k in range(18, 24)},
                        }
                    },
                    "Masked, full filter, 4e-4 recipe": {
                        "8": {
                            "high_asks_win": {"mean": 0.532, "interval": [0.524, 0.540]},
                            "mse_asks_18_to_23": 0.1303,
                            "high_asks_swaps": {"0_swaps_exact": 0.645, "1_swap": 0.349, "2_swaps": 0.006, "3_plus_swaps": 0.0},
                            "by_ask": {str(k): {"win": {"mean": 0.53}} for k in range(18, 24)},
                        }
                    },
                }
            },
            "preflight": {"round_trip": {"uniform_4e4": {"pass": True, "teams": 20}, "uniform_gidd_lr": {"pass": True, "teams": 20}}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            paths = S.build_all_figures(sb, sw, sm, part2, out)
            self.assertEqual(len(paths), 5)
            for p in paths:
                self.assertTrue(p.exists())
                self.assertIn("echarts", p.read_text())
        comment = S.format_issue_comment(sb, sw, sm, vl, part2, "https://example.test/raw")
        self.assertNotIn("Uniform, no filter", comment)
        self.assertIn("432-slot-binding-light.png", comment)
        self.assertIn("432-part2-breadth-and-generalization-dark.png", comment)
        self.assertIn("blocked by #279", comment)
        self.assertIn("Foul Play", comment)


if __name__ == "__main__":
    unittest.main()
