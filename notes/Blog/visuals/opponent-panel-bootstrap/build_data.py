#!/usr/bin/env python3
"""Build real opponent-panel bootstrap prototype data from issue #474 results and matchup_regmb.sqlite."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "code" / "src"))

import mask_lab_foul_play_474 as m474  # noqa: E402

RESULTS_PATH = Path.home() / "vgc-data" / "mask_lab_foul_play_474" / "results.json"
DB_PATH = Path.home() / "vgc-data" / "matchup_regmb.sqlite"
SPLIT_PATH = REPO_ROOT / "code" / "docs" / "opponent-split.json"
SPRITE_DIR = REPO_ROOT / "notes" / "Blog" / "visuals" / "search-loop" / "sprites"
ITEM_DIR = REPO_ROOT / "notes" / "Blog" / "visuals" / "item-sprites"
OUT_JS = Path(__file__).resolve().parent / "data.js"

ARM_ORDER = ["diffusion_v3", "ling_regmb", "inkling_regmb", "random_fill"]
ARM_META = {
    "diffusion_v3": {"name": "Diffusion v3", "short": "Diffusion v3", "color": "#0e7c66"},
    "ling_regmb": {"name": "Ling 3.0 Flash VL", "short": "Ling 3.0", "color": "#2563eb"},
    "inkling_regmb": {"name": "Inkling 2 Mini", "short": "Inkling 2", "color": "#d97706"},
    "random_fill": {"name": "Random legal fill", "short": "Random fill", "color": "#6b7280"},
}


def norm_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def parse_paste(paste: str) -> list[dict[str, str]]:
    mons = []
    for block in paste.strip().split("\n\n"):
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        head = lines[0]
        if " @ " in head:
            sp_part, item = head.split(" @ ", 1)
        else:
            sp_part, item = head, ""
        sp_part = re.sub(r"\s+\([MF]\)$", "", sp_part).strip()
        m = re.search(r"\(([^()]+)\)$", sp_part)
        species = m.group(1).strip() if m else sp_part
        mons.append(
            {
                "name": species,
                "sp": norm_id(species),
                "item": item.strip(),
                "it": norm_id(item),
            }
        )
    return mons


def short_species_label(mons: list[dict[str, str]]) -> str:
    # Prefer Mega or iconic lead species first
    megas = [m["name"] for m in mons if "-Mega" in m["name"]]
    rest = [m["name"] for m in mons if "-Mega" not in m["name"]]
    picks = (megas + rest)[:2]
    cleaned = [p.replace("-Mega-X", " Mega-X").replace("-Mega-Y", " Mega-Y").replace("-Mega", " Mega") for p in picks]
    return " · ".join(cleaned)


def main() -> None:
    res = json.loads(RESULTS_PATH.read_text())

    ds = m474.load_mask_lab_dataset()
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    opp_weights, train_ids, val_ids = m474.opponent_sets(con)
    val_id_set = set(val_ids)
    top50_rows = con.execute(
        """
        SELECT ts.team_id, ts.weight, t.paste, t.species_key
        FROM team_set ts JOIN team t ON t.team_id = ts.team_id
        WHERE ts.set_name = 'top50'
        ORDER BY ts.team_id
        """
    ).fetchall()

    opp_ids = [int(r[0]) for r in top50_rows]
    w_vec = np.array([opp_weights[o] for o in opp_ids], dtype=np.float64)

    # Look up team_ids directly (read-only) for all legal Mask Lab hashes
    all_hashes = list(ds["teams_by_hash"].keys())
    ph = ",".join("?" * len(all_hashes))
    hash_to_tid = {
        ch: int(tid)
        for ch, tid in con.execute(
            f"SELECT canon_hash, team_id FROM team WHERE canon_hash IN ({ph}) AND legal=1",
            all_hashes,
        ).fetchall()
    }
    fp_scores = m474.read_policy_scores(con, 10, hash_to_tid, opp_weights, train_ids, val_ids)

    n_tasks = len(ds["tasks"])
    m = len(opp_ids)
    col_means: dict[str, np.ndarray] = {}
    for arm in ARM_ORDER:
        mat = np.zeros((n_tasks, m), dtype=np.float64)
        for ti, t in enumerate(ds["tasks"]):
            sh = t["start_hash"]
            ae = t["arms"][arm]
            ch = ae["canon_hash"] if (ae["ok"] and ae["canon_hash"]) else None
            if sh not in fp_scores or ch not in fp_scores:
                continue
            sc = fp_scores[sh]["top50"]["cells"]
            cc = fp_scores[ch]["top50"]["cells"]
            for oi, o in enumerate(opp_ids):
                sw, sti, sb, _ = sc[o]
                cw, cti, cb, _ = cc[o]
                mat[ti, oi] = (cw + 0.5 * cti) / cb - (sw + 0.5 * sti) / sb
        col_means[arm] = mat.mean(axis=0)  # fraction

    # Baseline win rate of the 5 unmasked teams against each opponent
    start_hashes = sorted({t["start_hash"] for t in ds["tasks"]})
    base_wr = np.zeros(m, dtype=np.float64)
    for sh in start_hashes:
        sc = fp_scores[sh]["top50"]["cells"]
        for oi, o in enumerate(opp_ids):
            sw, sti, sb, _ = sc[o]
            base_wr[oi] += (sw + 0.5 * sti) / sb
    base_wr /= len(start_hashes)

    # Verify exact match with results.json!
    fp_res = res["scorers"]["foul_play_det_top50"]["arms"]
    rng = np.random.default_rng(m474.SEED + 4)
    idx = rng.integers(0, m, size=(m474.BOOTSTRAP, m))
    w_s = w_vec[idx]
    w_sum = np.sum(w_s, axis=1)

    boot_draws_pp: dict[str, np.ndarray] = {}
    for arm in ARM_ORDER:
        obs_pp = 100.0 * float(np.sum(col_means[arm] * w_vec) / np.sum(w_vec))
        draws = 100.0 * np.sum(col_means[arm][idx] * w_s, axis=1) / w_sum
        boot_draws_pp[arm] = draws
        lo, hi = np.quantile(draws, [0.025, 0.975])
        expected_net = fp_res[arm]["net_delta_vs_orig_pp"]
        expected_ci = fp_res[arm]["net_delta_opp_panel_ci95_pp"]
        assert abs(obs_pp - expected_net) < 0.005, f"{arm}: {obs_pp} vs {expected_net}"
        assert abs(lo - expected_ci[0]) < 0.01 and abs(hi - expected_ci[1]) < 0.01, (
            f"{arm} CI mismatch: [{lo:.3f}, {hi:.3f}] vs {expected_ci}"
        )
        print(f"VERIFIED {arm}: obs={obs_pp:+.3f} pp, opp_ci=[{lo:+.3f}, {hi:+.3f}] (expected {expected_ci})")

    # Paired difference Inkling - Diffusion v3 (joint same-room vs independent draws)
    joint_diff = boot_draws_pp["inkling_regmb"] - boot_draws_pp["diffusion_v3"]
    rng2 = np.random.default_rng(m474.SEED + 99)
    idx2 = rng2.integers(0, m, size=(m474.BOOTSTRAP, m))
    w_s2 = w_vec[idx2]
    indep_diff = boot_draws_pp["inkling_regmb"] - (
        100.0 * np.sum(col_means["diffusion_v3"][idx2] * w_s2, axis=1) / np.sum(w_s2, axis=1)
    )
    j_lo, j_hi = np.quantile(joint_diff, [0.025, 0.975])
    i_lo, i_hi = np.quantile(indep_diff, [0.025, 0.975])
    print(f"Paired Inkling - Diffusion: joint CI=[{j_lo:+.3f}, {j_hi:+.3f}], indep CI=[{i_lo:+.3f}, {i_hi:+.3f}]")

    # Build histogram bins for ECharts (arms and paired diff); clamp extremes into edge bins so all 10,000 draws count
    arm_bins_edges = np.linspace(-1.5, 3.5, 41)  # 40 bins, 0.125 pp each
    arm_hists = {}
    for arm in ARM_ORDER:
        clipped = np.clip(boot_draws_pp[arm], arm_bins_edges[0], arm_bins_edges[-1])
        counts, _ = np.histogram(clipped, bins=arm_bins_edges)
        arm_hists[arm] = [int(c) for c in counts]

    diff_edges = np.linspace(-2.0, 1.2, 33)  # 32 bins, 0.10 pp each
    joint_counts, _ = np.histogram(np.clip(joint_diff, diff_edges[0], diff_edges[-1]), bins=diff_edges)
    indep_counts, _ = np.histogram(np.clip(indep_diff, diff_edges[0], diff_edges[-1]), bins=diff_edges)

    # Verify sprites and build opponent cards
    sp_avail = {p.stem for p in SPRITE_DIR.glob("*.png")}
    it_avail = {p.stem for p in ITEM_DIR.glob("*.png")}

    opponents = []
    for oi, (tid, w, paste, sp_key) in enumerate(top50_rows):
        mons = parse_paste(paste)
        for mon in mons:
            assert mon["sp"] in sp_avail, f"Missing sprite: {mon['sp']}"
            if mon["it"]:
                assert f"item-{mon['it']}" in it_avail, f"Missing item: {mon['it']}"
        split = "val" if int(tid) in val_id_set else "train"
        d_map = {arm: round(float(col_means[arm][oi] * 100.0), 3) for arm in ARM_ORDER}
        learned_vals = [d_map["diffusion_v3"], d_map["ling_regmb"], d_map["inkling_regmb"]]
        opponents.append(
            {
                "idx": oi,
                "team_id": int(tid),
                "weight": int(round(w)),
                "split": split,
                "label": short_species_label(mons),
                "mons": mons,
                "base_wr": round(float(base_wr[oi] * 100.0), 2),
                "deltas": d_map,
                "spread": round(max(learned_vals) - min(learned_vals), 3),
                "mean_learned": round(float(np.mean(learned_vals)), 3),
            }
        )

    val_count = sum(1 for o in opponents if o["split"] == "val")
    print(f"Opponents split check: {len(opponents) - val_count} train, {val_count} val")

    # Pick 4 contrasting real spotlight opponents for Variant 1's 4-seat starter table:
    # 1) Biggest Diffusion v3 advantage over Inkling
    # 2) Biggest Inkling 2 Mini advantage over Diffusion v3
    # 3) Biggest Ling 3.0 Flash VL advantage (distinct from #1 and #2)
    # 4) Highest average gain across all three learned models (distinct from #1-#3)
    chosen: list[int] = []
    cand1 = max(opponents, key=lambda o: o["deltas"]["diffusion_v3"] - o["deltas"]["inkling_regmb"])
    chosen.append(cand1["idx"])
    cand2 = max(
        [o for o in opponents if o["idx"] not in chosen],
        key=lambda o: o["deltas"]["inkling_regmb"] - o["deltas"]["diffusion_v3"],
    )
    chosen.append(cand2["idx"])
    cand3 = max(
        [o for o in opponents if o["idx"] not in chosen],
        key=lambda o: o["deltas"]["ling_regmb"] - 0.5 * (o["deltas"]["diffusion_v3"] + o["deltas"]["inkling_regmb"]),
    )
    chosen.append(cand3["idx"])
    cand4 = max(
        [o for o in opponents if o["idx"] not in chosen],
        key=lambda o: o["mean_learned"],
    )
    chosen = [cand4["idx"], cand1["idx"], cand2["idx"], cand3["idx"]]
    print("Spotlight 4 opponents:")
    for c in chosen:
        o = opponents[c]
        print(f"  #{o['team_id']} ({o['label']}): Diff={o['deltas']['diffusion_v3']:+.2f}, Ling={o['deltas']['ling_regmb']:+.2f}, Ink={o['deltas']['inkling_regmb']:+.2f}, Rand={o['deltas']['random_fill']:+.2f}")

    # Top 8 swing opponents for Variant 3's tactile mixing channels
    top8_swing = [
        o["idx"]
        for o in sorted(
            opponents,
            key=lambda o: abs(o["deltas"]["diffusion_v3"] - o["deltas"]["inkling_regmb"]) + abs(o["mean_learned"]) * 0.5,
            reverse=True,
        )[:8]
    ]

    # Pre-built sample bootstrap draws (real draws from seed=474) so "Replay" & first load show exact real draws
    sample_draws = [idx[k].tolist() for k in range(12)]

    # Build 5 unmasked starting teams summary (6 sprites + items) for optional context inspection
    unmasked_teams = []
    for si, sh in enumerate(start_hashes):
        paste = ds["teams_by_hash"][sh]["canon_paste"]
        mons = parse_paste(paste)
        unmasked_teams.append(
            {
                "idx": si + 1,
                "label": short_species_label(mons),
                "mons": mons,
                "fp_wr": round(100.0 * fp_scores[sh]["top50"]["wr"], 2),
            }
        )

    payload = {
        "meta": {
            "source_results": "~/vgc-data/mask_lab_foul_play_474/results.json",
            "source_db": "~/vgc-data/matchup_regmb.sqlite",
            "source_split": "code/docs/opponent-split.json",
            "git_commit": res.get("git_commit", ""),
            "policy_id": 10,
            "n_tasks": n_tasks,
            "n_opponents": m,
            "total_weight": int(round(float(np.sum(w_vec)))),
            "n_boot": m474.BOOTSTRAP,
            "seed": m474.SEED,
            "unmasked_mean_pct": round(100.0 * res["scorers"]["foul_play_det_top50"]["unmasked_starts_mean"], 2),
        },
        "arm_order": ARM_ORDER,
        "arms": {
            arm: {
                **ARM_META[arm],
                "net_delta_pp": round(float(fp_res[arm]["net_delta_vs_orig_pp"]), 2),
                "opp_ci95_pp": [round(float(x), 2) for x in fp_res[arm]["net_delta_opp_panel_ci95_pp"]],
                "tasks_ci95_pp": [round(float(x), 2) for x in fp_res[arm]["net_delta_vs_orig_ci95_pp"]],
                "legal_scored": int(fp_res[arm]["legal_scored"]),
                "legal_showdown": int(fp_res[arm]["legal_showdown"]),
            }
            for arm in ARM_ORDER
        },
        "paired_ink_diff": {
            "obs_pp": round(
                float(fp_res["inkling_regmb"]["net_delta_vs_orig_pp"] - fp_res["diffusion_v3"]["net_delta_vs_orig_pp"]),
                2,
            ),
            "joint_ci95_pp": [round(float(j_lo), 2), round(float(j_hi), 2)],
            "indep_ci95_pp": [round(float(i_lo), 2), round(float(i_hi), 2)],
            "edges": [round(float(x), 3) for x in diff_edges],
            "joint_counts": [int(c) for c in joint_counts],
            "indep_counts": [int(c) for c in indep_counts],
        },
        "arm_hists": {
            "edges": [round(float(x), 3) for x in arm_bins_edges],
            "counts": arm_hists,
        },
        "opponents": opponents,
        "spotlight_4": chosen,
        "top8_swing": top8_swing,
        "sample_draws": sample_draws,
        "unmasked_teams": unmasked_teams,
    }

    OUT_JS.write_text("window.BOOTSTRAP_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n")
    print(f"Wrote {OUT_JS} ({OUT_JS.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
