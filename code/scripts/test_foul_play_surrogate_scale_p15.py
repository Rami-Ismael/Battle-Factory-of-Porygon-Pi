#!/usr/bin/env python3
"""Unit tests for `foul_play_surrogate_scale_p15.py` and `foul_play_surrogates.score_pastes`."""
from __future__ import annotations

import copy
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
sys.path.insert(0, str(CODE / "scripts"))

import foul_play_matchup_predictor as MP
import foul_play_surrogate_scale_p15 as SP
import foul_play_surrogate_validation as FSV
import foul_play_surrogates as SR
import heldout as HO
import matchup_db as MDB
import rust_matchup_runner as R
from test_foul_play_surrogates import make_synthetic_dataset


def _team_to_paste(team: list[dict]) -> str:
    blocks = []
    for slot in team:
        lines = [f"{slot['species']} @ {slot['item']}", f"Ability: {slot['ability']}", "Level: 50"]
        ev_parts = [f"{v} {k}" for k, v in (slot.get("evs") or {}).items() if v]
        if ev_parts:
            lines.append("EVs: " + " / ".join(ev_parts))
        lines.append(f"{slot['nature']} Nature")
        for mv in slot["moves"]:
            lines.append(f"- {mv}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _ev_variant(team: list[dict], *, shift: int = 4) -> list[dict]:
    """Produce a distinct team with identical 48 non-Stat-Point fields (same grid_hash, different canon_hash)."""
    cp = copy.deepcopy(team)
    evs = dict(cp[0].get("evs") or {})
    evs["HP"] = int(evs.get("HP", 0)) + shift
    cp[0]["evs"] = evs
    return cp


def _insert_team(con, team: list[dict], *, origin: str = "synthetic") -> int:
    paste = _team_to_paste(team)
    tid, _ = MDB.add_team(con, paste, origin, validator=lambda _p: None)
    return int(tid)


def _seed_policy_row(con, policy_id: int, row_policy: str, simulator: str = "sim:test") -> None:
    con.execute(
        "INSERT INTO policy (policy_id, format_id, row_policy, col_policy, simulator, note) VALUES (?, ?, ?, ?, ?, ?)",
        (policy_id, MDB.FORMAT, row_policy, row_policy, simulator, "{}"),
    )


def _record_wr_pattern(con, policy_id: int, tid: int, opp_ids: list[int], wins_per_opp: list[int], *, per_opp: int = 1, turns: int | None = None) -> None:
    rows = []
    for oid, w_count in zip(opp_ids, wins_per_opp, strict=True):
        losses = per_opp - w_count
        if turns is None:
            rows.append((tid, oid, w_count, losses, 0))
        else:
            rows.append((tid, oid, w_count, losses, 0, float(turns) * per_opp, per_opp))
    MDB.record(con, policy_id, rows, note="test")


class TestScorePastes(unittest.TestCase):
    def test_score_pastes_deepsets_and_ridge_bc_forwarding(self):
        team_ids, teams, wr49, turns49 = make_synthetic_dataset(30, seed=419)
        tlist = [teams[t] for t in team_ids]
        y_wr = np.array([wr49[t] for t in team_ids], dtype=np.float64)
        y_tu = np.array([turns49[t] for t in team_ids], dtype=np.float64)
        bc = np.clip(y_wr + np.linspace(-0.04, 0.04, len(tlist)), 0.05, 0.95)

        pastes = [_team_to_paste(t) for t in tlist[:6]]
        # Reordered slots must produce identical score_pastes output
        shuf_pastes = [_team_to_paste(list(reversed(t))) for t in tlist[:6]]

        ds = SR.DeepSetsSurrogate.fit(tlist, y_wr, y_tu, seed=419, n_members=2, max_epochs=20, patience=8, use_bc=False)
        pw_ds, sd_ds = SR.score_pastes(ds, pastes)
        pw_ds_shuf, _ = SR.score_pastes(ds, shuf_pastes)
        self.assertEqual(pw_ds.shape, (6,))
        self.assertEqual(sd_ds.shape, (6,))
        self.assertTrue(np.all(np.isfinite(pw_ds)) and np.all((pw_ds >= 0.0) & (pw_ds <= 1.0)))
        self.assertTrue(np.all(np.isfinite(sd_ds)) and np.all(sd_ds >= 0.0))
        self.assertLess(float(np.max(np.abs(pw_ds - pw_ds_shuf))), 1e-6)

        ridge_bc = SR.SpeciesBoundRidgeSurrogate.fit(
            tlist, y_wr, y_tu, bc_wr=bc, use_bc=True, min_pair=2, min_bound=2, min_sp_species=2
        )
        bc_sub = bc[:6]
        pw_hi, sd_hi = SR.score_pastes(
            ridge_bc, pastes, bc_wr=bc_sub, bc_battles=np.full(6, 490.0), bc_opponents=np.full(6, 49.0)
        )
        pw_lo, sd_lo = SR.score_pastes(
            ridge_bc, pastes, bc_wr=bc_sub, bc_battles=np.full(6, 49.0), bc_opponents=np.full(6, 49.0)
        )
        np.testing.assert_allclose(pw_hi, pw_lo, atol=1e-12)
        self.assertTrue(np.all(sd_lo >= sd_hi))
        # At least when bc slope != 0, fewer battles must strictly widen predictive uncertainty
        if abs(float(ridge_bc.wr_head.w_unpen[1])) > 1e-6:
            self.assertTrue(np.all(sd_lo > sd_hi))


class TestScaleP15Pipeline(unittest.TestCase):
    def _build_temp_db(self, tmp: Path):
        con = MDB.connect(tmp / "test_regmb.sqlite")
        MP.ensure_predictor_schema(con)
        _seed_policy_row(con, 8, "bc_test:slots-shuffled")
        _seed_policy_row(con, 15, "p15_test:slots-shuffled")
        con.commit()
        return con

    def test_collect_exclusions_fail_closed_and_select_expanded_panel(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            con = self._build_temp_db(tmp)
            try:
                # 1) Fail-closed check when required exclusion files are absent
                with self.assertRaises(FileNotFoundError):
                    SP.collect_benchmark_exclusions(
                        con,
                        mask_lab_json=tmp / "missing_ml.json",
                        olmo_bench_json=tmp / "missing_521.json",
                        olmo_csv=tmp / "missing_522.csv",
                        excluded_json=tmp / "missing_ex.json",
                        require_files=True,
                    )

                # Build synthetic teams: 4 top50, 2 p15 pilot, 1 p13 pilot, 2 clean vgcpastes,
                # 1 vgcpastes EV variant of p15, 1 #522 team + 1 stratified EV variant of #522,
                # plus 8 clean stratified teams (2 per BC win-rate band).
                _, teams_map, _, _ = make_synthetic_dataset(26, seed=709)
                raw_teams = list(teams_map.values())

                top50_ids = [_insert_team(con, raw_teams[i], origin="top50") for i in range(4)]
                for i, tid in enumerate(top50_ids):
                    con.execute(
                        "INSERT INTO team_set (set_name, team_id, weight) VALUES ('top50', ?, ?)",
                        (tid, float(4 - i)),
                    )

                p15_ids = [_insert_team(con, raw_teams[4], origin="corpus"), _insert_team(con, raw_teams[5], origin="corpus")]
                p13_ids = [_insert_team(con, raw_teams[6], origin="corpus")]

                vgcp_clean_1 = _insert_team(con, raw_teams[7], origin="vgcpastes")
                vgcp_clean_2 = _insert_team(con, raw_teams[8], origin="vgcpastes")
                vgcp_ev_dup = _insert_team(con, _ev_variant(raw_teams[4]), origin="vgcpastes")

                olmo_522_tid = _insert_team(con, raw_teams[9], origin="corpus")
                olmo_522_ev_dup = _insert_team(con, _ev_variant(raw_teams[9]), origin="corpus")

                # 2 teams per BC band: wins out of 4 opponents -> 0/4 (0.0), 1/4 (~0.3), 2/4 (~0.5), 3/4 (~0.8)
                band_wins = {
                    "lt_025": [0, 0, 0, 0],
                    "025_040": [0, 1, 0, 0],  # weighted score = 3/10 = 0.30
                    "040_055": [1, 0, 0, 1],  # weighted score = 5/10 = 0.50
                    "ge_055": [1, 1, 1, 0],   # weighted score = 9/10 = 0.90
                }
                strat_ids_by_band: dict[str, list[int]] = {b: [] for b in SP.BAND_NAMES}
                cursor = 10
                for band in SP.BAND_NAMES:
                    for _ in range(2):
                        tid = _insert_team(con, raw_teams[cursor], origin="corpus")
                        cursor += 1
                        strat_ids_by_band[band].append(tid)
                        _record_wr_pattern(con, 8, tid, top50_ids, band_wins[band], per_opp=1)

                # Give BC policy_id=8 coverage to vgcpastes, pilots, and #522 teams too
                for tid in (vgcp_clean_1, vgcp_clean_2, vgcp_ev_dup, olmo_522_tid, olmo_522_ev_dup, *p15_ids, *p13_ids):
                    _record_wr_pattern(con, 8, tid, top50_ids, [1, 1, 0, 0], per_opp=1)
                con.commit()

                # Write pilot dirs + exclusion files (including #522 CSV)
                p15_dir = tmp / "p15"
                p13_dir = tmp / "p13"
                p15_dir.mkdir()
                p13_dir.mkdir()
                (p15_dir / "pilot_teams.json").write_text(json.dumps({"team_ids": p15_ids}))
                (p13_dir / "pilot_teams.json").write_text(json.dumps({"team_ids": p13_ids}))

                ml_json = tmp / "ml.json"
                ml_json.write_text(json.dumps({"starts": []}))
                b521_json = tmp / "521.json"
                b521_json.write_text(json.dumps({"probe_2a_completion": [], "probe_1a_ppl": {"regmb_control": []}}))
                ex_json = tmp / "ex.json"
                ex_json.write_text(json.dumps({"top50": [], "ranks51_100": []}))
                csv_522 = tmp / "522.csv"
                with csv_522.open("w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=["format", "team_id", "canon_hash"])
                    w.writeheader()
                    paste_522 = con.execute("SELECT paste FROM team WHERE team_id = ?", (olmo_522_tid,)).fetchone()[0]
                    w.writerow({
                        "format": FSV.REGMB_FORMAT,
                        "team_id": str(olmo_522_tid),
                        "canon_hash": MDB.canon_hash(MDB.canonical_paste(paste_522)),
                    })

                out_panel = tmp / "expanded_panel.json"
                orig_collect = SP.collect_benchmark_exclusions

                def _collect_tmp(c, *, require_files: bool = False):
                    return orig_collect(
                        c,
                        mask_lab_json=ml_json,
                        olmo_bench_json=b521_json,
                        olmo_csv=csv_522,
                        excluded_json=ex_json,
                        require_files=require_files,
                    )

                with (
                    mock.patch.object(HO, "identities", return_value=set()),
                    mock.patch.object(HO, "team_ids", return_value=set()),
                    mock.patch.object(SP, "collect_benchmark_exclusions", side_effect=_collect_tmp),
                ):
                    panel = SP.select_expanded_panel(
                        con,
                        per_band=2,
                        seed=709,
                        pilot_dir=p15_dir,
                        extra_pilot_dir=p13_dir,
                        out_path=out_panel,
                        require_files=True,
                    )

                self.assertTrue(out_panel.exists())
                # Clean vgcpastes selected; pilot 48-field EV variant excluded
                self.assertEqual(sorted(panel["vgcpastes_clean"]), sorted([vgcp_clean_1, vgcp_clean_2]))
                self.assertNotIn(vgcp_ev_dup, panel["vgcpastes_clean"])
                # #522 team AND its 48-field EV variant excluded from stratified selection
                self.assertNotIn(olmo_522_tid, panel["stratified_all"])
                self.assertNotIn(olmo_522_ev_dup, panel["stratified_all"])
                # Each band picked its 2 clean teams
                for band in SP.BAND_NAMES:
                    self.assertEqual(sorted(panel["stratified_by_band"][band]), sorted(strat_ids_by_band[band]))
            finally:
                con.close()

    def test_battle_expanded_panel_readonly_policy_check_and_restore(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            con = MDB.connect(tmp / "battle_test.sqlite")
            try:
                _, teams_map, _, _ = make_synthetic_dataset(6, seed=17)
                raw = list(teams_map.values())
                top50_ids = [_insert_team(con, raw[i], origin="top50") for i in range(2)]
                for tid in top50_ids:
                    con.execute("INSERT INTO team_set (set_name, team_id, weight) VALUES ('top50', ?, 1.0)", (tid,))
                target_ids = [_insert_team(con, raw[2], origin="vgcpastes"), _insert_team(con, raw[3], origin="corpus")]
                con.commit()

                panel_json = tmp / "panel.json"
                panel_json.write_text(json.dumps({"vgcpastes_clean": [target_ids[0]], "stratified_all": [target_ids[1]]}))

                fake_prov = {
                    "engine": "a" * 64,
                    "dex": "b" * 64,
                    "spreads": "c" * 64,
                    "agent": "d" * 64,
                    "runtime": "e" * 64,
                }
                orig_bin = R.BIN
                orig_env = os.environ.get("RUST_ENGINE_BIN")
                fake_bin = tmp / "fake_engine_bin"
                fake_bin.write_text("stub")

                # 1) Refuses when policy_id=15 row does not exist — and inserts ZERO stray rows into `policy`
                with (
                    mock.patch.object(R.RustMatchupRunner, "preflight", return_value=fake_prov),
                    mock.patch.object(R, "check_agent_reads_lazy_expand", return_value=None),
                ):
                    with self.assertRaises(RuntimeError) as ctx:
                        SP.battle_expanded_panel(
                            con,
                            panel_json=panel_json,
                            slice_name="all",
                            engine_bin=fake_bin,
                            evidence_dir=tmp / "ev1",
                        )
                    self.assertIn("expected 15", str(ctx.exception))
                    self.assertEqual(con.execute("SELECT COUNT(*) FROM policy").fetchone()[0], 0)
                    self.assertEqual(R.BIN, orig_bin)
                    self.assertEqual(os.environ.get("RUST_ENGINE_BIN"), orig_env)

                # 2) Seed the exact policy_id=15 row computed by R.policy_strings and verify chunked M.ensure call
                with mock.patch.object(R, "check_agent_reads_lazy_expand", return_value=None):
                    row_p, sim_p = R.policy_strings(
                        "rust_foulplay_det",
                        10000,
                        1,
                        fake_prov,
                        preview_iterations=None,
                        preview_leads_first=True,
                        preview_lead_iters=2500,
                        preview_back_iters=500,
                        lazy_expand=True,
                    )
                _seed_policy_row(con, 15, row_p, simulator=sim_p)
                con.commit()

                seen_chunks: list[list[int]] = []

                def _fake_ensure(_con, pid, rows, cols, **_kw):
                    self.assertEqual(pid, 15)
                    self.assertEqual(cols, sorted(top50_ids))
                    seen_chunks.append(list(rows))
                    return len(rows) * len(cols)

                with (
                    mock.patch.object(R.RustMatchupRunner, "preflight", return_value=fake_prov),
                    mock.patch.object(R, "check_agent_reads_lazy_expand", return_value=None),
                    mock.patch.object(MDB, "ensure", side_effect=_fake_ensure),
                ):
                    res = SP.battle_expanded_panel(
                        con,
                        panel_json=panel_json,
                        slice_name="all",
                        chunk_size=1,
                        engine_bin=fake_bin,
                        evidence_dir=tmp / "ev2",
                    )

                self.assertEqual(res["policy_id"], 15)
                self.assertEqual(res["target_teams"], 2)
                self.assertEqual(res["battles_run"], 4)
                self.assertEqual(seen_chunks, [[target_ids[0]], [target_ids[1]]])
                self.assertEqual(R.BIN, orig_bin)
                self.assertEqual(os.environ.get("RUST_ENGINE_BIN"), orig_env)
            finally:
                con.close()

    def test_load_sql_only_panel_reads_real_cell_turns_and_checks_coverage(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            con = self._build_temp_db(tmp)
            try:
                _, teams_map, _, _ = make_synthetic_dataset(6, seed=29)
                raw = list(teams_map.values())
                opp_ids = [_insert_team(con, raw[i], origin="top50") for i in range(2)]
                top50 = {opp_ids[0]: 3.0, opp_ids[1]: 1.0}
                t_with_turns = _insert_team(con, raw[2], origin="corpus")
                t_no_turns = _insert_team(con, raw[3], origin="corpus")
                t_missing_bc = _insert_team(con, raw[4], origin="corpus")

                # Record real turns (6 and 10 -> weighted mean = (3*6 + 1*10)/4 = 7.0)
                MDB.record(
                    con,
                    15,
                    [(t_with_turns, opp_ids[0], 1, 0, 0, 6.0, 1), (t_with_turns, opp_ids[1], 0, 1, 0, 10.0, 1)],
                    note="turns_test",
                )
                _record_wr_pattern(con, 8, t_with_turns, opp_ids, [1, 0], per_opp=1)

                # Team with p15 & BC battles, but no recorded turns -> NaN (never fabricated 8.8!)
                _record_wr_pattern(con, 15, t_no_turns, opp_ids, [0, 1], per_opp=1, turns=None)
                _record_wr_pattern(con, 8, t_no_turns, opp_ids, [1, 1], per_opp=1)

                # Team with p15 battles but missing BC coverage -> raises
                _record_wr_pattern(con, 15, t_missing_bc, opp_ids, [1, 1], per_opp=1, turns=9)
                con.commit()

                loaded = SP._load_sql_only_panel(con, [t_with_turns, t_no_turns], top50, policy_id=15)
                self.assertAlmostEqual(loaded["wr49"][t_with_turns], 0.75, places=6)
                self.assertAlmostEqual(loaded["turns49"][t_with_turns], 7.0, places=6)
                self.assertTrue(np.isnan(loaded["turns49"][t_no_turns]))
                self.assertAlmostEqual(loaded["bc_wr49"][t_with_turns], 0.75, places=6)

                with self.assertRaises(RuntimeError) as ctx:
                    SP._load_sql_only_panel(con, [t_with_turns, t_missing_bc], top50, policy_id=15)
                self.assertIn("policy_id=8", str(ctx.exception))
            finally:
                con.close()

    def test_register_expanded_surrogate_guards_overwrite_and_missing_oof(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            con = self._build_temp_db(tmp)
            try:
                # 1) Pre-existing predictor + overwrite=False fails BEFORE touching disk
                pred_name = "test_existing_surrogate_v2"
                MP.write_corpus_predictions(
                    con,
                    {
                        "predictor_name": pred_name,
                        "model_family": "species_bound_ridge",
                        "target_policy_id": 15,
                        "input_policy_id": None,
                        "opponent_set": "top50_weighted_49",
                        "training_n": 100,
                        "training_source": "test",
                        "oof_rmse": 0.07,
                        "deploy_1b_rmse": 0.07,
                        "sigma_resid": 0.07,
                        "sigma_true_resid": 0.05,
                        "fp_2b_noise_sd": 0.04,
                        "lam_single": 10.0,
                        "lam_pair": 30.0,
                        "intercept": 0.5,
                        "bc_slope": 0.0,
                        "n_features": 10,
                        "git_commit": "test",
                        "metadata": {},
                    },
                    [],
                    held_ids=set(),
                    overwrite=False,
                )
                sentinel = tmp / "out" / "models" / pred_name / "sentinel.txt"
                sentinel.parent.mkdir(parents=True)
                sentinel.write_text("do-not-clobber")

                with self.assertRaises(ValueError):
                    SP.register_expanded_surrogate(
                        con,
                        arm_id="surr_ridge_species_bound",
                        predictor_name=pred_name,
                        panel_json=tmp / "unused_panel.json",
                        out_dir=tmp / "out",
                        score_corpus=False,
                        overwrite=False,
                    )
                self.assertEqual(sentinel.read_text(), "do-not-clobber")

                # 2) Non-ridge arm without scaling_results.json raises instead of recording oof_rmse=0.0
                synth_ids, teams_map, wr49, turns49 = make_synthetic_dataset(20, seed=419)
                tlist = [teams_map[sid] for sid in synth_ids]
                opp_ids = [_insert_team(con, tlist[i], origin="top50") for i in range(2)]
                top50 = {opp_ids[0]: 1.0, opp_ids[1]: 1.0}
                panel_ids = [_insert_team(con, tlist[2 + i], origin="corpus") for i in range(16)]
                pastes = {t: con.execute("SELECT paste FROM team WHERE team_id=?", (t,)).fetchone()[0] for t in panel_ids}
                ghashes = {t: con.execute("SELECT grid_hash FROM team WHERE team_id=?", (t,)).fetchone()[0] for t in panel_ids}
                parsed = {t: MP._parse_paste(p) for t, p in pastes.items()}
                wrs = {t: float(wr49[synth_ids[2 + i]]) for i, t in enumerate(panel_ids)}
                tus = {t: float(turns49[synth_ids[2 + i]]) for i, t in enumerate(panel_ids)}
                bcs = {t: float(np.clip(wr49[synth_ids[2 + i]], 0.1, 0.9)) for i, t in enumerate(panel_ids)}

                def _slice_dict(ids: list[int]) -> dict:
                    return {
                        "team_ids": ids,
                        "pastes": {t: pastes[t] for t in ids},
                        "teams": {t: parsed[t] for t in ids},
                        "grid_hashes": {t: ghashes[t] for t in ids},
                        "wr49": {t: wrs[t] for t in ids},
                        "turns49": {t: tus[t] for t in ids},
                        "bc_wr49": {t: bcs[t] for t in ids},
                        "top50_weights": top50,
                        "battle_noise_floor": {"wr49_noise_var": 0.0015},
                    }

                p15_mock = _slice_dict(panel_ids[:4])
                p13_mock = _slice_dict(panel_ids[4:8])
                vgcp_mock = _slice_dict(panel_ids[8:12])
                strat_mock = _slice_dict(panel_ids[12:16])

                panel_json = tmp / "panel_reg.json"
                panel_json.write_text(json.dumps({
                    "vgcpastes_clean": panel_ids[8:12],
                    "stratified_all": panel_ids[12:16],
                }))
                out_dir = tmp / "reg_out"
                out_dir.mkdir()

                with (
                    mock.patch.object(FSV, "load_pilot_panel", side_effect=[p15_mock, p13_mock]),
                    mock.patch.object(SP, "_load_sql_only_panel", side_effect=[vgcp_mock, strat_mock]),
                    mock.patch.object(FSV, "check_contamination", return_value={"passed": True}),
                    mock.patch.object(
                        SP,
                        "_fit_any_arm",
                        side_effect=lambda arm, ts, w, tu, **_kw: SR.DeepSetsSurrogate.fit(
                            ts, w, tu, seed=419, n_members=2, max_epochs=8, patience=4, use_bc=False
                        ),
                    ),
                ):
                    with self.assertRaises(RuntimeError) as ctx:
                        SP.register_expanded_surrogate(
                            con,
                            arm_id="surr_deepsets_mlp",
                            predictor_name="test_ds_missing_oof",
                            panel_json=panel_json,
                            out_dir=out_dir,
                            score_corpus=False,
                            overwrite=True,
                        )
                    self.assertIn("Missing out-of-fold RMSE", str(ctx.exception))

                # 3) With scaling_results.json present, overwrite=True succeeds and preserves predictor_id
                orig_pid = int(
                    con.execute("SELECT predictor_id FROM team_score_predictor WHERE predictor_name = ?", (pred_name,)).fetchone()[0]
                )
                (out_dir / "scaling_results.json").write_text(
                    json.dumps({
                        "stages": {
                            "n6325_full_expanded": {
                                "arms": {
                                    "surr_deepsets_mlp": {
                                        "cv_p15": {"rmse": 0.0627},
                                        "cv_p15_deploy_1b": {"rmse": 0.0627},
                                    }
                                }
                            }
                        }
                    })
                )
                with (
                    mock.patch.object(FSV, "load_pilot_panel", side_effect=[p15_mock, p13_mock]),
                    mock.patch.object(SP, "_load_sql_only_panel", side_effect=[vgcp_mock, strat_mock]),
                    mock.patch.object(FSV, "check_contamination", return_value={"passed": True}),
                    mock.patch.object(HO, "team_ids", return_value=set()),
                    mock.patch.object(
                        SP,
                        "_fit_any_arm",
                        side_effect=lambda arm, ts, w, tu, **_kw: SR.DeepSetsSurrogate.fit(
                            ts, w, tu, seed=419, n_members=2, max_epochs=8, patience=4, use_bc=False
                        ),
                    ),
                ):
                    summary = SP.register_expanded_surrogate(
                        con,
                        arm_id="surr_deepsets_mlp",
                        predictor_name=pred_name,
                        panel_json=panel_json,
                        out_dir=out_dir,
                        score_corpus=False,
                        overwrite=True,
                    )
                self.assertEqual(summary["predictor_id"], orig_pid)
                self.assertAlmostEqual(summary["oof_rmse"], 0.0627, places=4)
                loaded_model, stamp = SR.load_surrogate(Path(summary["model_artifact_dir"]))
                self.assertIsInstance(loaded_model, SR.DeepSetsSurrogate)
                self.assertEqual(stamp["evaluation_function"], pred_name)
            finally:
                con.close()

    def test_write_scaling_figures_uses_dynamic_reference_and_oracle_floor(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            stages = {}
            arm_ids = [
                "surr_ridge_bag49",
                "surr_ridge_species_bound",
                "surr_xgb_species_bound",
                "surr_deepsets_mlp",
                "surr_ridge_bag49_bc",
                "surr_ridge_species_bound_bc",
                "surr_xgb_species_bound_bc",
                "surr_deepsets_mlp_bc",
            ]
            for sid, label in (
                ("n500_p15_only", "500 p15"),
                ("n6325_full_expanded", "6,322 full"),
            ):
                stages[sid] = {
                    "label": label,
                    "arms": {
                        a: {
                            "cv_p15": {"rmse": 0.070},
                            "ood_522_vs_p15": {"rmse": 0.095, "calibration": {"bias_pp": -0.5}},
                        }
                        for a in arm_ids
                    },
                }
            payload = {
                "stages": stages,
                "battle_noise_floor": {
                    "wr49_rmse_floor": 0.0391,
                    "olmo_522_p15_vs_p14_rmse": 0.0910,
                    "olmo_522_oracle_1b_rmse_floor": round(0.0910 / np.sqrt(2.0), 4),
                },
                "historical_p10_baseline_522": {"vs_p15": {"calibration": {"bias_pp": -22.6}}},
            }
            paths = SP.write_scaling_figures(payload, out_dir)
            self.assertEqual(len(paths), 2)
            ood_html = (out_dir / "5_scaling_ood_522.html").read_text()
            self.assertIn("0.0910", ood_html)
            self.assertIn(f"{0.0910 / np.sqrt(2.0):.4f}", ood_html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
