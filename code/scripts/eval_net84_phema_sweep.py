"""Evaluate No EMA (raw weights), Fixed 0.999 EMA, and post-hoc power-function EMA sweep on Net84 (issue #541).

From a single instrumented training run that saved periodic raw, fixed-0.999 EMA, and power-function EMA
snapshots (`train84.py foul_play_ridge_214k_edm2_diag`), this script reconstructs a sweep of post-hoc EMA
profiles and measures:
  1. Validation ELBO loss (tables off) on the Matched-214k validation split.
  2. Exact held-out fixed-order nats (tables off, species-first) on the canonical 1,024 held-out teams,
     with paired bootstrap 95% CIs against both Fixed 0.999 EMA and No EMA.
  3. First-try unconstrained legality, errors per team, copied share, per-rule violation shares (`rule_shares`),
     and species/line-up diversity across CFG guidance values (1.0, 2.0, 4.0).
  4. Optional epoch-trajectory comparison (e.g. epochs 20, 40, 60, 80) of No EMA vs Fixed 0.999 vs power-function EMA.

Usage:
    /tmp/vgc-pilot/.venv/bin/python code/scripts/eval_net84_phema_sweep.py \\
        stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_edm2_diag_cap80
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
SRC = CODE / "src"
sys.path.insert(0, "/tmp/vgc-pilot/src")
sys.path.insert(0, str(SRC))
import lossdown as L
sys.path.insert(0, str(SRC))
import asked_vs_got as X
import diffusion84 as M
import epoch_legality as EL
import nats_check as NC
import phema as PH
import train84 as TR
from checkpoints import load_checkpoint
from encode import NF, NSLOT, Vocab
from hps_generate import Validator

DEFAULT_SWEEP_STDS = (0.005, 0.010, 0.015, 0.025, 0.050, 0.075, 0.100, 0.150, 0.200)
DEFAULT_GUIDANCES = (1.0, 2.0, 4.0)
DEFAULT_TRAJ_EPOCHS = (20, 40, 60, 80)
DEFAULT_TRAJ_STDS = (0.050, 0.100)


def profile_code_id(kind: str, std: float | None = None) -> str:
    if kind == "no_ema":
        return "no_ema"
    if kind == "fixed_ema_0999":
        return "fixed_ema_0999"
    return f"phema_{round(float(std) * 1000):04d}"


def profile_reader_name(kind: str, std: float | None = None) -> str:
    if kind == "no_ema":
        return "No EMA (raw weights)"
    if kind == "fixed_ema_0999":
        return "Fixed 0.999 EMA (current default)"
    return f"Power-function EMA σ_rel {float(std):.3f}"


def diversity_from_rows(rows: np.ndarray) -> dict:
    """Species and line-up diversity stats from sampled 84-field rows [N, 84]."""
    n = len(rows)
    if n == 0:
        return dict(distinct_species=0, effective_species=0.0, distinct_lineups=0, lineup_unique_share=0.0, unique_teams_share=0.0)
    sp = rows[:, :M.STAT0].reshape(n, NSLOT, NF)[..., 0]
    counts = Counter(int(v) for v in sp.ravel() if int(v) != 0)
    total = sum(counts.values())
    ent = -sum((c / total) * math.log(c / total) for c in counts.values()) if total else 0.0
    lineups = {tuple(sorted(int(v) for v in row)) for row in sp}
    teams = {EL.team_key(row) for row in rows}
    return dict(
        distinct_species=len(counts),
        effective_species=round(math.exp(ent), 3) if total else 0.0,
        distinct_lineups=len(lineups),
        lineup_unique_share=round(len(lineups) / n, 4),
        unique_teams_share=round(len(teams) / n, 4),
    )


def evaluate_legality_cfg(
    model: M.Model84,
    validator: Validator,
    *,
    guidance: float,
    teams: int,
    known: set,
    ask: float = EL.ASK,
    seed: int = EL.SEED,
) -> dict:
    """Draw `teams` unconstrained (tables=False) teams at `guidance` and score legality, rules, and diversity."""
    t0 = time.perf_counter()
    device = next(model.nets[0][0].parameters()).device.type
    with torch.random.fork_rng(devices=[] if device == "cpu" else [0], device_type=device):
        rows = model.sample(teams, ask=ask, guidance=guidance, temperature=EL.TEMPERATURE, seed=seed, tables=False).cpu().numpy()
    reasons: Counter = Counter()
    rejected = 0
    err_count = 0
    for row in rows:
        err = validator(model.to_paste(row, repair=True)[0])
        if err is None:
            continue
        found = EL.errors(err)
        rejected += 1
        err_count += len(found)
        reasons.update({EL.kind(e) for e in found})
    illegal_share = rejected / len(rows)
    return dict(
        guidance=float(guidance),
        teams=len(rows),
        legal_share=round(1.0 - illegal_share, 6),
        illegal_share=round(illegal_share, 6),
        errors_per_team=round(err_count / len(rows), 4),
        copied_share=round(sum(EL.team_key(r) in known for r in rows) / len(rows), 6),
        rule_shares=EL.rule_shares(model, rows),
        rejection_reasons=[[r, n] for r, n in reasons.most_common(EL.TOP_REASONS)],
        diversity=diversity_from_rows(rows),
        seconds=round(time.perf_counter() - t0, 3),
    )


def summarize_nats_off(nats_arr: np.ndarray, types: list[str]) -> dict:
    """Summarize species-first tables-off per-team nats [B, 84] with per-field breakdown."""
    totals = nats_arr.sum(1)
    by_type = {}
    for ftype in NC.FIELD_TYPES:
        cols = [c for c, t in enumerate(types) if t == ftype]
        by_type[ftype] = dict(
            nats_per_team=float(nats_arr[:, cols].sum(1).mean()),
            columns=len(cols),
            nats_per_column=float(nats_arr[:, cols].mean()),
        )
    return dict(
        teams=len(totals),
        nats=float(totals.mean()),
        nats_median=float(np.median(totals)),
        nats_std=float(totals.std(ddof=1)) if len(totals) > 1 else 0.0,
        nats_per_field=float(totals.mean() / nats_arr.shape[1]),
        per_field=by_type,
    )


def load_model_shell(ckpt_path: Path):
    """Build an empty Model84 + metadata from a saved training checkpoint without reloading weights per profile."""
    ck = load_checkpoint(ckpt_path, map_location="cpu")
    V = Vocab.from_regulation(ck["regulation"])
    corpus = X.setup()[0]
    net_kw = ck["members"][0]["net_kw"]
    net = M.Net84(V, **net_kw).to(M.DEV).eval()
    model = M.Model84(V, corpus, [(net, net_kw)], ck.get("info") or {})
    return model, net, net_kw, ck.get("info") or {}


def collect_target_profiles(snap_dir: Path, target_epoch: int, target_step: int, sweep_stds: tuple[float, ...]):
    """Load raw + fixed-0.999 snapshots and reconstruct all post-hoc power-function EMA profiles at target_step."""
    profiles = []
    raw_sd, raw_rec = PH.load_named_snapshot(snap_dir, kind="raw_snapshot", epoch=target_epoch)
    profiles.append(dict(code="no_ema", reader=profile_reader_name("no_ema"), kind="no_ema",
                         std=0.0, epoch=target_epoch, step=int(raw_rec["step"]), sd=raw_sd, recon=None))
    fix_sd, fix_rec = PH.load_named_snapshot(snap_dir, kind="fixed_ema_snapshot", epoch=target_epoch)
    profiles.append(dict(code="fixed_ema_0999", reader=profile_reader_name("fixed_ema_0999"), kind="fixed_ema_0999",
                         std=round(1000.0 / max(target_step, 1), 6), epoch=target_epoch, step=int(fix_rec["step"]),
                         sd=fix_sd, recon=None))
    recon_sds, recon_diags = PH.reconstruct_state_dicts(snap_dir, target_step=target_step, target_stds=sweep_stds)
    for std in sweep_stds:
        profiles.append(dict(
            code=profile_code_id("phema", std),
            reader=profile_reader_name("phema", std),
            kind="phema",
            std=float(std),
            epoch=target_epoch,
            step=target_step,
            sd=recon_sds[float(std)],
            recon=recon_diags[float(std)],
        ))
    return profiles


def _evaluate_one_profile(
    prof: dict,
    *,
    model: M.Model84,
    net: M.Net84,
    validator: Validator,
    val_x: np.ndarray,
    val_w: np.ndarray,
    sw: torch.Tensor,
    nats_rows_dev: torch.Tensor,
    types: list[str],
    guidances: tuple[float, ...],
    legality_teams: int,
    known: set,
    check_second_route: bool = False,
) -> tuple[dict, np.ndarray]:
    t0 = time.perf_counter()
    net.load_state_dict(prof["sd"])
    net.eval()
    vloss = M.val_loss(net, model.tables, val_x, val_w, sw, table_loss=False)
    nats_arr, _, _ = NC.score_order(M, model, nats_rows_dev, M.ORDER, tables=False)
    nats_summary = summarize_nats_off(nats_arr, types)
    if check_second_route:
        k = min(NC.SUM_TEAMS, len(nats_rows_dev))
        second = NC.second_route_totals(M, model, nats_rows_dev[:k], M.ORDER, tables=False)
        err = NC.sum_check(nats_arr[:k], second)
        if err > NC.SUM_TOLERANCE:
            raise RuntimeError(f"nats_off second-route sum check failed: {err:.2e} > {NC.SUM_TOLERANCE:.0e}")
        nats_summary["second_route_sum_error"] = err
    cfg_rows = {}
    for g in guidances:
        cfg_rows[f"{g:g}"] = evaluate_legality_cfg(model, validator, guidance=g, teams=legality_teams, known=known)
    out = dict(
        code=prof["code"],
        reader=prof["reader"],
        kind=prof["kind"],
        std=prof["std"],
        epoch=prof["epoch"],
        step=prof["step"],
        reconstruction=prof["recon"],
        val_loss=float(vloss),
        nats_off=nats_summary,
        cfg_legality=cfg_rows,
        eval_seconds=round(time.perf_counter() - t0, 2),
    )
    g2 = cfg_rows.get("2", next(iter(cfg_rows.values())))
    print(f"  [{prof['code']:14s}] val_loss {vloss:.4f} · nats_off {nats_summary['nats']:.2f} · "
          f"legal@g2 {g2['legal_share']*100:.1f}% · errs {g2['errors_per_team']:.2f} · "
          f"eff_sp {g2['diversity']['effective_species']:.1f} ({out['eval_seconds']:.1f}s)", flush=True)
    return out, nats_arr.sum(1)


def _evaluate_trajectory(
    snap_dir: Path,
    *,
    model: M.Model84,
    net: M.Net84,
    validator: Validator,
    val_x: np.ndarray,
    val_w: np.ndarray,
    sw: torch.Tensor,
    known: set,
    traj_epochs: tuple[int, ...],
    traj_stds: tuple[float, ...],
    legality_teams: int,
) -> list[dict]:
    manifest = PH.load_manifest(snap_dir)
    avail = {int(r["epoch"]): int(r["step"]) for r in manifest["snapshots"] if r["kind"] == "raw_snapshot"}
    epochs = [e for e in traj_epochs if e in avail]
    rows = []
    for ep in epochs:
        step = avail[ep]
        profs = collect_target_profiles(snap_dir, ep, step, traj_stds)
        ep_res = dict(epoch=ep, step=step, profiles={})
        for prof in profs:
            net.load_state_dict(prof["sd"])
            net.eval()
            vloss = M.val_loss(net, model.tables, val_x, val_w, sw, table_loss=False)
            leg = evaluate_legality_cfg(model, validator, guidance=2.0, teams=legality_teams, known=known)
            ep_res["profiles"][prof["code"]] = dict(
                reader=prof["reader"], std=prof["std"], val_loss=float(vloss),
                legal_share=leg["legal_share"], illegal_share=leg["illegal_share"],
                errors_per_team=leg["errors_per_team"], copied_share=leg["copied_share"],
                rule_shares=leg["rule_shares"], diversity=leg["diversity"],
            )
        rows.append(ep_res)
        summary_str = " · ".join(f"{k}: vl={v['val_loss']:.4f}, leg={v['legal_share']*100:.1f}%" for k, v in ep_res["profiles"].items())
        print(f"  [traj ep {ep:2d}] {summary_str}", flush=True)
    return rows


def _attach_paired_comparisons(results: list[dict], totals_by_code: dict[str, np.ndarray]) -> None:
    for ref_code in ("fixed_ema_0999", "no_ema"):
        if ref_code not in totals_by_code:
            continue
        ref = totals_by_code[ref_code]
        for row in results:
            diff = totals_by_code[row["code"]] - ref
            row.setdefault("nats_off_vs", {})[ref_code] = NC.paired_bootstrap(diff)


def _best_phema_profile(results: list[dict]) -> dict | None:
    phema_rows = [r for r in results if r["kind"] == "phema"]
    if not phema_rows:
        return None
    return min(phema_rows, key=lambda r: r["nats_off"]["nats"])


def run_sweep(
    checkpoint: str,
    *,
    snap_dir: Path | None = None,
    out_path: Path | None = None,
    table_path: Path = TR.FOUL_PLAY_RIDGE_214K,
    target_epoch: int | None = None,
    sweep_stds: tuple[float, ...] = DEFAULT_SWEEP_STDS,
    guidances: tuple[float, ...] = DEFAULT_GUIDANCES,
    nats_teams: int = NC.TEAMS,
    legality_teams: int = NC.LEGALITY_TEAMS,
    traj_epochs: tuple[int, ...] = DEFAULT_TRAJ_EPOCHS,
    traj_legality_teams: int = 64,
    save_best_ckpt: Path | None = None,
) -> dict:
    ckpt_path = L.CK / f"{checkpoint}.pt"
    snap_dir = snap_dir or (L.CK / f"{checkpoint}_phema")
    out_path = out_path or (X.RES / f"{checkpoint}_phema_sweep.json")
    manifest = PH.load_manifest(snap_dir)
    raw_epochs = sorted({int(r["epoch"]): int(r["step"]) for r in manifest["snapshots"] if r["kind"] == "raw_snapshot"}.items())
    if not raw_epochs:
        raise FileNotFoundError(f"no raw_snapshot entries in {snap_dir}")
    if target_epoch is None:
        target_epoch, target_step = raw_epochs[-1]
    else:
        by_ep = dict(raw_epochs)
        if target_epoch not in by_ep:
            raise ValueError(f"epoch {target_epoch} not found in {snap_dir} (available: {sorted(by_ep)})")
        target_step = by_ep[target_epoch]

    model, net, net_kw, info = load_model_shell(ckpt_path)
    d = TR.load(table_path)
    has = ~np.isnan(d["all_W"])
    tr_mask, va_mask = (~d["all_val"]) & has, d["all_val"] & has
    val_x, val_w = d["all_X"][va_mask], d["all_W"][va_mask]
    known = EL.team_keys(d["all_X"][tr_mask])
    sw = M.sched84(info.get("sched", M.LINEAR_SCHED)).to(M.DEV)

    picked, teams_info = NC.held_out_teams(TR, count=nats_teams)
    held_out = NC.held_out_check(info, picked, TR.DATA.parent)
    if held_out["status"] == "LEAK":
        raise SystemExit(f"{checkpoint}: held-out leak detected ({held_out['why']})")
    nats_rows_dev = torch.as_tensor(picked, device=M.DEV)
    types = NC.column_types(M)

    print(f"[phema_sweep] {checkpoint} @ epoch {target_epoch} (step {target_step}), "
          f"nats_teams={len(picked)}, legality_teams={legality_teams}, guidances={guidances}", flush=True)
    profiles = collect_target_profiles(snap_dir, target_epoch, target_step, sweep_stds)
    results = []
    totals_by_code: dict[str, np.ndarray] = {}
    validator = Validator()
    try:
        for idx, prof in enumerate(profiles):
            row, per_team = _evaluate_one_profile(
                prof, model=model, net=net, validator=validator, val_x=val_x, val_w=val_w, sw=sw,
                nats_rows_dev=nats_rows_dev, types=types, guidances=guidances,
                legality_teams=legality_teams, known=known, check_second_route=(idx == 0),
            )
            results.append(row)
            totals_by_code[prof["code"]] = per_team
        trajectory = _evaluate_trajectory(
            snap_dir, model=model, net=net, validator=validator, val_x=val_x, val_w=val_w, sw=sw,
            known=known, traj_epochs=traj_epochs, traj_stds=DEFAULT_TRAJ_STDS, legality_teams=traj_legality_teams,
        ) if traj_epochs else []
    finally:
        validator.close()

    _attach_paired_comparisons(results, totals_by_code)
    best = _best_phema_profile(results)
    if save_best_ckpt is not None and best is not None:
        best_sd = next(p["sd"] for p in profiles if p["code"] == best["code"])
        net.load_state_dict(best_sd)
        best_info = dict(info, phema_profile=best["code"], phema_std=best["std"], phema_epoch=target_epoch, phema_step=target_step)
        M.Model84(model.V, X.setup()[0], [(net, net_kw)], best_info).save(save_best_ckpt)

    payload = dict(
        checkpoint=checkpoint,
        target_epoch=target_epoch,
        target_step=target_step,
        tracked_stds=manifest.get("stds"),
        sweep_stds=list(sweep_stds),
        guidances=list(guidances),
        legality_teams=legality_teams,
        teams=teams_info,
        held_out=held_out,
        profiles=results,
        best_phema=best["code"] if best else None,
        trajectory=trajectory,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(out_path)
    print(f"[phema_sweep] wrote {out_path}", flush=True)
    return payload


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", help="checkpoint stem in lossdown.CK (without .pt)")
    p.add_argument("--snap-dir", type=Path, default=None, help="override power-function EMA snapshot folder")
    p.add_argument("--out", type=Path, default=None, help="override output JSON path")
    p.add_argument("--target-epoch", type=int, default=None, help="epoch at which to reconstruct EMA sweep (default: last saved)")
    p.add_argument("--stds", type=str, default=",".join(f"{s:g}" for s in DEFAULT_SWEEP_STDS),
                   help="comma-separated target sigma_rel values")
    p.add_argument("--guidances", type=str, default="1.0,2.0,4.0", help="comma-separated CFG guidance values")
    p.add_argument("--nats-teams", type=int, default=NC.TEAMS, help="held-out teams for exact fixed-order nats (default 1024)")
    p.add_argument("--legality-teams", type=int, default=NC.LEGALITY_TEAMS, help="teams per EMA x CFG legality cell (default 256)")
    p.add_argument("--traj-epochs", type=str, default="20,40,60,80", help="comma-separated epochs for trajectory check (empty to skip)")
    p.add_argument("--traj-legality-teams", type=int, default=64, help="teams per trajectory legality cell (default 64)")
    p.add_argument("--save-best-ckpt", type=Path, default=None, help="optional path to save best post-hoc EMA checkpoint")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    sweep_stds = tuple(float(s) for s in args.stds.split(",") if s.strip())
    guidances = tuple(float(g) for g in args.guidances.split(",") if g.strip())
    traj_epochs = tuple(int(e) for e in args.traj_epochs.split(",") if e.strip())
    run_sweep(
        args.checkpoint,
        snap_dir=args.snap_dir,
        out_path=args.out,
        target_epoch=args.target_epoch,
        sweep_stds=sweep_stds,
        guidances=guidances,
        nats_teams=args.nats_teams,
        legality_teams=args.legality_teams,
        traj_epochs=traj_epochs,
        traj_legality_teams=args.traj_legality_teams,
        save_best_ckpt=args.save_best_ckpt,
    )


if __name__ == "__main__":
    main()
