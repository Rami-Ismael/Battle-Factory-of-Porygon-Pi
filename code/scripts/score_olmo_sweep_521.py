"""Build the frozen #521 benchmark, run CPU preflight probes, and score raw checkpoint outputs.

Runs local Showdown validation (`gen9vgc2024regf` + `gen9championsvgc2026regmb`),
all 17 `#467 RULES`, `predictor_team_only` (refit in <0.4s on the 500 Foul Play pilot teams),
and Kandpal / He / Pythia / P1-P4 statistical summaries.

Usage:
    /tmp/vgc-pilot/.venv/bin/python code/scripts/score_olmo_sweep_521.py build-benchmark
    /tmp/vgc-pilot/.venv/bin/python code/scripts/score_olmo_sweep_521.py score
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
DATA_DIR = CODE_DIR / "data"
SRC_DIR = CODE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import foul_play_matchup_predictor as fpmp
import heldout
import showdown_validator as sv
from olmo_sweep_521_benchmark import (
    DEFAULT_COMPLETION_TASKS,
    DEFAULT_PPL_PANEL,
    REGF_FORMAT,
    REGMB_FORMAT,
    SWEEP_SEED,
    audit_probe_1b_think_stripped,
    build_benchmark_payload,
    judge_paste_completion,
    load_dex_tables,
    summarize_probe_1a,
    summarize_probe_1b,
    summarize_probe_1c,
    summarize_probe_2a,
)

DEFAULT_OUT_DIR = Path.home() / "vgc-data" / "olmo_sweep_521"
DEFAULT_REGF_DIR = Path.home() / "vgc-data" / "olmo_trace_520" / "reg_f_teams"
DEFAULT_TRACE_DIR = Path.home() / "vgc-data" / "olmo_trace_520"
DEFAULT_MATCHUP_DB = Path.home() / "vgc-data" / "matchup_regmb.sqlite"
DEFAULT_ARTIFACT_SUMMARY = ROOT / "artifacts" / "olmo-checkpoint-sweep-521" / "sweep_summary.json"


def _load_excluded_regmb_hashes(data_dir: Path = DATA_DIR) -> set[str]:
    ex = json.loads((data_dir / "masked-lora-excluded-teams.json").read_text())
    return set(ex["top50"]) | set(ex["ranks51_100"])


def _load_paste_dir(folder: Path) -> list[tuple[str, str]]:
    if not folder.exists():
        raise FileNotFoundError(f"Paste directory missing: {folder}")
    return [(f.stem, f.read_text()) for f in sorted(folder.rglob("*.txt"))]


def run_cpu_preflight(bench: dict[str, Any], *, matchup_db: Path = DEFAULT_MATCHUP_DB) -> dict[str, Any]:
    """Run CPU preflight checks required by `build-experiment`: separation, round-trip, and predictor refit."""
    ex_hashes = _load_excluded_regmb_hashes()
    mb_ppl_hashes = {r["hash"] for r in bench["probe_1a_ppl"]["regmb_control"]}
    mb_2a_hashes = {t["source_hash"] for t in bench["probe_2a_completion"] if t["format"] == REGMB_FORMAT}
    leak_hashes = (mb_ppl_hashes | mb_2a_hashes) & ex_hashes

    # Verify Showdown accepts sampled Reg F and Reg M-B pastes (round-trip check)
    val = sv.Validator()
    try:
        rf_sample = bench["probe_1a_ppl"]["regf_ev"][:10]
        mb_sample = bench["probe_1a_ppl"]["regmb_control"][:10]
        rf_ok = sum(1 for r in rf_sample if val(r["text"], fmt=REGF_FORMAT) is None)
        mb_ok = sum(1 for r in mb_sample if val(r["text"], fmt=REGMB_FORMAT) is None)
    finally:
        val.close()

    # Verify heldout.is_heldout_text() rejects none of the clean Reg M-B panel
    heldout_hits = sum(1 for r in bench["probe_1a_ppl"]["regmb_control"] if heldout.is_heldout_text(r["text"]))

    # Verify predictor_team_only refit
    pred_info: dict[str, Any] = {"available": False}
    if matchup_db.exists():
        con = sqlite3.connect(str(matchup_db))
        try:
            data = fpmp.load_pilot_dataset(con)
        finally:
            con.close()
        tids = data["team_ids"]
        teams = [data["teams"][t] for t in tids]
        y = [data["fp_train"][t] for t in tids]
        model = fpmp.fit_ridge_with_uncertainty(
            teams, y, bc_wr=None, use_bc=False, target_noise_var=data["battle_noise_floor"]["fp_noise_var"]
        )
        pred_info = {
            "available": True,
            "n_pilot_teams": len(teams),
            "lam_s": float(model.predictor.lam_s),
            "loocv_rmse": float(model.predictor.loocv_mse**0.5),
        }

    passed = (len(leak_hashes) == 0) and (heldout_hits == 0) and (rf_ok >= 8) and (mb_ok >= 8)
    return {
        "passed": passed,
        "benchmark_sha256": bench["sha256"],
        "counts": bench["counts"],
        "separation": {
            "excluded_regmb_hashes_overlap": len(leak_hashes),
            "heldout_text_hits": heldout_hits,
            "pass": len(leak_hashes) == 0 and heldout_hits == 0,
        },
        "round_trip_showdown": {
            "regf_valid_of_10": rf_ok,
            "regmb_valid_of_10": mb_ok,
            "pass": rf_ok >= 8 and mb_ok >= 8,
        },
        "predictor_team_only": pred_info,
    }


def _fit_predictor_team_only(matchup_db: Path) -> Any | None:
    if not matchup_db.exists():
        return None
    con = sqlite3.connect(str(matchup_db))
    try:
        data = fpmp.load_pilot_dataset(con)
    finally:
        con.close()
    tids = data["team_ids"]
    teams = [data["teams"][t] for t in tids]
    y = [data["fp_train"][t] for t in tids]
    return fpmp.fit_ridge_with_uncertainty(
        teams, y, bc_wr=None, use_bc=False, target_noise_var=data["battle_noise_floor"]["fp_noise_var"]
    )


def _score_predictor_on_legal_regmb(
    judged_rows: Sequence[dict[str, Any]],
    predictor: Any | None,
) -> dict[str, dict[str, float]]:
    if predictor is None:
        return {}
    legal_mb = [r for r in judged_rows if r["format"] == REGMB_FORMAT and r["legal"] and r["team_slots"]]
    if not legal_mb:
        return {}
    teams = [r["team_slots"] for r in legal_mb]
    preds, stds, eps = predictor.predict_with_std(teams, bc_wr=None)
    return {
        r["task_id"]: {"pred_wr": float(p), "pred_std": float(s), "epistemic_std": float(e)}
        for r, p, s, e in zip(legal_mb, preds, stds, eps, strict=True)
    }


def _evaluate_predictions_p1_to_p4(scored_ckpts: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize pre-registered falsifiable predictions P1-P4 across completed checkpoints."""
    by_key = {c["checkpoint_key"]: c for c in scored_ckpts}
    finals = {c["model_id"]: c for c in scored_ckpts if c["stage"] == "final"}

    # P1: Log-frequency lift (b1 > 0 at finals, steeper at 13B/32B than 1B)
    p1_slopes = {
        mid: {
            "em_b1": c["probe_1b"]["logistic_cooccurrence"]["em_b1"],
            "em_b1_ci95": c["probe_1b"]["logistic_cooccurrence"]["em_b1_ci95"],
            "mc_b1": c["probe_1b"]["logistic_cooccurrence"]["mc_b1"],
            "mc_b1_ci95": c["probe_1b"]["logistic_cooccurrence"]["mc_b1_ci95"],
            "spearman_rho": c["probe_1b"]["logistic_cooccurrence"]["spearman_rho_logprob"],
        }
        for mid, c in finals.items()
        if c.get("probe_1b")
    }

    # P2: 7B cutoff natural experiment (OLMo 3 7B vs OLMo 2 7B at final)
    p2: dict[str, Any] = {}
    if "olmo2_7b" in finals and "olmo3_7b" in finals:
        o2, o3 = finals["olmo2_7b"], finals["olmo3_7b"]
        has_1a = "regf_ev" in (o2.get("probe_1a") or {}) and "regf_ev" in (o3.get("probe_1a") or {})
        has_1b = bool(o2.get("probe_1b")) and bool(o3.get("probe_1b"))
        has_2a = REGF_FORMAT in (o2.get("probe_2a") or {}) and REGF_FORMAT in (o3.get("probe_2a") or {})
        if has_1a:
            p2["olmo2_7b_regf_bpb"] = o2["probe_1a"]["regf_ev"]["bpb"]
            p2["olmo3_7b_regf_bpb"] = o3["probe_1a"]["regf_ev"]["bpb"]
            p2["bpb_delta_o3_minus_o2"] = o3["probe_1a"]["regf_ev"]["bpb"] - o2["probe_1a"]["regf_ev"]["bpb"]
        if has_1b:
            p2["olmo2_7b_gen9_mc"] = o2["probe_1b"]["gen9"]["mc_acc"]
            p2["olmo3_7b_gen9_mc"] = o3["probe_1b"]["gen9"]["mc_acc"]
            p2["olmo2_7b_gen18_mc"] = o2["probe_1b"]["gen1_to_8"]["mc_acc"]
            p2["olmo3_7b_gen18_mc"] = o3["probe_1b"]["gen1_to_8"]["mc_acc"]
        if has_2a:
            p2["olmo2_7b_regf_legal"] = o2["probe_2a"][REGF_FORMAT]["legal_rate"]
            p2["olmo3_7b_regf_legal"] = o3["probe_2a"][REGF_FORMAT]["legal_rate"]

    # P3: Post-cutoff control (high Stat Points >66 / >32 violations on Reg M-B)
    p3 = {
        mid: {
            "regmb_parse_rate": c["probe_2a"][REGMB_FORMAT]["parse_rate"],
            "regmb_legal_rate": c["probe_2a"][REGMB_FORMAT]["legal_rate"],
            "sp_over_66_share": c["probe_2a"][REGMB_FORMAT]["rule_shares"]["Stat Points over 66"]["share"],
            "sp_over_32_share": c["probe_2a"][REGMB_FORMAT]["rule_shares"]["a Stat Point over 32"]["share"],
        }
        for mid, c in finals.items()
        if c.get("probe_2a") and REGMB_FORMAT in c["probe_2a"]
    }

    return {
        "n_checkpoints_scored": len(scored_ckpts),
        "completed_keys": sorted(by_key),
        "p1_log_frequency_lift": p1_slopes,
        "p2_7b_cutoff_comparison": p2,
        "p3_post_cutoff_stat_points": p3,
    }


def score_all_checkpoints(
    *,
    bench_path: Path,
    checkpoints_dir: Path,
    out_dir: Path,
    artifact_summary_path: Path | None = DEFAULT_ARTIFACT_SUMMARY,
    matchup_db: Path = DEFAULT_MATCHUP_DB,
) -> dict[str, Any]:
    """Score every completed `raw_eval.json` in `checkpoints_dir` and write reconciled results."""
    bench = json.loads(bench_path.read_text())
    ladder_by_key = {s["key"]: s for s in bench["checkpoint_ladder"]}
    tasks_by_id = {t["task_id"]: t for t in bench["probe_2a_completion"]}
    k1b_meta = {it["item_id"]: it for it in bench["probe_1b_kandpal"]}
    h1c_meta = {it["item_id"]: it for it in bench["probe_1c_he"]}
    dex_tables = load_dex_tables(DATA_DIR)
    predictor = _fit_predictor_team_only(matchup_db)

    raw_files = sorted(checkpoints_dir.glob("*/raw_eval.json"))
    val = sv.Validator()
    scored_ckpts: list[dict[str, Any]] = []
    judged_jsonl_lines: list[str] = []

    try:
        for rf in raw_files:
            raw = json.loads(rf.read_text())
            if raw.get("smoke"):
                continue
            ckey = str(raw["checkpoint_key"])
            meta = ladder_by_key.get(ckey)
            if meta is None:
                continue

            enriched_1b = [
                {
                    **row,
                    "kandpal_bin": k1b_meta[row["item_id"]]["kandpal_bin"],
                    "olmo2_cooccurrence": k1b_meta[row["item_id"]]["olmo2_cooccurrence"],
                    "olmo2_species_count": k1b_meta[row["item_id"]]["olmo2_species_count"],
                    "olmo3p5_cooccurrence": k1b_meta[row["item_id"]]["olmo3p5_cooccurrence"],
                }
                if row["item_id"] in k1b_meta
                else row
                for row in raw["probe_1b"]
            ]
            enriched_1c = [
                {
                    **row,
                    "regime": h1c_meta[row["item_id"]]["regime"],
                    "delta_f": h1c_meta[row["item_id"]]["delta_f"],
                }
                if row["item_id"] in h1c_meta
                else row
                for row in raw["probe_1c"]
            ]

            s1a = summarize_probe_1a(raw["probe_1a"])
            s1b = summarize_probe_1b(enriched_1b)
            s1c = summarize_probe_1c(enriched_1c)

            judged_rows: list[dict[str, Any]] = []
            for row in raw["probe_2a"]:
                task = tasks_by_id[row["task_id"]]
                j = judge_paste_completion(task, row["raw_completion"], val, dex_tables)
                j["checkpoint_key"] = ckey
                j["model_id"] = meta["model_id"]
                j["revision"] = meta["revision"]
                j["total_tokens_b"] = meta["total_tokens_b"]
                j["hit_eos"] = bool(row.get("hit_eos", False))
                judged_rows.append(j)
                judged_jsonl_lines.append(
                    json.dumps(
                        {
                            k: v
                            for k, v in j.items()
                            if k != "team_slots"
                        }
                    )
                )

            pred_scores = _score_predictor_on_legal_regmb(judged_rows, predictor)
            s2a = summarize_probe_2a(judged_rows, predictor_scores=pred_scores)

            scored_ckpts.append(
                {
                    "checkpoint_key": ckey,
                    **meta,
                    "timings_sec": raw.get("timings_sec", {}),
                    "device": (raw.get("model_meta") or {}).get("device"),
                    "probe_1a": s1a,
                    "probe_1b": s1b,
                    "probe_1c": s1c,
                    "probe_2a": s2a,
                }
            )
    finally:
        val.close()

    # Order checkpoints strictly by model ladder order
    ladder_order = {s["key"]: i for i, s in enumerate(bench["checkpoint_ladder"])}
    scored_ckpts.sort(key=lambda c: ladder_order.get(c["checkpoint_key"], 9999))

    full_results = {
        "schema_version": "olmo_sweep_521_results_v1",
        "benchmark_sha256": bench["sha256"],
        "benchmark_counts": bench["counts"],
        "n_planned_checkpoints": len(bench["checkpoint_ladder"]),
        "n_scored_checkpoints": len(scored_ckpts),
        "predictions": _evaluate_predictions_p1_to_p4(scored_ckpts),
        "checkpoints": scored_ckpts,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sweep_results.json").write_text(json.dumps(full_results, indent=2))
    (out_dir / "judged_completions.jsonl").write_text("\n".join(judged_jsonl_lines) + ("\n" if judged_jsonl_lines else ""))
    if artifact_summary_path is not None:
        artifact_summary_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_summary_path.write_text(json.dumps(full_results, indent=2))
    return full_results


def score_probe_1b_standalone(
    *,
    bench_path: Path,
    raw_files: Sequence[Path],
    out_json: Path,
) -> dict[str, Any]:
    """Score standalone Probe 1B `raw_eval.json` files (including external non-OLMo checkpoints)."""
    bench = json.loads(bench_path.read_text())
    expected_sha = bench.get("sha256")
    k1b_meta = {it["item_id"]: it for it in bench["probe_1b_kandpal"]}
    valid_by_id = {it["item_id"]: it["valid_answers"] for it in bench["probe_1b_kandpal"]}
    results: dict[str, Any] = {}
    for rf in sorted(raw_files):
        raw = json.loads(rf.read_text())
        if raw.get("smoke"):
            continue
        if expected_sha and raw.get("benchmark_sha256") and raw["benchmark_sha256"] != expected_sha:
            raise ValueError(
                f"Benchmark SHA mismatch in {rf}: {raw['benchmark_sha256']} != {expected_sha}"
            )
        ckey = str(raw["checkpoint_key"])
        enriched = [
            {
                **row,
                "kandpal_bin": k1b_meta[row["item_id"]]["kandpal_bin"],
                "olmo2_cooccurrence": k1b_meta[row["item_id"]]["olmo2_cooccurrence"],
                "olmo2_species_count": k1b_meta[row["item_id"]]["olmo2_species_count"],
                "olmo3p5_cooccurrence": k1b_meta[row["item_id"]]["olmo3p5_cooccurrence"],
            }
            if row["item_id"] in k1b_meta
            else row
            for row in raw["probe_1b"]
        ]
        summary = summarize_probe_1b(enriched)
        outputs_jsonl = rf.with_suffix(".outputs.jsonl")
        if outputs_jsonl.exists():
            raw_texts = [
                json.loads(ln)["samples"][0]["text"]
                for ln in outputs_jsonl.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            think_audit = audit_probe_1b_think_stripped(enriched, raw_texts, valid_by_id)
            if think_audit:
                summary["think_stripped_audit"] = think_audit
        results[ckey] = {
            "hf_repo": raw.get("hf_repo"),
            "revision": raw.get("revision"),
            "model_meta": raw.get("model_meta", {}),
            **summary,
        }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    return results


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build #521 benchmark or score completed raw checkpoint results.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-benchmark", help="Build frozen benchmark_521.json and run CPU preflight.")
    b.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    b.add_argument("--regf-dir", type=Path, default=DEFAULT_REGF_DIR)
    b.add_argument("--regmb-dir", type=Path, default=sv.VGC_BENCH / "teams" / "reg_mb")
    b.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    b.add_argument("--n-ppl", type=int, default=DEFAULT_PPL_PANEL)
    b.add_argument("--n-comp", type=int, default=DEFAULT_COMPLETION_TASKS)
    b.add_argument("--seed", type=int, default=SWEEP_SEED)

    s = sub.add_parser("score", help="Validate & aggregate completed raw_eval.json files locally.")
    s.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    s.add_argument("--benchmark", type=Path, default=None)
    s.add_argument("--artifact-summary", type=Path, default=DEFAULT_ARTIFACT_SUMMARY)

    p1b = sub.add_parser("score-probe1b", help="Score standalone Probe 1B raw_eval.json files (e.g., Qwen3.5).")
    p1b.add_argument("--benchmark", type=Path, required=True)
    p1b.add_argument("--checkpoints-dir", type=Path, required=True)
    p1b.add_argument("--out-json", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "score-probe1b":
        raw_files = sorted(args.checkpoints_dir.glob("*/raw_eval.json"))
        res = score_probe_1b_standalone(
            bench_path=args.benchmark, raw_files=raw_files, out_json=args.out_json
        )
        print(f"Scored {len(res)} standalone Probe 1B checkpoints -> {args.out_json}", flush=True)
        return 0
    if args.cmd == "build-benchmark":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        bench = build_benchmark_payload(
            data_dir=DATA_DIR,
            regf_pastes=_load_paste_dir(args.regf_dir),
            regmb_pastes=_load_paste_dir(args.regmb_dir),
            excluded_regmb_hashes=_load_excluded_regmb_hashes(),
            trace_dir=args.trace_dir,
            seed=args.seed,
            n_ppl=args.n_ppl,
            n_comp=args.n_comp,
        )
        bench_path = args.out_dir / "benchmark_521.json"
        bench_path.write_text(json.dumps(bench, indent=2))
        preflight = run_cpu_preflight(bench)
        (args.out_dir / "preflight_521.json").write_text(json.dumps(preflight, indent=2))
        print(f"Built {bench_path} (sha256={bench['sha256'][:12]}...)", flush=True)
        print(f"Counts: {bench['counts']}", flush=True)
        print(f"CPU preflight passed={preflight['passed']}: {json.dumps(preflight)}", flush=True)
        return 0 if preflight["passed"] else 1

    bench_path = args.benchmark or (args.out_dir / "benchmark_521.json")
    res = score_all_checkpoints(
        bench_path=bench_path,
        checkpoints_dir=args.out_dir / "checkpoints",
        out_dir=args.out_dir,
        artifact_summary_path=args.artifact_summary,
    )
    print(
        f"Scored {res['n_scored_checkpoints']}/{res['n_planned_checkpoints']} checkpoints -> "
        f"{args.out_dir / 'sweep_results.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
