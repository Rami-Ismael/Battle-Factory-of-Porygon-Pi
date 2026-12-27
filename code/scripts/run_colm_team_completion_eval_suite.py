"""CLI for the COLM n=100 team-completion evaluation suite (#719).

Subcommands:
    build-benchmark  Build frozen 300-task JSON (+ 200-task 0-shot + raw base variants) and run CPU preflight.
    score            Validate & score a vllm_inference.py raw output JSON (strict + syntax-normalized + pass@k).
    battle           Run ground-truth Rust Foul Play battles (policy_id=15 Reg M-B, policy_id=8 Reg F).
    summarize        Reconcile multiple scored/battled runs into a COLM JSON + Markdown table with 95% CIs.

Example:
    python code/scripts/run_colm_team_completion_eval_suite.py build-benchmark
    python code/scripts/run_colm_team_completion_eval_suite.py score --tasks ~/vgc-data/colm_eval_719/colm_tasks_n100.json \
        --raw ~/vgc-data/colm_eval_719/olmo3_7b_instruct_t06/raw_eval.json \
        --out ~/vgc-data/colm_eval_719/olmo3_7b_instruct_t06/scored.json
    python code/scripts/run_colm_team_completion_eval_suite.py battle --scored .../scored.json --out .../battled.json
    python code/scripts/run_colm_team_completion_eval_suite.py summarize --run olmo3_7b_base=.../battled.json ...
"""
from __future__ import annotations

import argparse
import json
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

import heldout
import showdown_validator as sv
from colm_team_completion_eval_suite import (
    COLM_SEED,
    DEFAULT_N_PER_ARM,
    DEFAULT_OUT_DIR,
    DEFAULT_RAND_EXEMPLAR_BENCH,
    DEFAULT_REGF_DB,
    DEFAULT_REGF_DIR,
    DEFAULT_REGF_P8_ENGINE,
    DEFAULT_REGMB_DB,
    DEFAULT_REGMB_P15_ENGINE,
    battle_scored_payload,
    build_colm_benchmark,
    build_reconciled_summary,
    build_temporal_ladder_benchmark,
    format_summary_markdown,
    load_clean_teams_from_matchup_db,
    load_excluded_regf_hashes,
    load_excluded_regf_ids,
    load_excluded_regmb_hashes,
    load_random_weak_exemplars,
    score_raw_eval_payload,
    to_raw_prompt_tasks,
)
from olmo_sweep_521_benchmark import REGF_FORMAT, REGMB_FORMAT, format_team_paste, load_dex_tables


def _load_paste_dir(folder: Path) -> list[tuple[str, str]]:
    if not folder.exists():
        raise FileNotFoundError(f"Paste directory missing: {folder}")
    return [(f.stem, f.read_text(encoding="utf-8")) for f in sorted(folder.rglob("*.txt"))]


def _run_preflight(primary: dict[str, Any]) -> dict[str, Any]:
    ex_mb = load_excluded_regmb_hashes(DATA_DIR)
    ex_rf = load_excluded_regf_hashes(DATA_DIR)
    ex_rf_ids = load_excluded_regf_ids(DATA_DIR)
    mb_hashes = {t["source_hash"] for t in primary["tasks"] if t["format"] == REGMB_FORMAT} | {
        ex["hash"] for ex in (primary.get("exemplars") or {}).get("regmb_meta", [])
    } | {
        ex["hash"] for ex in (primary.get("exemplars") or {}).get("regmb_random_weak", [])
    }
    rf_hashes = {t["source_hash"] for t in primary["tasks"] if t["format"] == REGF_FORMAT} | {
        ex["hash"] for ex in (primary.get("exemplars") or {}).get("regf_meta", [])
    }
    rf_ids = {t["source_id"] for t in primary["tasks"] if t["format"] == REGF_FORMAT}

    val = sv.Validator()
    try:
        rf_tasks = [t for t in primary["tasks"] if t["arm"] == "regf_5v1"]
        mb_tasks = [t for t in primary["tasks"] if t["arm"] == "regmb_5v1"]
        rf_ok = sum(
            1
            for t in rf_tasks
            if val(format_team_paste([*t["visible_slots"], t["hidden_slot"]], include_tera=True), REGF_FORMAT) is None
        )
        mb_ok = sum(
            1
            for t in mb_tasks
            if val(format_team_paste([*t["visible_slots"], t["hidden_slot"]], include_tera=False), REGMB_FORMAT) is None
        )
    finally:
        val.close()

    heldout_id_set = set(heldout.ids())
    heldout_hits = sum(
        1
        for t in primary["tasks"]
        if t["arm"] == "regmb_5v1" and (t["source_id"] in heldout_id_set or t["source_hash"] in ex_mb)
    )
    passed = (
        len(mb_hashes & ex_mb) == 0
        and len(rf_hashes & ex_rf) == 0
        and len(rf_ids & ex_rf_ids) == 0
        and heldout_hits == 0
        and rf_ok == len(rf_tasks)
        and mb_ok == len(mb_tasks)
    )
    return {
        "passed": passed,
        "benchmark_sha256": primary["sha256"],
        "n_tasks": primary["n_tasks"],
        "regmb_excluded_overlap": len(mb_hashes & ex_mb),
        "regf_meta50_overlap": len(rf_hashes & ex_rf),
        "regf_meta50_id_overlap": len(rf_ids & ex_rf_ids),
        "heldout_text_hits": heldout_hits,
        "showdown_roundtrip_regf": f"{rf_ok}/{len(rf_tasks)}",
        "showdown_roundtrip_regmb": f"{mb_ok}/{len(mb_tasks)}",
    }


def _cmd_build(args: argparse.Namespace) -> int:
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    regf_pastes = _load_paste_dir(args.regf_dir.expanduser())
    built = build_colm_benchmark(
        regf_pastes=regf_pastes,
        regmb_pastes=_load_paste_dir(args.regmb_dir.expanduser()),
        random_exemplars=load_random_weak_exemplars(args.rand_exemplar_bench.expanduser()),
        excluded_regf_hashes=load_excluded_regf_hashes(DATA_DIR, regf_pastes=regf_pastes),
        excluded_regf_ids=load_excluded_regf_ids(DATA_DIR),
        excluded_regmb_hashes=load_excluded_regmb_hashes(DATA_DIR),
        n_per_arm=args.n_per_arm,
        seed=args.seed,
    )
    primary = built["primary"]
    zero_shot = built["zero_shot"]
    primary_raw = to_raw_prompt_tasks(primary)
    zero_shot_raw = to_raw_prompt_tasks(zero_shot)

    (out_dir / "colm_tasks_n100.json").write_text(json.dumps(primary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "colm_tasks_n100_raw.json").write_text(
        json.dumps(primary_raw, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "colm_tasks_n100_0shot.json").write_text(
        json.dumps(zero_shot, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "colm_tasks_n100_0shot_raw.json").write_text(
        json.dumps(zero_shot_raw, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    preflight = _run_preflight(primary)
    (out_dir / "preflight_719.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir / 'colm_tasks_n100.json'} (n={primary['n_tasks']}, sha256={primary['sha256']})", flush=True)
    print(
        f"Wrote {out_dir / 'colm_tasks_n100_0shot.json'} (n={zero_shot['n_tasks']}, sha256={zero_shot['sha256']})",
        flush=True,
    )
    print(f"Preflight passed={preflight['passed']}: {json.dumps(preflight)}", flush=True)
    return 0 if preflight["passed"] else 1


def _cmd_score(args: argparse.Namespace) -> int:
    tasks_payload = json.loads(args.tasks.expanduser().read_text(encoding="utf-8"))
    raw_eval = json.loads(args.raw.expanduser().read_text(encoding="utf-8"))
    dex_tables = load_dex_tables(DATA_DIR)
    val = sv.Validator()
    try:
        scored = score_raw_eval_payload(
            tasks_payload,
            raw_eval,
            lambda p, fmt: val(p, fmt=fmt),
            dex_tables,
        )
    finally:
        val.close()
    out_path = args.out.expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scored, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Scored {len(scored['rows'])} rows -> {out_path}", flush=True)
    for arm, a in sorted(scored["arms"].items()):
        print(
            f"  {arm}: strict={a['sample0_strict_legal']['rate']*100:.1f}% "
            f"norm={a['sample0_norm_legal']['rate']*100:.1f}% "
            f"novel={a['sample0_novel_norm_legal']['rate']*100:.1f}% "
            f"copy_block={a['sample0_copied_exemplar_block']['rate']*100:.1f}%",
            flush=True,
        )
    return 0


def _cmd_battle(args: argparse.Namespace) -> int:
    scored = json.loads(args.scored.expanduser().read_text(encoding="utf-8"))
    battled = battle_scored_payload(
        scored,
        regmb_db=args.regmb_db.expanduser(),
        regf_db=args.regf_db.expanduser(),
        regmb_engine=args.regmb_engine.expanduser(),
        regf_engine=args.regf_engine.expanduser(),
        per_cell=args.per_cell,
        workers=args.workers,
        seed=args.seed,
        origin_prefix=args.origin_prefix,
    )
    out_path = args.out.expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(battled, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Battled -> {out_path} ({json.dumps(battled['battle_meta'])})", flush=True)
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    runs: dict[str, dict[str, Any]] = {}
    for spec in args.run:
        if "=" not in spec:
            raise ValueError(f"--run must be run_id=path.json, got {spec!r}")
        run_id, path_str = spec.split("=", 1)
        runs[run_id] = json.loads(Path(path_str).expanduser().read_text(encoding="utf-8"))
    bm_sha = ""
    if args.benchmark:
        bm = json.loads(args.benchmark.expanduser().read_text(encoding="utf-8"))
        bm_sha = str(bm.get("sha256") or "")
    summary = build_reconciled_summary(runs, benchmark_sha256=bm_sha)
    md = format_summary_markdown(summary)
    out_json = args.out_json.expanduser()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md = args.out_md.expanduser() if args.out_md else out_json.with_suffix(".md")
    out_md.write_text(md, encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}", flush=True)
    print(md, flush=True)
    return 0


def _cmd_build_temporal(args: argparse.Namespace) -> int:
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    primary = json.loads((out_dir / "colm_tasks_n100.json").read_text(encoding="utf-8"))
    data_home = Path.home() / "vgc-data"
    regd_pastes, regd_ex = load_clean_teams_from_matchup_db(data_home / "matchup_regd.sqlite")
    regh_pastes, regh_ex = load_clean_teams_from_matchup_db(data_home / "matchup_regh.sqlite")
    regi_pastes, regi_ex = load_clean_teams_from_matchup_db(data_home / "matchup_regi.sqlite")
    pools = {
        "series12": _load_paste_dir(args.series12_dir.expanduser()),
        "regd": regd_pastes,
        "regh": regh_pastes,
        "regi": regi_pastes,
    }
    excluded = {
        "series12": set(),
        "regd": regd_ex,
        "regh": regh_ex,
        "regi": regi_ex,
    }
    val = sv.Validator()
    try:
        built = build_temporal_ladder_benchmark(
            pools_by_tag=pools,
            excluded_hashes_by_tag=excluded,
            primary_tasks_payload=primary,
            validate_fn=lambda p, fmt: val(p, fmt=fmt),
            n_per_arm=args.n_per_arm,
            seed=args.seed,
        )
    finally:
        val.close()
    p2 = built["two_shot"]
    p0 = built["zero_shot_header"]
    (out_dir / "colm_temporal_ladder_2shot.json").write_text(
        json.dumps(p2, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "colm_temporal_ladder_2shot_raw.json").write_text(
        json.dumps(to_raw_prompt_tasks(p2), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "colm_temporal_ladder_0shot_hdr.json").write_text(
        json.dumps(p0, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "colm_temporal_ladder_0shot_hdr_raw.json").write_text(
        json.dumps(to_raw_prompt_tasks(p0), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote colm_temporal_ladder_2shot.json (n={p2['n_tasks']}, sha256={p2['sha256']})", flush=True)
    print(f"Wrote colm_temporal_ladder_0shot_hdr.json (n={p0['n_tasks']}, sha256={p0['sha256']})", flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-benchmark", help="Build frozen 300-task COLM n=100 JSON + 0-shot ablation.")
    b.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    b.add_argument("--regf-dir", type=Path, default=DEFAULT_REGF_DIR)
    b.add_argument("--regmb-dir", type=Path, default=sv.VGC_BENCH / "teams" / "reg_mb")
    b.add_argument("--rand-exemplar-bench", type=Path, default=DEFAULT_RAND_EXEMPLAR_BENCH)
    b.add_argument("--n-per-arm", type=int, default=DEFAULT_N_PER_ARM)
    b.add_argument("--seed", type=int, default=COLM_SEED)

    btl = sub.add_parser("build-temporal-ladder", help="Build temporal-ladder 2-shot + #706 format-header 0-shot JSONs.")
    btl.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    btl.add_argument("--series12-dir", type=Path, default=Path.home() / "vgc-data" / "role_edit_708" / "series12_teams")
    btl.add_argument("--n-per-arm", type=int, default=DEFAULT_N_PER_ARM)
    btl.add_argument("--seed", type=int, default=COLM_SEED)

    s = sub.add_parser("score", help="Score a vllm_inference.py raw output JSON.")
    s.add_argument("--tasks", type=Path, required=True)
    s.add_argument("--raw", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)

    bt = sub.add_parser("battle", help="Battle legal teams under Rust Foul Play (policy 15 Reg M-B, policy 8 Reg F).")
    bt.add_argument("--scored", type=Path, required=True)
    bt.add_argument("--out", type=Path, required=True)
    bt.add_argument("--regmb-db", type=Path, default=DEFAULT_REGMB_DB)
    bt.add_argument("--regf-db", type=Path, default=DEFAULT_REGF_DB)
    bt.add_argument("--regmb-engine", type=Path, default=DEFAULT_REGMB_P15_ENGINE)
    bt.add_argument("--regf-engine", type=Path, default=DEFAULT_REGF_P8_ENGINE)
    bt.add_argument("--per-cell", type=int, default=1)
    bt.add_argument("--workers", type=int, default=4)
    bt.add_argument("--seed", type=int, default=COLM_SEED)
    bt.add_argument("--origin-prefix", default="colm719")

    sm = sub.add_parser("summarize", help="Reconcile multiple scored/battled runs into a COLM summary table.")
    sm.add_argument("--run", action="append", required=True, help="run_id=path/to/scored_or_battled.json")
    sm.add_argument("--benchmark", type=Path, default=None)
    sm.add_argument("--out-json", type=Path, required=True)
    sm.add_argument("--out-md", type=Path, default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "build-benchmark":
        return _cmd_build(args)
    if args.cmd == "build-temporal-ladder":
        return _cmd_build_temporal(args)
    if args.cmd == "score":
        return _cmd_score(args)
    if args.cmd == "battle":
        return _cmd_battle(args)
    if args.cmd == "summarize":
        return _cmd_summarize(args)
    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
