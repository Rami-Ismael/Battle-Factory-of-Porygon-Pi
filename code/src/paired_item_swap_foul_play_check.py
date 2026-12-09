"""Paired causal Foul Play battle check for functionally dead held items (follow-up to #489).

Tests whether Foul Play deterministic argmax (`policy_id = 10`, `rust_foulplay_det`, 30k MCTS
iterations) and alternative Monte Carlo search settings (`10k`, `100k` MCTS iterations; and
`rust_uct_rollout`, UCT with random playouts) causally separate clean teams from exact
item-swapped copies (identical 6 species, abilities, moves, natures, and Stat Points — only
non-Mega held items rotated to introduce 2-4 functionally dead items):

  1. Direct mirror check: 16 distinct clean human (`vgcpastes`) teams played head-to-head
     against their exact item-swapped twins (10 shuffled games each, alternating p1/p2 = 160
     battles per search config).
  2. Paired top-50 meta check: 8 distinct clean teams and their exact item-swapped twins
     battled against all 49 distinct top-50 meta teams with common random numbers (same battle
     seed & slot shuffle per opponent = 392 paired matchups = 784 battles per search config).

    /tmp/vgc-pilot/.venv/bin/python code/src/paired_item_swap_foul_play_check.py
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import echarts_chart as EC
import item_mismatch_audit as IMA
import rust_matchup_runner as RMR
from slot_order import shuffle_paste

OUT_DIR = Path(os.environ.get("PAIRED_SWAP_OUT", Path.home() / "vgc-data" / "diagnose_mismatched_items_489" / "paired_battles"))
SQLITE_PATH = Path.home() / "vgc-data" / "matchup_regmb.sqlite"
DEFAULT_BIN = RMR.BIN

MIRROR_CONFIGS = (
    ("fp_det_10k", "Foul Play det argmax (10k iters)", dict(policy="rust_foulplay_det", samples=1, ms=1000, previewMs=1000, iterations=10000)),
    ("fp_det_30k", "Foul Play det argmax (30k iters, policy 10)", dict(policy="rust_foulplay_det", samples=1, ms=1000, previewMs=1000, iterations=30000)),
    ("fp_det_100k", "Foul Play det argmax (100k iters)", dict(policy="rust_foulplay_det", samples=1, ms=3000, previewMs=1000, iterations=100000)),
    ("uct_rollout_30k", "UCT random playouts (30k iters)", dict(policy="rust_uct_rollout", samples=1, ms=1000, previewMs=1000, iterations=30000)),
)
META_CONFIG_KEYS = ("fp_det_30k", "fp_det_100k", "uct_rollout_30k")


def swap_paste_items(paste, swap_map):
    blocks = [b for b in paste.strip().split("\n\n") if b.strip()]
    out = []
    for i, b in enumerate(blocks):
        lines = b.splitlines()
        if i in swap_map:
            sp_part = lines[0].split(" @ ", 1)[0]
            lines[0] = f"{sp_part} @ {swap_map[i]}"
        out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


def make_dead_swap_paste(paste):
    """Rotate non-Mega held items to maximize newly introduced primary dead items (>= 2)."""
    slots = IMA.parse_paste_slots(paste)
    if len(slots) != 6 or sum(IMA.classify_slot_item(s)["primary_dead"] for s in slots) != 0:
        return None, 0, []
    nm = [i for i, s in enumerate(slots) if s["item"] and not IMA.is_mega_stone(s["item"])]
    if len(nm) < 3:
        return None, 0, []
    best = (0, None, [])
    for shift in range(1, len(nm)):
        smap = {nm[k]: slots[nm[(k + shift) % len(nm)]]["item"] for k in range(len(nm))}
        cand = swap_paste_items(paste, smap)
        cslots = IMA.parse_paste_slots(cand)
        dead_list = [f"{s['species']} @ {s['item']}" for s in cslots if IMA.classify_slot_item(s)["primary_dead"]]
        if len(dead_list) > best[0]:
            best = (len(dead_list), cand, dead_list)
    return (best[1], best[0], best[2]) if best[0] >= 2 else (None, 0, [])


def load_pairs_and_opponents(sqlite_path, n_pairs=16):
    con = sqlite3.connect(str(sqlite_path))
    try:
        opp_rows = con.execute(
            "SELECT t.team_id, t.paste, ts.weight FROM team_set ts JOIN team t ON ts.team_id=t.team_id "
            "WHERE ts.set_name='top50' ORDER BY t.team_id"
        ).fetchall()
        top50_ids = {int(r[0]) for r in opp_rows}
        cand_rows = con.execute(
            "SELECT DISTINCT t.team_id, t.paste FROM team t JOIN team_source s ON t.team_id=s.team_id "
            "WHERE s.source='vgcpastes' AND t.legal=1 ORDER BY t.team_id"
        ).fetchall()
    finally:
        con.close()

    pairs = []
    for tid, paste in cand_rows:
        if int(tid) in top50_ids:
            continue
        swapped, nd, dead_list = make_dead_swap_paste(paste)
        if swapped is not None:
            pairs.append(dict(team_id=int(tid), clean=paste, swapped=swapped, n_dead=nd, dead_pairs=dead_list))
        if len(pairs) >= n_pairs:
            break
    opps = [dict(team_id=int(r[0]), paste=r[1], weight=float(r[2])) for r in opp_rows]
    return pairs, opps


def _engine_env(bin_path, spreads_path=None):
    return {
        **os.environ,
        "SHOWDOWN_RUNTIME": str(RMR.RUNTIME),
        "VGC_FORMAT": RMR.REGMB_FORMAT,
        "FOUL_PLAY_SPREADS": str(spreads_path or RMR.SPREADS),
        "RUST_ENGINE_BIN": str(bin_path),
        "VGC_DEX": str(RMR.DEX),
        "REGMB_DEX": str(RMR.DEX),
    }


def _collect_pair_swaps(pairs):
    swaps = []
    for pair in pairs:
        c_slots = IMA.parse_paste_slots(pair["clean"])
        s_slots = IMA.parse_paste_slots(pair["swapped"])
        for cs, ss in zip(c_slots, s_slots):
            if IMA.norm(cs["item"]) != IMA.norm(ss["item"]):
                swaps.append((cs["species"], cs["item"], ss["item"]))
    return swaps


def _bootstrap_ci(diffs, weights=None, seed=20261208, n_boot=5000):
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    if weights is None:
        means = arr[idx].mean(axis=1)
    else:
        w = np.asarray(weights, dtype=np.float64)
        means = (arr[idx] * w[idx]).sum(axis=1) / w[idx].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def _weighted_delta_stats(deltas, weights, mean_delta):
    if len(deltas) <= 1 or weights.sum() <= 0:
        return 0.0, 0.0, 0.0
    w_norm = weights / weights.sum()
    se = float(np.sqrt(np.sum((w_norm ** 2) * ((deltas - mean_delta) ** 2)) * (len(deltas) / (len(deltas) - 1))))
    ci_lo, ci_hi = _bootstrap_ci(deltas, weights=weights)
    return se, ci_lo, ci_hi


def run_mirror_check(pairs, spec, env, *, games_per_pair=10, workers=8):
    games = []
    for pi, pair in enumerate(pairs):
        for g in range(games_per_pair):
            bseed = [1000 + pi * 31 + g, 2000 + pi * 31 + g, 3000 + pi * 31 + g, 4000 + pi * 31 + g]
            c_shuf = shuffle_paste(pair["clean"], random.Random(50000 + pi * 100 + g))
            s_shuf = shuffle_paste(pair["swapped"], random.Random(60000 + pi * 100 + g))
            clean_is_p1 = g % 2 == 0
            a, b = (c_shuf, s_shuf) if clean_is_p1 else (s_shuf, c_shuf)
            games.append(dict(id=f"m-{pi}-{g}", pi=pi, clean_is_p1=clean_is_p1, a=a, b=b, seed=bseed))

    outcomes = []
    errors = []

    def on_done(game, res, err):
        if err or not res or "winner" not in res:
            errors.append(str(err or "missing winner"))
            return
        w = res["winner"]
        if w is None:
            score = 0.5
        else:
            clean_won = (w == "p1" and game["clean_is_p1"]) or (w == "p2" and not game["clean_is_p1"])
            score = 1.0 if clean_won else 0.0
        outcomes.append((game["pi"], score, int(res.get("turns") or 0)))

    t0 = time.perf_counter()
    asyncio.run(RMR.play_node(games, spec, on_done, workers=workers, concurrency=1, timeout=180, env=env))
    secs = time.perf_counter() - t0

    by_pair = [[] for _ in pairs]
    turns = []
    for pi, sc, tr in outcomes:
        by_pair[pi].append(sc)
        turns.append(tr)
    pair_wrs = [float(np.mean(v)) for v in by_pair if v]
    all_sc = np.array([sc for _, sc, _ in outcomes], dtype=np.float64)
    ci_lo, ci_hi = _bootstrap_ci(all_sc)
    return dict(
        n_pairs=len(pairs),
        n_games=len(outcomes),
        errors=len(errors),
        seconds=round(secs, 2),
        clean_win_rate=float(all_sc.mean()),
        clean_win_rate_se=float(all_sc.std(ddof=1) / np.sqrt(len(all_sc))),
        clean_win_rate_ci95=[ci_lo, ci_hi],
        pairs_clean_ahead=sum(1 for w in pair_wrs if w > 0.5),
        pairs_tied=sum(1 for w in pair_wrs if w == 0.5),
        pairs_swapped_ahead=sum(1 for w in pair_wrs if w < 0.5),
        mean_turns=float(np.mean(turns)) if turns else 0.0,
        per_pair=[
            dict(team_id=p["team_id"], n_dead=p["n_dead"], clean_wr=float(np.mean(v)) if v else None, n=len(v))
            for p, v in zip(pairs, by_pair)
        ],
    )


def run_paired_meta_check(pairs, opps, spec, env, *, workers=8):
    games = []
    for pi, pair in enumerate(pairs):
        for oi, opp in enumerate(opps):
            bseed = [7000 + pi * 97 + oi, 8000 + pi * 97 + oi, 9000 + pi * 97 + oi, 10000 + pi * 97 + oi]
            c_shuf = shuffle_paste(pair["clean"], random.Random(70000 + pi * 200 + oi))
            s_shuf = shuffle_paste(pair["swapped"], random.Random(70000 + pi * 200 + oi))
            o_shuf = shuffle_paste(opp["paste"], random.Random(90000 + pi * 200 + oi))
            cand_is_p1 = (pi + oi) % 2 == 0
            for kind, cand_p in (("clean", c_shuf), ("swapped", s_shuf)):
                a, b = (cand_p, o_shuf) if cand_is_p1 else (o_shuf, cand_p)
                games.append(dict(
                    id=f"p-{pi}-{oi}-{kind}", pi=pi, oi=oi, kind=kind,
                    cand_is_p1=cand_is_p1, weight=opp["weight"], a=a, b=b, seed=bseed,
                ))

    results = {}
    errors = []

    def on_done(game, res, err):
        if err or not res or "winner" not in res:
            errors.append(str(err or "missing winner"))
            return
        w = res["winner"]
        if w is None:
            sc = 0.5
        else:
            won = (w == "p1" and game["cand_is_p1"]) or (w == "p2" and not game["cand_is_p1"])
            sc = 1.0 if won else 0.0
        results[(game["pi"], game["oi"], game["kind"])] = (sc, int(res.get("turns") or 0))

    t0 = time.perf_counter()
    asyncio.run(RMR.play_node(games, spec, on_done, workers=workers, concurrency=1, timeout=180, env=env))
    secs = time.perf_counter() - t0

    per_pair, cell_deltas, cell_weights = [], [], []
    clean_tot = swap_tot = w_tot = 0.0
    for pi, pair in enumerate(pairs):
        c_num = s_num = den = 0.0
        for oi, opp in enumerate(opps):
            rc = results.get((pi, oi, "clean"))
            rs = results.get((pi, oi, "swapped"))
            if rc is None or rs is None:
                continue
            wt = opp["weight"]
            c_num += wt * rc[0]
            s_num += wt * rs[0]
            den += wt
            cell_deltas.append(rs[0] - rc[0])
            cell_weights.append(wt)
        c_wr = c_num / den if den else 0.0
        s_wr = s_num / den if den else 0.0
        clean_tot += c_num
        swap_tot += s_num
        w_tot += den
        per_pair.append(dict(
            team_id=pair["team_id"],
            n_dead=pair["n_dead"],
            clean_wr=c_wr,
            swapped_wr=s_wr,
            delta_swapped_minus_clean=s_wr - c_wr,
            delta_per_dead_item=(s_wr - c_wr) / pair["n_dead"],
        ))

    deltas = np.array(cell_deltas, dtype=np.float64)
    wts = np.array(cell_weights, dtype=np.float64)
    pair_deltas = np.array([p["delta_swapped_minus_clean"] for p in per_pair], dtype=np.float64)
    mean_dead = float(np.mean([p["n_dead"] for p in pairs]))
    mean_delta = float(swap_tot / w_tot - clean_tot / w_tot) if w_tot else 0.0
    se_delta, ci_lo, ci_hi = _weighted_delta_stats(deltas, wts, mean_delta)
    return dict(
        n_pairs=len(pairs),
        n_paired_matchups=len(deltas),
        errors=len(errors),
        seconds=round(secs, 2),
        mean_dead_added=mean_dead,
        clean_wr=float(clean_tot / w_tot) if w_tot else 0.0,
        swapped_wr=float(swap_tot / w_tot) if w_tot else 0.0,
        delta_swapped_minus_clean=mean_delta,
        delta_se=se_delta,
        delta_t_stat=float(mean_delta / se_delta) if se_delta > 0 else 0.0,
        delta_ci95=[ci_lo, ci_hi],
        delta_per_dead_item=float(mean_delta / mean_dead) if mean_dead else 0.0,
        pairs_clean_higher=int(np.sum(pair_deltas < 0)),
        pairs_tied=int(np.sum(pair_deltas == 0)),
        pairs_swapped_higher=int(np.sum(pair_deltas > 0)),
        per_pair=per_pair,
    )


def write_chart(payload, out_path):
    mirror = payload["mirror"]
    meta = payload["paired_meta"]
    labels = [cfg[1] for cfg in MIRROR_CONFIGS if cfg[0] in mirror]
    keys = [cfg[0] for cfg in MIRROR_CONFIGS if cfg[0] in mirror]
    mirror_vals = [round(100.0 * mirror[k]["clean_win_rate"], 2) for k in keys]
    meta_pen = [round(-100.0 * meta[k]["delta_swapped_minus_clean"], 2) if k in meta else None for k in keys]
    option = dict(
        tooltip=dict(trigger="axis", axisPointer={"type": "shadow"}),
        legend=dict(top=0, type="plain"),
        grid=dict(top=72, left=60, right=60, bottom=68),
        xAxis=dict(type="category", data=labels, axisLabel={"rotate": 12, "interval": 0, "fontSize": 11}),
        yAxis=[
            dict(type="value", name="Clean vs. swapped mirror WR (%)", min=40, max=80, axisLabel={"formatter": "{value}%"}),
            dict(type="value", name="Top-50 meta drop (pp)", min=0, max=15, axisLabel={"formatter": "-{value}pp"}),
        ],
        series=[
            dict(
                name="Clean win rate in direct mirror (50% = blind)",
                type="bar",
                yAxisIndex=0,
                emphasis={"focus": "series"},
                itemStyle={"color": "#2563eb"},
                data=mirror_vals,
            ),
            dict(
                name="Paired top-50 meta win-rate drop (pp)",
                type="bar",
                yAxisIndex=1,
                emphasis={"focus": "series"},
                itemStyle={"color": "#ea580c"},
                data=meta_pen,
            ),
        ],
    )
    EC.write_chart(
        option,
        out_path,
        title="Paired causal item-swap test across Monte Carlo search settings",
        subtitle="Exact same 6 Pokémon, moves, abilities, and spreads — only non-Mega held items rotated to create 2–4 dead items",
        note="Mirror: 16 distinct clean human teams x 10 games = 160 battles/policy. Top-50 meta: 8 pairs x 49 opponents = 392 paired matchups (784 battles)/policy with common random numbers.",
        height=440,
    )


def main():
    ap = argparse.ArgumentParser(description="Paired causal Foul Play item-swap check across Monte Carlo search configs.")
    ap.add_argument("--bin", default=str(DEFAULT_BIN))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mirror-pairs", type=int, default=16)
    ap.add_argument("--mirror-games", type=int, default=10)
    ap.add_argument("--meta-pairs", type=int, default=8)
    ap.add_argument("--no-mirror-spreads", action="store_true", help="Use raw unmirrored spreads table instead of mirroring swapped items.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.json"
    pairs, opps = load_pairs_and_opponents(SQLITE_PATH, n_pairs=max(args.mirror_pairs, args.meta_pairs))
    spreads_path = RMR.SPREADS
    if not args.no_mirror_spreads:
        spreads_path = IMA.mirror_spreads_for_swaps(RMR.SPREADS, _collect_pair_swaps(pairs), out_dir / "mirrored_spreads.json")
    bin_path = Path(args.bin)
    env = _engine_env(bin_path, spreads_path=spreads_path)
    print(f"Loaded {len(pairs)} clean human teams (mean dead added = {np.mean([p['n_dead'] for p in pairs]):.2f}) and {len(opps)} top-50 opponents", flush=True)

    payload = {
        "bin": str(bin_path),
        "bin_mtime": bin_path.stat().st_mtime,
        "bin_sha256_prefix": RMR.sha256_file(bin_path)[:16],
        "mirrored_spreads": not args.no_mirror_spreads,
        "pairs": [dict(team_id=p["team_id"], n_dead=p["n_dead"], dead_pairs=p["dead_pairs"]) for p in pairs],
        "mirror": {},
        "paired_meta": {},
    }

    for key, label, spec in MIRROR_CONFIGS:
        mres = run_mirror_check(pairs[: args.mirror_pairs], spec, env, games_per_pair=args.mirror_games, workers=args.workers)
        payload["mirror"][key] = dict(reader=label, spec=spec, **mres)
        res_path.write_text(json.dumps(payload, indent=2))
        print(
            f"[MIRROR] {label:44s}: clean WR = {100*mres['clean_win_rate']:5.1f}% "
            f"(95% CI [{100*mres['clean_win_rate_ci95'][0]:.1f}%, {100*mres['clean_win_rate_ci95'][1]:.1f}%], "
            f"pairs {mres['pairs_clean_ahead']}W-{mres['pairs_tied']}T-{mres['pairs_swapped_ahead']}L, {mres['seconds']}s, errs={mres['errors']})",
            flush=True,
        )

    for key, label, spec in MIRROR_CONFIGS:
        if key not in META_CONFIG_KEYS:
            continue
        pres = run_paired_meta_check(pairs[: args.meta_pairs], opps, spec, env, workers=args.workers)
        payload["paired_meta"][key] = dict(reader=label, spec=spec, **pres)
        res_path.write_text(json.dumps(payload, indent=2))
        print(
            f"[META]   {label:44s}: clean={100*pres['clean_wr']:5.2f}% vs swap={100*pres['swapped_wr']:5.2f}% "
            f"(delta={100*pres['delta_swapped_minus_clean']:+.2f} ± {100*pres['delta_se']:.2f} pp, "
            f"t={pres['delta_t_stat']:+.2f}, per dead={100*pres['delta_per_dead_item']:+.2f} pp, "
            f"pairs {pres['pairs_clean_higher']}/{pres['n_pairs']} clean higher, {pres['seconds']}s, errs={pres['errors']})",
            flush=True,
        )

    chart_path = out_dir / "paired_item_swap_search_comparison.html"
    write_chart(payload, chart_path)
    print(f"Wrote {res_path} and {chart_path}", flush=True)


if __name__ == "__main__":
    main()
