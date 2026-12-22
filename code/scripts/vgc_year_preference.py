"""Does naming a VGC year move a base model toward the Pokemon players used that year (#706)?

The same five human Pokemon are shown under a title for each year, so only the title changes. Plan and measures:
code/docs/vgc-year-preference-706.md. Scoring goes through src/vllm_inference.py on Colab or Modal.

    python scripts/vgc_year_preference.py usage  --out run/usage.json
    python scripts/vgc_year_preference.py build  --usage run/usage.json --stimuli run/stimuli_*.json --out run/prompts.json
    python scripts/vgc_year_preference.py score  --prompts run/prompts.json --model allenai/OLMo-2-0425-1B --out run/olmo2_1b.npz
    python scripts/vgc_year_preference.py report --prompts run/prompts.json --scores run/*.npz --counts run/counts.json --out run/report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# One Smogon usage table per year: the month and the Showdown format it was played in. 1760 is the rating of the players counted.
YEARS = {2014: ("2014-12", "vgc2014"), 2015: ("2015-05", "vgc2015"), 2016: ("2016-05", "vgc2016"), 2017: ("2017-05", "gen7vgc2017"), 2018: ("2018-05", "gen7vgc2018"),
         2019: ("2019-05", "gen7vgc2019ultraseries"), 2020: ("2020-05", "gen8vgc2020"), 2021: ("2021-05", "gen8vgc2021series9"), 2022: ("2022-05", "gen8vgc2022"),
         2023: ("2023-05", "gen9vgc2023regulationc"), 2024: ("2024-02", "gen9vgc2024regf"), 2025: ("2025-01", "gen9vgc2025regg"), 2026: ("2026-08", "gen9championsvgc2026regmb")}
TITLES = {"none": "### VGC Team (6 Pokémon)\n", **{str(y): f"### VGC {y} Team (6 Pokémon)\n" for y in YEARS}, "series_6": "### VGC 2020 Series 6 Team (6 Pokémon)\n"}   # Series 6: the ruleset OLMo 2 saw, owner decision 2026-12-19
FULL = {"series_12": "### VGC 2022 Series 12 Team (6 Pokémon)\n", "regulation_f": "### VGC 2024 Regulation F Team (6 Pokémon)\n", "regulation_mb": "### Pokémon Champions VGC 2026 Regulation M-B Team (6 Pokémon)\n"}
ENDS, TOP = (" @", " ("), 30


def usage(a):
    out: dict[int, dict[str, Any]] = {}
    for y, (month, fmt) in YEARS.items():
        req = urllib.request.Request(f"https://www.smogon.com/stats/{month}/{fmt}-1760.txt", headers={"User-Agent": "research-client"})
        text = urllib.request.urlopen(req, timeout=60).read().decode()
        rows = re.findall(r"^ ?\|\s*\d+\s*\|\s*(.+?)\s*\|\s*([\d.]+)%", text, re.M)
        m = re.search(r"Total battles: (\d+)", text)
        if m is None:
            raise SystemExit(f"missing battle count in {month}/{fmt}")
        out[y] = {"month": month, "format": fmt, "battles": int(m[1]), "usage": {n: float(u) for n, u in rows}}
        print(y, month, fmt, out[y]["battles"], "battles", rows[:6])
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False))


def _collect_names(use: dict[str, Any], files: list[dict[str, Any]]) -> dict[str, str]:
    base = {n: b for d in files for n, b in d["species"]}
    seen = {n for y in use.values() for n, u in y["usage"].items() if u >= .1}
    plain = lambda n: re.sub(r"-Mega(-[XY])?$|-Primal$", "", n)        # older sheets name the Pokemon, not its Mega form
    names: dict[str, str] = {}
    for n in sorted(seen | set(base.values())):
        n = plain(n)
        names[n] = base.get(n) or base.get(n.split("-")[0]) or (n if "-" not in n else n.split("-")[0])
    for d in files:                                                    # every forme of the teams shown, and nothing that differs only in looks
        for r in d["rows"]:
            for n in r["species"]:
                names[n] = base[n]
    return names


def _collect_format_teams(files: list[dict[str, Any]], fmt: str) -> dict[str, dict[str, Any]]:
    teams: dict[str, dict[str, Any]] = {}
    for d in files:
        if d["format"] != fmt:
            continue
        for r in d["rows"]:
            if r["edit"] == "original":
                teams.setdefault(r["team"], r)
    return teams


def build(a):
    use = json.loads(Path(a.usage).read_text())
    rng = random.Random(a.seed)
    files = [json.loads(Path(p).read_text()) for p in a.stimuli]
    names = _collect_names(use, files)
    rows: list[dict[str, Any]] = []
    first: list[dict[str, Any]] = []
    all_titles = {**TITLES, **FULL}
    for fmt in FULL:
        teams = _collect_format_teams(files, fmt)
        for t, r in teams.items():
            first.append({"source": fmt, "team": t, "title": fmt, "species": r["species"], "prompt": r["prompt"]})
        for t in rng.sample(sorted(teams), a.teams):
            body = teams[t]["prompt"].split("\n", 1)[1]
            if teams[t]["prompt"] != FULL[fmt] + body:
                raise SystemExit("unexpected title")
            rows += [{"source": fmt, "team": t, "title": k, "species": teams[t]["species"], "prompt": h + body} for k, h in all_titles.items()]
    legal = {d["format"]: d["species"] for d in files}
    out = {"seed": a.seed, "names": sorted(names.items()), "rows": rows, "usage": use, "first_choice": first, "legal": legal}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False))
    print(len(rows), "prompts with", len(all_titles), "titles;", len(names), "names,", len(set(names.values())), "Pokemon;", len(first), "first-choice prompts")


def year_tops(d, mons):
    """Player usage (years x Pokemon), and which Pokemon are each year's most used."""
    at = {m: i for i, m in enumerate(mons)}
    base = dict(d["names"])
    use = np.zeros((len(YEARS), len(mons)))
    tops = np.zeros(use.shape, bool)
    for k, y in enumerate(YEARS):
        for n, u in d["usage"][str(y)]["usage"].items():
            b = base.get(re.sub(r"-Mega(-[XY])?$|-Primal$", "", n)) or base.get(n.split("-")[0])
            if b:
                use[k, at[b]] += u
        tops[k, use[k].argsort()[::-1][:TOP]] = True
    return use, tops


def lean_names(d):
    """The names the match score needs: every name of a Pokemon that is among some year's most used."""
    mons = sorted({b for _, b in d["names"]})
    keep = {mons[i] for i in np.flatnonzero(year_tops(d, mons)[1].any(0))}
    return [n for n, b in d["names"] if b in keep]


def _prompts_key(d: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps([d["names"], [r["prompt"] for r in d["rows"]]]).encode()).hexdigest()


def _build_jobs(d: dict[str, Any], a) -> list[tuple[str, list[dict[str, Any]], list[str]]]:
    every = [n for n, _ in d["names"]]
    jobs: list[tuple[str, list[dict[str, Any]], list[str]]] = (
        [("years", d["rows"], every)]
        if not a.lean
        else [("no_year", [r for r in d["rows"] if r["title"] == "none"], every),
              ("titled", [r for r in d["rows"] if r["title"] != "none"], lean_names(d))]
    )
    if a.first_choice:
        jobs += [(f, [r for r in d["first_choice"] if r["source"] == f], [n for n, _ in d["legal"][f]]) for f in FULL]
    if a.only:
        jobs = [j for j in jobs if j[0] in a.only]
    return jobs


def _load_checkpoint(out: Path, key: str, jobs: list[tuple[str, list[dict[str, Any]], list[str]]]) -> dict[str, list[Any]]:
    if not out.exists():
        return {}
    old = np.load(out)
    if str(old["key"]) != key:
        raise SystemExit(f"{out} holds other scores")
    return {j: old[j].tolist() for j, _, _ in jobs if j in old}


def _save_checkpoint(out: Path, got: dict[str, list[Any]], model: str, key: str, prompts_key: str, separator: bool, limit: int) -> None:
    tmp = out.with_name(f"{out.stem}.tmp{out.suffix}")
    arrays: dict[str, Any] = {k: np.array(v, np.float32) for k, v in got.items() if v}
    arrays.update(model=model, key=key, prompts_key=prompts_key, separator=separator, limit=limit)
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out)


def score(a):
    from vllm_inference import EngineSettings, VllmEngine, model_properties

    d = json.loads(Path(a.prompts).read_text())
    out = Path(a.out)
    jobs = _build_jobs(d, a)
    pkey = _prompts_key(d)
    key = hashlib.sha256(json.dumps([a.model, bool(a.separator), a.limit, [[j, [r["prompt"] for r in rows], names] for j, rows, names in jobs]]).encode()).hexdigest()
    got = _load_checkpoint(out, key, jobs)
    settings = EngineSettings(
        model=a.model, max_model_len=2048, gpu_memory_utilization=a.gpu_fraction,
        max_num_batched_tokens=a.batch_tokens, max_num_seqs=a.max_running,
        quantization="none", text_only=model_properties(a.model)["is_multimodal"],
    )
    with VllmEngine(settings, save_to=out.with_suffix(".jsonl")) as engine:
        tok = engine.tokenizer
        # OLMo's training text puts <|endoftext|> before every document. Qwen's tokenizer adds nothing, so its prompt starts after the same separator only on request.
        start = engine.encode("<|endoftext|>") if a.separator else []
        ends_raw = [engine.encode(e) for e in ENDS]
        if any(len(e) != 1 for e in ends_raw):
            raise SystemExit(f"the endings are not single tokens: {ends_raw}")
        ends = [e[0] for e in ends_raw]
        print("start", start, "ends", ends, [tok.decode([e]) for e in ends], "Dragonite", [tok.decode([t]) for t in engine.encode("Dragonite")], flush=True)
        if a.smoke:
            from vllm_inference import Sampling
            picks = [next(r for r in d["rows"] if r["title"] == f and r["source"] == f) for f in FULL]
            for r, c in zip(picks, engine.generate([[*start, *engine.encode(r["prompt"])] for r in picks], Sampling(n_samples=2, max_new_tokens=110, temperature=1.0, top_p=.95), thinking=False), strict=True):
                print(r["title"], c, flush=True)
        t0 = time.time()
        for j, rows, names in jobs:
            rows = rows[:a.limit]
            options = [engine.encode(n) for n in names]
            done = got.setdefault(j, [])
            while len(done) < len(rows):
                part = rows[len(done):len(done) + a.batch]
                if a.clear_cache and not engine._llm.reset_prefix_cache():
                    raise SystemExit("the stored prompts were not cleared")
                done += engine.option_logprobs([[*start, *engine.encode(r["prompt"])] for r in part], options, ends)
                _save_checkpoint(out, got, a.model, key, pkey, bool(a.separator), a.limit or 0)
                print(j, len(done), "of", len(rows), f"{time.time() - t0:.0f}s", engine.prefix_cache(), flush=True)


def all_rows(d, z):
    """The scores of every year prompt in order. Rejects incomplete or mismatched checkpoints."""
    n_rows, n_names = len(d["rows"]), len(d["names"])
    if "prompts_key" in z and str(z["prompts_key"]) != _prompts_key(d):
        raise SystemExit("scores do not match prompts.json")
    if "years" in z:
        arr = np.asarray(z["years"], float)
        if arr.shape != (n_rows, n_names) or not np.all(np.isfinite(arr)):
            raise SystemExit(f"incomplete or invalid 'years' array: got {arr.shape}, expected {(n_rows, n_names)}")
        return arr
    out = np.full((n_rows, n_names), -np.inf)
    bare = np.array([r["title"] == "none" for r in d["rows"]])
    need = set(lean_names(d))
    no_year = np.asarray(z["no_year"], float)
    titled = np.asarray(z["titled"], float)
    if no_year.shape != (int(bare.sum()), n_names):
        raise SystemExit(f"incomplete 'no_year' array: got {no_year.shape}, expected {(int(bare.sum()), n_names)}")
    if titled.shape != (int((~bare).sum()), len(need)):
        raise SystemExit(f"incomplete 'titled' array: got {titled.shape}, expected {(int((~bare).sum()), len(need))}")
    if not (np.all(np.isfinite(no_year)) and np.all(np.isfinite(titled))):
        raise SystemExit("non-finite values in lean score arrays")
    out[np.flatnonzero(bare)] = no_year
    cols = np.array([i for i, (n, _) in enumerate(d["names"]) if n in need], dtype=np.intp)
    out[np.ix_(np.flatnonzero(~bare), cols)] = titled
    return out


def avg_rank(v: np.ndarray) -> np.ndarray:
    """Average ranks for ties (Spearman-standard), avoiding arbitrary tie-breaking."""
    a = np.asarray(v, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), float)
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i + 1
        while j < len(a) and sorted_a[j] == sorted_a[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def matrix(d, logp):
    """(teams x titles x Pokemon) log share of the odds among allowed names, with the Pokemon already shown left out."""
    mons = sorted({b for _, b in d["names"]})
    at = {m: i for i, m in enumerate(mons)}
    base = dict(d["names"])
    G = np.zeros((len(d["names"]), len(mons)))
    G[range(len(d["names"])), [at[b] for _, b in d["names"]]] = 1
    titles = [*TITLES, *FULL]
    teams = list(dict.fromkeys((r["source"], r["team"]) for r in d["rows"]))
    L = np.full((len(teams), len(titles), len(mons)), np.nan)
    mass = np.zeros(L.shape[:2])
    for r, lp in zip(d["rows"], logp, strict=True):
        p = np.exp(np.asarray(lp, float)) @ G
        p[[at[base[s]] for s in r["species"][:5]]] = np.nan
        i, j = teams.index((r["source"], r["team"])), titles.index(r["title"])
        mass[i, j] = np.nansum(p)
        with np.errstate(divide="ignore"):
            L[i, j] = np.log(p / np.nansum(p))
    return L, mass, mons, titles, teams


def lift(L, tops):
    """(teams x title years x usage years): how much a title raises that year's top Pokemon over the other years' top Pokemon, in nats."""
    with np.errstate(invalid="ignore"):
        Z = L - L.mean(1, keepdims=True)
    union = np.any(tops, 0)
    out = np.zeros((*L.shape[:2], len(tops)))
    with np.errstate(invalid="ignore", divide="ignore"):
        for k, top in enumerate(tops):
            out[..., k] = np.nanmean(Z[..., top], -1) - np.nanmean(Z[..., union & ~top], -1)
    return out


def report(a):
    d = json.loads(Path(a.prompts).read_text())
    years = list(YEARS)
    n = len(years)
    rng = np.random.default_rng(d["seed"])
    # Shared permutations and bootstrap indices across every model so results do not depend on --scores ordering.
    perms = [rng.permutation(n) for _ in range(a.draws)]
    n_teams = len(dict.fromkeys((r["source"], r["team"]) for r in d["rows"]))
    boot_idx = [rng.integers(0, n_teams, n_teams) for _ in range(2000)]
    counts = json.loads(Path(a.counts).read_text()) if a.counts else None
    res: dict[str, dict[str, Any]] = {}
    for path in a.scores:
        z = np.load(path)
        L, mass, mons, titles, teams = matrix(d, all_rows(d, z))
        use, tops = year_tops(d, mons)
        Y = [titles.index(str(y)) for y in years]
        M = lift(L[:, Y], tops)
        m = M.mean(0)
        match = lambda x, perm=None: float(x[range(n), perm if perm is not None else range(n)].mean() - x[~np.eye(n, dtype=bool)].mean())
        stat = match(m)
        p = (1 + sum(match(m[perm]) >= stat for perm in perms)) / (1 + a.draws)
        boot = [M[idx].mean(0) for idx in boot_idx]
        ci = lambda v: [float(x) for x in np.quantile(v, (.025, .975), axis=0)]
        none = L[:, titles.index("none")]
        avg = np.nanmean(none, 0)
        played = use.max(0) > 0
        era = {y: float(np.corrcoef(avg_rank(avg[played]), avg_rank(use[k][played]))[0, 1]) for k, y in enumerate(years)}
        by_year: dict[int, dict[str, Any]] = {y: {"lift": float(m[k, k]), "ci": ci([b[k, k] for b in boot])} for k, y in enumerate(years)}
        match_ci = ci([match(b) for b in boot])
        name = Path(path).stem
        entry: dict[str, Any] = {
            "model": str(z["model"]), "match": stat, "match_ci": match_ci, "p": p,
            "by_year": by_year, "matrix": m.tolist(),
            "by_source": {s: match(M[[i for i, t in enumerate(teams) if t[0] == s]].mean(0)) for s in FULL},
            "era": era, "legal_names_share": {t: float(mass[:, j].mean()) for j, t in enumerate(titles)},
            "top": {t: [(mons[i], float(np.exp(np.nanmean(L[:, j], 0)[i]))) for i in np.nanmean(L[:, j], 0).argsort()[::-1][:8]] for j, t in enumerate(titles)},
            "full_titles": {f: float(lift(L[:, [*Y, titles.index(f)]], tops).mean(0)[-1, years.index(y)]) for f, y in (("series_6", 2020), ("series_12", 2022), ("regulation_f", 2024), ("regulation_mb", 2026))},
        }
        if counts:
            corpus = "OLMo 2" if "olmo2" in name else "OLMo 3" if "olmo3" in name else None
            if corpus:
                c = {(k, w, x): v["count"] for m_, k, w, x, v in counts if m_ == corpus and v}
                cy = [c["reg", f"VGC {y}", "alone"] + c["reg", f"VGC{y}", "alone"] for y in years]
                v_arr = np.array([c.get(("mon", x, "VGC"), np.nan) for x in mons], float)
                ok = played & np.isfinite(v_arr)
                entry["year_counts"] = dict(zip(years, cy, strict=True))
                entry["lift_against_count"] = float(np.corrcoef(avg_rank(np.array(cy)), avg_rank(np.diag(m)))[0, 1])
                entry["odds_against_count_beside_vgc"] = float(np.corrcoef(avg_rank(avg[ok]), avg_rank(v_arr[ok]))[0, 1])
        res[name] = entry
        print(f"{name:12} match {stat:+.3f} {np.round(match_ci, 3)} p {p:.4f} | by year", {y: round(float(x["lift"]), 2) for y, x in by_year.items()}, "| era", {y: round(x, 2) for y, x in era.items()}, "| count", entry.get("lift_against_count"), entry.get("odds_against_count_beside_vgc"))
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    u = sub.add_parser("usage")
    u.add_argument("--out", required=True)
    u.set_defaults(run=usage)
    b = sub.add_parser("build")
    b.set_defaults(run=build)
    b.add_argument("--usage", required=True)
    b.add_argument("--stimuli", nargs="+", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--teams", type=int, default=8, help="human teams per source format")
    b.add_argument("--seed", type=int, default=706)
    s = sub.add_parser("score")
    s.set_defaults(run=score)
    s.add_argument("--prompts", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--first-choice", action="store_true", help="also score every #706 team under its own title")
    s.add_argument("--only", nargs="+", help="score only these parts, to split a slow model over machines: years, no_year, titled, or a format")
    s.add_argument("--separator", action="store_true", help="start each prompt with the document separator")
    s.add_argument("--lean", action="store_true", help="under a year title, score only the Pokemon the match score uses; for models vLLM cannot cache")
    s.add_argument("--smoke", action="store_true", help="write and print two answers per format first")
    s.add_argument("--limit", type=int)
    s.add_argument("--batch", type=int, default=17, help="prompts between two saves")
    s.add_argument("--batch-tokens", type=int, help="most tokens vLLM reads in one step; lower it when a small GPU runs out of memory")
    s.add_argument("--clear-cache", action="store_true", help="drop stored prompts between two saves")
    s.add_argument("--max-running", type=int, help="most requests at once; lower it when the log shows preemptions")
    s.add_argument("--gpu-fraction", type=float, help="share of GPU memory; unset lets vLLM measure it")
    r = sub.add_parser("report")
    r.set_defaults(run=report)
    r.add_argument("--prompts", required=True)
    r.add_argument("--scores", nargs="+", required=True)
    r.add_argument("--counts")
    r.add_argument("--out", required=True)
    r.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
