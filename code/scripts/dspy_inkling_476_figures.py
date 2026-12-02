"""Audit primary sources and build issue #476 figures for the Inkling 2 Mini DSPy recipe.

Reads the local Inkling 2 Mini baseline JSONL, Mercury 2.5 held-out DSPy runs, and
the committed opponent split (`code/docs/opponent-split.json`), writes a reproducible
JSON snapshot plus three standalone light/dark HTML figures under
`artifacts/dspy-inkling-2-mini-476/`.

    /tmp/vgc-pilot/.venv/bin/python code/scripts/dspy_inkling_476_figures.py
"""
from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path

import repo_paths  # noqa: F401 -- puts src/ first on sys.path
from echarts_chart import write_chart

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "artifacts" / "dspy-inkling-2-mini-476"
SPLIT_PATH = REPO / "code" / "docs" / "opponent-split.json"
DEFAULT_INKLING_JSONL = Path.home() / "vgc-data" / "mask_lab_runs" / "inkling-2-mini" / "eval-masklab-darkbloom.jsonl"
DEFAULT_MERCURY_DIR = Path.home() / "vgc-data" / "mercury-dspy" / "heldout"

# Exact OpenRouter darkbloom/nvfp4 rates for thinkingmachines/inkling-2-mini ($ per 1M tokens),
# verified to $0.000000000 max absolute residual across all 268 priced baseline calls.
DARKBLOOM_RATES = {
    "uncached_input_per_m": 0.02625,
    "cached_input_per_m": 0.013125,
    "output_per_m": 0.105,
}
BUDGET_CAP_USD = 25.0

FAMILIES = [
    ("moves", "Moves\n(120)", 120),
    ("abilities", "Abilities\n(30)", 30),
    ("pokemon", "Whole\nPokémon (30)", 30),
    ("natures", "Natures\n(30)", 30),
    ("items", "Items\n(30)", 30),
    ("stats", "Stat\nPoints (30)", 30),
]

# Published Mercury 2.5 plain-prompt legal counts on the 270-task held-out Mask Lab grid
# (code/docs/dspy-structure-experiment.md, lines 180-185).
MERCURY_PLAIN_HELDOUT = {
    "off": {"pokemon": 3, "moves": 27, "items": 9, "abilities": 13, "natures": 22, "stats": 19},
    "low": {"pokemon": 6, "moves": 52, "items": 11, "abilities": 18, "natures": 21, "stats": 22},
    "medium": {"pokemon": 8, "moves": 77, "items": 17, "abilities": 13, "natures": 18, "stats": 16},
    "high": {"pokemon": 11, "moves": 91, "items": 20, "abilities": 19, "natures": 21, "stats": 21},
}

# Published Mercury 2.5 Phase 2 GEPA reflection ablation on 20 held-out starters (1,680 calls each;
# delta in pp vs. unoptimized legal-choice types at 59.1% pooled; code/docs/dspy-structure-experiment.md L164-172).
GEPA_ABLATION = {
    "levels": ["off", "low", "medium", "high"],
    "unoptimized_pooled_pct": 59.1,
    "baseline_pooled_pct": 32.3,
    "arms": [
        {
            "id": "self_mercury",
            "label": "Self-reflected (Mercury 2.5)",
            "pooled_pct": 60.1,
            "color": "#64748b",
            "deltas": [3.3, 2.1, 1.2, -2.6],
            "ci_lo": [-0.5, -1.2, -1.9, -6.9],
            "ci_hi": [7.4, 5.7, 4.3, 1.9],
        },
        {
            "id": "luna_unshaped",
            "label": "External, unshaped (GPT-6 Luna)",
            "pooled_pct": 56.5,
            "color": "#dc2626",
            "deltas": [6.4, 5.0, -7.4, -14.5],
            "ci_lo": [1.9, 1.0, -11.2, -18.6],
            "ci_hi": [11.4, 9.3, -3.6, -10.2],
        },
        {
            "id": "luna_shape_aware",
            "label": "External, shape-aware (GPT-6 Luna)",
            "pooled_pct": 64.6,
            "color": "#0f766e",
            "deltas": [3.6, 6.0, 7.6, 4.8],
            "ci_lo": [-0.2, 2.6, 2.9, 0.2],
            "ci_hi": [6.9, 9.0, 12.4, 9.0],
        },
    ],
}

# Verified snapshot from local primary runs (recomputed whenever local run logs are present).
VERIFIED_SNAPSHOT = {
    "inkling_baseline": {
        "tasks": 270,
        "legal": 128,
        "failed": 142,
        "transport_retries": 18,
        "cost_usd": 0.525107,
        "mean_prompt_tokens": 51282.4,
        "cache_hit_rate": 0.738367,
        "mean_completion_tokens": 10499.1,
        "mean_legal_completion_tokens": 8368.8,
        "mean_reasoning_tokens": 9509.9,
        "pricing_max_abs_err_usd": 0.0,
        "by_family": {
            "moves": {"n": 120, "legal": 22, "closed_book_rule": 74, "truncation": 24, "unmasked_edit": 0, "provider_empty": 0},
            "abilities": {"n": 30, "legal": 5, "closed_book_rule": 20, "truncation": 5, "unmasked_edit": 0, "provider_empty": 0},
            "pokemon": {"n": 30, "legal": 22, "closed_book_rule": 0, "truncation": 4, "unmasked_edit": 3, "provider_empty": 1},
            "natures": {"n": 30, "legal": 24, "closed_book_rule": 0, "truncation": 6, "unmasked_edit": 0, "provider_empty": 0},
            "items": {"n": 30, "legal": 27, "closed_book_rule": 2, "truncation": 0, "unmasked_edit": 0, "provider_empty": 1},
            "stats": {"n": 30, "legal": 28, "closed_book_rule": 0, "truncation": 1, "unmasked_edit": 1, "provider_empty": 0},
        },
        "failure_totals": {
            "illegal_move": 74,
            "illegal_ability": 20,
            "illegal_item": 2,
            "truncation": 40,
            "unmasked_edit": 4,
            "provider_empty": 2,
        },
    },
    "mercury_dspy_heldout": {
        "reflection_cost_usd": 0.196426,
        "task_compile_cost_usd": 0.706289,
        "levels": {
            "off": {"legal": 180, "mean_in": 21067, "mean_out": 157, "cost_usd": 0.2218,
                    "by_family": {"abilities": 27, "items": 19, "moves": 75, "natures": 30, "pokemon": 9, "stats": 20}},
            "low": {"legal": 183, "mean_in": 21069, "mean_out": 421, "cost_usd": 0.0871,
                    "by_family": {"abilities": 26, "items": 17, "moves": 82, "natures": 29, "pokemon": 7, "stats": 22}},
            "medium": {"legal": 219, "mean_in": 21089, "mean_out": 2752, "cost_usd": 0.1762,
                       "by_family": {"abilities": 29, "items": 25, "moves": 86, "natures": 30, "pokemon": 19, "stats": 30}},
            "high": {"legal": 252, "mean_in": 21091, "mean_out": 3273, "cost_usd": 0.1952,
                     "by_family": {"abilities": 30, "items": 24, "moves": 115, "natures": 30, "pokemon": 23, "stats": 30}},
        },
    },
}


def _classify_inkling_failure(row: dict) -> tuple[str, str]:
    """Return (chart_bucket, fine_bucket) for a non-legal Inkling baseline row."""
    err = row.get("error") or ""
    stage = row.get("stage")
    if row.get("finish_reason") == "length":
        return "truncation", "truncation"
    if stage == "preservation":
        return "unmasked_edit", "unmasked_edit"
    if stage == "validator":
        if "can't learn" in err or "invalid move" in err:
            return "closed_book_rule", "illegal_move"
        if "can't have" in err:
            return "closed_book_rule", "illegal_ability"
        return "closed_book_rule", "illegal_item"
    return "provider_empty", "provider_empty"


def _darkbloom_call_cost(prompt_tokens: float, cache_hit: float, output_tokens: float) -> float:
    """Dollar cost for one Inkling 2 Mini call on OpenRouter darkbloom/nvfp4."""
    uncached = prompt_tokens * (1.0 - cache_hit)
    cached = prompt_tokens * cache_hit
    return (
        uncached * DARKBLOOM_RATES["uncached_input_per_m"]
        + cached * DARKBLOOM_RATES["cached_input_per_m"]
        + output_tokens * DARKBLOOM_RATES["output_per_m"]
    ) / 1_000_000.0


def audit_inkling_baseline(jsonl_path: Path) -> dict:
    """Recompute exact Inkling 2 Mini baseline counts, token means, and pricing fit."""
    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    evaluated = [r for r in rows if r.get("status") != "transport"]
    by_family = {
        key: {"n": 0, "legal": 0, "closed_book_rule": 0, "truncation": 0, "unmasked_edit": 0, "provider_empty": 0}
        for key, _, _ in FAMILIES
    }
    fine = Counter()
    legal_out, diffs = [], []
    tot_in = tot_cached = tot_out = tot_reas = tot_cost = 0.0

    for row in evaluated:
        fam = by_family[row["task"]]
        fam["n"] += 1
        usage = row.get("usage") or {}
        pt = usage.get("prompt_tokens") or 0
        cd = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        ct = usage.get("completion_tokens") or 0
        rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        cost = usage.get("cost") or 0.0
        tot_in += pt
        tot_cached += cd
        tot_out += ct
        tot_reas += rt
        tot_cost += cost
        if cost > 0:
            est = _darkbloom_call_cost(pt, cd / pt if pt else 0.0, ct)
            diffs.append(abs(est - cost))
        if row.get("status") == "legal":
            fam["legal"] += 1
            legal_out.append(ct)
        else:
            chart_b, fine_b = _classify_inkling_failure(row)
            fam[chart_b] += 1
            fine[fine_b] += 1

    n = len(evaluated)
    return {
        "tasks": n,
        "legal": sum(v["legal"] for v in by_family.values()),
        "failed": sum(fine.values()),
        "transport_retries": len(rows) - n,
        "cost_usd": round(tot_cost, 6),
        "mean_prompt_tokens": round(tot_in / n, 1),
        "cache_hit_rate": round(tot_cached / tot_in, 6),
        "mean_completion_tokens": round(tot_out / n, 1),
        "mean_legal_completion_tokens": round(sum(legal_out) / len(legal_out), 1),
        "mean_reasoning_tokens": round(tot_reas / n, 1),
        "pricing_max_abs_err_usd": round(max(diffs) if diffs else 0.0, 9),
        "by_family": by_family,
        "failure_totals": {k: fine[k] for k in ("illegal_move", "illegal_ability", "illegal_item", "truncation", "unmasked_edit", "provider_empty")},
    }


def audit_mercury_dspy_heldout(heldout_dir: Path) -> dict:
    """Recompute exact Mercury 2.5 DSPy held-out Mask Lab counts, tokens, and costs."""
    program = json.loads((heldout_dir / "program.json").read_text())
    opt = program["optimizer"]
    levels = {}
    for lvl in ("off", "low", "medium", "high"):
        manifest = json.loads((heldout_dir / lvl / "manifest.json").read_text())
        fam_ok = Counter()
        tot_in = tot_out = tot_cost = 0.0
        for trial in manifest["trials"]:
            rec = json.loads((heldout_dir / lvl / "completions" / f"{trial['id']}.json").read_text())
            usage = (rec.get("response") or {}).get("usage") or {}
            tot_in += usage.get("prompt_tokens") or 0
            tot_out += usage.get("completion_tokens") or 0
            tot_cost += usage.get("cost") or 0.0
            if rec.get("valid"):
                fam_ok[trial["task"]] += 1
        n = len(manifest["trials"])
        levels[lvl] = {
            "legal": sum(fam_ok.values()),
            "mean_in": round(tot_in / n),
            "mean_out": round(tot_out / n),
            "cost_usd": round(tot_cost, 4),
            "by_family": {k: fam_ok[k] for k, _, _ in FAMILIES},
        }
    return {
        "reflection_cost_usd": round(opt["reflection_lm_cost_usd"], 6),
        "task_compile_cost_usd": round(opt["task_lm_cost_usd"], 6),
        "levels": levels,
    }


def load_opponent_split(split_path: Path = SPLIT_PATH) -> dict:
    """Read exact training/validation opponent counts and deduplication from opponent-split.json."""
    data = json.loads(split_path.read_text())
    train = list(data["training"])
    val = list(data["validation"])
    return {
        "n_distinct": len(data["input_order"]),
        "n_training": len(train),
        "n_validation": len(val),
        "n_overlap": len(set(train) & set(val)),
        "duplicates_dropped": dict(data["duplicates_dropped"]),
        "n_species_families": len(data["families"]),
        "n_heldout_tournament": 50,
    }


def compute_cost_scenarios(baseline_cost_usd: float, reflection_cost_usd: float,
                           mean_legal_out: float, mean_all_out: float,
                           eval_cache_rate: float) -> list[dict]:
    """Compute transparent, itemized OpenRouter (darkbloom/nvfp4) budget regimes."""
    specs = [
        ("target_compact", "DSPy target\n(4.5k out)", 22000, 4500.0, 4000.0, eval_cache_rate, 0.50),
        ("base_legal_length", "DSPy base-len\n(8.4k out)", 22000, mean_legal_out, mean_legal_out, eval_cache_rate, 0.50),
        ("worst_zero_cache", "DSPy 0%-cache\n(10.5k out)", 22000, mean_all_out, mean_all_out, 0.0, 0.0),
    ]
    rows = [{
        "id": "baseline_spent",
        "label": "Base Inkling\n(spent)",
        "arm_2a_usd": 0.0,
        "compile_task_usd": 0.0,
        "compile_reflect_usd": 0.0,
        "arm_2b_eval_usd": 0.0,
        "baseline_usd": round(baseline_cost_usd, 4),
        "total_usd": round(baseline_cost_usd, 4),
        "pct_of_cap": round(100.0 * baseline_cost_usd / BUDGET_CAP_USD, 2),
        "remaining_cap_usd": round(BUDGET_CAP_USD - baseline_cost_usd, 2),
    }]
    for sid, label, ptok, out_a, out_b, c_eval, c_comp in specs:
        arm_2a = 270 * _darkbloom_call_cost(ptok, c_eval, out_a)
        comp_task = 520 * _darkbloom_call_cost(ptok, c_comp, out_a)
        arm_2b_eval = 270 * _darkbloom_call_cost(ptok, c_eval, out_b)
        total = arm_2a + comp_task + reflection_cost_usd + arm_2b_eval
        rows.append({
            "id": sid,
            "label": label,
            "prompt_tokens": ptok,
            "output_tokens_eval": round(out_a),
            "eval_cache_hit": round(c_eval, 4),
            "compile_cache_hit": round(c_comp, 4),
            "arm_2a_usd": round(arm_2a, 4),
            "compile_task_usd": round(comp_task, 4),
            "compile_reflect_usd": round(reflection_cost_usd, 4),
            "arm_2b_eval_usd": round(arm_2b_eval, 4),
            "baseline_usd": 0.0,
            "total_usd": round(total, 4),
            "pct_of_cap": round(100.0 * total / BUDGET_CAP_USD, 2),
            "remaining_cap_usd": round(BUDGET_CAP_USD - total, 2),
        })
    return rows


def build_summary(inkling_jsonl: Path | None = None, mercury_dir: Path | None = None,
                  split_path: Path = SPLIT_PATH) -> dict:
    """Build complete data snapshot, reading local run logs when present or verified snapshot."""
    ink = audit_inkling_baseline(inkling_jsonl) if inkling_jsonl and inkling_jsonl.exists() else VERIFIED_SNAPSHOT["inkling_baseline"]
    merc = audit_mercury_dspy_heldout(mercury_dir) if mercury_dir and mercury_dir.exists() else VERIFIED_SNAPSHOT["mercury_dspy_heldout"]
    split = load_opponent_split(split_path)
    costs = compute_cost_scenarios(
        baseline_cost_usd=ink["cost_usd"],
        reflection_cost_usd=merc["reflection_cost_usd"],
        mean_legal_out=ink["mean_legal_completion_tokens"],
        mean_all_out=ink["mean_completion_tokens"],
        eval_cache_rate=ink["cache_hit_rate"],
    )
    return {
        "issue": 476,
        "darkbloom_rates": DARKBLOOM_RATES,
        "budget_cap_usd": BUDGET_CAP_USD,
        "opponent_split": split,
        "inkling_baseline": ink,
        "mercury_plain_heldout": MERCURY_PLAIN_HELDOUT,
        "mercury_dspy_heldout": merc,
        "gepa_ablation": GEPA_ABLATION,
        "cost_scenarios": costs,
    }


def _fig1_html(summary: dict) -> str:
    """Self-contained light/dark HTML architectural diagram for DSPy recipe and data split."""
    ink = summary["inkling_baseline"]
    merc_m = summary["mercury_dspy_heldout"]["levels"]["medium"]
    split = summary["opponent_split"]
    target = summary["cost_scenarios"][1]
    stress = summary["cost_scenarios"][3]
    esc = html.escape
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DSPy prompt optimization recipe and zero-contamination split for Inkling 2 Mini</title>
<style>
:root {{
  --bg: #fcfcfb; --surface: #f4f4f1; --surface2: #eaeae4; --ink: #0b0b0b; --ink2: #52514e;
  --border: #d8d7cf; --teal: #0f766e; --teal-bg: #e6f4f1; --blue: #2563eb; --blue-bg: #eaf1fe;
  --amber: #b45309; --amber-bg: #fef3c7; --violet: #6d28d9; --violet-bg: #f3e8ff;
  --red: #b91c1c; --red-bg: #fee2e2; --radius: 10px; color-scheme: light;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #161615; --surface: #1f1f1d; --surface2: #282825; --ink: #f2f1ee; --ink2: #a9a8a2;
    --border: #363632; --teal: #2dd4bf; --teal-bg: #122c2a; --blue: #60a5fa; --blue-bg: #172542;
    --amber: #fbbf24; --amber-bg: #31240e; --violet: #c084fc; --violet-bg: #291a3d;
    --red: #f87171; --red-bg: #361717; color-scheme: dark;
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--background, var(--bg)); color: var(--foreground, var(--ink));
  font: 14px/1.48 -apple-system, BlinkMacSystemFont, "Helvetica Neue", Helvetica, Arial, sans-serif;
}}
main {{ max-width: 960px; margin: 0 auto; padding: 20px 16px; }}
body.framed main {{ max-width: none; padding: 4px 0; }}
h1 {{ font-size: 19px; line-height: 1.25; margin: 0 0 4px; }}
.sub {{ color: var(--muted-foreground, var(--ink2)); margin: 0 0 16px; font-size: 13.5px; }}
.sec-label {{
  font-size: 11px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  color: var(--muted-foreground, var(--ink2)); margin: 14px 0 8px;
}}
.flow {{
  display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; align-items: stretch;
}}
.step {{
  background: var(--card, var(--surface)); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 12px 11px; display: flex; flex-direction: column; gap: 6px; position: relative;
}}
.step-num {{
  display: inline-flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 700;
  text-transform: uppercase; letter-spacing: .04em;
}}
.badge {{
  display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700;
}}
.b-teal {{ background: var(--teal-bg); color: var(--teal); }}
.b-blue {{ background: var(--blue-bg); color: var(--blue); }}
.b-amber {{ background: var(--amber-bg); color: var(--amber); }}
.b-violet {{ background: var(--violet-bg); color: var(--violet); }}
.b-red {{ background: var(--red-bg); color: var(--red); }}
.step h2 {{ font-size: 13.5px; line-height: 1.25; margin: 0; }}
.step p {{ font-size: 12px; color: var(--muted-foreground, var(--ink2)); margin: 0; }}
code {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 11px; background: var(--surface2); padding: 1px 4px; border-radius: 4px;
}}
.loop-note {{
  margin-top: 8px; padding: 9px 12px; border-radius: 8px; border: 1px dashed var(--teal);
  background: var(--teal-bg); font-size: 12.5px; color: var(--ink);
}}
.split-grid {{
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-top: 8px;
}}
.card {{
  background: var(--card, var(--surface)); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 12px 13px; display: flex; flex-direction: column; gap: 8px;
}}
.card h3 {{ font-size: 13.5px; margin: 0; }}
.pill-row {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.pill {{
  flex: 1 1 90px; border-radius: 7px; padding: 7px 8px; border: 1px solid var(--border);
  background: var(--bg);
}}
.pill strong {{ display: block; font-size: 14px; line-height: 1.15; }}
.pill span {{ display: block; font-size: 11px; color: var(--muted-foreground, var(--ink2)); margin-top: 2px; }}
.p-train {{ border-color: var(--blue); }}
.p-val {{ border-color: var(--amber); }}
.p-held {{ border-color: var(--red); }}
.p-eval {{ border-color: var(--teal); }}
.foot {{ margin-top: 12px; font-size: 12px; color: var(--muted-foreground, var(--ink2)); }}
@media (max-width: 820px) {{
  .flow {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .split-grid {{ grid-template-columns: 1fr; }}
}}
@media (max-width: 520px) {{
  .flow {{ grid-template-columns: 1fr; }}
}}
</style>
</head>
<body>
<main id="board">
  <h1>DSPy prompt optimization recipe and zero-contamination split for Inkling 2 Mini</h1>
  <p class="sub">Adapts the verified <code>mercury-dspy</code> stack (DSPy 3.4.1) to <code>thinkingmachines/inkling-2-mini</code> on OpenRouter (<code>darkbloom/nvfp4</code>), scoring legal candidates with the Foul Play ridge predictor on the {split["n_training"]} training opponents only.</p>

  <div class="sec-label">1. Compilation and evaluation architecture (<code>dspy_structure.py</code> + <code>dspy_optimize.py</code>)</div>
  <div class="flow">
    <div class="step">
      <div class="step-num"><span class="badge b-blue">Step 1</span> Signature</div>
      <h2><code>CompleteMaskedTeam</code></h2>
      <p>Typed inputs: <code>format</code>, <code>opponents</code> (Showdown pastes), <code>masked_team</code>, <code>requested_paths</code>. Mercury DSPy averages {merc_m["mean_in"]:,} tokens vs. Inkling's {ink["mean_prompt_tokens"]:,.0f} JSON prompt.</p>
    </div>
    <div class="step">
      <div class="step-num"><span class="badge b-teal">Step 2</span> Schema</div>
      <h2>Per-slot <code>legal-choices</code></h2>
      <p><code>legal_completion_type</code> builds per-path enums from <code>legal_options.py</code>: legal moves, item-compatible abilities, unheld items, natures, and Stat Points (0&ndash;32, <code>total &le; 66</code>).</p>
    </div>
    <div class="step">
      <div class="step-num"><span class="badge b-violet">Step 3</span> Adapter</div>
      <h2><code>LenientChatAdapter</code></h2>
      <p>Patch-only <code>[[ ## fills ## ]]</code> output (no JSON fallback, no full-team rewrite). Schema refusals become <code>Refused(reason)</code> so GEPA sees exact field violations.</p>
    </div>
    <div class="step">
      <div class="step-num"><span class="badge b-amber">Step 4</span> Metric</div>
      <h2>Validator + Ridge</h2>
      <p><code>0.0</code> if illegal; <code>0.5 + 0.5 &times; ridge</code> if Showdown-legal, scored in &lt;5 ms by <code>predictor_team_only</code> on the {split["n_training"]} training opponents (RMSE 0.0913).</p>
    </div>
    <div class="step">
      <div class="step-num"><span class="badge b-teal">Step 5</span> Optimizer</div>
      <h2><code>dspy.GEPA</code> (<code>light</code>)</h2>
      <p><code>ShapeAwareProposer</code> gives GPT-6 Luna compacted answer schemas + <code>ANSWER_CONTRACT</code> (preserves <code>evs.total</code>) and exports frozen <code>program.json</code>.</p>
    </div>
  </div>
  <div class="loop-note">
    <strong>Feedback loop &amp; #474 caveat:</strong> GEPA mutates only the shared instruction text while every task keeps its own typed schema. Because #474 measured <code>predictor_team_only</code> at <em>r</em> = 0.695 overall (<em>r</em> = 0.270 outside Whole Pok&eacute;mon; 45.8% clipped to 0%), the <code>0 &rarr; 0.5</code> legality step stays primary and ridge breaks ties among legal fills.
  </div>

  <div class="sec-label">2. Zero-contamination splits and verified OpenRouter cost envelope</div>
  <div class="split-grid">
    <div class="card">
      <h3>Starting teams (disjoint)</h3>
      <div class="pill-row">
        <div class="pill p-train"><strong>12 train</strong><span>84 compile tasks (seed 20261015)</span></div>
        <div class="pill p-val"><strong>8 dev</strong><span>56 GEPA selection tasks</span></div>
        <div class="pill p-eval"><strong>5 Mask Lab eval</strong><span>270 held-out tasks (seed 22)</span></div>
      </div>
      <p style="font-size:12px;color:var(--muted-foreground,var(--ink2));margin:0">Compile starters exclude all 5 Mask Lab starters, all 20 reasoning-study starters, and every meta-pool team.</p>
    </div>
    <div class="card">
      <h3>Opponents (<code>opponent-split.json</code>)</h3>
      <div class="pill-row">
        <div class="pill p-train"><strong>{split["n_training"]} train</strong><span>Compile prompt &amp; ridge fit</span></div>
        <div class="pill p-val"><strong>{split["n_validation"]} unseen val</strong><span>Never in GEPA or ridge</span></div>
        <div class="pill p-held"><strong>{split["n_heldout_tournament"]} held-out</strong><span>Ranks 51&ndash;100 untouched</span></div>
      </div>
      <p style="font-size:12px;color:var(--muted-foreground,var(--ink2));margin:0">{split["n_distinct"]} distinct top-50 teams (<code>MB494</code> deduplicated into <code>MB493</code>), grouped into {split["n_species_families"]} species-distance clusters before splitting.</p>
    </div>
    <div class="card">
      <h3>Budget &amp; failure coverage</h3>
      <div class="pill-row">
        <div class="pill p-eval"><strong>140 / 142</strong><span>98.6% of base failures targeted</span></div>
        <div class="pill p-train"><strong>${esc(f"{target['total_usd']:.2f}")}&ndash;${esc(f"{stress['total_usd']:.2f}")}</strong><span>DSPy total (4.4&ndash;7.9% of $25)</span></div>
      </div>
      <p style="font-size:12px;color:var(--muted-foreground,var(--ink2));margin:0">Darkbloom rates verified to $0.000000000 residual across 268 baseline calls ($0.525 spent). Leaves &gt;$23 of the $25 cap for Unsloth SFT/RL.</p>
    </div>
  </div>
  <p class="foot">Sources: <code>code/scripts/dspy_structure.py</code>, <code>code/scripts/dspy_optimize.py</code>, <code>code/scripts/mercury_dspy_grid.py</code>, <code>code/docs/opponent-split.json</code>, <code>code/docs/mask-lab-foul-play-474.md</code>, and local baseline logs.</p>
</main>
<script>
if (getComputedStyle(document.documentElement).getPropertyValue("--background").trim()) {{
  document.body.classList.add("framed");
}}
</script>
</body>
</html>
"""


def _fig2_option(summary: dict) -> dict:
    """ECharts option for Figure 2: Inkling base failures (top) + Mercury 2.5 DSPy lift (bottom)."""
    ink_fam = summary["inkling_baseline"]["by_family"]
    merc_dspy = summary["mercury_dspy_heldout"]["levels"]
    merc_plain = summary["mercury_plain_heldout"]
    labels = [lbl for _, lbl, _ in FAMILIES]

    def pct(val: int, n: int) -> float:
        return round(100.0 * val / n, 1)

    top_cats = [
        ("Legal (128)", "legal", "#0f766e"),
        ("Closed-book rule miss (96)", "closed_book_rule", "#d97706"),
        ("Length truncation (40)", "truncation", "#dc2626"),
        ("Unmasked edit (4)", "unmasked_edit", "#7c3aed"),
        ("Empty / error (2)", "provider_empty", "#9ca3af"),
    ]
    series = []
    for name, field, color in top_cats:
        data = [{"value": pct(ink_fam[k][field], n), "count": ink_fam[k][field], "total": n} for k, _, n in FAMILIES]
        series.append({
            "name": name,
            "type": "bar",
            "stack": "inkling",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "itemStyle": {"color": color},
            "emphasis": {"focus": "series"},
            "data": data,
        })

    bottom_arms = [
        ("Plain, medium (55.2%)", merc_plain["medium"], "#94a3b8"),
        ("DSPy, medium (81.1%)", merc_dspy["medium"]["by_family"], "#2563eb"),
        ("Plain, high (67.8%)", merc_plain["high"], "#5eead4"),
        ("DSPy, high (93.3%)", merc_dspy["high"]["by_family"], "#0f766e"),
    ]
    for name, counts, color in bottom_arms:
        data = [{"value": pct(counts[k], n), "count": counts[k], "total": n} for k, _, n in FAMILIES]
        series.append({
            "name": name,
            "type": "bar",
            "barGap": "10%",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "itemStyle": {"color": color},
            "emphasis": {"focus": "series"},
            "data": data,
        })

    return {
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": "js:ps => { const h = '<b>' + ps[0].axisValue.replace(/\\n/g, ' ') + '</b>'; return [h, ...ps.filter(p => p.data.value > 0).map(p => p.marker + ' ' + p.seriesName + ': <b>' + p.data.value.toFixed(1) + '%</b> (' + p.data.count + '/' + p.data.total + ')')].join('<br>'); }",
        },
        "title": [
            {"text": "A. Base Inkling 2 Mini outcomes (270 tasks, 47.4% legal)", "left": 0, "top": 4, "textStyle": {"fontSize": 13, "fontWeight": 600, "color": "#0b0b0b"}},
            {"text": "B. Mercury 2.5 plain vs. shape-aware DSPy (270 tasks)", "left": 0, "top": 360, "textStyle": {"fontSize": 13, "fontWeight": 600, "color": "#0b0b0b"}},
        ],
        "legend": [
            {"top": 28, "left": 0, "itemWidth": 11, "itemHeight": 9, "itemGap": 9, "textStyle": {"fontSize": 11}, "data": [c[0] for c in top_cats]},
            {"top": 384, "left": 0, "itemWidth": 11, "itemHeight": 9, "itemGap": 9, "textStyle": {"fontSize": 11}, "data": [a[0] for a in bottom_arms]},
        ],
        "grid": [
            {"left": 54, "right": 14, "top": 106, "height": 196},
            {"left": 54, "right": 14, "top": 448, "height": 196},
        ],
        "xAxis": [
            {"type": "category", "gridIndex": 0, "data": labels, "axisLabel": {"fontSize": 10.5, "interval": 0, "lineHeight": 13}},
            {"type": "category", "gridIndex": 1, "data": labels, "axisLabel": {"fontSize": 10.5, "interval": 0, "lineHeight": 13}},
        ],
        "yAxis": [
            {"type": "value", "gridIndex": 0, "min": 0, "max": 100, "name": "Tasks (%)", "nameLocation": "middle", "nameGap": 38, "axisLabel": {"formatter": "{value}%"}},
            {"type": "value", "gridIndex": 1, "min": 0, "max": 100, "name": "Legal (%)", "nameLocation": "middle", "nameGap": 38, "axisLabel": {"formatter": "{value}%"}},
        ],
        "series": series,
    }


def _fig3_option(summary: dict) -> dict:
    """ECharts option for Figure 3: GEPA reflection ablation (top) + OpenRouter cost audit (bottom)."""
    ab = summary["gepa_ablation"]
    costs = summary["cost_scenarios"]
    series = []
    for idx, arm in enumerate(ab["arms"]):
        series.append({
            "name": arm["label"],
            "type": "bar",
            "barGap": "14%",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "itemStyle": {"color": arm["color"]},
            "emphasis": {"focus": "series"},
            "data": list(arm["deltas"]),
        })
        ci_rows = [[i, lo, hi, d] for i, (lo, hi, d) in enumerate(zip(arm["ci_lo"], arm["ci_hi"], arm["deltas"]))]
        series.append({
            "name": f"{arm['label']} 95% CI",
            "type": "custom",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "silent": True,
            "tooltip": {"show": False},
            "z": 10,
            "renderItem": (
                "js:(params, api) => {"
                f"const idx = {idx}, xIdx = api.value(0), lo = api.value(1), hi = api.value(2), val = api.value(3);"
                "const layout = api.barLayout({barGap:'14%', count:3});"
                "const xOff = layout[idx].offsetCenter;"
                "const pLo = api.coord([xIdx, lo]), pHi = api.coord([xIdx, hi]);"
                "const x = pLo[0] + xOff, cap = 3.5;"
                "const dark = matchMedia('(prefers-color-scheme: dark)').matches;"
                "const col = dark ? '#f2f1ee' : '#0b0b0b';"
                "const txt = (val >= 0 ? '+' : '') + val.toFixed(1);"
                "const ty = val >= 0 ? pHi[1] - 5 : pLo[1] + 12;"
                "return {type:'group', children:["
                "{type:'line', shape:{x1:x, y1:pLo[1], x2:x, y2:pHi[1]}, style:{stroke:col, lineWidth:1.35}},"
                "{type:'line', shape:{x1:x-cap, y1:pLo[1], x2:x+cap, y2:pLo[1]}, style:{stroke:col, lineWidth:1.35}},"
                "{type:'line', shape:{x1:x-cap, y1:pHi[1], x2:x+cap, y2:pHi[1]}, style:{stroke:col, lineWidth:1.35}},"
                "{type:'text', style:{text:txt, x:x, y:ty, textAlign:'center', textVerticalAlign:val >= 0 ? 'bottom' : 'top', fill:col, font:'600 10px -apple-system,BlinkMacSystemFont,Helvetica,Arial,sans-serif'}}]};}"
            ),
            "data": ci_rows,
        })

    cost_cats = [c["label"] for c in costs]
    cost_stages = [
        ("Spent baseline", "baseline_usd", "#94a3b8"),
        ("Arm 2A transfer", "arm_2a_usd", "#2563eb"),
        ("Arm 2B compile (Inkling)", "compile_task_usd", "#0f766e"),
        ("Arm 2B reflect (Luna)", "compile_reflect_usd", "#d97706"),
        ("Arm 2B eval", "arm_2b_eval_usd", "#7c3aed"),
    ]
    for idx, (name, field, color) in enumerate(cost_stages):
        is_last = idx == len(cost_stages) - 1
        entry = {
            "name": name,
            "type": "bar",
            "stack": "usd",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "itemStyle": {"color": color},
            "emphasis": {"focus": "series"},
            "data": [
                {
                    "value": round(c[field], 3),
                    "total": c["total_usd"],
                    "total_str": f"${c['total_usd']:.2f}",
                    "pct": c["pct_of_cap"],
                }
                for c in costs
            ],
        }
        if is_last:
            entry["label"] = {
                "show": True,
                "position": "right",
                "fontSize": 10.5,
                "fontWeight": 600,
                "color": "#0b0b0b",
                "formatter": "js:p => p.data.total_str + ' (' + p.data.pct.toFixed(1) + '%)'",
            }
        series.append(entry)

    return {
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": (
                "js:ps => {"
                "const isUsd = ps[0].axisIndex === 1;"
                "const lines = ['<b>' + ps[0].axisValue.replace(/\\n/g, ' ') + '</b>'];"
                "for (const p of ps) {"
                "  if (p.seriesType === 'custom') continue;"
                "  const v = typeof p.data === 'object' ? p.data.value : p.value;"
                "  if (isUsd && !v) continue;"
                "  const txt = isUsd ? '$' + Number(v).toFixed(3) : (v >= 0 ? '+' : '') + Number(v).toFixed(1) + ' pp';"
                "  lines.push(p.marker + ' ' + p.seriesName + ': <b>' + txt + '</b>');"
                "}"
                "if (isUsd && ps[0].data && ps[0].data.total != null) {"
                "  lines.push('Total: <b>' + ps[0].data.total_str + '</b> (' + ps[0].data.pct.toFixed(1) + '% of $25 cap)');"
                "}"
                "return lines.join('<br>');}"
            ),
        },
        "title": [
            {"text": "A. GEPA reflection ablation (Δ pp vs. unoptimized 59.1%)", "left": 0, "top": 4, "textStyle": {"fontSize": 13, "fontWeight": 600, "color": "#0b0b0b"}},
            {"text": "B. OpenRouter darkbloom/nvfp4 cost vs. $25 cap", "left": 0, "top": 388, "textStyle": {"fontSize": 13, "fontWeight": 600, "color": "#0b0b0b"}},
        ],
        "legend": [
            {"top": 28, "left": 0, "itemWidth": 11, "itemHeight": 9, "itemGap": 9, "textStyle": {"fontSize": 11}, "data": [a["label"] for a in ab["arms"]]},
            {"top": 412, "left": 0, "itemWidth": 11, "itemHeight": 9, "itemGap": 9, "textStyle": {"fontSize": 11}, "data": [s[0] for s in cost_stages]},
        ],
        "grid": [
            {"left": 56, "right": 14, "top": 98, "height": 244},
            {"left": 116, "right": 92, "top": 484, "height": 182},
        ],
        "xAxis": [
            {"type": "category", "gridIndex": 0, "data": ["Off", "Low", "Medium", "High"], "name": "Reasoning effort", "nameLocation": "middle", "nameGap": 24, "axisLabel": {"fontSize": 11}},
            {"type": "value", "gridIndex": 1, "min": 0, "max": 2.5, "interval": 0.5, "name": "Total cost (USD)", "nameLocation": "middle", "nameGap": 26, "axisLabel": {"formatter": "${value}", "fontSize": 10.5}},
        ],
        "yAxis": [
            {"type": "value", "gridIndex": 0, "min": -24, "max": 18, "interval": 6, "name": "Legality Δ (pp)", "nameLocation": "middle", "nameGap": 40, "axisLabel": {"formatter": "{value} pp", "fontSize": 10.5}},
            {"type": "category", "gridIndex": 1, "inverse": True, "data": cost_cats, "axisLabel": {"fontSize": 10.5, "lineHeight": 13}},
        ],
        "series": series,
    }


def write_all(out_dir: Path = OUT_DIR, inkling_jsonl: Path | None = DEFAULT_INKLING_JSONL,
              mercury_dir: Path | None = DEFAULT_MERCURY_DIR, split_path: Path = SPLIT_PATH) -> dict:
    """Build summary.json and all three issue #476 HTML artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = build_summary(inkling_jsonl, mercury_dir, split_path)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "fig1_pipeline_and_split.html").write_text(_fig1_html(summary))

    ink = summary["inkling_baseline"]
    write_chart(
        _fig2_option(summary),
        out_dir / "fig2_failures_and_mercury_lift.html",
        title="Inkling 2 Mini failure anatomy vs. Mercury 2.5 DSPy lift across 270-task Mask Lab grids",
        subtitle=(
            "Top: 140 of 142 base Inkling 2 Mini failures on 5 random HPS starters (98.6% target; recipe not yet run on Inkling) are closed-book rule misses (96), "
            "reasoning-loop truncations (40), or unmasked-field edits (4). Bottom: on a parallel 270-mask tournament-starter grid of the same family mix, "
            "Mercury 2.5 shape-aware DSPy raised medium legality from 55.2% to 81.1% and high from 67.8% to 93.3%."
        ),
        note=(
            f"Base Inkling 2 Mini (regmb@16384, darkbloom/nvfp4, 5 random HPS starters): {ink['legal']}/{ink['tasks']} legal (47.4%), "
            f"{ink['mean_prompt_tokens']:,.0f} mean prompt tokens (73.8% cached), ${ink['cost_usd']:.4f} total; "
            "18 retried transport errors excluded from per-task outcomes. "
            "Mercury 2.5 DSPy (dspy-optimize-luna4-20261016, 5 held-out tournament starters, 0/270 task-ID overlap): "
            "21,089 mean prompt tokens, $0.680 total across all 4 reasoning settings."
        ),
        height=690,
        dark={"#5eead4": "#14b8a6", "#94a3b8": "#64748b"},
    )

    write_chart(
        _fig3_option(summary),
        out_dir / "fig3_gepa_ablation_and_cost.html",
        title="GEPA reflection ablation and OpenRouter (darkbloom/nvfp4) budget audit",
        subtitle=(
            "Top: 20 held-out starters (1,680 calls/arm) show why ShapeAwareProposer is required — without answer shapes, "
            "GPT-6 Luna dropped evs.total and crashed legality by -14.5 pp at high reasoning. "
            "Bottom: every Inkling 2 Mini DSPy cost scenario stays under 8% of the $25.00 map budget cap."
        ),
        note=(
            "Top whiskers: 95% starter-cluster bootstrap CIs from code/docs/dspy-structure-experiment.md (pooled legality: baseline 32.3%, "
            "unoptimized legal-choices 59.1%, Mercury self-reflected 60.1%, unshaped GPT-6 Luna 56.5%, shape-aware GPT-6 Luna 64.6%). "
            "Bottom rates verified to $0.000000000 max residual across 268 priced Darkbloom calls: $0.02625/M uncached input, "
            "$0.013125/M cached input, $0.105/M output; GPT-6 Luna reflection uses measured $0.1964 cost from program.json; "
            "DSPy prompts use a conservative 22,000 tokens (measured Mercury DSPy mean is 21,089 for 48 opponents, smaller for 39 training opponents)."
        ),
        height=715,
        dark={"#94a3b8": "#64748b"},
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--inkling-jsonl", type=Path, default=DEFAULT_INKLING_JSONL)
    parser.add_argument("--mercury-dir", type=Path, default=DEFAULT_MERCURY_DIR)
    args = parser.parse_args()
    summary = write_all(args.out, args.inkling_jsonl, args.mercury_dir)
    target = summary["cost_scenarios"][1]
    stress = summary["cost_scenarios"][3]
    print(
        f"wrote {args.out}: Inkling {summary['inkling_baseline']['legal']}/{summary['inkling_baseline']['tasks']} legal "
        f"(${summary['inkling_baseline']['cost_usd']:.4f}, fit err ${summary['inkling_baseline']['pricing_max_abs_err_usd']:.9f}); "
        f"DSPy target ${target['total_usd']:.2f} ({target['pct_of_cap']:.1f}% of $25), "
        f"stress ${stress['total_usd']:.2f} ({stress['pct_of_cap']:.1f}% of $25)"
    )


if __name__ == "__main__":
    main()
