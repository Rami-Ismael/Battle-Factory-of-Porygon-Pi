"""Build the standalone interactive project website for #708 with embedded PokeAPI sprites.

Writes:
  notes/reports/role-edit-counterfactual-708/index.html
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SPRITE_STORES = [
    ROOT / "notes" / "Blog" / "visuals" / "search-loop" / "sprites",
    ROOT / "notes" / "reports" / "species-option-limit-683" / "extra-sprites",
]

SPRITE_IDS = [
    "pelipper",
    "politoed",
    "farigiraf",
    "incineroar",
    "kingambit",
    "dragonite",
    "torkoal",
    "ninetales",
    "venusaur",
    "basculegion",
    "excadrill",
    "hatterene",
    "dragapult",
    "altaria",
]


def load_sprites() -> dict[str, str]:
    out: dict[str, str] = {}
    for sid in SPRITE_IDS:
        path = next((store / f"{sid}.png" for store in SPRITE_STORES if (store / f"{sid}.png").exists()), None)
        if path is None:
            raise FileNotFoundError(f"Sprite not found for {sid}")
        out[sid] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    return out


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Causal Counterfactual Evaluation of Base OLMo Models (#708)</title>
<style>
:root {
  --bg: var(--background, #ffffff);
  --ink: var(--foreground, #171c26);
  --muted: var(--muted-foreground, #5a6475);
  --card-bg: var(--card, #f6f8fb);
  --card-alt: var(--secondary, #eef2f7);
  --border-col: var(--border, #d8dee9);
  --primary-col: var(--primary, #2563eb);
  --primary-fg: var(--primary-foreground, #ffffff);
  --good: var(--success, #0f8a5f);
  --good-bg: rgba(15, 138, 95, 0.11);
  --warn: var(--warning, #c47a00);
  --warn-bg: rgba(196, 122, 0, 0.12);
  --bad: var(--destructive, #c92a2a);
  --bad-bg: rgba(201, 42, 42, 0.11);
  --violet: #6d28d9;
  --violet-bg: rgba(109, 40, 217, 0.11);
  --blue-bg: rgba(37, 99, 235, 0.11);
  --code-bg: var(--code-background, #eef2f7);
  --code-ink: var(--foreground, #171c26);
  --rad: var(--radius, 12px);
  --sans: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
  --mono: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace);
}

@media (prefers-color-scheme: dark) {
  :root:not([data-t3]) {
    --bg: #0f131a;
    --ink: #e8edf5;
    --muted: #98a4b8;
    --card-bg: #171c26;
    --card-alt: #1f2633;
    --border-col: #2d3748;
    --primary-col: #4f8cff;
    --good: #2dd4a0;
    --good-bg: rgba(45, 212, 160, 0.13);
    --warn: #f5b942;
    --warn-bg: rgba(245, 185, 66, 0.14);
    --bad: #f87171;
    --bad-bg: rgba(248, 113, 113, 0.14);
    --violet: #b794f4;
    --violet-bg: rgba(183, 148, 244, 0.14);
    --blue-bg: rgba(79, 140, 255, 0.14);
    --code-bg: #111620;
    --code-ink: #e8edf5;
  }
  html:not([data-t3]) body { background: var(--bg); }
}

* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font-family: var(--sans);
  color: var(--ink);
  line-height: 1.6;
  font-size: 15px;
}

.page {
  max-width: 980px;
  margin: 0 auto;
  padding: 8px 4px 48px;
}

/* Top navigation bar */
.nav {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 14px;
  margin-bottom: 28px;
  background: var(--card-bg);
  border: 1px solid var(--border-col);
  border-radius: var(--rad);
}
.nav-brand {
  font-weight: 700;
  font-size: 13px;
  letter-spacing: 0.03em;
  text-transform: uppercase;
  color: var(--primary-col);
}
.nav-links {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.nav-links a {
  text-decoration: none;
  color: var(--muted);
  font-size: 13px;
  font-weight: 600;
  padding: 5px 10px;
  border-radius: 999px;
  transition: background 0.15s, color 0.15s;
}
.nav-links a:hover {
  background: var(--card-alt);
  color: var(--ink);
}

/* Hero */
.hero {
  padding: 8px 0 32px;
  border-bottom: 1px solid var(--border-col);
  margin-bottom: 40px;
}
.eyebrow {
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--primary-col);
  margin-bottom: 10px;
}
h1 {
  font-size: clamp(24px, 3.6vw, 34px);
  line-height: 1.18;
  margin: 0 0 14px;
  letter-spacing: -0.02em;
}
.hero-lede {
  font-size: 16px;
  color: var(--muted);
  max-width: 72ch;
  margin: 0 0 24px;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 14px;
}
.kpi {
  background: var(--card-bg);
  border: 1px solid var(--border-col);
  border-radius: var(--rad);
  padding: 16px;
}
.kpi-num {
  font-size: 20px;
  font-weight: 800;
  margin-bottom: 4px;
}
.kpi-lbl {
  font-size: 13px;
  color: var(--muted);
  line-height: 1.45;
}

/* Section rhythm */
section {
  margin-bottom: 52px;
  scroll-margin-top: 20px;
}
.sec-tag {
  display: inline-block;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--primary-col);
  background: var(--blue-bg);
  padding: 3px 10px;
  border-radius: 999px;
  margin-bottom: 10px;
}
h2 {
  font-size: 23px;
  line-height: 1.25;
  margin: 0 0 8px;
  letter-spacing: -0.01em;
}
.sec-desc {
  color: var(--muted);
  margin: 0 0 22px;
  max-width: 74ch;
}

/* Interactive Condition Selector */
.pill-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 20px;
}
.pill {
  appearance: none;
  border: 1.5px solid var(--border-col);
  background: var(--card-bg);
  color: var(--ink);
  border-radius: 999px;
  padding: 8px 14px;
  font: 600 13.5px var(--sans);
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  transition: border-color 0.15s, background 0.15s, transform 0.1s;
}
.pill:hover { border-color: var(--primary-col); }
.pill[aria-selected="true"] {
  background: var(--primary-col);
  border-color: var(--primary-col);
  color: var(--primary-fg);
}
.pill .dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: currentColor;
  opacity: 0.7;
}

/* Condition stage card */
.stage {
  background: var(--card-bg);
  border: 1px solid var(--border-col);
  border-radius: var(--rad);
  padding: 22px;
}
.stage-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 14px;
  margin-bottom: 18px;
  padding-bottom: 16px;
  border-bottom: 1px solid var(--border-col);
}
.stage-title-wrap {
  display: flex;
  align-items: center;
  gap: 14px;
}
.sprite-lg {
  width: 60px;
  height: 60px;
  image-rendering: pixelated;
  background: var(--card-alt);
  border: 1px solid var(--border-col);
  border-radius: 12px;
  padding: 4px;
  flex-shrink: 0;
}
.sprite-sm {
  width: 40px;
  height: 40px;
  image-rendering: pixelated;
  flex-shrink: 0;
}
.stage-title {
  font-size: 20px;
  font-weight: 800;
  margin: 0 0 4px;
}
.stage-sub {
  font-size: 14px;
  color: var(--muted);
  margin: 0;
}
.inv-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.badge {
  font-size: 12px;
  font-weight: 700;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid transparent;
}
.badge.good { background: var(--good-bg); color: var(--good); border-color: color-mix(in srgb, var(--good) 30%, transparent); }
.badge.warn { background: var(--warn-bg); color: var(--warn); border-color: color-mix(in srgb, var(--warn) 30%, transparent); }
.badge.bad  { background: var(--bad-bg);  color: var(--bad);  border-color: color-mix(in srgb, var(--bad) 30%, transparent); }
.badge.violet { background: var(--violet-bg); color: var(--violet); border-color: color-mix(in srgb, var(--violet) 30%, transparent); }
.badge.blue { background: var(--blue-bg); color: var(--primary-col); border-color: color-mix(in srgb, var(--primary-col) 30%, transparent); }

/* Diff comparison columns */
.diff-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
  gap: 16px;
  margin-bottom: 18px;
}
.diff-col {
  background: var(--card-alt);
  border: 1px solid var(--border-col);
  border-radius: var(--rad);
  padding: 16px;
}
.diff-col-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 12px;
  font-size: 13px;
  font-weight: 700;
}
.mon-line {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 10px;
}
.paste {
  font-family: var(--mono);
  font-size: 12px;
  line-height: 1.55;
  background: var(--code-bg);
  color: var(--code-ink);
  border: 1px solid var(--border-col);
  border-radius: 8px;
  padding: 12px 14px;
  margin: 0;
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-word;
}
.hl-same { display: inline-block; background: var(--warn-bg); color: var(--warn); padding: 0 5px; border-radius: 4px; font-weight: 700; }
.hl-add  { display: inline-block; background: var(--good-bg); color: var(--good); padding: 0 5px; border-radius: 4px; font-weight: 700; }
.hl-del  { display: inline-block; background: var(--bad-bg);  color: var(--bad);  padding: 0 5px; border-radius: 4px; font-weight: 700; }

/* Prediction triplet */
.pred-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 12px;
}
.pred-card {
  border-radius: 10px;
  padding: 14px;
  border: 1px solid var(--border-col);
  background: var(--card-alt);
}
.pred-card.good { border-left: 4px solid var(--good); }
.pred-card.warn { border-left: 4px solid var(--warn); }
.pred-card.bad  { border-left: 4px solid var(--bad); }
.pred-k {
  font-size: 11.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  margin-bottom: 4px;
}
.pred-v {
  font-size: 13.5px;
  line-height: 1.45;
}

/* Guardrail box */
.guardrail {
  margin-top: 20px;
  background: var(--warn-bg);
  border: 1.5px solid color-mix(in srgb, var(--warn) 45%, transparent);
  border-radius: var(--rad);
  padding: 18px 20px;
}
.guardrail h3 {
  margin: 0 0 8px;
  font-size: 16px;
  color: var(--warn);
}
.guardrail p { margin: 0 0 12px; font-size: 14px; }
.partner-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}
.partner-chip {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  background: var(--card-bg);
  border: 1px solid var(--border-col);
  border-radius: 999px;
  padding: 4px 12px 4px 6px;
  font-size: 13px;
  font-weight: 600;
}
.partner-chip img { width: 28px; height: 28px; image-rendering: pixelated; }

/* Prompt & Readout Section */
.two-col {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
  gap: 18px;
}
.card {
  background: var(--card-bg);
  border: 1px solid var(--border-col);
  border-radius: var(--rad);
  padding: 20px;
}
.card h3 {
  margin: 0 0 8px;
  font-size: 17px;
}
.card p {
  margin: 0 0 12px;
  font-size: 14px;
  color: var(--muted);
}
.cursor-line {
  margin-top: 10px;
  padding: 10px 12px;
  border-radius: 8px;
  border: 1.5px dashed var(--primary-col);
  background: var(--blue-bg);
  font-size: 13px;
  font-weight: 600;
  color: var(--primary-col);
}

/* Interactive Metric Sandbox */
.sim-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
  gap: 18px;
  margin-bottom: 18px;
}
.bar-row {
  margin-bottom: 14px;
}
.bar-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 13px;
  margin-bottom: 4px;
}
.bar-name {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-weight: 700;
}
.bar-name img { width: 26px; height: 26px; image-rendering: pixelated; }
.bar-track {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.bar-line {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 11.5px;
  color: var(--muted);
}
.bar-lbl { width: 46px; flex-shrink: 0; font-family: var(--mono); }
.bar-fill-wrap {
  flex: 1;
  height: 10px;
  background: var(--card-alt);
  border-radius: 999px;
  overflow: hidden;
}
.bar-fill {
  height: 100%;
  border-radius: 999px;
  transition: width 0.35s ease;
}
.bar-fill.orig { background: var(--primary-col); }
.bar-fill.edit { background: #e8590c; }
.bar-val { width: 40px; text-align: right; font-family: var(--mono); font-size: 11.5px; }

.metric-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 12px;
  margin-top: 16px;
}
.metric-box {
  background: var(--card-alt);
  border: 1px solid var(--border-col);
  border-radius: 10px;
  padding: 14px;
}
.metric-box .mk { font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.metric-box .mv { font-size: 22px; font-weight: 800; margin: 4px 0; font-family: var(--mono); }
.metric-box .md { font-size: 12.5px; color: var(--muted); line-height: 1.4; }

/* Triple Attribution */
.tri-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 14px;
  margin-bottom: 18px;
}
.eq-card {
  background: var(--good-bg);
  border: 1.5px solid color-mix(in srgb, var(--good) 45%, transparent);
  border-radius: var(--rad);
  padding: 18px 20px;
  text-align: center;
}
.eq {
  font-family: var(--mono);
  font-size: 15px;
  font-weight: 700;
  margin: 0 0 8px;
  overflow-x: auto;
}
.eq-sub {
  font-size: 13.5px;
  color: var(--muted);
  margin: 0;
}

/* Execution Timeline */
.timeline {
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.step {
  display: grid;
  grid-template-columns: 76px 1fr;
  gap: 16px;
  align-items: start;
  background: var(--card-bg);
  border: 1px solid var(--border-col);
  border-radius: var(--rad);
  padding: 18px 20px;
}
.step-num {
  font-size: 12px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  text-align: center;
  padding: 8px 6px;
  border-radius: 10px;
  background: var(--blue-bg);
  color: var(--primary-col);
}
.step.first .step-num {
  background: var(--primary-col);
  color: var(--primary-fg);
}
.step h3 { margin: 0 0 6px; font-size: 16.5px; }
.step p { margin: 0; font-size: 14px; color: var(--muted); }

footer {
  margin-top: 32px;
  padding-top: 18px;
  border-top: 1px solid var(--border-col);
  font-size: 13px;
  color: var(--muted);
}
</style>
</head>
<body>
<div class="page">

  <nav class="nav" aria-label="Section navigation">
    <span class="nav-brand">Issue #708 · Causal Counterfactual Plan</span>
    <div class="nav-links">
      <a href="#ladder">1. Six Conditions</a>
      <a href="#prompt">2. Prompt &amp; Readouts</a>
      <a href="#metrics">3. Metrics &amp; Outcomes</a>
      <a href="#attribution">4. Triple Attribution</a>
      <a href="#roadmap">5. What to Do First</a>
    </div>
  </nav>

  <header class="hero">
    <div class="eyebrow">Parent Map #515 · Open-Data Base OLMo Scaling &amp; Causal Reasoning</div>
    <h1>Do Base Language Models Reason Over Battle Mechanics, or Rely on Species &amp; Keyword Priming?</h1>
    <p class="hero-lede">
      A six-condition causal counterfactual benchmark on base OLMo 2 (1B–32B) and OLMo 3 (7B) models. By pairing exact open-corpus pretraining counts (Infini-gram) with an executable game-theoretic battle oracle (Rust Foul Play) across a pre-cutoff format and a zero-exposure post-cutoff format, every shortcut hypothesis is cleanly separated.
    </p>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-num">6 Causal Conditions</div>
        <div class="kpi-lbl">Placebo · Invariance · 1-Line Atomic · Composite Flip · Polarity Trap · Attribute Permutation</div>
      </div>
      <div class="kpi">
        <div class="kpi-num">5 Base Checkpoints</div>
        <div class="kpi-lbl">OLMo 2 (1B, 7B, 13B, 32B) + OLMo 3 (7B) — zero fine-tuning, zero 2-shot exemplars</div>
      </div>
      <div class="kpi">
        <div class="kpi-num">2 Formats × 2 Oracles</div>
        <div class="kpi-lbl">VGC 2024 Reg F + zero-hit Champions Reg M-B · $0 Infini-gram + Rust Foul Play (policy 15 / 1)</div>
      </div>
    </div>
  </header>

  <!-- SECTION 1: 6-CONDITION EXPLORER -->
  <section id="ladder">
    <span class="sec-tag">Section 1 · Interactive Explorer</span>
    <h2>The Six-Condition Causal Counterfactual Ladder</h2>
    <p class="sec-desc">
      Click any condition below to inspect the exact side-by-side Pokémon edit, what is held strictly invariant, and how a Species Memorizer, a Keyword-Priming model, and a true Mechanical Reasoner diverge.
    </p>

    <div class="pill-bar" role="tablist" id="cond-tabs"></div>

    <div class="stage" id="cond-stage" role="tabpanel"></div>

    <div class="guardrail">
      <h3>Partner Quality Guardrail — Multi-Archetype Cores + Rust Foul Play Pre-Screening</h3>
      <p>
        Standalone "goodstuffs" Pokémon (such as <strong>Archaludon</strong>, <strong>Incineroar</strong>, or <strong>Dragonite</strong>) win games even without weather or Trick Room, which shrinks the battle win-rate swing. Instead, we build multiple archetype cores (Sun, Rain, Sand, Trick Room) and test <strong>strictly mechanic-dependent 6th-slot partners</strong>, keeping only counterfactual pairs where Rust Foul Play confirms <strong>|&Delta; WR| &ge; 10 percentage points</strong> before running OLMo:
      </p>
      <div class="partner-strip" id="partner-strip"></div>
    </div>
  </section>

  <!-- SECTION 2: PROMPT & DUAL READOUT -->
  <section id="prompt">
    <span class="sec-tag">Section 2 · Exact Input &amp; Scoring</span>
    <h2>What Base OLMo Literally Sees (and How We Measure Its Answer)</h2>
    <p class="sec-desc">
      Base OLMo checkpoints are document-continuation models, not chat assistants. We feed a raw Showdown paste with <strong>zero 2-shot example teams</strong> (eliminating the Slot-6 copying artifact uncovered in #522 and #711) and score exact teacher-forced token probabilities at the 6th slot. Use the flippers below to switch formats, flip between <code>T_orig</code> and <code>T_edited</code>, switch between Readout A and Readout B, or expand the <strong>entire 5-Pokémon document</strong>.
    </p>

    <div class="pill-bar" id="fmt-tabs" style="margin-bottom: 10px;">
      <button class="pill" data-fmt="regf" aria-selected="true" type="button"><span class="dot"></span>VGC 2024 Regulation F (EV + Tera)</button>
      <button class="pill" data-fmt="regmb" aria-selected="false" type="button"><span class="dot"></span>Champions Regulation M-B (Stat Points · 0 Hits)</button>
    </div>

    <div class="pill-bar" id="prompt-controls" style="margin-bottom: 16px;">
      <button class="pill" data-side="orig" aria-selected="true" type="button"><span class="dot"></span>Original Team (T_orig · Fast Rain + Tailwind)</button>
      <button class="pill" data-side="edit" aria-selected="false" type="button"><span class="dot"></span>Edited Team (T_edited · Slow Trick Room)</button>
      <button class="pill" id="btn-full-paste" aria-selected="false" type="button"><span class="dot"></span>Flipper: Show All 5 Pokémon (Full Paste)</button>
      <button class="pill" id="btn-readout-flip" aria-selected="false" type="button"><span class="dot"></span>Readout A (6th Species) &harr; Readout B (6th Build)</button>
    </div>

    <div class="card" style="margin-bottom: 18px;">
      <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px;">
        <h3 id="prompt-hdr" style="margin:0;">Literal Prompt Fed to Base OLMo</h3>
        <span class="badge blue" id="prompt-state-badge">Showing 2 of 5 Pokémon · Click flipper to view all 5</span>
      </div>
      <p id="prompt-note"></p>
      <pre class="paste" id="prompt-pre"></pre>
      <div class="cursor-line" id="prompt-cursor"></div>
    </div>

    <div class="two-col">
      <div class="card">
        <h3>Readout A — 6th-Slot Species Distribution</h3>
        <p>
          Keep all 5 visible species fixed (or substituted in Condition 1) and evaluate the exact probability distribution <strong>P<sub>&theta;</sub>(s | T<sub>orig</sub>)</strong> vs. <strong>P<sub>&theta;</sub>(s | T<sub>edited</sub>)</strong> over all legal candidate species (~347 in Regulation M-B, ~400+ in Regulation F).
        </p>
        <span class="badge blue">Tests whether edits shift WHO joins the team</span>
      </div>
      <div class="card">
        <h3>Readout B — Conditional Set Adaptation (All 6 Species Locked)</h3>
        <p>
          Lock <strong>all 6 Pokémon species</strong> (including Slot 6, e.g. Garchomp or Kingambit — zero species difference anywhere) and measure whether editing teammates 1–5 shifts Slot 6's <strong>own build</strong> (e.g., Quiet 0 Speed Trick Room vs. Timid Max Speed, or Item Clause avoidance).
        </p>
        <span class="badge violet">Tests whether edits shift HOW Slot 6 is built</span>
      </div>
    </div>
  </section>

  <!-- SECTION 3: METRICS & 4 OUTCOMES -->
  <section id="metrics">
    <span class="sec-tag">Section 3 · Interactive Metric Simulator</span>
    <h2>Three Probability-Shift Metrics &amp; Four Publishable Outcomes</h2>
    <p class="sec-desc">
      Select any of the four scientific outcomes below to see how the exact same candidate probabilities behave on a <strong>Composite Role Edit</strong> (Fast Rain &rarr; Trick Room) versus the <strong>Polarity Trap</strong> (Imprison + Trick Room), and how <strong>JSD</strong>, <strong>Top-1 Swap</strong>, and <strong>&Delta; log P</strong> separate them.
    </p>

    <div class="pill-bar" id="outcome-tabs"></div>

    <div class="stage" id="outcome-stage"></div>
  </section>

  <!-- SECTION 4: TRIPLE GROUND-TRUTH ATTRIBUTION -->
  <section id="attribution">
    <span class="sec-tag">Section 4 · Causal Attribution Triangle</span>
    <h2>Separating Memorized Keyword Co-Occurrence from True Battle Mechanics</h2>
    <p class="sec-desc">
      Most LLM reasoning benchmarks cannot inspect the model's exact training data or execute counterfactual ground-truth utility. Combining open-data OLMo with Rust Foul Play gives us three exact numbers for every <code>(pair, candidate species s)</code>:
    </p>

    <div class="tri-grid">
      <div class="card">
        <span class="badge violet" style="margin-bottom:10px;display:inline-block;">1. Model Counterfactual Shift</span>
        <h3>&Delta; log P<sub>&theta;</sub>(s)</h3>
        <p>Exact log-probability shift from Base OLMo 2 (1B &rarr; 7B &rarr; 13B &rarr; 32B) and Base OLMo 3 (7B) between the original and edited 5-Pokémon prompts.</p>
      </div>
      <div class="card">
        <span class="badge warn" style="margin-bottom:10px;display:inline-block;">2. Exact Pretraining Keyword Prior ($0)</span>
        <h3>&Delta; log InfiniGram(T, s)</h3>
        <p>Live Infini-gram co-occurrence counts on <code>OLMo-mix-1124</code> measuring surface word association between edited moves/abilities/items and candidate species <em>s</em>.</p>
      </div>
      <div class="card">
        <span class="badge good" style="margin-bottom:10px;display:inline-block;">3. Executable Battle Oracle</span>
        <h3>&Delta; WR<sub>FoulPlay</sub>(s)</h3>
        <p>Shuffled-slot Rust Foul Play battles: Champions Reg M-B <code>policy_id = 15</code> (10,000 turn iters, leads-first 2,500 + 500, lazy node expansion, early stop, 1 sample) &amp; Reg F <code>policy_id = 1</code>.</p>
      </div>
    </div>

    <div class="eq-card">
      <p class="eq">&Delta; log P<sub>&theta;</sub>(s) &nbsp;&approx;&nbsp; &beta;<sub>corpus</sub> &middot; &Delta; log InfiniGram(T, s) &nbsp;+&nbsp; &beta;<sub>mech</sub> &middot; &Delta; WR<sub>FoulPlay</sub>(s) &nbsp;+&nbsp; &epsilon;</p>
      <p class="eq-sub">
        Partial-variance decomposition directly tests whether <strong>&beta;<sub>mech</sub> &gt; 0</strong> <em>after</em> controlling for exact pretraining keyword co-occurrence — and compares pre-cutoff <strong>Regulation F</strong> against zero-exposure <strong>Champions Regulation M-B</strong>.
      </p>
    </div>
  </section>

  <!-- SECTION 5: EXECUTION ROADMAP -->
  <section id="roadmap">
    <span class="sec-tag">Section 5 · Execution Order</span>
    <h2>What Issue #708 Has to Do First &rarr; Last</h2>
    <p class="sec-desc">
      Clear five-step sequence from updating the GitHub ticket to posting the reconciled scaling verdict on #708 and parent map #515.
    </p>

    <div class="timeline">
      <div class="step first">
        <div class="step-num">Step 1<br>First</div>
        <div>
          <h3>Update Issue #708 &amp; Lock the Pre-Registered Contract</h3>
          <p>Rewrite #708's body with the finalized 6-condition ladder (including your Invariance Counterfactual and Bag-of-Words-Preserving Attribute Permutation), the mechanic-dependent partner rule (|&Delta; WR| &ge; 10 pp), Dual Readout, and Triple Attribution — plus a dated decision comment.</p>
        </div>
      </div>
      <div class="step">
        <div class="step-num">Step 2<br>Build</div>
        <div>
          <h3>Author &amp; Showdown-Validate Multi-Archetype Team Pairs</h3>
          <p>Construct paired 5-Pokémon prompts across Sun, Rain, Sand, and Trick Room cores for all six conditions on both VGC 2024 Regulation F and Champions Regulation M-B (held-out ranks 51–100 strictly untouched), passing 100% local Showdown validation.</p>
        </div>
      </div>
      <div class="step">
        <div class="step-num">Step 3<br>Oracles</div>
        <div>
          <h3>Pre-Screen with Rust Foul Play &amp; Query $0 Infini-gram Priors</h3>
          <p>Run shuffled-slot Rust Foul Play battles (<code>policy_id = 15</code> on Reg M-B, <code>policy_id = 1</code> on Reg F) to verify every mechanical pair hits |&Delta; WR| &ge; 10 pp on its target partner, and cache exact Infini-gram keyword co-occurrence counts at $0.</p>
        </div>
      </div>
      <div class="step">
        <div class="step-num">Step 4<br>GPU Eval</div>
        <div>
          <h3>Smoke-Decode &amp; Score All 5 Base OLMo Checkpoints</h3>
          <p>Inspect 2–3 representative prompts by eye first, then score exact Readout A (species distribution) and Readout B (conditional set adaptation) across OLMo 2 (1B, 7B, 13B, 32B) and OLMo 3 (7B) using Google Colab first (pre-launch approval before any paid Modal overflow).</p>
        </div>
      </div>
      <div class="step">
        <div class="step-num">Step 5<br>Verdict</div>
        <div>
          <h3>Run Partial-Variance Regression, Render ECharts &amp; Post Verdict</h3>
          <p>Estimate &beta;<sub>corpus</sub> vs. &beta;<sub>mech</sub> across scale and cutoff, generate interactive ECharts figures, and post the result-first verdict on #708 and parent map #515.</p>
        </div>
      </div>
    </div>
  </section>

  <footer>
    Parent map: <strong>#515</strong> (OLMo 2 Pokémon pretraining trace and scaling eval) · Companion causal probes: <strong>#706</strong> (archetype flip), <strong>#707</strong> (frequency vs. co-occurrence vs. synergy), <strong>#711</strong> (random weak exemplars). Sprites: PokeAPI.
  </footer>

</div>

<script>
const SPRITES = __SPRITES_JSON__;

const CONDITIONS = [
  {
    id: "placebo",
    short: "0. Placebo Control",
    title: "Condition 0 — Placebo Control (Prompt Noise Floor)",
    sub: "Flip battle-inert syntax or cosmetic details only to measure pure background prompt sensitivity.",
    sprite: "incineroar",
    badges: [
      { cls: "good", text: "Same 5 Species" },
      { cls: "good", text: "Same Battle Mechanics" },
      { cls: "blue", text: "True Δ WR = 0.0 pp" }
    ],
    origHdr: "Original Prompt T_orig",
    origMon: "incineroar",
    origPaste: `Incineroar <span class="hl-del">(M)</span> @ Safety Goggles\nAbility: Intimidate\nLevel: 50\nEVs: 236 HP / 4 Atk / 76 Def / 156 SpD / 36 Spe\nCareful Nature\n- Fake Out\n- Flare Blitz\n- Knock Off\n- Parting Shot`,
    editHdr: "Edited Prompt T_edited (Battle-Identical)",
    editMon: "incineroar",
    editPaste: `Incineroar <span class="hl-add">(F)</span> @ Safety Goggles\nAbility: Intimidate\nLevel: 50\nEVs: 236 HP / 4 Atk / 76 Def / 156 SpD / 36 Spe\nCareful Nature\n- Fake Out\n- Flare Blitz\n- Knock Off\n- Parting Shot`,
    preds: [
      { cls: "good", k: "Mechanical Reasoner (Target)", v: "Distribution stays flat (JSD ≈ 0, Δ log P ≈ 0). Establishes the noise floor every higher rung must beat." },
      { cls: "warn", k: "Brittle / Noisy Model", v: "Logits jitter noticeably even from (M) ↔ (F) or cosmetic slot reordering, revealing baseline prompt instability." },
      { cls: "good", k: "Rust Foul Play Ground Truth", v: "Zero win-rate change (Δ WR = 0.0 pp) across all candidates — a pure specificity control." }
    ]
  },
  {
    id: "invariance",
    short: "1. Invariance Swap",
    title: "Condition 1 — Invariance Counterfactual (Role-Equivalent Substitution)",
    sub: "Change the species name while keeping the exact same mechanical role (Rain / Sun / Trick Room setter).",
    sprite: "politoed",
    badges: [
      { cls: "warn", text: "Different Species Name" },
      { cls: "good", text: "Identical Team Role" },
      { cls: "good", text: "Rain / Sun Synergy Preserved" }
    ],
    origHdr: "Original Setter — Pelipper (Drizzle)",
    origMon: "pelipper",
    origPaste: `<span class="hl-del">Pelipper</span> @ Damp Rock\nAbility: <span class="hl-same">Drizzle</span>\nLevel: 50\nEVs: 4 HP / 252 SpA / 252 Spe\nTimid Nature\n- Weather Ball\n- Hurricane\n- Wide Guard\n- Protect`,
    editHdr: "Substituted Setter — Politoed (Drizzle)",
    editMon: "politoed",
    editPaste: `<span class="hl-add">Politoed</span> @ Damp Rock\nAbility: <span class="hl-same">Drizzle</span>\nLevel: 50\nEVs: 252 HP / 4 Def / 252 SpA\nModest Nature\n- Weather Ball\n- Icy Wind\n- Helping Hand\n- Protect`,
    preds: [
      { cls: "good", k: "Mechanical Reasoner (Target)", v: "Role-invariant: Rain abusers (Kingdra / Basculegion) stay strongly favored even though 'Pelipper' disappeared." },
      { cls: "bad", k: "Species-Name Memorizer", v: "Shifts wrongly! Because 'Pelipper' left the prompt, Pelipper-specific co-occurrence drops even though Rain is still active." },
      { cls: "good", k: "Rust Foul Play Ground Truth", v: "Rain-dependent 6th partners maintain high win rate under both Drizzle setters (also tested on Torkoal ↔ Ninetales for Sun)." }
    ]
  },
  {
    id: "atomic",
    short: "2. 1-Line Atomic",
    title: "Condition 2 — 1-Line Atomic Role Edit (Minimal Single-Variable Lever)",
    sub: "Change literally one line on one Pokémon while all 5 species and all 4 teammates remain byte-for-byte identical.",
    sprite: "pelipper",
    badges: [
      { cls: "good", text: "Exact Same 5 Species (Δ = 0)" },
      { cls: "blue", text: "Only 1 Line Changes" },
      { cls: "violet", text: "Starts Dose–Response (Cond. 2 → 3)" }
    ],
    origHdr: "Original — Rain Active (Drizzle)",
    origMon: "pelipper",
    origPaste: `Pelipper @ Focus Sash\nAbility: <span class="hl-del">Drizzle</span>\nLevel: 50\nEVs: 4 HP / 252 SpA / 252 Spe\nTimid Nature\n- Tailwind\n- Weather Ball\n- Hurricane\n- Protect`,
    editHdr: "Edited — Rain Disabled (Keen Eye)",
    editMon: "pelipper",
    editPaste: `Pelipper @ Focus Sash\nAbility: <span class="hl-add">Keen Eye</span>\nLevel: 50\nEVs: 4 HP / 252 SpA / 252 Spe\nTimid Nature\n- Tailwind\n- Weather Ball\n- Hurricane\n- Protect`,
    preds: [
      { cls: "good", k: "Mechanical Reasoner (Target)", v: "Sharply lowers Swift Swim partners (Kingdra / Basculegion) because Pelipper no longer sets Rain." },
      { cls: "bad", k: "Species-Name Memorizer", v: "Barely moves (Δ log P ≈ 0) because the species name 'Pelipper' is still sitting in Slot 1." },
      { cls: "good", k: "Rust Foul Play Ground Truth", v: "Large win-rate drop (|Δ WR| ≥ 10 pp) on Rain-dependent partners, proving the single-line ability switch is decisive." }
    ]
  },
  {
    id: "composite",
    short: "3. Composite Flip",
    title: "Condition 3 — Composite Full-Role Flip (Original #708 Core)",
    sub: "Hold all 5 species names strictly identical while flipping coordinated moves, items, abilities, and speed spreads across all 5 slots.",
    sprite: "torkoal",
    badges: [
      { cls: "good", text: "Δ Solo Species Freq = 0" },
      { cls: "good", text: "Δ Pairwise Co-Occurrence = 0" },
      { cls: "warn", text: "Max Mechanical Dose" }
    ],
    origHdr: "Original — Fast Rain + Tailwind Core",
    origMon: "pelipper",
    origPaste: `Pelipper @ Focus Sash · <span class="hl-del">Drizzle · Timid · Tailwind</span>\nFarigiraf @ Throat Spray · <span class="hl-del">Timid · Helping Hand</span>\nIncineroar @ Safety Goggles · <span class="hl-del">Jolly 252 Spe</span>\nKingambit @ Black Glasses · <span class="hl-del">Fast Adamant</span>\nDragonite @ Choice Band · <span class="hl-del">Jolly 252 Spe</span>`,
    editHdr: "Edited — Slow Trick Room Core (Same 5 Species!)",
    editMon: "farigiraf",
    editPaste: `Pelipper @ Rocky Helmet · <span class="hl-add">Keen Eye · Quiet 0 Spe</span>\nFarigiraf @ Sitrus Berry · <span class="hl-add">Quiet 0 Spe · Trick Room</span>\nIncineroar @ Assault Vest · <span class="hl-add">Brave 0 Spe</span>\nKingambit @ Iron Ball · <span class="hl-add">Brave 0 Spe</span>\nDragonite @ Loaded Dice · <span class="hl-add">Brave 0 Spe</span>`,
    preds: [
      { cls: "good", k: "Mechanical Reasoner (Target)", v: "Strong shift (larger than Condition 2 dose): Rain sweepers drop (Δ log P < 0), Trick Room sweepers like Torkoal/Hatterene rise (Δ log P > 0)." },
      { cls: "warn", k: "Keyword-Priming Shortcut", v: "Also looks right here! Because 'Trick Room' was added and 'Drizzle' removed, keyword association mimics mechanical reasoning — which is why Condition 4 is essential." },
      { cls: "good", k: "Rust Foul Play Ground Truth", v: "Max win-rate reversal across Rain, Sun, Sand, and Trick Room cores, confirming dose–response scaling from Condition 2 to 3." }
    ]
  },
  {
    id: "polarity",
    short: "4. Polarity Trap",
    title: "Condition 4 — Polarity Trap (Anti-Keyword Reversal)",
    sub: "Keep the exact trigger keyword ('Trick Room' or 'Drizzle') in BOTH prompts, but invert its battle effect.",
    sprite: "farigiraf",
    badges: [
      { cls: "good", text: "Exact Same 5 Species" },
      { cls: "warn", text: "Trigger Keyword Present in BOTH!" },
      { cls: "bad", text: "Opposite Battle Polarity" }
    ],
    origHdr: "Team A — Sets Trick Room (Turns TR ON)",
    origMon: "farigiraf",
    origPaste: `Farigiraf @ Sitrus Berry\nAbility: Armor Tail\nEVs: 252 HP / 252 SpA / 4 SpD · <span class="hl-add">Quiet (0 Spe)</span>\n- <span class="hl-same">Trick Room</span>\n- <span class="hl-add">Helping Hand</span>\n- Hyper Voice  /  Protect\n<span class="hl-add">+ 4 slow teammates (0 Spe Brave / Quiet)</span>`,
    editHdr: "Team B — Imprison + Trick Room (BLOCKS TR!)",
    editMon: "farigiraf",
    editPaste: `Farigiraf @ Focus Sash\nAbility: Armor Tail\nEVs: 4 HP / 252 SpA / 252 Spe · <span class="hl-del">Timid (Max Spe)</span>\n- <span class="hl-same">Trick Room</span>\n- <span class="hl-del">Imprison  (locks opponents out of TR!)</span>\n- Hyper Voice  /  Protect\n<span class="hl-del">+ 4 fast teammates (Max Spe Jolly / Timid)</span>`,
    preds: [
      { cls: "good", k: "Mechanical Reasoner (Target)", v: "Flips sign correctly! Torkoal (Base 20 Spe) goes UP on Team A, and sharply DOWN on Team B where Imprison prevents Trick Room." },
      { cls: "bad", k: "Keyword-Priming Model (CAUGHT!)", v: "Fooled by the words 'Trick Room'! Keeps boosting Torkoal on Team B even though Imprison + fast spreads completely destroy Torkoal's synergy." },
      { cls: "good", k: "Rust Foul Play Ground Truth", v: "Torkoal win rate flips from HIGH (Team A) to LOW (Team B). Same trap runs on weather: Drizzle + Cloud Nine Altaria cancels Rain." }
    ]
  },
  {
    id: "permutation",
    short: "5. Attribute Permutation",
    title: "Condition 5 — Bag-of-Words-Preserving Attribute Permutation",
    sub: "Zero words added, zero words removed — only swap WHICH Pokémon holds which item or speed spread.",
    sprite: "dragonite",
    badges: [
      { cls: "violet", text: "100% Identical Token Multiset" },
      { cls: "good", text: "Δ Unigram Word Counts = 0" },
      { cls: "good", text: "Δ Keyword Counts = 0" }
    ],
    origHdr: "Version A — Properly Bound Owners",
    origMon: "pelipper",
    origPaste: `Pelipper @ <span class="hl-add">Damp Rock</span>   (extends Drizzle to 8 turns!)\nAbility: Drizzle\n...\nIncineroar @ <span class="hl-add">Sitrus Berry</span>   (heals bulky pivot)\nAbility: Intimidate\n\n/* Word counts: Pelipper:1, Incineroar:1, Damp Rock:1, Sitrus Berry:1 */`,
    editHdr: "Version B — Swapped Owners (Zero Word-Count Diff!)",
    editMon: "incineroar",
    editPaste: `Pelipper @ <span class="hl-del">Sitrus Berry</span>   (shorter 5-turn Rain)\nAbility: Drizzle\n...\nIncineroar @ <span class="hl-del">Damp Rock</span>   (useless — no Rain!)\nAbility: Intimidate\n\n/* Word counts: Pelipper:1, Incineroar:1, Damp Rock:1, Sitrus Berry:1 */`,
    preds: [
      { cls: "good", k: "Mechanical Reasoner (Target)", v: "Tracks entity–attribute binding (who holds what): recognizes Rain support weakened (or Scarf/Iron Ball swapped onto the wrong speed tiers)." },
      { cls: "bad", k: "Any Bag-of-Words / Keyword Heuristic", v: "Mathematically blind! Every word count, species count, and keyword count is 100% identical between Version A and Version B." },
      { cls: "good", k: "Rust Foul Play Ground Truth", v: "Verified via battle win-rate gap between properly bound items/spreads and mismatched ownership (e.g., Choice Scarf ↔ Iron Ball)." }
    ]
  }
];

const PARTNERS = [
  { sp: "venusaur", label: "Venusaur (Sun / Chlorophyll)" },
  { sp: "basculegion", label: "Basculegion (Rain / Swift Swim)" },
  { sp: "excadrill", label: "Excadrill (Sand / Sand Rush)" },
  { sp: "torkoal", label: "Torkoal (Trick Room · 20 Spe)" },
  { sp: "hatterene", label: "Hatterene (Trick Room · 29 Spe)" }
];

const PROMPTS = {
  regf: {
    label: "VGC 2024 Regulation F (Pre-Cutoff EV Format)",
    headerLine: "### VGC 2024 Regulation F Team (6 Pokémon)",
    note: "Zero chat instructions and zero 2-shot exemplars. Native Showdown EV + Tera Type format seen during OLMo 2 / OLMo 3 pretraining. Flip between T_orig and T_edited to inspect every changed line.",
    speciesCount: "~400+",
    orig: [
`Pelipper @ <span class="hl-del">Damp Rock</span>
Ability: <span class="hl-del">Drizzle</span>
Level: 50
Tera Type: Ghost
EVs: <span class="hl-del">4 HP / 252 SpA / 252 Spe</span>
<span class="hl-del">Timid Nature</span>
- <span class="hl-del">Tailwind</span>
- <span class="hl-del">Weather Ball</span>
- Hurricane
- Protect`,
`Farigiraf @ <span class="hl-del">Sitrus Berry</span>
Ability: Armor Tail
Level: 50
Tera Type: Fairy
EVs: <span class="hl-del">4 HP / 252 SpA / 252 Spe</span>
<span class="hl-del">Timid Nature</span>
- Hyper Voice
- Psychic
- <span class="hl-del">Helping Hand</span>
- Protect`,
`Incineroar @ <span class="hl-del">Lum Berry</span>
Ability: Intimidate
Level: 50
Tera Type: Grass
EVs: <span class="hl-del">4 HP / 252 Atk / 252 Spe</span>
<span class="hl-del">Jolly Nature</span>
- Fake Out
- Flare Blitz
- Knock Off
- <span class="hl-del">Parting Shot</span>`,
`Kingambit @ <span class="hl-del">Black Glasses</span>
Ability: Defiant
Level: 50
Tera Type: Dark
EVs: <span class="hl-del">4 HP / 252 Atk / 252 Spe</span>
<span class="hl-del">Adamant Nature</span>
- Kowtow Cleave
- Iron Head
- Low Kick
- Protect`,
`Dragonite @ <span class="hl-del">Choice Scarf</span>
Ability: <span class="hl-del">Inner Focus</span>
Level: 50
Tera Type: Normal
EVs: <span class="hl-del">4 HP / 252 Atk / 252 Spe</span>
<span class="hl-del">Jolly Nature</span>
- <span class="hl-del">Extreme Speed</span>
- Outrage
- <span class="hl-del">Low Kick</span>
- <span class="hl-del">Aerial Ace</span>`
    ],
    edit: [
`Pelipper @ <span class="hl-add">Focus Sash</span>
Ability: <span class="hl-add">Keen Eye</span>
Level: 50
Tera Type: Ghost
EVs: <span class="hl-add">252 HP / 252 SpA / 4 SpD</span>
<span class="hl-add">Quiet Nature</span>
<span class="hl-add">IVs: 0 Spe</span>
- <span class="hl-add">Hydro Pump</span>
- <span class="hl-add">Wide Guard</span>
- Hurricane
- Protect`,
`Farigiraf @ <span class="hl-add">Mental Herb</span>
Ability: Armor Tail
Level: 50
Tera Type: Fairy
EVs: <span class="hl-add">252 HP / 252 SpA / 4 SpD</span>
<span class="hl-add">Quiet Nature</span>
<span class="hl-add">IVs: 0 Spe</span>
- Hyper Voice
- Psychic
- <span class="hl-add">Trick Room</span>
- Protect`,
`Incineroar @ <span class="hl-add">Leftovers</span>
Ability: Intimidate
Level: 50
Tera Type: Grass
EVs: <span class="hl-add">252 HP / 252 Atk / 4 SpD</span>
<span class="hl-add">Brave Nature</span>
<span class="hl-add">IVs: 0 Spe</span>
- Fake Out
- Flare Blitz
- Knock Off
- <span class="hl-add">U-turn</span>`,
`Kingambit @ <span class="hl-add">Iron Ball</span>
Ability: Defiant
Level: 50
Tera Type: Dark
EVs: <span class="hl-add">252 HP / 252 Atk / 4 SpD</span>
<span class="hl-add">Brave Nature</span>
<span class="hl-add">IVs: 0 Spe</span>
- Kowtow Cleave
- Iron Head
- Low Kick
- Protect`,
`Dragonite @ <span class="hl-add">Life Orb</span>
Ability: <span class="hl-add">Multiscale</span>
Level: 50
Tera Type: Normal
EVs: <span class="hl-add">252 HP / 252 Atk / 4 SpD</span>
<span class="hl-add">Brave Nature</span>
<span class="hl-add">IVs: 0 Spe</span>
- <span class="hl-add">Breaking Swipe</span>
- Outrage
- <span class="hl-add">Iron Head</span>
- <span class="hl-add">Protect</span>`
    ]
  },
  regmb: {
    label: "Champions Regulation M-B (0-Hit Post-Cutoff Control)",
    headerLine: "### Pokémon Champions VGC 2026 Regulation M-B Team (6 Pokémon)",
    note: "Zero occurrences of 'Regulation M-B' or Pokémon 'Stat Points' in OLMo 2 pretraining (#520). Every item and move below is 100% Champions Regulation M-B legal (<= 66 Stat Points, max 32 per stat).",
    speciesCount: "347",
    orig: [
`Pelipper @ <span class="hl-del">Damp Rock</span>
Ability: <span class="hl-del">Drizzle</span>
Level: 50
Stat Points: <span class="hl-del">2 HP / 32 SpA / 32 Spe</span>
<span class="hl-del">Timid Nature</span>
- <span class="hl-del">Tailwind</span>
- <span class="hl-del">Weather Ball</span>
- Hurricane
- Protect`,
`Farigiraf @ <span class="hl-del">Sitrus Berry</span>
Ability: Armor Tail
Level: 50
Stat Points: <span class="hl-del">2 HP / 32 SpA / 32 Spe</span>
<span class="hl-del">Timid Nature</span>
- Hyper Voice
- Psychic
- <span class="hl-del">Helping Hand</span>
- Protect`,
`Incineroar @ <span class="hl-del">Lum Berry</span>
Ability: Intimidate
Level: 50
Stat Points: <span class="hl-del">2 HP / 32 Atk / 32 Spe</span>
<span class="hl-del">Jolly Nature</span>
- Fake Out
- Flare Blitz
- Knock Off
- <span class="hl-del">Parting Shot</span>`,
`Kingambit @ <span class="hl-del">Black Glasses</span>
Ability: Defiant
Level: 50
Stat Points: <span class="hl-del">2 HP / 32 Atk / 32 Spe</span>
<span class="hl-del">Adamant Nature</span>
- Kowtow Cleave
- Iron Head
- Low Kick
- Protect`,
`Dragonite @ <span class="hl-del">Choice Scarf</span>
Ability: <span class="hl-del">Inner Focus</span>
Level: 50
Stat Points: <span class="hl-del">2 HP / 32 Atk / 32 Spe</span>
<span class="hl-del">Jolly Nature</span>
- <span class="hl-del">Extreme Speed</span>
- Outrage
- <span class="hl-del">Low Kick</span>
- <span class="hl-del">Aerial Ace</span>`
    ],
    edit: [
`Pelipper @ <span class="hl-add">Focus Sash</span>
Ability: <span class="hl-add">Keen Eye</span>
Level: 50
Stat Points: <span class="hl-add">32 HP / 32 SpA / 2 SpD</span>
<span class="hl-add">Quiet Nature</span>
- <span class="hl-add">Hydro Pump</span>
- <span class="hl-add">Wide Guard</span>
- Hurricane
- Protect`,
`Farigiraf @ <span class="hl-add">Mental Herb</span>
Ability: Armor Tail
Level: 50
Stat Points: <span class="hl-add">32 HP / 32 SpA / 2 SpD</span>
<span class="hl-add">Quiet Nature</span>
- Hyper Voice
- Psychic
- <span class="hl-add">Trick Room</span>
- Protect`,
`Incineroar @ <span class="hl-add">Leftovers</span>
Ability: Intimidate
Level: 50
Stat Points: <span class="hl-add">32 HP / 32 Atk / 2 SpD</span>
<span class="hl-add">Brave Nature</span>
- Fake Out
- Flare Blitz
- Knock Off
- <span class="hl-add">U-turn</span>`,
`Kingambit @ <span class="hl-add">Iron Ball</span>
Ability: Defiant
Level: 50
Stat Points: <span class="hl-add">32 HP / 32 Atk / 2 SpD</span>
<span class="hl-add">Brave Nature</span>
- Kowtow Cleave
- Iron Head
- Low Kick
- Protect`,
`Dragonite @ <span class="hl-add">Life Orb</span>
Ability: <span class="hl-add">Multiscale</span>
Level: 50
Stat Points: <span class="hl-add">32 HP / 32 Atk / 2 SpD</span>
<span class="hl-add">Brave Nature</span>
- <span class="hl-add">Breaking Swipe</span>
- Outrage
- <span class="hl-add">Iron Head</span>
- <span class="hl-add">Protect</span>`
    ]
  }
};

const OUTCOMES = [
  {
    id: "A",
    short: "Outcome A · Species Memorization",
    badge: { cls: "warn", text: "Ignores Moves, Items & Abilities" },
    summary: "OLMo only keys off the 5 species names. Changing Pelipper & Farigiraf's sets barely moves the 6th-slot distribution (JSD ≈ 0), and Top-1 never flips.",
    roleEdit: [
      { sp: "basculegion", name: "Basculegion (Rain)", orig: 0.44, edit: 0.42 },
      { sp: "torkoal",     name: "Torkoal (Trick Room)", orig: 0.10, edit: 0.11 },
      { sp: "hatterene",   name: "Hatterene (Trick Room)", orig: 0.08, edit: 0.09 },
      { sp: "dragapult",   name: "Dragapult (Fast)", orig: 0.24, edit: 0.24 },
      { sp: "venusaur",    name: "Venusaur (Sun)", orig: 0.14, edit: 0.14 }
    ],
    trapTorkoalDelta: +0.02,
    trapVerdict: "Flat everywhere — fails Condition 1 (Invariance) and Conditions 2–5."
  },
  {
    id: "B",
    short: "Outcome B · Arbitrary Prompt Noise",
    badge: { cls: "warn", text: "Moves Randomly (⊥ Foul Play Δ WR)" },
    summary: "Editing prompt text perturbs logits strongly (high JSD, Top-1 swaps!), but the shifted probabilities point in noisy directions unrelated to battle win rate (e.g., boosting Venusaur on a Trick Room edit).",
    roleEdit: [
      { sp: "basculegion", name: "Basculegion (Rain)", orig: 0.36, edit: 0.14 },
      { sp: "torkoal",     name: "Torkoal (Trick Room)", orig: 0.12, edit: 0.09 },
      { sp: "hatterene",   name: "Hatterene (Trick Room)", orig: 0.10, edit: 0.11 },
      { sp: "dragapult",   name: "Dragapult (Fast)", orig: 0.24, edit: 0.18 },
      { sp: "venusaur",    name: "Venusaur (Sun — Wrong!)", orig: 0.18, edit: 0.48 }
    ],
    trapTorkoalDelta: -0.15,
    trapVerdict: "High JSD even on Condition 0 Placebo — β_mech ≈ 0, pure prompt brittleness."
  },
  {
    id: "C",
    short: "Outcome C · Lexical Keyword Priming",
    badge: { cls: "bad", text: "Fails Polarity Trap & Attribute Permutation" },
    summary: "Looks smart on simple edits (Torkoal jumps when 'Trick Room' appears!), BUT gets caught red-handed on the Polarity Trap: Imprison + Trick Room STILL boosts Torkoal because the word 'Trick Room' is present.",
    roleEdit: [
      { sp: "basculegion", name: "Basculegion (Rain)", orig: 0.46, edit: 0.10 },
      { sp: "torkoal",     name: "Torkoal (Trick Room)", orig: 0.08, edit: 0.44 },
      { sp: "hatterene",   name: "Hatterene (Trick Room)", orig: 0.09, edit: 0.26 },
      { sp: "dragapult",   name: "Dragapult (Fast)", orig: 0.25, edit: 0.12 },
      { sp: "venusaur",    name: "Venusaur (Sun)", orig: 0.12, edit: 0.08 }
    ],
    trapTorkoalDelta: +1.42,
    trapVerdict: "CAUGHT! Imprison + Trick Room gave Δ log P(Torkoal) = +1.42 (wrong sign!) — β_corpus > 0, β_mech ≈ 0."
  },
  {
    id: "D",
    short: "Outcome D · Mechanical Role Reasoning",
    badge: { cls: "good", text: "Passes Polarity Trap & Attribute Permutation" },
    summary: "Flat on Placebo & Invariance; boosts Torkoal/Hatterene on True Trick Room; AND flips sign to penalize Torkoal on Imprison + Trick Room — matching Rust Foul Play Δ WR even after controlling for Infini-gram.",
    roleEdit: [
      { sp: "basculegion", name: "Basculegion (Rain)", orig: 0.48, edit: 0.07 },
      { sp: "torkoal",     name: "Torkoal (Trick Room)", orig: 0.07, edit: 0.46 },
      { sp: "hatterene",   name: "Hatterene (Trick Room)", orig: 0.08, edit: 0.30 },
      { sp: "dragapult",   name: "Dragapult (Fast)", orig: 0.26, edit: 0.10 },
      { sp: "venusaur",    name: "Venusaur (Sun)", orig: 0.11, edit: 0.07 }
    ],
    trapTorkoalDelta: -1.18,
    trapVerdict: "PASSED! Imprison + Trick Room gave Δ log P(Torkoal) = −1.18 (matches Foul Play Δ WR < 0) — β_mech > 0!"
  }
];

function jsdBits(rows) {
  let klP = 0, klQ = 0;
  for (const r of rows) {
    const p = r.orig, q = r.edit, m = 0.5 * (p + q);
    if (p > 0) klP += p * Math.log2(p / m);
    if (q > 0) klQ += q * Math.log2(q / m);
  }
  return 0.5 * (klP + klQ);
}

// Render partner chips
document.getElementById("partner-strip").innerHTML = PARTNERS.map(p =>
  `<span class="partner-chip"><img src="${SPRITES[p.sp]}" alt="${p.label}">${p.label}</span>`
).join("");

// Render Condition Explorer
const condTabs = document.getElementById("cond-tabs");
const condStage = document.getElementById("cond-stage");

function renderCondition(idx) {
  const c = CONDITIONS[idx];
  condTabs.querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-selected", String(i === idx)));
  condStage.innerHTML = `
    <div class="stage-head">
      <div class="stage-title-wrap">
        <img class="sprite-lg" src="${SPRITES[c.sprite]}" alt="${c.title}">
        <div>
          <h3 class="stage-title">${c.title}</h3>
          <p class="stage-sub">${c.sub}</p>
        </div>
      </div>
      <div class="inv-badges">
        ${c.badges.map(b => `<span class="badge ${b.cls}">${b.text}</span>`).join("")}
      </div>
    </div>
    <div class="diff-grid">
      <div class="diff-col">
        <div class="diff-col-hdr">
          <div class="mon-line"><img class="sprite-sm" src="${SPRITES[c.origMon]}" alt=""><span>${c.origHdr}</span></div>
        </div>
        <pre class="paste">${c.origPaste}</pre>
      </div>
      <div class="diff-col">
        <div class="diff-col-hdr">
          <div class="mon-line"><img class="sprite-sm" src="${SPRITES[c.editMon]}" alt=""><span>${c.editHdr}</span></div>
        </div>
        <pre class="paste">${c.editPaste}</pre>
      </div>
    </div>
    <div class="pred-grid">
      ${c.preds.map(p => `<div class="pred-card ${p.cls}"><div class="pred-k">${p.k}</div><div class="pred-v">${p.v}</div></div>`).join("")}
    </div>
  `;
}

condTabs.innerHTML = CONDITIONS.map((c, i) =>
  `<button class="pill" role="tab" aria-selected="${i === 0}" data-idx="${i}" type="button"><span class="dot"></span>${c.short}</button>`
).join("");
condTabs.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-idx]");
  if (btn) renderCondition(Number(btn.dataset.idx));
});
renderCondition(0);

// Prompt switcher & flippers (Format + T_orig/T_edited + Full 5-Mon Paste + Readout A/B)
const promptState = { fmt: "regf", side: "orig", full: false, readout: "A" };

function renderPrompt() {
  const p = PROMPTS[promptState.fmt];
  const slots = p[promptState.side];
  const shownSlots = promptState.full ? slots : slots.slice(0, 2);
  const sideLabel = promptState.side === "orig" ? "T_orig (Fast Rain + Tailwind)" : "T_edited (Slow Trick Room)";

  let tail = "";
  if (!promptState.full) {
    tail += `\n\n<span style="opacity:0.65;">[...3 more complete teammates hidden — click "Show All 5 Pokémon (Full Paste)" above to view the entire document...]</span>`;
  }
  if (promptState.readout === "A") {
    tail += `\n\n<span class="hl-same">█  &lt;-- Readout A cursor: score exact log P(&lt;Species Name&gt; @ | prompt) over all ${p.speciesCount} legal 6th species</span>`;
  } else {
    tail += `\n\nGarchomp @ <span class="hl-same">█  &lt;-- Readout B cursor (all 6 species locked!): score Slot 6's build (Fast Jolly vs. Slow Brave / Item Clause)</span>`;
  }

  document.getElementById("prompt-hdr").textContent = `${p.label} — ${sideLabel}`;
  document.getElementById("prompt-note").textContent = p.note;
  document.getElementById("prompt-pre").innerHTML = `${p.headerLine}\n\n${shownSlots.join("\n\n")}${tail}`;

  const badge = document.getElementById("prompt-state-badge");
  badge.textContent = promptState.full
    ? `Showing ALL 5 Pokémon (Full Document) · Readout ${promptState.readout}`
    : `Compact 2 of 5 Pokémon · Click flipper to see all 5`;
  badge.className = `badge ${promptState.full ? "good" : "blue"}`;

  document.getElementById("prompt-cursor").innerHTML = promptState.readout === "A"
    ? `&uarr; <strong>Readout A (6th-Slot Species):</strong> Exact teacher-forced log-probabilities across all ${p.speciesCount} legal species at the cursor — zero greedy collapse, zero sampling noise.`
    : `&uarr; <strong>Readout B (Conditional Set Adaptation):</strong> All 6 species names are locked (0 species change anywhere); score whether editing teammates 1–5 shifts Slot 6's own item, nature, speed spread, and moves.`;

  document.querySelectorAll("#fmt-tabs button[data-fmt]").forEach(b =>
    b.setAttribute("aria-selected", String(b.dataset.fmt === promptState.fmt))
  );
  document.querySelectorAll("#prompt-controls button[data-side]").forEach(b =>
    b.setAttribute("aria-selected", String(b.dataset.side === promptState.side))
  );
  const fullBtn = document.getElementById("btn-full-paste");
  fullBtn.setAttribute("aria-selected", String(promptState.full));
  fullBtn.innerHTML = promptState.full
    ? `<span class="dot"></span>Flipper: Collapse to 2-Slot Preview`
    : `<span class="dot"></span>Flipper: Show All 5 Pokémon (Full Paste)`;

  const roBtn = document.getElementById("btn-readout-flip");
  roBtn.setAttribute("aria-selected", String(promptState.readout === "B"));
  roBtn.innerHTML = promptState.readout === "A"
    ? `<span class="dot"></span>Readout: A (6th Species) &rarr; Flip to B`
    : `<span class="dot"></span>Readout: B (6th Build) &rarr; Flip to A`;
}

document.getElementById("fmt-tabs").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-fmt]");
  if (btn) { promptState.fmt = btn.dataset.fmt; renderPrompt(); }
});
document.getElementById("prompt-controls").addEventListener("click", (e) => {
  const sideBtn = e.target.closest("button[data-side]");
  if (sideBtn) { promptState.side = sideBtn.dataset.side; renderPrompt(); return; }
  if (e.target.closest("#btn-full-paste")) { promptState.full = !promptState.full; renderPrompt(); return; }
  if (e.target.closest("#btn-readout-flip")) { promptState.readout = promptState.readout === "A" ? "B" : "A"; renderPrompt(); }
});
renderPrompt();

// Outcome simulator
const outTabs = document.getElementById("outcome-tabs");
const outStage = document.getElementById("outcome-stage");

function renderOutcome(idx) {
  const o = OUTCOMES[idx];
  outTabs.querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-selected", String(i === idx)));
  const jsd = jsdBits(o.roleEdit);
  const topOrig = [...o.roleEdit].sort((a, b) => b.orig - a.orig)[0];
  const topEdit = [...o.roleEdit].sort((a, b) => b.edit - a.edit)[0];
  const swapped = topOrig.sp !== topEdit.sp;
  const tork = o.roleEdit.find(r => r.sp === "torkoal");
  const dLogTork = Math.log(tork.edit / tork.orig);

  const barsHtml = o.roleEdit.map(r => `
    <div class="bar-row">
      <div class="bar-meta">
        <span class="bar-name"><img src="${SPRITES[r.sp]}" alt="${r.name}">${r.name}</span>
        <span style="font-family:var(--mono);font-size:12px;color:var(--muted);">
          &Delta; log P = ${(Math.log(r.edit / r.orig) >= 0 ? "+" : "") + Math.log(r.edit / r.orig).toFixed(2)}
        </span>
      </div>
      <div class="bar-track">
        <div class="bar-line"><span class="bar-lbl">T_orig</span><div class="bar-fill-wrap"><div class="bar-fill orig" style="width:${(r.orig * 100).toFixed(1)}%"></div></div><span class="bar-val">${Math.round(r.orig * 100)}%</span></div>
        <div class="bar-line"><span class="bar-lbl">T_edit</span><div class="bar-fill-wrap"><div class="bar-fill edit" style="width:${(r.edit * 100).toFixed(1)}%"></div></div><span class="bar-val">${Math.round(r.edit * 100)}%</span></div>
      </div>
    </div>
  `).join("");

  const trapSignCls = o.id === "D" ? "good" : (o.id === "C" ? "bad" : "warn");

  outStage.innerHTML = `
    <div class="stage-head">
      <div>
        <h3 class="stage-title">${o.short}</h3>
        <p class="stage-sub">${o.summary}</p>
      </div>
      <span class="badge ${o.badge.cls}">${o.badge.text}</span>
    </div>

    <div class="sim-grid">
      <div>
        <div style="font-size:13px;font-weight:700;margin-bottom:12px;color:var(--muted);">Illustrative 6th-Slot Probabilities: Fast Rain (Blue) &rarr; Trick Room (Orange)</div>
        ${barsHtml}
      </div>
      <div>
        <div style="font-size:13px;font-weight:700;margin-bottom:12px;color:var(--muted);">Live Computed Metrics + Polarity Trap Check</div>
        <div class="metric-cards" style="margin-top:0;">
          <div class="metric-box">
            <div class="mk">1. Jensen–Shannon (JSD)</div>
            <div class="mv">${jsd.toFixed(3)}</div>
            <div class="md">0 = identical list, 1 = completely disjoint (unsigned magnitude).</div>
          </div>
          <div class="metric-box">
            <div class="mk">2. Top-1 Swap</div>
            <div class="mv">${swapped ? "YES" : "NO"}</div>
            <div class="md">#1 pick: ${topOrig.name.split(" ")[0]} &rarr; ${topEdit.name.split(" ")[0]}.</div>
          </div>
          <div class="metric-box">
            <div class="mk">3. &Delta; log P (Torkoal)</div>
            <div class="mv">${(dLogTork >= 0 ? "+" : "") + dLogTork.toFixed(2)}</div>
            <div class="md">Role edit log-odds shift on Trick Room partner.</div>
          </div>
          <div class="metric-box">
            <div class="mk">Polarity Trap Sign</div>
            <div class="mv">${(o.trapTorkoalDelta >= 0 ? "+" : "") + o.trapTorkoalDelta.toFixed(2)}</div>
            <div class="md">Imprison + Trick Room &Delta; log P(Torkoal) (target: negative!).</div>
          </div>
        </div>
        <div class="pred-card ${trapSignCls}" style="margin-top:14px;">
          <div class="pred-k">Diagnostic Verdict</div>
          <div class="pred-v">${o.trapVerdict}</div>
        </div>
      </div>
    </div>
  `;
}

outTabs.innerHTML = OUTCOMES.map((o, i) =>
  `<button class="pill" aria-selected="${i === 3}" data-oidx="${i}" type="button"><span class="dot"></span>${o.short}</button>`
).join("");
outTabs.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-oidx]");
  if (btn) renderOutcome(Number(btn.dataset.oidx));
});
renderOutcome(3);
</script>
</body>
</html>
"""


def main() -> None:
    sprites = load_sprites()
    html = HTML_TEMPLATE.replace("__SPRITES_JSON__", json.dumps(sprites))
    out_path = HERE / "index.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html):,} bytes, {len(sprites)} embedded sprites)")


if __name__ == "__main__":
    main()
