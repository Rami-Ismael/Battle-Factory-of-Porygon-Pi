# 009 — Add a subtle state-change cue on the Sobol dyadic scorecard when counts shift

- **Status**: DONE
- **Commit**: 0f3e8cf5
- **Severity**: LOW
- **Category**: Missed Opportunity (Explanatory — Causal state indication)
- **Estimated scope**: 1 source file (`notes/Blog/visuals/random-search-baseline-prototype/template.html`) + rebuild (`index.html`), ~30 lines

## Problem

When a reader flips the dyadic box grid (`16×1` → `4×4` → `1×16`) or changes batch size (`N = 16` → `N = 20`) in the Sobol explorer, `netSync` (`template.html:1138`) overwrites `[data-net-score]` silently. On Latin hypercube, flipping from `16×1` (`✓ Balanced · 16/16`) to `4×4` (`✗ Gaps and clumps · 10/16`) is the single most important takeaway of the entire section, yet the badge status flip gets no motion cue while Sobol's unchanging `✓ Balanced · 16/16` looks identical in prominence.

```css
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:143-148 — current */
.net-score { display: flex; flex-wrap: wrap; gap: 4px 10px; align-items: center; font-size: 13px; line-height: 20px; color: var(--ink-2); }
.net-score b { color: var(--ink); font-variant-numeric: tabular-nums; }
.net-badge { font-size: 12px; line-height: 16px; font-weight: 600; padding: 2px 8px; border-radius: 999px; white-space: nowrap; }
.net-ok .net-badge { background: var(--ok-bg); color: var(--ok); }
.net-even .net-badge { background: var(--warn-bg); color: var(--warn); }
.net-bad .net-badge { background: color-mix(in oklab, var(--bad) 14%, var(--panel)); color: var(--bad); }
```

```js
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:1138 — current */
scope.querySelectorAll("[data-net-score]").forEach(el => { el.innerHTML = netScoreHTML(S, el.dataset.netScore || S.sampler); });
```

## Target

Pulse `.net-badge` (`180ms var(--ease-out)` scale from `0.94` to `1`) **only when the status (`ok` / `even` / `bad`) actually changes** (never on unchanged badges like Sobol staying `ok`, and never during `Play` ticks at `150ms` intervals so playback stays calm):

```css
/* target */
@keyframes badgeShift {
  from { opacity: 0.7; transform: scale(0.94); }
  to { opacity: 1; transform: none; }
}
.net-badge.is-changed { animation: badgeShift 180ms var(--ease-out) both; }
@media (prefers-reduced-motion: reduce) {
  .net-badge.is-changed { animation: fade 150ms ease both; }
}
```

## Repo conventions to follow

- Respects `AUDIT.md` #1 (frequency rule: do NOT pulse on every rapid `Play` interval tick — only when the qualitative verdict changes between `ok`, `even`, and `bad`).
- Respects `AUDIT.md` #3 (starts at `scale(0.94)`, within `0.9–0.97`, never `scale(0)`).
- Reuses `--ease-out` (`template.html:14`) and `fade` (`template.html:219`).

## Steps

1. In `notes/Blog/visuals/random-search-baseline-prototype/template.html:148`, add `@keyframes badgeShift`, `.net-badge.is-changed`, and the `@media (prefers-reduced-motion: reduce)` override right after `.net-bad .net-badge`.
2. In `netSync(scope, S)` (`template.html:1138`), track the previous status on each `[data-net-score]` element via `el.dataset.prevStatus`:
   ```js
   scope.querySelectorAll("[data-net-score]").forEach(el => {
     const sm = el.dataset.netScore || S.sampler;
     const sc = scoreOf(S, sm, S.shape);
     const changed = el.dataset.prevStatus && el.dataset.prevStatus !== sc.status && !S.timer;
     el.dataset.prevStatus = sc.status;
     el.innerHTML = netScoreHTML(S, sm);
     if (changed) el.querySelector(".net-badge")?.classList.add("is-changed");
   });
   ```
3. Rebuild `index.html` with `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py`.

## Boundaries

- Do NOT fire `.is-changed` on initial mount (`!el.dataset.prevStatus`) or while `S.timer` is playing.
- Do NOT touch ECharts `planeOpt` animation settings (`template.html:908` already respects `!reduceMotion()`).
- If `netSync` (`1127-1144`) has drifted since `0f3e8cf5`, STOP and report.

## Verification

- **Mechanical**:
  - Run `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py` → exits `0`.
  - Run `uv run .claude/skills/verify-figure-pages/check_page.py load notes/Blog/visuals/random-search-baseline-prototype/index.html --state "v=3" --state "v=4" --out verify-evidence/figure-pages/plan-009/load` → `RESULT pass`.
- **Feel check**:
  - Open `index.html?v=3`, Section 3 (`N = 16`): click `16×1` → `4×4`. Confirm ONLY Latin hypercube's badge pulses cleanly (`✓ Balanced` → `✗ Gaps and clumps`) while Scrambled Sobol's `✓ Balanced` and Plain random's `✗ Gaps and clumps` remain calm — drawing the eye straight to the exact contrast.
  - Press `▶ Play`: confirm badges do NOT pulse repeatedly during automated playback.
  - Click `N = 16` → `N = 20`: confirm Scrambled Sobol's badge pulses once as it shifts from `✓ Balanced` to `As even as 20 points allow`.
  - Toggle `prefers-reduced-motion: reduce`: confirm pure `fade 150ms ease` with no scale.
- **Done when**: Status flips trigger one `180ms` pulse solely on badges whose verdict changed, playback triggers zero pulses, and all load checks pass.
