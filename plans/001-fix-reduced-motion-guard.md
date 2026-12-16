# 001 — Fix broken reduced-motion guard across all animated selectors

- **Status**: DONE
- **Commit**: 0f3e8cf5
- **Severity**: HIGH
- **Category**: Accessibility
- **Estimated scope**: 1 source file (`notes/Blog/visuals/random-search-baseline-prototype/template.html`) + rebuild (`index.html`), ~25 lines

## Problem

The global `@media (prefers-reduced-motion: reduce)` rule targets `[data-anim]`, an attribute no element in the DOM carries. As a result, users who request reduced motion still receive `scale(0.9)` (`pop`) and `translateY(8px)` (`rise`) transform animations, staggered delays, and a `300ms` horizontal progress-bar transform.

```css
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:217-224 — current */
/* Entrance motion (variants) */
@keyframes rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@keyframes fade { from { opacity: 0; } to { opacity: 1; } }
@keyframes pop { from { opacity: 0; transform: scale(0.9); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) {
  .sbar-fill { transition: none; }
  [data-anim] { animation-name: fade !important; animation-duration: 150ms !important; }
}
```

Unprotected selectors using those keyframes or transform transitions:

```css
/* template.html:234 — current */
.al-line-fill { position: absolute; inset: 0; background: var(--accent); transform-origin: left center; transform: scaleX(0); transition: transform 300ms var(--ease-in-out); border-radius: 1px; }

/* template.html:247, 251, 253-255, 278 — current */
.al-slot .spr { width: 40px; height: 40px; animation: pop 200ms var(--ease-out) both; }
.al-stamp { font-size: 12px; line-height: 16px; padding: 4px 8px; border-radius: 999px; background: var(--ok-bg); color: var(--ok); font-weight: 600; flex: none; animation: pop 200ms var(--ease-out) both; }
.al-panel > * { animation: rise 300ms var(--ease-out) both; }
.al-panel[data-still] > * { animation: none; }
.al-panel > *:nth-child(2) { animation-delay: 40ms; } .al-panel > *:nth-child(3) { animation-delay: 80ms; } .al-panel > *:nth-child(4) { animation-delay: 120ms; }
.al-deal-grid .cell .spr { animation: pop 160ms var(--ease-out) both; }

/* template.html:430 — current */
.gpop { position: absolute; z-index: 60; padding: 12px 14px; border-radius: var(--r); background: var(--panel); border: 1px solid var(--rule-2); box-shadow: 0 12px 32px rgba(0, 0, 0, 0.2); font: 14px/21px var(--font-ui); color: var(--ink-2); animation: rise 160ms var(--ease-out) both; }
```

## Target

Drop all movement (`scale`, `translateY`, progress `scaleX`, stagger delays, and `:active` press scale) under `prefers-reduced-motion: reduce`, while preserving a gentle `150ms ease` opacity fade so state updates still communicate clearly:

```css
/* target — placed after all component animation rules (e.g. right before picker CSS at template.html:648) so cascade order never overrides it */
@media (prefers-reduced-motion: reduce) {
  .sbar-fill,
  .al-line-fill {
    transition: none;
  }
  .al-slot .spr,
  .al-stamp,
  .al-panel > *,
  .al-deal-grid .cell .spr,
  .gpop {
    animation-name: fade;
    animation-duration: 150ms;
    animation-timing-function: ease;
    animation-delay: 0ms;
  }
  .al-panel[data-still] > * {
    animation: none;
  }
  .theme-toggle:active,
  .seg button:active,
  .chip:active,
  .btn:active,
  .fg-f:active {
    transform: none;
  }
}
```

## Repo conventions to follow

- Existing reduced-motion exemplar in `notes/Blog/visuals/random-search-baseline-prototype/template.html:370`:
  ```css
  @media (prefers-reduced-motion: reduce) { .es-reveal { transform: none; transition: opacity 200ms ease; } }
  ```
- Existing JS reduced-motion check in `template.html:797`: `const reduceMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;` (already gates ECharts animation and step intervals — keep intact).
- Never modify `.proto-picker` CSS (`template.html:650-745`).

## Steps

1. In `notes/Blog/visuals/random-search-baseline-prototype/template.html:221-224`, delete the dead `@media (prefers-reduced-motion: reduce)` block that targeted `[data-anim]`.
2. Right before the `/* Prototype picker */` comment (around `template.html:648`), insert the target `@media (prefers-reduced-motion: reduce)` block above so it sits after `.al-slot .spr`, `.al-stamp`, `.al-panel > *`, `.al-deal-grid .cell .spr`, `.al-line-fill`, and `.gpop` in the cascade without needing `!important`.
3. Rebuild `index.html` by running `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py`.

## Boundaries

- Do NOT touch `.proto-picker` CSS or JS (`PICKER.md` spec).
- Do NOT touch `notes/Blog/visuals/random-search-baseline/` or any file outside `notes/Blog/visuals/random-search-baseline-prototype/`.
- Do NOT remove opacity feedback (`fade 150ms ease`) — reduced motion means drop movement, not all state indication.
- If the line numbers or selectors have drifted since commit `0f3e8cf5`, STOP and report instead of improvising.

## Verification

- **Mechanical**:
  - Run `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py` → exits `0`, prints `1680/1680` Validator accepted and `10 palettes pass AA text contrast`.
  - Run `uv run .claude/skills/verify-figure-pages/check_page.py load notes/Blog/visuals/random-search-baseline-prototype/index.html --state "v=1" --state "v=2" --state "v=3" --state "v=4" --state "v=5" --out verify-evidence/figure-pages/plan-001/load` → prints `RESULT pass | 20 captures, 0 failed`.
- **Feel check**:
  - Open `index.html` in Chrome DevTools → Rendering panel → enable `Emulate CSS media feature prefers-reduced-motion: reduce`.
  - Switch to Variant 1 (`1`), advance through Stations 1 → 5, and click `Deal one`: confirm the station progress line jumps cleanly without sliding, station sections fade in (`150ms`) with zero upward drift, and dealt sprites fade in without scaling.
  - Switch to Variant 4 (`4`), tap any dotted glossary word: confirm `.gpop` fades in with zero vertical travel.
  - Set DevTools Animations panel playback to 10% and inspect computed `animationName` on `.al-panel > *` and `.gpop`: confirm `fade`, never `rise` or `pop`.
  - Disable reduced motion and verify normal `rise`/`pop` entrances still play.
- **Done when**: Zero `[data-anim]` selectors remain, all five animated selectors resolve to `fade 150ms ease` with `0ms` delay under `prefers-reduced-motion: reduce`, `.al-line-fill` and `.sbar-fill` have `transition: none`, and the 20-capture load check passes.
