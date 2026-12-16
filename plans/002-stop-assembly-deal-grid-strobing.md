# 002 — Stop Assembly Station 3 deal grid from strobing already-dealt sprites

- **Status**: DONE
- **Commit**: 0f3e8cf5
- **Severity**: HIGH
- **Category**: Interruptibility & Purpose
- **Estimated scope**: 1 source file (`notes/Blog/visuals/random-search-baseline-prototype/template.html`) + rebuild (`index.html`), ~30 lines

## Problem

On Assembly (Variant 1) Station 3 ("Deal the cards"), `alDealUpdate` replaces the entire `#al-grid.innerHTML` on every `Deal one` click and every `60ms` interval tick during `Deal a slot to every team`. Because `.al-deal-grid .cell .spr` runs `@keyframes pop 160ms var(--ease-out) both`, every already-dealt sprite across all 16–64 teams is torn down, re-created, and re-animated simultaneously every 60 ms — strobing the entire grid and making it impossible to see which single card was just dealt.

```css
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:277-278 — current */
.al-deal-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(96px, 1fr)); gap: 6px; }
.al-deal-grid .cell .spr { animation: pop 160ms var(--ease-out) both; }
```

```js
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:881-889 — current */
function tmini(mode, n, t, { pressed = null, upto = Infinity } = {}) {
  const cat = getCat(mode, n)[t];
  const cells = cat.map((x, p) => {
    const dealt = mode === "batch-deck" ? p * n + t < upto : t * 6 + p < upto;
    if (!dealt) return `<div class="cell"></div>`;
    return `<div class="cell ${x[5].length ? "skipped" : ""} ${D.cards[x[0]].mega ? "mega" : ""}">${spr(x[0], 32)}</div>`;
  }).join("");
  return `<div class="tmini" ${pressed === null ? "" : `role="button" tabindex="0" aria-pressed="${pressed}" data-team="${t}"`}><div class="tmini-num"><span>Team ${t + 1}</span></div>${cells}</div>`;
}

/* notes/Blog/visuals/random-search-baseline-prototype/template.html:1481 — current */
el.querySelector("#al-grid").innerHTML = [...Array(n).keys()].map(t => tmini(AL.mode, n, t, { upto: k, pressed: t === AL.team })).join("");
```

## Target

Keep the team tiles and their 6 cell slots mounted in `#al-grid` across deal steps, patching only cells whose dealt state changed and applying the `pop` animation solely via a `.is-new` class on the newly filled sprite (never on already-dealt sprites, and never on `Deal the rest` bulk fills):

```css
/* target */
.al-deal-grid .cell .spr { animation: none; }
.al-deal-grid .cell .spr.is-new { animation: pop 160ms var(--ease-out) both; }
```

Under `@media (prefers-reduced-motion: reduce)` (coordinated with Plan 001):

```css
.al-deal-grid .cell .spr.is-new {
  animation-name: fade;
  animation-duration: 150ms;
  animation-timing-function: ease;
}
```

## Repo conventions to follow

- Existing easing token in `template.html:14`: `--ease-out: cubic-bezier(0.23, 1, 0.32, 1);`.
- Existing `@keyframes pop` in `template.html:220`: `@keyframes pop { from { opacity: 0; transform: scale(0.9); } to { opacity: 1; transform: none; } }` (scale starts at `0.9`, never `0`).
- Keyboard focus preservation in `template.html:1499` (`grid.querySelector(...).focus({ preventScroll: true })`) — keeping DOM nodes mounted preserves focus naturally without even losing click focus during rapid clicks.

## Steps

1. In `notes/Blog/visuals/random-search-baseline-prototype/template.html:278`, change `.al-deal-grid .cell .spr { animation: pop 160ms var(--ease-out) both; }` to:
   ```css
   .al-deal-grid .cell .spr { animation: none; }
   .al-deal-grid .cell .spr.is-new { animation: pop 160ms var(--ease-out) both; }
   ```
   (And if Plan 001 is already applied, update its reduced-motion selector from `.al-deal-grid .cell .spr` to `.al-deal-grid .cell .spr.is-new`.)
2. In `alWireDeal(el)` (`template.html:1492-1512`), initialize `#al-grid` once with empty cells (`tmini(AL.mode, AL.n, t, { upto: 0, pressed: t === AL.team })` or add `data-cell="${p}"` on each `.cell` inside `tmini`), and track `let prevDealt = 0`.
3. In `alDealUpdate(el, cov, { animateNew = true } = {})` (`template.html:1476-1491`):
   - Instead of overwriting `grid.innerHTML`, update `aria-pressed` on each `.tmini[data-team]` in place.
   - If `k < prevDealt` (Reset), clear cells whose deal index `>= k` (remove `.skipped`, `.mega`, and child `<img>`).
   - For deal indices `i` from `prevDealt` to `k - 1`, compute `[t, p]` (same formula as `alDealCounts` at `template.html:1473`), populate that single `.tmini[data-team="${t}"] .cell[data-cell="${p}"]` with `.skipped`/`.mega` classes and `spr(x[0], 32)`, and add class `is-new` to the new `<img>` **only when `animateNew && (k - prevDealt === 1)`** (so single steps and 60ms round ticks pop only the newly arrived card, while `Deal the rest` snaps all remaining cards in cleanly without a 384-sprite flash).
   - Remove `.is-new` from any previous cell on the next step (or on `animationend`).
   - Set `prevDealt = k`.
4. Pass `{ animateNew: a !== "all" }` from the `[data-deal]` click handler (`template.html:1503-1511`), and avoid calling `grid.innerHTML = ...` on team selection clicks (`choose` only updates `aria-pressed`, `#al-insp`, and `alTrack()`).
5. Rebuild `index.html` with `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py`.

## Boundaries

- Do NOT alter `tmini` behavior for Workbench (Variant 2) — if you add `data-cell="${p}"` to `.cell`, keep Workbench rendering identical.
- Do NOT change deal order, Species Clause skip dots, or Mega outline styles.
- Do NOT animate `Deal the rest` with staggered delays (bulk completion must stay instant).
- If lines around `tmini` (`881-889`) or `alDealUpdate` (`1476-1512`) have drifted from `0f3e8cf5`, STOP and report.

## Verification

- **Mechanical**:
  - Run `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py` → exits `0`.
  - Run `uv run .claude/skills/verify-figure-pages/check_page.py load notes/Blog/visuals/random-search-baseline-prototype/index.html --state "v=1" --out verify-evidence/figure-pages/plan-002/load` → `RESULT pass`.
- **Feel check**:
  - Open `index.html?v=1`, advance to Station 3, click `Reset`, then click `Deal one` five times quickly: confirm ONLY the newest Pokémon sprite pops (`160ms`), while cards 1–4 remain completely still.
  - Click `Deal a slot to every team`: confirm a clean ripple as each team receives its one new card with zero flashing on prior slots.
  - Click `Team 7` then `Team 11` mid-deal: confirm focus and active ring move cleanly without re-animating any sprite in `#al-grid`.
  - Click `Deal the rest`: confirm remaining slots appear immediately with no mass bounce.
  - In DevTools Animations panel at 10% playback, click `Deal one` and confirm exactly **1** `pop` animation timeline is created per click.
- **Done when**: Each `Deal one` or round-tick triggers at most 1 sprite `pop` animation, clicking a team card triggers 0 grid sprite animations, and all browser load checks pass.
