# 005 — Patch Stat Points bars in place during slider drags

- **Status**: DONE
- **Commit**: 0f3e8cf5
- **Severity**: MEDIUM
- **Category**: Purpose & Performance
- **Estimated scope**: 1 source file (`notes/Blog/visuals/random-search-baseline-prototype/template.html`) + rebuild (`index.html`), ~45 lines

## Problem

`.sbar-fill` defines `transition: transform 200ms var(--ease-out)` (`template.html:196`), but every live Stat Points lab replaces its bar container's entire `.innerHTML` on every slider `input` event (`spLabWire` at `1257-1258`, `alWireStats` at `1564`, `wbMain` at `1719`, `esMaps` at `1870-1871`). Replacing DOM nodes on every 60fps drag tick discards the CSS transition entirely, thrashes 24+ DOM nodes per frame, and prevents discrete jumps (such as clicking Team slot 1→6 or "Back to the batch's numbers") from ever animating smoothly.

```css
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:191-199 — current */
.sbars { grid-column: 1 / -1; display: grid; gap: 3px; }
.sbar { display: grid; grid-template-columns: 30px 1fr 22px; align-items: center; gap: 6px; font-size: 12px; line-height: 14px; }
.sbar-k { color: var(--ink-3); }
.sbar-v { text-align: right; font-variant-numeric: tabular-nums; color: var(--ink); }
.sbar-track { height: 6px; border-radius: 3px; background: var(--sunk); overflow: hidden; }
.sbar-fill { display: block; height: 100%; width: 100%; background: var(--exact); transform-origin: left center; transition: transform 200ms var(--ease-out); }
.sbars.logr .sbar-fill { background: var(--logr); }
.sbar.cap .sbar-v { font-weight: 600; }
.sbar.zero .sbar-v { color: var(--ink-3); }
```

```js
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:1255-1258 — current (same pattern at 1564, 1719, 1870-1871) */
const draw = () => {
  const p = st.slot, ex = exactMap(st.u.slice(0, 5)), lr = logRatioMap(st.u);
  root.querySelector('[data-sp="ex"]').innerHTML = statBars(shiftStats(ex.coords, p), "exact");
  root.querySelector('[data-sp="lr"]').innerHTML = statBars(shiftStats(lr.coords, p), "log-ratio");
```

## Target

Keep the 6 `.sbar` elements mounted inside each live bar container via a small `patchStatBars(container, spread, map, { instant = false })` helper:

- During continuous slider drags (`input` event), set `container.dataset.dragging = "true"` so bars follow the thumb 1:1 with zero lag (`transition: none`).
- On discrete changes (switching Team slot 1–6 or clicking "Back to the batch's numbers"), clear `data-dragging` so bars smoothly glide (`transform 200ms var(--ease-out)`) from the old spread to the new spread.

```css
/* target addition right after template.html:196 */
[data-dragging="true"] .sbar-fill { transition: none; }
```

```js
/* target helper right after statBars() at template.html:863 */
function patchStatBars(container, spread, map, { instant = false } = {}) {
  const root = container.querySelector(".sbars");
  if (!root || root.children.length !== 6) {
    container.innerHTML = statBars(spread, map);
    return;
  }
  container.toggleAttribute("data-dragging", instant);
  root.classList.toggle("logr", map === "log-ratio");
  spread.forEach((v, k) => {
    const row = root.children[k];
    row.classList.toggle("cap", v === 32);
    row.classList.toggle("zero", v === 0);
    row.querySelector(".sbar-fill").style.transform = `scaleX(${v / 32})`;
    row.querySelector(".sbar-v").textContent = v;
  });
}
```

## Repo conventions to follow

- `.sbar-fill` already animates GPU-composited `transform: scaleX(...)` with `transform-origin: left center` (`template.html:196`), never `width`.
- `.sbar-fill { transition: none; }` is already present under `prefers-reduced-motion: reduce` (Plan 001).

## Steps

1. In `notes/Blog/visuals/random-search-baseline-prototype/template.html:196`, add `[data-dragging="true"] .sbar-fill { transition: none; }` immediately after `.sbar-fill`.
2. Right after `statBars` (`template.html:863`), add `patchStatBars(container, spread, map, { instant = false })`.
3. Update all four live Stat Points labs to call `patchStatBars`:
   - `spLabWire` (`template.html:1254-1265`): pass `{ instant: true }` inside the `[data-spu]` `input` handler and `{ instant: false }` inside the `wireSeg` slot-switch handler.
   - `alWireStats` (`template.html:1562-1569`): replace `el.querySelector("#al-bars").innerHTML = ...` with `patchStatBars(el.querySelector("#al-bars"), ..., AL.map, { instant: true })`.
   - `wbMain` (`template.html:1717-1725`): replace `el.querySelector("#wb-bars").innerHTML = ...` with `patchStatBars(el.querySelector("#wb-bars"), ..., WB.map, { instant: true })`.
   - `esMaps` / `wireEssay` (`template.html:1866-1885`): pass `instant` boolean (`true` from `[data-u]` `input`, `false` from `es-slot` click) and use `patchStatBars` for `#es-ex` and `#es-lr`.
4. Rebuild `index.html` with `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py`.

## Boundaries

- Do NOT change static `monTile` bar rendering (`template.html:878`) — those bars do not update live on drag.
- Do NOT animate `width` on `.sbar-fill`; keep `transform: scaleX(...)` strictly.
- If any of the four lab functions have drifted since `0f3e8cf5`, STOP and report.

## Verification

- **Mechanical**:
  - Run `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py` → exits `0`.
  - Run `uv run .claude/skills/verify-figure-pages/check_page.py load notes/Blog/visuals/random-search-baseline-prototype/index.html --state "v=2" --state "v=3" --state "v=4" --state "v=5" --out verify-evidence/figure-pages/plan-005/load` → `RESULT pass`.
- **Feel check**:
  - Open `index.html?v=4`, scroll to Figure 6 (Stat Points lab): drag the `HP` slider rapidly back and forth and confirm the bars track the thumb instantaneously with zero rubber-band lag (no `200ms` trail).
  - Click Team slot `1` → `2` → `3`: confirm all 6 bars glide cleanly (`200ms var(--ease-out)`) to the rotated spread without flickering DOM nodes.
  - In DevTools Elements panel, inspect `.sbar-fill` while dragging and confirm the DOM element is **not** recreated (highlight stays attached) and `style="transform: scaleX(...)"` updates in place.
  - Enable `prefers-reduced-motion: reduce` and click Team slot `1` → `2`: confirm bars snap cleanly with `transition: none`.
- **Done when**: All four Stat Points labs patch bars in place, slider drags have zero lag, slot switches glide over `200ms`, and load checks pass.
