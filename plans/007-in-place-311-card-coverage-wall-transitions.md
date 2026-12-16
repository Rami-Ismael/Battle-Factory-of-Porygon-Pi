# 007 — Transition the 311-card species coverage wall in place across batch sizes

- **Status**: DONE
- **Commit**: 0f3e8cf5
- **Severity**: LOW
- **Category**: Missed Opportunity (Explanatory — Units that change in place)
- **Estimated scope**: 1 source file (`notes/Blog/visuals/random-search-baseline-prototype/template.html`) + rebuild (`index.html`), ~45 lines

## Problem

`.es-wall .w` already declares `transition: opacity 250ms ease` (`template.html:385`), because watching greyed-out unseen Pokémon flip to full color as `N` grows from `8 → 16 → 32 → 64` is the clearest visual proof of why a shared deck beats independent draws (`90 → 0` missing). However, `esWalls` (`template.html:1857`), `wireFieldGuide` (`template.html:2034`), and Monograph's wall updater all replace the entire container's `.innerHTML` on every batch-size click — destroying all 311 DOM tiles and preventing the `opacity` transition from ever running.

```css
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:384-389 — current */
.es-wall { display: grid; grid-template-columns: repeat(auto-fill, minmax(26px, 1fr)); gap: 2px; }
.es-wall .w { position: relative; aspect-ratio: 1; border-radius: 3px; background: var(--sunk); transition: opacity 250ms ease; }
.es-wall .w .spr { width: 100%; height: 100%; }
.es-wall .w.miss { opacity: 0.18; }
.es-wall .w.miss .spr { filter: grayscale(1); }
.es-wall .w b { position: absolute; right: -1px; top: -2px; font-size: 12px; line-height: 12px; padding: 0 2px; border-radius: 3px; background: var(--accent); color: var(--on-accent); font-family: var(--font-ui); }
```

```js
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:1268-1273 — current */
function wallHTML(mode, n) {
  const c = coverage(mode, n), h = timesHist(c);
  return `<div class="es-side"><h3><span class="swatch" style="background:var(--${MODE[mode].cls})"></span>${MODE[mode].name}</h3>
    <p class="stat"><b>${311 - h[0]}</b> of 311 cards dealt · <b>${h[0]}</b> missing · <b>${h.slice(2).reduce((a, b) => a + b, 0)}</b> dealt twice or more · ${n * 6} Pokémon</p>
    <div class="es-wall">${c.map((v, i) => `<div class="w ${v === 0 ? "miss" : ""}">${spr(i, 26)}${v > 1 ? `<b>${v}</b>` : ""}</div>`).join("")}</div></div>`;
}

/* template.html:2034 — Field guide wall update (same pattern in esWalls at 1857) */
const walls = () => { root.querySelector("#fg-walls").innerHTML = wallHTML("batch-deck", FG.nDeck) + wallHTML("within-team", FG.nDeck); };
```

## Target

Mount each 311-card wall once per panel (`data-wall-mode="batch-deck"` / `"within-team"`) with all 311 `.w` tiles and a permanent `<b>` badge slot (`hidden` when count `<= 1`), then patch `.miss` and badge text in place via `patchWall(sideEl, mode, n)`. Add a crisp `220ms var(--ease-out)` opacity transition on `.es-wall .w` and a brief ring cue (`.just-dealt`) on cards that just transitioned from `miss` (`0`) to dealt (`>= 1`):

```css
/* target */
.es-wall .w {
  position: relative;
  aspect-ratio: 1;
  border-radius: 3px;
  background: var(--sunk);
  transition: opacity 220ms var(--ease-out), box-shadow 220ms var(--ease-out);
}
.es-wall .w.just-dealt {
  box-shadow: 0 0 0 1.5px var(--accent);
}
.es-wall .w b[hidden] { display: none; }
@media (prefers-reduced-motion: reduce) {
  .es-wall .w { transition: opacity 150ms ease; }
  .es-wall .w.just-dealt { box-shadow: none; }
}
```

## Repo conventions to follow

- Follows `EXPLAINERS.md` ("Units that change in place: one mark per item; affected items hollow or dim but never vanish, so the pattern of what changed can itself carry the derivation").
- Reuses `wallHTML` across Paired (Variant 3), Field guide (Variant 4), and Monograph (Variant 5) — consolidating the duplicated `side()` inside `esWalls` (`template.html:1851-1856`) as a bonus.
- Animates `opacity` and lightweight `box-shadow` only (no layout properties).

## Steps

1. In `notes/Blog/visuals/random-search-baseline-prototype/template.html:385-389`, update `.es-wall .w` with the target CSS rules above (including `.just-dealt`, `.es-wall .w b[hidden]`, and reduced-motion override).
2. Update `wallHTML(mode, n)` (`template.html:1268-1273`) so each `.es-side` carries `data-wall-mode="${mode}"`, its `<p class="stat">` carries `data-wall-stat`, and each `.w` renders `<b${v > 1 ? "" : " hidden"}>${v > 1 ? v : ""}</b>` inside `<div class="w ${v === 0 ? "miss" : ""}">`.
3. Add `patchWall(container, modes, n)` right after `wallHTML`:
   - If `container.querySelectorAll(".es-side[data-wall-mode]").length !== modes.length`, render `modes.map(m => wallHTML(m, n)).join("")` once and return.
   - Otherwise, for each mode, update `[data-wall-stat].innerHTML`, iterate the 311 existing `.w` tiles, check `wasMiss = tile.classList.contains("miss")`, toggle `.miss` for `v === 0`, toggle `.just-dealt` when `wasMiss && v > 0` (clearing `.just-dealt` after `450ms` via a stored timeout cleared on next click), and update the child `<b>` text/`hidden`.
4. Replace `innerHTML` wall rebuilds in `esWalls` (`template.html:1848-1865`), `wireFieldGuide` (`template.html:2034-2036`), and Monograph's wall refresh with `patchWall(...)`.
5. Rebuild `index.html` with `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py`.

## Boundaries

- Do NOT animate `filter: grayscale(1)` transitions across 311 sprites (can stutter on Safari; keep `grayscale` instant on `.miss` and transition `opacity` + `box-shadow`).
- Do NOT alter card ordering or coverage counts.
- If `wallHTML` (`1268-1273`) or `esWalls` (`1848-1865`) have drifted since `0f3e8cf5`, STOP and report.

## Verification

- **Mechanical**:
  - Run `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py` → exits `0`.
  - Run `uv run .claude/skills/verify-figure-pages/check_page.py load notes/Blog/visuals/random-search-baseline-prototype/index.html --state "v=3" --state "v=4" --state "v=5" --out verify-evidence/figure-pages/plan-007/load` → `RESULT pass`.
- **Feel check**:
  - Open `index.html?v=4`, scroll to Figure 4 (311 species cards), and step batch size `N = 8 → 16 → 32 → 64`: confirm all 311 sprites stay mounted (no image flicker), newly dealt cards fade smoothly to full opacity over `220ms` with a brief accent outline, and at `N = 64` the shared deck fills every remaining grey gap to `0 missing` while the independent side visibly stays patchy (`90 missing`).
  - Rapidly click `N = 8` / `N = 64` back and forth: confirm transitions retarget cleanly with zero stuck outlines.
  - Enable `prefers-reduced-motion: reduce`: confirm clean `150ms` opacity fade with no outline flash.
- **Done when**: Switching `N` mutates the existing 311 `.w` nodes in place in Variants 3, 4, and 5, zero sprites reload or flicker, and all load captures pass.
