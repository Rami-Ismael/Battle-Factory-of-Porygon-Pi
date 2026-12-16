# 008 — Add linked highlighting and soft crossfade to Field guide's clickable team anatomy

- **Status**: DONE
- **Commit**: 0f3e8cf5
- **Severity**: LOW
- **Category**: Missed Opportunity (Explanatory — Linked highlighting & blur-masked swap)
- **Estimated scope**: 1 source file (`notes/Blog/visuals/random-search-baseline-prototype/template.html`) + rebuild (`index.html`), ~35 lines

## Problem

In Field guide (Variant 4 — the chosen production direction), Figure 1 (`template.html:1960-1963`) lets a newcomer click any of the 6 fields (`Species`, `Held item`, `Ability`, `Moves`, `Stat Alignment`, `Stat Points`) on any of the 6 Pokémon rows to learn where `regmb-vocabulary.json` supplies it. Currently, clicking a pill only marks that one pill (`aria-pressed="true"`) and teleports the entire right-hand `#fg-note` text in one frame — missing the chance to visually link that field across all 6 Pokémon on the team and smooth the explanation swap.

```css
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:519-532 — current */
.fg-row { display: grid; grid-template-columns: 56px 1fr; gap: 10px; align-items: center; padding: 8px; border-radius: var(--r); background: var(--panel); border: 1px solid var(--rule); }
...
.fg-f { border: 1px solid var(--rule-2); background: transparent; border-radius: 999px; padding: 3px 10px; font-size: 13px; line-height: 18px; color: var(--ink-2); display: inline-flex; align-items: center; gap: 6px; transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease; max-width: 100%; text-align: left; }
.fg-f[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
...
.fg-anat-note { position: sticky; top: 16px; padding: 18px; border-radius: var(--r); background: color-mix(in oklab, var(--accent) 7%, var(--panel)); border: 1px solid color-mix(in oklab, var(--accent) 30%, var(--rule)); display: grid; gap: 8px; }
```

```js
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:2026-2032 — current */
const team = root.querySelector(".fg-anat-team");
team.addEventListener("click", e => {
  const b = e.target.closest(".fg-f"); if (!b) return;
  FG.slot = +b.dataset.slot; FG.field = b.dataset.field;
  team.querySelectorAll(".fg-f").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
  root.querySelector("#fg-note").innerHTML = fgAnatNote();
});
```

## Target

1. **Linked field highlighting across all 6 Pokémon rows:** When the user selects e.g. `Held item` on Pokémon 1, mark the matching `[data-field="item"]` pill on the other 5 rows with `data-linked="true"` (subtle accent tint + border) and mark the active row `.fg-row[data-active="true"]` so the reader sees in one glance *"every Pokémon on the team gets this field from the same rulebook column."*
2. **Blur-masked note swap (`AUDIT.md` #7):** Wrap `#fg-note`'s inner content update with a quick `150ms var(--ease-out)` keyframe (`fg-swap`: `opacity: 0.45; filter: blur(2px)` → `opacity: 1; filter: none`, never exceeding `2px` blur; reduced to pure `opacity` fade under `prefers-reduced-motion: reduce`).

```css
/* target */
.fg-row { transition: border-color 150ms ease, background-color 150ms ease; }
.fg-row[data-active="true"] { border-color: color-mix(in oklab, var(--accent) 55%, var(--rule)); }
.fg-f[data-linked="true"]:not([aria-pressed="true"]) {
  border-color: color-mix(in oklab, var(--accent) 50%, var(--rule-2));
  background: color-mix(in oklab, var(--accent) 9%, transparent);
  color: var(--ink);
}
@keyframes fgSwap {
  from { opacity: 0.45; filter: blur(2px); }
  to { opacity: 1; filter: none; }
}
.fg-anat-note.is-swapping > * { animation: fgSwap 150ms var(--ease-out) both; }
@media (prefers-reduced-motion: reduce) {
  .fg-anat-note.is-swapping > * { animation: fade 150ms ease both; }
}
```

## Repo conventions to follow

- Matches `EXPLAINERS.md` ("Linked highlighting: one action, and every dependent view answers in causal order") and `AUDIT.md` #7 ("A jarring crossfade... can be masked with subtle `filter: blur(2px)` during the transition", strictly `< 20px` per `AUDIT.md` #5).
- Uses existing `--accent`, `--rule`, `--rule-2`, and `--ease-out` tokens so both Botanical Cream & Ochre light and dark themes automatically maintain AA contrast.

## Steps

1. In `notes/Blog/visuals/random-search-baseline-prototype/template.html:519-532`, add the target CSS rules for `.fg-row[data-active="true"]`, `.fg-f[data-linked="true"]`, `@keyframes fgSwap`, `.fg-anat-note.is-swapping > *`, and the `prefers-reduced-motion: reduce` override.
2. In `fgAnatRows()` (`template.html:1936-1944`), add `data-active="${p === FG.slot}"` on each `.fg-row` and `data-linked="${k === FG.field}"` on each `.fg-f` so initial load already shows the linked `Species` pills across all 6 rows.
3. In `wireFieldGuide` (`template.html:2026-2032`), on pill click:
   - Update `aria-pressed` (`x === b`) and `data-linked` (`x.dataset.field === FG.field`) on all `.fg-f` pills.
   - Update `data-active` (`i === FG.slot`) on all `.fg-row` elements.
   - Update `#fg-note.innerHTML = fgAnatNote()`, then restart `.is-swapping` cleanly (`note.classList.remove("is-swapping"); void note.offsetWidth; note.classList.add("is-swapping");`).
4. Rebuild `index.html` with `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py`.

## Boundaries

- Do NOT blur past `2px` (`AUDIT.md` #5 Safari performance rule).
- Do NOT change the explanatory text or rulebook fields in `fgSource()` (copy fixes belong in `#606` / separate spec task).
- If `fgAnatRows` (`1936-1944`) or `wireFieldGuide` (`2026-2032`) have drifted since `0f3e8cf5`, STOP and report.

## Verification

- **Mechanical**:
  - Run `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py` → exits `0`.
  - Run `uv run .claude/skills/verify-figure-pages/check_page.py load notes/Blog/visuals/random-search-baseline-prototype/index.html --state "v=4" --out verify-evidence/figure-pages/plan-008/load` → `RESULT pass` (light & dark, desktop & phone).
- **Feel check**:
  - Open `index.html?v=4`, Figure 1: click `Held item` on Pokémon 2, then `Stat Points` on Pokémon 4. Confirm the matching pill subtly highlights across all 6 Pokémon rows in unison while the clicked pill gets the solid accent fill and `#fg-note` performs a crisp `150ms` soft crossfade.
  - In DevTools Animations panel at 10% playback, confirm `fgSwap` resolves cleanly with no layout jump.
  - Toggle `prefers-reduced-motion: reduce` and confirm `#fg-note` uses pure `fade 150ms ease` with zero blur.
- **Done when**: Clicking any anatomy pill highlights the matching field across all 6 rows, `#fg-note` swaps via `150ms` blur-masked fade (opacity-only under reduced motion), and load captures pass in light and dark.
