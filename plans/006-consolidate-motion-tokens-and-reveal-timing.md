# 006 — Consolidate motion tokens, remove dead CSS, and tighten scroll-reveal timing

- **Status**: DONE
- **Commit**: 0f3e8cf5
- **Severity**: LOW
- **Category**: Cohesion & Tokens
- **Estimated scope**: 1 source file (`notes/Blog/visuals/random-search-baseline-prototype/template.html`) + rebuild (`index.html`), ~18 lines

## Problem

The stylesheet defines `--ease-out` and `--ease-in-out` at `template.html:14-15`, but leaves dead motion CSS (`.wb-flash` at `342`, `[data-anim]` at `223`) and mixes inline duration/easing literals across scroll reveals and interactive controls. In addition, `.es-reveal` runs `400ms` (`template.html:368`) — legal under the explanatory tier, but noticeably sluggish when a reader scrolls briskly through Field guide or Paired essay.

```css
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:12-16 — current */
:root {
  --font-mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
  --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
  --ease-in-out: cubic-bezier(0.77, 0, 0.175, 1);
}

/* template.html:342 — dead rule (no element uses .wb-flash) */
.wb-flash { animation: fade 200ms ease-out; }

/* template.html:368-370 — current */
.es-reveal { opacity: 0; transform: translateY(12px); transition: opacity 400ms var(--ease-out), transform 400ms var(--ease-out); }
.es-reveal.in { opacity: 1; transform: none; }
@media (prefers-reduced-motion: reduce) { .es-reveal { transform: none; transition: opacity 200ms ease; } }
```

## Target

Add shared duration tokens alongside `--ease-out` and `--ease-in-out` in `:root`, remove dead `.wb-flash`, and tighten `.es-reveal` to `280ms var(--ease-out)` (`150ms ease` under reduced motion):

```css
/* target :root tokens */
:root {
  --font-mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
  --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
  --ease-in-out: cubic-bezier(0.77, 0, 0.175, 1);
  --dur-fast: 150ms;
  --dur-press: 160ms;
  --dur-ui: 200ms;
  --dur-reveal: 280ms;
}

/* target .es-reveal */
.es-reveal { opacity: 0; transform: translateY(10px); transition: opacity var(--dur-reveal) var(--ease-out), transform var(--dur-reveal) var(--ease-out); }
.es-reveal.in { opacity: 1; transform: none; }
@media (prefers-reduced-motion: reduce) { .es-reveal { transform: none; transition: opacity var(--dur-fast) ease; } }
```

## Repo conventions to follow

- Existing easing tokens in `template.html:14-15` match `AUDIT.md` #2 verbatim (`cubic-bezier(0.23, 1, 0.32, 1)` and `cubic-bezier(0.77, 0, 0.175, 1)`).
- Keep color/hover transitions on `ease` (`AUDIT.md` #2: "Hover / color change → `ease`"), using `var(--dur-fast)` (`150ms`) for duration consistency.

## Steps

1. In `notes/Blog/visuals/random-search-baseline-prototype/template.html:12-16`, add `--dur-fast: 150ms; --dur-press: 160ms; --dur-ui: 200ms; --dur-reveal: 280ms;` inside `:root`.
2. Delete the unused `.wb-flash` rule at `template.html:342` (confirm via grep that `wb-flash` does not appear anywhere else in `template.html`).
3. Update `.es-reveal` (`template.html:368-370`) to use `translateY(10px)` and `var(--dur-reveal) var(--ease-out)` (and `var(--dur-fast) ease` under `prefers-reduced-motion: reduce`).
4. Update the hover/color/press transitions on `.theme-toggle`, `.seg button`, `.chip`, `.btn`, `.fg-f`, `.gp`, `.tmini[role="button"]`, `.mo-pipe button`, `.mo-matrix button`, and `.sbar-fill` to reference `var(--dur-fast)`, `var(--dur-press)`, and `var(--dur-ui)`.
5. Rebuild `index.html` with `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py`.

## Boundaries

- Do NOT touch `.proto-picker` CSS (`PICKER.md` requires verbatim hardcoded durations/curves on the picker).
- Do NOT introduce `ease-in` anywhere.
- If line numbers have shifted from `0f3e8cf5` (e.g., after Plans 001–005), locate rules by selector and verify exact matches before editing.

## Verification

- **Mechanical**:
  - Grep `template.html` for `wb-flash` and `data-anim` → 0 matches.
  - Run `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py` → exits `0`.
  - Run `uv run .claude/skills/verify-figure-pages/check_page.py load notes/Blog/visuals/random-search-baseline-prototype/index.html --state "v=1" --state "v=2" --state "v=3" --state "v=4" --state "v=5" --out verify-evidence/figure-pages/plan-006/load` → `RESULT pass | 20 captures, 0 failed`.
- **Feel check**:
  - Scroll swiftly down Variant 3 (`3`) and Variant 4 (`4`): confirm figures appear crisply (`280ms`) without lagging behind scroll position.
  - Toggle `prefers-reduced-motion: reduce` and reload Variant 4: confirm figures fade in cleanly (`150ms`) with zero vertical travel.
- **Done when**: Shared duration tokens govern all UI and reveal transitions, dead CSS rules are deleted, and all 20 load captures pass.
