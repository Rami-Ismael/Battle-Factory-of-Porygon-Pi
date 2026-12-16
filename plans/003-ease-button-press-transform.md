# 003 — Ease active press transform on all shared buttons, chips, and pills

- **Status**: DONE
- **Commit**: 0f3e8cf5
- **Severity**: MEDIUM
- **Category**: Physicality & Easing
- **Estimated scope**: 1 source file (`notes/Blog/visuals/random-search-baseline-prototype/template.html`) + rebuild (`index.html`), ~10 lines

## Problem

Every interactive control in the shared UI layer (`.theme-toggle`, `.seg button`, `.chip`, `.btn`, `.fg-f`) applies `:active { transform: scale(0.97); }`, but none of them include `transform` in their `transition` declaration. As a result, pressing and releasing any button or chip snaps instantly between `1` and `0.97` instead of feeling tactile.

```css
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:100-118 — current */
.theme-toggle { display: inline-flex; align-items: center; gap: 8px; height: 32px; padding: 0 12px; border: 1px solid var(--rule-2); border-radius: 999px; background: var(--panel); color: var(--ink-2); font-size: 13px; transition: color 150ms ease, border-color 150ms ease; flex: none; }
.theme-toggle:active { transform: scale(0.97); }
...
.seg button { border: 0; background: transparent; padding: 6px 12px; border-radius: 999px; font-size: 13px; line-height: 16px; color: var(--ink-2); transition: background-color 150ms ease, color 150ms ease; }
.seg button[aria-pressed="true"] { background: var(--panel); color: var(--ink); box-shadow: 0 0 0 1px var(--rule-2); font-weight: 500; }
.seg button:active { transform: scale(0.97); }
.chips { display: inline-flex; gap: 6px; flex-wrap: wrap; }
.chip { border: 1px solid var(--rule-2); background: var(--panel); border-radius: 8px; padding: 4px 10px; font-size: 13px; line-height: 16px; color: var(--ink-2); font-variant-numeric: tabular-nums; transition: background-color 150ms ease, color 150ms ease, border-color 150ms ease; }
.chip[aria-pressed="true"] { background: var(--accent); color: var(--on-accent); border-color: var(--accent); }
.chip:active { transform: scale(0.97); }
...
.btn { border: 1px solid var(--rule-2); background: var(--panel); border-radius: 8px; padding: 8px 14px; font-size: 14px; line-height: 16px; color: var(--ink); transition: background-color 150ms ease, border-color 150ms ease; }
.btn.primary { background: var(--accent); color: var(--on-accent); border-color: var(--accent); }
.btn:active { transform: scale(0.97); }
```

```css
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:523, 527 — current */
.fg-f { border: 1px solid var(--rule-2); background: transparent; border-radius: 999px; padding: 3px 10px; font-size: 13px; line-height: 18px; color: var(--ink-2); display: inline-flex; align-items: center; gap: 6px; transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease; max-width: 100%; text-align: left; }
.fg-f:active { transform: scale(0.97); }
```

## Target

Add `transform 160ms var(--ease-out)` to each of the five control selectors (exact duration and curve from `AUDIT.md` #3: `scale(0.97)` on `:active` with `transition: transform 160ms ease-out`, using the repo's strong `--ease-out` token):

```css
/* target */
.theme-toggle { transition: color 150ms ease, border-color 150ms ease, transform 160ms var(--ease-out); }
.seg button { transition: background-color 150ms ease, color 150ms ease, transform 160ms var(--ease-out); }
.chip { transition: background-color 150ms ease, color 150ms ease, border-color 150ms ease, transform 160ms var(--ease-out); }
.btn { transition: background-color 150ms ease, border-color 150ms ease, transform 160ms var(--ease-out); }
.fg-f { transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease, transform 160ms var(--ease-out); }
```

## Repo conventions to follow

- Existing easing token in `template.html:14`: `--ease-out: cubic-bezier(0.23, 1, 0.32, 1);`.
- Never use `transition: all` — list only the specific properties (`background-color`, `border-color`, `color`, `transform`).
- Disabled buttons already override `transform: none` (`template.html:118`).

## Steps

1. In `notes/Blog/visuals/random-search-baseline-prototype/template.html:100`, append `, transform 160ms var(--ease-out)` to `.theme-toggle`'s `transition`.
2. In `template.html:107`, append `, transform 160ms var(--ease-out)` to `.seg button`'s `transition`.
3. In `template.html:111`, append `, transform 160ms var(--ease-out)` to `.chip`'s `transition`.
4. In `template.html:115`, append `, transform 160ms var(--ease-out)` to `.btn`'s `transition`.
5. In `template.html:523`, append `, transform 160ms var(--ease-out)` to `.fg-f`'s `transition`.
6. Rebuild `index.html` with `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py`.

## Boundaries

- Do NOT touch `.proto-picker-item` (`PICKER.md` spec).
- Do NOT use `transition: all`.
- Do NOT change the `:active` scale factor (`0.97` is already within `0.95–0.98`).
- If any selector above has drifted since `0f3e8cf5`, STOP and report.

## Verification

- **Mechanical**:
  - Run `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py` → exits `0`.
  - Run `uv run .claude/skills/verify-figure-pages/check_page.py load notes/Blog/visuals/random-search-baseline-prototype/index.html --state "v=1" --state "v=4" --out verify-evidence/figure-pages/plan-003/load` → `RESULT pass`.
- **Feel check**:
  - Press and hold, then release a `.btn` ("Next"), `.chip` (`N = 16`), `.seg button` (`Sobol`), `.theme-toggle`, and Field guide `.fg-f` anatomy pill.
  - In DevTools Animations panel at 10% playback, confirm smooth `160ms` ease-out scale down to `0.97` and back to `1.0` with no layout shift.
  - Toggle `prefers-reduced-motion: reduce` (with Plan 001 applied) and confirm buttons no longer scale on press.
- **Done when**: All five selectors include `transform 160ms var(--ease-out)`, zero `transition: all` rules exist, and load checks pass.
