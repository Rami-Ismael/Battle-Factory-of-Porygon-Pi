# 004 — Anchor and transition the glossary popover from its trigger

- **Status**: DONE
- **Commit**: 0f3e8cf5
- **Severity**: MEDIUM
- **Category**: Physicality & Origin / Interruptibility
- **Estimated scope**: 1 source file (`notes/Blog/visuals/random-search-baseline-prototype/template.html`) + rebuild (`index.html`), ~35 lines

## Problem

The shared glossary popover `.gpop` (used in Paired, Field guide, and Monograph when tapping any dotted `.gp` term) uses a one-shot `@keyframes rise` (`translateY(8px)`) with the default center `transform-origin`, snaps closed instantly via `gpop.hidden = true`, and reuses a single DOM element without resetting its animation state when switching directly between two glossary words.

```css
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:430-432 — current */
.gpop { position: absolute; z-index: 60; padding: 12px 14px; border-radius: var(--r); background: var(--panel); border: 1px solid var(--rule-2); box-shadow: 0 12px 32px rgba(0, 0, 0, 0.2); font: 14px/21px var(--font-ui); color: var(--ink-2); animation: rise 160ms var(--ease-out) both; }
.gpop b { display: block; color: var(--ink); margin-bottom: 2px; }
.gpop[hidden] { display: none; }
```

```js
/* notes/Blog/visuals/random-search-baseline-prototype/template.html:1218-1236 — current */
const gpop = document.createElement("div");
gpop.className = "gpop"; gpop.id = "gpop"; gpop.setAttribute("role", "tooltip"); gpop.hidden = true;
document.body.appendChild(gpop);
let gpopFor = null;
function gpopClose() { if (gpopFor) gpopFor.setAttribute("aria-expanded", "false"); gpopFor = null; gpop.hidden = true; }
document.addEventListener("click", e => {
  const b = e.target.closest(".gp[data-gloss]");
  if (!b) { if (!e.target.closest("#gpop")) gpopClose(); return; }
  if (gpopFor === b) return gpopClose();
  gpopClose();
  const g = GLOSS[b.dataset.gloss];
  gpop.innerHTML = `<b>${esc(g.term)}</b>${g.short} ${g.long}`;
  gpop.hidden = false;
  const r = b.getBoundingClientRect(), w = Math.min(340, innerWidth - 24);
  gpop.style.width = w + "px";
  gpop.style.left = Math.max(12, Math.min(r.left, innerWidth - w - 12)) + scrollX + "px";
  gpop.style.top = (r.bottom + scrollY + 6) + "px";
  b.setAttribute("aria-expanded", "true"); b.setAttribute("aria-describedby", "gpop"); gpopFor = b;
```

## Target

Replace the one-shot keyframe with an interruptible CSS transition (`opacity` + `transform` only, `150ms var(--ease-out)`), scaling from the trigger's horizontal position (`transform-origin: var(--gpop-ox, 24px) top`, starting at `scale(0.96) translateY(-4px)` — never `scale(0)`), and hiding cleanly when closed:

```css
/* target */
.gpop {
  position: absolute;
  z-index: 60;
  padding: 12px 14px;
  border-radius: var(--r);
  background: var(--panel);
  border: 1px solid var(--rule-2);
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.2);
  font: 14px/21px var(--font-ui);
  color: var(--ink-2);
  transform-origin: var(--gpop-ox, 24px) top;
  opacity: 0;
  transform: translateY(-4px) scale(0.96);
  pointer-events: none;
  visibility: hidden;
  transition:
    opacity 150ms var(--ease-out),
    transform 150ms var(--ease-out),
    visibility 0ms linear 150ms;
}
.gpop[data-open="true"] {
  opacity: 1;
  transform: none;
  pointer-events: auto;
  visibility: visible;
  transition:
    opacity 150ms var(--ease-out),
    transform 150ms var(--ease-out),
    visibility 0ms;
}
@media (prefers-reduced-motion: reduce) {
  .gpop,
  .gpop[data-open="true"] {
    transform: none;
    transition: opacity 150ms ease, visibility 0ms;
  }
}
```

## Repo conventions to follow

- Existing easing token in `template.html:14`: `--ease-out: cubic-bezier(0.23, 1, 0.32, 1);`.
- Duration matches `AUDIT.md` #2 tooltip/small popover budget (`125–200ms`) and #3 scale start (`0.9–0.97`, never `scale(0)`).
- Keep `aria-expanded` and `aria-describedby` wiring intact on `.gp` triggers.

## Steps

1. In `notes/Blog/visuals/random-search-baseline-prototype/template.html:430-432`, replace `.gpop` and `.gpop[hidden]` with the target CSS rules above (including the `prefers-reduced-motion` override). If Plan 001 already listed `.gpop` in its keyframe reduced-motion list, remove `.gpop` from that keyframe list so it is governed solely by its transition rule.
2. In `template.html:1218-1236`:
   - Remove `gpop.hidden = true;` on creation; set `gpop.dataset.open = "false"` and `gpop.setAttribute("aria-hidden", "true")`.
   - In `gpopClose()`, set `gpop.dataset.open = "false"`, `gpop.setAttribute("aria-hidden", "true")`, and clear `aria-expanded` / `gpopFor`.
   - When opening for button `b`:
     - Compute `left = Math.max(12, Math.min(r.left, innerWidth - w - 12))` and `ox = Math.max(12, Math.min(w - 12, (r.left + r.width / 2) - left))`.
     - Set `gpop.style.setProperty("--gpop-ox", ox.toFixed(1) + "px")`, `gpop.style.left = (left + scrollX) + "px"`, `gpop.style.top = (r.bottom + scrollY + 6) + "px"`.
     - Update `gpop.innerHTML`, set `gpop.setAttribute("aria-hidden", "false")`, and toggle `gpop.dataset.open = "true"` (if already open on another term, update position/content immediately with no flicker; if opening from closed, set `data-open="true"` inside `requestAnimationFrame` so the enter transition plays cleanly).
3. Verify `Escape` key closing (`template.html:1237-1240`) calls `gpopClose()`.
4. Rebuild `index.html` with `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py`.

## Boundaries

- Do NOT animate `top`, `left`, or `width` in CSS (position updates remain instant; only `opacity` and `transform` transition).
- Do NOT add external popover libraries (Floating UI, Popper, etc.).
- If lines `430-432` or `1218-1240` have drifted from `0f3e8cf5`, STOP and report.

## Verification

- **Mechanical**:
  - Run `/tmp/vgc-pilot/.venv/bin/python notes/Blog/visuals/random-search-baseline-prototype/build_prototype.py` → exits `0`.
  - Run `uv run .claude/skills/verify-figure-pages/check_page.py load notes/Blog/visuals/random-search-baseline-prototype/index.html --state "v=3" --state "v=4" --out verify-evidence/figure-pages/plan-004/load` → `RESULT pass` (`sideways scroll 0`).
- **Feel check**:
  - Open `index.html?v=4`, click a dotted term near the left edge and one near the right edge: in DevTools Animations panel at 10% playback, confirm `.gpop` unfolds downward from directly under the clicked word (`transform-origin` matches word center), never from center.
  - Click outside or press `Escape`: confirm `.gpop` eases out smoothly over `150ms` rather than snapping out.
  - Rapidly click open/close mid-transition: confirm the transition retargets smoothly without jumping back to `opacity: 0`.
  - Enable `prefers-reduced-motion: reduce`: confirm pure `150ms` opacity fade with zero scale or vertical shift.
- **Done when**: `.gpop` transitions via `opacity` + `transform` anchored to `--gpop-ox`, closes smoothly, stays interruptible on rapid toggling, and passes all 20 load captures with `0` overflow.
