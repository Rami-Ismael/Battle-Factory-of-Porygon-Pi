# Excalidraw rendering and verification audit (2026-12-13)

This audit answers the four verification questions from [Excalidraw rendering and verification audit: fonts, dark-mode contrast, sprite embedding, and Gist theme switching](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/699) for `@excalidraw/excalidraw@0.18.0` as loaded inside `code/src/excalidraw_table.py`. Every claim below was checked against Excalidraw v0.18.0 source code at commit [`817d8c55`](https://github.com/excalidraw/excalidraw/tree/817d8c553c3389650f8b4503984a6d4a5d2f0c11), official GitHub documentation and live GitHub Flavored Markdown (GFM) API output, and live headless-Chrome renders on macOS.

## Summary of findings

1. **Built-in fonts and `Il1` legibility.** `@excalidraw/excalidraw@0.18.0` defines eight `FONT_FAMILY` IDs (`1, 2, 3, 5, 6, 7, 8, 9`; ID `4` is intentionally unused and there is no ID `10`). Seven of the eight bundle cleanly into headless-Chrome `exportToSvg` output as base64 Web Open Font Format 2 (WOFF2) data URIs inside `<style class="style-fonts">`; only `Helvetica` (ID `2`) skips bundling and depends on local operating-system fonts. On actual rendered glyphs across 16, 18, 20, 24, and 32 px, `Excalifont` (ID `5`), `Nunito` (ID `6`), `Cascadia` (ID `3`, deprecated), and `Virgil` (ID `1`, deprecated) pass the `Il1` check cleanly at all five sizes. `Helvetica` (ID `2`) and `Liberation Sans` (ID `9`) fail `Il1` at every size because capital `I` and lowercase `l` are visually identical vertical bars. `Lilita One` (ID `7`) is readable for headings at 24 and 32 px but too cramped for body text at 16 to 20 px. `Comic Shanns` (ID `8`) renders `l` and `1` very similarly at 16 to 20 px (normalized bitmap difference 0.197 to 0.229, compared with 0.515 to 0.616 for `Cascadia`).
2. **Dark-mode color transform and contrast.** Excalidraw dark-mode Scalable Vector Graphics (SVG) export sets `filter="invert(93%) hue-rotate(180deg)"` on the root `<svg>` element while keeping every light-mode hex fill and stroke unchanged in the SVG markup. Across 68 color swatches rendered to light and dark Portable Network Graphics (PNG) files in headless Chrome, the W3C Filter Effects Level 1 standard Red-Green-Blue (sRGB) matrix reproduces every dark-mode pixel with **0 / 255 maximum channel error**. That exact match lets an automated checker evaluate Web Content Accessibility Guidelines (WCAG) 2.1 contrast in both themes directly from `.excalidraw` hex values. Auditing the existing palette in `code/src/excalidraw_table.py` exposed four WCAG 2.1 AA failures in light mode: white text on `#099268` teal (3.95:1), `#e8590c` orange (3.58:1), and `#f08c00` yellow (2.48:1), plus dashed `#adb5bd` borders on white (2.07:1 in light, 2.41:1 in dark). Section 2 gives a verified replacement palette where every text pair reaches at least 4.5:1 and every border reaches at least 3.0:1 in both themes.
3. **Scene layout, sprite embedding, and verification geometry.** `render_scene` in `code/src/excalidraw_table.py` preserves custom element IDs via `convertToExcalidrawElements(skeleton, { regenerateIds: false })`, so arrow bindings (`start: { id }`, `end: { id }`) bind cleanly **only if** the caller also provides explicit `x`, `y`, and `width`/`height` or `points` (omitting `x`/`y` leaves `x` and `y` undefined and produces `null` binding gaps). Bound labels inside rectangles silently grow container height when text wraps, and skipping the `adopt()` font-preload pass causes up to 45 px of wrapping-height error (`Comic Shanns`) and 22 px (`Excalifont`). Embedded PNG sprites fail silently in `code/src/excalidraw_table.py` today because lines 155 and 158 hardcode `files: {}`. Passing a `files` dictionary renders PNG sprites cleanly with alpha transparency, but Excalidraw's dark-mode counter-filter on `<use>` (`invert(100%) hue-rotate(180deg) saturate(1.25)`) shifts bright yellow (`#fcc419` to `#e5a977`, max channel delta 94) and red (`#e03131` to `#c25252`, delta 33). Production `exportToSvg` strips `data-id` attributes from SVG nodes, so automated overlap, clipping, and 8 px spacing checks should use post-conversion `.excalidraw` JSON geometry (which agrees with rendered SVG Document Object Model (DOM) bounding boxes within 0.01 to 0.30 px for axis-aligned elements once rotated corners are computed).
4. **GitHub `<picture>`, secret Gists, and `<details>`.** GitHub wraps `<picture>` elements in `<themed-picture data-catalyst-inline="true">`, honoring `<source media="(prefers-color-scheme: dark)" srcset="...">` and `<source media="(prefers-color-scheme: light)" srcset="...">` alongside the viewer's GitHub theme setting. Commit-pinned secret Gist raw URLs (`https://gist.githubusercontent.com/<user>/<gist_id>/raw/<commit_sha>/<file>.png`) return `HTTP/2 200`, `content-type: image/png`, `cache-control: max-age=300`, and render directly without external Camo proxy rewriting. Binary PNGs cannot be uploaded via the Gists REST API JSON payload; they must be committed and pushed to the Gist's Git repository. Inside `<details>`, a blank line after `</summary>` is mandatory, or GitHub renders the Markdown table as literal pipe text.

---

## 1. Built-in Excalidraw fonts, headless-Chrome bundling, and `Il1` legibility

### Supported `FONT_FAMILY` IDs in `@excalidraw/excalidraw@0.18.0`

Primary sources: [`packages/excalidraw/constants.ts`](https://github.com/excalidraw/excalidraw/blob/817d8c553c3389650f8b4503984a6d4a5d2f0c11/packages/excalidraw/constants.ts) (`FONT_FAMILY`, `FONT_FAMILY_FALLBACKS`, `DEFAULT_FONT_FAMILY`) and [`packages/excalidraw/fonts/FontMetadata.ts`](https://github.com/excalidraw/excalidraw/blob/817d8c553c3389650f8b4503984a6d4a5d2f0c11/packages/excalidraw/fonts/FontMetadata.ts) (`FONT_METADATA`).

The table below lists every `fontFamily` ID defined in `@excalidraw/excalidraw@0.18.0`, its upstream metadata flags, and its live bundling behavior when `exportToSvg` runs inside headless Chrome from `https://esm.sh/@excalidraw/excalidraw@0.18.0`.

| ID | Name | Upstream status (`FontMetadata.ts`) | Default line height | SVG `font-family` emitted | Bundled in `<style class="style-fonts">` | Style CSS size (bytes) | `document.fonts` loaded |
|---:|---|---|---:|---|---|---:|---|
| `1` | Virgil | `deprecated: true` | `1.25` | `Virgil, Segoe UI Emoji` | Yes, subsetted `data:font/woff2;base64` | 6,025 | `Virgil` |
| `2` | Helvetica | `deprecated: true`, `local: true` | `1.15` | `Helvetica, Segoe UI Emoji` | No (0 `@font-face` rules; local OS font) | 7 | None |
| `3` | Cascadia | `deprecated: true` | `1.20` | `Cascadia, Segoe UI Emoji` | Yes, subsetted `data:font/woff2;base64` | 8,343 | `Cascadia` |
| `4` | (unused) | Intentionally left unused in `constants.ts` | `1.25` | `Segoe UI Emoji` | No (falls back to browser default) | 7 | None |
| `5` | Excalifont | Active (`DEFAULT_FONT_FAMILY`) | `1.25` | `Excalifont, Xiaolai, Segoe UI Emoji` | Yes, subsetted `data:font/woff2;base64` | 6,561 | `Excalifont` |
| `6` | Nunito | Active (normal UI / body) | `1.35` | `Nunito, Segoe UI Emoji` | Yes, subsetted `data:font/woff2;base64` | 4,585 | `Nunito` |
| `7` | Lilita One | Active (heading / display) | `1.15` | `Lilita One, Segoe UI Emoji` | Yes, subsetted `data:font/woff2;base64` | 2,787 | `Lilita One` |
| `8` | Comic Shanns | Active (code / monospace) | `1.25` | `Comic Shanns, Segoe UI Emoji` | Yes, subsetted `data:font/woff2;base64` | 6,033 | `Comic Shanns` |
| `9` | Liberation Sans | `serverSide: true` | `1.15` | `Liberation Sans, Segoe UI Emoji` | Yes, subsetted `data:font/woff2;base64` | 9,592 | `Liberation Sans` |

Excalidraw v0.18.0 also registers two internal fallback IDs (`FONT_FAMILY_FALLBACKS`): `100` (`Xiaolai`, CJK hand-drawn fallback) and `1000` (`Segoe UI Emoji`, local fallback). Unlike later main-branch commits, v0.18.0 does **not** expose `Assistant: 10`.

Two bundling findings matter for `code/src/excalidraw_table.py`:

- **Subsetted base64 WOFF2 embedding.** For all seven bundled fonts (`1, 3, 5, 6, 7, 8, 9`), `exportToSvg` fetches the WOFF2 asset once over the network, subsets it to the characters present in the scene, and inlines it as `url(data:font/woff2;base64,...)` inside `<style class="style-fonts">`. Adopting that `<style>` element into `document.head` (as `code/src/excalidraw_table.py` lines 107 to 112 already does) loads the real typeface into Chrome's layout and Canvas 2D measurement engine.
- **`Helvetica` (ID `2`) never bundles.** Because `FontMetadata.ts` marks it `local: true` with `LOCAL_FONT_PROTOCOL = "local:"`, `exportToSvg` emits zero `@font-face` rules. Text renders with whatever local system font matches `Helvetica` (macOS Helvetica locally, or fallback Arial/DejaVu on Linux containers), causing cross-machine width drift.

### Live `Il1` legibility audit at 16, 18, 20, 24, and 32 px

Each of the eight `FONT_FAMILY` IDs was rendered in headless Chrome at `scale = 2` with the test string `Il1 O0 1lI` across 16, 18, 20, 24, and 32 px, inspected visually on the rendered specimen PNG, and measured per-glyph on Canvas 2D after font adoption. The table below reports the measured advance widths at 16 and 32 px, the normalized 32x32 bitmap L1-over-union difference for each ambiguous pair (`I` vs `l`, `I` vs `1`, `l` vs `1`) across 16 to 32 px, and the visual verdict.

| ID | Font | Advance `I / l / 1` at 16 px (px) | `diff(I, l)` range 16 to 32 px | `diff(I, 1)` range 16 to 32 px | `diff(l, 1)` range 16 to 32 px | Visual verdict across 16, 18, 20, 24, 32 px |
|---:|---|---|---:|---:|---:|---|
| `1` | Virgil | `8.72 / 4.21 / 4.34` | `0.731 to 0.821` | `0.664 to 0.809` | `0.523 to 0.767` | **Pass** (serifed `I`, straight `l`, hooked `1`; deprecated) |
| `2` | Helvetica | `4.45 / 3.55 / 8.90` | `0.069 to 0.634` | `0.673 to 0.866` | `0.711 to 0.903` | **Fail at all sizes** (`I` and `l` are identical vertical bars; unbundled) |
| `3` | Cascadia | `9.38 / 9.38 / 9.38` | `0.480 to 0.601` | `0.252 to 0.340` | `0.515 to 0.616` | **Pass at all sizes** (serifed `I`, right-curled `l`, flagged `1`, dotted `0`; deprecated) |
| `5` | Excalifont | `8.72 / 3.60 / 6.83` | `0.689 to 0.817` | `0.751 to 0.825` | `0.845 to 0.907` | **Pass at all sizes** (strongest separation across all three glyphs) |
| `6` | Nunito | `4.19 / 4.82 / 9.60` | `0.730 to 0.816` | `0.381 to 0.543` | `0.688 to 0.792` | **Pass at all sizes** (straight `I`, clear bottom-right tail on `l`, angled flag on `1`) |
| `7` | Lilita One | `6.86 / 4.35 / 6.50` | `0.342 to 0.430` | `0.340 to 0.380` | `0.408 to 0.525` | **Headings only (>= 24 px)** (thick slab strokes crowd counters at 16 to 20 px; `O` and `0` nearly touch) |
| `8` | Comic Shanns | `8.80 / 8.80 / 8.80` | `0.300 to 0.423` | `0.314 to 0.490` | `0.197 to 0.229` | **Caution at 16 to 20 px** (`l` and `1` share a top-left serif and flat base bar; use `Cascadia` if tabular monospace `l`/`1` clarity matters) |
| `9` | Liberation Sans | `4.45 / 3.55 / 8.90` | `0.264 to 0.491` | `0.390 to 0.607` | `0.428 to 0.617` | **Fail at all sizes** (Arial/Helvetica metrics; `I` and `l` are visually indistinguishable bars) |

**Practical recommendation for prototypes and checker rules.** Allow `Nunito` (ID `6`) and `Excalifont` (ID `5`) for body, table cells, and annotations at 16 px and up. Restrict `Lilita One` (ID `7`) to display titles at 24 px and up. For monospace metrics or code identifiers, prefer `Cascadia` (ID `3`, still bundled in v0.18.0 despite its deprecated flag) when `l`/`1` distinction at 16 to 20 px matters, or `Comic Shanns` (ID `8`) at 20 px and up. Reject `Helvetica` (ID `2`), unused ID `4`, and `Liberation Sans` (ID `9`) in the automated checker.

---

## 2. Dark-mode color transform and verified WCAG 2.1 palette

### Exact dark-mode mechanism in `@excalidraw/excalidraw@0.18.0`

Primary sources: [`packages/excalidraw/constants.ts`](https://github.com/excalidraw/excalidraw/blob/817d8c553c3389650f8b4503984a6d4a5d2f0c11/packages/excalidraw/constants.ts) (`THEME_FILTER`), [`packages/excalidraw/scene/export.ts` lines 332 to 334](https://github.com/excalidraw/excalidraw/blob/817d8c553c3389650f8b4503984a6d4a5d2f0c11/packages/excalidraw/scene/export.ts#L332-L334), and [W3C Filter Effects Module Level 1, Section 8 (`invert` and `hue-rotate`)](https://www.w3.org/TR/filter-effects-1/#FilterProperty).

When `exportToSvg` runs with `appState.exportWithDarkMode = true`:

1. Every vector shape and text node inside the SVG keeps its **original light-mode hex attributes** (for example, `<rect x="0" y="0" width="636" height="712" fill="#ffffff"></rect>` and `stroke="#1e1e1e"`).
2. Excalidraw sets a single CSS filter attribute on the root `<svg>` element:
   ```xml
   <svg ... filter="invert(93%) hue-rotate(180deg)">
   ```
3. Chrome evaluates that filter chain directly on sRGB channels normalized to `[0, 1]`:
   - Step 1 (`invert(0.93)`): `c' = 0.93 - 0.86 * c`. Pure white (`#ffffff`, `c = 1.0`) maps to `0.07 -> 18 -> #121212`, and pure black (`#000000`, `c = 0.0`) maps to `0.93 -> 237 -> #ededed`.
   - Step 2 (`hue-rotate(180deg)`): linear sRGB `feColorMatrix` with `cos(180deg) = -1, sin(180deg) = 0`, clamped to `[0, 1]`:
     ```text
     R_dark = clamp(-0.574 * R' + 1.430 * G' + 0.144 * B', 0, 1)
     G_dark = clamp( 0.426 * R' + 0.430 * G' + 0.144 * B', 0, 1)
     B_dark = clamp( 0.426 * R' + 1.430 * G' - 0.856 * B', 0, 1)
     ```
4. **Live headless-Chrome verification.** Rendering a 68-swatch grid (`roughness: 0`, `strokeWidth: 0`) to `swatches-light.png` and `swatches-dark.png` via `code/src/excalidraw_table.py`'s DevTools screenshot pipeline (`Emulation.setDeviceMetricsOverride`, `Page.captureScreenshot`) and sampling every swatch center pixel gave **0 / 255 maximum channel error** between the analytical formula above and the rendered dark PNG across all 68 swatches and the `#ffffff -> #121212` canvas background.

Two consequences follow directly from this math:

- **Luminance compresses asymmetrically in dark mode.** Because `invert(93%)` caps peak white at `#ededed` (`L = 0.847`) and dark ink `#1e1e1e` at `#d3d3d3` (`L = 0.651`), dark-ink-on-light-fill contrast drops in dark mode (for example, `#1e1e1e` on `#ffffff` drops from 16.67:1 in light to 12.51:1 in dark; `#1e1e1e` on `#d0bfff` drops from 9.99:1 to 6.52:1). Conversely, mid-dark accent inks on light tints typically gain contrast in dark mode (`#1864ab` on `#e7f5ff` rises from 5.48:1 in light to 6.85:1 in dark).
- **Saturated yellows and oranges clip under `hue-rotate(180deg)`.** Because `hue-rotate` operates in linear sRGB rather than perceptual HSL, saturated warm colors clamp at `0` or `1` (for example, `#f08c00` transforms to muddy `#b76100`, leaving `#ffffff` on `#f08c00` at 2.48:1 in light and 4.21:1 in dark, failing 4.5:1 in both themes).

### Audit of the existing palette in `code/src/excalidraw_table.py`

Measured directly from rendered light and dark PNG pixels using the [W3C WCAG 2.1 contrast ratio](https://www.w3.org/TR/WCAG21/#dfn-contrast-ratio) formula (`(L1 + 0.05) / (L2 + 0.05)`, where AA normal text requires `>= 4.5:1` per [WCAG 1.4.3](https://www.w3.org/TR/WCAG21/#contrast-minimum) and non-text UI components/borders require `>= 3.0:1` per [WCAG 1.4.11](https://www.w3.org/TR/WCAG21/#non-text-contrast)). The table below audits the pairs currently used in `code/src/excalidraw_table.py` and `build_every-measure-stat-cards.py`.

| Existing pair | Light hex (fg / bg) | Light ratio | Dark hex (fg / bg) | Dark ratio | WCAG 2.1 status |
|---|---|---:|---|---:|---|
| Primary ink on paper | `#1e1e1e` / `#ffffff` | 16.67:1 | `#d3d3d3` / `#121212` | 12.51:1 | Pass AA (>= 4.5) |
| Muted ink on paper | `#495057` / `#ffffff` | 8.18:1 | `#a4aab0` / `#121212` | 7.99:1 | Pass AA (>= 4.5) |
| Paper on header fill | `#ffffff` / `#343a40` | 11.51:1 | `#121212` / `#b8bdc2` | 9.90:1 | Pass AA (>= 4.5) |
| Paper on `BLUE` strong | `#ffffff` / `#1971c2` | 5.02:1 | `#121212` / `#56a2e8` | 6.89:1 | Pass AA (>= 4.5) |
| Paper on `VIOLET` strong | `#ffffff` / `#6741d9` | 6.30:1 | `#121212` / `#b595ff` | 7.77:1 | Pass AA (>= 4.5) |
| Paper on `TEAL` strong | `#ffffff` / `#099268` | **3.95:1** | `#121212` / `#31a783` | 6.23:1 | **Fail AA in light** |
| `TEAL` strong on `TEAL` tint | `#099268` / `#e6fcf5` | **3.68:1** | `#31a783` / `#0a1d17` | 5.82:1 | **Fail AA in light** |
| Paper on `ORANGE` strong | `#ffffff` / `#e8590c` | **3.58:1** | `#121212` / `#f17634` | 6.58:1 | **Fail AA in light** |
| `ORANGE` strong on `ORANGE` tint | `#e8590c` / `#fff4e6` | **3.30:1** | `#f17634` / `#22190d` | 6.09:1 | **Fail AA in light** |
| Paper on `YELLOW` strong | `#ffffff` / `#f08c00` | **2.48:1** | `#121212` / `#b76100` | **4.21:1** | **Fail AA in both** |
| `YELLOW` strong on `YELLOW` tint | `#f08c00` / `#fff9db` | **2.34:1** | `#b76100` / `#1e1900` | **3.96:1** | **Fail AA in both** |
| Dashed card border (`#adb5bd`) on paper | `#adb5bd` / `#ffffff` | **2.07:1** | `#4d535a` / `#121212` | **2.41:1** | **Fail UI 3.0 in both** |

### Verified semantic palette (>= 4.5:1 text and >= 3.0:1 borders in both light and dark PNGs)

Every token below was measured on rendered light and dark PNGs in headless Chrome. Each chromatic family provides a light tint surface (safe under `#1e1e1e` primary ink and its matching accent ink), a medium badge/header tint (safe under `#1e1e1e` and its deep ink), and an accent ink/banner fill (safe both as colored text on light surfaces and as a banner fill under `#ffffff` paper text).

| Role / family | Light-mode hex | Dark-mode rendered hex | Key measured pairs (Light ratio / Dark ratio) |
|---|---|---|---|
| Canvas paper | `#ffffff` | `#121212` | Baseline background |
| Subtle surface | `#f1f3f5` | `#1b1d1e` | Primary ink `#1e1e1e`: 14.99:1 / 11.30:1; muted `#495057`: 7.35:1 / 7.22:1 |
| Neutral badge fill | `#dee2e6` | `#282c2f` | Primary ink `#1e1e1e`: 12.80:1 / 9.41:1 |
| Dark header fill | `#343a40` | `#b8bdc2` | Paper `#ffffff` text on header: 11.51:1 / 9.90:1 |
| Primary text ink | `#1e1e1e` | `#d3d3d3` | On paper: 16.67:1 / 12.51:1; on every tint below: >= 12.63:1 / >= 9.10:1 |
| Secondary / muted ink | `#495057` | `#a4aab0` | On paper: 8.18:1 / 7.99:1; on `#f1f3f5`: 7.35:1 / 7.22:1; on all light tints: >= 7.22:1 |
| Tertiary / caption ink | `#595959` | `#a1a1a1` | On paper: 7.00:1 / 7.25:1; on `#f1f3f5`: 6.30:1 / 6.55:1 |
| Neutral UI border (3:1+) | `#6c757d` | `#838b92` | On paper: 4.69:1 / 5.42:1; on `#f1f3f5`: 4.22:1 / 4.89:1 (passes 3.0:1 UI in both) |
| **Blue** (primary / control) | tint `#e7f5ff`, mid `#d0ebff`, accent `#1864ab`, deep `#124c82` | `#121e27`, `#132a3c`, `#69aae7`, `#88bae9` | Accent on tint: 5.48:1 / 6.85:1; white on accent: 6.09:1 / 7.59:1; deep on mid: 7.14:1 / 7.20:1 |
| **Teal** (secondary / series B) | tint `#e6fcf5`, mid `#c3fae8`, accent `#066649` (or `#087f5b`) | `#0a1d17`, `#002d1d`, `#6abca3` (`#4ab091`) | `#066649` on tint: 6.53:1 / 7.77:1; white on `#066649`: 6.99:1 / 8.33:1; `#066649` on mid: 6.04:1 / 6.70:1 (`#087f5b` on tint: 4.67:1 / 6.59:1) |
| **Green** (pass / legal) | tint `#ebfbee`, mid `#d3f9d8`, accent `#1f6b2e` | `#0f1d12`, `#08290d`, `#73b580` | Accent on tint: 6.11:1 / 7.18:1; white on accent: 6.56:1 / 7.72:1; accent on mid: 5.72:1 / 6.49:1 |
| **Orange** (highlight / series C) | tint `#fff4e6`, mid `#ffe8cc`, accent `#c44508`, deep `#9c3406` | `#22190d`, `#342109`, `#f88b56`, `#f9a078` | `#c44508` on tint: 4.60:1 / 7.27:1; `#9c3406` on mid: 6.08:1 / 7.55:1; white on `#9c3406`: 7.22:1 / 9.21:1 |
| **Amber** (warning / note) | tint `#fff9db`, mid `#ffec99`, accent `#8a4b00`, deep `#733d00` | `#1e1900`, `#362600`, `#d59f5e`, `#dbac78` | `#8a4b00` on tint: 6.42:1 / 7.49:1; `#733d00` on mid: 7.39:1 / 7.10:1; white on `#8a4b00`: 6.80:1 / 7.98:1 |
| **Red** (error / illegal) | tint `#fff5f5`, mid `#ffe3e3`, accent `#c92a2a`, deep `#a61e1e` | `#1f1717`, `#382020`, `#ff8f8f`, `#ffa2a2` | `#c92a2a` on tint: 5.10:1 / 8.03:1; `#a61e1e` on mid: 6.14:1 / 7.84:1; white on `#c92a2a`: 5.46:1 / 8.54:1 |
| **Violet** (series D / annotation) | tint `#f3f0ff`, mid `#e5dbff`, accent `#5f3dc4`, deep `#4c2ea6` | `#1e1c29`, `#312948`, `#b99cff`, `#c6acff` | `#5f3dc4` on tint: 6.34:1 / 7.39:1; `#4c2ea6` on mid: 7.07:1 / 6.97:1; white on `#5f3dc4`: 7.12:1 / 8.26:1 |

---

## 3. `render_scene` capabilities: arrows, multi-line text, PNG sprites, and verification geometry

Primary sources: `code/src/excalidraw_table.py` (lines 95 to 164 and 239 to 243), [`packages/excalidraw/data/transform.ts`](https://github.com/excalidraw/excalidraw/blob/817d8c553c3389650f8b4503984a6d4a5d2f0c11/packages/excalidraw/data/transform.ts) (`convertToExcalidrawElements`, `bindLinearElementToElement`), [`packages/excalidraw/renderer/staticSvgScene.ts`](https://github.com/excalidraw/excalidraw/blob/817d8c553c3389650f8b4503984a6d4a5d2f0c11/packages/excalidraw/renderer/staticSvgScene.ts) (lines 122 to 127 and 408 to 492), and [`packages/excalidraw/renderer/renderElement.ts` lines 68 to 73](https://github.com/excalidraw/excalidraw/blob/817d8c553c3389650f8b4503984a6d4a5d2f0c11/packages/excalidraw/renderer/renderElement.ts#L68-L73).

### Custom arrow bindings

`render_scene` invokes `convertToExcalidrawElements(skeleton, { regenerateIds: false })` inside headless Chrome. Live testing against three arrow skeletons connecting `box-a` (`x: 40, y: 40, w: 160, h: 80`), `box-b` (`x: 340, y: 40, w: 160, h: 80`), and `box-c` (`x: 340, y: 200, w: 160, h: 80`) established three exact behaviors:

1. **Omitting `x`/`y` breaks arrow placement.** Passing `{ type: "arrow", id: "arr-min", start: { id: "box-a" }, end: { id: "box-b" } }` does **not** auto-route from `box-a` to `box-b`. `convertToExcalidrawElements` leaves `x` and `y` undefined, defaults `width` to `100` (`DEFAULT_LINEAR_ELEMENT_PROPS.width`), sets `points` to `[[0.5, 0], [99.5, 0]]`, and writes `gap: null` (`NaN`) into `startBinding` and `endBinding`.
2. **Explicit coordinates plus `start`/`end` IDs bind cleanly.** Passing `x: 200, y: 80, width: 140, height: 0, start: { id: "box-a" }, end: { id: "box-b" }` populates `startBinding: { elementId: "box-a", focus: 0, gap: 1 }`, `endBinding: { elementId: "box-b", focus: 0, gap: 1 }`, registers `arr-explicit` in both shapes' `boundElements`, shifts the endpoints inward by `0.5 px` (`[[0.5, 0], [139.5, 0]]` per `transform.ts` lines 418 to 450), and centers a bound `label` on the arrow segment.
3. **Elbowed multi-point arrows work with explicit orthogonal waypoints.** Passing `x: 200, y: 100, points: [[0,0],[70,0],[70,140],[140,140]], elbowed: true, start: { id: "box-a" }, end: { id: "box-c" }` produces valid `fixedPoint` bindings (`[1, 0.75]` on `box-a`, `[0, 0.5001]` on `box-c`, `gap: 0`) and preserves editable connections when opened in Excalidraw.

### Multi-line text measurement and container growth

Live testing of `convertToExcalidrawElements` revealed four rules that affect layout builders and automated clipping checks:

1. **Bound rectangles always grow vertically to fit wrapped text.** Even when a skeleton specifies `width: 200, height: 40`, binding a 6-line `Nunito` 18 px label grows `rect.height` to `156 px` (`6 * 18 * 1.35 = 145.8 px` text height plus `2 * BOUND_TEXT_PADDING (5 px) = 155.8 -> 156 px`), identical to omitting `height`. If a layout script places a second card below at a hardcoded `y`, that silent height growth causes box-on-box overlap.
2. **Unbreakable long words wrap mid-word inside bound containers.** A 20-character word inside an `80 px` rectangle wraps into three lines (`Superca\nlifragilis\ntic`) and grows height to `83 px`, preventing horizontal box overflow. Arrow bound labels do **not** have a box boundary and can overflow adjacent shapes (in our geometry test, a `24.04 px` `"8px"` label bound to an `8 px` arrow overlapped both neighboring rectangles).
3. **Standalone `text` elements honor explicit `\n` newlines.** A standalone text element with three lines at `Nunito` 20 px (`lineHeight = 1.35`) measures `width = 231.24 px, height = 81.00 px` (`3 * 20 * 1.35`) with `autoResize: true`.
4. **Font adoption before conversion is mandatory.** Measuring the same 220 px wrapped paragraph before versus after `adopt()` produced large layout errors when skipped:
   - `Excalifont` (ID `5`): 5 lines (`123 px` height) before adoption vs 6 lines (`145 px` height) after adoption (**22 px height error**).
   - `Comic Shanns` (ID `8`): 5 lines (`123 px` height) before adoption vs 7 lines (`168 px` height) after adoption (**45 px height error**).
   - `Lilita One` (ID `7`) and `Liberation Sans` (ID `9`): text width off by **17 to 18 px**.
   `code/src/excalidraw_table.py` already calls `adopt()` before the final `convertToExcalidrawElements` in both table mode and `render_scene` mode.

### Embedded PNG images and sprites (`files` dict)

1. **Current limitation in `code/src/excalidraw_table.py`.** `render_scene(skeleton, folder, name, scale=2, background=True)` accepts no `files` parameter, and lines 155 and 158 hardcode `files: {}` in both `exportToSvg` and the output `.excalidraw` JSON. Passing a valid `image` skeleton element while `files` is empty silently drops the sprite (`0` `<image>` and `0` `<use>` tags in the exported SVG).
2. **Required schema for `@excalidraw/excalidraw@0.18.0`.** Passing `files` into both `exportToSvg` and the serialized scene with the structure below renders PNG sprites cleanly with alpha transparency intact:
   ```json
   {
     "elements": [
       { "type": "image", "id": "spr-img", "x": 36, "y": 48, "width": 64, "height": 64, "fileId": "file-sprite-1", "status": "saved", "scale": [1, 1] }
     ],
     "files": {
       "file-sprite-1": {
         "id": "file-sprite-1",
         "mimeType": "image/png",
         "dataURL": "data:image/png;base64,...",
         "created": 1700000000000
       }
     }
   }
   ```
3. **Dark-mode color shift on raster PNG sprites.** In `exportWithDarkMode: true`, `staticSvgScene.ts` lines 459 to 464 put `filter="invert(100%) hue-rotate(180deg) saturate(1.25)"` (`IMAGE_INVERT_FILTER`, defined in `renderElement.ts` lines 72 to 73 with an upstream comment acknowledging desaturation) on the `<use>` element to counter the root `<svg>`'s `invert(93%) hue-rotate(180deg)`. Measuring actual rendered pixels of a 64x64 RGBA reference sprite in light vs dark PNGs gave the exact distortions below:

| Sprite patch | Light PNG hex | Dark PNG hex | Max RGB channel delta | Visual impact |
|---|---|---|---:|---|
| Transparent corner over `#e7f5ff` card | `#e7f5ff` | `#121e27` | (card fill) | Clean alpha transparency; no white halo box |
| Yellow `#fcc419` | `#fcc419` | `#e5a977` | **94** | Bright yellow turns muted tan/peach |
| Red `#e03131` | `#e03131` | `#c25252` | **33** | Vibrant red shifts to washed-out brick |
| White `#ffffff` | `#ffffff` | `#ededed` | 18 | Slight grey compression |
| Black `#000000` | `#000000` | `#121212` | 18 | Matches dark canvas black |
| Orange `#e8590c` | `#e8590c` | `#e26513` | 12 | Minor shift |
| Blue `#1971c2` | `#1971c2` | `#1978c0` | 7 | Nearly unchanged |
| Green `#2f9e44` | `#2f9e44` | `#29a03f` | 6 | Nearly unchanged |

Because yellow and red Pokemon sprites shift noticeably under Excalidraw's built-in dark counter-filter, [Build the automated Excalidraw typography, design-check, unslop, and Gist publishing CLI](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/702) can either accept that shift (preserving 100% vanilla Excalidraw dark export) or, if sprite fidelity matters in dark mode, wrap non-image SVG children in `<g filter="invert(93%) hue-rotate(180deg)">` and drop the filter from `<svg>` and `<use>` during PNG export while keeping the `.excalidraw` file untouched.

### Element geometry vs SVG DOM bounding boxes for automated verification

Live inspection of a test scene containing an 8 px gap between rectangles, a rotated rectangle (`angle = -0.08 rad`), multi-line bound text, overlapping standalone text, and an arrow label established how the checker CLI should verify layout geometry:

1. **Production SVG nodes have no element IDs.** `staticSvgScene.ts` lines 122 to 127 only emit `data-id` when `isTestEnv()` is true. In headless Chrome with `esm.sh`, `svg.querySelectorAll("[data-id]").length` is **0**. Every shape, text block, and arrow renders as an anonymous `<g>` child of `<svg>`.
2. **Post-conversion `.excalidraw` JSON geometry matches SVG DOM boxes within 0.30 px for axis-aligned elements.** Comparing `.excalidraw` JSON fields against `getBoundingClientRect()` on the rendered SVG `<g>` and `<text>` nodes (accounting for the global `viewBox` origin offset caused by `exportPadding` and rotated extremes):
   - Axis-aligned rectangles (`g-r1`, `g-r2`): JSON `160.00 x 80.00` vs SVG DOM `159.99 x 79.99` (**0.01 px delta**), preserving the exact `8.00 px` gap (`182.94 - (14.95 + 159.99) = 8.00 px`).
   - Axis-aligned standalone and bound text: JSON `172.50 x 27.00` vs DOM `172.42 x 27.00` (`g-t1`, **0.08 px delta**); multi-line bound text JSON `94.16 x 48.60` vs DOM `<g>` `94.11 x 48.30` (**0.30 px delta**).
   - Multi-line text in the SVG DOM splits into **one `<text>` element per wrapped line** inside a parent `<g>`, so per-line `getBoundingClientRect()` checks line widths while parent `<g>` gives the full text block box.
   - Rotated elements (`g-r3`, `angle = -0.08`): JSON `x, y, width, height` store the **unrotated** box (`160 x 80`), whereas the rendered axis-aligned bounding box (AABB) is `165.87 x 92.52` (and its bound text AABB is `100.88 x 31.86` vs unrotated `99.32 x 24.30`). Rotating the four corners around `(x + width/2, y + height/2)` by `angle` recovers the exact AABB directly from JSON.
3. **Recommended automated verification architecture for the checker CLI.**
   - Use **`.excalidraw` JSON** as the primary geometry source for: element identity (`id`), parent-child membership (`containerId`, `boundElements`), text-vs-text overlap (computed from rotated corner polygons or AABBs), container clipping (verifying every bound text box sits inside its container minus `BOUND_TEXT_PADDING = 5 px`, and every non-bound text sitting inside a card clears the card's border), 8 px spacing rhythm (checking horizontal and vertical edge-to-edge gaps between sibling cards/elements modulo 8 px), line-length character counts per wrapped `\n` line, font allow-list and size scale checks, and exact WCAG 2.1 contrast in light and dark mode via the verified sRGB filter matrix.
   - Optionally expose a **SVG DOM cross-check** inside headless Chrome (`getBoundingClientRect()` on every `<text>` element) as a sanity check against RoughJS stroke overshoot or unexpected font fallback.

---

## 4. GitHub `<picture>` theme switching, secret Gist URLs, and `<details>` fallbacks

Primary sources:
- GitHub Docs, [Quickstart for writing on GitHub: Adding an image to suit your visitors](https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/quickstart-for-writing-on-github#adding-an-image-to-suit-your-visitors) (source reusable: [`github/docs` `data/reusables/getting-started/picture-element-example.md`](https://github.com/github/docs/blob/main/data/reusables/getting-started/picture-element-example.md)).
- GitHub Changelog (2022-05-19), [Specify theme context for images in Markdown (Beta)](https://github.blog/changelog/2022-05-19-specify-theme-context-for-images-in-markdown-beta/).
- GitHub Docs, [Organizing information with collapsed sections](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/organizing-information-with-collapsed-sections) (source: [`github/docs` `organizing-information-with-collapsed-sections.md`](https://github.com/github/docs/blob/main/content/get-started/writing-on-github/working-with-advanced-formatting/organizing-information-with-collapsed-sections.md)).
- GitHub Docs, [Creating gists](https://docs.github.com/en/get-started/writing-on-github/editing-and-sharing-content-with-gists/creating-gists), [REST API endpoints for gists](https://docs.github.com/en/rest/gists/gists), and [About anonymized URLs](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/about-anonymized-urls).

### Supported `<picture>` syntax and live GitHub GFM output

GitHub's documented syntax uses `<picture>` with `prefers-color-scheme` media queries (the older `#gh-dark-mode-only` / `#gh-light-mode-only` URL fragments are deprecated):

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://gist.githubusercontent.com/<user>/<gist_id>/raw/<commit_sha>/<name>-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://gist.githubusercontent.com/<user>/<gist_id>/raw/<commit_sha>/<name>-light.png">
  <img alt="<concise description of the visual>" src="https://gist.githubusercontent.com/<user>/<gist_id>/raw/<commit_sha>/<name>-light.png" width="840">
</picture>
```

Running this exact block through GitHub's live GFM renderer (`gh api /markdown -f mode=gfm -f context=Rami-Ismael/Battle-Factory-of-Porygon-Pi`) confirmed that GitHub preserves `<picture>`, both `<source>` tags, `width`, and `alt`, and wraps the block in its custom theme element:

```html
<themed-picture data-catalyst-inline="true"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="...">
  <source media="(prefers-color-scheme: light)" srcset="...">
  <img alt="..." src="..." width="800">
</picture></themed-picture>
```

`themed-picture` syncs the active `<source>` with the viewer's GitHub color-mode setting (even when a user picks a fixed GitHub dark or light theme instead of OS sync). Keeping an explicit opaque background on both PNGs (`#ffffff` light, `#121212` dark, already done by `code/src/excalidraw_table.py`) still protects readability in third-party Markdown viewers, email notifications, and mobile clients that only render the `<img>` fallback.

### Secret Gist hosting and commit-pinned raw URLs

1. **Visibility.** Per GitHub Docs ("Creating gists"), secret gists are excluded from Discover and public search, but they are **not** authenticated or private: anyone holding a direct raw URL can fetch the PNG, which is why GitHub issue pages render them cleanly for every viewer without login errors.
2. **Binary PNG upload path.** The GitHub Gists REST API (`POST /gists`, `PATCH /gists/{gist_id}`) accepts UTF-8 JSON file strings only and cannot upload raw binary PNG bytes. Because every Gist is a standard Git repository (`https://gist.github.com/<gist_id>.git`), the Gist publishing CLI must create or clone the secret Gist locally, copy the light and dark PNGs into the working tree, commit, push, and read the resulting 40-character commit SHA (`git rev-parse HEAD`).
3. **Commit-pinned raw URL behavior (live receipt).** Probing an existing commit-pinned PNG in this repository's secret Gist (`https://gist.githubusercontent.com/Rami-Ismael/bb4f002c73843ae03e776a87e3a2e66f/raw/941de5ba3b8c35df303b3a49b9a2d1fe21dce7ae/3_plan.png`) returned:
   - `HTTP/2 200`
   - `content-type: image/png`
   - `cache-control: max-age=300`
   - `access-control-allow-origin: *` and `cross-origin-resource-policy: cross-origin`
   - Inspecting live `body_html` on [a previous masking-schedule issue comment with secret-Gist PNGs](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/292) confirmed GitHub renders `gist.githubusercontent.com` URLs directly without routing them through `camo.githubusercontent.com`.
   - Pinning `<commit_sha>` in `/raw/<commit_sha>/<file>.png` guarantees two properties over unpinned `/raw/<file>.png`: immediate cache-busting whenever a drawing is revised (bypassing the 300-second edge cache) and permanent immutability on historical issue comments.

### Collapsed `<details>` text fallback rules

Testing `<details>` blocks live against `gh api /markdown -f mode=gfm` confirmed one strict CommonMark / GFM formatting requirement:

- **A blank line after `</summary>` is mandatory.** With a blank line after `</summary>` (and before `</details>`), GitHub parses the enclosed Markdown table into `<markdown-accessiblity-table><table role="table">...</table></markdown-accessiblity-table>`.
- **Without a blank line after `</summary>`**, GitHub stays in raw HTML block mode and renders the Markdown table as literal unformatted pipe characters (`| Metric | Value |`).

Canonical snippet for the Gist publishing CLI to emit below every `<picture>` block:

```markdown
<details>
<summary>The same table as text</summary>

| Metric | Value |
| --- | ---: |
| Contrast | 7.2:1 |

</details>
```
