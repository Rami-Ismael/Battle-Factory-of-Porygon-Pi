# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright"]
# ///
"""Render the issue #524 previews: the storyboard in both themes and an animated GIF of the main panel.

    uv run artifacts/olmo-probe-1a-524/render_preview.py

Run build.py first. Writes, in images/:
- probe-1a-storyboard-dark.png and probe-1a-storyboard-light.png: storyboard.html's 920 px #board at twice the pixel density;
- probe-1a-animation-dark.gif: the main panel (#stage of ai_generated_rough_draft_with_ai.html) at the full-range step-0 frame, then the post-warmup
  view at each of the seven token stops, stitched by ffmpeg with a generated palette and looped.

Uses the installed Google Chrome, headless, with reduced motion on so each frame is the settled chart. Prints each image's
size, the smallest text size, broken images and page errors, and exits 1 if any capture has an error or broken image.
"""
import functools
import http.server
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
IMAGES = HERE / "images"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
GIF_WIDTH = 920
FRAME_HEIGHT = 1100  # CSS px viewport height, taller than #stage in every state
HOLD = [1.6, 1.7, 1.7, 1.7, 1.9, 1.7, 2.6, 3.6]  # seconds per frame: full-range step 0, then stops 0-6
SMALLEST_TEXT = """(sel) => { let m = 99; const w = document.createTreeWalker(document.querySelector(sel), NodeFilter.SHOW_TEXT); let n;
  while ((n = w.nextNode())) { if (!n.textContent.trim()) continue; const s = getComputedStyle(n.parentElement);
    if (s.display === 'none' || s.visibility === 'hidden') continue; m = Math.min(m, parseFloat(s.fontSize)); } return m; }"""
SETTLED = """() => new Promise(r => (document.fonts ? document.fonts.ready : Promise.resolve()).then(() => setTimeout(r, 700)))"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def open_page(browser, url, theme, width, height, scale, errors):
    page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=scale, color_scheme=theme,
                            reduced_motion="reduce")
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(url, wait_until="networkidle")
    page.evaluate(SETTLED)
    return page


def main():
    IMAGES.mkdir(exist_ok=True)
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(HERE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    failed = False
    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        browser = p.chromium.launch(channel="chrome")
        for theme in ("dark", "light"):
            errors = []
            page = open_page(browser, f"{base}/storyboard.html?theme={theme}", theme, 980, 1100, 2, errors)
            board = page.query_selector("#board")
            box = board.bounding_box()
            broken = page.evaluate("[...document.images].filter(i => i.complete && !i.naturalWidth).length")
            out = IMAGES / f"probe-1a-storyboard-{theme}.png"
            board.screenshot(path=str(out))
            print(f"storyboard {theme}: {round(box['width'])} x {round(box['height'])} CSS px -> {out.relative_to(HERE)}, "
                  f"smallest text {page.evaluate(SMALLEST_TEXT, '#board')} px, broken images {broken}, page errors {errors}")
            failed |= bool(errors or broken)
            page.close()

        states = ["zoom=full&milestone=0"] + [f"zoom=detail&milestone={i}" for i in range(7)]
        frames, pages = [], []
        for state in states:
            errors = []
            page = open_page(browser, f"{base}/ai_generated_rough_draft_with_ai.html?theme=dark&{state}", "dark", GIF_WIDTH + 40, FRAME_HEIGHT, 1, errors)
            page.add_style_tag(content=".topbar{display:none!important}")
            pages.append((state, page, errors))
        # every frame gets the tallest frame's height, so the panel's border sits still while the callout rewraps
        tallest = max(p.evaluate("document.querySelector('#stage').getBoundingClientRect().height") for _, p, _ in pages)
        for n, (state, page, errors) in enumerate(pages):
            page.add_style_tag(content=f"#stage{{min-height:{tallest}px}}")
            page.evaluate("window.scrollTo(0, document.querySelector('#stage').getBoundingClientRect().top + scrollY)")
            page.wait_for_timeout(150)
            stage = page.query_selector("#stage")
            box = stage.bounding_box()
            frame = Path(tmp) / f"frame_{n:02d}.png"
            page.screenshot(path=str(frame), clip={"x": box["x"], "y": box["y"], "width": box["width"], "height": box["height"]})
            frames.append(frame)
            print(f"frame {n} ?{state}: {round(box['width'])} x {round(box['height'])} CSS px, "
                  f"callout {page.inner_text('#callout-stop')!r}, page errors {errors}")
            failed |= bool(errors)
            page.close()
        browser.close()

        listing = Path(tmp) / "frames.txt"
        lines = [f"file '{f}'\nduration {d}" for f, d in zip(frames, HOLD)]
        listing.write_text("\n".join(lines) + f"\nfile '{frames[-1]}'\n")  # the concat demuxer needs the last file twice
        gif = IMAGES / "probe-1a-animation-dark.gif"
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-filter_complex", (f"[0:v]scale={GIF_WIDTH}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];"
                        "[b][p]paletteuse=dither=none:diff_mode=rectangle"), "-fps_mode", "vfr", "-loop", "0", str(gif)], check=True)
        size = gif.stat().st_size
        print(f"gif: {gif.relative_to(HERE)} {size / 1e6:.2f} MB, {len(frames)} key frames, {sum(HOLD):.1f} s loop")
        failed |= size >= 2_000_000
    server.shutdown()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
