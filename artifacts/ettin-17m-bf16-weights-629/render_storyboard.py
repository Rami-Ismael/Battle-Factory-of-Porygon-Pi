# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright"]
# ///
"""Render storyboard.html to storyboard-light.png and storyboard-dark.png, the images for issue #629.

    uv run artifacts/ettin-17m-bf16-weights-629/render_storyboard.py           # the throughput figure
    uv run artifacts/ettin-17m-bf16-weights-629/render_storyboard.py parity    # parity.html -> parity-{light,dark}.png

Run build.py first. The figure is 760 CSS pixels wide and is captured at twice the pixel density, in the installed
Google Chrome, with the page's light or dark color scheme. It also prints the smallest text size and any page error,
so a broken render is caught here.
"""
import functools
import http.server
import socketserver
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
SMALLEST_TEXT = """() => { let m = 99; const w = document.createTreeWalker(document.querySelector('main'), NodeFilter.SHOW_TEXT); let n;
  while ((n = w.nextNode())) if (n.textContent.trim()) m = Math.min(m, parseFloat(getComputedStyle(n.parentElement).fontSize)); return m; }"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def render(browser, url, theme, name):
    page = browser.new_page(viewport={"width": 760, "height": 700}, device_scale_factor=2, color_scheme=theme)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url, wait_until="load")
    page.wait_for_function("document.querySelector('#chart svg')")
    page.wait_for_timeout(400)
    board = page.query_selector("main")
    box = board.bounding_box()
    board.screenshot(path=str(HERE / f"{name}-{theme}.png"))
    print(f"{theme}: {round(box['width'])} x {round(box['height'])} CSS px, smallest text {page.evaluate(SMALLEST_TEXT)} px, page errors {errors}")
    page.close()


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "storyboard"
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(HERE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/{name}.html"
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for theme in ("light", "dark"):
            render(browser, url, theme, name)
        browser.close()
    server.shutdown()


if __name__ == "__main__":
    main()
