"""Build (and optionally serve or verify) blog/visuals/index.html.

Reads blog/visuals/catalog.json, checks every local file exists, auto-discovers
any new HTML/SVG/PNG/JPG visual synced into notes/Blog/visuals/, notes/Blog/images/,
notes/artifacts/, artifacts/, or blog/, and writes blog/visuals/index.html.

Paths are resolved relative to this script, so it can be run from any directory:
    python3 blog/visuals/build.py
    python3 blog/visuals/build.py --serve
    python3 blog/visuals/build.py --check
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import html as html_mod
import http.server
import json
import os
import re
import sys
import webbrowser
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def extract_html_title(path: Path) -> str:
    try:
        raw = path.read_text(errors="ignore")[:80000]
        m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.IGNORECASE | re.DOTALL)
        if m:
            t = re.sub(r"\s+", " ", html_mod.unescape(m.group(1))).strip()
            if t and t.lower() not in ("document", "index", "chart", "figure"):
                return t
        m = re.search(r"<h1[^>]*>(.*?)</h1>", raw, re.IGNORECASE | re.DOTALL)
        if m:
            t = re.sub(r"<[^>]+>", "", m.group(1))
            t = re.sub(r"\s+", " ", html_mod.unescape(t)).strip()
            if t:
                return t
    except OSError:
        pass
    return ""


def humanize_slug(rel: str) -> str:
    pp = Path(rel)
    name = pp.parent.name if pp.name in ("index.html", "storyboard.html") else pp.stem
    if pp.name == "storyboard.html":
        name = f"{pp.parent.name} — storyboard"
    name = re.sub(r"^\d+_", "", name)
    return name.replace("-", " ").replace("_", " ").strip().capitalize()


def discover_local_visuals() -> list[tuple[str, str, str]]:
    """Return list of (repo_relative_path, source_label, kind)."""
    found: list[tuple[str, str, str]] = []

    # 1. notes/Blog/visuals/
    bv = ROOT / "notes/Blog/visuals"
    if bv.is_dir():
        for entry in sorted(bv.iterdir()):
            if entry.name == "item-sprites":
                continue
            if entry.is_dir():
                htmls = sorted(
                    f.name
                    for f in entry.iterdir()
                    if f.is_file()
                    and f.suffix == ".html"
                    and not f.name.endswith(("template.html", ".tmpl.html"))
                )
                primary = None
                for cand in (f"{entry.name}.html", "index.html"):
                    if cand in htmls:
                        primary = entry / cand
                        break
                if primary is None and htmls:
                    primary = entry / htmls[0]
                if primary is None:
                    nested = sorted(entry.rglob("*.html"))
                    if nested:
                        primary = nested[0]
                if primary is not None:
                    found.append((primary.relative_to(ROOT).as_posix(), "Interactive visuals", "interactive"))
            elif entry.is_file() and entry.suffix == ".html":
                found.append((entry.relative_to(ROOT).as_posix(), "Interactive visuals", "interactive"))

    # 2. notes/Blog/images/
    bi = ROOT / "notes/Blog/images"
    if bi.is_dir():
        for img in sorted(bi.rglob("*")):
            if img.is_file() and img.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
                found.append((img.relative_to(ROOT).as_posix(), "Screenshots", "image"))

    # 3. notes/artifacts/
    na = ROOT / "notes/artifacts"
    if na.is_dir():
        for entry in sorted(na.iterdir()):
            if entry.is_dir():
                htmls = sorted(f for f in entry.iterdir() if f.is_file() and f.suffix == ".html")
                if htmls:
                    pick = entry / "index.html" if (entry / "index.html").is_file() else htmls[0]
                    found.append((pick.relative_to(ROOT).as_posix(), "Vault artifacts", "interactive"))
            elif entry.is_file() and entry.suffix.lower() in (".html", ".svg", ".jpg", ".jpeg", ".png"):
                if entry.name.endswith(".svg.png"):
                    continue
                kind = "svg" if entry.suffix.lower() == ".svg" else ("image" if entry.suffix.lower() in (".jpg", ".jpeg", ".png") else "interactive")
                found.append((entry.relative_to(ROOT).as_posix(), "Vault artifacts", kind))

    # 4. artifacts/
    ra = ROOT / "artifacts"
    if ra.is_dir():
        for entry in sorted(ra.iterdir()):
            if entry.is_dir():
                for f in sorted(entry.iterdir()):
                    if f.is_file() and f.suffix == ".html" and not f.name.endswith(("template.html", ".tmpl.html")):
                        found.append((f.relative_to(ROOT).as_posix(), "Experiment charts", "chart"))
            elif entry.is_file() and entry.suffix == ".html":
                found.append((entry.relative_to(ROOT).as_posix(), "Experiment charts", "chart"))

    # 5. blog/ sibling pages
    bg = ROOT / "blog"
    if bg.is_dir():
        for entry in sorted(bg.iterdir()):
            if entry.name in ("visuals", "beating-the-meta-pokemon-vgc"):
                continue
            idx = entry / "index.html"
            if idx.is_file():
                found.append((idx.relative_to(ROOT).as_posix(), "Blog pages", "interactive"))

    return found


def rel_href(path: str) -> str:
    if path.startswith(("http://", "https://")):
        return path
    return os.path.relpath(ROOT / path, HERE).replace(os.sep, "/")


def build_rich_input_bundle() -> str:
    """Inline vendored MIT rich-input@1.4.0 as a single synchronous classic IIFE.

    Bundling avoids file:// module CORS blocks and CDN timing races so
    <rich-input> upgrades synchronously before the page script binds events.
    """
    vendor = HERE / "vendor/rich-input"
    license_text = (vendor / "LICENSE").read_text().strip().replace("*/", "* /")
    order = [
        "utils/highlights.js",
        "utils/contenteditable-adapter.js",
        "utils/query-parser.js",
        "utils/positioning.js",
        "components/rich-input.js",
    ]
    chunks = [
        f"/*!\nrich-input@1.4.0 (https://github.com/bramus/rich-input)\n\n{license_text}\n*/",
        "(() => {",
        '"use strict";',
    ]
    for rel in order:
        src = (vendor / rel).read_text()
        src = re.sub(r"^import\s+[\s\S]*?;\s*$", "", src, flags=re.MULTILINE)
        src = re.sub(r"^export\s+(?=(?:const|let|var|function|class)\b)", "", src, flags=re.MULTILINE)
        chunks.append(f"// --- {rel} ---\n{src}")
    chunks.append(
        "if (typeof customElements !== 'undefined' && !customElements.get('rich-input')) {\n"
        "  customElements.define('rich-input', RichInput);\n"
        "}\n"
        "})();"
    )
    bundle = "\n".join(chunks)
    leftover = re.search(r"^\s*(?:import|export)\b", bundle, flags=re.MULTILINE)
    if leftover:
        raise RuntimeError(f"Unstripped ES module syntax in rich-input bundle: {leftover.group(0)!r}")
    return re.sub(r"</(script)", r"<\\/\1", bundle, flags=re.IGNORECASE)


def main(*, check: bool = False, allow_missing: bool = False) -> None:
    catalog_path = HERE / "catalog.json"
    template_path = HERE / "template.html"
    out_path = HERE / "index.html"

    catalog = json.loads(catalog_path.read_text())
    items = list(catalog["items"])
    known = {it["path"] for it in items}

    # Verify catalog paths exist and attach relative hrefs
    missing: list[str] = []
    for it in items:
        p = it["path"]
        if not p.startswith(("http://", "https://")) and not (ROOT / p).exists():
            missing.append(p)
            it["status"] = "broken"
            it["summary"] = f"[Missing file on disk] {it.get('summary', '')}".strip()
        it["href"] = rel_href(p)

    # Auto-discover any new visuals synced since catalog.json was last updated
    known_bv_dirs = {
        Path(p).parts[3]
        for p in known
        if p.startswith("notes/Blog/visuals/") and len(Path(p).parts) > 4
    }
    added = 0
    for rel, source, kind in discover_local_visuals():
        if rel in known:
            continue
        if rel.startswith("notes/Blog/visuals/") and len(Path(rel).parts) > 4 and Path(rel).parts[3] in known_bv_dirs:
            continue
        added += 1
        title = extract_html_title(ROOT / rel) if rel.endswith(".html") else humanize_slug(rel)
        stable_id = f"v-new-{hashlib.sha1(rel.encode('utf-8')).hexdigest()[:8]}"
        items.append(
            {
                "id": stable_id,
                "path": rel,
                "href": rel_href(rel),
                "title": title or humanize_slug(rel),
                "summary": "Auto-discovered visual not yet assigned to a blog section.",
                "section": "Unassigned (new)",
                "where": "Not yet placed",
                "source": source,
                "kind": kind,
                "status": "ready",
                "confidence": "low",
                "verified": "new",
            }
        )

    section_order = list(catalog["section_order"])
    if added and "Unassigned (new)" not in section_order:
        section_order.append("Unassigned (new)")

    latest_mtime = max(catalog_path.stat().st_mtime, template_path.stat().st_mtime)
    payload = {
        "built_on": date.fromtimestamp(latest_mtime).isoformat(),
        "section_order": section_order,
        "items": items,
    }

    template = template_path.read_text()
    bundle_marker = "/*__RICH_INPUT_BUNDLE__*/"
    catalog_marker = "/*__CATALOG_DATA__*/null"
    if bundle_marker not in template:
        raise RuntimeError(f"Missing placeholder {bundle_marker!r} in {template_path}")
    if catalog_marker not in template:
        raise RuntimeError(f"Missing placeholder {catalog_marker!r} in {template_path}")

    encoded = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    rich_bundle = build_rich_input_bundle()
    out_html = (
        template
        .replace(bundle_marker, rich_bundle, 1)
        .replace(catalog_marker, encoded, 1)
    )

    if check:
        if not out_path.exists() or out_path.read_text() != out_html:
            print(f"OUT OF DATE: {out_path} does not match current catalog/template; run python3 blog/visuals/build.py", file=sys.stderr)
            sys.exit(1)
        print(f"OK: {out_path} is up to date ({len(items)} visuals, {added} newly discovered, {len(missing)} missing)")
    else:
        out_path.write_text(out_html)
        print(
            f"wrote {out_path}: {len(items)} visuals "
            f"({added} newly discovered, {len(missing)} missing)"
        )

    if missing:
        for m in missing:
            print(f"  MISSING: {m}", file=sys.stderr)
        if not allow_missing:
            sys.exit(1)


def serve(port: int, open_browser: bool) -> None:
    """Serve the repository root so relative ../../notes and ../../artifacts paths resolve."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError as exc:
        print(f"Could not bind http://127.0.0.1:{port}: {exc}. Try --port <other-port>.", file=sys.stderr)
        sys.exit(1)
    url = f"http://127.0.0.1:{port}/blog/visuals/"
    print(f"Serving repo root at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build (and optionally serve or verify) blog/visuals/index.html")
    ap.add_argument("--serve", action="store_true", help="Serve repo root over HTTP so all iframe previews work in every browser")
    ap.add_argument("--port", type=int, default=8765, help="Port for --serve (default: 8765)")
    ap.add_argument("--no-open", action="store_true", help="Do not auto-open browser with --serve")
    ap.add_argument("--check", action="store_true", help="Exit non-zero if blog/visuals/index.html is out of date")
    ap.add_argument("--allow-missing", action="store_true", help="Mark missing files broken without exiting non-zero")
    args = ap.parse_args()
    main(check=args.check, allow_missing=args.allow_missing)
    if args.serve:
        serve(args.port, not args.no_open)
