"""Rank the Reading List by relative importance (issue #301; method in research/ranking-a-long-list.md).

Every item is placed against the whole list by pairwise comparisons, each asked in both orders, judged by Jev
through jev_client.JevChooser. The ranking lives in ~/vgc-data/reading-rank/; only `fill` writes to the vault, and only
the Rank cells of Papers/Reading List.md.

    python scripts/reading_rank.py items      parse Papers/Reading List.md into items.json
    python scripts/reading_rank.py cards      fetch an abstract or post text per item into cards.json (cached)
    python scripts/reading_rank.py continuity check via Semantic Scholar batch API if each paper's authors continued the work -> continuity.json
    python scripts/reading_rank.py pilot      30 random pairs in both orders: order agreement and cost
    python scripts/reading_rank.py rank       stable merge sort of every item, then one Bradley-Terry fit -> ranking.json
    python scripts/reading_rank.py axes       each item scored 0 to 4 on the decision matrix's two axes (#260) -> axes.json
    python scripts/reading_rank.py insert     daily: binary-search each new Reading List item into the ranking, refit, rewrite
    python scripts/reading_rank.py save       copy the ranking and its comparison log into code/data/reading-rank/ to commit
    python scripts/reading_rank.py fill       write each item's current rank (#r) into the Reading List's Rank column
"""

import datetime
import hashlib
import html
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VAULT = Path.home() / ('Documents/yakumsi-vault/Personal Project/Using Advance method search in the whole search of possible vgc '
                       'pokemon format to find the right counter to a pokemon team')
READING_LIST = VAULT / 'Papers/Reading List.md'
OUT = Path.home() / 'vgc-data/reading-rank'
AGENT = {'User-Agent': 'reading-rank/0.1 (personal research reading list)'}
CARD_CHARS = 900
WIKI = 'wikilink:'                                              # url of a Reading List row that links a vault note

QUESTION = 'Which would help the counter-team search more if read next?'
BRIEF = (
    'The reader builds a search for Pokemon VGC (Regulation M-B) teams that beat the current top-50 meta teams. '
    'Research focuses on a standard Byte-Pair Encoding (BPE) masked text diffusion stack (such as Ettin, DiffuGPT, '
    'and Inkling 2 Mini) adapted with LoRA fine-tuning, in-place masked completion, DSPy prompt optimization, and '
    'checkpoint selection by lowest unguided illegal share; the older 84-field atomic discrete diffusion model is '
    'frozen as a historical reference baseline and bespoke-tokenizer atomic phase-shift research is closed. '
    'An offline search-based battle bot (Foul Play in Rust) plus a ridge matchup predictor with uncertainty labels '
    'candidates, with deep re-battling to measure flip rate and ranking noise. Hard VGC legality rules are already '
    'handled by exact lookup tables and the Showdown validator, so constrained decoding is not the main bottleneck. '
    'Open problems: getting real battle win rate to follow the ask without exploiting surrogate errors, keeping '
    'proposed teams diverse and novel under guidance, masking and remasking schedules, guidance strength, evaluating '
    'and labeling candidates under noisy battles, fine-tuning and prompting text diffusion models for black-box '
    'optimization, and planning which readings to tackle next. The reader learns by working problems and prefers '
    'blogs before papers. '
    'Rank closest to the current work first: (1) text discrete diffusion model design choices, training and sampling '
    'recipes, modular cross-recipe ablations, self-conditioning, block diffusion, ask-conditioned steering, remasking '
    'or masking schedules, and fine-tuning or prompting text diffusion models (especially practical blogs and codebases '
    'that teach new DLM implementation and recipe details, since the reader is actively learning these details); and '
    '(2) building teams or decks in games, black-box optimization that finds strong candidates beyond the training '
    'data, novelty and diversity of what a generator proposes, and judging, battling or evaluating candidates under noise. '
    'LLM code-evolution / strategy-program synthesis (such as Beyond Static Evaluation / FAMOU, OpenEvolve, or '
    'ShinkaEvolve), constrained decoding, bespoke-tokenizer atomic phase-shift studies, general machine-learning '
    'theory, personal index notes and workflow advice rank below both '
    '(owner picks: 2026-11-11 Q-DeckRec and Verifier-Constrained Flow Expansion over diffusion-guidance papers; '
    '2026-11-29 team/deck search and black-box optimization over Constrained Discrete Diffusion; '
    '2026-12-07 diffusion black-box optimization and team search over LLM code-evolution like Beyond Static Evaluation, '
    'which should not be in the top 10; 2026-12-07 prefer lines of work actively continued by their authors or recently '
    'published at top venues over stalled preprints/workshops like Diffusion-BBO where the authors moved on; '
    '2026-12-08 practical text discrete diffusion design-space blogs and codebases like Some DLM Design Choices (SDDC) '
    'belong in the top 10 because the reader is actively learning the new details of text discrete diffusion models). '
    'Judge each option on three things: after its abstract, does it have a future for the counter-team search or '
    'text discrete diffusion generator; while reading, how much of it teaches newer details beyond the basics of '
    'masked diffusion, classifier-free guidance, quality diversity and black-box optimisation; and whether the authors '
    'continued the line of work rather than abandoning a stalled preprint.'
)


def get(url: str, timeout: float = 20) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=timeout).read()


def url_key(url: str) -> str:
    return re.sub(r'^https?://(www\.)?', '', url).rstrip('/')


def item_id(url: str) -> str:
    """Stable across edits of the Reading List: new rows go in at the top, so row order cannot name an item."""
    return 'u' + hashlib.sha1(url_key(url).encode()).hexdigest()[:10]


def table_cells(line: str) -> list[str]:
    return re.split(r'(?<!\\)\|', line)[1:-1]


def parse_first_cell(cell: str) -> tuple[str, str] | None:
    """Extract (title, url) from a Reading List row's first cell, validating http(s) URLs and wikilinks."""
    m = re.match(r'^\s*(?:[^\s\[|]+\s+)?\[([^\]]+)\]\(([^)\s]+)\)', cell)
    if m:
        title, url = m.group(1).strip(), m.group(2)
        if not re.match(r'^https?://', url):
            print(f'warning: skipping malformed URL {url!r} ({title})', file=sys.stderr)
            return None
        return title, url
    w = re.match(r'^\s*(?:[^\s\[|]+\s+)?\[\[([^\]|\\]+)(?:\\?\|([^\]]*))?\]\]', cell)
    if w:
        return (w.group(2) or w.group(1)).strip(), WIKI + w.group(1).strip()
    return None


def items() -> None:
    rows, section, rank_col, in_table = [], '', -1, False
    for line in READING_LIST.read_text().splitlines():
        if line.startswith('#'):
            section = line.lstrip('#').strip()
            in_table, rank_col = False, -1
            continue
        if not line.startswith('|'):
            in_table, rank_col = False, -1
            continue
        cells = table_cells(line)
        if not in_table:                                        # header row of a table
            names = [c.strip() for c in cells]
            rank_col = names.index('Rank') if 'Rank' in names else -1
            in_table = True
            continue
        if not cells or all(re.fullmatch(r'[-:\s]*', c) for c in cells):
            continue
        parsed = parse_first_cell(cells[0])
        if not parsed:
            continue
        title, url = parsed
        detail_cells = [c.strip() for j, c in enumerate(cells[1:], 1) if j != rank_col and c.strip()]
        rows.append(dict(title=title, url=url, section=section, details=' · '.join(detail_cells)))
    seen, out = set(), []
    for r in rows:
        key = url_key(r['url'])
        if key in seen:
            continue
        seen.add(key)
        r['id'] = item_id(r['url'])
        out.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / 'items.json.tmp'
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    tmp.replace(OUT / 'items.json')
    print(f'{len(rows)} rows, {len(out)} distinct items, {len({r["section"] for r in out})} sections')


def arxiv_id(url: str) -> str | None:
    m = re.search(r'(?:(?:arxiv\.org|alphaxiv\.org)/(?:abs|pdf|html|overview)/|semanticscholar\.org/arXiv:)(\d{4}\.\d{4,5})', url)
    return m.group(1) if m else None


def arxiv_abstracts(ids: list[str]) -> dict[str, str]:
    out = {}
    for i in range(0, len(ids), 50):
        q = urllib.parse.urlencode({'id_list': ','.join(ids[i:i + 50]), 'max_results': 50})
        root = ET.fromstring(get(f'https://export.arxiv.org/api/query?{q}', 60))
        ns = {'a': 'http://www.w3.org/2005/Atom'}
        for e in root.findall('a:entry', ns):
            aid = re.search(r'(\d{4}\.\d{4,5})', e.findtext('a:id', '', ns) or '')
            if aid:
                out[aid.group(1)] = ' '.join((e.findtext('a:summary', '', ns) or '').split())
    return out


def s2_id(url: str) -> str | None:
    m = re.search(r'semanticscholar\.org/paper/(?:[^/]+/)?([0-9a-f]{40})', url) or re.search(r'doi\.org/(10\.[^\s?#]+)', url)
    if not m:
        return None
    return m.group(1) if 'semanticscholar' in m.group(0) else f'DOI:{m.group(1)}'


def s2_abstracts(ids: list[str]) -> dict[str, str]:
    """Abstract, else the TLDR, from Semantic Scholar's batch endpoint."""
    out = {}
    for i in range(0, len(ids), 400):
        req = urllib.request.Request('https://api.semanticscholar.org/graph/v1/paper/batch?fields=abstract,tldr',
                                     data=json.dumps({'ids': ids[i:i + 400]}).encode(), headers={**AGENT, 'Content-Type': 'application/json'})
        for attempt in range(3):                               # the batch endpoint answers 429 under load
            try:
                got = json.loads(urllib.request.urlopen(req, timeout=60).read())
                break
            except urllib.error.HTTPError as err:
                if err.code != 429 or attempt == 2:
                    print(f'Semantic Scholar unavailable ({err.code}); those items stay title only')
                    return out
                time.sleep(20 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as err:
                print(f'Semantic Scholar unavailable ({type(err).__name__}); falling back to pages')
                return out
        for k, r in zip(ids[i:i + 400], got):
            if r:
                out[k] = r.get('abstract') or ((r.get('tldr') or {}).get('text')) or ''
    return out


def note_text(name: str) -> str:
    """Body of the vault note a wikilink names, frontmatter removed."""
    hits = sorted(VAULT.rglob(f'{name}.md'), key=lambda q: len(q.parts))
    if not hits:
        return ''
    text = hits[0].read_text(errors='replace')
    text = re.sub(r'^---\n.*?\n---\n', '', text, flags=re.S)
    return ' '.join(re.sub(r'[#>*`\[\]]', ' ', text).split())


def oreilly_text(isbn: str, path: str) -> str:
    """An O'Reilly book's description, or for a chapter link its title, summary bullets and opening paragraphs.
    The reader page needs a login; the epub API serves the book record and each chapter's preview without one."""
    api = f'https://learning.oreilly.com/api/v2/epubs/urn:orm:book:{isbn}/'
    if not re.search(r'\.x?html?$', path) or re.match(r'(?i)(contents|toc|cover|title)', Path(path).name):
        return re.sub(r'<[^>]+>', ' ', html.unescape(json.loads(get(api)).get('descriptions', {}).get('text/html', '')))
    doc = get(api + 'files/' + path).decode('utf-8', 'replace')
    parts = re.findall(r'<(?:h1|li|p)\b[^>]*>(.*?)</(?:h1|li|p)>', doc, re.S | re.I)
    return html.unescape(' '.join(' '.join(re.sub(r'<[^>]+>', '', p).split()) for p in parts))


def page_text(url: str) -> str:
    """A vault note's text, a post's text for an X link, otherwise the page's description or first paragraphs."""
    if url.startswith(WIKI):
        return note_text(url[len(WIKI):])
    m = re.match(r'https?://(?:learning|www)\.oreilly\.com/library/view/[^/]+/(\d{10,13}X?)/?([^?#]*)', url)
    if m:
        return oreilly_text(m.group(1), m.group(2))
    m = re.match(r'https?://(?:x|twitter)\.com/([^/]+)/status/(\d+)', url)
    if m:
        t = json.loads(get(f'https://api.fxtwitter.com/{m.group(1)}/status/{m.group(2)}'))['tweet']
        parts = [t.get('text', ''), (t.get('quote') or {}).get('text', ''), (t.get('article') or {}).get('title', '')]
        return ' '.join(' '.join(p.split()) for p in parts if p)
    m = re.match(r'https?://github\.com/([^/]+)/([^/#?]+)', url)
    if m:
        r = json.loads(get(f'https://api.github.com/repos/{m.group(1)}/{m.group(2)}'))
        return r.get('description') or ''
    m = re.search(r'openreview\.net/(?:forum|pdf)\?id=([^&]+)', url)
    if m:
        notes = json.loads(get(f'https://api2.openreview.net/notes?id={m.group(1)}')).get('notes') or [{}]
        ab = (notes[0].get('content') or {}).get('abstract')
        return (ab.get('value') if isinstance(ab, dict) else ab) or ''
    doc = get(url).decode('utf-8', 'replace')
    meta_desc = ''
    for pat in (r'<meta[^>]+(?:name|property)=["\'](?:og:description|description|citation_abstract)["\'][^>]+content=["\']([^"\']+)',
                r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:name|property)=["\'](?:og:description|description)["\']'):
        m = re.search(pat, doc, re.I)
        if m and len(m.group(1)) > 60:
            meta_desc = html.unescape(' '.join(m.group(1).split()))
            break
    if len(meta_desc) >= 450:
        return meta_desc[:CARD_CHARS]
    doc = re.sub(r'<(script|style|nav|header|footer|aside|form|noscript)\b.*?</\1>', ' ', doc, flags=re.S | re.I)
    body = (re.search(r'<article\b.*?</article>', doc, re.S | re.I) or re.search(r'<main\b.*?</main>', doc, re.S | re.I))
    paras = [html.unescape(' '.join(re.sub(r'<[^>]+>', '', p).split()))
             for p in re.findall(r'<p[^>]*>(.*?)</p>', body.group(0) if body else doc, re.S | re.I)]
    prose = ' '.join(p for p in paras if len(p.split()) >= 15 and p.count('.') >= 1)
    if meta_desc and prose and meta_desc[:60].lower() not in prose[:200].lower():
        return f'{meta_desc} {prose}'[:CARD_CHARS]
    return (prose or meta_desc)[:CARD_CHARS]


def cards() -> None:
    its = json.loads((OUT / 'items.json').read_text())
    path = OUT / 'cards.json'
    have = json.loads(path.read_text()) if path.exists() else {}
    refs = {it['id']: extract_paper_ref(it) for it in its}
    # Re-fetch if missing, empty, OR a wikilink paper that was previously cached from personal vault notes instead of its abstract
    todo = [
        it for it in its
        if it['id'] not in have
        or not have[it['id']].get('text')
        or (it['url'].startswith(WIKI) and refs[it['id']][0] and (refs[it['id']][2] or refs[it['id']][1])
            and have[it['id']].get('source') == 'page')
    ]
    ids = {it['id']: (arxiv_id(it['url']) or refs[it['id']][2]) for it in todo}
    try:
        abstracts = arxiv_abstracts(sorted({a for a in ids.values() if a}))
    except (OSError, ET.ParseError) as err:                    # arXiv down: each item falls back to its page
        print(f'arXiv unavailable ({type(err).__name__}); using pages')
        abstracts = {}
    s2 = {
        it['id']: (s2_id(it['url']) or (refs[it['id']][1] if refs[it['id']][1] and not refs[it['id']][1].startswith(('ARXIV:', 'ACL:')) else None))
        for it in todo if not ids[it['id']]
    }
    s2_text = s2_abstracts(sorted({v for v in s2.values() if v}))

    def one(it):
        a = ids[it['id']]
        try:
            if a and a in abstracts:
                text, source = abstracts[a], 'arxiv abstract'
            elif s2.get(it['id']) and s2_text.get(s2[it['id']]):
                text, source = s2_text[s2[it['id']]], 'semantic scholar'
            else:
                text, source = page_text(it['url']), 'page'
        except Exception as e:
            text, source = '', f'unread: {type(e).__name__}'
        return it['id'], dict(text=' '.join(text.split())[:CARD_CHARS], source=source)

    with ThreadPoolExecutor(8) as pool:
        for k, v in pool.map(one, todo):
            have[k] = v
    path.write_text(json.dumps(have, indent=1, ensure_ascii=False))
    n = sum(1 for it in its if have.get(it['id'], {}).get('text'))
    print(f'{n} of {len(its)} items have text; {len(its) - n} title only')


def card(it: dict, c: dict, cont: dict | None = None) -> str:
    body = c.get('text') or '(no abstract: judge from the title and details)'
    note = continuity_note(cont) if cont else ''
    return f"{it['title']}. Shelf: {it['section']}. {('Details: ' + it['details'] + '. ') if it['details'] else ''}{note}Summary: {body}"


_STOP_WORDS = {
    'a', 'an', 'the', 'of', 'for', 'in', 'on', 'to', 'and', 'with', 'via', 'from', 'by', 'as', 'at',
    'is', 'are', 'be', 'using', 'based', 'models', 'model', 'learning', 'neural', 'deep', 'towards',
    'toward', 'over', 'into', 'under', 'new', 'large', 'via', 'approach', 'method', 'methods',
    'framework', 'study', 'analysis', 'efficient', 'scalable', 'improving', 'improved',
}
_PREPRINT_VENUES = ('arxiv', 'biorxiv', 'medrxiv', 'ssrn', 'zenodo', 'research square', 'preprints', 'chemrxiv', 'openreview')
_NON_PAPER_HOSTS = ('x.com', 'twitter.com', 'youtube.com', 'youtu.be', 'learning.oreilly.com', 'oreilly.com', 'github.com', 'docs.google.com')
_SCHOLARLY_HOSTS = (
    'arxiv.org', 'alphaxiv.org', 'openreview.net', 'semanticscholar.org', 'doi.org', 'proceedings.mlr.press',
    'proceedings.neurips.cc', 'papers.nips.cc', 'proceedings.iclr.cc', 'aclanthology.org', 'link.springer.com',
    'dl.acm.org', 'ieeexplore.ieee.org', 'nature.com', 'sciencedirect.com', 'jair.org', 'ijcai.org',
    'aaai.org', 'rlj.cs.umass.edu', 'ojs.aaai.org', 'ceur-ws.org',
)
_OA_SELECT = 'id,title,publication_date,publication_year,cited_by_count,primary_location,locations,authorships'


def _norm_title(s: str) -> str:
    return re.sub(r'[^a-z0-9]+', ' ', (s or '').lower()).strip()


def _content_tokens(s: str) -> set[str]:
    return {t for t in _norm_title(s).split() if len(t) >= 3 and t not in _STOP_WORDS}


def _doi_from_text(text: str) -> str | None:
    m = re.search(r'(?:doi\.org/|DOI:\s*)(10\.\d{4,9}/[^\s)\]>]+)', text, re.I)
    return m.group(1).rstrip('.,;') if m else None


_VAULT_INDEX_CACHE: tuple[Path, dict[str, Path]] | None = None


def _vault_note_path(name: str) -> Path | None:
    global _VAULT_INDEX_CACHE
    if _VAULT_INDEX_CACHE is None or _VAULT_INDEX_CACHE[0] != VAULT:
        idx: dict[str, Path] = {}
        if VAULT.exists():
            for q in sorted(VAULT.rglob('*.md'), key=lambda p: len(p.parts)):
                idx.setdefault(q.stem, q)
        _VAULT_INDEX_CACHE = (VAULT, idx)
    return _VAULT_INDEX_CACHE[1].get(name)


def _vault_note_urls(name: str) -> list[str]:
    hit = _vault_note_path(name)
    if not hit:
        return []
    text = hit.read_text(errors='replace')[:4000]
    return re.findall(r'https?://[^\s)\]>]+', text)


def _acl_id(url: str) -> str | None:
    m = re.search(r'aclanthology\.org/([A-Za-z0-9.\-]+?)(?:\.pdf)?/?(?:[#?]|$)', url)
    return m.group(1) if m else None


def extract_paper_ref(it: dict) -> tuple[bool, str | None, str | None, str | None]:
    """Return (is_paper, s2_lookup_id, arxiv_id, doi) for a Reading List item."""
    url = it.get('url', '')
    details = it.get('details', '')
    urls = [url, *re.findall(r'https?://[^\s)\]>]+', details)]
    if url.startswith(WIKI):
        if it.get('section', '').lower() in ('sources and reading notes', 'obsidian'):
            return False, None, None, None
        urls += _vault_note_urls(url[len(WIKI):])
    aid = next((a for u in urls if (a := arxiv_id(u))), None)
    doi = next((d for u in urls if (d := _doi_from_text(u))), None) or _doi_from_text(details)
    s2hex = next((m.group(1) for u in urls if (m := re.search(r'semanticscholar\.org/paper/(?:[^/]+/)?([0-9a-f]{40})', u))), None)
    acl = next((a for u in urls if (a := _acl_id(u))), None)
    s2_lookup = f'ARXIV:{aid}' if aid else (s2hex if s2hex else (f'DOI:{doi}' if doi else (f'ACL:{acl}' if acl else None)))
    if s2_lookup:
        return True, s2_lookup, aid, doi
    if any(h in url.lower() for h in _NON_PAPER_HOSTS):
        return False, None, None, None
    if any(h in u.lower() for u in urls for h in _SCHOLARLY_HOSTS):
        return True, None, None, None
    if re.search(r'\b(NeurIPS|ICML|ICLR|AAAI|IJCAI|GECCO|EMNLP|ACL|AISTATS|UAI|ECCV|CVPR|JMLR|TMLR|IEEE|ACM|Nature)\s+20\d\d\b', details):
        return True, None, None, None
    return False, None, None, None


def _s2_post(endpoint: str, payload: dict, timeout: float = 35) -> list:
    """POST to Semantic Scholar's batch API with polite retry/backoff on 429/5xx."""
    import os
    headers = {**AGENT, 'Content-Type': 'application/json'}
    api_key = os.environ.get('S2_API_KEY', '').strip()
    if api_key:
        headers['x-api-key'] = api_key
    url = f'https://api.semanticscholar.org/graph/v1/{endpoint.lstrip("/")}'
    data = json.dumps(payload).encode()
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            return json.loads(urllib.request.urlopen(req, timeout=timeout).read())
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(3.0 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt < 4:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
    return []


def s2_papers_batch(lookup_ids: list[str], batch_size: int = 40) -> dict[str, dict]:
    """Fetch paper metadata, authors, and citing papers (with citing authors) in batches."""
    fields = 'title,year,publicationDate,venue,citationCount,authors,citations.title,citations.year,citations.publicationDate,citations.venue,citations.authors'
    out: dict[str, dict] = {}
    unique = sorted({k for k in lookup_ids if k})
    for i in range(0, len(unique), batch_size):
        chunk = unique[i:i + batch_size]
        if i > 0:
            time.sleep(2.2)
        try:
            got = _s2_post(f'paper/batch?fields={fields}', {'ids': chunk})
        except Exception as err:
            print(f'  S2 paper batch {i}-{i + len(chunk)} failed ({type(err).__name__}: {err})', flush=True)
            continue
        for k, rec in zip(chunk, got):
            if rec:
                out[k] = rec
        print(f'  S2 papers: {min(i + batch_size, len(unique))}/{len(unique)} queried ({len(out)} matched)', flush=True)
    return out


def s2_authors_batch(author_ids: list[str], batch_size: int = 80) -> dict[str, dict]:
    """Fetch author publication lists in batches to detect topic follow-ups and whether authors moved on."""
    fields = 'name,papers.title,papers.year,papers.publicationDate,papers.venue'
    out: dict[str, dict] = {}
    unique = sorted({k for k in author_ids if k})
    for i in range(0, len(unique), batch_size):
        chunk = unique[i:i + batch_size]
        if i > 0:
            time.sleep(2.2)
        try:
            got = _s2_post(f'author/batch?fields={fields}', {'ids': chunk})
        except Exception as err:
            print(f'  S2 author batch {i}-{i + len(chunk)} failed ({type(err).__name__}: {err})', flush=True)
            continue
        for k, rec in zip(chunk, got):
            if rec:
                out[k] = rec
        print(f'  S2 authors: {min(i + batch_size, len(unique))}/{len(unique)} queried ({len(out)} matched)', flush=True)
    return out


def _is_peer_venue(venue: str | None) -> bool:
    if not venue or not venue.strip():
        return False
    low = venue.lower()
    return not any(p in low for p in _PREPRINT_VENUES)


def _s2_pub_date(rec: dict) -> str:
    return rec.get('publicationDate') or (f"{rec['year']}-01-01" if rec.get('year') else '')


def _s2_self_cites(paper: dict, pub: str, auth_ids: set[str], auth_names: set[str], seen_titles: set[str]) -> list[dict]:
    self_cites: list[dict] = []
    for c in (paper.get('citations') or []):
        ct = c.get('title') or ''
        cnt = _norm_title(ct)
        if not cnt or cnt in seen_titles:
            continue
        c_ids = {a['authorId'] for a in (c.get('authors') or []) if a.get('authorId')}
        c_names = {_norm_title(a.get('name', '')) for a in (c.get('authors') or []) if a.get('name')}
        c_pub = _s2_pub_date(c)
        if ((auth_ids & c_ids) or (auth_names & c_names)) and (not pub or not c_pub or c_pub >= pub):
            seen_titles.add(cnt)
            self_cites.append(dict(title=ct, date=c_pub, venue=(c.get('venue') or None), signal='self_cite'))
    self_cites.sort(key=lambda x: x.get('date') or '', reverse=True)
    return self_cites


def _s2_author_topic_followups(authors: list[dict], author_map: dict[str, dict], pub: str,
                               tt: set[str], seen_titles: set[str]) -> tuple[list[dict], int]:
    key_ids = list(dict.fromkeys(
        a['authorId'] for a in (authors[:1] + authors[-1:]) if a.get('authorId')
    ))
    topic_followups: list[dict] = []
    later_other_count = 0
    for aid in key_ids:
        for ap in ((author_map.get(aid) or {}).get('papers') or []):
            at = ap.get('title') or ''
            ant = _norm_title(at)
            a_pub = _s2_pub_date(ap)
            if not ant or ant in seen_titles or not a_pub or (pub and a_pub <= pub):
                continue
            overlap = sorted(tt & _content_tokens(at))
            if len(tt) >= 2 and len(overlap) >= 2:
                seen_titles.add(ant)
                topic_followups.append(dict(title=at, date=a_pub, venue=(ap.get('venue') or None),
                                            signal='author_topic', overlap=overlap))
            else:
                later_other_count += 1
    topic_followups.sort(key=lambda x: x.get('date') or '', reverse=True)
    return topic_followups, later_other_count


def analyze_s2_continuity(it: dict, paper: dict, author_map: dict[str, dict],
                          today: datetime.date | None = None) -> dict:
    """Analyze author continuation from a Semantic Scholar paper record + author publication lists."""
    title = paper.get('title') or it['title']
    nt, tt = _norm_title(title), _content_tokens(title)
    pub = _s2_pub_date(paper)
    venue = (paper.get('venue') or '').strip() or None
    details = it.get('details', '')
    detail_conf = re.search(r'\b(NeurIPS|ICML|ICLR|AAAI|IJCAI|GECCO|EMNLP|ACL|AISTATS|UAI|ECCV|CVPR|JMLR|TMLR|GPTP|IEEE|ACM|Nature)\s+(?:[XVI]+\s+)?20\d\d\b', details)
    has_detail_conf = bool(detail_conf) and 'workshop' not in details.lower()
    is_peer = _is_peer_venue(venue) or has_detail_conf
    if not _is_peer_venue(venue) and has_detail_conf:
        venue = detail_conf.group(0)
    cites = paper.get('citationCount')
    authors = paper.get('authors') or []
    auth_ids = {a['authorId'] for a in authors if a.get('authorId')}
    auth_names = {_norm_title(a.get('name', '')) for a in authors if a.get('name')}

    seen_titles = {nt}
    self_cites = _s2_self_cites(paper, pub, auth_ids, auth_names, seen_titles)
    topic_followups, later_other_count = _s2_author_topic_followups(authors, author_map, pub, tt, seen_titles)

    status = classify_continuity(pub, is_peer, cites, self_cites, topic_followups, today=today)
    return dict(
        status=status, source='semantic_scholar', matched_title=title, publication_date=pub,
        venue=venue, peer_reviewed=is_peer, cited_by_count=cites,
        authors=[a['name'] for a in authors[:5] if a.get('name')],
        self_citing_followups=self_cites[:5], author_topic_followups=topic_followups[:5],
        authors_published_other_work_later=later_other_count > 0,
        later_other_papers_count=later_other_count,
        checked=str(today or datetime.date.today()),
    )


def classify_continuity(pub_date: str | None, is_peer_reviewed: bool, citations: int | None,
                        self_cites: list[dict], topic_followups: list[dict],
                        today: datetime.date | None = None) -> str:
    """Classify author continuation status from verified follow-ups, publication age, venue, and citations."""
    if self_cites or topic_followups:
        return 'continued'
    ref_day = today or datetime.date.today()
    age_days = None
    if pub_date and len(pub_date) >= 10:
        try:
            age_days = (ref_day - datetime.date.fromisoformat(pub_date[:10])).days
        except ValueError:
            age_days = None
    if age_days is not None and age_days < 365:
        return 'recent'
    if is_peer_reviewed or (citations is not None and citations >= 20):
        return 'no_author_followup'
    return 'stalled'


def continuity_note(rec: dict) -> str:
    """Short factual line appended to a Jev card when continuity data is available."""
    st = rec.get('status')
    cites = rec.get('cited_by_count')
    cite_str = f'{cites} citations' if cites is not None else 'citations unknown'
    pub = (rec.get('publication_date') or '')[:7]
    if st == 'continued':
        fups = (rec.get('self_citing_followups') or []) + (rec.get('author_topic_followups') or [])
        top = fups[0]
        return f'Author continuity: continued by authors (e.g. "{top["title"]}", {(top.get("date") or "")[:7]}); {cite_str}. '
    if st == 'stalled':
        venue = rec.get('venue') or 'preprint'
        moved = '; authors published later work on other topics' if rec.get('authors_published_other_work_later') else ''
        return f'Author continuity: no author follow-up found since {pub} ({venue}, {cite_str}{moved}; appears stalled). '
    if st == 'no_author_followup':
        venue = rec.get('venue') or 'published'
        return f'Author continuity: no subsequent author follow-up found since {pub} ({venue}, {cite_str}). '
    if st == 'recent':
        return f'Author continuity: recent ({pub}, {cite_str}). '
    return ''


def load_continuity() -> dict:
    path = OUT / 'continuity.json'
    return json.loads(path.read_text()).get('items', {}) if path.exists() else {}


def _continuity_targets(its: list[dict], top: int | None) -> tuple[list[dict], dict[str, int]]:
    by_id = {it['id']: it for it in its}
    if not (OUT / 'ranking.json').exists():
        return (its[:top] if top else its), {}
    rk = json.loads((OUT / 'ranking.json').read_text()).get('ranking', [])
    rank_pos = {x['id']: x['rank'] for x in rk}
    ordered = [by_id[x['id']] for x in rk if x['id'] in by_id] + [it for it in its if it['id'] not in rank_pos]
    return (ordered[:top] if top else ordered), rank_pos


def _print_continuity_report(target: list[dict], cleaned: dict, rank_pos: dict[str, int], counts: dict[str, int]) -> None:
    print('summary:', json.dumps(counts))
    stalled = [it for it in target if cleaned.get(it['id'], {}).get('status') == 'stalled']
    if stalled:
        print(f'\nStalled preprints/workshops with no author follow-up ({len(stalled)}):')
        for it in stalled[:25]:
            r = cleaned[it['id']]
            rk_str = f"#{rank_pos[it['id']]:>3}" if it['id'] in rank_pos else '   -'
            moved = ' [authors moved to other topics]' if r.get('authors_published_other_work_later') else ''
            print(f"  {rk_str}  {it['title']}  ({r.get('publication_date', '')[:7]}, {r.get('venue') or 'preprint'}, cites={r.get('cited_by_count')}){moved}")
    continued = [it for it in target if cleaned.get(it['id'], {}).get('status') == 'continued']
    if continued:
        print(f'\nTop continued lines of work ({len(continued)} total):')
        for it in continued[:15]:
            r = cleaned[it['id']]
            fups = (r.get('self_citing_followups') or []) + (r.get('author_topic_followups') or [])
            rk_str = f"#{rank_pos[it['id']]:>3}" if it['id'] in rank_pos else '   -'
            print(f"  {rk_str}  {it['title']}  -> {fups[0]['title']} ({(fups[0].get('date') or '')[:7]}, {fups[0]['signal']})")


def _continuity_record(it: dict, ref: tuple[bool, str | None, str | None, str | None],
                       paper_map: dict[str, dict], author_map: dict[str, dict], today: datetime.date) -> dict:
    is_p, s2k, aid, _ = ref
    if not is_p:
        return dict(status='non_paper', checked=str(today))
    if s2k and s2k in paper_map:
        return analyze_s2_continuity(it, paper_map[s2k], author_map, today=today)
    yr_m = re.search(r'\b(202[56])\b', it.get('details', ''))
    if yr_m and int(yr_m.group(1)) >= today.year:
        return dict(status='recent', source='reading_list_metadata',
                    publication_date=f'{yr_m.group(1)}-01-01', checked=str(today))
    return dict(status='unresolved', arxiv_id=aid, checked=str(today))


def continuity(top: int | None = None, refresh: bool = False) -> None:
    """Check via Semantic Scholar batch APIs whether each Reading List paper's authors continued the work."""
    items()
    its = json.loads((OUT / 'items.json').read_text())
    target, rank_pos = _continuity_targets(its, top)
    path = OUT / 'continuity.json'
    have = json.loads(path.read_text()).get('items', {}) if path.exists() else {}
    todo = [it for it in target if refresh or it['id'] not in have or have[it['id']].get('status') == 'error']
    print(f'checking author continuity for {len(todo)} of {len(target)} items ({len(target) - len(todo)} cached)', flush=True)

    today = datetime.date.today()
    refs = {it['id']: extract_paper_ref(it) for it in todo}
    s2_ids = [s2k for is_p, s2k, _, _ in refs.values() if is_p and s2k]
    paper_map = s2_papers_batch(s2_ids) if s2_ids else {}
    author_ids_needed = [
        a['authorId']
        for it in todo
        for p in ([paper_map[refs[it['id']][1]]] if refs[it['id']][0] and refs[it['id']][1] in paper_map else [])
        for a in ((p.get('authors') or [])[:1] + (p.get('authors') or [])[-1:])
        if a.get('authorId')
    ]
    author_map = s2_authors_batch(author_ids_needed) if author_ids_needed else {}
    for it in todo:
        have[it['id']] = _continuity_record(it, refs[it['id']], paper_map, author_map, today)

    active_ids = {it['id'] for it in its}
    cleaned = {k: v for k, v in have.items() if k in active_ids}
    counts: dict[str, int] = {}
    for it in target:
        st = cleaned.get(it['id'], {}).get('status', 'unchecked')
        counts[st] = counts.get(st, 0) + 1
    out = dict(updated=time.strftime('%Y-%m-%d %H:%M'), checked_count=len(cleaned), summary=counts, items=cleaned)
    tmp = OUT / 'continuity.json.tmp'
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    tmp.replace(path)
    _print_continuity_report(target, cleaned, rank_pos, counts)


def ask(chooser, pairs: list[tuple[dict, dict]], cs: dict, run_id: str | None = None, cont: dict | None = None) -> list[float]:
    """P(first item preferred) per pair, from one Jev request holding every pair as its own question."""
    cont = cont or {}
    import jev_fill

    questions = {f'p{i}': jev_fill.Question(type='choice', instructions=QUESTION,
                                            criteria={'A': card(a, cs[a['id']], cont.get(a['id'])),
                                                      'B': card(b, cs[b['id']], cont.get(b['id']))})
                 for i, (a, b) in enumerate(pairs)}
    state = {'asking_about': 'reading-list ranking', 'project': BRIEF}
    if run_id:
        state['run_id'] = run_id
    answers = chooser.choose(state, questions)
    return [answers[f'p{i}'].probabilities.get('A', 0.0) for i in range(len(pairs))]


def pilot(n: int = 30) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import jev_client
    its = json.loads((OUT / 'items.json').read_text())
    cs = json.loads((OUT / 'cards.json').read_text())
    rng = random.Random(30101)
    pairs = [tuple(rng.sample(its, 2)) for _ in range(n)]
    chooser = jev_client.JevChooser(OUT / 'jev-calls.jsonl')
    fwd, rev = [], []
    for i in range(0, n, 10):
        fwd += ask(chooser, pairs[i:i + 10], cs)
        rev += ask(chooser, [(b, a) for a, b in pairs[i:i + 10]], cs)
    rows = []
    for (a, b), pf, pr in zip(pairs, fwd, rev):
        p = (pf + (1 - pr)) / 2                                  # P(a preferred), averaged over both orders
        rows.append(dict(a=a['id'], b=b['id'], a_title=a['title'], b_title=b['title'], p_forward=pf, p_reversed_b=pr,
                         p_a=p, agree=(pf > 0.5) == (pr < 0.5)))
    agree = sum(r['agree'] for r in rows) / len(rows)
    first = sum(pf > 0.5 for pf in fwd + rev) / (2 * n)
    out = dict(pairs=n, calls=chooser.usage['calls'], input_tokens=chooser.usage['input_tokens'], dollars=chooser.dollars(),
               order_agreement=agree, share_first_option_chosen=first,
               mean_confidence=sum(abs(r['p_a'] - 0.5) * 2 for r in rows) / n, rows=rows)
    (OUT / 'pilot.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))


BATCH, PRIOR, SEED = 40, 0.1, 40301


def judge(chooser, pairs: list[tuple[dict, dict]], cs: dict, log, run_id: str | None = None, cont: dict | None = None) -> list[float]:
    """P(first preferred) per pair, averaged over both orders; every judgment appended to log."""
    out = []
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i + BATCH]
        f = ask(chooser, chunk, cs, run_id=run_id, cont=cont)
        r = ask(chooser, [(b, a) for a, b in chunk], cs, run_id=run_id, cont=cont)
        for (a, b), pf, pr in zip(chunk, f, r):
            p = (pf + 1 - pr) / 2
            rec = dict(a=a['id'], b=b['id'], p_forward=pf, p_reversed_b=pr, p_a=p)
            if isinstance(log, list):
                log.append(rec)
            else:
                log.write(json.dumps(rec) + '\n')
            out.append(p)
    return out


def bradley_terry(ids: list[str], comps: list[dict]):
    import numpy as np
    ix = {k: n for n, k in enumerate(ids)}
    a = np.array([ix[c['a']] for c in comps]); b = np.array([ix[c['b']] for c in comps]); y = np.array([c['p_a'] for c in comps])
    th = np.zeros(len(ids))
    for _ in range(3000):
        p = 1 / (1 + np.exp(-(th[a] - th[b])))
        g = np.zeros(len(ids)); np.add.at(g, a, y - p); np.add.at(g, b, p - y)
        th += 0.05 * (g - PRIOR * th)
        th -= th.mean()
    return th


def rank() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import jev_client
    items()
    cards()
    its = json.loads((OUT / 'items.json').read_text())
    cs = json.loads((OUT / 'cards.json').read_text())
    cont = load_continuity()
    order = its[:]
    random.Random(SEED).shuffle(order)                         # mix shelves before sorting
    run_id = f"rank-{time.strftime('%Y%m%d-%H%M%S')}"
    chooser = jev_client.JevChooser(OUT / 'jev-calls.jsonl')
    runs = [[x] for x in order]
    staged_path = OUT / 'comparisons.jsonl.tmp'
    with staged_path.open('w') as log:
        while len(runs) > 1:
            merges = [[runs[k], runs[k + 1], 0, 0, []] for k in range(0, len(runs) - 1, 2)]
            odd = [runs[-1]] if len(runs) % 2 else []
            while True:
                live = [m for m in merges if m[2] < len(m[0]) and m[3] < len(m[1])]
                if not live:
                    break
                ps = judge(chooser, [(m[0][m[2]], m[1][m[3]]) for m in live], cs, log, run_id=run_id, cont=cont)
                for m, p in zip(live, ps):
                    if p >= 0.5:
                        m[4].append(m[0][m[2]]); m[2] += 1
                    else:
                        m[4].append(m[1][m[3]]); m[3] += 1
            runs = [m[4] + m[0][m[2]:] + m[1][m[3]:] for m in merges] + odd
            print(f'  {len(runs)} runs left, {chooser.usage["calls"]} calls, ${chooser.dollars():.3f}', flush=True)
    merged = runs[0]
    ids = [it['id'] for it in its]
    keep = set(ids)
    comps = [json.loads(l) for l in staged_path.read_text().splitlines()]
    comps = [c for c in comps if c['a'] in keep and c['b'] in keep]
    th = bradley_terry(ids, comps)
    by = {it['id']: it for it in its}
    ranked = sorted(ids, key=lambda k: -th[ids.index(k)])
    n = len(ranked)
    rows = [dict(rank=r + 1, of=n, top_percent=round(100 * (r + 1) / n, 1), theta=float(th[ids.index(k)]),
                 comparisons=sum(1 for c in comps if k in (c['a'], c['b'])), merge_position=merged.index(by[k]) + 1,
                 **{f: by[k][f] for f in ('id', 'title', 'url', 'section')}) for r, k in enumerate(ranked)]
    agree = sum(1 for x in rows if abs(x['rank'] - x['merge_position']) <= 10) / n
    out = dict(method='order-swapped Jev pairwise comparisons, stable merge sort, Bradley-Terry fit (issue #301)',
               run_id=run_id, brief=BRIEF, question=QUESTION, items=n, judgments=len(comps),
               updated=time.strftime('%Y-%m-%d %H:%M'), calls=chooser.usage['calls'], dollars=chooser.dollars(),
               within_10_of_merge_order=agree, ranking=rows)
    if (OUT / 'comparisons.jsonl').exists() and (OUT / 'comparisons.jsonl').stat().st_size > 0:
        import shutil
        shutil.copy2(OUT / 'comparisons.jsonl', OUT / f"comparisons-backup-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    staged_path.replace(OUT / 'comparisons.jsonl')
    rank_tmp = OUT / 'ranking.json.tmp'
    rank_tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    rank_tmp.replace(OUT / 'ranking.json')
    with (OUT / 'ranking-history.jsonl').open('a') as f:
        f.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M'), run_id=run_id, full_rerank=True, items=n,
                                judgments=len(comps), within_10_of_merge_order=agree, inserted={}, removed=[],
                                calls=chooser.usage['calls'], dollars=chooser.dollars())) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k not in ('ranking', 'brief')}, indent=1))


AXES = {
    'future': ('After reading only its abstract: how much of a future does it have for the counter-team search?',
               ['none', 'a little: background only', 'some: one idea worth trying later', 'clear: a method to try soon',
                'strong: it changes what the search does next']),
    'new': ('While reading it: how much of it would be new to the reader?',
            ['almost nothing new', 'a little new', 'about half new', 'mostly new', 'nearly all new']),
}


def axes() -> None:
    """Pointwise 0-4 scores per axis. Placement only: the order comes from rank(), never from these scores."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import jev_client
    its = json.loads((OUT / 'items.json').read_text())
    cs = json.loads((OUT / 'cards.json').read_text())
    cont = load_continuity()
    run_id = f"axes-{time.strftime('%Y%m%d-%H%M%S')}"
    chooser = jev_client.JevChooser(OUT / 'jev-calls.jsonl')
    out = score_axes(chooser, its, cs, run_id=run_id, cont=cont)
    tmp = OUT / 'axes.json.tmp'
    tmp.write_text(json.dumps(dict(run_id=run_id, updated=time.strftime('%Y-%m-%d %H:%M'),
                                   axes={k: dict(question=q, levels=l) for k, (q, l) in AXES.items()},
                                   calls=chooser.usage['calls'], dollars=chooser.dollars(), scores=out), indent=1))
    tmp.replace(OUT / 'axes.json')
    print(f'{len(out)} items scored, {chooser.usage["calls"]} calls, ${chooser.dollars():.3f}')


def score_axes(chooser, its: list[dict], cs: dict, run_id: str | None = None, cont: dict | None = None) -> dict:
    import jev_fill

    cont = cont or {}
    out = {}
    for i in range(0, len(its), 20):
        chunk = its[i:i + 20]
        qs = {f'{ax}_{it["id"]}': jev_fill.Question(type='score',
                                                    instructions=f'{q} Item: {card(it, cs[it["id"]], cont.get(it["id"]))}',
                                                    criteria={str(n): lv for n, lv in enumerate(levels)})
              for it in chunk for ax, (q, levels) in AXES.items()}
        state = {'asking_about': 'reading-list decision matrix', 'project': BRIEF}
        if run_id:
            state['run_id'] = run_id
        ans = chooser.choose(state, qs)
        for it in chunk:
            out[it['id']] = {ax: float(ans[f'{ax}_{it["id"]}'].score) for ax in AXES}
    return out


def write_ranking(order: list[str], comps: list[dict], extra: dict) -> list[dict]:
    """Refit Bradley-Terry on every stored comparison among the items in order, and write ranking.json by score."""
    its = {it['id']: it for it in json.loads((OUT / 'items.json').read_text())}
    keep = set(order)
    comps = [c for c in comps if c['a'] in keep and c['b'] in keep]
    th = bradley_terry(order, comps)
    score = dict(zip(order, th))
    ranked = sorted(order, key=lambda k: -score[k])
    n = len(ranked)
    count = {}
    for c in comps:
        count[c['a']] = count.get(c['a'], 0) + 1
        count[c['b']] = count.get(c['b'], 0) + 1
    rows = [dict(rank=r + 1, of=n, top_percent=round(100 * (r + 1) / n, 1), theta=float(score[k]), comparisons=count.get(k, 0),
                 **{f: its[k][f] for f in ('id', 'title', 'url', 'section')}) for r, k in enumerate(ranked)]
    out = dict(method='order-swapped Jev pairwise comparisons, stable merge sort, Bradley-Terry fit (issue #301)',
               brief=BRIEF, question=QUESTION, items=n, judgments=len(comps), **extra, ranking=rows)
    tmp = OUT / 'ranking.json.tmp'
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    tmp.replace(OUT / 'ranking.json')
    return rows


AUDIT_CUTS, AUDIT_SEED = (10, 40), 30103


def audit_pairs(order: list[str], its: dict, comps: list[dict] | None = None) -> list[tuple[dict, dict]]:
    """The research report's 10 daily check pairs: 4 across the read-next cuts, 2 random pairs from different shelves,
    2 for the least-compared items against a neighbour, 2 re-asks of the stored comparisons that most contradict the order."""
    rng = random.Random(f'{AUDIT_SEED}-{time.strftime("%Y-%m-%d")}')
    pos = {k: i for i, k in enumerate(order)}
    pairs = [(order[c - 1], order[c]) for c in AUDIT_CUTS if c < len(order)]
    pairs += [(order[c - 2], order[c + 1]) for c in AUDIT_CUTS if c + 1 < len(order)]
    while len(pairs) < 6 and len(order) > 1:
        a, b = rng.sample(order, 2)
        if its[a]['section'] != its[b]['section']:
            pairs.append((a, b))
    if comps is None:
        comps = [json.loads(line) for line in (OUT / 'comparisons.jsonl').read_text().splitlines()] if (OUT / 'comparisons.jsonl').exists() else []
    seen = {}
    for c in comps:
        for k in (c['a'], c['b']):
            seen[k] = seen.get(k, 0) + 1
    for k in sorted(order, key=lambda k: seen.get(k, 0))[:2] if len(order) > 1 else []:   # one item has no neighbour to compare with
        j = pos[k] + 1 if pos[k] + 1 < len(order) else pos[k] - 1
        pairs.append((k, order[j]))
    def against(c):
        if c['a'] not in pos or c['b'] not in pos:
            return 0
        return (pos[c['a']] - pos[c['b']]) * (1 if c['p_a'] >= 0.5 else -1)   # winner placed lower = positive
    pairs += [(c['a'], c['b']) for c in sorted(comps, key=against, reverse=True)[:2] if against(c) > 0]
    return [(its[a], its[b]) for a, b in pairs]


def place(chooser, its: dict, cs: dict, order: list[str], new: list[str], staged: list[dict],
          existing: list[dict], run_id: str | None = None, cont: dict | None = None) -> list[str]:
    """Binary-search every new item into order in lockstep, then judge each against its two new neighbours."""
    lo, hi = {k: 0 for k in new}, {k: len(order) for k in new}
    while any(lo[k] < hi[k] for k in new):
        live = [k for k in new if lo[k] < hi[k]]
        mids = {k: (lo[k] + hi[k]) // 2 for k in live}
        for k, p in zip(live, judge(chooser, [(its[k], its[order[mids[k]]]) for k in live], cs, staged, run_id=run_id, cont=cont)):
            if p >= 0.5:
                hi[k] = mids[k]
            else:
                lo[k] = mids[k] + 1
    placed = order[:]
    for k in sorted(new, key=lambda k: -lo[k]):                # insert from the bottom so earlier positions hold
        placed.insert(lo[k], k)
    done = {(c['a'], c['b']) for c in existing + staged}
    nb = [(its[k], its[placed[j]]) for k in new for j in (placed.index(k) - 1, placed.index(k) + 1)
          if 0 <= j < len(placed) and (k, placed[j]) not in done and (placed[j], k) not in done]
    if nb:
        judge(chooser, nb, cs, staged, run_id=run_id, cont=cont)
    return placed


def insert() -> None:
    """Place every Reading List item the ranking lacks: binary search over the current order (about 9 comparisons,
    each asked in both orders, run in lockstep across new items), then a check against both new neighbours, then one
    refit over all comparisons. Items deleted from the Reading List leave the ranking."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import jev_client
    old = json.loads((OUT / 'ranking.json').read_text())
    if old.get('brief') != BRIEF:
        raise SystemExit('BRIEF changed since the saved ranking; run `rank` instead of `insert`')
    items()
    cards()
    its = {it['id']: it for it in json.loads((OUT / 'items.json').read_text())}
    cs = json.loads((OUT / 'cards.json').read_text())
    cont = load_continuity()
    order = [x['id'] for x in old['ranking'] if x['id'] in its]
    removed = [x['id'] for x in old['ranking'] if x['id'] not in its]
    new = [k for k in its if k not in set(order)]
    existing_comps = [json.loads(line) for line in (OUT / 'comparisons.jsonl').read_text().splitlines()] if (OUT / 'comparisons.jsonl').exists() else []
    staged: list[dict] = []
    run_id = f"insert-{time.strftime('%Y%m%d-%H%M%S')}"
    chooser = jev_client.JevChooser(OUT / 'jev-calls.jsonl')
    placed = place(chooser, its, cs, order, new, staged, existing_comps, run_id=run_id, cont=cont) if new else order[:]
    judge(chooser, audit_pairs(placed, its, existing_comps + staged), cs, staged, run_id=run_id, cont=cont)
    ax = json.loads((OUT / 'axes.json').read_text())
    if new:
        calls_before, dollars_before = chooser.usage['calls'], chooser.dollars()
        ax['scores'].update(score_axes(chooser, [its[k] for k in new], cs, run_id=run_id, cont=cont))
        ax['calls'] = ax.get('calls', 0) + (chooser.usage['calls'] - calls_before)
        ax['dollars'] = ax.get('dollars', 0.0) + (chooser.dollars() - dollars_before)
        ax['updated'] = time.strftime('%Y-%m-%d %H:%M')
    ax['scores'] = {k: v for k, v in ax['scores'].items() if k in its}
    all_comps = existing_comps + staged
    comps_tmp = OUT / 'comparisons.jsonl.tmp'
    comps_tmp.write_text(''.join(json.dumps(c) + '\n' for c in all_comps))
    comps_tmp.replace(OUT / 'comparisons.jsonl')
    ax_tmp = OUT / 'axes.json.tmp'
    ax_tmp.write_text(json.dumps(ax, indent=1))
    ax_tmp.replace(OUT / 'axes.json')
    rows = write_ranking(placed, all_comps, dict(run_id=run_id, updated=time.strftime('%Y-%m-%d %H:%M'),
                                                 calls=chooser.usage['calls'], dollars=chooser.dollars()))
    rank_map = {x['id']: x['rank'] for x in rows}
    with (OUT / 'ranking-history.jsonl').open('a') as f:
        f.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M'), run_id=run_id, items=len(rows),
                                inserted={k: rank_map[k] for k in new}, removed=removed,
                                calls=chooser.usage['calls'], dollars=chooser.dollars())) + '\n')
    for k in sorted(new, key=rank_map.get):
        print(f'  #{rank_map[k]} / {len(rows)}  {its[k]["title"]}')
    print(f'{len(new)} inserted, {len(removed)} removed, {chooser.usage["calls"]} calls, ${chooser.dollars():.3f}')


def save() -> None:
    """Copy the ranking, its comparison log, the axis scores and the item list into the repository to commit."""
    import gzip
    import shutil
    required = ('ranking.json', 'comparisons.jsonl', 'axes.json', 'items.json', 'ranking-history.jsonl', 'cards.json', 'jev-calls.jsonl')
    missing = [name for name in required if not (OUT / name).exists()]
    if missing:
        raise SystemExit(f'cannot save: missing {", ".join(missing)} in {OUT}')
    dest = Path(__file__).resolve().parents[1] / 'data/reading-rank'
    dest.mkdir(parents=True, exist_ok=True)
    for name in ('ranking.json', 'comparisons.jsonl', 'axes.json', 'items.json', 'ranking-history.jsonl'):
        tmp = dest / f'{name}.tmp'
        shutil.copy2(OUT / name, tmp)
        tmp.replace(dest / name)
    active_ids = {it['id'] for it in json.loads((OUT / 'items.json').read_text())}
    cards_data = json.loads((OUT / 'cards.json').read_text())
    filtered_cards = {k: v for k, v in cards_data.items() if k in active_ids}
    cards_tmp = dest / 'cards.json.tmp'
    cards_tmp.write_text(json.dumps(filtered_cards, indent=1, ensure_ascii=False))
    cards_tmp.replace(dest / 'cards.json')
    if (OUT / 'continuity.json').exists():
        cont_raw = json.loads((OUT / 'continuity.json').read_text())
        cont_raw['items'] = {k: v for k, v in cont_raw.get('items', {}).items() if k in active_ids}
        cont_raw['checked_count'] = len(cont_raw['items'])
        cont_tmp = dest / 'continuity.json.tmp'
        cont_tmp.write_text(json.dumps(cont_raw, indent=1, ensure_ascii=False))
        cont_tmp.replace(dest / 'continuity.json')
    gz_tmp = dest / 'jev-calls.jsonl.gz.tmp'
    with (OUT / 'jev-calls.jsonl').open('rb') as src, gzip.open(gz_tmp, 'wb') as gz:
        shutil.copyfileobj(src, gz)                             # every question Jev saw and every probability it gave
    gz_tmp.replace(dest / 'jev-calls.jsonl.gz')
    print(f'saved to {dest}')


def fill() -> None:
    """Rewrite the Rank cell of every ranked row, keeping cells that hold words; any other change aborts the write."""
    rank_map = {url_key(x['url']): x['rank'] for x in json.loads((OUT / 'ranking.json').read_text())['ranking']}
    lines, col, changed = READING_LIST.read_text().split('\n'), None, 0
    for i, line in enumerate(lines):
        if not line.startswith('|'):
            col = None
            continue
        cells = table_cells(line)
        if col is None:                                         # header row of a table
            names = [c.strip() for c in cells]
            col = names.index('Rank') if 'Rank' in names else -1
            continue
        if col < 0 or col >= len(cells):
            continue
        parsed = parse_first_cell(cells[0])
        if not parsed:
            continue
        if not re.fullmatch(r'\s*(#\d+)?\s*', cells[col]):        # words the owner typed, such as "Owner priority", stay
            continue
        r = rank_map.get(url_key(parsed[1]))
        new = f' #{r} ' if r else '  '
        if cells[col] != new:
            cells[col] = new
            lines[i] = '|' + '|'.join(cells) + '|'
            changed += 1
    old = READING_LIST.read_text()
    text = '\n'.join(lines)
    strip = lambda t: re.sub(r'\|\s*(#\d+)?\s*(?=\|)', '|', t)
    if strip(old) != strip(text):
        raise SystemExit('fill would change more than Rank cells; nothing written')
    tmp = READING_LIST.with_suffix('.tmp')
    tmp.write_text(text)
    tmp.replace(READING_LIST)
    print(f'{changed} Rank cells updated')


def _cli_continuity() -> None:
    args = sys.argv[2:]
    top = None
    refresh = '--refresh' in args
    if '--top' in args:
        top = int(args[args.index('--top') + 1])
    continuity(top=top, refresh=refresh)


if __name__ == '__main__':
    {'items': items, 'cards': cards, 'continuity': _cli_continuity, 'pilot': pilot, 'rank': rank, 'axes': axes,
     'insert': insert, 'save': save, 'fill': fill}[sys.argv[1]]()
