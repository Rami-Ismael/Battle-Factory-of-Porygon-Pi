"""Rank the Reading List by relative importance (issue #301; method in research/ranking-a-long-list.md).

Every item is placed against the whole list by pairwise comparisons, each asked in both orders, judged by Jev
through jev_client.JevChooser. The ranking lives in ~/vgc-data/reading-rank/; only `fill` writes to the vault, and only
the Rank cells of Papers/Reading List.md.

    python scripts/reading_rank.py items      parse Papers/Reading List.md into items.json
    python scripts/reading_rank.py cards      fetch an abstract or post text per item into cards.json (cached)
    python scripts/reading_rank.py pilot      30 random pairs in both orders: order agreement and cost
    python scripts/reading_rank.py rank       stable merge sort of every item, then one Bradley-Terry fit -> ranking.json
    python scripts/reading_rank.py axes       each item scored 0 to 4 on the decision matrix's two axes (#260) -> axes.json
    python scripts/reading_rank.py insert     daily: binary-search each new Reading List item into the ranking, refit, rewrite
    python scripts/reading_rank.py save       copy the ranking and its comparison log into code/data/reading-rank/ to commit
    python scripts/reading_rank.py fill       write each item's current rank (#r) into the Reading List's Rank column
"""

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
    'Two generators are tested: an 84-field discrete diffusion model (absorbing mask and uniform noise variants) '
    'conditioned on an asked win rate, and pretrained masked text diffusion language models (such as DiffuGPT and '
    'Inkling 2 Mini) adapted with LoRA fine-tuning, in-place masked completion, and DSPy prompt optimization. '
    'An offline search-based battle bot (Foul Play in Rust) plus a ridge matchup predictor with uncertainty labels '
    'candidates, with deep re-battling to measure flip rate and ranking noise. Hard VGC legality rules are already '
    'handled by exact lookup tables and the Showdown validator, so constrained decoding is not the main bottleneck. '
    'Open problems: getting real battle win rate to follow the ask without exploiting surrogate errors, keeping '
    'proposed teams diverse and novel under guidance, masking and remasking schedules, guidance strength, evaluating '
    'and labeling candidates under noisy battles, fine-tuning and prompting text diffusion models for black-box '
    'optimization, and planning which readings to tackle next. The reader learns by working problems and prefers '
    'blogs before papers. '
    'Rank closest to the search itself first: building teams or decks in games, black-box optimization that finds '
    'strong candidates beyond the training data, novelty and diversity of what a generator proposes, and judging, '
    'battling or evaluating candidates under noise. Discrete and text diffusion technique ranks next when it changes '
    'ask-conditioned steering, remasking or masking schedules, or fine-tuning and prompting for optimization; '
    'constrained decoding, general machine-learning theory, personal index notes and workflow advice rank below both '
    '(owner picks: 2026-11-11 Q-DeckRec and Verifier-Constrained Flow Expansion over diffusion-guidance papers; '
    '2026-11-29 team/deck search and black-box optimization over Constrained Discrete Diffusion). '
    'Judge each option on two things: after its abstract, does it have a future for the counter-team search; and while '
    'reading, how much of it would be new to someone who already knows masked and uniform discrete diffusion, '
    'classifier-free guidance, quality diversity and black-box optimisation.'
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
    for pat in (r'<meta[^>]+(?:name|property)=["\'](?:og:description|description|citation_abstract)["\'][^>]+content=["\']([^"\']+)',
                r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:name|property)=["\'](?:og:description|description)["\']'):
        m = re.search(pat, doc, re.I)
        if m and len(m.group(1)) > 60:
            return html.unescape(m.group(1))
    doc = re.sub(r'<(script|style|nav|header|footer|aside|form|noscript)\b.*?</\1>', ' ', doc, flags=re.S | re.I)
    body = (re.search(r'<article\b.*?</article>', doc, re.S | re.I) or re.search(r'<main\b.*?</main>', doc, re.S | re.I))
    paras = [re.sub(r'<[^>]+>', '', p) for p in re.findall(r'<p[^>]*>(.*?)</p>', body.group(0) if body else doc, re.S | re.I)]
    return html.unescape(' '.join(' '.join(p.split()) for p in paras if len(p.split()) >= 15))[:CARD_CHARS]


def cards() -> None:
    its = json.loads((OUT / 'items.json').read_text())
    path = OUT / 'cards.json'
    have = json.loads(path.read_text()) if path.exists() else {}
    todo = [it for it in its if it['id'] not in have or not have[it['id']].get('text')]
    ids = {it['id']: arxiv_id(it['url']) for it in todo}
    try:
        abstracts = arxiv_abstracts(sorted({a for a in ids.values() if a}))
    except (OSError, ET.ParseError) as err:                    # arXiv down: each item falls back to its page
        print(f'arXiv unavailable ({type(err).__name__}); using pages')
        abstracts = {}
    s2 = {it['id']: s2_id(it['url']) for it in todo if not ids[it['id']]}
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


def card(it: dict, c: dict) -> str:
    body = c.get('text') or '(no abstract: judge from the title and details)'
    return f"{it['title']}. Shelf: {it['section']}. {('Details: ' + it['details'] + '. ') if it['details'] else ''}Summary: {body}"


def ask(chooser, pairs: list[tuple[dict, dict]], cs: dict, run_id: str | None = None) -> list[float]:
    """P(first item preferred) per pair, from one Jev request holding every pair as its own question."""
    questions = {f'p{i}': {'type': 'choice', 'instructions': QUESTION,
                           'criteria': {'A': card(a, cs[a['id']]), 'B': card(b, cs[b['id']])}} for i, (a, b) in enumerate(pairs)}
    state = {'asking_about': 'reading-list ranking', 'project': BRIEF}
    if run_id:
        state['run_id'] = run_id
    answers = chooser.choose(state, questions)
    return [answers[f'p{i}']['probabilities'].get('A', 0.0) for i in range(len(pairs))]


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


def judge(chooser, pairs: list[tuple[dict, dict]], cs: dict, log, run_id: str | None = None) -> list[float]:
    """P(first preferred) per pair, averaged over both orders; every judgment appended to log."""
    out = []
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i + BATCH]
        f = ask(chooser, chunk, cs, run_id=run_id)
        r = ask(chooser, [(b, a) for a, b in chunk], cs, run_id=run_id)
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
                ps = judge(chooser, [(m[0][m[2]], m[1][m[3]]) for m in live], cs, log, run_id=run_id)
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
    run_id = f"axes-{time.strftime('%Y%m%d-%H%M%S')}"
    chooser = jev_client.JevChooser(OUT / 'jev-calls.jsonl')
    out = score_axes(chooser, its, cs, run_id=run_id)
    tmp = OUT / 'axes.json.tmp'
    tmp.write_text(json.dumps(dict(run_id=run_id, updated=time.strftime('%Y-%m-%d %H:%M'),
                                   axes={k: dict(question=q, levels=l) for k, (q, l) in AXES.items()},
                                   calls=chooser.usage['calls'], dollars=chooser.dollars(), scores=out), indent=1))
    tmp.replace(OUT / 'axes.json')
    print(f'{len(out)} items scored, {chooser.usage["calls"]} calls, ${chooser.dollars():.3f}')


def score_axes(chooser, its: list[dict], cs: dict, run_id: str | None = None) -> dict:
    out = {}
    for i in range(0, len(its), 20):
        chunk = its[i:i + 20]
        qs = {f'{ax}_{it["id"]}': {'type': 'score', 'instructions': f'{q} Item: {card(it, cs[it["id"]])}',
                                   'criteria': {str(n): lv for n, lv in enumerate(levels)}}
              for it in chunk for ax, (q, levels) in AXES.items()}
        state = {'asking_about': 'reading-list decision matrix', 'project': BRIEF}
        if run_id:
            state['run_id'] = run_id
        ans = chooser.choose(state, qs)
        for it in chunk:
            out[it['id']] = {ax: float(ans[f'{ax}_{it["id"]}']['score']) for ax in AXES}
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
          existing: list[dict], run_id: str | None = None) -> list[str]:
    """Binary-search every new item into order in lockstep, then judge each against its two new neighbours."""
    lo, hi = {k: 0 for k in new}, {k: len(order) for k in new}
    while any(lo[k] < hi[k] for k in new):
        live = [k for k in new if lo[k] < hi[k]]
        mids = {k: (lo[k] + hi[k]) // 2 for k in live}
        for k, p in zip(live, judge(chooser, [(its[k], its[order[mids[k]]]) for k in live], cs, staged, run_id=run_id)):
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
        judge(chooser, nb, cs, staged, run_id=run_id)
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
    order = [x['id'] for x in old['ranking'] if x['id'] in its]
    removed = [x['id'] for x in old['ranking'] if x['id'] not in its]
    new = [k for k in its if k not in set(order)]
    existing_comps = [json.loads(line) for line in (OUT / 'comparisons.jsonl').read_text().splitlines()] if (OUT / 'comparisons.jsonl').exists() else []
    staged: list[dict] = []
    run_id = f"insert-{time.strftime('%Y%m%d-%H%M%S')}"
    chooser = jev_client.JevChooser(OUT / 'jev-calls.jsonl')
    placed = place(chooser, its, cs, order, new, staged, existing_comps, run_id=run_id) if new else order[:]
    judge(chooser, audit_pairs(placed, its, existing_comps + staged), cs, staged, run_id=run_id)
    ax = json.loads((OUT / 'axes.json').read_text())
    if new:
        calls_before, dollars_before = chooser.usage['calls'], chooser.dollars()
        ax['scores'].update(score_axes(chooser, [its[k] for k in new], cs, run_id=run_id))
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
    gz_tmp = dest / 'jev-calls.jsonl.gz.tmp'
    with (OUT / 'jev-calls.jsonl').open('rb') as src, gzip.open(gz_tmp, 'wb') as gz:
        shutil.copyfileobj(src, gz)                             # every question Jev saw and every probability it gave
    gz_tmp.replace(dest / 'jev-calls.jsonl.gz')
    print(f'saved to {dest}')


def fill() -> None:
    """Rewrite the Rank cell of every ranked row; any other change to the file aborts the write."""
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


if __name__ == '__main__':
    {'items': items, 'cards': cards, 'pilot': pilot, 'rank': rank, 'axes': axes, 'insert': insert, 'save': save, 'fill': fill}[sys.argv[1]]()
