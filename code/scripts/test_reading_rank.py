"""Unit tests for reading_rank.py parser, rank-leakage guard, staging, brief checks, and export."""
import gzip
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jev_client
import reading_rank as rr


SAMPLE_MD = """# Reading List

## Section A

| Paper | Year | Citations | Rank | Venue and details | Notes |
| --- | --- | --- | --- | --- | --- |
| [Alpha Paper](https://arxiv.org/abs/2501.00001) | 2025 | 10 | #1 | ICML 2025 | note a |
| 🔒 [Beta Paper](https://arxiv.org/abs/2501.00002) and [[Beta Note\\|Beta Alias]] | 2025 | 5 | #42 | NeurIPS 2025 | note b |
| [[Gamma Note\\|Gamma Title]] | 2026 |  | #7 | Vault note |  |
| [Bad Link](Ahttps://arxiv.org/abs/2501.00003) | 2026 | 1 |  | Broken |  |

## Section B

| Book | Rank | Authors |
| --- | --- | --- |
| [Delta Book](https://example.com/delta) | #99 | Author D |
"""


class FakeChooser:
    def __init__(self, log: Path) -> None:
        self.log = log
        self.usage = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0}
        self.seen_states: list[dict] = []
        self.seen_questions: list[dict] = []

    def choose(self, state: dict, questions: dict) -> dict:
        self.usage['calls'] += 1
        self.seen_states.append(state)
        self.seen_questions.append(questions)
        out = {}
        for name, q in questions.items():
            if q['type'] == 'score':
                out[name] = {'choice': '2', 'confidence': 0.8, 'probabilities': {'2': 0.8}, 'score': 2.0}
            else:
                a_text, b_text = q['criteria']['A'], q['criteria']['B']
                p_a = 0.8 if a_text < b_text else 0.2
                out[name] = {'choice': 'A' if p_a >= 0.5 else 'B', 'confidence': max(p_a, 1 - p_a),
                             'probabilities': {'A': p_a, 'B': 1 - p_a}}
        return out

    def dollars(self) -> float:
        return 0.001 * self.usage['calls']


class ReadingRankTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.md = self.root / 'Reading List.md'
        self.md.write_text(SAMPLE_MD)
        self.out = self.root / 'out'
        self.out.mkdir()
        self.patches = [
            mock.patch.object(rr, 'READING_LIST', self.md),
            mock.patch.object(rr, 'OUT', self.out),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_items_excludes_rank_column_and_handles_escaped_pipes(self) -> None:
        rr.items()
        its = json.loads((self.out / 'items.json').read_text())
        self.assertEqual([it['title'] for it in its], ['Alpha Paper', 'Beta Paper', 'Gamma Title', 'Delta Book'])
        for it in its:
            self.assertNotRegex(it['details'], r'#\d+', f"Rank leaked into details: {it}")
        beta = next(it for it in its if it['title'] == 'Beta Paper')
        self.assertNotIn('Beta Alias', beta['details'])
        self.assertIn('NeurIPS 2025', beta['details'])

    def test_fill_uses_same_parser_as_items(self) -> None:
        rr.items()
        its = json.loads((self.out / 'items.json').read_text())
        ranking = [dict(rank=i + 1, of=len(its), top_percent=25.0 * (i + 1), theta=1.0 - i,
                        comparisons=2, id=it['id'], title=it['title'], url=it['url'], section=it['section'])
                   for i, it in enumerate(its)]
        (self.out / 'ranking.json').write_text(json.dumps(dict(brief=rr.BRIEF, ranking=ranking)))
        rr.fill()
        text = self.md.read_text()
        self.assertIn('| [Alpha Paper](https://arxiv.org/abs/2501.00001) | 2025 | 10 | #1 |', text)
        self.assertIn('| 🔒 [Beta Paper](https://arxiv.org/abs/2501.00002) and [[Beta Note\\|Beta Alias]] | 2025 | 5 | #2 |', text)
        self.assertIn('| [[Gamma Note\\|Gamma Title]] | 2026 |  | #3 |', text)
        self.assertIn('| [Delta Book](https://example.com/delta) | #4 |', text)

    def test_rank_stages_fresh_comparisons_and_does_not_mix_stale_log(self) -> None:
        (self.out / 'comparisons.jsonl').write_text(json.dumps(dict(a='removed_id', b='other_id', p_forward=0.9, p_reversed_b=0.1, p_a=0.9)) + '\n')
        rr.items()
        its = json.loads((self.out / 'items.json').read_text())
        (self.out / 'cards.json').write_text(json.dumps({it['id']: {'text': f"summary for {it['title']}", 'source': 'test'} for it in its}))
        with mock.patch.object(rr, 'cards', lambda: None), mock.patch.object(jev_client, 'JevChooser', FakeChooser):
            rr.rank()
        comps = [json.loads(line) for line in (self.out / 'comparisons.jsonl').read_text().splitlines()]
        active = {it['id'] for it in its}
        self.assertTrue(comps)
        self.assertTrue(all(c['a'] in active and c['b'] in active for c in comps))
        ranking = json.loads((self.out / 'ranking.json').read_text())
        self.assertEqual(ranking['items'], 4)
        self.assertEqual(ranking['judgments'], len(comps))
        hist = [json.loads(line) for line in (self.out / 'ranking-history.jsonl').read_text().splitlines()]
        self.assertTrue(hist[-1]['full_rerank'])
        self.assertIn('within_10_of_merge_order', hist[-1])
        self.assertEqual(hist[-1]['inserted'], {})
        self.assertEqual(hist[-1]['removed'], [])

    def test_insert_aborts_when_brief_changed(self) -> None:
        (self.out / 'ranking.json').write_text(json.dumps(dict(brief='old brief', ranking=[])))
        with self.assertRaises(SystemExit) as ctx:
            rr.insert()
        self.assertIn('BRIEF changed', str(ctx.exception))

    def test_s2_abstracts_handles_url_error(self) -> None:
        with mock.patch('urllib.request.urlopen', side_effect=urllib.error.URLError('timeout')):
            self.assertEqual(rr.s2_abstracts(['DOI:10.1000/test']), {})

    def test_save_requires_all_artifacts_and_filters_stale_cards(self) -> None:
        with self.assertRaises(SystemExit):
            rr.save()
        rr.items()
        its = json.loads((self.out / 'items.json').read_text())
        cards = {it['id']: {'text': 'ok', 'source': 'test'} for it in its}
        cards['stale_removed_id'] = {'text': 'stale', 'source': 'test'}
        (self.out / 'cards.json').write_text(json.dumps(cards))
        (self.out / 'ranking.json').write_text(json.dumps({'ranking': []}))
        (self.out / 'comparisons.jsonl').write_text('')
        (self.out / 'axes.json').write_text(json.dumps({'scores': {}}))
        (self.out / 'ranking-history.jsonl').write_text('')
        (self.out / 'jev-calls.jsonl').write_text('{"ok": true}\n')

        fake_script = self.root / 'repo/scripts/reading_rank.py'
        fake_script.parent.mkdir(parents=True)
        with mock.patch.object(rr, '__file__', str(fake_script)):
            rr.save()
        dest = self.root / 'repo/data/reading-rank'
        exported_cards = json.loads((dest / 'cards.json').read_text())
        self.assertNotIn('stale_removed_id', exported_cards)
        self.assertEqual(set(exported_cards), {it['id'] for it in its})
        with gzip.open(dest / 'jev-calls.jsonl.gz', 'rt') as f:
            self.assertEqual(json.loads(f.read()), {'ok': True})

    def test_jev_client_logs_project_and_criteria_hashes(self) -> None:
        log = self.out / 'jev-calls.jsonl'
        c = jev_client.JevChooser.__new__(jev_client.JevChooser)
        c.log = log
        c._write({'asking_about': 'reading-list ranking', 'project': 'brief text', 'run_id': 'rank-test'},
                 {'p0': {'type': 'choice', 'instructions': 'Which?', 'criteria': {'A': 'Card A', 'B': 'Card B'}}},
                 {'p0': {'choice': 'A', 'confidence': 0.8, 'probabilities': {'A': 0.8, 'B': 0.2}}},
                 'jev-latest', {}, 0.1)
        rec = json.loads(log.read_text().splitlines()[0])
        self.assertEqual(rec['run_id'], 'rank-test')
        self.assertIn('project_sha1', rec)
        self.assertEqual(set(rec['questions']['p0']['criteria_sha1']), {'A', 'B'})


if __name__ == '__main__':
    unittest.main()
