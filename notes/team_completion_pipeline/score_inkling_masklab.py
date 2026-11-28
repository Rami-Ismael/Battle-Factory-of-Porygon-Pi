#!/usr/bin/env python3
"""Score an Inkling 2 Mini Mask Lab JSONL run with bc_100.zip and compare against Ling & Diffusion v3.

Run with /tmp/vgc-pilot/.venv/bin/python. Never uses random play: verifies bc_100.zip hash
(57f5edcab415cf6c) and battles every legal candidate against the 49 distinct top-50 meta teams
on ~/vgc-data/mask_lab_matrix.sqlite (reusing exact cached team panels where already present).
"""
import argparse
import collections
import json
import math
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MASK_LAB_DATA = HERE.parent / 'Blog/visuals/mask-lab-ling/data.json'
RUNTIME = Path.home() / '.local/share/vgc-pilot-runtime'
VALIDATOR = RUNTIME / 'validator-913da36'
BENCH = RUNTIME / 'unpacked/vgc-bench-d79f9532947ac114dce1dda2456a590afcd375b2'
PRIVATE_DB = Path.home() / 'vgc-data/mask_lab_matrix.sqlite'
POLICY, BC_HASH, SEED = 1, '57f5edcab415cf6c', 20261008
STATS = ['HP', 'Atk', 'Def', 'SpA', 'SpD', 'Spe']
FAMILIES = ['stats', 'items', 'moves', 'pokemon', 'abilities', 'natures']


def to_paste(team):
    blocks = []
    for mon in team:
        lines = [mon['species'] + (f" @ {mon['item']}" if mon.get('item') else ''),
                 f"Ability: {mon['ability']}", 'Level: 50']
        spread = ' / '.join(f'{mon["statPoints"][k]} {k}' for k in STATS if mon['statPoints'].get(k))
        if spread:
            lines.append(f'EVs: {spread}')
        lines.append(f"{mon['nature']} Nature")
        lines += [f'- {move}' for move in mon['moves'] if move]
        blocks.append('\n'.join(lines))
    return '\n\n'.join(blocks) + '\n'


def wilson(k, n, z=1.96):
    if not n:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def start_servers(n):
    procs, ports = [], []
    for _ in range(n):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        log = open(f'/tmp/mask_lab_inkling_showdown_{port}.log', 'w')
        procs.append(subprocess.Popen(['node', 'pokemon-showdown', 'start', str(port), '--no-security'],
                                      cwd=VALIDATOR, stdout=log, stderr=subprocess.STDOUT))
        ports.append(port)
    for port, proc in zip(ports, procs):
        for _ in range(300):
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=.2):
                    break
            except OSError:
                if proc.poll() is not None:
                    raise RuntimeError(f'Showdown on {port} exited')
                time.sleep(.1)
        else:
            raise RuntimeError(f'Showdown on {port} did not start')
    return procs, ports


def battle_candidates(rows, servers, batch, note):
    sys.path.insert(0, '/tmp/vgc-pilot/src')
    import hps_generate
    import pool
    hps_generate.SHOWDOWN = VALIDATOR
    import matchup_db as MDB
    MDB.SHOWDOWN = VALIDATOR
    pool.REPO = str(BENCH)

    if MDB.sha256_file(MDB.POLICY_FILE) != BC_HASH:
        raise SystemExit('bc_100.zip differs from verified behaviour-cloning checkpoint')
    con = MDB.connect(PRIVATE_DB)
    validator = hps_generate.Validator()
    ids = {}
    try:
        with con:
            for r in rows:
                if r['status'] == 'legal' and r.get('team'):
                    paste = to_paste(r['team'])
                    ids[r['task_id']] = MDB.add_team(con, paste, note, validator)[0]
    finally:
        validator.close()

    if not ids:
        return {}
    marks = ','.join('?' * len(ids))
    legal_ids = {t for (t,) in con.execute(
        f'SELECT team_id FROM team WHERE legal=1 AND team_id IN ({marks})', list(ids.values()))}
    cols = MDB.set_members(con, 'top50')
    distinct_rows = sorted(legal_ids)
    print(f'{len(ids)} legal tasks -> {len(distinct_rows)} distinct legal teams vs {len(cols)} meta opponents', flush=True)

    procs, ports = start_servers(servers)
    pool.live_ports = lambda *args, **kwargs: ports
    started = time.time()
    try:
        for i in range(0, len(distinct_rows), batch):
            t0 = time.time()
            n = MDB.ensure(con, POLICY, distinct_rows[i:i + batch], cols, 1, seed=SEED, note=note)
            print(f'batch {i // batch + 1}/{-(-len(distinct_rows) // batch)}: {n} new battles in '
                  f'{time.time() - t0:.0f}s ({time.time() - started:.0f}s total)', flush=True)
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    panels = {}
    for task_id, tid in ids.items():
        if tid not in legal_ids:
            panels[task_id] = {'team_id': tid, 'score': None, 'illegal': True}
            continue
        s = MDB.score(con, POLICY, tid)
        cells = MDB.row_cells(con, POLICY, tid, cols)
        panels[task_id] = {
            'team_id': tid, 'score': s['score'], 'coverage': s['coverage'],
            'battles': s['battles'], 'se': s['se'],
            'by_opponent': {str(o): list(v) for o, v in cells.items()},
        }
    return panels


def summarize(jsonl_path, panels, out_path):
    raw_rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    transport = [r for r in raw_rows if r['status'] == 'transport']
    # Keep latest non-transport row per task_id
    by_task = {}
    for r in raw_rows:
        if r['status'] != 'transport':
            by_task[r['task_id']] = r
    rows = list(by_task.values())
    n = len(rows)
    legal = sum(r['status'] == 'legal' for r in rows)
    stages = collections.Counter(r.get('stage') for r in rows if r['status'] != 'legal')
    providers = collections.Counter(r.get('provider') for r in rows)
    finishes = collections.Counter(r.get('finish_reason') for r in rows)

    usages = [r['usage'] for r in rows if r.get('usage')]
    total_cost = sum(u.get('cost') or 0 for u in usages)
    prompt_toks = [u.get('prompt_tokens', 0) for u in usages]
    cached_toks = [(u.get('prompt_tokens_details') or {}).get('cached_tokens', 0) for u in usages]
    comp_toks = [u.get('completion_tokens', 0) for u in usages]
    reason_toks = [(u.get('completion_tokens_details') or {}).get('reasoning_tokens', 0) for u in usages]

    by_family = {}
    for fam in FAMILIES:
        sub = [r for r in rows if r['task'] == fam]
        k = sum(r['status'] == 'legal' for r in sub)
        by_family[fam] = {'n': len(sub), 'legal': k, 'rate': round(k / len(sub), 4) if sub else 0.0}

    # Compare against Mask Lab reference data (originals, random, Ling arms, diffusion v3)
    ref = json.loads(MASK_LAB_DATA.read_text())
    starts = ref['starts']
    originals = ref['originals']
    ref_results = ref['results']
    ref_tasks = {t['id']: t for t in ref['tasks']}

    def arm_metrics(arm_name):
        cond_wins, cond_orig, cond_rand, net_deltas, legal_n = [], [], [], [], 0
        for tid in by_task:
            tinfo = ref_tasks.get(tid)
            if not tinfo:
                continue
            orig_win = originals[starts[tinfo['s']]['id']]['win']
            rand_entry = ref_results[tid].get('random') or {}
            rand_win = rand_entry.get('win')
            if arm_name == 'inkling-2-mini':
                p = panels.get(tid)
                win = p['score'] if p and p.get('score') is not None else None
            else:
                e = ref_results[tid]['arms'].get(arm_name) or {}
                win = e.get('win') if e.get('ok') else None
            if win is not None:
                legal_n += 1
                cond_wins.append(win)
                cond_orig.append(win - orig_win)
                if rand_win is not None:
                    cond_rand.append(win - rand_win)
                net_deltas.append(win - orig_win)
            else:
                net_deltas.append(0.0)
        return {
            'tasks': len(by_task),
            'legal_scored': legal_n,
            'legal_rate': round(legal_n / len(by_task), 4) if by_task else 0.0,
            'cond_win_rate': round(sum(cond_wins) / len(cond_wins), 4) if cond_wins else None,
            'cond_delta_vs_orig_pp': round(100 * sum(cond_orig) / len(cond_orig), 2) if cond_orig else None,
            'cond_delta_vs_rand_pp': round(100 * sum(cond_rand) / len(cond_rand), 2) if cond_rand else None,
            'net_delta_vs_orig_pp': round(100 * sum(net_deltas) / len(net_deltas), 2) if net_deltas else None,
        }

    # Also compute paired head-to-head where BOTH Inkling and comparison arm are legal & scored
    head_to_head = {}
    for other in ('regmb@16384', 'diffusion@v3'):
        diffs = []
        for tid in by_task:
            p = panels.get(tid)
            ink_w = p['score'] if p and p.get('score') is not None else None
            e = (ref_results.get(tid) or {}).get('arms', {}).get(other) or {}
            oth_w = e.get('win') if e.get('ok') else None
            if ink_w is not None and oth_w is not None:
                diffs.append(ink_w - oth_w)
        head_to_head[f'inkling_minus_{other}'] = {
            'paired_n': len(diffs),
            'mean_diff_pp': round(100 * sum(diffs) / len(diffs), 2) if diffs else None,
        }

    summary = {
        'jsonl': str(jsonl_path),
        'tasks_evaluated': n,
        'legal': legal,
        'legal_rate': round(legal / n, 4) if n else 0.0,
        'legal_ci95': wilson(legal, n),
        'transport_errors': len(transport),
        'failure_stages': dict(stages),
        'providers': dict(providers),
        'finish_reasons': dict(finishes),
        'cost_usd': round(total_cost, 6),
        'mean_prompt_tokens': round(sum(prompt_toks) / max(1, len(prompt_toks))),
        'mean_cached_tokens': round(sum(cached_toks) / max(1, len(cached_toks))),
        'cache_hit_rate': round(sum(cached_toks) / max(1, sum(prompt_toks)), 4),
        'mean_completion_tokens': round(sum(comp_toks) / max(1, len(comp_toks))),
        'mean_reasoning_tokens': round(sum(reason_toks) / max(1, len(reason_toks))),
        'mean_seconds': round(sum(r.get('seconds', 0) for r in rows) / max(1, n), 1),
        'by_family': by_family,
        'comparison': {
            arm: arm_metrics(arm)
            for arm in ('inkling-2-mini', 'regmb@16384', 'baseline@16384', 'baseline@4096', 'diffusion@v3')
        },
        'head_to_head': head_to_head,
    }
    out_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jsonl', type=Path, required=True)
    ap.add_argument('--servers', type=int, default=4)
    ap.add_argument('--batch', type=int, default=24)
    ap.add_argument('--skip-battles', action='store_true')
    ap.add_argument('--note', default='llm-completion:maskLab:inkling-2-mini')
    a = ap.parse_args()

    raw_rows = [json.loads(line) for line in a.jsonl.read_text().splitlines() if line.strip()]
    by_task = {}
    for r in raw_rows:
        if r['status'] != 'transport':
            by_task[r['task_id']] = r
    rows = list(by_task.values())

    panels_path = a.jsonl.with_name(a.jsonl.stem + '.panels.json')
    if a.skip_battles:
        panels = json.loads(panels_path.read_text()) if panels_path.exists() else {}
    else:
        panels = battle_candidates(rows, a.servers, a.batch, a.note)
        panels_path.write_text(json.dumps(panels, indent=1) + '\n')

    summarize(a.jsonl, panels, a.jsonl.with_name(a.jsonl.stem + '.summary.json'))


if __name__ == '__main__':
    main()
