"""Label matchup-database cells with our Rust Regulation M-B doubles search engine (issue #418).

A drop-in battle runner for matchup_db.ensure and matchup_db.score_pastes. Both sides play the
same Rust search policy (code/rust/poke-engine-doubles, driven by src/foul_play_doubles_runner.cjs)
on the pinned Showdown runtime, so a cell's win rate is a property of the two teams, not of a
behaviour-cloning checkpoint. The labeler (#417, defaults updated in #712 after #653 and #710) is Foul Play deterministic argmax
(`rust_foulplay_det`, 10,000 turn iterations, leads-first Team Preview 2,500 + 500, lazy node expansion,
early stop, 1 sample); UCT with random playouts (`rust_uct_rollout`) is the other finalist from PR #415
and stays available.

Cells land under their own policy row (get_rust_policy): the policy name, iterations and samples,
and SHA-256 hashes of the engine binary, regmb-dex.json, the Stat Points dataset and the agent
JavaScript, with the Showdown runtime's content hash as the simulator. The behaviour-cloning rows
(policy_id 1-8) never receive these battles, and matchup_db refuses to give a Rust policy to any
other runner.

Game g of a cell (lo, hi) is fixed by (seed, lo, hi, g): lo plays p1 on even g and p2 on odd g,
both teams' slots are shuffled with a generator seeded from that tuple, and the Showdown and search
seeds come from the same hash. g is reserved per cell in table rust_next_game before battles start,
so a top-up plays new games and an index is never reused, even after a failed or killed game.

Finished battles reach the database every `flush_every` battles (matchup_db.record), so a killed
job loses at most that many; rerunning ensure plays only the deficit.

    python src/matchup_db.py --labeler rust_foulplay_det ensure --rows 12,13 --cols top50 --per-cell 2
"""
import asyncio, hashlib, json, os, random, shutil, sys, time, uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(HERE))
import regulations
from slot_order import MODE as SLOT_ORDER, POLICY_TAG, shuffle_paste

POLICIES = ("rust_foulplay_det", "rust_uct_rollout")
DEFAULT_POLICY = "rust_foulplay_det"            # #417: the labeler
REFEREES = ("node", "showdown-rs")
DEFAULT_REFEREE = "node"
REGMB_FORMAT = "gen9championsvgc2026regmb"
REGF_FORMAT = "gen9vgc2024regf"
BIN = Path(os.environ.get("RUST_ENGINE_BIN", CODE / "rust/poke-engine-doubles/target/release/poke-engine-doubles"))
REFEREE_BIN = Path(os.environ.get("RUST_REFEREE_BIN", CODE / "rust/rust-battle-runner/target/release/rust-battle-runner"))
DEX = Path(os.environ.get("REGMB_DEX", CODE / "data/regmb-dex.json"))
REGF_DEX = Path(os.environ.get("REGF_DEX", CODE / "data/regf-dex.json"))
SPREADS = CODE / "data/foul-play-doubles-spreads.json"
REGF_SPREADS = CODE / "data/foul-play-doubles-regf-spreads.json"
RUNNER_JS = HERE / "foul_play_doubles_runner.cjs"
AGENT_SOURCE = HERE / "foul_play_doubles.cjs"      # the Agent class that writes each engine search request
AGENT_JS = (AGENT_SOURCE, RUNNER_JS, HERE / "rust_engine_client.cjs")
RUNTIME = Path(os.environ.get("SHOWDOWN_RUNTIME", Path.home() / "vgc-data/battle-evaluations/runtime"))
EVIDENCE = Path(os.environ.get("RUST_MATCHUP_EVIDENCE", Path.home() / "vgc-data/rust-matchup"))


def format_defaults(format_id):
    if format_id == REGF_FORMAT:
        return {"dex": REGF_DEX, "spreads": REGF_SPREADS, "check_spreads": True}
    reg = regulations.by_format(format_id)
    if reg:
        return {"dex": reg["dex"], "spreads": reg["spreads"], "check_spreads": True}
    if format_id != REGMB_FORMAT:
        raise ValueError(f"no dex or spreads for {format_id!r}: add it to {regulations.REGISTRY.name} and build it with "
                         "build_regf_matchup_db.py --regulation")
    return {"dex": DEX, "spreads": SPREADS, "check_spreads": True}


class RustRunnerError(RuntimeError):
    """A battle failed (engine missing or crashed, runner exited, timeout). Finished battles are recorded first."""


# ---------------------------------------------------------------- provenance
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def sha256_files(paths, root=None):
    h = hashlib.sha256()
    for p in paths:
        h.update(str(Path(p).relative_to(root) if root else Path(p).name).encode() + b"\0")
        h.update(sha256_file(p).encode())
    return h.hexdigest()


RUNTIME_PARTS = ("dist/sim", "dist/data", "dist/config", "dist/lib")   # dist/config/formats.js holds the Reg M-B rules


def runtime_hash(runtime=None):
    """Content hash of the Showdown runtime that referees: package.json and every file under RUNTIME_PARTS."""
    runtime = Path(runtime or RUNTIME)
    dist = sorted(p for sub in RUNTIME_PARTS for p in (runtime / sub).rglob("*") if p.is_file())
    return sha256_files([runtime / "package.json", *dist], root=runtime)


def provenance(bin=None, dex=None, spreads=None, runtime=None, format_id=None, referee=DEFAULT_REFEREE):
    if referee not in REFEREES:
        raise ValueError(f"referee must be one of {REFEREES}, not {referee!r}")
    defs = format_defaults(format_id or REGMB_FORMAT)
    dex = dex or defs["dex"]
    spreads = spreads or defs["spreads"]
    if referee == "showdown-rs":
        bin = bin or REFEREE_BIN
        for p, what in ((bin, "Rust referee binary (python3 code/scripts/build_engine.py --referee)"),
                        (dex, f"regulation dex JSON ({Path(dex).name})"),
                        (spreads, f"spreads dataset ({Path(spreads).name})")):
            if not Path(p).exists(): raise FileNotFoundError(f"{what} not found: {p}")
        bin_sha = sha256_file(bin)
        return {"engine": bin_sha, "dex": sha256_file(dex), "spreads": sha256_file(spreads),
                "agent": "showdown-core", "runtime": bin_sha}
    bin = bin or BIN
    runtime = runtime or RUNTIME
    for p, what in ((bin, "Rust engine binary (python3 code/scripts/build_engine.py)"),
                    (dex, f"regulation dex JSON ({Path(dex).name})"),
                    (spreads, f"spreads dataset ({Path(spreads).name})"),
                    (runtime, "Showdown runtime")):
        if not Path(p).exists(): raise FileNotFoundError(f"{what} not found: {p}")
    return {"engine": sha256_file(bin), "dex": sha256_file(dex), "spreads": sha256_file(spreads),
            "agent": sha256_files(AGENT_JS), "runtime": runtime_hash(runtime)}


# Team Preview and turn-search options (issue #653, defaults adopted in #712 after #710), as
# foul_play_doubles_battles.side_budget checks them. Early stop is sent automatically by
# foul_play_doubles.cjs whenever iterations > 0 and samples == 1 (PR #651).
DEFAULT_ITERATIONS = 10000
DEFAULT_PREVIEW_LEADS_FIRST = True
DEFAULT_LAZY_EXPAND = True
LEADS_FIRST_POLICIES = ("rust_foulplay_det",)        # of POLICIES, the one whose Team Preview runs leads-first
PREVIEW_LEAD_ITERS, PREVIEW_BACK_ITERS = 2500, 500   # the engine's defaults (search.rs)
PREVIEW_STAGE_ITERS_MAX = 1_000_000                  # the engine's per-stage cap


def resolve_search_options(policy_name, preview_iterations=None, preview_leads_first=None,
                           preview_lead_iters=None, preview_back_iters=None, lazy_expand=None):
    """Fill in the verified #712 defaults for unset (None) search options without breaking explicit overrides:
    leads-first Team Preview defaults on only for policies that support it when preview_iterations is unset;
    lazy_expand defaults on; passing False reproduces legacy eager runs."""
    if preview_leads_first is None:
        preview_leads_first = (DEFAULT_PREVIEW_LEADS_FIRST
                               and preview_iterations is None
                               and policy_name in LEADS_FIRST_POLICIES)
    if lazy_expand is None:
        lazy_expand = DEFAULT_LAZY_EXPAND
    return {
        "preview_iterations": preview_iterations,
        "preview_leads_first": bool(preview_leads_first),
        "preview_lead_iters": preview_lead_iters,
        "preview_back_iters": preview_back_iters,
        "lazy_expand": bool(lazy_expand),
    }


def check_search_options(policy_name, preview_iterations, preview_leads_first, preview_lead_iters, preview_back_iters):
    """Raise ValueError on a combination the agent or engine would not run as asked."""
    if preview_leads_first and preview_iterations is not None:
        raise ValueError("preview_iterations and preview_leads_first both set: leads-first Team Preview runs a "
                         "fixed preview_lead_iters + preview_back_iters budget and ignores the iterations")
    if not preview_leads_first and (preview_lead_iters is not None or preview_back_iters is not None):
        raise ValueError("preview_lead_iters / preview_back_iters need preview_leads_first")
    if preview_leads_first and policy_name not in LEADS_FIRST_POLICIES:
        raise ValueError(f"preview_leads_first needs one of {LEADS_FIRST_POLICIES}; the policy is {policy_name!r}")
    if preview_iterations is not None and preview_iterations <= 0:
        raise ValueError(f"preview_iterations must be positive, got {preview_iterations}")
    for name, value in (("preview_lead_iters", preview_lead_iters), ("preview_back_iters", preview_back_iters)):
        if value is not None and not 0 < value <= PREVIEW_STAGE_ITERS_MAX:
            raise ValueError(f"{name} must be in 1..{PREVIEW_STAGE_ITERS_MAX}, got {value}")


LAZY_EXPAND_FIELD = "lazyExpand"     # the search request field (PR #660); agent and engine both name it


def check_agent_reads_lazy_expand():
    """Raise ValueError unless the agent source the node workers run passes lazyExpand to the engine. Without
    it the battles would play today's search under a row that claims lazy expansion. Read at each call, so the
    check passes as soon as the merged source is on disk."""
    if LAZY_EXPAND_FIELD not in Path(AGENT_SOURCE).read_text():
        raise ValueError(f"lazy_expand is on, but {AGENT_SOURCE} never sends {LAZY_EXPAND_FIELD}: this agent "
                         f"would play today's search under a lazy-expansion policy row (support arrives with PR #660)")


def check_engine_reads_lazy_expand(engine_binary, referee=DEFAULT_REFEREE):
    """Raise ValueError unless the engine binary holds the lazyExpand request field name (serde keeps it as a
    string in the binary; an engine built without PR #660 has none and silently ignores the field)."""
    if LAZY_EXPAND_FIELD.encode() not in Path(engine_binary).read_bytes():
        build_cmd = ("python3 code/scripts/build_engine.py --referee"
                     if referee == "showdown-rs" else "python3 code/scripts/build_engine.py")
        raise ValueError(f"lazy_expand is on, but the engine {engine_binary} does not read {LAZY_EXPAND_FIELD}: "
                         f"rebuild it from a source with PR #660 ({build_cmd})")


def search_options(policy_name, iterations, preview_iterations=None, preview_leads_first=False,
                   preview_lead_iters=None, preview_back_iters=None, lazy_expand=False, check_agent=True):
    """Checked search options with the engine defaults filled in: {"spec": extra agent keys,
    "row": [(key, value)] for the policy row and note}. Leads-first budgets left unset take the
    engine's 2,500 + 500 and are written out, so unset and explicit defaults share one row and no two
    different budgets do. Preview iterations equal to the turn iterations are the agent's own default,
    so they leave the row as today's. Nothing set: both empty."""
    check_search_options(policy_name, preview_iterations, preview_leads_first, preview_lead_iters, preview_back_iters)
    spec, row = {}, []
    if preview_leads_first:
        lead = PREVIEW_LEAD_ITERS if preview_lead_iters is None else preview_lead_iters
        back = PREVIEW_BACK_ITERS if preview_back_iters is None else preview_back_iters
        spec.update(previewLeadsFirst=True, previewLeadIters=lead, previewBackIters=back)
        row += [("preview", "leadsfirst"), ("lead", lead), ("back", back)]
    elif preview_iterations is not None:
        spec["previewIterations"] = preview_iterations
        if preview_iterations != iterations:
            row.append(("preview_iterations", preview_iterations))
    if lazy_expand:
        if check_agent: check_agent_reads_lazy_expand()
        spec[LAZY_EXPAND_FIELD] = True
        row.append(("lazy_expand", 1))
    return {"spec": spec, "row": row}


def policy_strings(policy_name, iterations, samples, prov, referee=DEFAULT_REFEREE, **options):
    """(row_policy, simulator). options: search_options keywords; each one set appends :key=value."""
    if referee not in REFEREES:
        raise ValueError(f"referee must be one of {REFEREES}, not {referee!r}")
    is_rust_ref = referee == "showdown-rs"
    agent_tag = "showdown-core" if is_rust_ref else prov["agent"][:16]
    sim_prefix = "showdown-core" if is_rust_ref else "showdown-runtime"
    row = (f"{policy_name}:iterations={iterations}:samples={samples}:engine={prov['engine'][:16]}"
           f":dex={prov['dex'][:16]}:spreads={prov['spreads'][:16]}:agent={agent_tag}{POLICY_TAG}")
    row += "".join(f":{key}={value}" for key, value in
                   search_options(policy_name, iterations, check_agent=not is_rust_ref, **options)["row"])
    return row, f"{sim_prefix}:{prov['runtime']}"


def get_rust_policy(con, policy_name=DEFAULT_POLICY, iterations=DEFAULT_ITERATIONS, samples=1, slot_order=SLOT_ORDER,
                    prov=None, format_id=None, preview_iterations=None, preview_leads_first=None,
                    preview_lead_iters=None, preview_back_iters=None, lazy_expand=None, referee=DEFAULT_REFEREE):
    """The policy_id of one Rust search configuration, registered on first use. Distinct from every
    behaviour-cloning row: row_policy names the search and hashes its inputs. Raises on a slot order
    other than shuffled, the only order matchup cells take (src/slot_order.py). Search options default
    to the verified #712 settings (10,000 turn iterations, leads-first Team Preview 2,500 + 500, lazy
    expansion); pass explicit values (e.g. iterations=30000, preview_leads_first=False, lazy_expand=False)
    to reproduce historical policies."""
    if policy_name not in POLICIES: raise ValueError(f"policy must be one of {POLICIES}, not {policy_name!r}")
    if referee not in REFEREES: raise ValueError(f"referee must be one of {REFEREES}, not {referee!r}")
    if slot_order != "shuffled":
        raise ValueError(f"Rust policies are battled with shuffled slots only, not {slot_order!r}")
    if iterations <= 0 or samples <= 0: raise ValueError("iterations and samples must be positive")
    options = resolve_search_options(policy_name, preview_iterations=preview_iterations,
                                     preview_leads_first=preview_leads_first, preview_lead_iters=preview_lead_iters,
                                     preview_back_iters=preview_back_iters, lazy_expand=lazy_expand)
    import matchup_db as M
    db_fmt = M.db_format(con)
    fmt = format_id or db_fmt
    if fmt != db_fmt:
        raise ValueError(f"Rust policy format {fmt!r} does not match database format {db_fmt!r}; refusing to mix regulations")
    prov = prov or provenance(format_id=fmt, referee=referee)
    opts_row = search_options(policy_name, iterations, check_agent=(referee != "showdown-rs"), **options)["row"]
    row, sim = policy_strings(policy_name, iterations, samples, prov, referee=referee, **options)
    meta = {"labeler": policy_name, "iterations": iterations, "samples": samples, "sha256": prov}
    if referee != DEFAULT_REFEREE:
        meta["referee"] = referee
    if fmt == REGMB_FORMAT:
        meta["issue"] = 418
    else:
        meta["format"] = fmt
    meta.update(opts_row)
    note = json.dumps(meta)
    pid = M.get_policy(con, row, row, sim, note, format_id=fmt)
    got = con.execute("SELECT row_policy, col_policy FROM policy WHERE policy_id=?", (pid,)).fetchone()
    if got != (row, row): raise RuntimeError(f"policy {pid} is {got}, not the Rust policy {row}")
    return pid


# ---------------------------------------------------------------- games
def game_seed(seed, lo, hi, g):
    """(battle seed, shuffle seed) for game g of cell (lo, hi)."""
    h = hashlib.sha256(f"{seed}:{lo}:{hi}:{g}".encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF, int(h[8:24], 16)


NEXT_GAME = """CREATE TABLE IF NOT EXISTS rust_next_game (  -- first unplayed game index per Rust cell (rust_matchup_runner)
  policy_id INTEGER NOT NULL, lo INTEGER NOT NULL, hi INTEGER NOT NULL, next_game INTEGER NOT NULL,
  PRIMARY KEY (policy_id, lo, hi)) WITHOUT ROWID"""


def cell_counts(jobs):
    """{(lo, hi): games asked for} over a job list."""
    counts = {}
    for j in jobs:
        for c in j["schedule"]:
            key = tuple(sorted((j["row"], c))); counts[key] = counts.get(key, 0) + 1
    return counts


def claim_games(con, policy_id, counts):
    """Reserve each cell's game indices before any battle starts; returns {(lo, hi): first index}.
    A cell's next index never falls back, so a game that failed, or was still running when a job died,
    is skipped rather than its index handed to a later game whose twin is already recorded."""
    import matchup_db as M
    with con: con.execute(NEXT_GAME)
    starts = {}
    con.execute("BEGIN IMMEDIATE")          # write lock before the read: two jobs never claim the same index
    try:
        for (lo, hi), n in counts.items():
            r = con.execute("SELECT next_game FROM rust_next_game WHERE policy_id=? AND lo=? AND hi=?", (policy_id, lo, hi)).fetchone()
            starts[(lo, hi)] = start = max(r[0] if r else 0, M.battles_done(con, policy_id, lo, hi))
            con.execute("INSERT INTO rust_next_game VALUES (?,?,?,?) ON CONFLICT (policy_id, lo, hi) "
                        "DO UPDATE SET next_game=excluded.next_game", (policy_id, lo, hi, start + n))
        con.commit()
    except BaseException:
        con.rollback(); raise
    return starts


def make_games(jobs, pastes, starts, seed):
    """One game per schedule entry. jobs: matchup_db.jobs_for output; pastes: {team_id: paste};
    starts: {(lo, hi): first game index} (claim_games)."""
    games, counts = [], dict(starts)
    for j in jobs:
        for c in j["schedule"]:
            lo, hi = sorted((j["row"], c))
            g = counts[(lo, hi)]; counts[(lo, hi)] += 1
            bseed, sseed = game_seed(seed, lo, hi, g)
            rng = random.Random(sseed)
            p1, p2 = (lo, hi) if g % 2 == 0 else (hi, lo)
            games.append({"id": f"{lo}-{hi}-{g}", "lo": lo, "hi": hi, "game": g, "p1_team": p1, "p2_team": p2,
                          "a": shuffle_paste(pastes[p1], rng), "b": shuffle_paste(pastes[p2], rng), "seed": bseed})
    return games


def outcome(game, winner, turns=None):
    """(lo, hi, lo_wins, hi_wins, ties[, turns]) from Showdown's winner side ('p1', 'p2' or None for a tie)."""
    if winner is None:
        base = (game["lo"], game["hi"], 0, 0, 1)
    else:
        won = game["p1_team"] if winner == "p1" else game["p2_team"]
        base = (game["lo"], game["hi"], int(won == game["lo"]), int(won == game["hi"]), 0)
    if turns is None:
        return base
    return (*base, float(turns))


def agent_counts(stats):
    """Fallbacks, rejected choices and failed samples summed over both sides of one battle."""
    sides = (stats or {}).values()
    return {"fallbacks": sum(s.get("fallbacks", 0) for s in sides),
            "rejected": sum(len(s.get("rejected") or []) for s in sides),
            "failed_samples": sum(s.get("failedSamples", 0) for s in sides),
            "decisions": sum(s.get("decisions", 0) for s in sides),
            "iterations": sum(s.get("iterations", 0) for s in sides)}


# ---------------------------------------------------------------- the node processes
async def play_node(games, spec, on_done, workers=8, concurrency=1, timeout=1800, log=None, env=None, command=None):  # noqa: C901
    """Play every game on `workers` foul_play_doubles_runner.cjs processes (each with its own Rust engine
    daemon), `concurrency` battles at a time per process, pulling from one shared queue.
    on_done(game, result_or_None, error_or_None). A process that exits fails only its own battles; one
    whose battle times out is killed and retired, and the queue goes to the live processes."""
    procs, owned, dead, readers = [], {}, set(), []      # owned[k]: {game id: future} on process k

    def retire(k, why):
        dead.add(k)
        if procs[k].returncode is None:
            try: procs[k].kill()
            except ProcessLookupError: pass
        for f in owned[k].values():
            if not f.done(): f.set_exception(RustRunnerError(why))

    async def read(proc, k):
        try:
            while True:
                line = await proc.stdout.readline()
                if not line: break
                try: item = json.loads(line)
                except ValueError: continue          # a stray non-protocol line on stdout
                f = owned[k].get(item.get("id"))
                if f is None or f.done(): continue
                if item.get("kind") == "error": f.set_exception(RustRunnerError(str(item.get("error"))[:2000]))
                elif item.get("kind") == "result": f.set_result(item)
        finally:
            retire(k, f"battle runner {k} stopped (exit code {proc.returncode})")

    async def send_and_wait(k, game, f):
        msg = {"kind": "start", "id": game["id"], "a": game["a"], "b": game["b"], "seed": game["seed"], "p1": spec, "p2": spec}
        if "format" in game:
            msg["format"] = game["format"]
        procs[k].stdin.write((json.dumps(msg) + "\n").encode()); await procs[k].stdin.drain()
        return await f

    queue = asyncio.Queue()
    for g in games: queue.put_nowait(g)

    async def consume(k):
        while k not in dead:
            try: game = queue.get_nowait()
            except asyncio.QueueEmpty: return
            f = owned[k][game["id"]] = asyncio.get_running_loop().create_future()
            try:
                result = await asyncio.wait_for(send_and_wait(k, game, f), timeout)
            except asyncio.TimeoutError:
                on_done(game, None, f"TimeoutError: no result in {timeout} s"); retire(k, "battle runner retired after a timeout")
                continue
            except (RustRunnerError, OSError) as e:
                on_done(game, None, f"{type(e).__name__}: {e}"[:2000]); continue
            finally:
                owned[k].pop(game["id"], None)
            on_done(game, result, None)

    try:
        for k in range(workers):
            owned[k] = {}
            p = await asyncio.create_subprocess_exec(*(command or ("node", str(RUNNER_JS))), stdin=asyncio.subprocess.PIPE,
                                                     stdout=asyncio.subprocess.PIPE, stderr=log, env=env, limit=2 ** 26)
            procs.append(p)
            try: ready = json.loads(await asyncio.wait_for(p.stdout.readline(), 120) or b"{}")
            except (asyncio.TimeoutError, ValueError): ready = {}
            if ready.get("kind") != "ready":
                name = Path(command[0]).name if command else "foul_play_doubles_runner.cjs"
                raise RustRunnerError(f"{name} did not start")
        readers = [asyncio.create_task(read(p, k)) for k, p in enumerate(procs)]
        await asyncio.gather(*(consume(k) for k in range(len(procs)) for _ in range(concurrency)))
        while not queue.empty():                       # every process retired before the queue emptied
            on_done(queue.get_nowait(), None, "RustRunnerError: no live battle runner left")
    finally:
        for p in procs:
            try: p.stdin.close()
            except OSError: pass
        for p in procs:
            try: await asyncio.wait_for(p.wait(), 10)
            except asyncio.TimeoutError: p.kill()
        for r in readers: r.cancel()


# ---------------------------------------------------------------- the runner
class RustMatchupRunner:
    """runner(con, jobs, seed=None) -> (results, unattributed, seconds), as matchup_db.ensure expects.

    matchup_db.ensure calls it with policy_id and sink: battles then reach the database in batches of
    flush_every as they finish, and policy_id must be this runner's own Rust policy."""
    slot_order = "shuffled"
    streams = True

    def __init__(self, policy=DEFAULT_POLICY, samples=1, iterations=DEFAULT_ITERATIONS, workers=8, concurrency=1,
                 ms=1000, preview_ms=1000, flush_every=100, timeout=1800, evidence=None, evidence_root=None,
                 allow_errors=False, check_spreads=None, play=None, prov=None, format_id=REGMB_FORMAT,
                 dex=None, spreads=None, preview_iterations=None, preview_leads_first=None,
                 preview_lead_iters=None, preview_back_iters=None, lazy_expand=None, referee=DEFAULT_REFEREE):
        if policy not in POLICIES: raise ValueError(f"policy must be one of {POLICIES}, not {policy!r}")
        if referee not in REFEREES: raise ValueError(f"referee must be one of {REFEREES}, not {referee!r}")
        if referee == "showdown-rs" and concurrency > 1:
            raise ValueError("referee='showdown-rs' handles one battle per worker process; set concurrency=1 and scale workers instead")
        self.referee = referee
        self.search = resolve_search_options(policy, preview_iterations=preview_iterations,
                                             preview_leads_first=preview_leads_first,
                                             preview_lead_iters=preview_lead_iters,
                                             preview_back_iters=preview_back_iters, lazy_expand=lazy_expand)
        search_options(policy, iterations, check_agent=(referee != "showdown-rs"), **self.search)      # refuse a bad combination before any battle
        if evidence is not None and evidence_root is not None:
            raise ValueError("pass either evidence or evidence_root, not both")
        self.format_id = format_id or REGMB_FORMAT
        defs = format_defaults(self.format_id)
        self.dex = Path(dex) if dex is not None else None
        self.spreads = Path(spreads) if spreads is not None else None
        self.policy, self.samples, self.iterations = policy, samples, iterations
        self.workers, self.concurrency, self.ms, self.preview_ms = workers, concurrency, ms, preview_ms
        self.flush_every, self.timeout, self.allow_errors = flush_every, timeout, allow_errors
        self.evidence = evidence
        self.evidence_root = Path(evidence_root) if evidence_root is not None else None
        self.check_spreads = defs["check_spreads"] if check_spreads is None else check_spreads
        self._play = play
        self._prov = prov                    # tests pass fixed hashes; otherwise hashed afresh on every call
        self._spreads_checked = set()

    def _resolved_paths(self):
        defs = format_defaults(self.format_id)
        default_bin = REFEREE_BIN if self.referee == "showdown-rs" else BIN
        return (default_bin, self.dex or defs["dex"], self.spreads or defs["spreads"])

    def spec(self):
        return {"policy": self.policy, "samples": self.samples, "ms": self.ms, "previewMs": self.preview_ms,
                "iterations": self.iterations,
                **search_options(self.policy, self.iterations, check_agent=(self.referee != "showdown-rs"),
                                 **self.search)["spec"]}

    def policy_strings(self, inputs=None):
        """(row_policy, simulator) for this runner's search configuration and live (or snapshotted) inputs."""
        return policy_strings(self.policy, self.iterations, self.samples, self.preflight(inputs),
                              referee=self.referee, **self.search)

    def register(self, con, inputs=None):
        """This runner's policy_id for the inputs as they are now (created on first use). inputs: the
        snapshot {bin, dex, spreads} a call battles with; default the live files."""
        return get_rust_policy(con, self.policy, self.iterations, self.samples, self.slot_order,
                               self.preflight(inputs), format_id=self.format_id, referee=self.referee, **self.search)

    def preflight(self, inputs=None):
        """Hash the inputs and fail before the first battle: engine/referee, dex, runtime and node present;
        the spreads leave out the evaluation teams (checked once per spreads content)."""
        if self._prov is not None: return self._prov
        bin_p, dex_p, spreads_p = self._resolved_paths()
        merged = {"bin": bin_p, "dex": dex_p, "spreads": spreads_p, **(inputs or {})}
        prov = provenance(**merged, format_id=self.format_id, referee=self.referee)
        if self.search["lazy_expand"]: check_engine_reads_lazy_expand(merged["bin"], referee=self.referee)
        if self.referee == "node" and self._play is None and shutil.which("node") is None:
            raise FileNotFoundError("node is not on PATH")
        if self.check_spreads and self._play is None and prov["spreads"] not in self._spreads_checked:
            if self.format_id == REGMB_FORMAT:
                import foul_play_doubles_battles as F
                F.check_spreads(merged["spreads"])
            else:
                scripts_dir = str(CODE / "scripts")
                if scripts_dir not in sys.path:
                    sys.path.insert(0, scripts_dir)
                import build_regf_matchup_db as B
                reg = regulations.by_format(self.format_id)
                if reg:
                    B.check_regf_spreads(merged["spreads"], reg["meta"], self.format_id, reg["set_name"])
                else:
                    B.check_regf_spreads(merged["spreads"])
            self._spreads_checked.add(prov["spreads"])
        return prov

    def snapshot(self, folder):
        """Copies of the engine, dex and spreads in the run folder: the workers run the files that were hashed."""
        d = Path(folder) / "inputs"; d.mkdir(parents=True, exist_ok=True)
        bin_p, dex_p, spreads_p = self._resolved_paths()
        out = {}
        for key, src in (("bin", bin_p), ("dex", dex_p), ("spreads", spreads_p)):
            if not Path(src).exists():
                provenance(bin=bin_p, dex=dex_p, spreads=spreads_p, format_id=self.format_id, referee=self.referee)
            out[key] = d / Path(src).name; shutil.copy2(src, out[key])
        return out

    def __call__(self, con, jobs, seed=None, policy_id=None, sink=None):  # noqa: C901
        import matchup_db as M
        db_fmt = M.db_format(con)
        if db_fmt != self.format_id:
            raise ValueError(f"RustMatchupRunner format {self.format_id!r} does not match database format {db_fmt!r}; refusing to mix regulations")
        root = self.evidence_root if self.evidence_root is not None else EVIDENCE
        folder = Path(self.evidence) if self.evidence is not None else root / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        folder.mkdir(parents=True, exist_ok=True)
        inputs = None if self._play else self.snapshot(folder)
        prov = self.preflight(inputs)
        own = get_rust_policy(con, self.policy, self.iterations, self.samples, self.slot_order, prov,
                              format_id=self.format_id, referee=self.referee, **self.search)
        if policy_id is not None and policy_id != own:
            raise ValueError(f"this runner battles policy {own} ({self.policy}) with its current inputs; "
                             f"it cannot add battles to policy {policy_id}")
        ids = sorted({j["row"] for j in jobs} | {c for j in jobs for c in j["schedule"]})
        pastes = dict(con.execute(f"SELECT team_id, paste FROM team WHERE team_id IN ({','.join('?' * len(ids))})", ids))
        games = make_games(jobs, pastes, claim_games(con, own, cell_counts(jobs)), seed or 0)   # seed None plays as 0
        if self.format_id != REGMB_FORMAT:
            for g in games:
                g["format"] = self.format_id
        (folder / "config.json").write_text(json.dumps({**self.spec(), "format": self.format_id,
                                                        "referee": self.referee,
                                                        "workers": self.workers, "concurrency": self.concurrency,
                                                        "policy_id": own, "seed": seed, "games": len(games),
                                                        "sha256": prov}, indent=1) + "\n")
        out = (folder / "battles.jsonl").open("a")
        results, part, errors, totals = [], [], [], {"fallbacks": 0, "rejected": 0, "failed_samples": 0, "decisions": 0, "iterations": 0}
        window = {"t": time.perf_counter(), "unattributed": 0, **{k: 0 for k in totals}}
        t0 = time.perf_counter()

        def flush():
            if not part and not window["unattributed"]: return
            n = len(part) + window["unattributed"]
            note = (f"{self.policy} iterations={self.iterations} samples={self.samples} battles={n} "
                    f"fallbacks={window['fallbacks']} rejected={window['rejected']} failed_samples={window['failed_samples']} "
                    f"errors={window['unattributed']} evidence={folder}")
            if sink: sink(list(part), window["unattributed"], time.perf_counter() - window["t"], note)
            part.clear()
            window.update({"t": time.perf_counter(), "unattributed": 0, **{k: 0 for k in totals}})

        def on_done(game, result, error):
            if error is None and "winner" not in result: error = "battle ended without a winner line"
            row = {k: game[k] for k in ("id", "lo", "hi", "game", "p1_team", "p2_team", "seed")}
            if error is not None:
                errors.append(error); window["unattributed"] += 1
                out.write(json.dumps({**row, "error": error}) + "\n")
            else:
                r = outcome(game, result["winner"], result.get("turns")); c = agent_counts(result.get("stats"))
                results.append(r); part.append(r)
                for k in totals: totals[k] += c[k]; window[k] += c[k]
                out.write(json.dumps({**row, "winner": result["winner"], "turns": result.get("turns"),
                                      "seconds": (result.get("ms") or 0) / 1000, **c}) + "\n")
            out.flush()
            if len(part) + window["unattributed"] >= self.flush_every: flush()

        env = {**os.environ, "VGC_FORMAT": self.format_id}
        if self.referee == "node":
            env["SHOWDOWN_RUNTIME"] = str(RUNTIME)
        if inputs:
            env.update(FOUL_PLAY_SPREADS=str(inputs["spreads"]), RUST_ENGINE_BIN=str(inputs["bin"]),
                       VGC_DEX=str(inputs["dex"]), REGMB_DEX=str(inputs["dex"]), REGF_DEX=str(inputs["dex"]))
        cmd = (str(inputs["bin"]),) if inputs and self.referee == "showdown-rs" else None
        try:
            if self._play: self._play(games, self.spec(), on_done)
            else:
                with (folder / "runner.log").open("a") as log:
                    asyncio.run(play_node(games, self.spec(), on_done, self.workers, self.concurrency,
                                          self.timeout, log, env, command=cmd))
        finally:
            flush(); out.close()
        seconds = time.perf_counter() - t0
        (folder / "summary.json").write_text(json.dumps({"battles": len(results), "errors": len(errors), **totals,
                                                         "seconds": seconds, "first_errors": errors[:3]}, indent=1) + "\n")
        self.last = {"battles": len(results), "errors": len(errors), **totals, "seconds": seconds, "evidence": str(folder)}
        if errors and not self.allow_errors:
            raise RustRunnerError(f"{len(errors)} of {len(games)} battles failed ({len(results)} recorded); "
                                  f"first: {errors[0][:500]}; evidence {folder}")
        return results, len(errors), seconds
