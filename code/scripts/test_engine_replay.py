"""Run: python3 scripts/test_engine_replay.py   (needs cargo; CI runs it in the engine-replay job).

The Rust search engine (rust/poke-engine-doubles) must answer the 117 recorded Foul Play turn
searches in rust/poke-engine-doubles/testdata/turn_search_117.jsonl (policy foulplay_det, 30,000
iterations, Reg M-B dex) byte for byte as recorded in turn_search_117.expected.json: once as
recorded (early stop off) and once with "earlyStop": true added to every request. A speed-up must
not move one output byte; if one does, this fails and names the requests whose answer changed.

Expectations are kept per platform (see platform_key). A change meant to alter the search's output
records new expectations in the same commit (`--record`, on each platform), so the change shows in
review. The engine is built first by scripts/build_engine.py
(profile-guided when llvm-tools is installed), so this checks the binary battles run.
ENGINE_REPLAY_BIN=<path> checks another binary instead (for example a plain build of main).
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts"))
import build_engine

REQUESTS = build_engine.TRAIN
EXPECTED = REQUESTS.with_name("turn_search_117.expected.json")
MODES = ("early_stop_off", "early_stop_on")


def requests(mode):
    lines = REQUESTS.read_text().splitlines()
    if mode == "early_stop_on":
        lines = [line[:-1] + ', "earlyStop": true}' for line in lines]
    return "\n".join(lines) + "\n"


def replay(binary, mode):
    res = subprocess.run([str(binary), str(build_engine.DEX)], input=requests(mode).encode(),
                         capture_output=True, timeout=600, check=False)
    if res.returncode != 0:
        raise AssertionError(f"engine exited {res.returncode} on {mode}:\n{res.stderr.decode()[-2000:]}")
    return res.stdout


def digest(out):
    """Whole-output sha256 plus a short hash per line (line 0 is the engine's ready line, line k the
    answer to request k), so a failure can name the requests that changed."""
    return {"sha256": hashlib.sha256(out).hexdigest(),
            "lines": [hashlib.sha256(line).hexdigest()[:16] for line in out.split(b"\n")]}


def platform_key():
    """Expectations are per platform: the engine calls the platform's libm (`ln` in the UCB score,
    for one), which need not round every value the same way on every system, and a few answers
    differ between macOS arm64 and Linux x86_64. Within one platform the output must not move."""
    return f"{platform.system().lower()}-{platform.machine().lower()}"


def engine():
    return Path(os.environ["ENGINE_REPLAY_BIN"]) if os.environ.get("ENGINE_REPLAY_BIN") else build_engine.build()


class EngineReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = engine()
        cls.expected = json.loads(EXPECTED.read_text())["platforms"].get(platform_key())

    def check(self, mode):
        got = digest(replay(self.binary, mode))
        if self.expected is None:
            self.fail(f"no expectations for {platform_key()} in {EXPECTED.name} (this platform's {mode} "
                      f"output sha256 is {got['sha256']}). Record them with --record from a build of main, "
                      f"never from the change under test.")
        want = self.expected[mode]
        if got["sha256"] == want["sha256"]:
            return
        changed = [k for k, (a, b) in enumerate(zip(got["lines"], want["lines"])) if a != b]
        self.fail(f"{mode}: engine output changed ({self.binary}). Lines {len(got['lines'])} vs "
                  f"{len(want['lines'])} expected; requests whose answer changed (1-based, 0 = ready "
                  f"line): {changed[:40]}{' ...' if len(changed) > 40 else ''}. If the change is meant, "
                  f"rerun with --record and say why in the commit.")

    def test_early_stop_off_byte_identical(self):
        self.check("early_stop_off")

    def test_early_stop_on_byte_identical(self):
        self.check("early_stop_on")


def record():
    """Write this platform's expectations, keeping the other platforms'."""
    binary = engine()
    data = json.loads(EXPECTED.read_text()) if EXPECTED.is_file() else {}
    data.update(requests=REQUESTS.name, dex=str(build_engine.DEX.relative_to(CODE)))
    data.setdefault("platforms", {})[platform_key()] = {mode: digest(replay(binary, mode)) for mode in MODES}
    data["platforms"] = dict(sorted(data["platforms"].items()))
    EXPECTED.write_text(json.dumps(data, indent=1) + "\n")
    print(f"recorded {platform_key()} in {EXPECTED} from {binary}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--record"]:
        record()
    else:
        unittest.main()
