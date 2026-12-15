#!/usr/bin/env python3
"""Build the Rust search engine the battle scripts start, profile-guided when the toolchain allows.

Run: python3 code/scripts/build_engine.py   (from anywhere; prints the binary path on its last line)

Battles run code/rust/poke-engine-doubles/target/release/poke-engine-doubles (rust_matchup_runner.py,
rust_engine_client.cjs, foul_play_doubles_battles.py; RUST_ENGINE_BIN overrides). This script puts a
profile-guided build there (issue #652):

1. an instrumented build (target/pgo-gen) replays the 117 recorded turn searches in
   testdata/turn_search_117.jsonl, with their seeds re-drawn so the profile is not the replay test's
   own random stream;
2. llvm-profdata, from the rustup `llvm-tools` component of the active toolchain, merges the profile;
3. `cargo build --release` with -Cprofile-use writes the binary to the usual place.

The profile only reorders and inlines code: output is byte-identical to a plain build
(scripts/test_engine_replay.py checks it). Without llvm-tools it prints one warning line and runs a
plain `cargo build --release` instead. Install the component with `rustup component add llvm-tools`;
set BUILD_ENGINE_NO_PGO=1 to choose the plain build on purpose.

Idempotent: target/pgo/stamp.json records a hash of every build input (engine source, Cargo files,
training requests, dex, this script, rustc version, RUSTFLAGS) and the hash of the binary it wrote.
When both still match, nothing is rebuilt. The merged profile is kept, so when only the binary changed
(say a plain `cargo build --release` replaced it) the profiled build reruns without retraining. Same
source, toolchain and checkout path give the same binary: the dex hashes with fixed keys, so the
training replay records the same counts every time.

A rebuilt binary has a new sha256, and rust_matchup_runner.policy_strings puts that hash in the
policy row, so a profile-guided binary registers a new policy_id even though its choices are
byte-identical. This script does not touch policy identity.
"""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
CRATE = CODE / "rust/poke-engine-doubles"
BINARY = CRATE / "target/release/poke-engine-doubles"
REFEREE_CRATE = CODE / "rust/rust-battle-runner"
REFEREE_BINARY = REFEREE_CRATE / "target/release/rust-battle-runner"
TRAIN = CRATE / "testdata/turn_search_117.jsonl"
DEX = CODE / "data/regmb-dex.json"
SPREADS = CODE / "data/foul-play-doubles-spreads.json"
PGO_DIR = CRATE / "target/pgo"
GEN_TARGET = CRATE / "target/pgo-gen"
TRAIN_SEED_SALT = b"pgo-train"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    return sha256_bytes(Path(p).read_bytes())


def run(cmd, env=None, **kw):
    return subprocess.run(cmd, cwd=CRATE, env=env, check=True, **kw)


def llvm_profdata():
    """llvm-profdata from the active toolchain's llvm-tools component, or None. Only that copy is
    guaranteed to read the profile format this rustc's LLVM writes."""
    sysroot = subprocess.run(["rustc", "--print", "sysroot"], cwd=CRATE, capture_output=True, text=True, check=True).stdout.strip()
    host = rustc_version()["host"]
    p = Path(sysroot) / "lib/rustlib" / host / "bin/llvm-profdata"
    return p if p.is_file() else None


def rustc_version():
    out = subprocess.run(["rustc", "-vV"], cwd=CRATE, capture_output=True, text=True, check=True).stdout
    return dict(line.split(": ", 1) for line in out.splitlines() if ": " in line)


def input_hash():
    """One hash over everything that can change the profile-guided binary."""
    h = hashlib.sha256()
    files = [*sorted((CRATE / "src").rglob("*.rs")), CRATE / "Cargo.toml", CRATE / "Cargo.lock", TRAIN, DEX, Path(__file__)]
    for p in files:
        h.update(str(p.relative_to(CODE)).encode() + b"\0" + sha256_file(p).encode())
    h.update(json.dumps(rustc_version(), sort_keys=True).encode())
    h.update(os.environ.get("RUSTFLAGS", "").encode())
    h.update(b"\0" + os.environ.get("CARGO_ENCODED_RUSTFLAGS", "").encode())
    return h.hexdigest()


def training_requests():
    """The recorded requests with each seed re-drawn from a fixed hash, as JSON lines."""
    lines = []
    for i, line in enumerate(TRAIN.read_text().splitlines()):
        req = json.loads(line)
        req["seed"] = int.from_bytes(hashlib.sha256(TRAIN_SEED_SALT + str(i).encode()).digest()[:4], "little")
        lines.append(json.dumps(req))
    return "\n".join(lines) + "\n"


def flags_env(extra):
    env = dict(os.environ)
    existing = env.pop("RUSTFLAGS", "").split()
    encoded = env.get("CARGO_ENCODED_RUSTFLAGS", "")
    parts = [p for p in (encoded.split("\x1f") if encoded else existing) if p]
    if extra:
        parts.append(extra)
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(parts)
    return env


def train_profile(profdata_tool):
    """Instrumented build, replay of the training requests, merge. Returns the merged profile, named
    by its own content hash: the path goes into RUSTFLAGS, which cargo folds into symbol hashes, so
    naming it by anything else (an input hash, a time) would change the binary for no reason."""
    raw = PGO_DIR / "raw"
    for f in raw.glob("*.profraw"):
        f.unlink()
    raw.mkdir(parents=True, exist_ok=True)
    run(["cargo", "build", "--release", "--target-dir", str(GEN_TARGET)], env=flags_env(f"-Cprofile-generate={raw}"))
    gen_bin = GEN_TARGET / "release/poke-engine-doubles"
    # Only the engine's own profile: dependency build scripts ran instrumented too and left files in raw/.
    env = dict(os.environ, LLVM_PROFILE_FILE=str(raw / "train-%p.profraw"))
    res = run([str(gen_bin), str(DEX)], env=env, input=training_requests(), capture_output=True, text=True)
    n_out = len(res.stdout.splitlines())
    n_req = len(TRAIN.read_text().splitlines())
    if n_out != n_req + 1:   # one "ready" line, then one result per request
        raise RuntimeError(f"training replay answered {n_out - 1} of {n_req} requests:\n{res.stderr[-2000:]}")
    tmp = PGO_DIR / "merged.tmp"
    run([str(profdata_tool), "merge", "-o", str(tmp), *map(str, sorted(raw.glob("train-*.profraw")))])
    out = PGO_DIR / f"{sha256_file(tmp)[:16]}.profdata"
    tmp.replace(out)
    return out


def build_pgo(profdata_tool):
    PGO_DIR.mkdir(parents=True, exist_ok=True)
    stamp_path = PGO_DIR / "stamp.json"
    key = input_hash()
    try:
        stamp = json.loads(stamp_path.read_text())
    except (OSError, ValueError):
        stamp = {}
    fresh = stamp.get("inputs") == key
    if fresh and BINARY.is_file() and sha256_file(BINARY) == stamp.get("binary_sha256"):
        print(f"build_engine: profile-guided engine is up to date ({stamp['binary_sha256'][:16]})", file=sys.stderr)
        return
    profile = PGO_DIR / stamp.get("profile", "none")
    if not (fresh and profile.is_file()):
        print("build_engine: training the profile on the recorded turn searches", file=sys.stderr)
        profile = train_profile(profdata_tool)
    run(["cargo", "build", "--release"], env=flags_env(f"-Cprofile-use={profile}"))
    for old in PGO_DIR.glob("*.profdata"):
        if old != profile:
            old.unlink()
    stamp_path.write_text(json.dumps({"inputs": key, "binary_sha256": sha256_file(BINARY), "profile": profile.name}, indent=1) + "\n")
    print(f"build_engine: built profile-guided engine ({sha256_file(BINARY)[:16]})", file=sys.stderr)


def build():
    """Build the engine at BINARY (profile-guided if possible) and return its path."""
    (CRATE / "target").mkdir(exist_ok=True)
    with open(CRATE / "target/.build_engine.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)   # two battle launchers in one checkout build once, not twice at once
        tool = None if os.environ.get("BUILD_ENGINE_NO_PGO") else llvm_profdata()
        if tool is None:
            print("build_engine: WARNING: llvm-profdata not found (rustup component add llvm-tools); building a plain release engine (about 1.2x slower)", file=sys.stderr)
            run(["cargo", "build", "--release"])
        else:
            build_pgo(tool)
    return BINARY


def _referee_training_requests():
    """Self-contained Reg M-B battles used only to collect PGO branch counts for rust-battle-runner."""
    team_a = (
        "Incineroar @ Sitrus Berry\nAbility: Intimidate\nLevel: 50\nEVs: 28 HP / 4 Atk / 12 Def / 12 SpD / 10 Spe\nCareful Nature\n"
        "- Fake Out\n- Flare Blitz\n- Knock Off\n- Parting Shot\n\n"
        "Whimsicott @ Focus Sash\nAbility: Prankster\nLevel: 50\nEVs: 2 HP / 32 SpA / 32 Spe\nTimid Nature\n"
        "- Moonblast\n- Tailwind\n- Encore\n- Protect\n\n"
        "Garchomp @ Life Orb\nAbility: Rough Skin\nLevel: 50\nEVs: 2 HP / 32 Atk / 32 Spe\nJolly Nature\n"
        "- Earthquake\n- Dragon Claw\n- Stomping Tantrum\n- Protect\n\n"
        "Blastoise-Mega @ Blastoisinite\nAbility: Mega Launcher\nLevel: 50\nEVs: 4 HP / 32 SpA / 30 Spe\nModest Nature\n"
        "- Water Spout\n- Dark Pulse\n- Ice Beam\n- Protect\n\n"
        "Farigiraf @ Safety Goggles\nAbility: Armor Tail\nLevel: 50\nEVs: 32 HP / 16 Def / 18 SpD\nBold Nature\n"
        "- Psychic Noise\n- Hyper Voice\n- Trick Room\n- Helping Hand\n\n"
        "Gholdengo @ Choice Specs\nAbility: Good as Gold\nLevel: 50\nEVs: 4 HP / 30 SpA / 32 Spe\nTimid Nature\n"
        "- Make It Rain\n- Shadow Ball\n- Thunderbolt\n- Trick\n"
    )
    team_b = (
        "Floette-Mega @ Floettite\nAbility: Fairy Aura\nLevel: 50\nEVs: 4 HP / 30 SpA / 32 Spe\nTimid Nature\n"
        "- Moonblast\n- Light of Ruin\n- Protect\n- Tailwind\n\n"
        "Staraptor-Mega @ Staraptite\nAbility: Contrary\nLevel: 50\nEVs: 32 Atk / 2 Def / 32 Spe\nJolly Nature\n"
        "- Brave Bird\n- Close Combat\n- U-turn\n- Quick Attack\n\n"
        "Archaludon @ Leftovers\nAbility: Sturdy\nLevel: 50\nEVs: 32 HP / 18 Def / 16 SpD\nBold Nature\n"
        "- Flash Cannon\n- Draco Meteor\n- Body Press\n- Protect\n\n"
        "Pelipper @ Focus Sash\nAbility: Drizzle\nLevel: 50\nEVs: 2 HP / 32 SpA / 32 Spe\nModest Nature\n"
        "- Hurricane\n- Weather Ball\n- Wide Guard\n- Tailwind\n\n"
        "Basculegion @ Choice Scarf\nAbility: Swift Swim\nLevel: 50\nEVs: 2 HP / 32 Atk / 32 Spe\nAdamant Nature\n"
        "- Last Respects\n- Wave Crash\n- Aqua Jet\n- Flip Turn\n\n"
        "Sinistcha @ Sitrus Berry\nAbility: Hospitality\nLevel: 50\nEVs: 32 HP / 20 Def / 14 SpD\nCalm Nature\n"
        "- Matcha Gotcha\n- Shadow Ball\n- Rage Powder\n- Trick Room\n"
    )
    spec = {
        "policy": "rust_foulplay_det", "samples": 1, "ms": 1000, "previewMs": 1000,
        "iterations": 3000, "previewLeadsFirst": True, "previewLeadIters": 1000,
        "previewBackIters": 300, "lazyExpand": True,
    }
    return "\n".join(
        json.dumps({"kind": "start", "id": f"pgo-{i}", "a": team_a, "b": team_b, "seed": 100 + i, "p1": spec, "p2": spec})
        for i in range(6)
    ) + "\n"


def _referee_input_hash():
    h = hashlib.sha256()
    files = [
        *sorted((CRATE / "src").rglob("*.rs")),
        CRATE / "Cargo.toml",
        CRATE / "Cargo.lock",
        *sorted((REFEREE_CRATE / "src").rglob("*.rs")),
        REFEREE_CRATE / "Cargo.toml",
        REFEREE_CRATE / "Cargo.lock",
        DEX,
        SPREADS,
        Path(__file__),
    ]
    for p in files:
        h.update(str(p.relative_to(CODE)).encode() + b"\0" + sha256_file(p).encode())
    h.update(json.dumps(rustc_version(), sort_keys=True).encode())
    h.update(os.environ.get("RUSTFLAGS", "").encode())
    h.update(b"\0" + os.environ.get("CARGO_ENCODED_RUSTFLAGS", "").encode())
    return h.hexdigest()


def _train_referee_profile(profdata_tool, pgo_dir, gen_target):
    """Instrumented referee build, replay on Reg M-B battles, and profile merge."""
    print("build_engine: training referee profile on Reg M-B battles", file=sys.stderr)
    raw = pgo_dir / "raw"
    for f in raw.glob("*.profraw"):
        f.unlink()
    raw.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cargo", "build", "--release", "--target-dir", str(gen_target)],
                   cwd=REFEREE_CRATE, env=flags_env(f"-Cprofile-generate={raw}"), check=True)
    gen_bin = gen_target / "release/rust-battle-runner"
    env = {**os.environ, "LLVM_PROFILE_FILE": str(raw / "train-%p.profraw"),
           "VGC_DEX": str(DEX), "FOUL_PLAY_SPREADS": str(SPREADS)}
    res = subprocess.run([str(gen_bin)], cwd=REFEREE_CRATE, env=env,
                         input=_referee_training_requests(), capture_output=True, text=True, check=True)
    lines = res.stdout.splitlines()
    if len(lines) != 7:
        raise RuntimeError(f"referee PGO training answered {len(lines) - 1} of 6 battles:\n{res.stderr[-2000:]}")
    msgs = [json.loads(line) for line in lines]
    if msgs[0].get("kind") != "ready":
        raise RuntimeError(f"referee PGO training did not emit ready: {msgs[0]!r}")
    bad = [m for m in msgs[1:] if m.get("kind") != "result"]
    if bad:
        raise RuntimeError(f"referee PGO training had {len(bad)} failed battle(s): {bad[0]!r}")
    tmp = pgo_dir / "merged.tmp"
    subprocess.run([str(profdata_tool), "merge", "-o", str(tmp), *map(str, sorted(raw.glob("train-*.profraw")))],
                   cwd=REFEREE_CRATE, check=True)
    profile = pgo_dir / f"{sha256_file(tmp)[:16]}.profdata"
    tmp.replace(profile)
    return profile


def _build_referee_pgo(tool):
    pgo_dir = REFEREE_CRATE / "target/pgo"
    gen_target = REFEREE_CRATE / "target/pgo-gen"
    pgo_dir.mkdir(parents=True, exist_ok=True)
    stamp_path = pgo_dir / "stamp.json"
    key = _referee_input_hash()
    try:
        stamp = json.loads(stamp_path.read_text())
    except (OSError, ValueError):
        stamp = {}
    fresh = stamp.get("inputs") == key
    if fresh and REFEREE_BINARY.is_file() and sha256_file(REFEREE_BINARY) == stamp.get("binary_sha256"):
        print(f"build_engine: profile-guided referee is up to date ({stamp['binary_sha256'][:16]})", file=sys.stderr)
        return
    profile = pgo_dir / stamp.get("profile", "none")
    if not (fresh and profile.is_file()):
        profile = _train_referee_profile(tool, pgo_dir, gen_target)
    subprocess.run(["cargo", "build", "--release"], cwd=REFEREE_CRATE,
                   env=flags_env(f"-Cprofile-use={profile}"), check=True)
    for old in pgo_dir.glob("*.profdata"):
        if old != profile:
            old.unlink()
    stamp_path.write_text(json.dumps({"inputs": key, "binary_sha256": sha256_file(REFEREE_BINARY),
                                      "profile": profile.name}, indent=1) + "\n")
    print(f"build_engine: built profile-guided referee ({sha256_file(REFEREE_BINARY)[:16]})", file=sys.stderr)


def build_referee():
    """Build the pure-Rust showdown-core battle runner at REFEREE_BINARY (profile-guided when possible)."""
    (REFEREE_CRATE / "target").mkdir(exist_ok=True)
    with open(REFEREE_CRATE / "target/.build_referee.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        no_pgo = os.environ.get("BUILD_ENGINE_NO_PGO")
        tool = None if no_pgo else llvm_profdata()
        if tool is None:
            msg = ("build_engine: BUILD_ENGINE_NO_PGO set; building plain release referee" if no_pgo
                   else "build_engine: WARNING: llvm-profdata not found (rustup component add llvm-tools); building plain release referee")
            print(msg, file=sys.stderr)
            subprocess.run(["cargo", "build", "--release"], cwd=REFEREE_CRATE, check=True)
        else:
            _build_referee_pgo(tool)
    return REFEREE_BINARY


if __name__ == "__main__":
    print(build_referee() if sys.argv[1:] == ["--referee"] else build())
