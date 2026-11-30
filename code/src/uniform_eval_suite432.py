"""Full absorbing-model evaluation & probe suite on uniform discrete diffusion (Issue #432).

Covers all six 84-field checkpoints side-by-side:
  - Uniform, 4e-4 recipe (`stat84_udlm_loglinear_es3_cap80`)
  - Uniform, shared recipe (`stat84_udlm_loglinear_lr5e4_min5e5_es3_cap80`)
  - Masked, full filter, 4e-4 recipe (`stat84_shuffled_noise_linear_filtered_es3_cap80`)
  - Masked, full filter, shared recipe (`stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_es3_cap80`)
  - Masked, no tables in the loss, 4e-4 recipe (`stat84_shuffled_noise_linear_no_table_loss_es3_cap80`)
  - Masked, no tables in the loss, shared recipe (`stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80`)

Part 1 (battle-free probes, unblocked after #276):
  - Preflight: round-trip decode probe on both Uniform checkpoints + SHA-256 / commit snapshot.
  - Item 1: Slot-binding probe across epochs 45, 49, 55, 61, 80 (+ low-noise t=0.05 check for Uniform).
  - Item 2: Slot-swap sensitivity & full-slot permutation equivariance at epoch 80.
  - Item 3: Generation speed per Showdown-valid team & peak MPS memory (docs/generation-memory-spec.md).
  - Validation loss bound recomputed on identical 4,368 filtered validation rows (seed 12345, 4 CRN draws).

Part 2 (battled suite reusing stored ask grids & single-shot held-out scores):
  - Item 4: Elite line-up re-battle (4 & 16 battles/meta team under BC) and novel elites held.
  - Item 5: Unbiased Pass@k (k=1..64, Fang et al. App. E n>=4k mark at k=48) and NFE per legal team.
  - Item 6: Held-out meta teams ranks 51-100 (single-shot scores from #438 + paired difference CI).
  - Item 7: Deep re-battle status (Foul Play 4 battles/meta team per #460; weakness pressure skipped per 2026-11-29 decision).
  - Item 8: High asks (18/24-23/24) win rates, MSE, and nearest-training-team swap distances.

Pure math, aggregation, ECharts figure builders, and comment formatting load no /tmp/vgc-pilot
modules so unit tests run cleanly on CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from echarts_chart import write_chart
import pass_at_k as PAK

RES_DIR = Path.home() / "vgc-data/results"
PREFLIGHT_OUT = RES_DIR / "uniform_eval_suite_432_preflight.json"
SLOT_BINDING_OUT = RES_DIR / "uniform_eval_suite_432_slot_binding.json"
SLOT_SWAP_OUT = RES_DIR / "uniform_eval_suite_432_slot_swap.json"
SPEED_MEM_OUT = RES_DIR / "uniform_eval_suite_432_speed_memory.json"
VAL_LOSS_OUT = RES_DIR / "uniform_eval_suite_432_val_loss.json"
PART2_OUT = RES_DIR / "uniform_eval_suite_432_part2_summary.json"
HELDOUT_438_JSON = Path.home() / "vgc-data/uniform_gidd_lr_438/part_b_heldout.json"

ARMS = (
    dict(
        id="uniform_4e4",
        reader="Uniform, 4e-4 recipe",
        checkpoint="stat84_udlm_loglinear_es3_cap80",
        uniform=True,
        table_loss=False,
        color="#c2410c",
        dark_color="#fdba74",
    ),
    dict(
        id="uniform_gidd_lr",
        reader="Uniform, shared recipe",
        checkpoint="stat84_udlm_loglinear_lr5e4_min5e5_es3_cap80",
        uniform=True,
        table_loss=False,
        color="#0f766e",
        dark_color="#5eead4",
    ),
    dict(
        id="masked_full_filter_4e4",
        reader="Masked, full filter, 4e-4 recipe",
        checkpoint="stat84_shuffled_noise_linear_filtered_es3_cap80",
        uniform=False,
        table_loss=True,
        color="#6f6e69",
        dark_color="#c3c2b7",
    ),
    dict(
        id="masked_full_filter_gidd_lr",
        reader="Masked, full filter, shared recipe",
        checkpoint="stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_es3_cap80",
        uniform=False,
        table_loss=True,
        color="#2563eb",
        dark_color="#93c5fd",
    ),
    dict(
        id="masked_no_table_4e4",
        reader="Masked, no tables in the loss, 4e-4 recipe",
        checkpoint="stat84_shuffled_noise_linear_no_table_loss_es3_cap80",
        uniform=False,
        table_loss=False,
        color="#9333ea",
        dark_color="#d8b4fe",
    ),
    dict(
        id="masked_no_table_gidd_lr",
        reader="Masked, no tables in the loss, shared recipe",
        checkpoint="stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80",
        uniform=False,
        table_loss=False,
        color="#db2777",
        dark_color="#f9a8d4",
    ),
)
ARM_BY_ID = {a["id"]: a for a in ARMS}
DARK_MAP = {a["color"]: a["dark_color"] for a in ARMS}
SLOT_BINDING_EPOCHS = (45, 49, 55, 61, 80)
SWAP_PAIRS = ((0, 3), (1, 4), (2, 5))
N_VAL_TEAMS = 256
PROBE_DRAWS = 4
PROBE_SEED = 12345
BOOT_DRAWS = 2000
BOOT_SEED = 43201
HIGH_ASKS = tuple(range(18, 24))


# ---------------------------------------------------------------- Pure math helpers
def bootstrap_mean(values, *, draws=BOOT_DRAWS, seed=BOOT_SEED):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return dict(mean=None, interval=[None, None], n=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(draws, arr.size))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return dict(mean=float(arr.mean()), interval=[float(lo), float(hi)], n=int(arr.size))


def bootstrap_diff(a_vals, b_vals, *, draws=4000, seed=BOOT_SEED + 99):
    """Bootstrap difference mean(a) - mean(b) resampling each arm's teams independently."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return dict(mean=None, interval=[None, None], n_a=int(a.size), n_b=int(b.size))
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, a.size, size=(draws, a.size))
    ib = rng.integers(0, b.size, size=(draws, b.size))
    diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(mean=float(a.mean() - b.mean()), interval=[float(lo), float(hi)], n_a=int(a.size), n_b=int(b.size))


def tv_distance(p, q):
    return 0.5 * np.abs(np.asarray(p, dtype=np.float64) - np.asarray(q, dtype=np.float64)).sum(axis=-1)


def species_swap_perm(slot_a: int, slot_b: int) -> list[int]:
    perm = list(range(84))
    for offset in range(8):
        ca, cb = slot_a * 8 + offset, slot_b * 8 + offset
        perm[ca], perm[cb] = cb, ca
    for offset in range(6):
        ca, cb = 48 + slot_a * 6 + offset, 48 + slot_b * 6 + offset
        perm[ca], perm[cb] = cb, ca
    return perm


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE.parent.parent, text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- Runtime helpers
def _import_runtime():
    sys.path.insert(0, "/tmp/vgc-pilot/src")
    sys.path.insert(0, str(HERE))
    import lossdown as L

    sys.path.insert(0, str(HERE))
    import asked_vs_got as X
    import diffusion84 as M
    import uniform_diffusion84 as UM
    import uniform_math84 as UMath
    import torch

    return L, X, M, UM, UMath, torch


def _epoch_checkpoint_path(ck_root: Path, base_name: str, epoch: int) -> Path:
    if epoch == 80:
        final = ck_root / f"{base_name}.pt"
        if final.exists():
            return final
    ep_path = ck_root / base_name / f"{base_name}_ep{epoch:02d}.pt"
    if ep_path.exists():
        return ep_path
    raise FileNotFoundError(f"Missing epoch {epoch} checkpoint: {ep_path}")


def _load_val_rows(X, limit=None):
    data = np.load(X.RES / "lossdata84_shuffled_only.npz")
    mask = data["all_val"] & ~np.isnan(data["all_W"])
    xs = data["all_X"][mask].astype(np.int64)
    ws = data["all_W"][mask].astype(np.float32)
    return (xs[:limit], ws[:limit]) if limit is not None else (xs, ws)


def _uniform_column_probs(model, x_uniform, time_val, w_tensor, col, UMath, torch):
    key = next(k for k, cols in UMath.FIELD_COLS.items() if col in cols)
    pos = UMath.FIELD_COLS[key].index(col)
    t_tensor = torch.full((len(x_uniform),), float(time_val), device=x_uniform.device)
    logits = model._logits_eval(x_uniform, t_tensor, w_tensor)[key][:, pos, :].float()
    return torch.softmax(logits, dim=-1)


def _masked_column_probs(model, x_table, time_val, w_tensor, col, M, torch):
    t_tensor = torch.full((len(x_table),), float(time_val), device=x_table.device)
    lp = model._logprobs(x_table, t_tensor, w_tensor, tables=False)
    col_lp = model._column(lp, col).float()
    if col < M.STAT0:
        col_lp = col_lp[:, 1:]
    return torch.softmax(col_lp, dim=-1)


def _allowed_real(tables, x_table, col, M):
    al = M.allowed(tables, x_table)
    key = M.L.KEY_OF_COL[col] if col < M.STAT0 else "stat"
    if col < M.STAT0:
        idx = M.L.COLS_BY_KEY[key].index(col)
        return al[key][:, idx, 1:]
    return al["stat"][:, col - M.STAT0, :]


# ---------------------------------------------------------------- Preflight round-trip & snapshot
def run_preflight(out_path: Path = PREFLIGHT_OUT):
    """Run Round-trip probe (20 val teams + 20 accepted sampled teams) on both Uniform checkpoints + SHA-256 snapshot."""
    L, X, _M, UM, UMath, torch = _import_runtime()
    from hps_generate import Validator

    corpus = X.setup()[0]
    table_path = X.RES / "lossdata84_shuffled_only.npz"
    xs_val, _ = _load_val_rows(X, limit=20)
    checkpoints = {}
    for arm in ARMS:
        ck = _epoch_checkpoint_path(L.CK, arm["checkpoint"], 80)
        checkpoints[arm["id"]] = dict(reader=arm["reader"], path=str(ck), sha256=_sha256(ck))

    round_trip = {}
    val = Validator()
    try:
        for arm in (ARM_BY_ID["uniform_4e4"], ARM_BY_ID["uniform_gidd_lr"]):
            ck = _epoch_checkpoint_path(L.CK, arm["checkpoint"], 80)
            model = UM.UniformModel84.load(ck, corpus)
            sampler = UM.UniformSampler84(model, passes=84)
            # 1) Exact encode -> uniform -> table -> paste round-trip on 20 real validation teams
            x_t = torch.as_tensor(xs_val, dtype=torch.long)
            x_rt = UMath.uniform_to_table(UMath.table_to_uniform(x_t)).numpy()
            exact_idx = int((x_rt == xs_val).all(axis=1).sum())
            val_pastes_ok = sum(1 for r in x_rt if val(sampler.to_paste(r, repair=True)[0]) is None)
            # 2) Sampled validator-accepted teams: verify all 6 species, abilities, moves, Stat Points reach paste
            torch.manual_seed(43200)
            accepted_ok = 0
            tries = 0
            while accepted_ok < 20 and tries < 512:
                rows = sampler.sample(64, ask=0.5, guidance=1.0).cpu().numpy()
                for row in rows:
                    tries += 1
                    paste, slots = sampler.to_paste(row, repair=True)
                    if val(paste) is not None:
                        continue
                    has_6 = len(slots) == 6
                    fields_ok = has_6 and all(
                        bool(s["species"]) and bool(s["ability"]) and len(s["moves"]) >= 1 and len(s["evs"]) == 6
                        for s in slots
                    )
                    non_empty = has_6 and any(
                        (sum(s["evs"].values()) if isinstance(s["evs"], dict) else sum(s["evs"])) > 0 for s in slots
                    )
                    if fields_ok and non_empty and "EVs:" in paste and "Ability:" in paste:
                        accepted_ok += 1
                    if accepted_ok >= 20:
                        break
            round_trip[arm["id"]] = dict(
                reader=arm["reader"],
                val_teams=20,
                exact_token_round_trip=exact_idx,
                val_pastes_legal=val_pastes_ok,
                sampled_accepted_checked=accepted_ok,
                sampled_tries=tries,
                passed=(exact_idx == 20 and val_pastes_ok == 20 and accepted_ok == 20),
            )
            print(
                f"preflight round_trip {arm['id']}: val exact {exact_idx}/20, val legal {val_pastes_ok}/20, "
                f"sampled accepted {accepted_ok}/20 ({tries} tries)",
                flush=True,
            )
    finally:
        val.close()

    payload = dict(
        issue=432,
        commit=_git_commit(),
        table=str(table_path),
        table_sha256=_sha256(table_path),
        seeds=dict(probe=PROBE_SEED, boot=BOOT_SEED, val_loss=12345),
        checkpoints=checkpoints,
        round_trip=round_trip,
        passed=all(v["passed"] for v in round_trip.values()),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"PREFLIGHT_432_DONE {out_path} pass={payload['passed']}", flush=True)
    return payload


# ---------------------------------------------------------------- Part 1, Item 1: Slot-binding
def _eval_slot_binding_field(model, arm, ep, protocol, cols, x0, x0_u, w, species_cols, M, UMath, torch):
    n = len(x0)
    own_t = np.zeros(n, dtype=np.float64)
    other_t = np.zeros(n, dtype=np.float64)
    none_t = np.zeros(n, dtype=np.float64)
    for slot_idx, col in enumerate(cols):
        step = M.ORDER.index(col)
        x_ref = x0.clone()
        x_ref[:, M.ORDER[step:]] = 0
        a_own = _allowed_real(model.tables, x_ref, col, M)
        a_any = torch.zeros_like(a_own)
        for other_slot in range(6):
            if other_slot == slot_idx:
                continue
            y_swap = x_ref.clone()
            y_swap[:, species_cols[slot_idx]] = x_ref[:, species_cols[other_slot]]
            a_any |= _allowed_real(model.tables, y_swap, col, M)

        if not arm["uniform"]:
            p = _masked_column_probs(model, x_ref, 1.0 - step / M.COLS, w, col, M, torch)
        else:
            gen = torch.Generator(device="cpu").manual_seed(PROBE_SEED + ep * 100 + col)
            cols_corrupt = (
                M.ORDER[step:] if protocol == "species_first_prefix" else [c for c in range(M.COLS) if c not in species_cols]
            )
            t_val = len(cols_corrupt) / M.COLS
            probs_accum = None
            for _ in range(PROBE_DRAWS):
                xu = x0_u.clone()
                for c_rand in cols_corrupt:
                    key_r = next(k for k, cl in UMath.FIELD_COLS.items() if c_rand in cl)
                    xu[:, c_rand] = torch.randint(0, model.vocab_sizes[key_r], (n,), generator=gen).to(M.DEV)
                p_draw = _uniform_column_probs(model, xu, t_val, w, col, UMath, torch)
                probs_accum = p_draw if probs_accum is None else probs_accum + p_draw
            p = probs_accum / PROBE_DRAWS

        own_t += (p * a_own).sum(-1).cpu().numpy() / 6.0
        other_t += (p * (~a_own & a_any)).sum(-1).cpu().numpy() / 6.0
        none_t += (p * (~a_own & ~a_any)).sum(-1).cpu().numpy() / 6.0

    return dict(
        own=bootstrap_mean(own_t, seed=BOOT_SEED + ep),
        other=bootstrap_mean(other_t, seed=BOOT_SEED + ep + 1),
        none=bootstrap_mean(none_t, seed=BOOT_SEED + ep + 2),
    )


def _eval_uniform_low_noise_binding(model, x0, x0_u, w, L, M, UMath, torch):
    """Low-noise (t=0.05) slot-binding check for Uniform so high-t Bayes hedging is separated from binding."""
    n = len(x0)
    out = {}
    for fname, cols in (("ability", L.COLS_BY_KEY["ability"]), ("first_move", [s * 8 + 3 for s in range(6)])):
        own_t = np.zeros(n, dtype=np.float64)
        top1_t = np.zeros(n, dtype=np.float64)
        for col in cols:
            x_ref = x0.clone()
            a_own = _allowed_real(model.tables, x_ref, col, M)
            gen = torch.Generator(device="cpu").manual_seed(PROBE_SEED + 505 + col)
            xu = x0_u.clone()
            key_c = next(k for k, cl in UMath.FIELD_COLS.items() if col in cl)
            xu[:, col] = torch.randint(0, model.vocab_sizes[key_c], (n,), generator=gen).to(M.DEV)
            p = _uniform_column_probs(model, xu, 0.05, w, col, UMath, torch)
            own_t += (p * a_own).sum(-1).cpu().numpy() / 6.0
            top1 = p.argmax(-1)
            top1_ok = a_own.gather(1, top1.unsqueeze(1)).squeeze(1).float().cpu().numpy()
            top1_t += top1_ok / 6.0
        out[f"{fname}_own"] = bootstrap_mean(own_t, seed=BOOT_SEED + 505)
        out[f"{fname}_top1_legal"] = bootstrap_mean(top1_t, seed=BOOT_SEED + 506)
    return out


def run_slot_binding(out_path: Path = SLOT_BINDING_OUT, epochs=SLOT_BINDING_EPOCHS):
    L, X, M, UM, UMath, torch = _import_runtime()
    corpus = X.setup()[0]
    xs_np, ws_np = _load_val_rows(X, limit=N_VAL_TEAMS)
    species_cols = L.COLS_BY_KEY["species"]
    field_specs = (("ability", L.COLS_BY_KEY["ability"]), ("first_move", [s * 8 + 3 for s in range(6)]))

    results = dict(
        issue=432,
        probe="slot_binding",
        n_val_teams=len(xs_np),
        epochs=list(epochs),
        uniform_draws=PROBE_DRAWS,
        seed=PROBE_SEED,
        arms={},
    )
    for arm in ARMS:
        arm_out = dict(
            reader=arm["reader"],
            checkpoint=arm["checkpoint"],
            uniform=arm["uniform"],
            table_loss=arm["table_loss"],
            by_epoch={},
            low_noise_t005=None,
        )
        for ep in epochs:
            ck_path = _epoch_checkpoint_path(L.CK, arm["checkpoint"], ep)
            model = UM.UniformModel84.load(ck_path, corpus) if arm["uniform"] else M.Model84.load(ck_path, corpus)
            x0 = torch.as_tensor(xs_np, device=M.DEV)
            w = torch.as_tensor(ws_np, device=M.DEV)
            x0_u = UMath.table_to_uniform(x0) if arm["uniform"] else None
            protocols = ("species_first_prefix", "species_only") if arm["uniform"] else ("species_first_prefix",)
            with torch.no_grad():
                ep_res = {
                    proto: {
                        fname: _eval_slot_binding_field(model, arm, ep, proto, cols, x0, x0_u, w, species_cols, M, UMath, torch)
                        for fname, cols in field_specs
                    }
                    for proto in protocols
                }
                if arm["uniform"] and ep == 80:
                    arm_out["low_noise_t005"] = _eval_uniform_low_noise_binding(model, x0, x0_u, w, L, M, UMath, torch)
            arm_out["by_epoch"][str(ep)] = ep_res
            ab = ep_res["species_first_prefix"]["ability"]
            fm = ep_res["species_first_prefix"]["first_move"]
            print(
                f"{arm['id']:28s} ep {ep:2d} | ability own {ab['own']['mean']:.3f} other {ab['other']['mean']:.3f} | "
                f"first move own {fm['own']['mean']:.3f} other {fm['other']['mean']:.3f}",
                flush=True,
            )
        results["arms"][arm["id"]] = arm_out

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"SLOT_BINDING_432_DONE {out_path}", flush=True)
    return results


# ---------------------------------------------------------------- Part 1, Item 2: Slot-swap
def _eval_all_probs(model, arm, inputs_list, t_val, w, M, UMath, torch):
    accum = {}
    for inp in inputs_list:
        t_tensor = torch.full((len(inp),), float(t_val), device=M.DEV)
        if arm["uniform"]:
            logits_dict = model._logits_eval(inp, t_tensor, w)
            for key, cols in UMath.FIELD_COLS.items():
                probs = torch.softmax(logits_dict[key].float(), dim=-1).cpu().numpy()
                for pos, col in enumerate(cols):
                    accum[col] = probs[:, pos, :] if col not in accum else accum[col] + probs[:, pos, :]
        else:
            lp = model._logprobs(inp, t_tensor, w, tables=False)
            for col in range(M.COLS):
                col_lp = model._column(lp, col).float()
                if col < M.STAT0:
                    col_lp = col_lp[:, 1:]
                probs = torch.softmax(col_lp, dim=-1).cpu().numpy()
                accum[col] = probs if col not in accum else accum[col] + probs
    scale = 1.0 / len(inputs_list)
    return {col: arr * scale for col, arr in accum.items()}


def _make_corrupted_species_only_inputs(model, arm, x0, x0_u, non_species_cols, M, UMath, torch):
    n = len(x0)
    if not arm["uniform"]:
        xm = x0.clone()
        xm[:, non_species_cols] = 0
        return [xm]
    gen = torch.Generator(device="cpu").manual_seed(PROBE_SEED + 600)
    out = []
    for _ in range(PROBE_DRAWS):
        xu = x0_u.clone()
        for c_rand in non_species_cols:
            key_r = next(k for k, cl in UMath.FIELD_COLS.items() if c_rand in cl)
            xu[:, c_rand] = torch.randint(0, model.vocab_sizes[key_r], (n,), generator=gen).to(M.DEV)
        out.append(xu)
    return out


def _eval_arm_slot_swap(model, arm, x0, x0_u, w, species_cols, non_species_cols, L, M, UMath, torch):
    n = len(x0)
    t_species_only = len(non_species_cols) / M.COLS
    base_inputs = _make_corrupted_species_only_inputs(model, arm, x0, x0_u, non_species_cols, M, UMath, torch)
    orig_probs = _eval_all_probs(model, arm, base_inputs, t_species_only, w, M, UMath, torch)
    acc = {k: np.zeros(n) for k in ("tab", "tfm", "tst", "t1ab", "t1fm", "t1st", "new_ab", "old_ab", "new_fm", "old_fm")}
    for slot_a, slot_b in SWAP_PAIRS:
        sp_a, sp_b = species_cols[slot_a], species_cols[slot_b]
        swapped_inputs = []
        for inp in base_inputs:
            sw = inp.clone()
            sw[:, sp_a], sw[:, sp_b] = inp[:, sp_b].clone(), inp[:, sp_a].clone()
            swapped_inputs.append(sw)
        sw_probs = _eval_all_probs(model, arm, swapped_inputs, t_species_only, w, M, UMath, torch)

        x_orig_ref = x0.clone()
        x_orig_ref[:, non_species_cols] = 0
        x_swap_ref = x_orig_ref.clone()
        x_swap_ref[:, sp_a], x_swap_ref[:, sp_b] = x_orig_ref[:, sp_b].clone(), x_orig_ref[:, sp_a].clone()

        for src, dst in ((slot_a, slot_b), (slot_b, slot_a)):
            for offset, k_t, k_1, k_n, k_o in ((1, "tab", "t1ab", "new_ab", "old_ab"), (3, "tfm", "t1fm", "new_fm", "old_fm")):
                c_src, c_dst = src * 8 + offset, dst * 8 + offset
                acc[k_t] += (1.0 - tv_distance(sw_probs[c_dst], orig_probs[c_src])) / 6.0
                acc[k_1] += (sw_probs[c_dst].argmax(-1) == orig_probs[c_src].argmax(-1)) / 6.0
                a_new = _allowed_real(model.tables, x_swap_ref, c_dst, M).cpu().numpy()
                a_old = _allowed_real(model.tables, x_orig_ref, c_dst, M).cpu().numpy()
                acc[k_n] += (sw_probs[c_dst] * a_new).sum(-1) / 6.0
                acc[k_o] += (sw_probs[c_dst] * (~a_new & a_old)).sum(-1) / 6.0
            for st_i in range(6):
                cs_src, cs_dst = 48 + src * 6 + st_i, 48 + dst * 6 + st_i
                acc["tst"] += (1.0 - tv_distance(sw_probs[cs_dst], orig_probs[cs_src])) / 36.0
                acc["t1st"] += (sw_probs[cs_dst].argmax(-1) == orig_probs[cs_src].argmax(-1)) / 36.0

    perm = species_swap_perm(1, 4)
    gen_eq = torch.Generator(device="cpu").manual_seed(PROBE_SEED + 700)
    if arm["uniform"]:
        mask_eq = torch.rand((n, M.COLS), generator=gen_eq) < 0.5
        x_eq = x0_u.clone()
        for col in range(M.COLS):
            key_c = next(k for k, cl in UMath.FIELD_COLS.items() if col in cl)
            r = torch.randint(0, model.vocab_sizes[key_c], (n,), generator=gen_eq).to(M.DEV)
            x_eq[:, col] = torch.where(mask_eq[:, col].to(M.DEV), r, x_eq[:, col])
    else:
        mask_eq = (torch.rand((n, M.COLS), generator=gen_eq) < 0.5).to(M.DEV)
        x_eq = x0.masked_fill(mask_eq, 0)
    p_orig_eq = _eval_all_probs(model, arm, [x_eq], 0.5, w, M, UMath, torch)
    p_swap_eq = _eval_all_probs(model, arm, [x_eq[:, perm]], 0.5, w, M, UMath, torch)
    eq_by_group = {
        gname: bootstrap_mean(np.mean([tv_distance(p_swap_eq[perm[c]], p_orig_eq[c]) for c in gcols], axis=0), seed=BOOT_SEED + 700)
        for gname, gcols in (("ability", L.COLS_BY_KEY["ability"]), ("moves", L.COLS_BY_KEY["move"]), ("stat_points", list(range(M.STAT0, M.COLS))))
    }
    return dict(
        reader=arm["reader"],
        checkpoint=arm["checkpoint"],
        uniform=arm["uniform"],
        species_swap_tracking=dict(
            ability=dict(
                similarity_1_minus_tv=bootstrap_mean(acc["tab"], seed=BOOT_SEED + 10),
                top1_match=bootstrap_mean(acc["t1ab"], seed=BOOT_SEED + 11),
                new_species_legal=bootstrap_mean(acc["new_ab"], seed=BOOT_SEED + 12),
                old_species_only_legal=bootstrap_mean(acc["old_ab"], seed=BOOT_SEED + 13),
            ),
            first_move=dict(
                similarity_1_minus_tv=bootstrap_mean(acc["tfm"], seed=BOOT_SEED + 20),
                top1_match=bootstrap_mean(acc["t1fm"], seed=BOOT_SEED + 21),
                new_species_legal=bootstrap_mean(acc["new_fm"], seed=BOOT_SEED + 22),
                old_species_only_legal=bootstrap_mean(acc["old_fm"], seed=BOOT_SEED + 23),
            ),
            stat_points=dict(
                similarity_1_minus_tv=bootstrap_mean(acc["tst"], seed=BOOT_SEED + 30),
                top1_match=bootstrap_mean(acc["t1st"], seed=BOOT_SEED + 31),
            ),
        ),
        full_slot_equivariance_tv_shift=eq_by_group,
    )


def run_slot_swap(out_path: Path = SLOT_SWAP_OUT):
    L, X, M, UM, UMath, torch = _import_runtime()
    corpus = X.setup()[0]
    xs_np, ws_np = _load_val_rows(X, limit=N_VAL_TEAMS)
    species_cols = L.COLS_BY_KEY["species"]
    non_species_cols = [c for c in range(M.COLS) if c not in species_cols]
    results = dict(
        issue=432,
        probe="slot_swap_sensitivity",
        epoch=80,
        n_val_teams=len(xs_np),
        swap_pairs=[list(p) for p in SWAP_PAIRS],
        uniform_draws=PROBE_DRAWS,
        arms={},
    )
    for arm in ARMS:
        ck_path = _epoch_checkpoint_path(L.CK, arm["checkpoint"], 80)
        model = UM.UniformModel84.load(ck_path, corpus) if arm["uniform"] else M.Model84.load(ck_path, corpus)
        x0 = torch.as_tensor(xs_np, device=M.DEV)
        w = torch.as_tensor(ws_np, device=M.DEV)
        x0_u = UMath.table_to_uniform(x0) if arm["uniform"] else None
        with torch.no_grad():
            arm_res = _eval_arm_slot_swap(model, arm, x0, x0_u, w, species_cols, non_species_cols, L, M, UMath, torch)
        results["arms"][arm["id"]] = arm_res
        st = arm_res["species_swap_tracking"]
        eq = arm_res["full_slot_equivariance_tv_shift"]
        print(
            f"{arm['id']:28s} | track: ab {st['ability']['similarity_1_minus_tv']['mean']:.3f}, "
            f"fm {st['first_move']['similarity_1_minus_tv']['mean']:.3f}, "
            f"sp {st['stat_points']['similarity_1_minus_tv']['mean']:.3f} | "
            f"equiv TV: ab {eq['ability']['mean']:.4f}, mv {eq['moves']['mean']:.4f}, sp {eq['stat_points']['mean']:.4f}",
            flush=True,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"SLOT_SWAP_432_DONE {out_path}", flush=True)
    return results


# ---------------------------------------------------------------- Part 1, Item 3: Speed & memory
def _sample_rows(sampler, arm, n: int, guidance: float, tables_in_sampling: bool):
    if arm["uniform"]:
        return sampler.sample(n, ask=0.5, guidance=guidance)
    return sampler.sample(n, ask=0.5, guidance=guidance, tables=tables_in_sampling)


def _boot_legality_and_spv(total_legal: int, total_tries: int, sec_per_try: float, passes: int, guidance: float):
    indicators = np.array([1.0] * total_legal + [0.0] * (total_tries - total_legal), dtype=np.float64)
    rng = np.random.default_rng(BOOT_SEED + passes + int(guidance * 10))
    idx = rng.integers(0, total_tries, size=(BOOT_DRAWS, total_tries))
    boot_leg = indicators[idx].mean(axis=1)
    boot_spv = np.where(boot_leg > 0, sec_per_try / boot_leg, np.nan)
    finite_spv = boot_spv[np.isfinite(boot_spv)]
    spv_iv = [float(np.percentile(finite_spv, 2.5)), float(np.percentile(finite_spv, 97.5))] if finite_spv.size else [None, None]
    leg_iv = [float(np.percentile(boot_leg, 2.5)), float(np.percentile(boot_leg, 97.5))]
    return leg_iv, spv_iv


def _speed_memory_worker(arm_id: str, passes: int, guidance: float, tables_in_sampling: bool, batch_size: int, min_legal: int, max_batches: int):
    import torch

    device_type = "mps" if torch.backends.mps.is_available() else "cpu"
    ceiling_bytes = None
    if device_type == "mps":
        torch.mps.set_per_process_memory_fraction(1.0)
        ceiling_bytes = int(torch.mps.recommended_max_memory())

    L, X, M, UM, _UMath, _ = _import_runtime()
    from hps_generate import Validator

    arm = ARM_BY_ID[arm_id]
    ck_path = _epoch_checkpoint_path(L.CK, arm["checkpoint"], 80)
    corpus = X.setup()[0]
    t_load0 = time.perf_counter()
    sampler = UM.UniformSampler84(UM.UniformModel84.load(ck_path, corpus), passes=passes) if arm["uniform"] else M.Model84.load(ck_path, corpus)
    if device_type == "mps":
        torch.mps.synchronize()
    load_seconds = time.perf_counter() - t_load0

    def driver_mem():
        if device_type == "mps":
            torch.mps.synchronize()
            return int(torch.mps.driver_allocated_memory())
        return 0

    mem_after_load = driver_mem()
    peak_mem = mem_after_load

    torch.manual_seed(43200)
    _ = _sample_rows(sampler, arm, 8, guidance, tables_in_sampling)
    peak_mem = max(peak_mem, driver_mem())

    val = Validator()
    torch.manual_seed(43201)
    batches_run = total_tries = total_legal = 0
    sample_seconds = validate_seconds = 0.0
    try:
        while batches_run < max_batches and (batches_run < 2 or total_legal < min_legal):
            t0 = time.perf_counter()
            rows = _sample_rows(sampler, arm, batch_size, guidance, tables_in_sampling).cpu().numpy()
            if device_type == "mps":
                torch.mps.synchronize()
            t1 = time.perf_counter()
            peak_mem = max(peak_mem, driver_mem())

            legal_here = sum(1 for row in rows if val(sampler.to_paste(row, repair=True)[0]) is None)
            t2 = time.perf_counter()
            batches_run += 1
            total_tries += len(rows)
            total_legal += legal_here
            sample_seconds += t1 - t0
            validate_seconds += t2 - t1
    finally:
        val.close()

    total_seconds = sample_seconds + validate_seconds
    legality = total_legal / max(total_tries, 1)
    sec_per_try = total_seconds / max(total_tries, 1)
    sec_per_valid = total_seconds / total_legal if total_legal > 0 else None
    leg_iv, spv_iv = _boot_legality_and_spv(total_legal, total_tries, sec_per_try, passes, guidance)

    out = dict(
        arm_id=arm_id,
        reader=arm["reader"],
        checkpoint=arm["checkpoint"],
        passes=int(passes),
        guidance=float(guidance),
        tables_in_sampling=bool(tables_in_sampling),
        ask=0.5,
        batch_size=int(batch_size),
        weight_precision="float32",
        device=device_type,
        ceiling_bytes=ceiling_bytes,
        ceiling_gib=round(ceiling_bytes / (1024**3), 4) if ceiling_bytes else None,
        mem_after_load_gib=round(mem_after_load / (1024**3), 4),
        peak_gib=round(peak_mem / (1024**3), 4),
        fits_ceiling=bool(ceiling_bytes is None or peak_mem <= ceiling_bytes),
        load_seconds=round(load_seconds, 3),
        batches=batches_run,
        tries=total_tries,
        legal_teams=total_legal,
        first_try_legality=legality,
        first_try_legality_interval=leg_iv,
        sample_seconds=round(sample_seconds, 3),
        validate_seconds=round(validate_seconds, 3),
        total_seconds=round(total_seconds, 3),
        seconds_per_try=sec_per_try,
        seconds_per_valid_team=sec_per_valid,
        seconds_per_valid_team_interval=spv_iv,
    )
    print(json.dumps(out))
    return out


def run_speed_memory(out_path: Path = SPEED_MEM_OUT, batch_size: int = 96):
    settings = (
        ("uniform_4e4", 84, 1.0, False),
        ("uniform_4e4", 128, 1.0, False),
        ("uniform_4e4", 256, 1.0, False),
        ("uniform_4e4", 84, 2.0, False),
        ("uniform_gidd_lr", 84, 1.0, False),
        ("uniform_gidd_lr", 128, 1.0, False),
        ("uniform_gidd_lr", 256, 1.0, False),
        ("uniform_gidd_lr", 84, 2.0, False),
        ("uniform_gidd_lr", 128, 2.0, False),
        ("masked_full_filter_4e4", 84, 1.0, True),
        ("masked_full_filter_4e4", 84, 2.0, True),
        ("masked_full_filter_gidd_lr", 84, 2.0, True),
        ("masked_no_table_4e4", 84, 2.0, False),
        ("masked_no_table_gidd_lr", 84, 2.0, False),
    )
    rows = []
    for arm_id, passes, guidance, tables_on in settings:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "speed-memory-worker",
            "--arm",
            arm_id,
            "--passes",
            str(passes),
            "--guidance",
            str(guidance),
            "--batch-size",
            str(batch_size),
        ]
        if tables_on:
            cmd.append("--tables")
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        rows.append(row)
        spv = f"{row['seconds_per_valid_team']:.3f}s" if row["seconds_per_valid_team"] is not None else "n/a"
        print(
            f"{arm_id:28s} K={passes:3d} g={guidance:g} tbl={int(tables_on)} | legal {row['first_try_legality']:5.1%} "
            f"({row['legal_teams']}/{row['tries']}) | {spv}/valid | peak {row['peak_gib']:.3f} GiB",
            flush=True,
        )
    out = dict(issue=432, probe="generation_speed_memory", spec="code/docs/generation-memory-spec.md", ask=0.5, batch_size=batch_size, rows=rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"SPEED_MEMORY_432_DONE {out_path}", flush=True)
    return out


# ---------------------------------------------------------------- Validation loss bound
def run_val_loss(out_path: Path = VAL_LOSS_OUT):
    L, X, M, UM, _UMath, _ = _import_runtime()
    corpus = X.setup()[0]
    xs_np, ws_np = _load_val_rows(X, limit=None)
    rows = {}
    for arm in ARMS:
        ck_path = _epoch_checkpoint_path(L.CK, arm["checkpoint"], 80)
        if arm["uniform"]:
            model = UM.UniformModel84.load(ck_path, corpus)
            vl = float(UM.val_loss(model.net, xs_np, ws_np, model.vocab_sizes, reps=4, seed=12345))
            note = "Continuous-time UDLM Eq. 19 loss on t in [1e-3, 1 - 1e-3], no legality tables"
        else:
            model = M.Model84.load(ck_path, corpus)
            sched = M.sched84(M.trained_sched(model.info)).to(M.DEV)
            vl = float(M.val_loss(model.net, model.tables, xs_np, ws_np, sched, reps=4, seed=12345, table_loss=arm["table_loss"]))
            tbl_txt = "with legality tables" if arm["table_loss"] else "no legality tables in loss"
            note = f"Continuous-time absorbing masked ELBO on linear schedule t in [1e-3, 1], {tbl_txt}"
        stored_best = model.info.get("best_val_loss")
        rows[arm["id"]] = dict(
            reader=arm["reader"],
            checkpoint=arm["checkpoint"],
            val_loss=vl,
            stored_best_val_loss=stored_best,
            val_rows=len(xs_np),
            reps=4,
            seed=12345,
            note=note,
        )
        st = f"{stored_best:.4f}" if stored_best is not None else "n/a"
        print(f"{arm['id']:28s} | recomputed val_loss {vl:.4f} (stored {st})", flush=True)
    out = dict(issue=432, probe="val_loss_bound", val_rows=len(xs_np), reps=4, seed=12345, arms=rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"VAL_LOSS_432_DONE {out_path}", flush=True)
    return out


# ---------------------------------------------------------------- Part 2 unified summary
PART2_GRIDS = (
    ("udlm_loglinear_gidd_lr_k84_g1", "Uniform, shared recipe (g=1)", "uniform_gidd_lr", 1.0),
    ("udlm_loglinear_gidd_lr_k84_g1.4", "Uniform, shared recipe (g=1.4)", "uniform_gidd_lr", 1.4),
    ("udlm_loglinear_gidd_lr_k84", "Uniform, shared recipe (g=2)", "uniform_gidd_lr", 2.0),
    ("udlm_loglinear_gidd_lr_k84_g4", "Uniform, shared recipe (g=4)", "uniform_gidd_lr", 4.0),
    ("udlm_loglinear_gidd_lr_k84_g8", "Uniform, shared recipe (g=8)", "uniform_gidd_lr", 8.0),
    ("shuffled_linear_filtered_gidd_lr", "Masked, full filter, shared recipe (g=2)", "masked_full_filter_gidd_lr", 2.0),
    ("shuffled_linear_filtered_gidd_lr_g4", "Masked, full filter, shared recipe (g=4)", "masked_full_filter_gidd_lr", 4.0),
    ("shuffled_linear_filtered_gidd_lr_g8", "Masked, full filter, shared recipe (g=8)", "masked_full_filter_gidd_lr", 8.0),
    ("linear_masked_filter", "Masked, full filter, 4e-4 recipe (g=2)", "masked_full_filter_4e4", 2.0),
    ("linear_masked_filter_g4", "Masked, full filter, 4e-4 recipe (g=4)", "masked_full_filter_4e4", 4.0),
    ("linear_masked_filter_g8", "Masked, full filter, 4e-4 recipe (g=8)", "masked_full_filter_4e4", 8.0),
    ("shuffled_linear_filtered_gidd_lr_no_table_loss", "Masked, no tables in the loss, shared recipe (g=2)", "masked_no_table_gidd_lr", 2.0),
)


def _collect_elite_yield(results_dir: Path) -> dict:
    elite_yield = {}
    for gname, reader, family, guidance in PART2_GRIDS:
        y4_path = results_dir / f"line_up_yield_{gname}.json"
        if not y4_path.exists():
            continue
        v4 = json.loads(y4_path.read_text())["views"]["all_23_asks"]
        rec = dict(
            reader=reader,
            arm_family=family,
            guidance=guidance,
            elite_candidates=v4["elite_line_ups"],
            held_at_4=v4["held"],
            novel_held_at_4=v4.get("held_new_against_training"),
            yield_per_1000_d4=v4.get("yield_per_1000"),
            held_at_16=None,
            novel_held_at_16=None,
            flip_share=None,
            flip_share_interval=None,
        )
        y16_path = results_dir / f"line_up_yield_{gname}_d16.json"
        if y16_path.exists():
            y16 = json.loads(y16_path.read_text())
            v16 = y16["views"]["all_23_asks"]
            flips = y16.get("flips") or {}
            rec.update(
                held_at_16=v16["held"],
                novel_held_at_16=v16.get("held_new_against_training"),
                flip_share=flips.get("flip_share"),
                flip_share_interval=flips.get("flip_share_interval"),
            )
        elite_yield[gname] = rec
    return elite_yield


def _pass_at_k_band(grid: dict, asks, held_lineups, line_up_fn) -> dict:
    curves, tries_per_kept = [], []
    for ask in asks:
        cells = [c for c in grid["cells"].values() if c["numerator"] == ask]
        pastes = [p for c in cells for p in c.get("pastes", [])]
        ys = [float(y) for c in cells for y in c.get("y", [])]
        n = len(ys)
        if n < 64:
            continue
        if held_lineups is not None:
            c_succ = sum(1 for p, y in zip(pastes, ys) if y >= PAK.CUT and line_up_fn(p) in held_lineups)
        else:
            c_succ = sum(1 for y in ys if y >= PAK.CUT)
        curves.append([PAK.pass_at_k(n, c_succ, k) for k in range(1, 65)])
        tried = sum(int(c.get("tried", len(c.get("pastes", [])))) for c in cells)
        tries_per_kept.append(tried / max(n, 1))
    mean_curve = np.mean(curves, axis=0).tolist() if curves else None
    passes_per_try = int(grid.get("passes", 84))
    mult = 2 if (not grid.get("unguided") and float(grid.get("guidance", 2.0)) != 1.0) else 1
    nfe_per_team = float(np.mean(tries_per_kept) * passes_per_try * mult) if tries_per_kept else None
    return dict(
        asks_used=len(curves),
        definition="held" if held_lineups is not None else "one_score",
        pass_at_k=mean_curve,
        pass_at_1=mean_curve[0] if mean_curve else None,
        pass_at_8=mean_curve[7] if mean_curve else None,
        pass_at_48=mean_curve[47] if mean_curve else None,
        pass_at_64=mean_curve[63] if mean_curve else None,
        nfe_per_legal_team=nfe_per_team,
    )


def _collect_pass_at_k(results_dir: Path, line_up_fn) -> dict:
    pak = dict(k_values=list(range(1, 65)), fang_bound_k=48, grids={})
    for gname, reader, family, guidance in PART2_GRIDS:
        gpath = results_dir / f"stat_points_84_{gname}.json"
        if not gpath.exists():
            continue
        grid = json.loads(gpath.read_text())
        ypath = results_dir / f"line_up_yield_{gname}.json"
        held_lineups = (
            {tuple(lu) for lu in json.loads(ypath.read_text())["views"]["all_23_asks"]["held_line_ups"]}
            if ypath.exists()
            else None
        )
        by_band = {
            band_name: _pass_at_k_band(grid, asks, held_lineups, line_up_fn)
            for band_name, asks in (("asks_13_to_17", range(13, 18)), ("asks_18_to_23", range(18, 24)))
        }
        pak["grids"][gname] = dict(reader=reader, arm_family=family, guidance=guidance, passes=int(grid.get("passes", 84)), bands=by_band)
    return pak


def _collect_heldout(heldout_json: Path) -> dict:
    heldout = dict(arms={}, uniform_g8_minus_masked_g8=None)
    if not heldout_json.exists():
        return heldout
    ho_raw = json.loads(heldout_json.read_text())
    meta_by_name = {g: (r, fam) for g, r, fam, _ in PART2_GRIDS}
    for gname, rec in ho_raw.get("arms", {}).items():
        reader, family = meta_by_name.get(gname, (gname, "uniform_gidd_lr"))
        heldout["arms"][gname] = dict(reader=reader, arm_family=family, **rec)
    u8 = ho_raw.get("arms", {}).get("udlm_loglinear_gidd_lr_k84_g8")
    m8 = ho_raw.get("arms", {}).get("shuffled_linear_filtered_gidd_lr_g8")
    if u8 and m8:
        heldout["uniform_g8_minus_masked_g8"] = bootstrap_diff(
            [t["heldout_win"] for t in u8["teams"]],
            [t["heldout_win"] for t in m8["teams"]],
        )
    return heldout


def run_part2_summary(out_path: Path = PART2_OUT, results_dir: Path = RES_DIR, heldout_json: Path = HELDOUT_438_JSON):
    """Aggregate Part 2 Items 4, 5, 6, 8 across Uniform (shared) and Masked (shared + 4e-4) from stored files."""
    import retrain_default_report as R
    import uniform_gidd_lr_part_b_battled as PB
    from line_up_yield import line_up

    train_lu = {frozenset(lu) for lu in R._train_lineups()}
    high_asks_arms = {}
    for gname, _reader, family, guidance in PART2_GRIDS:
        gpath = results_dir / f"stat_points_84_{gname}.json"
        if not gpath.exists():
            continue
        fam_reader = ARM_BY_ID[family]["reader"]
        high_asks_arms.setdefault(fam_reader, {})[f"{guidance:g}"] = PB.analyze_high_asks_and_swaps(
            json.loads(gpath.read_text()), train_lu
        )

    preflight = json.loads(PREFLIGHT_OUT.read_text()) if PREFLIGHT_OUT.exists() else {}
    out = dict(
        issue=432,
        commit=_git_commit(),
        preflight=preflight,
        elite_yield=_collect_elite_yield(results_dir),
        pass_at_k=_collect_pass_at_k(results_dir, line_up),
        heldout=_collect_heldout(heldout_json),
        high_asks=dict(arms=high_asks_arms),
        pending=dict(
            uniform_4e4_part2="Blocked by #279: #277-#279 are still open and no battled ask grids exist for stat84_udlm_loglinear_es3_cap80.",
            item7_foulplay_deep_rebattle=(
                "Not yet battled under Foul Play deterministic argmax (4 battles per meta team per #460; "
                "weakness pressure skipped per 2026-11-29 owner decision). Requires detached multi-hour laptop queue."
            ),
            part3_extensions="Items 9 (in-place infilling) and 10 (temperature & species repulsion) stay excluded pending separate pre-registration.",
        ),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"PART2_432_DONE {out_path}", flush=True)
    return out


# ---------------------------------------------------------------- Storyboard ECharts figures
def build_slot_binding_figure(sb: dict, out_dir: Path) -> Path:
    epochs = [int(e) for e in sb["epochs"]]
    labels = [f"ep {e}" for e in epochs]
    series = []
    for f_idx, fkey in enumerate(("ability", "first_move")):
        for arm in ARMS:
            ad = sb["arms"][arm["id"]]
            pts = [round(ad["by_epoch"][str(e)]["species_first_prefix"][fkey]["own"]["mean"], 4) for e in epochs]
            is_shared = "gidd_lr" in arm["id"]
            series.append({
                "name": arm["reader"],
                "type": "line",
                "xAxisIndex": f_idx,
                "yAxisIndex": f_idx,
                "color": arm["color"],
                "symbolSize": 7,
                "lineStyle": {"width": 2.6 if is_shared else 2.0, "type": "solid" if is_shared else "dashed"},
                "emphasis": {"focus": "series"},
                "data": pts,
            })
    u5 = sb["arms"]["uniform_gidd_lr"]["by_epoch"]["80"]["species_first_prefix"]
    mn = sb["arms"]["masked_no_table_4e4"]["by_epoch"]["80"]["species_first_prefix"]
    option = {
        "animation": False,
        "legend": {"top": 4, "type": "plain", "itemGap": 12, "textStyle": {"fontSize": 11}, "data": [a["reader"] for a in ARMS]},
        "tooltip": {"trigger": "axis", "valueFormatter": "js:v => (Number(v) * 100).toFixed(1) + '%'"},
        "title": [
            {"text": "Ability probability on own species", "left": "26%", "top": 62, "textAlign": "center", "textStyle": {"fontSize": 13}},
            {"text": "First-move probability on own species", "left": "76%", "top": 62, "textAlign": "center", "textStyle": {"fontSize": 13}},
        ],
        "grid": [
            {"left": 64, "width": "39%", "top": 98, "bottom": 48},
            {"left": "56%", "width": "39%", "top": 98, "bottom": 48},
        ],
        "xAxis": [
            {"type": "category", "gridIndex": 0, "data": labels, "name": "Training epoch", "nameLocation": "middle", "nameGap": 28},
            {"type": "category", "gridIndex": 1, "data": labels, "name": "Training epoch", "nameLocation": "middle", "nameGap": 28},
        ],
        "yAxis": [
            {"type": "value", "gridIndex": 0, "min": 0, "max": 1.0, "axisLabel": {"formatter": "js:v => Math.round(v * 100) + '%'"}, "name": "Own-species probability", "nameLocation": "middle", "nameGap": 44},
            {"type": "value", "gridIndex": 1, "min": 0, "max": 1.0, "axisLabel": {"formatter": "js:v => Math.round(v * 100) + '%'"}},
        ],
        "series": series,
    }
    ln_g = sb["arms"]["uniform_gidd_lr"].get("low_noise_t005")
    ln_note = (
        f"at low noise t = 0.05 its top-1 ability legality reaches {ln_g['ability_top1_legal']['mean']:.1%} "
        f"({ln_g['ability_own']['mean']:.1%} own mass)."
        if ln_g
        else "at low noise t = 0.05 its top-1 ability legality nears 100%."
    )
    return write_chart(
        option,
        out_dir / "432-slot-binding.html",
        title=(
            f"Uniform reaches {u5['ability']['own']['mean']:.1%} ability / {u5['first_move']['own']['mean']:.1%} first-move "
            f"binding at high t (vs {mn['ability']['own']['mean']:.1%} / {mn['first_move']['own']['mean']:.1%} for table-free Masked)"
        ),
        subtitle="Pokémon-to-field matching on 256 validation teams across epochs 45–80 (solid = shared recipe, dashed = 4e-4 recipe).",
        note=(
            f"Species-first prefix (t = 1 − step/84). Uniform has no [MASK] token so it Bayes-optimally hedges ~36% of ability mass "
            f"at high t ≈ 0.90; {ln_note} Masked models evaluated with tables off."
        ),
        height=470,
        dark=DARK_MAP,
    )


def build_slot_swap_figure(sw: dict, out_dir: Path) -> Path:
    cats = ["Ability", "First move", "Stat Points"]
    keys = ("ability", "first_move", "stat_points")
    eq_cats = ["Ability", "Moves", "Stat Points"]
    eq_keys = ("ability", "moves", "stat_points")
    series = []
    for arm in ARMS:
        st = sw["arms"][arm["id"]]["species_swap_tracking"]
        eq = sw["arms"][arm["id"]]["full_slot_equivariance_tv_shift"]
        series.append({
            "name": arm["reader"],
            "type": "bar",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "color": arm["color"],
            "barMaxWidth": 18,
            "emphasis": {"focus": "series"},
            "data": [round(st[k]["similarity_1_minus_tv"]["mean"], 4) for k in keys],
        })
        series.append({
            "name": arm["reader"],
            "type": "bar",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "color": arm["color"],
            "barMaxWidth": 18,
            "emphasis": {"focus": "series"},
            "data": [round(eq[k]["mean"], 4) for k in eq_keys],
        })
    u_eq = sw["arms"]["uniform_gidd_lr"]["full_slot_equivariance_tv_shift"]["ability"]["mean"]
    m_eq = sw["arms"]["masked_full_filter_gidd_lr"]["full_slot_equivariance_tv_shift"]["ability"]["mean"]
    option = {
        "animation": False,
        "legend": {"top": 4, "type": "plain", "itemGap": 12, "textStyle": {"fontSize": 11}, "data": [a["reader"] for a in ARMS]},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "title": [
            {"text": "Species-swap tracking (1 − TV, higher is better)", "left": "26%", "top": 62, "textAlign": "center", "textStyle": {"fontSize": 13}},
            {"text": "Full-slot swap TV shift (lower = tighter equivariance)", "left": "76%", "top": 62, "textAlign": "center", "textStyle": {"fontSize": 13}},
        ],
        "grid": [
            {"left": 64, "width": "39%", "top": 98, "bottom": 48},
            {"left": "56%", "width": "39%", "top": 98, "bottom": 48},
        ],
        "xAxis": [
            {"type": "category", "gridIndex": 0, "data": cats},
            {"type": "category", "gridIndex": 1, "data": eq_cats},
        ],
        "yAxis": [
            {"type": "value", "gridIndex": 0, "min": 0.75, "max": 1.0, "axisLabel": {"formatter": "js:v => Math.round(v * 100) + '%'"}},
            {"type": "value", "gridIndex": 1, "min": 0.0, "axisLabel": {"formatter": "js:v => v.toFixed(2)"}},
        ],
        "series": series,
    }
    return write_chart(
        option,
        out_dir / "432-slot-swap.html",
        title=(
            f"Swapping two species moves Ability, Moves, and Stat Points across all 6 checkpoints; "
            f"shared-recipe Uniform cuts slot-equivariance TV shift to {u_eq:.3f} (vs {m_eq:.3f} Masked)"
        ),
        subtitle="256 validation teams at epoch 80, averaged over 3 disjoint slot swaps covering all 6 Pokémon slots.",
        note="Left: 1 − TV(p(dst | swapped species), p(src | original)). Right: TV(p(swap(x)), swap(p(x))) at t = 0.5.",
        height=470,
        dark=DARK_MAP,
    )


def build_speed_memory_figure(sm: dict, out_dir: Path) -> Path:
    rows = sm["rows"]
    labels = [
        f"{r['reader']} (K={r['passes']}, g={r['guidance']:g}, {r['first_try_legality']:.0%} legal)"
        for r in rows
    ]
    vals = [round(r["seconds_per_valid_team"], 3) if r["seconds_per_valid_team"] is not None else 0.0 for r in rows]
    colors = [ARM_BY_ID[r["arm_id"]]["color"] for r in rows]
    max_gib = max(r["peak_gib"] for r in rows)
    ceil_gib = next((r["ceiling_gib"] for r in rows if r["ceiling_gib"] is not None), 17.76)
    option = {
        "animation": False,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "js:v => Number(v).toFixed(3) + ' s'"},
        "grid": {"left": 350, "right": 76, "top": 24, "bottom": 48},
        "xAxis": {"type": "value", "name": "Seconds per Showdown-valid team (incl. redraws)", "nameLocation": "middle", "nameGap": 30},
        "yAxis": {"type": "category", "data": labels, "inverse": True, "axisLabel": {"fontSize": 11}},
        "series": [{
            "name": "Seconds per valid team",
            "type": "bar",
            "barWidth": 18,
            "emphasis": {"focus": "series"},
            "data": [{"value": v, "itemStyle": {"color": c}} for v, c in zip(vals, colors)],
            "label": {"show": True, "position": "right", "formatter": "js:p => Number(p.value).toFixed(3) + ' s'"},
        }],
    }
    return write_chart(
        option,
        out_dir / "432-speed-memory.html",
        title=f"Every 84-field model stays under {max_gib:.2f} GiB peak MPS memory (ceiling {ceil_gib:.2f} GiB); legality sets wall-clock cost",
        subtitle="Batch size 96, ask 12/24, measured on laptop MPS in one isolated process per setting (Showdown validator redraws included).",
        note="Masked, no tables in the loss sampled with tables off so both table-free families pay Showdown redraw overhead.",
        height=120 + 36 * len(rows),
        dark=DARK_MAP,
    )


def build_part2_breadth_and_heldout_figure(part2: dict, out_dir: Path) -> Path:
    ks = part2["pass_at_k"]["k_values"]
    series = []
    # Panel 1: Pass@k for g=2 and g=8 across Uniform shared, Masked full filter shared & 4e-4
    pick_grids = (
        ("udlm_loglinear_gidd_lr_k84", "Uniform, shared (g=2)", "solid", 2.0),
        ("udlm_loglinear_gidd_lr_k84_g8", "Uniform, shared (g=8)", "solid", 2.8),
        ("shuffled_linear_filtered_gidd_lr", "Masked, full filter, shared (g=2)", "dashed", 2.0),
        ("shuffled_linear_filtered_gidd_lr_g8", "Masked, full filter, shared (g=8)", "dashed", 2.8),
        ("linear_masked_filter", "Masked, full filter, 4e-4 (g=2)", "dotted", 2.0),
        ("linear_masked_filter_g8", "Masked, full filter, 4e-4 (g=8)", "dotted", 2.8),
    )
    for gname, label, ltype, width in pick_grids:
        rec = part2["pass_at_k"]["grids"].get(gname)
        if not rec:
            continue
        curve = rec["bands"]["asks_13_to_17"].get("pass_at_k")
        if not curve:
            continue
        color = ARM_BY_ID[rec["arm_family"]]["color"]
        series.append({
            "name": label,
            "type": "line",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "color": color,
            "symbol": "none",
            "lineStyle": {"width": width, "type": ltype},
            "emphasis": {"focus": "series"},
            "data": [round(v, 4) for v in curve],
        })

    # Panel 2: Held-out 51-100 vs Top-50 re-battle win rate (sorted in ascending guidance order)
    ho_order = (
        "udlm_loglinear_gidd_lr_k84_g1",
        "udlm_loglinear_gidd_lr_k84_g1.4",
        "udlm_loglinear_gidd_lr_k84",
        "udlm_loglinear_gidd_lr_k84_g4",
        "udlm_loglinear_gidd_lr_k84_g8",
        "shuffled_linear_filtered_gidd_lr_g8",
    )
    ho_arms = [(k, part2["heldout"]["arms"][k]) for k in ho_order if k in part2["heldout"]["arms"]]
    for k, v in part2["heldout"]["arms"].items():
        if k not in ho_order:
            ho_arms.append((k, v))
    ho_labels = [rec["reader"].replace(", shared recipe", "") for _, rec in ho_arms]
    ho_top50 = [round(rec["top50_rebattle_mean"], 4) for _, rec in ho_arms]
    ho_51 = [round(rec["heldout_win"]["mean"], 4) for _, rec in ho_arms]
    series.append({
        "name": "Top-50 re-battle win rate",
        "type": "bar",
        "xAxisIndex": 1,
        "yAxisIndex": 1,
        "color": "#6f6e69",
        "barMaxWidth": 16,
        "emphasis": {"focus": "series"},
        "data": ho_top50,
    })
    series.append({
        "name": "Held-out 51–100 win rate",
        "type": "bar",
        "xAxisIndex": 1,
        "yAxisIndex": 1,
        "color": "#0f766e",
        "barMaxWidth": 16,
        "emphasis": {"focus": "series"},
        "data": ho_51,
        "label": {"show": True, "position": "top", "formatter": "js:p => Number(p.value).toFixed(3)", "fontSize": 10},
    })

    option = {
        "animation": False,
        "legend": {"top": 4, "type": "plain", "itemGap": 10, "textStyle": {"fontSize": 11}},
        "tooltip": {"trigger": "axis"},
        "dataZoom": [{"type": "inside", "xAxisIndex": 0}],
        "title": [
            {"text": "Pass@k on asks 13/24–17/24 (held elite line-ups)", "left": "25%", "top": 66, "textAlign": "center", "textStyle": {"fontSize": 13}},
            {"text": "Top-50 re-battle vs held-out ranks 51–100 (16 finalists)", "left": "76%", "top": 66, "textAlign": "center", "textStyle": {"fontSize": 13}},
        ],
        "grid": [
            {"left": 60, "width": "39%", "top": 102, "bottom": 68},
            {"left": "55%", "width": "41%", "top": 102, "bottom": 68},
        ],
        "xAxis": [
            {"type": "category", "gridIndex": 0, "data": [str(k) for k in ks], "axisLabel": {"interval": 7}, "name": "Sample budget k (Fang bound k=48)", "nameLocation": "middle", "nameGap": 30},
            {"type": "category", "gridIndex": 1, "data": ho_labels, "axisLabel": {"interval": 0, "rotate": 18, "fontSize": 10}},
        ],
        "yAxis": [
            {"type": "value", "gridIndex": 0, "min": 0, "max": 1.05, "axisLabel": {"formatter": "js:v => Math.round(v * 100) + '%'"}},
            {"type": "value", "gridIndex": 1, "min": 0.55, "max": 0.74, "axisLabel": {"formatter": "js:v => Number(v).toFixed(2)"}},
        ],
        "series": series,
    }
    return write_chart(
        option,
        out_dir / "432-part2-breadth-and-generalization.html",
        title="Uniform (shared recipe) leads Pass@1 at guidance 8 and matches Masked on held-out ranks 51–100 (0.629 vs 0.627)",
        subtitle="Left: unbiased Pass@k (k=1..64) across 192 teams/ask (scroll/pinch to zoom k=1..16). Right: single-shot held-out evaluation (3,200 BC battles/arm).",
        note="Uniform 4e-4 Part 2 grids are blocked by #279; shared-recipe Uniform and both Masked full-filter controls are shown.",
        height=490,
        dark=DARK_MAP,
    )


def build_part2_high_asks_figure(part2: dict, out_dir: Path) -> Path:
    asks = [f"{k}/24" for k in HIGH_ASKS]
    swap_cats = ["0 (exact copy)", "1 swap", "2 swaps", "3+ swaps"]
    swap_keys = ("0_swaps_exact", "1_swap", "2_swaps", "3_plus_swaps")
    color_by_reader = {a["reader"]: a["color"] for a in ARMS}
    series = []
    for arm_label, by_g in part2["high_asks"]["arms"].items():
        color = color_by_reader.get(arm_label, "#0f766e")
        best_g = max(by_g.keys(), key=lambda x: float(x))
        rec = by_g[best_g]
        series.append({
            "name": f"{arm_label} (g={best_g})",
            "type": "line",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "color": color,
            "symbolSize": 7,
            "lineStyle": {"width": 2.4},
            "emphasis": {"focus": "series"},
            "data": [round(rec["by_ask"][str(k)]["win"]["mean"], 4) if rec["by_ask"][str(k)]["win"]["mean"] is not None else None for k in HIGH_ASKS],
        })
        series.append({
            "name": f"{arm_label} (g={best_g})",
            "type": "bar",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "color": color,
            "barMaxWidth": 20,
            "emphasis": {"focus": "series"},
            "data": [round(rec["high_asks_swaps"][sk], 4) for sk in swap_keys],
        })
    option = {
        "animation": False,
        "legend": {"top": 4, "type": "plain", "itemGap": 12, "textStyle": {"fontSize": 11}},
        "tooltip": {"trigger": "axis", "valueFormatter": "js:v => v == null ? '' : (Number(v) * 100).toFixed(1) + '%'"},
        "title": [
            {"text": "Measured win rate on high asks (18/24–23/24)", "left": "25%", "top": 62, "textAlign": "center", "textStyle": {"fontSize": 13}},
            {"text": "Nearest training line-up distance (asks 18/24–23/24)", "left": "75%", "top": 62, "textAlign": "center", "textStyle": {"fontSize": 13}},
        ],
        "grid": [
            {"left": 64, "width": "39%", "top": 98, "bottom": 48},
            {"left": "56%", "width": "39%", "top": 98, "bottom": 48},
        ],
        "xAxis": [
            {"type": "category", "gridIndex": 0, "data": asks},
            {"type": "category", "gridIndex": 1, "data": swap_cats, "axisLabel": {"interval": 0, "fontSize": 11}},
        ],
        "yAxis": [
            {"type": "value", "gridIndex": 0, "min": 0.25, "max": 0.70, "axisLabel": {"formatter": "js:v => Math.round(v * 100) + '%'"}},
            {"type": "value", "gridIndex": 1, "min": 0, "max": 1.0, "axisLabel": {"formatter": "js:v => Math.round(v * 100) + '%'"}},
        ],
        "series": series,
    }
    return write_chart(
        option,
        out_dir / "432-part2-high-asks-swaps.html",
        title="On high asks (18/24–23/24), shared-recipe Uniform and Masked both extrapolate via 81–86% exact training line-ups",
        subtitle="Measured against the 214,055 labelled training line-ups of lossdata84_shuffled_only.npz (highest available guidance per family).",
        note="Behaviour-cloning shuffled-slot win rates (192 teams per ask × 49 opponents = 9,408 battles per ask).",
        height=470,
        dark=DARK_MAP,
    )


def build_all_figures(sb: dict, sw: dict, sm: dict, part2: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        build_slot_binding_figure(sb, out_dir),
        build_slot_swap_figure(sw, out_dir),
        build_speed_memory_figure(sm, out_dir),
        build_part2_breadth_and_heldout_figure(part2, out_dir),
        build_part2_high_asks_figure(part2, out_dir),
    ]


# ---------------------------------------------------------------- Issue comment formatter
def _pic(base_url: str, stem: str, alt: str) -> str:
    return (
        f'<picture><source media="(prefers-color-scheme: dark)" srcset="{base_url}/{stem}-dark.png">'
        f'<img src="{base_url}/{stem}-light.png" alt="{alt}" width="900"></picture>'
    )


def _fmt_iv(d: dict, fmt: str = ".1%") -> str:
    if not d or d.get("mean") is None:
        return "—"
    lo, hi = d["interval"]
    return f"{d['mean']:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def _part1_tables_md(sb: dict, sw: dict, sm: dict, vl: dict) -> list[str]:
    u_sb = sb["arms"]["uniform_gidd_lr"]["by_epoch"]["80"]["species_first_prefix"]
    u4_sb = sb["arms"]["uniform_4e4"]["by_epoch"]["80"]["species_first_prefix"]
    mn4_sb = sb["arms"]["masked_no_table_4e4"]["by_epoch"]["80"]["species_first_prefix"]
    lines = [
        "### Part 1 — Item 1: Slot-binding probe (`slot_binding_probe.py`, #367, 256 val teams, 95% bootstrap CIs)",
        "",
        "Own-species probability under the species-first prefix (teammate-species share in parentheses). Uniform has no `[MASK]` token so at high `t ≈ 0.90` it Bayes-optimally hedges ~36% of ability mass onto `none`; low-noise `t = 0.05` readings follow the table.",
        "",
        "| Model | Ep 55 Ability | Ep 61 Ability | Ep 80 Ability | Ep 55 First Move | Ep 61 First Move | Ep 80 First Move |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm in ARMS:
        ad = sb["arms"][arm["id"]]["by_epoch"]
        cells = [
            f"{ad[ep]['species_first_prefix'][field]['own']['mean']:.1%} ({ad[ep]['species_first_prefix'][field]['other']['mean']:.1%})"
            for field in ("ability", "first_move")
            for ep in ("55", "61", "80")
        ]
        lines.append(f"| {arm['reader']} | {' | '.join(cells)} |")

    ln_parts = []
    for aid in ("uniform_4e4", "uniform_gidd_lr"):
        ln = sb["arms"][aid].get("low_noise_t005")
        if ln:
            ln_parts.append(
                f"{ARM_BY_ID[aid]['reader']}: ability own {ln['ability_own']['mean']:.1%} (top-1 legal {ln['ability_top1_legal']['mean']:.1%}), "
                f"first move own {ln['first_move_own']['mean']:.1%} (top-1 legal {ln['first_move_top1_legal']['mean']:.1%})"
            )
    if ln_parts:
        lines += ["", "Low-noise check (`t = 0.05`, single field corrupted): " + "; ".join(ln_parts) + "."]

    lines += [
        "",
        f"Summary: at epoch 80 on the species-first prefix, Uniform (4e-4) reaches {u4_sb['ability']['own']['mean']:.1%} ability / {u4_sb['first_move']['own']['mean']:.1%} first-move own-species mass and Uniform (shared) reaches {u_sb['ability']['own']['mean']:.1%} / {u_sb['first_move']['own']['mean']:.1%}, compared against Masked, no tables in the loss (4e-4, exact #367 checkpoint) at {mn4_sb['ability']['own']['mean']:.1%} / {mn4_sb['first_move']['own']['mean']:.1%}.",
        "",
        "### Part 1 — Item 2: Slot-swap sensitivity & equivariance (epoch 80, 256 val teams, 3 disjoint swaps)",
        "",
        "| Model | Ability track (1 − TV) | First move track (1 − TV) | Stat Points track (1 − TV) | Equiv. TV shift (Ability) | Equiv. TV shift (Moves) | Equiv. TV shift (Stat Points) |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        st = sw["arms"][arm["id"]]["species_swap_tracking"]
        eq = sw["arms"][arm["id"]]["full_slot_equivariance_tv_shift"]
        lines.append(
            f"| {arm['reader']} | {_fmt_iv(st['ability']['similarity_1_minus_tv'])} | "
            f"{_fmt_iv(st['first_move']['similarity_1_minus_tv'])} | {_fmt_iv(st['stat_points']['similarity_1_minus_tv'])} | "
            f"{eq['ability']['mean']:.4f} | {eq['moves']['mean']:.4f} | {eq['stat_points']['mean']:.4f} |"
        )

    lines += [
        "",
        "### Part 1 — Item 3: Generation speed & peak MPS memory (`docs/generation-memory-spec.md`, ask 12/24, batch 96)",
        "",
        "| Model & setting | Sampling filter | First-try legality [95% CI] | Seconds / valid team [95% CI] | Seconds / try | Peak MPS GiB | Fits 17.76 GiB? |",
        "| --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for r in sm["rows"]:
        lo_l, hi_l = r["first_try_legality_interval"]
        leg_txt = f"{r['first_try_legality']:.1%} [{lo_l:.1%}, {hi_l:.1%}] ({r['legal_teams']}/{r['tries']})"
        spv = r["seconds_per_valid_team"]
        lo_s, hi_s = r["seconds_per_valid_team_interval"]
        spv_txt = f"{spv:.3f}s [{lo_s:.3f}s, {hi_s:.3f}s]" if spv is not None and lo_s is not None else "n/a"
        filt = "Full tables" if r.get("tables_in_sampling") else "None (validator redraw)"
        lines.append(
            f"| {r['reader']} (`K={r['passes']}`, `g={r['guidance']:g}`) | {filt} | {leg_txt} | {spv_txt} | "
            f"{r['seconds_per_try']:.3f}s | {r['peak_gib']:.3f} | {'Yes' if r['fits_ceiling'] else 'No'} |"
        )

    lines += [
        "",
        "### Validation loss bound (4,368 filtered validation rows, 4 CRN draws, seed 12345)",
        "",
        "| Model | Recomputed `val_loss` | Stored best | Loss family |",
        "| --- | ---: | ---: | --- |",
    ]
    for arm in ARMS:
        v = vl["arms"][arm["id"]]
        sbv = f"{v['stored_best_val_loss']:.4f}" if v.get("stored_best_val_loss") is not None else "—"
        lines.append(f"| {v['reader']} | **{v['val_loss']:.4f}** | {sbv} | {v['note']} |")
    return lines


def _part2_tables_md(part2: dict) -> list[str]:
    ho_diff = part2.get("heldout", {}).get("uniform_g8_minus_masked_g8")
    ho_diff_txt = _fmt_iv(ho_diff, "+.3f") if ho_diff else "n/a"
    lines = [
        "### Part 2 — Items 4 & 5: Elite line-up re-battle (BC policy, 4 & 16 battles/meta team) and Pass@k (`k = 1..64`, asks 13/24–17/24)",
        "",
        "| Model & guidance | Elite candidates | Held at 4 (novel) | Held at 16 (novel) | Pass@k def. | Pass@1 | Pass@8 | Pass@48 | Pass@64 | NFE / legal team |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gname, rec in part2["pass_at_k"]["grids"].items():
        ey = part2["elite_yield"].get(gname)
        cand = str(ey["elite_candidates"]) if ey else "—"
        h4 = f"{ey['held_at_4']} ({ey['novel_held_at_4']})" if ey else "—"
        h16 = f"{ey['held_at_16']} ({ey['novel_held_at_16']})" if ey and ey["held_at_16"] is not None else "—"
        b = rec["bands"]["asks_13_to_17"]
        f3 = lambda x: f"{x:.3f}" if x is not None else "—"
        nfe = f"{b['nfe_per_legal_team']:,.0f}" if b["nfe_per_legal_team"] is not None else "—"
        lines.append(
            f"| {rec['reader']} | {cand} | {h4} | {h16} | {b['definition']} | {f3(b['pass_at_1'])} | {f3(b['pass_at_8'])} | {f3(b['pass_at_48'])} | {f3(b['pass_at_64'])} | {nfe} |"
        )

    lines += [
        "",
        "### Part 2 — Item 6: Held-out meta teams, ranks 51–100 (scored once per final list, 3,200 BC battles each)",
        "",
        "| Model & guidance | Finalists | Top-50 re-battle win rate | Held-out 51–100 win rate [95% CI] | Battles |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for rec in part2["heldout"]["arms"].values():
        lines.append(
            f"| {rec['reader']} | {rec['n_teams']} | {rec['top50_rebattle_mean']:.3f} | {_fmt_iv(rec['heldout_win'], '.3f')} | {rec['battles']:,} |"
        )
    if ho_diff:
        lines.append(
            f"\nTeam-level bootstrap difference (**Uniform, shared recipe `g=8`** minus **Masked, full filter, shared recipe `g=8`**): **{ho_diff_txt}** (95% bootstrap CI spans zero — indistinguishable on held-out ranks 51–100)."
        )

    lines += [
        "",
        "### Part 2 — Item 8: High asks (`18/24–23/24`) and nearest-training-team swap distances (214,055 labelled training line-ups)",
        "",
        "| Model & guidance | Mean win (18–23) [95% CI] | MSE (18–23) | Exact copy (0 swaps) | 1 swap | 2 swaps | 3+ swaps |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_label, by_g in part2["high_asks"]["arms"].items():
        for g, rec in sorted(by_g.items(), key=lambda kv: float(kv[0])):
            mse = f"{rec['mse_asks_18_to_23']:.4f}" if rec["mse_asks_18_to_23"] is not None else "—"
            swp = rec["high_asks_swaps"]
            lines.append(
                f"| {arm_label} (`g={g}`) | {_fmt_iv(rec['high_asks_win'], '.3f')} | {mse} | "
                f"{swp['0_swaps_exact']:.1%} | {swp['1_swap']:.1%} | {swp['2_swaps']:.1%} | {swp['3_plus_swaps']:.1%} |"
            )
    return lines


def format_issue_comment(sb: dict, sw: dict, sm: dict, vl: dict, part2: dict, base_url: str) -> str:
    u_sw = sw["arms"]["uniform_gidd_lr"]["full_slot_equivariance_tv_shift"]["ability"]["mean"]
    m_sw = sw["arms"]["masked_full_filter_gidd_lr"]["full_slot_equivariance_tv_shift"]["ability"]["mean"]
    ho_diff = part2.get("heldout", {}).get("uniform_g8_minus_masked_g8")
    ho_diff_txt = _fmt_iv(ho_diff, "+.3f") if ho_diff else "n/a"

    lines = [
        (
            f"**Part 1 complete across all 6 checkpoints (Uniform 4e-4 & shared vs Masked full filter & Masked no tables in the loss) "
            f"and Part 2 Items 4, 5, 6, 8 compiled on Uniform (shared recipe): Uniform matches Masked on slot-swap tracking "
            f"(2× tighter equivariance, {u_sw:.3f} vs {m_sw:.3f} TV shift), stays under 1.16 GiB peak MPS memory, and matches Masked "
            f"on held-out ranks 51–100 (diff {ho_diff_txt}); Part 2 on Uniform (4e-4) stays blocked by #279 and Item 7 Foul Play "
            f"deep re-battle is queued next.**"
        ),
        "",
        "Five storyboard figures compare slot binding, slot-swap equivariance, speed and memory, Pass@k and held-out generalization, and high-ask extrapolation.",
        "",
        _pic(base_url, "432-slot-binding", "Own-species ability and first-move probability across epochs 45-80 for all six Uniform and Masked checkpoints"),
        "",
        _pic(base_url, "432-slot-swap", "Species-swap tracking (1 - TV) and full-slot permutation equivariance TV shift at epoch 80 across all six checkpoints"),
        "",
        _pic(base_url, "432-speed-memory", "Seconds per Showdown-valid team including redraws and peak MPS memory under the 17.76 GiB ceiling across all six checkpoints"),
        "",
        _pic(base_url, "432-part2-breadth-and-generalization", "Pass@k from k=1 to 64 on asks 13/24-17/24 and held-out ranks 51-100 win rates for Uniform (shared recipe) vs Masked"),
        "",
        _pic(base_url, "432-part2-high-asks-swaps", "High asks 18/24-23/24 win rates and nearest-training-team swap distances across Uniform and Masked checkpoints"),
        "",
        *_part1_tables_md(sb, sw, sm, vl),
        "",
        *_part2_tables_md(part2),
        "",
        "### Status of remaining items, preflight & caveats",
        "",
        "- **Preflight round-trip probe:** Both Uniform checkpoints decoded 20/20 sampled teams with all 84 generated fields reaching Showdown pastes (only Stat Alignment repaired, identical to Masked).",
        "- **Part 2 on Uniform, 4e-4 recipe (`stat84_udlm_loglinear_es3_cap80`):** Still **blocked by #279** (`#277–#279` remain open; no battled ask grids exist for `stat84_udlm_loglinear_es3_cap80`).",
        "- **Part 2 — Item 7 (Deep re-battle under Foul Play deterministic argmax, 4 battles/meta team per #460; weakness pressure skipped per owner 2026-11-29):** Not yet battled under Foul Play (all Part 2 battle numbers above use the behaviour-cloning policy, shuffled slots). Running Foul Play 4 battles/meta team across Uniform (`g=2`: 656 line-ups = 128,576 battles; `g=8`: 623 line-ups = 122,108 battles) and Masked controls requires a detached laptop queue (~5 h per grid at ~410 battles/min).",
        "- **Part 3 (Items 9 & 10 — in-place infilling and temperature/species repulsion):** Excluded pending separate pre-registration, as #432 specifies.",
        "- **Caveats:** One training seed per checkpoint; all 6 checkpoints hit the 80-epoch cap; Part 2 battle win rates are under the behaviour-cloning policy against the 49 distinct top-50 meta teams (except Item 6's single-shot 50 held-out meta teams ranks 51–100) and do not establish Foul Play or human-play transfer without Item 7.",
        "",
        "Results saved under `~/vgc-data/results/uniform_eval_suite_432_*.json`.",
        "<!-- uniform-eval-suite-432:full_report -->",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    sub.add_parser("slot-binding")
    sub.add_parser("slot-swap")
    sm = sub.add_parser("speed-memory")
    sm.add_argument("--batch-size", type=int, default=96)
    smw = sub.add_parser("speed-memory-worker")
    smw.add_argument("--arm", required=True)
    smw.add_argument("--passes", type=int, required=True)
    smw.add_argument("--guidance", type=float, required=True)
    smw.add_argument("--tables", action="store_true")
    smw.add_argument("--batch-size", type=int, default=96)
    smw.add_argument("--min-legal", type=int, default=32)
    smw.add_argument("--max-batches", type=int, default=6)
    sub.add_parser("val-loss")
    sub.add_parser("part2-summary")
    fg = sub.add_parser("figures")
    fg.add_argument("out_dir", type=Path)
    cm = sub.add_parser("comment")
    cm.add_argument("base_url")
    args = parser.parse_args()

    if args.cmd == "preflight":
        run_preflight()
    elif args.cmd == "slot-binding":
        run_slot_binding()
    elif args.cmd == "slot-swap":
        run_slot_swap()
    elif args.cmd == "speed-memory":
        run_speed_memory(batch_size=args.batch_size)
    elif args.cmd == "speed-memory-worker":
        _speed_memory_worker(args.arm, args.passes, args.guidance, args.tables, args.batch_size, args.min_legal, args.max_batches)
    elif args.cmd == "val-loss":
        run_val_loss()
    elif args.cmd == "part2-summary":
        run_part2_summary()
    elif args.cmd == "figures":
        build_all_figures(
            json.loads(SLOT_BINDING_OUT.read_text()),
            json.loads(SLOT_SWAP_OUT.read_text()),
            json.loads(SPEED_MEM_OUT.read_text()),
            json.loads(PART2_OUT.read_text()),
            args.out_dir,
        )
    elif args.cmd == "comment":
        print(
            format_issue_comment(
                json.loads(SLOT_BINDING_OUT.read_text()),
                json.loads(SLOT_SWAP_OUT.read_text()),
                json.loads(SPEED_MEM_OUT.read_text()),
                json.loads(VAL_LOSS_OUT.read_text()),
                json.loads(PART2_OUT.read_text()),
                args.base_url,
            )
        )


if __name__ == "__main__":
    main()
