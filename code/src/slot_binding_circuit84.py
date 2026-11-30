"""Mechanistic Pokémon-to-field matching circuit emergence and causal head ablation (84-field diffusion).

Measures and plots three stages of Pokémon-to-field matching circuit formation across the shared
5e-4 -> 5e-5 cosine learning-rate recipe checkpoints (issues #431, #438, map #270):
  1. Training vs validation loss cliffs and per-epoch unconstrained legality across epochs 1..80;
  2. Per-layer, per-head same-slot species attention across 25 saved epoch checkpoints
     (Masked, no tables in loss; Uniform; and Masked, full filter);
  3. Exact causal head ablation (zeroing columns of self_attn.out_proj.weight) on the top-k
     matching heads vs 3x layer-matched non-matching head controls, with Wilson 95% intervals.

Pure scoring, layer-matched control selection, ablation, and ECharts figure helpers load no
/tmp/vgc-pilot or ~/vgc-data modules at import time so CI unit tests run cleanly on CPU.

Usage (from code/):
    /tmp/vgc-pilot/.venv/bin/python src/slot_binding_circuit84.py --figures-only
    /tmp/vgc-pilot/.venv/bin/python src/slot_binding_circuit84.py --measure-attention --measure-ablation
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from checkpoints import load_checkpoint
from echarts_chart import write_chart

RES_DIR = Path.home() / "vgc-data/results"
CURVES_PATH = RES_DIR / "slot_binding_training_curves.json"
CIRCUIT_PATH = RES_DIR / "slot_binding_attention_circuit.json"
ABLATION_PATH = RES_DIR / "slot_binding_causal_ablation.json"
MEAN_ABLATION_PATH = RES_DIR / "slot_binding_mean_ablation.json"
FIG_DIR = HERE.parent / "docs/figures/slot_binding_circuit"

PROBE_EPOCHS = (
    1, 10, 20, 30, 35, 38, 40, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 54, 56, 58, 60, 65, 70, 80,
)
ABLATION_KS = (0, 1, 2, 4, 8, 12)
SPECIES_COLS = (0, 8, 16, 24, 32, 40)
SLOT_QUERY_OFFSETS = (1, 2, 3, 4, 5, 6)  # ability, item, and four moves per slot
ACTIVE_OWN_MIN = 0.25
ACTIVE_SEL_MIN = 0.70

ARM_SPECS = (
    dict(
        arm_id="masked_no_table",
        reader="Masked, no tables in loss (shared 5e-4 -> 5e-5 recipe)",
        checkpoint="stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80",
        is_uniform=False,
    ),
    dict(
        arm_id="uniform_gidd",
        reader="Uniform (shared 5e-4 -> 5e-5 recipe)",
        checkpoint="stat84_udlm_loglinear_lr5e4_min5e5_es3_cap80",
        is_uniform=True,
    ),
    dict(
        arm_id="masked_full_filter",
        reader="Masked, full filter (shared 5e-4 -> 5e-5 recipe)",
        checkpoint="stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_es3_cap80",
        is_uniform=False,
    ),
)


def _git_commit_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        return None


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson_interval(successes, n, z=1.959963984540054):
    """Return [low, high] 95% Wilson score confidence interval for successes / n."""
    if n <= 0:
        return [0.0, 0.0]
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def slot_species_query_pairs():
    """Return (query_col, own_species_col, other_species_cols) for ability, item, and moves in all 6 slots."""
    pairs = []
    for slot_idx in range(6):
        own_sp = slot_idx * 8
        other_sp = [other_idx * 8 for other_idx in range(6) if other_idx != slot_idx]
        for offset in SLOT_QUERY_OFFSETS:
            pairs.append((slot_idx * 8 + offset, own_sp, other_sp))
    return pairs


def score_attention(attn_mat, pairs=None):
    """Score per-(layer, head) own-species attention, other-species sum, and selectivity."""
    pairs = slot_species_query_pairs() if pairs is None else pairs
    arr = np.asarray(attn_mat, dtype=np.float64)
    n_layer, n_head = arr.shape[:2]
    own = np.zeros((n_layer, n_head), dtype=np.float64)
    other = np.zeros((n_layer, n_head), dtype=np.float64)
    for query_col, own_sp, other_sp in pairs:
        own += arr[:, :, query_col, own_sp]
        other += arr[:, :, query_col, other_sp].sum(axis=-1)
    own /= len(pairs)
    other /= len(pairs)
    selectivity = own / np.maximum(own + other, 1e-12)
    return own, other, selectivity


def rank_heads(own_matrix):
    """Rank all (layer, head) pairs descending by own-species attention mass."""
    mat = np.asarray(own_matrix, dtype=np.float64)
    ranked = [
        (float(mat[layer_idx, head_idx]), layer_idx, head_idx)
        for layer_idx in range(mat.shape[0])
        for head_idx in range(mat.shape[1])
    ]
    ranked.sort(reverse=True)
    return ranked


def heads_by_layer(head_list):
    """Group [(layer, head), ...] into {layer: [head, ...]}."""
    grouped = {}
    for layer_idx, head_idx in head_list:
        grouped.setdefault(int(layer_idx), []).append(int(head_idx))
    return grouped


def select_layer_matched_control_heads(ablated_heads, sel_matrix, rng, max_selectivity=ACTIVE_SEL_MIN):
    """Pick one non-matching control head per ablated head, preferring the exact same layer.

    Excludes all ablated heads and any head with selectivity >= max_selectivity; if a layer has
    fewer eligible non-matching heads than ablated heads, falls back to the nearest layer with
    eligible non-matching heads (and only if all low-selectivity heads are exhausted, lowest
    remaining selectivity).
    """
    sel = np.asarray(sel_matrix, dtype=np.float64)
    n_layer, n_head = sel.shape
    excluded = {(int(l), int(h)) for l, h in ablated_heads}
    eligible_by_layer = {
        layer_idx: [
            (layer_idx, head_idx)
            for head_idx in range(n_head)
            if (layer_idx, head_idx) not in excluded and sel[layer_idx, head_idx] < max_selectivity
        ]
        for layer_idx in range(n_layer)
    }
    chosen = []
    used = set(excluded)
    for target_layer, _ in ablated_heads:
        target_layer = int(target_layer)
        layer_order = sorted(range(n_layer), key=lambda l: (abs(l - target_layer), l))
        pick = None
        for cand_layer in layer_order:
            avail = [pair for pair in eligible_by_layer[cand_layer] if pair not in used]
            if avail:
                pick = avail[int(rng.integers(0, len(avail)))]
                break
        if pick is None:
            fallback = [
                (float(sel[l, h]), l, h)
                for l in range(n_layer)
                for h in range(n_head)
                if (l, h) not in used
            ]
            fallback.sort()
            pick = (fallback[0][1], fallback[0][2])
        chosen.append(pick)
        used.add(pick)
    return chosen


def install_head_ablation(encoder, ablate_by_layer):
    """Zero exact head columns of self_attn.out_proj.weight inside a TransformerEncoder.

    Mathematically identical to zeroing head outputs right before W_O, while remaining
    compatible with PyTorch's fused TransformerEncoderLayer fast path.
    Returns a zero-argument restore() callback.
    """
    saved = {}
    with torch.no_grad():
        for layer_idx, heads in ablate_by_layer.items():
            if not heads:
                continue
            sa = encoder.layers[layer_idx].self_attn
            weight = sa.out_proj.weight
            saved[layer_idx] = weight.detach().clone()
            head_dim = sa.embed_dim // sa.num_heads
            for head_idx in heads:
                weight[:, head_idx * head_dim : (head_idx + 1) * head_dim].zero_()

    def restore():
        with torch.no_grad():
            for layer_idx, orig_w in saved.items():
                encoder.layers[layer_idx].self_attn.out_proj.weight.copy_(orig_w)

    return restore


def install_mean_ablation(encoder, ablate_by_layer, head_means):
    """Replace ablated head outputs with their precomputed position-specific means before out_proj.

    Args:
        encoder: norm_first nn.TransformerEncoder.
        ablate_by_layer: {layer_idx: [head_idx, ...]}.
        head_means: sequence of tensors [n_head, seq_len, head_dim] per layer.

    Returns:
        restore() callback that restores both out_proj.weight and layer.forward.
    """
    saved = {}
    with torch.no_grad():
        for layer_idx, heads in ablate_by_layer.items():
            if not heads:
                continue
            layer = encoder.layers[layer_idx]
            sa = layer.self_attn
            head_dim = sa.embed_dim // sa.num_heads
            orig_w = sa.out_proj.weight.detach().clone()
            orig_fwd = layer.forward
            mu_layer = head_means[layer_idx]
            const_add = torch.zeros((1, mu_layer.shape[1], sa.embed_dim), dtype=orig_w.dtype)
            for head_idx in heads:
                w_slice = orig_w[:, head_idx * head_dim : (head_idx + 1) * head_dim]
                const_add[0] += F.linear(mu_layer[head_idx].to(dtype=orig_w.dtype), w_slice)
                sa.out_proj.weight[:, head_idx * head_dim : (head_idx + 1) * head_dim].zero_()

            def _make_fwd(target_layer, add_tensor):
                def _fwd(src, src_mask=None, src_key_padding_mask=None, is_causal=False):
                    x = src + target_layer._sa_block(
                        target_layer.norm1(src), src_mask, src_key_padding_mask, is_causal=is_causal
                    )
                    x = x + add_tensor.to(device=x.device, dtype=x.dtype)
                    return x + target_layer._ff_block(target_layer.norm2(x))

                return _fwd

            layer.forward = _make_fwd(layer, const_add)
            saved[layer_idx] = (orig_fwd, orig_w)

    def restore():
        with torch.no_grad():
            for layer_idx, (orig_fwd, orig_w) in saved.items():
                layer = encoder.layers[layer_idx]
                layer.forward = orig_fwd
                layer.self_attn.out_proj.weight.copy_(orig_w)

    return restore


@torch.no_grad()
def run_encoder_with_attn(encoder, hidden):
    """Run a norm_first TransformerEncoder layer by layer, returning (final_hidden, batch_mean_attn)."""
    layer_attns = []
    h = hidden
    for layer in encoder.layers:
        h_norm = layer.norm1(h)
        sa_out, attn = layer.self_attn(h_norm, h_norm, h_norm, need_weights=True, average_attn_weights=False)
        layer_attns.append(attn.mean(dim=0).cpu().numpy())
        h = h + layer.dropout1(sa_out)
        h = h + layer._ff_block(layer.norm2(h))
    return h, np.stack(layer_attns, axis=0)


def _import_runtime():
    sys.path.insert(0, "/tmp/vgc-pilot/src")
    sys.path.insert(0, str(HERE))
    import asked_vs_got as X
    import diffusion84 as M
    import epoch_legality as EL
    from hps_generate import Validator
    import lossdown as L
    import sampler84 as S
    import team84 as T
    import uniform_diffusion84 as UM
    import uniform_math84 as UMath

    return dict(X=X, M=M, EL=EL, Validator=Validator, L=L, S=S, T=T, UM=UM, UMath=UMath)


@torch.no_grad()
def _extract_attn_weights(net, x_in, t_in, w_in, is_uniform, runtime):
    batch = x_in.shape[0]
    if is_uniform:
        dim = net.pos.shape[1]
        hidden = torch.empty(batch, 84, dim, dtype=net.pos.dtype)
        for key, cols in runtime["UMath"].FIELD_COLS.items():
            hidden[:, cols] = net.emb[key](x_in[:, cols])
        hidden = (
            hidden
            + net.pos.unsqueeze(0)
            + net.win_rate_vec(w_in).unsqueeze(1)
            + net.tproj(t_in.view(-1, 1).to(net.pos.dtype)).unsqueeze(1)
        )
    else:
        pos = net.position_vectors()
        dim = pos.shape[1]
        hidden = torch.empty(batch, 84, dim, dtype=pos.dtype)
        for key, cols in runtime["L"].COLS_BY_KEY.items():
            hidden[:, cols] = net.emb[key](x_in[:, cols])
        hidden[:, runtime["M"].STAT0 :] = net.stat_emb(x_in[:, runtime["M"].STAT0 :])
        hidden = (
            hidden
            + pos.unsqueeze(0)
            + net.wvec(w_in).unsqueeze(1)
            + net.tproj(t_in.view(-1, 1).float()).unsqueeze(1)
        )
    _, attns = run_encoder_with_attn(net.tr, hidden)
    return attns


def _prepare_validation_inputs(runtime, n_teams=64, seed=2026):
    vocab = runtime["T"].regulation_vocab()
    data = np.load(runtime["X"].RES / "lossdata84_shuffled_only.npz")
    mask = data["all_val"] & (~np.isnan(data["all_W"]))
    val_x = data["all_X"][mask]
    val_w = data["all_W"][mask]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(val_x), size=min(n_teams, len(val_x)), replace=False)
    x0 = torch.from_numpy(val_x[idx].astype(np.int64))
    w_in = torch.from_numpy(val_w[idx].astype(np.float32))
    t_78 = torch.full((len(x0),), 78.0 / 84.0, dtype=torch.float32)

    x_masked = torch.zeros_like(x0)
    x_masked[:, list(SPECIES_COLS)] = x0[:, list(SPECIES_COLS)]

    x_unif = runtime["UMath"].table_to_uniform(x0).clone()
    vsizes = runtime["UM"].real_vocab_sizes(vocab)
    gen = torch.Generator().manual_seed(seed)
    for col in range(84):
        if col not in SPECIES_COLS:
            key = next(k for k, cols in runtime["UMath"].FIELD_COLS.items() if col in cols)
            x_unif[:, col] = torch.randint(0, vsizes[key], (len(x0),), generator=gen)
    return vocab, x_masked, x_unif, t_78, w_in


def measure_attention_emergence(out_path=CIRCUIT_PATH, curves_path=CURVES_PATH, n_teams=64, seed=2026):
    """Measure per-layer, per-head same-slot species attention across 25 epochs for all three shared-recipe models."""
    torch.set_num_threads(2)
    rt = _import_runtime()
    vocab, x_masked, x_unif, t_78, w_in = _prepare_validation_inputs(rt, n_teams=n_teams, seed=seed)
    pairs = slot_species_query_pairs()
    commit = _git_commit_sha()
    results = dict(commit=commit, seed=seed, epochs=list(PROBE_EPOCHS), n_val_teams=len(x_masked), arms={})
    curves_payload = dict(commit=commit, arms={})

    for spec in ARM_SPECS:
        ck_stem = spec["checkpoint"]
        is_unif = spec["is_uniform"]
        final_path = Path(rt["L"].CK) / f"{ck_stem}.pt"
        ck_sha = _file_sha256(final_path)
        final_d = load_checkpoint(final_path, map_location="cpu")
        curves = final_d["info"]["curves"]
        curves_payload["arms"][spec["arm_id"]] = dict(
            reader=spec["reader"],
            checkpoint=ck_stem,
            checkpoint_sha256=ck_sha,
            legality_ask=final_d["info"].get("legality_ask", 0.531),
            legality_guidance=final_d["info"].get("legality_guidance", 1.0 if is_unif else 2.0),
            legality_passes=final_d["info"].get("legality_passes", 128 if is_unif else 84),
            curves=curves,
        )
        curves_by_ep = {row["epoch"]: row for row in curves}
        net_kw = final_d["info"]["net_kw"]
        net = rt["UM"].UniformNet84(vocab, **net_kw).eval() if is_unif else rt["M"].Net84(vocab, **net_kw).eval()
        x_in = x_unif if is_unif else x_masked

        by_epoch = {}
        ck_dir = Path(rt["L"].CK) / ck_stem
        for ep in PROBE_EPOCHS:
            ep_d = load_checkpoint(ck_dir / f"{ck_stem}_ep{ep:02d}.pt", map_location="cpu")
            net.load_state_dict(ep_d["members"][0]["sd"])
            attn = _extract_attn_weights(net, x_in, t_78, w_in, is_unif, rt)
            own, other, sel = score_attention(attn, pairs)
            best_idx = np.unravel_index(np.argmax(own), own.shape)
            row = curves_by_ep.get(ep, {})
            by_epoch[str(ep)] = dict(
                epoch=ep,
                val_loss=row.get("val_loss"),
                train_loss=row.get("train_loss"),
                legality=(1.0 - row["illegal_share"]) if row.get("illegal_share") is not None else None,
                best_head=[int(best_idx[0]), int(best_idx[1])],
                best_head_own_attn=float(own[best_idx]),
                best_head_other_sum_attn=float(other[best_idx]),
                best_head_selectivity=float(sel[best_idx]),
                top3_heads_own_attn=float(np.sort(own.ravel())[-3:].mean()),
                n_slot_binding_heads=int(((own > ACTIVE_OWN_MIN) & (sel > ACTIVE_SEL_MIN)).sum()),
                own_matrix=np.round(own, 4).tolist(),
                sel_matrix=np.round(sel, 4).tolist(),
            )
        results["arms"][spec["arm_id"]] = dict(
            reader=spec["reader"], checkpoint=ck_stem, checkpoint_sha256=ck_sha, is_uniform=is_unif, by_epoch=by_epoch
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    curves_path = Path(curves_path)
    curves_path.write_text(json.dumps(curves_payload, indent=2) + "\n")
    return results


def _eval_ablation_condition(
    sampler, rule_model, live_net, head_list, validator, rt, n_teams=64, seed=1234, is_uniform=False, head_means=None
):
    if head_means is None:
        restore = install_head_ablation(live_net.tr, heads_by_layer(head_list))
    else:
        restore = install_mean_ablation(live_net.tr, heads_by_layer(head_list), head_means)
    try:
        if is_uniform:
            xs = sampler.sample(n_teams, ask=0.5, guidance=1.0, seed=seed, passes=84)
        else:
            torch.manual_seed(seed)
            xs = sampler.sample(n_teams, ask=0.5, guidance=1.0)
        rows_tbl = xs.cpu().numpy()
        pastes = [sampler.to_paste(row)[0] for row in xs]
    finally:
        restore()
    errs_list = [rt["EL"].errors(e) if e else [] for e in (validator(p) for p in pastes)]
    n_legal = sum(1 for e in errs_list if not e)
    rs = rt["EL"].rule_shares(rule_model, rows_tbl)
    return dict(
        legality=round(n_legal / len(pastes), 4),
        legality_ci95=wilson_interval(n_legal, len(pastes)),
        errors_per_team=round(sum(len(e) for e in errs_list) / len(pastes), 3),
        ability_err=round(rs["ability the species can't have"], 4),
        move_err=round(rs["move the species can't learn"], 4),
        dup_species=round(rs["species used more than once"], 4),
        stat_over66=round(rs["Stat Points over 66"], 4),
    )


@torch.no_grad()
def _compute_head_means(net, x0, w0, is_uniform, vocab, rt, seed=999):
    """Estimate position-specific mean head outputs [n_head, 84, head_dim] per layer over t in {0.25, 0.5, 0.75}."""
    gen = torch.Generator().manual_seed(seed)
    vsizes = rt["UM"].real_vocab_sizes(vocab)
    x0_u = rt["UMath"].table_to_uniform(x0) if is_uniform else None
    acc = [None] * len(net.tr.layers)
    t_grid = (0.25, 0.5, 0.75)
    for t_scalar in t_grid:
        t_in = torch.full((len(x0),), t_scalar, dtype=torch.float32)
        if is_uniform:
            x_in = x0_u.clone()
            corrupt = torch.rand((len(x0), 84), generator=gen) < t_scalar
            for col in range(84):
                key = next(k for k, cols in rt["UMath"].FIELD_COLS.items() if col in cols)
                rand_tok = torch.randint(0, vsizes[key], (len(x0),), generator=gen)
                x_in[:, col] = torch.where(corrupt[:, col], rand_tok, x_in[:, col])
            hidden = _embed_uniform(net, x_in, t_in, w0, rt)
        else:
            x_in = x0.clone()
            x_in[torch.rand((len(x0), 84), generator=gen) < t_scalar] = 0
            hidden = _embed_masked(net, x_in, t_in, w0, rt)
        for layer_idx, layer in enumerate(net.tr.layers):
            sa = layer.self_attn
            nh, hd = sa.num_heads, sa.embed_dim // sa.num_heads
            q, k, v = F.linear(layer.norm1(hidden), sa.in_proj_weight, sa.in_proj_bias).chunk(3, dim=-1)
            q = q.view(len(x0), 84, nh, hd).transpose(1, 2)
            k = k.view(len(x0), 84, nh, hd).transpose(1, 2)
            v = v.view(len(x0), 84, nh, hd).transpose(1, 2)
            heads_out = F.scaled_dot_product_attention(q, k, v)
            mean_batch = heads_out.mean(dim=0)
            acc[layer_idx] = mean_batch if acc[layer_idx] is None else acc[layer_idx] + mean_batch
            sa_out = F.linear(
                heads_out.transpose(1, 2).contiguous().view(len(x0), 84, sa.embed_dim),
                sa.out_proj.weight,
                sa.out_proj.bias,
            )
            hidden = hidden + sa_out
            hidden = hidden + layer._ff_block(layer.norm2(hidden))
    return [item / len(t_grid) for item in acc]


def _embed_uniform(net, x_in, t_in, w_in, rt):
    dim = net.pos.shape[1]
    hidden = torch.empty(x_in.shape[0], 84, dim, dtype=net.pos.dtype)
    for key, cols in rt["UMath"].FIELD_COLS.items():
        hidden[:, cols] = net.emb[key](x_in[:, cols])
    return (
        hidden
        + net.pos.unsqueeze(0)
        + net.win_rate_vec(w_in).unsqueeze(1)
        + net.tproj(t_in.view(-1, 1).to(net.pos.dtype)).unsqueeze(1)
    )


def _embed_masked(net, x_in, t_in, w_in, rt):
    pos = net.position_vectors()
    hidden = torch.empty(x_in.shape[0], 84, pos.shape[1], dtype=pos.dtype)
    for key, cols in rt["L"].COLS_BY_KEY.items():
        hidden[:, cols] = net.emb[key](x_in[:, cols])
    hidden[:, rt["M"].STAT0 :] = net.stat_emb(x_in[:, rt["M"].STAT0 :])
    return (
        hidden
        + pos.unsqueeze(0)
        + net.wvec(w_in).unsqueeze(1)
        + net.tproj(t_in.view(-1, 1).float()).unsqueeze(1)
    )


def measure_mean_ablation(ablation_path=ABLATION_PATH, out_path=MEAN_ABLATION_PATH, ks=(8, 12), n_teams=64, seed=1234):
    """Run paired mean-ablation verification on the exact head sets recorded in slot_binding_causal_ablation.json."""
    torch.set_num_threads(4)
    rt = _import_runtime()
    rt["M"].DEV = torch.device("cpu")
    rt["UM"].DEV = torch.device("cpu")
    vocab = rt["T"].regulation_vocab()
    corpus = rt["X"].setup()[0]
    ab_data = json.loads(Path(ablation_path).read_text())
    val_npz = np.load(rt["X"].RES / "lossdata84_shuffled_only.npz")
    mask = val_npz["all_val"] & (~np.isnan(val_npz["all_W"]))
    idx = np.random.default_rng(2026).choice(int(mask.sum()), size=n_teams, replace=False)
    x0 = torch.from_numpy(val_npz["all_X"][mask][idx].astype(np.int64))
    w0 = torch.from_numpy(val_npz["all_W"][mask][idx].astype(np.float32))
    validator = rt["Validator"]()

    masked_model, _, _, _ = _load_ablation_arm(ARM_SPECS[0], vocab, corpus, rt)
    out = dict(commit=_git_commit_sha(), ask=0.5, guidance=1.0, n_teams=n_teams, seed=seed, ks=list(ks), arms={})
    try:
        for spec in ARM_SPECS[:2]:
            _, sampler, live_net, ck_sha = _load_ablation_arm(spec, vocab, corpus, rt)
            head_means = _compute_head_means(live_net, x0, w0, spec["is_uniform"], vocab, rt)
            arm_ab = ab_data["arms"][spec["arm_id"]]
            top_heads = [(h["layer"], h["head"]) for h in arm_ab["top_12_heads"]]
            match_map, ctrl_map = {}, {}
            for k in ks:
                match_map[str(k)] = _eval_ablation_condition(
                    sampler, masked_model, live_net, top_heads[:k], validator, rt, n_teams=n_teams, seed=seed, is_uniform=spec["is_uniform"], head_means=head_means
                )
                ctrl_sets = arm_ab["random_control"][str(k)]["control_head_sets"]
                draws = [
                    _eval_ablation_condition(
                        sampler, masked_model, live_net, [(l, h) for l, h in hset], validator, rt, n_teams=n_teams, seed=seed, is_uniform=spec["is_uniform"], head_means=head_means
                    )
                    for hset in ctrl_sets
                ]
                scalar_keys = ("legality", "errors_per_team", "ability_err", "move_err", "dup_species", "stat_over66")
                ctrl_map[str(k)] = {key: round(float(np.mean([dr[key] for dr in draws])), 4) for key in scalar_keys}
            out["arms"][spec["arm_id"]] = dict(
                reader=spec["reader"],
                checkpoint=spec["checkpoint"],
                checkpoint_sha256=ck_sha,
                matching_mean_ablation=match_map,
                control_mean_ablation=ctrl_map,
            )
    finally:
        validator.close()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    return out


def _load_ablation_arm(spec, vocab, corpus, rt):
    ck_path = Path(rt["L"].CK) / f"{spec['checkpoint']}.pt"
    ck_sha = _file_sha256(ck_path)
    ckpt = load_checkpoint(ck_path, map_location="cpu")
    net_kw = ckpt["info"]["net_kw"]
    sd = ckpt["members"][0]["sd"]
    if spec["is_uniform"]:
        net = rt["UM"].UniformNet84(vocab, **net_kw).eval()
        net.load_state_dict(sd)
        model = rt["UM"].UniformModel84(vocab, corpus, [(net, net_kw)])
        sampler = rt["UM"].UniformSampler84(model, passes=84)
    else:
        net = rt["M"].Net84(vocab, **net_kw).eval()
        net.load_state_dict(sd)
        model = rt["M"].Model84(vocab, corpus, [(net, net_kw)])
        sampler = rt["S"].Sampler84(model, "species_first", tables=False)
    live_net = model.nets[0][0] if isinstance(model.nets[0], tuple) else model.nets[0]
    return model, sampler, live_net, ck_sha


def _aggregate_control_draws(draws, ctrl_sets, ablated_heads, sel_mat):
    scalar_keys = ("legality", "errors_per_team", "ability_err", "move_err", "dup_species", "stat_over66")
    out = {key: round(float(np.mean([dr[key] for dr in draws])), 4) for key in scalar_keys}
    out["by_draw_legality"] = [dr["legality"] for dr in draws]
    out["control_head_sets"] = [[[l, h] for l, h in hset] for hset in ctrl_sets]
    max_sel = max((float(sel_mat[l, h]) for hset in ctrl_sets for l, h in hset), default=0.0)
    out["max_control_selectivity"] = round(max_sel, 4)
    abl_layers = sorted(l for l, _ in ablated_heads)
    exact_layer_matches = [
        sum(1 for a_l, c_l in zip(abl_layers, sorted(l for l, _ in hset)) if a_l == c_l)
        for hset in ctrl_sets
    ]
    out["mean_same_layer_matches"] = round(float(np.mean(exact_layer_matches)), 2)
    return out


def measure_causal_ablation(circuit_path=CIRCUIT_PATH, out_path=ABLATION_PATH, n_teams=64, ctrl_draws=3, seed=1234):
    """Run exact W_O column-zeroing causal ablation on top-k matching heads vs layer-matched non-matching controls."""
    torch.set_num_threads(4)
    rt = _import_runtime()
    rt["M"].DEV = torch.device("cpu")
    rt["UM"].DEV = torch.device("cpu")
    vocab = rt["T"].regulation_vocab()
    corpus = rt["X"].setup()[0]
    circuit = json.loads(Path(circuit_path).read_text())
    validator = rt["Validator"]()

    masked_model, _, _, _ = _load_ablation_arm(ARM_SPECS[0], vocab, corpus, rt)
    out = dict(
        commit=_git_commit_sha(),
        ask=0.5,
        guidance=1.0,
        n_teams=n_teams,
        seed=seed,
        ctrl_draws=ctrl_draws,
        control_strategy="layer_matched_low_selectivity_lt_0.70",
        ks=list(ABLATION_KS),
        arms={},
    )

    try:
        for spec in ARM_SPECS[:2]:
            _, sampler, live_net, ck_sha = _load_ablation_arm(spec, vocab, corpus, rt)
            ep80 = circuit["arms"][spec["arm_id"]]["by_epoch"]["80"]
            sel_mat = np.asarray(ep80["sel_matrix"], dtype=np.float64)
            ranked = rank_heads(ep80["own_matrix"])
            top_heads = [(layer_idx, head_idx) for _, layer_idx, head_idx in ranked]
            rng = np.random.default_rng(777)

            sb_map, ctrl_map = {}, {}
            for k in ABLATION_KS:
                abl_k = top_heads[:k]
                sb_res = _eval_ablation_condition(
                    sampler, masked_model, live_net, abl_k, validator, rt, n_teams=n_teams, seed=seed, is_uniform=spec["is_uniform"]
                )
                sb_map[str(k)] = sb_res
                if k == 0:
                    ctrl_map[str(k)] = dict(sb_res)
                else:
                    ctrl_sets = [select_layer_matched_control_heads(abl_k, sel_mat, rng) for _ in range(ctrl_draws)]
                    draws = [
                        _eval_ablation_condition(
                            sampler, masked_model, live_net, hset, validator, rt, n_teams=n_teams, seed=seed, is_uniform=spec["is_uniform"]
                        )
                        for hset in ctrl_sets
                    ]
                    ctrl_map[str(k)] = _aggregate_control_draws(draws, ctrl_sets, abl_k, sel_mat)
            out["arms"][spec["arm_id"]] = dict(
                reader=spec["reader"],
                checkpoint=spec["checkpoint"],
                checkpoint_sha256=ck_sha,
                top_12_heads=[
                    dict(layer=l, head=h, own_attn=round(v, 4), selectivity=round(float(sel_mat[l, h]), 4))
                    for v, l, h in ranked[:12]
                ],
                slot_binding_ablation=sb_map,
                random_control=ctrl_map,
            )
    finally:
        validator.close()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    return out


def build_phase_transition_figure(curves_data):
    """Storyboard Figure 1: train vs validation loss and per-epoch unconstrained legality across epochs 1..80."""
    arms = curves_data["arms"]
    u_arm, m_arm = arms["uniform_gidd"], arms["masked_no_table"]
    u_rows, m_rows = u_arm["curves"], m_arm["curves"]
    eps = [row["epoch"] for row in u_rows]
    u_leg_end = (1.0 - u_rows[-1]["illegal_share"]) * 100.0
    m_leg_end = (1.0 - m_rows[-1]["illegal_share"]) * 100.0
    ask_lbl = f"{u_arm.get('legality_ask', 0.531):g}"

    option = dict(
        animation=False,
        legend=dict(top=2, textStyle=dict(fontSize=10.5)),
        tooltip=dict(trigger="axis"),
        dataZoom=[
            dict(type="inside", xAxisIndex=[0, 1]),
            dict(type="slider", xAxisIndex=[0, 1], height=18, bottom=6),
        ],
        title=[
            dict(text="Training vs validation loss", left="26%", top=54, textAlign="center", textStyle=dict(fontSize=11.5, fontWeight="bold")),
            dict(text=f"Unconstrained legality (ask {ask_lbl})", left="76%", top=54, textAlign="center", textStyle=dict(fontSize=11.5, fontWeight="bold")),
        ],
        grid=[dict(left="8%", width="39%", top=84, bottom=64), dict(left="56%", width="39%", top=84, bottom=64)],
        xAxis=[
            dict(type="category", gridIndex=0, data=eps, name="Epoch", nameLocation="middle", nameGap=24, axisLabel=dict(interval=9, fontSize=10.5)),
            dict(type="category", gridIndex=1, data=eps, name="Epoch", nameLocation="middle", nameGap=24, axisLabel=dict(interval=9, fontSize=10.5)),
        ],
        yAxis=[
            dict(type="value", gridIndex=0, min=1.0, max=3.5, interval=0.5, name="Loss (nats/field)", nameLocation="middle", nameGap=36),
            dict(type="value", gridIndex=1, min=0, max=80, interval=20, name="First-try legality (%)", nameLocation="middle", nameGap=36, axisLabel=dict(formatter="{value}%")),
        ],
        series=[
            dict(type="line", name="Uniform train", xAxisIndex=0, yAxisIndex=0, showSymbol=False, lineStyle=dict(width=1.8, type="dashed", color="#0f766e"), itemStyle=dict(color="#0f766e"), emphasis=dict(focus="series"), data=[round(r["train_loss"], 3) for r in u_rows]),
            dict(type="line", name="Uniform val (EMA)", xAxisIndex=0, yAxisIndex=0, showSymbol=False, lineStyle=dict(width=2.4, color="#0f766e"), itemStyle=dict(color="#0f766e"), emphasis=dict(focus="series"), data=[round(r["val_loss"], 3) for r in u_rows]),
            dict(type="line", name="Masked, no tables train", xAxisIndex=0, yAxisIndex=0, showSymbol=False, lineStyle=dict(width=1.8, type="dashed", color="#c2410c"), itemStyle=dict(color="#c2410c"), emphasis=dict(focus="series"), data=[round(r["train_loss"], 3) for r in m_rows]),
            dict(type="line", name="Masked, no tables val (EMA)", xAxisIndex=0, yAxisIndex=0, showSymbol=False, lineStyle=dict(width=2.4, color="#c2410c"), itemStyle=dict(color="#c2410c"), emphasis=dict(focus="series"), data=[round(r["val_loss"], 3) for r in m_rows]),
            dict(type="line", name="Uniform legality (g=1, 128p)", xAxisIndex=1, yAxisIndex=1, showSymbol=False, lineStyle=dict(width=2.4, color="#0f766e"), itemStyle=dict(color="#0f766e"), emphasis=dict(focus="series"), data=[round((1.0 - r["illegal_share"]) * 100, 1) for r in u_rows]),
            dict(type="line", name="Masked, no tables legality (g=2, 84p)", xAxisIndex=1, yAxisIndex=1, showSymbol=False, lineStyle=dict(width=2.4, color="#c2410c"), itemStyle=dict(color="#c2410c"), emphasis=dict(focus="series"), data=[round((1.0 - r["illegal_share"]) * 100, 1) for r in m_rows]),
        ],
    )
    title = (
        f"Joint training and validation loss cliffs precede unconstrained legality turn-on "
        f"({u_leg_end:.1f}% Uniform, {m_leg_end:.1f}% Masked, no tables at epoch 80)"
    )
    subtitle = (
        "Shared 5e-4 -> 5e-5 cosine learning-rate recipe. Left: training (running epoch mean, dropout on) and validation "
        "(exponential moving average (EMA) weights, dropout off) fall together. Right: per-epoch legality probes use ask "
        f"{ask_lbl} with each trainer's own sampling defaults (Uniform guidance 1, 128 passes; Masked guidance 2, 84 passes), "
        "so absolute heights are not directly comparable."
    )
    note = "Validation sits slightly below training on the plateau because validation uses EMA weights with dropout off; the brief 1-epoch crossover at the cliff reflects EMA lag."
    return option, title, subtitle, note


def build_emergence_figure(circuit_data):
    """Storyboard Figure 2: per-epoch Pokémon-to-field matching selectivity, active head counts, and heatmaps."""
    eps = circuit_data["epochs"]
    arms = circuit_data["arms"]

    def xy(arm_id, key, scale=1.0):
        return [[e, round(arms[arm_id]["by_epoch"][str(e)][key] * scale, 1)] for e in eps]

    def hmap(arm_id, ep):
        mat = arms[arm_id]["by_epoch"][str(ep)]["own_matrix"]
        return [[h, l, round(mat[l][h] * 100, 1)] for l in range(6) for h in range(8)]

    m80 = arms["masked_no_table"]["by_epoch"]["80"]
    u80 = arms["uniform_gidd"]["by_epoch"]["80"]
    f80 = arms["masked_full_filter"]["by_epoch"]["80"]
    m_lead = f"Layer {m80['best_head'][0]}, Head {m80['best_head'][1]}"
    u_lead = f"Layer {u80['best_head'][0]}, Head {u80['best_head'][1]}"
    f_lead = f"Layer {f80['best_head'][0]}, Head {f80['best_head'][1]}"
    max_sel = max(m80["best_head_selectivity"], u80["best_head_selectivity"], f80["best_head_selectivity"]) * 100.0
    min_sel = min(m80["best_head_selectivity"], u80["best_head_selectivity"], f80["best_head_selectivity"]) * 100.0

    option = dict(
        animation=False,
        legend=dict(top=2, data=["Masked, no tables in loss", "Uniform (shared 5e-4 -> 5e-5 recipe)", "Masked, full filter (tables in loss)"], textStyle=dict(fontSize=11)),
        tooltip=dict(trigger="axis"),
        title=[
            dict(text="Sharpest head: own-slot species selectivity (%)", left="26%", top=36, textAlign="center", textStyle=dict(fontSize=12, fontWeight="bold")),
            dict(text="Active Pokémon-to-field matching heads (of 48)", left="76%", top=36, textAlign="center", textStyle=dict(fontSize=11.5, fontWeight="bold")),
            dict(text="Uniform — epoch 44 (before head snap): diffuse", left="26%", top="50%", textAlign="center", textStyle=dict(fontSize=11.5, fontWeight="bold")),
            dict(text="Uniform — epoch 52 (after head snap): Layers 2–3", left="76%", top="50%", textAlign="center", textStyle=dict(fontSize=11.5, fontWeight="bold")),
        ],
        grid=[
            dict(left="8%", width="39%", top=62, height="30%"),
            dict(left="56%", width="39%", top=62, height="30%"),
            dict(left="8%", width="39%", top="56%", height="28%"),
            dict(left="56%", width="39%", top="56%", height="28%"),
        ],
        xAxis=[
            dict(type="value", gridIndex=0, min=0, max=80, interval=20, name="Epoch", nameLocation="middle", nameGap=22, axisLabel=dict(fontSize=10)),
            dict(type="value", gridIndex=1, min=0, max=80, interval=20, name="Epoch", nameLocation="middle", nameGap=22, axisLabel=dict(fontSize=10)),
            dict(type="category", gridIndex=2, data=[f"H{h}" for h in range(8)], name="Attention head (0-based)", nameLocation="middle", nameGap=19, axisLabel=dict(fontSize=10)),
            dict(type="category", gridIndex=3, data=[f"H{h}" for h in range(8)], name="Attention head (0-based)", nameLocation="middle", nameGap=19, axisLabel=dict(fontSize=10)),
        ],
        yAxis=[
            dict(type="value", gridIndex=0, min=0, max=100, interval=25, axisLabel=dict(formatter="{value}%")),
            dict(type="value", gridIndex=1, min=0, max=18, interval=6),
            dict(type="category", gridIndex=2, data=[f"L{l}" for l in range(6)], axisLabel=dict(fontSize=10)),
            dict(type="category", gridIndex=3, data=[f"L{l}" for l in range(6)], axisLabel=dict(fontSize=10)),
        ],
        visualMap=dict(
            min=0, max=65, calculable=False, orient="horizontal", left="center", bottom=2,
            itemWidth=12, itemHeight=140, seriesIndex=[6, 7], text=["65% own-species attn", "0%"],
            textStyle=dict(fontSize=10.5), inRange=dict(color=["#1e293b", "#155e75", "#0d9488", "#f59e0b", "#fef08a"]),
        ),
        series=[
            dict(
                type="line", name="Masked, no tables in loss", xAxisIndex=0, yAxisIndex=0, symbolSize=4.5,
                lineStyle=dict(width=2.4, color="#c2410c"), itemStyle=dict(color="#c2410c"), emphasis=dict(focus="series"),
                data=xy("masked_no_table", "best_head_selectivity", 100.0),
                markLine=dict(silent=True, symbol=["none", "none"], lineStyle=dict(type="dashed", color="#94a3b8", width=1.3), label=dict(formatter="16.7% = 1/6 chance", position="insideStartBottom", fontSize=9.5), data=[dict(yAxis=16.7)]),
            ),
            dict(type="line", name="Uniform (shared 5e-4 -> 5e-5 recipe)", xAxisIndex=0, yAxisIndex=0, symbolSize=4.5, lineStyle=dict(width=2.4, color="#0f766e"), itemStyle=dict(color="#0f766e"), emphasis=dict(focus="series"), data=xy("uniform_gidd", "best_head_selectivity", 100.0)),
            dict(type="line", name="Masked, full filter (tables in loss)", xAxisIndex=0, yAxisIndex=0, symbolSize=4.5, lineStyle=dict(width=2.2, type="dashed", color="#6366f1"), itemStyle=dict(color="#6366f1"), emphasis=dict(focus="series"), data=xy("masked_full_filter", "best_head_selectivity", 100.0)),
            dict(type="line", name="Masked, no tables in loss", xAxisIndex=1, yAxisIndex=1, symbolSize=4.5, lineStyle=dict(width=2.4, color="#c2410c"), itemStyle=dict(color="#c2410c"), emphasis=dict(focus="series"), data=xy("masked_no_table", "n_slot_binding_heads")),
            dict(type="line", name="Uniform (shared 5e-4 -> 5e-5 recipe)", xAxisIndex=1, yAxisIndex=1, symbolSize=4.5, lineStyle=dict(width=2.4, color="#0f766e"), itemStyle=dict(color="#0f766e"), emphasis=dict(focus="series"), data=xy("uniform_gidd", "n_slot_binding_heads")),
            dict(type="line", name="Masked, full filter (tables in loss)", xAxisIndex=1, yAxisIndex=1, symbolSize=4.5, lineStyle=dict(width=2.2, type="dashed", color="#6366f1"), itemStyle=dict(color="#6366f1"), emphasis=dict(focus="series"), data=xy("masked_full_filter", "n_slot_binding_heads")),
            dict(type="heatmap", name="Uniform ep 44", xAxisIndex=2, yAxisIndex=2, data=hmap("uniform_gidd", 44), label=dict(show=False), tooltip=dict(trigger="item", formatter="js:p => 'Uniform ep 44 · L' + p.value[1] + 'H' + p.value[0] + ': ' + p.value[2] + '% own-species attn'")),
            dict(type="heatmap", name="Uniform ep 52", xAxisIndex=3, yAxisIndex=3, data=hmap("uniform_gidd", 52), label=dict(show=False), tooltip=dict(trigger="item", formatter="js:p => 'Uniform ep 52 · L' + p.value[1] + 'H' + p.value[0] + ': ' + p.value[2] + '% own-species attn'")),
        ],
    )
    title = f"Pokémon-to-field matching heads snap from 1/6 chance to {min_sel:.1f}%–{max_sel:.1f}% during the loss drop"
    subtitle = (
        f"{circuit_data['n_val_teams']} validation teams, 6 species clean and 78 fields masked/noised (t = 78/84). "
        "Own-slot selectivity divides attention from slot i's ability/item/moves onto species i by attention onto all 6 species. "
        "Active matching head = >25% own-species attention and >70% selectivity (0-based layers L0–L5)."
    )
    note = (
        f"Epoch-80 lead heads: {m_lead} (Masked, no tables, {m80['n_slot_binding_heads']}/48 active), "
        f"{u_lead} (Uniform, {u80['n_slot_binding_heads']}/48 active), "
        f"{f_lead} (Masked, full filter, {f80['n_slot_binding_heads']}/48 active). "
        "Validation loss begins falling 2–8 epochs before this t = 78/84 probe leaves 1/6 chance."
    )
    return option, title, subtitle, note


def build_ablation_figure(ablation_data, mean_ablation_data=None):
    """Storyboard Figure 3: causal head ablation (top-k matching heads vs nearest-layer non-matching controls)."""
    ks = [str(k) for k in ablation_data["ks"]]
    m_arm = ablation_data["arms"]["masked_no_table"]
    u_arm = ablation_data["arms"]["uniform_gidd"]

    def vals(arm, bucket, key):
        return [round(arm[bucket][k][key] * 100.0, 1) for k in ks]

    m_k8 = m_arm["slot_binding_ablation"]["8"]["legality"] * 100.0
    u_k8 = u_arm["slot_binding_ablation"]["8"]["legality"] * 100.0
    m_ab12 = m_arm["slot_binding_ablation"]["12"]["ability_err"] * 100.0
    u_ab12 = u_arm["slot_binding_ablation"]["12"]["ability_err"] * 100.0
    m_cab12 = m_arm["random_control"]["12"]["ability_err"] * 100.0
    u_cab12 = u_arm["random_control"]["12"]["ability_err"] * 100.0

    option = dict(
        animation=False,
        legend=dict(top=2, textStyle=dict(fontSize=11), data=["Pokémon-to-field matching heads ablated", "Nearest-layer low-selectivity controls (3x mean)"]),
        tooltip=dict(trigger="axis"),
        title=[
            dict(text="Masked, no tables — First-try legality (%)", left="26%", top=36, textAlign="center", textStyle=dict(fontSize=12, fontWeight="bold")),
            dict(text="Uniform — First-try legality (%)", left="76%", top=36, textAlign="center", textStyle=dict(fontSize=12, fontWeight="bold")),
            dict(text="Masked, no tables — Illegal ability & move rate (%)", left="26%", top="52%", textAlign="center", textStyle=dict(fontSize=11.5, fontWeight="bold")),
            dict(text="Uniform — Illegal ability & move rate (%)", left="76%", top="52%", textAlign="center", textStyle=dict(fontSize=11.5, fontWeight="bold")),
        ],
        grid=[
            dict(left="8%", width="39%", top=64, height="32%"),
            dict(left="56%", width="39%", top=64, height="32%"),
            dict(left="8%", width="39%", top="59%", height="31%"),
            dict(left="56%", width="39%", top="59%", height="31%"),
        ],
        xAxis=[dict(type="category", gridIndex=i, data=ks, name="Heads zero-ablated (of 48)", nameLocation="middle", nameGap=22, axisLabel=dict(fontSize=10.5)) for i in range(4)],
        yAxis=[
            dict(type="value", gridIndex=0, min=0, max=70, interval=14, axisLabel=dict(formatter="{value}%")),
            dict(type="value", gridIndex=1, min=0, max=70, interval=14, axisLabel=dict(formatter="{value}%")),
            dict(type="value", gridIndex=2, min=0, max=100, interval=25, axisLabel=dict(formatter="{value}%")),
            dict(type="value", gridIndex=3, min=0, max=100, interval=25, axisLabel=dict(formatter="{value}%")),
        ],
        series=[
            dict(type="line", name="Pokémon-to-field matching heads ablated", xAxisIndex=0, yAxisIndex=0, symbolSize=7, lineStyle=dict(width=2.6, color="#dc2626"), itemStyle=dict(color="#dc2626"), emphasis=dict(focus="series"), data=vals(m_arm, "slot_binding_ablation", "legality")),
            dict(type="line", name="Nearest-layer low-selectivity controls (3x mean)", xAxisIndex=0, yAxisIndex=0, symbolSize=6, lineStyle=dict(width=2.2, type="dashed", color="#64748b"), itemStyle=dict(color="#64748b"), emphasis=dict(focus="series"), data=vals(m_arm, "random_control", "legality")),
            dict(type="line", name="Pokémon-to-field matching heads ablated", xAxisIndex=1, yAxisIndex=1, symbolSize=7, lineStyle=dict(width=2.6, color="#dc2626"), itemStyle=dict(color="#dc2626"), emphasis=dict(focus="series"), data=vals(u_arm, "slot_binding_ablation", "legality")),
            dict(type="line", name="Nearest-layer low-selectivity controls (3x mean)", xAxisIndex=1, yAxisIndex=1, symbolSize=6, lineStyle=dict(width=2.2, type="dashed", color="#64748b"), itemStyle=dict(color="#64748b"), emphasis=dict(focus="series"), data=vals(u_arm, "random_control", "legality")),
            dict(type="line", name="Illegal moves (matching ablated)", xAxisIndex=2, yAxisIndex=2, symbolSize=6, lineStyle=dict(width=2.4, color="#ea580c"), itemStyle=dict(color="#ea580c"), emphasis=dict(focus="series"), data=vals(m_arm, "slot_binding_ablation", "move_err")),
            dict(type="line", name="Illegal abilities (matching ablated)", xAxisIndex=2, yAxisIndex=2, symbolSize=6, lineStyle=dict(width=2.4, color="#dc2626"), itemStyle=dict(color="#dc2626"), emphasis=dict(focus="series"), data=vals(m_arm, "slot_binding_ablation", "ability_err")),
            dict(type="line", name="Illegal moves (control)", xAxisIndex=2, yAxisIndex=2, symbolSize=5, lineStyle=dict(width=1.8, type="dashed", color="#94a3b8"), itemStyle=dict(color="#94a3b8"), emphasis=dict(focus="series"), data=vals(m_arm, "random_control", "move_err")),
            dict(type="line", name="Illegal abilities (control)", xAxisIndex=2, yAxisIndex=2, symbolSize=5, lineStyle=dict(width=1.8, type="dotted", color="#64748b"), itemStyle=dict(color="#64748b"), emphasis=dict(focus="series"), data=vals(m_arm, "random_control", "ability_err")),
            dict(type="line", name="Illegal moves (matching ablated)", xAxisIndex=3, yAxisIndex=3, symbolSize=6, lineStyle=dict(width=2.4, color="#ea580c"), itemStyle=dict(color="#ea580c"), emphasis=dict(focus="series"), data=vals(u_arm, "slot_binding_ablation", "move_err")),
            dict(type="line", name="Illegal abilities (matching ablated)", xAxisIndex=3, yAxisIndex=3, symbolSize=6, lineStyle=dict(width=2.4, color="#dc2626"), itemStyle=dict(color="#dc2626"), emphasis=dict(focus="series"), data=vals(u_arm, "slot_binding_ablation", "ability_err")),
            dict(type="line", name="Illegal moves (control)", xAxisIndex=3, yAxisIndex=3, symbolSize=5, lineStyle=dict(width=1.8, type="dashed", color="#94a3b8"), itemStyle=dict(color="#94a3b8"), emphasis=dict(focus="series"), data=vals(u_arm, "random_control", "move_err")),
            dict(type="line", name="Illegal abilities (control)", xAxisIndex=3, yAxisIndex=3, symbolSize=5, lineStyle=dict(width=1.8, type="dotted", color="#64748b"), itemStyle=dict(color="#64748b"), emphasis=dict(focus="series"), data=vals(u_arm, "random_control", "ability_err")),
        ],
    )
    title = (
        f"Causal head ablation: knocking out 8/48 matching heads drops legality to "
        f"{m_k8:.1f}% (Masked) and {u_k8:.1f}% (Uniform)"
    )
    subtitle = (
        f"Epoch-80 checkpoints (shared 5e-4 -> 5e-5 recipe), {ablation_data['n_teams']} unconstrained teams per condition at ask "
        "12/24, guidance 1 (paired sampling seed; SE ≈ 6 pp near 50%). Exact zero ablation via self_attn.out_proj weight columns; "
        "controls draw 3x nearest-layer sets with selectivity < 70%."
    )
    mean_clause = ""
    if mean_ablation_data and "arms" in mean_ablation_data:
        ma = mean_ablation_data["arms"]
        mm_ab = ma["masked_no_table"]["matching_mean_ablation"]["12"]["ability_err"] * 100.0
        um_ab = ma["uniform_gidd"]["matching_mean_ablation"]["12"]["ability_err"] * 100.0
        mc_ab = ma["masked_no_table"]["control_mean_ablation"]["12"]["ability_err"] * 100.0
        uc_ab = ma["uniform_gidd"]["control_mean_ablation"]["12"]["ability_err"] * 100.0
        mean_clause = f" (mean ablation confirms this split: {mm_ab:.1f}% / {um_ab:.1f}% vs {mc_ab:.1f}% / {uc_ab:.1f}%)"
    note = (
        f"Bottom panels: solid orange = illegal moves (matching ablated), solid red = illegal abilities (matching ablated); "
        f"dashed/dotted grey = nearest-layer low-selectivity controls. At k = 12, illegal abilities reach {m_ab12:.1f}% / {u_ab12:.1f}% "
        f"vs {m_cab12:.1f}% / {u_cab12:.1f}% on controls{mean_clause}."
    )
    return option, title, subtitle, note


def build_all_figures(
    curves_path=CURVES_PATH,
    circuit_path=CIRCUIT_PATH,
    ablation_path=ABLATION_PATH,
    out_dir=FIG_DIR,
    mean_ablation_path=MEAN_ABLATION_PATH,
):
    """Write all three mechanistic Pokémon-to-field matching HTML figures to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    if Path(curves_path).exists():
        opt, title, sub, note = build_phase_transition_figure(json.loads(Path(curves_path).read_text()))
        pages.append(write_chart(opt, out_dir / "01_train_val_phase_transition.html", title=title, subtitle=sub, note=note, height=390))
    if Path(circuit_path).exists():
        opt, title, sub, note = build_emergence_figure(json.loads(Path(circuit_path).read_text()))
        pages.append(write_chart(opt, out_dir / "02_slot_binding_head_emergence.html", title=title, subtitle=sub, note=note, height=575))
    if Path(ablation_path).exists():
        mean_data = json.loads(Path(mean_ablation_path).read_text()) if Path(mean_ablation_path).exists() else None
        opt, title, sub, note = build_ablation_figure(json.loads(Path(ablation_path).read_text()), mean_data)
        pages.append(write_chart(opt, out_dir / "03_causal_head_ablation.html", title=title, subtitle=sub, note=note, height=530))
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure-attention", action="store_true")
    parser.add_argument("--measure-ablation", action="store_true")
    parser.add_argument("--measure-mean-ablation", action="store_true")
    parser.add_argument("--figures-only", action="store_true")
    parser.add_argument("--curves", type=Path, default=CURVES_PATH)
    parser.add_argument("--circuit", type=Path, default=CIRCUIT_PATH)
    parser.add_argument("--ablation", type=Path, default=ABLATION_PATH)
    parser.add_argument("--mean-ablation", type=Path, default=MEAN_ABLATION_PATH)
    parser.add_argument("--figure-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    if args.measure_attention:
        measure_attention_emergence(out_path=args.circuit, curves_path=args.curves)
    if args.measure_ablation:
        measure_causal_ablation(circuit_path=args.circuit, out_path=args.ablation)
    if args.measure_mean_ablation:
        measure_mean_ablation(ablation_path=args.ablation, out_path=args.mean_ablation)
    if args.figures_only or args.measure_attention or args.measure_ablation or args.measure_mean_ablation:
        for page in build_all_figures(args.curves, args.circuit, args.ablation, args.figure_dir, args.mean_ablation):
            print(f"Figure: {page}")


if __name__ == "__main__":
    main()
