"""Mechanistic slot-binding circuit emergence and causal head ablation for 84-field diffusion models.

Measures and plots three stages of sudden slot-binding circuit formation across the shared
5e-4 -> 5e-5 learning-rate recipe checkpoints (issues #431, #438, map #270):
  1. Training vs validation loss cliffs and unconstrained legality across epochs 1..80
     (distinguishing a joint train+val phase transition from classic grokking);
  2. Per-layer, per-head same-slot species attention across 25 saved epoch checkpoints
     (comparing Masked, no tables in loss; Uniform; and Masked, full filter);
  3. Exact causal head ablation (zeroing columns of self_attn.out_proj.weight) on the top-k
     slot-binding heads vs 3x matched random non-slot-binding head controls.

Pure scoring, ablation, and ECharts figure helpers load no /tmp/vgc-pilot or ~/vgc-data
modules at import time so CI unit tests run cleanly on CPU.

Usage (from code/):
    /tmp/vgc-pilot/.venv/bin/python src/slot_binding_circuit84.py --figures-only
    /tmp/vgc-pilot/.venv/bin/python src/slot_binding_circuit84.py --measure-attention --measure-ablation
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from checkpoints import load_checkpoint
from echarts_chart import write_chart

RES_DIR = Path.home() / "vgc-data/results"
CURVES_PATH = RES_DIR / "slot_binding_training_curves.json"
CIRCUIT_PATH = RES_DIR / "slot_binding_attention_circuit.json"
ABLATION_PATH = RES_DIR / "slot_binding_causal_ablation.json"
FIG_DIR = HERE.parent / "docs/figures/slot_binding_circuit"

PROBE_EPOCHS = (
    1, 10, 20, 30, 35, 38, 40, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 54, 56, 58, 60, 65, 70, 80,
)
ABLATION_KS = (0, 1, 2, 4, 8, 12)
SPECIES_COLS = (0, 8, 16, 24, 32, 40)
SLOT_QUERY_OFFSETS = (1, 2, 3, 4, 5, 6)  # ability, item, and four moves per slot

ARM_SPECS = (
    dict(
        arm_id="masked_no_table",
        reader="Masked, no tables in loss (shared recipe)",
        checkpoint="stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80",
        is_uniform=False,
    ),
    dict(
        arm_id="uniform_gidd",
        reader="Uniform (shared recipe)",
        checkpoint="stat84_udlm_loglinear_lr5e4_min5e5_es3_cap80",
        is_uniform=True,
    ),
    dict(
        arm_id="masked_full_filter",
        reader="Masked, full filter (shared recipe)",
        checkpoint="stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_es3_cap80",
        is_uniform=False,
    ),
)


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
    """Score per-(layer, head) own-species attention, other-species sum, and selectivity.

    Args:
        attn_mat: array of shape [n_layer, n_head, 84, 84], batch-averaged attention weights.
        pairs: optional list of (query_col, own_species_col, other_species_cols).

    Returns:
        (own, other_sum, selectivity) arrays of shape [n_layer, n_head].
    """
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


def install_head_ablation(encoder, ablate_by_layer):
    """Zero out exact head columns of self_attn.out_proj.weight inside a TransformerEncoder.

    Mathematically identical to zeroing head outputs right before W_O, while remaining
    compatible with PyTorch's fused TransformerEncoderLayer fast path.
    Returns a zero-argument restore() callback that restores the original weight tensors.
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

    layer_attns = []
    for layer in net.tr.layers:
        h_norm = layer.norm1(hidden)
        sa_out, attn = layer.self_attn(h_norm, h_norm, h_norm, need_weights=True, average_attn_weights=False)
        layer_attns.append(attn.mean(dim=0).numpy())
        hidden = hidden + layer.dropout1(sa_out)
        hidden = hidden + layer._ff_block(layer.norm2(hidden))
    return np.stack(layer_attns, axis=0)


def _prepare_validation_inputs(runtime, n_teams=64, seed=2026):
    vocab = runtime["T"].regulation_vocab()
    data = np.load(runtime["X"].RES / "lossdata84_shuffled_only.npz")
    mask = data["all_val"] & (~np.isnan(data["all_W"]))
    x0 = torch.from_numpy(data["all_X"][mask][:n_teams].astype(np.int64))
    w_in = torch.from_numpy(data["all_W"][mask][:n_teams].astype(np.float32))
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


def measure_attention_emergence(out_path=CIRCUIT_PATH, curves_path=CURVES_PATH, n_teams=64):
    """Measure per-layer, per-head same-slot species attention across 25 epochs for all three shared-recipe models."""
    torch.set_num_threads(2)
    rt = _import_runtime()
    vocab, x_masked, x_unif, t_78, w_in = _prepare_validation_inputs(rt, n_teams=n_teams)
    pairs = slot_species_query_pairs()
    results = dict(epochs=list(PROBE_EPOCHS), n_val_teams=len(x_masked), arms={})
    all_curves = {}

    for spec in ARM_SPECS:
        ck_stem = spec["checkpoint"]
        is_unif = spec["is_uniform"]
        final_d = load_checkpoint(Path(rt["L"].CK) / f"{ck_stem}.pt", map_location="cpu")
        curves = final_d["info"]["curves"]
        all_curves[spec["reader"]] = curves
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
                n_slot_binding_heads=int(((own > 0.25) & (sel > 0.70)).sum()),
                own_matrix=np.round(own, 4).tolist(),
                sel_matrix=np.round(sel, 4).tolist(),
            )
        results["arms"][spec["arm_id"]] = dict(
            reader=spec["reader"], checkpoint=ck_stem, is_uniform=is_unif, by_epoch=by_epoch
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    curves_path = Path(curves_path)
    curves_path.write_text(json.dumps(all_curves, indent=2) + "\n")
    return results


def _eval_ablation_condition(sampler, rule_model, live_net, head_list, validator, rt, n_teams=64, seed=1234, is_uniform=False):
    restore = install_head_ablation(live_net.tr, heads_by_layer(head_list))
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
    rs = rt["EL"].rule_shares(rule_model, rows_tbl)
    return dict(
        legality=round(sum(1 for e in errs_list if not e) / len(pastes), 4),
        errors_per_team=round(sum(len(e) for e in errs_list) / len(pastes), 3),
        ability_err=round(rs["ability the species can't have"], 4),
        move_err=round(rs["move the species can't learn"], 4),
        dup_species=round(rs["species used more than once"], 4),
        stat_over66=round(rs["Stat Points over 66"], 4),
    )


def _load_ablation_arm(spec, vocab, corpus, rt):
    ckpt = load_checkpoint(Path(rt["L"].CK) / f"{spec['checkpoint']}.pt", map_location="cpu")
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
    return model, sampler, live_net


def measure_causal_ablation(circuit_path=CIRCUIT_PATH, out_path=ABLATION_PATH, n_teams=64, ctrl_draws=3):
    """Run exact W_O column-zeroing causal ablation on top-k slot-binding heads vs matched random controls."""
    torch.set_num_threads(4)
    rt = _import_runtime()
    rt["M"].DEV = torch.device("cpu")
    rt["UM"].DEV = torch.device("cpu")
    vocab = rt["T"].regulation_vocab()
    corpus = rt["X"].setup()[0]
    circuit = json.loads(Path(circuit_path).read_text())
    validator = rt["Validator"]()

    masked_model, _, _ = _load_ablation_arm(ARM_SPECS[0], vocab, corpus, rt)
    out = dict(ask=0.5, guidance=1.0, n_teams=n_teams, ks=list(ABLATION_KS), arms={})

    try:
        for spec in ARM_SPECS[:2]:
            _, sampler, live_net = _load_ablation_arm(spec, vocab, corpus, rt)
            ranked = rank_heads(circuit["arms"][spec["arm_id"]]["by_epoch"]["80"]["own_matrix"])
            top_heads = [(layer_idx, head_idx) for _, layer_idx, head_idx in ranked]
            non_sb_pool = [(layer_idx, head_idx) for _, layer_idx, head_idx in ranked[24:]]
            rng = np.random.default_rng(777)

            sb_map, ctrl_map = {}, {}
            for k in ABLATION_KS:
                sb_res = _eval_ablation_condition(
                    sampler, masked_model, live_net, top_heads[:k], validator, rt, n_teams=n_teams, is_uniform=spec["is_uniform"]
                )
                sb_map[str(k)] = sb_res
                if k == 0:
                    ctrl_map[str(k)] = dict(sb_res)
                else:
                    draws = [
                        _eval_ablation_condition(
                            sampler,
                            masked_model,
                            live_net,
                            [non_sb_pool[int(i)] for i in rng.choice(len(non_sb_pool), size=k, replace=False)],
                            validator,
                            rt,
                            n_teams=n_teams,
                            is_uniform=spec["is_uniform"],
                        )
                        for _ in range(ctrl_draws)
                    ]
                    ctrl_res = {key: round(float(np.mean([dr[key] for dr in draws])), 4) for key in sb_res}
                    ctrl_res["by_draw_legality"] = [dr["legality"] for dr in draws]
                    ctrl_map[str(k)] = ctrl_res
            out["arms"][spec["arm_id"]] = dict(
                reader=spec["reader"],
                top_12_heads=[dict(layer=l, head=h, own_attn=round(v, 4)) for v, l, h in ranked[:12]],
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
    """Storyboard Figure 1: train vs validation loss and unconstrained legality across epochs 1..80."""
    u_key = next(k for k in curves_data if "Uniform" in k and "4e-4" not in k)
    m_key = next(k for k in curves_data if "no table" in k.lower())
    u_rows, m_rows = curves_data[u_key], curves_data[m_key]
    eps = [row["epoch"] for row in u_rows]
    option = dict(
        animation=False,
        legend=dict(top=4, textStyle=dict(fontSize=11)),
        tooltip=dict(trigger="axis"),
        title=[
            dict(text="Train vs Val loss (fall together — no memorization gap)", left="26%", top=52, textAlign="center", textStyle=dict(fontSize=12, fontWeight="bold")),
            dict(text="Unconstrained first-try legality (ask 12/24, g=1)", left="76%", top=52, textAlign="center", textStyle=dict(fontSize=12, fontWeight="bold")),
        ],
        grid=[dict(left="8%", width="39%", top=82, bottom=48), dict(left="56%", width="39%", top=82, bottom=48)],
        xAxis=[
            dict(type="category", gridIndex=0, data=eps, name="Epoch", nameLocation="middle", nameGap=28, axisLabel=dict(interval=9, fontSize=10.5)),
            dict(type="category", gridIndex=1, data=eps, name="Epoch", nameLocation="middle", nameGap=28, axisLabel=dict(interval=9, fontSize=10.5)),
        ],
        yAxis=[
            dict(type="value", gridIndex=0, min=1.1, max=2.7, interval=0.4, name="Loss (nats/field)", nameLocation="middle", nameGap=36),
            dict(type="value", gridIndex=1, min=0, max=80, interval=20, name="First-try legality (%)", nameLocation="middle", nameGap=36, axisLabel=dict(formatter="{value}%")),
        ],
        series=[
            dict(type="line", name="Uniform train", xAxisIndex=0, yAxisIndex=0, showSymbol=False, lineStyle=dict(width=1.8, type="dashed", color="#0f766e"), itemStyle=dict(color="#0f766e"), emphasis=dict(focus="series"), data=[round(r["train_loss"], 3) for r in u_rows]),
            dict(type="line", name="Uniform val (EMA)", xAxisIndex=0, yAxisIndex=0, showSymbol=False, lineStyle=dict(width=2.4, color="#0f766e"), itemStyle=dict(color="#0f766e"), emphasis=dict(focus="series"), data=[round(r["val_loss"], 3) for r in u_rows]),
            dict(type="line", name="Masked, no tables train", xAxisIndex=0, yAxisIndex=0, showSymbol=False, lineStyle=dict(width=1.8, type="dashed", color="#c2410c"), itemStyle=dict(color="#c2410c"), emphasis=dict(focus="series"), data=[round(r["train_loss"], 3) for r in m_rows]),
            dict(type="line", name="Masked, no tables val (EMA)", xAxisIndex=0, yAxisIndex=0, showSymbol=False, lineStyle=dict(width=2.4, color="#c2410c"), itemStyle=dict(color="#c2410c"), emphasis=dict(focus="series"), data=[round(r["val_loss"], 3) for r in m_rows]),
            dict(type="line", name="Uniform legality", xAxisIndex=1, yAxisIndex=1, showSymbol=False, lineStyle=dict(width=2.4, color="#0f766e"), itemStyle=dict(color="#0f766e"), emphasis=dict(focus="series"), data=[round((1.0 - r["illegal_share"]) * 100, 1) for r in u_rows]),
            dict(type="line", name="Masked, no tables legality", xAxisIndex=1, yAxisIndex=1, showSymbol=False, lineStyle=dict(width=2.4, color="#c2410c"), itemStyle=dict(color="#c2410c"), emphasis=dict(focus="series"), data=[round((1.0 - r["illegal_share"]) * 100, 1) for r in m_rows]),
        ],
    )
    title = "Joint train+val phase transition (sudden circuit formation), not classic grokking"
    subtitle = (
        "Shared 5e-4 -> 5e-5 learning-rate recipe. Train (dashed) and validation (solid) losses stay flat together for ~42 epochs "
        "with zero memorization gap, then plunge off a cliff in lockstep as unconstrained legality turns on."
    )
    note = "Validation runs on EMA weights with dropout off, placing it ~0.04–0.05 nats below training on the plateau; the brief 1-epoch crossover at the cliff reflects EMA lag."
    return option, title, subtitle, note


def build_emergence_figure(circuit_data):
    """Storyboard Figure 2: per-epoch slot-binding selectivity, active head count, and Layer x Head heatmaps."""
    eps = circuit_data["epochs"]

    def xy(arm_id, key, scale=1.0):
        return [[e, round(circuit_data["arms"][arm_id]["by_epoch"][str(e)][key] * scale, 1)] for e in eps]

    def hmap(arm_id, ep):
        mat = circuit_data["arms"][arm_id]["by_epoch"][str(ep)]["own_matrix"]
        return [[h, l, round(mat[l][h] * 100, 1)] for l in range(6) for h in range(8)]

    option = dict(
        animation=False,
        legend=dict(top=2, data=["Masked, no tables in loss", "Uniform (shared recipe)", "Masked, full filter (tables in loss)"], textStyle=dict(fontSize=11.5)),
        tooltip=dict(trigger="item"),
        title=[
            dict(text="Sharpest head: own-slot species selectivity (%)", left="26%", top=36, textAlign="center", textStyle=dict(fontSize=12, fontWeight="bold")),
            dict(text="Active slot-binding heads (out of 48)", left="76%", top=36, textAlign="center", textStyle=dict(fontSize=12, fontWeight="bold")),
            dict(text="Uniform — epoch 44 (before cliff): all 48 heads diffuse", left="26%", top="50%", textAlign="center", textStyle=dict(fontSize=11.5, fontWeight="bold")),
            dict(text="Uniform — epoch 52 (after cliff): Layer 2–3 heads snap on", left="76%", top="50%", textAlign="center", textStyle=dict(fontSize=11.5, fontWeight="bold")),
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
            dict(type="category", gridIndex=2, data=[f"H{h}" for h in range(8)], name="Attention head", nameLocation="middle", nameGap=19, axisLabel=dict(fontSize=10)),
            dict(type="category", gridIndex=3, data=[f"H{h}" for h in range(8)], name="Attention head", nameLocation="middle", nameGap=19, axisLabel=dict(fontSize=10)),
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
            dict(type="line", name="Uniform (shared recipe)", xAxisIndex=0, yAxisIndex=0, symbolSize=4.5, lineStyle=dict(width=2.4, color="#0f766e"), itemStyle=dict(color="#0f766e"), emphasis=dict(focus="series"), data=xy("uniform_gidd", "best_head_selectivity", 100.0)),
            dict(type="line", name="Masked, full filter (tables in loss)", xAxisIndex=0, yAxisIndex=0, symbolSize=4.5, lineStyle=dict(width=2.2, type="dashed", color="#6366f1"), itemStyle=dict(color="#6366f1"), emphasis=dict(focus="series"), data=xy("masked_full_filter", "best_head_selectivity", 100.0)),
            dict(type="line", name="Masked, no tables in loss", xAxisIndex=1, yAxisIndex=1, symbolSize=4.5, lineStyle=dict(width=2.4, color="#c2410c"), itemStyle=dict(color="#c2410c"), emphasis=dict(focus="series"), data=xy("masked_no_table", "n_slot_binding_heads")),
            dict(type="line", name="Uniform (shared recipe)", xAxisIndex=1, yAxisIndex=1, symbolSize=4.5, lineStyle=dict(width=2.4, color="#0f766e"), itemStyle=dict(color="#0f766e"), emphasis=dict(focus="series"), data=xy("uniform_gidd", "n_slot_binding_heads")),
            dict(type="line", name="Masked, full filter (tables in loss)", xAxisIndex=1, yAxisIndex=1, symbolSize=4.5, lineStyle=dict(width=2.2, type="dashed", color="#6366f1"), itemStyle=dict(color="#6366f1"), emphasis=dict(focus="series"), data=xy("masked_full_filter", "n_slot_binding_heads")),
            dict(type="heatmap", name="Uniform ep 44", xAxisIndex=2, yAxisIndex=2, data=hmap("uniform_gidd", 44), label=dict(show=False), tooltip=dict(formatter="js:p => 'Uniform ep 44 · L' + p.value[1] + 'H' + p.value[0] + ': ' + p.value[2] + '% own-species attn'")),
            dict(type="heatmap", name="Uniform ep 52", xAxisIndex=3, yAxisIndex=3, data=hmap("uniform_gidd", 52), label=dict(show=False), tooltip=dict(formatter="js:p => 'Uniform ep 52 · L' + p.value[1] + 'H' + p.value[0] + ': ' + p.value[2] + '% own-species attn'")),
        ],
    )
    title = "Slot-binding attention heads snap from 1/6 chance to 95–99% right at the loss cliff"
    subtitle = (
        "64 validation teams, 6 species clean and 78 fields masked/noised (t = 78/84). Own-slot selectivity divides attention from slot i's "
        "ability/item/moves onto species i by attention onto all 6 species. Active head = >25% own-species attention and >70% selectivity."
    )
    note = "Lead slot-binding head emerges in Layer 2 across all three models (L2H7 Masked no tables, L2H4 Uniform, L2H5 Masked full filter). Rule tables in the loss delay circuit formation by 8 epochs and halve head recruitment (16 -> 7)."
    return option, title, subtitle, note


def build_ablation_figure(ablation_data):
    """Storyboard Figure 3: causal head ablation (top-k slot-binding heads vs matched random non-SB controls)."""
    ks = [str(k) for k in ablation_data["ks"]]

    def vals(arm_id, bucket, key):
        return [round(ablation_data["arms"][arm_id][bucket][k][key] * 100.0, 1) for k in ks]

    option = dict(
        animation=False,
        legend=dict(top=2, textStyle=dict(fontSize=11.5), data=["Slot-binding heads ablated", "Matched random non-SB heads (3x mean)"]),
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
            dict(type="line", name="Slot-binding heads ablated", xAxisIndex=0, yAxisIndex=0, symbolSize=7, lineStyle=dict(width=2.6, color="#dc2626"), itemStyle=dict(color="#dc2626"), emphasis=dict(focus="series"), data=vals("masked_no_table", "slot_binding_ablation", "legality")),
            dict(type="line", name="Matched random non-SB heads (3x mean)", xAxisIndex=0, yAxisIndex=0, symbolSize=6, lineStyle=dict(width=2.2, type="dashed", color="#64748b"), itemStyle=dict(color="#64748b"), emphasis=dict(focus="series"), data=vals("masked_no_table", "random_control", "legality")),
            dict(type="line", name="Slot-binding heads ablated", xAxisIndex=1, yAxisIndex=1, symbolSize=7, lineStyle=dict(width=2.6, color="#dc2626"), itemStyle=dict(color="#dc2626"), emphasis=dict(focus="series"), data=vals("uniform_gidd", "slot_binding_ablation", "legality")),
            dict(type="line", name="Matched random non-SB heads (3x mean)", xAxisIndex=1, yAxisIndex=1, symbolSize=6, lineStyle=dict(width=2.2, type="dashed", color="#64748b"), itemStyle=dict(color="#64748b"), emphasis=dict(focus="series"), data=vals("uniform_gidd", "random_control", "legality")),
            dict(type="line", name="Illegal moves (SB ablated)", xAxisIndex=2, yAxisIndex=2, symbolSize=6, lineStyle=dict(width=2.4, color="#ea580c"), itemStyle=dict(color="#ea580c"), emphasis=dict(focus="series"), data=vals("masked_no_table", "slot_binding_ablation", "move_err")),
            dict(type="line", name="Illegal abilities (SB ablated)", xAxisIndex=2, yAxisIndex=2, symbolSize=6, lineStyle=dict(width=2.4, color="#dc2626"), itemStyle=dict(color="#dc2626"), emphasis=dict(focus="series"), data=vals("masked_no_table", "slot_binding_ablation", "ability_err")),
            dict(type="line", name="Illegal moves (random ctrl)", xAxisIndex=2, yAxisIndex=2, symbolSize=5, lineStyle=dict(width=1.8, type="dashed", color="#94a3b8"), itemStyle=dict(color="#94a3b8"), emphasis=dict(focus="series"), data=vals("masked_no_table", "random_control", "move_err")),
            dict(type="line", name="Illegal abilities (random ctrl)", xAxisIndex=2, yAxisIndex=2, symbolSize=5, lineStyle=dict(width=1.8, type="dotted", color="#64748b"), itemStyle=dict(color="#64748b"), emphasis=dict(focus="series"), data=vals("masked_no_table", "random_control", "ability_err")),
            dict(type="line", name="Illegal moves (SB ablated)", xAxisIndex=3, yAxisIndex=3, symbolSize=6, lineStyle=dict(width=2.4, color="#ea580c"), itemStyle=dict(color="#ea580c"), emphasis=dict(focus="series"), data=vals("uniform_gidd", "slot_binding_ablation", "move_err")),
            dict(type="line", name="Illegal abilities (SB ablated)", xAxisIndex=3, yAxisIndex=3, symbolSize=6, lineStyle=dict(width=2.4, color="#dc2626"), itemStyle=dict(color="#dc2626"), emphasis=dict(focus="series"), data=vals("uniform_gidd", "slot_binding_ablation", "ability_err")),
            dict(type="line", name="Illegal moves (random ctrl)", xAxisIndex=3, yAxisIndex=3, symbolSize=5, lineStyle=dict(width=1.8, type="dashed", color="#94a3b8"), itemStyle=dict(color="#94a3b8"), emphasis=dict(focus="series"), data=vals("uniform_gidd", "random_control", "move_err")),
            dict(type="line", name="Illegal abilities (random ctrl)", xAxisIndex=3, yAxisIndex=3, symbolSize=5, lineStyle=dict(width=1.8, type="dotted", color="#64748b"), itemStyle=dict(color="#64748b"), emphasis=dict(focus="series"), data=vals("uniform_gidd", "random_control", "ability_err")),
        ],
    )
    title = "Causal ablation confirms the slot-binding circuit: knocking out 8/48 heads drops legality to 1.6% in both models"
    subtitle = (
        "Epoch-80 checkpoints (shared 5e-4 -> 5e-5 recipe), 64 unconstrained teams per condition at ask 12/24, guidance 1. "
        "Exact head zeroing via self_attn.out_proj weight columns; random controls average 3 draws from the bottom 24 non-slot-binding heads."
    )
    note = "Bottom panels: solid orange = illegal moves (SB ablated), solid red = illegal abilities (SB ablated); dashed/dotted grey = matched random controls."
    return option, title, subtitle, note


def build_all_figures(curves_path=CURVES_PATH, circuit_path=CIRCUIT_PATH, ablation_path=ABLATION_PATH, out_dir=FIG_DIR):
    """Write all three mechanistic slot-binding storyboard HTML figures to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    if Path(curves_path).exists():
        opt, title, sub, note = build_phase_transition_figure(json.loads(Path(curves_path).read_text()))
        pages.append(write_chart(opt, out_dir / "01_train_val_phase_transition.html", title=title, subtitle=sub, note=note, height=370))
    if Path(circuit_path).exists():
        opt, title, sub, note = build_emergence_figure(json.loads(Path(circuit_path).read_text()))
        pages.append(write_chart(opt, out_dir / "02_slot_binding_head_emergence.html", title=title, subtitle=sub, note=note, height=575))
    if Path(ablation_path).exists():
        opt, title, sub, note = build_ablation_figure(json.loads(Path(ablation_path).read_text()))
        pages.append(write_chart(opt, out_dir / "03_causal_head_ablation.html", title=title, subtitle=sub, note=note, height=530))
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure-attention", action="store_true")
    parser.add_argument("--measure-ablation", action="store_true")
    parser.add_argument("--figures-only", action="store_true")
    parser.add_argument("--curves", type=Path, default=CURVES_PATH)
    parser.add_argument("--circuit", type=Path, default=CIRCUIT_PATH)
    parser.add_argument("--ablation", type=Path, default=ABLATION_PATH)
    parser.add_argument("--figure-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    if args.measure_attention:
        measure_attention_emergence(out_path=args.circuit, curves_path=args.curves)
    if args.measure_ablation:
        measure_causal_ablation(circuit_path=args.circuit, out_path=args.ablation)
    if args.figures_only or args.measure_attention or args.measure_ablation:
        for page in build_all_figures(args.curves, args.circuit, args.ablation, args.figure_dir):
            print(f"Figure: {page}")


if __name__ == "__main__":
    main()
