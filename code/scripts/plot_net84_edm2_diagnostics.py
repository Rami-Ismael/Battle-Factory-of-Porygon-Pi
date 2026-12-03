"""Generate ECharts diagnostic and post-hoc EMA sweep figures for Net84 (Matched-214k, issue #541).

Reads:
  1. The instrumented training run JSON (`stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_edm2_diag_cap80.json`).
  2. The post-hoc EMA sweep JSON (`..._phema_sweep.json`).

Writes four interactive standalone ECharts HTML pages via `code/src/echarts_chart.py`:
  - `training_dynamics_magnitudes.html`: activation RMS, weight RMS, and update-to-weight ratio over epochs.
  - `per_t_gradient_imbalance.html`: gradient L2 norm and loss spread across the 8 masking-rate strata.
  - `rule_shares_over_training.html`: overall illegal share and all 8 rule-breaking shares over epochs.
  - `phema_sweep_and_cfg.html`: held-out nats (tables off) and first-try legality across EMA profiles x CFG guidance.

Usage:
    /tmp/vgc-pilot/.venv/bin/python code/scripts/plot_net84_edm2_diagnostics.py \\
        --run-json ~/Documents/code/vgc-team-generator-pilot/results/stat84_...json \\
        --sweep-json ~/Documents/code/vgc-team-generator-pilot/results/stat84_..._phema_sweep.json \\
        --out-dir ~/vgc-data/results/net84_edm2_diag_charts
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from echarts_chart import write_chart

PALETTE = ("#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#4b5563", "#65a30d")

ACT_LAYERS = (
    ("emb_sum", "Embedding + conditioning sum"),
    ("block_0", "Transformer block 1 output"),
    ("block_2", "Transformer block 3 output"),
    ("block_5", "Transformer block 6 output"),
    ("final_ln", "Final LayerNorm output"),
    ("head_logits", "Field output logits"),
)

WEIGHT_GROUPS = (
    ("emb", "Embeddings & positions"),
    ("block_0_attn", "Block 1 attention"),
    ("block_5_attn", "Block 6 attention"),
    ("block_0_ffn", "Block 1 feed-forward"),
    ("block_5_ffn", "Block 6 feed-forward"),
    ("head", "Field output heads"),
    ("stat_head", "Stat Point output head"),
)

UPDATE_GROUPS = (
    ("emb", "Embeddings & positions"),
    ("block_0_ffn", "Block 1 feed-forward"),
    ("block_5_ffn", "Block 6 feed-forward"),
    ("head", "Field output heads"),
    ("stat_head", "Stat Point output head"),
)


def _line_series(name: str, data: list, *, color: str, x_idx: int = 0, y_idx: int = 0, dashed: bool = False) -> dict:
    style = {"width": 2.0, "type": "dashed" if dashed else "solid"}
    return {
        "name": name,
        "type": "line",
        "xAxisIndex": x_idx,
        "yAxisIndex": y_idx,
        "showSymbol": False,
        "emphasis": {"focus": "series"},
        "color": color,
        "lineStyle": style,
        "data": data,
    }


def _zoom_controls(x_indices: list[int]) -> list[dict]:
    return [
        {"type": "inside", "xAxisIndex": x_indices},
        {"type": "slider", "xAxisIndex": x_indices, "bottom": 8, "height": 18},
    ]


def plot_training_dynamics(run_data: dict, out_dir: Path) -> Path:
    """Three-panel ECharts page: activation RMS, weight RMS, and step update-to-weight ratio across epochs."""
    curves = [c for c in run_data.get("curves", []) if isinstance(c.get("diagnostics"), dict)]
    epochs = [int(c["epoch"]) for c in curves]
    series = []
    for idx, (key, label) in enumerate(ACT_LAYERS):
        pts = [[ep, round(float(c["diagnostics"]["act_rms"][key]), 5)]
               for ep, c in zip(epochs, curves) if key in c["diagnostics"].get("act_rms", {})]
        if pts:
            series.append(_line_series(label, pts, color=PALETTE[idx % len(PALETTE)], x_idx=0, y_idx=0))
    for idx, (key, label) in enumerate(WEIGHT_GROUPS):
        pts = [[ep, round(float(c["diagnostics"]["weight_rms"][key]), 5)]
               for ep, c in zip(epochs, curves) if key in c["diagnostics"].get("weight_rms", {})]
        if pts:
            series.append(_line_series(label, pts, color=PALETTE[idx % len(PALETTE)], x_idx=1, y_idx=1))
    glob_pts = [[ep, round(float(c["diagnostics"]["summary"]["step_update_ratio_global"]), 6)] for ep, c in zip(epochs, curves)]
    series.append(_line_series("Global step update ratio", glob_pts, color="#0b0b0b", x_idx=2, y_idx=2, dashed=True))
    for idx, (key, label) in enumerate(UPDATE_GROUPS):
        pts = [[ep, round(float(c["diagnostics"]["step_update_ratio"][key]), 6)]
               for ep, c in zip(epochs, curves) if key in c["diagnostics"].get("step_update_ratio", {})]
        if pts:
            series.append(_line_series(f"{label} step ratio", pts, color=PALETTE[idx % len(PALETTE)], x_idx=2, y_idx=2))
    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"type": "scroll", "top": 4},
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "grid": [
            {"left": 70, "right": 28, "top": 64, "height": "20%"},
            {"left": 70, "right": 28, "top": "40%", "height": "20%"},
            {"left": 70, "right": 28, "top": "71%", "height": "19%"},
        ],
        "xAxis": [
            {"type": "value", "gridIndex": 0, "min": min(epochs, default=1), "max": max(epochs, default=1)},
            {"type": "value", "gridIndex": 1, "min": min(epochs, default=1), "max": max(epochs, default=1)},
            {"type": "value", "gridIndex": 2, "name": "Epoch", "nameLocation": "middle", "nameGap": 26,
             "min": min(epochs, default=1), "max": max(epochs, default=1)},
        ],
        "yAxis": [
            {"type": "value", "gridIndex": 0, "name": "Activation RMS"},
            {"type": "log", "gridIndex": 1, "name": "Weight RMS (log)", "min": 0.02, "max": 1.5},
            {"type": "log", "gridIndex": 2, "name": "||Δw||₂ / ||w||₂"},
        ],
        "dataZoom": _zoom_controls([0, 1, 2]),
        "series": series,
    }
    return write_chart(
        option,
        out_dir / "training_dynamics_magnitudes.html",
        title="Net84 (Matched-214k) activation, weight, and update magnitude dynamics",
        subtitle="Table-free 5e-4 cosine baseline: per-layer activation RMS, log-scale weight RMS (2–4x backbone/head growth that saturates), and step update ratio",
        note="Measured non-invasively on a fixed 128-team validation probe at each epoch end; single-step ratio averages the last 4 optimizer steps.",
        height=780,
    )


def plot_per_t_imbalance(run_data: dict, out_dir: Path) -> Path:
    """Two-panel ECharts page: per-t gradient L2 norm and loss std across the 8 deterministic masking-rate strata."""
    curves = [c for c in run_data.get("curves", []) if isinstance(c.get("diagnostics"), dict) and c["diagnostics"].get("per_t")]
    epochs = [int(c["epoch"]) for c in curves]
    strata = [float(r["t"]) for r in curves[0]["diagnostics"]["per_t"]] if curves else []
    series = []
    for s_idx, t_val in enumerate(strata):
        color = PALETTE[s_idx % len(PALETTE)]
        label = f"t = {t_val:.4f}"
        g_pts = [[ep, round(float(c["diagnostics"]["per_t"][s_idx]["grad_norm"]), 5)] for ep, c in zip(epochs, curves)]
        l_pts = [[ep, round(float(c["diagnostics"]["per_t"][s_idx]["loss_std"]), 5)] for ep, c in zip(epochs, curves)]
        series.append(_line_series(label, g_pts, color=color, x_idx=0, y_idx=0))
        series.append(_line_series(label, l_pts, color=color, x_idx=1, y_idx=1))
    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 4, "itemGap": 10, "itemWidth": 16, "textStyle": {"fontSize": 11}},
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "grid": [
            {"left": 70, "right": 28, "top": 86, "height": "31%"},
            {"left": 70, "right": 28, "top": "55%", "height": "31%"},
        ],
        "xAxis": [
            {"type": "value", "gridIndex": 0, "min": min(epochs, default=1), "max": max(epochs, default=1)},
            {"type": "value", "gridIndex": 1, "name": "Epoch", "nameLocation": "middle", "nameGap": 26,
             "min": min(epochs, default=1), "max": max(epochs, default=1)},
        ],
        "yAxis": [
            {"type": "value", "gridIndex": 0, "name": "Gradient L2 norm"},
            {"type": "value", "gridIndex": 1, "name": "Per-example ELBO std"},
        ],
        "dataZoom": _zoom_controls([0, 1]),
        "series": series,
    }
    return write_chart(
        option,
        out_dir / "per_t_gradient_imbalance.html",
        title="Net84 (Matched-214k) per-masking-rate gradient and loss imbalance",
        subtitle="Global gradient L2 norm and per-example ELBO std across 8 fixed masking-rate strata (t = 0.0625 to 0.9375)",
        note="Computed via torch.autograd.grad on a fixed 128-team validation probe with 1/t ELBO weighting and tables off; clicking a legend item toggles both panels.",
        height=660,
    )


def plot_rule_shares(run_data: dict, out_dir: Path) -> Path:
    """Two-panel ECharts page: rule-breaking shares over epochs + Fixed 0.999 EMA vs Raw validation loss."""
    curves = [c for c in run_data.get("curves", []) if isinstance(c.get("rule_shares"), dict)]
    epochs = [int(c["epoch"]) for c in curves]
    rules = list(curves[0]["rule_shares"].keys()) if curves else []
    series = []
    if curves:
        ill_pts = [[ep, round(float(c["illegal_share"]) * 100.0, 2)] for ep, c in zip(epochs, curves) if "illegal_share" in c]
        series.append(_line_series("Overall illegal share", ill_pts, color="#0b0b0b", x_idx=0, y_idx=0, dashed=True))
    for idx, rule in enumerate(rules):
        pts = [[ep, round(float(c["rule_shares"][rule]) * 100.0, 2)] for ep, c in zip(epochs, curves)]
        series.append(_line_series(rule, pts, color=PALETTE[idx % len(PALETTE)], x_idx=0, y_idx=0))
    val_curves = [c for c in run_data.get("curves", []) if "val_loss" in c]
    v_eps = [int(c["epoch"]) for c in val_curves]
    series.append(_line_series("Fixed 0.999 EMA val loss", [[ep, round(float(c["val_loss"]), 5)] for ep, c in zip(v_eps, val_curves)],
                               color="#2563eb", x_idx=1, y_idx=1))
    raw_pts = [[ep, round(float(c["raw_val_loss"]), 5)] for ep, c in zip(v_eps, val_curves) if "raw_val_loss" in c]
    if raw_pts:
        series.append(_line_series("No EMA (raw weights) val loss", raw_pts, color="#dc2626", x_idx=1, y_idx=1))
    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"type": "scroll", "top": 4},
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "grid": [
            {"left": 70, "right": 28, "top": 66, "height": "39%"},
            {"left": 70, "right": 28, "top": "59%", "height": "27%"},
        ],
        "xAxis": [
            {"type": "value", "gridIndex": 0, "min": min(v_eps, default=1), "max": max(v_eps, default=1)},
            {"type": "value", "gridIndex": 1, "name": "Epoch", "nameLocation": "middle", "nameGap": 26,
             "min": min(v_eps, default=1), "max": max(v_eps, default=1)},
        ],
        "yAxis": [
            {"type": "value", "gridIndex": 0, "name": "Rule-breaking teams (%)", "min": 0, "max": 100},
            {"type": "value", "gridIndex": 1, "name": "Validation ELBO loss"},
        ],
        "dataZoom": _zoom_controls([0, 1]),
        "series": series,
    }
    return write_chart(
        option,
        out_dir / "rule_shares_over_training.html",
        title="Net84 (Matched-214k) unconstrained rule-breaking shares and EMA vs. raw validation loss",
        subtitle="Per-epoch Showdown legality violation breakdown on Fixed 0.999 averaged weights (tables off, CFG 2.0) alongside EMA and raw validation ELBO",
        note="Matches AGENTS.md logging policy: overall illegal share plus all 8 individual rule_shares over training. Averaged weights lag raw weights during the ep 29–35 phase change.",
        height=680,
    )


def _short_profile_label(prof: dict) -> str:
    if prof["kind"] == "no_ema":
        return "No EMA"
    if prof["kind"] == "fixed_ema_0999":
        return "Fixed 0.999"
    return f"σ={prof['std']:.3f}"


def plot_phema_sweep(sweep_data: dict, out_dir: Path) -> Path:
    """Two-panel ECharts page: held-out nats (tables off) and EMA x CFG legality across all evaluated profiles."""
    profiles = sweep_data.get("profiles", [])
    labels = [_short_profile_label(p) for p in profiles]
    nats_vals = [round(float(p["nats_off"]["nats"]), 3) for p in profiles]
    guidances = [f"{float(g):g}" for g in sweep_data.get("guidances", (1.0, 2.0, 4.0))]
    series = [{
        "name": "Held-out nats (tables off)",
        "type": "bar",
        "xAxisIndex": 0,
        "yAxisIndex": 0,
        "barMaxWidth": 34,
        "itemStyle": {"color": "#2563eb"},
        "label": {"show": True, "position": "top", "formatter": "{c}", "fontSize": 10},
        "data": nats_vals,
    }]
    for idx, g_key in enumerate(guidances):
        leg_vals = [round(float(p["cfg_legality"][g_key]["legal_share"]) * 100.0, 2)
                    for p in profiles if g_key in p.get("cfg_legality", {})]
        series.append({
            "name": f"Legality at CFG {g_key}",
            "type": "line",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "symbolSize": 7,
            "emphasis": {"focus": "series"},
            "color": PALETTE[(idx + 1) % len(PALETTE)],
            "lineStyle": {"width": 2.2},
            "data": leg_vals,
        })
    y_min = max(0.0, round(min(nats_vals) - 0.55, 1)) if nats_vals else 0.0
    y_max = round(max(nats_vals) + 0.55, 1) if nats_vals else 100.0
    all_leg = [v for s in series[1:] for v in s["data"]]
    leg_min = max(0, int((min(all_leg) // 10) * 10)) if all_leg else 0
    leg_max = min(100, int(((max(all_leg) // 5) + 2) * 5)) if all_leg else 100
    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 4, "itemGap": 12, "textStyle": {"fontSize": 11}},
        "grid": [
            {"left": 70, "right": 28, "top": 68, "height": "33%"},
            {"left": 70, "right": 28, "top": "56%", "height": "31%"},
        ],
        "xAxis": [
            {"type": "category", "gridIndex": 0, "data": labels, "axisLabel": {"interval": 0, "rotate": 25, "fontSize": 11}},
            {"type": "category", "gridIndex": 1, "data": labels, "name": "Weight averaging profile",
             "nameLocation": "middle", "nameGap": 46, "axisLabel": {"interval": 0, "rotate": 25, "fontSize": 11}},
        ],
        "yAxis": [
            {"type": "value", "gridIndex": 0, "name": "Held-out nats (tables off)", "min": y_min, "max": y_max},
            {"type": "value", "gridIndex": 1, "name": "First-try legality (%)", "min": leg_min, "max": leg_max},
        ],
        "series": series,
    }
    return write_chart(
        option,
        out_dir / "phema_sweep_and_cfg.html",
        title=f"Net84 (Matched-214k, epoch {sweep_data.get('target_epoch')}) post-hoc EMA vs. No EMA & Fixed 0.999 EMA",
        subtitle="Top: exact held-out species-first nats (tables off, lower is better). Bottom: unconstrained first-try legality across CFG 1.0 / 2.0 / 4.0",
        note=f"Single instrumented training run ({sweep_data.get('target_step')} steps); legality drawn on {sweep_data.get('legality_teams')} teams per cell with tables off (SE ~2 pp).",
        height=720,
    )


def generate_all(run_json: Path, sweep_json: Path | None, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    if run_json is not None and run_json.exists():
        run_data = json.loads(run_json.read_text())
        written.append(plot_training_dynamics(run_data, out_dir))
        written.append(plot_per_t_imbalance(run_data, out_dir))
        written.append(plot_rule_shares(run_data, out_dir))
    if sweep_json is not None and sweep_json.exists():
        sweep_data = json.loads(sweep_json.read_text())
        written.append(plot_phema_sweep(sweep_data, out_dir))
    return written


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-json", type=Path, required=True, help="instrumented training run JSON")
    p.add_argument("--sweep-json", type=Path, default=None, help="post-hoc EMA sweep JSON")
    p.add_argument("--out-dir", type=Path, required=True, help="output directory for ECharts HTML pages")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    paths = generate_all(args.run_json, args.sweep_json, args.out_dir)
    for path in paths:
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
