"""Probe per-field cross-entropy and Pokémon-to-field matching heads across saved Net84 snapshots.

Reproduces the two-step phase-change audit for issue #541 on saved raw and Fixed 0.999 EMA snapshots:
  1. Mean cross-entropy per masked field type (species, ability, item, move, nature, tera, stat_points)
     across 8 deterministic masking rates on held-out validation teams.
  2. Active Pokémon-to-field matching attention heads (own-species attention > 0.25 and selectivity > 0.70)
     using `slot_binding_circuit84.score_attention`.

Usage:
    /tmp/vgc-pilot/.venv/bin/python code/scripts/probe_net84_phase_change.py \\
        --name stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_edm2_diag_cap80
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
import asked_vs_got as X
import nats_check as NC
import slot_binding_circuit84 as C
from checkpoints import load_checkpoint

DEFAULT_EPOCHS = (20, 24, 28, 32, 36, 40, 76)
DEFAULT_KINDS = ("raw", "fixed_ema")


def _load_manifest(snap_dir: Path) -> dict[tuple[str, int], Path]:
    manifest = json.loads((snap_dir / "manifest.json").read_text())
    index: dict[tuple[str, int], Path] = {}
    for entry in manifest.get("snapshots", []):
        raw_kind = str(entry["kind"])
        short_kind = raw_kind.removesuffix("_snapshot")
        epoch = int(entry["epoch"])
        path = snap_dir / str(entry["file"])
        index[(raw_kind, epoch)] = path
        index[(short_kind, epoch)] = path
    return index


def _probe_snapshot(
    net: torch.nn.Module,
    snap_path: Path,
    *,
    rt: dict,
    xm: torch.Tensor,
    t78: torch.Tensor,
    w_attn: torch.Tensor,
    x_val: torch.Tensor,
    w_val: torch.Tensor,
    ts: list[float],
    masks: list[torch.Tensor],
    col_types: np.ndarray,
    type_names: list[str],
) -> dict:
    M = rt["M"]
    sd = load_checkpoint(snap_path, map_location="cpu")["sd"]
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    with torch.no_grad():
        own, _, sel = C.score_attention(C._extract_attn_weights(net, xm, t78, w_attn, False, rt))
        num = np.zeros(84, dtype=np.float64)
        den = np.zeros(84, dtype=np.float64)
        for t_val, mask in zip(ts, masks):
            t_vec = torch.full((len(x_val),), t_val)
            ce = M.per_column_ce(net.logits(net(x_val.masked_fill(mask, 0), t_vec, w_val)), x_val)
            num += (ce * mask).sum(0).numpy()
            den += mask.sum(0).numpy()
    best = tuple(int(i) for i in np.unravel_index(own.argmax(), own.shape))
    active = int(((own > 0.25) & (sel > 0.70)).sum())
    max_sel_hi = float(sel[own > 0.10].max()) if (own > 0.10).any() else 0.0
    field_ce = {name: round(float(num[col_types == name].sum() / den[col_types == name].sum()), 4) for name in type_names}
    return {
        "snapshot": snap_path.name,
        "best_head": list(best),
        "best_head_own": round(float(own[best]), 4),
        "best_head_selectivity": round(float(sel[best]), 4),
        "max_selectivity_own_gt_010": round(max_sel_hi, 4),
        "active_matching_heads": active,
        "total_heads": int(own.size),
        "field_ce": field_ce,
    }


def run_probe(
    name: str,
    *,
    epochs: tuple[int, ...] = DEFAULT_EPOCHS,
    kinds: tuple[str, ...] = DEFAULT_KINDS,
    n_teams: int = 384,
    attn_teams: int = 64,
    seed: int = 0,
    attn_seed: int = 2026,
) -> dict:
    torch.set_num_threads(4)
    rt = C._import_runtime()
    M, L = rt["M"], rt["L"]
    V, xm, _, t78, w_attn = C._prepare_validation_inputs(rt, n_teams=attn_teams, seed=attn_seed)
    ck = load_checkpoint(Path(L.CK) / f"{name}.pt", map_location="cpu")
    net = M.Net84(V, **ck["members"][0]["net_kw"]).eval()

    data = np.load(X.RES / "lossdata84_shuffled_only.npz")
    val_mask = data["all_val"] & ~np.isnan(data["all_W"])
    x_val = torch.as_tensor(data["all_X"][val_mask][:n_teams].astype(np.int64))
    w_val = torch.as_tensor(data["all_W"][val_mask][:n_teams].astype(np.float32))
    gen = torch.Generator().manual_seed(seed)
    ts = [(k + 0.5) / 8.0 for k in range(8)]
    masks = [torch.rand(x_val.shape, generator=gen) < t_val for t_val in ts]
    col_types = np.array(NC.column_types(M))
    type_names = list(dict.fromkeys(col_types))

    snap_index = _load_manifest(Path(L.CK) / f"{name}_phema")
    rows = []
    for kind in kinds:
        for epoch in epochs:
            snap_path = snap_index.get((kind, int(epoch)))
            if snap_path is None or not snap_path.exists():
                continue
            row = _probe_snapshot(
                net,
                snap_path,
                rt=rt,
                xm=xm,
                t78=t78,
                w_attn=w_attn,
                x_val=x_val,
                w_val=w_val,
                ts=ts,
                masks=masks,
                col_types=col_types,
                type_names=type_names,
            )
            row["kind"] = kind
            row["epoch"] = int(epoch)
            rows.append(row)
    return {
        "name": name,
        "n_teams": len(x_val),
        "attn_teams": int(attn_teams),
        "seed": int(seed),
        "attn_seed": int(attn_seed),
        "field_types": type_names,
        "rows": rows,
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="checkpoint stem (e.g. stat84_..._edm2_diag_cap80)")
    p.add_argument("--epochs", default="20,24,28,32,36,40,76", help="comma-separated snapshot epochs")
    p.add_argument("--kinds", default="raw,fixed_ema", help="comma-separated snapshot kinds")
    p.add_argument("--n-teams", type=int, default=384, help="validation teams for per-field CE")
    p.add_argument("--attn-teams", type=int, default=64, help="validation teams for attention probe")
    p.add_argument("--out", type=Path, default=None, help="optional output JSON path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    epochs = tuple(int(x.strip()) for x in args.epochs.split(",") if x.strip())
    kinds = tuple(x.strip() for x in args.kinds.split(",") if x.strip())
    result = run_probe(args.name, epochs=epochs, kinds=kinds, n_teams=args.n_teams, attn_teams=args.attn_teams)
    for row in result["rows"]:
        ce = row["field_ce"]
        print(
            f"{row['kind']:9s} ep={row['epoch']:2d} | active={row['active_matching_heads']:2d}/{row['total_heads']} "
            f"sel={row['best_head_selectivity']:.2f} | "
            f"sp={ce['species']:.3f} ab={ce['ability']:.3f} mv={ce['move']:.3f} st={ce['Stat Points']:.3f}",
            flush=True,
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
