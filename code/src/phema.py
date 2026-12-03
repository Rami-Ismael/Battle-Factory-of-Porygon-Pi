"""Post-hoc power-function Exponential Moving Average (EDM2, Karras et al., CVPR 2024, arXiv:2312.02696).

Verified directly against NVlabs/edm2@4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc:
  - training/phema.py (Eqs. 108, 121, 123, 126, 127, 151; Algorithms 2 and 3)
  - reconstruct_phema.py (linear combination of periodic fp16 snapshots in float32)

Designed to be strictly non-invasive: tracking and snapshotting never touch the live model's
parameters, gradients, optimizer state, or random number streams.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from checkpoints import load_checkpoint

MAX_REL_STD = math.sqrt(1.0 / 12.0)                  # ~0.288675; upper domain bound of power-function EMA
DEFAULT_STDS = (0.050, 0.100)                         # NVlabs/edm2 PowerFunctionEMA default tracked pair
NET84_SWEEP_STDS = (0.005, 0.015, 0.050, 0.100)       # covers fixed-0.999 neighborhood (~0.015) and full EDM2 sweep


def exp_to_std(gamma: float) -> float:
    """Relative standard deviation sigma_rel of a power-function EMA with exponent gamma > -1 (EDM2 Eq. 123)."""
    gamma = float(gamma)
    if gamma <= -1.0:
        raise ValueError(f"gamma must be > -1, got {gamma}")
    return math.sqrt((gamma + 1.0) / (((gamma + 2.0) ** 2) * (gamma + 3.0)))


def std_to_exp(std: float) -> float:
    """Power-function exponent gamma for relative standard deviation std in (0, sqrt(1/12)) (EDM2 Eq. 126, Alg. 2)."""
    std = float(std)
    if not (0.0 < std < MAX_REL_STD):
        raise ValueError(f"std must lie in (0, {MAX_REL_STD:.6f}), got {std}")
    inv_var = std ** -2
    roots = np.roots([1.0, 7.0, 16.0 - inv_var, 12.0 - inv_var])
    return float(np.real(roots).max())


def power_function_beta(gamma: float, step: int, delta: int = 1) -> float:
    """Per-step EMA decay factor beta(t_next) = (1 - t_delta / t_next) ** (gamma + 1) (EDM2 Eq. 127).

    At 1-indexed step == 1 with delta == 1, beta == 0 so EMA initializes to theta_1 with zero warm-up bias.
    """
    if step <= 0:
        raise ValueError(f"step must be positive (1-indexed), got {step}")
    if delta <= 0:
        raise ValueError(f"delta must be positive, got {delta}")
    base = max(0.0, 1.0 - float(delta) / float(step))
    return float(base ** (float(gamma) + 1.0))


def p_dot_p(t_a, gamma_a, t_b, gamma_b):
    """Exact L2 inner product <p_a, p_b> between continuous power-function EMA profiles (EDM2 Eq. 151)."""
    t_a, gamma_a, t_b, gamma_b = np.broadcast_arrays(
        np.asarray(t_a, dtype=np.float64),
        np.asarray(gamma_a, dtype=np.float64),
        np.asarray(t_b, dtype=np.float64),
        np.asarray(gamma_b, dtype=np.float64),
    )
    if (t_a <= 0).any() or (t_b <= 0).any():
        raise ValueError("profile step times must be strictly positive")
    t_min = np.minimum(t_a, t_b)
    t_max = np.maximum(t_a, t_b)
    ratio = t_min / t_max
    exp = np.where(t_a < t_b, gamma_b, gamma_a)
    return (gamma_a + 1.0) * (gamma_b + 1.0) * (ratio ** exp) / ((gamma_a + gamma_b + 1.0) * t_max)


def solve_posthoc_coefficients(in_steps, in_stds, out_steps, out_stds) -> np.ndarray:
    """Least-squares blending weights [M, K] synthesizing target profiles (out_steps, out_stds) from snapshots (Alg. 3)."""
    in_t = np.asarray(in_steps, dtype=np.float64)
    out_t = np.asarray(out_steps, dtype=np.float64)
    in_g = np.array([std_to_exp(s) for s in in_stds], dtype=np.float64)
    out_g = np.array([std_to_exp(s) for s in out_stds], dtype=np.float64)
    if len(in_t) == 0 or len(out_t) == 0:
        raise ValueError("in_steps and out_steps must be non-empty")
    if len(in_t) != len(in_g) or len(out_t) != len(out_g):
        raise ValueError("steps and stds must have matching lengths")
    if float(in_t.max()) > float(out_t.min()):
        raise ValueError(f"causal synthesis requires max(in_steps) <= min(out_steps): {in_t.max()} > {out_t.min()}")
    gram = p_dot_p(in_t[:, None], in_g[:, None], in_t[None, :], in_g[None, :])
    rhs = p_dot_p(in_t[:, None], in_g[:, None], out_t[None, :], out_g[None, :])
    weights = np.linalg.solve(gram, rhs)
    return weights / np.sum(weights, axis=0, keepdims=True)


def posthoc_reconstruction_diagnostics(in_steps, in_stds, out_steps, out_stds, weights: np.ndarray) -> list[dict]:
    """Exact relative L2 profile approximation error and L1 weight norm for each synthesized target profile."""
    in_t = np.asarray(in_steps, dtype=np.float64)
    out_t = np.asarray(out_steps, dtype=np.float64)
    in_g = np.array([std_to_exp(s) for s in in_stds], dtype=np.float64)
    out_g = np.array([std_to_exp(s) for s in out_stds], dtype=np.float64)
    gram = p_dot_p(in_t[:, None], in_g[:, None], in_t[None, :], in_g[None, :])
    rhs = p_dot_p(in_t[:, None], in_g[:, None], out_t[None, :], out_g[None, :])
    self_ip = p_dot_p(out_t, out_g, out_t, out_g)
    err_sq = np.einsum("ik,ij,jk->k", weights, gram, weights) - 2.0 * np.einsum("ik,ik->k", weights, rhs) + self_ip
    rel_l2 = np.sqrt(np.maximum(err_sq, 0.0) / self_ip)
    l1_norm = np.abs(weights).sum(axis=0)
    return [
        dict(
            out_step=int(out_t[k]),
            out_std=float(out_stds[k]),
            out_gamma=float(out_g[k]),
            rel_l2_error=float(rel_l2[k]),
            weight_l1_norm=float(l1_norm[k]),
            min_weight=float(weights[:, k].min()),
            max_weight=float(weights[:, k].max()),
            n_snapshots=len(in_t),
        )
        for k in range(len(out_t))
    ]


def snapshot_state_dict(model_or_sd, dtype: torch.dtype | None = torch.float16) -> dict[str, torch.Tensor]:
    """Detached CPU copy of a state dict with floating tensors optionally cast to dtype (default fp16)."""
    sd = model_or_sd.state_dict() if hasattr(model_or_sd, "state_dict") else model_or_sd
    out = {}
    for key, tensor in sd.items():
        cpu = tensor.detach().cpu()
        if dtype is not None and cpu.is_floating_point():
            cpu = cpu.to(dtype=dtype)
        else:
            cpu = cpu.clone()
        out[key] = cpu
    return out


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path)


def _snapshot_filename(kind: str, epoch: int, step: int, std: float | None = None) -> str:
    if kind == "phema_snapshot":
        return f"phema_std{std:.3f}_ep{epoch:03d}_step{step:06d}.pt"
    if kind == "raw_snapshot":
        return f"raw_ep{epoch:03d}_step{step:06d}.pt"
    if kind == "fixed_ema_snapshot":
        return f"fixed_ema_ep{epoch:03d}_step{step:06d}.pt"
    raise ValueError(f"unknown snapshot kind {kind!r}")


class PowerFunctionEMA:
    """Tracks multiple power-function EMA shadow copies alongside training and saves compact snapshots."""

    def __init__(
        self,
        net: torch.nn.Module,
        stds: tuple[float, ...] = DEFAULT_STDS,
        *,
        snapshot_dir: str | Path | None = None,
        snapshot_every_epochs: int = 4,
        save_raw: bool = True,
        save_fixed_ema: bool = True,
        snapshot_dtype: torch.dtype | None = torch.float16,
    ):
        self.stds = tuple(float(s) for s in stds)
        if not self.stds:
            raise ValueError("stds must contain at least one relative standard deviation")
        self.gammas = tuple(std_to_exp(s) for s in self.stds)
        self.emas = [copy.deepcopy(net).eval() for _ in self.stds]
        for ema_net in self.emas:
            for param in ema_net.parameters():
                param.requires_grad_(False)
        self._ema_params = [list(ema_net.parameters()) for ema_net in self.emas]
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir is not None else None
        self.snapshot_every_epochs = max(1, int(snapshot_every_epochs))
        self.save_raw = bool(save_raw)
        self.save_fixed_ema = bool(save_fixed_ema)
        self.snapshot_dtype = snapshot_dtype
        self.records: list[dict] = []
        if self.snapshot_dir is not None:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = self.snapshot_dir / "manifest.json"
            if manifest_path.exists():
                self.records = list(json.loads(manifest_path.read_text()).get("snapshots", []))

    @torch.no_grad()
    def update(self, net: torch.nn.Module, step: int, delta: int = 1) -> None:
        """Update all power-function EMA tracks after optimizer.step() (1-indexed step)."""
        net_params = list(net.parameters())
        if not net_params:
            return
        for gamma, ema_params in zip(self.gammas, self._ema_params):
            alpha = 1.0 - power_function_beta(gamma, step, delta)
            torch._foreach_lerp_(ema_params, net_params, alpha)

    def should_save(self, epoch: int, total_epochs: int) -> bool:
        """Whether snapshots should be written after 1-indexed `epoch`."""
        if self.snapshot_dir is None:
            return False
        return (epoch % self.snapshot_every_epochs == 0) or (epoch == total_epochs)

    def _save_one(self, *, kind: str, model: torch.nn.Module, epoch: int, step: int, std: float | None = None,
                  gamma: float | None = None) -> dict:
        fname = _snapshot_filename(kind, epoch, step, std)
        payload = dict(kind=kind, epoch=int(epoch), step=int(step), std=std, gamma=gamma,
                       sd=snapshot_state_dict(model, dtype=self.snapshot_dtype))
        torch.save(payload, self.snapshot_dir / fname)
        return dict(kind=kind, file=fname, epoch=int(epoch), step=int(step), std=std, gamma=gamma)

    @torch.no_grad()
    def save_epoch(self, *, epoch: int, step: int, net: torch.nn.Module, fixed_ema: torch.nn.Module | None = None) -> list[dict]:
        """Write snapshots for all tracked power-function EMAs (and optional raw/fixed EMA) and update manifest.json."""
        if self.snapshot_dir is None:
            return []
        added = []
        for std, gamma, ema_net in zip(self.stds, self.gammas, self.emas):
            added.append(self._save_one(kind="phema_snapshot", model=ema_net, epoch=epoch, step=step, std=std, gamma=gamma))
        if self.save_raw:
            added.append(self._save_one(kind="raw_snapshot", model=net, epoch=epoch, step=step, std=0.0, gamma=None))
        if self.save_fixed_ema and fixed_ema is not None:
            added.append(self._save_one(kind="fixed_ema_snapshot", model=fixed_ema, epoch=epoch, step=step, std=None, gamma=None))
        by_file = {rec["file"]: rec for rec in self.records}
        for rec in added:
            by_file[rec["file"]] = rec
        self.records = sorted(by_file.values(), key=lambda r: (r["step"], r["kind"], -1.0 if r["std"] is None else r["std"]))
        _write_json_atomic(self.snapshot_dir / "manifest.json", dict(
            stds=list(self.stds),
            gammas=list(self.gammas),
            snapshot_every_epochs=self.snapshot_every_epochs,
            snapshot_dtype=str(self.snapshot_dtype),
            snapshots=self.records,
        ))
        return added

    def metadata(self) -> dict:
        return dict(
            stds=list(self.stds),
            gammas=[round(g, 6) for g in self.gammas],
            snapshot_every_epochs=self.snapshot_every_epochs,
            save_raw=self.save_raw,
            save_fixed_ema=self.save_fixed_ema,
            snapshot_dtype=str(self.snapshot_dtype),
            saved_snapshots=len(self.records),
        )


def load_manifest(snapshot_dir: str | Path) -> dict:
    """Load the snapshot manifest written by PowerFunctionEMA."""
    return json.loads((Path(snapshot_dir) / "manifest.json").read_text())


def _accumulate_weighted_sd(accum: dict[str, torch.Tensor] | None, sd: dict[str, torch.Tensor], weight: float) -> dict[str, torch.Tensor]:
    if accum is None:
        return {
            k: (v.float() * weight if v.is_floating_point() else v.clone())
            for k, v in sd.items()
        }
    for k, v in sd.items():
        if v.is_floating_point():
            accum[k].add_(v.float(), alpha=weight)
    return accum


def reconstruct_state_dicts(
    snapshot_dir: str | Path,
    *,
    target_step: int,
    target_stds: list[float] | tuple[float, ...],
    manifest: dict | None = None,
    min_abs_weight: float = 0.0,
) -> tuple[dict[float, dict[str, torch.Tensor]], dict[float, dict]]:
    """Synthesize state dicts for each std in target_stds at target_step from saved power-function EMA snapshots.

    Accumulates floating-point tensors in float32 (matching NVlabs/edm2/reconstruct_phema.py) and returns
    (state_dicts_by_std, diagnostics_by_std).
    """
    snap_dir = Path(snapshot_dir)
    manifest = load_manifest(snap_dir) if manifest is None else manifest
    snaps = [r for r in manifest["snapshots"] if r["kind"] == "phema_snapshot" and int(r["step"]) <= int(target_step)]
    if not snaps:
        raise ValueError(f"no phema_snapshot entries with step <= {target_step} in {snap_dir}")
    in_steps = [int(r["step"]) for r in snaps]
    in_stds = [float(r["std"]) for r in snaps]
    out_stds = [float(s) for s in target_stds]
    out_steps = [int(target_step)] * len(out_stds)
    weights = solve_posthoc_coefficients(in_steps, in_stds, out_steps, out_stds)
    diag_list = posthoc_reconstruction_diagnostics(in_steps, in_stds, out_steps, out_stds, weights)
    accum: list[dict[str, torch.Tensor] | None] = [None] * len(out_stds)
    for row_idx, rec in enumerate(snaps):
        row_w = weights[row_idx]
        if min_abs_weight > 0.0 and float(np.abs(row_w).max()) < min_abs_weight:
            continue
        sd = load_checkpoint(snap_dir / rec["file"], map_location="cpu")["sd"]
        for col_idx, w in enumerate(row_w):
            if min_abs_weight > 0.0 and abs(float(w)) < min_abs_weight:
                continue
            accum[col_idx] = _accumulate_weighted_sd(accum[col_idx], sd, float(w))
    return (
        {std: accum[idx] for idx, std in enumerate(out_stds)},
        {std: diag_list[idx] for idx, std in enumerate(out_stds)},
    )


def load_named_snapshot(snapshot_dir: str | Path, *, kind: str, epoch: int | None = None, step: int | None = None) -> tuple[dict[str, torch.Tensor], dict]:
    """Load a raw_snapshot or fixed_ema_snapshot (cast to float32 for floating tensors) from snapshot_dir."""
    snap_dir = Path(snapshot_dir)
    manifest = load_manifest(snap_dir)
    matches = [r for r in manifest["snapshots"] if r["kind"] == kind]
    if epoch is not None:
        matches = [r for r in matches if int(r["epoch"]) == int(epoch)]
    if step is not None:
        matches = [r for r in matches if int(r["step"]) == int(step)]
    if not matches:
        raise FileNotFoundError(f"no {kind} matching epoch={epoch}, step={step} in {snap_dir}")
    rec = matches[-1]
    sd = load_checkpoint(snap_dir / rec["file"], map_location="cpu")["sd"]
    sd_fp32 = {k: (v.float() if v.is_floating_point() else v.clone()) for k, v in sd.items()}
    return sd_fp32, rec
