"""Non-invasive training-dynamics diagnostics for Net84 (EDM2 §2-3, arXiv:2312.02696).

Measures the four diagnostic signals EDM2 uses to detect training instability before altering any layer:
  1. Per-layer activation RMS across depth and masking-rate strata.
  2. Per-layer-group weight RMS and L2 norm over epochs.
  3. Effective update-to-weight ratio ||delta w||_2 / ||w||_2 (both single-step and epoch-level).
  4. Per-noise-level (t) loss spread and gradient L2 norm across 8 deterministic masking-rate strata.

Every measurement runs strictly without mutating live parameters, .grad buffers, optimizer state,
or global random number generators.
"""
from __future__ import annotations

import math
import re
import time

import numpy as np
import torch

from encode import NSLOT

T_STRATA = tuple((k + 0.5) / 8.0 for k in range(8))   # 0.0625, 0.1875, ..., 0.9375
_BLOCK_RE = re.compile(r"^tr\.layers\.(\d+)\.(.+)$")


def param_group_of(name: str) -> str:
    """Map a Net84 parameter name to its logical EDM2 diagnostic group."""
    m = _BLOCK_RE.match(name)
    if m:
        idx, rest = m.group(1), m.group(2)
        if rest.startswith("self_attn"):
            return f"block_{idx}_attn"
        if rest.startswith(("linear1", "linear2")):
            return f"block_{idx}_ffn"
        if rest.startswith(("norm1", "norm2")):
            return f"block_{idx}_norm"
        return f"block_{idx}_other"
    if name.startswith(("emb.", "stat_emb.", "pos")):
        return "emb"
    if name.startswith(("tproj.", "wproj.", "wnull", "mproj.", "mnull")):
        return "cond"
    if name.startswith(("ln.", "carry_ln.")):
        return "final_ln"
    if name.startswith("head."):
        return "head"
    if name.startswith("stat_head."):
        return "stat_head"
    return "other"


def _group_index(net: torch.nn.Module) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for idx, (name, _) in enumerate(net.named_parameters()):
        groups.setdefault(param_group_of(name), []).append(idx)
    return groups


@torch.no_grad()
def weight_rms_by_group(net: torch.nn.Module, groups: dict[str, list[int]] | None = None) -> tuple[dict[str, float], float]:
    """Per-group weight RMS and global weight RMS across all parameters of `net`."""
    params = list(net.parameters())
    groups = _group_index(net) if groups is None else groups
    out: dict[str, float] = {}
    tot_sq, tot_n = 0.0, 0
    for gname, idxs in groups.items():
        sq = sum(float(params[i].detach().float().pow(2).sum()) for i in idxs)
        n = sum(params[i].numel() for i in idxs)
        out[gname] = math.sqrt(sq / max(n, 1))
        tot_sq += sq
        tot_n += n
    return out, math.sqrt(tot_sq / max(tot_n, 1))


@torch.no_grad()
def update_ratio_by_group(
    prev_params: list[torch.Tensor],
    curr_params: list[torch.Tensor],
    groups: dict[str, list[int]],
) -> tuple[dict[str, float], float]:
    """Effective update-to-weight ratio ||curr - prev||_2 / (||prev||_2 + 1e-12) per group and globally."""
    out: dict[str, float] = {}
    tot_dsq, tot_wsq = 0.0, 0.0
    for gname, idxs in groups.items():
        dsq = sum(float((curr_params[i].detach().float() - prev_params[i]).pow(2).sum()) for i in idxs)
        wsq = sum(float(prev_params[i].pow(2).sum()) for i in idxs)
        out[gname] = math.sqrt(dsq) / (math.sqrt(wsq) + 1e-12)
        tot_dsq += dsq
        tot_wsq += wsq
    return out, math.sqrt(tot_dsq) / (math.sqrt(tot_wsq) + 1e-12)


def _tensor_rms(tensor: torch.Tensor) -> float:
    return math.sqrt(float(tensor.detach().float().pow(2).mean()))


def _logits_rms(logits: dict[str, torch.Tensor]) -> tuple[float, float]:
    head_sq, head_n = 0.0, 0
    for key, val in logits.items():
        if key == "stat":
            continue
        head_sq += float(val.detach().float().pow(2).sum())
        head_n += val.numel()
    stat_rms = _tensor_rms(logits["stat"]) if "stat" in logits else 0.0
    return math.sqrt(head_sq / max(head_n, 1)), stat_rms


@torch.no_grad()
def _probe_activations_once(net, xin, t_vec, w_probe) -> dict[str, float]:
    captured: dict[str, float] = {}
    handles = []
    layers = list(net.tr.layers)
    if layers:
        def _pre_hook(_mod, inp):
            captured["emb_sum"] = _tensor_rms(inp[0])
        handles.append(layers[0].register_forward_pre_hook(_pre_hook))
    for i, layer in enumerate(layers):
        def _make_hook(idx: int):
            def _hook(_mod, _inp, out):
                captured[f"block_{idx}"] = _tensor_rms(out)
            return _hook
        handles.append(layer.register_forward_hook(_make_hook(i)))
    try:
        h = net(xin, t_vec, w_probe)
        captured["final_ln"] = _tensor_rms(h)
        head_rms, stat_rms = _logits_rms(net.logits(h))
        captured["head_logits"] = head_rms
        captured["stat_logits"] = stat_rms
    finally:
        for handle in handles:
            handle.remove()
    return captured


def _grad_norms_for_loss(loss: torch.Tensor, params: list[torch.Tensor]) -> tuple[float, float]:
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    sq = 0.0
    n_tot = 0
    for p, g in zip(params, grads):
        n_tot += p.numel()
        if g is not None:
            sq += float(g.detach().float().pow(2).sum())
    return math.sqrt(sq), math.sqrt(sq / max(n_tot, 1))


def _ratio_max_min(values: list[float]) -> float:
    lo = min(values)
    hi = max(values)
    return float(hi / max(lo, 1e-12))


def _build_probe_tensors(probe_x, probe_w, sched_cpu, *, probe_size: int, seed: int, shuffle_fn, strata=T_STRATA):
    """Build deterministic shuffled probe rows, labels, and per-stratum masks using an isolated CPU Generator."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    xs = torch.as_tensor(np.asarray(probe_x, dtype=np.int64))
    ws = torch.as_tensor(np.asarray(probe_w, dtype=np.float32))
    n = min(int(probe_size), len(xs))
    perm = torch.randperm(len(xs), generator=g)[:n]
    xs, ws = xs[perm], ws[perm]
    ps = torch.rand(n, NSLOT, generator=g).argsort(1)
    xs = shuffle_fn(xs, ps)
    masks = []
    cols = xs.shape[1]
    for t_val in strata:
        u = torch.rand(n, cols, generator=g)
        masks.append(u < (float(t_val) ** sched_cpu.view(1, -1)))
    return xs, ws, masks


class Net84DynamicsLogger:
    """Strictly non-invasive per-epoch training-dynamics observer for Model84._fit."""

    def __init__(
        self,
        net: torch.nn.Module,
        tables,
        probe_x,
        probe_w,
        sched: torch.Tensor,
        *,
        table_loss: bool = False,
        probe_size: int = 128,
        probe_seed: int = 20261202,
        step_samples: int = 4,
        strata: tuple[float, ...] = T_STRATA,
    ):
        import diffusion84 as M

        self._elbo_terms = M.elbo_terms
        self.tables = tables
        self.sched = sched
        self.table_loss = bool(table_loss)
        self.step_samples = max(1, int(step_samples))
        self.strata = tuple(float(t) for t in strata)
        self.groups = _group_index(net)
        self._probe_x_cpu, self._probe_w_cpu, self._masks_cpu = _build_probe_tensors(
            probe_x, probe_w, sched.detach().cpu(),
            probe_size=probe_size, seed=probe_seed, shuffle_fn=M.shuffle_slots, strata=self.strata,
        )
        self._epoch_start_params: list[torch.Tensor] | None = None
        self._pre_step_params: list[torch.Tensor] | None = None
        self._step_ratios_accum: dict[str, list[float]] = {}
        self._step_global_accum: list[float] = []

    @torch.no_grad()
    def start_epoch(self, net: torch.nn.Module) -> None:
        """Snapshot raw parameters at epoch start and reset single-step update accumulators."""
        self._epoch_start_params = [p.detach().float().clone() for p in net.parameters()]
        self._pre_step_params = None
        self._step_ratios_accum = {g: [] for g in self.groups}
        self._step_global_accum = []

    @torch.no_grad()
    def before_step(self, net: torch.nn.Module) -> None:
        """Capture parameter values immediately before an optimizer step for step-ratio tracking."""
        self._pre_step_params = [p.detach().float().clone() for p in net.parameters()]

    @torch.no_grad()
    def after_step(self, net: torch.nn.Module) -> None:
        """Compute single-step ||delta w||_2 / ||w||_2 against the snapshot from before_step."""
        if self._pre_step_params is None:
            return
        by_group, glob = update_ratio_by_group(self._pre_step_params, list(net.parameters()), self.groups)
        for gname, val in by_group.items():
            self._step_ratios_accum[gname].append(val)
        self._step_global_accum.append(glob)
        self._pre_step_params = None

    def _measure_strata(self, net: torch.nn.Module) -> tuple[list[dict], dict[str, float], dict[str, float]]:
        device = next(net.parameters()).device
        params = list(net.parameters())
        x_dev = self._probe_x_cpu.to(device)
        w_dev = self._probe_w_cpu.to(device)
        sched_dev = self.sched.to(device)
        strata_rows: list[dict] = []
        act_accum: dict[str, list[float]] = {}
        final_ln_by_t: dict[str, float] = {}
        for t_val, mask_cpu in zip(self.strata, self._masks_cpu):
            m_dev = mask_cpu.to(device)
            t_vec = torch.full((len(x_dev),), t_val, device=device, dtype=torch.float32)
            xin = x_dev.masked_fill(m_dev, 0)
            acts = _probe_activations_once(net, xin, t_vec, w_dev)
            for k, v in acts.items():
                act_accum.setdefault(k, []).append(v)
            final_ln_by_t[f"t_{t_val:.4f}"] = acts.get("final_ln", 0.0)
            terms = self._elbo_terms(net, self.tables, x_dev, m_dev, t_vec, w_dev, sched_dev, table_loss=self.table_loss, amp=False)
            grad_norm, grad_rms = _grad_norms_for_loss(terms.mean(), params)
            strata_rows.append(dict(
                t=t_val,
                loss_mean=float(terms.mean().detach()),
                loss_std=float(terms.std(unbiased=False).detach()),
                loss_max=float(terms.max().detach()),
                grad_norm=grad_norm,
                grad_rms=grad_rms,
                masked_frac=float(m_dev.float().mean()),
            ))
        act_mean = {k: float(np.mean(vs)) for k, vs in act_accum.items()}
        return strata_rows, act_mean, final_ln_by_t

    def end_epoch(self, net: torch.nn.Module) -> dict:
        """Measure activation RMS, weight RMS, update ratios, and per-t gradient imbalance at epoch end."""
        t0 = time.perf_counter()
        weight_rms, global_weight_rms = weight_rms_by_group(net, self.groups)
        if self._epoch_start_params is not None:
            epoch_upd, epoch_upd_global = update_ratio_by_group(self._epoch_start_params, list(net.parameters()), self.groups)
        else:
            epoch_upd, epoch_upd_global = {g: 0.0 for g in self.groups}, 0.0
        step_upd = {
            g: (float(np.mean(vs)) if vs else 0.0)
            for g, vs in self._step_ratios_accum.items()
        }
        step_upd_global = float(np.mean(self._step_global_accum)) if self._step_global_accum else 0.0
        was_training = net.training
        device_type = next(net.parameters()).device.type
        fork_devices = [] if device_type == "cpu" else [0]
        try:
            net.eval()
            with torch.random.fork_rng(devices=fork_devices, device_type=device_type):
                strata_rows, act_rms, final_ln_by_t = self._measure_strata(net)
        finally:
            net.train(was_training)
        grad_norms = [r["grad_norm"] for r in strata_rows]
        loss_stds = [r["loss_std"] for r in strata_rows]
        block_acts = [v for k, v in act_rms.items() if k.startswith("block_")]
        block_weights = [v for k, v in weight_rms.items() if k.startswith("block_")]
        summary = dict(
            global_weight_rms=global_weight_rms,
            max_block_weight_rms=max(block_weights) if block_weights else 0.0,
            max_block_act_rms=max(block_acts) if block_acts else 0.0,
            final_ln_act_rms=act_rms.get("final_ln", 0.0),
            head_logits_rms=act_rms.get("head_logits", 0.0),
            stat_logits_rms=act_rms.get("stat_logits", 0.0),
            step_update_ratio_global=step_upd_global,
            epoch_update_ratio_global=epoch_upd_global,
            grad_norm_ratio_max_min=_ratio_max_min(grad_norms),
            grad_norm_low_to_high_t=float(grad_norms[0] / max(grad_norms[-1], 1e-12)),
            loss_std_ratio_max_min=_ratio_max_min(loss_stds),
            seconds=round(time.perf_counter() - t0, 3),
        )
        return dict(
            summary=summary,
            weight_rms=weight_rms,
            act_rms=act_rms,
            final_ln_act_rms_by_t=final_ln_by_t,
            step_update_ratio=step_upd,
            epoch_update_ratio=epoch_upd,
            per_t=strata_rows,
        )
