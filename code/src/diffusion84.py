"""The 84-field discrete diffusion model (issue #57): the deployed recipe of `lossdown.py` with six Stat Points
per Pokémon added as generated fields, built beside the 48-field code, which stays untouched.

    m = Model84.train_new(V, corpus, rows84, labels, epochs=2)
    rows = m.sample(64, ask=0.5, guidance=2.0)          # [64, 84] tokens, legal by construction
    paste, slots = m.to_paste(rows[0])                  # Stat Points written from the row, never copied
    m = Model84.train_new(..., epochs=80, val=(rows, labels), patience=3)   # early stopping, best epoch kept
    both = Model84.mixture([a, b]); both.save(path); Model84.load(path)     # log-mean of the members, like team_writer

What is the same as `lossdown.py`: field embeddings and heads per field type, one position per column, the
ask and time conditioning, slot order shuffled every batch, masking with probability t ** exponent, the ELBO
weighting, ask dropout 0.15, AdamW with warm-up and cosine decay, and the structured-output tables. What is new:
36 Stat Point columns (token = value + 1), exponent 1 like Stat Alignment, decoded after Stat Alignment, and a
budget mask that keeps each Pokémon's Stat Points at most 32 each and 66 in total.
"""
import contextlib
import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import alignment as AL
import asked_vs_got as X
import diffusion as D
from early_stopping import EarlyStopper
import lossdown as L
from lookahead import lookahead as lookahead_rule
import lr_schedule84 as LS
import stat_points as SP
from label_noise import noisy_labels
from epoch_legality import EpochLegality, lineup_keys, team_keys
import team84 as T
from encode import NF, NSLOT
from hps_generate import slot_to_text

DEV = L.DEV
COLS = T.COLS                                          # 84
STAT0 = T.COLS48                                       # first Stat Point column
ORDER = list(D.ORDER) + list(range(STAT0, COLS))       # species first, ..., Stat Alignment, then Stat Points
PER_FIELD_SCHED = "16,4,4,1.5,1"                       # per-field exponents: species, ability, item, move, Stat Alignment; every model trained before 2026-11-14
LINEAR_SCHED = "1,1,1,1,1"                             # every field hidden with chance t (MD4 Appendix J.1; LLaDA Eq. 3)
SCHED = LINEAR_SCHED                                   # default for new trainings (owner, 2026-11-14; issues #297 and #335)
STAT_EXPONENT = 1.0                                    # Stat Points masked like Stat Alignment
FIRST_MOVE = 3                                         # field offset of a Pokémon's first move
NAN = float("nan")
CARRY_P = 0.9                                          # share of training steps that run the two-pass carried-state loss "p = 0.9 by default" for Loopholing Discrete Diffusion Models (Loopholing All the Way, Deschenaux et al. 2026, §2.2)


POSITION_OPTIONS = ("per_field", "slot_learned", "slot_fixed", "no_slot")   # issue #81: how a column's position vector is built
_COL = torch.arange(COLS)
_STAT = (_COL - STAT0).clamp(min=0)
COLUMN_TYPE = torch.where(_COL < STAT0, _COL % NF, NF + _STAT % SP.NSTAT)     # 14 field types: 8 fields, then 6 Stat Points
COLUMN_SLOT = torch.where(_COL < STAT0, _COL // NF, _STAT // SP.NSTAT)        # team position 1 to 6, counted from 0
NTYPE = NF + SP.NSTAT


def trained_sched(info):
    """The masking schedule a checkpoint trained with. One that never wrote it down predates the linear default: per-field."""
    return info.get("sched", PER_FIELD_SCHED)


def sched84(sched=SCHED):
    return torch.cat([L.sched_tensor(sched), torch.full((SP.COLS,), STAT_EXPONENT)])


def corrected_t(exponents, filled):
    """The t whose expected hidden share in training, mean(t ** exponent), equals the share of fields still hidden once
    `filled` of the 84 are filled (the expected-share rule of issue #293; our rule, modelled on MD4 Algorithm 2,
    which samples with the training masking schedule). Under the linear masking schedule it is 1 - filled/84."""
    still_hidden = 1 - filled / len(exponents)
    if still_hidden >= 1: return 1.0
    low, high = 0.0, 1.0
    for _ in range(100):
        middle = (low + high) / 2
        if float((middle ** exponents).mean()) < still_hidden: low = middle
        else: high = middle
    return (low + high) / 2


def corrected_t_per_pass(sched=SCHED):
    """corrected_t for each pass of a fixed order, under a masking schedule given as the sched string training used."""
    exponents = sched84(sched).double().numpy()
    return [corrected_t(exponents, filled) for filled in range(COLS)]


class Net84(nn.Module):
    """Transformer denoiser over the 84-field grid."""

    def __init__(self, V, d=256, nhead=8, nlayer=6, dropout=0.1, nfreq=8, mrow=0, pos="per_field",
                 loop_start=1, loop_layers=0, loop_max=1, carry=False):
        """Two looping options, both off by default (docs/looped-84-fields.md):
        loop_layers=n, loop_start=a, loop_max=S: layers a..a+n-1 form a block run S times per pass with shared weights
            (LoopMDM, Lee et al. 2026, Eq. 4); training draws the count uniformly from 1..S each step (Eq. 5), and a pass
            runs S times unless told otherwise. The parameters are those of the plain network.
        carry=True: the hidden state a pass returns can be handed to the next pass, which adds its layer norm to the
            field embeddings (Loopholing, Jo et al. 2026, Eq. 5 and Algorithm 1). Adds one LayerNorm."""
        super().__init__()
        if pos not in POSITION_OPTIONS: raise ValueError(f"pos={pos!r}; choose one of {POSITION_OPTIONS}")
        if loop_layers and not (0 <= loop_start and loop_start + loop_layers <= nlayer and loop_max >= 1):
            raise ValueError(f"loop block {loop_start}..{loop_start + loop_layers - 1} x {loop_max} does not fit {nlayer} layers")
        self.mrow, self.pos_option = mrow, pos
        self.loop_start, self.loop_layers, self.loop_max, self.carry = loop_start, loop_layers, loop_max, carry
        if mrow:                # the team's matchup row: win rate vs each top-50 meta team, NaN = untested
            self.mproj = nn.Sequential(nn.Linear(2 * mrow, d), nn.SiLU(), nn.Linear(d, d))
            self.mnull = nn.Parameter(torch.zeros(d))
        self.emb = nn.ModuleDict({k: nn.Embedding(v, d) for k, v in V.sizes.items()})
        self.head = nn.ModuleDict({k: nn.Linear(d, v) for k, v in V.sizes.items()})
        self.stat_emb = nn.Embedding(SP.NVALUES + 1, d)                  # token 0 = [MASK]
        self.stat_head = nn.Linear(d, SP.NVALUES)                         # one output per value 0..32
        if pos == "per_field":
            self.pos = nn.Parameter(torch.randn(COLS, d) * .02)
        else:
            self.pos_type = nn.Parameter(torch.randn(NTYPE, d) * .02)
            if pos == "slot_learned": self.pos_slot = nn.Parameter(torch.randn(NSLOT, d) * .02)
            if pos == "slot_fixed": self.register_buffer("pos_slot", torch.randn(NSLOT, d) * .02)   # saved, never trained
            self.register_buffer("column_type", COLUMN_TYPE.clone(), persistent=False)
            self.register_buffer("column_slot", COLUMN_SLOT.clone(), persistent=False)
        self.tproj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.register_buffer("freqs", (2.0 ** torch.arange(nfreq)) * math.pi)
        self.wproj = nn.Sequential(nn.Linear(2 * nfreq + 1, d), nn.SiLU(), nn.Linear(d, d))
        self.wnull = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.tr = nn.TransformerEncoder(layer, nlayer, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        if carry: self.carry_ln = nn.LayerNorm(d)

    def wvec(self, w):
        null = torch.isnan(w); z = torch.nan_to_num(w, 0.0).view(-1, 1)
        v = self.wproj(torch.cat([z, torch.sin(z * self.freqs), torch.cos(z * self.freqs)], 1))
        return torch.where(null.view(-1, 1), self.wnull.expand_as(v), v)

    def mvec(self, r):
        has = ~torch.isnan(r)
        v = self.mproj(torch.cat([torch.nan_to_num(r, 0.0), has.float()], 1))
        return torch.where(has.any(1, keepdim=True), v, self.mnull.expand_as(v))

    def position_vectors(self):
        """[84, d]: the vector added to each column, built as the position option says."""
        if self.pos_option == "per_field": return self.pos
        v = self.pos_type[self.column_type]
        return v if self.pos_option == "no_slot" else v + self.pos_slot[self.column_slot]

    def forward(self, x, t, w, loops=None, state=None):
        """w: [B] win rates, or [B, 1 + mrow] = [win rate, matchup row] (NaN = no condition).
        loops: how many times the loop block runs (default loop_max); state: [B, 84, d] carried hidden state (default zeros)."""
        pos = self.position_vectors()
        B, d = x.shape[0], pos.shape[1]
        r = None
        if w.dim() == 2:
            r, w = w[:, 1:], w[:, 0]
        if self.mrow and r is None: r = torch.full((B, self.mrow), NAN, device=x.device)
        h = torch.empty(B, COLS, d, device=x.device)
        for k, cols in L.COLS_BY_KEY.items():
            h[:, cols] = self.emb[k](x[:, cols])
        h[:, STAT0:] = self.stat_emb(x[:, STAT0:])
        h = h + pos.unsqueeze(0) + self.wvec(w).unsqueeze(1) + self.tproj(t.view(-1, 1).float()).unsqueeze(1)
        if self.mrow: h = h + self.mvec(r).unsqueeze(1)
        if self.carry: h = h + self.carry_ln(torch.zeros_like(h) if state is None else state)
        return self.ln(self.backbone(h, loops))

    def backbone(self, h, loops=None):
        """The transformer layers: all at once, or with the loop block run `loops` times (default loop_max)."""
        if not self.loop_layers: return self.tr(h)
        a, b = self.loop_start, self.loop_start + self.loop_layers
        layers = list(self.tr.layers)
        for layer in layers[:a]: h = layer(h)
        for _ in range(self.loop_max if loops is None else loops):
            for layer in layers[a:b]: h = layer(h)
        for layer in layers[b:]: h = layer(h)
        return h

    def logits(self, h):
        out = {k: self.head[k](h[:, cols]) for k, cols in L.COLS_BY_KEY.items()}
        out["stat"] = self.stat_head(h[:, STAT0:])
        return out


def pass_macs(V, d=256, nlayer=6, loop_layers=0, loop_max=1, loops=None, **_):
    """Multiply-adds of one forward pass for one team: each layer's projections and feed-forward (12 d^2 per field) and
    attention (2 x 84 x d per field), run once, or loops times for the loop block, plus the output heads."""
    layer = COLS * (12 * d * d + 2 * COLS * d)
    heads = d * (sum(V.sizes[L.KEY_OF_COL[c]] for c in range(STAT0)) + SP.NVALUES * (COLS - STAT0))
    runs = nlayer + ((loop_max if loops is None else loops) - 1) * loop_layers
    return runs * layer + heads


def training_macs(V, carry=False, loop_layers=0, loop_max=1, **net_kw):
    """Mean multiply-adds of one training step for one team, with the backward pass counted as twice the forward
    (the 6ND rule LoopMDM Eq. 6 follows). A loop block averages over the uniform count 1..loop_max (Eq. 6); a
    carried-state network adds a forward pass without gradient on CARRY_P of its steps (Loopholing All the Way, Appendix B.1,
    matches compute this way)."""
    mean = sum(pass_macs(V, loop_layers=loop_layers, loop_max=loop_max, loops=s, **net_kw) for s in range(1, loop_max + 1)) / loop_max
    return 3 * mean + (CARRY_P * mean if carry else 0.0)


def allowed(tables, x):
    """{field type: bool mask over values} for the visible fields; "stat" is indexed by value, not token."""
    al = tables.allowed(x[:, :STAT0])
    al["stat"] = SP.allowed_stat_points(x[:, STAT0:])
    return al


def __getattr__(name):
    if name == "Refusals":
        import sampler84 as S
        return S.Refusals
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def shuffle_slots(x, ps=None):
    """The same Pokémon order (random unless ps [B, 6] is given) applied to the 48-field block and the Stat Points."""
    B = x.shape[0]
    if ps is None: ps = torch.rand(B, NSLOT, device=x.device).argsort(1)
    a = torch.gather(x[:, :STAT0].view(B, NSLOT, NF), 1, ps.unsqueeze(-1).expand(-1, -1, NF)).reshape(B, STAT0)
    s = torch.gather(x[:, STAT0:].view(B, NSLOT, SP.NSTAT), 1, ps.unsqueeze(-1).expand(-1, -1, SP.NSTAT))
    return torch.cat([a, s.reshape(B, SP.COLS)], 1)


def per_column_ce(lg, x):
    """Cross-entropy [B, 84] of the true tokens under the logits."""
    ce = torch.zeros(x.shape, device=x.device)
    for k, cols in L.COLS_BY_KEY.items():
        ce[:, cols] = F.cross_entropy(lg[k].float().transpose(1, 2), x[:, cols], reduction="none")
    ce[:, STAT0:] = F.cross_entropy(lg["stat"].float().transpose(1, 2), x[:, STAT0:] - 1, reduction="none")
    return ce


def _resolve_amp(amp, device):
    """Enable bfloat16 autocast on MPS/CUDA by default unless disabled via amp=False or VGC_AMP=0."""
    if torch.device(device).type not in ("mps", "cuda"):
        return False
    if amp is not None:
        return bool(amp)
    return os.environ.get("VGC_AMP", "1").strip().lower() not in ("0", "false", "no", "off")


def _amp_context(use_amp, device):
    dev_type = torch.device(device).type
    if use_amp and dev_type in ("mps", "cuda"):
        return torch.amp.autocast(dev_type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _make_adamw(params, *, lr, wd, device):
    """Build AdamW with fused Metal/CUDA kernels when supported (same update, ~4x faster on MPS)."""
    if torch.device(device).type in ("mps", "cuda"):
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.98), fused=True), True
        except (RuntimeError, TypeError, ValueError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.98)), False


_FIELD_SLICES = (("species", slice(0, 1)), ("ability", slice(1, 2)), ("item", slice(2, 3)),
                 ("move", slice(3, 7)), ("nature", slice(7, 8)))


def _fast_mps_bf16_elbo(net, x, m, t, w, sched):
    """MPS-optimized bfloat16 table-free ELBO for plain Net84: avoids PyTorch MPS's slow bf16 SDPA and
    fancy-indexed scatter writes while keeping exact Net84 weights and float32 cross-entropy."""
    B = x.shape[0]
    xin = x.masked_fill(m, 0)
    x48 = xin[:, :STAT0].view(B, NSLOT, NF)
    h48 = torch.cat([net.emb[k](x48[:, :, sl]) for k, sl in _FIELD_SLICES], dim=2).reshape(B, STAT0, -1)
    h = torch.cat([h48, net.stat_emb(xin[:, STAT0:])], dim=1)
    h = (h + net.position_vectors().unsqueeze(0) + net.wvec(w).unsqueeze(1)
         + net.tproj(t.view(-1, 1).float()).unsqueeze(1)).bfloat16()
    D = h.shape[-1]
    nhead = net.tr.layers[0].self_attn.num_heads
    dh = D // nhead
    scale = dh ** -0.5
    p_drop = net.tr.layers[0].dropout.p if net.training else 0.0
    for ly in net.tr.layers:
        y = F.layer_norm(h, (D,), ly.norm1.weight.bfloat16(), ly.norm1.bias.bfloat16(), ly.norm1.eps)
        qkv = F.linear(y, ly.self_attn.in_proj_weight.bfloat16(), ly.self_attn.in_proj_bias.bfloat16())
        q, k, v = qkv.view(B, COLS, 3, nhead, dh).permute(2, 0, 3, 1, 4).unbind(0)
        att = F.dropout(((q @ k.transpose(-2, -1)) * scale).softmax(-1), p=p_drop, training=net.training)
        a = (att @ v).transpose(1, 2).reshape(B, COLS, D)
        h = h + F.dropout(F.linear(a, ly.self_attn.out_proj.weight.bfloat16(), ly.self_attn.out_proj.bias.bfloat16()),
                          p=p_drop, training=net.training)
        y = F.layer_norm(h, (D,), ly.norm2.weight.bfloat16(), ly.norm2.bias.bfloat16(), ly.norm2.eps)
        y = F.linear(F.dropout(F.gelu(F.linear(y, ly.linear1.weight.bfloat16(), ly.linear1.bias.bfloat16())),
                               p=p_drop, training=net.training),
                     ly.linear2.weight.bfloat16(), ly.linear2.bias.bfloat16())
        h = h + F.dropout(y, p=p_drop, training=net.training)
    h = F.layer_norm(h, (D,), net.ln.weight.bfloat16(), net.ln.bias.bfloat16(), net.ln.eps)
    h48, xt48, m48, sc48 = h[:, :STAT0].view(B, NSLOT, NF, D), x[:, :STAT0].view(B, NSLOT, NF), m[:, :STAT0].view(B, NSLOT, NF), sched[:STAT0].view(1, NSLOT, NF)
    tot = torch.zeros(B, device=x.device, dtype=torch.float32)
    for k, sl in _FIELD_SLICES:
        lg_k = F.linear(h48[:, :, sl], net.head[k].weight.bfloat16(), net.head[k].bias.bfloat16()).float()
        ce_k = F.cross_entropy(lg_k.reshape(-1, lg_k.shape[-1]), xt48[:, :, sl].reshape(-1), reduction="none").view(B, NSLOT, -1)
        tot = tot + (ce_k * m48[:, :, sl] * sc48[:, :, sl]).sum((1, 2))
    lg_s = F.linear(h[:, STAT0:], net.stat_head.weight.bfloat16(), net.stat_head.bias.bfloat16()).float()
    ce_s = F.cross_entropy(lg_s.reshape(-1, lg_s.shape[-1]), (x[:, STAT0:] - 1).reshape(-1), reduction="none").view(B, -1)
    tot = tot + (ce_s * m[:, STAT0:] * sched[STAT0:].view(1, -1)).sum(1)
    return (tot / t) / COLS


def elbo_terms(net, tables, x, m, t, w, sched, loops=None, self_condition=None, table_loss=True, *, amp=False):
    """Per-team ELBO [B] of the true tokens x with the fields in m masked, legality-masked as in sampling.
    table_loss=False (issue #361): the logits go to the cross-entropy unmasked, so the network is taught to avoid the
    values the legal Pokémon construction tables and the Stat Point budget forbid instead of never seeing them.
    loops: loop-block count (default the network's loop_max). self_condition (carried-state networks; default True):
    a first pass with a zero state, without gradient, hands its hidden state to the scored second pass (Loopholing §3.2,
    Algorithm 3); False scores one pass with a zero state.
    amp=True: runs the transformer forward pass in bfloat16 on MPS/CUDA while keeping the legality mask and cross-entropy in float32."""
    if (amp and x.device.type == "mps" and not table_loss and loops is None and self_condition is None
            and not getattr(net, "loop_layers", 0) and not getattr(net, "carry", False) and not getattr(net, "mrow", 0)
            and w.dim() == 1):
        return _fast_mps_bf16_elbo(net, x, m, t, w, sched)
    xin = x.masked_fill(m, 0)
    state = None
    with _amp_context(amp, x.device):
        if getattr(net, "carry", False) and (self_condition is None or self_condition):
            with torch.no_grad(): state = net(xin, t, w, loops=loops).detach()
        kw = {} if loops is None and state is None else dict(loops=loops, state=state)
        lg = net.logits(net(xin, t, w, **kw))
    if table_loss:
        al = allowed(tables, xin); lg = {k: v.float().masked_fill(~al[k], -1e4) for k, v in lg.items()}
    ce = per_column_ce(lg, x) * m
    return (ce * sched.view(1, -1) / t.view(-1, 1)).sum(1) / COLS


def batch_loss(net, tables, x, w, sched, p_uncond=0.15, row_w=None, table_loss=True, *, amp=False):
    B = x.shape[0]
    x = shuffle_slots(x)
    t = ((torch.rand(1, device=x.device) + torch.arange(B, device=x.device) / B) % 1.0)[torch.randperm(B, device=x.device)]
    t = t.clamp(min=1e-3)
    m = torch.rand(B, COLS, device=x.device) < t.view(-1, 1) ** sched.view(1, -1)
    ww = w.clone(); ww[torch.rand(B, device=x.device) < p_uncond] = NAN
    if ww.dim() == 2:                                          # matchup row: dropped whole, or column by column (lossdown)
        ww[torch.rand(B, device=x.device) < 0.3, 1:] = NAN
        ww[:, 1:][torch.rand(B, ww.shape[1] - 1, device=x.device) < 0.2] = NAN
    kw = {}                                                     # drawn only for looping networks, so the plain recipe's random stream is unchanged
    if getattr(net, "loop_layers", 0): kw["loops"] = int(torch.randint(1, net.loop_max + 1, (1,)))          # LoopMDM Eq. 5
    if getattr(net, "carry", False): kw["self_condition"] = bool(torch.rand(1) < CARRY_P)                 # Loopholing §3.2, probability p
    terms = elbo_terms(net, tables, x, m, t, ww, sched, table_loss=table_loss, amp=amp, **kw)
    return (terms * row_w).mean() if row_w is not None else terms.mean()


@torch.no_grad()
def val_loss(net, tables, x, w, sched, reps=4, seed=12345, batch=512, table_loss=True):
    """Mean ELBO on fixed teams with common random numbers: the same slot orders, times and masks on every call,
    so the curve moves only when the model does. t is stratified per team across reps. table_loss: as in elbo_terms."""
    g = torch.Generator().manual_seed(seed)
    xs, ws, sc = torch.as_tensor(np.asarray(x, np.int64)), torch.as_tensor(np.asarray(w, np.float32)), sched.cpu()
    N, tot = len(xs), 0.0
    for r in range(reps):
        ps = torch.rand(N, NSLOT, generator=g).argsort(1)
        tt = ((r + torch.rand(N, generator=g)) / reps).clamp(min=1e-3)
        u = torch.rand(N, COLS, generator=g)
        for i in range(0, N, batch):
            sl = slice(i, i + batch)
            m = (u[sl] < tt[sl].view(-1, 1) ** sc.view(1, -1)).to(DEV)
            xb = shuffle_slots(xs[sl], ps[sl]).to(DEV)
            tot += float(elbo_terms(net, tables, xb, m, tt[sl].to(DEV), ws[sl].to(DEV), sched, table_loss=table_loss).sum())
    return tot / (N * reps)


def _print_entry(entry):
    """One epoch's numbers on one line; the rejection reasons and full diagnostics stay in the log entry."""
    parts = [f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
             for k, v in entry.items() if k not in ("rejection_reasons", "diagnostics")]
    if isinstance(entry.get("diagnostics"), dict) and isinstance(entry["diagnostics"].get("summary"), dict):
        s = entry["diagnostics"]["summary"]
        parts.append(f"w_rms {s['global_weight_rms']:.4f}")
        parts.append(f"act_rms {s['max_block_act_rms']:.3f}")
        parts.append(f"grad_imb {s['grad_norm_ratio_max_min']:.2f}x")
    print("  " + " · ".join(parts), flush=True)


def _init_phema(net, phema_stds, phema_dir, phema_every):
    if not phema_stds:
        return None
    from phema import PowerFunctionEMA
    return PowerFunctionEMA(net, stds=tuple(phema_stds), snapshot_dir=phema_dir, snapshot_every_epochs=phema_every)


def _init_diagnostics(diagnostics, net, tables, x, w, val, sw, table_loss):
    if not diagnostics:
        return None
    from training_dynamics import Net84DynamicsLogger
    if isinstance(diagnostics, Net84DynamicsLogger):
        return diagnostics
    diag_kw = dict(diagnostics) if isinstance(diagnostics, dict) else {}
    probe_x, probe_w = (val[0], val[1]) if val is not None else (x.detach().cpu().numpy(), w.detach().cpu().numpy())
    return Net84DynamicsLogger(net, tables, probe_x, probe_w, sw, table_loss=table_loss, **diag_kw)


def _record_epoch_diagnostics(diag_logger, net, avg, tables, val, sw, table_loss, entry):
    diag_out = diag_logger.end_epoch(net)
    if avg is not None and val is not None:
        was_training = net.training
        try:
            net.eval()
            raw_v = val_loss(net, tables, val[0], val[1], sw, table_loss=table_loss)
        finally:
            net.train(was_training)
        diag_out["summary"]["raw_val_loss"] = raw_v
        entry["raw_val_loss"] = raw_v
    entry["diagnostics"] = diag_out


def _training_tensors(tables, rows, labels, row_weights=None):
    """Rows the tables accept, their labels (NaN = unlabelled) and optional weights averaging 1, on the device.
    Rows whose true value the tables exclude are dropped; keep marks the rows kept."""
    X84 = np.asarray(rows, dtype=np.int64)
    keep = ~tables.check(X84[:, :STAT0])
    W = np.full(len(keep), NAN, np.float32) if labels is None else np.asarray(labels, np.float32)
    x, w = torch.as_tensor(X84[keep], device=DEV), torch.as_tensor(W[keep], device=DEV)
    rw = None
    if row_weights is not None:
        kept_w = np.asarray(row_weights, np.float32)[keep]; rw = torch.as_tensor(kept_w / kept_w.mean(), device=DEV)
    return x, w, rw, keep


class Model84:
    """One or more trained 84-field networks (a mixture samples from the log-mean of its members, like team_writer)
    plus what sampling and pastes need. Build one with Model84.train_new(), Model84.mixture() or Model84.load()."""

    def __init__(self, V, corpus, nets, info=None):
        self.V, self.nets, self.info = V, [(net.eval(), kw) for net, kw in nets], info or {}
        self.tables = L.Tables(V, corpus)
        _, _, _, look, _ = X.setup()
        look.update(V.regulation["names"])
        self.look = look
        _, _, _, self.modes, self.natures = AL.build_tables(corpus)

    @property
    def net(self):
        """The single network of a one-member model."""
        assert len(self.nets) == 1, "a mixture has several networks"
        return self.nets[0][0]

    @classmethod
    def train_new(cls, V, corpus, rows, labels=None, epochs=2, seed=0, batch=256, lr=4e-4, wd=0.01,
                  warmup=500, ema=0.999, sched=SCHED, log=None, val=None, patience=None, early_stopping_threshold=0.001, on_best=None, label_noise=0.0, stop_after=None, on_epoch=None, row_weights=None, labels_each_epoch=None, legality_teams=0,
                  table_loss=True, legality_tables=True, legality_copies=False, tracker=None, amp=None, lr_schedule="cosine", min_lr=0.0,
                  resume_from=None, resume_epoch=0, resume_warmup=200, resume_log=None,
                  phema_stds=None, phema_dir=None, phema_every=4, diagnostics=False, **net_kw):
        """Train from scratch on 84-field rows. labels: [N] win rates or [N, 1 + mrow] with matchup rows (NaN =
        unlabelled); pass mrow=<columns> in net_kw for the latter. lr 4e-4 is the deployed members' rate.
        val=(rows, labels): validation loss after every epoch (common random numbers). patience=P: stop after P
        epochs with no new lowest validation loss and keep the best epoch's weights; epochs is then the cap, and
        the learning-rate schedule is sized to it. on_best(model, epoch) runs at every new lowest.
        early_stopping_threshold=T: as in Hugging Face's EarlyStoppingCallback, only an epoch whose validation loss
        beats the lowest so far by more than T resets the patience count; a smaller gain still becomes the kept best epoch.
        label_noise=W: each batch's labels get fresh uniform noise in [-W, +W]; validation labels stay exact.
        stop_after=N: end after N epochs while keeping the schedule sized to epochs, so a shorter run matches a stopped one.
        on_epoch(model, epoch): runs after every epoch, on the weights a checkpoint would save.
        row_weights: one training weight per row of rows; validation loss stays unweighted.
        labels_each_epoch(e): [N] labels for rows, drawn fresh before epoch e (0-based); replaces labels from then on.
        legality_teams=K: after every epoch the weights a checkpoint would save draw K teams at the elite cut and the
        validator checks them (epoch_legality.py); the epoch's entry gains illegal_share and its reasons. 0: no check.
        table_loss=False: training and validation loss leave out the mask of the legal Pokémon construction tables and the
        Stat Point budget (issue #361); the rows the tables reject are still dropped. legality_tables=False: the legality
        check draws without that mask, so its illegal share shows what the network learned. legality_copies=True: the check
        also logs copied_share, the drawn teams identical to a training team (epoch_legality.team_key).
        tracker: optional WandbTracker mirroring hyperparameters, per-epoch curves and summary to Weights & Biases.
        lr_schedule, min_lr: the learning-rate schedule and its floor (lr_schedule84.py); "cosine" decays to 0 as every run
        before issue #431 did, "gidd_cosine" is GIDD's warm-up then cosine to min_lr.
        resume_from, resume_epoch, resume_warmup, resume_log: resume an interrupted run from a saved weights checkpoint at
        `resume_epoch`, continuing the exact `epochs`-long LR schedule from step `resume_epoch * steps_per_epoch` with a
        short `resume_warmup`-step linear ramp for fresh AdamW moments and preserving prior epoch entries in `resume_log`."""
        torch.manual_seed(seed + int(resume_epoch))
        tables = L.Tables(V, corpus)
        x, w, rw, keep = _training_tensors(tables, rows, labels, row_weights)
        net = Net84(V, **net_kw).to(DEV)
        if resume_from is not None:
            from checkpoints import load_checkpoint
            ck = load_checkpoint(resume_from, map_location="cpu") if not isinstance(resume_from, cls) else None
            sd = resume_from.net.state_dict() if isinstance(resume_from, cls) else ck["members"][0]["sd"]
            net.load_state_dict(sd)
            net.to(DEV)
        use_amp = _resolve_amp(amp, DEV)
        info = dict(n_train=len(x), dropped_by_tables=int((~keep).sum()), cap=epochs, patience=patience,
                    early_stopping_threshold=early_stopping_threshold, lr=lr, batch=batch, seed=seed, sched=sched, net_kw=net_kw,
                    amp_dtype="bfloat16" if use_amp else "float32")
        info.update(label_noise=label_noise, stop_after=stop_after, labels_each_epoch=labels_each_epoch is not None, legality_teams=legality_teams)
        if resume_from is not None:
            info.update(resumed_from_epoch=int(resume_epoch), resume_warmup=int(resume_warmup))
        if not table_loss: info.update(table_loss=False)          # written only when off, so stored run infos keep their keys
        if lr_schedule != "cosine" or min_lr: info.update(lr_schedule=lr_schedule, min_lr=min_lr, warmup=warmup)   # likewise, only when not the old default
        if legality_teams and not legality_tables: info.update(legality_tables=False)
        x_np = x.cpu().numpy() if legality_teams else None
        known = team_keys(x_np) if legality_teams and legality_copies else None
        known_lineups = lineup_keys(x_np) if legality_teams else None
        relabel = None if labels_each_epoch is None else \
            (lambda e: torch.as_tensor(np.asarray(labels_each_epoch(e), np.float32)[keep], device=DEV))
        return cls._fit(V, corpus, tables, net, x, w, rw, info, epochs=epochs, seed=seed, batch=batch, lr=lr, wd=wd, warmup=warmup,
                        ema=ema, sched=sched, log=log, val=val, patience=patience, threshold=early_stopping_threshold, on_best=on_best,
                        label_noise=label_noise, stop_after=stop_after, on_epoch=on_epoch, net_kw=net_kw, relabel=relabel,
                        legality=EpochLegality(legality_teams, tables=legality_tables, known=known, known_lineups=known_lineups), table_loss=table_loss, tracker=tracker, use_amp=use_amp,
                        lr_schedule=lr_schedule, min_lr=min_lr, resume_epoch=int(resume_epoch), resume_warmup=int(resume_warmup), resume_log=resume_log,
                        phema_stds=phema_stds, phema_dir=phema_dir, phema_every=phema_every, diagnostics=diagnostics)

    def fine_tuned(self, rows, labels, epochs, val, patience=3, early_stopping_threshold=0.001, lr=1e-4, label_noise=0.0, seed=0, batch=256, wd=0.01,
                   warmup=500, ema=0.999, sched=SCHED, watch=None, log=None, legality_teams=0, tracker=None, amp=None, known_lineups=None):
        """A new model: this one-member model's weights trained further on 84-field rows; self is unchanged.
        The recipe is train_new's (AdamW, warm-up and cosine decay sized to the cap of `epochs`, EMA, ask dropout,
        label noise on training labels only). Validation loss on val=(rows, labels) is measured before the first epoch
        too, so epoch 0 is the starting weights: if no epoch beats them, early stopping returns them unchanged.
        early_stopping_threshold: the smallest validation-loss gain that resets the patience count, as in train_new.
        watch={name: (rows, labels)}: more validation sets, logged every epoch and never used to stop.
        legality_teams=K: first-try legality, diversity and novel line-ups every epoch, epoch 0 included, as in train_new.
        known_lineups: optional reference set of canonical six-species line-up keys (e.g. base training line-ups);
        unioned with the fine-tune rows' line-ups when provided. When omitted, novelty is measured against the fine-tune rows alone.
        tracker: optional WandbTracker mirroring hyperparameters, per-epoch curves and summary to Weights & Biases."""
        net_kw = self.nets[0][1]
        start = copy.deepcopy(self.net).to(DEV)
        torch.manual_seed(seed)
        x, w, rw, keep = _training_tensors(self.tables, rows, labels)
        use_amp = _resolve_amp(amp, DEV)
        info = dict(base=self.info, fine_tune=True, n_train=len(x), dropped_by_tables=int((~keep).sum()), cap=epochs,
                    patience=patience, early_stopping_threshold=early_stopping_threshold, lr=lr, batch=batch, seed=seed, sched=sched, net_kw=net_kw, label_noise=label_noise, stop_after=None,
                    legality_teams=legality_teams, amp_dtype="bfloat16" if use_amp else "float32")
        ref_lineups = None
        if legality_teams:
            ft_lineups = lineup_keys(x.cpu().numpy())
            ref_lineups = ft_lineups if known_lineups is None else (set(known_lineups) | ft_lineups)
        return type(self)._fit(self.V, None, self.tables, start, x, w, rw, info, epochs=epochs, seed=seed, batch=batch, lr=lr, wd=wd,
                               warmup=warmup, ema=ema, sched=sched, log=log, val=val, patience=patience, threshold=early_stopping_threshold,
                               on_best=None, label_noise=label_noise, stop_after=None, on_epoch=None, net_kw=net_kw, watch=watch, epoch0=True,
                               like=self, legality=EpochLegality(legality_teams, known_lineups=ref_lineups), tracker=tracker, use_amp=use_amp)

    @classmethod
    def _fit(cls, V, corpus, tables, net, x, w, rw, info, *, epochs, seed, batch, lr, wd, warmup, ema, sched, log, val,  # noqa: C901
             patience, threshold, on_best, label_noise, stop_after, on_epoch, net_kw, watch=None, epoch0=False, like=None, relabel=None,
             legality=None, table_loss=True, tracker=None, use_amp=False, lr_schedule="cosine", min_lr=0.0,
             resume_epoch=0, resume_warmup=0, resume_log=None, phema_stds=None, phema_dir=None, phema_every=4, diagnostics=False):
        """The training loop train_new and fine_tuned share. epoch0=True logs validation loss before any step and
        lets those starting weights be the best epoch. threshold: the validation-loss gain that resets patience. like: a model whose tables and vocabulary the result reuses.
        relabel(e): the kept rows' labels for epoch e (0-based), replacing w before that epoch's steps.
        legality: an EpochLegality whose fields join every measured entry; its draw leaves training's random numbers untouched.
        table_loss: as in elbo_terms, for training and validation loss alike.
        tracker: optional WandbTracker; started if not already active and finished only if _fit started it.
        phema_stds, phema_dir, phema_every: optional EDM2 power-function EMA tracker and snapshot writer (strictly non-invasive).
        diagnostics: optional EDM2 training-dynamics observer (activation/weight/update RMS and per-t gradient imbalance)."""
        make = (lambda m, extra: like._with([(m, net_kw)], dict(info, **extra))) if like is not None else \
               (lambda m, extra: cls(V, corpus, [(m, net_kw)], dict(info, **extra)))
        avg = copy.deepcopy(net).eval() if ema else None
        net_params = list(net.parameters())
        avg_params = list(avg.parameters()) if avg is not None else None
        sw = sched84(sched).to(DEV)
        phema_tracker = _init_phema(net, phema_stds, phema_dir, phema_every)
        diag_logger = _init_diagnostics(diagnostics, net, tables, x, w, val, sw, table_loss)
        steps_per_epoch = math.ceil(len(x) / batch)
        steps = steps_per_epoch * epochs; warm = min(warmup, max(1, steps // 10))
        opt, fused_adamw = _make_adamw(net_params, lr=lr, wd=wd, device=x.device)
        info["fused_adamw"] = fused_adamw
        lr_at = LS.make_lr_at(lr_schedule, peak_lr=lr, total_steps=steps, warmup_steps=warm, min_lr=min_lr)
        noise_rng = torch.Generator().manual_seed(seed + 1 + resume_epoch)
        log = [] if log is None else log
        stopper = EarlyStopper(patience=patience, threshold=threshold)
        best_sd, step, local_step = None, steps_per_epoch * resume_epoch, 0
        prior_minutes = 0.0
        if resume_epoch > 0:
            if resume_log:
                for entry in resume_log:
                    if entry.get("epoch", 0) <= resume_epoch:
                        log.append(dict(entry))
                        if val is not None and "val_loss" in entry:
                            stopper.observe(entry["epoch"], entry["val_loss"])
                        if "minutes" in entry:
                            prior_minutes = max(prior_minutes, float(entry["minutes"]))
            m0 = (avg if avg is not None else net).eval()
            best_sd = {k: v.detach().clone() for k, v in m0.state_dict().items()}
            if val is not None and stopper.best == math.inf:
                v0 = val_loss(m0, tables, val[0], val[1], sw, table_loss=table_loss)
                stopper.observe(resume_epoch, v0)
        t_start = time.perf_counter()

        checked = []                                      # the one model the legality check samples; its network is m
        own_tracker = tracker is not None and not getattr(tracker, "active", False)
        if tracker is not None:
            tracker.start(config=dict(info, wd=wd, warmup=warmup, ema=ema, device=str(DEV),
                                      n_params=sum(p.numel() for p in net.parameters()),
                                      val_rows=0 if val is None else len(val[0])))

        def measure(m, entry):
            if legality is not None and legality.teams:
                if not checked: checked.append(make(m, {}))
                entry.update(legality(checked[0]))
            if val is not None:
                entry["val_loss"] = val_loss(m, tables, val[0], val[1], sw, table_loss=table_loss)
            for name, (vx, vw) in (watch or {}).items():
                entry[f"{name}_val_loss"] = val_loss(m, tables, vx, vw, sw, table_loss=table_loss)

        try:
            if epoch0 and resume_epoch == 0:
                m = (avg if avg is not None else net).eval(); entry = dict(epoch=0); measure(m, entry)
                if val is not None:
                    stopper.observe(0, entry["val_loss"])
                    best_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
                entry["minutes"] = 0.0; log.append(entry)
                if tracker is not None: tracker.log_epoch(entry, step=0, best_val_loss=stopper.best)
                _print_entry(entry)
            for p in range(resume_epoch, epochs):
                if relabel is not None:
                    w = relabel(p)
                if diag_logger is not None:
                    diag_logger.start_epoch(net)
                net.train()
                run_t = torch.zeros((), device=x.device, dtype=torch.float32)
                gnorm_t = torch.zeros((), device=x.device, dtype=torch.float32)
                nb = 0
                batches = torch.randperm(len(x), device=x.device).split(batch)
                n_batches = len(batches)
                for bi, b in enumerate(batches):
                    loss = batch_loss(net, tables, x[b], noisy_labels(w[b], label_noise, noise_rng), sw, row_w=None if rw is None else rw[b],
                                      table_loss=table_loss, amp=use_amp)
                    ramp = min(1.0, (local_step + 1) / resume_warmup) if (resume_epoch > 0 and resume_warmup > 0) else 1.0
                    cur_lr = lr_at(step) * ramp
                    for g in opt.param_groups: g["lr"] = cur_lr
                    opt.zero_grad(set_to_none=True); loss.backward()
                    gnorm_t = gnorm_t + nn.utils.clip_grad_norm_(net_params, 1.0).detach().float()
                    track_step = diag_logger is not None and bi >= n_batches - diag_logger.step_samples
                    if track_step:
                        diag_logger.before_step(net)
                    opt.step(); step += 1; local_step += 1
                    if track_step:
                        diag_logger.after_step(net)
                    if avg_params is not None:
                        # Exponential moving average of the weights. The warm-up min(decay, (1 + n) / (10 + n)) is the one in
                        # MDLM (Sahoo et al., NeurIPS 2024, arXiv:2406.07524; kuleshov-group/mdlm@22cd7e54 models/ema.py:43-44)
                        # and UDLM (Schiff et al. 2024, arXiv:2412.10193; discrete-diffusion-guidance@edb0f8c2, same lines).
                        # Both use decay 0.9999 (configs/config.yaml). Our 0.999 is ours: no paper or test chose it, and #541 tests it.
                        with torch.no_grad():
                            alpha = 1 - min(ema, (1 + step) / (10 + step))
                            torch._foreach_lerp_(avg_params, net_params, alpha)
                    if phema_tracker is not None:
                        phema_tracker.update(net, step, delta=1)
                    run_t = run_t + loss.detach().float(); nb += 1
                run, gnorm = float(run_t), float(gnorm_t)
                m = avg if avg is not None else net
                m.eval()
                entry = dict(epoch=p + 1, train_loss=run / nb)
                measure(m, entry)
                if diag_logger is not None:
                    _record_epoch_diagnostics(diag_logger, net, avg, tables, val, sw, table_loss, entry)
                if phema_tracker is not None and phema_tracker.should_save(p + 1, epochs):
                    phema_tracker.save_epoch(epoch=p + 1, step=step, net=net, fixed_ema=avg)
                stop_now = False
                if val is not None:
                    is_best, stop_now = stopper.observe(p + 1, entry["val_loss"])
                    if is_best:
                        best_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
                        if on_best is not None: on_best(make(m, dict(best_epoch=stopper.best_index)), stopper.best_index)
                else:
                    stop_now = stopper.should_stop(p + 1)
                entry["minutes"] = round(prior_minutes + (time.perf_counter() - t_start) / 60, 3)
                log.append(entry)
                if on_epoch is not None:
                    on_epoch(make(m, dict(epoch=p + 1, stopped_epoch=p + 1, best_epoch=stopper.best_index,
                                          best_val_loss=None if stopper.best == math.inf else stopper.best, curves=list(log))), p + 1)
                if tracker is not None:
                    tracker.log_epoch(entry, lr=opt.param_groups[0]["lr"], step=step, grad_norm=gnorm / nb, best_val_loss=stopper.best)
                _print_entry(entry)
                if x.device.type == "mps":
                    torch.mps.empty_cache()
                if stop_now: break
                if stop_after and p + 1 >= stop_after: break
            m = avg if avg is not None else net
            if patience and best_sd is not None: m.load_state_dict(best_sd)
            trained = [e for e in log if e["epoch"] > 0]
            info.update(stopped_epoch=trained[-1]["epoch"] if trained else 0, best_epoch=stopper.best_index,
                        best_val_loss=None if stopper.best == math.inf else stopper.best, curves=log)
            if phema_tracker is not None:
                info["phema"] = phema_tracker.metadata()
            if diag_logger is not None:
                info["diagnostics_enabled"] = True
            if tracker is not None: tracker.log_summary(info)
            return make(m, {})
        finally:
            if legality is not None: legality.close()
            if own_tracker: tracker.finish()

    def _with(self, nets, info):
        """A model sharing this one's vocabulary, tables and paste lookups, with other networks."""
        out = copy.copy(self); out.nets = [(net.eval(), kw) for net, kw in nets]; out.info = info
        return out

    @classmethod
    def mixture(cls, models, info=None):
        """One model sampling from the log-mean of the members' column distributions (lossdown.ensemble_fn)."""
        m0 = models[0]
        out = cls.__new__(cls)
        out.V, out.tables, out.look, out.modes, out.natures = m0.V, m0.tables, m0.look, m0.modes, m0.natures
        out.nets = [nk for m in models for nk in m.nets]
        if any(getattr(net, "carry", False) for net, _ in out.nets): raise ValueError("a carried-state network cannot join a mixture")
        out.info = info or dict(members=[m.info for m in models])
        return out

    def save(self, path):
        """Every member's weights and network settings, the regulation snapshot (vocabulary) and the run info."""
        torch.save(dict(members=[dict(sd=net.state_dict(), net_kw=kw) for net, kw in self.nets],
                        regulation=self.V.regulation, info=self.info), path)

    @classmethod
    def load(cls, path, corpus=None):
        from checkpoints import load_checkpoint
        from encode import Vocab
        ck = load_checkpoint(path, map_location="cpu")
        V = Vocab.from_regulation(ck["regulation"])
        corpus = X.setup()[0] if corpus is None else corpus
        nets = []
        for mem in ck["members"]:
            net = Net84(V, **mem["net_kw"]); net.load_state_dict(mem["sd"]); nets.append((net.to(DEV), mem["net_kw"]))
        return cls(V, corpus, nets, ck.get("info"))

    def _logprobs(self, x, t, w, loops=None, state=None, keep=None, tables=True, al=None):
        """Log-probabilities per field type. loops: loop-block count; state: carried hidden state of a one-member model;
        keep: a list that receives the hidden state of each network, for the next pass. tables=False: no legality mask.
        al: the masks to apply in place of allowed(self.tables, x), for a caller that already has them or changes them;
        it cannot be given together with tables=False."""
        if al is not None and not tables: raise ValueError("al gives the masks to apply; tables=False applies none. Pass one of them")
        if tables and al is None: al = allowed(self.tables, x)
        outs = []
        for net, _ in self.nets:
            h = net(x, t, w) if loops is None and state is None else net(x, t, w, loops=loops, state=state)
            if keep is not None: keep.append(h)
            lg = net.logits(h)
            outs.append({k: F.log_softmax((v if al is None else v.masked_fill(~al[k], -1e4)).float(), -1) for k, v in lg.items()})
        if len(outs) == 1: return outs[0]
        return {k: torch.logsumexp(torch.stack([o[k] for o in outs]), 0) - math.log(len(outs)) for k in outs[0]}

    def _column(self, lp, c):
        if c >= STAT0: return lp["stat"][:, c - STAT0]
        k = L.KEY_OF_COL[c]; return lp[k][:, L.COLS_BY_KEY[k].index(c)]

    def _legal(self, x, c, lookahead=False):
        """Boolean [B, outputs] for column c; never empty, never [MASK]. lookahead=True also drops the values that
        would leave a Pokémon whose species is masked with no legal species (lookahead.py); Stat Points are untouched."""
        return self._legal_parts(x, c, lookahead)[0]

    def _legal_parts(self, x, c, lookahead=False, al=None):
        """(legal, plain, kept, fallback) for column c. legal: what _legal gives. plain: the same with the switch off.
        kept: the plain values the lookahead leaves; at a fallback field every value is allowed, so kept is plain and
        nothing counts as refused. fallback [B]: no value was legal, so every value was allowed. With the switch off,
        kept is plain and nothing is refused. al: allowed(self.tables, x) when the caller already has it for this x,
        so a pass that scores every column computes it once; the result is the same."""
        if c >= STAT0:
            o = (SP.allowed_stat_points(x[:, STAT0:]) if al is None else al["stat"])[:, c - STAT0]
            return o, o, o, torch.zeros(len(x), dtype=torch.bool, device=x.device)
        k = L.KEY_OF_COL[c]; al = self.tables.allowed(x[:, :STAT0]) if al is None else al; tab = al[k][:, L.COLS_BY_KEY[k].index(c)]
        plain, empty = self._with_fallback(self._no_moves(tab.clone(), c))
        if not lookahead: return plain, plain, plain, empty
        pre = self._no_moves(tab & lookahead_rule(self.tables, x[:, :STAT0], c, al), c)
        legal, empty = self._with_fallback(pre.clone())
        kept = torch.where(empty.unsqueeze(1), plain, plain & pre)
        return legal, plain, kept, empty

    def _unmasked_parts(self, x, c):
        """_legal_parts with no legality mask (issue #361): every value but [MASK] for a field, every value 0..32 for a Stat Point."""
        k = "stat" if c >= STAT0 else L.KEY_OF_COL[c]
        o = torch.ones(len(x), SP.NVALUES if c >= STAT0 else self.V.sizes[k], dtype=torch.bool, device=x.device)
        if c < STAT0: o[:, 0] = False
        return o, o, o, torch.zeros(len(x), dtype=torch.bool, device=x.device)

    def _no_moves(self, o, c):
        E = self.tables.EMV
        if c % NF == FIRST_MOVE and E is not None:           # Showdown rejects a Pokémon with no moves
            real = o.clone(); real[:, [0, E]] = False; o[real.any(1), E] = False
        return o

    @staticmethod
    def _with_fallback(o):
        """o with every value allowed where none was, and never [MASK]; and the rows that fell back."""
        empty = ~o.any(1); o[empty] = True; o[:, 0] = False
        return o, empty

    @torch.no_grad()
    def sample(self, n, ask=None, guidance=1.0, temperature=1.0, seed=None, lookahead=False, loops=None, corrected_t=False,
               refusals=None, tables=True):
        """n teams in ORDER; delegates to sampler84.sample_species_first."""
        import sampler84 as S
        return S.sample_species_first(self, n, ask=ask, guidance=guidance, temperature=temperature, seed=seed,
                                      lookahead=lookahead, loops=loops, corrected_t=corrected_t, refusals=refusals, tables=tables)

    def to_paste(self, row, repair=False):
        """(Showdown paste, slot dicts) with the row's own Stat Points; repair=True aligns the Stat Alignment."""
        slots = []
        for s in T.decode(self.V, row):
            g = lambda v: self.look.get(v, v)
            slot = dict(species=g(s["species"]), ability=g(s["ability"]), item=g(s["item"]), nature=g(s["nature"]),
                        moves=[g(m) for m in s["moves"]], evs=s["evs"])
            if repair: slot["nature"] = AL.repair_nature(slot, self.modes, self.natures)
            slots.append(slot)
        return "\n\n".join(slot_to_text(s) for s in slots) + "\n", slots
