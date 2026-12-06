"""Exact Net84 transformer backbone with pluggable vocabulary/head variants for issue #566:

  1. `Net84Atomic6Head`  (`net84_atomic_shuffled_moves`, Stage 1 control):
       Exact 6-layer Net84 (`d=256, nhead=8, FFN=1024, Pre-LN, GELU, dropout=0.1`, explicit `t`
       and win-rate `w` conditioning, learned `pos[84, 256]`) + 6 typed embeddings & 6 typed heads
       (`4,897,536` non-vocab params / `5,542,633` total).
  2. `Net84Bpe50k` (`net84_bpe50k_endpad_shuffled`, Stage 2 primary test):
       Exact same 6-layer Net84 transformer body (`d=256, nhead=8, FFN=1024, Pre-LN, GELU,
       dropout=0.1`, explicit `t` and win-rate `w` conditioning) with Rotary Position Embeddings
       (RoPE) inside SDPA (`4,876,032` non-vocab params) + 1 shared tied `Embedding(50368, 256)` /
       `Linear(256, 50368)` (`12,944,576` vocab params, `17,820,608` total), randomly initialized,
       with sparse masked-token logits (`sparse_logits`) so training never materializes `[B, L, 50368]`.
  3. `Net84AtomicOneHead` (`net84_atomic_onehead_shuffled`, optional Stage 3 isolation):
       Exact same 6-layer Net84 body + learned `pos[84, 256]` (`4,897,536` non-vocab params) +
       1 shared tied union-vocabulary `Embedding(1253, 256)` / `Linear(256, 1253)` (`322,021` vocab
       params, `5,219,557` total).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import ettin_mdlm_data as edata
import net84_bpe_data as bdata

_FIELD_SLICES: tuple[tuple[str, slice], ...] = (
    ('species', slice(0, 1)),
    ('ability', slice(1, 2)),
    ('item', slice(2, 3)),
    ('move', slice(3, 7)),
    ('nature', slice(7, 8)),
)

_COLS_BY_KEY: dict[str, tuple[int, ...]] = {
    'species': tuple(s * 8 + 0 for s in range(6)),
    'ability': tuple(s * 8 + 1 for s in range(6)),
    'item': tuple(s * 8 + 2 for s in range(6)),
    'move': tuple(s * 8 + 3 + j for s in range(6) for j in range(4)),
    'nature': tuple(s * 8 + 7 for s in range(6)),
}
_STAT_COLS: tuple[int, ...] = tuple(range(48, 84))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


class RotaryCache(nn.Module):
    """Precomputed float32 RoPE cos/sin cache (theta = 10000.0, zero trainable parameters)."""

    def __init__(self, head_dim: int, max_seq_len: int = 512, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f'RoPE head_dim must be even, got {head_dim}')
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)
        emb = torch.cat([angles, angles], dim=-1)
        self.register_buffer('cos_cached', emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer('sin_cached', emb.sin()[None, None, :, :], persistent=False)

    def get(self, seq_len: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.cos_cached[:, :, :seq_len, :].to(dtype=dtype),
            self.sin_cached[:, :, :seq_len, :].to(dtype=dtype),
        )


class Net84RopeBlock(nn.Module):
    """Exact Net84 Pre-LN Transformer block (`d=256, nhead=8, FFN=1024, GELU, dropout=0.1`) with RoPE SDPA.

    Has the exact same parameter count (`789,760` per layer) as `nn.TransformerEncoderLayer(256, 8, 1024, norm_first=True)`.
    """

    def __init__(self, d: int = 256, nhead: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        if d % nhead != 0:
            raise ValueError(f'd={d} must be divisible by nhead={nhead}')
        self.d = d
        self.nhead = nhead
        self.head_dim = d // nhead
        self.dropout_p = float(dropout)

        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)
        self.drop_attn = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d)
        self.linear1 = nn.Linear(d, 4 * d)
        self.drop_ff = nn.Dropout(dropout)
        self.linear2 = nn.Linear(4 * d, d)
        self.drop_out = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = h.shape
        y = self.norm1(h)
        qkv = self.qkv(y).view(bsz, seq_len, 3, self.nhead, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Apply RoPE in float32 for precision parity, then cast back to SDPA dtype.
        q_rot = _apply_rope(q.float(), cos.float(), sin.float()).to(dtype=q.dtype)
        k_rot = _apply_rope(k.float(), cos.float(), sin.float()).to(dtype=k.dtype)
        attn_out = F.scaled_dot_product_attention(
            q_rot, k_rot, v, dropout_p=self.dropout_p if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, dim)
        h = h + self.drop_attn(self.out_proj(attn_out))

        y2 = self.norm2(h)
        y2 = self.linear2(self.drop_ff(F.gelu(self.linear1(y2))))
        return h + self.drop_out(y2)


class Net84Conditioning(nn.Module):
    """Exact Net84 continuous `t` and Fourier win-rate `w` conditioning (`136,960` params at `d=256, nfreq=8`)."""

    def __init__(self, d: int = 256, nfreq: int = 8) -> None:
        super().__init__()
        self.tproj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.register_buffer('freqs', (2.0 ** torch.arange(nfreq, dtype=torch.float32)) * math.pi)
        self.wproj = nn.Sequential(nn.Linear(2 * nfreq + 1, d), nn.SiLU(), nn.Linear(d, d))
        self.wnull = nn.Parameter(torch.zeros(d))

    def forward(self, t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        null = torch.isnan(w)
        z = torch.nan_to_num(w.float(), 0.0).view(-1, 1)
        wv = self.wproj(torch.cat([z, torch.sin(z * self.freqs), torch.cos(z * self.freqs)], dim=1))
        wv = torch.where(null.view(-1, 1), self.wnull.expand_as(wv), wv)
        tv = self.tproj(t.view(-1, 1).float())
        return (wv + tv).unsqueeze(1)


class Net84Atomic6Head(nn.Module):
    """Stage 1 control (`net84_atomic_shuffled_moves`): exact Net84 architecture (`diffusion84.Net84`)."""

    def __init__(
        self,
        vocab: edata.RegMBVocab,
        *,
        d: int = 256,
        nhead: int = 8,
        nlayer: int = 6,
        dropout: float = 0.1,
        nfreq: int = 8,
    ) -> None:
        super().__init__()
        self.d = d
        self.nhead = nhead
        self.nlayer = nlayer
        self.dropout = dropout
        self.nfreq = nfreq
        self.field_sizes = {k: len(vocab.itos[k]) for k in ('species', 'ability', 'item', 'move', 'nature')}

        self.emb = nn.ModuleDict({k: nn.Embedding(v, d) for k, v in self.field_sizes.items()})
        self.head = nn.ModuleDict({k: nn.Linear(d, v) for k, v in self.field_sizes.items()})
        self.stat_emb = nn.Embedding(bdata.STAT_VALUES + 1, d)  # 0 = [MASK], 1..33 = 0..32
        self.stat_head = nn.Linear(d, bdata.STAT_VALUES)        # outputs 0..32
        self.pos = nn.Parameter(torch.randn(bdata.ATOMIC_SEQ_LEN, d) * 0.02)
        self.cond = Net84Conditioning(d=d, nfreq=nfreq)
        layer = nn.TransformerEncoderLayer(
            d, nhead, 4 * d, dropout, batch_first=True, norm_first=True, activation='gelu'
        )
        self.tr = nn.TransformerEncoder(layer, nlayer, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)

    def forward_hidden(self, x: torch.Tensor, t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        x48 = x[:, :48].view(bsz, 6, 8)
        h48 = torch.cat([self.emb[k](x48[:, :, sl]) for k, sl in _FIELD_SLICES], dim=2).reshape(bsz, 48, self.d)
        h = torch.cat([h48, self.stat_emb(x[:, 48:])], dim=1)
        h = h + self.pos.unsqueeze(0) + self.cond(t, w)
        return self.ln(self.tr(h))

    def logits_from_hidden(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        out = {k: self.head[k](h[:, cols]) for k, cols in _COLS_BY_KEY.items()}
        out['stat'] = self.stat_head(h[:, 48:])
        return out

    def forward(self, x: torch.Tensor, t: torch.Tensor, w: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.logits_from_hidden(self.forward_hidden(x, t, w))

    def param_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        vocab_p = sum(
            p.numel()
            for n, p in self.named_parameters()
            if n.startswith(('emb.', 'head.', 'stat_emb.', 'stat_head.'))
        )
        return {'total': total, 'vocab': vocab_p, 'non_vocab': total - vocab_p}


class Net84Bpe50k(nn.Module):
    """Stage 2 primary arm (`net84_bpe50k_endpad_shuffled`): exact Net84 body + RoPE + tied 50,368-way LM head."""

    def __init__(
        self,
        *,
        vocab_size: int = bdata.ETTIN_VOCAB_ROWS,
        max_seq_len: int = bdata.MAX_SEQ_LEN,
        d: int = 256,
        nhead: int = 8,
        nlayer: int = 6,
        dropout: float = 0.1,
        nfreq: int = 8,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_seq_len = int(max_seq_len)
        self.d = d
        self.nhead = nhead
        self.nlayer = nlayer
        self.dropout = dropout
        self.nfreq = nfreq

        self.tok_emb = nn.Embedding(self.vocab_size, d, padding_idx=None)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.lm_head = nn.Linear(d, self.vocab_size, bias=True)
        nn.init.zeros_(self.lm_head.bias)
        self.lm_head.weight = self.tok_emb.weight  # Exact weight tying

        self.cond = Net84Conditioning(d=d, nfreq=nfreq)
        self.rope = RotaryCache(d // nhead, max_seq_len=max(max_seq_len, 512), theta=rope_theta)
        self.layers = nn.ModuleList([Net84RopeBlock(d=d, nhead=nhead, dropout=dropout) for _ in range(nlayer)])
        self.ln = nn.LayerNorm(d)

    def verify_tied(self) -> bool:
        return self.tok_emb.weight.data_ptr() == self.lm_head.weight.data_ptr()

    def forward_hidden(self, x: torch.Tensor, t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        h = self.tok_emb(x) + self.cond(t, w)
        cos, sin = self.rope.get(seq_len, h.dtype)
        for layer in self.layers:
            h = layer(h, cos, sin)
        return self.ln(h)

    def sparse_logits(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        w: torch.Tensor,
        masked_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Project logits strictly at `masked_mask` positions (`[N_masked, vocab_size]`)."""
        h = self.forward_hidden(x, t, w)
        return F.linear(h[masked_mask], self.lm_head.weight, self.lm_head.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(x, t, w))

    def param_counts(self) -> dict[str, int]:
        # Unique parameters (respecting weight tying).
        unique_total = sum(p.numel() for p in self.parameters())
        vocab_p = self.tok_emb.weight.numel() + self.lm_head.bias.numel()
        return {'total': unique_total, 'vocab': vocab_p, 'non_vocab': unique_total - vocab_p}


class Net84AtomicOneHead(nn.Module):
    """Stage 3 optional isolation arm (`net84_atomic_onehead_shuffled`): Net84 + 1 shared tied union-vocab head."""

    def __init__(
        self,
        vocab_size: int,
        *,
        d: int = 256,
        nhead: int = 8,
        nlayer: int = 6,
        dropout: float = 0.1,
        nfreq: int = 8,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d = d
        self.nhead = nhead
        self.nlayer = nlayer
        self.dropout = dropout
        self.nfreq = nfreq

        self.tok_emb = nn.Embedding(self.vocab_size, d, padding_idx=None)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.lm_head = nn.Linear(d, self.vocab_size, bias=True)
        nn.init.zeros_(self.lm_head.bias)
        self.lm_head.weight = self.tok_emb.weight

        self.pos = nn.Parameter(torch.randn(bdata.ATOMIC_SEQ_LEN, d) * 0.02)
        self.cond = Net84Conditioning(d=d, nfreq=nfreq)
        layer = nn.TransformerEncoderLayer(
            d, nhead, 4 * d, dropout, batch_first=True, norm_first=True, activation='gelu'
        )
        self.tr = nn.TransformerEncoder(layer, nlayer, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)

    def verify_tied(self) -> bool:
        return self.tok_emb.weight.data_ptr() == self.lm_head.weight.data_ptr()

    def forward_hidden(self, x: torch.Tensor, t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(x) + self.pos.unsqueeze(0) + self.cond(t, w)
        return self.ln(self.tr(h))

    def sparse_logits(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        w: torch.Tensor,
        masked_mask: torch.Tensor,
    ) -> torch.Tensor:
        h = self.forward_hidden(x, t, w)
        return F.linear(h[masked_mask], self.lm_head.weight, self.lm_head.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(x, t, w))

    def param_counts(self) -> dict[str, int]:
        unique_total = sum(p.numel() for p in self.parameters())
        vocab_p = self.tok_emb.weight.numel() + self.lm_head.bias.numel()
        return {'total': unique_total, 'vocab': vocab_p, 'non_vocab': unique_total - vocab_p}


def build_arm_model(
    arm: str,
    *,
    vocab: edata.RegMBVocab,
    max_seq_len: int = bdata.MAX_SEQ_LEN,
    vocab_rows: int = bdata.ETTIN_VOCAB_ROWS,
    seed: int = 0,
) -> tuple[nn.Module, dict[str, Any]]:
    """Construct the exact randomly initialized model for one `#566` arm."""
    torch.manual_seed(int(seed))
    if arm == 'net84_atomic_shuffled_moves':
        model: nn.Module = Net84Atomic6Head(vocab)
        meta = {'arm_type': 'atomic_6head', 'seq_len': bdata.ATOMIC_SEQ_LEN, 'mask_id': 0}
    elif arm == 'net84_bpe50k_endpad_shuffled':
        model = Net84Bpe50k(vocab_size=vocab_rows, max_seq_len=max_seq_len)
        meta = {'arm_type': 'bpe_1head', 'seq_len': max_seq_len, 'mask_id': bdata.ETTIN_MASK_ID}
    elif arm == 'net84_atomic_onehead_shuffled':
        codec = bdata.AtomicUnionCodec(vocab)
        model = Net84AtomicOneHead(vocab_size=codec.vocab_size)
        meta = {'arm_type': 'atomic_1head', 'seq_len': bdata.ATOMIC_SEQ_LEN, 'mask_id': codec.mask_id}
    else:
        raise ValueError(
            f'unknown arm {arm!r}; choose from '
            "('net84_atomic_shuffled_moves', 'net84_bpe50k_endpad_shuffled', 'net84_atomic_onehead_shuffled')"
        )
    meta['param_counts'] = model.param_counts()
    return model, meta
