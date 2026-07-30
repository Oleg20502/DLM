from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        y = x * torch.rsqrt(variance.to(dtype=x.dtype) + self.eps)
        return y * self.weight.to(dtype=x.dtype)


class SwiGLULayer(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.gate = nn.Linear(in_dim, hidden_dim, bias=False)
        self.up = nn.Linear(in_dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, out_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MLP(nn.Module):
    def __init__(self, dim: int, mlp_mult: int):
        super().__init__()
        hidden = max(1, int(2 * dim * mlp_mult / 3))
        self.swiglu = SwiGLULayer(dim, hidden, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.swiglu(x)


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int, time_scale: float = 1000.0, max_period: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.time_scale = time_scale
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def _fourier_features(self, t: Tensor) -> Tensor:
        if t.ndim == 1:
            t = t[:, None]
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32)
            * (-math.log(self.max_period) / max(half - 1, 1))
        )
        # The flow uses normalized time t in [0, 1], whereas the standard
        # diffusion sinusoidal basis expects a timestep range around [0, 1000].
        # Scaling prevents the low-frequency channels from becoming effectively
        # constant and gives the network useful resolution near the endpoints.
        args = (t.float() * self.time_scale).unsqueeze(-1) * freqs
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if emb.size(-1) < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.size(-1)))
        return emb.to(dtype=t.dtype)

    def forward(self, t: Tensor) -> Tensor:
        return self.mlp(self._fourier_features(t))


def _apply_rope_one(x: Tensor, rope_base: float) -> Tensor:
    head_dim = x.size(-1)
    if head_dim % 2 != 0:
        raise ValueError("RoPE requires an even attention head dimension")
    seq_len = x.size(-2)
    inv_freq = 1.0 / (
        rope_base
        ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim)
    )
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    cos = angles.cos()[None, None, :, :].to(dtype=x.dtype)
    sin = angles.sin()[None, None, :, :].to(dtype=x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, rope_base: float = 10000.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.rope_base = rope_base
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_one(q, self.rope_base)
        k = _apply_rope_one(k, self.rope_base)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.proj(y)


class CausalCrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, rope_base: float = 10000.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.rope_base = rope_base
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, query: Tensor, context: Tensor) -> Tensor:
        bsz, tgt_len, dim = query.shape
        src_len = context.size(1)
        q = self.q(query).view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(context).view(bsz, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(context).view(bsz, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_one(q, self.rope_base)
        k = _apply_rope_one(k, self.rope_base)
        mask = torch.full((tgt_len, src_len), 0.0, device=query.device, dtype=query.dtype)
        mask = mask.masked_fill(torch.triu(torch.ones_like(mask, dtype=torch.bool), diagonal=1), float("-inf"))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).contiguous().view(bsz, tgt_len, dim)
        return self.proj(y)


class AdaLN(nn.Module):
    def __init__(self, dim: int, time_dim: int):
        super().__init__()
        self.proj = nn.Linear(time_dim, 2 * dim)

    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        scale, shift = self.proj(temb).chunk(2, dim=-1)
        return x * (1 + scale) + shift


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_mult: int,
        time_dim: int | None = None,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.mlp_norm = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, num_heads, rope_base)
        self.mlp = MLP(dim, mlp_mult)
        self.attn_adaln = AdaLN(dim, time_dim) if time_dim is not None else None
        self.mlp_adaln = AdaLN(dim, time_dim) if time_dim is not None else None

    def forward(self, x: Tensor, temb: Tensor | None = None) -> Tensor:
        h = self.attn_norm(x)
        if self.attn_adaln is not None:
            if temb is None:
                raise ValueError("temb is required for AdaLN transformer block")
            h = self.attn_adaln(h, temb)
        x = x + self.attn(h)
        h = self.mlp_norm(x)
        if self.mlp_adaln is not None:
            if temb is None:
                raise ValueError("temb is required for AdaLN transformer block")
            h = self.mlp_adaln(h, temb)
        return x + self.mlp(h)


class CrossTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_mult: int,
        time_dim: int | None = None,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.cross_norm = RMSNorm(dim)
        self.ctx_norm = RMSNorm(dim)
        self.mlp_norm = RMSNorm(dim)
        self.cross = CausalCrossAttention(dim, num_heads, rope_base)
        self.mlp = MLP(dim, mlp_mult)
        self.cross_adaln = AdaLN(dim, time_dim) if time_dim is not None else None
        self.mlp_adaln = AdaLN(dim, time_dim) if time_dim is not None else None

    def forward(self, x: Tensor, context: Tensor, temb: Tensor | None = None) -> Tensor:
        h = self.cross_norm(x)
        if self.cross_adaln is not None:
            if temb is None:
                raise ValueError("temb is required for AdaLN cross block")
            h = self.cross_adaln(h, temb)
        x = x + self.cross(h, self.ctx_norm(context))
        h = self.mlp_norm(x)
        if self.mlp_adaln is not None:
            if temb is None:
                raise ValueError("temb is required for AdaLN cross block")
            h = self.mlp_adaln(h, temb)
        return x + self.mlp(h)


def shift_right(x: Tensor) -> Tensor:
    zeros = torch.zeros_like(x[:, :1, :])
    return torch.cat([zeros, x[:, :-1, :]], dim=1)


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    params = module.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)
