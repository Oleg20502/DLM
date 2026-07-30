from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dlm.config import FlowModelConfig
from dlm.modules import (
    AdaLN,
    CrossTransformerBlock,
    MLP,
    RMSNorm,
    TimeEmbedding,
    TransformerBlock,
    _apply_rope_one,
    shift_right,
)


class VelocityModel(nn.Module, ABC):
    @abstractmethod
    def forward(self, x_t: Tensor, context_latents: Tensor, t: Tensor) -> Tensor:
        raise NotImplementedError


class TargetMixingVelocity(VelocityModel):
    def __init__(self, cfg: FlowModelConfig):
        super().__init__()
        self.context_proj = nn.Linear(cfg.latent_dim, cfg.model_dim, bias=False)
        self.target_proj = nn.Linear(cfg.latent_dim, cfg.model_dim, bias=False)
        self.time = TimeEmbedding(cfg.time_dim, cfg.time_embedding_scale)
        self.time_to_model = nn.Linear(cfg.time_dim, cfg.model_dim) if cfg.time_dim != cfg.model_dim else nn.Identity()
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(cfg.model_dim, cfg.num_heads, cfg.mlp_mult, cfg.model_dim, cfg.rope_base)
                for _ in range(cfg.num_layers)
            ]
        )
        self.norm = RMSNorm(cfg.model_dim)
        self.out = nn.Linear(cfg.model_dim, cfg.latent_dim, bias=False)

    def forward(self, x_t: Tensor, context_latents: Tensor, t: Tensor) -> Tensor:
        prefix_context = shift_right(context_latents)
        temb = self.time_to_model(self.time(t))
        x = self.context_proj(prefix_context) + self.target_proj(x_t)
        for block in self.blocks:
            x = block(x, temb)
        return self.out(self.norm(x))


class DecoderDecoderVelocity(VelocityModel):
    def __init__(self, cfg: FlowModelConfig):
        super().__init__()
        enc_layers = cfg.encoder_layers if cfg.encoder_layers is not None else max(cfg.num_layers // 2, 1)
        gen_layers = cfg.generator_layers if cfg.generator_layers is not None else max(cfg.num_layers - enc_layers, 1)
        self.context_proj = nn.Linear(cfg.latent_dim, cfg.model_dim, bias=False)
        self.target_proj = nn.Linear(cfg.latent_dim, cfg.model_dim, bias=False)
        self.time = TimeEmbedding(cfg.time_dim, cfg.time_embedding_scale)
        self.time_to_model = nn.Linear(cfg.time_dim, cfg.model_dim) if cfg.time_dim != cfg.model_dim else nn.Identity()
        self.encoder = nn.ModuleList(
            [
                TransformerBlock(cfg.model_dim, cfg.num_heads, cfg.mlp_mult, rope_base=cfg.rope_base)
                for _ in range(enc_layers)
            ]
        )
        self.generator = nn.ModuleList(
            [
                CrossTransformerBlock(cfg.model_dim, cfg.num_heads, cfg.mlp_mult, cfg.model_dim, cfg.rope_base)
                for _ in range(gen_layers)
            ]
        )
        self.norm = RMSNorm(cfg.model_dim)
        self.out = nn.Linear(cfg.model_dim, cfg.latent_dim, bias=False)

    def forward(self, x_t: Tensor, context_latents: Tensor, t: Tensor) -> Tensor:
        prefix_context = shift_right(context_latents)
        z = self.context_proj(prefix_context)
        for block in self.encoder:
            z = block(z)
        h = self.target_proj(x_t)
        temb = self.time_to_model(self.time(t))
        for block in self.generator:
            h = block(h, z, temb)
        return self.out(self.norm(h))


class TwoStreamSharedKVBlock(nn.Module):
    """Paper-faithful two-stream block with shared K/V and separate stream queries."""

    def __init__(self, dim: int, num_heads: int, mlp_mult: int, time_dim: int, rope_base: float):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.rope_base = rope_base
        self.feature_attn_norm = RMSNorm(dim)
        self.target_attn_norm = RMSNorm(dim)
        self.feature_mlp_norm = RMSNorm(dim)
        self.target_mlp_norm = RMSNorm(dim)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.q_feature = nn.Linear(dim, dim, bias=False)
        self.q_target = nn.Linear(dim, dim, bias=False)
        self.feature_mlp = MLP(dim, mlp_mult)
        self.target_mlp = MLP(dim, mlp_mult)
        self.target_attn_adaln = AdaLN(dim, time_dim)
        self.target_mlp_adaln = AdaLN(dim, time_dim)

    def _heads(self, x: Tensor) -> Tensor:
        bsz, seq_len, dim = x.shape
        return x.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: Tensor) -> Tensor:
        bsz, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)

    def forward(self, feature: Tensor, target: Tensor, temb: Tensor) -> tuple[Tensor, Tensor]:
        feature_for_attn = self.feature_attn_norm(feature)
        k = self._heads(self.k(feature_for_attn))
        v = self._heads(self.v(feature_for_attn))
        k = _apply_rope_one(k, self.rope_base)

        q_feature = self._heads(self.q_feature(feature_for_attn))
        q_feature = _apply_rope_one(q_feature, self.rope_base)
        feature_attn = F.scaled_dot_product_attention(q_feature, k, v, is_causal=True)
        feature_mid = feature + self._merge_heads(feature_attn)
        feature = feature + self.feature_mlp(self.feature_mlp_norm(feature_mid))

        target_for_attn = self.target_attn_adaln(self.target_attn_norm(target), temb)
        q_target = self._heads(self.q_target(target_for_attn))
        q_target = _apply_rope_one(q_target, self.rope_base)
        target_len = target.size(1)
        src_len = feature_for_attn.size(1)
        mask = torch.full((target_len, src_len), 0.0, device=target.device, dtype=target.dtype)
        mask = mask.masked_fill(torch.triu(torch.ones_like(mask, dtype=torch.bool), diagonal=1), float("-inf"))
        target_attn = F.scaled_dot_product_attention(q_target, k, v, attn_mask=mask)
        target_mid = target + self._merge_heads(target_attn)
        target = target + self.target_mlp(self.target_mlp_adaln(self.target_mlp_norm(target_mid), temb))
        return feature, target


class TwoStreamIndependentBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_mult: int, time_dim: int, rope_base: float):
        super().__init__()
        self.feature_block = TransformerBlock(dim, num_heads, mlp_mult, rope_base=rope_base)
        self.target_block = CrossTransformerBlock(dim, num_heads, mlp_mult, time_dim, rope_base)

    def forward(self, feature: Tensor, target: Tensor, temb: Tensor) -> tuple[Tensor, Tensor]:
        feature = self.feature_block(feature)
        target = self.target_block(target, feature, temb)
        return feature, target


class TwoStreamVelocity(VelocityModel):
    def __init__(self, cfg: FlowModelConfig):
        super().__init__()
        self.context_proj = nn.Linear(cfg.latent_dim, cfg.model_dim, bias=False)
        self.target_proj = nn.Linear(cfg.latent_dim, cfg.model_dim, bias=False)
        self.time = TimeEmbedding(cfg.time_dim, cfg.time_embedding_scale)
        self.time_to_model = nn.Linear(cfg.time_dim, cfg.model_dim) if cfg.time_dim != cfg.model_dim else nn.Identity()
        self.blocks = nn.ModuleList(
            [
                TwoStreamSharedKVBlock(cfg.model_dim, cfg.num_heads, cfg.mlp_mult, cfg.model_dim, cfg.rope_base)
                for _ in range(cfg.num_layers)
            ]
        )
        self.norm = RMSNorm(cfg.model_dim)
        self.out = nn.Linear(cfg.model_dim, cfg.latent_dim, bias=False)

    def forward(self, x_t: Tensor, context_latents: Tensor, t: Tensor) -> Tensor:
        prefix_context = shift_right(context_latents)
        feature = self.context_proj(prefix_context)
        target = self.target_proj(x_t)
        temb = self.time_to_model(self.time(t))
        for block in self.blocks:
            feature, target = block(feature, target, temb)
        return self.out(self.norm(target))


class TwoStreamIndependentVelocity(VelocityModel):
    def __init__(self, cfg: FlowModelConfig):
        super().__init__()
        self.context_proj = nn.Linear(cfg.latent_dim, cfg.model_dim, bias=False)
        self.target_proj = nn.Linear(cfg.latent_dim, cfg.model_dim, bias=False)
        self.time = TimeEmbedding(cfg.time_dim, cfg.time_embedding_scale)
        self.time_to_model = nn.Linear(cfg.time_dim, cfg.model_dim) if cfg.time_dim != cfg.model_dim else nn.Identity()
        self.blocks = nn.ModuleList(
            [
                TwoStreamIndependentBlock(cfg.model_dim, cfg.num_heads, cfg.mlp_mult, cfg.model_dim, cfg.rope_base)
                for _ in range(cfg.num_layers)
            ]
        )
        self.norm = RMSNorm(cfg.model_dim)
        self.out = nn.Linear(cfg.model_dim, cfg.latent_dim, bias=False)

    def forward(self, x_t: Tensor, context_latents: Tensor, t: Tensor) -> Tensor:
        prefix_context = shift_right(context_latents)
        feature = self.context_proj(prefix_context)
        target = self.target_proj(x_t)
        temb = self.time_to_model(self.time(t))
        for block in self.blocks:
            feature, target = block(feature, target, temb)
        return self.out(self.norm(target))


def build_velocity_model(cfg: FlowModelConfig) -> VelocityModel:
    if cfg.variant == "target_mixing":
        return TargetMixingVelocity(cfg)
    if cfg.variant == "decoder_decoder":
        return DecoderDecoderVelocity(cfg)
    if cfg.variant == "two_stream":
        return TwoStreamVelocity(cfg)
    if cfg.variant == "two_stream_independent":
        return TwoStreamIndependentVelocity(cfg)
    raise ValueError(f"unknown flow model variant {cfg.variant!r}")
