"""Standard autoregressive transformer baseline.

This is a plain causal-LM that operates directly on the SP-1024 token
vocabulary (no token autoencoder / latent space). It reuses the same
``TransformerBlock`` (RoPE causal self-attention + RMSNorm + SwiGLU MLP) as the
TAE and flow models so the comparison against the diffusion/flow-matching LM is
architecture-matched.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from dlm.config import ARModelConfig
from dlm.modules import RMSNorm, TransformerBlock


class AutoregressiveTransformer(nn.Module):
    def __init__(self, vocab_size: int, cfg: ARModelConfig):
        super().__init__()
        self.vocab_size = vocab_size
        self.model_dim = cfg.model_dim
        self.embed = nn.Embedding(vocab_size, cfg.model_dim)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(cfg.model_dim, cfg.num_heads, cfg.mlp_mult, rope_base=cfg.rope_base)
                for _ in range(cfg.num_layers)
            ]
        )
        self.norm = RMSNorm(cfg.model_dim)
        self.lm_head = nn.Linear(cfg.model_dim, vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: Tensor) -> Tensor:
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm(x))


def build_ar_model(cfg: ARModelConfig, vocab_size: int) -> AutoregressiveTransformer:
    return AutoregressiveTransformer(vocab_size, cfg)


def load_ar_checkpoint(
    model: AutoregressiveTransformer,
    path: str,
    map_location: str | torch.device = "cpu",
) -> None:
    state = torch.load(path, map_location=map_location)
    if isinstance(state, dict) and "ar_model" in state:
        state = state["ar_model"]
    elif isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
