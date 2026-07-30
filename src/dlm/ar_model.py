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

from dlm.config import ARModelConfig, FlowModelConfig, TAEConfig
from dlm.modules import (
    CrossTransformerBlock,
    RMSNorm,
    TimeEmbedding,
    TransformerBlock,
)
from dlm.tae import build_tae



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


class ARDecoderDecoder(nn.Module):
    """Autoregressive model that reuses the flow model's decoder-decoder
    architecture (see :class:`dlm.velocity.DecoderDecoderVelocity`), trained with
    the next-token cross-entropy objective instead of flow matching.

    The point of this baseline is to isolate the *architecture* from the
    flow-matching *objective*: it keeps every architecturally-relevant component
    of the decoder-decoder flow model identical -- the linear/causal encoder over
    the prefix latents, the cross-attention generator with AdaLN time
    conditioning, and the TAE embedding/unembedding -- and only swaps the FM head
    for direct next-token prediction.

    Instead of the per-position noised latent ``x_t`` (which an AR model cannot be
    given, since it is the very thing being predicted), the generator's target
    stream is seeded with **pure Gaussian noise at ``t = 0``** -- i.e. the flow
    model's input at the start of the ODE. The generator must therefore rely
    entirely on the encoder memory (cross-attention over the prefix) to predict
    each token, which is exactly the AR setting.

    Unlike :class:`dlm.velocity.DecoderDecoderVelocity`, no internal
    ``shift_right`` is applied: this model follows the standard causal-LM
    convention where ``logits[:, i]`` predicts token ``i + 1`` from tokens
    ``0..i``, so it is a drop-in for the existing AR training / sampling / eval
    plumbing (``model(input_ids) -> logits``).
    """

    def __init__(self, vocab_size: int, flow_cfg: FlowModelConfig, tae_cfg: TAEConfig):
        super().__init__()
        self.vocab_size = vocab_size
        self.model_dim = flow_cfg.model_dim
        self.latent_dim = flow_cfg.latent_dim

        # Embedding / unembedding from the TAE (linear TAE == nn.Embedding +
        # nn.Linear), trained jointly with the rest of the model.
        self.tae = build_tae(tae_cfg, vocab_size)

        enc_layers = (
            flow_cfg.encoder_layers
            if flow_cfg.encoder_layers is not None
            else max(flow_cfg.num_layers // 2, 1)
        )
        gen_layers = (
            flow_cfg.generator_layers
            if flow_cfg.generator_layers is not None
            else max(flow_cfg.num_layers - enc_layers, 1)
        )
        self.context_proj = nn.Linear(flow_cfg.latent_dim, flow_cfg.model_dim, bias=False)
        self.target_proj = nn.Linear(flow_cfg.latent_dim, flow_cfg.model_dim, bias=False)
        self.time = TimeEmbedding(flow_cfg.time_dim, flow_cfg.time_embedding_scale)
        self.time_to_model = (
            nn.Linear(flow_cfg.time_dim, flow_cfg.model_dim)
            if flow_cfg.time_dim != flow_cfg.model_dim
            else nn.Identity()
        )
        self.encoder = nn.ModuleList(
            [
                TransformerBlock(flow_cfg.model_dim, flow_cfg.num_heads, flow_cfg.mlp_mult, rope_base=flow_cfg.rope_base)
                for _ in range(enc_layers)
            ]
        )
        self.generator = nn.ModuleList(
            [
                CrossTransformerBlock(
                    flow_cfg.model_dim, flow_cfg.num_heads, flow_cfg.mlp_mult, flow_cfg.model_dim, flow_cfg.rope_base
                )
                for _ in range(gen_layers)
            ]
        )
        self.norm = RMSNorm(flow_cfg.model_dim)
        self.out = nn.Linear(flow_cfg.model_dim, flow_cfg.latent_dim, bias=False)

    def forward(self, input_ids: Tensor) -> Tensor:
        latents = self.tae.encode(input_ids)
        # Encoder over the (unshifted) token latents; causal self-attention means
        # position i only sees tokens 0..i, so predicting token i+1 below is
        # leak-free.
        z = self.context_proj(latents)
        for block in self.encoder:
            z = block(z)
        # Target stream: pure Gaussian noise as if at flow time t = 0.
        x_t = torch.randn_like(latents)
        t = torch.zeros(latents.shape[:2], device=latents.device, dtype=latents.dtype)
        temb = self.time_to_model(self.time(t))
        h = self.target_proj(x_t)
        for block in self.generator:
            h = block(h, z, temb)
        # Decode the network output directly as the predicted clean latent (no
        # velocity->x0 transform, so no random noise leaks into the prediction).
        return self.tae.decode(self.out(self.norm(h)))


def build_ar_dd_model(
    flow_cfg: FlowModelConfig,
    tae_cfg: TAEConfig,
    vocab_size: int,
) -> ARDecoderDecoder:
    return ARDecoderDecoder(vocab_size, flow_cfg, tae_cfg)


def load_ar_checkpoint(
    model: nn.Module,
    path: str,
    map_location: str | torch.device = "cpu",
) -> None:
    state = torch.load(path, map_location=map_location)
    if isinstance(state, dict) and "ar_model" in state:
        state = state["ar_model"]
    elif isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)


