from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn

from dlm.config import TAEConfig
from dlm.modules import LearnedPositions, RMSNorm, TransformerBlock
from dlm.tokenizer import cross_entropy_and_accuracy


class TokenAutoencoder(nn.Module, ABC):
    vocab_size: int
    latent_dim: int

    @abstractmethod
    def encode(self, input_ids: Tensor) -> Tensor:
        raise NotImplementedError

    @abstractmethod
    def decode(self, latents: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.decode(self.encode(input_ids))

    def reconstruction_loss(self, input_ids: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        logits = self(input_ids)
        loss, acc = cross_entropy_and_accuracy(logits, input_ids)
        return loss, {"tae_ce": loss.detach(), "tae_acc": acc.detach()}


class LinearTAE(TokenAutoencoder):
    def __init__(self, vocab_size: int, latent_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.encoder = nn.Embedding(vocab_size, latent_dim)
        self.decoder = nn.Linear(latent_dim, vocab_size, bias=False)

    def encode(self, input_ids: Tensor) -> Tensor:
        return self.encoder(input_ids)

    def decode(self, latents: Tensor) -> Tensor:
        return self.decoder(latents)


class MLPTAE(TokenAutoencoder):
    def __init__(self, vocab_size: int, latent_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        enc_layers: list[nn.Module] = []
        dim = hidden_dim
        for _ in range(max(num_layers - 1, 0)):
            enc_layers.extend([nn.Linear(dim, hidden_dim), nn.SiLU()])
            dim = hidden_dim
        enc_layers.append(nn.Linear(dim, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: list[nn.Module] = []
        dim = latent_dim
        for _ in range(max(num_layers - 1, 0)):
            dec_layers.extend([nn.Linear(dim, hidden_dim), nn.SiLU()])
            dim = hidden_dim
        dec_layers.append(nn.Linear(dim, vocab_size))
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, input_ids: Tensor) -> Tensor:
        return self.encoder(self.embed(input_ids))

    def decode(self, latents: Tensor) -> Tensor:
        return self.decoder(latents)


class CausalTransformerTAE(TokenAutoencoder):
    def __init__(
        self,
        vocab_size: int,
        latent_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        mlp_mult: int,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.enc_pos = LearnedPositions(hidden_dim)
        self.enc_blocks = nn.ModuleList(
            [TransformerBlock(hidden_dim, num_heads, mlp_mult) for _ in range(num_layers)]
        )
        self.enc_norm = RMSNorm(hidden_dim)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.dec_pos = LearnedPositions(hidden_dim)
        self.dec_blocks = nn.ModuleList(
            [TransformerBlock(hidden_dim, num_heads, mlp_mult) for _ in range(num_layers)]
        )
        self.dec_norm = RMSNorm(hidden_dim)
        self.to_logits = nn.Linear(hidden_dim, vocab_size)

    def encode(self, input_ids: Tensor) -> Tensor:
        x = self.enc_pos(self.embed(input_ids))
        for block in self.enc_blocks:
            x = block(x)
        return self.to_latent(self.enc_norm(x))

    def decode(self, latents: Tensor) -> Tensor:
        x = self.dec_pos(self.from_latent(latents))
        for block in self.dec_blocks:
            x = block(x)
        return self.to_logits(self.dec_norm(x))


def build_tae(config: TAEConfig, vocab_size: int) -> TokenAutoencoder:
    if config.variant == "linear":
        return LinearTAE(vocab_size, config.latent_dim)
    if config.variant == "mlp":
        return MLPTAE(vocab_size, config.latent_dim, config.hidden_dim, config.num_layers)
    if config.variant == "causal_transformer":
        return CausalTransformerTAE(
            vocab_size,
            config.latent_dim,
            config.hidden_dim,
            config.num_layers,
            config.num_heads,
            config.mlp_mult,
        )
    raise ValueError(f"unknown TAE variant {config.variant!r}")


def load_tae_checkpoint(model: TokenAutoencoder, path: str, map_location: str | torch.device = "cpu") -> None:
    state = torch.load(path, map_location=map_location)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
