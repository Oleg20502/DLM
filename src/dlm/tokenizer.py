from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def load_sentencepiece(path: str | Path):
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise ImportError("sentencepiece is required for SP-1024 tokenizer/BPB metrics") from exc
    return spm.SentencePieceProcessor(model_file=str(path))


def build_sentencepiece_luts(sp, vocab_size: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    sp_vocab_size = int(sp.vocab_size())
    table_size = max(sp_vocab_size, vocab_size)
    base_bytes_np = np.zeros((table_size,), dtype=np.int16)
    has_leading_space_np = np.zeros((table_size,), dtype=np.bool_)
    is_boundary_token_np = np.ones((table_size,), dtype=np.bool_)
    for token_id in range(sp_vocab_size):
        if sp.is_control(token_id) or sp.is_unknown(token_id) or sp.is_unused(token_id):
            continue
        is_boundary_token_np[token_id] = False
        if sp.is_byte(token_id):
            base_bytes_np[token_id] = 1
            continue
        piece = sp.id_to_piece(token_id)
        if piece.startswith("▁"):
            has_leading_space_np[token_id] = True
            piece = piece[1:]
        base_bytes_np[token_id] = len(piece.encode("utf-8"))
    return (
        torch.tensor(base_bytes_np, dtype=torch.int16, device=device),
        torch.tensor(has_leading_space_np, dtype=torch.bool, device=device),
        torch.tensor(is_boundary_token_np, dtype=torch.bool, device=device),
    )


def token_byte_count(
    prev_ids: Tensor,
    target_ids: Tensor,
    base_bytes_lut: Tensor,
    has_leading_space_lut: Tensor,
    is_boundary_token_lut: Tensor,
) -> Tensor:
    token_bytes = base_bytes_lut[target_ids].to(dtype=torch.int16)
    token_bytes = token_bytes + (
        has_leading_space_lut[target_ids] & ~is_boundary_token_lut[prev_ids]
    ).to(dtype=torch.int16)
    return token_bytes


def ce_to_bpb(
    ce_nats: Tensor | float,
    prev_ids: Tensor,
    target_ids: Tensor,
    luts: tuple[Tensor, Tensor, Tensor] | None,
) -> float | None:
    if luts is None:
        return None
    ce = float(ce_nats.item() if isinstance(ce_nats, Tensor) else ce_nats)
    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut = luts
    byte_count = token_byte_count(
        prev_ids.reshape(-1),
        target_ids.reshape(-1),
        base_bytes_lut,
        has_leading_space_lut,
        is_boundary_token_lut,
    ).to(dtype=torch.float64).sum()
    tokens_per_byte = target_ids.numel() / max(float(byte_count.item()), 1.0)
    return ce / math.log(2.0) * tokens_per_byte


def cross_entropy_and_accuracy(logits: Tensor, target_ids: Tensor) -> tuple[Tensor, Tensor]:
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), target_ids.reshape(-1))
    pred = logits.argmax(dim=-1)
    acc = (pred == target_ids).float().mean()
    return loss, acc
