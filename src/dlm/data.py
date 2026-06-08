from __future__ import annotations

import glob
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from dlm.config import DataConfig

DATAFILE_MAGIC = 20240520
DATAFILE_VERSION = 1


def load_data_shard(file: str | Path) -> Tensor:
    path = Path(file)
    header_bytes = 256 * np.dtype("<i4").itemsize
    token_bytes = np.dtype("<u2").itemsize
    header = np.fromfile(path, dtype="<i4", count=256)
    if header.size != 256 or int(header[0]) != DATAFILE_MAGIC or int(header[1]) != DATAFILE_VERSION:
        raise ValueError(f"Unexpected shard header for {path}")
    num_tokens = int(header[2])
    expected_size = header_bytes + num_tokens * token_bytes
    if path.stat().st_size != expected_size:
        raise ValueError(f"Shard size mismatch for {path}: expected {expected_size} bytes")
    tokens_np = np.fromfile(path, dtype="<u2", count=num_tokens, offset=header_bytes)
    if tokens_np.size != num_tokens:
        raise ValueError(f"Short read for {path}")
    return torch.from_numpy(tokens_np.astype(np.uint16, copy=False))


def write_synthetic_shard(file: str | Path, tokens: Tensor) -> None:
    path = Path(file)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = tokens.detach().cpu().numpy().astype("<u2", copy=False)
    header = np.zeros(256, dtype="<i4")
    header[0] = DATAFILE_MAGIC
    header[1] = DATAFILE_VERSION
    header[2] = int(arr.size)
    with path.open("wb") as f:
        header.tofile(f)
        arr.tofile(f)


class TokenStream:
    def __init__(self, pattern: str):
        self.files = [Path(p) for p in sorted(glob.glob(pattern))]
        if not self.files:
            raise FileNotFoundError(f"No files found for pattern: {pattern}")
        self.file_idx = 0
        self.tokens = load_data_shard(self.files[0])
        self.pos = 0

    def _advance_file(self) -> None:
        self.file_idx = (self.file_idx + 1) % len(self.files)
        self.tokens = load_data_shard(self.files[self.file_idx])
        self.pos = 0

    def take(self, n: int) -> Tensor:
        chunks: list[Tensor] = []
        remaining = n
        while remaining > 0:
            avail = self.tokens.numel() - self.pos
            if avail <= 0:
                self._advance_file()
                continue
            k = min(remaining, avail)
            chunks.append(self.tokens[self.pos : self.pos + k])
            self.pos += k
            remaining -= k
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)


class SyntheticTokenStream:
    def __init__(self, vocab_size: int, seed: int = 0):
        self.vocab_size = vocab_size
        self.rng = torch.Generator().manual_seed(seed)

    def take(self, n: int) -> Tensor:
        return torch.randint(0, self.vocab_size, (n,), generator=self.rng, dtype=torch.int64)


class DistributedTokenLoader:
    def __init__(
        self,
        stream: TokenStream | SyntheticTokenStream,
        rank: int,
        world_size: int,
        device: torch.device,
    ):
        self.stream = stream
        self.rank = rank
        self.world_size = world_size
        self.device = device

    def next_batch(self, global_tokens: int, seq_len: int, grad_accum_steps: int) -> tuple[Tensor, Tensor]:
        if global_tokens % (self.world_size * grad_accum_steps) != 0:
            raise ValueError("global_tokens must divide evenly across ranks and grad accumulation")
        local_tokens = global_tokens // (self.world_size * grad_accum_steps)
        if local_tokens % seq_len != 0:
            raise ValueError(f"local_tokens={local_tokens} must be divisible by seq_len={seq_len}")
        per_rank_span = local_tokens + 1
        chunk = self.stream.take(per_rank_span * self.world_size)
        start = self.rank * per_rank_span
        local = chunk[start : start + per_rank_span].to(dtype=torch.int64)
        x = local[:-1].reshape(-1, seq_len)
        y = local[1:].reshape(-1, seq_len)
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)


def train_pattern(data: DataConfig) -> str:
    return str(Path(data.data_path) / "fineweb_train_*.bin")


def val_pattern(data: DataConfig) -> str:
    return str(Path(data.data_path) / "fineweb_val_*.bin")


def load_validation_tokens(data: DataConfig, *, seed: int, min_tokens: int) -> Tensor:
    if data.synthetic_tokens:
        rng = torch.Generator().manual_seed(seed + 10_000)
        return torch.randint(0, data.vocab_size, (min_tokens,), generator=rng, dtype=torch.int64)
    files = [Path(p) for p in sorted(glob.glob(val_pattern(data)))]
    if not files:
        raise FileNotFoundError(f"No validation shards found for pattern: {val_pattern(data)}")
    return torch.cat([load_data_shard(file).to(dtype=torch.int64) for file in files])


def finite_validation_pair_batches(
    data: DataConfig,
    *,
    global_batch_tokens: int,
    seq_len: int,
    rank: int,
    world_size: int,
    device: torch.device,
    seed: int,
):
    if global_batch_tokens % world_size != 0:
        raise ValueError("global_batch_tokens must be divisible by world_size")
    local_batch_tokens = global_batch_tokens // world_size
    if local_batch_tokens % seq_len != 0:
        raise ValueError(f"local validation batch tokens={local_batch_tokens} must be divisible by seq_len={seq_len}")

    min_tokens = max(global_batch_tokens + 1, seq_len * world_size + 1)
    tokens = load_validation_tokens(data, seed=seed, min_tokens=min_tokens)
    if tokens.numel() < 2:
        return

    total_pairs = tokens.numel() - 1
    global_seq_pairs = seq_len * world_size
    usable_pairs = (total_pairs // global_seq_pairs) * global_seq_pairs
    if usable_pairs <= 0:
        return

    local_pairs = usable_pairs // world_size
    start = rank * local_pairs
    for offset in range(0, local_pairs, local_batch_tokens):
        n = min(local_batch_tokens, local_pairs - offset)
        prev_ids = tokens[start + offset : start + offset + n]
        target_ids = tokens[start + offset + 1 : start + offset + n + 1]
        yield (
            prev_ids.reshape(-1, seq_len).to(device, non_blocking=True),
            target_ids.reshape(-1, seq_len).to(device, non_blocking=True),
        )


def build_loader(
    data: DataConfig,
    *,
    split: str,
    rank: int,
    world_size: int,
    device: torch.device,
    seed: int,
) -> DistributedTokenLoader:
    if data.synthetic_tokens:
        split_offset = 0 if split == "train" else 10_000
        stream = SyntheticTokenStream(data.vocab_size, seed=seed + split_offset + rank)
    else:
        pattern = train_pattern(data) if split == "train" else val_pattern(data)
        stream = TokenStream(pattern)
    return DistributedTokenLoader(stream, rank, world_size, device)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_train_shards(data_path: str | Path) -> int:
    return len(list(Path(data_path).glob("fineweb_train_*.bin")))


def ensure_run_dir(path: str | Path) -> Path:
    run_dir = Path(path)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def local_rank_from_env() -> tuple[bool, int, int, int]:
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return distributed, rank, world_size, local_rank
