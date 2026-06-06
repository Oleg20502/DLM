from __future__ import annotations

import torch

from dlm.data import DistributedTokenLoader, TokenStream, load_data_shard, write_synthetic_shard


def test_synthetic_shard_roundtrip(tmp_path):
    path = tmp_path / "fineweb_train_000000.bin"
    tokens = torch.arange(128, dtype=torch.int64)
    write_synthetic_shard(path, tokens)
    loaded = load_data_shard(path)
    assert loaded.dtype == torch.uint16
    assert loaded.tolist() == tokens.tolist()


def test_distributed_loader_slices_disjoint_rank_spans(tmp_path):
    path = tmp_path / "fineweb_train_000000.bin"
    write_synthetic_shard(path, torch.arange(100, dtype=torch.int64))
    stream0 = TokenStream(str(tmp_path / "fineweb_train_*.bin"))
    stream1 = TokenStream(str(tmp_path / "fineweb_train_*.bin"))
    loader0 = DistributedTokenLoader(stream0, rank=0, world_size=2, device=torch.device("cpu"))
    loader1 = DistributedTokenLoader(stream1, rank=1, world_size=2, device=torch.device("cpu"))
    x0, y0 = loader0.next_batch(global_tokens=16, seq_len=4, grad_accum_steps=1)
    x1, y1 = loader1.next_batch(global_tokens=16, seq_len=4, grad_accum_steps=1)
    assert x0.flatten().tolist() == list(range(0, 8))
    assert y0.flatten().tolist() == list(range(1, 9))
    assert x1.flatten().tolist() == list(range(9, 17))
    assert y1.flatten().tolist() == list(range(10, 18))
