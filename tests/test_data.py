from __future__ import annotations

import torch

from dlm.config import DataConfig
from dlm.data import (
    DistributedTokenLoader,
    ShardedTokenReader,
    TokenStream,
    finite_validation_pair_batches,
    load_data_shard,
    read_shard_token_range,
    shard_token_count,
    write_synthetic_shard,
)


def test_synthetic_shard_roundtrip(tmp_path):
    path = tmp_path / "fineweb_train_000000.bin"
    tokens = torch.arange(128, dtype=torch.int64)
    write_synthetic_shard(path, tokens)
    loaded = load_data_shard(path)
    assert loaded.dtype == torch.uint16
    assert loaded.tolist() == tokens.tolist()
    assert shard_token_count(path) == 128
    assert read_shard_token_range(path, 3, 5).tolist() == [3, 4, 5, 6, 7]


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


def test_finite_validation_pair_batches_use_true_previous_tokens(tmp_path):
    write_synthetic_shard(tmp_path / "fineweb_val_000000.bin", torch.arange(25, dtype=torch.int64))
    cfg = DataConfig(data_path=str(tmp_path), vocab_size=32, seq_len=4)
    batches = list(
        finite_validation_pair_batches(
            cfg,
            global_batch_tokens=8,
            seq_len=4,
            rank=0,
            world_size=1,
            device=torch.device("cpu"),
            seed=0,
        )
    )
    prev = torch.cat([p.flatten() for p, _ in batches])
    target = torch.cat([t.flatten() for _, t in batches])
    assert prev.tolist() == list(range(24))
    assert target.tolist() == list(range(1, 25))


def test_finite_validation_pair_batches_partition_evenly_across_ranks(tmp_path):
    write_synthetic_shard(tmp_path / "fineweb_val_000000.bin", torch.arange(33, dtype=torch.int64))
    cfg = DataConfig(data_path=str(tmp_path), vocab_size=64, seq_len=4)
    rank_pairs = []
    for rank in range(2):
        batches = list(
            finite_validation_pair_batches(
                cfg,
                global_batch_tokens=8,
                seq_len=4,
                rank=rank,
                world_size=2,
                device=torch.device("cpu"),
                seed=0,
            )
        )
        rank_pairs.append(torch.cat([t.flatten() for _, t in batches]).tolist())
    assert rank_pairs[0] == list(range(1, 17))
    assert rank_pairs[1] == list(range(17, 33))


def test_sharded_token_reader_streams_ranges_across_shards(tmp_path):
    write_synthetic_shard(tmp_path / "fineweb_val_000000.bin", torch.arange(0, 10, dtype=torch.int64))
    write_synthetic_shard(tmp_path / "fineweb_val_000001.bin", torch.arange(10, 22, dtype=torch.int64))
    reader = ShardedTokenReader(str(tmp_path / "fineweb_val_*.bin"))
    assert reader.total_tokens == 22
    assert reader.read(8, 6).tolist() == [8, 9, 10, 11, 12, 13]


def test_finite_validation_pair_batches_cross_shard_boundary(tmp_path):
    write_synthetic_shard(tmp_path / "fineweb_val_000000.bin", torch.arange(0, 10, dtype=torch.int64))
    write_synthetic_shard(tmp_path / "fineweb_val_000001.bin", torch.arange(10, 26, dtype=torch.int64))
    cfg = DataConfig(data_path=str(tmp_path), vocab_size=32, seq_len=4)
    batches = list(
        finite_validation_pair_batches(
            cfg,
            global_batch_tokens=8,
            seq_len=4,
            rank=0,
            world_size=1,
            device=torch.device("cpu"),
            seed=0,
        )
    )
    prev = torch.cat([p.flatten() for p, _ in batches])
    target = torch.cat([t.flatten() for _, t in batches])
    assert prev.tolist() == list(range(24))
    assert target.tolist() == list(range(1, 25))
