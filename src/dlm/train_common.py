from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from dlm.config import ExperimentConfig, asdict_shallow
from dlm.data import ensure_run_dir, local_rank_from_env, seed_everything
from dlm.tokenizer import build_sentencepiece_luts, load_sentencepiece


def setup_runtime(cfg: ExperimentConfig) -> tuple[torch.device, bool, int, int, int]:
    seed_everything(cfg.train.seed)
    distributed, rank, world_size, local_rank = local_rank_from_env()
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        if distributed:
            dist.init_process_group(backend="nccl", device_id=device)
    else:
        device = torch.device("cpu")
        if distributed:
            dist.init_process_group(backend="gloo")
    if distributed:
        dist.barrier()
    return device, distributed, rank, world_size, local_rank


def teardown_runtime(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def maybe_wrap_ddp(model: nn.Module, distributed: bool, device: torch.device, local_rank: int) -> nn.Module:
    if not distributed:
        return model
    if device.type == "cuda":
        return DDP(model, device_ids=[local_rank], broadcast_buffers=False)
    return DDP(model)


def maybe_compile(model: nn.Module, enabled: bool, device: torch.device) -> nn.Module:
    if enabled and device.type == "cuda":
        return torch.compile(model)
    return model


def autocast_context(device: torch.device, precision: str) -> Iterator[None]:
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.type == "cuda" and precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def grad_scaler_for(device: torch.device, precision: str) -> torch.cuda.amp.GradScaler:
    return torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and precision == "fp16")


class JsonlLogger:
    def __init__(self, run_dir: str | Path, rank: int):
        self.rank = rank
        self.run_dir = ensure_run_dir(run_dir)
        self.path = self.run_dir / "log.jsonl"
        self.config_path = self.run_dir / "config.json"

    def write_config(self, cfg: ExperimentConfig) -> None:
        if self.rank == 0:
            self.config_path.write_text(json.dumps(asdict_shallow(cfg), indent=2), encoding="utf-8")

    def log(self, event: dict[str, Any], console: bool = True) -> None:
        if self.rank != 0:
            return
        event = dict(event)
        event.setdefault("time", time.time())
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, sort_keys=True) + "\n")
        if console:
            msg = " ".join(f"{k}:{v}" for k, v in event.items() if k != "time")
            print(msg, flush=True)


def build_bpb_luts(cfg: ExperimentConfig, device: torch.device):
    if cfg.data.synthetic_tokens or not cfg.data.tokenizer_path:
        return None
    path = Path(cfg.data.tokenizer_path)
    if not path.is_file():
        return None
    sp = load_sentencepiece(path)
    if int(sp.vocab_size()) != cfg.data.vocab_size:
        raise ValueError(f"config vocab_size={cfg.data.vocab_size} does not match tokenizer={sp.vocab_size()}")
    return build_sentencepiece_luts(sp, cfg.data.vocab_size, device)


def optimizer_for(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def set_lr(optimizer: torch.optim.Optimizer, base_lr: float, step: int, total_steps: int, warmup: int) -> float:
    if warmup > 0 and step < warmup:
        scale = (step + 1) / warmup
    else:
        progress = (step - warmup) / max(total_steps - warmup, 1)
        scale = max(0.1, 1.0 - progress)
    lr = base_lr * scale
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def sync_scalar(value: torch.Tensor, distributed: bool) -> torch.Tensor:
    if distributed:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value = value / dist.get_world_size()
    return value


def sum_across_ranks(value: torch.Tensor, distributed: bool) -> torch.Tensor:
    if distributed:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value
