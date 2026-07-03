from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Any, Iterator
import warnings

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
        # Enable TF32 for fp32 matmuls / cuDNN. On Ampere+ (e.g. H100) this is a
        # large, essentially free speedup for the fp32 ops that remain outside
        # the bf16 autocast regions, with negligible accuracy impact.
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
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


def resolve_run_name(cfg: ExperimentConfig) -> str:
    if cfg.logging.run_name:
        return cfg.logging.run_name
    if cfg.train.run_dir:
        return Path(cfg.train.run_dir).name
    return "default"


def resolve_run_dir(cfg: ExperimentConfig) -> Path:
    if cfg.train.run_dir:
        return Path(cfg.train.run_dir)
    return Path(cfg.train.runs_dir) / resolve_run_name(cfg)


class JsonlLogger:
    def __init__(self, run_dir: str | Path, rank: int):
        self.rank = rank
        self.run_dir = ensure_run_dir(run_dir)
        self.path = self.run_dir / "log.jsonl"
        self.config_path = self.run_dir / "config.json"
        self._cfg: ExperimentConfig | None = None
        self._tb_writer = None
        self._wandb = None
        self._trackio = None
        self._clearml_task = None
        self._clearml_logger = None
        self._initialized = False

    def write_config(self, cfg: ExperimentConfig) -> None:
        if self.rank != 0:
            return
        self._cfg = cfg
        config = asdict_shallow(cfg)
        self.config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        self._init_backends(config)

    def _active_backends(self) -> set[str]:
        if self._cfg is None:
            return {"jsonl"}
        return {name.lower() for name in self._cfg.logging.backends}

    def _run_name(self) -> str:
        if self._cfg is None or self._cfg.logging.run_name is None:
            return self.run_dir.name
        return self._cfg.logging.run_name

    def _init_backends(self, config: dict[str, Any]) -> None:
        if self._initialized:
            return
        self._initialized = True
        backends = self._active_backends()
        supported = {"jsonl", "tensorboard", "wandb", "trackio", "clearml"}
        unknown = sorted(backends - supported)
        if unknown:
            warnings.warn(f"Unknown logging backends ignored: {unknown}")
        if self._cfg is None:
            return
        logging_cfg = self._cfg.logging
        if "tensorboard" in backends:
            try:
                from torch.utils.tensorboard import SummaryWriter

                tb_dir = logging_cfg.tensorboard_dir or str(self.run_dir / "tensorboard")
                self._tb_writer = SummaryWriter(log_dir=tb_dir)
                self._tb_writer.add_text("config/json", json.dumps(config, indent=2), global_step=0)
            except Exception as exc:
                warnings.warn(f"TensorBoard logging disabled: {exc}")
        if "wandb" in backends:
            try:
                import wandb

                init_kwargs: dict[str, Any] = {
                    "project": logging_cfg.project,
                    "name": self._run_name(),
                    "group": logging_cfg.group,
                    "config": config,
                    "tags": logging_cfg.tags or None,
                    "dir": str(self.run_dir),
                }
                if logging_cfg.wandb_entity is not None:
                    init_kwargs["entity"] = logging_cfg.wandb_entity
                if logging_cfg.wandb_mode is not None:
                    init_kwargs["mode"] = logging_cfg.wandb_mode
                self._wandb = wandb
                self._wandb.init(**{k: v for k, v in init_kwargs.items() if v is not None})
            except Exception as exc:
                warnings.warn(f"W&B logging disabled: {exc}")
        if "trackio" in backends:
            try:
                import trackio

                init_kwargs = {
                    "project": logging_cfg.project,
                    "name": self._run_name(),
                    "group": logging_cfg.group,
                    "config": config,
                    "tags": logging_cfg.tags or None,
                    "space_id": logging_cfg.trackio_space_id,
                    "auto_log_gpu": logging_cfg.trackio_auto_log_gpu,
                }
                self._trackio = trackio
                self._trackio.init(**{k: v for k, v in init_kwargs.items() if v is not None})
            except Exception as exc:
                warnings.warn(f"Trackio logging disabled: {exc}")
        if "clearml" in backends:
            try:
                from clearml import Task

                project_name = logging_cfg.project
                task_name = self._run_name()
                self._clearml_task = Task.init(project_name=project_name, task_name=task_name)
                self._clearml_task.connect(config)
                self._clearml_logger = self._clearml_task.get_logger()
            except Exception as exc:
                warnings.warn(f"ClearML logging disabled: {exc}")

    @staticmethod
    def _numeric_metrics(event: dict[str, Any]) -> dict[str, float]:
        metrics = {}
        for key, value in event.items():
            if key in {"step", "time"}:
                continue
            if isinstance(value, bool):
                continue
            if isinstance(value, int | float) and value is not None:
                metrics[key] = float(value)
        return metrics

    @staticmethod
    def _step(event: dict[str, Any]) -> int | None:
        step = event.get("step")
        return int(step) if isinstance(step, int) else None

    def _log_tensorboard(self, event: dict[str, Any]) -> None:
        if self._tb_writer is None:
            return
        step = self._step(event) or 0
        prefix = str(event.get("event", "metrics"))
        for key, value in self._numeric_metrics(event).items():
            self._tb_writer.add_scalar(f"{prefix}/{key}", value, global_step=step)
        for key, value in event.items():
            if key in {"event", "step", "time"} or isinstance(value, int | float | bool) or value is None:
                continue
            self._tb_writer.add_text(f"{prefix}/{key}", str(value), global_step=step)

    def _log_wandb(self, event: dict[str, Any]) -> None:
        if self._wandb is None:
            return
        payload = {k: v for k, v in event.items() if k not in {"time"}}
        self._wandb.log(payload, step=self._step(event))

    def _log_trackio(self, event: dict[str, Any]) -> None:
        if self._trackio is None:
            return
        payload = {k: v for k, v in event.items() if k not in {"time"}}
        self._trackio.log(payload, step=self._step(event))

    def _log_clearml(self, event: dict[str, Any]) -> None:
        if self._clearml_logger is None:
            return
        iteration = self._step(event) or 0
        title = str(event.get("event", "metrics"))
        for key, value in self._numeric_metrics(event).items():
            self._clearml_logger.report_scalar(title=title, series=key, value=value, iteration=iteration)

    def log(self, event: dict[str, Any], console: bool = True) -> None:
        if self.rank != 0:
            return
        event = dict(event)
        event.setdefault("time", time.time())
        backends = self._active_backends()
        if "jsonl" in backends:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, sort_keys=True) + "\n")
        self._log_tensorboard(event)
        self._log_wandb(event)
        self._log_trackio(event)
        self._log_clearml(event)
        if console:
            msg = " ".join(f"{k}:{v}" for k, v in event.items() if k != "time")
            print(msg, flush=True)

    def close(self) -> None:
        if self.rank != 0:
            return
        if self._tb_writer is not None:
            self._tb_writer.flush()
            self._tb_writer.close()
            self._tb_writer = None
        if self._wandb is not None:
            self._wandb.finish()
            self._wandb = None
        if self._trackio is not None:
            self._trackio.finish()
            self._trackio = None
        if self._clearml_task is not None:
            self._clearml_task.close()
            self._clearml_task = None
            self._clearml_logger = None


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


def save_limited_checkpoint(
    payload: dict[str, Any],
    *,
    run_dir: str | Path,
    prefix: str,
    step: int,
    save_total_limit: int | None,
) -> Path:
    if save_total_limit is not None and save_total_limit < 1:
        raise ValueError("save_total_limit must be a positive integer or null")
    ckpt_dir = ensure_run_dir(Path(run_dir) / "ckpt")
    path = ckpt_dir / f"{prefix}_step_{step:08d}.pt"
    torch.save(payload, path)
    if save_total_limit is None:
        return path
    checkpoints = sorted(ckpt_dir.glob(f"{prefix}_step_*.pt"))
    for stale in checkpoints[:-save_total_limit]:
        stale.unlink()
    return path
