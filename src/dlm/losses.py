from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from dlm.config import LossConfig


def flow_targets(x: Tensor, eps: Tensor, parameterization: str) -> Tensor:
    if parameterization == "velocity":
        return x - eps
    if parameterization == "x0":
        return x
    if parameterization == "noise":
        return eps
    raise ValueError(f"unknown parameterization {parameterization!r}")


def prediction_to_x0(pred: Tensor, x_t: Tensor, t: Tensor, parameterization: str) -> Tensor:
    if parameterization == "x0":
        return pred
    if parameterization == "noise":
        return (x_t - (1 - t).unsqueeze(-1) * pred) / t.clamp_min(1e-4).unsqueeze(-1)
    if parameterization == "velocity":
        # x_t = t*x + (1-t)*eps and v = x-eps, so x = x_t + (1-t)*v.
        return x_t + (1 - t).unsqueeze(-1) * pred
    raise ValueError(f"unknown parameterization {parameterization!r}")


def sample_flow_batch(x: Tensor, cfg: LossConfig) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    t = torch.rand(x.shape[:2], device=x.device, dtype=x.dtype)
    eps = torch.randn_like(x)
    clean = x.detach() if cfg.stopgrad_noised_latent else x
    x_t = t.unsqueeze(-1) * clean + (1 - t).unsqueeze(-1) * eps
    target = flow_targets(x, eps, cfg.parameterization)
    return x_t, t, eps, target


def fm_mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    return F.mse_loss(pred.float(), target.float())
