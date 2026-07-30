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


def sample_flow_batch(
    x: Tensor,
    cfg: LossConfig,
    *,
    time_sampling_power: float | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sample a flow batch, optionally overriding the configured t power."""
    power = cfg.time_sampling_power if time_sampling_power is None else time_sampling_power
    t = torch.rand(x.shape[:2], device=x.device, dtype=x.dtype).pow(power)
    eps = torch.randn_like(x)
    clean = x.detach() if cfg.stopgrad_noised_latent else x
    x_t = t.unsqueeze(-1) * clean + (1 - t).unsqueeze(-1) * eps
    target = flow_targets(x, eps, cfg.parameterization)
    return x_t, t, eps, target


def fm_mse_loss(
    pred: Tensor,
    target: Tensor,
    *,
    t: Tensor | None = None,
    velocity_loss_weighting: bool = False,
) -> Tensor:
    squared_error = (pred.float() - target.float()).square()
    if velocity_loss_weighting:
        if t is None:
            raise ValueError("t is required when velocity_loss_weighting is enabled")
        squared_error = squared_error * (1.0 - t.float()).square().unsqueeze(-1)
    return squared_error.mean()


def vicreg_loss(
    latents: Tensor,
    *,
    var_coeff: float = 1.0,
    cov_coeff: float = 1.0,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> Tensor:
    """D3: VICReg-style anti-collapse regularizer on a batch of latents.

    - Variance term: a per-dimension hinge ``relu(gamma - std_j)`` that keeps
      every latent coordinate spread across the batch (prevents dimensional
      collapse / rank reduction).
    - Covariance term: penalizes squared off-diagonal covariances to decorrelate
      latent dimensions (reduces anisotropy / redundancy).

    Returns ``var_coeff * var_loss + cov_coeff * cov_loss``.
    """
    z = latents.reshape(-1, latents.shape[-1]).float()
    n, d = z.shape
    if n < 2:
        return z.new_zeros(())
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(gamma - std).mean()
    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.t() @ z_centered) / (n - 1)
    off_diag = cov - torch.diag(torch.diagonal(cov))
    cov_loss = off_diag.pow(2).sum() / d
    return var_coeff * var_loss + cov_coeff * cov_loss

