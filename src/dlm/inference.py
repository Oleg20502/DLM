from __future__ import annotations

import torch
from torch import Tensor

from dlm.config import InferenceConfig, LossConfig
from dlm.losses import prediction_to_x0
from dlm.tae import TokenAutoencoder
from dlm.velocity import VelocityModel


def ode_time_grid(steps: int, power: float = 1.0) -> tuple[float, ...]:
    """Return t_i=(i/steps)**power, including both flow endpoints."""
    steps = max(steps, 1)
    return tuple((i / steps) ** power for i in range(steps + 1))


@torch.no_grad()
def integrate_next_latent(
    model: VelocityModel,
    context_latents: Tensor,
    cfg: InferenceConfig,
    loss_cfg: LossConfig,
    generator: torch.Generator | None = None,
) -> Tensor:
    bsz, seq_len, latent_dim = context_latents.shape
    x = torch.randn((bsz, 1, latent_dim), device=context_latents.device, dtype=context_latents.dtype, generator=generator)

    def velocity_at(x_curr: Tensor, t_value: float) -> Tensor:
        full_target = torch.cat([torch.zeros_like(context_latents), x_curr], dim=1)
        full_context = torch.cat([context_latents, torch.zeros_like(x_curr)], dim=1)
        t = torch.full((bsz, seq_len + 1), t_value, device=x_curr.device, dtype=x_curr.dtype)
        pred = model(full_target, full_context, t)[:, -1:, :]
        if loss_cfg.parameterization == "velocity":
            return pred
        t_last = t[:, -1:]
        x0 = prediction_to_x0(pred, x_curr, t_last, loss_cfg.parameterization)
        if cfg.x0_velocity_scale:
            # Mathematically-correct FM velocity: v = (x0 - x_t) / (1 - t).
            # The denominator is singular as t->1 (and midpoint/rk4 evaluate at
            # exactly t=1.0), so clamp it away from zero.
            denom = (1.0 - t_last).clamp_min(cfg.x0_velocity_eps).unsqueeze(-1)
            return (x0 - x_curr) / denom
        return x0 - x_curr


    steps = max(cfg.ode_steps, 1)
    time_grid = ode_time_grid(steps, cfg.time_grid_power)
    for i in range(steps):
        t0 = time_grid[i]
        t1 = time_grid[i + 1]
        dt = t1 - t0
        if cfg.ode_method == "euler":
            x = x + dt * velocity_at(x, t0)
        elif cfg.ode_method == "midpoint":
            k1 = velocity_at(x, t0)
            x = x + dt * velocity_at(x + 0.5 * dt * k1, t0 + 0.5 * dt)
        elif cfg.ode_method == "rk4":
            k1 = velocity_at(x, t0)
            k2 = velocity_at(x + 0.5 * dt * k1, t0 + 0.5 * dt)
            k3 = velocity_at(x + 0.5 * dt * k2, t0 + 0.5 * dt)
            k4 = velocity_at(x + dt * k3, t1)
            x = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        else:
            raise ValueError(f"unknown ode_method {cfg.ode_method!r}")
    return x


@torch.no_grad()
def sample_tokens(
    tae: TokenAutoencoder,
    model: VelocityModel,
    prompt_ids: Tensor,
    inference_cfg: InferenceConfig,
    loss_cfg: LossConfig,
) -> Tensor:
    generator = torch.Generator(device=prompt_ids.device).manual_seed(inference_cfg.seed)
    out = prompt_ids
    for _ in range(inference_cfg.max_new_tokens):
        latents = tae.encode(out)
        next_latent = integrate_next_latent(model, latents, inference_cfg, loss_cfg, generator)
        if inference_cfg.renormalize_latent:
            # Project the ODE-integrated latent back onto the training sphere
            # (radius sqrt(latent_dim)); a no-op when the TAE was not trained
            # with normalized latents.
            next_latent = tae._maybe_normalize_latents(next_latent)
        logits = tae.decode(next_latent)[:, -1, :]

        if inference_cfg.temperature <= 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(logits.float() / inference_cfg.temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)
        out = torch.cat([out, next_id], dim=1)
    return out
