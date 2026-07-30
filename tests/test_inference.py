from __future__ import annotations

import torch

from dlm.config import FlowModelConfig, InferenceConfig, LossConfig, TAEConfig
from dlm.inference import integrate_next_latent, ode_time_grid, sample_tokens
from dlm.tae import build_tae
from dlm.velocity import build_velocity_model


def test_basic_latent_ode_sampling_runs():
    tae = build_tae(TAEConfig(variant="mlp", latent_dim=8, hidden_dim=16, num_layers=2), vocab_size=16)
    model = build_velocity_model(
        FlowModelConfig(
            variant="target_mixing",
            latent_dim=8,
            model_dim=16,
            num_layers=1,
            num_heads=4,
            mlp_mult=2,
            time_dim=16,
        )
    )
    prompt = torch.zeros((1, 1), dtype=torch.long)
    out = sample_tokens(
        tae,
        model,
        prompt,
        InferenceConfig(ode_method="euler", ode_steps=2, temperature=0.0, max_new_tokens=3),
        LossConfig(parameterization="velocity"),
    )
    assert out.shape == (1, 4)


def test_powered_ode_grid_biases_model_evaluations_toward_zero():
    class RecordingVelocity(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.times = []

        def forward(self, x_t, context_latents, t):
            self.times.append(float(t[0, -1]))
            return torch.zeros_like(x_t)

    model = RecordingVelocity()
    context = torch.zeros(1, 2, 1)
    cfg = InferenceConfig(ode_method="euler", ode_steps=4, time_grid_power=2.0)

    integrate_next_latent(model, context, cfg, LossConfig(parameterization="velocity"))

    assert ode_time_grid(4, 2.0) == (0.0, 0.0625, 0.25, 0.5625, 1.0)
    assert model.times == [0.0, 0.0625, 0.25, 0.5625]
