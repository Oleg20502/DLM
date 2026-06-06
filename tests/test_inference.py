from __future__ import annotations

import torch

from dlm.config import FlowModelConfig, InferenceConfig, LossConfig, TAEConfig
from dlm.inference import sample_tokens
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
