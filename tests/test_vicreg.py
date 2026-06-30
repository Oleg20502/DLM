from __future__ import annotations

import torch

from dlm.config import ExperimentConfig
from dlm.losses import vicreg_loss
from dlm.tae import build_tae
from dlm.train_flow import flow_step, use_vicreg
from dlm.velocity import build_velocity_model


def test_use_vicreg_requires_end_to_end_and_weight():
    cfg = ExperimentConfig()
    cfg.loss.end_to_end = True
    cfg.loss.vicreg_weight = 0.1
    assert use_vicreg(cfg) is True
    cfg.loss.vicreg_weight = 0.0
    assert use_vicreg(cfg) is False
    cfg.loss.vicreg_weight = 0.1
    cfg.loss.end_to_end = False
    assert use_vicreg(cfg) is False


def test_vicreg_penalizes_collapse_more_than_spread():
    torch.manual_seed(0)
    n, d = 64, 8
    # Collapsed latents: every row nearly identical -> low variance, high penalty.
    collapsed = torch.zeros(n, d) + 0.001 * torch.randn(n, d)
    # Spread, decorrelated latents: unit-ish variance per dim, near-zero covariance.
    spread = torch.randn(n, d)
    loss_collapsed = vicreg_loss(collapsed, gamma=1.0)
    loss_spread = vicreg_loss(spread, gamma=1.0)
    assert loss_collapsed > loss_spread
    # A fully spread batch with std ~1 should have a small variance-hinge loss.
    assert loss_spread < 0.5


def test_vicreg_is_zero_with_singleton_batch():
    z = torch.randn(1, 8)
    assert float(vicreg_loss(z)) == 0.0


def _tiny_cfg() -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.data.vocab_size = 16
    cfg.tae.variant = "linear"
    cfg.tae.latent_dim = 8
    cfg.tae.normalize_latent = True
    cfg.tae.noise_regime = "noise_augmentation"
    cfg.tae.sigma_encoder = 0.0
    cfg.flow_model.variant = "target_mixing"
    cfg.flow_model.latent_dim = 8
    cfg.flow_model.model_dim = 16
    cfg.flow_model.num_layers = 2
    cfg.flow_model.num_heads = 2
    cfg.flow_model.mlp_mult = 2
    cfg.flow_model.time_dim = 16
    cfg.loss.end_to_end = True
    cfg.loss.reconstruction_weight = 1.0
    cfg.loss.vicreg_weight = 0.1
    return cfg


def test_flow_step_reports_vicreg_and_backpropagates():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    tae = build_tae(cfg.tae, cfg.data.vocab_size)
    model = build_velocity_model(cfg.flow_model)
    ids = torch.randint(0, cfg.data.vocab_size, (2, 4))

    loss, metrics = flow_step(tae, model, ids, cfg)
    assert "vicreg" in metrics
    assert metrics["vicreg"] >= 0.0

    loss.backward()
    # VICReg supervises the online encoder, so encoder params must get gradient.
    enc_grads = [p.grad for p in tae.encoder.parameters() if p.grad is not None]
    assert len(enc_grads) > 0
