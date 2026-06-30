from __future__ import annotations

import torch

from dlm.config import ExperimentConfig
from dlm.tae import build_tae
from dlm.train_flow import fm_target_latents, update_ema, use_ema_target


def _cfg(**loss_overrides) -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.data.vocab_size = 16
    cfg.tae.variant = "linear"
    cfg.tae.latent_dim = 8
    cfg.tae.noise_regime = "noise_augmentation"
    cfg.tae.sigma_encoder = 0.0
    cfg.loss.end_to_end = True
    cfg.loss.ema_encoder_target = True
    cfg.loss.ema_decay = 0.9
    for k, v in loss_overrides.items():
        setattr(cfg.loss, k, v)
    return cfg


def _build_taes(cfg):
    tae = build_tae(cfg.tae, cfg.data.vocab_size)
    ema_tae = build_tae(cfg.tae, cfg.data.vocab_size)
    ema_tae.load_state_dict(tae.state_dict())
    for p in ema_tae.parameters():
        p.requires_grad_(False)
    return tae, ema_tae


def test_use_ema_target_requires_end_to_end():
    cfg = _cfg()
    assert use_ema_target(cfg) is True
    cfg.loss.end_to_end = False
    assert use_ema_target(cfg) is False
    cfg.loss.end_to_end = True
    cfg.loss.ema_encoder_target = False
    assert use_ema_target(cfg) is False


def test_update_ema_moves_towards_online():
    cfg = _cfg(ema_decay=0.9)
    tae, ema_tae = _build_taes(cfg)
    # Perturb the online encoder so the two diverge.
    with torch.no_grad():
        for p in tae.parameters():
            p.add_(torch.ones_like(p))
    online_named = dict(tae.named_parameters())
    pre = {name: p.detach().clone() for name, p in ema_tae.named_parameters()}

    update_ema(ema_tae, tae, cfg.loss.ema_decay)

    for name, p in ema_tae.named_parameters():
        expected = 0.9 * pre[name] + 0.1 * online_named[name].detach()
        assert torch.allclose(p, expected, atol=1e-6)


def test_fm_target_latents_blocks_encoder_gradient_when_ema():
    cfg = _cfg()
    tae, ema_tae = _build_taes(cfg)
    ids = torch.randint(0, cfg.data.vocab_size, (2, 4))

    latents = fm_target_latents(tae, ema_tae, ids, cfg, training=True)
    # EMA latents are detached: no graph, so no gradient can reach the online encoder.
    assert latents.requires_grad is False
    assert latents.grad_fn is None
    for p in tae.parameters():
        assert p.grad is None



def test_fm_target_latents_allows_encoder_gradient_without_ema():
    cfg = _cfg()
    tae, _ = _build_taes(cfg)
    ids = torch.randint(0, cfg.data.vocab_size, (2, 4))

    latents = fm_target_latents(tae, None, ids, cfg, training=True)
    assert latents.requires_grad is True
    latents.float().sum().backward()
    grads = [p.grad for p in tae.parameters() if p.grad is not None]
    assert len(grads) > 0
