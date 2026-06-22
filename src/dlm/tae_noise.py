from __future__ import annotations

from dlm.config import ExperimentConfig


def reconstruction_sigma(cfg: ExperimentConfig, *, training: bool) -> float:
    if cfg.tae.noise_regime == "probabilistic":
        return cfg.tae.sigma_encoder
    if cfg.tae.noise_regime == "noise_augmentation":
        return cfg.tae.sigma_encoder if training else 0.0
    raise AssertionError("tae.noise_regime should be validated at startup")
