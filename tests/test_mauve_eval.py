from __future__ import annotations

import torch

from dlm.config import ExperimentConfig
from dlm.mauve_eval import compute_mauve_metric


def test_mauve_disabled_returns_empty_metrics():
    cfg = ExperimentConfig()
    assert compute_mauve_metric(None, None, cfg, torch.device("cpu"), rank=0) == {}


def test_mauve_skips_nonzero_rank():
    cfg = ExperimentConfig()
    cfg.mauve.enabled = True
    assert compute_mauve_metric(None, None, cfg, torch.device("cpu"), rank=1) == {}
