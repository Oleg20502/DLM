from __future__ import annotations

import math

import torch

from dlm.config import ExperimentConfig
from dlm.gen_eval import compute_generation_metrics, unigram_entropy


def test_unigram_entropy_uniform_is_log_n():
    # Four distinct tokens, each appearing once -> entropy = log(4).
    entropy, total, unique = unigram_entropy([[0, 1, 2, 3]])
    assert total == 4
    assert unique == 4
    assert math.isclose(entropy, math.log(4), rel_tol=1e-6)


def test_unigram_entropy_single_token_is_zero():
    entropy, total, unique = unigram_entropy([[7, 7, 7, 7]])
    assert total == 4
    assert unique == 1
    assert math.isclose(entropy, 0.0, abs_tol=1e-9)


def test_unigram_entropy_empty():
    entropy, total, unique = unigram_entropy([])
    assert (entropy, total, unique) == (0.0, 0, 0)


def test_generation_metrics_disabled_returns_empty():
    cfg = ExperimentConfig()
    assert compute_generation_metrics(None, None, cfg, torch.device("cpu"), rank=0) == {}


def test_generation_metrics_skips_nonzero_rank():
    cfg = ExperimentConfig()
    cfg.gen_eval.enabled = True
    cfg.mauve.enabled = True
    assert compute_generation_metrics(None, None, cfg, torch.device("cpu"), rank=1) == {}
