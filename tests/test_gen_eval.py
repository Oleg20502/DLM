from __future__ import annotations

import math
import sys
import types
import warnings

import torch

from dlm.config import ExperimentConfig
from dlm.gen_eval import compute_generation_metrics, reference_lm_perplexity, unigram_entropy
import dlm.gen_eval as gen_eval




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


class _FakeGPT2Tokenizer:
    """Minimal tokenizer mimicking GPT-2: no pad token until one is assigned.

    Reproduces the transformers behaviour that raised
    "Asking to pad but the tokenizer does not have a padding token" whenever
    ``padding=True`` is requested while ``pad_token_id`` is None.
    """

    def __init__(self):
        self.vocab_size = 16
        self.eos_token = "<eos>"
        self.eos_token_id = self.vocab_size - 1
        self._pad_token = None
        self.pad_token_id = None

    @property
    def pad_token(self):
        return self._pad_token

    @pad_token.setter
    def pad_token(self, value):
        self._pad_token = value
        # Mirror transformers: setting eos as pad also sets pad_token_id.
        self.pad_token_id = self.eos_token_id if value == self.eos_token else 0

    def _encode(self, text):
        # Deterministic word->id mapping inside the fake vocab.
        return [(abs(hash(w)) % (self.vocab_size - 1)) + 0 for w in text.split()] or [1]

    def __call__(self, batch, return_tensors=None, padding=False, truncation=False, max_length=None):
        if padding and self.pad_token_id is None:
            raise ValueError(
                "Asking to pad but the tokenizer does not have a padding token. "
                "Please select a token to use as `pad_token`."
            )
        seqs = [self._encode(t) for t in batch]
        if truncation and max_length:
            seqs = [s[:max_length] for s in seqs]
        longest = max(len(s) for s in seqs)
        input_ids, attn = [], []
        for s in seqs:
            pad = longest - len(s)
            input_ids.append(s + [self.pad_token_id] * pad)
            attn.append([1] * len(s) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


class _FakeConfig:
    def __init__(self):
        self.pad_token_id = None


class _FakeModelOutput:
    def __init__(self, logits):
        self.logits = logits


class _FakeCausalLM:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.config = _FakeConfig()

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask=None):
        b, t = input_ids.shape
        # Uniform logits -> finite, well-defined per-token NLL = log(vocab_size).
        return _FakeModelOutput(torch.zeros(b, t, self.vocab_size))


def _install_fake_transformers(monkeypatch):
    tok = _FakeGPT2Tokenizer()
    model = _FakeCausalLM(tok.vocab_size)
    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name: tok)
    fake.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda name: model)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    gen_eval._REFERENCE_LM_CACHE.clear()
    return tok, model


def test_reference_lm_perplexity_handles_missing_pad_token(monkeypatch):
    tok, model = _install_fake_transformers(monkeypatch)
    # Variable-length texts force padding within the batch, which previously
    # crashed because GPT-2 has no pad token.
    texts = ["a b c d e", "short", "a medium length one here"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any Gen.PPL warning would fail the test
        out = reference_lm_perplexity(
            texts,
            model_name="fake-gpt2",
            device=torch.device("cpu"),
            batch_size=3,
            max_length=32,
        )
    # Pad token was assigned on both tokenizer and model config.
    assert tok.pad_token_id == tok.eos_token_id
    assert model.config.pad_token_id == tok.eos_token_id
    # Uniform logits => per-token NLL == log(vocab_size), masking pad positions.
    assert out["val_gen_ppl_samples"] == 3
    assert math.isclose(out["val_gen_ppl_nll"], math.log(tok.vocab_size), rel_tol=1e-6)
    assert math.isclose(out["val_gen_ppl"], float(tok.vocab_size), rel_tol=1e-6)
