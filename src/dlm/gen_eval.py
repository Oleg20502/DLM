"""Generation-quality eval metrics for the flow language model.

These metrics are computed on model-generated continuations during validation:

* **Generative perplexity (Gen. PPL)** -- a.k.a. *Reference-LM perplexity*: the
  perplexity of the generated text under a frozen, much larger pretrained LM
  (GPT-2 Large by default). Lower is more fluent.
* **Unigram entropy** -- the Shannon entropy (in nats) of the empirical unigram
  distribution over the generated tokens. A cheap diversity estimate; higher
  means the model spreads probability over more distinct tokens (less
  degenerate/repetitive).

Generation itself is shared with the MAUVE evaluation via
:func:`dlm.mauve_eval.build_mauve_texts`, so enabling several metrics only costs
a single generation pass per validation step.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from typing import Iterable

import torch

from dlm.config import ExperimentConfig
from dlm.mauve_eval import build_mauve_texts, score_mauve
from dlm.tae import TokenAutoencoder
from dlm.velocity import VelocityModel

# Lazy cache for the reference LM so it is loaded at most once per process.
_REFERENCE_LM_CACHE: dict[tuple[str, str], tuple[object, object]] = {}


def unigram_entropy(token_lists: Iterable[Iterable[int]]) -> tuple[float, int, int]:
    """Shannon entropy (nats) of the empirical unigram token distribution.

    Returns ``(entropy_nats, num_tokens, num_unique_tokens)``.
    """
    counts: Counter[int] = Counter()
    for tokens in token_lists:
        counts.update(int(t) for t in tokens)
    total = sum(counts.values())
    if total == 0:
        return 0.0, 0, 0
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log(p)
    return entropy, total, len(counts)


def _resolve_ppl_device(device_id: int, fallback: torch.device) -> torch.device:
    if device_id is not None and device_id >= 0:
        return torch.device(f"cuda:{device_id}")
    return fallback


def _load_reference_lm(model_name: str, device: torch.device):
    key = (model_name, str(device))
    if key in _REFERENCE_LM_CACHE:
        return _REFERENCE_LM_CACHE[key]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.to(device)
    model.eval()
    _REFERENCE_LM_CACHE[key] = (tokenizer, model)
    return tokenizer, model


@torch.no_grad()
def reference_lm_perplexity(
    texts: list[str],
    *,
    model_name: str,
    device: torch.device,
    batch_size: int = 8,
    max_length: int = 256,
) -> dict[str, float | int | None]:
    """Token-weighted generative perplexity of ``texts`` under a reference LM.

    The perplexity is ``exp(sum(nll) / sum(tokens))`` aggregated over the whole
    set of generated texts (corpus-level), which is more stable than averaging
    per-sentence perplexities.
    """
    texts = [t for t in texts if t and t.strip()]
    if not texts:
        return {"val_gen_ppl": None, "val_gen_ppl_samples": 0}

    try:
        tokenizer, model = _load_reference_lm(model_name, device)
    except Exception as exc:  # pragma: no cover - depends on optional deps/network
        warnings.warn(f"Gen. PPL disabled because reference LM '{model_name}' is unavailable: {exc}")
        return {"val_gen_ppl": None}

    total_nll = 0.0
    total_tokens = 0
    try:
        for start in range(0, len(texts), max(batch_size, 1)):
            batch = texts[start : start + max(batch_size, 1)]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            if input_ids.size(1) < 2:
                continue
            logits = model(input_ids=input_ids, attention_mask=attn).logits
            # Standard shift for autoregressive LM loss.
            shift_logits = logits[:, :-1, :].float()
            shift_labels = input_ids[:, 1:]
            shift_mask = attn[:, 1:].float()
            token_nll = torch.nn.functional.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                reduction="none",
            ).view(shift_labels.shape)
            token_nll = token_nll * shift_mask
            total_nll += float(token_nll.sum().item())
            total_tokens += int(shift_mask.sum().item())
    except Exception as exc:  # pragma: no cover - runtime safety
        warnings.warn(f"Gen. PPL evaluation failed: {exc}")
        return {"val_gen_ppl": None}

    if total_tokens == 0:
        return {"val_gen_ppl": None, "val_gen_ppl_samples": 0}
    mean_nll = total_nll / total_tokens
    return {
        "val_gen_ppl": float(math.exp(mean_nll)),
        "val_gen_ppl_nll": float(mean_nll),
        "val_gen_ppl_samples": len(texts),
    }


def compute_generation_metrics(
    tae: TokenAutoencoder,
    model: VelocityModel,
    cfg: ExperimentConfig,
    device: torch.device,
    *,
    rank: int,
) -> dict[str, float | int | None]:
    """Generate continuations once and compute all generation-quality metrics.

    Combines MAUVE (if ``cfg.mauve.enabled``) with the Gen. PPL and unigram
    entropy metrics (if ``cfg.gen_eval.enabled``). Generation only runs on rank 0
    and only when at least one of the metric groups is enabled.
    """
    if rank != 0:
        return {}
    mauve_enabled = cfg.mauve.enabled
    gen_enabled = cfg.gen_eval.enabled
    if not mauve_enabled and not gen_enabled:
        return {}

    was_tae_training = tae.training
    was_model_training = model.training
    tae.eval()
    model.eval()
    try:
        p_text, q_text, q_tokens = build_mauve_texts(tae, model, cfg, device)
    except Exception as exc:  # pragma: no cover - runtime safety
        warnings.warn(f"Generation eval failed during sampling: {exc}")
        tae.train(was_tae_training)
        model.train(was_model_training)
        return {}

    metrics: dict[str, float | int | None] = {}
    try:
        if mauve_enabled:
            metrics.update(score_mauve(p_text, q_text, cfg))
        if gen_enabled:
            if cfg.gen_eval.unigram_entropy:
                entropy, num_tokens, num_unique = unigram_entropy(q_tokens)
                metrics["val_unigram_entropy"] = float(entropy) if num_tokens > 0 else None
                metrics["val_unigram_unique"] = int(num_unique)
            if cfg.gen_eval.gen_ppl:
                ppl_device = _resolve_ppl_device(cfg.gen_eval.device_id, device)
                metrics.update(
                    reference_lm_perplexity(
                        q_text,
                        model_name=cfg.gen_eval.ppl_model_name,
                        device=ppl_device,
                        batch_size=cfg.gen_eval.ppl_batch_size,
                        max_length=cfg.gen_eval.ppl_max_length,
                    )
                )
    finally:
        tae.train(was_tae_training)
        model.train(was_model_training)
    return metrics
