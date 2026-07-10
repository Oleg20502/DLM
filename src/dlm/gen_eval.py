"""Generation-quality eval metrics for the flow and autoregressive models.

These metrics are computed on model-generated continuations during validation:

* **Generative perplexity (Gen. PPL)** -- a.k.a. *Reference-LM perplexity*: the
  perplexity of the generated text under a frozen, much larger pretrained LM
  (GPT-2 Large by default). Lower is more fluent.
* **MAUVE** -- distributional similarity between generated and reference text.
* **Unigram entropy** -- the Shannon entropy (in nats) of the empirical unigram
  distribution over the generated tokens. A cheap diversity estimate; higher
  means the model spreads probability over more distinct tokens (less
  degenerate/repetitive).

Generation is shared between models via
:func:`dlm.mauve_eval.build_generation_texts`, so enabling several metrics only
costs a single generation pass per validation step. The metric *scoring* in
:func:`score_generation_texts` is model-agnostic, so the flow/diffusion model and
the autoregressive baseline report identical metric keys.
"""

from __future__ import annotations

import json
import math
import warnings
from collections import Counter
from pathlib import Path
from typing import Iterable

import torch


from dlm.config import ExperimentConfig, InferenceConfig
from dlm.mauve_eval import build_generation_texts, build_mauve_texts, score_mauve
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
    # Decoder-only LMs such as GPT-2 ship without a dedicated padding token, so
    # batched tokenization with ``padding=True`` would raise
    # "Asking to pad but the tokenizer does not have a padding token".
    # Reuse the EOS token for padding; padded positions are always masked out of
    # the perplexity via the attention mask, so this does not affect the score.
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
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


def dump_generation_samples(
    path: str | Path,
    p_text: list[str],
    q_text: list[str],
    q_tokens: list[list[int]],
    *,
    step: int | None = None,
) -> Path:
    """Write generated continuations (and their reference text) to a JSONL file.

    Each line is a JSON object with the fields ``index``, ``reference`` (the
    reference/human text used for MAUVE), ``generated`` (the model continuation),
    ``num_tokens`` (length of the generated continuation in tokens) and,
    optionally, ``step``. The parent directory is created if needed.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = max(len(p_text), len(q_text), len(q_tokens))
    with dest.open("w", encoding="utf-8") as f:
        for i in range(n):
            tokens = q_tokens[i] if i < len(q_tokens) else []
            record: dict[str, object] = {
                "index": i,
                "reference": p_text[i] if i < len(p_text) else None,
                "generated": q_text[i] if i < len(q_text) else None,
                "num_tokens": len(tokens),
            }
            if step is not None:
                record["step"] = int(step)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return dest


def _maybe_dump_samples(
    cfg: ExperimentConfig,
    p_text: list[str],
    q_text: list[str],
    q_tokens: list[list[int]],
    dump_path: str | Path | None,
    step: int | None,
) -> None:
    if not cfg.gen_eval.dump_samples:
        return
    path = cfg.gen_eval.dump_samples_path or dump_path
    if path is None:
        warnings.warn(
            "gen_eval.dump_samples is enabled but no dump path is available "
            "(set gen_eval.dump_samples_path or pass dump_path); skipping."
        )
        return
    try:
        dump_generation_samples(path, p_text, q_text, q_tokens, step=step)
    except Exception as exc:  # pragma: no cover - runtime safety
        warnings.warn(f"Failed to dump generation samples to {path}: {exc}")


def score_generation_texts(
    p_text: list[str],
    q_text: list[str],
    q_tokens: list[list[int]],
    cfg: ExperimentConfig,
    device: torch.device,
) -> dict[str, float | int | None]:

    """Compute all enabled generation-quality metrics from generated texts.

    Model-agnostic: shared by the flow/diffusion model and the AR baseline so
    both emit the same metric keys (``val_mauve``, ``val_gen_ppl``,
    ``val_unigram_entropy``, ...).
    """
    metrics: dict[str, float | int | None] = {}
    if cfg.mauve.enabled:
        print(f"[gen_eval] scoring MAUVE ({len(p_text)} pairs)...", flush=True)
        metrics.update(score_mauve(p_text, q_text, cfg))
    if cfg.gen_eval.enabled:
        if cfg.gen_eval.unigram_entropy:
            print("[gen_eval] computing unigram entropy...", flush=True)
            entropy, num_tokens, num_unique = unigram_entropy(q_tokens)
            metrics["val_unigram_entropy"] = float(entropy) if num_tokens > 0 else None
            metrics["val_unigram_unique"] = int(num_unique)
        if cfg.gen_eval.gen_ppl:
            print(
                f"[gen_eval] computing Gen. PPL via {cfg.gen_eval.ppl_model_name} "
                f"({len(q_text)} texts)...",
                flush=True,
            )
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
    return metrics


def compute_generation_metrics(
    tae: TokenAutoencoder,
    model: VelocityModel,
    cfg: ExperimentConfig,
    device: torch.device,
    *,
    rank: int,
    dump_path: str | Path | None = None,
    step: int | None = None,
) -> dict[str, float | int | None]:
    """Generate continuations once and compute all generation-quality metrics
    for the flow/diffusion model.

    Combines MAUVE (if ``cfg.mauve.enabled``) with the Gen. PPL and unigram
    entropy metrics (if ``cfg.gen_eval.enabled``). Generation only runs on rank 0
    and only when at least one of the metric groups is enabled.

    When ``cfg.gen_eval.dump_samples`` is set, the generated continuations are
    written to ``cfg.gen_eval.dump_samples_path`` (or ``dump_path`` if that is
    None) as JSONL.
    """
    if rank != 0:
        return {}
    if not cfg.mauve.enabled and not cfg.gen_eval.enabled:
        return {}

    was_tae_training = tae.training
    was_model_training = model.training
    tae.eval()
    model.eval()
    print("[gen_eval] generating continuations for flow/diffusion model...", flush=True)
    try:
        p_text, q_text, q_tokens = build_mauve_texts(tae, model, cfg, device)
    except Exception as exc:  # pragma: no cover - runtime safety
        warnings.warn(f"Generation eval failed during sampling: {exc}")
        tae.train(was_tae_training)
        model.train(was_model_training)
        return {}

    try:
        _maybe_dump_samples(cfg, p_text, q_text, q_tokens, dump_path, step)
        return score_generation_texts(p_text, q_text, q_tokens, cfg, device)
    finally:
        tae.train(was_tae_training)
        model.train(was_model_training)


def compute_generation_metrics_ar(
    model: torch.nn.Module,
    cfg: ExperimentConfig,
    device: torch.device,
    *,
    rank: int,
    dump_path: str | Path | None = None,
    step: int | None = None,
) -> dict[str, float | int | None]:
    """Generation-quality metrics for the standard autoregressive baseline.

    Mirrors :func:`compute_generation_metrics` but uses autoregressive sampling
    directly on the token vocabulary. Reports identical metric keys.
    """
    if rank != 0:
        return {}
    if not cfg.mauve.enabled and not cfg.gen_eval.enabled:
        return {}

    from dlm.ar_inference import ar_sample_tokens
    from dlm.train_common import autocast_context

    was_training = model.training
    model.eval()
    print("[gen_eval] generating continuations for AR model...", flush=True)

    def generate_fn(prompt_batch: torch.Tensor, sample_cfg: InferenceConfig) -> torch.Tensor:
        # Run sampling under the same autocast dtype as training (bf16 on CUDA)
        # for speed/consistency; on CPU/fp32 this is a no-op.
        with autocast_context(device, cfg.train.precision):
            return ar_sample_tokens(model, prompt_batch, sample_cfg)


    try:
        p_text, q_text, q_tokens = build_generation_texts(cfg, device, generate_fn)
    except Exception as exc:  # pragma: no cover - runtime safety
        warnings.warn(f"Generation eval failed during sampling: {exc}")
        model.train(was_training)
        return {}

    try:
        _maybe_dump_samples(cfg, p_text, q_text, q_tokens, dump_path, step)
        return score_generation_texts(p_text, q_text, q_tokens, cfg, device)
    finally:
        model.train(was_training)


