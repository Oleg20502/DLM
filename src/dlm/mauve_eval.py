from __future__ import annotations

import sys
import warnings
from dataclasses import replace
from typing import Any, Callable

import torch
from tqdm.auto import tqdm

from dlm.config import ExperimentConfig, InferenceConfig
from dlm.data import build_validation_token_reader
from dlm.inference import sample_tokens
from dlm.tae import TokenAutoencoder
from dlm.tokenizer import load_sentencepiece
from dlm.train_common import autocast_context
from dlm.velocity import VelocityModel


# A generation callback receives a batch of prompt token ids ``[B, prompt_tokens]``
# and a per-batch :class:`InferenceConfig`, and must return the full sequence
# ``[B, prompt_tokens + continuation_tokens]`` (prompt followed by continuation).
GenerateFn = Callable[[torch.Tensor, InferenceConfig], torch.Tensor]


def _decode_ids(sp: Any, token_ids: torch.Tensor) -> str:
    ids = [int(x) for x in token_ids.detach().cpu().tolist()]
    if hasattr(sp, "decode"):
        return sp.decode(ids)
    return sp.DecodeIds(ids)


def build_generation_texts(
    cfg: ExperimentConfig,
    device: torch.device,
    generate_fn: GenerateFn,
) -> tuple[list[str], list[str], list[list[int]]]:
    """Build (ref, generated) text pairs using an arbitrary generation callback.

    Prompts/references are read once from the validation set; ``generate_fn`` is
    responsible for turning prompt batches into full prompt+continuation
    sequences. This lets the flow and autoregressive baselines share the exact
    same prompts, references, batching and metric scoring.

    Returns ``(ref_texts, gen_texts, gen_token_ids)`` where ``gen_token_ids`` are
    the raw generated continuation token ids (model/SP vocabulary) used for
    token-level diversity metrics such as the unigram entropy.
    """
    if cfg.data.synthetic_tokens:
        raise ValueError("Generation eval requires a real tokenizer and validation text, not synthetic tokens")
    if not cfg.data.tokenizer_path:
        raise ValueError("Generation eval requires data.tokenizer_path")

    sp = load_sentencepiece(cfg.data.tokenizer_path)
    mauve_cfg = cfg.mauve
    span_len = mauve_cfg.prompt_tokens + mauve_cfg.continuation_tokens
    if mauve_cfg.num_samples <= 0 or mauve_cfg.prompt_tokens <= 0 or mauve_cfg.continuation_tokens <= 0:
        return [], [], []

    reader = build_validation_token_reader(
        cfg.data,
        seed=mauve_cfg.seed,
        min_tokens=mauve_cfg.num_samples * span_len + 1,
    )
    available = reader.total_tokens // span_len
    num_samples = min(mauve_cfg.num_samples, available)
    if num_samples <= 0:
        return [], [], []

    prompts = []
    refs = []
    for idx in range(num_samples):
        span = reader.read(idx * span_len, span_len)
        prompts.append(span[: mauve_cfg.prompt_tokens])
        refs.append(span[mauve_cfg.prompt_tokens :])

    p_text: list[str] = []
    q_text: list[str] = []
    q_tokens: list[list[int]] = []
    prompt_batches = [
        torch.stack(prompts[i : i + mauve_cfg.batch_size]).to(device)
        for i in range(0, len(prompts), mauve_cfg.batch_size)
    ]
    ref_batches = [refs[i : i + mauve_cfg.batch_size] for i in range(0, len(refs), mauve_cfg.batch_size)]
    sample_cfg = replace(
        cfg.inference,
        max_new_tokens=mauve_cfg.continuation_tokens,
        seed=mauve_cfg.seed,
    )

    num_batches = len(prompt_batches)
    batches = zip(prompt_batches, ref_batches, strict=True)
    for batch_idx, (prompt_batch, ref_batch) in enumerate(
        tqdm(
            batches,
            total=num_batches,
            desc="[gen_eval] generating",
            unit="batch",
            dynamic_ncols=True,
            disable=not sys.stdout.isatty(),
            file=sys.stdout,
        )
    ):
        batch_cfg = replace(sample_cfg, seed=mauve_cfg.seed + batch_idx)
        generated = generate_fn(prompt_batch, batch_cfg)
        generated_cont = generated[:, mauve_cfg.prompt_tokens :]
        for ref_ids, gen_ids in zip(ref_batch, generated_cont, strict=True):
            p_text.append(_decode_ids(sp, ref_ids))
            q_text.append(_decode_ids(sp, gen_ids))
            q_tokens.append([int(x) for x in gen_ids.detach().cpu().tolist()])
    return p_text, q_text, q_tokens


def build_mauve_texts(
    tae: TokenAutoencoder,
    model: VelocityModel,
    cfg: ExperimentConfig,
    device: torch.device,
) -> tuple[list[str], list[str], list[list[int]]]:
    """Generate continuation samples for the flow/diffusion model."""

    def generate_fn(prompt_batch: torch.Tensor, sample_cfg: InferenceConfig) -> torch.Tensor:
        # Run sampling under the same autocast dtype as training (bf16 on CUDA),
        # so the eager flow model matches the training numerics and stays fast;
        # on CPU/fp32 this is a no-op.
        with autocast_context(device, cfg.train.precision):
            return sample_tokens(tae, model, prompt_batch, sample_cfg, cfg.loss)

    return build_generation_texts(cfg, device, generate_fn)



def score_mauve(
    p_text: list[str],
    q_text: list[str],
    cfg: ExperimentConfig,
) -> dict[str, float | int | None]:
    """Run the MAUVE metric on already-generated reference/sample texts."""
    if not cfg.mauve.enabled:
        return {}
    try:
        from mauve import compute_mauve
    except Exception as exc:
        warnings.warn(f"MAUVE disabled because mauve-text is unavailable: {exc}")
        return {"val_mauve": None}
    if not p_text or not q_text:
        return {"val_mauve": None, "val_mauve_samples": 0}
    try:
        out = compute_mauve(
            p_text=p_text,
            q_text=q_text,
            featurize_model_name=cfg.mauve.featurize_model_name,
            max_text_length=cfg.mauve.max_text_length,
            device_id=cfg.mauve.device_id,
            verbose=False,
            seed=cfg.mauve.seed,
            batch_size=cfg.mauve.batch_size,
        )
        return {
            "val_mauve": float(out.mauve),
            "val_mauve_samples": len(p_text),
        }
    except Exception as exc:
        warnings.warn(f"MAUVE evaluation failed: {exc}")
        return {"val_mauve": None}


def compute_mauve_metric(
    tae: TokenAutoencoder,
    model: VelocityModel,
    cfg: ExperimentConfig,
    device: torch.device,
    *,
    rank: int,
) -> dict[str, float | int | None]:
    if rank != 0 or not cfg.mauve.enabled:
        return {}

    was_tae_training = tae.training
    was_model_training = model.training
    tae.eval()
    model.eval()
    try:
        p_text, q_text, _ = build_mauve_texts(tae, model, cfg, device)
        return score_mauve(p_text, q_text, cfg)
    finally:
        tae.train(was_tae_training)
        model.train(was_model_training)
