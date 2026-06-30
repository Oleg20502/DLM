"""Autoregressive sampling for the standard AR transformer baseline.

Mirrors the return contract of :func:`dlm.inference.sample_tokens` (returns the
full prompt + generated continuation) so the generation-eval glue in
``mauve_eval`` / ``gen_eval`` can be shared between the flow and AR models.
"""

from __future__ import annotations

import torch
from torch import Tensor

from dlm.ar_model import AutoregressiveTransformer
from dlm.config import InferenceConfig


@torch.no_grad()
def ar_sample_tokens(
    model: AutoregressiveTransformer,
    prompt_ids: Tensor,
    inference_cfg: InferenceConfig,
) -> Tensor:
    """Sample ``inference_cfg.max_new_tokens`` continuation tokens per prompt.

    No KV cache: the full sequence is re-run each step (simple and adequate for
    eval-time generation, matching the flow sampler).
    """
    generator = torch.Generator(device=prompt_ids.device).manual_seed(inference_cfg.seed)
    out = prompt_ids
    for _ in range(inference_cfg.max_new_tokens):
        logits = model(out)[:, -1, :]
        if inference_cfg.temperature <= 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(logits.float() / inference_cfg.temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)
        out = torch.cat([out, next_id], dim=1)
    return out
