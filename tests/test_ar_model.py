from __future__ import annotations

import torch

from dlm.ar_inference import ar_sample_tokens
from dlm.ar_model import build_ar_dd_model, build_ar_model
from dlm.config import ARModelConfig, FlowModelConfig, InferenceConfig, TAEConfig



def _tiny_cfg(tie: bool = True) -> ARModelConfig:
    return ARModelConfig(model_dim=32, num_layers=2, num_heads=4, mlp_mult=2, tie_embeddings=tie)


def test_ar_forward_shape_and_backward():
    ids = torch.randint(0, 32, (2, 8))
    model = build_ar_model(_tiny_cfg(), vocab_size=32)
    logits = model(ids)
    assert logits.shape == (2, 8, 32)
    logits.float().square().mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_ar_weight_tying():
    model = build_ar_model(_tiny_cfg(tie=True), vocab_size=32)
    assert model.lm_head.weight is model.embed.weight

    untied = build_ar_model(_tiny_cfg(tie=False), vocab_size=32)
    assert untied.lm_head.weight is not untied.embed.weight


def test_ar_is_strictly_causal():
    torch.manual_seed(0)
    model = build_ar_model(_tiny_cfg(), vocab_size=32).eval()
    ids = torch.randint(0, 32, (1, 6))
    pos = 3
    with torch.no_grad():
        base = model(ids)[:, pos, :]
        changed = ids.clone()
        # Perturb only strictly-future tokens; logits at `pos` must be unchanged.
        changed[:, pos + 1 :] = torch.randint(0, 32, changed[:, pos + 1 :].shape)
        after = model(changed)[:, pos, :]
    assert torch.allclose(base, after, atol=1e-5, rtol=1e-5)


def test_ar_sampling_shape_and_determinism():
    model = build_ar_model(_tiny_cfg(), vocab_size=32).eval()
    prompt = torch.randint(0, 32, (2, 4))
    cfg = InferenceConfig(temperature=1.0, max_new_tokens=5, seed=123)
    out1 = ar_sample_tokens(model, prompt, cfg)
    out2 = ar_sample_tokens(model, prompt, cfg)
    assert out1.shape == (2, 4 + 5)
    # Same seed -> deterministic generation.
    assert torch.equal(out1, out2)
    # Prompt prefix is preserved.
    assert torch.equal(out1[:, :4], prompt)


def test_ar_greedy_sampling_is_argmax():
    model = build_ar_model(_tiny_cfg(), vocab_size=32).eval()
    prompt = torch.randint(0, 32, (1, 3))
    cfg = InferenceConfig(temperature=0.0, max_new_tokens=1, seed=1)
    out = ar_sample_tokens(model, prompt, cfg)
    with torch.no_grad():
        expected = model(prompt)[:, -1, :].argmax(dim=-1)
    assert int(out[0, -1]) == int(expected[0])


# --- Decoder-decoder AR variant -------------------------------------------------


def _tiny_dd_cfgs() -> tuple[FlowModelConfig, TAEConfig]:
    flow_cfg = FlowModelConfig(
        variant="decoder_decoder",
        latent_dim=16,
        model_dim=16,
        num_layers=2,
        encoder_layers=1,
        generator_layers=1,
        num_heads=4,
        mlp_mult=2,
        time_dim=16,
    )
    tae_cfg = TAEConfig(variant="linear", latent_dim=16, normalize_latent=True, checkpoint_path=None)
    return flow_cfg, tae_cfg


def test_ar_dd_forward_shape_and_backward():
    torch.manual_seed(0)
    flow_cfg, tae_cfg = _tiny_dd_cfgs()
    model = build_ar_dd_model(flow_cfg, tae_cfg, vocab_size=32)
    ids = torch.randint(0, 32, (2, 8))
    logits = model(ids)
    assert logits.shape == (2, 8, 32)
    logits.float().square().mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_ar_dd_is_strictly_causal():
    flow_cfg, tae_cfg = _tiny_dd_cfgs()
    model = build_ar_dd_model(flow_cfg, tae_cfg, vocab_size=32).eval()
    ids = torch.randint(0, 32, (1, 6))
    pos = 3
    with torch.no_grad():
        # Re-seed before each forward so the internal target-stream noise is
        # identical; only the (strictly-future) tokens differ.
        torch.manual_seed(0)
        base = model(ids)[:, pos, :]
        changed = ids.clone()
        changed[:, pos + 1 :] = torch.randint(0, 32, changed[:, pos + 1 :].shape)
        torch.manual_seed(0)
        after = model(changed)[:, pos, :]
    assert torch.allclose(base, after, atol=1e-5, rtol=1e-5)


def test_ar_dd_sampling_shape():
    flow_cfg, tae_cfg = _tiny_dd_cfgs()
    model = build_ar_dd_model(flow_cfg, tae_cfg, vocab_size=32).eval()
    prompt = torch.randint(0, 32, (2, 4))
    cfg = InferenceConfig(temperature=1.0, max_new_tokens=5, seed=123)
    out = ar_sample_tokens(model, prompt, cfg)
    assert out.shape == (2, 4 + 5)
    # Prompt prefix is preserved.
    assert torch.equal(out[:, :4], prompt)


