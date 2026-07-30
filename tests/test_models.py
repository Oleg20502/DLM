from __future__ import annotations

import math

import torch

from dlm.config import ExperimentConfig, FlowModelConfig, LossConfig, TAEConfig
from dlm.losses import fm_mse_loss, flow_targets, prediction_to_x0, sample_flow_batch
from dlm.modules import TimeEmbedding, count_parameters
from dlm.tae import build_tae
from dlm.tae_noise import reconstruction_sigma
from dlm.train_flow import evaluate as evaluate_flow
from dlm.train_flow import flow_latents
from dlm.velocity import build_velocity_model


def test_tae_variants_reconstruct_and_backprop():
    ids = torch.randint(0, 32, (2, 8))
    configs = [
        TAEConfig(variant="linear", latent_dim=16),
        TAEConfig(variant="mlp", latent_dim=16, hidden_dim=32, num_layers=2),
        TAEConfig(variant="causal_transformer", latent_dim=16, hidden_dim=32, num_layers=1, num_heads=4, mlp_mult=2),
    ]
    for cfg in configs:
        model = build_tae(cfg, vocab_size=32)
        latents = model.encode(ids)
        logits = model.decode(latents)
        assert latents.shape == (2, 8, 16)
        assert logits.shape == (2, 8, 32)
        loss, metrics = model.reconstruction_loss(ids)
        loss.backward()
        assert torch.isfinite(loss)
        assert "tae_acc" in metrics


def test_tae_sigma_zero_reduces_to_clean_reconstruction():
    torch.manual_seed(0)
    ids = torch.randint(0, 32, (2, 8))
    model = build_tae(TAEConfig(variant="mlp", latent_dim=16, hidden_dim=32, num_layers=2), vocab_size=32)
    clean_logits = model.decode(model.encode(ids))
    sampled_logits = model(ids, sigma_encoder=0.0)
    clean_loss, _ = model.reconstruction_loss(ids, sigma_encoder=0.0)
    sampled_loss, _ = model.reconstruction_loss(ids)
    assert torch.allclose(clean_logits, sampled_logits)
    assert torch.allclose(clean_loss, sampled_loss)


def test_tae_positive_sigma_samples_noisy_latents():
    torch.manual_seed(0)
    ids = torch.randint(0, 32, (2, 8))
    model = build_tae(TAEConfig(variant="mlp", latent_dim=16, hidden_dim=32, num_layers=2), vocab_size=32)
    mean = model.encode(ids)
    noisy = model.sample_latents(ids, sigma_encoder=0.25)
    assert noisy.shape == mean.shape
    assert not torch.allclose(noisy, mean)


def test_noise_augmentation_uses_noise_for_training_reconstruction_only():
    cfg = ExperimentConfig(
        tae=TAEConfig(
            variant="mlp",
            latent_dim=16,
            hidden_dim=32,
            num_layers=2,
            sigma_encoder=0.25,
            noise_regime="noise_augmentation",
        )
    )
    assert reconstruction_sigma(cfg, training=True) == 0.25
    assert reconstruction_sigma(cfg, training=False) == 0.0

    ids = torch.randint(0, 32, (2, 8))
    model = build_tae(cfg.tae, vocab_size=32)
    clean = model.encode(ids)
    assert torch.allclose(flow_latents(model, ids, cfg, training=True), clean)
    assert torch.allclose(flow_latents(model, ids, cfg, training=False), clean)


def test_probabilistic_regime_noises_flow_latents_when_sigma_positive():
    torch.manual_seed(0)
    cfg = ExperimentConfig(
        tae=TAEConfig(
            variant="mlp",
            latent_dim=16,
            hidden_dim=32,
            num_layers=2,
            sigma_encoder=0.25,
            noise_regime="probabilistic",
        )
    )
    ids = torch.randint(0, 32, (2, 8))
    model = build_tae(cfg.tae, vocab_size=32)
    clean = model.encode(ids)
    assert not torch.allclose(flow_latents(model, ids, cfg, training=True), clean)
    assert not torch.allclose(flow_latents(model, ids, cfg, training=False), clean)


def test_tae_latent_normalization_scales_to_sqrt_dim():
    ids = torch.randint(0, 32, (2, 8))
    configs = [
        TAEConfig(variant="linear", latent_dim=16, normalize_latent=True),
        TAEConfig(variant="mlp", latent_dim=16, hidden_dim=32, num_layers=2, normalize_latent=True),
        TAEConfig(
            variant="causal_transformer",
            latent_dim=16,
            hidden_dim=32,
            num_layers=1,
            num_heads=4,
            mlp_mult=2,
            normalize_latent=True,
        ),
    ]
    expected = torch.full((2, 8), 16**0.5)
    for cfg in configs:
        model = build_tae(cfg, vocab_size=32)
        latents = model.encode(ids)
        assert torch.allclose(latents.norm(dim=-1), expected, atol=1e-5, rtol=1e-5)


def test_time_embedding_resolves_normalized_flow_times():
    embedding = TimeEmbedding(dim=32)
    t = torch.tensor([[0.0, 0.01, 0.25, 1.0]])
    features = embedding._fourier_features(t)

    assert features.shape == (1, 4, 32)
    assert torch.isfinite(features).all()
    # A 0.01 change in normalized flow time becomes 10 diffusion timesteps.
    # The old unscaled embedding produced an almost identical feature vector.
    assert not torch.allclose(features[:, 0], features[:, 1], atol=1e-2, rtol=1e-2)
    assert (features[:, 0] - features[:, 1]).square().mean().sqrt() > 0.1


def test_velocity_variants_shape_and_backward():
    x_t = torch.randn(2, 8, 16)
    context = torch.randn(2, 8, 16)
    t = torch.rand(2, 8)
    variants = ["target_mixing", "decoder_decoder", "two_stream", "two_stream_independent"]
    for variant in variants:
        cfg = FlowModelConfig(
            variant=variant,
            latent_dim=16,
            model_dim=32,
            num_layers=2,
            encoder_layers=1,
            generator_layers=1,
            num_heads=4,
            mlp_mult=2,
            time_dim=32,
        )
        model = build_velocity_model(cfg)
        out = model(x_t, context, t)
        assert out.shape == x_t.shape
        out.square().mean().backward()


def test_velocity_models_do_not_see_current_or_future_clean_latents():
    torch.manual_seed(0)
    x_t = torch.randn(1, 6, 16)
    context = torch.randn(1, 6, 16)
    t = torch.rand(1, 6)
    pos = 3
    for variant in ["target_mixing", "decoder_decoder", "two_stream", "two_stream_independent"]:
        cfg = FlowModelConfig(
            variant=variant,
            latent_dim=16,
            model_dim=32,
            num_layers=2,
            encoder_layers=1,
            generator_layers=1,
            num_heads=4,
            mlp_mult=2,
            time_dim=32,
        )
        model = build_velocity_model(cfg).eval()
        with torch.no_grad():
            base = model(x_t, context, t)[:, pos, :]
            changed = context.clone()
            changed[:, pos:, :] = torch.randn_like(changed[:, pos:, :]) * 100
            after = model(x_t, changed, t)[:, pos, :]
        assert torch.allclose(base, after, atol=1e-5, rtol=1e-5), variant


def test_paper_two_stream_uses_fewer_parameters_than_independent_variant():
    shared_cfg = FlowModelConfig(
        variant="two_stream",
        latent_dim=16,
        model_dim=32,
        num_layers=2,
        num_heads=4,
        mlp_mult=2,
        time_dim=32,
    )
    independent_cfg = FlowModelConfig(
        variant="two_stream_independent",
        latent_dim=16,
        model_dim=32,
        num_layers=2,
        num_heads=4,
        mlp_mult=2,
        time_dim=32,
    )
    shared = build_velocity_model(shared_cfg)
    independent = build_velocity_model(independent_cfg)
    assert count_parameters(shared) < count_parameters(independent)


def test_flow_target_parameterizations_roundtrip():
    x = torch.randn(2, 4, 8)
    eps = torch.randn_like(x)
    t = torch.rand(2, 4).clamp_min(0.1)
    x_t = t.unsqueeze(-1) * x + (1 - t).unsqueeze(-1) * eps
    for parameterization in ["velocity", "x0", "noise"]:
        pred = flow_targets(x, eps, parameterization)
        x0 = prediction_to_x0(pred, x_t, t, parameterization)
        assert torch.allclose(x0, x, atol=1e-5, rtol=1e-5)


def test_sample_flow_batch_shapes():
    x = torch.randn(2, 4, 8)
    x_t, t, eps, target = sample_flow_batch(x, LossConfig(parameterization="velocity"))
    assert x_t.shape == x.shape
    assert t.shape == x.shape[:2]
    assert eps.shape == x.shape
    assert target.shape == x.shape


def test_power_time_sampling_biases_toward_zero():
    torch.manual_seed(0)
    x = torch.zeros(256, 256, 1)
    cfg = LossConfig(time_sampling_power=2.0)

    _, biased_t, _, _ = sample_flow_batch(x, cfg)
    _, uniform_t, _, _ = sample_flow_batch(x, cfg, time_sampling_power=1.0)

    # E[u**rho] = 1 / (rho + 1), while validation can explicitly retain
    # uniform E[u] = 1/2.
    assert abs(biased_t.mean().item() - 1.0 / 3.0) < 0.01
    assert abs(uniform_t.mean().item() - 0.5) < 0.01


def test_weighted_velocity_loss_equals_x0_mse():
    torch.manual_seed(0)
    x0 = torch.randn(2, 4, 8)
    eps = torch.randn_like(x0)
    t = torch.rand(2, 4)
    x_t = t.unsqueeze(-1) * x0 + (1.0 - t).unsqueeze(-1) * eps
    target_velocity = x0 - eps
    pred_velocity = torch.randn_like(target_velocity)
    pred_x0 = prediction_to_x0(pred_velocity, x_t, t, "velocity")

    weighted_velocity_loss = fm_mse_loss(
        pred_velocity,
        target_velocity,
        t=t,
        velocity_loss_weighting=True,
    )
    x0_loss = fm_mse_loss(pred_x0, x0)

    assert torch.allclose(weighted_velocity_loss, x0_loss, atol=1e-6, rtol=1e-6)


def test_flow_evaluate_reports_fixed_t_profile_metrics():
    cfg = ExperimentConfig()
    cfg.data.synthetic_tokens = True
    cfg.data.vocab_size = 16
    cfg.data.seq_len = 4
    cfg.tae = TAEConfig(variant="mlp", latent_dim=8, hidden_dim=16, num_layers=2, normalize_latent=True)
    cfg.flow_model = FlowModelConfig(
        variant="target_mixing",
        latent_dim=8,
        model_dim=16,
        num_layers=1,
        num_heads=4,
        mlp_mult=2,
        time_dim=16,
    )
    cfg.train.val_batch_tokens = 8
    cfg.train.precision = "fp32"
    cfg.train.eval_t_values = [0.0, 0.25]
    cfg.train.eval_tae = True

    tae = build_tae(cfg.tae, cfg.data.vocab_size)
    model = build_velocity_model(cfg.flow_model)
    metrics = evaluate_flow(
        tae,
        model,
        cfg,
        torch.device("cpu"),
        luts=None,
        distributed=False,
        rank=0,
        world_size=1,
    )

    expected_keys = [
        "val_fm_mse_t0",
        "val_denoise_ce_t0",
        "val_denoise_acc_t0",
        "val_x0_pred_norm_t0",
        "val_x0_pred_norm_ratio_t0",
        "val_x0_mse_t0",
        "val_cos_x0_pred_x0_t0",
        "val_pred_norm_t0",
        "val_target_norm_t0",
        "val_pred_target_cos_t0",
        "val_fm_mse_t025",
        "val_denoise_ce_t025",
        "val_denoise_acc_t025",
        "val_x0_pred_norm_t025",
        "val_x0_pred_norm_ratio_t025",
        "val_x0_mse_t025",
        "val_cos_x0_pred_x0_t025",
        "val_pred_norm_t025",
        "val_target_norm_t025",
        "val_pred_target_cos_t025",
        "val_tae_rec",
        "val_tae_acc",
    ]
    for key in expected_keys:
        assert key in metrics
        assert math.isfinite(metrics[key])
