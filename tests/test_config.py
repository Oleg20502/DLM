from pathlib import Path

import pytest

from dlm.config import InferenceConfig, LossConfig, deep_merge, load_config, load_config_from_dict


def test_load_config_from_dict_roundtrip():
    """load_config_from_dict should produce the same result as loading the
    equivalent YAML."""
    data = {
        "data": {"vocab_size": 512, "seq_len": 256},
        "tae": {"variant": "linear", "latent_dim": 128},
        "flow_model": {"variant": "decoder_decoder", "model_dim": 256},
        "loss": {"end_to_end": True, "ema_encoder_target": True},
        "train": {"run_dir": "runs/test_run", "val_batch_tokens": 1000},
    }
    cfg = load_config_from_dict(data)
    assert cfg.data.vocab_size == 512
    assert cfg.data.seq_len == 256
    assert cfg.tae.variant == "linear"
    assert cfg.tae.latent_dim == 128
    assert cfg.flow_model.variant == "decoder_decoder"
    assert cfg.flow_model.model_dim == 256
    assert cfg.loss.end_to_end is True
    assert cfg.loss.ema_encoder_target is True
    assert cfg.train.run_dir == "runs/test_run"
    assert cfg.train.val_batch_tokens == 1000


def test_load_config_from_dict_defaults():
    """Missing keys should fall back to dataclass defaults."""
    cfg = load_config_from_dict({})
    assert cfg.data.vocab_size == 1024  # default
    assert cfg.tae.variant == "linear"  # default


def test_load_flow_time_bias_options():
    cfg = load_config_from_dict(
        {
            "loss": {
                "time_sampling_power": 2.0,
                "velocity_loss_weighting": True,
            },
            "inference": {"time_grid_power": 1.5},
        }
    )
    assert cfg.loss.time_sampling_power == 2.0
    assert cfg.loss.velocity_loss_weighting is True
    assert cfg.inference.time_grid_power == 1.5


@pytest.mark.parametrize(
    ("config_type", "kwargs", "message"),
    [
        (LossConfig, {"time_sampling_power": 0.0}, "loss.time_sampling_power"),
        (InferenceConfig, {"time_grid_power": -1.0}, "inference.time_grid_power"),
    ],
)
def test_flow_time_bias_powers_must_be_positive(config_type, kwargs, message):
    with pytest.raises(ValueError, match=message):
        config_type(**kwargs)


def test_deep_merge_scalar_override():
    base = {"a": 1, "b": 2}
    override = {"b": 99}
    assert deep_merge(base, override) == {"a": 1, "b": 99}


def test_deep_merge_nested():
    base = {"train": {"seed": 42, "precision": "fp32"}, "data": {"vocab_size": 1024}}
    override = {"train": {"precision": "bf16"}}
    assert deep_merge(base, override) == {
        "train": {"seed": 42, "precision": "bf16"},
        "data": {"vocab_size": 1024},
    }


def test_deep_merge_new_key():
    base = {"a": 1}
    override = {"b": 2}
    assert deep_merge(base, override) == {"a": 1, "b": 2}


def test_deep_merge_list_replaces():
    base = {"items": [1, 2, 3]}
    override = {"items": [4]}
    assert deep_merge(base, override) == {"items": [4]}


def test_load_config_rejects_unknown_nested_key_with_suggestion(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "tae:\n"
        "  latent_normalize: true\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=r"'tae\.latent_normalize'.*'tae\.normalize_latent'",
    ):
        load_config(config_path)


def test_load_config_rejects_unknown_top_level_key(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("unknown_section: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"'unknown_section'"):
        load_config(config_path)


@pytest.mark.parametrize("config_path", sorted(Path("configs").glob("*.yaml")))
def test_repository_config_has_no_unknown_keys(config_path):
    load_config(config_path)
