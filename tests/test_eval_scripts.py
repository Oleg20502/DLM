"""CPU-safe tests for the standalone evaluation scripts and helpers.

These avoid loading GPT-2 / running MAUVE (unavailable in the local test env):
they only exercise checkpoint discovery, metric writing, the generation
sample-dump plumbing, and the new slim-eval-config loading path.
"""

from __future__ import annotations

import argparse
import json

import pytest

from dlm.config import ExperimentConfig, asdict_shallow
from dlm.eval_common import (
    add_eval_args,
    load_eval_config,
    resolve_checkpoint,
    write_eval_metrics,
)
from dlm.gen_eval import _maybe_dump_samples, dump_generation_samples


# ---------------------------------------------------------------------------
# load_eval_config tests
# ---------------------------------------------------------------------------


def _make_base_config_dict() -> dict:
    """Return a dict that mirrors a realistic training config.json."""
    return {
        "data": {
            "data_path": "data/datasets/test",
            "tokenizer_path": "data/tokenizers/test.model",
            "vocab_size": 512,
            "seq_len": 256,
            "train_shards": 10,
            "synthetic_tokens": False,
        },
        "tae": {
            "variant": "linear",
            "latent_dim": 128,
            "hidden_dim": 256,
            "num_layers": 2,
            "num_heads": 4,
            "mlp_mult": 2,
            "rope_base": 10000.0,
            "normalize_latent": False,
            "sigma_encoder": 0.0,
            "noise_regime": "probabilistic",
            "checkpoint_path": "runs/tae_test/tae.pt",
        },
        "flow_model": {
            "variant": "decoder_decoder",
            "latent_dim": 128,
            "model_dim": 256,
            "num_layers": 6,
            "encoder_layers": 3,
            "generator_layers": 3,
            "num_heads": 4,
            "mlp_mult": 2,
            "time_dim": 128,
            "rope_base": 10000.0,
        },
        "ar_model": {
            "variant": "transformer",
            "model_dim": 256,
            "num_layers": 6,
            "num_heads": 4,
            "mlp_mult": 2,
            "rope_base": 10000.0,
            "tie_embeddings": True,
        },
        "loss": {
            "parameterization": "velocity",
            "reconstruction_weight": 0.0,
            "latent_ce_weight": 0.0,
            "end_to_end": False,
            "stopgrad_noised_latent": True,
            "ema_encoder_target": False,
            "ema_decay": 0.999,
            "vicreg_weight": 0.0,
            "vicreg_var_coeff": 1.0,
            "vicreg_cov_coeff": 1.0,
            "vicreg_var_gamma": 1.0,
        },
        "train": {
            "runs_dir": "runs",
            "run_dir": "runs/my_test_run",
            "iterations": 1000,
            "train_batch_tokens": 65536,
            "val_batch_tokens": 65536,
            "learning_rate": 6e-4,
            "weight_decay": 0.01,
            "warmup_steps": 100,
            "grad_accum_steps": 1,
            "log_every": 100,
            "val_every": 1000,
            "eval_t_values": [0.0, 0.25, 0.5, 0.75],
            "eval_tae": None,
            "log_samples": False,
            "save_every": 1000,
            "save_total_limit": 1,
            "precision": "bf16",
            "compile": False,
            "seed": 1337,
            "max_wallclock_seconds": 0.0,
        },
        "logging": {
            "backends": ["jsonl"],
            "project": "test",
            "run_name": None,
            "group": None,
            "tags": [],
            "tensorboard_dir": None,
            "wandb_entity": None,
            "wandb_mode": None,
            "trackio_space_id": None,
            "trackio_auto_log_gpu": None,
        },
        "mauve": {
            "enabled": False,
            "num_samples": 32,
            "batch_size": 4,
            "prompt_tokens": 32,
            "continuation_tokens": 64,
            "max_text_length": 256,
            "featurize_model_name": "gpt2-large",
            "device_id": -1,
            "seed": 1337,
        },
        "gen_eval": {
            "enabled": False,
            "gen_ppl": True,
            "ppl_model_name": "gpt2-large",
            "ppl_batch_size": 8,
            "ppl_max_length": 256,
            "device_id": -1,
            "unigram_entropy": True,
            "dump_samples": False,
            "dump_samples_path": None,
        },
        "inference": {
            "ode_method": "midpoint",
            "ode_steps": 32,
            "temperature": 1.0,
            "max_new_tokens": 64,
            "seed": 1337,
            "x0_velocity_scale": False,
            "x0_velocity_eps": 0.001,
            "renormalize_latent": True,
        },
    }


def test_load_eval_config_from_run_dir(tmp_path):
    """Full path: --run_dir points at a dir with config.json, --config is a
    slim YAML with only inference overrides."""
    run_dir = tmp_path / "my_run"
    run_dir.mkdir()
    base = _make_base_config_dict()
    (run_dir / "config.json").write_text(json.dumps(base), encoding="utf-8")

    # A slim eval YAML that only overrides mauve and gen_eval
    eval_yaml = tmp_path / "eval.yaml"
    eval_yaml.write_text(
        "mauve:\n"
        "  enabled: true\n"
        "  num_samples: 64\n"
        "gen_eval:\n"
        "  enabled: true\n"
        "  gen_ppl: false\n",
        encoding="utf-8",
    )

    args = argparse.Namespace(
        run_dir=str(run_dir),
        train_config=None,
        config=str(eval_yaml),
        checkpoint=None,
        output=None,
        val_metrics=False,
        ode_steps=None,
        temperature=None,
    )
    cfg = load_eval_config(args)

    # Architecture comes from config.json
    assert cfg.data.vocab_size == 512
    assert cfg.tae.latent_dim == 128
    assert cfg.flow_model.variant == "decoder_decoder"
    assert cfg.flow_model.model_dim == 256

    # run_dir is forced to what the user passed
    assert cfg.train.run_dir == str(run_dir)

    # Overrides from the slim eval YAML
    assert cfg.mauve.enabled is True
    assert cfg.mauve.num_samples == 64
    assert cfg.gen_eval.enabled is True
    assert cfg.gen_eval.gen_ppl is False

    # Fields NOT in the eval YAML keep their base values
    assert cfg.train.val_batch_tokens == 65536
    assert cfg.train.seed == 1337


def test_load_eval_config_from_train_config(tmp_path):
    """--train_config points at a full training YAML; --config overrides."""
    train_yaml = tmp_path / "train.yaml"
    train_yaml.write_text(
        "data:\n"
        "  vocab_size: 512\n"
        "tae:\n"
        "  variant: linear\n"
        "  latent_dim: 128\n"
        "flow_model:\n"
        "  variant: decoder_decoder\n"
        "  model_dim: 256\n"
        "loss:\n"
        "  end_to_end: false\n"
        "train:\n"
        "  run_dir: runs/from_yaml\n"
        "  seed: 42\n"
        "  precision: bf16\n"
        "  val_batch_tokens: 1000\n",
        encoding="utf-8",
    )

    eval_yaml = tmp_path / "eval.yaml"
    eval_yaml.write_text(
        "train:\n"
        "  val_batch_tokens: 5000\n",
        encoding="utf-8",
    )

    args = argparse.Namespace(
        run_dir=None,
        train_config=str(train_yaml),
        config=str(eval_yaml),
        checkpoint=None,
        output=None,
        val_metrics=False,
        ode_steps=None,
        temperature=None,
    )
    cfg = load_eval_config(args)

    assert cfg.data.vocab_size == 512
    assert cfg.tae.latent_dim == 128
    assert cfg.train.seed == 42
    assert cfg.train.val_batch_tokens == 5000  # overridden
    # run_dir comes from the training YAML (no --run_dir to override it)
    assert cfg.train.run_dir == "runs/from_yaml"


def test_load_eval_config_missing_run_dir_config_json(tmp_path):
    """--run_dir exists but has no config.json."""
    run_dir = tmp_path / "empty_run"
    run_dir.mkdir()

    eval_yaml = tmp_path / "eval.yaml"
    eval_yaml.write_text("train:\n  val_batch_tokens: 100\n", encoding="utf-8")

    args = argparse.Namespace(
        run_dir=str(run_dir),
        train_config=None,
        config=str(eval_yaml),
        checkpoint=None,
        output=None,
        val_metrics=False,
        ode_steps=None,
        temperature=None,
    )
    with pytest.raises(FileNotFoundError, match="config.json"):
        load_eval_config(args)


def test_load_eval_config_no_source(tmp_path):
    """Neither --run_dir nor --train_config provided."""
    eval_yaml = tmp_path / "eval.yaml"
    eval_yaml.write_text("train:\n  val_batch_tokens: 100\n", encoding="utf-8")

    args = argparse.Namespace(
        run_dir=None,
        train_config=None,
        config=str(eval_yaml),
        checkpoint=None,
        output=None,
        val_metrics=False,
        ode_steps=None,
        temperature=None,
    )
    with pytest.raises(ValueError, match="--run_dir or --train_config"):
        load_eval_config(args)


def test_load_eval_config_ode_steps_override(tmp_path):
    """--ode_steps CLI override takes priority over config values."""
    run_dir = tmp_path / "my_run"
    run_dir.mkdir()
    base = _make_base_config_dict()
    (run_dir / "config.json").write_text(json.dumps(base), encoding="utf-8")

    eval_yaml = tmp_path / "eval.yaml"
    eval_yaml.write_text(
        "inference:\n"
        "  ode_steps: 16\n",
        encoding="utf-8",
    )

    args = argparse.Namespace(
        run_dir=str(run_dir),
        train_config=None,
        config=str(eval_yaml),
        checkpoint=None,
        output=None,
        val_metrics=False,
        ode_steps=64,
        temperature=None,
    )
    cfg = load_eval_config(args)
    # CLI override wins over both config.json (32) and eval YAML (16)
    assert cfg.inference.ode_steps == 64


def test_load_eval_config_temperature_override(tmp_path):
    """--temperature CLI override takes priority over config values."""
    run_dir = tmp_path / "my_run"
    run_dir.mkdir()
    base = _make_base_config_dict()
    (run_dir / "config.json").write_text(json.dumps(base), encoding="utf-8")

    eval_yaml = tmp_path / "eval.yaml"
    eval_yaml.write_text("inference:\n  temperature: 0.5\n", encoding="utf-8")

    args = argparse.Namespace(
        run_dir=str(run_dir),
        train_config=None,
        config=str(eval_yaml),
        checkpoint=None,
        output=None,
        val_metrics=False,
        ode_steps=None,
        temperature=0.8,
    )
    cfg = load_eval_config(args)
    assert cfg.inference.temperature == 0.8


# ---------------------------------------------------------------------------
# existing tests (unchanged)
# ---------------------------------------------------------------------------


def test_dump_generation_samples_writes_jsonl(tmp_path):
    dest = tmp_path / "nested" / "samples.jsonl"
    p_text = ["ref a", "ref b"]
    q_text = ["gen a", "gen b"]
    q_tokens = [[1, 2, 3], [4, 5]]

    out = dump_generation_samples(dest, p_text, q_text, q_tokens, step=7)
    assert out == dest
    assert dest.is_file()

    records = [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[0] == {
        "index": 0,
        "reference": "ref a",
        "generated": "gen a",
        "num_tokens": 3,
        "step": 7,
    }
    assert records[1]["num_tokens"] == 2
    assert records[1]["step"] == 7


def test_dump_generation_samples_omits_step_when_none(tmp_path):
    dest = tmp_path / "samples.jsonl"
    dump_generation_samples(dest, ["r"], ["g"], [[1]])
    record = json.loads(dest.read_text(encoding="utf-8").splitlines()[0])
    assert "step" not in record


def test_maybe_dump_samples_disabled_by_default(tmp_path):
    cfg = ExperimentConfig()
    assert cfg.gen_eval.dump_samples is False
    dest = tmp_path / "samples.jsonl"
    _maybe_dump_samples(cfg, ["r"], ["g"], [[1]], dest, None)
    assert not dest.exists()


def test_maybe_dump_samples_uses_dump_path_when_enabled(tmp_path):
    cfg = ExperimentConfig()
    cfg.gen_eval.dump_samples = True
    dest = tmp_path / "samples.jsonl"
    _maybe_dump_samples(cfg, ["r"], ["g"], [[1, 2]], dest, 3)
    assert dest.is_file()
    record = json.loads(dest.read_text(encoding="utf-8").splitlines()[0])
    assert record["num_tokens"] == 2
    assert record["step"] == 3


def test_maybe_dump_samples_prefers_configured_path(tmp_path):
    cfg = ExperimentConfig()
    cfg.gen_eval.dump_samples = True
    configured = tmp_path / "configured.jsonl"
    cfg.gen_eval.dump_samples_path = str(configured)
    fallback = tmp_path / "fallback.jsonl"
    _maybe_dump_samples(cfg, ["r"], ["g"], [[1]], fallback, None)
    assert configured.is_file()
    assert not fallback.exists()


def test_maybe_dump_samples_warns_without_path(tmp_path):
    cfg = ExperimentConfig()
    cfg.gen_eval.dump_samples = True
    with pytest.warns(UserWarning):
        _maybe_dump_samples(cfg, ["r"], ["g"], [[1]], None, None)


def test_resolve_checkpoint_explicit(tmp_path):
    ckpt = tmp_path / "custom.pt"
    ckpt.write_bytes(b"x")
    assert resolve_checkpoint(tmp_path, "flow", str(ckpt)) == ckpt


def test_resolve_checkpoint_explicit_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(tmp_path, "flow", str(tmp_path / "nope.pt"))


def test_resolve_checkpoint_newest(tmp_path):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    for step in (10, 200, 30):
        (ckpt_dir / f"flow_step_{step:08d}.pt").write_bytes(b"x")
    # A different prefix must not be selected.
    (ckpt_dir / "tae_step_00009999.pt").write_bytes(b"x")
    resolved = resolve_checkpoint(tmp_path, "flow", None)
    assert resolved.name == "flow_step_00000200.pt"


def test_resolve_checkpoint_none_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(tmp_path, "flow", None)


def test_write_eval_metrics_default_path(tmp_path):
    metrics = {"val_ce": 1.25, "val_acc": 0.5}
    dest = write_eval_metrics(tmp_path, metrics, "ar")
    assert dest == tmp_path / "eval_ar.json"
    assert json.loads(dest.read_text(encoding="utf-8")) == metrics


def test_write_eval_metrics_explicit_output(tmp_path):
    out = tmp_path / "sub" / "out.json"
    dest = write_eval_metrics(tmp_path, {"a": 1}, "flow", output=str(out))
    assert dest == out
    assert json.loads(out.read_text(encoding="utf-8")) == {"a": 1}


def test_write_eval_metrics_saves_config(tmp_path):
    """When cfg is passed, the merged config is saved alongside metrics."""
    cfg = ExperimentConfig()
    cfg.inference.ode_steps = 64
    dest = write_eval_metrics(tmp_path, {"val_ce": 1.0}, "flow", cfg=cfg)
    config_dest = tmp_path / "eval_flow_config.json"
    assert config_dest.is_file()
    saved = json.loads(config_dest.read_text(encoding="utf-8"))
    assert saved["inference"]["ode_steps"] == 64
    assert saved["data"]["vocab_size"] == 1024  # default


def test_write_eval_metrics_no_config(tmp_path):
    """When cfg is not passed, no config file is written."""
    dest = write_eval_metrics(tmp_path, {"a": 1}, "tae")
    config_dest = tmp_path / "eval_tae_config.json"
    assert not config_dest.exists()
