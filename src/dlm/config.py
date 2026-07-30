from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field, fields, is_dataclass
from difflib import get_close_matches
from pathlib import Path
from typing import Any, TypeVar, get_args, get_origin, get_type_hints

import yaml

TAE_NOISE_REGIMES = frozenset({"probabilistic", "noise_augmentation"})


@dataclass
class DataConfig:
    data_path: str = "data/datasets/fineweb10B_sp1024"
    tokenizer_path: str = "data/tokenizers/fineweb_1024_bpe.model"
    vocab_size: int = 1024
    seq_len: int = 1024
    train_shards: int = 80
    synthetic_tokens: bool = False   # Needec for smoke tests. When True generates random token sequences.


@dataclass
class TAEConfig:
    variant: str = "linear"
    latent_dim: int = 256
    hidden_dim: int = 512
    num_layers: int = 2
    num_heads: int = 8
    mlp_mult: int = 4
    rope_base: float = 10000.0
    normalize_latent: bool = False
    sigma_encoder: float = 0.0
    noise_regime: str = "probabilistic"
    checkpoint_path: str | None = "runs/tae/tae.pt"


@dataclass
class FlowModelConfig:
    variant: str = "target_mixing"
    latent_dim: int = 256
    model_dim: int = 512
    num_layers: int = 8
    encoder_layers: int | None = None
    generator_layers: int | None = None
    num_heads: int = 8
    mlp_mult: int = 4
    time_dim: int = 512
    # Time is sampled in [0, 1]. Scale it to the conventional diffusion
    # timestep range before applying sinusoidal features; without this, most
    # Fourier channels are nearly constant over the entire flow trajectory.
    time_embedding_scale: float = 1000.0
    rope_base: float = 10000.0


@dataclass
class ARModelConfig:
    """Autoregressive transformer baseline.

    Two architectures are supported via ``variant``:

    * ``"transformer"`` (default): a plain causal LM operating directly on the
      SP-1024 token vocabulary (no token autoencoder / latent space). Uses the
      ``model_dim``/``num_layers``/... fields below.
    * ``"decoder_decoder"``: an AR model that reuses the *exact* decoder-decoder
      architecture of the flow model (see ``DecoderDecoderVelocity``) so the
      architecture can be compared against the flow-matching objective in
      isolation. In this mode the architecture/embedding sizes come from the
      ``flow_model`` and ``tae`` config sections instead of the fields below.
    """

    variant: str = "transformer"
    model_dim: int = 256
    num_layers: int = 12
    num_heads: int = 8
    mlp_mult: int = 4
    rope_base: float = 10000.0
    tie_embeddings: bool = True



@dataclass
class LossConfig:
    parameterization: str = "velocity"
    # Draw training times as t = u**time_sampling_power for u ~ Uniform(0, 1).
    # Values > 1 emphasize the high-noise/small-t end of the flow. Validation
    # continues to use uniform random times for cross-run comparability.
    time_sampling_power: float = 1.0
    # For velocity prediction, weight squared error by (1-t)**2. This is
    # exactly x0-MSE weighting for the linear interpolation path.
    velocity_loss_weighting: bool = False
    reconstruction_weight: float = 0.0
    latent_ce_weight: float = 0.0
    end_to_end: bool = False
    stopgrad_noised_latent: bool = True
    # D4: use an EMA copy of the TAE encoder to produce the FM target/context
    # latents (no gradient), so the online encoder is shaped only by the
    # reconstruction (and optional latent-CE) loss. Breaks the FM->encoder
    # collapse feedback loop. Only active when end_to_end is True.
    ema_encoder_target: bool = False
    ema_decay: float = 0.999
    # D3: optional VICReg-style anti-collapse regularizer on the online encoder's
    # clean latents (variance hinge + off-diagonal covariance penalty). Disabled
    # when vicreg_weight == 0. Only active when end_to_end is True (encoder must
    # be trainable for the regularizer to have any effect).
    vicreg_weight: float = 0.0
    vicreg_var_coeff: float = 1.0
    vicreg_cov_coeff: float = 1.0
    vicreg_var_gamma: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.time_sampling_power) or self.time_sampling_power <= 0:
            raise ValueError("loss.time_sampling_power must be finite and > 0")



@dataclass
class TrainConfig:
    runs_dir: str = "runs"
    run_dir: str | None = None
    iterations: int = 1000
    train_batch_tokens: int = 65536
    val_batch_tokens: int = 65536
    learning_rate: float = 6e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_accum_steps: int = 1
    log_every: int = 100
    val_every: int = 1000
    # Fixed validation-time t probes for flow diagnostics. Empty disables the
    # extra per-t metrics while leaving the aggregate random-t metrics intact.
    eval_t_values: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75])
    # When None, preserve the historical behavior: only report TAE
    # reconstruction metrics during end-to-end flow training.
    eval_tae: bool | None = None
    # Whether to sample and log raw generated token ids during validation
    # (the "event: sample" log lines). Off by default since raw ids are not
    # very informative; the MAUVE / gen-PPL metrics are the useful signal.
    log_samples: bool = False
    save_every: int = 1000

    save_total_limit: int | None = 1
    precision: str = "bf16"
    compile: bool = False
    seed: int = 1337
    max_wallclock_seconds: float = 0.0


@dataclass
class LoggingConfig:
    backends: list[str] = field(default_factory=lambda: ["jsonl"])
    project: str = "diffusion-looplm"
    run_name: str | None = None
    group: str | None = None  # for wandb and trackio
    tags: list[str] = field(default_factory=list) # for wandb and trackio
    tensorboard_dir: str | None = None
    # Wandb settings
    wandb_entity: str | None = None
    wandb_mode: str | None = None
    # Trackio settings
    trackio_space_id: str | None = None
    trackio_auto_log_gpu: bool | None = None


@dataclass
class MauveConfig:
    enabled: bool = False
    num_samples: int = 32
    batch_size: int = 4
    prompt_tokens: int = 32
    continuation_tokens: int = 64
    max_text_length: int = 256
    featurize_model_name: str = "gpt2-large"
    device_id: int = -1
    seed: int = 1337


@dataclass
class GenEvalConfig:
    """Generation-quality eval metrics computed on model samples.

    Reuses the MAUVE sampling parameters (num_samples, prompt_tokens,
    continuation_tokens, batch_size, seed) so that generation happens only
    once per validation step regardless of which metrics are enabled.
    """

    enabled: bool = False
    # Reference-LM (Generative) perplexity of the generated continuations under
    # a frozen pretrained LM (GPT-2 Large by default).
    gen_ppl: bool = True
    ppl_model_name: str = "gpt2-large"
    ppl_batch_size: int = 8
    ppl_max_length: int = 256
    # -1 means "use the training device" (cuda if available else cpu).
    device_id: int = -1
    # Unigram (token-level) Shannon entropy of the generated continuations as a
    # cheap diversity estimate. Reported in nats.
    unigram_entropy: bool = True
    # Dump the generated text continuations (with their reference text) to a
    # JSONL file for qualitative inspection. Off by default.
    dump_samples: bool = False
    # Destination file for the dumped samples. When None the caller derives it
    # from the run directory (e.g. ``<run_dir>/samples_<prefix>.jsonl``).
    dump_samples_path: str | None = None



@dataclass
class InferenceConfig:
    ode_method: str = "midpoint"
    ode_steps: int = 32
    # Integrate on t_i = (i / ode_steps)**time_grid_power. Values > 1
    # allocate more ODE steps to the high-noise/small-t end of the path.
    time_grid_power: float = 1.0
    temperature: float = 1.0
    max_new_tokens: int = 64
    seed: int = 1337
    # When using an x0 (or noise) parameterization the sampler steps along
    # ``x0_pred - x_curr`` (a bounded DDIM-style "step toward predicted x0").
    # Set this True to instead use the mathematically-correct flow-matching
    # velocity ``(x0_pred - x_curr) / (1 - t)``. The ``1 - t`` denominator is
    # singular as t->1 (and midpoint/rk4 evaluate at exactly t=1.0), so it is
    # clamped by ``x0_velocity_eps`` below. Only affects x0/noise
    # parameterizations; the velocity parameterization is unaffected.
    x0_velocity_scale: bool = True
    x0_velocity_eps: float = 1e-3
    # The TAE is trained with L2-normalized latents (radius sqrt(latent_dim))
    # when tae.normalize_latent is True, but the ODE-integrated latent can drift
    # off that sphere. When True, project the integrated latent back onto the
    # training sphere before decoding (a no-op if the TAE was not trained with
    # normalized latents).
    renormalize_latent: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.time_grid_power) or self.time_grid_power <= 0:
            raise ValueError("inference.time_grid_power must be finite and > 0")





@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    tae: TAEConfig = field(default_factory=TAEConfig)
    flow_model: FlowModelConfig = field(default_factory=FlowModelConfig)
    ar_model: ARModelConfig = field(default_factory=ARModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    mauve: MauveConfig = field(default_factory=MauveConfig)
    gen_eval: GenEvalConfig = field(default_factory=GenEvalConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)



T = TypeVar("T")


def _is_optional(tp: Any) -> bool:
    origin = get_origin(tp)
    return origin is not None and type(None) in get_args(tp)


def _coerce_dataclass(cls: type[T], values: dict[str, Any] | None, *, path: str = "") -> T:
    if values is None:
        values = {}
    if not isinstance(values, dict):
        location = path or "config root"
        raise TypeError(f"{location} must be a mapping, got {type(values).__name__}")

    field_names = {f.name for f in fields(cls)}
    unknown = sorted(set(values) - field_names)
    if unknown:
        details = []
        for key in unknown:
            qualified_key = f"{path}.{key}" if path else key
            reordered_match = next(
                (
                    field_name
                    for field_name in field_names
                    if sorted(key.split("_")) == sorted(field_name.split("_"))
                ),
                None,
            )
            match = reordered_match or next(iter(get_close_matches(key, field_names, n=1)), None)
            if match:
                qualified_match = f"{path}.{match}" if path else match
                details.append(f"{qualified_key!r} (did you mean {qualified_match!r}?)")
            else:
                details.append(repr(qualified_key))
        raise ValueError(f"unknown configuration key(s): {', '.join(details)}")

    hints = get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name not in values:
            continue
        value = values[f.name]
        target_type = hints.get(f.name)
        if is_dataclass(target_type):
            nested_path = f"{path}.{f.name}" if path else f.name
            kwargs[f.name] = _coerce_dataclass(target_type, value, path=nested_path)
        elif target_type is not None and _is_optional(target_type) and value is not None:
            inner = next(tp for tp in get_args(target_type) if tp is not type(None))
            kwargs[f.name] = inner(value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return _coerce_dataclass(ExperimentConfig, raw)


def load_config_from_dict(data: dict[str, Any]) -> ExperimentConfig:
    """Coerce a plain dict (e.g. from a JSON-serialised training config) into
    an ``ExperimentConfig``.  Useful for reloading the ``config.json`` that the
    trainer writes at the start of every run."""
    return _coerce_dataclass(ExperimentConfig, data)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *override* into *base*, returning a new dict.

    Scalar values and lists from *override* replace those in *base* entirely;
    nested dicts are merged recursively.  Keys present only in *override* are
    added to the result.
    """
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def asdict_shallow(obj: Any) -> dict[str, Any]:
    if not is_dataclass(obj):
        raise TypeError(f"expected dataclass, got {type(obj)!r}")
    out = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        out[f.name] = asdict_shallow(value) if is_dataclass(value) else value
    return out


def add_config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, required=True, help="Path to a YAML experiment config.")


def validate_tae_noise_regime(noise_regime: str) -> None:
    if noise_regime not in TAE_NOISE_REGIMES:
        allowed = ", ".join(sorted(TAE_NOISE_REGIMES))
        raise ValueError(f"unknown tae.noise_regime {noise_regime!r}; expected one of: {allowed}")
