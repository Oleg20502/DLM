"""Shared helpers for the standalone evaluation scripts.

The evaluation scripts (:mod:`dlm.eval_tae`, :mod:`dlm.eval_flow`,
:mod:`dlm.eval_ar`) reuse the exact ``evaluate(...)`` / generation-metric
routines from the trainers, but drive them from a saved checkpoint instead of a
live training loop. These helpers cover the plumbing common to all three:
argument parsing, checkpoint discovery, and writing the resulting metrics.

The eval config (``--config``) is now a slim override file that only needs to
specify eval-specific knobs (inference, MAUVE, gen-eval, etc.).  Model
architecture and data settings are loaded from the training run's
``config.json``, located via ``--run_dir`` (or ``--train_config`` for a raw
training YAML).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from dlm.config import (
    ExperimentConfig,
    add_config_arg,
    deep_merge,
    load_config,
    load_config_from_dict,
)


def add_eval_args(parser: argparse.ArgumentParser) -> None:
    """Add the CLI arguments shared by every eval script."""
    add_config_arg(parser)
    parser.add_argument(
        "--run_dir",
        type=str,
        default=None,
        help=(
            "Path to the training run directory (must contain config.json). "
            "Model architecture and data settings are loaded from that file. "
            "Also used for checkpoint auto-discovery and output paths."
        ),
    )
    parser.add_argument(
        "--train_config",
        type=str,
        default=None,
        help=(
            "Path to a training YAML config to load architecture/data from. "
            "Alternative to --run_dir when you have the original YAML but no "
            "run directory."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Path to a checkpoint (.pt) to evaluate. When omitted, the newest "
            "matching checkpoint under <run_dir>/ckpt is used."
        ),
    )
    parser.add_argument(
        "--val_metrics",
        action="store_true",
        default=False,
        help=(
            "Compute the validation metrics group (flow-matching MSE, denoising "
            "CE/accuracy, TAE reconstruction, etc.). These require one forward "
            "pass per batch. Off by default; enable when you want the full "
            "validation suite alongside the generation-quality metrics."
        ),
    )
    parser.add_argument(
        "--ode_steps",
        type=int,
        default=None,
        help=(
            "Override inference.ode_steps (number of ODE integration steps) "
            "for generation. Useful for NFE sweeps without creating separate "
            "config files. Only affects flow/diffusion models."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=(
            "Override inference.temperature for generation. Useful for "
            "sweeps without creating separate config files."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Where to write the eval metrics JSON. Defaults to "
            "<run_dir>/eval_<prefix>.json."
        ),
    )


def apply_cli_overrides(cfg: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    """Apply CLI overrides (``--ode_steps``, ``--temperature``, ...) to *cfg*
    in-place.  These take priority over both the training config and the eval
    YAML, and are reflected in the saved eval config so each sweep run records
    the exact parameters used."""
    if getattr(args, "ode_steps", None) is not None:
        cfg.inference.ode_steps = args.ode_steps
    if getattr(args, "temperature", None) is not None:
        cfg.inference.temperature = args.temperature
    return cfg


def load_eval_config(args: argparse.Namespace) -> ExperimentConfig:
    """Build the full eval config by merging a slim eval YAML over a base
    training config.

    The base config is loaded from one of (in priority order):

    1. ``--run_dir`` → ``<run_dir>/config.json``
    2. ``--train_config`` → the YAML file directly

    The eval overrides are loaded from ``--config`` and deep-merged on top.
    ``train.run_dir`` in the merged config is set to *args.run_dir* when
    provided, so checkpoint auto-discovery and output paths resolve correctly.

    Finally, CLI overrides (``--ode_steps``, ``--temperature``) are applied
    on top of everything else.
    """
    # --- load base (architecture + data) ---
    if args.run_dir is not None:
        run_dir = Path(args.run_dir)
        config_json = run_dir / "config.json"
        if not config_json.is_file():
            raise FileNotFoundError(
                f"--run_dir {run_dir} does not contain config.json; "
                "was training run with this directory?"
            )
        base_raw = json.loads(config_json.read_text(encoding="utf-8"))
        base_cfg = load_config_from_dict(base_raw)
        # Force run_dir to the one the user specified (not whatever was in the
        # saved config, which may point to a different machine's path).
        base_cfg.train.run_dir = str(run_dir)
    elif args.train_config is not None:
        base_cfg = load_config(args.train_config)
    else:
        raise ValueError(
            "Either --run_dir or --train_config must be provided to supply "
            "the model architecture and data settings."
        )

    # --- load eval overrides as a raw dict (not ExperimentConfig) so that
    # only keys actually present in the YAML are merged; defaults from the
    # ExperimentConfig dataclass would otherwise clobber the base config.
    eval_raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    # --- deep-merge: eval overrides win ---
    base_dict = _config_to_shallow_dict(base_cfg)
    merged_dict = deep_merge(base_dict, eval_raw)
    merged = load_config_from_dict(merged_dict)

    # If --run_dir was given, ensure it sticks (deep_merge may have
    # overwritten it if the eval config also set train.run_dir).
    if args.run_dir is not None:
        merged.train.run_dir = str(Path(args.run_dir))

    # --- apply CLI overrides (highest priority) ---
    apply_cli_overrides(merged, args)

    return merged


def _config_to_shallow_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    """Convert an ExperimentConfig to a plain dict, mirroring the structure
    produced by ``asdict_shallow`` / ``config.json``."""
    from dlm.config import asdict_shallow

    return asdict_shallow(cfg)


def resolve_checkpoint(run_dir: str | Path, prefix: str, explicit: str | None) -> Path:
    """Locate the checkpoint to evaluate.

    If ``explicit`` is given it is used directly; otherwise the newest
    ``<run_dir>/ckpt/<prefix>_step_*.pt`` (by sorted step-padded filename) is
    returned. Raises ``FileNotFoundError`` if nothing suitable exists.
    """
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        return path
    ckpt_dir = Path(run_dir) / "ckpt"
    candidates = sorted(ckpt_dir.glob(f"{prefix}_step_*.pt"))
    if not candidates:
        raise FileNotFoundError(
            f"no {prefix!r} checkpoints found under {ckpt_dir}; "
            "pass --checkpoint to point at one explicitly"
        )
    return candidates[-1]


def write_eval_metrics(
    run_dir: str | Path,
    metrics: dict[str, Any],
    prefix: str,
    *,
    output: str | None = None,
    cfg: ExperimentConfig | None = None,
) -> Path:
    """Write ``metrics`` to a JSON file and print a human-readable summary.

    When *cfg* is provided, the full merged eval config is also saved as
    ``eval_<prefix>_config.json`` in the same directory, so the exact
    parameters used for the eval run are recorded alongside the results.
    """
    dest = Path(output) if output is not None else Path(run_dir) / f"eval_{prefix}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[eval_{prefix}] metrics written to {dest}", flush=True)
    for key in sorted(metrics):
        print(f"  {key}: {metrics[key]}", flush=True)
    if cfg is not None:
        from dlm.config import asdict_shallow

        config_dest = dest.parent / f"eval_{prefix}_config.json"
        config_dest.write_text(
            json.dumps(asdict_shallow(cfg), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(f"[eval_{prefix}] config written to {config_dest}", flush=True)
    return dest
