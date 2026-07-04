"""Shared helpers for the standalone evaluation scripts.

The evaluation scripts (:mod:`dlm.eval_tae`, :mod:`dlm.eval_flow`,
:mod:`dlm.eval_ar`) reuse the exact ``evaluate(...)`` / generation-metric
routines from the trainers, but drive them from a saved checkpoint instead of a
live training loop. These helpers cover the plumbing common to all three:
argument parsing, checkpoint discovery, and writing the resulting metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dlm.config import add_config_arg


def add_eval_args(parser: argparse.ArgumentParser) -> None:
    """Add the CLI arguments shared by every eval script."""
    add_config_arg(parser)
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
        "--output",
        type=str,
        default=None,
        help=(
            "Where to write the eval metrics JSON. Defaults to "
            "<run_dir>/eval_<prefix>.json."
        ),
    )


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
) -> Path:
    """Write ``metrics`` to a JSON file and print a human-readable summary."""
    dest = Path(output) if output is not None else Path(run_dir) / f"eval_{prefix}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[eval_{prefix}] metrics written to {dest}", flush=True)
    for key in sorted(metrics):
        print(f"  {key}: {metrics[key]}", flush=True)
    return dest
