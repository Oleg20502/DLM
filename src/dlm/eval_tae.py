"""Standalone evaluation for a trained Token Autoencoder (TAE).

Loads a TAE checkpoint and reports the same reconstruction metrics the trainer
computes during validation (``val_tae_ce``, ``val_tae_acc``, ``val_tae_bpb``),
without running any training.

Usage::

    python -m dlm.eval_tae --run_dir runs/my_run --config configs/eval_tae.yaml [--checkpoint path.pt]
"""

from __future__ import annotations

import argparse

from dlm.config import validate_tae_noise_regime
from dlm.eval_common import add_eval_args, load_eval_config, resolve_checkpoint, write_eval_metrics
from dlm.tae import build_tae, load_tae_checkpoint
from dlm.train_common import build_bpb_luts, resolve_run_dir, setup_runtime, teardown_runtime
from dlm.train_tae import evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    add_eval_args(parser)
    args = parser.parse_args()
    cfg = load_eval_config(args)
    validate_tae_noise_regime(cfg.tae.noise_regime)
    device, distributed, rank, world_size, local_rank = setup_runtime(cfg)
    run_dir = resolve_run_dir(cfg)

    try:
        ckpt_path = resolve_checkpoint(run_dir, "tae", args.checkpoint)
        if rank == 0:
            print(f"[eval_tae] checkpoint: {ckpt_path}", flush=True)
        model = build_tae(cfg.tae, cfg.data.vocab_size).to(device)
        load_tae_checkpoint(model, str(ckpt_path), map_location=device)
        luts = build_bpb_luts(cfg, device)

        metrics: dict = {}
        if args.val_metrics:
            metrics = evaluate(model, cfg, device, luts, distributed, rank, world_size)
        elif rank == 0:
            print("[eval_tae] skipping validation metrics (--val_metrics not set)", flush=True)
        if rank == 0:
            metrics["checkpoint"] = str(ckpt_path)
            write_eval_metrics(run_dir, metrics, "tae", output=args.output, cfg=cfg)
    finally:
        teardown_runtime(distributed)


if __name__ == "__main__":
    main()
