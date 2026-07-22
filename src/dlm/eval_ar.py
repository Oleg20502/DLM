"""Standalone evaluation for a trained autoregressive transformer baseline.

Loads an AR checkpoint and reports the same validation metrics the trainer
computes (``val_ce`` / ``val_ppl`` / ``val_acc`` / ``val_bpb``) plus the
generation-quality metrics (MAUVE, Gen. PPL, unigram entropy) when those are
enabled in the config.

Usage::

    python -m dlm.eval_ar --run_dir runs/my_run --config configs/eval_ar.yaml [--checkpoint path.pt]
"""

from __future__ import annotations

import argparse

from dlm.ar_model import build_ar_dd_model, build_ar_model, load_ar_checkpoint
from dlm.eval_common import add_eval_args, load_eval_config, resolve_checkpoint, write_eval_metrics
from dlm.gen_eval import compute_generation_metrics_ar
from dlm.train_ar import evaluate
from dlm.train_common import build_bpb_luts, resolve_run_dir, setup_runtime, teardown_runtime


def main() -> None:
    parser = argparse.ArgumentParser()
    add_eval_args(parser)
    args = parser.parse_args()
    cfg = load_eval_config(args)
    device, distributed, rank, world_size, local_rank = setup_runtime(cfg)
    run_dir = resolve_run_dir(cfg)

    try:
        ckpt_path = resolve_checkpoint(run_dir, "ar", args.checkpoint)
        if rank == 0:
            print(f"[eval_ar] checkpoint: {ckpt_path}", flush=True)
        if cfg.ar_model.variant == "decoder_decoder":
            model = build_ar_dd_model(cfg.flow_model, cfg.tae, cfg.data.vocab_size).to(device)
        elif cfg.ar_model.variant == "transformer":
            model = build_ar_model(cfg.ar_model, cfg.data.vocab_size).to(device)
        else:
            raise ValueError(f"unknown ar_model.variant {cfg.ar_model.variant!r}")

        load_ar_checkpoint(model, str(ckpt_path), map_location=device)
        luts = build_bpb_luts(cfg, device)

        metrics: dict = {}
        if args.val_metrics:
            metrics = evaluate(model, cfg, device, luts, distributed, rank, world_size)
            if rank == 0:
                print("[eval_ar] validation metrics done, starting generation eval...", flush=True)
        elif rank == 0:
            print("[eval_ar] skipping validation metrics (--val_metrics not set)", flush=True)
        metrics.update(
            compute_generation_metrics_ar(
                model,
                cfg,
                device,
                rank=rank,
                dump_path=run_dir / "samples_ar_eval.jsonl",
            )
        )
        if rank == 0:
            metrics["checkpoint"] = str(ckpt_path)
            write_eval_metrics(run_dir, metrics, "ar", output=args.output, cfg=cfg)
    finally:
        teardown_runtime(distributed)


if __name__ == "__main__":
    main()
