"""Standalone evaluation for a trained flow / diffusion language model.

Loads a flow checkpoint (and its TAE) and reports the same validation metrics
the trainer computes -- flow-matching MSE, denoising CE/accuracy, and, in the
end-to-end regime, TAE reconstruction (``val_tae_rec`` / ``val_tae_acc``) --
plus the generation-quality metrics (MAUVE, Gen. PPL, unigram entropy) when
those are enabled in the config.

Usage::

    python -m dlm.eval_flow --run_dir runs/my_run --config configs/eval_flow.yaml [--checkpoint path.pt]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dlm.config import validate_tae_noise_regime
from dlm.eval_common import add_eval_args, load_eval_config, resolve_checkpoint, write_eval_metrics
from dlm.gen_eval import compute_generation_metrics
from dlm.tae import build_tae, load_tae_checkpoint
from dlm.train_common import build_bpb_luts, resolve_run_dir, setup_runtime, teardown_runtime
from dlm.train_flow import evaluate, use_ema_target
from dlm.velocity import build_velocity_model


def _load_flow_checkpoint(cfg, tae, flow_model, ema_tae, ckpt_path, device):
    """Restore weights from a flow checkpoint dict.

    The trainer saves ``{"flow_model", "tae", "ema_tae", "config", "step"}``.
    ``tae``/``ema_tae`` are ``None`` unless the run was end-to-end, in which case
    the frozen TAE is loaded from ``cfg.tae.checkpoint_path`` instead.
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    if not isinstance(ckpt, dict) or "flow_model" not in ckpt:
        raise ValueError(f"{ckpt_path} does not look like a flow checkpoint")
    flow_model.load_state_dict(ckpt["flow_model"], strict=True)

    if ckpt.get("tae") is not None:
        tae.load_state_dict(ckpt["tae"], strict=True)
    elif cfg.tae.checkpoint_path is not None and Path(cfg.tae.checkpoint_path).is_file():
        load_tae_checkpoint(tae, cfg.tae.checkpoint_path, map_location=device)
    elif not cfg.data.synthetic_tokens:
        raise FileNotFoundError(
            "flow checkpoint has no TAE weights and tae.checkpoint_path is not a "
            "readable file; cannot evaluate without a decoder"
        )

    if ema_tae is not None and ckpt.get("ema_tae") is not None:
        ema_tae.load_state_dict(ckpt["ema_tae"], strict=True)
    return int(ckpt.get("step", 0))


def main() -> None:
    parser = argparse.ArgumentParser()
    add_eval_args(parser)
    args = parser.parse_args()
    cfg = load_eval_config(args)
    validate_tae_noise_regime(cfg.tae.noise_regime)
    device, distributed, rank, world_size, local_rank = setup_runtime(cfg)
    run_dir = resolve_run_dir(cfg)

    try:
        ckpt_path = resolve_checkpoint(run_dir, "flow", args.checkpoint)
        if rank == 0:
            print(f"[eval_flow] checkpoint: {ckpt_path}", flush=True)
        tae = build_tae(cfg.tae, cfg.data.vocab_size).to(device)
        flow_model = build_velocity_model(cfg.flow_model).to(device)
        ema_tae = build_tae(cfg.tae, cfg.data.vocab_size).to(device) if use_ema_target(cfg) else None

        step = _load_flow_checkpoint(cfg, tae, flow_model, ema_tae, str(ckpt_path), device)
        if ema_tae is not None:
            ema_tae.eval()
        luts = build_bpb_luts(cfg, device)

        metrics: dict = {}
        if args.val_metrics:
            metrics = evaluate(
                tae, flow_model, cfg, device, luts, distributed, rank, world_size, ema_tae=ema_tae
            )
            if rank == 0:
                print("[eval_flow] validation metrics done, starting generation eval...", flush=True)
        elif rank == 0:
            print("[eval_flow] skipping validation metrics (--val_metrics not set)", flush=True)
        metrics.update(
            compute_generation_metrics(
                tae,
                flow_model,
                cfg,
                device,
                rank=rank,
                dump_path=run_dir / "samples_flow_eval.jsonl",
                step=step,
            )
        )
        if rank == 0:
            metrics["checkpoint"] = str(ckpt_path)
            metrics["step"] = step
            write_eval_metrics(run_dir, metrics, "flow", output=args.output, cfg=cfg)
    finally:
        teardown_runtime(distributed)


if __name__ == "__main__":
    main()
