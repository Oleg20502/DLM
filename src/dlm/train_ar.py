"""Training entry point for the standard autoregressive transformer baseline.

This mirrors :mod:`dlm.train_flow` (runtime/DDP/AMP/logging/checkpointing) but
trains a plain causal LM with the next-token cross-entropy objective directly on
the SP-1024 token vocabulary. It reports the same generation-quality metrics
(MAUVE, generative perplexity, unigram entropy) as the flow trainer so the two
approaches can be compared directly.
"""

from __future__ import annotations

import argparse
import sys
import time

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from dlm.ar_model import build_ar_dd_model, build_ar_model
from dlm.ar_inference import ar_sample_tokens

from dlm.config import add_config_arg, load_config
from dlm.data import build_loader, finite_validation_pair_batches
from dlm.gen_eval import compute_generation_metrics_ar
from dlm.modules import count_parameters
from dlm.tokenizer import cross_entropy_and_accuracy, token_byte_count
from dlm.train_common import (
    JsonlLogger,
    autocast_context,
    build_bpb_luts,
    grad_scaler_for,
    maybe_compile,
    maybe_wrap_ddp,
    optimizer_for,
    resolve_run_dir,
    save_limited_checkpoint,
    set_lr,
    setup_runtime,
    sum_across_ranks,
    sync_scalar,
    teardown_runtime,
)


def ar_step(model, input_ids, target_ids):
    logits = model(input_ids)
    loss, acc = cross_entropy_and_accuracy(logits, target_ids)
    return loss, {"ce": loss.detach(), "acc": acc.detach()}


def evaluate(model, cfg, device, luts, distributed, rank, world_size):
    model.eval()
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    if rank == 0:
        print("[eval_ar] computing validation metrics...", flush=True)
    with torch.inference_mode():
        validation_batches = finite_validation_pair_batches(
            cfg.data,
            global_batch_tokens=cfg.train.val_batch_tokens,
            seq_len=cfg.data.seq_len,
            rank=rank,
            world_size=world_size,
            device=device,
            seed=cfg.train.seed,
        )
        for prev_ids, target_ids in tqdm(
            validation_batches,
            desc="[eval_ar] validation",
            unit="batch",
            dynamic_ncols=True,
            disable=rank != 0 or not sys.stdout.isatty(),
            file=sys.stdout,
        ):
            with autocast_context(device, cfg.train.precision):
                logits = model(prev_ids)
                ce_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    target_ids.reshape(-1),
                    reduction="sum",
                )
            correct = (logits.argmax(dim=-1) == target_ids).sum()
            if luts is not None:
                bytes_sum = token_byte_count(prev_ids.reshape(-1), target_ids.reshape(-1), *luts).sum()
            else:
                bytes_sum = torch.zeros((), device=device)
            totals += torch.stack(
                [
                    ce_sum.double(),
                    torch.tensor(float(target_ids.numel()), device=device, dtype=torch.float64),
                    correct.double(),
                    bytes_sum.double(),
                ]
            )
    totals = sum_across_ranks(totals, distributed)
    ce_sum, token_count, correct, byte_count = totals.tolist()
    if token_count <= 0:
        raise RuntimeError("validation produced no usable tokens")
    ce = ce_sum / token_count
    bpb = ce_sum / torch.log(torch.tensor(2.0)).item() / byte_count if luts is not None and byte_count > 0 else None
    model.train()
    return {
        "val_loss": float(ce),
        "val_ce": float(ce),
        "val_ppl": float(torch.exp(torch.tensor(ce)).item()),
        "val_acc": float(correct / token_count),
        "val_bpb": bpb,
        "val_tokens": int(token_count),
        "val_bytes": int(byte_count) if luts is not None else None,
    }


def maybe_log_sample(model, cfg, device, logger, rank):
    if rank != 0:
        return
    prompt = torch.zeros((1, 1), dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    try:
        # Match the training autocast dtype (bf16 on CUDA); no-op on CPU/fp32.
        with autocast_context(device, cfg.train.precision):
            ids = ar_sample_tokens(model, prompt, cfg.inference)
        logger.log({"event": "sample", "token_ids": ids[0].detach().cpu().tolist()})
    finally:
        model.train(was_training)



def main() -> None:
    parser = argparse.ArgumentParser()
    add_config_arg(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device, distributed, rank, world_size, local_rank = setup_runtime(cfg)
    run_dir = resolve_run_dir(cfg)
    logger = JsonlLogger(run_dir, rank)
    logger.write_config(cfg)

    try:
        if cfg.ar_model.variant == "decoder_decoder":
            ar_model = build_ar_dd_model(cfg.flow_model, cfg.tae, cfg.data.vocab_size).to(device)
        elif cfg.ar_model.variant == "transformer":
            ar_model = build_ar_model(cfg.ar_model, cfg.data.vocab_size).to(device)
        else:
            raise ValueError(f"unknown ar_model.variant {cfg.ar_model.variant!r}")

        compiled = maybe_compile(ar_model, cfg.train.compile, device)
        model = maybe_wrap_ddp(compiled, distributed, device, local_rank)
        optimizer = optimizer_for(ar_model, cfg.train.learning_rate, cfg.train.weight_decay)
        scaler = grad_scaler_for(device, cfg.train.precision)
        train_loader = build_loader(
            cfg.data, split="train", rank=rank, world_size=world_size, device=device, seed=cfg.train.seed
        )
        luts = build_bpb_luts(cfg, device)

        logger.log(
            {
                "event": "start_ar",
                "ar_params": count_parameters(ar_model),
                "trainable_params": count_parameters(ar_model, trainable_only=True),
                "world_size": world_size,
                "device": str(device),
            }
        )
        start = time.perf_counter()
        for step in range(cfg.train.iterations):
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device)
            agg = {"ce": torch.zeros((), device=device), "acc": torch.zeros((), device=device)}

            for micro in range(cfg.train.grad_accum_steps):
                if distributed:
                    model.require_backward_grad_sync = micro == cfg.train.grad_accum_steps - 1
                x, y = train_loader.next_batch(
                    cfg.train.train_batch_tokens, cfg.data.seq_len, cfg.train.grad_accum_steps
                )
                with autocast_context(device, cfg.train.precision):
                    loss, metrics = ar_step(model, x, y)
                    loss = loss / cfg.train.grad_accum_steps
                scaler.scale(loss).backward()

                total_loss = total_loss + loss.detach()
                agg["ce"] = agg["ce"] + metrics["ce"] / cfg.train.grad_accum_steps
                agg["acc"] = agg["acc"] + metrics["acc"] / cfg.train.grad_accum_steps

            lr = set_lr(optimizer, cfg.train.learning_rate, step, cfg.train.iterations, cfg.train.warmup_steps)
            scaler.step(optimizer)
            scaler.update()
            if step % cfg.train.log_every == 0 or step == cfg.train.iterations - 1:
                logger.log(
                    {
                        "event": "train",
                        "step": step,
                        "loss": float(sync_scalar(total_loss.detach(), distributed).item()),
                        "ce": float(sync_scalar(agg["ce"].detach(), distributed).item()),
                        "acc": float(sync_scalar(agg["acc"].detach(), distributed).item()),
                        "lr": lr,
                    }
                )
            if cfg.train.val_every > 0 and (step % cfg.train.val_every == 0 or step == cfg.train.iterations - 1):
                metrics = evaluate(model, cfg, device, luts, distributed, rank, world_size)
                # Generation is autoregressive (growing sequence length, no grad)
                # so it must NOT go through the torch.compile'd graph: the changing
                # shapes plus the autocast state flip vs. training would blow past
                # torch._dynamo's recompile limit. Use the eager `ar_model`, which
                # shares weights with the compiled/DDP module.
                metrics.update(
                    compute_generation_metrics_ar(
                        ar_model,
                        cfg,
                        device,
                        rank=rank,
                        dump_path=run_dir / "samples_ar.jsonl",
                        step=step,
                    )
                )

                metrics.update({"event": "val", "step": step})
                logger.log(metrics)
                if cfg.train.log_samples:
                    maybe_log_sample(ar_model, cfg, device, logger, rank)

            if rank == 0 and cfg.train.save_every > 0 and (step % cfg.train.save_every == 0 or step == cfg.train.iterations - 1):
                save_limited_checkpoint(
                    {
                        "ar_model": ar_model.state_dict(),
                        "config": cfg.ar_model.__dict__,
                        "step": step,
                    },
                    run_dir=run_dir,
                    prefix="ar",
                    step=step,
                    save_total_limit=cfg.train.save_total_limit,
                )
        elapsed = time.perf_counter() - start
        logger.log({"event": "done_ar", "elapsed_seconds": round(elapsed, 3)})
    finally:
        logger.close()
        teardown_runtime(distributed)


if __name__ == "__main__":
    main()
