from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dlm.config import add_config_arg, load_config
from dlm.data import build_loader
from dlm.inference import sample_tokens
from dlm.losses import fm_mse_loss, prediction_to_x0, sample_flow_batch
from dlm.modules import count_parameters
from dlm.tae import build_tae, load_tae_checkpoint
from dlm.tokenizer import ce_to_bpb, cross_entropy_and_accuracy
from dlm.train_common import (
    JsonlLogger,
    autocast_context,
    build_bpb_luts,
    grad_scaler_for,
    maybe_compile,
    maybe_wrap_ddp,
    optimizer_for,
    set_lr,
    setup_runtime,
    sync_scalar,
    teardown_runtime,
)
from dlm.velocity import build_velocity_model


def model_forward(model, x_t, latents, t):
    return model(x_t, latents, t)


def flow_step(tae, model, input_ids, cfg):
    latents = tae.encode(input_ids)
    x_t, t, _, target = sample_flow_batch(latents, cfg.loss)
    pred = model_forward(model, x_t, latents, t)
    fm_loss = fm_mse_loss(pred, target)
    x0_pred = prediction_to_x0(pred, x_t, t, cfg.loss.parameterization)
    logits = tae.decode(x0_pred)
    ce_loss, acc = cross_entropy_and_accuracy(logits, input_ids)
    loss = fm_loss + cfg.loss.latent_ce_weight * ce_loss
    if cfg.loss.end_to_end and cfg.loss.reconstruction_weight > 0:
        rec_loss, _ = tae.reconstruction_loss(input_ids)
        loss = loss + cfg.loss.reconstruction_weight * rec_loss
    else:
        rec_loss = torch.zeros_like(loss)
    return loss, {
        "fm_mse": fm_loss.detach(),
        "denoise_ce": ce_loss.detach(),
        "denoise_acc": acc.detach(),
        "tae_rec": rec_loss.detach(),
    }


def evaluate(tae, model, loader, cfg, device, luts, distributed):
    tae.eval()
    model.eval()
    with torch.inference_mode():
        x, _ = loader.next_batch(cfg.train.val_batch_tokens, cfg.data.seq_len, 1)
        with autocast_context(device, cfg.train.precision):
            loss, metrics = flow_step(tae, model, x, cfg)
        fm = sync_scalar(metrics["fm_mse"].detach(), distributed)
        ce = sync_scalar(metrics["denoise_ce"].detach(), distributed)
        acc = sync_scalar(metrics["denoise_acc"].detach(), distributed)
        bpb = ce_to_bpb(ce, x, x, luts)
    tae.train(cfg.loss.end_to_end)
    model.train()
    return {
        "val_loss": float(sync_scalar(loss.detach(), distributed).item()),
        "val_fm_mse": float(fm.item()),
        "val_denoise_ce": float(ce.item()),
        "val_denoise_acc": float(acc.item()),
        "val_denoise_bpb": bpb,
    }


def maybe_log_sample(tae, model, cfg, device, logger, rank):
    if rank != 0:
        return
    prompt = torch.zeros((1, 1), dtype=torch.long, device=device)
    was_tae_training = tae.training
    was_model_training = model.training
    tae.eval()
    model.eval()
    try:
        ids = sample_tokens(tae, model, prompt, cfg.inference, cfg.loss)
        logger.log({"event": "sample", "token_ids": ids[0].detach().cpu().tolist()})
    finally:
        tae.train(was_tae_training)
        model.train(was_model_training)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_config_arg(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device, distributed, rank, world_size, local_rank = setup_runtime(cfg)
    logger = JsonlLogger(cfg.train.run_dir, rank)
    logger.write_config(cfg)

    try:
        tae = build_tae(cfg.tae, cfg.data.vocab_size).to(device)
        ckpt_path = Path(cfg.tae.checkpoint_path)
        if ckpt_path.is_file():
            load_tae_checkpoint(tae, str(ckpt_path), map_location=device)
        elif not cfg.data.synthetic_tokens:
            raise FileNotFoundError(f"TAE checkpoint not found: {ckpt_path}")
        if not cfg.loss.end_to_end:
            tae.eval()
            for p in tae.parameters():
                p.requires_grad_(False)
        flow_model = build_velocity_model(cfg.flow_model).to(device)
        base_trainable = torch.nn.ModuleList([flow_model] + ([tae] if cfg.loss.end_to_end else []))
        trainable_for_optim = base_trainable
        compiled_flow = maybe_compile(flow_model, cfg.train.compile, device)
        model = maybe_wrap_ddp(compiled_flow, distributed, device, local_rank)
        optimizer = optimizer_for(trainable_for_optim, cfg.train.learning_rate, cfg.train.weight_decay)
        scaler = grad_scaler_for(device, cfg.train.precision)
        train_loader = build_loader(cfg.data, split="train", rank=rank, world_size=world_size, device=device, seed=cfg.train.seed)
        val_loader = build_loader(cfg.data, split="val", rank=rank, world_size=world_size, device=device, seed=cfg.train.seed)
        luts = build_bpb_luts(cfg, device)

        logger.log(
            {
                "event": "start_flow",
                "tae_params": count_parameters(tae),
                "flow_params": count_parameters(flow_model),
                "trainable_params": count_parameters(trainable_for_optim, trainable_only=True),
                "world_size": world_size,
                "device": str(device),
            }
        )
        start = time.perf_counter()
        for step in range(cfg.train.iterations):
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device)
            agg = {"fm_mse": torch.zeros((), device=device), "denoise_ce": torch.zeros((), device=device)}
            for micro in range(cfg.train.grad_accum_steps):
                if distributed:
                    model.require_backward_grad_sync = micro == cfg.train.grad_accum_steps - 1
                x, _ = train_loader.next_batch(cfg.train.train_batch_tokens, cfg.data.seq_len, cfg.train.grad_accum_steps)
                with autocast_context(device, cfg.train.precision):
                    loss, metrics = flow_step(tae, model, x, cfg)
                    loss = loss / cfg.train.grad_accum_steps
                scaler.scale(loss).backward()
                total_loss = total_loss + loss.detach()
                agg["fm_mse"] = agg["fm_mse"] + metrics["fm_mse"] / cfg.train.grad_accum_steps
                agg["denoise_ce"] = agg["denoise_ce"] + metrics["denoise_ce"] / cfg.train.grad_accum_steps
            lr = set_lr(optimizer, cfg.train.learning_rate, step, cfg.train.iterations, cfg.train.warmup_steps)
            scaler.step(optimizer)
            scaler.update()
            if step % cfg.train.log_every == 0 or step == cfg.train.iterations - 1:
                logger.log(
                    {
                        "event": "train",
                        "step": step,
                        "loss": float(sync_scalar(total_loss.detach(), distributed).item()),
                        "fm_mse": float(sync_scalar(agg["fm_mse"].detach(), distributed).item()),
                        "denoise_ce": float(sync_scalar(agg["denoise_ce"].detach(), distributed).item()),
                        "lr": lr,
                    }
                )
            if cfg.train.val_every > 0 and (step % cfg.train.val_every == 0 or step == cfg.train.iterations - 1):
                metrics = evaluate(tae, model, val_loader, cfg, device, luts, distributed)
                metrics.update({"event": "val", "step": step})
                logger.log(metrics)
                maybe_log_sample(tae, model.module if hasattr(model, "module") else model, cfg, device, logger, rank)
            if rank == 0 and cfg.train.save_every > 0 and (step % cfg.train.save_every == 0 or step == cfg.train.iterations - 1):
                run_dir = Path(cfg.train.run_dir)
                run_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "flow_model": flow_model.state_dict(),
                        "tae": tae.state_dict() if cfg.loss.end_to_end else None,
                        "config": cfg.flow_model.__dict__,
                        "step": step,
                    },
                    run_dir / "flow.pt",
                )
        elapsed = time.perf_counter() - start
        logger.log({"event": "done_flow", "elapsed_seconds": round(elapsed, 3)})
    finally:
        teardown_runtime(distributed)


if __name__ == "__main__":
    main()
