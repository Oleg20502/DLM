from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from dlm.config import add_config_arg, load_config, validate_tae_noise_regime
from dlm.data import build_loader, finite_validation_pair_batches
from dlm.inference import sample_tokens
from dlm.losses import flow_targets, fm_mse_loss, prediction_to_x0, sample_flow_batch, vicreg_loss

from dlm.gen_eval import compute_generation_metrics
from dlm.modules import count_parameters

from dlm.tae import build_tae, load_tae_checkpoint
from dlm.tae_noise import reconstruction_sigma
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
from dlm.velocity import build_velocity_model


def flow_latents(tae, input_ids, cfg, *, training: bool):
    if cfg.tae.noise_regime == "probabilistic":
        return tae.sample_latents(input_ids, cfg.tae.sigma_encoder)
    return tae.encode(input_ids)


def use_ema_target(cfg) -> bool:
    """D4 is only meaningful when the online encoder is actually trainable."""
    return cfg.loss.end_to_end and cfg.loss.ema_encoder_target


def use_vicreg(cfg) -> bool:
    """D3 only has an effect when the online encoder is trainable."""
    return cfg.loss.end_to_end and cfg.loss.vicreg_weight > 0


def should_eval_tae(cfg) -> bool:
    """Whether flow validation should report standalone TAE reconstruction metrics."""
    return cfg.loss.end_to_end if cfg.train.eval_tae is None else bool(cfg.train.eval_tae)


def fixed_t_metric_suffix(t_value: float) -> str:
    text = f"{float(t_value):.4f}".rstrip("0").rstrip(".")
    return "t" + text.replace(".", "")


@torch.no_grad()
def update_ema(ema_tae, tae, decay: float) -> None:
    """In-place EMA update of ema_tae towards the online tae parameters."""
    ema_params = dict(ema_tae.named_parameters())
    for name, param in tae.named_parameters():
        ema_params[name].mul_(decay).add_(param.detach(), alpha=1.0 - decay)
    ema_buffers = dict(ema_tae.named_buffers())
    for name, buf in tae.named_buffers():
        ema_buffers[name].copy_(buf)


def fm_target_latents(tae, ema_tae, input_ids, cfg, *, training: bool):
    """Latents used to build the FM target/context.

    With D4 enabled these come from the (frozen) EMA encoder under no_grad, so
    no FM gradient reaches the online encoder; otherwise they come from the
    online encoder as before.
    """
    if ema_tae is not None:
        with torch.no_grad():
            return flow_latents(ema_tae, input_ids, cfg, training=training)
    return flow_latents(tae, input_ids, cfg, training=training)


def flow_step(tae, model, input_ids, cfg, ema_tae=None):
    latents = fm_target_latents(tae, ema_tae, input_ids, cfg, training=True)
    x_t, t, _, target = sample_flow_batch(latents, cfg.loss)
    pred = model(x_t, latents, t)

    raw_fm_mse = fm_mse_loss(pred, target)
    weight_velocity = cfg.loss.parameterization == "velocity" and cfg.loss.velocity_loss_weighting
    fm_loss = fm_mse_loss(
        pred,
        target,
        t=t,
        velocity_loss_weighting=weight_velocity,
    )
    x0_pred = prediction_to_x0(pred, x_t, t, cfg.loss.parameterization)
    logits = tae.decode(x0_pred)
    ce_loss, acc = cross_entropy_and_accuracy(logits, input_ids)
    loss = fm_loss + cfg.loss.latent_ce_weight * ce_loss
    if cfg.loss.end_to_end and cfg.loss.reconstruction_weight > 0:
        rec_loss, rec_metrics = tae.reconstruction_loss(input_ids, reconstruction_sigma(cfg, training=True))
        loss = loss + cfg.loss.reconstruction_weight * rec_loss
        tae_acc = rec_metrics["tae_acc"]
    else:
        rec_loss = torch.zeros_like(loss)
        tae_acc = torch.zeros_like(loss)
    if use_vicreg(cfg):
        # D3: regularize the *online* clean latents (with gradient) so the
        # encoder cannot collapse the latent space under FM/reconstruction.
        online_latents = tae.encode(input_ids)
        vicreg = vicreg_loss(
            online_latents,
            var_coeff=cfg.loss.vicreg_var_coeff,
            cov_coeff=cfg.loss.vicreg_cov_coeff,
            gamma=cfg.loss.vicreg_var_gamma,
        )
        loss = loss + cfg.loss.vicreg_weight * vicreg
    else:
        vicreg = torch.zeros_like(loss)
    return loss, {
        "fm_mse": raw_fm_mse.detach(),
        "fm_objective": fm_loss.detach(),
        "denoise_ce": ce_loss.detach(),
        "denoise_acc": acc.detach(),
        "tae_rec": rec_loss.detach(),
        "tae_acc": tae_acc.detach(),
        "vicreg": vicreg.detach(),
    }



def evaluate(tae, model, cfg, device, luts, distributed, rank, world_size, ema_tae=None):
    tae.eval()
    if ema_tae is not None:
        ema_tae.eval()
    model.eval()
    eval_tae = should_eval_tae(cfg)
    eval_t_values = [float(t_value) for t_value in cfg.train.eval_t_values]
    totals = torch.zeros(9, device=device, dtype=torch.float64)
    profile_totals = torch.zeros((len(eval_t_values), 9), device=device, dtype=torch.float64)
    if rank == 0:
        print("[eval_flow] computing validation metrics...", flush=True)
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
        for prev_ids, input_ids in tqdm(
            validation_batches,
            desc="[eval_flow] validation",
            unit="batch",
            dynamic_ncols=True,
            disable=rank != 0 or not sys.stdout.isatty(),
            file=sys.stdout,
        ):
            with autocast_context(device, cfg.train.precision):
                latents = flow_latents(ema_tae if ema_tae is not None else tae, input_ids, cfg, training=False)

                # Training may bias time toward zero; validation remains
                # uniform so aggregate metrics stay comparable across runs.
                x_t, t, _, target = sample_flow_batch(latents, cfg.loss, time_sampling_power=1.0)
                pred = model(x_t, latents, t)
                x0_pred = prediction_to_x0(pred, x_t, t, cfg.loss.parameterization)
                logits = tae.decode(x0_pred)
                ce_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    input_ids.reshape(-1),
                    reduction="sum",
                )
                if eval_tae:
                    # In the end-to-end regime the TAE is trainable, so monitor
                    # its standalone reconstruction quality (CE + accuracy).
                    rec_logits = tae(input_ids, reconstruction_sigma(cfg, training=False))
                    rec_sum = F.cross_entropy(
                        rec_logits.reshape(-1, rec_logits.size(-1)).float(),
                        input_ids.reshape(-1),
                        reduction="sum",
                    )
                    rec_correct = (rec_logits.argmax(dim=-1) == input_ids).sum()
                else:
                    rec_sum = torch.zeros((), device=device)
                    rec_correct = torch.zeros((), device=device)

                for i, t_value in enumerate(eval_t_values):
                    fixed_t = torch.full(latents.shape[:2], t_value, device=device, dtype=latents.dtype)
                    fixed_eps = torch.randn_like(latents)
                    fixed_x_t = fixed_t.unsqueeze(-1) * latents + (1 - fixed_t).unsqueeze(-1) * fixed_eps
                    fixed_target = flow_targets(latents, fixed_eps, cfg.loss.parameterization)
                    fixed_pred = model(fixed_x_t, latents, fixed_t)
                    fixed_x0_pred = prediction_to_x0(fixed_pred, fixed_x_t, fixed_t, cfg.loss.parameterization)
                    fixed_logits = tae.decode(fixed_x0_pred)
                    fixed_ce_sum = F.cross_entropy(
                        fixed_logits.reshape(-1, fixed_logits.size(-1)).float(),
                        input_ids.reshape(-1),
                        reduction="sum",
                    )
                    fixed_correct = (fixed_logits.argmax(dim=-1) == input_ids).sum()

                    fixed_pred_f = fixed_pred.float()
                    fixed_target_f = fixed_target.float()
                    fixed_x0_pred_f = fixed_x0_pred.float()
                    latents_f = latents.float()
                    profile_totals[i] += torch.stack(
                        [
                            (fixed_pred_f - fixed_target_f).square().sum().double(),
                            fixed_ce_sum.double(),
                            fixed_correct.double(),
                            fixed_x0_pred_f.norm(dim=-1).sum().double(),
                            (fixed_x0_pred_f - latents_f).square().sum().double(),
                            F.cosine_similarity(fixed_x0_pred_f, latents_f, dim=-1).sum().double(),
                            fixed_pred_f.norm(dim=-1).sum().double(),
                            fixed_target_f.norm(dim=-1).sum().double(),
                            F.cosine_similarity(fixed_pred_f, fixed_target_f, dim=-1).sum().double(),
                        ]
                    )
            fm_sum = (pred.float() - target.float()).square().sum()
            weight_velocity = cfg.loss.parameterization == "velocity" and cfg.loss.velocity_loss_weighting
            fm_objective_sum = (
                fm_mse_loss(
                    pred,
                    target,
                    t=t,
                    velocity_loss_weighting=weight_velocity,
                )
                * target.numel()
            )
            correct = (logits.argmax(dim=-1) == input_ids).sum()
            if luts is not None:
                bytes_sum = token_byte_count(prev_ids.reshape(-1), input_ids.reshape(-1), *luts).sum()
            else:
                bytes_sum = torch.zeros((), device=device)
            totals += torch.stack(
                [
                    fm_sum.double(),
                    fm_objective_sum.double(),
                    torch.tensor(float(target.numel()), device=device, dtype=torch.float64),
                    ce_sum.double(),
                    torch.tensor(float(input_ids.numel()), device=device, dtype=torch.float64),
                    correct.double(),
                    bytes_sum.double(),
                    rec_sum.double(),
                    rec_correct.double(),
                ]
            )
    totals = sum_across_ranks(totals, distributed)
    if profile_totals.numel() > 0:
        profile_totals = sum_across_ranks(profile_totals, distributed)
    (
        fm_sum,
        fm_objective_sum,
        fm_count,
        ce_sum,
        token_count,
        correct,
        byte_count,
        rec_sum,
        rec_correct,
    ) = totals.tolist()
    if token_count <= 0 or fm_count <= 0:
        raise RuntimeError("validation produced no usable tokens")
    fm = fm_sum / fm_count
    fm_objective = fm_objective_sum / fm_count
    ce = ce_sum / token_count
    rec = rec_sum / token_count
    loss = fm_objective + cfg.loss.latent_ce_weight * ce
    if cfg.loss.end_to_end and cfg.loss.reconstruction_weight > 0:
        loss += cfg.loss.reconstruction_weight * rec
    bpb = ce_sum / torch.log(torch.tensor(2.0)).item() / byte_count if luts is not None and byte_count > 0 else None
    tae.train(cfg.loss.end_to_end)
    model.train()
    metrics = {
        "val_loss": float(loss),
        "val_fm_mse": float(fm),
        "val_fm_objective": float(fm_objective),
        "val_denoise_ce": float(ce),
        "val_denoise_acc": float(correct / token_count),
        "val_denoise_bpb": bpb,
        "val_tokens": int(token_count),
        "val_bytes": int(byte_count) if luts is not None else None,
    }
    if eval_tae:
        # TAE reconstruction CE (val_tae_rec) and token accuracy (val_tae_acc).
        metrics["val_tae_rec"] = float(rec)
        metrics["val_tae_acc"] = float(rec_correct / token_count)
    for i, t_value in enumerate(eval_t_values):
        suffix = fixed_t_metric_suffix(t_value)
        (
            fixed_fm_sum,
            fixed_ce_sum,
            fixed_correct,
            fixed_x0_norm_sum,
            fixed_x0_mse_sum,
            fixed_x0_cos_sum,
            fixed_pred_norm_sum,
            fixed_target_norm_sum,
            fixed_pred_target_cos_sum,
        ) = profile_totals[i].tolist()
        metrics[f"val_fm_mse_{suffix}"] = float(fixed_fm_sum / fm_count)
        metrics[f"val_denoise_ce_{suffix}"] = float(fixed_ce_sum / token_count)
        metrics[f"val_denoise_acc_{suffix}"] = float(fixed_correct / token_count)
        metrics[f"val_x0_pred_norm_{suffix}"] = float(fixed_x0_norm_sum / token_count)
        metrics[f"val_x0_pred_norm_ratio_{suffix}"] = float((fixed_x0_norm_sum / token_count) / (cfg.tae.latent_dim**0.5))
        metrics[f"val_x0_mse_{suffix}"] = float(fixed_x0_mse_sum / fm_count)
        metrics[f"val_cos_x0_pred_x0_{suffix}"] = float(fixed_x0_cos_sum / token_count)
        metrics[f"val_pred_norm_{suffix}"] = float(fixed_pred_norm_sum / token_count)
        metrics[f"val_target_norm_{suffix}"] = float(fixed_target_norm_sum / token_count)
        metrics[f"val_pred_target_cos_{suffix}"] = float(fixed_pred_target_cos_sum / token_count)
    return metrics



def maybe_log_sample(tae, model, cfg, device, logger, rank):
    if rank != 0:
        return
    prompt = torch.zeros((1, 1), dtype=torch.long, device=device)
    was_tae_training = tae.training
    was_model_training = model.training
    tae.eval()
    model.eval()
    try:
        # Match the training autocast state so the (eager) flow model is invoked
        # with a consistent dtype; on CPU/fp32 this is a no-op.
        with autocast_context(device, cfg.train.precision):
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
    validate_tae_noise_regime(cfg.tae.noise_regime)
    device, distributed, rank, world_size, local_rank = setup_runtime(cfg)
    run_dir = resolve_run_dir(cfg)
    logger = JsonlLogger(run_dir, rank)
    logger.write_config(cfg)

    try:
        tae = build_tae(cfg.tae, cfg.data.vocab_size).to(device)
        if cfg.tae.checkpoint_path is not None:
            ckpt_path = Path(cfg.tae.checkpoint_path)
            if ckpt_path.is_file():
                load_tae_checkpoint(tae, str(ckpt_path), map_location=device)
            elif not cfg.loss.end_to_end and not cfg.data.synthetic_tokens:
                raise FileNotFoundError(f"TAE checkpoint not found: {ckpt_path}")
        elif not cfg.loss.end_to_end and not cfg.data.synthetic_tokens:
            raise ValueError("tae.checkpoint_path is required when loss.end_to_end is false")
        if not cfg.loss.end_to_end:
            tae.eval()
            for p in tae.parameters():
                p.requires_grad_(False)
        ema_tae = None
        if use_ema_target(cfg):
            ema_tae = build_tae(cfg.tae, cfg.data.vocab_size).to(device)
            ema_tae.load_state_dict(tae.state_dict())
            ema_tae.eval()
            for p in ema_tae.parameters():
                p.requires_grad_(False)
        flow_model = build_velocity_model(cfg.flow_model).to(device)

        base_trainable = torch.nn.ModuleList([flow_model] + ([tae] if cfg.loss.end_to_end else []))
        trainable_for_optim = base_trainable
        compiled_flow = maybe_compile(flow_model, cfg.train.compile, device)
        model = maybe_wrap_ddp(compiled_flow, distributed, device, local_rank)
        optimizer = optimizer_for(trainable_for_optim, cfg.train.learning_rate, cfg.train.weight_decay)
        scaler = grad_scaler_for(device, cfg.train.precision)
        train_loader = build_loader(cfg.data, split="train", rank=rank, world_size=world_size, device=device, seed=cfg.train.seed)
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
            agg = {
                "fm_mse": torch.zeros((), device=device),
                "fm_objective": torch.zeros((), device=device),
                "denoise_ce": torch.zeros((), device=device),
                "tae_rec": torch.zeros((), device=device),
                "tae_acc": torch.zeros((), device=device),
                "vicreg": torch.zeros((), device=device),
            }

            for micro in range(cfg.train.grad_accum_steps):
                if distributed:
                    model.require_backward_grad_sync = micro == cfg.train.grad_accum_steps - 1
                x, _ = train_loader.next_batch(cfg.train.train_batch_tokens, cfg.data.seq_len, cfg.train.grad_accum_steps)
                with autocast_context(device, cfg.train.precision):
                    loss, metrics = flow_step(tae, model, x, cfg, ema_tae=ema_tae)
                    loss = loss / cfg.train.grad_accum_steps
                scaler.scale(loss).backward()

                total_loss = total_loss + loss.detach()
                agg["fm_mse"] = agg["fm_mse"] + metrics["fm_mse"] / cfg.train.grad_accum_steps
                agg["fm_objective"] = (
                    agg["fm_objective"] + metrics["fm_objective"] / cfg.train.grad_accum_steps
                )
                agg["denoise_ce"] = agg["denoise_ce"] + metrics["denoise_ce"] / cfg.train.grad_accum_steps
                if cfg.loss.end_to_end:
                    agg["tae_rec"] = agg["tae_rec"] + metrics["tae_rec"] / cfg.train.grad_accum_steps
                    agg["tae_acc"] = agg["tae_acc"] + metrics["tae_acc"] / cfg.train.grad_accum_steps
                    agg["vicreg"] = agg["vicreg"] + metrics["vicreg"] / cfg.train.grad_accum_steps

            lr = set_lr(optimizer, cfg.train.learning_rate, step, cfg.train.iterations, cfg.train.warmup_steps)
            scaler.step(optimizer)
            scaler.update()
            if ema_tae is not None:
                update_ema(ema_tae, tae, cfg.loss.ema_decay)
            if step % cfg.train.log_every == 0 or step == cfg.train.iterations - 1:

                event = {
                    "event": "train",
                    "step": step,
                    "loss": float(sync_scalar(total_loss.detach(), distributed).item()),
                    "fm_mse": float(sync_scalar(agg["fm_mse"].detach(), distributed).item()),
                    "fm_objective": float(
                        sync_scalar(agg["fm_objective"].detach(), distributed).item()
                    ),
                    "denoise_ce": float(sync_scalar(agg["denoise_ce"].detach(), distributed).item()),
                    "lr": lr,
                }
                if cfg.loss.end_to_end:
                    event.update(
                        {
                            "tae_rec": float(sync_scalar(agg["tae_rec"].detach(), distributed).item()),
                            "tae_acc": float(sync_scalar(agg["tae_acc"].detach(), distributed).item()),
                        }
                    )
                    if use_vicreg(cfg):
                        event["vicreg"] = float(sync_scalar(agg["vicreg"].detach(), distributed).item())

                logger.log(event)
            if cfg.train.val_every > 0 and (step % cfg.train.val_every == 0 or step == cfg.train.iterations - 1):
                metrics = evaluate(tae, model, cfg, device, luts, distributed, rank, world_size, ema_tae=ema_tae)

                # Generation is autoregressive with an ever-growing sequence
                # length and runs without grads, so it must NOT go through the
                # torch.compile'd graph: the changing shapes plus the autocast
                # state flip vs. training would otherwise blow past
                # torch._dynamo's recompile limit (the "hit recompile_limit (8)"
                # warning). Use the eager `flow_model`, which shares weights with
                # the compiled/DDP module, so training stays compiled and fast.
                metrics.update(
                    compute_generation_metrics(
                        tae,
                        flow_model,
                        cfg,
                        device,
                        rank=rank,
                        dump_path=run_dir / "samples_flow.jsonl",
                        step=step,
                    )
                )


                metrics.update({"event": "val", "step": step})
                logger.log(metrics)
                if cfg.train.log_samples:
                    maybe_log_sample(tae, flow_model, cfg, device, logger, rank)


            if rank == 0 and cfg.train.save_every > 0 and (step % cfg.train.save_every == 0 or step == cfg.train.iterations - 1):
                save_limited_checkpoint(
                    {
                        "flow_model": flow_model.state_dict(),
                        "tae": tae.state_dict() if cfg.loss.end_to_end else None,
                        "ema_tae": ema_tae.state_dict() if ema_tae is not None else None,
                        "config": cfg.flow_model.__dict__,
                        "step": step,
                    },
                    run_dir=run_dir,
                    prefix="flow",
                    step=step,

                    save_total_limit=cfg.train.save_total_limit,
                )
        elapsed = time.perf_counter() - start
        logger.log({"event": "done_flow", "elapsed_seconds": round(elapsed, 3)})
    finally:
        logger.close()
        teardown_runtime(distributed)


if __name__ == "__main__":
    main()
