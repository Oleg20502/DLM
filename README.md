# Diffusion LoopLM

Latent flow-matching language model experiments based on `Diffusion_LoopLM.pdf`.
The project uses the same cached FineWeb SP-1024 data layout as OpenAI
Parameter Golf. A standard autoregressive (AR) transformer baseline is included
so the diffusion/flow-matching LM can be compared head-to-head on MAUVE,
generative perplexity, and unigram entropy.

## Setup

```
conda activate torch
pip install -r requirements.txt
pip install -e .
```

The local Windows machine does not have CUDA, so use it for unit tests and tiny CPU
smoke runs. Full training is intended for a CUDA node, for example 8xH100 with
`torchrun`.

## Data

Download the Parameter Golf SP-1024 cached FineWeb export:

```
python -m dlm.download_data --variant sp1024 --train-shards 1
```

This creates:

- `data/datasets/fineweb10B_sp1024/`
- `data/tokenizers/fineweb_1024_bpe.model`

For remote GPU training, omit `--train-shards 1` or request more shards.

## Train A Token Autoencoder

```
python -m dlm.train_tae --config configs/tae_linear_sp1024.yaml
```

## Train A Flow Model

```
python -m dlm.train_flow --config configs/flow_mix_10m.yaml
```

Available flow configs include target mixing, decoder-decoder, the PDF-style
two-stream shared-K/V block, and `two_stream_independent`, a larger two-stream
variant with separate attention projections per stream.

On a CUDA node:

```bash
torchrun --standalone --nproc_per_node=8 -m dlm.train_flow --config configs/flow_mix_10m.yaml
```

## Train An Autoregressive Baseline

A standard causal-LM baseline (RoPE causal self-attention + RMSNorm + SwiGLU,
the same `TransformerBlock` used by the flow models) is trained with the
next-token cross-entropy objective directly on the SP-1024 token vocabulary.
This is the comparison point for the diffusion/flow-matching LM.

```
python -m dlm.train_ar --config configs/ar_10m.yaml
```

On a CUDA node:

```bash
torchrun --standalone --nproc_per_node=8 -m dlm.train_ar --config configs/ar_10m.yaml
```

`configs/ar_10m.yaml` is sized (~10M params) to match `configs/flow_mix_10m.yaml`.
Both trainers emit the same validation metric keys to JSONL/W&B/TensorBoard
(`val_mauve`, `val_gen_ppl`, `val_unigram_entropy`, plus token CE / accuracy /
BPB), so flow vs. AR runs can be compared directly. Enable `mauve` / `gen_eval`
in the flow config too (see below) to get matching generation metrics.

## Comparing The Diffusion LM Against The AR Baseline

The diffusion (flow-matching) LM and the AR baseline are compared on
model-generated continuations using identical prompts/references from the
validation set:

- **MAUVE** (`val_mauve`): higher is better; distributional similarity to the
  human reference text.
- **Generative perplexity** (`val_gen_ppl`): lower is better; fluency under a
  frozen reference LM (GPT-2 Large by default).
- **Unigram entropy** (`val_unigram_entropy`, nats): higher means more diverse,
  less degenerate/repetitive generations.

Enable the metrics in both the flow and AR configs:

```yaml
mauve:
  enabled: true
gen_eval:
  enabled: true
  gen_ppl: true
  unigram_entropy: true
```

## Standalone Evaluation

Once a model is trained, evaluate a saved checkpoint offline (no training loop)
with the standalone eval scripts. Each reuses the trainer's own `evaluate(...)`
and reports the same metric keys, then writes them to
`<run_dir>/eval_<prefix>.json`:

```
python -m dlm.eval_tae  --config configs/eval_tae.yaml
python -m dlm.eval_flow --config configs/eval_flow.yaml
python -m dlm.eval_ar   --config configs/eval_ar.yaml
```

When `--checkpoint` is omitted the newest `<run_dir>/ckpt/<prefix>_step_*.pt` is
used; pass `--checkpoint path.pt` to evaluate a specific one, and `--output
path.json` to override where the metrics are written. The flow eval reports the
flow-matching MSE, denoising CE/accuracy and (in the end-to-end regime) the TAE
reconstruction metrics; the flow and AR evals additionally compute MAUVE / Gen.
PPL / unigram entropy when those are enabled in the config.

### Dumping Generated Samples

To inspect what a model generates, enable sample dumping in the config. The
generated continuations (and their reference text) are written to a JSONL file,
one record per line (`index`, `reference`, `generated`, `num_tokens`, and, when
available, `step`). This is **off by default**:

```yaml
gen_eval:
  enabled: true
  dump_samples: true
  # Optional; defaults to <run_dir>/samples_<flow|ar>_eval.jsonl (eval scripts)
  # or <run_dir>/samples_<flow|ar>.jsonl (during training).
  dump_samples_path: null
```

## CPU Smoke Tests


```
conda run -n torch pytest
conda run -n torch python -m dlm.train_tae --config configs/smoke_tae_cpu.yaml
conda run -n torch python -m dlm.train_flow --config configs/smoke_flow_cpu.yaml
conda run -n torch python -m dlm.train_ar --config configs/smoke_ar_cpu.yaml
```

## Experiment Logging

JSONL logging is enabled by default. Additional backends are optional and lazy-loaded:

```yaml
train:
  runs_dir: runs

logging:
  backends: [jsonl, tensorboard, wandb, trackio, clearml]
  project: diffusion-looplm
  run_name: flow_mix_10m_seed1337
  group: flow_10m
  wandb_entity: null
  wandb_mode: offline
  trackio_space_id: null
```

When `train.run_dir` is omitted, artifacts are written under
`<train.runs_dir>/<logging.run_name>/`. TensorBoard defaults to that run
directory's `tensorboard/` subdirectory. Set `train.run_dir` or
`logging.tensorboard_dir` only when you need an explicit override.

Install tracking extras when needed:

```
pip install -e ".[tracking]"
```

## MAUVE Evaluation

MAUVE is optional because it is much heavier than scalar validation metrics. Enable it in a config:

```yaml
mauve:
  enabled: true
  num_samples: 128
  batch_size: 4
  prompt_tokens: 32
  continuation_tokens: 64
  max_text_length: 256
  featurize_model_name: gpt2-large
  device_id: 0
```

Install the extra dependency when needed:

```
pip install -e ".[mauve]"
```

## Notes

- Flow training defaults to a frozen, separately pretrained token autoencoder.
- The AR baseline operates directly on the SP-1024 token vocabulary (no token
  autoencoder / latent space); its `val_ppl`/`val_bpb` are exact teacher-forced
  scores, while the flow model reports a teacher-forced proxy from decoded
  denoised latents.
- `tae.sigma_encoder` controls Gaussian encoder noise: `x = e(y) +
  sigma_encoder * eps`. `tae.noise_regime: probabilistic` samples noisy latents
  anywhere the TAE latent is used. `tae.noise_regime: noise_augmentation` uses
  noise only for reconstruction training regularization and keeps flow/eval
  latents clean. The default sigma `0.0` recovers clean reconstruction.
- Transformer TAE, flow, and AR models use RoPE attention positions, not learned
  position embeddings.
- Transformer feed-forward blocks and tokenwise MLP TAE hidden layers use SwiGLU.
- CE/BPB for the flow model is a teacher-forced proxy from decoded denoised
  latents, not an official autoregressive Parameter Golf score.
- Flow-time emphasis is configurable without changing the interpolation path:

  ```yaml
  loss:
    # Training samples t = u ** rho. Values > 1 emphasize small/high-noise t.
    time_sampling_power: 2.0
    # Only affects velocity prediction; applies the x0-equivalent (1-t)^2 loss.
    velocity_loss_weighting: true
  inference:
    # Solver grid t_i = (i / ode_steps) ** rho.
    time_grid_power: 1.5
  ```

  Defaults are `1.0`, `false`, and `1.0`, respectively, which preserve uniform
  training times, unweighted FM MSE, and a uniform ODE grid. Random-time
  validation remains uniform even when training uses biased time sampling;
  `val_fm_mse` is raw MSE and `val_fm_objective` is the configured objective.
- `sentencepiece` is required for real tokenizer/BPB runs.
