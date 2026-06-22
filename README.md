# Diffusion LoopLM

Latent flow-matching language model experiments based on `Diffusion_LoopLM.pdf`.
The project uses the same cached FineWeb SP-1024 data layout as OpenAI
Parameter Golf, but does not include an autoregressive trainer.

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

## CPU Smoke Tests

```
conda run -n torch pytest
conda run -n torch python -m dlm.train_tae --config configs/smoke_tae_cpu.yaml
conda run -n torch python -m dlm.train_flow --config configs/smoke_flow_cpu.yaml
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
- `tae.sigma_encoder` controls Gaussian encoder noise: `x = e(y) +
  sigma_encoder * eps`. `tae.noise_regime: probabilistic` samples noisy latents
  anywhere the TAE latent is used. `tae.noise_regime: noise_augmentation` uses
  noise only for reconstruction training regularization and keeps flow/eval
  latents clean. The default sigma `0.0` recovers clean reconstruction.
- Transformer TAE and flow models use RoPE attention positions, not learned
  position embeddings.
- Transformer feed-forward blocks and tokenwise MLP TAE hidden layers use SwiGLU.
- CE/BPB is a teacher-forced proxy from decoded denoised latents, not an official
  autoregressive Parameter Golf score.
- `sentencepiece` is required for real tokenizer/BPB runs.
