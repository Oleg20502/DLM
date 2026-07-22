#!/bin/bash


EXP="ar_dd_lin_10m"
OUTPUT="eval_ar.json"

python -m dlm.eval_ar \
    --run_dir runs/${EXP} \
    --output runs/${EXP}/${OUTPUT} \
    --config configs/eval_ar.yaml \
    --val_metrics
