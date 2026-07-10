#!/bin/bash


EXP="flow_dd_lin_e2e_10m_na_0.8_lcew_0_ema_target_noise"
OUTPUT="eval_euler_8.json"

python -m dlm.eval_flow \
    --run_dir runs/${EXP} \
    --output runs/${EXP}/${OUTPUT} \
    --config configs/eval_flow.yaml
