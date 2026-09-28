#!/bin/bash


#EXP="flow_dd_lin_e2e_10m_na_0.8_lcew_0_ema_target_noise"
EXP="flow_dd_lin_e2e_10m_na_0.4_tsp_2.0_x0"
# OUTPUT="eval_euler_32_rl.json"

python -m dlm.eval_flow \
    --run_dir runs/${EXP} \
    --output "eval_results/${EXP}/tgp_3/eval_euler_32_vs_rl_T=1.json" \
    --config configs/eval_flow.yaml
