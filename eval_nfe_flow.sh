#!/bin/bash

#EXP="flow_dd_lin_e2e_10m_na_0.8_lcew_0_ema_target_noise"
# EXP="flow_dd_lin_e2e_10m_na_0.4_lcew_0_ema_target_x0_fix_na"
#EXP="flow_dd_lin_e2e_10m_na_0.8_lcew_0_ema_target_vel"
EXP="flow_dd_lin_e2e_10m_na_0.4_lcew_0.1_ema_target_x0_fix_na"

#for steps in 2 3 4 6 8 12 16 24 32; do
for steps in 1 2 4 8 16 32; do

echo "=== Running eval for ${steps} ODE steps ==="
echo ""

python -m dlm.eval_flow \
    --ode_steps $steps \
    --run_dir runs/${EXP} \
    --output "eval_results/${EXP}/eval_euler_${steps}_vs_rl_T=1.json" \
    --config configs/eval_flow.yaml

echo ""
done
