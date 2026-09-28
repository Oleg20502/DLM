#!/bin/bash

export CLEARML_WEB_HOST="https://app.clear.ml/"
export CLEARML_API_HOST="https://api.clear.ml"
export CLEARML_FILES_HOST="https://files.clear.ml"
export CLEARML_API_ACCESS_KEY="T99L09KXKJJQ4KIBI8TMMAWNLSTQJU"
export CLEARML_API_SECRET_KEY="YVO2Gj1Ywocb4ZgXdNHmOCMJ1eGArrYt0D7gk0kLVBW5GcBVd8bgy8piLkhn83G4FqY"


set -u
set -o pipefail

# List configs explicitly
CONFIGS=(
  # "configs/flow_dd_lin_e2e_ema_target_x0_rw_0.1.yaml"
  # "configs/flow_dd_lin_e2e_ema_target.yaml"
  # "configs/flow_dd_lin_e2e_ema_target_eps.yaml"
  # "configs/flow_dd_lin_e2e_ema_target_x0_na_0.8.yaml"
  "configs/flow_dd_lin_e2e_x0_na_0.4_tsp_2.yaml"
  "configs/flow_dd_lin_e2e_vel_weighted_na_0.4.yaml"
)

LOG_DIR="logs/night_runs_2"
mkdir -p "$LOG_DIR"

FAILED=0

for CONFIG in "${CONFIGS[@]}"; do
    NAME="$(basename "$CONFIG" .yaml)"
    LOG_FILE="$LOG_DIR/${NAME}.log"

    echo "========================================"
    echo "Starting experiment: $CONFIG"
    echo "Log file: $LOG_FILE"
    echo "Started at: $(date)"
    echo "========================================"

    python -m dlm.train_flow --config "$CONFIG" 2>&1 | tee "$LOG_FILE"

    EXIT_CODE=${PIPESTATUS[0]}

    echo "========================================"
    echo "Finished experiment: $CONFIG"
    echo "Exit code: $EXIT_CODE"
    echo "Finished at: $(date)"
    echo "========================================"

    if [[ "$EXIT_CODE" -ne 0 ]]; then
        echo "Experiment failed: $CONFIG"
        FAILED=1
        continue
    fi

done

if [[ "$FAILED" -ne 0 ]]; then
    echo "Some experiments failed."
    exit 1
fi

echo "All experiments completed successfully."

