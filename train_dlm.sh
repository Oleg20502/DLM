#!/bin/bash

export CLEARML_WEB_HOST="https://app.clear.ml/"
export CLEARML_API_HOST="https://api.clear.ml"
export CLEARML_FILES_HOST="https://files.clear.ml"
export CLEARML_API_ACCESS_KEY="T99L09KXKJJQ4KIBI8TMMAWNLSTQJU"
export CLEARML_API_SECRET_KEY="YVO2Gj1Ywocb4ZgXdNHmOCMJ1eGArrYt0D7gk0kLVBW5GcBVd8bgy8piLkhn83G4FqY"


python -m dlm.train_flow --config configs/flow_dd_lin_e2e_ema_target_x0_lcew_1.0.yaml
