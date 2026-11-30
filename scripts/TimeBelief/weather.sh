#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
read -r -a horizons <<< "${HORIZONS:-96 192 336 720}"

for pred_len in "${horizons[@]}"; do
    "${PYTHON_BIN:-python3}" -u run_longExp.py \
        --is_training 1 \
        --model_id TimeBelief_Weather \
        --root_path "${DATA_ROOT:-./dataset}" \
        --data_path weather.csv \
        --data custom \
        --features M \
        --enc_in 21 \
        --seq_len 96 \
        --pred_len "$pred_len" \
        --seed 2026 \
        --allow_irregular_timestamps true \
        "$@"
done
