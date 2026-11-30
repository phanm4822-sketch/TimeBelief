#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
read -r -a horizons <<< "${HORIZONS:-96 192 336 720}"

for pred_len in "${horizons[@]}"; do
    "${PYTHON_BIN:-python3}" -u run_longExp.py \
        --is_training 1 \
        --model_id TimeBelief \
        --root_path "${DATA_ROOT:-./dataset}" \
        --data_path ETTh2.csv \
        --data ETTh2 \
        --features M \
        --enc_in 7 \
        --seq_len 96 \
        --pred_len "$pred_len" \
        --seed 2026 \
        "$@"
done
