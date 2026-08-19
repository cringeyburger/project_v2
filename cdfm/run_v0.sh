#!/bin/bash
set -e
cd "$(dirname "$0")/.."

echo "=== CDFM V0 Training ==="
echo "Start: $(date)"

python -m cdfm.train \
    --source        rearc \
    --n_demos       1 \
    --batch_size    8 \
    --grad_accum    4 \
    --total_steps   100000 \
    --warmup_steps  1000 \
    --lr            3e-4 \
    --n_layers      12 \
    --d_model       512 \
    --eval_source   arc1_train \
    --n_eval_puzzles 40 \
    --k_max_eval    25 \
    --num_workers   4 \
    --out_dir       checkpoints/cdfm_v0 \
    --run_name      k1_rearc_v0

echo "End: $(date)"
