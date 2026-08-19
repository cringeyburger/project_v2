#!/bin/bash
# ARC-AGI-1 intensive run on 40-puzzle subset
# Dataset: 40 training puzzles x 1000 augments
# Training split: 40 groups, ~2 steps/epoch at batch=64
# Test split: 40 test inputs (held-out from same puzzles)
#
# Timing estimate (L_cycles=6, ~3.8 steps/sec): ~4 hours for 30,000 epochs
# Each puzzle embedding seen ~30x on average — enough to actually converge

# Prompt for experiment description
echo ""
echo "What is this experiment about?"
read -r DESCRIPTION

# Generate timestamped run name
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_NAME="arc40_intensive_${TIMESTAMP}"

# Project name is auto-derived from data path basename
PROJECT_NAME="Arc40-1000aug-ACT-torch"
LOG_DIR="logs/${PROJECT_NAME}/${RUN_NAME}"

# Save description before training starts
mkdir -p "${LOG_DIR}"
echo "${DESCRIPTION}" > "${LOG_DIR}/description.txt"
echo ""
echo "Run: ${RUN_NAME}"
echo "Logs: ${LOG_DIR}"
echo "Description saved to ${LOG_DIR}/description.txt"
echo ""

conda run --no-capture-output -n torch python -u training/pretrain_trm.py \
  arch=trm \
  data_paths="[data/arc40-1000aug]" \
  data_paths_test="[data/arc40-1000aug]" \
  evaluators="[{name: 'arc@ARC'}]" \
  global_batch_size=64 \
  epochs=30000 \
  eval_interval=1000 \
  checkpoint_every_eval=True \
  arch.H_cycles=3 \
  arch.L_cycles=6 \
  arch.L_layers=2 \
  +run_name="${RUN_NAME}" \
  ema=False \
  lr=1e-4 \
  lr_min_ratio=1.0 \
  lr_warmup_steps=200 \
  puzzle_emb_lr=1e-2 \
  puzzle_emb_weight_decay=0.1 \
  weight_decay=0.1 \
  beta1=0.9 \
  beta2=0.95
