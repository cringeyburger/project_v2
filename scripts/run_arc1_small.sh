#!/bin/bash
# Small ARC-AGI-1 training run for timing/smoke test on single 5090
# Dataset: 400 training puzzles x 10 augments = ~18k examples
# Goal: verify training works, measure step speed, check loss descends

conda run -n torch python training/pretrain_trm.py \
  arch=trm \
  data_paths="[data/arc1-small-10aug]" \
  evaluators="[]" \
  global_batch_size=64 \
  epochs=10 \
  eval_interval=10 \
  arch.H_cycles=3 \
  arch.L_cycles=4 \
  arch.L_layers=2 \
  +run_name=arc1_small_timing_test \
  ema=False \
  lr=1e-4 \
  lr_min_ratio=1.0 \
  lr_warmup_steps=100 \
  puzzle_emb_lr=1e-2 \
  puzzle_emb_weight_decay=0.1 \
  weight_decay=0.1 \
  beta1=0.9 \
  beta2=0.95
