#!/bin/bash
#SBATCH --job-name=trm-attn-sudoku
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# 0. Prepare Environment
export PYTHONUNBUFFERED=1
cd $SLURM_SUBMIT_DIR

# 1. Set up Environment Variables
export WANDB_MODE=offline

echo "Node: $(hostname)"
echo "Start Time: $(date)"
nvidia-smi

# 2. Run Single GPU Training (TRM-Attn Sudoku)
/home/ms1/22CS72P03/miniconda3/envs/torch_ankit/bin/python training/pretrain_trm.py \
 arch=trm \
 arch.num_state_classes=9 \
 data_paths="[data/sudoku-extreme-1k-aug-1000]" \
 global_batch_size=1024 \
 evaluators='[{name: "sudoku_evaluator@SudokuEvaluator"}]' \
 epochs=50000 \
 eval_interval=100 \
 checkpoint_every_eval=True \
 lr=1e-4 \
 puzzle_emb_lr=1e-4 \
 weight_decay=1.0 \
 puzzle_emb_weight_decay=1.0 \
 arch.mlp_t=False \
 arch.pos_encodings=rope \
 arch.L_layers=2 \
 arch.H_cycles=3 \
 arch.L_cycles=6 \
 ema=True \
 +run_name=trm_attn_sudoku
