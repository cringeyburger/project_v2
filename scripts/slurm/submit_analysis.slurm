#!/bin/bash
#SBATCH --job-name=trm-analysis
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/analysis_%j.out
#SBATCH --error=logs/analysis_%j.err

# Environment
export PYTHONUNBUFFERED=1
cd $SLURM_SUBMIT_DIR

# Paths
DATA_PATH="data/sudoku-extreme-1k-aug-1000"

# Checkpoint Paths (Hardcoded based on user info)
CKPT_ATTN="checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_mi_sudo_atn_h100/step_48820"
CKPT_MLP="checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/trm_mi_sudo_mlp_h100/step_48820"

echo "Running Analysis for TRM-Attention..."
/home/ms1/22CS72P03/miniconda3/envs/torch_ankit/bin/python analyze_trm.py \
    --checkpoint "$CKPT_ATTN" \
    --data_path "$DATA_PATH" \
    --output_dir "analysis_results/attn" \
    --steps 16

echo "Running Analysis for TRM-MLP..."
/home/ms1/22CS72P03/miniconda3/envs/torch_ankit/bin/python analyze_trm.py \
    --checkpoint "$CKPT_MLP" \
    --data_path "$DATA_PATH" \
    --output_dir "analysis_results/mlp" \
    --steps 16

echo "Done!"
