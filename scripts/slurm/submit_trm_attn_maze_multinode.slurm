#!/bin/bash
#SBATCH --job-name=trm-mi-maze-atn-multi
#SBATCH --partition=gpu_l40
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# 0. Prepare Environment
export PYTHONUNBUFFERED=1
export DISABLE_COMPILE=1
cd $SLURM_SUBMIT_DIR

# 1. Set up Distributed Environment Variables
set -x

# Find the primary network interface
export NETWORK_INTERFACE=$(ip route get 8.8.8.8 | awk '{print $5; exit}')
if [ -z "$NETWORK_INTERFACE" ]; then
    export NETWORK_INTERFACE=$(ip -o link show | awk -F': ' '{print $2}' | grep -v "lo" | head -n 1)
fi

export GLOO_SOCKET_IFNAME=$NETWORK_INTERFACE
export NCCL_SOCKET_IFNAME=$NETWORK_INTERFACE
export TP_SOCKET_IFNAME=$NETWORK_INTERFACE

# Get Master Node Info
export MASTER_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR=$(ip -4 addr show dev $NETWORK_INTERFACE | grep inet | awk '{print $2}' | cut -d/ -f1 | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))

export WANDB_MODE=offline
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL

echo "MASTER_NODE: $MASTER_NODE"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "WORLD_SIZE: $WORLD_SIZE"

# 2. Run Command
srun bash -c '
 export RANK=$SLURM_PROCID
 export LOCAL_RANK=$SLURM_LOCALID
 
 echo "Node: $(hostname) | Rank: $RANK | Local Rank: $LOCAL_RANK"
 nvidia-smi
 
 /home/ms1/22CS72P03/miniconda3/envs/torch_ankit/bin/python training/pretrain_trm.py \
  arch=trm \
  data_paths="[data/maze-30x30-hard-1k]" \
  global_batch_size=1024 \
  evaluators="[{'name': 'maze_evaluator@MazeEvaluator'}]" \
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
  arch.L_cycles=4 \
  ema=True \
  +run_name="trm_mi_maze_atn_multi"
'
