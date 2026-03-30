# Multi-Node Multi-GPU Training Guide (Slurm + PyTorch DDP)

This guide outlines the steps to set up a distributed training job from scratch on a Slurm cluster.

## 1. Prerequisites

- **Slurm Cluster**: Access to a cluster with multiple GPU nodes.
- **Shared Filesystem (NFS)**: Your code and data must be accessible at the *exact same path* on all nodes.
- **Python Environment**: A consistent environment (Conda/venv) available on all nodes.

## 2. Python Code Requirements (DDP)

Your training script must handle distributed initialization and synchronization.

### A. Imports

```python
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
```

### B. Initialization

Add this at the very start of your script:

```python
def init_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        
        # Robust Device Selection
        # If Slurm isolates GPUs (gpus-per-task=1), each process sees only 1 GPU (device 0).
        # If Slurm does NOT isolate (ntasks-per-node=N), process sees N GPUs.
        if torch.cuda.device_count() == 1:
            device_id = 0
        else:
            device_id = local_rank
            
        torch.cuda.set_device(device_id)
        
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        
        return rank, world_size, local_rank, device_id
    else:
        print("Not using distributed mode")
        return 0, 1, 0, 0

# Usage
rank, world_size, local_rank, device_id = init_distributed()
```

### C. Model Setup

Wrap your model with DDP. This handles gradient synchronization automatically.

```python
model = MyModel().cuda()
if world_size > 1:
    model = DDP(model, device_ids=[device_id])
```

### D. Data Loading

Use `DistributedSampler` to ensure each GPU gets a different slice of data.

```python
dataset = MyDataset(...)
sampler = torch.utils.data.distributed.DistributedSampler(
    dataset, 
    num_replicas=world_size, 
    rank=rank,
    shuffle=True
)
dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
```

### E. Logging & Checkpointing

Only perform these actions on the main process (`rank == 0`).

```python
if rank == 0:
    print(f"Loss: {loss.item()}")
    torch.save(model.state_dict(), "checkpoint.pt")
```

### F. Metric Reduction (CRITICAL)

If you calculate metrics (like accuracy) locally, you must sync them before logging.
**Pitfall**: Ensure tensors being reduced have the **same shape** on all ranks.

```python
# Example: Average loss across all GPUs
loss_tensor = torch.tensor(loss_value).cuda()
dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
avg_loss = loss_tensor.item() / world_size
```

## 3. Slurm Submission Script

Create a file named `submit.slurm`.

```bash
#!/bin/bash
#SBATCH --job-name=my-training-job
#SBATCH --partition=gpu_partition   # Ask your admin for the partition name
#SBATCH --nodes=2                   # Number of nodes
#SBATCH --ntasks-per-node=2         # Number of GPUs per node
#SBATCH --gpus-per-node=2           # Same as above (usually)
#SBATCH --cpus-per-task=8           # CPU cores per GPU
#SBATCH --time=24:00:00             # Max runtime
#SBATCH --output=logs/%x_%j.out     # Standard output log
#SBATCH --error=logs/%x_%j.err      # Error log

# 1. Environment Setup
export PYTHONUNBUFFERED=1
# Disable torch.compile if you face Triton cache errors on NFS
export DISABLE_COMPILE=1 

# 2. Network Configuration (Crucial for Multi-Node)
# Find the interface that connects nodes (often eth0, ib0, or ens...)
# You can try running `ip route` on a login node to guess, or ask admin.
export NETWORK_INTERFACE=$(ip route get 8.8.8.8 | awk '{print $5; exit}')

export GLOO_SOCKET_IFNAME=$NETWORK_INTERFACE
export NCCL_SOCKET_IFNAME=$NETWORK_INTERFACE

# 3. Master Node Setup (For PyTorch to find rank 0)
export MASTER_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
# Get IP of master node
export MASTER_ADDR=$(srun --nodes=1 --ntasks=1 -w "$MASTER_NODE" hostname --ip-address)
export MASTER_PORT=29500
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))

echo "Master: $MASTER_NODE ($MASTER_ADDR)"
echo "World Size: $WORLD_SIZE"

# 4. Run Command
# srun launches the script on ALL nodes/GPUs automatically.
# It sets SLURM_PROCID (rank) and SLURM_LOCALID (local_rank).

srun bash -c '
 export RANK=$SLURM_PROCID
 export LOCAL_RANK=$SLURM_LOCALID
 
 /path/to/your/conda/env/bin/python train.py \
   --batch_size 64 \
   --epochs 100
'
```

## 4. Common Pitfalls & Debugging

1. **Triton Cache / `torch.compile`**:
    - **Symptom**: `Permission denied` or file locking errors in `~/.triton/cache`.
    - **Fix**: Set `export DISABLE_COMPILE=1` or configure a unique cache dir per rank.

2. **Network Interface**:
    - **Symptom**: Training hangs at `dist.init_process_group` or times out.
    - **Fix**: Ensure `NCCL_SOCKET_IFNAME` is set to the correct high-speed interface (e.g., InfiniBand `ib0` or fast Ethernet). Don't use `lo` (loopback).

3. **Metric Mismatch**:
    - **Symptom**: `RuntimeError: Detected mismatch between collectives on ranks`.
    - **Fix**: Ensure `dist.all_reduce` or `dist.reduce` is called with tensors of the **exact same shape** on every GPU. Do not conditionally add keys to a dictionary that you plan to reduce.

4. **Zombie Processes**:
    - **Symptom**: "Address already in use" on restart.
    - **Fix**: Use `scancel <jobid>` to kill the job. If processes persist, you might need to ssh into nodes and `kill -9` manually (rare if Slurm is configured well).

## 5. Heterogeneous / Partial Node Allocation

If you want to use a specific number of GPUs (e.g., 4) scattered across nodes that might be partially occupied (e.g., 1 GPU free on Node A, 1 on Node B, 2 on Node C), modify your Slurm script:

### Changes to `#SBATCH`

Remove fixed node topology and request total tasks/GPUs instead.

```bash
#SBATCH --ntasks=4                  # Total number of GPUs needed
#SBATCH --gpus-per-task=1           # 1 GPU per task
#SBATCH --cpus-per-task=8           # CPU cores per GPU
#SBATCH --nodes=1-4                 # Allow Slurm to pick between 1 and 4 nodes
#SBATCH --ntasks-per-node=1-2       # Optional: Constraints if needed
```

### Changes to `WORLD_SIZE` Calculation

Do **not** calculate world size using `SLURM_NNODES * SLURM_NTASKS_PER_NODE` because `ntasks-per-node` might vary or be undefined. Use `SLURM_NTASKS` instead.

```bash
# Correct way for heterogeneous jobs
export WORLD_SIZE=$SLURM_NTASKS
```
