# HPC, Slurm, and Multi-Node Configuration

Training these recurrent models required significant computational resources. We utilized a mix of local prototyping and High-Performance Computing (HPC) clusters equipped with H100 and L40 GPUs.

## 1. Local Prototyping (RTX 5090)
Before launching massive cluster jobs, we verified architectures locally.
- **Scripts:** `run_trm_local_verify.sh`, `run_sure_v9-1_local.sh`.
- **Methodology:** 
  - Scaled down the batch size (e.g., 128 instead of 1024).
  - Increased evaluation frequency (e.g., `eval_interval=100`) to quickly observe training dynamics.
  - Verified PyTorch compilation (`TORCH_LOGS="graph_breaks"`) and basic loss curves.

## 2. Slurm Cluster Submission (H100 & L40 Nodes)
We transitioned to Slurm for Distributed Data Parallel (DDP) training.

### Single-Node Configuration
For single-node, multi-GPU training (e.g., 4x H100s), we successfully utilized `torchrun`:
```bash
torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 pretrain_trm.py \
  ...args...
```

### Multi-Node Configuration (The L40s Setup)
Scaling to multiple nodes (e.g., 2 nodes, 2 L40 GPUs per node = 4 GPUs total) required manual explicit environment setup, as `torchrun` cross-node discovery was unreliable in our cluster environment.

#### The `srun` Architecture
We relied on Slurm's `srun` to spawn tasks, injecting the required `torch.distributed` environment variables directly into the bash context of each task:

```bash
# Set in the overall batch script:
export MASTER_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR=$(ip -4 addr show dev $NETWORK_INTERFACE | grep inet | awk '{print $2}' | cut -d/ -f1 | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))

# Executed per-task:
srun bash -c '
 export RANK=$SLURM_PROCID
 export LOCAL_RANK=$SLURM_LOCALID
 torchrun pretrain_trm.py ...
'
```

## 3. Critical Bugs & Debugging Interventions

### **Bug 1: The "CUDA error: invalid device ordinal"**
- **Symptom:** Multi-node jobs crashed instantly during `torch.cuda.set_device(LOCAL_RANK)`.
- **Cause:** Slurm configurations using `#SBATCH --gpus-per-task=1` isolate the GPU environment using `CUDA_VISIBLE_DEVICES`. Therefore, task 1 (LOCAL_RANK=1) only sees a single device mapped as "Device 0", but attempts to access "Device 1".
- **Fix:** Switched to `#SBATCH --gpus-per-node=M` (where M is the total GPUs per node). This exposes all GPUs to all tasks, allowing `LOCAL_RANK` to correctly index into the available devices.

### **Bug 2: The Silent Multi-Node Hang**
- **Symptom:** Jobs initialized successfully (Gloo connected), logged `TRAIN`, and then indefinitely hung at 0% progress, eventually terminating due to timeouts.
- **Diagnostic:** Added strict NCCL debug flags:
  `export NCCL_DEBUG=INFO`
  `export TORCH_DISTRIBUTED_DEBUG=DETAIL`
- **Cause:** The cluster network topology or firewall configurations restricted InfiniBand (IB) / RDMA communications between distinct nodes, causing NCCL `all_reduce` operations to deadlock while waiting for packets.
- **Fix:** Forced NCCL to fall back to the standard TCP/Ethernet interface by injecting:
  `export NCCL_IB_DISABLE=1`
  `export GLOO_SOCKET_IFNAME=$NETWORK_INTERFACE`
  `export NCCL_SOCKET_IFNAME=$NETWORK_INTERFACE`

### **Bug 3: DDP Metric Reduction Shape Mismatch**
- **Symptom:** `RuntimeError: Detected mismatch between collectives on ranks... Tensor shapes: 8 vs 11`.
- **Cause:** Rank 0 was calculating exclusive diagnostic metrics (e.g., `grad_norm/attn_o`) and appending them to the global `metrics` dictionary. During `dist.reduce`, Rank 0 attempted to synchronize 11 variables, while Ranks 1-3 only provided 8.
- **Fix:** Separated node-specific metrics into a `local_metrics` dictionary on Rank 0. The global reduction (`dist.reduce`) operated only on the identical, shared dictionary keys. `local_metrics` were appended to the log output *after* the distributed sync point.
