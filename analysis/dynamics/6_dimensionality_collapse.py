import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Add project root to path
sys.path.append(os.getcwd())

from analysis.common import TRMAnalyzer


def run_dimensionality_collapse(
    analyzer: TRMAnalyzer, output_dir: str, num_steps: int = 8, batch_size: int = 64
):
    """
    Experiment 6: Dimensionality Collapse
    Tracks the effective dimensionality of the latent space population over time.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Override dataset batch size
    analyzer.dataset.config.global_batch_size = batch_size
    dataloader = torch.utils.data.DataLoader(analyzer.dataset, batch_size=None)

    # Get one batch of size batch_size
    batch_name, batch, _ = next(iter(dataloader))

    # Move to device
    batch = {k: v.to(analyzer.device) for k, v in batch.items()}

    inputs = batch["inputs"]
    print(
        f"Running Dimensionality Collapse Analysis on batch size {inputs.shape[0]} for {num_steps} steps..."
    )

    # Check puzzle_identifiers size
    puzzle_identifiers = batch["puzzle_identifiers"]
    num_puzzle_identifiers = analyzer.model.config.num_puzzle_identifiers

    if puzzle_identifiers.max() >= num_puzzle_identifiers:
        print(
            f"WARNING: Clamping puzzle_identifiers from {puzzle_identifiers.max()} to {num_puzzle_identifiers - 1}"
        )
        puzzle_identifiers = torch.clamp(
            puzzle_identifiers, max=num_puzzle_identifiers - 1
        )
        batch["puzzle_identifiers"] = puzzle_identifiers

    # Initialize Carry
    carry = analyzer.model.initial_carry(batch)

    # Initialize inner_carry properly
    batch_size = inputs.shape[0]
    H_init = analyzer.model.inner.H_init.view(1, 1, -1).expand(
        batch_size,
        analyzer.model.config.seq_len + analyzer.model.config.puzzle_emb_len,
        -1,
    )
    L_init = analyzer.model.inner.L_init.view(1, 1, -1).expand(
        batch_size,
        analyzer.model.config.seq_len + analyzer.model.config.puzzle_emb_len,
        -1,
    )

    carry.inner_carry.z_H = H_init.to(analyzer.device)
    carry.inner_carry.z_L = L_init.to(analyzer.device)
    carry.steps = carry.steps.to(analyzer.device)
    carry.halted = carry.halted.to(analyzer.device)
    carry.current_data = batch

    dim_trace_H = []
    dim_trace_L = []
    steps_trace = []

    # Prepare static inputs for inner loop
    seq_info = dict(
        cos_sin=analyzer.model.inner.rotary_emb()
        if hasattr(analyzer.model.inner, "rotary_emb")
        else None,
    )
    input_embeddings = analyzer.model.inner._input_embeddings(
        batch["inputs"], batch["puzzle_identifiers"]
    )

    global_step = 0

    with torch.no_grad():
        for t in range(num_steps):
            z_H = carry.inner_carry.z_H
            z_L = carry.inner_carry.z_L

            # H Loop
            for h in range(analyzer.model.config.H_cycles):
                # L Loop
                for l in range(analyzer.model.config.L_cycles):
                    # Update z_L
                    z_L = analyzer.model.inner.L_level(
                        z_L, z_H + input_embeddings, **seq_info
                    )

                    # Record dimensionality
                    _record_dim(z_H, z_L, dim_trace_H, dim_trace_L)
                    steps_trace.append(global_step)
                    global_step += 1

                # Update z_H
                z_H = analyzer.model.inner.L_level(z_H, z_L, **seq_info)

                # Record dimensionality
                _record_dim(z_H, z_L, dim_trace_H, dim_trace_L)
                steps_trace.append(global_step)
                global_step += 1

            # Update carry for next step
            carry.inner_carry.z_H = z_H
            carry.inner_carry.z_L = z_L

    # Plot Dimensionality
    _plot_dimensionality(steps_trace, dim_trace_H, dim_trace_L, output_dir)


def _record_dim(z_H, z_L, trace_H, trace_L):
    # z: [Batch, Seq, Hidden]
    # We want to measure the dimensionality of the population at each token position?
    # Or the dimensionality of the entire flattened state?
    # Usually "Dimensionality Collapse" refers to the representation manifold.
    # Let's flatten [Batch, Seq] -> [N, Hidden] and measure dim.

    # z_H
    flat_H = z_H.reshape(-1, z_H.shape[-1]).float().cpu().numpy()
    dim_H = _compute_effective_dim(flat_H)
    trace_H.append(dim_H)

    # z_L
    flat_L = z_L.reshape(-1, z_L.shape[-1]).float().cpu().numpy()
    dim_L = _compute_effective_dim(flat_L)
    trace_L.append(dim_L)


def _compute_effective_dim(X, variance_threshold=0.99):
    # X: [N, D]
    # Center data
    X = X - np.mean(X, axis=0)

    # PCA
    pca = PCA()
    pca.fit(X)

    # Cumulative variance
    cumsum = np.cumsum(pca.explained_variance_ratio_)

    # Find number of components for threshold
    d = np.argmax(cumsum >= variance_threshold) + 1
    return d


def _plot_dimensionality(steps, dim_H, dim_L, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(steps, dim_H, linewidth=2, color="blue", label="z_H (High Level)")
    plt.plot(steps, dim_L, linewidth=2, color="orange", label="z_L (Low Level)")
    plt.xlabel("Internal Steps (Layers)", fontsize=14)
    plt.ylabel("Effective Dimension (99% Variance)", fontsize=14)
    plt.title("Dimensionality Collapse: Manifold Capacity", fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dimensionality_trace.png"))
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="analysis_results")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    # Determine variant
    variant = "unknown"
    if "atn" in args.checkpoint:
        variant = "attn"
    elif "mlp" in args.checkpoint:
        variant = "mlp"

    final_output_dir = os.path.join(
        args.output_dir, variant, "6_dimensionality_collapse"
    )
    print(f"Output Directory: {final_output_dir}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path)
    run_dimensionality_collapse(analyzer, final_output_dir, args.steps, args.batch_size)
