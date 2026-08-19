import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.append(os.getcwd())

from analysis.common import TRMAnalyzer


def run_fog_of_war(analyzer: TRMAnalyzer, output_dir: str, num_steps: int = 8):
    """
    Experiment 3: The Fog of War (Entropy Evolution)
    Tracks the evolution of entropy (uncertainty) over internal steps.
    Generates:
    1. Average Entropy vs Step plot.
    2. Entropy Distribution Heatmap (Step vs Entropy Bin).
    """
    os.makedirs(output_dir, exist_ok=True)

    # Get one batch
    dataloader = torch.utils.data.DataLoader(analyzer.dataset, batch_size=None)
    batch_name, batch, _ = next(iter(dataloader))

    # Move to device
    batch = {k: v.to(analyzer.device) for k, v in batch.items()}

    inputs = batch["inputs"]  # [1, L]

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

    print(f"Running Fog of War (Entropy Evolution) for {num_steps} steps...")

    avg_entropy_trace = []
    entropy_distributions = []  # List of arrays, one per step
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

    # Identify empty cells (where we care about entropy)
    # 0: PAD, 1: EMPTY
    inputs_np = inputs[0].cpu().numpy()
    empty_mask = inputs_np <= 1
    # Also exclude PAD (0) if we want strictly empty cells, but usually PAD is at the end.
    # Sudoku is 81 tokens.
    if len(empty_mask) > 81:
        empty_mask = empty_mask[:81]

    # We will slice logits to 81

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

                    # Probe z_L
                    logits = analyzer.model.inner.lm_head(z_L)[
                        :, analyzer.model.config.puzzle_emb_len :
                    ]
                    _record_entropy(
                        logits, empty_mask, avg_entropy_trace, entropy_distributions
                    )
                    steps_trace.append(global_step)
                    global_step += 1

                # Update z_H
                z_H = analyzer.model.inner.L_level(z_H, z_L, **seq_info)

                # Probe z_H
                logits = analyzer.model.inner.lm_head(z_H)[
                    :, analyzer.model.config.puzzle_emb_len :
                ]
                _record_entropy(
                    logits, empty_mask, avg_entropy_trace, entropy_distributions
                )
                steps_trace.append(global_step)
                global_step += 1

            # Update carry for next step
            carry.inner_carry.z_H = z_H
            carry.inner_carry.z_L = z_L

    # Plot Average Entropy
    _plot_avg_entropy(steps_trace, avg_entropy_trace, output_dir)

    # Plot Entropy Heatmap
    _plot_entropy_heatmap(steps_trace, entropy_distributions, output_dir)


def _record_entropy(logits, empty_mask, avg_trace, dist_trace):
    # Logits: [1, L, Vocab]
    logits = logits[:, :81, :]  # Slice to Sudoku size

    # Calculate Entropy
    dist = torch.distributions.Categorical(logits=logits.float())
    entropy = dist.entropy()  # [1, 81]

    entropy_np = entropy[0].cpu().numpy()

    # Filter for empty cells only
    empty_entropy = entropy_np[empty_mask]

    avg_trace.append(np.mean(empty_entropy))
    dist_trace.append(empty_entropy)


def _plot_avg_entropy(steps, avg_entropy, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(steps, avg_entropy, linewidth=2, color="blue")
    plt.xlabel("Internal Steps (Layers)", fontsize=14)
    plt.ylabel("Average Entropy (Nats)", fontsize=14)
    plt.title("The Fog of War: Average Entropy Evolution", fontsize=16)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "avg_entropy_trace.png"))
    plt.close()


def _plot_entropy_heatmap(steps, distributions, output_dir):
    # Create a 2D histogram: X=Step, Y=Entropy Bin
    # Bins for entropy: 0 to ~2.5 (ln(10) approx 2.3)
    bins = np.linspace(0, 2.5, 50)

    heatmap_data = np.zeros((len(bins) - 1, len(steps)))

    for i, dist in enumerate(distributions):
        hist, _ = np.histogram(dist, bins=bins)
        heatmap_data[:, i] = hist

    # Normalize per column (step) to see distribution shape
    heatmap_data = heatmap_data / (heatmap_data.sum(axis=0, keepdims=True) + 1e-8)

    plt.figure(figsize=(12, 6))
    sns.heatmap(heatmap_data, cmap="viridis", xticklabels=10, yticklabels=False)

    # Fix X-axis labels to show steps
    # xticks are indices, we want to show step numbers
    # We show every 10th step

    plt.xlabel("Internal Steps (Layers)", fontsize=14)
    plt.ylabel("Entropy Distribution (Low to High)", fontsize=14)
    plt.title("The Fog of War: Entropy Distribution Heatmap", fontsize=16)

    # Invert Y axis so 0 entropy is at bottom
    plt.gca().invert_yaxis()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "entropy_heatmap.png"))
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="analysis_results")
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()

    # Determine variant
    variant = "unknown"
    if "atn" in args.checkpoint:
        variant = "attn"
    elif "mlp" in args.checkpoint:
        variant = "mlp"

    final_output_dir = os.path.join(args.output_dir, variant, "3_fog_of_war")
    print(f"Output Directory: {final_output_dir}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path)
    run_fog_of_war(analyzer, final_output_dir, args.steps)
