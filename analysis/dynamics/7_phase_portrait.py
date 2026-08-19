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


def run_phase_portrait(analyzer: TRMAnalyzer, output_dir: str, num_steps: int = 8):
    """
    Experiment 7: Phase Portrait (PCA Orbit)
    Projects the high-dimensional latent trajectory into 2D and 3D PCA space.
    Visualizes the "orbit" of the thought process.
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

    print(f"Running Phase Portrait Analysis for {num_steps} steps...")

    # We need to collect states.
    # Flatten [Batch, Seq, Hidden] -> [Hidden] (mean pooling?) or just take the first token?
    # Or flatten the whole sequence?
    # Usually for "trajectory of thought", we might want the mean state of the board,
    # or the state of the "CLS" token if it existed.
    # Let's use the MEAN of the latent vectors across the sequence (excluding puzzle embedding).

    states_H = []
    states_L = []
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

                    _record_state(
                        z_H,
                        z_L,
                        states_H,
                        states_L,
                        analyzer.model.config.puzzle_emb_len,
                    )
                    steps_trace.append(global_step)
                    global_step += 1

                # Update z_H
                z_H = analyzer.model.inner.L_level(z_H, z_L, **seq_info)

                _record_state(
                    z_H, z_L, states_H, states_L, analyzer.model.config.puzzle_emb_len
                )
                steps_trace.append(global_step)
                global_step += 1

            # Update carry for next step
            carry.inner_carry.z_H = z_H
            carry.inner_carry.z_L = z_L

    # Combine states for PCA
    X_H = np.array(states_H)  # [T, Hidden]
    X_L = np.array(states_L)

    # Concatenate to fit PCA on the shared space
    X_combined = np.concatenate([X_H, X_L], axis=0)

    pca = PCA(n_components=3)
    pca.fit(X_combined)

    X_H_pca = pca.transform(X_H)
    X_L_pca = pca.transform(X_L)

    # Plot 2D
    _plot_shared_space_2d(X_H_pca, X_L_pca, pca, output_dir)

    # Plot 3D
    _plot_shared_space_3d(X_H_pca, X_L_pca, pca, output_dir)


def _record_state(z_H, z_L, states_H, states_L, puzzle_emb_len):
    # z: [1, Seq, Hidden]
    # Take mean over sequence (excluding puzzle embedding part)

    # z_H
    h_mean = z_H[:, puzzle_emb_len:, :].float().mean(dim=1).cpu().numpy()  # [1, Hidden]
    states_H.append(h_mean[0])

    # z_L
    l_mean = z_L[:, puzzle_emb_len:, :].float().mean(dim=1).cpu().numpy()  # [1, Hidden]
    states_L.append(l_mean[0])


def _plot_shared_space_2d(H_pca, L_pca, pca, output_dir):
    plt.figure(figsize=(10, 8))

    # Plot H trajectory
    plt.plot(
        H_pca[:, 0],
        H_pca[:, 1],
        c="blue",
        alpha=0.6,
        linewidth=2,
        label="High Level (z_H)",
    )
    plt.scatter(H_pca[:, 0], H_pca[:, 1], c="blue", s=30, alpha=0.8)

    # Plot L trajectory
    plt.plot(
        L_pca[:, 0],
        L_pca[:, 1],
        c="red",
        alpha=0.6,
        linewidth=2,
        label="Low Level (z_L)",
    )
    plt.scatter(L_pca[:, 0], L_pca[:, 1], c="red", s=30, alpha=0.8)

    # Connect H and L at each step to show interaction
    for i in range(len(H_pca)):
        plt.plot(
            [H_pca[i, 0], L_pca[i, 0]],
            [H_pca[i, 1], L_pca[i, 1]],
            c="gray",
            alpha=0.15,
            linestyle="--",
            linewidth=0.5,
        )

    # Mark Start and End
    plt.scatter(H_pca[0, 0], H_pca[0, 1], c="green", s=150, marker="*", label="Start")
    plt.scatter(H_pca[-1, 0], H_pca[-1, 1], c="purple", s=150, marker="X", label="End")

    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%} var)", fontsize=12)
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%} var)", fontsize=12)
    plt.title("Phase Portrait (2D): Shared Latent Space", fontsize=16)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "phase_portrait_shared_2d.png"))
    plt.close()


def _plot_shared_space_3d(H_pca, L_pca, pca, output_dir):
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")

    # Plot H trajectory
    ax.plot(
        H_pca[:, 0],
        H_pca[:, 1],
        H_pca[:, 2],
        c="blue",
        alpha=0.6,
        linewidth=2,
        label="High Level (z_H)",
    )
    ax.scatter(H_pca[:, 0], H_pca[:, 1], H_pca[:, 2], c="blue", s=30, alpha=0.8)

    # Plot L trajectory
    ax.plot(
        L_pca[:, 0],
        L_pca[:, 1],
        L_pca[:, 2],
        c="red",
        alpha=0.6,
        linewidth=2,
        label="Low Level (z_L)",
    )
    ax.scatter(L_pca[:, 0], L_pca[:, 1], L_pca[:, 2], c="red", s=30, alpha=0.8)

    # Connect H and L at each step
    for i in range(len(H_pca)):
        ax.plot(
            [H_pca[i, 0], L_pca[i, 0]],
            [H_pca[i, 1], L_pca[i, 1]],
            [H_pca[i, 2], L_pca[i, 2]],
            c="gray",
            alpha=0.3,
            linestyle="--",
        )

    # Mark Start and End
    ax.scatter(
        H_pca[0, 0],
        H_pca[0, 1],
        H_pca[0, 2],
        c="green",
        s=150,
        marker="*",
        label="Start",
    )
    ax.scatter(
        H_pca[-1, 0],
        H_pca[-1, 1],
        H_pca[-1, 2],
        c="purple",
        s=150,
        marker="X",
        label="End",
    )

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%})")
    ax.set_zlabel(f"PC3 ({pca.explained_variance_ratio_[2]:.2%})")
    ax.set_title("Phase Portrait (3D): Shared Latent Space", fontsize=16)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "phase_portrait_shared_3d.png"))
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

    final_output_dir = os.path.join(args.output_dir, variant, "7_phase_portrait")
    print(f"Output Directory: {final_output_dir}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path)
    run_phase_portrait(analyzer, final_output_dir, args.steps)
