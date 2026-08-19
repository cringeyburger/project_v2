import os
import sys
import argparse
import torch
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(os.getcwd())

from analysis.common import TRMAnalyzer


def run_noise_robustness(
    analyzer: TRMAnalyzer,
    output_dir: str,
    num_steps: int = 8,
    noise_scale: float = 1e-4,
):
    """
    Experiment 5: Noise Robustness (Lyapunov Stability)
    Injects a small perturbation to the initial latent state and tracks
    the divergence of the trajectory compared to the baseline.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Get one batch
    dataloader = torch.utils.data.DataLoader(analyzer.dataset, batch_size=None)
    batch_name, batch, _ = next(iter(dataloader))

    # Move to device
    batch = {k: v.to(analyzer.device) for k, v in batch.items()}

    print(
        f"Running Noise Robustness Analysis for {num_steps} steps with noise_scale={noise_scale}..."
    )

    # 1. Run Baseline
    baseline_states = _run_rollout(analyzer, batch, num_steps, noise_scale=0.0)

    # 2. Run Perturbed
    perturbed_states = _run_rollout(analyzer, batch, num_steps, noise_scale=noise_scale)

    # 3. Calculate Divergence
    divergence_trace = []
    steps_trace = []

    for i, (base_z, pert_z) in enumerate(zip(baseline_states, perturbed_states)):
        # base_z is a tuple (z_H, z_L)
        # We calculate distance for both and sum/avg them

        dist_H = torch.norm(base_z[0] - pert_z[0]).item()
        dist_L = torch.norm(base_z[1] - pert_z[1]).item()

        # Total divergence
        divergence = dist_H + dist_L
        divergence_trace.append(divergence)
        steps_trace.append(i)

    # 4. Plot Divergence
    _plot_divergence(steps_trace, divergence_trace, output_dir)


def _run_rollout(analyzer, batch, num_steps, noise_scale=0.0):
    # Initialize Carry
    carry = analyzer.model.initial_carry(batch)

    inputs = batch["inputs"]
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

    z_H = H_init.to(analyzer.device)
    z_L = L_init.to(analyzer.device)

    # Inject Noise at t=0 if requested
    if noise_scale > 0:
        print(f"Injecting noise (scale={noise_scale}) at t=0...")
        z_H = z_H + torch.randn_like(z_H) * noise_scale
        z_L = z_L + torch.randn_like(z_L) * noise_scale

    carry.inner_carry.z_H = z_H
    carry.inner_carry.z_L = z_L

    states = []  # List of (z_H, z_L) tuples

    # Prepare static inputs for inner loop
    seq_info = dict(
        cos_sin=analyzer.model.inner.rotary_emb()
        if hasattr(analyzer.model.inner, "rotary_emb")
        else None,
    )
    input_embeddings = analyzer.model.inner._input_embeddings(
        batch["inputs"], batch["puzzle_identifiers"]
    )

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
                    states.append((z_H.clone(), z_L.clone()))

                # Update z_H
                z_H = analyzer.model.inner.L_level(z_H, z_L, **seq_info)
                states.append((z_H.clone(), z_L.clone()))

            # Update carry for next step
            carry.inner_carry.z_H = z_H
            carry.inner_carry.z_L = z_L

    return states


def _plot_divergence(steps, divergence, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(steps, divergence, linewidth=2, color="brown")
    plt.xlabel("Internal Steps (Layers)", fontsize=14)
    plt.ylabel("Trajectory Divergence (Euclidean Dist)", fontsize=14)
    plt.title("Noise Robustness: Trajectory Divergence", fontsize=16)
    plt.grid(True, alpha=0.3)

    # Log scale for Y often helps see exponential divergence (Lyapunov)
    plt.yscale("log")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "divergence_trace.png"))
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="analysis_results")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--noise_scale", type=float, default=1e-4)
    args = parser.parse_args()

    # Determine variant
    variant = "unknown"
    if "atn" in args.checkpoint:
        variant = "attn"
    elif "mlp" in args.checkpoint:
        variant = "mlp"

    final_output_dir = os.path.join(args.output_dir, variant, "5_noise_robustness")
    print(f"Output Directory: {final_output_dir}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path)
    run_noise_robustness(analyzer, final_output_dir, args.steps, args.noise_scale)
