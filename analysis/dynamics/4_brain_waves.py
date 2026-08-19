import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(os.getcwd())

from analysis.common import TRMAnalyzer


def run_brain_waves(analyzer: TRMAnalyzer, output_dir: str, num_steps: int = 8):
    """
    Experiment 4: Brain Waves (Convergence Velocity)
    Tracks the "Velocity" of the model's thought process, defined as the
    Hamming distance (number of changed cells) between consecutive steps.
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

    print(f"Running Brain Waves (Convergence Velocity) for {num_steps} steps...")

    velocity_trace = []
    steps_trace = []

    prev_preds = None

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

                    # Probe z_L
                    logits = analyzer.model.inner.lm_head(z_L)[
                        :, analyzer.model.config.puzzle_emb_len :
                    ]
                    prev_preds = _record_velocity(logits, prev_preds, velocity_trace)
                    steps_trace.append(global_step)
                    global_step += 1

                # Update z_H
                z_H = analyzer.model.inner.L_level(z_H, z_L, **seq_info)

                # Probe z_H
                logits = analyzer.model.inner.lm_head(z_H)[
                    :, analyzer.model.config.puzzle_emb_len :
                ]
                prev_preds = _record_velocity(logits, prev_preds, velocity_trace)
                steps_trace.append(global_step)
                global_step += 1

            # Update carry for next step
            carry.inner_carry.z_H = z_H
            carry.inner_carry.z_L = z_L

    # Plot Velocity Trace
    _plot_velocity(steps_trace, velocity_trace, output_dir)


def _record_velocity(logits, prev_preds, velocity_trace):
    # Logits: [1, L, Vocab]
    logits = logits[:, :81, :]  # Slice to Sudoku size
    preds = torch.argmax(logits, dim=-1)  # [1, 81]

    preds_np = preds[0].cpu().numpy()

    if prev_preds is None:
        # First step, velocity is undefined (or 0, or number of non-empty predictions)
        # Let's say 0 for consistency, or we can skip plotting the first point.
        velocity_trace.append(0)
    else:
        # Hamming distance: count where preds != prev_preds
        hamming_dist = np.sum(preds_np != prev_preds)
        velocity_trace.append(hamming_dist)

    return preds_np


def _plot_velocity(steps, velocity, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(steps, velocity, linewidth=2, color="red")
    plt.xlabel("Internal Steps (Layers)", fontsize=14)
    plt.ylabel("Velocity (Changed Cells)", fontsize=14)
    plt.title("Brain Waves: Convergence Velocity", fontsize=16)
    plt.grid(True, alpha=0.3)

    # Mark zero velocity
    plt.axhline(0, color="green", linestyle="--", label="Stable State")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "velocity_trace.png"))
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

    final_output_dir = os.path.join(args.output_dir, variant, "4_brain_waves")
    print(f"Output Directory: {final_output_dir}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path)
    run_brain_waves(analyzer, final_output_dir, args.steps)
