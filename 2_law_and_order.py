import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(os.getcwd())

from analysis.common import TRMAnalyzer, check_sudoku_constraints


def run_law_and_order(analyzer: TRMAnalyzer, output_dir: str, num_steps: int = 8):
    """
    Experiment 2: The "Law & Order" Trace
    Tracks the Constraint Energy (number of violations) over internal steps.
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

    print(f"Running Law & Order Trace for {num_steps} steps...")

    energy_trace = []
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

                    # Probe z_L
                    logits = analyzer.model.inner.lm_head(z_L)[
                        :, analyzer.model.config.puzzle_emb_len :
                    ]
                    energy = _calculate_energy(inputs, logits)
                    energy_trace.append(energy)
                    steps_trace.append(global_step)
                    global_step += 1

                # Update z_H
                z_H = analyzer.model.inner.L_level(z_H, z_L, **seq_info)

                # Probe z_H
                logits = analyzer.model.inner.lm_head(z_H)[
                    :, analyzer.model.config.puzzle_emb_len :
                ]
                energy = _calculate_energy(inputs, logits)
                energy_trace.append(energy)
                steps_trace.append(global_step)
                global_step += 1

            # Update carry for next step
            carry.inner_carry.z_H = z_H
            carry.inner_carry.z_L = z_L

    # Plot Energy Trace
    _plot_energy_trace(steps_trace, energy_trace, output_dir)


def _calculate_energy(inputs, logits):
    preds = torch.argmax(logits, dim=-1)  # [1, L]

    # Construct the full grid: Inputs (Given) + Preds (Filled)
    # If input is not empty/pad, use input. Else use pred.
    # Note: inputs and preds are tokens.
    # 0: PAD, 1: EMPTY, 2-10: Digits 1-9.

    inputs_np = inputs[0].cpu().numpy()
    preds_np = preds[0].cpu().numpy()

    # Sudoku is 9x9 = 81
    if len(inputs_np) > 81:
        inputs_np = inputs_np[:81]
        preds_np = preds_np[:81]

    final_grid = np.copy(inputs_np)

    # Fill empty cells with predictions
    # Empty token is 1 (and 0 is pad)
    mask = inputs_np <= 1
    final_grid[mask] = preds_np[mask]

    # Reshape
    grid = final_grid.reshape(9, 9)

    # Calculate violations
    return check_sudoku_constraints(grid, empty_token=1)


def _plot_energy_trace(steps, energy, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(steps, energy, linewidth=2, color="purple")
    plt.xlabel("Internal Steps (Layers)", fontsize=14)
    plt.ylabel("Constraint Energy (Violations)", fontsize=14)
    plt.title("The Law & Order Trace: Constraint Energy Evolution", fontsize=16)
    plt.grid(True, alpha=0.3)

    # Mark zero energy
    plt.axhline(0, color="green", linestyle="--", label="Solved State")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "energy_trace.png"))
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

    final_output_dir = os.path.join(args.output_dir, variant, "2_law_and_order")
    print(f"Output Directory: {final_output_dir}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path)
    run_law_and_order(analyzer, final_output_dir, args.steps)
