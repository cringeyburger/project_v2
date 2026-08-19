import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Add project root to path
sys.path.append(os.getcwd())

from analysis.common import TRMAnalyzer


def run_hidden_knowledge(
    analyzer: TRMAnalyzer, output_dir: str, num_steps: int = 8, train_batches: int = 4
):
    """
    Experiment 8: Hidden Knowledge (Linear Probe)
    Trains a linear classifier (probe) on the latent states at each step to
    predict the final true solution.
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"Running Hidden Knowledge Analysis for {num_steps} steps...")
    print(f"Collecting data from {train_batches} training batches and 1 test batch...")

    # 1. Collect Data
    # We need (z_H, z_L, targets) for each step

    train_data = _collect_probe_data(
        analyzer, num_batches=train_batches, num_steps=num_steps, mode="train"
    )
    test_data = _collect_probe_data(
        analyzer, num_batches=1, num_steps=num_steps, mode="test"
    )

    # 2. Train and Evaluate Probes
    acc_H = []
    acc_L = []
    steps_trace = []

    # Total steps = num_steps * (H_cycles * L_cycles) ?
    # No, we just iterate through the collected steps.
    # The _collect_probe_data returns a list of data per step.

    total_steps = len(train_data)

    for t in range(total_steps):
        print(f"Training probe for Step {t + 1}/{total_steps}...")

        # Train H Probe
        X_train_H, y_train = train_data[t]["H"], train_data[t]["y"]
        X_test_H, y_test = test_data[t]["H"], test_data[t]["y"]

        probe_H = LogisticRegression(
            max_iter=1000, multi_class="multinomial", solver="lbfgs"
        )
        probe_H.fit(X_train_H, y_train)
        y_pred_H = probe_H.predict(X_test_H)
        acc_H.append(accuracy_score(y_test, y_pred_H))

        # Train L Probe
        X_train_L = train_data[t]["L"]
        X_test_L = test_data[t]["L"]

        probe_L = LogisticRegression(
            max_iter=1000, multi_class="multinomial", solver="lbfgs"
        )
        probe_L.fit(X_train_L, y_train)
        y_pred_L = probe_L.predict(X_test_L)
        acc_L.append(accuracy_score(y_test, y_pred_L))

        steps_trace.append(t)

    # 3. Plot Accuracy
    _plot_probe_accuracy(steps_trace, acc_H, acc_L, output_dir)


def _collect_probe_data(analyzer, num_batches, num_steps, mode="train"):
    dataloader = torch.utils.data.DataLoader(analyzer.dataset, batch_size=None)
    iterator = iter(dataloader)

    # Skip some batches for test set to ensure no overlap if dataset is small?
    # PuzzleDataset yields randomly if shuffled?
    # Usually we just take next batches.
    # If mode is test, we might want to skip the ones used for train.
    # But here we just re-create iterator.
    # To be safe, let's just assume infinite stream or large enough dataset.
    # For "test", we skip 'train_batches' first.

    if mode == "test":
        for _ in range(
            4
        ):  # Skip potential training batches (hardcoded 4 matches default train_batches)
            next(iterator)

    # Re-thinking data structure:
    # We want: step_data[t] = {"H": [N_total, D], "L": [N_total, D], "y": [N_total]}

    # Initialize step_data
    step_data = []

    for _ in range(num_batches):
        batch_name, batch, _ = next(iterator)
        batch = {k: v.to(analyzer.device) for k, v in batch.items()}
        targets = batch["labels"]
        inputs = batch["inputs"]
        empty_mask = inputs == 1
        flat_targets = targets[empty_mask].cpu().numpy()

        batch_steps = _run_and_collect(analyzer, batch, num_steps, empty_mask)

        # Merge into main step_data
        if not step_data:
            step_data = [{"H": [], "L": [], "y": []} for _ in range(len(batch_steps))]

        for t, b_step in enumerate(batch_steps):
            step_data[t]["H"].append(b_step["H"])
            step_data[t]["L"].append(b_step["L"])
            step_data[t]["y"].append(flat_targets)  # Targets are same for all steps

    # Concatenate arrays
    final_data = []
    for t_data in step_data:
        final_data.append(
            {
                "H": np.concatenate(t_data["H"], axis=0),
                "L": np.concatenate(t_data["L"], axis=0),
                "y": np.concatenate(t_data["y"], axis=0),
            }
        )

    return final_data


def _run_and_collect(analyzer, batch, num_steps, empty_mask):
    # Returns list of dicts: {"H": [N, D], "L": [N, D]} per step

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

    carry.inner_carry.z_H = H_init.to(analyzer.device)
    carry.inner_carry.z_L = L_init.to(analyzer.device)
    carry.steps = carry.steps.to(analyzer.device)
    carry.halted = carry.halted.to(analyzer.device)
    carry.current_data = batch

    collected = []

    seq_info = dict(
        cos_sin=analyzer.model.inner.rotary_emb()
        if hasattr(analyzer.model.inner, "rotary_emb")
        else None,
    )
    input_embeddings = analyzer.model.inner._input_embeddings(
        batch["inputs"], batch["puzzle_identifiers"]
    )

    puzzle_emb_len = analyzer.model.config.puzzle_emb_len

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
                    _collect_step(z_H, z_L, empty_mask, puzzle_emb_len, collected)

                # Update z_H
                z_H = analyzer.model.inner.L_level(z_H, z_L, **seq_info)
                _collect_step(z_H, z_L, empty_mask, puzzle_emb_len, collected)

            # Update carry for next step
            carry.inner_carry.z_H = z_H
            carry.inner_carry.z_L = z_L

    return collected


def _collect_step(z_H, z_L, empty_mask, puzzle_emb_len, collected):
    # z: [Batch, Seq, Hidden]
    # empty_mask: [Batch, Seq] (includes puzzle_emb_len offset? No, inputs is length 81+emb?)
    # Wait, inputs is usually just the puzzle tokens.
    # z has puzzle_emb_len prepended.
    # So we need to shift mask or slice z.

    # z slice: [Batch, puzzle_emb_len:, Hidden] matches inputs [Batch, :]

    z_H_board = z_H[:, puzzle_emb_len:, :]
    z_L_board = z_L[:, puzzle_emb_len:, :]

    # Apply mask
    # empty_mask is boolean [Batch, 81]
    # z_H_board is [Batch, 81, Hidden]

    H_masked = z_H_board[empty_mask].float().cpu().numpy()  # [N_empty, Hidden]
    L_masked = z_L_board[empty_mask].float().cpu().numpy()  # [N_empty, Hidden]

    collected.append({"H": H_masked, "L": L_masked})


def _plot_probe_accuracy(steps, acc_H, acc_L, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(steps, acc_H, linewidth=2, color="blue", label="High Level (z_H)")
    plt.plot(steps, acc_L, linewidth=2, color="red", label="Low Level (z_L)")

    # Random chance baseline (1/9 = 11.1%)
    plt.axhline(1 / 9, color="gray", linestyle="--", label="Random Chance (1/9)")

    plt.xlabel("Internal Steps (Layers)", fontsize=14)
    plt.ylabel("Linear Probe Accuracy", fontsize=14)
    plt.title("Hidden Knowledge: Linear Probe Accuracy", fontsize=16)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "probe_accuracy.png"))
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="analysis_results")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--train_batches", type=int, default=4)
    args = parser.parse_args()

    # Determine variant
    variant = "unknown"
    if "atn" in args.checkpoint:
        variant = "attn"
    elif "mlp" in args.checkpoint:
        variant = "mlp"

    final_output_dir = os.path.join(args.output_dir, variant, "8_hidden_knowledge")
    print(f"Output Directory: {final_output_dir}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path)
    run_hidden_knowledge(analyzer, final_output_dir, args.steps, args.train_batches)
