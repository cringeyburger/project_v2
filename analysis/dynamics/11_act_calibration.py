import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Add project root to path
sys.path.append(os.getcwd())

from analysis.common import TRMAnalyzer


def run_act_calibration(analyzer: TRMAnalyzer, output_dir: str, num_samples: int = 100):
    """
    Experiment 11: ACT Calibration
    Analyzes the halting behavior of the model.
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"Running ACT Calibration on {num_samples} samples...")

    dataloader = torch.utils.data.DataLoader(analyzer.dataset, batch_size=None)

    all_steps = []
    all_halt_probs = []  # Average halt prob per step across all samples
    all_num_empty = []

    # We need to collect halt probs for each step up to max steps
    max_steps = analyzer.model.config.halt_max_steps
    halt_probs_by_step = {t: [] for t in range(max_steps + 1)}
    entropies_by_step = {t: [] for t in range(max_steps + 1)}
    all_sample_data = []

    count = 0
    with torch.no_grad():
        for batch_name, batch, _ in tqdm(dataloader, total=num_samples):
            if count >= num_samples:
                break

            # Move to device
            batch = {k: v.to(analyzer.device) for k, v in batch.items()}
            inputs = batch["inputs"]

            # Check for invalid inputs
            if inputs.max() >= analyzer.model.config.vocab_size:
                print(
                    f"INVALID INPUT FOUND! Max: {inputs.max().item()}, Vocab: {analyzer.model.config.vocab_size}",
                    flush=True,
                )
                sys.exit(1)

            # Count empty cells (difficulty proxy)
            num_empty = (inputs == 1).sum().item()
            all_num_empty.append(num_empty)

            # Run Inference Step-by-Step to collect Q-values
            # We can't just call model.forward() once because we need the trajectory.
            # But model.forward() returns q_halt_logits for the current step.
            # We need to loop manually.

            carry = analyzer.model.initial_carry(batch)
            # Fix: initial_carry creates empty tensors for current_data. We must populate them.
            carry.current_data = batch

            # Fix: empty_carry returns garbage. We MUST reset it before starting.
            # In the full model forward, this happens because halted=True initially.
            carry.inner_carry = analyzer.model.inner.reset_carry(
                carry.halted, carry.inner_carry
            )

            # Reset carry steps to 0? initial_carry sets steps to 0.

            sample_halt_probs = []
            sample_entropies = []
            final_step = 0

            for step in range(max_steps):
                # Forward pass
                # Note: model.forward() handles the inner loop and updates carry.
                # It returns (new_carry, outputs)

                # We need to ensure we are in eval mode so exploration is off?
                # model.eval() is set in analyzer.
                # In eval mode, ACT uses max steps usually?
                # Wait, trm.py:
                # "NOTE: During evaluation, always use max steps, this is to guarantee the same halting steps inside a batch for batching purposes"
                # This means the model might NOT halt early in eval mode if we use the default forward!
                # We need to check the config or manually implement the halting check.

                # Let's look at trm.py again.
                # if self.training and (self.config.halt_max_steps > 1): ...
                # It seems halting logic is ONLY active during training in the default forward?
                # That's a problem for analysis.
                # We need to manually check q_halt > q_continue.

                new_inner_carry, logits, (q_halt_logits, q_continue_logits) = (
                    analyzer.model.inner(carry.inner_carry, carry.current_data)
                )

                # Compute probabilities
                # q_halt and q_continue are logits.
                # We can use sigmoid or softmax?
                # The model uses q_halt_logits > q_continue_logits for decision.
                # Let's compute probability of halting:
                # p_halt = sigmoid(q_halt - q_continue)? Or softmax?
                # Usually Q-values are not probabilities.
                # But we can look at the "gap" or just the raw values.
                # Let's assume p_halt = sigmoid(q_halt_logits) if it's a binary classifier?
                # No, it outputs two values.
                # Let's use softmax over (halt, continue).

                # Calculate Entropy
                # logits: [B, Seq, Vocab] -> we want entropy over Vocab
                # Filter for empty cells (mask)
                # mask = (inputs == 1) # [B, Seq]
                # Actually, inputs are static in this loop, so we can pre-compute mask
                # But wait, inputs might be part of current_data? Yes.

                # Compute probabilities
                probs_vocab = torch.softmax(logits, dim=-1)  # [B, Seq, Vocab]
                entropy = -torch.sum(
                    probs_vocab * torch.log(probs_vocab + 1e-9), dim=-1
                )  # [B, Seq]

                # Mask out non-empty positions (value != 1) to focus on reasoning
                # We assume '1' is the blank token ID.
                # Let's verify this assumption or use a safer way?
                # In Exp 3 (fog_of_war), we checked this.
                # analyzer.model.config.blank_identifier_id is safer if available?
                # Or just use inputs == 1 as before.
                pad_mask = inputs == 1
                if pad_mask.sum() > 0:
                    mean_entropy = (entropy * pad_mask).sum() / pad_mask.sum()
                else:
                    mean_entropy = torch.tensor(0.0, device=entropy.device)

                sample_entropies.append(mean_entropy.item())

                # Compute Halting Probability
                # q_halt and q_continue are logits.
                q_vals = torch.stack(
                    [q_halt_logits, q_continue_logits], dim=-1
                )  # [B, 2]
                probs = torch.softmax(q_vals, dim=-1)
                p_halt = probs[:, 0].item()

                sample_halt_probs.append(p_halt)
                halt_probs_by_step[step].append(p_halt)
                entropies_by_step[step].append(mean_entropy.item())

                # Check halting condition
                if q_halt_logits > q_continue_logits:
                    final_step = step + 1
                    break

                # Update carry for next step
                carry.inner_carry = new_inner_carry
                carry.steps = carry.steps + 1

                if step == max_steps - 1:
                    final_step = max_steps

            # Store data for this sample
            all_sample_data.append(
                {
                    "steps": final_step,
                    "halt_probs": sample_halt_probs,
                    "entropies": sample_entropies,
                    "num_empty": num_empty,
                }
            )

            all_steps.append(final_step)
            count += 1

    # Plot 1: Histogram of Halting Steps
    plt.figure(figsize=(10, 6))
    sns.histplot(all_steps, bins=range(1, max_steps + 2), discrete=True)
    plt.title("Distribution of Halting Steps")
    plt.xlabel("Step")
    plt.ylabel("Count")
    plt.savefig(os.path.join(output_dir, "halting_steps_hist.png"))
    plt.close()

    # Plot 2: Average Halting Probability vs Step
    avg_halt_probs = []
    avg_entropies = []
    steps_range = []
    for t in range(max_steps):
        if halt_probs_by_step[t]:
            avg_halt_probs.append(np.mean(halt_probs_by_step[t]))
            avg_entropies.append(np.mean(entropies_by_step[t]))
            steps_range.append(t + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(steps_range, avg_halt_probs, marker="o", label="P(Halt)")
    plt.title("Average Halting Probability vs. Step")
    plt.xlabel("Step")
    plt.ylabel("Probability")
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(output_dir, "avg_halt_prob.png"))
    plt.close()

    # Plot 3: Difficulty vs Steps
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=all_num_empty, y=all_steps)
    plt.title("Difficulty (Empty Cells) vs. Pondering Steps")
    plt.xlabel("Number of Empty Cells")
    plt.ylabel("Halting Step")
    plt.savefig(os.path.join(output_dir, "difficulty_vs_steps.png"))
    plt.close()

    # Plot 4: Correlation Overlay (Top 3 Longest Samples)
    # Sort samples by steps (descending)
    sorted_samples = sorted(all_sample_data, key=lambda x: x["steps"], reverse=True)
    top_samples = sorted_samples[:3]

    for i, sample in enumerate(top_samples):
        steps = range(1, len(sample["halt_probs"]) + 1)

        fig, ax1 = plt.subplots(figsize=(10, 6))

        color = "tab:red"
        ax1.set_xlabel("Step")
        ax1.set_ylabel("P(Halt)", color=color)
        ax1.plot(steps, sample["halt_probs"], color=color, marker="o", label="P(Halt)")
        ax1.tick_params(axis="y", labelcolor=color)
        ax1.set_ylim(0, 1.1)

        ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis

        color = "tab:blue"
        ax2.set_ylabel(
            "Entropy (Mean over Empty)", color=color
        )  # we already handled the x-label with ax1
        ax2.plot(
            steps,
            sample["entropies"],
            color=color,
            linestyle="--",
            marker="x",
            label="Entropy",
        )
        ax2.tick_params(axis="y", labelcolor=color)

        plt.title(
            f"Sample {i + 1}: P(Halt) vs Entropy (Steps={sample['steps']}, Empty={sample['num_empty']})"
        )
        fig.tight_layout()  # otherwise the right y-label is slightly clipped
        plt.savefig(os.path.join(output_dir, f"correlation_overlay_sample_{i}.png"))
        plt.close()

    # Plot 5: Scatter Relationship (Entropy vs P(Halt))
    # Flatten all steps
    all_h = []
    all_e = []
    for sample in all_sample_data:
        all_h.extend(sample["halt_probs"])
        all_e.extend(sample["entropies"])

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=all_e, y=all_h, alpha=0.5)
    plt.title("Correlation: Entropy vs Halting Probability")
    plt.xlabel("Entropy")
    plt.ylabel("P(Halt)")
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "correlation_scatter.png"))
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="analysis_results")
    parser.add_argument("--num_samples", type=int, default=100)
    args = parser.parse_args()

    # Determine variant
    variant = "unknown"
    if "atn" in args.checkpoint:
        variant = "attn"
    elif "mlp" in args.checkpoint:
        variant = "mlp"

    final_output_dir = os.path.join(args.output_dir, variant, "11_act_calibration")
    print(f"Output Directory: {final_output_dir}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path, device="cpu")
    run_act_calibration(analyzer, final_output_dir, args.num_samples)
