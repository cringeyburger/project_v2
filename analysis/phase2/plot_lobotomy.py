import pickle
import matplotlib.pyplot as plt
import numpy as np
import argparse


def plot_energy_trajectories(results, output_path):
    plt.figure(figsize=(12, 8))

    # Define colors/styles for variants
    styles = {
        "Baseline": {"color": "black", "ls": "-", "lw": 2},
        "Hard_Zero": {"color": "red", "ls": "-", "lw": 2},
        "Soft_0.25": {"color": "orange", "ls": "--", "lw": 1.5},
        "Soft_0.50": {"color": "gold", "ls": ":", "lw": 1.5},
        "Delayed_10": {"color": "blue", "ls": "-.", "lw": 1.5},
        "Delayed_20": {"color": "purple", "ls": "-.", "lw": 1.5},
    }

    for name, result_dict in results.items():
        # result_dict is {"soft": [...], "hard": [...]}
        # We want to plot HARD energy now to see ground truth
        traces = result_dict["hard"]

        # Traces: List of lists (N samples, T steps)
        # Convert to array
        arr = np.array(traces)  # (N, T)
        mean_trace = arr.mean(axis=0)
        std_trace = arr.std(axis=0)
        steps = np.arange(len(mean_trace))

        style = styles.get(name, {})
        plt.plot(steps, mean_trace, label=name, **style)
        plt.fill_between(
            steps,
            mean_trace - 0.2 * std_trace,
            mean_trace + 0.2 * std_trace,
            alpha=0.1,
            color=style.get("color", "gray"),
        )

    plt.title("Constraint Violations: Active Dimension Ablation (Lobotomy)")
    plt.xlabel("Thinking Step")
    plt.ylabel("Hard Intrinsic Energy (Constraint Violations)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    # Use Log Scale for Y axis if differences are massive?
    # plt.yscale('log')
    plt.savefig(output_path)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_pkl", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()

    with open(args.results_pkl, "rb") as f:
        res = pickle.load(f)

    plot_energy_trajectories(res, args.output_path)
