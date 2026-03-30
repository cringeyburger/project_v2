import pickle
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
import glob


def load_results(results_dir, prefix="sudoku_diagnosis_step_"):
    # Find all files matching pattern
    pattern = os.path.join(results_dir, f"{prefix}*.pkl")
    files = sorted(glob.glob(pattern))

    data = {}
    for fpath in files:
        # Extract step number from filename
        fname = os.path.basename(fpath)
        try:
            # Expected: sudoku_diagnosis_step_1234.pkl
            step_str = fname.replace(prefix, "").replace(".pkl", "")
            step_num = int(step_str)
        except ValueError:
            step_num = 0

        with open(fpath, "rb") as f:
            data[step_num] = pickle.load(f)

    return data


def plot_gradient_coherence(data_map, output_path):
    # Continuous line plot of alignment over time
    plt.figure(figsize=(12, 6))

    checkpoints = sorted(data_map.keys())
    colors = sns.color_palette("viridis", len(checkpoints))

    for i, step in enumerate(checkpoints):
        res = data_map[step]
        # alignment is list of lists (samples x steps)
        # Convert to numpy (N, T)
        align_matrix = np.array(res["alignment"])
        if align_matrix.size == 0:
            continue

        # Mean over samples
        mean_align = align_matrix.mean(axis=0)
        std_align = align_matrix.std(axis=0)
        steps = np.arange(len(mean_align))

        # Smoothing (rolling mean) for cleaner visualization if needed, but raw is honest
        sns.lineplot(x=steps, y=mean_align, label=f"Step {step}", color=colors[i])
        plt.fill_between(
            steps,
            mean_align - 0.5 * std_align,
            mean_align + 0.5 * std_align,
            color=colors[i],
            alpha=0.1,
        )

    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.title("Gradient Coherence: Force Vector Alignment over Time")
    plt.xlabel("Thinking Step (t)")
    plt.ylabel("Cosine Cos(Δz, -∇E)")
    plt.legend()
    plt.savefig(output_path)
    plt.close()


def plot_latent_activity_heatmap(data_map, output_dir):
    # Generate one heatmap per checkpoint
    for step in data_map:
        res = data_map[step]
        # z_traces: List of (T, D) arrays (one per sample)
        # We want to aggregate "Activity" across samples.
        # Activity = |z_{t+1} - z_t|.
        # Mean Activity Map: (T-1, D)

        # Stack all samples? Memory heavy. (50, 64, 512) floats ~ 6.5MB. Easy.
        # But wait, raw z is (N, T, S, D) because of sequence length
        z_raw = np.array(res["z_traces"])  # (N, T, S, D)

        if z_raw.ndim == 4:
            # Aggregate over Sequence Dim (S) to get (N, T, D)
            # We want "Did dimension D change for the puzzle?"
            # Mean is safe.
            z_all = z_raw.mean(axis=2)
        else:
            z_all = z_raw

        # Compute diffs: (N, T-1, D)
        z_diff = np.abs(np.diff(z_all, axis=1))

        # Mean over N samples: (T-1, D)
        activity_map = z_diff.mean(axis=0)  # (T-1, D)

        # Transpose for plotting: (D, T-1)
        # We want Dimensions on Y, Time on X
        heatmap_data = activity_map.T  # (D, T-1)

        # Visualization Trick: Sort Dimensions by Total Activity
        total_activity = heatmap_data.sum(axis=1)  # (D,)
        sorted_indices = np.argsort(total_activity)[::-1]  # Descending

        sorted_heatmap = heatmap_data[sorted_indices]

        # Log scale for better visibility?
        # Maybe square root or log1p

        plt.figure(figsize=(10, 8))
        # Plot top 50 active dimensions + subsample of rest?
        # Plotting full 512 rows might be crowded.
        # Let's plot top 100 dimensions

        top_k = 100
        sns.heatmap(
            sorted_heatmap[:top_k],
            cmap="magma",
            robust=True,
            cbar_kws={"label": "Mean |Δz|"},
        )

        plt.title(
            f"Latent Brain Activity (Top {top_k} Active Dims) - Checkpoint {step}"
        )
        plt.xlabel("Thinking Step")
        plt.ylabel("Latent Dimension (Sorted by Activity)")
        plt.savefig(f"{output_dir}/latent_heatmap_step_{step}.png")
        plt.close()


def generate_plots(results_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    data_map = load_results(results_dir)
    if not data_map:
        print("No results found!")
        return

    # 1. Gradient Coherence (Comparison)
    plot_gradient_coherence(data_map, f"{output_dir}/gradient_coherence.png")

    # 2. Activity Heatmaps (Per Checkpoint)
    plot_latent_activity_heatmap(data_map, output_dir)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    generate_plots(args.results_dir, args.output_dir)
