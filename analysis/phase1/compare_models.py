import pickle
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
import argparse


def load_data(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def plot_overlay(
    data1, label1, data2, label2, metric_key, title, ylabel, output_path, scaler=1.0
):
    plt.figure(figsize=(10, 6))

    val1 = np.array(data1[metric_key]).mean(axis=0) * scaler
    val2 = np.array(data2[metric_key]).mean(axis=0) * scaler

    sns.lineplot(data=val1, label=label1, color="tab:blue")
    plt.fill_between(
        np.arange(len(val1)),
        val1 - np.array(data1[metric_key]).std(axis=0) * scaler * 0.5,
        val1 + np.array(data1[metric_key]).std(axis=0) * scaler * 0.5,
        alpha=0.1,
        color="tab:blue",
    )

    sns.lineplot(data=val2, label=label2, color="tab:orange")
    plt.fill_between(
        np.arange(len(val2)),
        val2 - np.array(data2[metric_key]).std(axis=0) * scaler * 0.5,
        val2 + np.array(data2[metric_key]).std(axis=0) * scaler * 0.5,
        alpha=0.1,
        color="tab:orange",
    )

    plt.title(title)
    plt.xlabel("Step")
    plt.ylabel(ylabel)
    plt.legend()
    plt.savefig(output_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attn_path", type=str, required=True)
    parser.add_argument("--mlp_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    attn = load_data(args.attn_path)
    mlp = load_data(args.mlp_path)

    # 1. Soft Energy
    plot_overlay(
        attn,
        "Attention",
        mlp,
        "MLP",
        "soft_energy",
        "Soft Energy Comparison (Attn vs MLP)",
        "Energy",
        f"{args.output_dir}/model_compare_energy.png",
    )

    # 2. Momentum
    plot_overlay(
        attn,
        "Attention",
        mlp,
        "MLP",
        "momentum_sim",
        "Momentum Comparison (Attn vs MLP)",
        "CosSim",
        f"{args.output_dir}/model_compare_momentum.png",
    )

    # 3. Norms
    plot_overlay(
        attn,
        "Attention",
        mlp,
        "MLP",
        "dy_norm",
        "Update Norm Comparison (||Δy||)",
        "Norm",
        f"{args.output_dir}/model_compare_dy.png",
    )


if __name__ == "__main__":
    main()
