import os
import sys
import argparse
import torch
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.append(os.getcwd())

from analysis.common import TRMAnalyzer


def run_logit_lens(analyzer: TRMAnalyzer, output_dir: str, num_steps: int = 8):
    """
    Experiment 10: Logit Lens
    Applies the output head to intermediate latent states to visualize the model's
    evolving belief about the solution.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Get one batch
    dataloader = torch.utils.data.DataLoader(analyzer.dataset, batch_size=None)
    batch_name, batch, _ = next(iter(dataloader))

    # Move to device
    batch = {k: v.to(analyzer.device) for k, v in batch.items()}
    inputs = batch["inputs"]

    # Pick the first puzzle
    puzzle_idx = 0
    input_seq = inputs[puzzle_idx].cpu().numpy()  # [L]

    print(f"Running Logit Lens for puzzle {puzzle_idx} over {num_steps} steps...")

    # Run Model and Collect Logits
    step_logits = _collect_step_logits(analyzer, batch, num_steps)

    # Visualize
    for i, item in enumerate(step_logits):
        # item: {"logits": [Batch, Seq, Vocab], "label": str}
        logits = item["logits"]
        label = item["label"]

        puzzle_logits = logits[puzzle_idx]  # [Seq, Vocab]

        # Get predictions and confidence
        probs = torch.softmax(puzzle_logits.float(), dim=-1)
        conf, preds = probs.max(dim=-1)

        preds = preds.cpu().numpy()
        conf = conf.float().cpu().numpy()

        _plot_logit_lens_frame(preds, conf, input_seq, output_dir, i, label)

    # Create GIF
    _create_gif(output_dir, "logit_lens_frame_*.png", "logit_lens.gif")


def _collect_step_logits(analyzer, batch, num_steps):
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

    seq_info = dict(
        cos_sin=analyzer.model.inner.rotary_emb()
        if hasattr(analyzer.model.inner, "rotary_emb")
        else None,
    )

    # Input encoding
    input_embeddings = analyzer.model.inner._input_embeddings(
        batch["inputs"], batch["puzzle_identifiers"]
    )

    puzzle_emb_len = analyzer.model.config.puzzle_emb_len

    collected_logits = []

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

                    # Capture z_L
                    logits_full = analyzer.model.inner.lm_head(z_L)
                    logits = logits_full[:, puzzle_emb_len:, :]
                    collected_logits.append(
                        {
                            "logits": logits,
                            "label": f"Step {t} - H{h} - L{l} (Low Level)",
                        }
                    )

                # Update z_H
                z_H = analyzer.model.inner.L_level(z_H, z_L, **seq_info)

                # Capture z_H
                logits_full = analyzer.model.inner.lm_head(z_H)
                logits = logits_full[:, puzzle_emb_len:, :]
                collected_logits.append(
                    {"logits": logits, "label": f"Step {t} - H{h} - End (High Level)"}
                )

            # Update carry
            carry.inner_carry.z_H = z_H
            carry.inner_carry.z_L = z_L

    return collected_logits


def _plot_logit_lens_frame(preds, conf, input_seq, output_dir, step_idx, label):
    # preds: [81] (0-9, where 0 is PAD, 1 is EMPTY, 2-10 are digits 1-9)
    # input_seq: [81] (original input)

    grid_preds = preds.reshape(9, 9)
    grid_conf = conf.reshape(9, 9)
    grid_input = input_seq.reshape(9, 9)

    plt.figure(figsize=(10, 8))

    # We want to show:
    # 1. Original numbers (Black text, White background)
    # 2. Model's filled numbers (Blue text, Background color = Confidence)

    # Create a mask for originally empty cells
    empty_mask = grid_input == 1

    # Plot confidence heatmap only for empty cells
    sns.heatmap(
        grid_conf,
        cmap="Blues",
        vmin=0,
        vmax=1,
        cbar_kws={"label": "Confidence"},
        mask=~empty_mask,
        square=True,
    )

    # Annotate
    ax = plt.gca()

    for r in range(9):
        for c in range(9):
            val_input = grid_input[r, c]
            val_pred = grid_preds[r, c]

            text = ""
            color = "black"
            weight = "normal"

            if val_input > 1:  # Original clue
                text = str(val_input - 1)
                weight = "bold"
            elif val_input == 1:  # Empty cell, show prediction
                if val_pred > 1:
                    text = str(val_pred - 1)
                    color = "blue"
                else:
                    text = "."  # Still predicting empty/pad
                    color = "gray"

            ax.text(
                c + 0.5,
                r + 0.5,
                text,
                ha="center",
                va="center",
                color=color,
                weight=weight,
                fontsize=12,
            )

    # Draw 3x3 grid lines
    for i in range(0, 10, 3):
        ax.axhline(i, color="black", lw=2)
        ax.axvline(i, color="black", lw=2)

    plt.title(f"Logit Lens - {label}", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"logit_lens_frame_{step_idx:03d}.png"))
    plt.close()


def _create_gif(output_dir, pattern, filename):
    import glob
    from PIL import Image

    frames = []
    imgs = sorted(glob.glob(os.path.join(output_dir, pattern)))

    if not imgs:
        print(f"No images found for GIF: {pattern}")
        return

    print(f"Creating GIF from {len(imgs)} frames...")

    for i in imgs:
        new_frame = Image.open(i)
        frames.append(new_frame)

    # Save GIF
    frames[0].save(
        os.path.join(output_dir, filename),
        format="GIF",
        append_images=frames[1:],
        save_all=True,
        duration=100,  # 100ms per frame = 10fps
        loop=0,
    )
    print(f"Saved GIF to {os.path.join(output_dir, filename)}")


if __name__ == "__main__":
    import argparse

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

    final_output_dir = os.path.join(args.output_dir, variant, "10_logit_lens")
    print(f"Output Directory: {final_output_dir}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path)
    run_logit_lens(analyzer, final_output_dir, args.steps)
