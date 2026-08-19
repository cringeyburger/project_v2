import os
import sys
import argparse
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import glob
from PIL import Image

# Add project root to path
sys.path.append(os.getcwd())

from analysis.common import TRMAnalyzer


def run_saliency_map(analyzer: TRMAnalyzer, output_dir: str, num_steps: int = 8):
    """
    Experiment 9: Saliency Map
    Computes the gradient of the target logit w.r.t. input embeddings to visualize
    feature importance (saliency).
    """
    os.makedirs(output_dir, exist_ok=True)

    # Get one batch
    dataloader = torch.utils.data.DataLoader(analyzer.dataset, batch_size=None)
    batch_name, batch, targets = next(iter(dataloader))  # Assuming fixed unpacking now

    # Move to device
    batch = {k: v.to(analyzer.device) for k, v in batch.items()}
    targets = batch["labels"]  # [Batch, L]

    inputs = batch["inputs"]

    # Pick the first puzzle in the batch
    puzzle_idx = 0
    input_seq = inputs[puzzle_idx]  # [L]
    target_seq = targets[puzzle_idx]  # [L]

    # Find the first empty cell (token 1)
    empty_indices = (input_seq == 1).nonzero(as_tuple=True)[0]
    if len(empty_indices) == 0:
        print("No empty cells found in the first puzzle.")
        return

    # Let's pick a few empty cells to analyze (e.g., 3 different ones)
    target_indices = empty_indices[:3].cpu().numpy()

    print(f"Generating Saliency Maps for {len(target_indices)} target cells...")

    for i, target_idx in enumerate(target_indices):
        print(f"Analyzing target cell at index {target_idx}...")
        _compute_and_plot_saliency(
            analyzer,
            batch,
            puzzle_idx,
            target_idx,
            target_seq[target_idx],
            output_dir,
            i,
            num_steps,
        )


def _compute_and_plot_saliency(
    analyzer,
    batch,
    puzzle_idx,
    target_idx,
    target_label,
    output_dir,
    plot_id,
    num_steps,
):
    # We need to hook into the embedding layer or manually run embeddings to get gradients.
    # The model.forward() usually handles embeddings internally.
    # We can use a hook or manually call parts of the model.
    # Let's manually call embeddings so we can set requires_grad=True.

    # 1. Prepare Inputs
    inputs = batch["inputs"]
    puzzle_identifiers = batch["puzzle_identifiers"]

    # 2. Get Embeddings
    # Manually compute embeddings to retain gradients

    # Token embedding
    token_emb = analyzer.model.inner.embed_tokens(inputs.to(torch.int32))
    token_emb.retain_grad()

    # Puzzle embeddings
    if analyzer.model.config.puzzle_emb_ndim > 0:
        puzzle_emb = analyzer.model.inner.puzzle_emb(puzzle_identifiers)

        pad_count = (
            analyzer.model.config.puzzle_emb_len * analyzer.model.config.hidden_size
            - puzzle_emb.shape[-1]
        )
        if pad_count > 0:
            puzzle_emb = torch.nn.functional.pad(puzzle_emb, (0, pad_count))

        puzzle_emb = puzzle_emb.view(
            -1, analyzer.model.config.puzzle_emb_len, analyzer.model.config.hidden_size
        )

        input_embeddings = torch.cat((puzzle_emb, token_emb), dim=-2)
    else:
        input_embeddings = token_emb

    # Position embeddings (if learned)
    if analyzer.model.config.pos_encodings == "learned":
        input_embeddings = 0.707106781 * (
            input_embeddings
            + analyzer.model.inner.embed_pos.embedding_weight.to(
                analyzer.model.inner.forward_dtype
            )
        )

    # 3. Run Model Forward and Collect Gradients
    # We need to run step-by-step and backprop at each step.

    carry = analyzer.model.initial_carry(batch)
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

    z_H = carry.inner_carry.z_H
    z_L = carry.inner_carry.z_L

    step_count = 0
    puzzle_emb_len = analyzer.model.config.puzzle_emb_len

    for t in range(num_steps):
        # H Loop
        for h in range(analyzer.model.config.H_cycles):
            # L Loop
            for l in range(analyzer.model.config.L_cycles):
                # Update z_L
                z_L = analyzer.model.inner.L_level(
                    z_L, z_H + input_embeddings, **seq_info
                )

                # Compute Saliency for z_L
                # Use lm_head on z_L (Low Level Saliency)
                logits_full = analyzer.model.inner.lm_head(z_L)
                logits = logits_full[:, puzzle_emb_len:, :]
                target_logit = logits[puzzle_idx, target_idx, target_label]

                analyzer.model.zero_grad()
                # Retain graph for future steps
                target_logit.backward(retain_graph=True)

                grads = token_emb.grad[puzzle_idx]
                saliency = grads.float().norm(dim=1).cpu().numpy()
                token_emb.grad.zero_()  # Clear gradients for next step

                label = f"Step {t} - H{h} - L{l} (Low Level)"
                _plot_heatmap(
                    saliency,
                    inputs[puzzle_idx].cpu().numpy(),
                    target_idx,
                    output_dir,
                    f"{plot_id}_frame_{step_count:03d}",
                    label,
                )
                step_count += 1

            # Update z_H
            z_H = analyzer.model.inner.L_level(z_H, z_L, **seq_info)

            # Compute Saliency for z_H
            logits_full = analyzer.model.inner.lm_head(z_H)
            logits = logits_full[:, puzzle_emb_len:, :]
            target_logit = logits[puzzle_idx, target_idx, target_label]

            analyzer.model.zero_grad()
            target_logit.backward(retain_graph=True)

            grads = token_emb.grad[puzzle_idx]
            saliency = grads.float().norm(dim=1).cpu().numpy()
            token_emb.grad.zero_()

            label = f"Step {t} - H{h} - End (High Level)"
            _plot_heatmap(
                saliency,
                inputs[puzzle_idx].cpu().numpy(),
                target_idx,
                output_dir,
                f"{plot_id}_frame_{step_count:03d}",
                label,
            )
            step_count += 1

        # Update carry
        carry.inner_carry.z_H = z_H
        carry.inner_carry.z_L = z_L

    # Create GIF for this target cell
    _create_gif(
        output_dir, f"saliency_map_{plot_id}_frame_*.png", f"saliency_map_{plot_id}.gif"
    )


def _plot_heatmap(saliency, input_seq, target_idx, output_dir, filename_suffix, label):
    # Reshape to 9x9
    # input_seq length might be 81.
    if len(saliency) != 81:
        print(f"Warning: Saliency map length {len(saliency)} != 81. Skipping plot.")
        return

    saliency_grid = saliency.reshape(9, 9)
    input_grid = input_seq.reshape(9, 9)

    plt.figure(figsize=(10, 8))
    # Normalize saliency for consistent visualization?
    # Or let it scale? Scaling per frame is better to see relative importance.
    ax = sns.heatmap(
        saliency_grid,
        cmap="viridis",
        annot=False,
        square=True,
        cbar_kws={"label": "Gradient Magnitude"},
    )

    # Annotate with Sudoku numbers
    for r in range(9):
        for c in range(9):
            val = input_grid[r, c]
            idx = r * 9 + c

            text = ""
            color = "white"
            weight = "normal"

            if idx == target_idx:
                text = "?"  # Target
                color = "red"
                weight = "bold"
                # Draw a box around target
                rect = plt.Rectangle((c, r), 1, 1, fill=False, edgecolor="red", lw=3)
                ax.add_patch(rect)
            elif val == 1:
                text = "."  # Empty
                color = "gray"
            elif val == 0:
                text = "P"  # Pad? Should not happen in 81 grid usually
            else:
                text = str(val - 1)  # 2-10 -> 1-9
                # Dynamic text color based on background intensity
                color = (
                    "white"
                    if saliency_grid[r, c] < saliency_grid.max() * 0.5
                    else "black"
                )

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
        ax.axhline(i, color="white", lw=2)
        ax.axvline(i, color="white", lw=2)

    plt.title(f"Saliency Map - {label}", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"saliency_map_{filename_suffix}.png"))
    plt.close()


def _create_gif(output_dir, pattern, filename):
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

    final_output_dir = os.path.join(args.output_dir, variant, "9_saliency_map")
    print(f"Output Directory: {final_output_dir}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path)
    run_saliency_map(analyzer, final_output_dir, args.steps)
