import os
import sys
import argparse
import torch
import imageio

# Add project root to path
sys.path.append(os.getcwd())

from analysis.common import TRMAnalyzer


def run_cinema_of_logic(analyzer: TRMAnalyzer, output_dir: str, num_steps: int = 8):
    """
    Experiment 1: Cinema of Logic (High-Resolution)
    Visualizes the board state at each internal H and L cycle.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Get one batch
    dataloader = torch.utils.data.DataLoader(analyzer.dataset, batch_size=None)
    batch_name, batch, _ = next(iter(dataloader))

    # Move to device
    batch = {k: v.to(analyzer.device) for k, v in batch.items()}

    inputs = batch["inputs"]  # [1, L]
    labels = batch["labels"]  # [1, L]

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

    print(f"Running Cinema of Logic (High-Res) for {num_steps} steps...")
    print(
        f"Config: H_cycles={analyzer.model.config.H_cycles}, L_cycles={analyzer.model.config.L_cycles}"
    )

    frames = []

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
            # We need to manually unroll model.inner to probe internals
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
                    # Decode z_L to see what the "Lower Level" is thinking
                    logits = analyzer.model.inner.lm_head(z_L)[
                        :, analyzer.model.config.puzzle_emb_len :
                    ]
                    _save_frame(
                        analyzer,
                        inputs,
                        labels,
                        logits,
                        t,
                        h,
                        l,
                        "L",
                        output_dir,
                        frames,
                    )

                # Update z_H
                z_H = analyzer.model.inner.L_level(z_H, z_L, **seq_info)

                # Probe z_H
                # Decode z_H to see what the "Higher Level" is thinking
                logits = analyzer.model.inner.lm_head(z_H)[
                    :, analyzer.model.config.puzzle_emb_len :
                ]
                _save_frame(
                    analyzer,
                    inputs,
                    labels,
                    logits,
                    t,
                    h,
                    analyzer.model.config.L_cycles,
                    "H",
                    output_dir,
                    frames,
                )

            # Update carry for next step
            carry.inner_carry.z_H = z_H
            carry.inner_carry.z_L = z_L

    # Create GIF
    gif_path = os.path.join(output_dir, "cinema_of_logic.gif")
    print(f"Creating GIF at {gif_path}")
    images = [imageio.imread(f) for f in frames]
    # Faster frame rate because there are many frames
    imageio.mimsave(gif_path, images, duration=0.1)


def _save_frame(
    analyzer, inputs, labels, logits, t, h, l, level_type, output_dir, frames
):
    # Calculate Entropy
    logits_f32 = logits.float()
    dist = torch.distributions.Categorical(logits=logits_f32)
    entropy = dist.entropy()
    entropy = torch.nan_to_num(entropy, nan=0.0)

    preds = torch.argmax(logits, dim=-1)

    avg_entropy = entropy.mean().item()

    frame_name = f"frame_t{t:02d}_h{h:02d}_l{l:02d}_{level_type}.png"
    frame_path = os.path.join(output_dir, frame_name)

    analyzer.plot_sudoku(
        inputs[0],
        preds[0],
        labels[0],
        entropy[0].float(),
        f"Step {t} | H {h} | L {l} ({level_type}) | Avg H: {avg_entropy:.2f}",
        frame_path,
    )
    frames.append(frame_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="analysis_results")
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()

    # Determine variant from checkpoint path for better output structure
    # e.g. .../trm_mi_sudo_atn_h100/... -> attn
    variant = "unknown"
    if "atn" in args.checkpoint:
        variant = "attn"
    elif "mlp" in args.checkpoint:
        variant = "mlp"

    # Override output dir to include variant and experiment name
    final_output_dir = os.path.join(args.output_dir, variant, "1_cinema_of_logic")
    print(f"Output Directory: {final_output_dir}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path)
    run_cinema_of_logic(analyzer, final_output_dir, args.steps)
