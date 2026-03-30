import os
import torch
import torch.nn.functional as F
import pickle
from tqdm import tqdm
from analysis.phase1.diagnostic_analyzer import DiagnosticAnalyzer


def run_diagnosis(
    checkpoints: list,
    data_path: str,
    output_dir: str,
    num_samples: int = 50,
    alignment_subset: int = 20,
    max_steps: int = 64,
):
    os.makedirs(output_dir, exist_ok=True)

    for ckpt_path in checkpoints:
        step_name = os.path.basename(ckpt_path)
        print(f"--- Diagnosing Checkpoint: {step_name} ---")

        # Initialize Analyzer
        analyzer = DiagnosticAnalyzer(ckpt_path, data_path)

        # Load Dataset
        # analyzer.dataset is already loaded with test set
        dataloader = torch.utils.data.DataLoader(
            analyzer.dataset,
            batch_size=1,
            shuffle=False,  # Process one by one for clean analysis
        )

        results = {
            "hard_energy": [],
            "soft_energy": [],
            "sup_energy": [],
            "dy_norm": [],
            "dz_norm": [],
            "momentum_sim": [],
            "alignment": [],  # For subset
            "z_dim_std": [],  # (N, D) - Std dev of each dim over time T
            "z_traces": [],  # (N, T, D) -- stored as list of numpy arrays
            "steps": [],
        }

        model = analyzer.model
        model.eval()

        count = 0
        with torch.no_grad():
            for batch_data in tqdm(dataloader):
                if count >= num_samples:
                    break

                # Unpack DataLoader output: (set_name_list, batch_dict, size_list)
                # PuzzleDataset returns (set_name, batch, size)
                # DataLoader(batch_size=1) collates these.
                # batch_data is likely [set_names, batch_dicts, sizes]

                # batch_data[1] is the dict we want.
                # It might be collated (stacked).
                raw_batch = batch_data[1]

                # Check dimensions. Expecting [1, 1, ...] or [1, ...]
                # We want [1, ...] (Batch size 1)
                batch = {}
                for k, v in raw_batch.items():
                    # If v has 5 dims [1, 1, 81, 9, ...], squeeze first
                    # If v has 3 dims [1, 1, 81], squeeze first
                    # Usually v is [LoaderBatch, DatasetBatch, ...]
                    if v.dim() > 1 and v.shape[0] == 1 and v.shape[1] == 1:
                        batch[k] = v.squeeze(0).to(
                            analyzer.device
                        )  # Squeeze loader dim
                    elif v.dim() > 0 and v.shape[0] == 1:
                        batch[k] = v.squeeze(0).to(analyzer.device)
                    else:
                        batch[k] = v.to(analyzer.device)

                # Re-verify batch size 1
                if batch["inputs"].shape[0] != 1:
                    # If unexpected, just take first
                    print(
                        f"Warning: Batch size {batch['inputs'].shape[0]}, taking first."
                    )
                    batch = {k: v[0:1] for k, v in batch.items()}

                # Initialize Carry
                carry = model.initial_carry(batch)
                carry.current_data = batch

                # Move carry state to device (initial_carry creates them on CPU by default)
                carry.steps = carry.steps.to(analyzer.device)
                carry.halted = carry.halted.to(analyzer.device)
                carry.inner_carry.z_H = carry.inner_carry.z_H.to(analyzer.device)
                carry.inner_carry.z_L = carry.inner_carry.z_L.to(analyzer.device)

                # CRITICAL: Reset inner carry manually (fix for empty carry bug)
                carry.inner_carry = model.inner.reset_carry(
                    carry.halted, carry.inner_carry
                )

                # Trace Storage
                z_trace_sample = []  # List of (1, D) tensors
                sample_align = []  # List of floats

                # State tracking
                prev_y = None
                prev_z = None
                prev_dy = None

                stored_grad = None  # Gradient from previous step

                # Storage for this sample
                sample_hard_E = []
                sample_soft_E = []
                sample_sup_E = []
                sample_dy = []
                sample_dz = []
                sample_mom = []

                # Inference Loop
                for t in range(max_steps):
                    # 1. Current State Access
                    # z_t is z_H from carry
                    z_t = carry.inner_carry.z_H

                    # Store Raw z for Heatmaps
                    z_trace_sample.append(z_t.detach().cpu())  # (1, D)

                    # Decode y_t (logits)
                    # Matches model logic: output = lm_head(z_H)
                    full_logits = model.inner.lm_head(z_t)
                    y_t = full_logits[:, model.inner.puzzle_emb_len :]

                    # 2. Compute Metrics
                    # Energies
                    h_E, _ = analyzer.compute_hard_intrinsic_energy(y_t)
                    s_E = analyzer.compute_soft_intrinsic_energy(y_t)

                    # Supervised Energy
                    loss = F.cross_entropy(
                        y_t.reshape(-1, analyzer.model.config.vocab_size),
                        batch["labels"].view(-1).long(),
                        ignore_index=-100,
                    )

                    sample_hard_E.append(h_E.item())
                    sample_soft_E.append(s_E.item())
                    sample_sup_E.append(loss.item())

                    # Norms & Momentum
                    if prev_y is not None:
                        dy = y_t - prev_y
                        dz = z_t - prev_z

                        dy_norm = torch.norm(dy).item()
                        dz_norm = torch.norm(dz).item()

                        sample_dy.append(dy_norm)
                        sample_dz.append(dz_norm)

                        if prev_dy is not None:
                            # CosSim(dy_t, dy_{t-1})
                            # Flatten for sim
                            sim = F.cosine_similarity(
                                dy.view(-1), prev_dy.view(-1), dim=0
                            ).item()
                            sample_mom.append(sim)
                        else:
                            sample_mom.append(0.0)

                        prev_dy = dy

                        # ALIGNMENT CHECK (Every step)
                        # stored_grad is Gradient of E at z_{t-1}
                        # dz is z_t - z_{t-1}
                        # We compare dz with -stored_grad
                        if stored_grad is not None:
                            sim = F.cosine_similarity(
                                dz.view(-1), -stored_grad.view(-1), dim=0
                            ).item()
                            sample_align.append(sim)
                        else:
                            sample_align.append(0.0)  # No alignment for first step

                        # Compute Gradient for NEXT step comparison
                        # Gradient of Intrinsic Energy at CURRENT z_t
                        z_detached = z_t.detach().requires_grad_(True)
                        with torch.enable_grad():
                            full = model.inner.lm_head(z_detached)
                            puzzle = full[:, model.inner.puzzle_emb_len :]
                            energy = analyzer.compute_soft_intrinsic_energy(
                                puzzle
                            ).sum()
                            g_int = torch.autograd.grad(energy, z_detached)[0]
                        stored_grad = g_int

                    else:
                        sample_dy.append(0.0)
                        sample_dz.append(0.0)
                        sample_mom.append(0.0)
                        sample_align.append(0.0)

                        # Compute Gradient for first step too
                        z_detached = z_t.detach().requires_grad_(True)
                        with torch.enable_grad():
                            full = model.inner.lm_head(z_detached)
                            puzzle = full[:, model.inner.puzzle_emb_len :]
                            energy = analyzer.compute_soft_intrinsic_energy(
                                puzzle
                            ).sum()
                            g_int = torch.autograd.grad(energy, z_detached)[0]
                        stored_grad = g_int

                    prev_y = y_t.clone()
                    prev_z = z_t.clone()

                    # 3. Model Step
                    # Forward inner model
                    # Note: valid only if t < max_steps - 1?
                    # Actually we can run T steps.

                    # We need to manually invoke the inner loop logic or call forward?
                    # If we call model.forward, it does everything including updates.
                    # But we want step-by-step.
                    # model.forward call:
                    # new_inner_carry, logits, (q_halt, q_cont) = self.inner(new_inner_carry, new_current_data)

                    # self.inner forward:
                    # 1. H_cycles loop (no grad)
                    # 2. Final loop (grad)
                    # 3. Return output

                    # Wait, TRM forward runs the WHOLE H_cycles loop?
                    # Yes. `trm.py`: loops H_cycles times.
                    # So `model.forward` executes ONE "step" of the outer recurrence (which corresponds to our `t`).
                    # Yes. `t` in our analysis is the "Thinking Step" count.
                    # So we just call model.forward (or manually inner).
                    # `model.forward` handles `reset_carry` (which we effectively disabled/managed) and halting logic.
                    # We should use `model.inner` directly to avoid implicit resets or halting intervention.

                    new_inner_carry, _, _ = model.inner(
                        carry.inner_carry, carry.current_data
                    )

                    # Update carry
                    carry.inner_carry = new_inner_carry
                    carry.steps += 1

                # End of sample
                results["hard_energy"].append(sample_hard_E)
                results["soft_energy"].append(sample_soft_E)
                results["sup_energy"].append(sample_sup_E)
                results["dy_norm"].append(sample_dy)
                results["dz_norm"].append(sample_dz)
                results["momentum_sim"].append(sample_mom)
                results["alignment"].append(sample_align)

                # Z Trace: Stack (T, 1, D) -> (T, D)
                z_T_D = torch.cat(z_trace_sample, dim=0).to(torch.float32).cpu().numpy()
                results["z_traces"].append(z_T_D)

                count += 1

        # Save per checkpoint
        out_name = f"sudoku_diagnosis_{step_name}.pkl"
        print(f"Saving {out_name}...")
        with open(os.path.join(output_dir, out_name), "wb") as f:
            pickle.dump(results, f)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    run_diagnosis(args.checkpoints, args.data_path, args.output_dir)
