import os
import torch
import pickle
import numpy as np
import argparse
from tqdm import tqdm
from analysis.phase1.diagnostic_analyzer import DiagnosticAnalyzer


def get_active_dims(baseline_pkl, top_k=50):
    """Identify top-k dimensions by total variation from Phase 1 results."""
    print(f"Loading baseline from {baseline_pkl}...")
    with open(baseline_pkl, "rb") as f:
        res = pickle.load(f)

    # z_traces: List of (T, S, D) or (T, D) arrays
    # In run_sudoku_diagnosis.py we saved z_traces as list of (T, D) (after mean pool?)
    # or (T, S, D)?
    # Let's check the generator code.
    # "z_T_D = torch.cat(z_trace_sample, dim=0).to(torch.float32).cpu().numpy()"
    # z_trace_sample is list of (1, D) (mean pooled) or (1, S, D)?
    # In the updated run_sudoku_diagnosis.py:
    # "z_trace_sample.append(z_t.detach().cpu())" -> z_t is (1, S, D)?
    # Wait, in run_sudoku_diagnosis, z_t comes from carry.inner_carry.z_H
    # z_H is (B, S, D). B=1.

    z_raw = res["z_traces"]  # List of (T, S, D) arrays (likely)

    # Compute global activity per dimension
    total_activity = np.zeros(z_raw[0].shape[-1])  # D

    for z_sample in z_raw:
        # z_sample: (T, S, D) or (T, D)
        if z_sample.ndim == 3:
            # Aggregate S
            z_sample = z_sample.mean(axis=1)  # (T, D)

        # Diff: (T-1, D)
        diff = np.abs(np.diff(z_sample, axis=0))
        total_activity += diff.sum(axis=0)

    # Sort activity descending
    sorted_indices = np.argsort(total_activity)[::-1]
    active_dims = sorted_indices[:top_k].copy()
    inactive_dims = sorted_indices[-200:].copy()  # For Exp 1.2 later

    print(f"identified Top-{top_k} active dims: {active_dims[:10]}...")
    return active_dims, inactive_dims


def run_lobotomy(
    checkpoint_path, data_path, baseline_pkl, output_dir, num_samples=20, max_steps=64
):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Setup Active Dims
    active_dims, _ = get_active_dims(baseline_pkl, top_k=50)
    active_mask = torch.zeros(512, dtype=torch.bool)  # Assuming D=512
    active_mask[active_dims] = True

    # 2. Variants Configuration
    # (name, alpha, start_step)
    variants = [
        ("Baseline", 1.0, 999),
        ("Hard_Zero", 0.0, 0),
        ("Soft_0.25", 0.25, 0),
        ("Soft_0.50", 0.50, 0),
        ("Delayed_10", 0.0, 10),
        ("Delayed_20", 0.0, 20),
    ]

    # 3. Model Setup
    analyzer = DiagnosticAnalyzer(checkpoint_path, data_path)
    dataloader = torch.utils.data.DataLoader(
        analyzer.dataset, batch_size=1, shuffle=False
    )
    model = analyzer.model
    model.eval()
    active_mask = active_mask.to(analyzer.device)

    # Results: {variant_name: {"soft": [], "hard": []}}
    all_results = {v[0]: {"soft": [], "hard": []} for v in variants}

    print(f"Running interventions on {num_samples} samples...")

    count = 0
    with torch.no_grad():
        for batch_data in tqdm(dataloader):
            if count >= num_samples:
                break

            raw_batch = batch_data[1]
            batch = {}
            for k, v in raw_batch.items():
                if v.dim() > 1 and v.shape[0] == 1 and v.shape[1] == 1:
                    batch[k] = v.squeeze(0).to(analyzer.device)
                elif v.dim() > 0 and v.shape[0] == 1:
                    batch[k] = v.squeeze(0).to(analyzer.device)
                else:
                    batch[k] = v.to(analyzer.device)
            if batch["inputs"].shape[0] != 1:
                batch = {k: v[0:1] for k, v in batch.items()}

            # Run Each Variant on SAME sample
            for name, alpha, start_step in variants:
                # Reset State
                carry = model.initial_carry(batch)
                carry.current_data = batch
                carry.steps = carry.steps.to(analyzer.device)
                carry.halted = carry.halted.to(analyzer.device)
                carry.inner_carry.z_H = carry.inner_carry.z_H.to(analyzer.device)
                carry.inner_carry.z_L = carry.inner_carry.z_L.to(analyzer.device)
                carry.inner_carry = model.inner.reset_carry(
                    carry.halted, carry.inner_carry
                )

                soft_trace = []
                hard_trace = []

                for t in range(max_steps):
                    # APPLY INTERVENTION
                    # Modifying z_H IN PLACE before it's used
                    if t >= start_step:
                        z = carry.inner_carry.z_H  # (1, S, D)

                        # Apply to z: z[:, :, active] *= alpha
                        # Need to handle dimensions carefully.
                        # active_mask is (D). z is (1, S, D).
                        # We can use boolean indexing on last dim?

                        if alpha == 0.0:
                            # Hard Zero
                            z[:, :, active_mask] = 0.0
                        else:
                            # Soft Attenuation
                            z[:, :, active_mask] *= alpha

                        # Write back (though it's reference, so it should stick)
                        carry.inner_carry.z_H = z

                    # Observe State (Post-Intervention)
                    z_t = carry.inner_carry.z_H
                    full_logits = model.inner.lm_head(z_t)
                    y_t = full_logits[:, model.inner.puzzle_emb_len :]

                    s_E = analyzer.compute_soft_intrinsic_energy(y_t).item()
                    h_E, _ = analyzer.compute_hard_intrinsic_energy(y_t)

                    soft_trace.append(s_E)
                    hard_trace.append(h_E.item())

                    # Step Model
                    new_inner_carry, _, _ = model.inner(
                        carry.inner_carry, carry.current_data
                    )
                    carry.inner_carry = new_inner_carry
                    carry.steps += 1

                all_results[name]["soft"].append(soft_trace)
                all_results[name]["hard"].append(hard_trace)

            count += 1

    # Save
    out_path = os.path.join(output_dir, "lobotomy_results.pkl")
    print(f"Saving results to {out_path}")
    with open(out_path, "wb") as f:
        pickle.dump(all_results, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--baseline_pkl", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    run_lobotomy(args.checkpoint, args.data_path, args.baseline_pkl, args.output_dir)
