import os
import torch
import torch.nn.functional as F
import pickle
from tqdm import tqdm
from analysis.phase1.diagnostic_analyzer import DiagnosticAnalyzer


def run_diagnosis(
    checkpoint_path: str,
    data_path: str,
    output_dir: str,
    num_samples: int = 50,
    alignment_subset: int = 20,
    max_steps: int = 64,
):
    os.makedirs(output_dir, exist_ok=True)

    # Initialize Analyzer
    analyzer = DiagnosticAnalyzer(checkpoint_path, data_path)
    analyzer.config_maze_tokens()  # Setup Maze constants

    # Load Dataset
    dataloader = torch.utils.data.DataLoader(
        analyzer.dataset, batch_size=1, shuffle=False
    )

    results = {
        "hard_energy": [],
        "soft_energy": [],
        "sup_energy": [],
        "dy_norm": [],
        "dz_norm": [],
        "momentum_sim": [],
        "alignment": [],
        "z_var": [],
        "steps": [],
    }

    print(f"Starting Maze Diagnosis on {num_samples} samples...")

    model = analyzer.model
    model.eval()

    count = 0
    with torch.no_grad():
        for batch_data in tqdm(dataloader):
            if count >= num_samples:
                break

            # Unpack DataLoader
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

            # Initialize Carry
            carry = model.initial_carry(batch)
            carry.current_data = batch

            carry.steps = carry.steps.to(analyzer.device)
            carry.halted = carry.halted.to(analyzer.device)
            carry.inner_carry.z_H = carry.inner_carry.z_H.to(analyzer.device)
            carry.inner_carry.z_L = carry.inner_carry.z_L.to(analyzer.device)

            carry.inner_carry = model.inner.reset_carry(carry.halted, carry.inner_carry)

            sample_hard_E = []
            sample_soft_E = []
            sample_sup_E = []
            sample_dy = []
            sample_dz = []
            sample_mom = []
            sample_align = {}
            sample_z_var = []

            prev_y = None
            prev_z = None
            prev_dy = None

            align_steps = {5, 10, 20, 40}
            stored_grad = None
            grad_step = -1

            for t in range(max_steps):
                z_t = carry.inner_carry.z_H

                # Decode
                full_logits = model.inner.lm_head(z_t)
                # Mazes usually rely on "inputs" grid layout.
                # Usually outputs match inputs shape.
                # Usually no puzzle_emb for Maze? Check puzzle_emb_len
                # Maze inputs are 30x30 = 900.
                # If puzzle_emb_len > 0, we slice.
                y_t = full_logits[:, model.inner.puzzle_emb_len :]

                # Metrics (MAZE SPECIFIC)
                h_E, _ = analyzer.compute_maze_hard_energy(y_t, batch["inputs"])
                s_E = analyzer.compute_maze_soft_energy(y_t, batch["inputs"])

                loss = F.cross_entropy(
                    y_t.reshape(-1, analyzer.model.config.vocab_size),
                    batch["labels"].view(-1).long(),
                    ignore_index=-100,
                )

                sample_hard_E.append(h_E.item())
                sample_soft_E.append(s_E.sum().item())  # s_E is (B,), sum for scalar
                sample_sup_E.append(loss.item())

                # Norms
                if prev_y is not None:
                    dy = y_t - prev_y
                    dz = z_t - prev_z

                    dy_norm = torch.norm(dy).item()
                    dz_norm = torch.norm(dz).item()

                    sample_dy.append(dy_norm)
                    sample_dz.append(dz_norm)

                    if prev_dy is not None:
                        sim = F.cosine_similarity(
                            dy.view(-1), prev_dy.view(-1), dim=0
                        ).item()
                        sample_mom.append(sim)
                    else:
                        sample_mom.append(0.0)

                    prev_dy = dy

                    # Force Alignment
                    if count < alignment_subset and t in align_steps:
                        # Compute Maze Gradient
                        # Need to hook gradient calc to use maze soft energy.
                        # We can reuse compute_intrinsic_gradient IF we can swap the energy function.
                        # Override temporarily or pass method?
                        # analyzer.compute_intrinsic_gradient calls "self.compute_soft_intrinsic_energy" which is Sudoku.
                        # We need to monkey patch or add arg.

                        # Let's perform gradient manually here to be safe and specific.
                        z_detached = z_t.detach().requires_grad_(True)
                        with torch.enable_grad():
                            full = model.inner.lm_head(z_detached)
                            puzzle = full[:, model.inner.puzzle_emb_len :]
                            # USE MAZE ENERGY
                            energy = analyzer.compute_maze_soft_energy(
                                puzzle, batch["inputs"]
                            ).sum()
                            g_int = torch.autograd.grad(energy, z_detached)[0]

                        stored_grad = g_int
                        grad_step = t

                else:
                    sample_dy.append(0.0)
                    sample_dz.append(0.0)
                    sample_mom.append(0.0)

                prev_y = y_t.clone()
                prev_z = z_t.clone()

                sample_z_var.append(z_t.std().item())

                # Step
                new_inner_carry, _, _ = model.inner(
                    carry.inner_carry, carry.current_data
                )
                carry.inner_carry = new_inner_carry
                carry.steps += 1

                # Alignment check
                if stored_grad is not None and (t == grad_step):
                    dz = carry.inner_carry.z_H - prev_z
                    sim = F.cosine_similarity(
                        dz.view(-1), -stored_grad.view(-1), dim=0
                    ).item()
                    sample_align[t] = sim
                    stored_grad = None

            results["hard_energy"].append(sample_hard_E)
            results["soft_energy"].append(sample_soft_E)
            results["sup_energy"].append(sample_sup_E)
            results["dy_norm"].append(sample_dy)
            results["dz_norm"].append(sample_dz)
            results["momentum_sim"].append(sample_mom)
            results["z_var"].append(sample_z_var)
            if count < alignment_subset:
                results["alignment"].append(sample_align)

            count += 1

    print(f"Saving results to {output_dir}/maze_diagnosis.pkl")
    with open(f"{output_dir}/maze_diagnosis.pkl", "wb") as f:
        pickle.dump(results, f)

    print("Done.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    run_diagnosis(args.checkpoint, args.data_path, args.output_dir)
