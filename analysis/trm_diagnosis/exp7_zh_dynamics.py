"""
EXP 7: z_H Change Magnitude Across ACT Steps
=============================================
Q: What is the recurrence actually computing? Where and how much does z_H change?

Method:
  At each ACT step t:
    - Capture z_H(t) before and after (via step t vs step t-1)
    - Compute ||z_H(t) - z_H(t-1)||_F  (global Frobenius norm)
    - Per-position norm: ||z_H(t)[pos] - z_H(t-1)[pos]||_2  for each of the 916 positions
    - Separate output positions (grid tokens at 16:) from puzzle_emb positions (:16)

Questions:
  - Type 1 (f2829549, aabf363d): is change near-zero from step 1?
    Yes → embedding has the answer, recurrence does nothing.
  - Type 2 (4258a5f9 base): does change norm drop to ~0 at step 4 and stay zero?
    Yes → stable fixed point confirmed.
  - Type 3 (0d3d703e aug — period-2): does global norm oscillate with period 2?
    And which positions oscillate? Grid positions or puzzle_emb positions?
  - Type 4 (007bbfb7): which positions change between step 2 (near-miss) and step 3?
    Are they the 3 wrong tokens? Does change correlate with token errors?
  - 62c24649: large change at step 5 (when correct → corrupted)?

Key metrics per step:
  1. global_frob:  scalar Frobenius norm of (z_H(t) - z_H(t-1))
  2. grid_frob:    Frobenius norm over output grid positions (tokens 16:916)
  3. emb_frob:     Frobenius norm over puzzle_emb positions (tokens 0:16)
  4. per_pos_norm: (916,) per-position L2 norm of change vector

Outputs:
  per_puzzle/<name>.txt   : per-step change magnitudes + per-step token accuracy
  summary.txt             : aggregate table
  results.json            : raw numbers

Usage:
  conda run --no-capture-output -n torch python -u analysis/exp7_zh_dynamics.py \\
    --checkpoint checkpoints/Arc40-1000aug-ACT-torch/arc40_intensive_20260318_192812/step_53806 \\
    --data-path data/arc40-1000aug \\
    --out-dir analysis/results/exp7_zh_dynamics
"""

import os
import sys
import json
import argparse
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.common import TRMAnalyzer

IGNORE_LABEL_ID = -100


def compute_accuracy(preds, labels):
    mask = labels != IGNORE_LABEL_ID
    token_correct = ((preds == labels) & mask).float()
    token_acc = token_correct.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
    exact = (token_correct.sum(dim=-1) == mask.sum(dim=-1).float())
    return token_acc.cpu(), exact.cpu()


def run_with_zh_tracking(model, batch, device, max_steps=16):
    """
    Run max_steps ACT steps and track z_H at each step.
    Returns list of dicts per step with change statistics.
    """
    puzzle_emb_len = model.inner.puzzle_emb_len  # 16

    model.eval()
    with torch.no_grad():
        b = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        labels = batch["labels"]
        b_full = {**b, "labels": labels.to(device)}

        carry = model.initial_carry(b_full)
        carry.inner_carry.z_H = carry.inner_carry.z_H.to(device)
        carry.inner_carry.z_L = carry.inner_carry.z_L.to(device)
        carry.steps = carry.steps.to(device)
        carry.halted = carry.halted.to(device)
        carry.current_data = {k: v.to(device) for k, v in carry.current_data.items()}

        prev_z_H = carry.inner_carry.z_H.clone()  # (B, seq_len, D)  = H_init at step 0

        results = []
        for step_idx in range(max_steps):
            carry, outputs = model(carry, b_full)
            curr_z_H = carry.inner_carry.z_H  # (B, seq_len, D)

            preds = outputs["logits"].argmax(dim=-1).cpu()
            token_acc, exact = compute_accuracy(preds, labels.cpu())

            # Change vector: (B, seq_len, D)
            delta = curr_z_H.float() - prev_z_H.float()  # (B, seq_len, D)

            # Global Frobenius norm (per batch element, then mean)
            global_frob = delta.norm(dim=-1).norm(dim=-1)  # (B,) — per example
            # Split by position
            emb_frob  = delta[:, :puzzle_emb_len, :].norm(dim=-1).norm(dim=-1)   # (B,)
            grid_frob = delta[:, puzzle_emb_len:, :].norm(dim=-1).norm(dim=-1)   # (B,)
            # Per-position norm: (B, seq_len)
            per_pos = delta.norm(dim=-1)   # (B, seq_len)

            results.append({
                "step": step_idx + 1,
                "token_acc": token_acc,
                "exact": exact,
                "preds": preds.cpu(),
                "global_frob": global_frob.cpu(),   # (B,)
                "emb_frob": emb_frob.cpu(),          # (B,)
                "grid_frob": grid_frob.cpu(),         # (B,)
                "per_pos": per_pos.cpu(),             # (B, seq_len) — for selected puzzles
            })

            prev_z_H = curr_z_H.clone()

        return results, labels.cpu()


def load_examples(data_path, identifiers, mode="base", n_per_puzzle=5, seed=42):
    """Load base or aug examples from test split."""
    rng = np.random.default_rng(seed)
    split_dir = os.path.join(data_path, "test")
    inputs_mm = np.load(os.path.join(split_dir, "all__inputs.npy"), mmap_mode="r")
    labels_mm = np.load(os.path.join(split_dir, "all__labels.npy"), mmap_mode="r")
    pids_mm   = np.load(os.path.join(split_dir, "all__puzzle_identifiers.npy"), mmap_mode="r")
    grp_idx   = np.load(os.path.join(split_dir, "all__group_indices.npy"), mmap_mode="r")
    puz_idx   = np.load(os.path.join(split_dir, "all__puzzle_indices.npy"), mmap_mode="r")

    inp, lbl, pids, names, groups = [], [], [], [], []
    for g in range(len(grp_idx) - 1):
        p_start, p_end = grp_idx[g], grp_idx[g + 1]
        if mode == "base":
            chosen = [0]
        else:
            n_puz = p_end - p_start
            chosen = rng.choice(n_puz, size=min(n_per_puzzle, n_puz), replace=False)
        for c in chosen:
            puzzle_idx = p_start + c
            ex_idx = puz_idx[puzzle_idx]
            inp.append(inputs_mm[ex_idx])
            l = labels_mm[ex_idx].astype(np.int32)
            l[l == 0] = -100
            lbl.append(l)
            pid = int(pids_mm[puzzle_idx])
            pids.append(pid)
            name = identifiers[pid] if pid < len(identifiers) else f"id_{pid}"
            names.append(name)
            groups.append(g)
    return inp, lbl, pids, names, groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    per_puzzle_dir = os.path.join(args.out_dir, "per_puzzle")
    os.makedirs(per_puzzle_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path, device=device)
    model = analyzer.model
    puzzle_emb_len = model.inner.puzzle_emb_len

    with open(os.path.join(args.data_path, "identifiers.json")) as f:
        identifiers = json.load(f)

    all_results = {}

    for mode in ["base", "aug"]:
        print(f"\n{'='*70}\nMODE: {mode.upper()}\n{'='*70}")
        n_per = 5 if mode == "aug" else 1
        inp, lbl, pids, names, groups = load_examples(
            args.data_path, identifiers, mode=mode, n_per_puzzle=n_per)

        # Process one-at-a-time to capture per-position data cleanly
        group_results = {}  # group_id → list of per-example results

        for i, (x, l, pid, name, g) in enumerate(zip(inp, lbl, pids, names, groups)):
            batch = {
                "inputs": torch.tensor(x[None], dtype=torch.int32),
                "labels": torch.tensor(l[None], dtype=torch.int32),
                "puzzle_identifiers": torch.tensor([pid], dtype=torch.int32),
            }
            step_results, _ = run_with_zh_tracking(model, batch, device, max_steps=args.max_steps)

            ex_info = {
                "name": name,
                "pid": pid,
                "steps": []
            }
            for sr in step_results:
                ex_info["steps"].append({
                    "step": sr["step"],
                    "token_acc": sr["token_acc"].item(),
                    "exact": sr["exact"].item(),
                    "global_frob": sr["global_frob"].item(),
                    "emb_frob": sr["emb_frob"].item(),
                    "grid_frob": sr["grid_frob"].item(),
                    "per_pos": sr["per_pos"][0].tolist(),  # (seq_len,)
                })

            if g not in group_results:
                group_results[g] = []
            group_results[g].append(ex_info)

            if (i + 1) % 10 == 0:
                print(f"  [{i+1}/{len(inp)}] {name}")

        # Aggregate per group and write per-puzzle logs
        group_names = {}
        for g, ex_list in group_results.items():
            base_name = ex_list[0]["name"].split("|||")[0]
            group_names[g] = base_name

            out_path = os.path.join(per_puzzle_dir, f"{base_name}_{mode}.txt")
            with open(out_path, "w") as f:
                f.write(f"EXP 7: z_H Dynamics — {base_name} [{mode}]\n")
                f.write(f"{'='*65}\n")
                f.write(f"Examples: {len(ex_list)}\n\n")

                # Average across examples
                n_steps = len(ex_list[0]["steps"])
                for s_idx in range(n_steps):
                    step = ex_list[0]["steps"][s_idx]["step"]
                    avg_token = np.mean([ex["steps"][s_idx]["token_acc"] for ex in ex_list])
                    avg_exact = np.mean([ex["steps"][s_idx]["exact"] for ex in ex_list])
                    avg_global = np.mean([ex["steps"][s_idx]["global_frob"] for ex in ex_list])
                    avg_emb    = np.mean([ex["steps"][s_idx]["emb_frob"] for ex in ex_list])
                    avg_grid   = np.mean([ex["steps"][s_idx]["grid_frob"] for ex in ex_list])

                    f.write(f"Step {step:2d}: token={avg_token:.4f} exact={avg_exact:.4f} | "
                            f"ΔzH_global={avg_global:8.4f}  Δemb={avg_emb:7.4f}  Δgrid={avg_grid:8.4f}\n")

                f.write(f"\n")

                # Per-example detail for first 3 examples
                for ex in ex_list[:3]:
                    f.write(f"\n  --- {ex['name']} ---\n")
                    f.write(f"  {'Step':>4}  {'ΔzH_global':>11}  {'Δemb':>10}  {'Δgrid':>11}  "
                            f"{'token':>7}  {'exact':>6}\n")
                    for s in ex["steps"]:
                        f.write(f"  {s['step']:>4}  {s['global_frob']:>11.4f}  "
                                f"{s['emb_frob']:>10.4f}  {s['grid_frob']:>11.4f}  "
                                f"{s['token_acc']:>7.4f}  {int(s['exact']):>6}\n")

            key = f"{base_name}_{mode}"
            all_results[key] = {
                "base_name": base_name,
                "mode": mode,
                "n_examples": len(ex_list),
                "per_step": []
            }
            n_steps = len(ex_list[0]["steps"])
            for s_idx in range(n_steps):
                step = ex_list[0]["steps"][s_idx]["step"]
                all_results[key]["per_step"].append({
                    "step": step,
                    "token_acc": float(np.mean([ex["steps"][s_idx]["token_acc"] for ex in ex_list])),
                    "exact": float(np.mean([ex["steps"][s_idx]["exact"] for ex in ex_list])),
                    "global_frob": float(np.mean([ex["steps"][s_idx]["global_frob"] for ex in ex_list])),
                    "emb_frob": float(np.mean([ex["steps"][s_idx]["emb_frob"] for ex in ex_list])),
                    "grid_frob": float(np.mean([ex["steps"][s_idx]["grid_frob"] for ex in ex_list])),
                })

        print(f"  Done. {len(group_results)} groups processed.")

    # ── Global summary ─────────────────────────────────────────────────────────
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("EXP 7: z_H Change Dynamics — Summary\n")
        f.write("="*70 + "\n\n")
        f.write("Focus puzzles (key dynamics cases):\n\n")

        focus = ["f2829549", "4258a5f9", "0d3d703e", "007bbfb7", "62c24649", "aabf363d"]
        for mode in ["base", "aug"]:
            f.write(f"\n{'─'*65}\nMODE: {mode.upper()}\n{'─'*65}\n")
            f.write(f"{'Puzzle':<15}  {'S1 ΔzH':>8}  {'S2 ΔzH':>8}  {'S3 ΔzH':>8}  "
                    f"{'S4 ΔzH':>8}  {'S16 ΔzH':>8}  {'S1 ex':>6}  {'S4 ex':>6}  {'S16 ex':>6}\n")
            f.write("─"*90 + "\n")
            for name in focus:
                key = f"{name}_{mode}"
                if key not in all_results:
                    continue
                r = all_results[key]["per_step"]
                s1  = r[0]["global_frob"] if len(r) > 0 else 0
                s2  = r[1]["global_frob"] if len(r) > 1 else 0
                s3  = r[2]["global_frob"] if len(r) > 2 else 0
                s4  = r[3]["global_frob"] if len(r) > 3 else 0
                s16 = r[15]["global_frob"] if len(r) > 15 else 0
                e1  = r[0]["exact"] if len(r) > 0 else 0
                e4  = r[3]["exact"] if len(r) > 3 else 0
                e16 = r[15]["exact"] if len(r) > 15 else 0
                f.write(f"{name:<15}  {s1:>8.3f}  {s2:>8.3f}  {s3:>8.3f}  {s4:>8.3f}  "
                        f"{s16:>8.3f}  {e1:>6.3f}  {e4:>6.3f}  {e16:>6.3f}\n")

        f.write("\n\n")
        f.write("ALL PUZZLES (base mode) — step 1 and 16 change magnitude:\n\n")
        f.write(f"{'Puzzle':<20}  {'S1 ΔzH':>8}  {'S16 ΔzH':>8}  {'S1 ex':>7}  {'S16 ex':>7}  "
                f"{'S1 Δemb':>8}  {'S1 Δgrid':>9}\n")
        f.write("─"*80 + "\n")
        for key, r in sorted(all_results.items()):
            if r["mode"] != "base":
                continue
            ps = r["per_step"]
            s1  = ps[0]["global_frob"] if ps else 0
            s16 = ps[15]["global_frob"] if len(ps) > 15 else 0
            e1  = ps[0]["exact"] if ps else 0
            e16 = ps[15]["exact"] if len(ps) > 15 else 0
            emb1  = ps[0]["emb_frob"] if ps else 0
            grid1 = ps[0]["grid_frob"] if ps else 0
            f.write(f"{r['base_name']:<20}  {s1:>8.3f}  {s16:>8.3f}  {e1:>7.3f}  "
                    f"{e16:>7.3f}  {emb1:>8.3f}  {grid1:>9.3f}\n")

    # Save JSON (skip per_pos to keep manageable)
    json_out = {k: {kk: vv for kk, vv in v.items() if kk != "per_pos"}
                for k, v in all_results.items()}
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(json_out, f, indent=2)

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    with open(summary_path) as f:
        print(f.read())


if __name__ == "__main__":
    main()
