"""
EXP 9: Active Manifold on ARC
==============================
Q: Which hidden dimensions are "active" during ARC solving?
   Are they the same ~50 dims across all puzzles (one shared algorithm)?
   Or different dims per puzzle type (implicit specialization)?
   For unsolved puzzles: do they fail to activate any clear manifold?

Phase 1 found ~50 of 512 hidden dims account for most z_H variance during solving
(Sudoku/Maze). Those dims are causally necessary: zeroing them kills performance.

Method:
  For each of the 40 base ARC puzzles:
    1. Run 16 ACT steps, capture z_H at each step: (16, 916, D)
    2. Compute per-dim variance across steps and positions:
       - activity[d] = std(z_H[:, :, d]) over steps and positions
       - Top-K dims by activity = "active manifold"
    3. Compare:
       - Solved vs unsolved puzzles: different top-K dims?
       - Rule types: same or different active dims?
    4. Causal ablation: zero top-K dims in z_H at each step, measure accuracy drop

Key questions:
  - Does TRM use ONE shared algorithm (same ~50 dims for all puzzles)?
    Yes → universal solver, specialization via embedding
    No → implicit specialization, different circuits per rule type
  - For unsolved puzzles: do they fail to activate any clear manifold?
    → Would indicate failure to engage the reasoning pathway at all
  - Global top-K dims (across all puzzles) vs per-puzzle top-K: how much overlap?

Outputs:
  active_dims_summary.txt  : top-K dims per puzzle + overlap analysis
  causal_ablation.txt      : accuracy drop from zeroing top-K dims
  results.json             : raw numbers
  plots/                   : heatmaps of per-dim activity (if matplotlib available)

Usage:
  conda run --no-capture-output -n torch python -u analysis/exp9_active_manifold.py \\
    --checkpoint checkpoints/Arc40-1000aug-ACT-torch/arc40_intensive_20260318_192812/step_53806 \\
    --data-path data/arc40-1000aug \\
    --out-dir analysis/results/exp9_active_manifold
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
TOP_K = 50  # Number of "active" dims to track (matching phase1 finding)


def compute_accuracy(preds, labels):
    mask = labels != IGNORE_LABEL_ID
    token_correct = ((preds == labels) & mask).float()
    token_acc = token_correct.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
    exact = (token_correct.sum(dim=-1) == mask.sum(dim=-1).float())
    return token_acc.cpu(), exact.cpu()


def run_and_collect_zh(model, inputs_t, labels_t, pids_t, device, max_steps=16):
    """
    Run max_steps ACT steps, collect z_H at each step.
    Returns:
      zh_trace: (max_steps, seq_len, D) float32 numpy array
      step_results: list of {step, token_acc, exact}
    """
    model.eval()
    with torch.no_grad():
        batch = {
            "inputs": inputs_t.to(device),
            "labels": labels_t.to(device),
            "puzzle_identifiers": pids_t.to(device),
        }
        carry = model.initial_carry(batch)
        carry.inner_carry.z_H = carry.inner_carry.z_H.to(device)
        carry.inner_carry.z_L = carry.inner_carry.z_L.to(device)
        carry.steps = carry.steps.to(device)
        carry.halted = carry.halted.to(device)
        carry.current_data = {k: v.to(device) for k, v in carry.current_data.items()}

        zh_steps = []
        step_results = []

        for _ in range(max_steps):
            carry, outputs = model(carry, batch)
            zh = carry.inner_carry.z_H  # (1, seq_len, D)
            zh_steps.append(zh[0].float().cpu().numpy())  # (seq_len, D)

            preds = outputs["logits"].argmax(dim=-1).cpu()
            tok, ex = compute_accuracy(preds, labels_t.cpu())
            step_results.append({
                "step": int(carry.steps.max().item()),
                "token_acc": tok.mean().item(),
                "exact": ex.float().mean().item(),
            })

        zh_trace = np.stack(zh_steps, axis=0)  # (T, seq_len, D)
        return zh_trace, step_results


def run_with_zeroed_carry(model, inputs_t, labels_t, pids_t, device, zero_dims, max_steps=16):
    """
    Ablation variant A: zero `zero_dims` in z_H/z_L carry BEFORE each forward pass.
    Limitation: step 1's carry is reset to H_init INSIDE model.forward() (because
    carry.halted=True initially), so the zeroing has no effect on step 1.
    This only ablates the carry state passed INTO steps 2-16.
    """
    model.eval()
    with torch.no_grad():
        batch = {
            "inputs": inputs_t.to(device),
            "labels": labels_t.to(device),
            "puzzle_identifiers": pids_t.to(device),
        }
        carry = model.initial_carry(batch)
        carry.inner_carry.z_H = carry.inner_carry.z_H.to(device)
        carry.inner_carry.z_L = carry.inner_carry.z_L.to(device)
        carry.steps = carry.steps.to(device)
        carry.halted = carry.halted.to(device)
        carry.current_data = {k: v.to(device) for k, v in carry.current_data.items()}

        step_results = []
        for _ in range(max_steps):
            carry.inner_carry.z_H[:, :, zero_dims] = 0.0
            carry.inner_carry.z_L[:, :, zero_dims] = 0.0
            carry, outputs = model(carry, batch)
            preds = outputs["logits"].argmax(dim=-1).cpu()
            tok, ex = compute_accuracy(preds, labels_t.cpu())
            step_results.append({
                "step": int(carry.steps.max().item()),
                "token_acc": tok.mean().item(),
                "exact": ex.float().mean().item(),
            })
        return step_results


def run_with_zeroed_hinit(model, inputs_t, labels_t, pids_t, device, zero_dims, max_steps=16):
    """
    Ablation variant B: zero `zero_dims` in model.inner.H_init and model.inner.L_init,
    AND zero them in the carry between each step.
    This properly ablates step 1 as well: when model.forward() resets carry to H_init
    (because carry.halted=True on first call), the zeroed H_init is used.
    All 16 steps run with the active dims zeroed throughout.
    H_init and L_init are restored after the run.
    """
    model.eval()
    # Temporarily patch H_init and L_init
    orig_H = model.inner.H_init.data.clone()
    orig_L = model.inner.L_init.data.clone()
    model.inner.H_init.data[zero_dims] = 0.0
    model.inner.L_init.data[zero_dims] = 0.0

    try:
        with torch.no_grad():
            batch = {
                "inputs": inputs_t.to(device),
                "labels": labels_t.to(device),
                "puzzle_identifiers": pids_t.to(device),
            }
            carry = model.initial_carry(batch)
            carry.inner_carry.z_H = carry.inner_carry.z_H.to(device)
            carry.inner_carry.z_L = carry.inner_carry.z_L.to(device)
            carry.steps = carry.steps.to(device)
            carry.halted = carry.halted.to(device)
            carry.current_data = {k: v.to(device) for k, v in carry.current_data.items()}

            step_results = []
            for _ in range(max_steps):
                # Also zero carry between steps (for steps 2+, where carry is not reset)
                carry.inner_carry.z_H[:, :, zero_dims] = 0.0
                carry.inner_carry.z_L[:, :, zero_dims] = 0.0
                carry, outputs = model(carry, batch)
                preds = outputs["logits"].argmax(dim=-1).cpu()
                tok, ex = compute_accuracy(preds, labels_t.cpu())
                step_results.append({
                    "step": int(carry.steps.max().item()),
                    "token_acc": tok.mean().item(),
                    "exact": ex.float().mean().item(),
                })
    finally:
        model.inner.H_init.data.copy_(orig_H)
        model.inner.L_init.data.copy_(orig_L)

    return step_results


def load_base_examples(data_path, identifiers):
    split_dir = os.path.join(data_path, "test")
    inputs_mm = np.load(os.path.join(split_dir, "all__inputs.npy"), mmap_mode="r")
    labels_mm = np.load(os.path.join(split_dir, "all__labels.npy"), mmap_mode="r")
    pids_mm   = np.load(os.path.join(split_dir, "all__puzzle_identifiers.npy"), mmap_mode="r")
    grp_idx   = np.load(os.path.join(split_dir, "all__group_indices.npy"), mmap_mode="r")
    puz_idx   = np.load(os.path.join(split_dir, "all__puzzle_indices.npy"), mmap_mode="r")

    inp, lbl, pids, names = [], [], [], []
    for g in range(len(grp_idx) - 1):
        first_puzzle_idx = grp_idx[g]
        first_ex_idx = puz_idx[first_puzzle_idx]
        inp.append(inputs_mm[first_ex_idx])
        l = labels_mm[first_ex_idx].astype(np.int32)
        l[l == 0] = -100
        lbl.append(l)
        pid = int(pids_mm[first_puzzle_idx])
        pids.append(pid)
        names.append(identifiers[pid] if pid < len(identifiers) else f"id_{pid}")
    return inp, lbl, pids, names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path, device=device)
    model = analyzer.model
    hidden_size = model.inner.config.hidden_size
    puzzle_emb_len = model.inner.puzzle_emb_len

    with open(os.path.join(args.data_path, "identifiers.json")) as f:
        identifiers = json.load(f)

    inp, lbl, base_pids, names = load_base_examples(args.data_path, identifiers)
    num_groups = len(names)
    print(f"Found {num_groups} groups. hidden_size={hidden_size}, puzzle_emb_len={puzzle_emb_len}")
    print(f"Top-K active dims: {args.top_k}")

    # Known solved puzzles from prior experiments
    SOLVED = {"f2829549", "49d1d64f", "aabf363d", "8be77c9e", "4258a5f9", "3618c87e",
              "62c24649"}  # 62c24649 is solved at base step 1

    # ── Step 1: Collect z_H traces and step accuracies ─────────────────────────
    all_traces = {}      # name → (T, seq_len, D)
    all_step_results = {}  # name → list of step dicts
    all_activity = {}    # name → (D,) activity vector (std over steps and grid positions)

    for i, (name, x, l, pid) in enumerate(zip(names, inp, lbl, base_pids)):
        print(f"[{i+1}/{num_groups}] {name}")
        inputs_t = torch.tensor(x[None], dtype=torch.int32)
        labels_t = torch.tensor(l[None], dtype=torch.int32)
        pids_t   = torch.tensor([pid], dtype=torch.int32)

        zh_trace, step_results = run_and_collect_zh(
            model, inputs_t, labels_t, pids_t, device, max_steps=args.max_steps)

        all_traces[name] = zh_trace
        all_step_results[name] = step_results

        # Activity = std across steps, averaged over all positions (916)
        # zh_trace: (T, 916, D) → std over T for each position and dim → (916, D)
        # then mean over positions → (D,)
        zh_float = zh_trace.astype(np.float32)
        # Clip infs/nans before computing std
        zh_float = np.nan_to_num(zh_float, nan=0.0, posinf=0.0, neginf=0.0)
        dim_std = zh_float.std(axis=0)  # (916, D) — std over T steps
        activity = dim_std.mean(axis=0)  # (D,) — mean over positions
        all_activity[name] = activity

        top_dims = np.argsort(activity)[::-1][:args.top_k]
        peak_exact = max(r["exact"] for r in step_results)
        solved_str = "SOLVED" if peak_exact > 0.5 else "UNSOLVED"
        print(f"  peak={peak_exact:.3f} ({solved_str})  "
              f"top3 active dims: {top_dims[:3]}  "
              f"activity[top1]={activity[top_dims[0]]:.3f}")

    # ── Step 2: Global active dims (top-K by mean activity across all puzzles) ──
    all_activity_matrix = np.stack(list(all_activity.values()), axis=0)  # (40, D)
    global_mean_activity = all_activity_matrix.mean(axis=0)  # (D,)
    global_top_k = np.argsort(global_mean_activity)[::-1][:args.top_k].copy()
    print(f"\nGlobal top-{args.top_k} dims: {global_top_k[:10]}...")

    # ── Step 3: Per-puzzle top-K overlap with global top-K ──────────────────────
    global_top_set = set(global_top_k.tolist())
    per_puzzle_overlap = {}  # name → fraction of puzzle's top-K that are in global top-K
    per_puzzle_top_k = {}    # name → (K,) array

    for name in names:
        activity = all_activity[name]
        puzzle_top_k = np.argsort(activity)[::-1][:args.top_k]
        per_puzzle_top_k[name] = puzzle_top_k
        overlap = len(set(puzzle_top_k.tolist()) & global_top_set) / args.top_k
        per_puzzle_overlap[name] = overlap

    # Compute overlap matrix between all pairs of puzzles
    overlap_matrix = np.zeros((num_groups, num_groups))
    for i, n1 in enumerate(names):
        for j, n2 in enumerate(names):
            s1 = set(per_puzzle_top_k[n1].tolist())
            s2 = set(per_puzzle_top_k[n2].tolist())
            overlap_matrix[i, j] = len(s1 & s2) / args.top_k

    mean_pairwise_overlap = (overlap_matrix.sum() - num_groups) / (num_groups * (num_groups - 1))

    # ── Step 4: Causal ablation — two variants ────────────────────────────────
    # Variant A (carry only): zeros dims in carry before steps 2-16. Step 1 NOT
    #   ablated because model.forward() resets carry to H_init when halted=True.
    # Variant B (H_init + carry): also patches H_init/L_init so step 1 uses zeroed dims.
    #   This is the proper full ablation across all 16 steps.
    print(f"\nRunning causal ablation (zeroing global top-{args.top_k} dims)...")
    print(f"  Variant A: carry-only (steps 2-16 ablated, step 1 NOT ablated)")
    print(f"  Variant B: H_init+carry (all 16 steps properly ablated)")
    zero_dims = torch.tensor(global_top_k, dtype=torch.long)

    ablation_results = {}
    for i, (name, x, l, pid) in enumerate(zip(names, inp, lbl, base_pids)):
        inputs_t = torch.tensor(x[None], dtype=torch.int32)
        labels_t = torch.tensor(l[None], dtype=torch.int32)
        pids_t   = torch.tensor([pid], dtype=torch.int32)

        abl_carry = run_with_zeroed_carry(
            model, inputs_t, labels_t, pids_t, device, zero_dims, max_steps=args.max_steps)
        abl_hinit = run_with_zeroed_hinit(
            model, inputs_t, labels_t, pids_t, device, zero_dims, max_steps=args.max_steps)

        baseline_peak   = max(r["exact"] for r in all_step_results[name])
        carry_peak      = max(r["exact"] for r in abl_carry)
        hinit_peak      = max(r["exact"] for r in abl_hinit)
        drop_carry      = baseline_peak - carry_peak
        drop_hinit      = baseline_peak - hinit_peak
        ablation_results[name] = {
            "baseline_peak":    baseline_peak,
            "carry_ablated_peak": carry_peak,
            "hinit_ablated_peak": hinit_peak,
            "drop_carry":       drop_carry,
            "drop_hinit":       drop_hinit,
        }
        print(f"  {name}: base={baseline_peak:.3f}  "
              f"carry_abl={carry_peak:.3f}(Δ{drop_carry:+.3f})  "
              f"hinit_abl={hinit_peak:.3f}(Δ{drop_hinit:+.3f})")

    # ── Step 5: Summarize ──────────────────────────────────────────────────────
    summary_path = os.path.join(args.out_dir, "active_dims_summary.txt")
    with open(summary_path, "w") as f:
        f.write("EXP 9: Active Manifold on ARC\n")
        f.write("="*70 + "\n\n")
        f.write(f"hidden_size={hidden_size}  top_k={args.top_k}  "
                f"max_steps={args.max_steps}  puzzles={num_groups}\n\n")

        f.write(f"Global top-{args.top_k} dims (by mean activity across all 40 puzzles):\n")
        f.write(f"  {global_top_k.tolist()}\n\n")
        f.write(f"Global top-{args.top_k} account for {global_mean_activity[global_top_k].sum() / global_mean_activity.sum() * 100:.1f}% "
                f"of total activity\n\n")

        f.write(f"Mean pairwise top-{args.top_k} overlap across all puzzle pairs: "
                f"{mean_pairwise_overlap:.3f}\n")
        f.write(f"(1.0 = identical top-K for all puzzles; 0.0 = no overlap)\n\n")

        f.write(f"{'Puzzle':<20}  {'Solved':>6}  {'Overlap':>8}  {'Top3 dims':>20}  "
                f"{'Activity[0]':>12}  {'AblB(hinit)':>11}  {'ΔB':>6}  {'AblA(carry)':>11}  {'ΔA':>6}\n")
        f.write("─"*100 + "\n")

        solved_overlaps = []
        unsolved_overlaps = []
        for name in names:
            solved_flag = name in SOLVED
            overlap = per_puzzle_overlap[name]
            top3 = per_puzzle_top_k[name][:3].tolist()
            activity_top = all_activity[name][per_puzzle_top_k[name][0]]
            abl = ablation_results[name]

            f.write(f"{name:<20}  {'YES' if solved_flag else 'no':>6}  {overlap:>8.3f}  "
                    f"{str(top3):>20}  {activity_top:>12.4f}  "
                    f"{abl['hinit_ablated_peak']:>11.3f}  {abl['drop_hinit']:>+6.3f}  "
                    f"{abl['carry_ablated_peak']:>11.3f}  {abl['drop_carry']:>+6.3f}\n")

            if solved_flag:
                solved_overlaps.append(overlap)
            else:
                unsolved_overlaps.append(overlap)

        f.write("\n" + "="*70 + "\n")
        f.write(f"Mean overlap with global top-{args.top_k}:\n")
        f.write(f"  Solved puzzles ({len(solved_overlaps)}):   {np.mean(solved_overlaps):.3f}\n")
        f.write(f"  Unsolved puzzles ({len(unsolved_overlaps)}): {np.mean(unsolved_overlaps):.3f}\n\n")

        # Total activity in top-K vs rest, per puzzle
        total_act_in_topk = [(n, all_activity[n][per_puzzle_top_k[n]].sum() /
                               all_activity[n].sum()) for n in names]
        sorted_act = sorted(total_act_in_topk, key=lambda x: x[1])
        f.write(f"Fraction of total activity in top-{args.top_k} dims:\n")
        f.write(f"  Min: {sorted_act[0][0]} = {sorted_act[0][1]:.3f}\n")
        f.write(f"  Max: {sorted_act[-1][0]} = {sorted_act[-1][1]:.3f}\n")
        f.write(f"  Mean: {np.mean([x[1] for x in total_act_in_topk]):.3f}\n")

    # Ablation summary
    ablation_path = os.path.join(args.out_dir, "causal_ablation.txt")
    with open(ablation_path, "w") as f:
        f.write(f"EXP 9: Causal Ablation — Zero global top-{args.top_k} dims\n")
        f.write("="*75 + "\n\n")
        f.write("Variant A (carry-only): zeros dims in carry BEFORE steps 2-16.\n")
        f.write("  Step 1 NOT ablated — model.forward() resets carry to H_init on first call.\n")
        f.write("Variant B (H_init+carry): also patches H_init/L_init before run.\n")
        f.write("  Step 1 uses zeroed H_init. Proper full ablation across all 16 steps.\n\n")
        f.write(f"{'Puzzle':<20}  {'Baseline':>9}  {'AblB(hinit)':>11}  {'DropB':>7}  "
                f"{'AblA(carry)':>11}  {'DropA':>7}\n")
        f.write("─"*70 + "\n")
        for name in sorted(ablation_results.keys(),
                           key=lambda n: -ablation_results[n]["baseline_peak"]):
            r = ablation_results[name]
            f.write(f"{name:<20}  {r['baseline_peak']:>9.4f}  "
                    f"{r['hinit_ablated_peak']:>11.4f}  {r['drop_hinit']:>+7.4f}  "
                    f"{r['carry_ablated_peak']:>11.4f}  {r['drop_carry']:>+7.4f}\n")
        f.write("\n")
        drops_hinit = [r["drop_hinit"] for r in ablation_results.values()]
        drops_carry = [r["drop_carry"] for r in ablation_results.values()]
        f.write(f"Variant B (H_init) — mean drop: {np.mean(drops_hinit):+.4f}\n")
        f.write(f"  Puzzles completely killed (drop≥0.5): {sum(1 for d in drops_hinit if d >= 0.5)}/{num_groups}\n")
        f.write(f"  Puzzles unaffected (drop<0.05):       {sum(1 for d in drops_hinit if d < 0.05)}/{num_groups}\n\n")
        f.write(f"Variant A (carry) — mean drop: {np.mean(drops_carry):+.4f}\n")
        f.write(f"  Puzzles completely killed (drop≥0.5): {sum(1 for d in drops_carry if d >= 0.5)}/{num_groups}\n")
        f.write(f"  Puzzles unaffected (drop<0.05):       {sum(1 for d in drops_carry if d < 0.05)}/{num_groups}\n")

    # Save JSON
    json_out = {
        "global_top_k": global_top_k.tolist(),
        "global_top_k_activity_fraction": float(global_mean_activity[global_top_k].sum() / global_mean_activity.sum()),
        "mean_pairwise_overlap": float(mean_pairwise_overlap),
        "per_puzzle": {}
    }
    for name in names:
        json_out["per_puzzle"][name] = {
            "top_k_dims": per_puzzle_top_k[name].tolist(),
            "overlap_with_global": float(per_puzzle_overlap[name]),
            "activity": all_activity[name].tolist(),
            "step_results": all_step_results[name],
            "ablation": {
                "baseline_peak":      ablation_results[name]["baseline_peak"],
                "hinit_ablated_peak": ablation_results[name]["hinit_ablated_peak"],
                "carry_ablated_peak": ablation_results[name]["carry_ablated_peak"],
                "drop_hinit":         ablation_results[name]["drop_hinit"],
                "drop_carry":         ablation_results[name]["drop_carry"],
            }
        }
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(json_out, f, indent=2)

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    with open(summary_path) as f:
        print(f.read())
    print("\nABLATION")
    with open(ablation_path) as f:
        print(f.read())


if __name__ == "__main__":
    main()
