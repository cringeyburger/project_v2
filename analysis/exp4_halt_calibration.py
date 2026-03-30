"""
EXP 4: q_halt Calibration — Precision/Recall Across All Examples
=================================================================
Q: Is q_halt actually a reliable correctness detector?
   EXP 3 showed it fires on wrong attractors. EXP 4 quantifies this properly.

Method:
  - Run all aug examples (10 per puzzle × 40 puzzles = 400 examples)
  - Per example, per step: record (is_correct, q_halt_logit, would_halt)
  - Compute globally: P(correct | halt), P(correct | no halt), AUROC of q_halt logit
  - Per puzzle: halt_rate vs exact_rate per step — are they correlated?
  - Per puzzle: does q_halt logit oscillate with accuracy? (key test for limit cycle)

Outputs:
  - per_puzzle/<name>.txt  : step table aggregated over all aug examples
  - calibration_summary.txt: global precision/recall + per-puzzle stats
  - results.json

Usage:
  conda run --no-capture-output -n torch python -u analysis/exp4_halt_calibration.py \
    --checkpoint checkpoints/Arc40-1000aug-ACT-torch/arc40_intensive_20260318_192812/step_53806 \
    --data-path data/arc40-1000aug \
    --out-dir analysis/results/exp4_halt_calibration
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


def compute_per_example_accuracy(preds, labels):
    """Returns (per_example_exact: BoolTensor, per_example_token_acc: FloatTensor)."""
    mask = labels != IGNORE_LABEL_ID
    token_correct = ((preds == labels) & mask).float()
    per_example_token = (token_correct.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1))
    per_example_exact = (token_correct.sum(dim=-1) == mask.sum(dim=-1).float())
    return per_example_exact.cpu(), per_example_token.cpu()


def run_with_halt_tracking(model, batch, device, max_steps=16):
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

        results = []
        for _ in range(max_steps):
            carry, outputs = model(carry, b_full)
            preds = outputs["logits"].argmax(dim=-1).cpu()
            q_halt = outputs["q_halt_logits"].cpu()
            per_ex_exact, per_ex_token = compute_per_example_accuracy(preds, labels)
            results.append({
                "step": carry.steps.max().item(),
                "per_example_exact": per_ex_exact,       # (B,) bool
                "per_example_token": per_ex_token,       # (B,) float
                "q_halt_logits": q_halt,                  # (B,) float
                "would_halt": (q_halt > 0).cpu(),        # (B,) bool
            })
        return results, labels.cpu()


def load_aug_examples(data_path, identifiers, n_per_puzzle=10, seed=42):
    rng = np.random.default_rng(seed)
    split_dir = os.path.join(data_path, "test")
    inputs_mm = np.load(os.path.join(split_dir, "all__inputs.npy"), mmap_mode="r")
    labels_mm = np.load(os.path.join(split_dir, "all__labels.npy"), mmap_mode="r")
    pids_mm   = np.load(os.path.join(split_dir, "all__puzzle_identifiers.npy"), mmap_mode="r")
    grp_idx   = np.load(os.path.join(split_dir, "all__group_indices.npy"), mmap_mode="r")
    puz_idx   = np.load(os.path.join(split_dir, "all__puzzle_indices.npy"), mmap_mode="r")

    all_inputs, all_labels, all_pids, all_names, all_groups = [], [], [], [], []
    for g in range(len(grp_idx) - 1):
        p_start, p_end = grp_idx[g], grp_idx[g + 1]
        n_puzzles = p_end - p_start
        chosen = rng.choice(n_puzzles, size=min(n_per_puzzle, n_puzzles), replace=False)
        for c in chosen:
            puzzle_idx = p_start + c
            ex_idx = puz_idx[puzzle_idx]
            all_inputs.append(inputs_mm[ex_idx])
            lbl = labels_mm[ex_idx].astype(np.int32)
            lbl[lbl == 0] = -100
            all_labels.append(lbl)
            pid = int(pids_mm[puzzle_idx])
            all_pids.append(pid)
            name = identifiers[pid] if pid < len(identifiers) else f"id_{pid}"
            all_names.append(name)
            all_groups.append(g)

    return all_inputs, all_labels, all_pids, all_names, all_groups


def compute_auroc(labels_bin, scores):
    """Simple AUROC via trapezoidal rule. labels_bin: 0/1 array, scores: float array."""
    if len(np.unique(labels_bin)) < 2:
        return float("nan")
    thresholds = np.sort(np.unique(scores))[::-1]
    tprs, fprs = [0.0], [0.0]
    pos = labels_bin.sum()
    neg = len(labels_bin) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    for t in thresholds:
        pred = scores >= t
        tpr = (pred & labels_bin).sum() / pos
        fpr = (pred & ~labels_bin).sum() / neg
        tprs.append(tpr)
        fprs.append(fpr)
    tprs.append(1.0); fprs.append(1.0)
    return float(np.trapz(tprs, fprs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--aug-per-puzzle", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path, device=device)
    model = analyzer.model

    with open(os.path.join(args.data_path, "identifiers.json")) as f:
        identifiers = json.load(f)

    inp, lbl, pids, names, groups = load_aug_examples(
        args.data_path, identifiers, n_per_puzzle=args.aug_per_puzzle)

    print(f"Total examples: {len(inp)} ({args.aug_per_puzzle} per puzzle × 40 puzzles)")

    batch = {
        "inputs": torch.tensor(np.stack(inp), dtype=torch.int32),
        "labels": torch.tensor(np.stack(lbl), dtype=torch.int32),
        "puzzle_identifiers": torch.tensor(pids, dtype=torch.int32),
    }

    results, labels = run_with_halt_tracking(model, batch, device, args.max_steps)
    n_examples = len(inp)

    # ── Build per-example, per-step data ─────────────────────────────────────
    # Shape: (n_examples, max_steps) for each quantity
    exact_mat   = np.zeros((n_examples, args.max_steps), dtype=bool)
    q_halt_mat  = np.zeros((n_examples, args.max_steps), dtype=float)
    halt_mat    = np.zeros((n_examples, args.max_steps), dtype=bool)
    token_mat   = np.zeros((n_examples, args.max_steps), dtype=float)

    for s, r in enumerate(results):
        exact_mat[:, s]  = r["per_example_exact"].numpy()
        q_halt_mat[:, s] = r["q_halt_logits"].numpy()
        halt_mat[:, s]   = r["would_halt"].numpy()
        token_mat[:, s]  = r["per_example_token"].numpy()

    # ── Group by puzzle ──────────────────────────────────────────────────────
    puzzle_indices = {}  # base_name -> list of example indices
    for i, name in enumerate(names):
        base = name.split("|||")[0]
        puzzle_indices.setdefault(base, []).append(i)

    # ── Global calibration statistics ────────────────────────────────────────
    # Flatten all (example, step) pairs
    all_exact   = exact_mat.flatten()
    all_q_halt  = q_halt_mat.flatten()
    all_halt    = halt_mat.flatten()

    n_total        = len(all_exact)
    n_halt         = all_halt.sum()
    n_no_halt      = n_total - n_halt
    n_correct      = all_exact.sum()

    # P(correct | halt fires)
    halt_and_correct    = (all_halt & all_exact).sum()
    no_halt_and_correct = (~all_halt & all_exact).sum()

    prec_halt    = halt_and_correct / n_halt if n_halt > 0 else float("nan")
    prec_no_halt = no_halt_and_correct / n_no_halt if n_no_halt > 0 else float("nan")

    # Recall: P(halt | correct)
    recall_halt = halt_and_correct / n_correct if n_correct > 0 else float("nan")

    # AUROC of q_halt logit as correctness predictor
    auroc = compute_auroc(all_exact.astype(bool), all_q_halt)

    print(f"\n{'='*70}")
    print("GLOBAL q_halt CALIBRATION (all puzzles × all steps × all examples)")
    print(f"{'='*70}")
    print(f"  Total (example, step) pairs:   {n_total}")
    print(f"  Correct pairs:                 {n_correct} ({100*n_correct/n_total:.1f}%)")
    print(f"  Halt fires (q_halt > 0):       {n_halt} ({100*n_halt/n_total:.1f}%)")
    print(f"")
    print(f"  P(correct | halt fires):       {prec_halt:.4f}  ← precision of halt as correctness signal")
    print(f"  P(correct | halt NOT fires):   {prec_no_halt:.4f}  ← precision when halt suppressed")
    print(f"  P(halt | correct):             {recall_halt:.4f}  ← recall of halt on correct states")
    print(f"  AUROC(q_halt → correct):       {auroc:.4f}  ← 0.5=random, 1.0=perfect")
    print(f"")
    print(f"  Baseline P(correct):           {n_correct/n_total:.4f}")

    # ── Per-puzzle stats ──────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("PER-PUZZLE q_halt CALIBRATION")
    print(f"  {'Puzzle':40}  {'AUROC':>6}  {'P(c|h)':>7}  {'P(c|¬h)':>8}  {'Halt%':>6}  {'Exact%':>7}  {'q_halt corr'}")
    print("  " + "-" * 90)

    puzzle_log_dir = os.path.join(args.out_dir, "per_puzzle")
    os.makedirs(puzzle_log_dir, exist_ok=True)

    puzzle_results = {}
    for base_name in sorted(puzzle_indices.keys()):
        idxs = puzzle_indices[base_name]
        idxs = np.array(idxs)

        puz_exact  = exact_mat[idxs]   # (n_ex, S)
        puz_q      = q_halt_mat[idxs]  # (n_ex, S)
        puz_halt   = halt_mat[idxs]    # (n_ex, S)
        puz_token  = token_mat[idxs]   # (n_ex, S)

        flat_exact = puz_exact.flatten()
        flat_q     = puz_q.flatten()
        flat_halt  = puz_halt.flatten()

        puz_auroc  = compute_auroc(flat_exact.astype(bool), flat_q)
        puz_n_halt = flat_halt.sum()
        puz_n_no   = len(flat_halt) - puz_n_halt
        puz_pc_h   = (flat_halt & flat_exact).sum() / puz_n_halt if puz_n_halt > 0 else float("nan")
        puz_pc_nh  = (~flat_halt & flat_exact).sum() / puz_n_no if puz_n_no > 0 else float("nan")
        puz_halt_r = flat_halt.mean()
        puz_exact_r= flat_exact.mean()

        # Correlation between q_halt logit and exact (step-level)
        # Aggregate per step: mean q_halt vs exact_rate
        step_q    = puz_q.mean(axis=0)    # (S,)
        step_acc  = puz_exact.mean(axis=0) # (S,)
        if step_acc.std() > 1e-6 and step_q.std() > 1e-6:
            corr = float(np.corrcoef(step_q, step_acc)[0, 1])
        else:
            corr = float("nan")

        auroc_str = f"{puz_auroc:.3f}" if not np.isnan(puz_auroc) else "  nan"
        pc_h_str  = f"{puz_pc_h:.3f}" if not np.isnan(puz_pc_h) else "    nan"
        pc_nh_str = f"{puz_pc_nh:.3f}" if not np.isnan(puz_pc_nh) else "     nan"
        corr_str  = f"{corr:+.3f}" if not np.isnan(corr) else "    nan"

        print(f"  {base_name:40}  {auroc_str:>6}  {pc_h_str:>7}  {pc_nh_str:>8}  "
              f"{puz_halt_r:>6.2f}  {puz_exact_r:>7.3f}  {corr_str}")

        # Save per-step table for this puzzle
        path = os.path.join(puzzle_log_dir, f"{base_name}.txt")
        with open(path, "w") as f:
            f.write(f"Puzzle: {base_name}  |  n_examples: {len(idxs)}\n")
            f.write(f"AUROC: {auroc_str}  P(correct|halt): {pc_h_str}  P(correct|no halt): {pc_nh_str}\n")
            f.write(f"q_halt↔accuracy correlation (per-step means): {corr_str}\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"{'Step':>5}  {'Exact%':>7}  {'Token%':>7}  {'Halt%':>7}  {'q_halt_mean':>12}  {'q_halt_std':>11}\n")
            f.write("-" * 60 + "\n")
            for s in range(args.max_steps):
                exact_s = puz_exact[:, s].mean()
                token_s = puz_token[:, s].mean()
                halt_s  = puz_halt[:, s].mean()
                q_mean  = puz_q[:, s].mean()
                q_std   = puz_q[:, s].std()
                f.write(f"  {s+1:>3}  {exact_s:>7.4f}  {token_s:>7.4f}  {halt_s:>7.4f}  "
                        f"{q_mean:>12.4f}  {q_std:>11.4f}\n")

        puzzle_results[base_name] = {
            "auroc": float(puz_auroc) if not np.isnan(puz_auroc) else None,
            "p_correct_given_halt": float(puz_pc_h) if not np.isnan(puz_pc_h) else None,
            "p_correct_given_no_halt": float(puz_pc_nh) if not np.isnan(puz_pc_nh) else None,
            "halt_rate": float(puz_halt_r),
            "exact_rate": float(puz_exact_r),
            "q_halt_acc_corr": float(corr) if not np.isnan(corr) else None,
            "per_step": [
                {
                    "step": s + 1,
                    "exact_rate": float(puz_exact[:, s].mean()),
                    "halt_rate": float(puz_halt[:, s].mean()),
                    "q_halt_mean": float(puz_q[:, s].mean()),
                    "q_halt_std": float(puz_q[:, s].std()),
                }
                for s in range(args.max_steps)
            ],
        }

    # ── Detailed per-step view for key puzzles ────────────────────────────────
    key_puzzles = ["0d3d703e", "62c24649", "4258a5f9", "007bbfb7", "f2829549", "aabf363d"]
    print(f"\n{'='*70}")
    print("DETAILED PER-STEP VIEW — KEY PUZZLES (mean over all aug examples)")
    for base_name in key_puzzles:
        if base_name not in puzzle_indices:
            continue
        idxs = np.array(puzzle_indices[base_name])
        puz_exact = exact_mat[idxs]
        puz_q     = q_halt_mat[idxs]
        puz_halt  = halt_mat[idxs]
        print(f"\n  {base_name}  (n={len(idxs)} examples):")
        print(f"  {'Step':>4}  {'Exact%':>7}  {'Halt%':>7}  {'q_mean':>8}  {'q_std':>7}  {'signal?'}")
        for s in range(args.max_steps):
            exact_s = puz_exact[:, s].mean()
            halt_s  = puz_halt[:, s].mean()
            q_mean  = puz_q[:, s].mean()
            q_std   = puz_q[:, s].std()
            # "signal" = halt rate correlates with exact rate across steps
            mark = "✓" if (exact_s > 0.5 and halt_s > 0.5) or (exact_s < 0.5 and halt_s < 0.5) else "✗"
            print(f"  {s+1:>4}  {exact_s:>7.4f}  {halt_s:>7.4f}  {q_mean:>8.4f}  {q_std:>7.4f}  {mark}")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    output = {
        "global": {
            "n_total": int(n_total),
            "n_correct": int(n_correct),
            "n_halt": int(n_halt),
            "p_correct_given_halt": float(prec_halt),
            "p_correct_given_no_halt": float(prec_no_halt),
            "recall_halt_on_correct": float(recall_halt),
            "auroc": float(auroc),
            "baseline_p_correct": float(n_correct / n_total),
        },
        "per_puzzle": puzzle_results,
    }
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
