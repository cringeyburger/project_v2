"""
EXP 6: Demo Input Accuracy — Weight Generalization vs Embedding Failure
========================================================================
Q: For failing puzzles, does the model correctly predict TRAINING demo inputs?

TRM sees each (input_grid, output_grid) pair independently — no demo context in
the sequence. The puzzle embedding encodes the rule. Demo pairs and test pairs
are separate dataset rows sharing the same puzzle identifier.

Method:
  For each of the 40 base ARC puzzles:
    1. Load all training examples (train split, same pid as test baseline)
    2. Load test example (test split, same pid)
    3. Run 16 ACT steps on both.
    4. Compare per-step accuracy: demo inputs vs test input.

Interpretation:
  demo_acc >> test_acc  → weight generalization failure: model knows rule for training
                          grids but can't apply it to the (unseen) test grid.
  demo_acc ≈ test_acc   → either both high (well-solved) or both low
  demo_acc also low     → rule representation failure: model never learned the rule
                          even for grids it was trained on.

NOTE: Because train and test share puzzle identifiers, both runs use the SAME
puzzle embedding (same pid). The only variable is the spatial grid content.

Outputs:
  per_puzzle/<name>.txt  : per-step demo vs test accuracy
  summary.txt            : aggregate table + key findings
  results.json           : raw numbers

Usage:
  conda run --no-capture-output -n torch python -u analysis/exp6_demo_accuracy.py \\
    --checkpoint checkpoints/Arc40-1000aug-ACT-torch/arc40_intensive_20260318_192812/step_53806 \\
    --data-path data/arc40-1000aug \\
    --out-dir analysis/results/exp6_demo_accuracy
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
    """preds, labels: (B, seq_len) cpu tensors. Returns (token_acc (B,), exact (B,))."""
    mask = labels != IGNORE_LABEL_ID
    token_correct = ((preds == labels) & mask).float()
    token_acc = token_correct.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
    exact = (token_correct.sum(dim=-1) == mask.sum(dim=-1).float())
    return token_acc, exact


def run_steps(model, inputs_t, labels_t, pids_t, device, max_steps=16):
    """
    Run max_steps ACT steps on a batch.
    Returns list of {step, token_acc (B,), exact (B,)} dicts.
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

        results = []
        for _ in range(max_steps):
            carry, outputs = model(carry, batch)
            preds = outputs["logits"].argmax(dim=-1).cpu()
            token_acc, exact = compute_accuracy(preds, labels_t.cpu())
            results.append({
                "step": int(carry.steps.max().item()),
                "token_acc": token_acc,   # (B,)
                "exact": exact,           # (B,) bool
            })
        return results


def load_base_examples_from_split(split_dir, identifiers):
    """Load first puzzle in each group from the given split."""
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


def load_all_train_examples_for_group(train_dir, identifiers, group_idx):
    """
    Load ALL training examples for the base puzzle of one group.
    Returns (inputs_list, labels_list, pids_list).
    """
    inputs_mm = np.load(os.path.join(train_dir, "all__inputs.npy"), mmap_mode="r")
    labels_mm = np.load(os.path.join(train_dir, "all__labels.npy"), mmap_mode="r")
    pids_mm   = np.load(os.path.join(train_dir, "all__puzzle_identifiers.npy"), mmap_mode="r")
    grp_idx   = np.load(os.path.join(train_dir, "all__group_indices.npy"), mmap_mode="r")
    puz_idx   = np.load(os.path.join(train_dir, "all__puzzle_indices.npy"), mmap_mode="r")

    first_puzzle_idx = grp_idx[group_idx]
    ex_start = puz_idx[first_puzzle_idx]
    ex_end = puz_idx[first_puzzle_idx + 1]

    inp, lbl, pids = [], [], []
    for ei in range(ex_start, ex_end):
        inp.append(inputs_mm[ei])
        l = labels_mm[ei].astype(np.int32)
        l[l == 0] = -100
        lbl.append(l)
        pid = int(pids_mm[first_puzzle_idx])
        pids.append(pid)
    return inp, lbl, pids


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

    with open(os.path.join(args.data_path, "identifiers.json")) as f:
        identifiers = json.load(f)

    train_dir = os.path.join(args.data_path, "train")
    test_dir  = os.path.join(args.data_path, "test")

    # Load base test examples (one per group)
    test_inp, test_lbl, test_pids, test_names = load_base_examples_from_split(test_dir, identifiers)

    num_groups = len(test_names)
    print(f"Found {num_groups} groups.")

    results_all = {}

    for g in range(num_groups):
        name = test_names[g]
        print(f"\n[{g+1}/{num_groups}] {name}")

        # ── 1. Demo examples (train split, same base puzzle) ──────────────────
        demo_inp, demo_lbl, demo_pids = load_all_train_examples_for_group(train_dir, identifiers, g)
        n_demo = len(demo_inp)
        print(f"  Demo examples: {n_demo}")

        demo_inputs_t = torch.tensor(np.stack(demo_inp), dtype=torch.int32)
        demo_labels_t = torch.tensor(np.stack(demo_lbl), dtype=torch.int32)
        demo_pids_t   = torch.tensor(demo_pids, dtype=torch.int32)

        demo_step_results = run_steps(model, demo_inputs_t, demo_labels_t, demo_pids_t,
                                      device, max_steps=args.max_steps)

        # ── 2. Test example (test split, same pid) ─────────────────────────────
        test_inputs_t = torch.tensor(np.stack([test_inp[g]]), dtype=torch.int32)
        test_labels_t = torch.tensor(np.stack([test_lbl[g]]), dtype=torch.int32)
        test_pids_t   = torch.tensor([test_pids[g]], dtype=torch.int32)

        test_step_results = run_steps(model, test_inputs_t, test_labels_t, test_pids_t,
                                      device, max_steps=args.max_steps)

        # ── 3. Aggregate ───────────────────────────────────────────────────────
        # Per step: mean demo accuracy vs test accuracy
        demo_token_by_step = []
        demo_exact_by_step = []
        test_token_by_step = []
        test_exact_by_step = []
        for s in range(args.max_steps):
            demo_token_by_step.append(demo_step_results[s]["token_acc"].mean().item())
            demo_exact_by_step.append(demo_step_results[s]["exact"].float().mean().item())
            test_token_by_step.append(test_step_results[s]["token_acc"].mean().item())
            test_exact_by_step.append(test_step_results[s]["exact"].float().mean().item())

        peak_demo_token = max(demo_token_by_step)
        peak_test_token = max(test_token_by_step)
        peak_demo_exact = max(demo_exact_by_step)
        peak_test_exact = max(test_exact_by_step)

        # Verdict
        gap = peak_demo_exact - peak_test_exact
        if gap > 0.30:
            verdict = "WEIGHT_GENERALIZATION_FAILURE"
        elif peak_demo_exact < 0.30 and peak_test_exact < 0.30:
            verdict = "RULE_REPRESENTATION_FAILURE"
        elif peak_demo_exact > 0.70 and peak_test_exact > 0.70:
            verdict = "BOTH_SOLVED"
        else:
            verdict = "MIXED"

        results_all[name] = {
            "n_demo": n_demo,
            "demo_pid": demo_pids[0],
            "test_pid": test_pids[g],
            "same_pid": demo_pids[0] == test_pids[g],
            "demo_token_by_step": demo_token_by_step,
            "demo_exact_by_step": demo_exact_by_step,
            "test_token_by_step": test_token_by_step,
            "test_exact_by_step": test_exact_by_step,
            "peak_demo_token": peak_demo_token,
            "peak_demo_exact": peak_demo_exact,
            "peak_test_token": peak_test_token,
            "peak_test_exact": peak_test_exact,
            "gap": gap,
            "verdict": verdict,
        }

        print(f"  peak demo token={peak_demo_token:.4f} exact={peak_demo_exact:.4f}")
        print(f"  peak test token={peak_test_token:.4f} exact={peak_test_exact:.4f}")
        print(f"  gap={gap:+.4f}  verdict={verdict}")

        # ── 4. Per-puzzle log ──────────────────────────────────────────────────
        out_path = os.path.join(per_puzzle_dir, f"{name}.txt")
        with open(out_path, "w") as f:
            f.write(f"EXP 6: Demo vs Test Accuracy — {name}\n")
            f.write(f"{'='*60}\n")
            f.write(f"Demo examples (train split): {n_demo}\n")
            f.write(f"Demo pid={demo_pids[0]}, Test pid={test_pids[g]}, "
                    f"same_pid={demo_pids[0] == test_pids[g]}\n")
            f.write(f"Verdict: {verdict}  (gap={gap:+.4f})\n\n")
            f.write(f"{'Step':>4}  {'Demo tok':>9}  {'Demo ex':>8}  {'Test tok':>9}  {'Test ex':>8}  {'Δtok':>6}  {'Δex':>6}\n")
            f.write(f"{'-'*62}\n")
            for s in range(args.max_steps):
                dt = demo_token_by_step[s]
                de = demo_exact_by_step[s]
                tt = test_token_by_step[s]
                te = test_exact_by_step[s]
                f.write(f"{s+1:>4}  {dt:>9.4f}  {de:>8.4f}  {tt:>9.4f}  {te:>8.4f}"
                        f"  {dt-tt:>+6.4f}  {de-te:>+6.4f}\n")
            f.write(f"\n")
            f.write(f"Peak demo: token={peak_demo_token:.4f} exact={peak_demo_exact:.4f}\n")
            f.write(f"Peak test: token={peak_test_token:.4f} exact={peak_test_exact:.4f}\n")

    # ── Summary ────────────────────────────────────────────────────────────────
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("EXP 6: Demo vs Test Accuracy — Summary\n")
        f.write("="*70 + "\n\n")
        f.write(f"{'Puzzle':<20}  {'Demo ex':>7}  {'Test ex':>7}  {'Δex':>7}  {'Verdict'}\n")
        f.write("-"*70 + "\n")

        verdicts = {}
        for name, r in sorted(results_all.items(), key=lambda x: -x[1]["gap"]):
            f.write(f"{name:<20}  {r['peak_demo_exact']:>7.4f}  "
                    f"{r['peak_test_exact']:>7.4f}  {r['gap']:>+7.4f}  {r['verdict']}\n")
            v = r["verdict"]
            verdicts[v] = verdicts.get(v, 0) + 1

        f.write("\n" + "="*70 + "\n")
        f.write("VERDICT COUNTS:\n")
        for v, c in sorted(verdicts.items()):
            f.write(f"  {v}: {c}/{num_groups}\n")

        f.write("\n")
        weight_gen_fail = [n for n, r in results_all.items() if r["verdict"] == "WEIGHT_GENERALIZATION_FAILURE"]
        rule_rep_fail   = [n for n, r in results_all.items() if r["verdict"] == "RULE_REPRESENTATION_FAILURE"]
        both_solved     = [n for n, r in results_all.items() if r["verdict"] == "BOTH_SOLVED"]

        f.write(f"WEIGHT_GENERALIZATION_FAILURE ({len(weight_gen_fail)}):\n")
        for n in weight_gen_fail:
            r = results_all[n]
            f.write(f"  {n}: demo={r['peak_demo_exact']:.4f} test={r['peak_test_exact']:.4f}\n")
        f.write(f"\nRULE_REPRESENTATION_FAILURE ({len(rule_rep_fail)}):\n")
        for n in rule_rep_fail:
            r = results_all[n]
            f.write(f"  {n}: demo={r['peak_demo_exact']:.4f} test={r['peak_test_exact']:.4f}\n")
        f.write(f"\nBOTH_SOLVED ({len(both_solved)}):\n")
        for n in both_solved:
            r = results_all[n]
            f.write(f"  {n}: demo={r['peak_demo_exact']:.4f} test={r['peak_test_exact']:.4f}\n")

        f.write("\nNOTE: Same pid for demo and test = same puzzle embedding. Accuracy\n")
        f.write("      differences are PURELY due to input grid content (spatial generalization).\n")

    # Save raw JSON
    json_out = {k: {kk: (vv if not isinstance(vv, list) else vv)
                    for kk, vv in v.items()} for k, v in results_all.items()}
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(json_out, f, indent=2)

    # Print summary to stdout
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    with open(summary_path) as f:
        print(f.read())


if __name__ == "__main__":
    main()
