"""
EXP 3: ACT Halt Calibration at Eval
====================================
Q: Does q_halt fire at the RIGHT steps — i.e., when accuracy is high?
   If so, enabling ACT at eval would rescue Type 3 / Type 4 failures.

Method:
  - Run 16 steps normally (model.eval(), no model change needed)
  - Capture q_halt_logits at every step
  - For each puzzle: report per-step (accuracy, q_halt_logit, would_halt)
  - Key metric: does "first halt step" == "peak accuracy step"?

Outputs:
  - per_puzzle/<name>.txt  : step table with accuracy + halt signal
  - halt_summary.txt       : aggregate view — where does halt fire vs peak
  - results.json           : raw numbers

Usage:
  conda run --no-capture-output -n torch python -u analysis/exp3_act_eval.py \
    --checkpoint checkpoints/Arc40-1000aug-ACT-torch/arc40_intensive_20260318_192812/step_53806 \
    --data-path data/arc40-1000aug \
    --out-dir analysis/results/exp3_act_eval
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
    token_acc = token_correct.sum() / mask.sum().clamp(min=1)
    per_example = (token_correct.sum(dim=-1) == mask.sum(dim=-1).float())
    return token_acc.item(), per_example.cpu()


def run_with_halt_tracking(model, batch, device, max_steps=16):
    """
    Runs max_steps forward passes. At each step, captures:
      - logits (for accuracy)
      - q_halt_logits (for halt signal analysis)
    Returns list of per-step dicts.
    """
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
        for step in range(max_steps):
            carry, outputs = model(carry, b_full)
            preds = outputs["logits"].argmax(dim=-1).cpu()
            q_halt = outputs["q_halt_logits"].cpu()  # (B,) logit — >0 means halt

            _, per_ex = compute_accuracy(preds, labels)
            results.append({
                "step": step + 1,
                "per_example_exact": per_ex,     # (B,) bool
                "q_halt_logits": q_halt,          # (B,) float
                "preds": preds,
            })

        return results, labels


def load_base_examples(data_path, identifiers):
    split_dir = os.path.join(data_path, "test")
    inputs_mm = np.load(os.path.join(split_dir, "all__inputs.npy"), mmap_mode="r")
    labels_mm = np.load(os.path.join(split_dir, "all__labels.npy"), mmap_mode="r")
    pids_mm   = np.load(os.path.join(split_dir, "all__puzzle_identifiers.npy"), mmap_mode="r")
    grp_idx   = np.load(os.path.join(split_dir, "all__group_indices.npy"), mmap_mode="r")
    puz_idx   = np.load(os.path.join(split_dir, "all__puzzle_indices.npy"), mmap_mode="r")

    base_inputs, base_labels, base_pids, base_names = [], [], [], []
    for g in range(len(grp_idx) - 1):
        first_puzzle_idx = grp_idx[g]
        first_example_idx = puz_idx[first_puzzle_idx]
        base_inputs.append(inputs_mm[first_example_idx])
        lbl = labels_mm[first_example_idx].astype(np.int32)
        lbl[lbl == 0] = -100
        base_labels.append(lbl)
        base_pids.append(int(pids_mm[first_puzzle_idx]))
        pid = int(pids_mm[first_puzzle_idx])
        base_names.append(identifiers[pid] if pid < len(identifiers) else f"id_{pid}")

    return base_inputs, base_labels, base_pids, base_names


def load_aug_examples(data_path, identifiers, n_per_puzzle=5, seed=42):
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


def save_puzzle_halt_log(puzzle_name, steps_data, out_dir):
    """
    steps_data: list of {step, exact, token_acc, q_halt_logit, would_halt}
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{puzzle_name}.txt")

    # Find first halt step and peak accuracy step
    first_halt = next((s["step"] for s in steps_data if s["would_halt"]), None)
    peak_step = max(steps_data, key=lambda s: s["exact_acc"])["step"]
    halt_acc = next((s["exact_acc"] for s in steps_data if s["step"] == first_halt), None) if first_halt else None
    final_acc = steps_data[-1]["exact_acc"]

    with open(path, "w") as f:
        f.write(f"Puzzle: {puzzle_name}\n")
        f.write(f"Peak acc step: {peak_step}  |  First halt step: {first_halt}  |  "
                f"Acc@halt: {(f'{halt_acc:.4f}' if halt_acc is not None else 'N/A')}  |  "
                f"Acc@step16: {final_acc:.4f}\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"{'Step':>5}  {'Exact':>6}  {'Token':>6}  {'q_halt':>8}  {'Halt?':>6}  {'Note'}\n")
        f.write("-" * 60 + "\n")
        for s in steps_data:
            note = ""
            if s["step"] == peak_step:
                note += " <PEAK"
            if s["step"] == first_halt:
                note += " <FIRST_HALT"
            halt_mark = "YES" if s["would_halt"] else "no"
            f.write(f"  {s['step']:>3}  {s['exact_acc']:>6.4f}  {s['token_acc']:>6.4f}  "
                    f"{s['q_halt_logit']:>8.3f}  {halt_mark:>6}  {note}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--mode", choices=["base", "aug", "both"], default="both")
    parser.add_argument("--aug-per-puzzle", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    analyzer = TRMAnalyzer(args.checkpoint, args.data_path, device=device)
    model = analyzer.model

    with open(os.path.join(args.data_path, "identifiers.json")) as f:
        identifiers = json.load(f)

    all_outputs = {}

    for mode in (["base", "aug"] if args.mode == "both" else [args.mode]):
        print(f"\n{'='*60}\nMODE: {mode.upper()}\n{'='*60}")

        if mode == "base":
            inp, lbl, pids, names = load_base_examples(args.data_path, identifiers)
            groups = list(range(len(inp)))
        else:
            inp, lbl, pids, names, groups = load_aug_examples(
                args.data_path, identifiers, n_per_puzzle=args.aug_per_puzzle)

        batch = {
            "inputs": torch.tensor(np.stack(inp), dtype=torch.int32),
            "labels": torch.tensor(np.stack(lbl), dtype=torch.int32),
            "puzzle_identifiers": torch.tensor(pids, dtype=torch.int32),
        }

        results, labels = run_with_halt_tracking(model, batch, device, args.max_steps)
        labels = labels.cpu()
        n_examples = len(inp)

        # ── Build per-example, per-step data ──────────────────────────────────
        # For each example i, build list of step dicts
        per_example_steps = []  # [i] -> list of step dicts
        for i in range(n_examples):
            steps_data = []
            mask_i = labels[i] != IGNORE_LABEL_ID
            for r in results:
                exact_i = bool(r["per_example_exact"][i].item())
                pred_i = r["preds"][i]
                label_i = labels[i]
                t_acc_i = float(
                    ((pred_i[mask_i] == label_i[mask_i]).float().mean()).item()
                ) if mask_i.sum() > 0 else 0.0
                q_halt_i = float(r["q_halt_logits"][i].item())
                steps_data.append({
                    "step": r["step"],
                    "exact": exact_i,
                    "exact_acc": float(exact_i),
                    "token_acc": t_acc_i,
                    "q_halt_logit": q_halt_i,
                    "would_halt": q_halt_i > 0,
                })
            per_example_steps.append(steps_data)

        # ── Group by puzzle ────────────────────────────────────────────────────
        puzzle_data = {}  # base_name -> list of (steps_data for one example)
        for i in range(n_examples):
            base_name = names[i].split("|||")[0]
            if base_name not in puzzle_data:
                puzzle_data[base_name] = []
            puzzle_data[base_name].append(per_example_steps[i])

        # ── Save per-puzzle logs ───────────────────────────────────────────────
        puzzle_log_dir = os.path.join(args.out_dir, f"per_puzzle_{mode}")
        print(f"\nSaving per-puzzle halt logs to {puzzle_log_dir}/")
        for base_name, examples in sorted(puzzle_data.items()):
            # For aug: aggregate across examples (majority exact per step)
            # Use first example for now (same as arc_step_curve.py)
            save_puzzle_halt_log(base_name, examples[0], puzzle_log_dir)

        # ── Summary table ──────────────────────────────────────────────────────
        print(f"\n{'HALT CALIBRATION SUMMARY':^80}")
        print(f"  {'Puzzle':40}  {'Peak':>5}  {'Halt@':>6}  {'Acc@halt':>9}  {'Acc@16':>7}  {'Calibrated?'}")
        print("  " + "-" * 80)

        summary_rows = []
        for base_name in sorted(puzzle_data.keys()):
            examples = puzzle_data[base_name]
            # Use first example
            steps_data = examples[0]
            peak_step = max(steps_data, key=lambda s: s["exact_acc"])["step"]
            first_halt = next((s["step"] for s in steps_data if s["would_halt"]), None)
            acc_at_halt = next((s["exact_acc"] for s in steps_data if s["step"] == first_halt), None) if first_halt else None
            acc_at_16 = steps_data[-1]["exact_acc"]

            # "Calibrated" = halt fires at or before peak, and acc@halt >= acc@16
            calibrated = (
                first_halt is not None
                and first_halt <= peak_step
                and acc_at_halt is not None
                and acc_at_halt >= acc_at_16
            )
            halt_str = str(first_halt) if first_halt else "never"
            acc_halt_str = f"{acc_at_halt:.4f}" if acc_at_halt is not None else "  N/A "
            cal_str = "YES ✓" if calibrated else ("never" if first_halt is None else "NO ✗")

            print(f"  {base_name:40}  {peak_step:>5}  {halt_str:>6}  {acc_halt_str:>9}  "
                  f"{acc_at_16:>7.4f}  {cal_str}")
            summary_rows.append({
                "puzzle": base_name,
                "peak_step": peak_step,
                "first_halt_step": first_halt,
                "acc_at_halt": acc_at_halt,
                "acc_at_16": acc_at_16,
                "calibrated": calibrated,
            })

        n_calibrated = sum(1 for r in summary_rows if r["calibrated"])
        n_never_halt = sum(1 for r in summary_rows if r["first_halt_step"] is None)
        print(f"\n  Calibrated (halt fires at/before peak, acc@halt >= acc@16): "
              f"{n_calibrated}/{len(summary_rows)}")
        print(f"  Never halts: {n_never_halt}/{len(summary_rows)}")

        # ── Detailed halt signal across all steps for key puzzles ──────────────
        print(f"\n{'HALT SIGNAL ACROSS STEPS (key puzzles)':^80}")
        key_puzzles = ["0d3d703e", "62c24649", "4258a5f9", "007bbfb7", "f2829549"]
        for base_name in key_puzzles:
            if base_name not in puzzle_data:
                continue
            steps_data = puzzle_data[base_name][0]
            print(f"\n  {base_name}:")
            print(f"  {'Step':>4}  {'Exact':>6}  {'q_halt':>8}  {'Halt?':>6}")
            for s in steps_data:
                mark = "←" if s["would_halt"] else ""
                print(f"  {s['step']:>4}  {s['exact_acc']:>6.4f}  {s['q_halt_logit']:>8.3f}  "
                      f"{'YES' if s['would_halt'] else 'no':>6}  {mark}")

        all_outputs[mode] = {
            "mode": mode,
            "n_examples": len(inp),
            "summary": summary_rows,
            "n_calibrated": n_calibrated,
            "n_never_halt": n_never_halt,
        }

    # Save JSON
    results_path = os.path.join(args.out_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(all_outputs, f, indent=2)
    print(f"\nResults saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
