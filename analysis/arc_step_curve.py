"""
ACT Step Curve Analysis
=======================
Runs inference on ARC test inputs, capturing predictions at each ACT step.
Saves:
  - step_curve.png         : exact + token accuracy vs ACT step
  - per_puzzle/            : one .txt log per puzzle with per-step accuracy + grid
  - results.json           : all raw numbers

Usage:
  conda run --no-capture-output -n torch python -u analysis/arc_step_curve.py \
    --checkpoint checkpoints/Arc40-1000aug-ACT-torch/arc40_intensive_20260318_192812/step_53806 \
    --data-path data/arc40-1000aug \
    --out-dir analysis/results/arc_step_curve
"""

import os
import sys
import json
import argparse
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.common import TRMAnalyzer

IGNORE_LABEL_ID = -100
COLORS = " 0123456789"  # index 0=pad, 1=eos, 2-11 = ARC colors 0-9


# ── Helpers ──────────────────────────────────────────────────────────────────

def compute_accuracy(preds, labels):
    """preds, labels: (B, seq_len) tensors. Returns (token_acc, exact_acc)."""
    mask = labels != IGNORE_LABEL_ID
    token_correct = ((preds == labels) & mask).float()
    token_acc = token_correct.sum() / mask.sum().clamp(min=1)
    per_example = (token_correct.sum(dim=-1) == mask.sum(dim=-1).float())
    exact_acc = per_example.float().mean()
    return token_acc.item(), exact_acc.item(), per_example.cpu()


def decode_grid(tokens_1d):
    """
    Converts a flat 900-token ARC sequence to a 2D grid string.
    Finds the non-pad/non-EOS bounding box and renders it.
    Tokens: 0=pad, 1=EOS, 2-11=colors 0-9.
    """
    grid = tokens_1d.reshape(30, 30).numpy().astype(int)
    # Find bounding box of non-pad content
    content = (grid >= 2)
    rows = np.where(content.any(axis=1))[0]
    cols = np.where(content.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return "[empty grid]"
    r0, r1 = rows[0], rows[-1] + 1
    c0, c1 = cols[0], cols[-1] + 1
    sub = grid[r0:r1, c0:c1]
    lines = []
    for row in sub:
        lines.append(" ".join(str(v - 2) if v >= 2 else "." for v in row))
    return "\n".join(lines)


def run_step_curve(model, batch, device, max_steps=16):
    """Returns list of {step, token_acc, exact_acc, per_example_exact, preds}."""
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
            t_acc, e_acc, per_ex = compute_accuracy(preds, labels)
            results.append({
                "step": step + 1,
                "token_acc": t_acc,
                "exact_acc": e_acc,
                "per_example_exact": per_ex,
                "preds": preds,
            })
        return results, labels


def load_base_examples(data_path, identifiers):
    """Loads one example per base puzzle (first puzzle in each group = base version)."""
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
    """Loads n_per_puzzle random augmented examples per base puzzle."""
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


# ── Save helpers ─────────────────────────────────────────────────────────────

def save_step_curve_plot(step_summary, out_path, title="ACT Step Curve"):
    steps = [s["step"] for s in step_summary]
    exact = [s["exact_acc"] for s in step_summary]
    token = [s["token_acc"] for s in step_summary]

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    ax1.plot(steps, exact, "b-o", linewidth=2, markersize=5, label="Exact Acc")
    ax2.plot(steps, token, "r--s", linewidth=1.5, markersize=4, label="Token Acc", alpha=0.7)

    ax1.set_xlabel("ACT Step", fontsize=12)
    ax1.set_ylabel("Exact Accuracy", color="blue", fontsize=11)
    ax2.set_ylabel("Token Accuracy", color="red", fontsize=11)
    ax1.set_ylim(0, 1)
    ax2.set_ylim(0, 1)
    ax1.set_xticks(steps)
    ax1.grid(True, alpha=0.3)

    # Mark peak
    peak_step = steps[int(np.argmax(exact))]
    peak_val = max(exact)
    ax1.axvline(x=peak_step, color="blue", linestyle=":", alpha=0.5)
    ax1.annotate(f"peak={peak_val:.3f}\nstep={peak_step}",
                 xy=(peak_step, peak_val), xytext=(peak_step + 0.5, peak_val - 0.05),
                 fontsize=9, color="blue")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    plt.title(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"  Saved plot: {out_path}")


def save_puzzle_log(puzzle_name, step_results, labels, preds_at_steps, out_dir):
    """Saves a per-puzzle txt log with step-by-step accuracy and final grid."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{puzzle_name}.txt")
    mask = labels != IGNORE_LABEL_ID
    n_supervised = int(mask.sum().item())

    with open(path, "w") as f:
        f.write(f"Puzzle: {puzzle_name}\n")
        f.write(f"Supervised tokens: {n_supervised}\n")
        f.write("=" * 50 + "\n\n")

        f.write("Step-by-step accuracy:\n")
        f.write(f"{'Step':>6}  {'Token':>8}  {'Exact':>8}\n")
        f.write("-" * 28 + "\n")
        for r in step_results:
            mark = "✓" if r["exact"] else " "
            f.write(f"  {r['step']:>4}  {r['token_acc']:>8.4f}  {mark} {r['exact_acc']:>6.4f}\n")

        f.write("\n" + "=" * 50 + "\n")
        f.write("Ground truth (test output):\n")
        gt_grid = decode_grid(labels.masked_fill(labels == IGNORE_LABEL_ID, 0))
        f.write(gt_grid + "\n")

        # Show prediction at peak exact step and at final step
        peak_step_idx = int(np.argmax([r["exact_acc"] for r in step_results]))
        final_step_idx = len(step_results) - 1

        for label, idx in [("Peak step", peak_step_idx), ("Final step (16)", final_step_idx)]:
            f.write(f"\nPrediction at {label} (step {step_results[idx]['step']}):\n")
            pred_grid = decode_grid(preds_at_steps[idx])
            f.write(pred_grid + "\n")
            f.write(f"  exact={step_results[idx]['exact']}  token_acc={step_results[idx]['token_acc']:.4f}\n")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--out-dir", required=True, help="Directory to save all outputs")
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--mode", choices=["base", "aug", "both"], default="both",
                        help="base: one per puzzle; aug: N augmented per puzzle; both: run both")
    parser.add_argument("--aug-per-puzzle", type=int, default=10,
                        help="Number of augmented versions per puzzle (mode=aug/both)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Output dir: {args.out_dir}\n")

    # Load model
    analyzer = TRMAnalyzer(args.checkpoint, args.data_path, device=device)
    model = analyzer.model

    # Load identifiers
    with open(os.path.join(args.data_path, "identifiers.json")) as f:
        identifiers = json.load(f)

    all_outputs = {}

    for mode in (["base", "aug"] if args.mode == "both" else [args.mode]):
        print(f"\n{'='*60}")
        print(f"MODE: {mode.upper()}")
        print(f"{'='*60}")

        if mode == "base":
            inp, lbl, pids, names = load_base_examples(args.data_path, identifiers)
            groups = list(range(len(inp)))
            mode_label = "base (un-augmented)"
        else:
            inp, lbl, pids, names, groups = load_aug_examples(
                args.data_path, identifiers, n_per_puzzle=args.aug_per_puzzle)
            mode_label = f"augmented ({args.aug_per_puzzle} per puzzle)"

        print(f"Examples: {len(inp)} ({mode_label})")

        # Build batch
        batch = {
            "inputs": torch.tensor(np.stack(inp), dtype=torch.int32),
            "labels": torch.tensor(np.stack(lbl), dtype=torch.int32),
            "puzzle_identifiers": torch.tensor(pids, dtype=torch.int32),
        }

        results, labels = run_step_curve(model, batch, device, max_steps=args.max_steps)
        labels = labels.cpu()

        # ── Step curve summary ──
        step_summary = [{"step": r["step"], "token_acc": r["token_acc"],
                         "exact_acc": r["exact_acc"]} for r in results]
        peak_step = max(step_summary, key=lambda x: x["exact_acc"])

        print(f"\nACT STEP CURVE ({mode}):")
        print(f"{'Step':>6}  {'Token Acc':>10}  {'Exact Acc':>10}")
        print("-" * 32)
        for s in step_summary:
            marker = " <-- PEAK" if s["step"] == peak_step["step"] else ""
            print(f"  {s['step']:>4}  {s['token_acc']:>10.4f}  {s['exact_acc']:>10.4f}{marker}")

        # ── Per-puzzle breakdown at each step ──
        n_examples = len(inp)
        puzzle_step_data = {}  # puzzle_base_name -> list of per-step exact results

        for i in range(n_examples):
            base_name = names[i].split("|||")[0]
            if base_name not in puzzle_step_data:
                puzzle_step_data[base_name] = []

            per_step = []
            preds_list = []
            for r in results:
                exact_i = bool(r["per_example_exact"][i].item())
                mask_i = labels[i] != IGNORE_LABEL_ID
                pred_i = r["preds"][i]
                label_i = labels[i]
                t_acc_i = float(
                    ((pred_i[mask_i] == label_i[mask_i]).float().mean()).item()
                ) if mask_i.sum() > 0 else 0.0
                per_step.append({
                    "step": r["step"],
                    "exact": exact_i,
                    "exact_acc": float(exact_i),
                    "token_acc": t_acc_i,
                })
                preds_list.append(pred_i.clone())
            puzzle_step_data[base_name].append((per_step, preds_list, labels[i]))

        # ── Save per-puzzle logs ──
        puzzle_log_dir = os.path.join(args.out_dir, f"per_puzzle_{mode}")
        print(f"\nSaving per-puzzle logs to {puzzle_log_dir}/")
        for base_name, examples in sorted(puzzle_step_data.items()):
            # For aug mode: aggregate across augments; for base: just one
            # Use first example for the full log, aggregate for summary
            per_step, preds_list, label_tensor = examples[0]
            save_puzzle_log(base_name, per_step, label_tensor, preds_list, puzzle_log_dir)

        # ── Per-puzzle final summary ──
        print(f"\nPER-PUZZLE BREAKDOWN at final step ({mode}):")
        print(f"  {'Puzzle':40}  {'Solved':>8}  {'Total':>6}  {'Rate':>6}  {'Peak step':>10}")
        print("  " + "-" * 75)
        puzzle_summary = []
        for base_name in sorted(puzzle_step_data.keys()):
            examples = puzzle_step_data[base_name]
            # Final step solved count
            final_solved = sum(ex[0][-1]["exact"] for ex in examples)
            total = len(examples)
            rate = final_solved / total

            # Peak step across examples (step where most examples were solved)
            per_step_counts = [sum(ex[0][s]["exact"] for ex in examples)
                               for s in range(args.max_steps)]
            peak_s = int(np.argmax(per_step_counts)) + 1
            peak_count = max(per_step_counts)

            flag = "✓" if rate > 0.5 else ("~" if final_solved > 0 else "✗")
            print(f"  {flag} {base_name:40}  {final_solved:>8}  {total:>6}  {rate:>6.2f}  "
                  f"step {peak_s:>2} ({peak_count}/{total})")
            puzzle_summary.append({
                "puzzle": base_name, "final_solved": final_solved, "total": total,
                "rate": rate, "peak_step": peak_s, "peak_solved": peak_count,
            })

        solved_count = sum(1 for p in puzzle_summary if p["rate"] > 0.5)
        print(f"\n  Summary: {solved_count}/{len(puzzle_summary)} puzzles solved at final step")
        print(f"  Peak step: {peak_step['step']} (exact={peak_step['exact_acc']:.4f})")

        # ── Save plot ──
        plot_path = os.path.join(args.out_dir, f"step_curve_{mode}.png")
        save_step_curve_plot(step_summary, plot_path,
                             title=f"TRM ACT Step Curve — {mode} ({len(inp)} examples)")

        # Store for JSON
        all_outputs[mode] = {
            "mode": mode,
            "n_examples": len(inp),
            "step_curve": step_summary,
            "peak_step": peak_step,
            "puzzle_summary": puzzle_summary,
        }

    # ── Save JSON ──
    results_path = os.path.join(args.out_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(all_outputs, f, indent=2)
    print(f"\nAll results saved to {args.out_dir}/")
    print(f"  results.json, step_curve_*.png, per_puzzle_*/")


if __name__ == "__main__":
    main()
