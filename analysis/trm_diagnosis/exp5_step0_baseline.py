"""
EXP 5: Step 0 Baseline — Pure Embedding Contribution
=====================================================
Q: What does the embedding alone contribute, before any recurrence?
   How much of step-1 accuracy comes from the embedding vs the recurrence?

Method:
  - Step 0: apply lm_head directly to H_init (initial z_H, same for ALL inputs).
            This is the model's absolute prior — no input, no embedding, no recurrence.
  - Steps 1-16: normal forward pass (existing step curve behavior).
  - Compare: step 0 vs step 1 vs later steps per puzzle.

Key questions:
  - For Type 1 (f2829549, aabf363d): step 0 should be near 0 (H_init = random init).
    Step 1 should be exact. So the ENTIRE accuracy jump is from one forward pass with
    the embedding + input grid.
  - For 0d3d703e base (stuck at 60%): is step 0 already at 60%?
    (Would mean H_init has a bias toward predicting one color = background color bias)
  - For 4258a5f9 base (converges at step 4): where does the step 0 → step 1 → step 4
    progression look like? How much does each ACT step add?
  - Aug vs base at step 0: identical (H_init same for all). Step 1 difference = embedding effect.

Note: step 0 is the same for ALL inputs (H_init is a learned D-dim vector, broadcast to
all positions). Any accuracy at step 0 = model's learned prior (e.g., predict background color).

Outputs:
  - per_puzzle/<name>.txt  : step 0 + steps 1-16 table
  - summary.txt            : aggregate step 0 vs step 1 vs peak stats
  - results.json

Usage:
  conda run --no-capture-output -n torch python -u analysis/exp5_step0_baseline.py \
    --checkpoint checkpoints/Arc40-1000aug-ACT-torch/arc40_intensive_20260318_192812/step_53806 \
    --data-path data/arc40-1000aug \
    --out-dir analysis/results/exp5_step0_baseline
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


def run_with_step0(model, batch, device, max_steps=16):
    """
    Returns:
      step0_result: dict with token_acc, exact, preds for step 0 (H_init only)
      step_results: list of dicts for steps 1..max_steps
      labels: cpu tensor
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

        # ── Step 0: lm_head(H_init) — no input, no embedding, no recurrence ──
        # reset_carry with all-halted gives z_H = H_init broadcast
        initial_inner = model.inner.reset_carry(
            carry.halted,  # all True
            carry.inner_carry,
        )
        step0_z_H = initial_inner.z_H   # (B, seq_len+puzzle_emb_len, D)
        step0_logits = model.inner.lm_head(step0_z_H.to(model.inner.lm_head.weight.dtype)
                                           )[:, model.inner.puzzle_emb_len:]
        step0_preds = step0_logits.argmax(dim=-1).cpu()
        step0_token, step0_exact = compute_accuracy(step0_preds, labels)
        step0_result = {
            "step": 0,
            "token_acc": step0_token,   # (B,)
            "exact": step0_exact,       # (B,)
            "preds": step0_preds,
        }

        # ── Steps 1-16: normal forward ────────────────────────────────────────
        step_results = []
        for _ in range(max_steps):
            carry, outputs = model(carry, b_full)
            preds = outputs["logits"].argmax(dim=-1).cpu()
            token_acc, exact = compute_accuracy(preds, labels)
            step_results.append({
                "step": int(carry.steps.max().item()),
                "token_acc": token_acc,
                "exact": exact,
                "preds": preds,
            })

        return step0_result, step_results, labels.cpu()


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
        print(f"\n{'='*70}\nMODE: {mode.upper()}\n{'='*70}")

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

        step0_result, step_results, labels = run_with_step0(
            model, batch, device, args.max_steps)
        n_examples = len(inp)

        # ── Build per-example tables ──────────────────────────────────────────
        # all_steps[i] = list of {step, token_acc, exact} for example i, steps 0..16
        all_steps = []
        for i in range(n_examples):
            per_i = [{
                "step": 0,
                "token_acc": float(step0_result["token_acc"][i].item()),
                "exact": bool(step0_result["exact"][i].item()),
            }]
            for r in step_results:
                per_i.append({
                    "step": r["step"],
                    "token_acc": float(r["token_acc"][i].item()),
                    "exact": bool(r["exact"][i].item()),
                })
            all_steps.append(per_i)

        # ── Group by puzzle ───────────────────────────────────────────────────
        puzzle_indices = {}
        for i, name in enumerate(names):
            base = name.split("|||")[0]
            puzzle_indices.setdefault(base, []).append(i)

        # ── Print step 0 vs step 1 global summary ─────────────────────────────
        step0_exact_global = step0_result["exact"].float().mean().item()
        step0_token_global = step0_result["token_acc"].float().mean().item()
        step1_exact_global = step_results[0]["exact"].float().mean().item()
        step1_token_global = step_results[0]["token_acc"].float().mean().item()
        stepN_exact_global = step_results[-1]["exact"].float().mean().item()
        stepN_token_global = step_results[-1]["token_acc"].float().mean().item()

        print(f"\nGLOBAL ACCURACY:")
        print(f"  {'Step':>5}  {'Token':>8}  {'Exact':>8}")
        print(f"  {'0 (H_init)':>10}  {step0_token_global:>8.4f}  {step0_exact_global:>8.4f}  ← pure prior, no input")
        print(f"  {'1':>10}  {step1_token_global:>8.4f}  {step1_exact_global:>8.4f}  ← after 1 ACT step (emb+grid)")
        print(f"  {'16':>10}  {stepN_token_global:>8.4f}  {stepN_exact_global:>8.4f}  ← after 16 steps")
        print(f"  Step0→Step1 token jump: {step1_token_global - step0_token_global:+.4f}")
        print(f"  Step1→Step16 token drift: {stepN_token_global - step1_token_global:+.4f}")

        # ── Per-puzzle summary table ──────────────────────────────────────────
        print(f"\nPER-PUZZLE: step 0 vs step 1 vs peak vs step 16 ({mode})")
        print(f"  {'Puzzle':40}  {'S0 tok':>7}  {'S1 tok':>7}  {'S1 ex':>6}  {'Peak':>5}  {'S16 ex':>7}  {'jump'}")
        print("  " + "-" * 90)

        puzzle_log_dir = os.path.join(args.out_dir, f"per_puzzle_{mode}")
        os.makedirs(puzzle_log_dir, exist_ok=True)

        puzzle_summary = []
        for base_name in sorted(puzzle_indices.keys()):
            idxs = puzzle_indices[base_name]
            # Use first example
            i0 = idxs[0]
            steps_i = all_steps[i0]

            s0_tok  = steps_i[0]["token_acc"]
            s0_ex   = steps_i[0]["exact"]
            s1_tok  = steps_i[1]["token_acc"]
            s1_ex   = steps_i[1]["exact"]
            s16_ex  = steps_i[-1]["exact"]
            peak_s  = max(steps_i, key=lambda s: (s["exact"], s["token_acc"]))["step"]
            peak_ex = max(s["exact"] for s in steps_i)
            jump    = s1_tok - s0_tok

            print(f"  {base_name:40}  {s0_tok:>7.4f}  {s1_tok:>7.4f}  "
                  f"{'✓' if s1_ex else ' ':>6}  {peak_s:>5}  "
                  f"{'✓' if s16_ex else ' ':>6} ({steps_i[-1]['token_acc']:.3f})  "
                  f"{jump:+.4f}")

            # Save per-puzzle log
            path = os.path.join(puzzle_log_dir, f"{base_name}.txt")
            with open(path, "w") as f:
                f.write(f"Puzzle: {base_name}\n")
                f.write(f"n_examples in this mode: {len(idxs)}\n")
                f.write("=" * 60 + "\n\n")
                f.write(f"{'Step':>5}  {'Token':>7}  {'Exact':>6}\n")
                f.write("-" * 25 + "\n")
                for s in steps_i:
                    mark = "✓" if s["exact"] else " "
                    f.write(f"  {s['step']:>3}  {s['token_acc']:>7.4f}  {mark}\n")

            puzzle_summary.append({
                "puzzle": base_name,
                "step0_token": s0_tok,
                "step0_exact": s0_ex,
                "step1_token": s1_tok,
                "step1_exact": s1_ex,
                "step16_exact": s16_ex,
                "step16_token": steps_i[-1]["token_acc"],
                "peak_step": peak_s,
                "step0_to_step1_jump": jump,
            })

        # ── Detailed view for key puzzles ─────────────────────────────────────
        key_puzzles = ["0d3d703e", "62c24649", "4258a5f9", "007bbfb7", "f2829549", "aabf363d"]
        print(f"\nDETAILED STEP TABLE — KEY PUZZLES ({mode}, first example):")
        for base_name in key_puzzles:
            if base_name not in puzzle_indices:
                continue
            i0 = puzzle_indices[base_name][0]
            steps_i = all_steps[i0]
            print(f"\n  {base_name}:")
            print(f"  {'Step':>5}  {'Token':>8}  {'Exact':>6}")
            for s in steps_i:
                mark = " ✓" if s["exact"] else "  "
                print(f"  {s['step']:>5}  {s['token_acc']:>8.4f}  {mark}")

        all_outputs[mode] = {
            "global": {
                "step0_token": step0_token_global,
                "step0_exact": step0_exact_global,
                "step1_token": step1_token_global,
                "step1_exact": step1_exact_global,
                "step16_token": stepN_token_global,
                "step16_exact": stepN_exact_global,
            },
            "puzzle_summary": puzzle_summary,
        }

    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(all_outputs, f, indent=2)
    print(f"\nResults saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
