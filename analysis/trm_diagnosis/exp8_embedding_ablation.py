"""
EXP 8: Embedding Ablation
=========================
Q: How much does the puzzle embedding contribute? What happens without it?

Method:
  For each of the 40 base ARC puzzles, run 3 variants:
  (a) CORRECT embedding  — baseline (same as all prior experiments)
  (b) ZERO embedding     — puzzle_identifiers = blank_identifier_id (pid=0, '<blank>')
                           Tests: does accuracy drop to 0%? Does recurrence compensate?
  (c) WRONG embedding    — use base puzzle identifier from the NEXT group (group (g+1)%40)
                           Tests: does the model produce outputs consistent with the wrong
                           puzzle's rule, or just garbage?

Questions:
  - Zero embedding: does accuracy drop to ~0% at step 1? (confirms embedding = main signal)
  - Zero embedding: does accuracy improve with more steps? (recurrence without rule signal)
  - Wrong embedding: what accuracy does the wrong puzzle get?
  - Wrong embedding: is the output "coherent" (consistent with wrong rule) or random?
  - Variation across puzzles: which puzzles are most/least embedding-dependent?

Outputs:
  per_puzzle/<name>.txt  : per-step accuracy for all 3 variants
  summary.txt            : aggregate table
  results.json           : raw numbers

Usage:
  conda run --no-capture-output -n torch python -u analysis/exp8_embedding_ablation.py \\
    --checkpoint checkpoints/Arc40-1000aug-ACT-torch/arc40_intensive_20260318_192812/step_53806 \\
    --data-path data/arc40-1000aug \\
    --out-dir analysis/results/exp8_embedding_ablation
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


def run_steps(model, inputs_t, labels_t, pids_t, device, max_steps=16):
    """Run max_steps ACT steps. Returns list of {step, token_acc, exact} dicts."""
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
                "token_acc": token_acc.mean().item(),
                "exact": exact.float().mean().item(),
            })
        return results


def load_base_examples(data_path, identifiers):
    """Load first puzzle in each group from test split."""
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

    inp, lbl, base_pids, names = load_base_examples(args.data_path, identifiers)
    num_groups = len(names)
    blank_pid = 0  # '<blank>' identifier — untrained, should be ~zero embedding

    print(f"Found {num_groups} groups.")
    print(f"Blank identifier: pid={blank_pid} → '{identifiers[blank_pid]}'")

    results_all = {}

    for g in range(num_groups):
        name = names[g]
        correct_pid = base_pids[g]
        wrong_pid   = base_pids[(g + 1) % num_groups]  # next group's base puzzle
        wrong_name  = identifiers[wrong_pid] if wrong_pid < len(identifiers) else f"id_{wrong_pid}"

        print(f"\n[{g+1}/{num_groups}] {name} | correct_pid={correct_pid} | "
              f"wrong_pid={wrong_pid} ({wrong_name})")

        inputs_t = torch.tensor(inp[g][None], dtype=torch.int32)
        labels_t = torch.tensor(lbl[g][None], dtype=torch.int32)

        # (a) Correct embedding
        correct_pids_t = torch.tensor([correct_pid], dtype=torch.int32)
        res_correct = run_steps(model, inputs_t, labels_t, correct_pids_t, device, args.max_steps)

        # (b) Zero embedding (blank pid)
        zero_pids_t = torch.tensor([blank_pid], dtype=torch.int32)
        res_zero = run_steps(model, inputs_t, labels_t, zero_pids_t, device, args.max_steps)

        # (c) Wrong embedding (next group's base puzzle)
        wrong_pids_t = torch.tensor([wrong_pid], dtype=torch.int32)
        res_wrong = run_steps(model, inputs_t, labels_t, wrong_pids_t, device, args.max_steps)

        # Summary stats
        peak_correct = max(r["exact"] for r in res_correct)
        peak_zero    = max(r["exact"] for r in res_zero)
        peak_wrong   = max(r["exact"] for r in res_wrong)

        s1_correct_tok = res_correct[0]["token_acc"]
        s1_zero_tok    = res_zero[0]["token_acc"]
        s1_wrong_tok   = res_wrong[0]["token_acc"]
        s1_correct_ex  = res_correct[0]["exact"]
        s1_zero_ex     = res_zero[0]["exact"]
        s1_wrong_ex    = res_wrong[0]["exact"]

        # Does zero embedding improve with more steps?
        zero_improvement = res_zero[-1]["token_acc"] - res_zero[0]["token_acc"]

        print(f"  correct: step1 tok={s1_correct_tok:.4f} ex={s1_correct_ex:.4f}  peak ex={peak_correct:.4f}")
        print(f"  zero:    step1 tok={s1_zero_tok:.4f} ex={s1_zero_ex:.4f}  peak ex={peak_zero:.4f}  Δtok(1→16)={zero_improvement:+.4f}")
        print(f"  wrong:   step1 tok={s1_wrong_tok:.4f} ex={s1_wrong_ex:.4f}  peak ex={peak_wrong:.4f}")

        results_all[name] = {
            "correct_pid": correct_pid,
            "wrong_pid": wrong_pid,
            "wrong_name": wrong_name,
            "correct": res_correct,
            "zero": res_zero,
            "wrong": res_wrong,
            "peak_correct": peak_correct,
            "peak_zero": peak_zero,
            "peak_wrong": peak_wrong,
            "zero_improvement": zero_improvement,
        }

        # Per-puzzle log
        out_path = os.path.join(per_puzzle_dir, f"{name}.txt")
        with open(out_path, "w") as f:
            f.write(f"EXP 8: Embedding Ablation — {name}\n")
            f.write(f"{'='*65}\n")
            f.write(f"Correct pid={correct_pid}  |  Zero pid={blank_pid}  |  "
                    f"Wrong pid={wrong_pid} ({wrong_name})\n\n")
            f.write(f"{'Step':>4}  {'Cor tok':>8}  {'Cor ex':>7}  {'Zer tok':>8}  "
                    f"{'Zer ex':>7}  {'Wro tok':>8}  {'Wro ex':>7}\n")
            f.write("─"*62 + "\n")
            for s in range(args.max_steps):
                f.write(f"{s+1:>4}  "
                        f"{res_correct[s]['token_acc']:>8.4f}  {res_correct[s]['exact']:>7.4f}  "
                        f"{res_zero[s]['token_acc']:>8.4f}  {res_zero[s]['exact']:>7.4f}  "
                        f"{res_wrong[s]['token_acc']:>8.4f}  {res_wrong[s]['exact']:>7.4f}\n")
            f.write(f"\nPeak: correct={peak_correct:.4f}  zero={peak_zero:.4f}  wrong={peak_wrong:.4f}\n")
            f.write(f"Zero embedding improvement step1→16: Δtok={zero_improvement:+.4f}\n")

    # Summary
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("EXP 8: Embedding Ablation — Summary\n")
        f.write("="*75 + "\n\n")
        f.write(f"{'Puzzle':<20}  {'S1 cor':>7}  {'S1 zer':>7}  {'S1 wro':>7}  "
                f"{'Pk cor':>7}  {'Pk zer':>7}  {'Pk wro':>7}  {'Zer Δ':>7}\n")
        f.write("─"*75 + "\n")
        for name, r in sorted(results_all.items(), key=lambda x: -x[1]["peak_correct"]):
            s1c = r["correct"][0]["exact"]
            s1z = r["zero"][0]["exact"]
            s1w = r["wrong"][0]["exact"]
            f.write(f"{name:<20}  {s1c:>7.4f}  {s1z:>7.4f}  {s1w:>7.4f}  "
                    f"{r['peak_correct']:>7.4f}  {r['peak_zero']:>7.4f}  "
                    f"{r['peak_wrong']:>7.4f}  {r['zero_improvement']:>+7.4f}\n")

        # Aggregates
        f.write("\n" + "="*75 + "\n")
        n = len(results_all)
        avg_s1_correct = np.mean([r["correct"][0]["exact"] for r in results_all.values()])
        avg_s1_zero    = np.mean([r["zero"][0]["exact"]    for r in results_all.values()])
        avg_s1_wrong   = np.mean([r["wrong"][0]["exact"]   for r in results_all.values()])
        avg_pk_correct = np.mean([r["peak_correct"] for r in results_all.values()])
        avg_pk_zero    = np.mean([r["peak_zero"]    for r in results_all.values()])
        avg_pk_wrong   = np.mean([r["peak_wrong"]   for r in results_all.values()])
        avg_zer_imp    = np.mean([r["zero_improvement"] for r in results_all.values()])

        f.write(f"\nAVERAGES (n={n}):\n")
        f.write(f"  Step 1 exact:  correct={avg_s1_correct:.4f}  zero={avg_s1_zero:.4f}  wrong={avg_s1_wrong:.4f}\n")
        f.write(f"  Peak exact:    correct={avg_pk_correct:.4f}  zero={avg_pk_zero:.4f}  wrong={avg_pk_wrong:.4f}\n")
        f.write(f"  Zero emb improvement step1→16: avg Δtok={avg_zer_imp:+.4f}\n")

        # How many puzzles does each condition solve at any step?
        n_correct_solved = sum(1 for r in results_all.values() if r["peak_correct"] > 0.5)
        n_zero_solved    = sum(1 for r in results_all.values() if r["peak_zero"] > 0.5)
        n_wrong_solved   = sum(1 for r in results_all.values() if r["peak_wrong"] > 0.5)
        f.write(f"\nPuzzles solved (peak exact > 0.5):\n")
        f.write(f"  Correct: {n_correct_solved}/{n}\n")
        f.write(f"  Zero:    {n_zero_solved}/{n}\n")
        f.write(f"  Wrong:   {n_wrong_solved}/{n}\n")

        # Puzzles where zero embedding still gets something
        f.write(f"\nZero embedding: puzzles with step-1 exact > 0:\n")
        zero_nonzero = [(n, r["zero"][0]["exact"]) for n, r in results_all.items()
                        if r["zero"][0]["exact"] > 0]
        for n, v in sorted(zero_nonzero, key=lambda x: -x[1]):
            f.write(f"  {n}: {v:.4f}\n")
        if not zero_nonzero:
            f.write("  (none)\n")

        # Wrong embedding: does wrong emb get a higher score than zero?
        f.write(f"\nWrong embedding beats zero (peak exact):\n")
        wrong_beats_zero = [(nm, r["peak_wrong"], r["peak_zero"])
                            for nm, r in results_all.items()
                            if r["peak_wrong"] > r["peak_zero"] + 0.05]
        for nm, pw, pz in sorted(wrong_beats_zero, key=lambda x: -(x[1]-x[2])):
            f.write(f"  {nm}: wrong={pw:.4f} vs zero={pz:.4f}\n")
        if not wrong_beats_zero:
            f.write("  (none significantly)\n")

    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        # Slim version for JSON (lists of floats)
        slim = {}
        for name, r in results_all.items():
            slim[name] = {
                "correct_pid": r["correct_pid"],
                "wrong_pid": r["wrong_pid"],
                "wrong_name": r["wrong_name"],
                "correct_token": [s["token_acc"] for s in r["correct"]],
                "correct_exact": [s["exact"] for s in r["correct"]],
                "zero_token": [s["token_acc"] for s in r["zero"]],
                "zero_exact": [s["exact"] for s in r["zero"]],
                "wrong_token": [s["token_acc"] for s in r["wrong"]],
                "wrong_exact": [s["exact"] for s in r["wrong"]],
                "peak_correct": r["peak_correct"],
                "peak_zero": r["peak_zero"],
                "peak_wrong": r["peak_wrong"],
                "zero_improvement": r["zero_improvement"],
            }
        json.dump(slim, f, indent=2)

    print("\n" + "="*75)
    print("SUMMARY")
    print("="*75)
    with open(summary_path) as f:
        print(f.read())


if __name__ == "__main__":
    main()
