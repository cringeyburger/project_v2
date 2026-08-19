#!/bin/bash
# Run EXP C Novel Puzzle Generalization
# ======================================
# Trains bottleneck architecture from scratch on 30 puzzles.
# Evaluates cold on 10 held-out puzzles never seen during training.
#
# Architecture: MASK tokens structurally blocked from attending to all demo
# positions. Only route: MASK → THINK → output. THINK unrestricted.
# No verify loss, no progressive curriculum. All demos visible.
#
# Output: analysis/results/expC_novel/
#   config.json              — experiment config + held-out puzzle list
#   metrics.jsonl            — step-by-step train + held-out exact
#   per_puzzle_train.json    — per-puzzle breakdown (train set) every 10K steps
#   per_puzzle_held.json     — per-puzzle breakdown (held-out set) every 10K steps
#   think_attention.json     — where THINK reads from (diag steps)
#   mask_attention.json      — where MASK reads from (diag steps)
#   inference_ablations.json — THINK zero-out on held-out puzzles at end
#   checkpoint.pt
#
# Pass criterion:
#   Any nonzero held-out exact match = generalization signal
#   0d3d703e (trivial color swap) is the canary
#
# Baselines:
#   Bottleneck 40-puzzle memorization: 77.5% @ 30K (not plateaued)
#   Novel held-out random chance:       ~0% (exact match, not token acc)

set -e
cd "$(dirname "$0")/.."   # run from project root

echo "=== EXP C Novel Puzzle Generalization ==="
echo "Working directory: $(pwd)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Start time: $(date)"
echo ""

mkdir -p analysis/results/expC_novel

python -u analysis/in_context/expC_novel_eval.py 2>&1 | tee analysis/results/expC_novel.log

echo ""
echo "End time: $(date)"
echo "Log:     analysis/results/expC_novel.log"
echo "Results: analysis/results/expC_novel/"
