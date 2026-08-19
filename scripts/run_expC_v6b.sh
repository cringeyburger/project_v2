#!/bin/bash
# Run EXP C v6b: THINK Token Compression Test
# =============================================
# Stage 0: ~2-3 hours (50K steps, reproduces v6)
# Stage 1: ~1-1.5 hours (30K steps, THINK tokens + verification loss)
# Total:   ~3-4.5 hours
#
# Output: analysis/results/expC_v6b/
#   config.json              — experiment config
#   stage0_metrics.jsonl     — step-by-step metrics (loss, tok_acc, exact)
#   stage0_per_puzzle.json   — per-puzzle breakdown at every 5K steps
#   stage0_checkpoint.pt     — model weights after stage 0
#   stage1_metrics.jsonl     — step-by-step metrics (test + verify)
#   stage1_per_puzzle.json   — per-puzzle breakdown at every 5K steps
#   stage1_attention.json    — THINK token attention analysis at every 5K steps
#
# Pass criterion: Stage 1 test exact > 30%
# Key signal: stage1_attention.json — THINK attn to 'removed_demo_out' region

set -e
cd "$(dirname "$0")/.."   # run from project root

echo "=== EXP C v6b: THINK Token Compression Test ==="
echo "Working directory: $(pwd)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Start time: $(date)"
echo ""

python -u analysis/in_context/expC_v6b_think_compression.py 2>&1 | tee analysis/results/expC_v6b.log

echo ""
echo "End time: $(date)"
echo "Log saved to: analysis/results/expC_v6b.log"
echo "Results in:   analysis/results/expC_v6b/"
