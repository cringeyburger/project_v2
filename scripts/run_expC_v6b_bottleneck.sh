#!/bin/bash
# Run EXP C v6b Bottleneck: Forced THINK Attention Routing
# =========================================================
# Structural attention mask prevents test MASK tokens from attending
# to any demo positions. Only allowed route: MASK → THINK → output.
# THINK tokens remain unrestricted (see everything).
#
# Starts from v6b stage0 checkpoint. ~2 hours.
#
# Output: analysis/results/expC_v6b_bottleneck/
#   config.json                  — experiment config + attention mask spec
#   stage1_metrics.jsonl         — step-by-step metrics
#   stage1_per_puzzle.json       — per-puzzle breakdown at every 5K steps
#   stage1_think_attention.json  — where THINK reads from
#   stage1_mask_attention.json   — where MASK reads from (KEY: THINK frac)
#   stage1_verify_attention.json
#   stage1_checkpoint.pt
#   inference_ablations.json     — THINK zero-out per puzzle
#
# Interpretation:
#   test_exact >= 85%  → bottleneck architecture works, adopt for Phase 2
#   test_exact 50-85%  → partial, investigate (more steps / weaker mask)
#   test_exact < 50%   → routing through THINK doesn't emerge in 30K steps
#
# Baselines:
#   v6b Stage 1 (no mask):  97.75%
#   No-THINK ablation:      99.75%
#   MASK→THINK attn (v6b):   5.7%  ← watch this go up under bottleneck

set -e
cd "$(dirname "$0")/.."   # run from project root

echo "=== EXP C v6b Bottleneck: Forced THINK Routing ==="
echo "Working directory: $(pwd)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Start time: $(date)"
echo ""

python -u analysis/in_context/expC_v6b_bottleneck.py 2>&1 | tee analysis/results/expC_v6b_bottleneck.log

echo ""
echo "End time: $(date)"
echo "Log:     analysis/results/expC_v6b_bottleneck.log"
echo "Results: analysis/results/expC_v6b_bottleneck/"
