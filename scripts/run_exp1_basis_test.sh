#!/bin/bash
# Run EXP 1: Hand-designed basis test for ARC puzzle solving
# ==========================================================
# Tests a library of ~185 primitive operations (and compositions up to depth 3)
# against the 40 ARC-AGI puzzles used in previous experiments.
#
# Output: analysis/results/exp1_basis_test/
#   results_arc40.json    — per-puzzle results
#   summary_arc40.json    — aggregate stats
#   run.log               — execution log

set -e
cd "$(dirname "$0")/.."   # run from project root

echo "=== EXP 1: Hand-designed Basis Test ==="
echo "Working directory: $(pwd)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Start time: $(date)"
echo ""

mkdir -p analysis/results/exp1_basis_test

python -u analysis/representation/exp1_basis_test.py 2>&1 | tee analysis/results/exp1_basis_test/run.log

echo ""
echo "End time: $(date)"
echo "Log saved to: analysis/results/exp1_basis_test/run.log"
echo "Results in:   analysis/results/exp1_basis_test/"
