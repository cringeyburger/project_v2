#!/bin/bash
set -e
cd "$(dirname "$0")/.."
echo "=== EXP 4: MLP Flow Matching vs NN vs Baseline ==="
echo "Start: $(date)"
mkdir -p analysis/results/exp4_flow_mlp
python -u analysis/representation/exp4_flow_mlp.py 2>&1 | tee analysis/results/exp4_flow_mlp.log
echo "End: $(date)"
echo "Results: analysis/results/exp4_flow_mlp/"
