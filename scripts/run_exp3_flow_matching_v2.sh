#!/bin/bash
set -e
cd "$(dirname "$0")/.."
echo "=== EXP 3 v2: Flow Matching — 29-dim Object-Aware Representation ==="
echo "Start: $(date)"
mkdir -p analysis/results/exp3_flow_matching_v2
python -u analysis/representation/exp3_flow_matching_v2.py 2>&1 | tee analysis/results/exp3_flow_matching_v2.log
echo "End: $(date)"
echo "Results: analysis/results/exp3_flow_matching_v2/"
