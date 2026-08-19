#!/bin/bash
set -e
cd "$(dirname "$0")/.."
echo "=== EXP 3 (ARC-2): Flow Matching / Velocity Fields ==="
echo "Start: $(date)"
mkdir -p analysis/results/exp3_flow_matching_arc2
python -u analysis/representation/exp3_flow_matching_arc2.py 2>&1 | tee analysis/results/exp3_flow_matching_arc2.log
echo "End: $(date)"
echo "Results: analysis/results/exp3_flow_matching_arc2/"
