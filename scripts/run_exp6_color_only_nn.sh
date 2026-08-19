#!/bin/bash
set -e
cd "$(dirname "$0")/.."
echo "=== EXP 6: Color-Only NN vs Full 29-dim NN ==="
echo "Start: $(date)"
mkdir -p analysis/results/exp6_color_only_nn
python -u analysis/representation/exp6_color_only_nn.py 2>&1 | tee analysis/results/exp6_color_only_nn.log
echo "End: $(date)"
echo "Results: analysis/results/exp6_color_only_nn/"
