#!/bin/bash
set -e
cd "$(dirname "$0")/.."
echo "=== EXP 2: Object-level Basis Test ==="
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo N/A)"
echo "Start: $(date)"
mkdir -p analysis/results/exp2_object_basis_test
python -u analysis/representation/exp2_object_basis_test.py 2>&1 | tee analysis/results/exp2_object_basis_test.log
echo "End: $(date)"
echo "Results: analysis/results/exp2_object_basis_test/"
